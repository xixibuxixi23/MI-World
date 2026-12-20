#!/usr/bin/env python3
"""Aligned 185f Block-2 Sliding-Window (KV24 FIFO, sink=0) Causal World Generator training.

Supports training from scratch (omit ``--parent-ckpt``) or warm-starting from a
bidirectional/causal renderer checkpoint, preserving bit-exact train<->KV
equivalence and post-eviction latent upweighting (latents 25..46) to suppress tail drift.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import json
import os
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from miworld.models.world_generator.checkpoint import (
    ITEM_REMAP,
    VOCAB_PATH,
    WAN_VAE_PATH,
    cosine_warmup_factor,
    device_group,
    load_renderer_checkpoint,
    write_json,
)
from miworld.data.generator_dataset import (
    MiWorldV3MixedDataset,
    SuperflatSafeBlockVocabulary,
    collate_v3,
    parse_sf_category_weights,
)
from miworld.models.world_generator.renderer import Renderer, RendererArgs
from miworld.models.world_generator.codec import WanRendererCodec
from miworld.training.dmd import configure_kv_cache_protocol, install_sliding_window_causal_attention

SIGMA_MIN = 1e-5


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def load_causal_warmstart(
    parent_path: Path | None,
    expected_step: int,
    *,
    window_frames: int,
    block_frames: int,
    device: torch.device,
    rank: int,
    base_ckpt: Path | None = None,
    wan_vae_path: Path = WAN_VAE_PATH,
):
    renderer, meta = load_renderer_checkpoint(
        parent_path,
        base_ckpt=base_ckpt,
        expected_step=expected_step if parent_path is not None else 0,
        overrides={
            "context_frames": 47,
            "cache_frames": window_frames,
            "block_frames": block_frames,
            "bidirectional_attention": False,
            "persist_protocol": False,
            "clip_noise_time_shift": 1.0,
            "gradient_checkpointing": True,
        },
    )
    renderer.requires_grad_(True).to(device)
    codec = WanRendererCodec(str(wan_vae_path)).to(device).eval().requires_grad_(False)
    ema_state = {k: v.detach().cpu().clone() for k, v in renderer.state_dict().items()} if rank == 0 else None
    return renderer, codec, ema_state, meta


def masked_block_causal_loss(
    model,
    clean: torch.Tensor,
    conditions: dict,
    latent_valid_mask: torch.Tensor,
    *,
    block_frames: int = 2,
    window_frames: int = 24,
    prefix_t: float = 0.1,
    noise_cond: float = 0.015,
    post_evict_weight: float = 1.0,
    generator=None,
):
    base = unwrap(model)
    b, t, c_ch, h, w = clean.shape
    c = dict(conditions)
    c.pop("condition_mask", None)
    prefix = (torch.arange(t, device=clean.device)[None] == 0)
    c["action_prefix_mask"] = prefix.expand(b, -1)
    if getattr(base.core, "use_condition_mask", False):
        c["condition_mask"] = c["action_prefix_mask"]

    num_blocks = (t - 1) // block_frames
    block_t = torch.randn((b, num_blocks), device=clean.device, generator=generator).sigmoid()
    future_t = block_t.repeat_interleave(block_frames, dim=1)
    prefix_col = torch.full((b, 1), float(prefix_t), device=clean.device)
    time_t = torch.cat([prefix_col, future_t], dim=1)

    loss_mask = latent_valid_mask.to(clean.device, dtype=torch.float32).clone()
    loss_mask[:, 0] = 0.0

    noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator).clamp(-20, 20)
    tau = time_t[..., None, None, None]
    noise_scale = SIGMA_MIN + (1.0 - SIGMA_MIN) * tau
    noisy = (1.0 - tau) * clean + noise_scale * noise

    prediction = model(noisy, time_t, c, noise_cond=noise_cond)
    target = (1.0 - SIGMA_MIN) * noise - clean
    err = (prediction.float() - target.float()).square()
    chw = float(c_ch * h * w)

    evict_start = min(t, window_frames + 1)
    train_weights = loss_mask.clone()
    if post_evict_weight != 1.0 and evict_start < t:
        train_weights[:, evict_start:] = train_weights[:, evict_start:] * float(post_evict_weight)
    w_train = train_weights[:, :, None, None, None]
    loss = (err * w_train).sum() / (w_train.sum() * chw).clamp_min(1.0)

    w_eval = loss_mask[:, :, None, None, None]
    pre_m = loss_mask[:, 1:evict_start, None, None, None]
    post_m = loss_mask[:, evict_start:, None, None, None]
    return loss, {
        "all_sum": (err * w_eval).sum().detach(),
        "all_cnt": (w_eval.sum() * chw).detach(),
        "pre_sum": (err[:, 1:evict_start] * pre_m).sum().detach(),
        "pre_cnt": (pre_m.sum() * chw).detach(),
        "post_sum": (err[:, evict_start:] * post_m).sum().detach(),
        "post_cnt": (post_m.sum() * chw).detach(),
    }


@torch.no_grad()
def validate_set(renderer, codec, val_set, device, rank, world, seed, *, block_frames: int, window_frames: int, prefix_t: float, cats_to_track):
    renderer.eval()
    indices = list(range(rank, len(val_set), world))
    acc = {"all_s": 0.0, "all_c": 0.0, "pre_s": 0.0, "pre_c": 0.0, "post_s": 0.0, "post_c": 0.0}
    cat_s = {c: [0.0, 0.0] for c in cats_to_track}

    for idx in indices:
        item = collate_v3([val_set[idx]])
        conditions = device_group(item["batch"]["conditions"], device)
        lmask = item["latent_valid_mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            clean = codec.encode(item["batch"]["rgb"].to(device, non_blocking=True))
            gen = torch.Generator(device=device).manual_seed(seed + idx * 31)
            _, st = masked_block_causal_loss(
                renderer, clean, conditions, lmask,
                block_frames=block_frames, window_frames=window_frames,
                prefix_t=prefix_t, noise_cond=0.0, post_evict_weight=1.0, generator=gen,
            )
        acc["all_s"] += float(st["all_sum"].item()); acc["all_c"] += float(st["all_cnt"].item())
        acc["pre_s"] += float(st["pre_sum"].item()); acc["pre_c"] += float(st["pre_cnt"].item())
        acc["post_s"] += float(st["post_sum"].item()); acc["post_c"] += float(st["post_cnt"].item())
        cat = item["metadata"][0]["category"]
        if cat in cat_s:
            cat_s[cat][0] += float(st["all_sum"].item())
            cat_s[cat][1] += float(st["all_cnt"].item())

    flat = [acc["all_s"], acc["all_c"], acc["pre_s"], acc["pre_c"], acc["post_s"], acc["post_c"]]
    for c in cats_to_track:
        flat.extend(cat_s[c])
    vec = torch.tensor(flat, device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(vec)
    v = vec.tolist()
    out = {
        "block_flow": v[0] / max(1.0, v[1]),
        "pre_evict": v[2] / max(1.0, v[3]),
        "post_evict": v[4] / max(1.0, v[5]),
    }
    for ci, c in enumerate(cats_to_track):
        bi = 6 + ci * 2
        if v[bi + 1] > 0:
            out[f"cat_{c}"] = v[bi] / v[bi + 1]
    renderer.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--parent-ckpt", type=Path, default=None, help="Optional parent checkpoint (bidir/causal/student/m3_patch); omit to train from scratch")
    p.add_argument("--base-ckpt", type=Path, default=None, help="Optional base renderer checkpoint when warm-starting from a partial m3_patch")
    p.add_argument("--vocabulary", type=Path, default=None, help="Block vocabulary JSON (defaults to MIWORLD_ROOT vocab)")
    p.add_argument("--wan-vae", type=Path, default=None, help="Wan2.1 VAE checkpoint path (defaults to MIWORLD_ROOT wan_vae)")
    p.add_argument("--expected-parent-step", type=int, default=0)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-per-gpu", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--window-frames", type=int, default=24)
    p.add_argument("--sink-size", type=int, default=0)
    p.add_argument("--block-frames", type=int, default=2)
    p.add_argument("--prefix-t", type=float, default=0.1)
    p.add_argument("--post-evict-weight", type=float, default=1.35)
    p.add_argument("--blocks-lr", type=float, default=5e-6)
    p.add_argument("--non-blocks-lr", type=float, default=1.2e-5)
    p.add_argument("--warmup-steps", type=int, default=120)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--category-weights", default=None)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--val-seed", type=int, default=20261209)
    args = p.parse_args()

    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    torch.set_num_threads(2)
    device = torch.device("cuda", local)
    if 0.0 < args.memory_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    if world > 1:
        dist.init_process_group("nccl")

    configure_kv_cache_protocol(sink_size=args.sink_size)
    install_sliding_window_causal_attention(window_frames=args.window_frames, sink_size=args.sink_size)

    out = Path(args.output)
    lock = None
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        lock = (out / "train.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if world > 1:
        dist.barrier()

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed(args.seed + rank)

    vocab_path = args.vocabulary or VOCAB_PATH
    wan_vae_path = args.wan_vae or WAN_VAE_PATH
    renderer, codec, ema_state, parent_meta = load_causal_warmstart(
        args.parent_ckpt, args.expected_parent_step,
        window_frames=args.window_frames, block_frames=args.block_frames, device=device, rank=rank,
        base_ckpt=args.base_ckpt, wan_vae_path=wan_vae_path,
    )
    non_block_params = [p for n, p in renderer.named_parameters() if p.requires_grad and not n.startswith("core.blocks.")]
    block_params = [p for n, p in renderer.named_parameters() if p.requires_grad and n.startswith("core.blocks.")]
    optimizer = torch.optim.AdamW([
        {"params": non_block_params, "lr": args.non_blocks_lr, "base_lr": args.non_blocks_lr},
        {"params": block_params, "lr": args.blocks_lr, "base_lr": args.blocks_lr},
    ], betas=(0.9, 0.99), weight_decay=0.01)

    manifest_data = json.loads(args.manifest.read_text())
    eff_cat_weights = parse_sf_category_weights(args.category_weights, manifest_data["category_weights"])
    parent_label = args.parent_ckpt.name if args.parent_ckpt is not None else "from_scratch"
    print(f"[rank={rank}] LOADED causal_v3_sf parent={parent_label}@step{parent_meta['parent_step']} fmt={parent_meta['checkpoint_format']} kv={args.window_frames} sink={args.sink_size} blk={args.block_frames}", flush=True)

    config = {
        "schema": "m3-causal185-win24-nosink-b2-v3-sf",
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "world_size": world,
        "global_batch": world * args.batch_per_gpu * args.grad_accum,
        "pixel_frames": 185,
        "latent_frames": 47,
        "window_protocol": {"window_frames": args.window_frames, "sink_size": args.sink_size, "block_frames": args.block_frames, "prefix_t": args.prefix_t},
        "parent": parent_meta,
        "item_remap": ITEM_REMAP,
        "oov_raw_remap": SuperflatSafeBlockVocabulary.RAW_REMAP,
        "effective_category_weights": eff_cat_weights,
        "counts": manifest_data["counts"],
        "renderer": renderer.cfg.__dict__,
        "renderer_args": renderer.cfg.__dict__,
    }
    if rank == 0:
        write_json(out / "config.json", config)
        print(json.dumps({"kind": "init", "global_batch": config["global_batch"], "steps": args.steps, "post_evict_weight": args.post_evict_weight, "weights": eff_cat_weights}), flush=True)

    total_micro = args.steps * args.grad_accum * args.batch_per_gpu
    train_set = MiWorldV3MixedDataset(
        args.manifest, vocab_path, pixel_frames=185, length=total_micro,
        rank=rank, world=world, seed=args.seed + 202, mode="train", use_sf_oov_remap=True,
    )
    train_set.cat_weights = [float(eff_cat_weights[c]) for c in train_set.categories]
    val_norm = MiWorldV3MixedDataset(args.manifest, vocab_path, pixel_frames=185, length=80, rank=rank, world=world, mode="val_normal", use_sf_oov_remap=True)
    val_sf = MiWorldV3MixedDataset(args.manifest, vocab_path, pixel_frames=185, length=28, rank=rank, world=world, mode="val_sf", use_sf_oov_remap=True)

    loader_kw = dict(batch_size=args.batch_per_gpu, num_workers=args.workers, collate_fn=collate_v3)
    if args.workers > 0:
        loader_kw.update(multiprocessing_context="spawn", prefetch_factor=2, persistent_workers=True)
    loader = DataLoader(Subset(train_set, range(total_micro)), **loader_kw)
    data_iter = iter(loader)

    model = DDP(renderer, device_ids=[local], find_unused_parameters=False) if world > 1 else renderer
    log = (out / "metrics.jsonl").open("a", buffering=1) if rank == 0 else None

    def emit(kind, step, **vals):
        if rank == 0:
            row = {"kind": kind, "step": step, "time": time.time(), **vals}
            line = json.dumps(row)
            print(line, flush=True)
            log.write(line + "\n")

    def save_ckpt(name, step, best_comb, best_sf, save_opt=True):
        if rank == 0:
            payload = {
                "config": config,
                "step": step,
                "best": best_comb,
                "best_sf": best_sf,
                "model": {k: v.detach().cpu() for k, v in unwrap(model).state_dict().items()},
                "ema": ema_state,
            }
            if save_opt:
                payload["optimizer"] = optimizer.state_dict()
            tmp = out / (name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(out / name)
        if world > 1:
            dist.barrier()

    # Step-0 baseline validation
    vn0 = validate_set(unwrap(model), codec, val_norm, device, rank, world, args.val_seed, block_frames=args.block_frames, window_frames=args.window_frames, prefix_t=args.prefix_t, cats_to_track=["core", "auxiliary", "freeplay", "movement", "combat"])
    vs0 = validate_set(unwrap(model), codec, val_sf, device, rank, world, args.val_seed + 500, block_frames=args.block_frames, window_frames=args.window_frames, prefix_t=args.prefix_t, cats_to_track=["superflat_build", "superflat_ctrl", "normal_turn"])
    comb0 = 0.5 * vn0["block_flow"] + 0.5 * vs0["block_flow"]
    emit("validation", 0, combined_flow=comb0, normal=vn0, sf=vs0)
    best_comb, best_sf = comb0, vs0["block_flow"]

    for step in range(1, args.steps + 1):
        t0 = time.monotonic()
        factor = cosine_warmup_factor(step - 1, args.steps, warmup_steps=args.warmup_steps, min_ratio=args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * factor

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(args.grad_accum):
            item = next(data_iter)
            conditions = device_group(item["batch"]["conditions"], device)
            lmask = item["latent_valid_mask"].to(device, non_blocking=True)
            sync_ctx = model.no_sync() if (world > 1 and micro + 1 < args.grad_accum) else contextlib.nullcontext()
            with sync_ctx:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    clean = codec.encode(item["batch"]["rgb"].to(device, non_blocking=True))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = masked_block_causal_loss(
                        model, clean, conditions, lmask,
                        block_frames=args.block_frames, window_frames=args.window_frames,
                        prefix_t=args.prefix_t, noise_cond=0.015, post_evict_weight=args.post_evict_weight,
                    )
                    (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(unwrap(model).parameters(), args.grad_clip).item())
        optimizer.step()

        if rank == 0 and ema_state is not None:
            d = args.ema_decay
            for k, src in unwrap(model).state_dict().items():
                if src.is_floating_point():
                    ema_state[k].mul_(d).add_(src.detach().cpu(), alpha=1.0 - d)
                else:
                    ema_state[k].copy_(src.detach().cpu())

        if step == 1 or step % 25 == 0 or step == args.steps:
            st = torch.tensor([loss_acc], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(st)
                st /= world
            emit("train", step, loss=round(float(st[0]), 5), gn=round(gn, 4), lr_blk=optimizer.param_groups[1]["lr"], dt=round(time.monotonic() - t0, 2))

        if step % args.eval_every == 0 or step == args.steps:
            vn = validate_set(unwrap(model), codec, val_norm, device, rank, world, args.val_seed, block_frames=args.block_frames, window_frames=args.window_frames, prefix_t=args.prefix_t, cats_to_track=["core", "auxiliary", "freeplay", "movement", "combat"])
            vs = validate_set(unwrap(model), codec, val_sf, device, rank, world, args.val_seed + 500, block_frames=args.block_frames, window_frames=args.window_frames, prefix_t=args.prefix_t, cats_to_track=["superflat_build", "superflat_ctrl", "normal_turn"])
            comb = 0.5 * vn["block_flow"] + 0.5 * vs["block_flow"]
            emit("validation", step, combined_flow=comb, normal=vn, sf=vs)
            if comb < best_comb:
                best_comb = comb
                save_ckpt("best.pt", step, best_comb, best_sf, save_opt=False)
            if vs["block_flow"] < best_sf:
                best_sf = vs["block_flow"]
                save_ckpt("best_sf.pt", step, best_comb, best_sf, save_opt=False)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt("checkpoint.pt", step, best_comb, best_sf, save_opt=True)
            if step % (args.save_every * 2) == 0 or step == args.steps:
                save_ckpt(f"step_{step:06d}.pt", step, best_comb, best_sf, save_opt=False)

    if rank == 0:
        write_json(out / "TRAINING_DONE.json", {"status": "done", "steps": args.steps, "best_comb": best_comb, "best_sf": best_sf})
        log.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
