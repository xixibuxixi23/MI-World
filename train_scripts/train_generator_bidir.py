#!/usr/bin/env python3
"""Bidirectional World Generator teacher training (189f / 48 latents).

Supports training from scratch (default when ``--parent-ckpt`` is omitted) or
warm-starting from an existing renderer checkpoint, using
SuperflatSafeBlockVocabulary ({260->217, 381->217}) and dual validation on
normal and superflat scenes.
"""
from __future__ import annotations

import argparse
import contextlib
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
    sha256_file,
    write_json,
)
from miworld.data.generator_dataset import (
    SF_CATEGORIES,
    MiWorldV3MixedDataset,
    SuperflatSafeBlockVocabulary,
    collate_v3,
    parse_sf_category_weights,
)
from miworld.models.world_generator.renderer import Renderer, RendererArgs
from miworld.models.world_generator.codec import WanRendererCodec
from miworld.training.renderer_trainer import renderer_flow_loss


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def full_state_cpu(model):
    return {k: v.detach().cpu() for k, v in unwrap(model).state_dict().items()}


def load_bidir_warmstart(
    parent_path: Path | None,
    expected_step: int,
    device: torch.device,
    *,
    base_ckpt: Path | None = None,
    wan_vae_path: Path = WAN_VAE_PATH,
):
    renderer, meta = load_renderer_checkpoint(
        parent_path,
        base_ckpt=base_ckpt,
        expected_step=expected_step if parent_path is not None else 0,
        overrides={
            "context_frames": 48,
            "cache_frames": 47,
            "block_frames": 47,
            "bidirectional_attention": True,
            "persist_protocol": False,
            "clip_noise_time_shift": 5.0,
            "gradient_checkpointing": True,
        },
    )
    renderer.requires_grad_(True).to(device)
    names = [n for n, p in renderer.named_parameters() if p.requires_grad]
    codec = WanRendererCodec(str(wan_vae_path)).to(device).eval().requires_grad_(False)
    meta["parent_best_m3_flow"] = meta.get("parent_best", float("nan"))
    return renderer, codec, names, meta


def masked_bidir_loss(renderer, clean, conditions, latent_valid_mask, *, generator=None):
    b, t, c, h, w = clean.shape
    if t != 48:
        raise ValueError(f"Expected 48 latents, got {t}")
    weight = latent_valid_mask[:, :, None, None, None].to(clean.device, dtype=torch.float32).expand(b, t, 1, h, w)
    loss, clean_pred = renderer_flow_loss(
        renderer,
        clean,
        conditions,
        region_weight=weight,
        generator=generator,
        reference_latents=1,
        time_distribution="uniform",
        sigma_min=0.0,
        return_clean_prediction=True,
    )
    fut_mask = latent_valid_mask[:, 1:, None, None, None].to(clean.device, dtype=torch.float32)
    sq = (clean_pred[:, 1:].float() - clean[:, 1:].float()).square() * fut_mask
    denom = (fut_mask.sum() * c * h * w).clamp_min(1.0)
    denoised_mse = sq.sum() / denom
    return loss, denoised_mse


@torch.no_grad()
def validate_set(renderer, codec, val_set, device, rank, world, seed, cats_to_track):
    renderer.eval()
    indices = list(range(rank, len(val_set), world))
    total_flow, total_mse = 0.0, 0.0
    cat_flow = {c: [0.0, 0.0] for c in cats_to_track}

    for idx in indices:
        item = collate_v3([val_set[idx]])
        conditions = device_group(item["batch"]["conditions"], device)
        lmask = item["latent_valid_mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            clean = codec.encode(item["batch"]["rgb"].to(device, non_blocking=True))
            gen = torch.Generator(device=device).manual_seed(seed + idx * 31)
            loss, mse = masked_bidir_loss(renderer, clean, conditions, lmask, generator=gen)
        lv, mv = float(loss.item()), float(mse.item())
        total_flow += lv
        total_mse += mv
        cat = item["metadata"][0]["category"]
        if cat in cat_flow:
            cat_flow[cat][0] += lv
            cat_flow[cat][1] += 1.0

    flat = [total_flow, total_mse, float(len(indices))]
    for c in cats_to_track:
        flat.extend(cat_flow[c])
    vec = torch.tensor(flat, device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(vec)
    v = vec.tolist()
    n = max(1.0, v[2])
    out = {
        "m3_flow": v[0] / n,
        "denoised_latent_mse": v[1] / n,
        "samples": int(round(v[2])),
    }
    for ci, c in enumerate(cats_to_track):
        bi = 3 + ci * 2
        if v[bi + 1] > 0:
            out[f"cat_{c}"] = v[bi] / v[bi + 1]
    renderer.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--parent-ckpt", type=Path, default=None, help="Optional parent checkpoint (model/student/m3_patch); omit to train from scratch")
    p.add_argument("--base-ckpt", type=Path, default=None, help="Optional base renderer checkpoint when warm-starting from a partial m3_patch")
    p.add_argument("--vocabulary", type=Path, default=None, help="Block vocabulary JSON (defaults to MIWORLD_ROOT vocab)")
    p.add_argument("--wan-vae", type=Path, default=None, help="Wan2.1 VAE checkpoint path (defaults to MIWORLD_ROOT wan_vae)")
    p.add_argument("--expected-parent-step", type=int, default=0)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--batch-per-gpu", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--blocks-lr", type=float, default=4e-6)
    p.add_argument("--non-blocks-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=0.25)
    p.add_argument("--category-weights", default=None)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--val-seed", type=int, default=20261130)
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
    renderer, codec, m3_names, parent_meta = load_bidir_warmstart(
        args.parent_ckpt, args.expected_parent_step, device,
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
    print(f"[rank={rank}] LOADED bidir_v3_sf parent={parent_label}@step{parent_meta['parent_step']} fmt={parent_meta['checkpoint_format']} opt_states=0 oov_remap={SuperflatSafeBlockVocabulary.RAW_REMAP}", flush=True)

    config = {
        "schema": "m3-gt-bidir189-miworld-v3-sf",
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "world_size": world,
        "batch_per_gpu": args.batch_per_gpu,
        "gradient_accumulation": args.grad_accum,
        "global_batch": world * args.batch_per_gpu * args.grad_accum,
        "pixel_frames": 189,
        "latent_frames": 48,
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
        print(json.dumps({"kind": "init", "global_batch": config["global_batch"], "steps": args.steps, "counts": manifest_data["counts"], "weights": eff_cat_weights}), flush=True)

    total_micro = args.steps * args.grad_accum * args.batch_per_gpu
    train_set = MiWorldV3MixedDataset(
        args.manifest, vocab_path, pixel_frames=189, length=total_micro,
        rank=rank, world=world, seed=args.seed + 101, mode="train", use_sf_oov_remap=True,
    )
    train_set.cat_weights = [float(eff_cat_weights[c]) for c in train_set.categories]
    val_norm = MiWorldV3MixedDataset(args.manifest, vocab_path, pixel_frames=189, length=80, rank=rank, world=world, mode="val_normal", use_sf_oov_remap=True)
    val_sf = MiWorldV3MixedDataset(args.manifest, vocab_path, pixel_frames=189, length=28, rank=rank, world=world, mode="val_sf", use_sf_oov_remap=True)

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

    def save_ckpt(name, step, best_comb, best_norm, best_sf, save_opt=True):
        if rank == 0:
            payload = {
                "config": config,
                "step": step,
                "best": best_comb,
                "best_normal": best_norm,
                "best_sf": best_sf,
                "model": full_state_cpu(model),
            }
            if save_opt:
                payload["optimizer"] = optimizer.state_dict()
            tmp = out / (name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(out / name)
        if world > 1:
            dist.barrier()

    # Step-0 baseline validation
    vn0 = validate_set(unwrap(model), codec, val_norm, device, rank, world, args.val_seed, ["core", "auxiliary", "freeplay", "movement", "combat"])
    vs0 = validate_set(unwrap(model), codec, val_sf, device, rank, world, args.val_seed + 500, ["superflat_build", "superflat_ctrl", "normal_turn"])
    comb0 = 0.5 * vn0["m3_flow"] + 0.5 * vs0["m3_flow"]
    emit("validation", 0, combined_flow=comb0, normal=vn0, sf=vs0)
    best_comb, best_norm, best_sf = comb0, vn0["m3_flow"], vs0["m3_flow"]
    save_ckpt("step0_baseline.pt", 0, best_comb, best_norm, best_sf, save_opt=False)

    for step in range(1, args.steps + 1):
        t0 = time.monotonic()
        factor = cosine_warmup_factor(step - 1, args.steps, warmup_steps=args.warmup_steps, min_ratio=args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * factor

        optimizer.zero_grad(set_to_none=True)
        loss_acc, mse_acc = 0.0, 0.0
        for micro in range(args.grad_accum):
            item = next(data_iter)
            conditions = device_group(item["batch"]["conditions"], device)
            lmask = item["latent_valid_mask"].to(device, non_blocking=True)
            sync_ctx = model.no_sync() if (world > 1 and micro + 1 < args.grad_accum) else contextlib.nullcontext()
            with sync_ctx:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    clean = codec.encode(item["batch"]["rgb"].to(device, non_blocking=True))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, mse = masked_bidir_loss(model, clean, conditions, lmask)
                    (loss / args.grad_accum).backward()
            loss_acc += float(loss.item()) / args.grad_accum
            mse_acc += float(mse.item()) / args.grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(unwrap(model).parameters(), args.grad_clip).item())
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            stats = torch.tensor([loss_acc, mse_acc], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(stats)
                stats /= world
            emit("train", step, loss=round(float(stats[0]), 5), mse=round(float(stats[1]), 5), gn=round(gn, 4), lr_blk=optimizer.param_groups[1]["lr"], dt=round(time.monotonic() - t0, 2))

        if step % args.eval_every == 0 or step == args.steps:
            vn = validate_set(unwrap(model), codec, val_norm, device, rank, world, args.val_seed, ["core", "auxiliary", "freeplay", "movement", "combat"])
            vs = validate_set(unwrap(model), codec, val_sf, device, rank, world, args.val_seed + 500, ["superflat_build", "superflat_ctrl", "normal_turn"])
            comb = 0.5 * vn["m3_flow"] + 0.5 * vs["m3_flow"]
            emit("validation", step, combined_flow=comb, normal=vn, sf=vs)
            if comb < best_comb:
                best_comb = comb
                save_ckpt("best.pt", step, best_comb, best_norm, best_sf, save_opt=False)
            if vs["m3_flow"] < best_sf:
                best_sf = vs["m3_flow"]
                save_ckpt("best_sf.pt", step, best_comb, best_norm, best_sf, save_opt=False)
            if vn["m3_flow"] < best_norm:
                best_norm = vn["m3_flow"]
                save_ckpt("best_normal.pt", step, best_comb, best_norm, best_sf, save_opt=False)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt("checkpoint.pt", step, best_comb, best_norm, best_sf, save_opt=True)
            if step % (args.save_every * 2) == 0 or step == args.steps:
                save_ckpt(f"step_{step:06d}.pt", step, best_comb, best_norm, best_sf, save_opt=False)

    if rank == 0:
        write_json(out / "TRAINING_DONE.json", {"status": "done", "steps": args.steps, "best_comb": best_comb, "best_normal": best_norm, "best_sf": best_sf})
        log.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
