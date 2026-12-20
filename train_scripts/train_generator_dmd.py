#!/usr/bin/env python3
"""Upgraded Stage-2 Streaming Self-Forcing DMD v4.1 (Superflat+Normal, Grad-Accum, Late-Block Weight, Live FVD).

Key upgrades over dmd_v4:
  1. SuperflatSafeBlockVocabulary ({260->217, 381->217}) + mixed miworld_v1_50k + superflat_train_2500 pool.
  2. Multi-microbatch gradient accumulation (`--student-grad-accum 4`, `--fake-grad-accum 2`)
     increasing effective student batch size from 8 -> 24..32 for low-variance DMD updates.
  3. Late-block DMD upweighting (`--late-block-weight 1.4` for blocks past KV24 eviction, block >= 25)
     directly suppressing late-horizon (f160..175) drift.
  4. Dual validation on BOTH frozen val_20 (normal terrain) and val_sf_14 (2 eps x 7 Solaris branches)
     reporting L1, PSNR, Pre/Post-Evict PSNR, tail20 PSNR, sky_bias, and live 16f I3D FVD!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path

import cv2
import fcntl
import numpy as np
import torch
import torch.distributed as dist
from scipy import linalg
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from miworld.models.world_generator.checkpoint import (
    ITEM_REMAP,
    VOCAB_PATH,
    WAN_VAE_PATH,
    assets,
    device_group,
    load_renderer_checkpoint,
    sha256_file,
    write_json,
)

I3D_PATH = assets.root / "checkpoints/metrics/i3d_torchscript.pt"
from miworld.data.generator_dataset import (
    MiWorldV3MixedDataset,
    SuperflatSafeBlockVocabulary,
    collate_v3,
    parse_sf_category_weights,
)
from miworld.models.world_generator.renderer import Renderer, RendererArgs
from miworld.models.world_generator.codec import WanRendererCodec
from miworld.training.renderer_trainer import slice_conditions
from miworld.training.dmd import (
    STABLE_T,
    STEPS,
    _commit_input,
    add_score_noise,
    configure_kv_cache_protocol,
    dmd_direction,
    gt_causal_flow_anchor_loss,
    install_sliding_window_causal_attention,
    make_time_grid,
    prepare_conditions,
    rollout_self_forcing,
    slice_pixel_conditions,
)


def synchronize_gradients(model, world: int, bucket_elements: int = 4 * 1024 * 1024) -> int:
    parameters = [p for p in model.parameters() if p.requires_grad]
    present = torch.tensor([p.grad is not None for p in parameters], device=parameters[0].device, dtype=torch.int32)
    if world > 1:
        dist.all_reduce(present)
    flags = present.tolist()
    bucket, size = [], 0

    def flush():
        if not bucket:
            return
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in bucket])
        if world > 1:
            dist.all_reduce(flat)
            flat.div_(world)
        if not torch.isfinite(flat).all():
            raise FloatingPointError("nonfinite synchronized gradient")
        offset = 0
        for p in bucket:
            if p.grad is None:
                p.grad = torch.empty_like(p)
            p.grad.copy_(flat[offset : offset + p.numel()].view_as(p))
            offset += p.numel()

    for p, flag in zip(parameters, flags):
        if not flag:
            continue
        if bucket and size + p.numel() > bucket_elements:
            flush()
            bucket, size = [], 0
        bucket.append(p)
        size += p.numel()
    flush()
    return sum(bool(x) for x in flags)


def cpu_state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def load_cpu_state_inplace(model, state_cpu: dict[str, torch.Tensor]) -> None:
    for k, dst in model.state_dict().items():
        dst.copy_(state_cpu[k])


@torch.no_grad()
def update_ema_state(model, ema_cpu: dict[str, torch.Tensor], decay: float) -> None:
    for k, src in model.state_dict().items():
        if src.is_floating_point():
            ema_cpu[k].mul_(decay).add_(src.detach().cpu(), alpha=1.0 - decay)
        else:
            ema_cpu[k].copy_(src.detach().cpu())


def backward_all_blocks_1step_weighted(
    model,
    conditions: dict,
    clip: torch.Tensor,
    direction: torch.Tensor,
    trace: dict,
    *,
    dmd_weight: float = 1.0,
    late_block_start: int = 25,
    late_block_weight: float = 1.4,
) -> tuple[float, float]:
    """Exact O(N) all-block 1-step Self-Forcing backward with optional post-eviction upweighting."""
    valid_starts = trace["valid_starts"]
    t_exit = float(trace["t_exit"])
    prefix_t = float(trace["prefix_t"])
    committed = trace["committed"]
    latents_at_exit = trace["latents_at_exit"]

    raw_w = [float(late_block_weight) if blk >= late_block_start else 1.0 for blk in valid_starts]
    w_sum = sum(raw_w)
    norm_w = [w / w_sum for w in raw_w]

    prep = prepare_conditions(model, conditions)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model.eval()
        aligned_ng = model.align_conditions(prep)
        model.clear_cache()
        model.init_kv_cache(len(clip), dtype=clip.dtype)
        model.set_kv_cache_start(0)
        _commit_input(model, committed[0], aligned_ng, 0, stable_t=prefix_t)

    total_dmd_loss = 0.0
    max_replay_error = 0.0
    try:
        for idx_b, block in enumerate(valid_starts):
            x_in = latents_at_exit[idx_b]
            t_tensor = torch.full(x_in.shape[:2], t_exit, device=x_in.device, dtype=torch.float32)

            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                aligned_g = model.align_conditions(prep)
                encoded_b = model.encode_conditions(
                    slice_conditions(aligned_g, block, block + model.cfg.block_frames),
                    temporal_aligned=True,
                )
                v_pred = model.core(
                    x_in, t_tensor, encoded_b, global_start_idx=block, cache_write=False,
                )
            gen_b = x_in.float() - t_exit * v_pred.float()
            expected_b = clip[:, block : block + model.cfg.block_frames]
            err_b = float((gen_b.detach().to(clip.dtype) - expected_b).abs().max().item())
            if err_b > max_replay_error:
                max_replay_error = err_b
            if err_b > 2e-3:
                raise RuntimeError(f"all-block replay mismatch at block {block}: err={err_b:.6e}")

            dir_b = direction[:, block - 1 : block - 1 + model.cfg.block_frames]
            target_b = (gen_b.detach() - dir_b).detach()
            raw_loss_b = 0.5 * F.mse_loss(gen_b, target_b)
            scaled_loss_b = raw_loss_b * (float(dmd_weight) * norm_w[idx_b])
            scaled_loss_b.backward()
            total_dmd_loss += float(raw_loss_b.detach().item()) * norm_w[idx_b]
            del aligned_g, encoded_b, v_pred, gen_b, target_b, raw_loss_b, scaled_loss_b

            if idx_b + 1 < len(valid_starts):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    model.eval()
                    _commit_input(model, committed[idx_b + 1], aligned_ng, block, stable_t=STABLE_T)
    finally:
        model.clear_cache()

    return total_dmd_loss, max_replay_error


def load_models(
    device: torch.device,
    *,
    student_path: Path,
    teacher_path: Path,
    cache_frames: int,
    sink_size: int,
    base_ckpt: Path | None = None,
    wan_vae_path: Path = WAN_VAE_PATH,
):
    student, s_meta = load_renderer_checkpoint(
        student_path,
        base_ckpt=base_ckpt,
        overrides={
            "gradient_checkpointing": True,
            "cache_frames": cache_frames,
            "block_frames": 2,
            "persist_protocol": False,
            "bidirectional_attention": False,
        },
    )
    student.requires_grad_(True).to(device)

    teacher, t_meta = load_renderer_checkpoint(
        teacher_path,
        base_ckpt=base_ckpt,
        overrides={
            "bidirectional_attention": True,
            "persist_protocol": False,
        },
    )
    fake = Renderer(teacher.cfg)
    fake.load_state_dict(teacher.state_dict(), strict=True)
    teacher.eval().requires_grad_(False).to(device)
    fake.requires_grad_(True).to(device)

    codec = WanRendererCodec(str(wan_vae_path)).eval().requires_grad_(False).to(device)
    return student, teacher, fake, codec, {
        "student_step": s_meta["parent_step"],
        "teacher_step": t_meta["parent_step"],
        "student_format": s_meta["checkpoint_format"],
        "teacher_format": t_meta["checkpoint_format"],
    }


def calc_fvd_np(real: np.ndarray, fake: np.ndarray) -> float:
    mu_r, mu_f = real.mean(0), fake.mean(0)
    sig_r = np.cov(real, rowvar=False)
    sig_f = np.cov(fake, rowvar=False)
    diff = mu_r - mu_f
    covmean = linalg.sqrtm(sig_r @ sig_f)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig_r + sig_f - 2.0 * covmean))


@torch.no_grad()
def validate_rollout(
    student,
    codec,
    i3d,
    val_set,
    indices_all: list[int],
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    *,
    sampler: str,
    time_shift: float,
    prefix_t: float,
    compute_fvd: bool = True,
):
    saved_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(device),
    )
    student.eval()
    my_idx = [indices_all[i] for i in range(rank, len(indices_all), world)]
    tot_l1, tot_psnr, tot_pre, tot_post, tot_tail, tot_sky, n_post, n_tail = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    local_r16, local_f16 = [], []

    try:
        for idx in my_idx:
            item = collate_v3([val_set[idx]])
            vl = int(item["valid_latents"][0].item())
            num_blocks = max(1, (vl - 1) // 2)
            active_latents = 1 + 2 * num_blocks
            ap = 1 + (active_latents - 1) * 4
            conditions = device_group(slice_pixel_conditions(item["batch"]["conditions"], ap, 185), device)
            truth = item["batch"]["rgb"][:, :ap].to(device, non_blocking=True)

            torch.manual_seed(seed + idx * 97)
            torch.cuda.manual_seed(seed + idx * 97)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prefix = codec.encode(truth[:, :1])
                clip, _ = rollout_self_forcing(
                    student, prefix, conditions,
                    steps=STEPS, exit_idx=STEPS - 1,
                    sampler=sampler, time_shift=time_shift,
                    prefix_t=prefix_t, save_for_backward=False,
                )
                pred = codec.decode(clip).float()
            student.clear_cache()

            pred_t = pred[0, :ap].clamp(0, 1)
            truth_t = truth[0, :ap].clamp(0, 1)
            err = pred_t[1:] - truth_t[1:]
            tot_l1 += float(err.abs().mean())
            tot_psnr += float(-10.0 * np.log10(float(err.square().mean().clamp_min(1e-12))))
            pre_end = min(97, ap)
            tot_pre += float(-10.0 * np.log10(float((pred_t[1:pre_end] - truth_t[1:pre_end]).square().mean().clamp_min(1e-12))))
            if ap > 97:
                tot_post += float(-10.0 * np.log10(float((pred_t[97:] - truth_t[97:]).square().mean().clamp_min(1e-12))))
                n_post += 1.0
            if ap > 165:
                tot_tail += float(-10.0 * np.log10(float((pred_t[165:] - truth_t[165:]).square().mean().clamp_min(1e-12))))
                n_tail += 1.0
            sky_h = max(1, pred_t.shape[2] // 4)
            tot_sky += float((pred_t[1:, :, :sky_h] - truth_t[1:, :, :sky_h]).mean())

            if compute_fvd and i3d is not None and ap >= 16:
                r_clips = [truth_t[s:s + 16] for s in range(0, ap - 16 + 1, 16)]
                f_clips = [pred_t[s:s + 16] for s in range(0, ap - 16 + 1, 16)]
                xr = (torch.stack(r_clips, 0) * 255.0).permute(0, 2, 1, 3, 4).contiguous()
                xf = (torch.stack(f_clips, 0) * 255.0).permute(0, 2, 1, 3, 4).contiguous()
                local_r16.append(i3d(xr, rescale=True, resize=True, return_features=True).float().cpu().numpy())
                local_f16.append(i3d(xf, rescale=True, resize=True, return_features=True).float().cpu().numpy())

            del pred, pred_t, truth, truth_t, clip, conditions, item
    finally:
        random.setstate(saved_rng[0])
        np.random.set_state(saved_rng[1])
        torch.set_rng_state(saved_rng[2])
        torch.cuda.set_rng_state(saved_rng[3], device)

    vec = torch.tensor([tot_l1, tot_psnr, tot_pre, tot_post, tot_tail, tot_sky, float(len(my_idx)), n_post, n_tail], device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(vec)
    v = vec.tolist()
    n = max(1.0, v[6])
    res = {
        "l1": round(v[0] / n, 5),
        "psnr": round(v[1] / n, 3),
        "pre_psnr": round(v[2] / n, 3),
        "post_psnr": round(v[3] / max(1.0, v[7]), 3) if v[7] > 0 else None,
        "tail20_psnr": round(v[4] / max(1.0, v[8]), 3) if v[8] > 0 else None,
        "sky_bias": round(v[5] / n, 5),
        "n": int(round(v[6])),
    }

    if compute_fvd and i3d is not None:
        r_arr = np.concatenate(local_r16, 0) if local_r16 else np.zeros((0, 400), dtype=np.float32)
        f_arr = np.concatenate(local_f16, 0) if local_f16 else np.zeros((0, 400), dtype=np.float32)
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, (r_arr, f_arr))
            bcast = [None, 0]
            if rank == 0:
                R = np.concatenate([g[0] for g in gathered if len(g[0]) > 0], 0)
                Fm = np.concatenate([g[1] for g in gathered if len(g[1]) > 0], 0)
                bcast[0] = round(calc_fvd_np(R, Fm), 2) if len(R) >= 16 else None
                bcast[1] = int(len(R))
            dist.broadcast_object_list(bcast, src=0)
            res["fvd_16"] = bcast[0]
            res["fvd_16_n"] = bcast[1]
        else:
            res["fvd_16"] = round(calc_fvd_np(r_arr, f_arr), 2) if len(r_arr) >= 16 else None
            res["fvd_16_n"] = int(len(r_arr))
    student.train()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--student-ckpt", type=Path, required=True)
    p.add_argument("--teacher-ckpt", type=Path, required=True)
    p.add_argument("--base-ckpt", type=Path, default=None, help="Optional base renderer checkpoint when loading a partial m3_patch teacher")
    p.add_argument("--vocabulary", type=Path, default=None, help="Block vocabulary JSON (defaults to MIWORLD_ROOT vocab)")
    p.add_argument("--wan-vae", type=Path, default=None, help="Wan2.1 VAE checkpoint path (defaults to MIWORLD_ROOT wan_vae)")
    p.add_argument("--i3d-path", type=Path, default=None, help="Optional TorchScript I3D path for live FVD validation")
    p.add_argument("--cache-frames", type=int, default=24)
    p.add_argument("--sink-size", type=int, default=0)
    p.add_argument("--sampler", default="stoch_sf")
    p.add_argument("--time-shift", type=float, default=5.0)
    p.add_argument("--min-exit-idx", type=int, default=0)
    p.add_argument("--prefix-t", type=float, default=0.1)
    p.add_argument("--generator-steps", type=int, default=350)
    p.add_argument("--fake-ratio", type=int, default=5)
    p.add_argument("--fake-warmup-iters", type=int, default=50)
    p.add_argument("--student-grad-accum", type=int, default=4)
    p.add_argument("--fake-grad-accum", type=int, default=2)
    p.add_argument("--late-block-start", type=int, default=25)
    p.add_argument("--late-block-weight", type=float, default=1.4)
    p.add_argument("--student-lr", type=float, default=5e-7)
    p.add_argument("--fake-lr", type=float, default=1e-6)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--flow-reg-weight", type=float, default=0.08)
    p.add_argument("--ema-decay", type=float, default=0.97)
    p.add_argument("--ema-start-step", type=int, default=10)
    p.add_argument("--category-weights", default=None)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--memory-fraction", type=float, default=0.90)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261213)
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
        dist.init_process_group("nccl", timeout=timedelta(minutes=45))

    kv_proto = configure_kv_cache_protocol(sink_size=args.sink_size)
    install_sliding_window_causal_attention(window_frames=args.cache_frames, sink_size=args.sink_size)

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
    i3d_path = args.i3d_path or I3D_PATH
    student, teacher, fake, codec, meta = load_models(
        device, student_path=args.student_ckpt, teacher_path=args.teacher_ckpt,
        cache_frames=args.cache_frames, sink_size=args.sink_size,
        base_ckpt=args.base_ckpt, wan_vae_path=wan_vae_path,
    )
    i3d = torch.jit.load(str(i3d_path), map_location=device).eval() if i3d_path.is_file() else None
    student_ema_cpu = cpu_state(student)

    student_opt = torch.optim.AdamW(student.parameters(), lr=args.student_lr, betas=(0.0, 0.999), weight_decay=0.01)
    fake_opt = torch.optim.AdamW(fake.parameters(), lr=args.fake_lr, betas=(0.0, 0.999), weight_decay=0.01)

    manifest_data = json.loads(args.manifest.read_text())
    eff_cat_weights = parse_sf_category_weights(args.category_weights, manifest_data["category_weights"])
    print(f"[rank={rank}] LOADED dmd_v4_1_sf student={args.student_ckpt.name}@step{meta['student_step']} teacher={args.teacher_ckpt.name}@step{meta['teacher_step']} s_gb={world*args.student_grad_accum} f_gb={world*args.fake_grad_accum}", flush=True)

    config = {
        "schema": "m3-dmd-v4.1-kv24-nosink-sf",
        "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "world_size": world,
        "student_effective_batch": world * args.student_grad_accum,
        "fake_effective_batch": world * args.fake_grad_accum,
        "kv_protocol": kv_proto,
        "student_args": asdict(student.cfg),
        "teacher_args": asdict(teacher.cfg),
        "meta": meta,
        "oov_raw_remap": SuperflatSafeBlockVocabulary.RAW_REMAP,
        "effective_category_weights": eff_cat_weights,
        "counts": manifest_data["counts"],
    }
    if rank == 0:
        write_json(out / "config.json", config)

    cycle_len = args.fake_ratio + 1
    total_outer_iters = args.fake_warmup_iters + args.generator_steps * cycle_len
    total_micro = (
        args.fake_warmup_iters * args.fake_grad_accum
        + args.generator_steps * (args.fake_ratio * args.fake_grad_accum + args.student_grad_accum)
    )
    train_set = MiWorldV3MixedDataset(
        args.manifest, vocab_path, pixel_frames=185, length=total_micro,
        rank=rank, world=world, seed=args.seed + 303, mode="train", use_sf_oov_remap=True,
    )
    train_set.cat_weights = [float(eff_cat_weights[c]) for c in train_set.categories]
    val_norm = MiWorldV3MixedDataset(args.manifest, vocab_path, pixel_frames=185, length=80, rank=rank, world=world, mode="val_normal", use_sf_oov_remap=True)
    val_sf = MiWorldV3MixedDataset(args.manifest, vocab_path, pixel_frames=185, length=28, rank=rank, world=world, mode="val_sf", use_sf_oov_remap=True)
    val_norm_ids = list(range(20))
    val_sf_ids = list(range(min(28, len(val_sf))))

    loader_kw = dict(batch_size=1, num_workers=args.workers, collate_fn=collate_v3)
    if args.workers > 0:
        loader_kw.update(multiprocessing_context="spawn", prefetch_factor=2, persistent_workers=True)
    loader = DataLoader(Subset(train_set, range(total_micro)), **loader_kw)
    data_iter = iter(loader)
    log = (out / "metrics.jsonl").open("a", buffering=1) if rank == 0 else None

    iteration, generator_step = 0, 0
    best_comb_l1 = float("inf")
    best_sf_fvd = float("inf")
    best_ema_l1 = float("inf")

    def emit(kind, **vals):
        if rank == 0:
            row = {"kind": kind, "iteration": iteration, "generator_step": generator_step, "time": time.time(), **vals}
            line = json.dumps(row)
            print(line, flush=True)
            log.write(line + "\n")

    def save(name, *, weights_cpu=None, weights_source="raw", save_opt=True):
        if rank == 0:
            payload = {
                "config": config,
                "student_args": asdict(student.cfg),
                "iteration": iteration,
                "generator_step": generator_step,
                "weights_source": weights_source,
                "best_comb_l1": best_comb_l1,
                "best_sf_fvd": best_sf_fvd,
                "student": weights_cpu if weights_cpu is not None else cpu_state(student),
            }
            if save_opt:
                payload["student_ema"] = student_ema_cpu
                payload["fake_score"] = cpu_state(fake)
                payload["student_optimizer"] = student_opt.state_dict()
                payload["fake_optimizer"] = fake_opt.state_dict()
            tmp = out / (name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(out / name)
        if world > 1:
            dist.barrier()

    def run_dual_val(tag: str):
        vn = validate_rollout(student, codec, i3d, val_norm, val_norm_ids, device, rank, world, 20261201, sampler=args.sampler, time_shift=args.time_shift, prefix_t=args.prefix_t)
        vs = validate_rollout(student, codec, i3d, val_sf, val_sf_ids, device, rank, world, 20261213, sampler=args.sampler, time_shift=args.time_shift, prefix_t=args.prefix_t)
        comb_l1 = 0.5 * vn["l1"] + 0.5 * vs["l1"]
        if world > 1:
            sync_vals = [comb_l1, vs.get("fvd_16")]
            dist.broadcast_object_list(sync_vals, src=0)
            comb_l1 = float(sync_vals[0])
            vs["fvd_16"] = sync_vals[1]
        emit(f"validation_{tag}", comb_l1=round(comb_l1, 5), normal=vn, sf=vs)
        return comb_l1, vn, vs

    comb0, vn0, vs0 = run_dual_val("raw")
    best_comb_l1 = comb0
    if vs0.get("fvd_16") is not None:
        best_sf_fvd = float(vs0["fvd_16"])

    exit_rng = random.Random(args.seed + 777)

    for outer in range(1, total_outer_iters + 1):
        iteration = outer
        t0 = time.monotonic()
        in_warmup = outer <= args.fake_warmup_iters
        update_student = (not in_warmup) and ((outer - args.fake_warmup_iters) % cycle_len == 0)

        if not update_student:
            fake.train()
            fake_opt.zero_grad(set_to_none=True)
            fl_acc = 0.0
            for m in range(args.fake_grad_accum):
                item = next(data_iter)
                vl = int(item["valid_latents"][0].item())
                active_latents = 1 + 2 * max(1, (vl - 1) // 2)
                ap = 1 + (active_latents - 1) * 4
                eidx = exit_rng.randint(args.min_exit_idx, STEPS - 1) if rank == 0 else 0
                te = torch.tensor([eidx], device=device, dtype=torch.int64)
                if world > 1:
                    dist.broadcast(te, src=0)
                eidx = int(te.item())

                conditions = device_group(slice_pixel_conditions(item["batch"]["conditions"], ap, 185), device)
                rgb_active = item["batch"]["rgb"][:, :ap].to(device, non_blocking=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    prefix = codec.encode(rgb_active[:, :1])
                    clip, _ = rollout_self_forcing(
                        student, prefix, conditions, steps=STEPS, exit_idx=eidx,
                        sampler=args.sampler, time_shift=args.time_shift, prefix_t=args.prefix_t, save_for_backward=False,
                    )
                noisy, score_time, target_v = add_score_noise(clip)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fake_v = fake(noisy, score_time, prepare_conditions(fake, conditions))
                    fl = F.mse_loss(fake_v[:, 1:].float(), target_v[:, 1:].float())
                (fl / args.fake_grad_accum).backward()
                fl_acc += float(fl.detach()) / args.fake_grad_accum
                del noisy, score_time, target_v, fake_v, fl, clip, prefix, rgb_active, conditions, item

            synchronize_gradients(fake, world)
            fgn = float(torch.nn.utils.clip_grad_norm_(fake.parameters(), args.grad_clip, error_if_nonfinite=True))
            fake_opt.step()
            fake_opt.zero_grad(set_to_none=True)
            if outer == 1 or outer % 15 == 0:
                emit("train_critic", fake_loss=round(fl_acc, 5), fake_gn=round(fgn, 4), dt=round(time.monotonic() - t0, 2))
        else:
            student_opt.zero_grad(set_to_none=True)
            dmd_acc, reg_acc, max_rep = 0.0, 0.0, 0.0
            for m in range(args.student_grad_accum):
                item = next(data_iter)
                vl = int(item["valid_latents"][0].item())
                active_latents = 1 + 2 * max(1, (vl - 1) // 2)
                ap = 1 + (active_latents - 1) * 4
                eidx = exit_rng.randint(args.min_exit_idx, STEPS - 1) if rank == 0 else 0
                te = torch.tensor([eidx], device=device, dtype=torch.int64)
                if world > 1:
                    dist.broadcast(te, src=0)
                eidx = int(te.item())

                conditions = device_group(slice_pixel_conditions(item["batch"]["conditions"], ap, 185), device)
                rgb_active = item["batch"]["rgb"][:, :ap].to(device, non_blocking=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    prefix = codec.encode(rgb_active[:, :1])
                    clip, trace = rollout_self_forcing(
                        student, prefix, conditions, steps=STEPS, exit_idx=eidx,
                        sampler=args.sampler, time_shift=args.time_shift, prefix_t=args.prefix_t, save_for_backward=True,
                    )
                    direction, _ = dmd_direction(teacher, fake, clip, conditions)

                dl, rep = backward_all_blocks_1step_weighted(
                    student, conditions, clip, direction, trace,
                    dmd_weight=1.0 / args.student_grad_accum,
                    late_block_start=args.late_block_start,
                    late_block_weight=args.late_block_weight,
                )
                dmd_acc += dl / args.student_grad_accum
                max_rep = max(max_rep, rep)

                if args.flow_reg_weight > 0.0:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        clean_gt = codec.encode(rgb_active)
                    freg = gt_causal_flow_anchor_loss(student, clean_gt, conditions, prefix_t=args.prefix_t, noise_cond=0.015)
                    ((args.flow_reg_weight / args.student_grad_accum) * freg).backward()
                    reg_acc += float(freg.detach()) / args.student_grad_accum
                    del clean_gt, freg
                del direction, trace, clip, prefix, rgb_active, conditions, item

            synchronize_gradients(student, world)
            sgn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip, error_if_nonfinite=True))
            student_opt.step()
            student_opt.zero_grad(set_to_none=True)
            student.clear_cache()
            generator_step += 1

            ema_beta = 0.0 if generator_step < args.ema_start_step else args.ema_decay
            update_ema_state(student, student_ema_cpu, ema_beta)
            emit("train_student", dmd_loss=round(dmd_acc, 5), flow_reg=round(reg_acc, 5), stud_gn=round(sgn, 4), max_rep=max_rep, dt=round(time.monotonic() - t0, 2))

            if args.eval_every and (generator_step % args.eval_every == 0 or generator_step == args.generator_steps):
                comb_r, vn_r, vs_r = run_dual_val("raw")
                if comb_r < best_comb_l1:
                    best_comb_l1 = comb_r
                    save("best.pt", weights_source="raw", save_opt=False)
                if vs_r.get("fvd_16") is not None and float(vs_r["fvd_16"]) < best_sf_fvd:
                    best_sf_fvd = float(vs_r["fvd_16"])
                    save("best_sf_fvd.pt", weights_source="raw", save_opt=False)

                if generator_step >= args.ema_start_step:
                    raw_b = cpu_state(student)
                    load_cpu_state_inplace(student, student_ema_cpu)
                    comb_e, vn_e, vs_e = run_dual_val("ema")
                    load_cpu_state_inplace(student, raw_b)
                    del raw_b
                    if comb_e < best_ema_l1:
                        best_ema_l1 = comb_e
                        save("best_ema.pt", weights_cpu=student_ema_cpu, weights_source="ema", save_opt=False)
                    if comb_e < best_comb_l1:
                        best_comb_l1 = comb_e
                        save("best.pt", weights_cpu=student_ema_cpu, weights_source="ema", save_opt=False)
                    if vs_e.get("fvd_16") is not None and float(vs_e["fvd_16"]) < best_sf_fvd:
                        best_sf_fvd = float(vs_e["fvd_16"])
                        save("best_sf_fvd.pt", weights_cpu=student_ema_cpu, weights_source="ema", save_opt=False)

            if generator_step == 1 or generator_step % args.save_every == 0 or generator_step == args.generator_steps:
                save("checkpoint.pt", weights_source="raw", save_opt=True)
                if generator_step % 50 == 0 or generator_step == args.generator_steps:
                    save(f"step_{generator_step:06d}.pt", weights_source="raw", save_opt=False)

    if rank == 0:
        write_json(out / "TRAINING_DONE.json", {
            "status": "done", "generator_step": generator_step,
            "best_comb_l1": best_comb_l1, "best_sf_fvd": best_sf_fvd, "best_ema_l1": best_ema_l1,
        })
        log.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
