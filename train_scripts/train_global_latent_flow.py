#!/usr/bin/env python3
"""Phase 2: Train Unified Stage 2 Conditioned 3D Latent Rectified Flow DiT on 8xH20.

Reuses the EXACT Stage2CompletionDataset mask mixture & frozen Stage-1 skeleton cache (50% visible shell,
35% frontier slab/corner/L-shape, 15% hybrid) + 8-way Z-axis dihedral augmentation!
Key features:
  - Frozen calibrated Phase 1 VoxelVAE3D (48^3 <-> 12^3, 32 channels)
  - Logit-normal timestep sampling (Flux/SD3 standard) + Rectified Flow v-prediction
  - Unknown-region focused weighting (1.0 on cells touching K=0, 0.25 on fully-locked K=1 cells)
  - 8% unconditional dropout enabling CFG sampling at inference (cfg_scale=1.0..2.0)
  - EMA weights (decay=0.999) evaluated every eval_every steps on EXACT train_stage2.py val_id metrics!
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from miworld.data.fill_dataset import Stage2CompletionDataset  # noqa: E402
from miworld.models.global_writer.latent_flow import GlobalLatentFlowArgs, GlobalLatentFlow  # noqa: E402
from miworld.models.global_writer.vae3d import VoxelVAE3D, VoxelVAE3DArgs  # noqa: E402


class AugmentedStage2Dataset(Dataset):
    """Wraps exact Stage2CompletionDataset with 8-way Z-axis dihedral augmentation on train."""

    def __init__(self, base: Stage2CompletionDataset, augment: bool = True):
        self.base = base
        self.augment = bool(augment)
        self.vocab = base.vocab

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.base[idx]
        if not self.augment:
            return item
        k_rot = random.randint(0, 3)
        do_flip = random.random() < 0.5
        if k_rot == 0 and not do_flip:
            return item
        out = {}
        for k, v in item.items():
            t = v
            if k_rot > 0:
                t = torch.rot90(t, k=k_rot, dims=(0, 1))
            if do_flip:
                t = torch.flip(t, dims=(0,))
            out[k] = t.contiguous()
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for pe, pm in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)
    for be, bm in zip(ema_model.buffers(), model.buffers()):
        be.data.copy_(bm.data)


@torch.no_grad()
def evaluate_latent_flow(
    flow_model: GlobalLatentFlow,
    vae: VoxelVAE3D,
    val_loader: DataLoader,
    device: torch.device,
    air_class: int,
    world: int,
    sample_steps: int = 24,
    cfg_scale: float = 1.5,
) -> dict[str, float]:
    """Exact parity evaluation with train_stage2.py on val_id (plus flow MSE loss)."""
    flow_model.eval()
    keys = [
        "val_flow_mse",
        "sample_exact_acc",
        "sample_shell_acc",
        "sample_occ_f1",
        "sample_above_occ_f1",
        "lock_preserved",
    ]
    acc = torch.zeros(len(keys) + 1, dtype=torch.float64, device=device)

    for b_idx, batch in enumerate(val_loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        gt = batch["gt_voxels"]
        gt_val = batch["gt_valid"].bool()
        locked = batch["k_lock_surf"].bool() | batch["k_lock_free"].bool()
        locked_vals = torch.where(batch["k_lock_free"].bool(), torch.full_like(gt, air_class), batch["voxel_vis"])
        B = gt.shape[0]
        sup_mask = (~locked) & gt_val

        # Deterministic generator per batch for comparable validation curve across steps
        gen = torch.Generator(device=device)
        gen.manual_seed(20261217 + b_idx * 97 + dist.get_rank() * 10000 if world > 1 else 20261217 + b_idx * 97)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 1. Mid-timestep (t=0.5) deterministic flow velocity MSE
            z0 = vae.encode_normalized(gt, sample_posterior=False).float()
            eps = torch.randn(z0.shape, device=device, dtype=torch.float32, generator=gen)
            t_mid = torch.full((B,), 0.5, device=device, dtype=torch.float32)
            z_mid = 0.5 * z0 + 0.5 * eps
            v_pred = flow_model(
                z_mid, t_mid,
                batch["voxel_vis"], batch["k_lock_surf"], batch["k_lock_free"],
                batch["k_soft"], batch["conf_surf"], batch["conf_free"],
            ).float()
            v_tgt = eps - z0
            flow_mse = F.mse_loss(v_pred, v_tgt)

            # 2. Real 24-step Rectified Flow ODE sampling -> VAE decode -> hard K_lock
            pred = flow_model.sample(
                vae,
                batch["voxel_vis"], batch["k_lock_surf"], batch["k_lock_free"],
                batch["k_soft"], batch["conf_surf"], batch["conf_free"],
                steps=sample_steps,
                cfg_scale=cfg_scale,
                time_shift=2.0,
                noise_scale=1.0,
                generator=gen,
            )

        exact_all = ((pred == gt) & sup_mask).float().sum() / sup_mask.float().sum().clamp_min(1.0)
        shell_mask = sup_mask & (batch["loss_weight"] >= 1.5)
        shell_acc = (
            ((pred == gt) & shell_mask).float().sum() / shell_mask.float().sum().clamp_min(1.0)
            if shell_mask.any()
            else exact_all
        )
        gt_occ = (gt != air_class) & sup_mask
        pr_occ = (pred != air_class) & sup_mask
        tp = (gt_occ & pr_occ & (pred == gt)).float().sum()
        rec = tp / gt_occ.float().sum().clamp_min(1.0)
        prec = tp / pr_occ.float().sum().clamp_min(1.0)
        occ_f1 = 2.0 * rec * prec / (rec + prec).clamp_min(1e-8)

        above_mask = sup_mask & (batch["loss_weight"] > 0.2)
        gt_occ_a = (gt != air_class) & above_mask
        pr_occ_a = (pred != air_class) & above_mask
        tp_a = (gt_occ_a & pr_occ_a & (pred == gt)).float().sum()
        rec_a = tp_a / gt_occ_a.float().sum().clamp_min(1.0)
        prec_a = tp_a / pr_occ_a.float().sum().clamp_min(1.0)
        above_occ_f1 = 2.0 * rec_a * prec_a / (rec_a + prec_a).clamp_min(1e-8)

        lock_ok = ((pred == locked_vals) & locked).float().sum() / locked.float().sum().clamp_min(1.0)

        acc[0] += float(flow_mse) * B
        acc[1] += float(exact_all) * B
        acc[2] += float(shell_acc) * B
        acc[3] += float(occ_f1) * B
        acc[4] += float(above_occ_f1) * B
        acc[5] += float(lock_ok) * B
        acc[6] += B

    if world > 1:
        dist.all_reduce(acc)
    n = float(acc[-1].clamp_min(1.0))
    flow_model.train()
    res = {k: round(float(acc[i] / n), 5) for i, k in enumerate(keys)}
    res["eval_samples"] = int(n)
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode-index", type=Path, required=True)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--skeleton-cache-dir", "--oof-cache-dir", dest="skeleton_cache_dir", type=Path, default=None)
    p.add_argument(
        "--require-skeleton-cache",
        action="store_true",
        help="Fail if any train/val episode is missing a cached Stage-1 predicted skeleton instead of falling back to synthetic GT DDA+dropout skeletons",
    )
    p.add_argument("--vae-checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--cond-drop-prob", type=float, default=0.08)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--dit-dim", type=int, default=768)
    p.add_argument("--dit-depth", type=int, default=12)
    p.add_argument("--dit-heads", type=int, default=12)
    p.add_argument("--cond-channels", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--val-samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261217)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen calibrated Phase 1 VoxelVAE3D
    vae_ck = torch.load(args.vae_checkpoint, map_location="cpu", weights_only=False)
    vae_args = VoxelVAE3DArgs(**vae_ck["vae_args"])
    vae = VoxelVAE3D(vae_args).to(device)
    vae.load_state_dict(vae_ck["model"], strict=True)
    vae.eval().requires_grad_(False)

    base_train = Stage2CompletionDataset(
        args.episode_index, args.vocabulary, split="train",
        skeleton_cache_dir=args.skeleton_cache_dir, seed=args.seed,
        require_skeleton_cache=args.require_skeleton_cache,
    )
    val_ds = Stage2CompletionDataset(
        args.episode_index, args.vocabulary, split="val_id",
        skeleton_cache_dir=args.skeleton_cache_dir, max_samples=args.val_samples, seed=args.seed,
        require_skeleton_cache=args.require_skeleton_cache,
    )
    train_ds = AugmentedStage2Dataset(base_train, augment=True)

    num_classes = int(getattr(base_train.vocab, "num_classes", len(base_train.vocab.class_to_raw)))
    assert num_classes == vae_args.num_block_classes
    assert base_train.vocab.air_class == vae_args.air_class

    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True) if world > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False) if world > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, shuffle=(train_sampler is None), num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=min(8, args.batch_size), sampler=val_sampler, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=True)

    flow_args = GlobalLatentFlowArgs(
        num_block_classes=vae_args.num_block_classes,
        air_class=vae_args.air_class,
        voxel_size=vae_args.voxel_size,
        latent_size=vae_args.voxel_size // 4,
        latent_channels=vae_args.latent_channels,
        cond_embed_dim=32,
        cond_channels=args.cond_channels,
        dit_dim=args.dit_dim,
        dit_depth=args.dit_depth,
        dit_heads=args.dit_heads,
    )
    raw_model = GlobalLatentFlow(flow_args).to(device)
    ema_model = copy.deepcopy(raw_model).eval().requires_grad_(False)
    model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank) if world > 1 else raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)

    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters())
        train_cache_stats = base_train.cache_stats()
        val_cache_stats = val_ds.cache_stats()
        manifest = {
            "schema": "m1-stage2-latent-flow-v1",
            "world_size": world,
            "per_gpu_batch": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum * world,
            "target_steps": args.steps,
            "train_episodes": len(train_ds),
            "val_episodes": len(val_ds),
            "episode_index": str(args.episode_index),
            "episode_index_sha256": sha256_file(args.episode_index),
            "skeleton_cache_dir": str(args.skeleton_cache_dir) if args.skeleton_cache_dir else None,
            "require_skeleton_cache": bool(args.require_skeleton_cache),
            "train_skeleton_cache": train_cache_stats,
            "val_skeleton_cache": val_cache_stats,
            "vocabulary": str(args.vocabulary),
            "vae_checkpoint": str(args.vae_checkpoint),
            "vae_checkpoint_sha256": sha256_file(args.vae_checkpoint),
            "vae_step": int(vae_ck.get("step", -1)),
            "params": n_params,
            "flow_args": asdict(flow_args),
            "vae_args": asdict(vae_args),
            "cond_drop_prob": args.cond_drop_prob,
            "ema_decay": args.ema_decay,
        }
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(
            f"[LATENT_FLOW START] params={n_params/1e6:.2f}M eff_bs={manifest['effective_batch']} "
            f"vae_step={manifest['vae_step']} train={len(train_ds)} val={len(val_ds)} "
            f"train_skel_cache={train_cache_stats['cached_episodes']}/{train_cache_stats['total_episodes']} "
            f"({train_cache_stats['cache_coverage']*100:.2f}%, expected_gt_dda_fallback={train_cache_stats['expected_gt_dda_fallback_ratio']*100:.2f}%) "
            f"val_skel_cache={val_cache_stats['cached_episodes']}/{val_cache_stats['total_episodes']}",
            flush=True,
        )

    step = 0
    epoch = 0
    best_f1 = -1.0
    started = time.time()
    train_iter = iter(train_loader)
    optimizer.zero_grad(set_to_none=True)

    while step < args.steps:
        if step < args.warmup_steps:
            lr_now = args.lr * float(step + 1) / max(1, args.warmup_steps)
        else:
            prog = float(step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        loss_acc = 0.0
        unk_mse_acc = 0.0

        for micro in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                batch = next(train_iter)

            gt = batch["gt_voxels"].to(device, non_blocking=True)
            gt_val = batch["gt_valid"].bool().to(device, non_blocking=True)
            vox_vis = batch["voxel_vis"].to(device, non_blocking=True)
            ks = batch["k_lock_surf"].bool().to(device, non_blocking=True)
            kf = batch["k_lock_free"].bool().to(device, non_blocking=True)
            kso = batch["k_soft"].bool().to(device, non_blocking=True)
            cs = batch["conf_surf"].to(device, non_blocking=True)
            cf = batch["conf_free"].to(device, non_blocking=True)
            B = gt.shape[0]

            # 8% CFG condition dropout (unconditional 3D world prior)
            if args.cond_drop_prob > 0.0:
                drop = (torch.rand(B, device=device) < args.cond_drop_prob)[:, None, None, None]
                ks = torch.where(drop, torch.zeros_like(ks), ks)
                kf = torch.where(drop, torch.zeros_like(kf), kf)
                kso = torch.where(drop, torch.zeros_like(kso), kso)
                cs = torch.where(drop, torch.zeros_like(cs), cs)
                cf = torch.where(drop, torch.zeros_like(cf), cf)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z0 = vae.encode_normalized(gt, sample_posterior=True).float()

            # Logit-normal timestep sampling (SD3 / Flux standard: emphasizes mid-noise structure formation!)
            t = torch.sigmoid(torch.randn(B, device=device, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4)
            eps = torch.randn_like(z0)
            t_view = t[:, None, None, None, None]
            z_t = (1.0 - t_view) * z0 + t_view * eps
            v_target = eps - z0

            # Latent cell weights: valid cells touching unknown K=0 get 1.0, fully-locked K=1 cells get 0.25
            cell_val = (F.avg_pool3d(gt_val.float()[:, None], 4, 4) > 0.5).float()
            known_frac = F.avg_pool3d((ks | kf).float()[:, None], 4, 4)
            cell_w = cell_val * torch.where(known_frac < 0.999, torch.ones_like(known_frac), torch.full_like(known_frac, 0.25))

            sync_ctx = model.no_sync() if (world > 1 and micro < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model(z_t, t, vox_vis, ks, kf, kso, cs, cf).float()
                sq = (v_pred - v_target).pow(2).mean(dim=1, keepdim=True)
                loss = (sq * cell_w).sum() / cell_w.sum().clamp_min(1.0)
                (loss / args.grad_accum).backward()

            loss_acc += float(loss.detach()) / args.grad_accum
            with torch.no_grad():
                unk_m = cell_val * (known_frac < 0.999).float()
                unk_mse_acc += float((sq.detach() * unk_m).sum() / unk_m.sum().clamp_min(1.0)) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        ema_d = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, raw_model, ema_d)

        if step == 1 or step % args.log_every == 0:
            vec = torch.tensor([loss_acc, unk_mse_acc], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(vec)
                vec /= world
            if rank == 0:
                row = {"step": step, "epoch": epoch, "lr": round(lr_now, 7), "loss": round(float(vec[0]), 5), "unk_mse": round(float(vec[1]), 5), "sec": round(time.time() - started, 1)}
                with (args.output_dir / "train.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print("FLOW_TRAIN " + json.dumps(row), flush=True)

        if (args.eval_every and step % args.eval_every == 0) or step == args.steps:
            metrics = evaluate_latent_flow(ema_model, vae, val_loader, device, vae_args.air_class, world, sample_steps=24, cfg_scale=1.5)
            if rank == 0:
                row = {"step": step, "epoch": epoch, "cfg": 1.5, **metrics}
                with (args.output_dir / "eval.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print("FLOW_EVAL " + json.dumps(row), flush=True)
                score = metrics["sample_occ_f1"]
                if score > best_f1:
                    best_f1 = score
                    best_payload = {
                        "schema": "m1-stage2-latent-flow-v1",
                        "step": step,
                        "epoch": epoch,
                        "best_f1": best_f1,
                        "metrics": metrics,
                        "flow_args": asdict(flow_args),
                        "vae_args": asdict(vae_args),
                        "vae_checkpoint": str(args.vae_checkpoint),
                        "model": raw_model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                    }
                    tmp = args.output_dir / "flow_best.pt.tmp"
                    torch.save(best_payload, tmp)
                    tmp.replace(args.output_dir / "flow_best.pt")
            if world > 1:
                dist.barrier()

        if args.save_every and step % args.save_every == 0:
            if rank == 0:
                payload = {
                    "schema": "m1-stage2-latent-flow-v1",
                    "step": step,
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "flow_args": asdict(flow_args),
                    "vae_args": asdict(vae_args),
                    "vae_checkpoint": str(args.vae_checkpoint),
                    "model": raw_model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                }
                tmp = args.output_dir / f"flow_{step:08d}.pt.tmp"
                torch.save(payload, tmp)
                tmp.replace(args.output_dir / f"flow_{step:08d}.pt")
                tmp2 = args.output_dir / "flow_latest.pt.tmp"
                torch.save({**payload, "optimizer": optimizer.state_dict()}, tmp2)
                tmp2.replace(args.output_dir / "flow_latest.pt")
            if world > 1:
                dist.barrier()

    if rank == 0:
        (args.output_dir / "training_complete.json").write_text(json.dumps({
            "step": step,
            "epoch": epoch,
            "best_f1": best_f1,
            "seconds": round(time.time() - started, 1),
        }, indent=2) + "\n")
        print(f"[LATENT_FLOW DONE] step={step} best_f1={best_f1:.4f} sec={time.time()-started:.1f}s", flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
