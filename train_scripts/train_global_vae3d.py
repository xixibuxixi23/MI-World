#!/usr/bin/env python3
"""Phase 1: Train High-Fidelity Local 3D Voxel VAE (48^3 <-> 12^3, 32 ch, 402 classes) on 8xH20.

Features:
  - Exact same 41,074-episode MIWORLD-v1 dataset & 402-class block vocabulary as Global World Writer Stage 2
  - Random 8-way Z-axis dihedral augmentation (rot90 + XY flip) on train split
  - Surface & above-ground weighted CE loss (4x on surface/vegetation/structures, 1.5x near-surface air,
    0.25x deep underground) so every tree leaf, cactus, ice spike, and wall reconstructs razor-sharp
  - Gentle KL warmup (0 -> kl_weight over first 1500 steps) for smooth Gaussian latent space
  - Automatic per-channel (latent_mean, latent_std) calibration on 512 train scenes saved into checkpoint!
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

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

from miworld.data.observer_dataset import BlockVocabulary, _model_start_obs, merge_observation_crops  # noqa: E402
from miworld.pipelines.dda_geometry import DEFAULT_FOV_Y_RAD, TILE_SIZE, canonicalize_scene, default_fov_xy  # noqa: E402
from miworld.models.global_writer.vae3d import VoxelVAE3D, VoxelVAE3DArgs  # noqa: E402


def compute_vae_loss_weights(gt_vox: np.ndarray, air_class: int) -> np.ndarray:
    """Prioritize sharp above-ground terrain, trees, ice spikes, cacti, and buildings."""
    S = gt_vox.shape[0]
    w = np.full((S, S, S), 0.5, dtype=np.float32)  # deep sky air = 0.5
    occ = gt_vox != air_class
    has_occ = occ.any(axis=2)
    z_idx = np.arange(S)[None, None, :]
    top_z = np.where(occ, z_idx, -1).max(axis=2)  # [S, S]

    # Deep underground (>3 below top surface) = 0.25
    deep_ug = has_occ[:, :, None] & (z_idx < (top_z[:, :, None] - 3)) & occ
    w[deep_ug] = 0.25

    # Surface crust & all above-ground structures (top 4 solid layers + overhangs/trees/pillars) = 4.0
    surf_solid = occ & (~deep_ug)
    w[surf_solid] = 4.0

    # Near-surface air (1..8 voxels above ground or beneath overhangs) = 1.5 (prevents halo blur around trees/cliffs)
    near_air = (~occ) & has_occ[:, :, None] & (z_idx <= (top_z[:, :, None] + 6)) & (z_idx >= (top_z[:, :, None] - 6))
    w[near_air] = 1.5
    return w


class VoxelTileDataset(Dataset):
    def __init__(
        self,
        index_path: Path,
        vocabulary_path: Path,
        split: str = "train",
        max_samples: int = 0,
        augment: bool = True,
        seed: int = 20261217,
    ):
        self.vocab = BlockVocabulary(vocabulary_path)
        payload = json.loads(Path(index_path).read_text())
        episodes = payload["splits"][split]
        if max_samples and len(episodes) > max_samples:
            idxs = np.linspace(0, len(episodes) - 1, max_samples).round().astype(int)
            episodes = [episodes[int(i)] for i in idxs]
        self.episodes = episodes
        self.split = split
        self.augment = bool(augment and split == "train")
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.episodes[idx]
        ep_dir = Path(rec["path"])
        rng = np.random.RandomState() if self.split == "train" else np.random.RandomState((self.seed + idx * 10007) & 0x7FFFFFFF)

        with np.load(ep_dir / "data.npz", allow_pickle=False) as d:
            obs = _model_start_obs(d, {"model_start_observation": rec.get("model_start")})
            # On train split, also sample later frames 35% of the time so VAE sees diverse explored terrain!
            n_obs = len(d["cam_pos"])
            if self.split == "train" and n_obs > obs + 1 and rng.rand() < 0.35:
                obs = int(rng.randint(obs, n_obs))
            else:
                obs = min(obs, n_obs - 1)
            raw_cubes = np.asarray(d["obs_voxel_mt"][obs])
            centers = np.asarray(d["obs_voxel_center"][obs], dtype=np.int64)
            cam_pos = np.asarray(d["cam_pos"][obs, :2], dtype=np.float32)
            cam_dir = np.asarray(d["cam_dir"][obs, :2], dtype=np.float32)

        pref = int(rng.randint(0, len(centers))) if (self.split == "train" and len(centers) > 1) else 0
        vox, val = merge_observation_crops(raw_cubes, centers, centers[pref], self.vocab, preferred_index=pref)
        canon = canonicalize_scene(vox, val, cam_pos, cam_dir, centers[pref], self.vocab.air_class)
        gt_vox = canon["voxel_classes"].copy()
        gt_val = canon["voxel_valid"].copy()

        # 8-way Z-axis dihedral augmentation (preserves gravity Z!)
        if self.augment:
            k_rot = int(rng.randint(0, 4))
            if k_rot > 0:
                gt_vox = np.rot90(gt_vox, k=k_rot, axes=(0, 1)).copy()
                gt_val = np.rot90(gt_val, k=k_rot, axes=(0, 1)).copy()
            if rng.rand() < 0.5:
                gt_vox = np.flip(gt_vox, axis=0).copy()
                gt_val = np.flip(gt_val, axis=0).copy()

        w = compute_vae_loss_weights(gt_vox, self.vocab.air_class)
        return {
            "gt_voxels": torch.from_numpy(gt_vox.astype(np.int64)),
            "gt_valid": torch.from_numpy(gt_val.astype(bool)),
            "loss_weight": torch.from_numpy(w),
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


@torch.no_grad()
def evaluate_vae(model: VoxelVAE3D, val_loader: DataLoader, device: torch.device, air_class: int, world: int) -> dict[str, float]:
    model.eval()
    acc = torch.zeros(7, dtype=torch.float64, device=device)
    for batch in val_loader:
        gt = batch["gt_voxels"].to(device, non_blocking=True)
        val = batch["gt_valid"].bool().to(device, non_blocking=True)
        lw = batch["loss_weight"].to(device, non_blocking=True)
        B = gt.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(gt, sample_posterior=False)
            logits = out["logits"].float()
            ce = F.cross_entropy(logits, gt, reduction="none")
            w = lw * val.float()
            loss_ce = (ce * w).sum() / w.sum().clamp_min(1.0)
            pred = logits.argmax(dim=1)

        exact_all = ((pred == gt) & val).float().sum() / val.float().sum().clamp_min(1.0)
        gt_occ = (gt != air_class) & val
        pr_occ = (pred != air_class) & val
        tp = (gt_occ & pr_occ & (pred == gt)).float().sum()
        rec = tp / gt_occ.float().sum().clamp_min(1.0)
        prec = tp / pr_occ.float().sum().clamp_min(1.0)
        occ_f1 = 2.0 * rec * prec / (rec + prec).clamp_min(1e-8)

        # Above-ground / surface exact F1 (lw >= 3.0 -> top 4 layers + trees/spires/buildings!)
        surf_m = val & (lw >= 3.0)
        surf_acc = ((pred == gt) & surf_m).float().sum() / surf_m.float().sum().clamp_min(1.0)

        above_m = val & (lw > 0.3)
        gt_a = (gt != air_class) & above_m
        pr_a = (pred != air_class) & above_m
        tp_a = (gt_a & pr_a & (pred == gt)).float().sum()
        rec_a = tp_a / gt_a.float().sum().clamp_min(1.0)
        prec_a = tp_a / pr_a.float().sum().clamp_min(1.0)
        above_f1 = 2.0 * rec_a * prec_a / (rec_a + prec_a).clamp_min(1e-8)

        acc[0] += float(loss_ce) * B
        acc[1] += float(out["kl"]) * B
        acc[2] += float(exact_all) * B
        acc[3] += float(occ_f1) * B
        acc[4] += float(surf_acc) * B
        acc[5] += float(above_f1) * B
        acc[6] += B

    if world > 1:
        dist.all_reduce(acc)
    n = float(acc[6].clamp_min(1.0))
    model.train()
    return {
        "val_ce": round(float(acc[0] / n), 5),
        "val_kl": round(float(acc[1] / n), 4),
        "val_exact_acc": round(float(acc[2] / n), 5),
        "val_occ_f1": round(float(acc[3] / n), 5),
        "val_surf_acc": round(float(acc[4] / n), 5),
        "val_above_f1": round(float(acc[5] / n), 5),
        "eval_samples": int(n),
    }


@torch.no_grad()
def calibrate_latent_stats(
    model: VoxelVAE3D,
    train_ds: VoxelTileDataset,
    device: torch.device,
    rank: int,
    world: int,
    num_samples: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-channel (mean, std) of VAE encoder mu across train worlds."""
    model.eval()
    L = model.args.latent_channels
    idxs = np.linspace(0, len(train_ds) - 1, num_samples).round().astype(int)
    my_idxs = idxs[rank::world]
    s1 = torch.zeros(L, dtype=torch.float64, device=device)
    s2 = torch.zeros(L, dtype=torch.float64, device=device)
    cnt = torch.zeros(1, dtype=torch.float64, device=device)
    for ii in my_idxs:
        item = train_ds[int(ii)]
        gt = item["gt_voxels"][None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mu, _ = model.encode_moments(gt)
        mf = mu.float()  # [1, L, 12, 12, 12]
        s1 += mf.sum(dim=(0, 2, 3, 4)).double()
        s2 += mf.pow(2).sum(dim=(0, 2, 3, 4)).double()
        cnt += float(mf.shape[0] * mf.shape[2] * mf.shape[3] * mf.shape[4])
    if world > 1:
        dist.all_reduce(s1)
        dist.all_reduce(s2)
        dist.all_reduce(cnt)
    mean = (s1 / cnt.clamp_min(1.0)).float()
    var = (s2 / cnt.clamp_min(1.0) - mean.double().pow(2)).clamp_min(1e-6).float()
    std = torch.sqrt(var)
    model.latent_mean.copy_(mean.view(1, L, 1, 1, 1))
    model.latent_std.copy_(std.view(1, L, 1, 1, 1))
    model.train()
    return mean, std


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode-index", type=Path, required=True)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--kl-weight", type=float, default=2e-4)
    p.add_argument("--kl-warmup-steps", type=int, default=1500)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--latent-channels", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--val-samples", type=int, default=128)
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
    train_ds = VoxelTileDataset(args.episode_index, args.vocabulary, split="train", augment=True, seed=args.seed)
    val_ds = VoxelTileDataset(args.episode_index, args.vocabulary, split="val_id", max_samples=args.val_samples, augment=False, seed=args.seed)

    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True) if world > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False) if world > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, shuffle=(train_sampler is None), num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, sampler=val_sampler, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=True)

    num_classes = int(getattr(train_ds.vocab, "num_classes", len(train_ds.vocab.class_to_raw)))
    vae_args = VoxelVAE3DArgs(
        num_block_classes=num_classes,
        air_class=train_ds.vocab.air_class,
        voxel_size=TILE_SIZE,
        embed_dim=32,
        base_channels=args.base_channels,
        latent_channels=args.latent_channels,
    )
    raw_model = VoxelVAE3D(vae_args).to(device)
    model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank) if world > 1 else raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)

    if rank == 0:
        n_params = sum(p.numel() for p in raw_model.parameters())
        manifest = {
            "schema": "m1-stage2-voxel-vae-v1",
            "world_size": world,
            "per_gpu_batch": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum * world,
            "target_steps": args.steps,
            "train_episodes": len(train_ds),
            "val_episodes": len(val_ds),
            "episode_index": str(args.episode_index),
            "episode_index_sha256": sha256_file(args.episode_index),
            "vocabulary": str(args.vocabulary),
            "vocabulary_size": num_classes,
            "air_class": train_ds.vocab.air_class,
            "params": n_params,
            "vae_args": asdict(vae_args),
            "kl_weight": args.kl_weight,
            "kl_warmup_steps": args.kl_warmup_steps,
        }
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[VAE3D START] params={n_params/1e6:.2f}M eff_bs={manifest['effective_batch']} train={len(train_ds)} val={len(val_ds)}", flush=True)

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

        kl_w = args.kl_weight * min(1.0, float(step + 1) / max(1, args.kl_warmup_steps))
        ce_acc = 0.0
        kl_acc = 0.0
        acc_acc = 0.0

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
            val = batch["gt_valid"].bool().to(device, non_blocking=True)
            lw = batch["loss_weight"].to(device, non_blocking=True)

            sync_ctx = model.no_sync() if (world > 1 and micro < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(gt, sample_posterior=True)
                ce = F.cross_entropy(out["logits"].float(), gt, reduction="none")
                w = lw * val.float()
                loss_ce = (ce * w).sum() / w.sum().clamp_min(1.0)
                loss = loss_ce + kl_w * out["kl"].float()
                (loss / args.grad_accum).backward()

            ce_acc += float(loss_ce.detach()) / args.grad_accum
            kl_acc += float(out["kl"].detach()) / args.grad_accum
            with torch.no_grad():
                acc_acc += float(((out["logits"].argmax(1) == gt) & val).float().sum() / val.float().sum().clamp_min(1.0)) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step == 1 or step % args.log_every == 0:
            vec = torch.tensor([ce_acc, kl_acc, acc_acc], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(vec)
                vec /= world
            if rank == 0:
                row = {"step": step, "epoch": epoch, "lr": round(lr_now, 7), "kl_w": round(kl_w, 6), "ce": round(float(vec[0]), 5), "kl": round(float(vec[1]), 4), "exact_acc": round(float(vec[2]), 5), "sec": round(time.time() - started, 1)}
                with (args.output_dir / "train.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print("VAE_TRAIN " + json.dumps(row), flush=True)

        if (args.eval_every and step % args.eval_every == 0) or step == args.steps:
            metrics = evaluate_vae(raw_model, val_loader, device, train_ds.vocab.air_class, world)
            if rank == 0:
                row = {"step": step, "epoch": epoch, **metrics}
                with (args.output_dir / "eval.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print("VAE_EVAL " + json.dumps(row), flush=True)
                if metrics["val_above_f1"] > best_f1:
                    best_f1 = metrics["val_above_f1"]
                    payload = {
                        "schema": "m1-stage2-voxel-vae-v1",
                        "step": step,
                        "epoch": epoch,
                        "best_above_f1": best_f1,
                        "metrics": metrics,
                        "vae_args": asdict(vae_args),
                        "model": raw_model.state_dict(),
                    }
                    tmp = args.output_dir / "vae_best.pt.tmp"
                    torch.save(payload, tmp)
                    tmp.replace(args.output_dir / "vae_best.pt")
            if world > 1:
                dist.barrier()

        if args.save_every and step % args.save_every == 0:
            if rank == 0:
                payload = {
                    "schema": "m1-stage2-voxel-vae-v1",
                    "step": step,
                    "epoch": epoch,
                    "best_above_f1": best_f1,
                    "vae_args": asdict(vae_args),
                    "model": raw_model.state_dict(),
                }
                tmp = args.output_dir / f"vae_{step:08d}.pt.tmp"
                torch.save(payload, tmp)
                tmp.replace(args.output_dir / f"vae_{step:08d}.pt")
            if world > 1:
                dist.barrier()

    # Final: load best checkpoint, calibrate exact per-channel (latent_mean, latent_std) on 512 train worlds, and save calibrated vae_final_calibrated.pt!
    if world > 1:
        dist.barrier()
    best_ck = torch.load(args.output_dir / "vae_best.pt", map_location="cpu", weights_only=False)
    raw_model.load_state_dict(best_ck["model"], strict=True)
    mean, std = calibrate_latent_stats(raw_model, train_ds, device, rank, world, num_samples=512)
    final_metrics = evaluate_vae(raw_model, val_loader, device, train_ds.vocab.air_class, world)
    if rank == 0:
        cal_payload = {
            **best_ck,
            "calibrated": True,
            "latent_mean_range": [round(float(mean.min()), 4), round(float(mean.max()), 4)],
            "latent_std_range": [round(float(std.min()), 4), round(float(std.max()), 4)],
            "final_metrics": final_metrics,
            "model": raw_model.state_dict(),
        }
        tmp = args.output_dir / "vae_calibrated.pt.tmp"
        torch.save(cal_payload, tmp)
        tmp.replace(args.output_dir / "vae_calibrated.pt")
        (args.output_dir / "training_complete.json").write_text(json.dumps({
            "step": step,
            "best_step": best_ck["step"],
            "best_above_f1": best_f1,
            "final_metrics": final_metrics,
            "latent_mean_range": cal_payload["latent_mean_range"],
            "latent_std_range": cal_payload["latent_std_range"],
            "seconds": round(time.time() - started, 1),
        }, indent=2) + "\n")
        print(f"[VAE3D DONE] best_step={best_ck['step']} above_f1={best_f1:.4f} std_range={cal_payload['latent_std_range']} sec={time.time()-started:.1f}s", flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
