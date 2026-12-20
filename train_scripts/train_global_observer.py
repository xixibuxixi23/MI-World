#!/usr/bin/env python3
"""Train VGGT-M1 Stage 1 (two-image-only canonical pose + discrete depth + 402-class semantics).

Supports 8-GPU DDP BF16 training with:
- Frozen-backbone head warmup -> differential LR cosine fine-tuning
- Strict provenance manifest & SHA-256 verification
- Periodic real 3D unproject+carve validation (View-0-only and dual-view fused)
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
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from miworld.data.observer_dataset import GlobalObserverDataset, build_frozen_episode_index
from miworld.pipelines.dda_geometry import evaluate_visible_reconstruction, unproject_and_carve_multiview
from miworld.models.global_writer.observer import GlobalObserver, GlobalObserverArgs, compute_stage1_losses


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vggt-checkpoint", type=Path)
    p.add_argument("--episode-index", type=Path, required=True)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--warm-start", type=Path, default=None, help="weights-only warm-start into fresh AdamW at step=0")
    p.add_argument("--eval-at-step0", action="store_true", help="run validation gate before first optimizer step")
    p.add_argument("--steps", type=int, default=40_000)
    p.add_argument("--warmup-freeze-steps", type=int, default=1_000)
    p.add_argument("--lr-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=2, help="per-GPU two-view scenes")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--backbone-lr", type=float, default=2e-5)
    p.add_argument("--head-lr", type=float, default=2e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--eval-samples", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2_000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--max-train-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261127)
    return p.parse_args()


def setup_distributed() -> tuple[int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local_rank}"))
    return world, rank, local_rank


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_save(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def cosine_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_stage1(
    model: GlobalObserver,
    val_loader: DataLoader,
    device: torch.device,
    air_class: int,
    num_classes: int,
    world: int,
) -> dict[str, float]:
    """Run 2D + real 3D unproject+carve evaluation across all ranks."""
    model.eval()
    keys_2d = [
        "loss", "loss_pose", "loss_depth", "loss_pointmap", "loss_sem", "loss_mask",
        "sem_2d_acc", "depth_mae", "depth_hb_2d",
        "v0_pos_err", "v1_pos_err", "v0_deg_err", "v1_deg_err",
    ]
    keys_3d = [
        "v0_surface_exact_recall", "v0_visible_exact_precision", "v0_visible_exact_f1",
        "v0_free_accuracy", "v0_half_block_hit", "v0_render_2d_exact",
        "dual_surface_exact_recall", "dual_visible_exact_precision", "dual_visible_exact_f1",
        "dual_free_accuracy", "dual_half_block_hit", "dual_render_2d_exact",
    ]
    all_keys = keys_2d + keys_3d
    acc = torch.zeros(len(all_keys) + 1, dtype=torch.float64, device=device)

    for batch in val_loader:
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k not in ("gt_voxels", "gt_valid")}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch_dev["images"])
        _, stats_2d = compute_stage1_losses(out, batch_dev, model.depth_bins)
        B = batch_dev["images"].shape[0]
        acc[-1] += B
        for i, k in enumerate(keys_2d):
            acc[i] += stats_2d[k] * B

        # Real 3D unproject + carve evaluation (using ONLY predicted poses, depths, semantics, masks!)
        pred_pos_np = out["cam_pos_vox"].cpu().numpy()
        pred_dir_np = out["cam_dir"].cpu().numpy()
        pred_d_np = out["depth_local"].cpu().numpy()
        pred_dconf_np = out["depth_conf"].cpu().numpy()
        blk_probs = F.softmax(out["block_logits"].float(), dim=2)
        pred_sconf_np, pred_blk_np = blk_probs.max(dim=2)
        pred_blk_np = pred_blk_np.cpu().numpy()
        pred_sconf_np = pred_sconf_np.cpu().numpy()
        pred_px_np = out["mask_logits"].argmax(dim=2).cpu().numpy()

        gt_vox_np = batch["gt_voxels"].numpy()
        gt_val_np = batch["gt_valid"].numpy()
        gt_pos_np = batch["cam_pos_vox"].numpy()
        gt_dir_np = batch["cam_dir"].numpy()
        fov_x_np = batch["fov_x"].numpy()
        fov_y_np = batch["fov_y"].numpy()

        for b in range(B):
            # View-0 only reconstruction
            v0_rec = unproject_and_carve_multiview(
                pred_pos_np[b, :1], pred_dir_np[b, :1], fov_x_np[b, :1], fov_y_np[b, :1],
                pred_d_np[b, :1], pred_blk_np[b, :1], pred_dconf_np[b, :1], pred_sconf_np[b, :1],
                pred_px_np[b, :1], air_class=air_class, num_classes=num_classes,
            )
            m0 = evaluate_visible_reconstruction(
                v0_rec["voxel_vis"], gt_vox_np[b], gt_val_np[b],
                gt_pos_np[b], gt_dir_np[b], fov_x_np[b], fov_y_np[b],
                air_class=air_class, eval_views=1,
            )
            # Dual-view fused reconstruction
            dual_rec = unproject_and_carve_multiview(
                pred_pos_np[b], pred_dir_np[b], fov_x_np[b], fov_y_np[b],
                pred_d_np[b], pred_blk_np[b], pred_dconf_np[b], pred_sconf_np[b],
                pred_px_np[b], air_class=air_class, num_classes=num_classes,
            )
            md = evaluate_visible_reconstruction(
                dual_rec["voxel_vis"], gt_vox_np[b], gt_val_np[b],
                gt_pos_np[b], gt_dir_np[b], fov_x_np[b], fov_y_np[b],
                air_class=air_class, eval_views=2,
            )
            vals_3d = [
                m0["surface_exact_recall"], m0["visible_exact_precision"], m0["visible_exact_f1"],
                m0["free_accuracy"], m0["half_block_hit"], m0["render_2d_exact"],
                md["surface_exact_recall"], md["visible_exact_precision"], md["visible_exact_f1"],
                md["free_accuracy"], md["half_block_hit"], md["render_2d_exact"],
            ]
            for j, v in enumerate(vals_3d):
                acc[len(keys_2d) + j] += v

    if world > 1:
        dist.all_reduce(acc)
    n = float(acc[-1].clamp_min(1.0))
    result = {k: float(acc[i] / n) for i, k in enumerate(all_keys)}
    result["eval_samples"] = int(n)
    model.train()
    return result


def main() -> None:
    args = parse_args()
    if not (args.vggt_checkpoint or args.resume or args.warm_start):
        raise ValueError("provide one of --vggt-checkpoint, --warm-start, --resume")

    world, rank, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    seed = args.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    train_ds = GlobalObserverDataset(
        args.episode_index,
        args.vocabulary,
        split="train",
        max_samples=args.max_train_samples,
        both_directions=True,
        return_voxels=False,
    )
    val_ds = GlobalObserverDataset(
        args.episode_index,
        args.vocabulary,
        split="val_id",
        max_samples=args.eval_samples,
        both_directions=False,
        return_voxels=True,
    )

    model_args = GlobalObserverArgs(
        num_block_classes=train_ds.vocab.size,
        air_class=train_ds.vocab.air_class,
    )
    raw_model = GlobalObserver(
        model_args,
        vggt_checkpoint=None if (args.resume or args.warm_start) else args.vggt_checkpoint,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(raw_model.backbone_parameters()), "lr": 0.0, "name": "backbone"},
            {"params": list(raw_model.head_parameters()), "lr": args.head_lr, "name": "heads"},
        ],
        weight_decay=args.weight_decay,
    )

    step = 0
    epoch = 0
    best_f1 = -1.0
    warm_start_meta = None
    if args.resume is not None:
        ck = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        step = int(ck.get("step", 0))
        epoch = int(ck.get("epoch", 0))
        best_f1 = float(ck.get("best_f1", -1.0))
    elif args.warm_start is not None:
        ck = torch.load(str(args.warm_start), map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        warm_start_meta = {
            "source_checkpoint": str(args.warm_start),
            "source_step": int(ck.get("step", -1)),
            "optimizer_states_loaded": 0,
            "sha256": sha256_file(args.warm_start),
        }
        print(f"RANK {rank} WARM_START_WEIGHTS_ONLY source={args.warm_start} source_step={warm_start_meta['source_step']} optimizer_states=0", flush=True)

    # During head warmup freeze backbone to avoid destroying VGGT pretrained features
    backbone_frozen = step < args.warmup_freeze_steps
    raw_model.set_backbone_frozen(backbone_frozen)

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[local_rank], find_unused_parameters=True, broadcast_buffers=False)
        if world > 1
        else raw_model
    )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
        if world > 1
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False)
        if world > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=(args.workers > 0),
        drop_last=True,
        prefetch_factor=2 if args.workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        sampler=val_sampler,
        shuffle=False,
        num_workers=min(2, args.workers),
        pin_memory=True,
        drop_last=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        manifest = {
            "schema": "m1-vggt-stage1-v1",
            "vggt_checkpoint": str(args.vggt_checkpoint),
            "vggt_load_report": raw_model.load_report,
            "resume": str(args.resume) if args.resume else None,
            "warm_start": warm_start_meta,
            "start_step": step,
            "target_steps": args.steps,
            "world_size": world,
            "per_gpu_batch": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_global_batch": world * args.batch_size * args.grad_accum,
            "train_pairs": len(train_ds),
            "val_scenes": len(val_ds),
            "episode_index": str(args.episode_index),
            "episode_index_sha256": sha256_file(args.episode_index),
            "vocabulary": str(args.vocabulary),
            "vocabulary_size": train_ds.vocab.size,
            "air_class": train_ds.vocab.air_class,
            "model_args": asdict(model_args),
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
            "warmup_freeze_steps": args.warmup_freeze_steps,
            "trainable_params_total": sum(p.numel() for p in raw_model.parameters()),
            "backbone_params": sum(p.numel() for p in raw_model.backbone_parameters()),
            "head_params": sum(p.numel() for p in raw_model.head_parameters()),
        }
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print("MANIFEST " + json.dumps(manifest), flush=True)
    if world > 1:
        dist.barrier()

    if args.eval_at_step0 and step == 0:
        metrics0 = evaluate_stage1(
            raw_model, val_loader, device, train_ds.vocab.air_class, train_ds.vocab.size, world
        )
        if rank == 0:
            row0 = {"step": 0, "epoch": 0, "baseline": True, **metrics0}
            append_jsonl(args.output_dir / "eval.jsonl", row0)
            print("EVAL_STEP0 " + json.dumps(row0), flush=True)
            best_f1 = float(metrics0["dual_visible_exact_f1"])
        if world > 1:
            dist.barrier()

    optimizer.zero_grad(set_to_none=True)
    train_iter = iter(train_loader)
    started = time.time()

    while step < args.steps:
        # Unfreeze VGGT backbone after head warmup
        if backbone_frozen and step >= args.warmup_freeze_steps:
            backbone_frozen = False
            raw_model.set_backbone_frozen(False)
            if rank == 0:
                print(f"UNFREEZE_BACKBONE at step={step}", flush=True)

        # Update learning rates
        head_mult = cosine_factor(step, args.steps, args.lr_warmup_steps, args.min_lr_ratio)
        if backbone_frozen:
            bb_lr = 0.0
        else:
            bb_mult = cosine_factor(
                step - args.warmup_freeze_steps,
                max(args.steps - args.warmup_freeze_steps, 1),
                args.lr_warmup_steps,
                args.min_lr_ratio,
            )
            bb_lr = args.backbone_lr * bb_mult
        optimizer.param_groups[0]["lr"] = bb_lr
        optimizer.param_groups[1]["lr"] = args.head_lr * head_mult

        step_stats: dict[str, float] = {}
        for micro in range(args.grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                train_iter = iter(train_loader)
                batch = next(train_iter)

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            is_last = micro == args.grad_accum - 1
            sync_ctx = model.no_sync() if (world > 1 and not is_last) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch["images"])
                loss, st = compute_stage1_losses(out, batch, raw_model.depth_bins)
                (loss / args.grad_accum).backward()

            for k, v in st.items():
                step_stats[k] = step_stats.get(k, 0.0) + v / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step == 1 or step % args.log_every == 0:
            keys = sorted(step_stats.keys())
            vec = torch.tensor([step_stats[k] for k in keys], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(vec)
                vec /= world
            if rank == 0:
                row = {
                    "step": step,
                    "epoch": epoch,
                    "bb_lr": bb_lr,
                    "head_lr": optimizer.param_groups[1]["lr"],
                    "seconds": round(time.time() - started, 1),
                    **{k: round(float(vec[i]), 5) for i, k in enumerate(keys)},
                }
                append_jsonl(args.output_dir / "train.jsonl", row)
                print("TRAIN " + json.dumps(row), flush=True)

        if args.eval_every and step % args.eval_every == 0:
            metrics = evaluate_stage1(
                raw_model, val_loader, device, train_ds.vocab.air_class, train_ds.vocab.size, world
            )
            if rank == 0:
                row = {"step": step, "epoch": epoch, **metrics}
                append_jsonl(args.output_dir / "eval.jsonl", row)
                print("EVAL " + json.dumps(row), flush=True)
                score = metrics["dual_visible_exact_f1"]
                if score > best_f1:
                    best_f1 = score
                    atomic_save(
                        {
                            "schema": "m1-vggt-stage1-v1",
                            "step": step,
                            "epoch": epoch,
                            "best_f1": best_f1,
                            "metrics": metrics,
                            "model_args": asdict(model_args),
                            "model": raw_model.state_dict(),
                        },
                        args.output_dir / "checkpoint_best.pt",
                    )
            if world > 1:
                dist.barrier()

        if args.save_every and step % args.save_every == 0:
            if rank == 0:
                weights_payload = {
                    "schema": "m1-vggt-stage1-v1",
                    "step": step,
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "model_args": asdict(model_args),
                    "model": raw_model.state_dict(),
                }
                atomic_save(weights_payload, args.output_dir / f"checkpoint_{step:08d}.pt")
                atomic_save(
                    {**weights_payload, "optimizer": optimizer.state_dict()},
                    args.output_dir / "checkpoint_latest.pt",
                )
            if world > 1:
                dist.barrier()

    # Final evaluation & checkpoint
    metrics = evaluate_stage1(
        raw_model, val_loader, device, train_ds.vocab.air_class, train_ds.vocab.size, world
    )
    if rank == 0:
        row = {"step": step, "epoch": epoch, "final": True, **metrics}
        append_jsonl(args.output_dir / "eval.jsonl", row)
        atomic_save(
            {
                "schema": "m1-vggt-stage1-v1",
                "step": step,
                "epoch": epoch,
                "best_f1": max(best_f1, metrics["dual_visible_exact_f1"]),
                "metrics": metrics,
                "model_args": asdict(model_args),
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            args.output_dir / "checkpoint_final.pt",
        )
        (args.output_dir / "training_complete.json").write_text(json.dumps(row, indent=2) + "\n")
        print("COMPLETE " + json.dumps(row), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
