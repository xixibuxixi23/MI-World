#!/usr/bin/env python3
"""Build frozen Stage-1 predicted visible skeleton cache for Global World Writer Stage 2 training.

Generates exact unproject_and_carve_multiview skeletons (si=0.30, cm=0.55, free_vs_surf_ratio=0.70)
using locked Stage 1 checkpoint_00020000.pt so Stage 2 trains on real Stage-1 depth noise and
k_soft grazing-ray distributions instead of noiseless GT DDA dropout shortcuts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from miworld.data.observer_dataset import BlockVocabulary, _model_start_obs, _read_rgb
from miworld.pipelines.dda_geometry import DEFAULT_FOV_Y_RAD, default_fov_xy, unproject_and_carve_multiview
from miworld.models.global_writer.observer import GlobalObserver, GlobalObserverArgs


def load_pair_rgb_and_fov(rec: dict, img_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ep_dir = Path(rec["path"])
    with np.load(ep_dir / "data.npz", allow_pickle=False) as d:
        obs = _model_start_obs(d, {"model_start_observation": rec.get("model_start")})
        obs = min(obs, len(d["cam_pos"]) - 1)
        if "fov_x" in d and "fov_y" in d:
            fov_x = np.asarray(d["fov_x"][obs, :2], dtype=np.float32)
            fov_y = np.asarray(d["fov_y"][obs, :2], dtype=np.float32)
        else:
            fx, fy = default_fov_xy(rec["width"], rec["height"], DEFAULT_FOV_Y_RAD)
            fov_x = np.array([fx, fx], dtype=np.float32)
            fov_y = np.array([fy, fy], dtype=np.float32)
    imgs = np.stack([
        _read_rgb(ep_dir, 0, obs, rec["video_files"], img_hw),
        _read_rgb(ep_dir, 1, obs, rec["video_files"], img_hw),
    ], axis=0)
    return imgs, fov_x, fov_y


def process_split(
    s1: GlobalObserver,
    air_class: int,
    num_classes: int,
    img_hw: tuple[int, int],
    episodes: list[dict],
    target_indices: list[int],
    split_name: str,
    out_dir: Path,
    device: torch.device,
    rank: int,
    world: int,
    batch_size: int,
    io_workers: int,
    step_inside: float,
    carve_margin: float,
) -> tuple[int, int]:
    def _skeleton_cache_valid(cache_path: Path, expected_ep: str) -> bool:
        if not cache_path.is_file():
            return False
        try:
            with np.load(cache_path, allow_pickle=False) as z:
                if "episode_path" not in z:
                    return False
                return str(z["episode_path"].item()) == expected_ep
        except Exception:
            return False

    # Filter to this rank's shard and skip only caches verified for the same episode path
    my_indices = [i for pos, i in enumerate(target_indices) if pos % world == rank]
    todo = [
        i for i in my_indices
        if not _skeleton_cache_valid(
            out_dir / f"{split_name}_{i:06d}.npz",
            str(Path(episodes[i]["path"]).resolve()),
        )
    ]
    skipped = len(my_indices) - len(todo)
    if not todo:
        return 0, skipped

    done = 0
    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=io_workers)

    def _load_one(idx: int):
        try:
            imgs, fx, fy = load_pair_rgb_and_fov(episodes[idx], img_hw)
            return idx, imgs, fx, fy, None
        except Exception as exc:
            return idx, None, None, None, str(exc)

    def _carve_and_save(item):
        idx, pos, cdir, fx, fy, depth, blk_id, dconf, sconf, px_cls = item
        skel = unproject_and_carve_multiview(
            pos, cdir, fx, fy, depth, blk_id, dconf, sconf, px_cls,
            air_class=air_class,
            num_classes=num_classes,
            step_inside=step_inside,
            carve_margin=carve_margin,
            free_vs_surf_ratio=0.70,
        )
        out_path = out_dir / f"{split_name}_{idx:06d}.npz"
        tmp_path = out_dir / f".tmp_{split_name}_{idx:06d}_{os.getpid()}.npz"
        np.savez_compressed(
            tmp_path,
            voxel_vis=skel["voxel_vis"].astype(np.int16),
            k_lock_surf=skel["k_lock_surf"].astype(bool),
            k_lock_free=skel["k_lock_free"].astype(bool),
            k_soft=skel["k_soft"].astype(bool),
            conf_surf=skel["conf_surf"].astype(np.float16),
            conf_free=skel["conf_free"].astype(np.float16),
            episode_path=np.array(str(Path(episodes[idx]["path"]).resolve())),
        )
        os.replace(tmp_path, out_path)
        return 1

    save_futures = []
    for start in range(0, len(todo), batch_size):
        chunk_ids = todo[start : start + batch_size]
        loaded = list(pool.map(_load_one, chunk_ids))
        valid = [x for x in loaded if x[4] is None]
        if not valid:
            continue
        x = torch.from_numpy(np.stack([v[1] for v in valid], axis=0)).to(device, non_blocking=True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = s1(x)
            blk_logits = out["block_logits"].float()
            mask_logits = out["mask_logits"].float()
            assert blk_logits.ndim == 5 and blk_logits.shape[2] == num_classes, (
                f"Unexpected block_logits shape {tuple(blk_logits.shape)} (expected [B,S,{num_classes},H,W])"
            )
            assert mask_logits.ndim == 5 and mask_logits.shape[2] == 3, (
                f"Unexpected mask_logits shape {tuple(mask_logits.shape)} (expected [B,S,3,H,W])"
            )
            blk_probs = F.softmax(blk_logits, dim=2)
            sconf, blk_id = blk_probs.max(dim=2)
            px_cls = mask_logits.argmax(dim=2)

        pos_np = out["cam_pos_vox"].float().cpu().numpy()
        dir_np = out["cam_dir"].float().cpu().numpy()
        dep_np = out["depth_local"].float().cpu().numpy()
        dconf_np = out["depth_conf"].float().cpu().numpy()
        sconf_np = sconf.float().cpu().numpy()
        blk_np = blk_id.cpu().numpy().astype(np.int64)
        px_np = px_cls.cpu().numpy().astype(np.int64)
        assert blk_np.shape == dep_np.shape == sconf_np.shape == px_np.shape, (
            f"Shape mismatch: blk={blk_np.shape} dep={dep_np.shape} sconf={sconf_np.shape} px={px_np.shape}"
        )
        assert int(blk_np.max()) < num_classes and int(px_np.max()) <= 2, (
            f"Out-of-range predictions: blk_max={int(blk_np.max())} px_max={int(px_np.max())}"
        )

        for bi, (idx, _, fx, fy, _) in enumerate(valid):
            save_futures.append(pool.submit(
                _carve_and_save,
                (idx, pos_np[bi], dir_np[bi], fx, fy, dep_np[bi], blk_np[bi], dconf_np[bi], sconf_np[bi], px_np[bi]),
            ))
        # Drain periodically so memory stays bounded
        if len(save_futures) >= io_workers * 4:
            for fut in save_futures:
                done += fut.result()
            save_futures.clear()
            if rank == 0 and done % 256 < batch_size * 4:
                rate = done / max(time.time() - t0, 1e-3)
                print(f"[Stage1-Skel {split_name} rank0] {done}/{len(todo)} ({rate:.1f}/s)", flush=True)

    for fut in save_futures:
        done += fut.result()
    pool.shutdown(wait=True)
    return done, skipped


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episode-index", type=Path, required=True)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--train-count", type=int, default=8192)
    p.add_argument("--val-samples", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--io-workers", type=int, default=8)
    p.add_argument("--step-inside", type=float, default=0.30)
    p.add_argument("--carve-margin", type=float, default=0.55)
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab = BlockVocabulary(args.vocabulary)
    payload = json.loads(args.episode_index.read_text())

    ck1 = torch.load(str(args.stage1_checkpoint), map_location="cpu", weights_only=False)
    s1_args = GlobalObserverArgs(**ck1["model_args"])
    s1 = GlobalObserver(s1_args, vggt_checkpoint=None)
    s1.load_state_dict(ck1["model"], strict=True)
    s1.to(device).eval().requires_grad_(False)
    img_hw = (int(s1_args.img_h), int(s1_args.img_w))

    # 1. Exact 64 val_id episodes matching Stage2CompletionDataset(split="val_id", max_samples=64)
    val_all = payload["splits"]["val_id"]
    val_sub_idxs = np.linspace(0, len(val_all) - 1, args.val_samples).round().astype(int)
    val_eps = [val_all[int(i)] for i in val_sub_idxs]
    t0 = time.time()
    vd, vs = process_split(
        s1, vocab.air_class, vocab.size, img_hw, val_eps, list(range(len(val_eps))),
        "val_id", args.out_dir, device, rank, world, args.batch_size, args.io_workers,
        args.step_inside, args.carve_margin,
    )
    if world > 1:
        dist.barrier()
    val_ks_mean = 0.0
    val_unique_non_air = 0
    if rank == 0:
        sample_ks, sample_classes = [], set()
        for vf in sorted(args.out_dir.glob("val_id_*.npz"))[:8]:
            with np.load(vf) as z:
                ks = z["k_lock_surf"].astype(bool)
                sample_ks.append(int(ks.sum()))
                sample_classes.update(np.unique(z["voxel_vis"][ks]).tolist())
        non_air = sorted(c for c in sample_classes if c != vocab.air_class)
        val_ks_mean = float(np.mean(sample_ks)) if sample_ks else 0.0
        val_unique_non_air = len(non_air)
        print(
            f"Stage1-Skel val_id done (rank0 wrote={vd}, skip={vs}) in {time.time()-t0:.1f}s | "
            f"sanity8: ks_mean={val_ks_mean:.1f} min={min(sample_ks) if sample_ks else 0} "
            f"max={max(sample_ks) if sample_ks else 0} unique_non_air={val_unique_non_air} sample={non_air[:10]}",
            flush=True,
        )
        assert val_unique_non_air >= 5 and val_ks_mean >= 300.0, (
            f"Stage1-Skel val_id sanity check FAILED: ks_mean={val_ks_mean:.1f}, unique_non_air={non_air}"
        )

    # 2. Stratified train subset across the full 41,074 train split
    train_all = payload["splits"]["train"]
    n_train = min(args.train_count, len(train_all))
    train_idxs = np.linspace(0, len(train_all) - 1, n_train).round().astype(int).tolist()
    t1 = time.time()
    td, ts = process_split(
        s1, vocab.air_class, vocab.size, img_hw, train_all, train_idxs,
        "train", args.out_dir, device, rank, world, args.batch_size, args.io_workers,
        args.step_inside, args.carve_margin,
    )
    if world > 1:
        dist.barrier()
    if rank == 0:
        n_val_files = len(list(args.out_dir.glob("val_id_*.npz")))
        n_trn_files = len(list(args.out_dir.glob("train_*.npz")))
        meta = {
            "builder_version": "v2fix_dim2",
            "val_id_sanity8_ks_mean": round(val_ks_mean, 1),
            "val_id_sanity8_unique_non_air": val_unique_non_air,
            "stage1_checkpoint": str(args.stage1_checkpoint.resolve()),
            "stage1_step": int(ck1.get("step", -1)),
            "episode_index": str(args.episode_index.resolve()),
            "step_inside": args.step_inside,
            "carve_margin": args.carve_margin,
            "val_id_cached": n_val_files,
            "train_cached": n_trn_files,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (args.out_dir / "skeleton_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"SKELETON_CACHE_COMPLETE val_id={n_val_files} train={n_trn_files} total={time.time()-t0:.1f}s", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
