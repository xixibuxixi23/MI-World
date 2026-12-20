"""Unified two-view dataset for VGGT-M1 Stage 1 (supports scenario-plan and split-JSONL episode roots).

Outputs canonicalized View-0 voxel-grid targets and exact 2D DDA supervision
(depth, first-hit block class, 3D pointmap, 3-class validity/entity mask, and
other-agent 3D position). Inference consumes ONLY the two RGB images.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from miworld.data.fill_dataset import (
    BlockVocabulary,
    EpisodeFillDataset,
    merge_observation_crops as _merge_observation_crops,
)
from miworld.pipelines.dda_geometry import (
    DEFAULT_FOV_Y_RAD,
    TILE_SIZE,
    canonicalize_scene,
    dda_raycast_numpy,
    default_fov_xy,
)


def merge_observation_crops(
    raw_cubes: np.ndarray,
    centers: np.ndarray,
    anchor: np.ndarray,
    vocab: BlockVocabulary,
    preferred_index: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge all agents' 49^3 crops at t0 into one 48^3 tile anchored at `anchor`."""
    return _merge_observation_crops(
        raw_cubes, centers, anchor, vocab, preferred_index=preferred_index, fill_value=vocab.air_class
    )


def _model_start_obs(data, manifest: dict) -> int:
    if manifest.get("model_start_observation") is not None or "action_source" in data:
        return EpisodeFillDataset._model_start(data, manifest)
    return 0


def _read_rgb(
    ep_dir: Path,
    agent_idx: int,
    frame_idx: int,
    video_files: list[str],
    out_hw: tuple[int, int],
) -> np.ndarray:
    """Read RGB image [3, H, W] float32 in [0, 1]. Prefers lossless initial PNG when frame_idx==0."""
    png_path = ep_dir / f"initial_rgb_agent{agent_idx}.png"
    frame = None
    if frame_idx == 0 and png_path.exists():
        frame = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    if frame is None:
        vname = video_files[agent_idx] if agent_idx < len(video_files) else f"rgb_agent{agent_idx}.mp4"
        cap = cv2.VideoCapture(str(ep_dir / vname))
        try:
            if frame_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {ep_dir / vname}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = out_hw
    if frame.shape[0] != h or frame.shape[1] != w:
        interp = cv2.INTER_AREA if (frame.shape[0] >= h and frame.shape[1] >= w) else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (w, h), interpolation=interp)
    return np.moveaxis(frame.astype(np.float32) / 255.0, -1, 0)


def _extract_entity_mask(
    instance_mask_hw: np.ndarray,
    out_hw: tuple[int, int],
    hud_cut_fraction: float = 0.82,
) -> np.ndarray:
    """Resize uint16 instance_mask to out_hw and return bool mask of dynamic entities + HUD."""
    # In Craftium/Luanti exports: 0 = static terrain/blocks, 65535 = sky/unrendered,
    # 1..65534 = dynamic entity render object IDs (players, mobs, attachments).
    ent = (instance_mask_hw > 0) & (instance_mask_hw < 65535)
    h, w = out_hw
    if ent.shape[0] != h or ent.shape[1] != w:
        # Use max-like dilation via INTER_AREA > 0 so thin entity edges are conservatively masked
        resized = cv2.resize(ent.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
        ent = resized > 0
    cut_row = int(round(h * hud_cut_fraction))
    ent[cut_row:, :] = True
    return ent


def _scan_split_dir_episodes(
    source_name: str,
    sp_dir: Path,
    *,
    max_items: int = 0,
    dedup_cf: bool = True,
) -> list[dict]:
    """Scan a collected split directory (e.g. from `collect-scenario-plan`) directly."""
    records: list[dict] = []
    seen_cf: set[str] = set()
    if not sp_dir.is_dir():
        return records
    for ep_dir in sorted(sp_dir.iterdir()):
        if not ep_dir.is_dir() or ep_dir.name.startswith("_"):
            continue
        manifest_p = ep_dir / "manifest.json"
        if not manifest_p.is_file() or not (ep_dir / "data.npz").is_file():
            continue
        val_p = ep_dir / "validation.json"
        if val_p.is_file():
            try:
                val_meta = json.loads(val_p.read_text(encoding="utf-8"))
                if val_meta.get("usable") is False:
                    continue
            except Exception:
                continue
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        na = int(manifest.get("num_agents") or len(manifest.get("agent_kinds") or {}))
        if na < 2:
            continue
        if dedup_cf:
            cf_key = str(
                manifest.get("counterfactual_group_id")
                or manifest.get("world_seed")
                or manifest.get("episode_seed")
                or ep_dir.name
            )
            if cf_key in seen_cf:
                continue
            seen_cf.add(cf_key)
        videos = manifest.get("agent_video_files") or [f"rgb_agent{i}.mp4" for i in range(na)]
        res = manifest.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            height, width = int(res[0]), int(res[1])
        else:
            width = int(manifest.get("width", 640))
            height = int(manifest.get("height", 360))
        records.append({
            "source": source_name,
            "path": str(ep_dir),
            "num_agents": na,
            "video_files": list(videos),
            "width": width,
            "height": height,
            "model_start": manifest.get("model_start_observation"),
            "family": (
                manifest.get("activity")
                or manifest.get("episode_type")
                or manifest.get("episode_family")
                or manifest.get("simple_task_family")
                or "unknown"
            ),
        })
        if max_items and len(records) >= max_items:
            break
    return records


def build_frozen_episode_index(
    roots: list[tuple[str, str]],
    output_path: str | Path,
    splits: tuple[str, ...] = ("train", "val_id"),
    max_per_root_split: int = 0,
    dedup_build_v2_cf: bool = True,
) -> dict:
    """Build an immutable episode index supporting plan.jsonl, split-JSONL, and raw collected directories."""
    import os

    index: dict[str, list[dict]] = {sp: [] for sp in splits}
    counts: dict[str, dict[str, int]] = {}
    for source_name, root_str in roots:
        root = Path(root_str)
        counts[source_name] = {}
        plan_path = root / "plan.jsonl" if (root / "plan.jsonl").is_file() else root.parent / "plan.jsonl"

        if plan_path.is_file():
            # Fast path for plan.jsonl roots (both legacy 6-digit and collect-scenario-plan 8-digit dirs)
            dir_by_exact: dict[str, dict[str, Path]] = {}
            dir_by_prefix: dict[str, dict[int, Path]] = {}
            split_dirs: dict[str, list[Path]] = {}
            for sp in splits:
                candidates = []
                for cand in (root / sp, root / "episodes" / sp):
                    if cand.is_dir() and cand.resolve() not in {p.resolve() for p in candidates}:
                        candidates.append(cand)
                split_dirs[sp] = candidates
                exact_map: dict[str, Path] = {}
                prefix_map: dict[int, Path] = {}
                for sp_dir in candidates:
                    for name in sorted(os.listdir(sp_dir)):
                        ep_p = sp_dir / name
                        if not ep_p.is_dir() or name.startswith("_"):
                            continue
                        exact_map[name] = ep_p
                        head = name.split("_", 1)[0]
                        if head.isdigit():
                            prefix_map.setdefault(int(head), ep_p)
                dir_by_exact[sp] = exact_map
                dir_by_prefix[sp] = prefix_map

            seen_cf: dict[str, set[str]] = {sp: set() for sp in splits}
            added_cnt = {sp: 0 for sp in splits}
            with plan_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sp = row.get("split")
                    if sp not in dir_by_exact:
                        continue
                    ep_idx = int(row["episode_index"])
                    ep_name_6 = f"{ep_idx:06d}"
                    ep_dir = (
                        dir_by_exact[sp].get(ep_name_6)
                        or dir_by_prefix[sp].get(ep_idx)
                        or dir_by_prefix[sp].get(ep_idx + 1)
                    )
                    if ep_dir is None or not (ep_dir / "data.npz").is_file():
                        continue
                    manifest = {}
                    manifest_p = ep_dir / "manifest.json"
                    if manifest_p.is_file():
                        try:
                            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                        except Exception:
                            manifest = {}
                    # Verify plan_episode_index when present to avoid +1 off-by-one ambiguity
                    if manifest.get("plan_episode_index") is not None and int(manifest["plan_episode_index"]) != ep_idx:
                        # Try the alternate mapping if prefix matched the wrong episode
                        alt = dir_by_prefix[sp].get(ep_idx + 1) if ep_dir == dir_by_prefix[sp].get(ep_idx) else None
                        if alt is None or not (alt / "manifest.json").is_file():
                            continue
                        try:
                            alt_m = json.loads((alt / "manifest.json").read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        if alt_m.get("plan_episode_index") is not None and int(alt_m["plan_episode_index"]) != ep_idx:
                            continue
                        ep_dir, manifest = alt, alt_m
                    na = int(
                        row.get("num_agents")
                        or len(row.get("agent_kinds") or {})
                        or manifest.get("num_agents")
                        or len(manifest.get("agent_kinds") or {})
                    )
                    if na < 2:
                        continue
                    if dedup_build_v2_cf:
                        cf_key = str(
                            row.get("counterfactual_group_id")
                            or row.get("world_seed")
                            or row.get("episode_seed")
                            or ep_dir.name
                        )
                        if cf_key in seen_cf[sp]:
                            continue
                        seen_cf[sp].add(cf_key)
                    if max_per_root_split and added_cnt[sp] >= max_per_root_split:
                        continue
                    videos = manifest.get("agent_video_files") or [f"rgb_agent{i}.mp4" for i in range(na)]
                    index[sp].append({
                        "source": source_name,
                        "path": str(ep_dir),
                        "num_agents": na,
                        "video_files": list(videos),
                        "width": int(manifest.get("width", 640)),
                        "height": int(manifest.get("height", 360)),
                        "model_start": manifest.get("model_start_observation"),
                        "family": (
                            row.get("activity")
                            or row.get("episode_type")
                            or row.get("simple_task_family")
                            or manifest.get("episode_family")
                            or "unknown"
                        ),
                    })
                    added_cnt[sp] += 1

            # Fallback to direct directory scan for any split where plan.jsonl matched 0 episodes
            for sp in splits:
                if added_cnt[sp] == 0 and split_dirs[sp]:
                    scanned: list[dict] = []
                    for sp_dir in split_dirs[sp]:
                        remaining = max(0, max_per_root_split - len(scanned)) if max_per_root_split else 0
                        scanned.extend(_scan_split_dir_episodes(
                            source_name, sp_dir, max_items=remaining, dedup_cf=dedup_build_v2_cf,
                        ))
                        if max_per_root_split and len(scanned) >= max_per_root_split:
                            break
                    index[sp].extend(scanned)
                    added_cnt[sp] = len(scanned)
                counts[source_name][sp] = added_cnt[sp]
        else:
            # Split-JSONL fast path, with automatic directory scan fallback for collected scenario directories
            for sp in splits:
                jsonl_path = root / f"{sp}.jsonl"
                sp_dir = root / sp
                if jsonl_path.is_file() and sp_dir.is_dir():
                    present = set(os.listdir(sp_dir))
                    added = 0
                    with jsonl_path.open(encoding="utf-8") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            ep_id = row.get("episode_id")
                            if not ep_id or ep_id not in present:
                                continue
                            na = int(row.get("num_agents") or len(row.get("agent_kinds") or {}))
                            if na < 2:
                                m_p = sp_dir / ep_id / "manifest.json"
                                if m_p.is_file():
                                    try:
                                        m = json.loads(m_p.read_text(encoding="utf-8"))
                                        na = int(m.get("num_agents") or len(m.get("agent_kinds") or {}))
                                    except Exception:
                                        na = 0
                            if na < 2:
                                continue
                            res = row.get("resolution") or [360, 640]
                            index[sp].append({
                                "source": source_name,
                                "path": str(sp_dir / ep_id),
                                "num_agents": na,
                                "video_files": [f"rgb_agent{i}.mp4" for i in range(na)],
                                "width": int(res[1]),
                                "height": int(res[0]),
                                "model_start": None,
                                "family": row.get("task_family") or row.get("activity") or "unknown",
                            })
                            added += 1
                            if max_per_root_split and added >= max_per_root_split:
                                break
                    counts[source_name][sp] = added
                else:
                    scanned: list[dict] = []
                    seen_dirs: set[Path] = set()
                    for cand in (root / sp, root / "episodes" / sp):
                        if not cand.is_dir():
                            continue
                        resolved = cand.resolve()
                        if resolved in seen_dirs:
                            continue
                        seen_dirs.add(resolved)
                        remaining = max(0, max_per_root_split - len(scanned)) if max_per_root_split else 0
                        scanned.extend(_scan_split_dir_episodes(
                            source_name, cand, max_items=remaining, dedup_cf=dedup_build_v2_cf,
                        ))
                        if max_per_root_split and len(scanned) >= max_per_root_split:
                            break
                    index[sp].extend(scanned)
                    counts[source_name][sp] = len(scanned)

    payload = {
        "schema": "m1-vggt-episode-index-v1",
        "sources": {name: root_str for name, root_str in roots},
        "counts": counts,
        "splits": index,
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(out)
    return payload


class GlobalObserverDataset(Dataset):
    """Two-view canonical voxel-grid dataset with online exact DDA 2D targets."""

    def __init__(
        self,
        index_path: str | Path,
        vocabulary_path: str | Path,
        split: str = "train",
        img_hw: tuple[int, int] = (294, 518),
        sup_hw: tuple[int, int] = (147, 259),
        max_samples: int = 0,
        both_directions: bool = True,
        hud_cut_fraction: float = 0.82,
        max_depth: float = 36.0,
        return_voxels: bool = False,
    ):
        self.vocab = BlockVocabulary(vocabulary_path)
        payload = json.loads(Path(index_path).read_text())
        episodes = payload["splits"][split]
        self.split = split
        self.img_hw = img_hw
        self.sup_hw = sup_hw
        self.hud_cut_fraction = float(hud_cut_fraction)
        self.max_depth = float(max_depth)
        self.return_voxels = bool(return_voxels)

        # Build (episode_record, view0_idx, view1_idx) pairs
        items: list[tuple[dict, int, int]] = []
        for rec in episodes:
            na = int(rec["num_agents"])
            if both_directions:
                # Include (0, 1) and (1, 0); for 3+ agents also (0, 2)
                items.append((rec, 0, 1))
                items.append((rec, 1, 0))
                if na >= 3:
                    items.append((rec, 0, 2))
            else:
                items.append((rec, 0, 1))
        if max_samples and len(items) > max_samples:
            idxs = np.linspace(0, len(items) - 1, max_samples).round().astype(int)
            items = [items[int(i)] for i in idxs]
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        for attempt in range(4):
            try:
                return self._load_item((idx + attempt * 131) % len(self.items))
            except Exception:
                if attempt == 3:
                    raise

    def _load_item(self, idx: int) -> dict[str, torch.Tensor]:
        rec, v0, v1 = self.items[idx]
        ep_dir = Path(rec["path"])
        order = [v0, v1]

        with np.load(ep_dir / "data.npz", allow_pickle=False) as d:
            obs = _model_start_obs(d, {"model_start_observation": rec.get("model_start")})
            obs = min(obs, len(d["cam_pos"]) - 1)

            raw_cubes = np.asarray(d["obs_voxel_mt"][obs])  # [N, 49, 49, 49, 2]
            centers = np.asarray(d["obs_voxel_center"][obs], dtype=np.int64)  # [N, 3]
            cam_pos_all = np.asarray(d["cam_pos"][obs], dtype=np.float32)
            cam_dir_all = np.asarray(d["cam_dir"][obs], dtype=np.float32)

            if "fov_x" in d and "fov_y" in d:
                fov_x = np.asarray(d["fov_x"][obs, order], dtype=np.float32)
                fov_y = np.asarray(d["fov_y"][obs, order], dtype=np.float32)
            else:
                fx, fy = default_fov_xy(rec["width"], rec["height"], DEFAULT_FOV_Y_RAD)
                fov_x = np.array([fx, fx], dtype=np.float32)
                fov_y = np.array([fy, fy], dtype=np.float32)

            # Extract pixel-perfect entity masks if available
            inst_masks = None
            if "instance_mask" in d:
                inst_masks = np.asarray(d["instance_mask"][obs, order])  # [2, H_raw, W_raw]

            # Player positions for mutual-visibility auxiliary supervision
            player_pos = (
                np.asarray(d["player_pos"][obs, order], dtype=np.float32)
                if "player_pos" in d
                else cam_pos_all[order] - np.array([0.0, 0.0, 1.5], dtype=np.float32)
            )

        # Merge all agents' crops into shared 48^3 anchored at view0
        anchor = centers[v0]
        vox_cls, vox_val = merge_observation_crops(raw_cubes, centers, anchor, self.vocab, preferred_index=v0)

        # Canonicalize into View-0 voxel-grid gauge
        canon = canonicalize_scene(
            vox_cls,
            vox_val,
            cam_pos_all[order],
            cam_dir_all[order],
            anchor,
            air_class=self.vocab.air_class,
            extra_points_world=player_pos,
        )
        gt_vox = canon["voxel_classes"]
        gt_val = canon["voxel_valid"]
        cam_pos_vox = canon["cam_pos_vox"]  # [2, 3] in [0, 48]^3
        cam_dir = canon["cam_dir"]          # [2, 3] unit ENU
        player_pos_vox = canon["extra_points_vox"]  # [2, 3]

        # Read RGB images [2, 3, H_img, W_img] in [0, 1]
        imgs = np.stack([
            _read_rgb(ep_dir, agent_i, obs, rec["video_files"], self.img_hw)
            for agent_i in order
        ], axis=0)

        # Exact 2D DDA ground-truth targets at sup_hw (147 x 259)
        H_s, W_s = self.sup_hw
        gt_depth = np.zeros((2, H_s, W_s), dtype=np.float32)
        gt_block = np.full((2, H_s, W_s), self.vocab.air_class, dtype=np.int64)
        gt_pointmap = np.zeros((2, H_s, W_s, 3), dtype=np.float32)
        gt_px_class = np.ones((2, H_s, W_s), dtype=np.int64)  # default 1=sky_or_far
        gt_hit_static = np.zeros((2, H_s, W_s), dtype=bool)
        other_agent_vis = np.zeros((2,), dtype=bool)

        cut_row = int(round(H_s * self.hud_cut_fraction))
        for v in range(2):
            dda = dda_raycast_numpy(
                gt_vox,
                gt_val,
                cam_pos_vox[v],
                cam_dir[v],
                float(fov_x[v]),
                float(fov_y[v]),
                H_s,
                W_s,
                air_class=self.vocab.air_class,
                max_dist=self.max_depth,
            )
            gt_depth[v] = np.clip(dda["depth"], 0.25, self.max_depth)
            gt_block[v] = dda["block_id"]
            gt_pointmap[v] = dda["pointmap"]

            if inst_masks is not None:
                ent_mask = _extract_entity_mask(inst_masks[v], (H_s, W_s), self.hud_cut_fraction)
                # Check if other player is visible above HUD
                other_agent_vis[v] = bool(ent_mask[:cut_row].sum() >= 12)
            else:
                ent_mask = np.zeros((H_s, W_s), dtype=bool)
                ent_mask[cut_row:, :] = True

            # Pixel class: 0 = static_world_hit, 1 = sky_or_far, 2 = dynamic_entity_or_hud
            # Pixels that hit unobserved voxel boundary (hit_unknown) are ignored (-1)
            px_cls = np.ones((H_s, W_s), dtype=np.int64)
            px_cls[dda["hit"]] = 0
            px_cls[dda["hit_unknown"]] = -1
            px_cls[ent_mask] = 2
            gt_px_class[v] = px_cls
            gt_hit_static[v] = (px_cls == 0)

        # Other-agent 3D center in canonical voxel coords: for view 0 -> player 1; for view 1 -> player 0
        other_pos_vox = np.stack([player_pos_vox[1], player_pos_vox[0]], axis=0)
        # Eye-level center (~+0.9 blocks above feet)
        other_pos_vox[:, 2] += 0.9

        sample = {
            "images": torch.from_numpy(imgs),                        # [2, 3, H_img, W_img]
            "cam_pos_vox": torch.from_numpy(cam_pos_vox),            # [2, 3]
            "cam_dir": torch.from_numpy(cam_dir),                    # [2, 3]
            "fov_x": torch.from_numpy(fov_x),                        # [2]
            "fov_y": torch.from_numpy(fov_y),                        # [2]
            "gt_depth": torch.from_numpy(gt_depth),                  # [2, H_s, W_s]
            "gt_block": torch.from_numpy(gt_block),                  # [2, H_s, W_s]
            "gt_pointmap": torch.from_numpy(gt_pointmap),            # [2, H_s, W_s, 3]
            "gt_px_class": torch.from_numpy(gt_px_class),            # [2, H_s, W_s]
            "gt_hit_static": torch.from_numpy(gt_hit_static),        # [2, H_s, W_s]
            "other_agent_pos_vox": torch.from_numpy(other_pos_vox),  # [2, 3]
            "other_agent_vis": torch.from_numpy(other_agent_vis),    # [2]
            "index": torch.tensor(idx, dtype=torch.int64),
        }
        if self.return_voxels:
            sample["gt_voxels"] = torch.from_numpy(gt_vox)
            sample["gt_valid"] = torch.from_numpy(gt_val)
        return sample
