"""Isolated View-0 cross-view anti-carving + low-overlap geometric guard for M1 DDA fusion.

Built directly on top of the shared ray-voting, carving, and finalization helpers in
``miworld.pipelines.dda_geometry``:
  1. Preserves View-0's own per-view self-carving (``free_vs_surf_ratio=0.70``) so flying ghost
     voxels near camera 0 are cleanly removed.
  2. Cross-view View-0 near-field protection: once a View-0 near-field (<6.5m) surface survives
     View-0's own self-carving, View 1 is never allowed to overwrite or carve it via cross-view
     free-space rays.
  3. Conflict-driven View-1 circuit breaker: monitors geometric contradictions where View-1 solid
     votes hit View-0 locked empty air (``conflict_rate``), dropping View 1 on severe conflict or
     restricting it outside View-0's observed volume on moderate conflict.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from miworld.pipelines.dda_geometry import (
    TILE_SIZE,
    _accumulate_multiview_evidence,
    _finalize_multiview_fusion,
)
from miworld.pipelines.world_fill import VGGTFill


def unproject_and_carve_multiview_guarded(
    cam_pos_vox: np.ndarray,
    cam_dir: np.ndarray,
    fov_x: np.ndarray,
    fov_y: np.ndarray,
    depth: np.ndarray,
    block_id: np.ndarray,
    depth_conf: np.ndarray,
    sem_conf: np.ndarray,
    pixel_class: np.ndarray,
    air_class: int,
    num_classes: int = 402,
    conf_thresh_lock: float = 0.55,
    conf_thresh_soft: float = 0.25,
    edge_grad_thresh: float = 1.5,
    step_inside: float = 0.30,
    carve_margin: float = 0.55,
    free_vs_surf_ratio: float = 0.70,
    max_dist: float = 36.0,
    hud_cut_fraction: float = 0.82,
    tile_size: int = TILE_SIZE,
    # Cross-view guard parameters (zero-GT):
    near_field_dist: float = 6.5,
    v1_drop_conflict_thresh: float = 0.20,
    v1_outside_conflict_thresh: float = 0.08,
    v1_low_agree_conflict_thresh: float = 0.04,
    v1_min_agree_rate: float = 0.35,
) -> dict[str, Any]:
    """Deterministic Stage-1 -> Stage-2 bridge with cross-view View-0 protection & conflict guard."""
    V = depth.shape[0]
    S = tile_size
    ev = _accumulate_multiview_evidence(
        cam_pos_vox, cam_dir, fov_x, fov_y, depth, block_id, depth_conf, sem_conf, pixel_class,
        air_class, num_classes=num_classes, conf_thresh_soft=conf_thresh_soft,
        edge_grad_thresh=edge_grad_thresh, step_inside=step_inside, carve_margin=carve_margin,
        free_vs_surf_ratio=free_vs_surf_ratio, max_dist=max_dist,
        hud_cut_fraction=hud_cut_fraction, tile_size=tile_size, track_v0_min_dist=True,
    )
    view_surf_id = ev["view_surf_id"]
    view_surf_conf = ev["view_surf_conf"]
    view_free_conf = ev["view_free_conf"]
    raw_surf_conf = ev["raw_surf_conf"]
    view_conflict = ev["view_conflict"]
    v0_min_dist = ev["v0_min_dist"]

    # View-0 priority fusion + cross-view near-field anti-carving + conflict circuit breaker
    v0_lock_surf = view_surf_conf[0] >= conf_thresh_lock
    v0_lock_free = (view_free_conf[0] >= conf_thresh_lock) & ~v0_lock_surf & ~view_conflict[0]
    v0_any_surf = view_surf_conf[0] >= conf_thresh_soft
    v0_near_lock = (v0_min_dist < near_field_dist) & v0_lock_surf
    v0_near_any = (v0_min_dist < near_field_dist) & v0_any_surf
    v0_seen = v0_any_surf | (view_free_conf[0] >= conf_thresh_soft)

    voxel_vis = np.full((S, S, S), air_class, dtype=np.int64)
    conf_surf = view_surf_conf[0].copy()
    conf_free = view_free_conf[0].copy()
    any_conflict = view_conflict[0].copy()
    max_raw_surf = raw_surf_conf[0].copy()
    k_lock_surf = v0_lock_surf.copy()
    k_lock_free = v0_lock_free.copy()
    voxel_vis[v0_any_surf] = view_surf_id[0, v0_any_surf]

    v0_free_strict = v0_lock_free & ~v0_any_surf
    view_guard_stats: list[dict[str, Any]] = []
    used_views = [0]
    v0_near_saved_from_v1 = 0

    for v in range(1, V):
        v_surf_any = view_surf_conf[v] >= conf_thresh_soft
        n_v_surf = int(v_surf_any.sum())
        n_v_in_v0_free = int((v_surf_any & v0_free_strict).sum())
        overlap_mask = v_surf_any & v0_any_surf
        n_v_overlap = int(overlap_mask.sum())
        n_v_agree = int((overlap_mask & (view_surf_id[v] == view_surf_id[0])).sum())

        conflict_rate = n_v_in_v0_free / max(n_v_surf, 1)
        overlap_rate = n_v_overlap / max(n_v_surf, 1)
        agree_rate = (n_v_agree / n_v_overlap) if n_v_overlap > 0 else 0.0

        drop_view = (
            (n_v_surf == 0)
            or (conflict_rate > v1_drop_conflict_thresh)
            or (n_v_overlap < 10 and n_v_in_v0_free >= 20)
            or (n_v_overlap >= 10 and agree_rate < 0.25 and conflict_rate > 0.10)
        )
        outside_only = (not drop_view) and (
            (conflict_rate > v1_outside_conflict_thresh)
            or (conflict_rate > v1_low_agree_conflict_thresh and n_v_overlap > 0 and agree_rate < v1_min_agree_rate)
            or (n_v_overlap < 15 and n_v_in_v0_free >= 8)
        )

        if drop_view:
            mode = "dropped_conflict"
        elif outside_only:
            mode = "outside_v0_only"
            used_views.append(v)
            max_raw_surf = np.where(~v0_seen, np.maximum(max_raw_surf, raw_surf_conf[v]), max_raw_surf)
            any_conflict |= view_conflict[v] & ~v0_seen

            v_surf_ok = v_surf_any & ~v0_seen & ~v0_lock_free & ~v0_lock_surf & ~v0_near_any
            take_v_surf = v_surf_ok & (view_surf_conf[v] > conf_surf)
            voxel_vis[take_v_surf] = view_surf_id[v, take_v_surf]
            conf_surf[take_v_surf] = view_surf_conf[v, take_v_surf]
            k_lock_surf |= take_v_surf & (view_surf_conf[v] >= conf_thresh_lock)

            v_free_ok = (view_free_conf[v] >= conf_thresh_soft) & ~v0_seen & ~k_lock_surf & ~v0_any_surf
            conf_free = np.where(v_free_ok, np.maximum(conf_free, view_free_conf[v]), conf_free)
            k_lock_free |= v_free_ok & (view_free_conf[v] >= conf_thresh_lock) & ~view_conflict[v]
        else:
            mode = "normal_guarded"
            used_views.append(v)
            max_raw_surf = np.maximum(max_raw_surf, raw_surf_conf[v])
            any_conflict |= view_conflict[v] & ~v0_near_lock

            v_surf_ok = v_surf_any & ~v0_lock_free & ~v0_lock_surf & ~v0_near_any
            take_v_surf = v_surf_ok & (view_surf_conf[v] > conf_surf)
            voxel_vis[take_v_surf] = view_surf_id[v, take_v_surf]
            conf_surf[take_v_surf] = view_surf_conf[v, take_v_surf]
            k_lock_surf |= take_v_surf & (view_surf_conf[v] >= conf_thresh_lock)

            v1_carve_attempt = (view_free_conf[v] >= conf_thresh_soft) & v0_near_any
            v0_near_saved_from_v1 += int(v1_carve_attempt.sum())

            v_free_ok = (view_free_conf[v] >= conf_thresh_soft) & ~k_lock_surf & ~v0_any_surf & ~v0_near_any
            conf_free = np.where(v_free_ok, np.maximum(conf_free, view_free_conf[v]), conf_free)
            k_lock_free |= v_free_ok & (view_free_conf[v] >= conf_thresh_lock) & ~view_conflict[v]

        view_guard_stats.append({
            "view": v,
            "mode": mode,
            "v_surf": n_v_surf,
            "v_in_v0_free": n_v_in_v0_free,
            "v_overlap": n_v_overlap,
            "v_agree": n_v_agree,
            "conflict_rate": round(conflict_rate, 4),
            "overlap_rate": round(overlap_rate, 4),
            "agree_rate": round(agree_rate, 4),
        })

    out: dict[str, Any] = _finalize_multiview_fusion(
        voxel_vis, conf_surf, conf_free, k_lock_surf, k_lock_free,
        any_conflict, max_raw_surf, cam_pos_vox, used_views, air_class,
        conf_thresh_lock=conf_thresh_lock, conf_thresh_soft=conf_thresh_soft,
        free_vs_surf_ratio=free_vs_surf_ratio, tile_size=tile_size,
        protected_surf=v0_near_lock,
    )
    out["guard_diagnostics"] = {
        "v0_near_protected": int(v0_near_lock.sum()),
        "v0_near_saved_from_v1": v0_near_saved_from_v1,
        "v0_saved_self_carve": 0,
        "v0_saved_global_carve": 0,
        "views": view_guard_stats,
    }
    return out


class GuardedVGGTFill(VGGTFill):
    """Drop-in VGGTFill subclass toggling View-0 cross-view near-field + low-overlap DDA guard."""

    def __init__(self, *args, enable_guard: bool = True, guard_kwargs: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.enable_guard = bool(enable_guard)
        self.guard_kwargs = dict(guard_kwargs or {})

    def _unproject_and_carve(
        self,
        cam_pos_vox: np.ndarray,
        cam_dir: np.ndarray,
        fov_x: np.ndarray,
        fov_y: np.ndarray,
        depth: np.ndarray,
        blk_id: np.ndarray,
        dconf: np.ndarray,
        sconf: np.ndarray,
        px_cls: np.ndarray,
    ) -> dict[str, Any]:
        if not self.enable_guard:
            return super()._unproject_and_carve(
                cam_pos_vox, cam_dir, fov_x, fov_y, depth, blk_id, dconf, sconf, px_cls
            )
        return unproject_and_carve_multiview_guarded(
            cam_pos_vox, cam_dir, fov_x, fov_y,
            depth, blk_id, dconf, sconf, px_cls,
            air_class=self.air_class,
            num_classes=self.s1_args.num_block_classes,
            step_inside=self.step_inside,
            carve_margin=self.carve_margin,
            free_vs_surf_ratio=self.free_vs_surf_ratio,
            **self.guard_kwargs,
        )
