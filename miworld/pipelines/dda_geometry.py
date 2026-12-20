"""Exact 3D voxel DDA, canonical voxel-grid gauge, and 2D->3D visible world fusion.

Coordinate contract (matches miworld/geometry.py, fill_dataset.py, renderer_dataset.py):
- A 48^3 tile centered at integer `anchor` covers world integer block centers
  [anchor - 24, anchor + 23].
- Integer block (i, j, k) in {0..47}^3 occupies the unit cube [i, i+1) x [j, j+1) x [k, k+1)
  in local voxel coordinates `u = world - (anchor - 24.5)`.
- Normalized cube coordinates are `p_norm = (world - (anchor - 0.5)) / 48.0`,
  so `u = p_norm * 48.0 + 24.0` and `p_norm = (u - 24.0) / 48.0`.
- World +Z is Up (ENU). Cameras are roll-free:
  forward = unit(cam_dir), right = unit(forward x +Z), up = unit(right x forward).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

TILE_SIZE = 48
TILE_CENTER_INDEX = 24
DEFAULT_FOV_Y_RAD = math.radians(72.0)


def default_fov_xy(width: int = 640, height: int = 360, fov_y: float = DEFAULT_FOV_Y_RAD) -> tuple[float, float]:
    fov_x = 2.0 * math.atan((float(width) / float(height)) * math.tan(fov_y * 0.5))
    return fov_x, fov_y


def _shift_xy_without_wrap(value: np.ndarray, shift_x: int, shift_y: int, fill_value: int = 0) -> np.ndarray:
    result = np.full_like(value, fill_value)
    sx = slice(max(0, -shift_x), min(value.shape[0], value.shape[0] - shift_x))
    sy = slice(max(0, -shift_y), min(value.shape[1], value.shape[1] - shift_y))
    tx = slice(max(0, shift_x), min(value.shape[0], value.shape[0] + shift_x))
    ty = slice(max(0, shift_y), min(value.shape[1], value.shape[1] + shift_y))
    result[tx, ty] = value[sx, sy]
    return result


def canonical_rotate_tile(
    value: np.ndarray, quarter_turns: int, fill_value: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a 48^3 tile by -quarter_turns * 90 deg around +Z, fixing index (24, 24)."""
    q = int(quarter_turns) % 4
    if q == 0:
        return value.copy(), np.zeros(2, dtype=np.int64)
    rotated = np.rot90(value, k=-q, axes=(0, 1)).copy()
    marker = np.zeros(value.shape[:2], dtype=bool)
    marker[TILE_CENTER_INDEX, TILE_CENTER_INDEX] = True
    marker = np.rot90(marker, k=-q, axes=(0, 1))
    loc = np.argwhere(marker)[0]
    shift = np.asarray((TILE_CENTER_INDEX, TILE_CENTER_INDEX), dtype=np.int64) - loc
    shifted = _shift_xy_without_wrap(rotated, int(shift[0]), int(shift[1]), fill_value=fill_value)
    return shifted, shift


def canonicalize_scene(
    voxel_classes: np.ndarray,
    voxel_valid: np.ndarray,
    cam_pos_world: np.ndarray,
    cam_dir_world: np.ndarray,
    anchor: np.ndarray,
    air_class: int,
    extra_points_world: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Transform scene into View-0 canonical voxel-grid gauge.

    Returns positions in local voxel coordinates `u in [0, 48]^3` (where integer cell
    i spans [i, i+1)) as well as normalized cube coordinates `p_norm = (u - 24) / 48`.
    View 0 horizontal yaw falls in [-pi/4, +pi/4] (facing +X quadrant), and View 0's
    anchor cell remains at index (24, 24, 24) (center 24.5 in local voxel coords).
    """
    cam_dir = np.asarray(cam_dir_world, dtype=np.float64)
    norms = np.linalg.norm(cam_dir, axis=-1, keepdims=True)
    cam_dir = cam_dir / np.clip(norms, 1e-8, None)

    anchor_f = np.asarray(anchor, dtype=np.float64)
    # Centered coordinates relative to geometric center (anchor - 0.5)
    pos_centered = np.asarray(cam_pos_world, dtype=np.float64) - (anchor_f - 0.5)

    yaw0 = math.atan2(float(cam_dir[0, 1]), float(cam_dir[0, 0]))
    quarter_turns = int(np.rint(yaw0 / (0.5 * math.pi)))
    angle = -quarter_turns * 0.5 * math.pi
    c, s = math.cos(angle), math.sin(angle)
    rot = np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)

    pos_rot = pos_centered @ rot.T
    dir_rot = cam_dir @ rot.T
    dir_rot /= np.clip(np.linalg.norm(dir_rot, axis=-1, keepdims=True), 1e-8, None)

    vox_rot, shift = canonical_rotate_tile(voxel_classes, quarter_turns, fill_value=air_class)
    val_rot, _ = canonical_rotate_tile(voxel_valid.astype(np.uint8), quarter_turns, fill_value=0)
    pos_rot[:, :2] += shift[None, :].astype(np.float64)

    # Local continuous voxel coordinates: cell i occupies [i, i+1), center at i+0.5
    pos_vox = pos_rot + (TILE_SIZE * 0.5)
    pos_norm = pos_rot / float(TILE_SIZE)

    out = {
        "voxel_classes": vox_rot.astype(np.int64),
        "voxel_valid": val_rot.astype(bool),
        "cam_pos_vox": pos_vox.astype(np.float32),
        "cam_pos_norm": pos_norm.astype(np.float32),
        "cam_dir": dir_rot.astype(np.float32),
        "quarter_turns": np.int64(quarter_turns),
        "shift": shift.astype(np.int64),
    }
    if extra_points_world is not None:
        pts_centered = np.asarray(extra_points_world, dtype=np.float64) - (anchor_f - 0.5)
        pts_rot = pts_centered @ rot.T
        pts_rot[..., :2] += shift.astype(np.float64)
        out["extra_points_vox"] = (pts_rot + TILE_SIZE * 0.5).astype(np.float32)
    return out


def cam_dir_to_yaw_pitch(direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ENU unit vector [..., 3] -> (yaw, pitch) in radians."""
    d = F.normalize(direction.float(), dim=-1, eps=1e-6)
    yaw = torch.atan2(d[..., 1], d[..., 0])
    pitch = torch.asin(d[..., 2].clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    return yaw, pitch


def yaw_pitch_to_cam_dir(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """Convert (yaw, pitch) in radians -> roll-free ENU unit forward vector [..., 3]."""
    cp = torch.cos(pitch)
    return torch.stack((cp * torch.cos(yaw), cp * torch.sin(yaw), torch.sin(pitch)), dim=-1)


def camera_basis_enu(direction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return roll-free ENU basis (right, up, forward), each [..., 3]."""
    forward = F.normalize(direction.float(), dim=-1, eps=1e-6)
    world_up = torch.zeros_like(forward)
    world_up[..., 2] = 1.0
    right = torch.linalg.cross(forward, world_up, dim=-1)
    alt_up = torch.zeros_like(forward)
    alt_up[..., 1] = 1.0
    alt_right = torch.linalg.cross(forward, alt_up, dim=-1)
    right = torch.where(right.square().sum(-1, keepdim=True) < 1e-8, alt_right, right)
    right = F.normalize(right, dim=-1, eps=1e-6)
    up = F.normalize(torch.linalg.cross(right, forward, dim=-1), dim=-1, eps=1e-6)
    return right, up, forward


def world_camera_rays(
    cam_dir: torch.Tensor,
    fov_x: torch.Tensor,
    fov_y: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Return unit ENU ray directions [..., H, W, 3] for pixel centers."""
    right, up, forward = camera_basis_enu(cam_dir)
    device, dtype = forward.device, forward.dtype
    xx = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (2.0 / width) - 1.0
    yy = 1.0 - (torch.arange(height, device=device, dtype=dtype) + 0.5) * (2.0 / height)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")  # [H, W]
    tx = torch.tan(fov_x.float() * 0.5)[..., None, None] * grid_x
    ty = torch.tan(fov_y.float() * 0.5)[..., None, None] * grid_y
    rays = (
        forward[..., None, None, :]
        + tx[..., None] * right[..., None, None, :]
        + ty[..., None] * up[..., None, None, :]
    )
    return F.normalize(rays, dim=-1, eps=1e-6)


def dda_raycast_numpy(
    voxel_classes: np.ndarray,
    voxel_valid: np.ndarray,
    cam_pos_vox: np.ndarray,
    cam_dir: np.ndarray,
    fov_x: float,
    fov_y: float,
    height: int,
    width: int,
    air_class: int,
    max_steps: int = 160,
    max_dist: float = 48.0,
) -> dict[str, np.ndarray]:
    """Exact 3D Amanatides-Woo Voxel DDA for one camera over a 48^3 tile.

    Matches audit_m1_raw_alignment.py exact unit-cube voxel intersections.
    Returns:
      block_id: [H, W] int64 (air_class if no hit)
      depth:    [H, W] float32 (ray distance in blocks; max_dist if no hit)
      hit:      [H, W] bool (True if hit a valid non-air block inside [0,48)^3)
      hit_unknown: [H, W] bool (True if ray hit an invalid/unobserved cell first)
      pointmap: [H, W, 3] float32 (hit point in local voxel coords [0, 48]^3)
      rays:     [H, W, 3] float32 (unit ENU ray directions)
    """
    S = voxel_classes.shape[0]
    f = np.asarray(cam_dir, dtype=np.float64)
    f = f / max(float(np.linalg.norm(f)), 1e-10)
    r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, np.array([0.0, 1.0, 0.0]))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    u = u / np.linalg.norm(u)

    xx, yy = np.meshgrid(
        (np.arange(width, dtype=np.float64) + 0.5) * (2.0 / width) - 1.0,
        1.0 - (np.arange(height, dtype=np.float64) + 0.5) * (2.0 / height),
    )
    d = (
        f[None, None, :]
        + (xx * math.tan(fov_x * 0.5))[..., None] * r[None, None, :]
        + (yy * math.tan(fov_y * 0.5))[..., None] * u[None, None, :]
    )
    d = d.reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    N = d.shape[0]

    origin = np.asarray(cam_pos_vox, dtype=np.float64)
    inv = np.divide(1.0, d, out=np.full_like(d, np.inf), where=np.abs(d) > 1e-10)
    t0 = (0.0 - origin[None, :]) * inv
    t1 = (float(S) - origin[None, :]) * inv
    tmin = np.minimum(t0, t1).max(axis=1)
    tmax = np.maximum(t0, t1).min(axis=1)
    enter = np.maximum(tmin, 0.0)
    leave = np.minimum(tmax, float(max_dist))

    live = leave > enter
    t = enter + 1e-6
    cell = np.floor(origin[None, :] + t[:, None] * d).astype(np.int32)
    step = np.where(d >= 0.0, 1, -1).astype(np.int32)

    out_id = np.full(N, air_class, dtype=np.int64)
    out_depth = np.full(N, float(max_dist), dtype=np.float32)
    out_hit = np.zeros(N, dtype=bool)
    out_unknown = np.zeros(N, dtype=bool)

    for _ in range(max_steps):
        active = np.flatnonzero(
            live
            & (cell[:, 0] >= 0) & (cell[:, 0] < S)
            & (cell[:, 1] >= 0) & (cell[:, 1] < S)
            & (cell[:, 2] >= 0) & (cell[:, 2] < S)
            & (t <= leave)
        )
        if active.size == 0:
            break
        cx, cy, cz = cell[active, 0], cell[active, 1], cell[active, 2]
        val = voxel_valid[cx, cy, cz]
        cls = voxel_classes[cx, cy, cz]

        unk = active[~val]
        if unk.size:
            out_unknown[unk] = True
            live[unk] = False

        hit_mask = val & (cls != air_class)
        hit_idx = active[hit_mask]
        if hit_idx.size:
            out_id[hit_idx] = cls[hit_mask]
            out_depth[hit_idx] = t[hit_idx].astype(np.float32)
            out_hit[hit_idx] = True
            live[hit_idx] = False

        cont = active[live[active]]
        if cont.size == 0:
            break
        boundary = cell[cont] + (step[cont] > 0).astype(np.int32)
        nxt = np.where(
            np.abs(d[cont]) > 1e-10,
            (boundary - origin[None, :]) * inv[cont],
            np.inf,
        )
        axis = nxt.argmin(axis=1)
        t[cont] = nxt[np.arange(cont.size), axis] + 1e-6
        cell[cont, axis] += step[cont, axis]

    pts = origin[None, :] + out_depth[:, None].astype(np.float64) * d
    return {
        "block_id": out_id.reshape(height, width),
        "depth": out_depth.reshape(height, width),
        "hit": out_hit.reshape(height, width),
        "hit_unknown": out_unknown.reshape(height, width),
        "pointmap": pts.reshape(height, width, 3).astype(np.float32),
        "rays": d.reshape(height, width, 3).astype(np.float32),
    }


def dda_visible_masks_numpy(
    voxel_classes: np.ndarray,
    voxel_valid: np.ndarray,
    cam_pos_vox: np.ndarray,
    cam_dir: np.ndarray,
    fov_x: np.ndarray,
    fov_y: np.ndarray,
    air_class: int,
    height: int = 90,
    width: int = 160,
    hud_cut_fraction: float = 0.82,
    max_dist: float = 36.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact deduplicated visible surface and visible free-space 48^3 masks."""
    S = voxel_classes.shape[0]
    surface = np.zeros((S, S, S), dtype=bool)
    free = np.zeros((S, S, S), dtype=bool)
    cut_row = int(round(height * hud_cut_fraction))

    for v in range(cam_pos_vox.shape[0]):
        res = dda_raycast_numpy(
            voxel_classes,
            voxel_valid,
            cam_pos_vox[v],
            cam_dir[v],
            float(fov_x[v]),
            float(fov_y[v]),
            height,
            width,
            air_class,
            max_dist=max_dist,
        )
        rays = res["rays"][:cut_row].reshape(-1, 3)
        depths = res["depth"][:cut_row].reshape(-1)
        hits = res["hit"][:cut_row].reshape(-1)
        unk = res["hit_unknown"][:cut_row].reshape(-1)
        origin = cam_pos_vox[v].astype(np.float64)

        # Mark surface voxels from hit points slightly inside the hit cube
        if hits.any():
            hit_pts = origin[None, :] + (depths[hits, None] + 1e-3) * rays[hits]
            ijk = np.floor(hit_pts).astype(np.int32)
            ok = (ijk >= 0).all(1) & (ijk < S).all(1)
            ijk = ijk[ok]
            surface[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

        # Carve free space along rays before hit (excluding rays that hit unknown first)
        valid_rays = ~unk
        if valid_rays.any():
            r_sub = rays[valid_rays]
            d_end = np.where(hits[valid_rays], np.maximum(depths[valid_rays] - 0.05, 0.0), max_dist)
            # Vectorized sub-voxel march at 0.35-block step along each ray
            steps = np.arange(0.2, max_dist, 0.35, dtype=np.float64)
            # Process in chunks to keep memory tiny
            for start in range(0, len(r_sub), 2048):
                rc = r_sub[start : start + 2048]
                dc = d_end[start : start + 2048]
                pts = origin[None, None, :] + steps[None, :, None] * rc[:, None, :]
                in_range = steps[None, :] < dc[:, None]
                ijk = np.floor(pts).astype(np.int32)
                in_box = in_range & (ijk >= 0).all(-1) & (ijk < S).all(-1)
                if in_box.any():
                    pts_ijk = ijk[in_box]
                    free[pts_ijk[:, 0], pts_ijk[:, 1], pts_ijk[:, 2]] = True

    # Enforce strict disjointness and validity
    surface &= voxel_valid & (voxel_classes != air_class)
    free &= voxel_valid & (voxel_classes == air_class) & ~surface
    return surface, free


def _accumulate_multiview_evidence(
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
    *,
    num_classes: int = 402,
    conf_thresh_soft: float = 0.25,
    edge_grad_thresh: float = 1.5,
    step_inside: float = 0.30,
    carve_margin: float = 0.60,
    free_vs_surf_ratio: float = 0.70,
    max_dist: float = 36.0,
    hud_cut_fraction: float = 0.82,
    tile_size: int = TILE_SIZE,
    track_v0_min_dist: bool = False,
) -> dict[str, np.ndarray]:
    """Per-view ray unprojection, weighted surface voting, free-space carving, and self-carving."""
    V, H, W = depth.shape
    S = tile_size
    cut_row = int(round(H * hud_cut_fraction))

    view_surf_id = np.full((V, S, S, S), air_class, dtype=np.int64)
    view_surf_conf = np.zeros((V, S, S, S), dtype=np.float32)
    view_free_conf = np.zeros((V, S, S, S), dtype=np.float32)
    v0_min_dist = np.full((S, S, S), np.inf, dtype=np.float32) if track_v0_min_dist else None

    for v in range(V):
        d_map = depth[v].astype(np.float64)
        gx = np.abs(np.diff(d_map, axis=1, prepend=d_map[:, :1]))
        gy = np.abs(np.diff(d_map, axis=0, prepend=d_map[:1, :]))
        not_edge = np.maximum(gx, gy) <= edge_grad_thresh

        f = cam_dir[v].astype(np.float64)
        f /= max(float(np.linalg.norm(f)), 1e-10)
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, np.array([0.0, 1.0, 0.0]))
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        u /= np.linalg.norm(u)

        xx, yy = np.meshgrid(
            (np.arange(W, dtype=np.float64) + 0.5) * (2.0 / W) - 1.0,
            1.0 - (np.arange(H, dtype=np.float64) + 0.5) * (2.0 / H),
        )
        rays = (
            f[None, None, :]
            + (xx * math.tan(float(fov_x[v]) * 0.5))[..., None] * r[None, None, :]
            + (yy * math.tan(float(fov_y[v]) * 0.5))[..., None] * u[None, None, :]
        )
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        origin = cam_pos_vox[v].astype(np.float64)

        valid_hw = np.zeros((H, W), dtype=bool)
        valid_hw[:cut_row, :] = True

        # 1. Surface votes (pixel_class == 0, non-edge, non-air prediction)
        pconf = depth_conf[v] * sem_conf[v]
        surf_px = (
            valid_hw
            & (pixel_class[v] == 0)
            & not_edge
            & (pconf >= conf_thresh_soft)
            & (block_id[v] != air_class)
            & (d_map > 0.2)
            & (d_map < max_dist)
        )
        if surf_px.any():
            pts = origin[None, :] + (d_map[surf_px, None] + step_inside) * rays[surf_px]
            ijk = np.floor(pts).astype(np.int32)
            in_box = (ijk >= 0).all(1) & (ijk < S).all(1)
            ijk = ijk[in_box]
            cls = block_id[v][surf_px][in_box]
            wts = pconf[surf_px][in_box].astype(np.float32)

            if ijk.size:
                lin = (ijk[:, 0] * S + ijk[:, 1]) * S + ijk[:, 2]
                if v == 0 and v0_min_dist is not None:
                    d_valid = d_map[surf_px][in_box].astype(np.float32)
                    v0_flat = v0_min_dist.reshape(-1)
                    np.minimum.at(v0_flat, lin, d_valid)

                pair_keys = lin.astype(np.int64) * num_classes + cls.astype(np.int64)
                order = np.argsort(pair_keys)
                sorted_keys = pair_keys[order]
                sorted_wts = wts[order]
                uniq_keys, idx_start = np.unique(sorted_keys, return_index=True)
                summed_wts = np.add.reduceat(sorted_wts, idx_start)

                u_lin = uniq_keys // num_classes
                u_cls = uniq_keys % num_classes
                best_order = np.lexsort((-summed_wts, u_lin))
                u_lin_s = u_lin[best_order]
                u_cls_s = u_cls[best_order]
                u_wt_s = summed_wts[best_order]
                _, first_vox = np.unique(u_lin_s, return_index=True)

                best_lin = u_lin_s[first_vox]
                best_cls = u_cls_s[first_vox]
                best_conf = 1.0 - np.exp(-u_wt_s[first_vox])

                bx = best_lin // (S * S)
                by = (best_lin // S) % S
                bz = best_lin % S
                view_surf_id[v, bx, by, bz] = best_cls
                view_surf_conf[v, bx, by, bz] = best_conf

        # 2. Free-space carving (static_hit OR sky_or_far; NEVER through dynamic entities!)
        carve_px = (
            valid_hw
            & ((pixel_class[v] == 0) | (pixel_class[v] == 1))
            & (depth_conf[v] >= conf_thresh_soft)
        )
        if carve_px.any():
            r_sub = rays[carve_px]
            is_sky = pixel_class[v][carve_px] == 1
            d_end = np.where(is_sky, max_dist, np.maximum(d_map[carve_px] - carve_margin, 0.0))
            c_sub = depth_conf[v][carve_px].astype(np.float32)

            steps = np.arange(0.25, max_dist, 0.4, dtype=np.float64)
            free_acc = np.zeros(S * S * S, dtype=np.float32)
            for start in range(0, len(r_sub), 2048):
                rc = r_sub[start : start + 2048]
                dc = d_end[start : start + 2048]
                cc = c_sub[start : start + 2048]
                pts = origin[None, None, :] + steps[None, :, None] * rc[:, None, :]
                in_range = steps[None, :] < dc[:, None]
                ijk = np.floor(pts).astype(np.int32)
                ok = in_range & (ijk >= 0).all(-1) & (ijk < S).all(-1)
                if ok.any():
                    pts_ijk = ijk[ok]
                    w_ok = np.broadcast_to(cc[:, None], ok.shape)[ok]
                    lin = (pts_ijk[:, 0] * S + pts_ijk[:, 1]) * S + pts_ijk[:, 2]
                    np.add.at(free_acc, lin, w_ok)
            view_free_conf[v] = (1.0 - np.exp(-0.35 * free_acc)).reshape(S, S, S)

    # 3. Free-space competition per view (preserves pre-carve surface evidence for contested edges)
    raw_surf_conf = view_surf_conf.copy()
    view_conflict = np.zeros((V, S, S, S), dtype=bool)
    if free_vs_surf_ratio is not None and free_vs_surf_ratio > 0.0:
        for v in range(V):
            carved_out = view_free_conf[v] > (free_vs_surf_ratio * view_surf_conf[v])
            view_conflict[v] = carved_out & (raw_surf_conf[v] >= conf_thresh_soft)
            view_surf_id[v, carved_out] = air_class
            view_surf_conf[v, carved_out] = 0.0
            ci = np.floor(cam_pos_vox[v]).astype(np.int32)
            if (ci >= 0).all() and (ci < S).all():
                view_surf_id[v, ci[0], ci[1], ci[2]] = air_class
                view_surf_conf[v, ci[0], ci[1], ci[2]] = 0.0
                view_conflict[v, ci[0], ci[1], ci[2]] = False
                view_free_conf[v, ci[0], ci[1], ci[2]] = 1.0

    result = {
        "view_surf_id": view_surf_id,
        "view_surf_conf": view_surf_conf,
        "view_free_conf": view_free_conf,
        "raw_surf_conf": raw_surf_conf,
        "view_conflict": view_conflict,
    }
    if v0_min_dist is not None:
        result["v0_min_dist"] = v0_min_dist
    return result


def _finalize_multiview_fusion(
    voxel_vis: np.ndarray,
    conf_surf: np.ndarray,
    conf_free: np.ndarray,
    k_lock_surf: np.ndarray,
    k_lock_free: np.ndarray,
    any_conflict: np.ndarray,
    max_raw_surf: np.ndarray,
    cam_pos_vox: np.ndarray,
    used_views,
    air_class: int,
    *,
    conf_thresh_lock: float,
    conf_thresh_soft: float,
    free_vs_surf_ratio: float | None,
    tile_size: int,
    protected_surf: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Post-fusion global carving, camera-voxel protection, lock disjointness, and soft mask."""
    S = tile_size
    if free_vs_surf_ratio is not None and free_vs_surf_ratio > 0.0:
        global_carve = conf_free > (free_vs_surf_ratio * conf_surf)
        if protected_surf is not None:
            global_carve = global_carve & ~protected_surf
        global_conflict = global_carve & (max_raw_surf >= conf_thresh_soft)
        any_conflict |= global_conflict
        voxel_vis[global_carve] = air_class
        conf_surf[global_carve] = 0.0
        k_lock_surf &= ~global_carve
        k_lock_free |= global_carve & (conf_free >= conf_thresh_lock) & ~any_conflict
        k_lock_free &= ~any_conflict

    for v in used_views:
        ci = np.floor(cam_pos_vox[v]).astype(np.int32)
        if (ci >= 0).all() and (ci < S).all():
            voxel_vis[ci[0], ci[1], ci[2]] = air_class
            k_lock_surf[ci[0], ci[1], ci[2]] = False
            k_lock_free[ci[0], ci[1], ci[2]] = True
            any_conflict[ci[0], ci[1], ci[2]] = False

    k_lock_free &= ~k_lock_surf
    voxel_vis[k_lock_free] = air_class
    out_conf_surf = np.where(any_conflict, max_raw_surf, conf_surf)
    k_soft = (
        any_conflict
        | (out_conf_surf >= conf_thresh_soft)
        | (conf_free >= conf_thresh_soft)
    ) & ~(k_lock_surf | k_lock_free)

    return {
        "voxel_vis": voxel_vis,
        "k_lock_surf": k_lock_surf,
        "k_lock_free": k_lock_free,
        "k_soft": k_soft,
        "conf_surf": out_conf_surf,
        "conf_free": conf_free,
    }


def unproject_and_carve_multiview(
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
    carve_margin: float = 0.60,
    free_vs_surf_ratio: float = 0.70,
    max_dist: float = 36.0,
    hud_cut_fraction: float = 0.82,
    tile_size: int = TILE_SIZE,
) -> dict[str, np.ndarray]:
    """Deterministic Stage-1 -> Stage-2 geometric bridge with View-0 priority conflict safety."""
    V = depth.shape[0]
    S = tile_size
    ev = _accumulate_multiview_evidence(
        cam_pos_vox, cam_dir, fov_x, fov_y, depth, block_id, depth_conf, sem_conf, pixel_class,
        air_class, num_classes=num_classes, conf_thresh_soft=conf_thresh_soft,
        edge_grad_thresh=edge_grad_thresh, step_inside=step_inside, carve_margin=carve_margin,
        free_vs_surf_ratio=free_vs_surf_ratio, max_dist=max_dist,
        hud_cut_fraction=hud_cut_fraction, tile_size=tile_size, track_v0_min_dist=False,
    )
    view_surf_id = ev["view_surf_id"]
    view_surf_conf = ev["view_surf_conf"]
    view_free_conf = ev["view_free_conf"]
    raw_surf_conf = ev["raw_surf_conf"]
    view_conflict = ev["view_conflict"]

    # 4. View-0 priority fusion with conflict safety
    v0_lock_surf = view_surf_conf[0] >= conf_thresh_lock
    v0_lock_free = (view_free_conf[0] >= conf_thresh_lock) & ~v0_lock_surf & ~view_conflict[0]

    voxel_vis = np.full((S, S, S), air_class, dtype=np.int64)
    conf_surf = view_surf_conf[0].copy()
    conf_free = view_free_conf[0].copy()
    any_conflict = view_conflict[0].copy()
    max_raw_surf = raw_surf_conf[0].copy()
    k_lock_surf = v0_lock_surf.copy()
    k_lock_free = v0_lock_free.copy()

    v0_any_surf = view_surf_conf[0] >= conf_thresh_soft
    voxel_vis[v0_any_surf] = view_surf_id[0, v0_any_surf]

    for v in range(1, V):
        max_raw_surf = np.maximum(max_raw_surf, raw_surf_conf[v])
        any_conflict |= view_conflict[v]

        v_surf_ok = (view_surf_conf[v] >= conf_thresh_soft) & ~v0_lock_free & ~v0_lock_surf
        take_v_surf = v_surf_ok & (view_surf_conf[v] > conf_surf)
        voxel_vis[take_v_surf] = view_surf_id[v, take_v_surf]
        conf_surf[take_v_surf] = view_surf_conf[v, take_v_surf]
        k_lock_surf |= take_v_surf & (view_surf_conf[v] >= conf_thresh_lock)

        v_free_ok = (view_free_conf[v] >= conf_thresh_soft) & ~k_lock_surf & ~v0_any_surf
        conf_free = np.where(v_free_ok, np.maximum(conf_free, view_free_conf[v]), conf_free)
        k_lock_free |= v_free_ok & (view_free_conf[v] >= conf_thresh_lock) & ~view_conflict[v]

    return _finalize_multiview_fusion(
        voxel_vis, conf_surf, conf_free, k_lock_surf, k_lock_free,
        any_conflict, max_raw_surf, cam_pos_vox, range(V), air_class,
        conf_thresh_lock=conf_thresh_lock, conf_thresh_soft=conf_thresh_soft,
        free_vs_surf_ratio=free_vs_surf_ratio, tile_size=tile_size,
    )


def evaluate_visible_reconstruction(
    pred_voxels: np.ndarray,
    gt_voxels: np.ndarray,
    gt_valid: np.ndarray,
    gt_cam_pos_vox: np.ndarray,
    gt_cam_dir: np.ndarray,
    fov_x: np.ndarray,
    fov_y: np.ndarray,
    air_class: int,
    eval_views: int = 2,
    height: int = 60,
    width: int = 106,
    hud_cut_fraction: float = 0.82,
    max_dist: float = 32.0,
) -> dict[str, float]:
    """Evaluate 3D visible surface exact recall, visible precision, free accuracy, and half-block hit."""
    V = min(eval_views, gt_cam_pos_vox.shape[0])
    surface, free = dda_visible_masks_numpy(
        gt_voxels,
        gt_valid,
        gt_cam_pos_vox[:V],
        gt_cam_dir[:V],
        fov_x[:V],
        fov_y[:V],
        air_class,
        height=height,
        width=width,
        hud_cut_fraction=hud_cut_fraction,
        max_dist=max_dist,
    )
    pred_occ = pred_voxels != air_class
    exact = pred_voxels == gt_voxels
    surf_tot = int(surface.sum())
    free_tot = int(free.sum())
    surf_exact = int((surface & exact).sum())
    surf_occ = int((surface & pred_occ).sum())
    free_ok = int((free & ~pred_occ).sum())
    vis_pred_occ = int((pred_occ & (surface | free)).sum())

    # Exact DDA half-block first-hit agreement from GT cameras
    cut_row = int(round(height * hud_cut_fraction))
    hb_hits = 0
    hb_tot = 0
    render_exact = 0
    for v in range(V):
        gt_r = dda_raycast_numpy(
            gt_voxels, gt_valid, gt_cam_pos_vox[v], gt_cam_dir[v],
            float(fov_x[v]), float(fov_y[v]), height, width, air_class, max_dist=max_dist,
        )
        pr_r = dda_raycast_numpy(
            pred_voxels, np.ones_like(gt_valid, dtype=bool), gt_cam_pos_vox[v], gt_cam_dir[v],
            float(fov_x[v]), float(fov_y[v]), height, width, air_class, max_dist=max_dist,
        )
        active = gt_r["hit"][:cut_row]
        if active.any():
            d_err = np.abs(pr_r["depth"][:cut_row][active] - gt_r["depth"][:cut_row][active])
            hb_hits += int((pr_r["hit"][:cut_row][active] & (d_err <= 0.5)).sum())
            render_exact += int((pr_r["block_id"][:cut_row][active] == gt_r["block_id"][:cut_row][active]).sum())
            hb_tot += int(active.sum())

    rec = surf_exact / max(surf_tot, 1) if surf_tot > 0 else 1.0
    prec = surf_exact / max(vis_pred_occ, 1) if vis_pred_occ > 0 else (1.0 if surf_tot == 0 else 0.0)
    f1 = 2.0 * rec * prec / max(rec + prec, 1e-8)
    return {
        "surface_exact_recall": rec,
        "surface_occupancy_recall": (surf_occ / surf_tot) if surf_tot > 0 else 1.0,
        "visible_exact_precision": prec,
        "visible_exact_f1": f1,
        "free_accuracy": (free_ok / free_tot) if free_tot > 0 else 1.0,
        "half_block_hit": (hb_hits / hb_tot) if hb_tot > 0 else 1.0,
        "render_2d_exact": (render_exact / hb_tot) if hb_tot > 0 else 1.0,
        "surface_count": float(surf_tot),
        "free_count": float(free_tot),
    }
