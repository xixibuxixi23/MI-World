"""Drop-in VGGTFill adapter implementing zero-GT-pose M1 -> M2 -> M3 streaming.

Strictly enforces image-only initialization and RGB-free frontier expansion:
  - ``init_from_views(rgb)`` takes ONLY starting RGB views with zero camera poses, anchors, or
    FOV metadata. Stage 1 (GlobalObserver) predicts canonical camera poses, metric depth,
    402-class semantics, and entity mask; deterministic DDA unproject+carve produces
    ``(voxel_vis, k_lock_surf, k_lock_free, k_soft)``; Stage 2 completes the canonical ``48^3``
    discrete voxel map while 100% hard-locking ``K_lock``.
  - The completed canonical ``48^3`` tile is committed directly in Stage 1's own canonical ENU
    coordinate frame (zero GT world-frame rotation or translation), and Stage 1's predicted
    camera poses initialize the downstream Local World Writer and World Generator.
  - Subsequent exploration frontiers are completed by ``fill_frontier(anchors)`` using pure
    Stage 2 RGB-free completion with 100% preservation of committed memory voxels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from miworld.pipelines.dda_geometry import (
    DEFAULT_FOV_Y_RAD,
    TILE_SIZE,
    default_fov_xy,
    unproject_and_carve_multiview,
)
from miworld.models.global_writer.observer import GlobalObserver, GlobalObserverArgs


def enu_cam_dir_to_yaw_pitch(cam_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unit ENU viewing ray ``[..., 3]`` to MI-World ``(yaw, pitch)`` in radians.

    Matches ``miworld.utils.kinematics.direction_from_angles`` and ``LocalWorldWriterV2``:
    ``yaw = 0`` faces north (``+Y``), positive yaw rotates clockwise toward ``+X``, so
    ``cam_dir = (sin(yaw) * cos(pitch), cos(yaw) * cos(pitch), sin(pitch))``.
    """
    d = np.asarray(cam_dir, dtype=np.float64)
    norm = np.linalg.norm(d, axis=-1, keepdims=True)
    d = d / np.clip(norm, 1e-8, None)
    yaw = np.arctan2(d[..., 0], d[..., 1]).astype(np.float32)
    pitch = np.arcsin(np.clip(d[..., 2], -1.0, 1.0)).astype(np.float32)
    return yaw, pitch


class VGGTFill:
    """Drop-in replacement for FlowFill in run_m1_m2_streaming_m3.py."""

    def __init__(
        self,
        stage1_checkpoint: str | Path,
        stage2_checkpoint: str | Path | None,
        class_to_raw: list[int],
        device: torch.device,
        memory_cls=None,
        stage2_steps: int = 24,
        stage2_temperature: float = 1.0,
        step_inside: float = 0.30,
        carve_margin: float = 0.60,
        free_vs_surf_ratio: float = 0.70,
        stage2_model: Optional[torch.nn.Module] = None,
        stage2_step: int = -1,
        stage2_label: Optional[str] = None,
    ):
        self.device = torch.device(device)
        self.class_to_raw = list(map(int, class_to_raw))
        self.memory_raw = list(self.class_to_raw)
        self.stage2_steps = int(stage2_steps)
        self.stage2_temperature = float(stage2_temperature)
        self.step_inside = float(step_inside)
        self.carve_margin = float(carve_margin)
        self.free_vs_surf_ratio = float(free_vs_surf_ratio)

        ck1 = torch.load(str(stage1_checkpoint), map_location="cpu", weights_only=True)
        self.s1_args = GlobalObserverArgs(**ck1["model_args"])
        self.stage1 = GlobalObserver(self.s1_args, vggt_checkpoint=None)
        self.stage1.load_state_dict(ck1["model"], strict=True)
        self.stage1.to(self.device).eval().requires_grad_(False)

        if stage2_model is None:
            raise ValueError("stage2_model (GlobalLatentFlowAdapter) must be provided")
        self.stage2 = stage2_model.to(self.device).eval().requires_grad_(False)
        self.s2_args = self.stage2.args
        resolved_s2_step = int(stage2_step)
        resolved_s2_ckpt = str(stage2_label or stage2_checkpoint or "injected_stage2_model")

        assert self.s1_args.num_block_classes == len(self.class_to_raw), (
            f"Vocab mismatch: stage1={self.s1_args.num_block_classes}, shared={len(self.class_to_raw)}"
        )
        assert self.s2_args.num_block_classes == len(self.class_to_raw)
        self.air_class = int(self.s1_args.air_class)

        if memory_cls is None:
            from miworld.utils.world_memory import WorldMemory as FastMemory
            memory_cls = FastMemory
        self.memory = memory_cls()
        self.calls: list[dict] = []
        self.last_stage1_diagnostics: dict = {}
        self.provenance = {
            "checkpoint": str(Path(stage1_checkpoint).resolve()),
            "stage1_checkpoint": str(Path(stage1_checkpoint).resolve()),
            "stage1_step": int(ck1.get("step", -1)),
            "stage2_checkpoint": resolved_s2_ckpt,
            "stage2_step": resolved_s2_step,
            "stage2_steps": self.stage2_steps,
            "stage2_temperature": self.stage2_temperature,
            "step_inside": self.step_inside,
            "carve_margin": self.carve_margin,
            "free_vs_surf_ratio": self.free_vs_surf_ratio,
            "m1_classes": len(self.class_to_raw),
            "shared_classes": len(self.class_to_raw),
            "two_image_only_inference": True,
            "zero_gt_pose_init": True,
        }

    def shared_view(self, values: np.ndarray, known: np.ndarray):
        supported = values < len(self.class_to_raw)
        return np.where(supported, values, 0), known & supported

    def _run_stage2(
        self,
        voxel_vis: np.ndarray,
        k_lock_surf: np.ndarray,
        k_lock_free: np.ndarray,
        k_soft: np.ndarray,
        conf_surf: np.ndarray,
        conf_free: np.ndarray,
    ) -> np.ndarray:
        vv = torch.from_numpy(voxel_vis.astype(np.int64))[None].to(self.device)
        ks = torch.from_numpy(k_lock_surf.astype(bool))[None].to(self.device)
        kf = torch.from_numpy(k_lock_free.astype(bool))[None].to(self.device)
        kso = torch.from_numpy(k_soft.astype(bool))[None].to(self.device)
        cs = torch.from_numpy(conf_surf.astype(np.float32))[None].to(self.device)
        cf = torch.from_numpy(conf_free.astype(np.float32))[None].to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.stage2.sample(
                vv, ks, kf, kso, cs, cf,
                steps=self.stage2_steps,
                temperature=self.stage2_temperature,
                unmask_mode="random",
            )
        return out[0].cpu().numpy().astype(np.int64)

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
    ) -> dict:
        return unproject_and_carve_multiview(
            cam_pos_vox, cam_dir, fov_x, fov_y,
            depth, blk_id, dconf, sconf, px_cls,
            air_class=self.air_class,
            num_classes=self.s1_args.num_block_classes,
            step_inside=self.step_inside,
            carve_margin=self.carve_margin,
            free_vs_surf_ratio=self.free_vs_surf_ratio,
        )

    def _prepare_stage1_pair(self, rgb_pair_chw: torch.Tensor) -> torch.Tensor:
        H_in, W_in = self.s1_args.img_h, self.s1_args.img_w
        if rgb_pair_chw.shape[-2:] != (H_in, W_in):
            x = F.interpolate(rgb_pair_chw.float(), size=(H_in, W_in), mode="area")
        else:
            x = rgb_pair_chw.float()
        return x[None].to(self.device)  # [1, 2, 3, H_in, W_in]

    def _infer_two_images_poses(self, rgb_pair_chw: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Stage-1-only canonical pose inference from two RGB views (zero poses)."""
        x = self._prepare_stage1_pair(rgb_pair_chw)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.stage1(x)
        cam_pos_vox = out["cam_pos_vox"][0].float().cpu().numpy()
        cam_dir = out["cam_dir"][0].float().cpu().numpy()
        cam_dir = cam_dir / np.clip(np.linalg.norm(cam_dir, axis=-1, keepdims=True), 1e-8, None)
        return cam_pos_vox.astype(np.float32), cam_dir.astype(np.float32)

    def _infer_two_images_canonical(self, rgb_pair_chw: torch.Tensor) -> tuple[np.ndarray, dict]:
        """Strictly two-image-only inference: takes [2, 3, H, W] in [0, 1], zero poses."""
        H_in, W_in = self.s1_args.img_h, self.s1_args.img_w
        x = self._prepare_stage1_pair(rgb_pair_chw)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            out = self.stage1(x)

        cam_pos_vox = out["cam_pos_vox"][0].float().cpu().numpy()
        cam_dir = out["cam_dir"][0].float().cpu().numpy()
        cam_dir = cam_dir / np.clip(np.linalg.norm(cam_dir, axis=-1, keepdims=True), 1e-8, None)
        fx, fy = default_fov_xy(W_in, H_in, DEFAULT_FOV_Y_RAD)
        fov_x = np.array([fx, fx], dtype=np.float32)
        fov_y = np.array([fy, fy], dtype=np.float32)

        depth = out["depth_local"][0].float().cpu().numpy()
        dconf = out["depth_conf"][0].float().cpu().numpy()
        blk_probs = F.softmax(out["block_logits"][0].float(), dim=1)
        sconf, blk_id = blk_probs.max(dim=1)
        blk_id = blk_id.cpu().numpy().astype(np.int64)
        sconf = sconf.cpu().numpy().astype(np.float32)
        px_cls = out["mask_logits"][0].argmax(dim=1).cpu().numpy().astype(np.int64)

        skel = self._unproject_and_carve(
            cam_pos_vox, cam_dir, fov_x, fov_y, depth, blk_id, dconf, sconf, px_cls
        )
        full_canon = self._run_stage2(
            skel["voxel_vis"],
            skel["k_lock_surf"],
            skel["k_lock_free"],
            skel["k_soft"],
            skel["conf_surf"],
            skel["conf_free"],
        )
        meta = {
            "pred_cam_pos_vox": cam_pos_vox,
            "pred_cam_dir": cam_dir,
            "k_lock_surf_count": int(skel["k_lock_surf"].sum()),
            "k_lock_free_count": int(skel["k_lock_free"].sum()),
            "k_soft_count": int(skel["k_soft"].sum()),
        }
        if "guard_diagnostics" in skel:
            meta["guard_diagnostics"] = skel["guard_diagnostics"]
        return full_canon, meta

    def _complete_frontier_tile(self, old: np.ndarray, known: np.ndarray) -> np.ndarray:
        """Complete unknown voxels in a 48^3 tile using RGB-free Stage 2."""
        k_ls = known & (old != self.air_class)
        k_lf = known & (old == self.air_class)
        k_soft = np.zeros_like(known, dtype=bool)
        cs = k_ls.astype(np.float32)
        cf = k_lf.astype(np.float32)
        vox_in = np.where(known, old, self.air_class).astype(np.int64)
        return self._run_stage2(vox_in, k_ls, k_lf, k_soft, cs, cf)

    @torch.inference_mode()
    def init_from_views(
        self,
        rgb: torch.Tensor,
        *,
        canonical_anchor=(0, 0, 0),
        eye_height: float = 1.6,
    ) -> dict:
        """Initialize the canonical 48^3 world map and resident poses strictly from starting RGB views.

        Zero ground-truth camera poses, anchors, or FOV metadata are consumed. Stage 1 predicts
        all camera poses in its canonical ENU frame, Stage 2 completes the canonical 48^3 tile
        committed directly at ``canonical_anchor``, and downstream M2/M3 roll out natively in
        this canonical coordinate frame.
        """
        if rgb.ndim != 4 or rgb.shape[0] < 1 or rgb.shape[1] != 3:
            raise ValueError(f"rgb must have shape [N, 3, H, W] with N >= 1, got {tuple(rgb.shape)}")
        n = int(rgb.shape[0])
        anchor0 = np.asarray(canonical_anchor, dtype=np.int64).reshape(3)
        pair_idx = [0, 1] if n >= 2 else [0, 0]
        vox_canon, meta = self._infer_two_images_canonical(rgb[pair_idx])

        valid_mask = np.ones_like(vox_canon, dtype=bool)
        written = self.memory.commit_tile(anchor0, vox_canon, valid_mask)

        # In dda_geometry, local voxel coords satisfy u = p_world - (anchor - 24.5),
        # so p_world = u + (anchor - 24.5).
        offset = anchor0.astype(np.float64) - (TILE_SIZE * 0.5 + 0.5)
        cam_pos_01 = meta["pred_cam_pos_vox"].astype(np.float64) + offset
        cam_dir_01 = meta["pred_cam_dir"].astype(np.float64)
        cam_dir_01 = cam_dir_01 / np.clip(np.linalg.norm(cam_dir_01, axis=-1, keepdims=True), 1e-8, None)

        cam_pos = np.zeros((n, 3), dtype=np.float64)
        cam_dir = np.zeros((n, 3), dtype=np.float64)
        if n == 1:
            cam_pos[0] = cam_pos_01[0]
            cam_dir[0] = cam_dir_01[0]
        else:
            cam_pos[:2] = cam_pos_01
            cam_dir[:2] = cam_dir_01
            for k in range(2, n):
                pos_0k, dir_0k = self._infer_two_images_poses(rgb[[0, k]])
                # Anchor view k relative to view 0 in the same canonical ENU frame.
                cam_pos[k] = cam_pos[0] + (pos_0k[1].astype(np.float64) - pos_0k[0].astype(np.float64))
                cam_dir[k] = dir_0k[1].astype(np.float64)

        cam_dir = cam_dir / np.clip(np.linalg.norm(cam_dir, axis=-1, keepdims=True), 1e-8, None)
        yaw, pitch = enu_cam_dir_to_yaw_pitch(cam_dir)
        camera_relative = np.broadcast_to(
            np.asarray([0.0, 0.0, float(eye_height)], dtype=np.float32), (n, 3)
        ).copy()
        player_pos = (cam_pos - camera_relative.astype(np.float64)).astype(np.float32)

        fx, fy = default_fov_xy(int(rgb.shape[-1]), int(rgb.shape[-2]), DEFAULT_FOV_Y_RAD)
        fov_x = np.full((n,), fx, dtype=np.float32)
        fov_y = np.full((n,), fy, dtype=np.float32)

        self.last_stage1_diagnostics = {
            **meta,
            "canonical_anchor": anchor0.tolist(),
            "gt_pose_used": False,
        }
        self.calls.append({
            "mode": "canonical_two_image_init",
            "anchor": anchor0.tolist(),
            "written": written,
            "known_before": 0,
            "views": n,
            "gt_pose_used": False,
            "unsupported_written": 0,
        })
        return {
            "anchor": anchor0,
            "player_pos": player_pos,
            "yaw": yaw,
            "pitch": pitch,
            "camera_position": cam_pos.astype(np.float32),
            "camera_relative": camera_relative,
            "camera_direction": cam_dir.astype(np.float32),
            "fov_x": fov_x,
            "fov_y": fov_y,
            "diagnostics": meta,
        }

    @torch.inference_mode()
    def fill_frontier(self, anchors) -> int:
        """RGB-free, pose-free Stage 2 frontier completion preserving all committed voxels."""
        total_written = 0
        for anchor in anchors:
            anchor = np.asarray(anchor, dtype=np.int64)
            old, known = self.memory.read_tile(anchor)
            if known.all():
                continue
            known_before = int(known.sum())
            completed = self._complete_frontier_tile(old, known)
            written = self.memory.commit_tile(anchor, completed, ~known)
            total_written += written
            self.calls.append({
                "mode": "stage2_frontier",
                "anchor": anchor.tolist(),
                "written": written,
                "known_before": known_before,
                "views": 0,
                "gt_pose_used": False,
                "unsupported_written": 0,
            })
        return total_written

    @torch.inference_mode()
    def fill(
        self,
        anchors,
        rgb: Optional[torch.Tensor] = None,
        *,
        owner_indices=None,
    ):
        """Complete requested tiles without any ground-truth pose registration.

        Partially-known tiles (or calls with ``rgb=None``) use pure RGB-free Stage 2 frontier
        completion; completely empty tiles with ``rgb`` run two-image canonical Stage 1 + Stage 2
        directly at ``anchor`` with zero pose inputs.
        """
        if owner_indices is None:
            owner_indices = range(len(anchors))
        owner_indices = list(owner_indices)
        if len(owner_indices) != len(anchors):
            raise ValueError("owner_indices must match anchors")

        for owner, anchor in zip(owner_indices, anchors):
            anchor = np.asarray(anchor, dtype=np.int64)
            old, known = self.memory.read_tile(anchor)
            if known.all():
                continue

            known_before = int(known.sum())
            if known.any() or rgb is None:
                completed = self._complete_frontier_tile(old, known)
                written = self.memory.commit_tile(anchor, completed, ~known)
                self.calls.append({
                    "mode": "stage2_frontier",
                    "anchor": anchor.tolist(),
                    "written": written,
                    "known_before": known_before,
                    "views": 0,
                    "gt_pose_used": False,
                    "unsupported_written": 0,
                })
            else:
                order = [owner] + [i for i in range(len(rgb)) if i != owner]
                pair_idx = [order[0], order[0]] if len(order) == 1 else order[:2]
                vox_canon, meta = self._infer_two_images_canonical(rgb[pair_idx])
                written = self.memory.commit_tile(anchor, vox_canon, np.ones_like(vox_canon, dtype=bool))
                self.last_stage1_diagnostics = {
                    **meta,
                    "canonical_anchor": anchor.tolist(),
                    "gt_pose_used": False,
                }
                self.calls.append({
                    "mode": "canonical_two_image_init",
                    "anchor": anchor.tolist(),
                    "written": written,
                    "known_before": known_before,
                    "views": 2,
                    "gt_pose_used": False,
                    "unsupported_written": 0,
                })
