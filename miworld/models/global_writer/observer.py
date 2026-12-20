"""Global World Writer Stage 1: Two-image-only canonical pose + discrete metric depth + 402-class block semantics.

Wraps pretrained facebook/VGGT-1B:
- Backbone: VGGT Aggregator (DINOv2 ViT-L/14 + 24-layer Alternating Frame/Global Attention)
- Camera Head: Pretrained VGGT CameraHead trunk + Canonical Roll-free ENU Pose Head
- Depth Head: Pretrained VGGT DPT depth trunk + 128-bin discrete metric depth & MAP local-window expectation
- Pointmap Aux Head: Pretrained VGGT DPT point_head supervising canonical 3D coordinates
- Semantic & Mask Head: DPT trunk initialized from pretrained depth_head -> 402 block classes + 3-class validity/entity mask + other-agent 3D localization
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vggt.models.vggt import VGGT
    from vggt.heads.dpt_head import DPTHead, custom_interpolate
except ImportError as _vggt_err:
    VGGT = None  # type: ignore[assignment,misc]
    DPTHead = None  # type: ignore[assignment,misc]
    custom_interpolate = None  # type: ignore[assignment]
    _VGGT_IMPORT_ERROR: Optional[ImportError] = _vggt_err
else:
    _VGGT_IMPORT_ERROR = None


def _require_vggt() -> None:
    if _VGGT_IMPORT_ERROR is not None:
        raise ImportError(
            "Global World Writer Stage 1 requires the optional `vggt` package "
            "(https://github.com/facebookresearch/vggt; see README.md)."
        ) from _VGGT_IMPORT_ERROR

from miworld.pipelines.dda_geometry import (
    TILE_SIZE,
    cam_dir_to_yaw_pitch,
    world_camera_rays,
    yaw_pitch_to_cam_dir,
)


def build_depth_bins(num_bins: int = 128, min_depth: float = 0.25, max_depth: float = 36.0) -> torch.Tensor:
    """Non-uniform depth bin centers: finer near camera (0.25..16), coarser far (16..36)."""
    n_near = int(round(num_bins * 0.625))  # 80 bins in [0.25, 16.0] -> ~0.20 block spacing
    n_far = num_bins - n_near              # 48 bins in (16.0, 36.0] -> ~0.42 block spacing
    near = torch.linspace(min_depth, 16.0, n_near)
    far = torch.linspace(16.0, max_depth, n_far + 1)[1:]
    return torch.cat([near, far], dim=0)


def extract_dpt_features(
    dpt_head: DPTHead,
    aggregated_tokens_list: list[torch.Tensor],
    images: torch.Tensor,
    patch_start_idx: int,
) -> torch.Tensor:
    """Run DPTHead up through output_conv1 + interpolate + pos_embed, returning [B, S, 128, H', W']."""
    B, S, _, H, W = images.shape
    patch_h, patch_w = H // dpt_head.patch_size, W // dpt_head.patch_size

    out = []
    for dpt_idx, layer_idx in enumerate(dpt_head.intermediate_layer_idx):
        x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
        x = x.reshape(B * S, -1, x.shape[-1])
        x = dpt_head.norm(x)
        x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
        x = dpt_head.projects[dpt_idx](x)
        if dpt_head.pos_embed:
            x = dpt_head._apply_pos_embed(x, W, H)
        x = dpt_head.resize_layers[dpt_idx](x)
        out.append(x)

    feat = dpt_head.scratch_forward(out)
    target_h = int(patch_h * dpt_head.patch_size / dpt_head.down_ratio)
    target_w = int(patch_w * dpt_head.patch_size / dpt_head.down_ratio)
    feat = custom_interpolate(feat, (target_h, target_w), mode="bilinear", align_corners=True)
    if dpt_head.pos_embed:
        feat = dpt_head._apply_pos_embed(feat, W, H)
    return feat.view(B, S, *feat.shape[1:])


@dataclass(frozen=True)
class GlobalObserverArgs:
    num_block_classes: int = 402
    air_class: int = 32  # resolved dynamically from vocabulary
    num_depth_bins: int = 128
    min_depth: float = 0.25
    max_depth: float = 36.0
    down_ratio: int = 2
    img_h: int = 294
    img_w: int = 518
    local_window_radius: int = 2


class CanonicalPoseHead(nn.Module):
    """Predict roll-free ENU canonical camera poses from VGGT camera tokens.

    View 0 is anchored to voxel index (24, 24, 24) (local center 24.5) with
    horizontal yaw inside [-pi/4, +pi/4]. View 1 predicts metric 3D position
    in [0, 48]^3 and full 360-deg horizontal yaw + pitch.
    """

    def __init__(self, pretrained_camera_head: nn.Module, dim_in: int = 2048):
        super().__init__()
        # Reuse VGGT's pretrained 4-layer camera transformer trunk & norms
        self.token_norm = pretrained_camera_head.token_norm
        self.trunk = pretrained_camera_head.trunk
        self.trunk_norm = pretrained_camera_head.trunk_norm

        hidden = dim_in // 2
        # View 0 head: subvoxel offset (3) + residual yaw (1) + pitch (1) = 5
        self.v0_head = nn.Sequential(
            nn.Linear(dim_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, 5),
        )
        # View 1+ head: metric position offset from 24.5 (3) + sin/cos yaw (2) + pitch (1) = 6
        self.v1_head = nn.Sequential(
            nn.Linear(dim_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, 6),
        )
        # Other-agent 3D position head per view (from camera token + view token): offset from 24.5 (3)
        self.other_agent_head = nn.Sequential(
            nn.Linear(dim_in, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 3),
        )
        # Small init on output layers for smooth start around neutral canonical pose
        nn.init.zeros_(self.v0_head[-1].weight)
        nn.init.zeros_(self.v0_head[-1].bias)
        nn.init.normal_(self.v1_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.v1_head[-1].bias)
        nn.init.zeros_(self.other_agent_head[-1].weight)
        nn.init.zeros_(self.other_agent_head[-1].bias)

    def forward(self, aggregated_tokens_list: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        # Camera tokens are at index 0 of the last aggregator layer: [B, S, 2048]
        pose_tokens = self.token_norm(aggregated_tokens_list[-1][:, :, 0])
        h = self.trunk_norm(self.trunk(pose_tokens))  # [B, S, 2048]
        B, S, _ = h.shape

        # View 0: anchored near (24.5, 24.5, 24.5), eye height typically +0.1..+1.6 above anchor center
        v0_raw = self.v0_head(h[:, 0])  # [B, 5]
        # Allow xy subvoxel offset in [-0.6, +0.6], z offset in [-2.5, +2.5] (since eye is ~1.6m above feet!)
        v0_xy = 0.6 * torch.tanh(v0_raw[:, 0:2])
        v0_z = 2.5 * torch.tanh(v0_raw[:, 2:3])
        pos0 = torch.cat([v0_xy, v0_z], dim=-1) + 24.5  # [B, 3]
        yaw0 = (math.pi * 0.25 + 0.08) * torch.tanh(v0_raw[:, 3])  # [-49.5 deg, +49.5 deg]
        pitch0 = (math.pi * 0.48) * torch.tanh(v0_raw[:, 4])
        dir0 = yaw_pitch_to_cam_dir(yaw0, pitch0)  # [B, 3]

        # View 1..S-1: full metric 3D pose in canonical voxel frame
        v1_raw = self.v1_head(h[:, 1:])  # [B, S-1, 6]
        pos1 = 24.0 * torch.tanh(v1_raw[..., 0:3] / 12.0) + 24.5  # smooth bounded in [0.5, 48.5]
        sc = F.normalize(v1_raw[..., 3:5] + torch.tensor([0.0, 1e-4], device=h.device), dim=-1, eps=1e-6)
        yaw1 = torch.atan2(sc[..., 0], sc[..., 1])
        pitch1 = (math.pi * 0.48) * torch.tanh(v1_raw[..., 5])
        dir1 = yaw_pitch_to_cam_dir(yaw1, pitch1)

        cam_pos_vox = torch.cat([pos0[:, None, :], pos1], dim=1)  # [B, S, 3]
        cam_dir = torch.cat([dir0[:, None, :], dir1], dim=1)      # [B, S, 3]

        other_pos = 24.0 * torch.tanh(self.other_agent_head(h) / 12.0) + 24.5  # [B, S, 3]
        return {
            "cam_pos_vox": cam_pos_vox,
            "cam_dir": cam_dir,
            "v0_yaw": yaw0,
            "v0_pitch": pitch0,
            "other_agent_pos_vox": other_pos,
        }


class GlobalObserver(nn.Module):
    """Full VGGT-1B Stage 1 model for two-image-only 3D visible world reconstruction."""

    def __init__(self, args: GlobalObserverArgs, vggt_checkpoint: Optional[str | Path] = None):
        super().__init__()
        _require_vggt()
        self.args = args
        base = VGGT(
            img_size=args.img_w,
            patch_size=14,
            embed_dim=1024,
            enable_camera=True,
            enable_point=True,
            enable_depth=True,
            enable_track=False,
        )
        # Switch DPT heads to down_ratio=2 (outputs 147x259 from 294x518, 100% weight-compatible!)
        base.depth_head.down_ratio = args.down_ratio
        base.point_head.down_ratio = args.down_ratio

        self.load_report: dict = {"pretrained_loaded": False}
        if vggt_checkpoint is not None:
            try:
                sd = torch.load(str(vggt_checkpoint), map_location="cpu", weights_only=False, mmap=True)
            except TypeError:
                sd = torch.load(str(vggt_checkpoint), map_location="cpu", weights_only=False)
            missing, unexpected = base.load_state_dict(sd, strict=False)
            invalid_missing = [k for k in missing if not k.startswith("track_head.")]
            if invalid_missing:
                raise RuntimeError(f"Missing VGGT weights: {invalid_missing[:10]}")
            self.load_report = {
                "pretrained_loaded": True,
                "checkpoint": str(vggt_checkpoint),
                "missing": len(missing),
                "unexpected_track_tensors": len(unexpected),
            }

        self.aggregator = base.aggregator
        self.point_head = base.point_head
        self.depth_dpt = base.depth_head
        # Clone pretrained depth DPT trunk as initialization for semantic+mask DPT
        self.sem_dpt = copy.deepcopy(base.depth_head)
        self.pose_head = CanonicalPoseHead(base.camera_head, dim_in=2048)

        # Depth bins buffer
        self.register_buffer(
            "depth_bins",
            build_depth_bins(args.num_depth_bins, args.min_depth, args.max_depth),
            persistent=True,
        )

        # Head on top of depth_dpt 128-ch features: 128 depth bin logits + 1 confidence logit
        self.depth_bin_head = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, args.num_depth_bins + 1, kernel_size=1),
        )

        # Head on top of sem_dpt 128-ch features: 402 block classes + 3 pixel validity classes
        self.sem_conv = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.GroupNorm(12, 192),
            nn.GELU(),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.GroupNorm(12, 192),
            nn.GELU(),
        )
        self.block_classifier = nn.Conv2d(192, args.num_block_classes, kernel_size=1)
        self.mask_classifier = nn.Conv2d(192, 3, kernel_size=1)
        self._backbone_frozen = False

    def backbone_parameters(self):
        yield from self.aggregator.parameters()

    def head_parameters(self):
        yield from self.point_head.parameters()
        yield from self.depth_dpt.parameters()
        yield from self.sem_dpt.parameters()
        yield from self.pose_head.parameters()
        yield from self.depth_bin_head.parameters()
        yield from self.sem_conv.parameters()
        yield from self.block_classifier.parameters()
        yield from self.mask_classifier.parameters()

    def set_backbone_frozen(self, frozen: bool) -> None:
        # Keep requires_grad=True so DDP registers all reducer buckets at init;
        # use torch.no_grad() in forward() to freeze backbone cleanly with zero backward cost.
        self._backbone_frozen = bool(frozen)

    def _decode_depth_local_window(self, bin_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute full expectation (for smooth training) & MAP local-window expectation (anti-flying-pixels).

        bin_logits: [B, S, D, H, W]
        Returns: (depth_full [B,S,H,W], depth_local [B,S,H,W], peak_mass [B,S,H,W])
        """
        probs = F.softmax(bin_logits.float(), dim=2)  # [B, S, D, H, W]
        bins = self.depth_bins.view(1, 1, -1, 1, 1)
        depth_full = (probs * bins).sum(dim=2)

        # MAP local window [k* - r, k* + r] prevents multi-modal averaging at edges
        r = self.args.local_window_radius
        k_star = bin_logits.argmax(dim=2, keepdim=True)  # [B, S, 1, H, W]
        idx = torch.arange(bin_logits.shape[2], device=bin_logits.device).view(1, 1, -1, 1, 1)
        in_win = (idx - k_star).abs() <= r
        win_probs = probs * in_win.float()
        peak_mass = win_probs.sum(dim=2).clamp_min(1e-6)
        depth_local = (win_probs * bins).sum(dim=2) / peak_mass
        return depth_full, depth_local, peak_mass

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass consuming ONLY RGB images [B, S, 3, H, W] in [0, 1]."""
        if images.ndim == 4:
            images = images.unsqueeze(0)
        B, S, _, H, W = images.shape

        # 1. Pretrained VGGT Aggregator (uses gradient checkpointing automatically in train mode)
        if self._backbone_frozen:
            with torch.no_grad():
                agg_tokens, patch_start_idx = self.aggregator(images)
            agg_tokens = [t.detach() if t is not None else None for t in agg_tokens]
        else:
            agg_tokens, patch_start_idx = self.aggregator(images)

        # 2. Keep all geometric & dense heads in FP32 for numerical precision
        with torch.amp.autocast("cuda", enabled=False):
            pose_out = self.pose_head(agg_tokens)

            # Direct 3D pointmap auxiliary prediction (in canonical coords centered at 24.0, scaled by 24.0)
            pts_raw, pts_conf = self.point_head(agg_tokens, images=images, patch_start_idx=patch_start_idx)
            # Map raw inv_log pointmap around 24.0 -> local voxel coords
            pointmap_direct = pts_raw * 12.0 + 24.0  # [B, S, H', W', 3]

            # Discrete metric depth from pretrained depth DPT trunk
            depth_feat = extract_dpt_features(self.depth_dpt, agg_tokens, images, patch_start_idx)
            d_raw = self.depth_bin_head(depth_feat.flatten(0, 1))
            d_raw = d_raw.view(B, S, *d_raw.shape[1:])  # [B, S, D+1, H', W']
            depth_bin_logits = d_raw[:, :, :-1]
            depth_conf_logit = d_raw[:, :, -1]
            depth_full, depth_local, peak_mass = self._decode_depth_local_window(depth_bin_logits)
            depth_conf = torch.sigmoid(depth_conf_logit) * peak_mass

            # Block semantics (402 classes) + 3-class validity/entity mask
            sem_feat = extract_dpt_features(self.sem_dpt, agg_tokens, images, patch_start_idx)
            s_hidden = self.sem_conv(sem_feat.flatten(0, 1))
            block_logits = self.block_classifier(s_hidden).view(B, S, self.args.num_block_classes, *s_hidden.shape[-2:])
            mask_logits = self.mask_classifier(s_hidden).view(B, S, 3, *s_hidden.shape[-2:])

        return {
            "cam_pos_vox": pose_out["cam_pos_vox"],                # [B, S, 3]
            "cam_dir": pose_out["cam_dir"],                        # [B, S, 3]
            "other_agent_pos_vox": pose_out["other_agent_pos_vox"],# [B, S, 3]
            "depth_bin_logits": depth_bin_logits,                  # [B, S, 128, H', W']
            "depth_full": depth_full,                              # [B, S, H', W']
            "depth_local": depth_local,                            # [B, S, H', W']
            "depth_conf": depth_conf,                              # [B, S, H', W']
            "depth_conf_logit": depth_conf_logit,                  # [B, S, H', W']
            "pointmap_direct": pointmap_direct,                    # [B, S, H', W', 3]
            "block_logits": block_logits,                          # [B, S, 402, H', W']
            "mask_logits": mask_logits,                            # [B, S, 3, H', W']
        }


def compute_stage1_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    depth_bins: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute coupled pose + discrete depth + pointmap + 402-class semantic + validity losses."""
    gt_pos = batch["cam_pos_vox"].float()       # [B, 2, 3]
    gt_dir = batch["cam_dir"].float()           # [B, 2, 3]
    gt_depth = batch["gt_depth"].float()        # [B, 2, H', W']
    gt_block = batch["gt_block"].long()         # [B, 2, H', W']
    gt_pts = batch["gt_pointmap"].float()       # [B, 2, H', W', 3]
    gt_px_cls = batch["gt_px_class"].long()     # [B, 2, H', W']
    hit_mask = batch["gt_hit_static"].bool()    # [B, 2, H', W']
    fov_x = batch["fov_x"].float()              # [B, 2]
    fov_y = batch["fov_y"].float()              # [B, 2]

    # 1. Pose loss (View 0 sub-voxel & grid alignment + View 1 metric pose)
    pred_pos = out["cam_pos_vox"]
    pred_dir = out["cam_dir"]
    loss_pos_v0 = F.smooth_l1_loss(pred_pos[:, 0], gt_pos[:, 0], beta=0.25)
    loss_pos_v1 = F.smooth_l1_loss(pred_pos[:, 1:], gt_pos[:, 1:], beta=0.5)
    cos_sim = (pred_dir * F.normalize(gt_dir, dim=-1, eps=1e-6)).sum(dim=-1).clamp(-1.0, 1.0)
    loss_dir = (1.0 - cos_sim).mean()
    loss_pose = 2.0 * loss_pos_v0 + loss_pos_v1 + 5.0 * loss_dir

    # 2. Discrete depth bin CE + log-L1 + spatial gradient edge loss + confidence calibration
    hit_f = hit_mask.float()
    hit_denom = hit_f.sum().clamp_min(1.0)
    # Find nearest discrete bin index for each GT depth
    diff_bins = (gt_depth.unsqueeze(2) - depth_bins.view(1, 1, -1, 1, 1)).abs()
    gt_bin_idx = diff_bins.argmin(dim=2)  # [B, 2, H', W']

    bin_logits = out["depth_bin_logits"]  # [B, 2, D, H', W']
    ce_depth_raw = F.cross_entropy(
        bin_logits.flatten(0, 1),
        gt_bin_idx.flatten(0, 1),
        reduction="none",
    ).view_as(gt_depth)
    loss_depth_ce = (ce_depth_raw * hit_f).sum() / hit_denom

    # Smooth log-L1 on local-window expectation (and slight weight on full expectation)
    pred_d_local = out["depth_local"]
    pred_d_full = out["depth_full"]
    log_l1 = (torch.log(pred_d_local.clamp_min(0.1)) - torch.log(gt_depth.clamp_min(0.1))).abs()
    abs_l1 = (pred_d_local - gt_depth).abs()
    loss_depth_reg = ((log_l1 + 0.15 * abs_l1) * hit_f).sum() / hit_denom
    loss_depth_full = ((pred_d_full - gt_depth).abs() * hit_f).sum() / hit_denom

    # Edge-preserving gradient loss on depth
    gx_p = pred_d_local[..., :, 1:] - pred_d_local[..., :, :-1]
    gx_g = gt_depth[..., :, 1:] - gt_depth[..., :, :-1]
    mx = (hit_mask[..., :, 1:] & hit_mask[..., :, :-1]).float()
    gy_p = pred_d_local[..., 1:, :] - pred_d_local[..., :-1, :]
    gy_g = gt_depth[..., 1:, :] - gt_depth[..., :-1, :]
    my = (hit_mask[..., 1:, :] & hit_mask[..., :-1, :]).float()
    loss_depth_grad = (
        ((gx_p - gx_g).abs() * mx).sum() / mx.sum().clamp_min(1.0)
        + ((gy_p - gy_g).abs() * my).sum() / my.sum().clamp_min(1.0)
    )

    # Confidence calibration: target=1 if |pred_d_local - gt_depth| <= 0.5 blocks, else 0
    conf_target = (abs_l1.detach() <= 0.5).float()
    conf_bce = F.binary_cross_entropy_with_logits(out["depth_conf_logit"], conf_target, reduction="none")
    loss_conf = (conf_bce * hit_f).sum() / hit_denom

    loss_depth = loss_depth_ce + 2.0 * loss_depth_reg + 0.5 * loss_depth_full + 0.5 * loss_depth_grad + 0.25 * loss_conf

    # 3. Coupled 3D Pointmap loss: BOTH unprojected(pred_pose, pred_depth) AND direct point_head
    H_s, W_s = gt_depth.shape[-2:]
    pred_rays = world_camera_rays(pred_dir, fov_x, fov_y, H_s, W_s)  # [B, 2, H', W', 3]
    unproj_pts = pred_pos[:, :, None, None, :] + pred_d_local[..., None] * pred_rays
    # Scale by 1/12 so loss magnitude is O(1)
    loss_pt_unproj = (F.smooth_l1_loss(unproj_pts / 12.0, gt_pts / 12.0, beta=0.05, reduction="none").mean(-1) * hit_f).sum() / hit_denom
    loss_pt_direct = (F.smooth_l1_loss(out["pointmap_direct"] / 12.0, gt_pts / 12.0, beta=0.05, reduction="none").mean(-1) * hit_f).sum() / hit_denom
    loss_pointmap = 2.0 * loss_pt_unproj + loss_pt_direct

    # 4. 402-class First-Hit Block Semantics (Focal + optional inverse-sqrt class weights)
    blk_logits = out["block_logits"].flatten(0, 1)  # [B*2, 402, H', W']
    blk_target = gt_block.flatten(0, 1)             # [B*2, H', W']
    ce_sem_raw = F.cross_entropy(
        blk_logits,
        blk_target,
        weight=class_weights,
        reduction="none",
    ).view_as(gt_depth)
    # Focal modulation (gamma=1.0) emphasizes rare/hard blocks (tree trunks, wood, snow)
    with torch.no_grad():
        ce_unweighted = F.cross_entropy(blk_logits, blk_target, reduction="none").view_as(gt_depth)
        pt = torch.exp(-ce_unweighted).clamp(1e-4, 1.0)
        focal_mod = (1.0 - pt)
    loss_sem = ((ce_sem_raw * (0.5 + focal_mod)) * hit_f).sum() / hit_denom

    # 5. 3-class Pixel Validity / Entity & HUD Mask loss
    valid_px = gt_px_cls >= 0
    loss_mask = F.cross_entropy(
        out["mask_logits"].flatten(0, 1),
        gt_px_cls.clamp_min(0).flatten(0, 1),
        reduction="none",
    ).view_as(gt_depth)
    loss_mask = (loss_mask * valid_px.float()).sum() / valid_px.float().sum().clamp_min(1.0)

    # 6. Other-agent 3D localization auxiliary loss (for facing-each-other scenes)
    other_vis = batch["other_agent_vis"].float()  # [B, 2]
    if other_vis.sum() > 0:
        other_err = F.smooth_l1_loss(
            out["other_agent_pos_vox"], batch["other_agent_pos_vox"].float(), beta=0.5, reduction="none"
        ).mean(-1)
        loss_other = (other_err * other_vis).sum() / other_vis.sum().clamp_min(1.0)
    else:
        loss_other = pred_pos.sum() * 0.0

    total = (
        2.0 * loss_pose
        + 2.0 * loss_depth
        + 1.5 * loss_pointmap
        + 2.0 * loss_sem
        + 0.5 * loss_mask
        + 0.3 * loss_other
    )

    with torch.no_grad():
        sem_acc = ((out["block_logits"].argmax(dim=2) == gt_block) & hit_mask).float().sum() / hit_denom
        d_mae = (abs_l1 * hit_f).sum() / hit_denom
        d_hb = ((abs_l1 <= 0.5) & hit_mask).float().sum() / hit_denom
        v0_pos_err = (pred_pos[:, 0] - gt_pos[:, 0]).norm(dim=-1).mean()
        v1_pos_err = (pred_pos[:, 1] - gt_pos[:, 1]).norm(dim=-1).mean()
        v0_deg = torch.rad2deg(torch.acos(cos_sim[:, 0].clamp(-1.0 + 1e-6, 1.0 - 1e-6))).mean()
        v1_deg = torch.rad2deg(torch.acos(cos_sim[:, 1].clamp(-1.0 + 1e-6, 1.0 - 1e-6))).mean()

    stats = {
        "loss": float(total.detach()),
        "loss_pose": float(loss_pose.detach()),
        "loss_depth": float(loss_depth.detach()),
        "loss_pointmap": float(loss_pointmap.detach()),
        "loss_sem": float(loss_sem.detach()),
        "loss_mask": float(loss_mask.detach()),
        "sem_2d_acc": float(sem_acc),
        "depth_mae": float(d_mae),
        "depth_hb_2d": float(d_hb),
        "v0_pos_err": float(v0_pos_err),
        "v1_pos_err": float(v1_pos_err),
        "v0_deg_err": float(v0_deg),
        "v1_deg_err": float(v1_deg),
    }
    return total, stats
