"""World Generator checkpoint loading, item-vocab safety remap, and shared utilities."""
from __future__ import annotations

from dataclasses import fields as dataclass_fields, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import torch

from miworld.bundle import ROOT, Bundle

assets = Bundle(os.environ.get("MIWORLD_ROOT"))
MANIFEST_PATH = ROOT / "data/miworld_v1_manifest.json"
VOCAB_PATH = assets.root / assets.assets["vocab"]["path"]
WAN_VAE_PATH = assets.root / assets.assets["wan_vae"]["path"]

CATEGORIES = ["core", "auxiliary", "freeplay", "movement", "combat"]

V1_DEFAULT_RENDERER_ARGS: dict = {
    "num_block_classes": 402,
    "item_vocab_size": 13,
    "input_h": 45,
    "input_w": 80,
    "patch_size": (3, 2),
    "in_channels": 16,
    "hidden_size": 1024,
    "depth": 12,
    "num_heads": 16,
    "voxel_channels": 32,
    "condition_dim": 256,
    "actor_channels": 32,
    "max_agents": 8,
    "context_frames": 47,
    "cache_frames": 24,
    "block_frames": 2,
    "temporal_downsampling": 4,
    "preserve_intragroup_motion": True,
    "bidirectional_attention": False,
    "persist_protocol": False,
    "clip_noise_time_shift": 1.0,
    "diffusion_time_scale": 1000.0,
    "qk_rms_norm": True,
    "gradient_checkpointing": True,
    "gpu_rasterizer": True,
    "unified_player_reference": True,
    "player_reference_grid_size": (16, 8),
    "player_reference_position_encoding": True,
    "simple_conditioning": True,
    "fixed_spatial_reference": True,
    "discrete_player_appearance": True,
    "disable_player_reference_condition": True,
    "appearance_uv_view_condition": True,
    "split_player_conditioning": True,
    "other_player_condition_blocks": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "gated_other_player_conditioning": True,
    "other_player_roi_adaln": True,
    "other_player_action_orientation_only": True,
    "roi_appearance_channels": 32,
}


def torch_load_trusted(path: str | Path, *, map_location="cpu", mmap: bool = True):
    """Load inference weights with weights_only=True first, falling back only for full training snapshots."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True, mmap=mmap)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False, mmap=mmap)


def extract_renderer_args_dict(payload: dict) -> dict:
    """Extract a RendererArgs field dict from student, causal/full, or legacy bidir checkpoints."""
    if "student_args" in payload and isinstance(payload["student_args"], dict):
        return dict(payload["student_args"])
    cfg = payload.get("config")
    if isinstance(cfg, dict):
        for key in ("renderer", "renderer_args"):
            if isinstance(cfg.get(key), dict):
                return dict(cfg[key])
        models_cfg = cfg.get("models")
        if isinstance(models_cfg, dict) and isinstance(models_cfg.get("student_args"), dict):
            return dict(models_cfg["student_args"])
        if "num_block_classes" in cfg and "item_vocab_size" in cfg:
            return dict(cfg)
    if isinstance(payload.get("renderer_args"), dict):
        return dict(payload["renderer_args"])
    raise KeyError(
        f"Could not find renderer configuration in checkpoint keys {sorted(payload.keys())[:12]}"
    )


def load_renderer_checkpoint(
    ckpt_path: str | Path | None,
    *,
    overrides: dict | None = None,
    base_ckpt: str | Path | None = None,
    expected_step: int = 0,
    default_args: dict | None = None,
):
    """Build and optionally populate a Renderer from any MI-World checkpoint format or from scratch.

    Supports:
      - Released / DMD checkpoints: ``{"student", "student_args"}``
      - Full / causal / updated bidir checkpoints: ``{"model", "config": {"renderer": ...}}``
      - Legacy bidir patch checkpoints: ``{"m3_patch", "config": {"renderer_args": ...}}``
        (automatically overlays onto ``base_ckpt`` only when needed)
      - ``ckpt_path=None``: fresh from-scratch initialization using ``V1_DEFAULT_RENDERER_ARGS``
    """
    from .renderer import Renderer, RendererArgs

    valid_fields = {f.name for f in dataclass_fields(RendererArgs)}
    overrides = dict(overrides or {})

    if ckpt_path is None:
        raw_cfg = {**V1_DEFAULT_RENDERER_ARGS, **(default_args or {})}
        filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
        r_args = replace(RendererArgs(**filtered), **overrides)
        renderer = Renderer(r_args)
        meta = {
            "parent_path": None,
            "base_path": None,
            "parent_step": 0,
            "checkpoint_format": "from_scratch",
            "loaded_tensors": 0,
        }
        return renderer, meta

    ckpt_path = Path(ckpt_path)
    payload = torch_load_trusted(ckpt_path, map_location="cpu", mmap=True)
    got_step = int(payload.get("step", payload.get("generator_step", -1)))
    if expected_step > 0 and got_step != expected_step:
        raise ValueError(f"Expected checkpoint step={expected_step}, got {got_step} ({ckpt_path})")

    raw_cfg = extract_renderer_args_dict(payload)
    filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    r_args = replace(RendererArgs(**filtered), **overrides)
    renderer = Renderer(r_args)

    resolved_base = None
    if "model" in payload:
        sd = payload["model"]
        fmt = "model"
        renderer.load_state_dict(sd, strict=True)
    elif "student" in payload:
        sd = payload["student"]
        fmt = "student"
        renderer.load_state_dict(sd, strict=True)
    elif "m3_patch" in payload:
        sd = payload["m3_patch"]
        fmt = "m3_patch"
        if base_ckpt is not None:
            base_candidate = Path(base_ckpt)
            if not base_candidate.is_file():
                raise FileNotFoundError(
                    f"Partial m3_patch checkpoint {ckpt_path} requires --base-ckpt (not found: {base_candidate})"
                )
            base_state = torch_load_trusted(base_candidate, map_location="cpu", mmap=True)
            base_sd = base_state.get("model", base_state.get("student", base_state))
            renderer.load_state_dict(base_sd, strict=True)
            resolved_base = str(base_candidate)
            del base_state
        res = renderer.load_state_dict(sd, strict=(resolved_base is None))
        if res.unexpected_keys:
            raise RuntimeError(f"Unexpected m3_patch keys in {ckpt_path}: {res.unexpected_keys[:10]}")
        if resolved_base is None and res.missing_keys:
            raise FileNotFoundError(
                f"Partial m3_patch checkpoint {ckpt_path} is missing {len(res.missing_keys)} tensors "
                f"(e.g. {res.missing_keys[:3]}); pass --base-ckpt or use a full model/student checkpoint."
            )
    else:
        raise ValueError(
            f"Unrecognized renderer checkpoint format in {ckpt_path}: keys={sorted(payload.keys())[:12]}"
        )

    meta = {
        "parent_path": str(ckpt_path),
        "base_path": resolved_base,
        "parent_step": got_step,
        "parent_best": float(payload.get("best", float("nan"))),
        "checkpoint_format": fmt,
        "loaded_tensors": len(sd),
    }
    del payload
    return renderer, meta

from miworld.utils.item_vocab import (
    ITEM_REMAP,
    LEGACY_ITEM_VOCAB_SIZE,
    remap_raw_tensor_to_generator,
)


def remap_held_items(conditions: dict) -> dict:
    held = conditions.get("held_item")
    if held is not None:
        remapped = remap_raw_tensor_to_generator(held, LEGACY_ITEM_VOCAB_SIZE)
        if remapped.numel() and (int(remapped.min().item()) < 0 or int(remapped.max().item()) >= LEGACY_ITEM_VOCAB_SIZE):
            raise ValueError(
                f"held_item out of range [0, {LEGACY_ITEM_VOCAB_SIZE - 1}] after remap: "
                f"min={int(remapped.min().item())}, max={int(remapped.max().item())}"
            )
        conditions["held_item"] = remapped
    return conditions


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def device_group(group: dict, device: torch.device) -> dict:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in group.items()
    }


def cosine_warmup_factor(step: int, total_steps: int, warmup_steps: int = 100, min_ratio: float = 0.2) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-3, float(step + 1) / float(warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def install_utils3d_shim() -> None:
    import inspect
    try:
        import utils3d
        import utils3d.torch
    except ModuleNotFoundError:
        return

    if not hasattr(utils3d.torch, "to4x4"):
        def _to4x4(rotation, translation):
            shape = rotation.shape[:-2] + (4, 4)
            result = torch.zeros(shape, dtype=rotation.dtype, device=rotation.device)
            result[..., :3, :3] = rotation
            result[..., :3, 3] = translation
            result[..., 3, 3] = 1
            return result
        utils3d.torch.to4x4 = _to4x4

    if "fov" not in inspect.signature(utils3d.torch.perspective_from_fov).parameters:
        _orig = utils3d.torch.perspective_from_fov
        def _pff(*, fov=None, width=None, height=None, near, far, **kwargs):
            if fov is not None:
                return _orig(fov_x=fov, aspect_ratio=float(width) / float(height), near=near, far=far)
            return _orig(near=near, far=far, **kwargs)
        utils3d.torch.perspective_from_fov = _pff


install_utils3d_shim()
