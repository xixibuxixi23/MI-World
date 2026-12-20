"""Local, versioned assets. No implicit downloads, globs or 'latest' fallback."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v1.json"
MANIFEST = ROOT / "weights.json"

# Fallback copy of configs/v1.json for non-editable `pip install .` installations
# where repo-root `configs/` is outside site-packages.
_DEFAULT_V1_CONFIG: dict = {
    "global_writer": {
        "stage2_steps": 24,
        "stage2_cfg": 1.5,
        "stage2_shift": 2.0,
        "stage2_temperature": 1.0,
        "step_inside": 0.3,
        "carve_margin": 0.55,
    },
    "local_writer": {"history": 4, "horizon": 8, "local_side": 13, "use_rgb": False},
    "world_generator": {"denoise_steps": 4, "shift": 5, "kv_window": 24, "sink": 0},
    "npc_policy": {
        "predict": 16,
        "execute": 8,
        "action_history": 64,
        "video_history": 8,
        "backbone_overrides": {
            "block_frames": 1,
            "context_frames": 33,
            "persist_protocol": True,
        },
    },
}

# Bidirectional aliases so manifests from pre-existing weight bundles stay compatible.
_ASSET_KEY_ALIASES: dict[str, str] = {
    "global_observer": "m1_observe",
    "global_vae3d": "m1_complete_vae",
    "global_latent_flow": "m1_complete_flow",
    "local_writer": "m2",
    "world_generator": "m3",
    "npc_policy": "policy",
}
_REVERSE_ALIASES: dict[str, str] = {v: k for k, v in _ASSET_KEY_ALIASES.items()}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Bundle:
    def __init__(self, root=None, *, training=False):
        self.root = Path(root or os.environ.get("MIWORLD_ROOT") or ROOT).resolve()
        if training:
            manifest = self.root / "training_assets.json"
        else:
            manifest = next(
                (p for p in (MANIFEST, self.root / "weights.json", Path.cwd() / "weights.json") if p.is_file()),
                MANIFEST,
            )
        self.assets = json.loads(manifest.read_text(encoding="utf-8"))
        cfg_path = next(
            (p for p in (CONFIG, self.root / "configs" / "v1.json", Path.cwd() / "configs" / "v1.json") if p.is_file()),
            None,
        )
        self.config = (
            json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg_path is not None
            else json.loads(json.dumps(_DEFAULT_V1_CONFIG))
        )
        self._checked = {}

    def _resolve_key(self, name: str) -> str:
        if name in self.assets:
            return name
        for alt in (_ASSET_KEY_ALIASES.get(name), _REVERSE_ALIASES.get(name)):
            if alt and alt in self.assets:
                return alt
        raise KeyError(name)

    def path(self, name: str, *, verify=True) -> Path:
        key = self._resolve_key(name)
        spec = self.assets[key]
        path = (self.root / spec["path"]).resolve()
        if self.root not in path.parents:
            raise ValueError(f"asset outside bundle: {key}")
        stat = path.stat()
        if stat.st_size != spec["bytes"]:
            raise ValueError(f"{key}: {stat.st_size} bytes, expected {spec['bytes']}")
        signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if verify and self._checked.get(key) != signature:
            if sha256(path) != spec["sha256"]:
                raise ValueError(f"{key}: SHA-256 mismatch")
            self._checked[key] = signature
        return path

    def check(self, *, quick=False):
        failures = []
        for key in self.assets:
            try:
                self.path(key, verify=not quick)
                print(f"{key:20} {'size OK' if quick else 'SHA-256 OK'}")
            except (OSError, ValueError) as exc:
                failures.append(key)
                print(f"{key:20} {exc}")
        return failures

    def read(self, name):
        return json.loads(self.path(name).read_text(encoding="utf-8"))

    def load(self, name):
        """Load verified inference weights using the restricted tensor loader."""
        import torch
        path = self.path(name)
        return torch.load(path, map_location="cpu", mmap=True,
                          weights_only=True)
