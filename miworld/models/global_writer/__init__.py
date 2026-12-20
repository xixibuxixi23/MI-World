"""Global World Writer models: two-view observer, 3D voxel VAE, and rectified latent flow completer."""
from __future__ import annotations

_EXPORTS = {
    "GlobalObserver": (".observer", "GlobalObserver"),
    "GlobalObserverArgs": (".observer", "GlobalObserverArgs"),
    "VoxelVAE3D": (".vae3d", "VoxelVAE3D"),
    "VoxelVAE3DArgs": (".vae3d", "VoxelVAE3DArgs"),
    "GlobalLatentFlow": (".latent_flow", "GlobalLatentFlow"),
    "GlobalLatentFlowArgs": (".latent_flow", "GlobalLatentFlowArgs"),
    "GlobalLatentFlowAdapter": (".latent_flow", "GlobalLatentFlowAdapter"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        from importlib import import_module
        mod, attr = _EXPORTS[name]
        return getattr(import_module(mod, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
