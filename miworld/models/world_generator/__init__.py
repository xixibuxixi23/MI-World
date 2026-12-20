"""World Generator models: causal multi-view video renderer, Wan2.1 codec, backbone, and checkpoint utilities."""
from __future__ import annotations

_EXPORTS = {
    "WorldGenerator": (".generator", "WorldGenerator"),
    "WorldGeneratorCheckpointPaths": (".generator", "WorldGeneratorCheckpointPaths"),
    "WorldGeneratorPolicy": (".generator", "WorldGeneratorPolicy"),
    "WorldGeneratorPolicyArgs": (".generator", "WorldGeneratorPolicyArgs"),
    "Renderer": (".renderer", "Renderer"),
    "RendererArgs": (".renderer", "RendererArgs"),
    "WanRendererCodec": (".codec", "WanRendererCodec"),
    "StreamingWanVAEDecoder": (".codec", "StreamingWanVAEDecoder"),
    "load_renderer_checkpoint": (".checkpoint", "load_renderer_checkpoint"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        from importlib import import_module
        mod, attr = _EXPORTS[name]
        return getattr(import_module(mod, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
