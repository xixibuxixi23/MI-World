"""Local World Writer models: 3D joint-action dynamics, engine prior, and event decoding."""
from __future__ import annotations

_EXPORTS = {
    "LocalWorldWriter": (".model", "LocalWorldWriter"),
    "LocalWorldWriterArgs": (".model", "LocalWorldWriterArgs"),
    "build_local_writer_from_config": (".model", "build_local_writer_from_config"),
    "recorded_body_angle_trajectory": (".model", "recorded_body_angle_trajectory"),
    "LocalWorldWriterV2": (".v2", "LocalWorldWriterV2"),
    "LocalWorldWriterV2Args": (".v2", "LocalWorldWriterV2Args"),
    "LocalWorldWriterEnginePrior": (".engine_prior", "LocalWorldWriterEnginePrior"),
    "LocalWorldWriterEnginePriorXYZ": (".engine_prior", "LocalWorldWriterEnginePriorXYZ"),
    "decode_unified_interactions": (".decode", "decode_unified_interactions"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        from importlib import import_module
        mod, attr = _EXPORTS[name]
        return getattr(import_module(mod, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
