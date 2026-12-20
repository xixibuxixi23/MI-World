"""Text-conditioned autonomous NPC policy inserted into frozen World Generator layers."""
from __future__ import annotations

_EXPORTS = {
    "InsertedInhabitantPolicy": (".policy", "InsertedInhabitantPolicy"),
    "InsertedPolicyArgs": (".policy", "InsertedPolicyArgs"),
    "ActionChunkDecoder": (".action_chunk_decoder", "ActionChunkDecoder"),
    "JointActionDecoder": (".joint_action_decoder", "JointActionDecoder"),
    "NPCInputEncoder": (".input_encoder", "NPCInputEncoder"),
    "InteractionHistoryEncoder": (".interaction_history", "InteractionHistoryEncoder"),
    "StructuredActionHead": (".structured_action", "StructuredActionHead"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        from importlib import import_module
        mod, attr = _EXPORTS[name]
        return getattr(import_module(mod, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
