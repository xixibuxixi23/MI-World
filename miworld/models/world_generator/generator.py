"""Unified MI-World World Generator interface.

The World Generator contains two cooperating components:

* ``renderer``: the causal multi-view video renderer.
* ``policy``: the optional text-conditioned NPC policy inserted into frozen renderer layers.

Renderer and policy checkpoints stay separate on disk so renderer updates and policy
updates remain modular while exposing one unified deployment interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ..npc_policy.policy import InsertedInhabitantPolicy, InsertedPolicyArgs
from .renderer import Renderer, RendererArgs


WorldGeneratorPolicy = InsertedInhabitantPolicy
WorldGeneratorPolicyArgs = InsertedPolicyArgs


@dataclass(frozen=True)
class WorldGeneratorCheckpointPaths:
    """The two checkpoint artifacts that make up a policy-enabled World Generator."""

    renderer: Path
    policy: Path | None = None


class WorldGenerator(nn.Module):
    """Unified model for multi-view rendering and optional autonomous NPC policy inference.

    The renderer is frozen by ``WorldGeneratorPolicy`` during policy training and inference.
    ``forward_renderer`` and ``forward_policy`` remain explicit because their inputs and
    outputs have distinct contracts.
    """

    def __init__(
        self,
        renderer: Renderer,
        policy: WorldGeneratorPolicy | None = None,
    ) -> None:
        super().__init__()
        if policy is not None and policy.renderer is not renderer:
            raise ValueError("WorldGenerator policy must wrap the same renderer instance")
        # Register only one root module so state_dict paths are not duplicated.
        self.model = policy if policy is not None else renderer

    @property
    def renderer(self) -> Renderer:
        if isinstance(self.model, WorldGeneratorPolicy):
            return self.model.renderer
        return self.model

    @property
    def policy(self) -> WorldGeneratorPolicy | None:
        return self.model if isinstance(self.model, WorldGeneratorPolicy) else None

    @property
    def policy_enabled(self) -> bool:
        return self.policy is not None

    @classmethod
    def from_checkpoints(
        cls,
        renderer_checkpoint: str | Path,
        policy_checkpoint: str | Path | None = None,
        *,
        map_location: str | torch.device = "cpu",
        backbone_overrides: dict[str, Any] | None = None,
    ) -> "WorldGenerator":
        """Load renderer and optional NPC policy checkpoints.

        Supports both released DMD student renderer checkpoints
        (``student`` + ``student_args``) and full training renderer checkpoints
        (``model`` + ``config["renderer"]``). Policy checkpoints contain
        ``families`` and ``config``.
        """
        from .checkpoint import load_renderer_checkpoint, torch_load_trusted

        default_overrides: dict[str, Any] = {}
        if policy_checkpoint is not None:
            default_overrides = {
                "block_frames": 1,
                "context_frames": 33,
                "persist_protocol": True,
            }
        if backbone_overrides:
            default_overrides.update(backbone_overrides)

        renderer, _ = load_renderer_checkpoint(
            renderer_checkpoint,
            overrides=default_overrides or None,
        )
        renderer = renderer.to(map_location)

        if policy_checkpoint is None:
            return cls(renderer)

        policy_payload = torch_load_trusted(
            policy_checkpoint,
            map_location=map_location,
            mmap=True,
        )
        policy_config = policy_payload.get("config", {})
        policy = WorldGeneratorPolicy(renderer, WorldGeneratorPolicyArgs(**policy_config))
        policy.families.load_state_dict(policy_payload["families"], strict=True)
        policy = policy.to(map_location)
        return cls(renderer, policy)

    def forward_renderer(self, *args: Any, **kwargs: Any) -> Any:
        return self.renderer(*args, **kwargs)

    def forward_policy(self, *args: Any, **kwargs: Any) -> Any:
        if self.policy is None:
            raise RuntimeError("WorldGenerator was loaded without a policy checkpoint")
        return self.policy(*args, **kwargs)
