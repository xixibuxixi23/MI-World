from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

from ..bot.behaviors import (BehaviorConfig, CombatPlayerBehavior, GuardBehavior,
                             PeacefulBehavior, RoamingBehavior, ZombieBehavior, SkeletonBehavior)
from ..bot.controllers import BotController
from .protocols import EpisodeProtocol, make_protocol
from .specs import Role, SCENARIOS, ScenarioSpec
from .planning import agent_kinds_for_episode, behavior_profile


@dataclass(frozen=True, slots=True)
class ScenarioBundle:
    spec: ScenarioSpec
    protocol: EpisodeProtocol
    controllers: tuple[BotController, ...]


def make_role_controller(
    role: Role, config: BehaviorConfig, agent_kind: str = "human_like",
) -> BotController:
    profile = behavior_profile(role, agent_kind)
    if role in {Role.HOSTILE_NPC, Role.DEFENDER_NPC}:
        config = replace(
            config, combat_profile=profile,
            attack_reach=2.7 if profile == "skeleton_swordsman" else config.attack_reach,
        )
    if role == Role.ROAMER: return RoamingBehavior(config)
    if role == Role.PEACEFUL_NPC: return PeacefulBehavior(config)
    if role == Role.HOSTILE_NPC:
        if agent_kind == "npc_skeleton": return SkeletonBehavior(config)
        if agent_kind in {"npc_zombie", "human_like"}: return ZombieBehavior(config)
        raise ValueError(f"unsupported hostile resident kind: {agent_kind}")
    if role == Role.DEFENDER_NPC: return GuardBehavior(config)
    if role == Role.COMBAT_PLAYER: return CombatPlayerBehavior(config)
    raise ValueError("builder slots require an explicit task controller")


def make_scenario(
    scenario_id: str, *, seed: int, yaw_gains: tuple[float, ...],
    pitch_gains: tuple[float, ...], builder_controllers: Mapping[int, BotController] | None = None,
    episode_type: str | None = None,
) -> ScenarioBundle:
    spec = SCENARIOS[scenario_id]
    if len(yaw_gains) != spec.num_agents or len(pitch_gains) != spec.num_agents:
        raise ValueError("mouse calibration count must match scenario slots")
    builders = dict(builder_controllers or {})
    agent_kinds = agent_kinds_for_episode(spec, seed)
    controllers = []
    for index, role in enumerate(spec.roles):
        if role == Role.BUILDER:
            if index not in builders: raise ValueError(f"missing builder controller for slot {index}")
            controllers.append(builders[index])
        else:
            controllers.append(make_role_controller(role, BehaviorConfig(
                seed=seed * 101 + index, yaw_gain=yaw_gains[index], pitch_gain=pitch_gains[index],
            ), agent_kinds[f"agent{index}"]))
    return ScenarioBundle(spec, make_protocol(spec, seed, episode_type), tuple(controllers))
