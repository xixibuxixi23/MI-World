from __future__ import annotations

import copy
from typing import Mapping

from .specs import Role, ScenarioSpec


HOSTILE_AGENT_KINDS = ("npc_zombie", "npc_skeleton")
HUMAN_SKIN_CATALOG = tuple(
    f"human-default-v1-{name}-{model}"
    for name in ("steve", "alex", "ari", "efe", "kai", "makena", "noor", "sunny", "zuri")
    for model in ("wide", "slim")
)

# Minimal two-player identity profile. Keep this separate from
# HUMAN_SKIN_CATALOG: fixed-skin collection permits at most two human slots,
# always Steve then Alex; every remaining slot must be an NPC.
CANONICAL_HUMAN_SKINS = (
    "human-default-v1-steve-wide",
    "human-default-v1-alex-slim",
)

MELEE_WEAPONS = (
    {
        "weapon": "sword",
        "weapon_item": "miworld_task:npc_sword",
        "weapon_texture": "default_tool_steelsword.png",
        "damage": 2,
        "attack_frequency": 0.625,
    },
    {
        "weapon": "axe",
        "weapon_item": "miworld_task:npc_axe",
        "weapon_texture": "default_tool_steelaxe.png",
        "damage": 3,
        "attack_frequency": 1.11111111,
    },
)

COMBAT_PLAYER_WEAPON = {
    "weapon": "iron_sword",
    "weapon_item": "mcl_tools:sword_iron",
    "weapon_texture": "default_tool_steelsword.png",
    "damage": 6,
    "attack_frequency": 0.625,
}


def _melee_weapon(seed: int, offset: int = 0) -> dict:
    """Choose a reproducible, balanced visible melee loadout."""
    return dict(MELEE_WEAPONS[(seed + offset) % len(MELEE_WEAPONS)])


def agent_weapons_for_episode(
    spec: ScenarioSpec, seed: int, agent_kinds: Mapping[str, str] | None = None,
) -> dict[str, dict]:
    """Equip every combat role while keeping hostile damage balanced."""
    kinds = dict(agent_kinds or agent_kinds_for_episode(spec, seed))
    hostile_slots = tuple(
        index for index, role in enumerate(spec.roles) if role == Role.HOSTILE_NPC
    )
    result = {
        f"agent{slot}": (
            dict(MELEE_WEAPONS[0])
            if kinds[f"agent{slot}"] == "npc_skeleton"
            else _melee_weapon(seed // len(HOSTILE_AGENT_KINDS), order)
        )
        for order, slot in enumerate(hostile_slots)
    }
    for index, role in enumerate(spec.roles):
        if role in {Role.COMBAT_PLAYER, Role.DEFENDER_NPC}:
            result[f"agent{index}"] = dict(COMBAT_PLAYER_WEAPON)
    return result


def native_mobs_for_episode(
    spec: ScenarioSpec, seed: int, episode_type: str | None,
) -> tuple[dict, ...]:
    """Legacy field retained as empty: every resident now occupies an agent slot."""
    return ()


def controller_source(role: Role) -> str:
    return "privileged_geometry_teacher" if role == Role.BUILDER else "script_expert"


def backend_kind(role: Role, hostile_kind: str = "npc_zombie") -> str:
    if role == Role.PEACEFUL_NPC: return "npc_villager"
    if role == Role.HOSTILE_NPC: return hostile_kind
    if role == Role.DEFENDER_NPC: return "npc_villager"
    return "human_like"


def agent_kinds_for_episode(spec: ScenarioSpec, seed: int) -> dict[str, str]:
    hostile_order = 0
    result = {}
    for index, role in enumerate(spec.roles):
        hostile_kind = "npc_zombie"
        if role == Role.HOSTILE_NPC:
            hostile_kind = HOSTILE_AGENT_KINDS[(seed + hostile_order) % len(HOSTILE_AGENT_KINDS)]
            hostile_order += 1
        result[f"agent{index}"] = backend_kind(role, hostile_kind)
    return result


def skin_catalog_ids_for_episode(agent_kinds: Mapping[str, str], seed: int) -> dict[str, str]:
    """Assign stable public appearance IDs independently of model time windows."""
    values = {}
    for index, (agent_id, kind) in enumerate(sorted(agent_kinds.items())):
        if kind == "human_like":
            catalog_index = (abs(int(seed)) * 37 + index * 17) % len(HUMAN_SKIN_CATALOG)
            values[agent_id] = HUMAN_SKIN_CATALOG[catalog_index]
        else:
            values[agent_id] = f"{kind}-v1"
    return values


def fixed_skin_catalog_ids(agent_kinds: Mapping[str, str]) -> dict[str, str]:
    """Assign the same classic skins to resident slots in every episode."""
    values = {}
    human_index = 0
    for agent_id, kind in sorted(agent_kinds.items()):
        if kind == "human_like":
            values[agent_id] = CANONICAL_HUMAN_SKINS[
                human_index % len(CANONICAL_HUMAN_SKINS)
            ]
            human_index += 1
        else:
            values[agent_id] = f"{kind}-v1"
    return values


def behavior_family(role: Role) -> str:
    """Model-agnostic capability family used to route a learned policy later."""
    if role == Role.BUILDER:
        return "language_builder"
    if role == Role.PEACEFUL_NPC:
        return "villager"
    if role in {Role.HOSTILE_NPC, Role.DEFENDER_NPC}:
        return "combat"
    return "external_control"


def behavior_profile(role: Role, agent_kind: str) -> str:
    if role == Role.BUILDER:
        return "language_builder"
    if role == Role.ROAMER:
        return "roamer"
    if role == Role.COMBAT_PLAYER:
        return "combat_player"
    if role == Role.PEACEFUL_NPC:
        return "villager_peaceful"
    if role == Role.DEFENDER_NPC:
        return "villager_defender"
    if role == Role.HOSTILE_NPC and agent_kind == "npc_skeleton":
        return "skeleton_swordsman"
    if role == Role.HOSTILE_NPC:
        return "zombie_melee"
    raise ValueError(f"unsupported role: {role}")


def behavior_routes_for_episode(
    spec: ScenarioSpec, agent_kinds: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """Record fixed episode-level behavior provenance without per-frame duplication."""
    kinds = dict(agent_kinds or agent_kinds_for_episode(spec, 0))
    return {
        f"agent{index}": {
            "family": behavior_family(role),
            "profile": behavior_profile(role, kinds[f"agent{index}"]),
        }
        for index, role in enumerate(spec.roles)
    }


def task_actor_slots(spec: ScenarioSpec) -> tuple[int, ...]:
    """Slots assigned physical block targets by the task Lua mod."""
    builders = spec.builder_slots
    if builders: return builders
    if spec.protocol == "free_edit": return tuple(range(spec.num_agents))
    return tuple()


def make_scenario_task(task: Mapping, spec: ScenarioSpec, seed: int,
                       episode_type: str | None = None,
                       native_mobs: tuple[Mapping, ...] | list[Mapping] | None = None,
                       skin_catalog_ids: Mapping[str, str] | None = None) -> dict:
    """Decorate a normal task with explicit per-target ownership and slot metadata."""
    value = copy.deepcopy(dict(task))
    actors = task_actor_slots(spec)
    agent_kinds = agent_kinds_for_episode(spec, seed)
    value.update({
        "builder_mode": "scenario",
        "recipe_id": value.get("family"),
        "cooperation_policy": "explicit_or_horizontal_regions_v1",
        "scenario_id": spec.scenario_id,
        "scenario_name": spec.name,
        "scenario_protocol": spec.protocol,
        "scenario_seed": seed,
        "episode_type": episode_type,
        "num_agents": spec.num_agents,
        "agent_roles": {f"agent{i}": role.value for i, role in enumerate(spec.roles)},
        "agent_kinds": agent_kinds,
        "skin_catalog_ids": (
            dict(skin_catalog_ids)
            if skin_catalog_ids is not None
            else skin_catalog_ids_for_episode(agent_kinds, seed)
        ),
        "behavior_routes": behavior_routes_for_episode(spec, agent_kinds),
        "controller_sources": {
            f"agent{i}": controller_source(role) for i, role in enumerate(spec.roles)
        },
        "language_builder_slots": list(spec.builder_slots),
        "npc_slots": list(spec.npc_slots),
        "combat_enabled": spec.combat_enabled,
        "natural_health_regeneration": False,
        "health_transition_policy": "damage_only_no_positive_hp_change_v1",
        "dig_source_policy": "preserve_natural",
        "spawn_layout": "seeded_task_ring_v1",
        "advancement_overlays": "disabled",
        # New data never creates an engine-controlled resident. Keep the field
        # empty so older readers can still consume the manifest.
        "native_mobs": [],
        "agent_weapons": agent_weapons_for_episode(spec, seed, agent_kinds),
    })
    if spec.protocol == "appearance_counterfactual":
        # The engine's provisional new-player spawn depends on connection
        # timing. S11 must not inherit it because variants are causal pairs.
        value["fixed_search_anchor"] = {"x": 0, "y": 16, "z": 0}
        value["appearance_arena"] = "sealed_47x47_v2"
    expected_skin_agents = set(agent_kinds)
    if set(value["skin_catalog_ids"]) != expected_skin_agents:
        raise ValueError(
            "skin_catalog_ids must contain exactly "
            f"{sorted(expected_skin_agents)}"
        )
    cursor = 0
    per_actor_counts = {slot: 0 for slot in actors}
    flattened_offsets = []
    spatial_actor = {}
    if spec.builder_slots:
        unique_offsets = sorted({
            tuple(offset)
            for component in value.get("components") or ()
            for offset in component.get("target_offsets") or ()
        })
        if unique_offsets:
            spans = [max(offset[axis] for offset in unique_offsets)
                     - min(offset[axis] for offset in unique_offsets) for axis in range(3)]
            dominant_axis = max((0, 2), key=lambda axis: spans[axis])
            columns = sorted({(offset[0], offset[2]) for offset in unique_offsets},
                             key=lambda pos: (pos[0], pos[1]) if dominant_axis == 0
                             else (pos[1], pos[0]))
            column_actor = {
                column: actors[min(len(actors) - 1, rank * len(actors) // len(columns))]
                for rank, column in enumerate(columns)
            }
            spatial_actor = {offset: column_actor[(offset[0], offset[2])]
                             for offset in unique_offsets}
    for component in value.get("components") or ():
        offsets = component.get("target_offsets") or ()
        explicit_slots = component.get("target_actor_slots") or ()
        if explicit_slots and len(explicit_slots) not in {1, len(offsets)}:
            raise ValueError("target_actor_slots must have length one or match target_offsets")
        assigned = ([int(explicit_slots[0])] * len(offsets)
                    if len(explicit_slots) == 1 else [int(slot) for slot in explicit_slots]
                    if explicit_slots else
                    [spatial_actor[tuple(offset)] for offset in offsets]
                    if spatial_actor else
                    [actors[(cursor + index) % len(actors)] if actors else None
                     for index in range(len(offsets))])
        invalid = [slot for slot in assigned if slot is not None and slot not in actors]
        if invalid:
            raise ValueError(f"component assigns targets to non-editor slots: {invalid}")
        if spec.protocol == "free_edit" and actors:
            spaced = []
            for offset, slot in zip(offsets, assigned):
                lane = per_actor_counts[slot]
                per_actor_counts[slot] += 1
                spaced.append([
                    int(round((slot - (spec.num_agents - 1) / 2) * 2)),
                    int(offset[1]), lane * 3,
                ])
            component["target_offsets"] = spaced
            offsets = spaced
        component["target_actors"] = [f"agent{slot}" if slot is not None else None
                                      for slot in assigned]
        flattened_offsets.extend(offsets)
        cursor += len(offsets)
    if flattened_offsets:
        value["target_offsets"] = flattened_offsets
    return value


def scenario_runtime_config(spec: ScenarioSpec, agent_kinds: Mapping[str, str] | None = None) -> dict:
    kinds = dict(agent_kinds or agent_kinds_for_episode(spec, 0))
    return {
        "enable_pvp": spec.combat_enabled,
        "enable_damage": True,
        "mobs_spawn": False,
        "only_peaceful_mobs": not spec.combat_enabled,
        "craftium_agent_roles": ",".join(kinds[f"agent{index}"] for index in range(spec.num_agents)),
        "craftium_num_agents": spec.num_agents,
    }
