from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class EpisodeTypeSpec:
    """An activity recipe independent from the S01--S10 role layout."""

    episode_type: str
    family: str
    typical_steps: int
    compatible_scenarios: tuple[str, ...]
    solaris_typical_seconds: int
    implemented: bool = True
    requires_block_edits: bool = False
    requires_combat: bool = False
    solaris_name: str | None = None


# Activity names and ``solaris_typical_seconds`` follow the public
# SolarisEngine taxonomy. ``typical_steps`` is the native Craftium protocol
# budget. Controllers and protocols are native implementations; no Mineflayer
# source is executed or copied into the collector.
EPISODE_TYPES: Mapping[str, EpisodeTypeSpec] = {
    "straight_line_walk": EpisodeTypeSpec(
        "straight_line_walk", "movement", 200, ("S02", "S04", "S06"), 20,
        solaris_name="straightLineWalk"),
    "chase": EpisodeTypeSpec(
        "chase", "movement", 220, ("S02", "S04", "S06"), 10, solaris_name="chase"),
    "orbit": EpisodeTypeSpec(
        "orbit", "movement", 360, ("S02", "S04", "S06"), 60, solaris_name="orbit"),
    "appearance_turntable": EpisodeTypeSpec(
        "appearance_turntable", "appearance", 144, ("S11",), 24),
    "walk_look": EpisodeTypeSpec(
        "walk_look", "movement", 450, ("S02", "S04", "S06"), 60, solaris_name="walkLook"),
    "walk_look_away": EpisodeTypeSpec(
        "walk_look_away", "movement", 210, ("S02", "S04", "S06"), 60,
        solaris_name="walkLookAway"),
    "pvp": EpisodeTypeSpec(
        "pvp", "combat", 220, ("S09",), 15, requires_combat=True, solaris_name="pvp"),
    "pve": EpisodeTypeSpec(
        "pve", "combat", 220, ("S08", "S09", "S10"), 60,
        requires_combat=True, solaris_name="pve"),
    "build_structure": EpisodeTypeSpec(
        "build_structure", "building", 300, ("S01", "S03", "S05", "S07"), 15,
        requires_block_edits=True, solaris_name="buildStructure"),
    "place_and_mine": EpisodeTypeSpec(
        "place_and_mine", "building", 300, ("S01", "S03", "S05", "S07"), 120,
        requires_block_edits=True, solaris_name="placeAndMine"),
    "build_tower": EpisodeTypeSpec(
        "build_tower", "building", 520, ("S01",), 12,
        requires_block_edits=True, solaris_name="buildTower"),
    "mine_together": EpisodeTypeSpec(
        "mine_together", "mining", 520, ("S01",), 10,
        requires_block_edits=True, solaris_name="mine"),
    "tower_bridge": EpisodeTypeSpec(
        "tower_bridge", "building", 700, ("S01",), 22,
        requires_block_edits=True, solaris_name="towerBridge"),
    "build_house": EpisodeTypeSpec(
        "build_house", "building", 950, ("S01",), 120,
        requires_block_edits=True, solaris_name="buildHouse"),
    "collector": EpisodeTypeSpec(
        "collector", "mining", 650, ("S01",), 150,
        requires_block_edits=True, solaris_name="collector"),
}


def compatible_episode_types(scenario_id: str, *, implemented_only: bool = True) -> tuple[str, ...]:
    return tuple(
        name for name, spec in EPISODE_TYPES.items()
        if scenario_id in spec.compatible_scenarios and (spec.implemented or not implemented_only)
    )


def validate_episode_type(scenario_id: str, episode_type: str) -> EpisodeTypeSpec:
    try:
        spec = EPISODE_TYPES[episode_type]
    except KeyError as exc:
        raise ValueError(f"unknown episode type: {episode_type}") from exc
    if not spec.implemented:
        raise ValueError(f"episode type is catalogued but not implemented: {episode_type}")
    if scenario_id not in spec.compatible_scenarios:
        raise ValueError(f"episode type {episode_type} is incompatible with {scenario_id}")
    return spec


def sample_episode_type(
    scenario_id: str, rng: random.Random, *, candidates: Sequence[str] | None = None,
) -> str:
    values = tuple(compatible_episode_types(scenario_id) if candidates is None else candidates)
    if not values:
        raise ValueError(f"no implemented episode types for {scenario_id}")
    specs = [validate_episode_type(scenario_id, value) for value in values]
    weights = [1.0 / math.sqrt(spec.solaris_typical_seconds) for spec in specs]
    return rng.choices(values, weights=weights, k=1)[0]
