from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable, Mapping

from ..tasks import MATERIALS, TaskSpec, make_task, sample_task
from .episode_types import EPISODE_TYPES, compatible_episode_types, sample_episode_type, validate_episode_type
from .episode_tasks import make_episode_task
from .specs import SCENARIOS
from .planning import (
    HUMAN_SKIN_CATALOG, agent_kinds_for_episode, behavior_routes_for_episode,
    fixed_skin_catalog_ids, native_mobs_for_episode,
)
from .recipes import ACTIVITY_OPERATIONS, sample_recipe, S01_RELEASE_WEIGHTS


LEGACY_SCENARIO_PLAN_SCHEMA = "miworld-scenario-plan-v1"
SCENARIO_PLAN_SCHEMA = "miworld-scenario-plan-v2"
SAFE_FAMILIES = (
    "dig_line", "place_line", "dig_hole", "dig_trench", "dig_pit",
    "build_wall", "build_column", "build_floor", "build_cuboid",
    "open_doorway", "open_window", "dig_then_fill", "repair_wall", "fill_hole",
)
FREE_EDIT_FAMILIES = (
    "dig_line", "place_line", "dig_hole", "dig_trench", "dig_pit",
    "build_floor", "build_cuboid",
)
MIXED_BUILDER_FAMILIES = (
    "dig_line", "place_line", "dig_hole", "dig_trench",
    "build_floor", "build_cuboid", "dig_then_fill", "repair_wall", "fill_hole",
)


def _task_for_scenario(rng: random.Random, scenario_id: str) -> TaskSpec:
    spec = SCENARIOS[scenario_id]
    if spec.protocol == "combat":
        return make_task("build_cuboid", width=2, height=1, depth=1,
                         material=rng.choice(tuple(MATERIALS)))
    families = (FREE_EDIT_FAMILIES if spec.protocol == "free_edit" else
                MIXED_BUILDER_FAMILIES if scenario_id in {"S03", "S05", "S07", "S10"} else
                SAFE_FAMILIES)
    for _ in range(1000):
        task = sample_task(rng, families)
        actor_count = spec.num_agents if spec.protocol == "free_edit" else max(1, len(spec.builder_slots))
        min_targets = actor_count * 4 if spec.builder_slots else actor_count
        if (min_targets <= task.target_count <= 24
                and not (task.operation in {"place", "mixed"} and task.material == "mcl_core:tree")):
            return task
    raise RuntimeError(f"could not sample a bounded task for {scenario_id}")


def _choose_episode_type(
    scenario_id: str, task: TaskSpec | Mapping, rng: random.Random,
    requested: tuple[str, ...] = (),
) -> str:
    operation = task.operation if isinstance(task, TaskSpec) else str(task.get("operation"))
    pool = requested or compatible_episode_types(scenario_id)
    candidates = tuple(
        value for value in pool
        if value in EPISODE_TYPES
        and EPISODE_TYPES[value].implemented
        and scenario_id in EPISODE_TYPES[value].compatible_scenarios
    )
    if not requested and "place_and_mine" in candidates:
        candidates = (("place_and_mine",) if operation == "mixed"
                      else tuple(value for value in candidates if value != "place_and_mine"))
    if scenario_id == "S09" and set(candidates) == {"pve", "pvp"}:
        return rng.choices(("pve", "pvp"), weights=(.8, .2), k=1)[0]
    return sample_episode_type(scenario_id, rng, candidates=candidates)


def _episode_schedule(
    scenario_id: str, count: int, rng: random.Random, requested: tuple[str, ...] = (),
    *, release_mix: bool = False,
) -> list[str] | None:
    """Create a quota-balanced schedule where activity does not depend on task geometry."""
    candidates = tuple(
        value for value in (requested or compatible_episode_types(scenario_id))
        if value in EPISODE_TYPES and EPISODE_TYPES[value].implemented
        and scenario_id in EPISODE_TYPES[value].compatible_scenarios
    )
    if not candidates:
        raise ValueError(f"no requested episode type is compatible with {scenario_id}")
    # Planned datasets balance every compatible activity. Duration-weighted
    # sampling is useful for one-off interactive runs, but it would hide the
    # rejection rate of long tasks such as houses, bridges, and collection.
    base, remainder = divmod(count, len(candidates))
    counts = [base + (index < remainder) for index in range(len(candidates))]
    if release_mix and scenario_id == "S01":
        total = sum(S01_RELEASE_WEIGHTS[v] for v in candidates)
        numerators = [count * S01_RELEASE_WEIGHTS[v] for v in candidates]
        counts = [n // total for n in numerators]
        order = sorted(range(len(candidates)), key=lambda i: (-(numerators[i] % total), i))
        for i in order[:count - sum(counts)]:
            counts[i] += 1
    result = [value for value, amount in zip(candidates, counts) for _ in range(amount)]
    rng.shuffle(result)
    return result


def _split_rng(seed: int, split: str) -> random.Random:
    """Derive a deterministic, split-isolated RNG so per-split invocations never share seeds."""
    digest = hashlib.blake2b(f"miworld-scenario-plan:{int(seed)}:{split}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def generate_scenario_plan(
    counts: Mapping[str, Mapping[str, int]], seed: int,
    *, scenarios: Iterable[str] | None = None,
    episode_types: Iterable[str] | None = None,
    recipe_families: Mapping[str, Iterable[str]] | None = None,
    fixed_canonical_skins: bool = False,
) -> list[dict]:
    """Build a deterministic, split-disjoint S01--S10 collection plan."""
    selected = tuple(scenarios or SCENARIOS)
    unknown = sorted(set(selected) - set(SCENARIOS))
    if unknown:
        raise ValueError(f"unknown scenarios: {unknown}")
    requested_episode_types = tuple(episode_types or ())
    entries = []
    used_seeds: set[int] = set()
    for split in ("train", "val_id", "test_id", "pilot"):
        rng = _split_rng(seed, split)
        for scenario_id in selected:
            spec = SCENARIOS[scenario_id]
            count = int((counts.get(scenario_id) or {}).get(split, 0))
            if count < 0:
                raise ValueError("scenario counts cannot be negative")
            activity_schedule = _episode_schedule(
                scenario_id, count, rng, requested_episode_types, release_mix=split != "pilot")
            recipe_cursors = defaultdict(int)
            for local_index in range(count):
                task = _task_for_scenario(rng, scenario_id)
                episode_type = (activity_schedule[local_index] if activity_schedule is not None
                                else _choose_episode_type(
                                    scenario_id, task, rng, requested_episode_types))
                if episode_type in ACTIVITY_OPERATIONS:
                    pool = tuple((recipe_families or {}).get(episode_type, ()))
                    family = (pool[recipe_cursors[episode_type] % len(pool)] if pool else None)
                    recipe_cursors[episode_type] += 1
                    task = sample_recipe(rng, episode_type, family,
                                         min_targets=8 if scenario_id != "S01" else 2)
                episode_spec = validate_episode_type(scenario_id, episode_type)
                text_index = rng.randrange(len(task.text))
                episode_seed = rng.randrange(1, 2**31)
                while episode_seed in used_seeds:
                    episode_seed = rng.randrange(1, 2**31)
                used_seeds.add(episode_seed)
                task = make_episode_task(episode_type, episode_seed, task)
                text_index %= len(task.text)
                native_mobs = native_mobs_for_episode(spec, episode_seed, episode_type)
                agent_kinds = agent_kinds_for_episode(spec, episode_seed)
                entry = {
                    "schema_version": SCENARIO_PLAN_SCHEMA,
                    "episode_index": len(entries),
                    "scenario_id": scenario_id,
                    "episode_type": episode_type,
                    "episode_family": episode_spec.family,
                    "recipe_id": task.family,
                    "recipe_policy": "activity_recipe_v1",
                    "split": split,
                    "root_group_id": f"{split}-{scenario_id}-{local_index:06d}",
                    "episode_seed": episode_seed,
                    "text_index": text_index,
                    "max_steps": _episode_max_steps(spec, episode_spec, task),
                    "native_mobs": [dict(value) for value in native_mobs],
                    "agent_kinds": agent_kinds,
                    "behavior_routes": behavior_routes_for_episode(spec, agent_kinds),
                    "task": task.to_dict(text_index),
                }
                if fixed_canonical_skins:
                    entry["skin_catalog_ids"] = fixed_skin_catalog_ids(agent_kinds)
                    entry["appearance_policy"] = "fixed-canonical-v2-four-human-skins"
                entries.append(entry)
    return entries


def generate_appearance_counterfactual_plan(
    trajectory_groups: int, seed: int, *, variants_per_group: int = 4,
    split: str = "pilot",
) -> list[dict]:
    """Build S11 groups whose only planned difference is actor appearance.

    Every group uses one seed, task, world, controller route, and protocol. Four
    distinct skins are cyclically assigned across the four slots, so each slot
    receives every skin exactly once without changing the per-episode skin set.
    """
    if trajectory_groups < 1:
        raise ValueError("trajectory_groups must be positive")
    if variants_per_group != 4:
        raise ValueError("S11 currently requires exactly four variants per group")
    rng = _split_rng(seed, f"appearance:{split}")
    base = generate_scenario_plan(
        {"S11": {split: trajectory_groups}}, rng.randrange(1, 2**31),
        scenarios=("S11",), episode_types=("appearance_turntable",),
    )
    neutral_task = make_task(
        "build_cuboid", width=1, height=1, depth=1,
        material="mcl_core:stonebrick",
    )
    skins_by_identity = defaultdict(list)
    for skin in HUMAN_SKIN_CATALOG:
        skins_by_identity[skin.rsplit("-", 1)[0]].append(skin)
    rows: list[dict] = []
    for group_index, source in enumerate(base):
        identities = rng.sample(sorted(skins_by_identity), 4)
        skins = [rng.choice(skins_by_identity[identity]) for identity in identities]
        group_id = f"{split}-S11-appearance-{group_index:06d}"
        for variant_index in range(variants_per_group):
            row = copy.deepcopy(source)
            row.update({
                "episode_index": len(rows),
                "root_group_id": group_id,
                "appearance_group_id": group_id,
                "appearance_variant_index": variant_index,
                "skin_catalog_ids": {
                    f"agent{slot}": skins[(slot + variant_index) % 4]
                    for slot in range(4)
                },
                "counterfactual_axes": ["skin_catalog_ids"],
                "trajectory_lock": "same_seed_task_actions_cameras_v1",
                "recipe_id": neutral_task.family,
                "task": neutral_task.to_dict(0),
            })
            rows.append(row)
    return rows


def _episode_max_steps(spec, episode_spec, task: TaskSpec) -> int:
    """Keep unrelated dummy task geometry from inflating activity clips."""
    base = max(250, episode_spec.typical_steps + 50)
    if episode_spec.family in {"movement", "combat"} and spec.protocol != "builder_defense":
        return base
    scenario_floor = (850 if spec.protocol == "builder_defense" else 600
                      if spec.protocol in {"builder", "cooperative_builder",
                                           "builder_roamer", "peaceful_npc"}
                      else 250)
    return max(base, scenario_floor, 250 + 50 * task.target_count)


def balanced_counts(count: int, scenarios: Iterable[str], split: str = "pilot") -> dict:
    if count < 1:
        raise ValueError("count must be positive")
    scenario_ids = tuple(scenarios)
    if not scenario_ids:
        raise ValueError("at least one scenario is required")
    result = {scenario_id: {split: count // len(scenario_ids)} for scenario_id in scenario_ids}
    for scenario_id in scenario_ids[:count % len(scenario_ids)]:
        result[scenario_id][split] += 1
    return result


def activity_matrix_counts(
    per_compatible_activity: int, scenarios: Iterable[str], split: str = "pilot",
) -> dict:
    """Allocate the same number of episodes to each valid scenario/activity cell."""
    if per_compatible_activity < 1:
        raise ValueError("per-compatible-activity count must be positive")
    return {
        scenario_id: {
            split: per_compatible_activity * len(compatible_episode_types(scenario_id))
        }
        for scenario_id in scenarios
    }


def generate_activity_refill_plan(
    report: Mapping, seed: int, *, target_per_cell: int = 10,
    episode_index_start: int = 100_000,
) -> list[dict]:
    """Generate only the attempts missing from a scenario/activity acceptance matrix."""
    if target_per_cell < 1:
        raise ValueError("target-per-cell must be positive")
    rng = random.Random(seed)
    entries: list[dict] = []
    cells = report.get("per_compatibility_cell") or {}
    for cell_key in sorted(cells):
        cell = cells[cell_key]
        scenario_id = str(cell["scenario_id"])
        episode_type = str(cell["episode_type"])
        gap = max(0, target_per_cell - int(cell.get("accepted") or 0))
        if not gap:
            continue
        batch = generate_scenario_plan(
            {scenario_id: {"pilot": gap}}, rng.randrange(2**31),
            scenarios=(scenario_id,), episode_types=(episode_type,),
        )
        for entry in batch:
            index = episode_index_start + len(entries)
            entry["episode_index"] = index
            entry["root_group_id"] = (
                f"pilot-refill-{scenario_id}-{episode_type}-{index:06d}"
            )
            entries.append(entry)
    return entries


def counts_from_quota_config(path: Path, tier: str) -> dict:
    tier_key = {
        "v1": "v1",
        "core_30k": "core_30k",
        # Compatibility aliases for plans and commands written before the
        # 60k release target was frozen.
        "core": "core_30k",
        "release": "v1",
        "v1_1": "v1",
    }.get(tier)
    if tier_key is None:
        raise ValueError("tier must be core_30k or v1")
    quotas = (json.loads(path.read_text(encoding="utf-8")).get("main_quotas") or {})
    return {scenario_id: {split: int(count) for split, count in quota[tier_key].items()}
            for scenario_id, quota in quotas.items()}


def write_scenario_plan(path: Path, entries: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_scenario_plan(path: Path) -> list[dict]:
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    from .eval_suites import EVAL_PLAN_SCHEMA
    accepted = {SCENARIO_PLAN_SCHEMA, LEGACY_SCENARIO_PLAN_SCHEMA, EVAL_PLAN_SCHEMA}
    if any(entry.get("schema_version") not in accepted for entry in entries):
        raise ValueError(f"expected one of {sorted(accepted)}")
    return entries


def upgrade_scenario_plan_episode_types(entries: Iterable[dict], seed: int) -> list[dict]:
    """Attach the activity axis to a legacy plan without changing episode identity."""
    rng = random.Random(seed)
    sources = list(entries)
    schedules: dict[tuple[str, str], deque[str]] = {}
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for source in sources:
        grouped[(str(source["scenario_id"]), str(source.get("split") or ""))].append(source)
    for key, values in grouped.items():
        schedule = _episode_schedule(key[0], len(values), rng)
        if schedule is not None:
            schedules[key] = deque(schedule)
    upgraded = []
    for source in sources:
        entry = copy.deepcopy(source)
        scenario_id = str(entry["scenario_id"])
        key = (scenario_id, str(entry.get("split") or ""))
        episode_type = str(entry.get("episode_type") or
                           (schedules[key].popleft() if key in schedules else
                            _choose_episode_type(scenario_id, entry["task"], rng)))
        spec = validate_episode_type(scenario_id, episode_type)
        entry.update({
            "schema_version": SCENARIO_PLAN_SCHEMA,
            "episode_type": episode_type,
            "episode_family": spec.family,
            "max_steps": max(int(entry.get("max_steps", 0)), spec.typical_steps + 50),
        })
        upgraded.append(entry)
    return upgraded
