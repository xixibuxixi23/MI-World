from __future__ import annotations

import json
import random
from collections import Counter, deque
from itertools import product
from pathlib import Path

from .cooperation import COOPERATION_MODES
from .event_catalog import CATALOG
from .tasks import FAMILY_DEFAULTS, MATERIALS, make_task, sample_task


PLAN_SCHEMA = "miworld-collection-plan-v1"
SAFE_PLACEMENT_MATERIALS = tuple(value for value in MATERIALS if value != "mcl_core:tree")


COOPERATION_PILOT_WEIGHTS = {
    "fixed_front_back": 210,
    "fixed_left_right": 210,
    "fixed_layers": 170,
    "coupled_dig_fill": 100,
    "dynamic_delayed_start": 210,
}


def _weighted_counts(count: int, weights: dict[str, int]) -> dict[str, int]:
    total = sum(weights.values())
    raw = {key: count * value / total for key, value in weights.items()}
    result = {key: int(value) for key, value in raw.items()}
    remaining = count - sum(result.values())
    order = sorted(weights, key=lambda key: (raw[key] - result[key], weights[key]), reverse=True)
    for key in order[:remaining]:
        result[key] += 1
    return result


def _sample_cooperative_task(rng: random.Random, mode: str, profile: str):
    materials = tuple(MATERIALS)
    if mode == "coupled_dig_fill":
        # Tree trunks have orientation-sensitive placement semantics and are
        # not a reliable fill material for exact ground-cell verification.
        fill_materials = tuple(value for value in materials if value != "mcl_core:tree")
        family = rng.choice((
            "dig_then_fill", "dig_then_fill_t", "dig_then_fill_l", "dig_then_fill_u",
            "dig_then_fill_cross", "dig_then_fill_ring",
        ))
        material = rng.choice(fill_materials)
        if family == "dig_then_fill":
            return make_task(family, width=rng.randint(2, 4), height=1,
                             depth=rng.randint(2, 3), material=material,
                             layer_materials=(material,))
        side = rng.choice((3, 5))
        return make_task(family, width=side, height=1, depth=side, material=material,
                         layer_materials=(material,))

    needs_stages = mode == "fixed_layers"
    if profile == "core":
        safe_layer_materials = tuple(value for value in materials if value != "mcl_core:tree")
        height = 2 if needs_stages else rng.randint(1, 2)
        layers = tuple(rng.choice(safe_layer_materials) for _ in range(height))
        return make_task("build_cuboid", width=rng.randint(2, 3), height=height,
                         depth=rng.randint(2, 3), material=rng.choice(materials),
                         layer_materials=layers)
    families = (
        "build_cuboid", "build_cuboid", "build_cuboid", "build_cuboid", "build_cuboid",
        "build_step_pyramid", "build_gable_roof", "build_arch", "build_pedestal",
        "build_hollow_box", "build_rectangular_frame", "build_t_mound", "build_l_mound",
        "build_u_mound", "build_cross_mound", "build_staircase",
    )
    family = rng.choice(families)
    material = rng.choice(materials)
    if family == "build_cuboid":
        height = rng.randint(2 if needs_stages else 1, 3)
        layers = tuple(rng.choice(materials) for _ in range(height))
        return make_task(family, width=rng.randint(2, 4), height=height,
                         depth=rng.randint(2, 3), material=material, layer_materials=layers)
    if family == "build_step_pyramid":
        variant = rng.choice(("solid", "truncated", "hollow"))
        height = rng.randint(2, 3)
        side = 2 * height + (1 if variant == "truncated" else -1)
        layers = tuple(rng.choice(materials) for _ in range(height))
        return make_task(family, width=side, height=height, depth=side, material=material,
                         variant=variant, layer_materials=layers)
    if family == "build_gable_roof":
        height = rng.randint(2, 3)
        layers = tuple(rng.choice(materials) for _ in range(height))
        return make_task(family, width=2 * height - 1, height=height,
                         depth=rng.randint(2, 3), material=material, layer_materials=layers)
    if family == "build_arch":
        return make_task(family, width=rng.choice((3, 5)), height=rng.randint(2, 3),
                         depth=rng.randint(1, 2), material=material,
                         border_material=rng.choice(materials))
    if family == "build_pedestal":
        return make_task(family, width=rng.choice((3, 5)), height=3,
                         depth=rng.choice((1, 3)), material=material,
                         base_material=rng.choice(materials),
                         pillar_material=rng.choice(materials), cap_material=rng.choice(materials))
    if family == "build_hollow_box":
        return make_task(family, width=rng.randint(3, 4), height=2,
                         depth=rng.randint(3, 4), material=material)
    if family == "build_rectangular_frame":
        shapes = tuple(
            (width, height, depth)
            for width in range(3, 6)
            for height in range(2 if needs_stages else 1, 4)
            for depth in range(3, 6)
            if (2 * width + 2 * depth - 4) * height <= 32
        )
        return make_task(family, width=(shape := rng.choice(shapes))[0], height=shape[1],
                         depth=shape[2], material=material)
    if family.endswith("_mound"):
        side = rng.choice((3, 5))
        return make_task(family, width=side, height=rng.randint(2 if needs_stages else 1, 3),
                         depth=side, material="mcl_core:dirt")
    if family == "build_staircase":
        return make_task(family, width=rng.randint(2, 3), height=2,
                         depth=rng.randint(2, 3), material=material)
    raise AssertionError(f"Unhandled cooperative family {family}")


def generate_cooperation_plan(count: int, seed: int, profile: str = "core") -> list[dict]:
    if count < 1:
        raise ValueError("count must be positive")
    if profile not in {"core", "broad"}:
        raise ValueError("profile must be 'core' or 'broad'")
    if set(COOPERATION_PILOT_WEIGHTS) != set(COOPERATION_MODES):
        raise AssertionError("Pilot weights must cover every cooperation mode")
    rng = random.Random(seed)
    requested = _weighted_counts(count, COOPERATION_PILOT_WEIGHTS)
    modes = [mode for mode, mode_count in requested.items() for _ in range(mode_count)]
    rng.shuffle(modes)
    seen: set[tuple[str, str]] = set()
    entries = []
    for index, mode in enumerate(modes):
        for _ in range(10_000):
            task = _sample_cooperative_task(rng, mode, profile)
            key = (mode, task.task_id)
            if key not in seen:
                seen.add(key)
                break
        else:
            raise ValueError(f"Could not find enough unique configurations for {mode}")
        text_index = rng.randrange(len(task.text))
        entries.append({
            "schema_version": PLAN_SCHEMA,
            "episode_index": index,
            "episode_seed": rng.randrange(1, 2**31),
            "text_index": text_index,
            "cooperation_mode": mode,
            "cooperation_profile": profile,
            "task": task.to_dict(text_index),
        })
    return entries


def _diverse_build_tasks(max_targets: int = 40):
    """Enumerate visibly distinct, bounded cooperative construction tasks."""
    materials = SAFE_PLACEMENT_MATERIALS
    tasks = []

    for width, height, depth in product(range(2, 5), range(1, 4), range(2, 4)):
        for layers in product(materials, repeat=height):
            tasks.append(make_task(
                "build_cuboid", width=width, height=height, depth=depth,
                material=layers[0], layer_materials=layers,
            ))

    for variant, height in product(("solid", "truncated", "hollow"), (2, 3)):
        side = 2 * height + (1 if variant == "truncated" else -1)
        for layers in product(materials, repeat=height):
            tasks.append(make_task(
                "build_step_pyramid", width=side, height=height, depth=side,
                material=layers[0], variant=variant, layer_materials=layers,
            ))

    for height, depth in product((2, 3), (2, 3)):
        for layers in product(materials, repeat=height):
            tasks.append(make_task(
                "build_gable_roof", width=2 * height - 1, height=height, depth=depth,
                material=layers[0], layer_materials=layers,
            ))

    for width, height, depth, material, border in product(
        (3, 5), (2, 3), (1, 2), materials, materials,
    ):
        tasks.append(make_task(
            "build_arch", width=width, height=height, depth=depth,
            material=material, border_material=border,
        ))

    for width, depth, base, pillar, cap in product(
        (3, 5), (1, 3), materials, materials, materials,
    ):
        tasks.append(make_task(
            "build_pedestal", width=width, height=3, depth=depth,
            material=base, base_material=base, pillar_material=pillar, cap_material=cap,
        ))

    for width, depth, material in product((3, 4), (3, 4), materials):
        tasks.append(make_task(
            "build_hollow_box", width=width, height=2, depth=depth, material=material,
        ))

    for width, height, depth, material in product(range(3, 6), range(1, 4), range(3, 6), materials):
        if (2 * width + 2 * depth - 4) * height <= 32:
            tasks.append(make_task(
                "build_rectangular_frame", width=width, height=height,
                depth=depth, material=material,
            ))

    for family, side, height in product(
        ("build_t_mound", "build_l_mound", "build_u_mound", "build_cross_mound"),
        (3, 5), range(1, 4),
    ):
        tasks.append(make_task(
            family, width=side, height=height, depth=side, material="mcl_core:dirt",
        ))

    for width, depth, material in product((2, 3), (2, 3), materials):
        tasks.append(make_task(
            "build_staircase", width=width, height=2, depth=depth, material=material,
        ))

    unique = {task.task_id: task for task in tasks if task.target_count <= max_targets}
    return tuple(unique.values())


def _diverse_dig_fill_tasks(max_targets: int = 40):
    """Enumerate the one-layer pipeline tasks that are currently production-safe."""
    tasks = []
    for width, depth, material in product(range(2, 5), range(2, 4), SAFE_PLACEMENT_MATERIALS):
        tasks.append(make_task(
            "dig_then_fill", width=width, height=1, depth=depth,
            material=material, layer_materials=(material,),
        ))
    for family, side, material in product(
        ("dig_then_fill_t", "dig_then_fill_l", "dig_then_fill_u",
         "dig_then_fill_cross", "dig_then_fill_ring"),
        (3, 5), SAFE_PLACEMENT_MATERIALS,
    ):
        tasks.append(make_task(
            family, width=side, height=1, depth=side,
            material=material, layer_materials=(material,),
        ))
    unique = {task.task_id: task for task in tasks if task.target_count <= max_targets}
    return tuple(unique.values())


def _interleave_by_family(tasks, rng: random.Random):
    buckets: dict[str, list] = {}
    for task in tasks:
        buckets.setdefault(task.family, []).append(task)
    for values in buckets.values():
        rng.shuffle(values)
    family_order = list(buckets)
    rng.shuffle(family_order)
    queues = {family: deque(buckets[family]) for family in family_order}
    ordered = []
    while queues:
        for family in tuple(family_order):
            queue = queues.get(family)
            if queue:
                ordered.append(queue.popleft())
            if queue is not None and not queue:
                del queues[family]
        family_order = [family for family in family_order if family in queues]
    return ordered


def _verified_cooperation_pair(mode: str, task) -> bool:
    """Conservative mode/family matrix backed by the core run and structure canary."""
    shape = task.shape
    if task.family == "build_cuboid":
        return shape[0] <= 3 and shape[1] <= 2 and shape[2] <= 3
    verified_specials = {
        "fixed_layers": {("build_gable_roof", (3, 2, 2))},
        "dynamic_delayed_start": {("build_pedestal", (3, 3, 1))},
    }
    return (task.family, shape) in verified_specials.get(mode, set())


def diverse_cooperation_inventory(
    seed: int,
    max_targets: int = 40,
    scope: str = "verified",
) -> dict[str, list]:
    """Return supported (cooperation mode, visual task configuration) pairs."""
    if scope not in {"verified", "candidate"}:
        raise ValueError("scope must be 'verified' or 'candidate'")
    build_tasks = _diverse_build_tasks(max_targets)
    staged_modes = {"fixed_layers"}
    inventory = {}
    for mode_index, mode in enumerate(COOPERATION_MODES):
        rng = random.Random(seed ^ ((mode_index + 1) * 0x9E3779B1))
        if mode == "coupled_dig_fill":
            candidates = _diverse_dig_fill_tasks(max_targets)
        elif mode in staged_modes:
            candidates = tuple(
                task for task in build_tasks
                if max(offset[1] for offset in task.target_offsets) >= 2
            )
        else:
            candidates = build_tasks
        if scope == "verified" and mode != "coupled_dig_fill":
            candidates = tuple(task for task in candidates if _verified_cooperation_pair(mode, task))
        inventory[mode] = _interleave_by_family(candidates, rng)
    return inventory


def generate_diverse_cooperation_plan(
    seed: int,
    limit: int | None = None,
    max_targets: int = 40,
    scope: str = "verified",
) -> list[dict]:
    """Generate an exhaustive diversity-first plan without seed-only duplicates."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if max_targets < 1:
        raise ValueError("max_targets must be positive")
    rng = random.Random(seed)
    inventory = diverse_cooperation_inventory(seed, max_targets, scope)
    queues = {mode: deque(tasks) for mode, tasks in inventory.items() if tasks}
    mode_order = list(COOPERATION_MODES)
    rng.shuffle(mode_order)
    selected = []
    while queues and (limit is None or len(selected) < limit):
        for mode in tuple(mode_order):
            queue = queues.get(mode)
            if not queue:
                continue
            selected.append((mode, queue.popleft()))
            if not queue:
                del queues[mode]
            if limit is not None and len(selected) >= limit:
                break
        mode_order = [mode for mode in mode_order if mode in queues]

    entries = []
    for index, (mode, task) in enumerate(selected):
        # Annotation language/wording is balanced, but is not counted as visual diversity.
        text_index = index % len(task.text)
        episode_seed = rng.randrange(1, 2**31)
        entries.append({
            "schema_version": PLAN_SCHEMA,
            "episode_index": index,
            "episode_seed": episode_seed,
            "text_index": text_index,
            "cooperation_mode": mode,
            "cooperation_profile": f"diversity_{scope}",
            "diversity_key": f"{mode}:{task.task_id}",
            "task": task.to_dict(text_index),
        })
    return entries


def cooperation_plan_stats(entries: list[dict]) -> dict:
    return {
        "count": len(entries),
        "modes": dict(sorted(Counter(entry["cooperation_mode"] for entry in entries).items())),
        "families": dict(sorted(Counter(entry["task"]["family"] for entry in entries).items())),
        "unique_diversity_keys": len({
            entry.get("diversity_key") or f'{entry["cooperation_mode"]}:{entry["task"]["task_id"]}'
            for entry in entries
        }),
    }


def generate_plan(
    count: int,
    seed: int,
    families: tuple[str, ...] | None = None,
) -> list[dict]:
    if count < 1:
        raise ValueError("count must be positive")
    selected = families or tuple(CATALOG)
    unknown = sorted(set(selected) - set(FAMILY_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown task families: {unknown}")
    rng = random.Random(seed)
    entries = []
    family_cycle: list[str] = []
    language_cycle: list[int] = []
    for index in range(count):
        if not family_cycle:
            family_cycle = list(selected)
            rng.shuffle(family_cycle)
        family = family_cycle.pop()
        task = sample_task(rng, (family,))
        if not language_cycle:
            language_cycle = [0, 1]
            rng.shuffle(language_cycle)
        language_group = language_cycle.pop()
        group_size = len(task.text) // 2
        text_index = rng.randrange(group_size) + language_group * group_size
        entries.append({
            "schema_version": PLAN_SCHEMA,
            "episode_index": index,
            "episode_seed": rng.randrange(1, 2**31),
            "text_index": text_index,
            "task": task.to_dict(text_index),
        })
    return entries


def write_plan(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_plan(path: Path) -> list[dict]:
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(entry.get("schema_version") != PLAN_SCHEMA for entry in entries):
        raise ValueError(f"Unsupported plan schema in {path}")
    return entries
