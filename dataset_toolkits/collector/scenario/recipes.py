"""Shared activity/task compatibility for plans and live collection.

Catalog membership is implementation evidence, never a live QA certificate.
"""
from ..tasks import FAMILY_DEFAULTS, sample_task
import copy
import random

ACTIVITY_OPERATIONS = {"build_structure": "place", "place_and_mine": "mixed"}
DEFAULT_FAMILIES = {
    "build_structure": ("place_line", "build_wall", "build_floor",
                        "build_cuboid", "repair_wall", "fill_hole"),
    "place_and_mine": ("dig_then_fill", "build_then_open_doorway"),
}


def catalog_families(activity):
    operation = ACTIVITY_OPERATIONS[activity]
    return tuple(name for name, spec in FAMILY_DEFAULTS.items() if spec[0] == operation)


def validate_recipe(activity, task):
    expected = ACTIVITY_OPERATIONS.get(activity)
    if expected and task.operation != expected:
        raise ValueError(f"{activity} requires {expected}, got {task.family}/{task.operation}")


def sample_recipe(rng, activity, family=None, *, min_targets=2):
    families = (family,) if family else DEFAULT_FAMILIES[activity]
    if min_targets >= 8 and not family:
        families = tuple(f for f in families if f not in {"place_line", "repair_wall"})
    if any(name not in catalog_families(activity) for name in families):
        raise ValueError(f"incompatible recipe family for {activity}: {families}")
    # Select family first: rejection of larger shapes must not silently remove
    # a difficult family from the intended coverage.
    selected = rng.choice(families)
    for _ in range(1000):
        task = sample_task(rng, (selected,))
        if min_targets <= task.target_count <= 64 and task.material != "mcl_core:tree":
            validate_recipe(activity, task)
            return task
    raise ValueError(f"no bounded recipe generated for {activity}/{selected}")

# Candidate release mix; actual collection still requires per-recipe live QA.
S01_RELEASE_WEIGHTS = {
    "build_structure": 8000, "place_and_mine": 4000,
    "build_tower": 1500, "tower_bridge": 1500, "build_house": 3000,
    "mine_together": 1500, "collector": 1500,
}


def repeat_pilot_recipes(entries, repeats, seed):
    """Hold each recipe fixed while varying runtime seeds for robustness QA.

    Pilot only: these siblings are not an independent train/test split.
    Geometry, materials and language stay fixed; seeds drive world placement
    and actor behaviour through the existing runtime.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rng = random.Random(seed)
    used_seeds = set()
    rows = []
    for recipe_index, entry in enumerate(entries):
        if entry.get("split") != "pilot":
            raise ValueError("recipe repetition is only supported for pilot QA")
        for repeat_index in range(repeats):
            row = copy.deepcopy(entry)
            episode_seed = rng.randrange(1, 2**31)
            while episode_seed in used_seeds:
                episode_seed = rng.randrange(1, 2**31)
            used_seeds.add(episode_seed)
            row.update(
                episode_index=len(rows), episode_seed=episode_seed,
                root_group_id=f"pilot-recipe-{recipe_index:06d}-repeat-{repeat_index:03d}",
                recipe_group_id=f"pilot-recipe-{recipe_index:06d}",
                repeat_index=repeat_index, qa_status="candidate_unverified",
                production_eligible=False,
            )
            rows.append(row)
    return rows
