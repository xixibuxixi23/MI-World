from __future__ import annotations

import random

from ..tasks import ComponentSpec, MATERIALS, TaskSpec
from .recipes import validate_recipe


TASK_DRIVEN_EPISODES = frozenset({
    "build_tower", "mine_together", "tower_bridge", "build_house", "collector",
})


def _text(en: str, zh: str) -> tuple[str, ...]:
    return (en, en, en, zh, zh, zh)


def _component(
    component_id: str, en: str, zh: str,
    offsets: tuple[tuple[int, int, int], ...], *,
    material: str | None = None, operation: str,
    slots: tuple[int, ...] = (),
) -> ComponentSpec:
    return ComponentSpec(component_id, _text(en, zh), offsets, material, operation, slots)


def _build_tower(rng: random.Random) -> TaskSpec:
    material = rng.choice(("mcl_core:wood", "mcl_core:cobble", "mcl_core:brick_block"))
    height = rng.choice((4, 5))
    components = []
    for level in range(1, height + 1):
        components.append(_component(
            f"twin_towers_level_{level}",
            f"Raise both towers to level {level}.", f"把两座塔搭到第{level}层。",
            ((-2, level, 0), (2, level, 0)), material=material,
            operation="place", slots=(0, 1),
        ))
    return TaskSpec(
        f"episode_build_tower_h{height}_{material.split(':')[-1]}", "build_tower",
        _text("Build two separate towers upward together.", "两人各自向上搭建一座高塔。"),
        "place", (5, height, 1), "structure", material, components=tuple(components),
        category="construction", requirements=("two_builders",), spawn_distance=4,
    )


def _mine_together(rng: random.Random) -> TaskSpec:
    length = 4
    x0 = -(length // 2)
    offsets = tuple((x0 + x, 0, 0) for x in range(length))
    split = length // 2
    components = (_component(
        "mine_from_both_ends", "Mine from both ends toward the center.",
        "从两端同时向中间挖掘。", offsets, operation="dig",
        slots=tuple(0 if index < split else 1 for index in range(length))),)
    return TaskSpec(
        f"episode_mine_together_{length}", "mine_together",
        _text("Mine a shared trench from opposite ends and meet in the middle.",
              "两人从沟槽两端同时向中间挖掘并会合。"),
        "dig", (length, 1, 1), "trench", None, components=components,
        context_nodes=tuple((offset, "mcl_core:dirt_with_grass") for offset in offsets),
        category="excavation", requirements=("two_builders",), spawn_distance=4,
    )


def _tower_bridge(rng: random.Random) -> TaskSpec:
    material = rng.choice(("mcl_core:wood", "mcl_core:cobble"))
    height = 3
    components = []
    for level in range(1, height + 1):
        components.append(_component(
            f"bridge_towers_level_{level}", f"Build level {level} of the two supports.",
            f"搭建两侧支柱的第{level}层。", ((-3, level, 0), (3, level, 0)),
            material=material, operation="place", slots=(0, 1),
        ))
    components.extend((
        _component("bridge_west_half", "Extend the bridge from the west tower.",
                   "从西侧塔顶向中间搭桥。", ((-2, height, 0), (-1, height, 0), (0, height, 0)),
                   material=material, operation="place", slots=(0,)),
        _component("bridge_east_half", "Connect the east tower to the bridge.",
                   "从东侧塔顶连接桥面。", ((2, height, 0), (1, height, 0)),
                   material=material, operation="place", slots=(1,)),
    ))
    return TaskSpec(
        f"episode_tower_bridge_{material.split(':')[-1]}", "tower_bridge",
        _text("Build two towers and connect their tops with a bridge.",
              "搭建两座塔，并在顶部用桥连接。"),
        "place", (7, height, 1), "structure", material, components=tuple(components),
        category="construction", requirements=("two_builders",), spawn_distance=5,
    )


def _build_house(rng: random.Random) -> TaskSpec:
    material = rng.choice(("mcl_core:wood", "mcl_core:brick_block", "mcl_core:stonebrick"))
    components = []
    # A compact 3x3 shell with a two-node doorway at the front (z=-1).
    for level in (1, 2):
        ring = tuple(
            (x, level, z) for z in (-1, 0, 1) for x in (-1, 0, 1)
            if (abs(x) == 1 or abs(z) == 1) and not (z == -1 and x == 0)
        )
        west = tuple(offset for offset in ring if offset[0] <= 0)
        east = tuple(offset for offset in ring if offset[0] > 0)
        components.append(_component(
            f"house_walls_west_level_{level}", f"Build the west walls at level {level}.",
            f"搭建房屋第{level}层的西侧墙体。", west, material=material,
            operation="place", slots=(0,),
        ))
        components.append(_component(
            f"house_walls_east_level_{level}", f"Build the east walls at level {level}.",
            f"搭建房屋第{level}层的东侧墙体。", east, material=material,
            operation="place", slots=(1,),
        ))
    for z in (-1, 1):
        # Leave a one-block-wide skylight strip. Every roof cell then has wall
        # support directly below; arbitrary natural spawn rotations no longer
        # require a player to walk underneath an overhang to reach the middle.
        row = tuple((x, 3, z) for x in (-1, 0, 1))
        components.append(_component(
            f"house_roof_row_{z + 2}", "Add the next row of the roof.", "铺设下一排屋顶。",
            row, material=material, operation="place",
            slots=(0,) if z < 0 else (1,),
        ))
    return TaskSpec(
        f"episode_build_house_{material.split(':')[-1]}", "build_house",
        _text("Build a compact house with walls, a doorway, and a roof.",
              "建造一座带墙体、门洞和屋顶的小房屋。"),
        "place", (3, 3, 3), "structure", material, components=tuple(components),
        category="construction", requirements=("two_builders",), spawn_distance=4,
    )


def _collector(rng: random.Random) -> TaskSpec:
    resources = (
        ("cobblestone", "mcl_core:cobble", ((-4, 1, -2), (-3, 1, 2), (-2, 1, 0))),
        ("stone bricks", "mcl_core:stonebrick", ((-1, 1, -2), (0, 1, 2), (1, 1, 0))),
        ("bricks", "mcl_core:brick_block", ((2, 1, -2), (3, 1, 2), (4, 1, 0))),
    )
    # Rotate resource-to-side ownership without changing the physical recipe.
    swap = rng.randrange(2)
    components = []
    context = []
    for index, (name, node, offsets) in enumerate(resources):
        slot = (index + swap) % 2
        components.append(_component(
            f"collect_{name}", f"Harvest the marked {name} resources.",
            f"收集标记的{name}资源。", offsets, operation="dig", slots=(slot,),
        ))
        context.extend((offset, node) for offset in offsets)
    return TaskSpec(
        "episode_collector_three_resources", "collector",
        _text("Collect the three marked resource types from the shared area.",
              "从共享区域收集三种标记资源。"),
        "dig", (9, 1, 5), "resource_field", None, components=tuple(components),
        context_nodes=tuple(context), category="collection",
        requirements=("two_builders", "multi_material"), spawn_distance=5,
    )


def make_episode_task(episode_type: str | None, seed: int, fallback: TaskSpec) -> TaskSpec:
    if episode_type not in TASK_DRIVEN_EPISODES:
        validate_recipe(episode_type, fallback)
        return fallback
    if fallback.task_id.startswith(f"episode_{episode_type}"):
        return fallback
    rng = random.Random(seed ^ 0x5EED_EF15)
    return {
        "build_tower": _build_tower,
        "mine_together": _mine_together,
        "tower_bridge": _tower_bridge,
        "build_house": _build_house,
        "collector": _collector,
    }[episode_type](rng)
