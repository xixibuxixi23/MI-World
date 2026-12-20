from __future__ import annotations

import json
from pathlib import Path

from .cooperation import COOPERATION_MODES, cooperative_task
from .tasks import ANNOTATION_SCHEMA_VERSION, FAMILY_DEFAULTS, MATERIALS, make_task


def _annotation_record(task, text_index: int = 0) -> dict:
    value = task.to_dict(text_index)
    return {
        "annotation_schema_version": value["annotation_schema_version"],
        "task_id": value["task_id"],
        "family": value["family"],
        "shape": value["shape"],
        "material": value["material"],
        "task_text": value["task_text"],
        "text_variants": value["text_variants"],
        "components": [{
            key: component[key]
            for key in (
                "component_id", "component_text", "text_variants", "operation",
                "material", "target_count",
            )
        } for component in value["components"]],
    }


def build_annotation_catalog() -> dict:
    base = [
        _annotation_record(make_task(family, material=material))
        for family in FAMILY_DEFAULTS
        for material in MATERIALS
    ]
    special_tasks = (
        make_task("build_step_pyramid", width=5, height=3, depth=5, variant="solid",
                  layer_materials=("mcl_core:stonebrick", "mcl_core:wood", "mcl_core:glass")),
        make_task("build_step_pyramid", width=7, height=3, depth=7, variant="truncated"),
        make_task("build_step_pyramid", width=5, height=3, depth=5, variant="hollow"),
        make_task("build_gable_roof", width=5, height=3, depth=3,
                  layer_materials=("mcl_core:cobble", "mcl_core:wood", "mcl_core:glass")),
        make_task("build_arch", width=5, height=3, depth=2, material="mcl_core:stonebrick",
                  border_material="mcl_core:brick_block"),
        make_task("build_pedestal", width=5, height=3, depth=3,
                  base_material="mcl_core:stonebrick", pillar_material="mcl_core:wood",
                  cap_material="mcl_core:cobble"),
        make_task("dig_then_fill_inverted_pyramid", width=5, height=3, depth=5,
                  layer_materials=("mcl_core:dirt", "mcl_core:wood", "mcl_core:glass")),
    )
    base.extend(_annotation_record(task) for task in special_tasks)

    build = make_task(
        "build_cuboid", width=3, height=2, depth=3,
        layer_materials=("mcl_core:stonebrick", "mcl_core:wood"),
    )
    dig_fill = make_task(
        "dig_then_fill_u", width=5, height=1, depth=5,
        material="mcl_core:dirt", layer_materials=("mcl_core:dirt",),
    )
    cooperative = []
    for mode in COOPERATION_MODES:
        task = dig_fill if mode == "coupled_dig_fill" else build
        for text_index, language in ((0, "en"), (3, "zh")):
            value = cooperative_task(task.to_dict(text_index), mode, seed=17)
            cooperative.append({
                "annotation_schema_version": value["annotation_schema_version"],
                "mode": mode,
                "language": language,
                "task_id": value["task_id"],
                "task_text": value["task_text"],
                "shared_task": value["shared_task"],
                "shared_task_variants": value["shared_task_variants"],
                "agent_roles": value["agent_roles"],
                "agent_role_variants": value["agent_role_variants"],
                "components": [{
                    "component_id": component["component_id"],
                    "component_text": component["component_text"],
                    "text_variants": component["text_variants"],
                    "operation": component["operation"],
                    "material": component["material"],
                    "target_count": component["target_count"],
                } for component in value["components"]],
            })
    return {
        "annotation_schema_version": ANNOTATION_SCHEMA_VERSION,
        "base_annotation_count": len(base),
        "cooperative_annotation_count": len(cooperative),
        "base_annotations": base,
        "cooperative_annotations": cooperative,
    }


def write_annotation_catalog(path: Path) -> dict:
    catalog = build_annotation_catalog()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "output": str(path),
        "annotation_schema_version": catalog["annotation_schema_version"],
        "base_annotation_count": catalog["base_annotation_count"],
        "cooperative_annotation_count": catalog["cooperative_annotation_count"],
    }
