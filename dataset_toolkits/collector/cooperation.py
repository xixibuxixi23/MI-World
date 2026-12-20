from __future__ import annotations

import random

from .tasks import MATERIALS


COOPERATION_MODES = (
    "fixed_front_back",
    "fixed_left_right",
    "fixed_layers",
    "coupled_dig_fill",
    "dynamic_delayed_start",
)
DEFAULT_COOPERATION_MODE = "fixed_front_back"


_MODE_SPECS = {
    "fixed_front_back": (
        "fixed",
        "从目标前侧施工，负责近侧区域和分配给你的中线目标。",
        "从目标后侧施工，负责远侧区域和分配给你的中线目标。",
    ),
    "fixed_left_right": (
        "fixed",
        "负责目标左半区域；中线目标按阶段轮换。",
        "负责目标右半区域；中线目标按阶段轮换。",
    ),
    "fixed_layers": (
        "fixed",
        "负责第1、3等奇数施工层，等待队友完成偶数层。",
        "负责第2、4等偶数施工层，等待队友完成奇数层。",
    ),
    "coupled_dig_fill": (
        "coupled",
        "沿施工方向连续挖掘，并始终为队友保留两个目标的安全间隔。",
        "跟随挖掘者，将已经挖开且留出安全间隔的目标立即回填。",
    ),
    "dynamic_delayed_start": (
        "dynamic",
        "按前侧分区立即开工；队友会延迟加入。",
        "延迟一段时间后从后侧加入，并完成远侧剩余目标。",
    ),
}


_MODE_ROLES_EN = {
    "fixed_front_back": (
        "Build from the front and complete the near section plus assigned center targets.",
        "Build from the rear and complete the far section plus assigned center targets.",
    ),
    "fixed_left_right": (
        "Complete the left half; shared center targets alternate between stages.",
        "Complete the right half; shared center targets alternate between stages.",
    ),
    "fixed_layers": (
        "Complete odd-numbered construction layers and wait during even-numbered layers.",
        "Complete even-numbered construction layers and wait during odd-numbered layers.",
    ),
    "coupled_dig_fill": (
        "Excavate continuously while maintaining a two-target lead over the filler.",
        "Follow the excavator and immediately refill every target released by the safety gap.",
    ),
    "dynamic_delayed_start": (
        "Start immediately from the front and complete the assigned near section.",
        "Join after the delay from the rear and complete the assigned far section.",
    ),
}


_OBJECT_NAMES = {
    "dig_line": ("ground line", "地面直线"),
    "place_line": ("block line", "方块直线"),
    "dig_hole": ("ground hole", "地面坑"),
    "dig_trench": ("straight trench", "直沟"),
    "dig_pit": ("rectangular pit", "长方形坑"),
    "dig_wide_trench": ("wide trench", "宽沟"),
    "dig_cross_trench": ("cross-shaped trench", "十字形沟"),
    "dig_t_trench": ("T-shaped pit", "T形坑"),
    "dig_l_trench": ("L-shaped pit", "L形坑"),
    "dig_u_trench": ("U-shaped pit", "U形坑"),
    "dig_ring_trench": ("rectangular ring pit", "矩形环形坑"),
    "dig_inverted_pyramid": ("inverted pyramid pit", "倒金字塔坑"),
    "build_wall": ("wall", "墙体"),
    "build_column": ("column", "立柱"),
    "build_floor": ("floor", "地板"),
    "build_cuboid": ("solid cuboid", "实心长方体"),
    "build_hollow_box": ("open-top hollow box", "开口空心盒"),
    "build_rectangular_frame": ("hollow rectangular frame", "空心矩形方框"),
    "build_t_mound": ("T-shaped dirt mound", "T形土堆"),
    "build_l_mound": ("L-shaped dirt mound", "L形土堆"),
    "build_u_mound": ("U-shaped dirt mound", "U形土堆"),
    "build_cross_mound": ("cross-shaped dirt mound", "十字形土堆"),
    "build_step_pyramid": ("step pyramid", "阶梯金字塔"),
    "build_gable_roof": ("gable roof", "人字形屋顶"),
    "build_arch": ("arch", "拱门"),
    "build_pedestal": ("base-column-cap structure", "底座立柱顶盖组合"),
    "open_doorway": ("doorway opening", "门洞"),
    "open_window": ("window opening", "窗洞"),
    "dig_then_fill": ("rectangular excavation area", "长方形挖填区域"),
    "dig_then_fill_t": ("T-shaped excavation area", "T形挖填区域"),
    "dig_then_fill_l": ("L-shaped excavation area", "L形挖填区域"),
    "dig_then_fill_u": ("U-shaped excavation area", "U形挖填区域"),
    "dig_then_fill_cross": ("cross-shaped excavation area", "十字形挖填区域"),
    "dig_then_fill_ring": ("rectangular ring excavation area", "矩形环形挖填区域"),
    "dig_then_fill_inverted_pyramid": ("inverted pyramid excavation", "倒金字塔挖填区域"),
    "build_then_open_doorway": ("wall and center doorway", "墙体及中央门洞"),
    "repair_wall": ("wall repair", "墙体修补区域"),
    "fill_hole": ("filled ground patch", "地面填坑区域"),
    "build_staircase": ("staircase", "楼梯"),
}


def _selected_text_index(task: dict) -> int:
    variants = list(task.get("text_variants") or ())
    try:
        return variants.index(task.get("task_text"))
    except ValueError:
        return 0


def _material_names(material: str | None) -> tuple[str, str]:
    names = MATERIALS.get(material or "mcl_core:stonebrick", MATERIALS["mcl_core:stonebrick"])
    return str(names["en"]), str(names["zh"])


def _stage_texts(task: dict, operation: str, material: str | None, count: int) -> tuple[str, ...]:
    object_en, object_zh = _OBJECT_NAMES.get(
        str(task.get("family") or ""), ("task structure", "任务结构"))
    material_en, material_zh = _material_names(material)
    if operation == "dig":
        return (
            f"Excavate the {count} assigned blocks in the {object_en}.",
            f"Remove {count} target blocks from the {object_en}.",
            f"Complete the assigned {count}-block excavation section of the {object_en}.",
            f"挖掉{object_zh}中分配的{count}个目标方块。",
            f"从{object_zh}移除{count}个指定方块。",
            f"完成{object_zh}中共{count}格的分配挖掘区域。",
        )
    if str(task.get("family") or "").startswith("dig_then_fill"):
        return (
            f"Refill the {count} assigned cells in the {object_en} with {material_en}.",
            f"Restore {count} excavated targets in the {object_en} using {material_en}.",
            f"Fill the assigned {count}-cell section of the {object_en} with {material_en}.",
            f"用{material_zh}回填{object_zh}中分配的{count}个目标位置。",
            f"用{material_zh}恢复{object_zh}中已挖开的{count}格。",
            f"在{object_zh}中分配的{count}个位置填入{material_zh}。",
        )
    return (
        f"Place {count} blocks using {material_en} in the {object_en}.",
        f"Complete the assigned {count}-block section of the {object_en} with {material_en}.",
        f"Build the remaining {count} assigned targets in the {object_en} using {material_en}.",
        f"用{material_zh}放置{object_zh}中分配的{count}个方块。",
        f"用{material_zh}完成{object_zh}中共{count}格的分配区域。",
        f"在{object_zh}的{count}个指定位置放置{material_zh}。",
    )


def _pipeline_task_texts(task: dict) -> tuple[str, ...]:
    width, height, depth = (int(value) for value in task.get("shape") or (1, 1, 1))
    object_en, object_zh = _OBJECT_NAMES.get(
        str(task.get("family") or ""), ("excavation area", "挖填区域"))
    fill_materials = []
    for component in task.get("components") or ():
        if component.get("operation") == "place":
            material = str(component.get("material") or task.get("material"))
            if material not in fill_materials:
                fill_materials.append(material)
    en_materials = ", ".join(_material_names(value)[0] for value in fill_materials)
    zh_materials = "、".join(_material_names(value)[1] for value in fill_materials)
    return (
        f"Cooperatively excavate and refill the {width} by {depth}, {height}-layer-deep {object_en} as a pipeline using {en_materials}.",
        f"Use a two-agent pipeline to dig and refill the {width} by {depth} {object_en} with {en_materials}.",
        f"Excavate continuously while a teammate follows to refill the {height}-layer {object_en} with {en_materials}.",
        f"两人流水协作，边挖边用{zh_materials}回填宽{width}格、长{depth}格、深{height}层的{object_zh}。",
        f"以双人流水线方式挖掘并用{zh_materials}回填{width}乘{depth}的{object_zh}。",
        f"一人连续挖掘，另一人跟进用{zh_materials}回填深{height}层的{object_zh}。",
    )


def _merged_stages(task: dict, text_index: int) -> list[dict]:
    stages: list[dict] = []
    for component in task.get("components") or ():
        offsets = component.get("target_offsets") or []
        levels = tuple(sorted({int(offset[1]) for offset in offsets}))
        operation = component.get("operation") or task.get("operation")
        key = (operation, component.get("material"), levels)
        if not stages or stages[-1]["_merge_key"] != key:
            stage_index = len(stages) + 1
            stages.append({
                **component,
                "component_id": f"cooperative_stage_{stage_index}",
                "target_offsets": [],
                "target_materials": [],
                "target_count": 0,
                "_merge_key": key,
            })
        stage = stages[-1]
        stage["target_offsets"].extend(offsets)
        stage["target_materials"].extend(component.get("target_materials") or [])
        stage["target_count"] = len(stage["target_offsets"])
    for stage in stages:
        stage.pop("_merge_key", None)
        texts = _stage_texts(
            task, str(stage.get("operation") or task.get("operation")),
            stage.get("material"), int(stage["target_count"]),
        )
        stage["component_text"] = texts[text_index % len(texts)]
        stage["text_variants"] = list(texts)
    return stages


def cooperative_task(task: dict, mode: str = DEFAULT_COOPERATION_MODE, seed: int = 0) -> dict:
    if mode not in _MODE_SPECS:
        raise ValueError(f"Unsupported cooperation mode {mode!r}")
    if mode == "coupled_dig_fill" and not str(task.get("family") or "").startswith("dig_then_fill"):
        raise ValueError("coupled_dig_fill requires a dig_then_fill task family")
    tier, agent0_role_zh, agent1_role_zh = _MODE_SPECS[mode]
    text_index = _selected_text_index(task)
    stages = _merged_stages(task, text_index)
    rng = random.Random(seed ^ 0xC001AB)
    parameters: dict[str, int] = {}
    if mode == "coupled_dig_fill":
        parameters["pipeline"] = True
        parameters["pipeline_gap"] = 2
    elif mode == "dynamic_delayed_start":
        parameters["delay_steps"] = rng.randint(10, 20)

    base_text_variants = list(task.get("text_variants") or (task.get("task_text"),))
    shared_variants = (list(_pipeline_task_texts(task))
                       if mode == "coupled_dig_fill" else base_text_variants)
    shared_task = str(shared_variants[text_index % len(shared_variants)])
    agent0_role_en, agent1_role_en = _MODE_ROLES_EN[mode]
    english = text_index < max(1, len(base_text_variants) // 2)
    roles = {
        "agent0": agent0_role_en if english else agent0_role_zh,
        "agent1": agent1_role_en if english else agent1_role_zh,
    }
    role_variants = {
        "agent0": [agent0_role_en, agent0_role_zh],
        "agent1": [agent1_role_en, agent1_role_zh],
    }
    value = dict(task)
    value.update({
        "builder_mode": "cooperative_teacher",
        "base_task_text": task.get("task_text"),
        "task_text": shared_task,
        "text_variants": shared_variants,
        "components": stages,
        "shared_task": shared_task,
        "shared_task_variants": shared_variants,
        "agent_roles": roles,
        "agent_role_variants": role_variants,
        "cooperation_tier": tier,
        "cooperation_mode": mode,
        "cooperation_policy": mode,
        "cooperation": {
            "tier": tier,
            "mode": mode,
            "shared_task": shared_task,
            "roles": roles,
            "role_variants": role_variants,
            **parameters,
        },
    })
    return value
