from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CatalogEntry:
    family: str
    category: str
    operation: str
    layout: str
    default_shape: tuple[int, int, int]
    title_en: str
    title_zh: str
    maturity: str = "stable"
    requirements: tuple[str, ...] = ()


_TASKS = (
    ("dig_line", "excavation", "dig", "ground_dig", (4, 1, 1), "ground line", "地面横线"),
    ("place_line", "construction", "place", "ground_place", (4, 1, 1), "block row", "方块直线"),
    ("dig_hole", "excavation", "dig", "ground_dig", (2, 1, 2), "hole", "地坑"),
    ("dig_trench", "excavation", "dig", "ground_dig", (1, 1, 5), "trench", "直沟"),
    ("dig_pit", "excavation", "dig", "ground_dig", (3, 2, 3), "multi-layer pit", "多层坑"),
    ("dig_wide_trench", "excavation", "dig", "ground_dig", (2, 1, 5), "wide trench", "宽沟"),
    ("dig_cross_trench", "excavation", "dig", "ground_dig", (5, 1, 5), "cross trench", "十字沟"),
    ("dig_t_trench", "excavation", "dig", "ground_dig", (3, 1, 3), "T-shaped trench", "T形坑"),
    ("dig_l_trench", "excavation", "dig", "ground_dig", (3, 1, 3), "L-shaped trench", "L形坑"),
    ("dig_u_trench", "excavation", "dig", "ground_dig", (3, 1, 3), "U-shaped trench", "U形坑"),
    ("dig_ring_trench", "excavation", "dig", "ground_dig", (3, 1, 3), "rectangular ring trench", "矩形环坑"),
    ("dig_inverted_pyramid", "excavation", "dig", "ground_dig", (3, 2, 3), "inverted pyramid pit", "倒金字塔坑"),
    ("build_wall", "construction", "place", "wall", (5, 2, 1), "wall", "墙体"),
    ("build_column", "construction", "place", "column", (1, 3, 1), "column", "立柱"),
    ("build_floor", "construction", "place", "ground_place", (3, 1, 3), "floor", "地板"),
    ("build_cuboid", "construction", "place", "structure", (3, 2, 3), "solid cuboid", "实心长方体"),
    ("build_hollow_box", "construction", "place", "structure", (3, 2, 3), "hollow box", "空心盒子"),
    ("build_rectangular_frame", "construction", "place", "structure", (4, 1, 3), "hollow rectangular frame", "空心矩形方框"),
    ("build_t_mound", "construction", "place", "structure", (3, 1, 3), "T-shaped dirt mound", "T形土堆"),
    ("build_l_mound", "construction", "place", "structure", (3, 1, 3), "L-shaped dirt mound", "L形土堆"),
    ("build_u_mound", "construction", "place", "structure", (3, 1, 3), "U-shaped dirt mound", "U形土堆"),
    ("build_cross_mound", "construction", "place", "structure", (3, 1, 3), "cross-shaped dirt mound", "十字形土堆"),
    ("build_step_pyramid", "construction", "place", "structure", (5, 3, 5), "step pyramid", "阶梯金字塔"),
    ("build_gable_roof", "construction", "place", "structure", (5, 3, 3), "gable roof", "人字形屋顶"),
    ("build_arch", "construction", "place", "structure", (5, 3, 1), "arch", "拱门"),
    ("build_pedestal", "construction", "place", "structure", (3, 3, 1), "base-column-cap structure", "底座立柱顶盖组合"),
    ("open_doorway", "editing", "dig", "wall_opening", (1, 2, 1), "doorway", "门洞"),
    ("open_window", "editing", "dig", "wall_opening", (2, 2, 1), "window opening", "窗洞"),
    ("dig_then_fill", "compound", "mixed", "sequence", (2, 1, 2), "dig then fill", "先挖后填"),
    ("dig_then_fill_t", "compound", "mixed", "sequence", (3, 1, 3), "dig then fill T shape", "先挖后填T形坑"),
    ("dig_then_fill_l", "compound", "mixed", "sequence", (3, 1, 3), "dig then fill L shape", "先挖后填L形坑"),
    ("dig_then_fill_u", "compound", "mixed", "sequence", (3, 1, 3), "dig then fill U shape", "先挖后填U形坑"),
    ("dig_then_fill_cross", "compound", "mixed", "sequence", (3, 1, 3), "dig then fill cross shape", "先挖后填十字坑"),
    ("dig_then_fill_ring", "compound", "mixed", "sequence", (3, 1, 3), "dig then fill rectangular ring", "先挖后填矩形环坑"),
    ("dig_then_fill_inverted_pyramid", "compound", "mixed", "sequence", (3, 2, 3), "dig then fill inverted pyramid", "先挖后填倒金字塔坑"),
    ("build_then_open_doorway", "compound", "mixed", "sequence", (5, 2, 1), "build then open doorway", "先建墙再开门"),
    ("repair_wall", "repair", "place", "repair_wall", (2, 1, 1), "wall repair", "墙体修补"),
    ("fill_hole", "repair", "place", "fill_hole", (2, 1, 2), "filled hole", "填坑"),
    ("build_staircase", "construction", "place", "staircase", (3, 2, 3), "staircase", "楼梯"),
)


CATALOG = {
    value[0]: CatalogEntry(*value)
    for value in _TASKS
}
