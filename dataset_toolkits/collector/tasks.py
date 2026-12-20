from __future__ import annotations

import random
from dataclasses import dataclass, replace

from .event_catalog import CATALOG


ANNOTATION_SCHEMA_VERSION = "miworld-annotations-v2"


MATERIALS = {
    "mcl_core:stonebrick": {"en": "stone bricks", "zh": "石砖"},
    "mcl_core:cobble": {"en": "cobblestone", "zh": "圆石"},
    "mcl_core:wood": {"en": "wooden planks", "zh": "木板"},
    "mcl_core:dirt": {"en": "dirt", "zh": "泥土"},
    "mcl_core:tree": {"en": "tree trunks", "zh": "原木"},
    "mcl_core:glass": {"en": "glass", "zh": "玻璃"},
    "mcl_core:brick_block": {"en": "bricks", "zh": "红砖"},
    "mcl_ocean:sea_lantern": {"en": "sea lanterns", "zh": "海晶灯"},
}

SHAPED_DIG_FAMILIES = {
    "dig_t_trench": "t",
    "dig_l_trench": "l",
    "dig_u_trench": "u",
    "dig_cross_trench": "cross",
    "dig_ring_trench": "ring",
}

SHAPED_FILL_FAMILIES = {
    "dig_then_fill_t": "t",
    "dig_then_fill_l": "l",
    "dig_then_fill_u": "u",
    "dig_then_fill_cross": "cross",
    "dig_then_fill_ring": "ring",
}

SHAPE_NAMES = {
    "t": ("T-shaped", "T形"),
    "l": ("L-shaped", "L形"),
    "u": ("U-shaped", "U形"),
    "cross": ("cross-shaped", "十字形"),
    "ring": ("rectangular ring", "矩形环形"),
}


@dataclass(frozen=True)
class ComponentSpec:
    component_id: str
    text: tuple[str, ...]
    offsets: tuple[tuple[int, int, int], ...]
    material: str | None = None
    operation: str | None = None
    target_actor_slots: tuple[int, ...] = ()


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    family: str
    text: tuple[str, ...]
    operation: str
    shape: tuple[int, int, int]
    layout: str
    material: str | None = None
    source_material: str = "mcl_core:stone"
    components: tuple[ComponentSpec, ...] = ()
    context_nodes: tuple[tuple[tuple[int, int, int], str], ...] = ()
    category: str = "unspecified"
    maturity: str = "stable"
    requirements: tuple[str, ...] = ()
    spawn_distance: int | None = None
    annotation_schema_version: str = ANNOTATION_SCHEMA_VERSION

    @property
    def target_offsets(self) -> tuple[tuple[int, int, int], ...]:
        if self.components:
            return tuple(offset for component in self.components for offset in component.offsets)
        width, height, depth = self.shape
        x0 = -(width // 2)
        if self.layout in {"wall", "column", "wall_opening", "repair_wall"}:
            return tuple((x0 + x, 1 + y, 0) for x in range(width) for y in range(height))
        if self.layout in {"ground_place"}:
            return tuple((x0 + x, 1, z) for x in range(width) for z in range(depth))
        return tuple((x0 + x, -y, z) for x in range(width) for y in range(height) for z in range(depth))

    @property
    def initial_nodes(self) -> tuple[dict, ...]:
        if self.context_nodes:
            return tuple({"offset": list(offset), "node": node} for offset, node in self.context_nodes)
        nodes: list[dict] = []
        if self.layout in {"wall_opening", "repair_wall"}:
            context_width = max(5, self.shape[0] + 4)
            context_height = max(3, self.shape[1] + 1)
            x0 = -(context_width // 2)
            for x in range(context_width):
                for y in range(1, context_height + 1):
                    nodes.append({"offset": [x0 + x, y, 0], "node": self.source_material})
        if self.layout == "fill_hole":
            for x, _, z in self.target_offsets:
                nodes.append({"offset": [x, -1, z], "node": "mcl_core:stone"})
        return tuple(nodes)

    @property
    def target_count(self) -> int:
        return len(self.target_offsets)

    @property
    def target_materials(self) -> tuple[str | None, ...]:
        if self.components:
            return tuple((component.material or self.material) for component in self.components
                         for _ in component.offsets)
        return tuple(self.material for _ in self.target_offsets)

    def to_dict(self, text_index: int = 0) -> dict:
        components = self.components or (ComponentSpec(
            component_id=self.family,
            text=self.text,
            offsets=self.target_offsets,
        ),)
        high_place_offsets = tuple(
            offset
            for component in components
            if (component.operation or self.operation) == "place"
            for offset in component.offsets
        )
        scaffold_enabled = (
            self.family != "build_arch"
            and bool(high_place_offsets)
            and max(offset[1] for offset in high_place_offsets) >= 3
        )
        return {
            "annotation_schema_version": self.annotation_schema_version,
            "task_id": self.task_id,
            "family": self.family,
            "task_text": self.text[text_index % len(self.text)],
            "text_variants": list(self.text),
            "operation": self.operation,
            "shape": list(self.shape),
            "layout": self.layout,
            "material": self.material,
            "source_material": self.source_material,
            "category": self.category,
            "maturity": self.maturity,
            "requirements": list(self.requirements),
            "spawn_distance": self.spawn_distance,
            "temporary_scaffold": {
                "enabled": scaffold_enabled,
                "material": "mcl_core:dirt",
                "cleanup_required": scaffold_enabled,
            },
            "target_count": self.target_count,
            "target_offsets": [list(offset) for offset in self.target_offsets],
            "target_materials": list(self.target_materials) if self.operation == "place" else [],
            "initial_nodes": list(self.initial_nodes),
            "components": [{
                "component_id": component.component_id,
                "component_text": component.text[text_index % len(component.text)],
                "text_variants": list(component.text),
                "material": component.material or self.material,
                "operation": component.operation or self.operation,
                "target_offsets": [list(offset) for offset in component.offsets],
                "target_materials": [component.material or self.material for _ in component.offsets],
                "target_count": len(component.offsets),
                "target_actor_slots": list(component.target_actor_slots),
            } for component in components],
        }


def _material_names(material: str | None) -> tuple[str, str]:
    names = MATERIALS.get(material or "mcl_core:stonebrick", MATERIALS["mcl_core:stonebrick"])
    return names["en"], names["zh"]


def _texts(family: str, width: int, height: int, depth: int, material: str | None) -> tuple[str, ...]:
    en_mat, zh_mat = _material_names(material)
    en_layers = "layer" if height == 1 else "layers"
    if family in SHAPED_DIG_FAMILIES:
        en_shape, zh_shape = SHAPE_NAMES[SHAPED_DIG_FAMILIES[family]]
        return (
            f"Dig a {width} by {depth}, {height}-layer {en_shape} pit.",
            f"Excavate the marked {en_shape} footprint to a depth of {height} {en_layers}.",
            f"Remove every block in the {en_shape} digging pattern.",
            f"挖一个宽{width}格、长{depth}格、深{height}层的{zh_shape}坑。",
            f"沿{zh_shape}轮廓向下挖{height}层。",
            f"挖掉{zh_shape}标记区域内的所有方块。",
        )
    if family in SHAPED_FILL_FAMILIES:
        en_shape, zh_shape = SHAPE_NAMES[SHAPED_FILL_FAMILIES[family]]
        return (
            f"Dig a {height}-layer {en_shape} pit, then fill it with {en_mat}.",
            f"Excavate the {en_shape} pattern before restoring every layer with {en_mat}.",
            f"Dig and refill the marked {width} by {depth} {en_shape} footprint.",
            f"先挖一个深{height}层的{zh_shape}坑，再用{zh_mat}逐层填回。",
            f"挖掉{zh_shape}区域，然后用{zh_mat}恢复所有深度层。",
            f"先挖后填宽{width}格、长{depth}格的{zh_shape}区域。",
        )
    if family in {"dig_inverted_pyramid", "dig_then_fill_inverted_pyramid"}:
        if family == "dig_inverted_pyramid":
            return (
                f"Dig a {height}-layer inverted pyramid pit with a {width} by {depth} opening.",
                "Excavate shrinking layers downward to form an upside-down step pyramid.",
                f"Carve a stepped pit that narrows toward its bottom over {height} layers.",
                f"挖一个开口{width}乘{depth}、深{height}层的倒金字塔坑。",
                "逐层向中心收缩，挖出倒置阶梯金字塔。",
                f"向下挖{height}层，让坑体逐层变窄。",
            )
        return (
            f"Dig a {height}-layer inverted pyramid pit, then refill it with {en_mat} by layer.",
            "Excavate shrinking layers and restore them from the bottom upward.",
            f"Carve and refill a {width} by {depth} inverted pyramid pit.",
            f"先挖一个深{height}层的倒金字塔坑，再用{zh_mat}从底部逐层填回。",
            "先逐层收缩挖掘，再从最深层向上恢复。",
            f"挖出并填回开口{width}乘{depth}的倒金字塔坑。",
        )
    templates = {
        "dig_single_block": (
            "Dig the block directly in front of you.", "Remove the marked ground block.",
            "Break one ground block ahead.", "挖掉正前方的一个方块。", "移除前面标记的地面方块。", "在前方挖一格。"),
        "place_single_block": (
            f"Place one block of {en_mat} in front of you.", f"Put down a single block of {en_mat}.",
            f"Add one block of {en_mat} to the marked spot.", f"在前面放置一个{zh_mat}方块。",
            f"往标记位置放一块{zh_mat}。", f"在前方添加一个{zh_mat}方块。"),
        "dig_line": (
            f"Dig a horizontal line {width} blocks wide.", f"Remove the row of {width} ground blocks.",
            f"Clear a {width}-block line across the ground.", f"横向挖掉一排{width}个方块。",
            f"清除前方宽{width}格的一行地面。", f"在地面挖一条{width}格宽的横线。"),
        "place_line": (
            f"Place a {width}-block line using {en_mat}.", f"Lay {width} blocks of {en_mat} in a row.",
            f"Build a straight {width}-block row using {en_mat}.", f"用{zh_mat}铺一排{width}个方块。",
            f"放置一条{width}格长的{zh_mat}直线。", f"把{width}块{zh_mat}排成一行。"),
        "dig_hole": (
            f"Dig a {width} by {depth} hole in front of you.", f"Remove a {width} by {depth} patch of ground.",
            f"Excavate the marked {width} by {depth} area.", f"在前方挖一个{width}乘{depth}的坑。",
            f"挖掉一片{width}格乘{depth}格的地面。", f"清空标记的{width}乘{depth}区域。"),
        "dig_trench": (
            f"Dig a straight trench {depth} blocks long.", f"Remove a line of {depth} ground blocks ahead.",
            f"Excavate a one-block-wide, {depth}-block-long trench.", f"向前挖一条{depth}格长的直沟。",
            f"挖掉前方连续{depth}个地面方块。", f"开一条一格宽、{depth}格长的沟。"),
        "dig_pit": (
            f"Dig a {width} by {depth} pit {height} blocks deep.",
            f"Excavate the marked {width} by {depth} area down {height} layers.",
            f"Remove {height} layers to form a rectangular pit.",
            f"挖一个宽{width}格、长{depth}格、深{height}层的长方形坑。",
            f"把标记的{width}乘{depth}区域向下挖{height}层。",
            f"逐层挖出一个深{height}格的长方体坑。"),
        "dig_wide_trench": (
            f"Dig a trench {width} blocks wide and {depth} blocks long.",
            f"Excavate a {width} by {depth} channel in the ground.",
            f"Remove the marked rows to make a wide straight trench.",
            f"挖一条宽{width}格、长{depth}格的直沟。",
            f"把标记的{width}乘{depth}区域挖成宽沟。",
            f"连续挖掉{depth}排地面，形成{width}格宽的沟渠。"),
        "dig_cross_trench": (
            f"Dig a {width} by {depth} cross-shaped trench.",
            "Excavate the marked plus-shaped channel in the ground.",
            "Remove the crossing rows to form a cross trench.",
            f"在地面挖一个宽{width}格、长{depth}格的十字沟。",
            "沿标记位置挖出十字形沟渠。",
            "挖掉相交的横沟和纵沟，形成十字形。"),
        "build_wall": (
            f"Build a {width}-wide, {height}-high wall from {en_mat}.",
            f"Use {en_mat} to make a wall {width} blocks wide and {height} blocks high.",
            f"Raise a {width} by {height} wall using {en_mat} in front of you.",
            f"用{zh_mat}造一堵宽{width}格、高{height}格的墙。", f"在前面砌一面{width}乘{height}的{zh_mat}墙。",
            f"搭建一堵{height}格高、{width}格宽的{zh_mat}墙。"),
        "build_column": (
            f"Build a {height}-block-high column from {en_mat}.", f"Stack {height} blocks of {en_mat} into a pillar.",
            f"Raise one pillar of {en_mat} to a height of {height} blocks.", f"用{zh_mat}搭一根{height}格高的柱子。",
            f"垂直堆叠{height}块{zh_mat}。", f"在前方建一根高度为{height}格的{zh_mat}柱。"),
        "build_floor": (
            f"Lay a {width} by {depth} floor using {en_mat}.", f"Cover the marked {width} by {depth} area with {en_mat}.",
            f"Build a {width}-wide, {depth}-long platform using {en_mat}.", f"用{zh_mat}铺一块{width}乘{depth}的地板。",
            f"把标记的{width}乘{depth}区域铺成{zh_mat}平台。", f"铺设宽{width}格、长{depth}格的{zh_mat}地面。"),
        "build_cuboid": (
            f"Build a solid {width} by {height} by {depth} cuboid from {en_mat}.",
            f"Make a filled {width}-wide, {height}-high, {depth}-deep block cuboid.",
            f"Stack {en_mat} into a solid {width} x {height} x {depth} rectangular prism.",
            f"用{zh_mat}搭一个{width}乘{height}乘{depth}的实心长方体。",
            f"建造宽{width}格、高{height}格、深{depth}格的实心{zh_mat}块。",
            f"把{zh_mat}堆成一个{width}x{height}x{depth}的实心体。"),
        "build_hollow_box": (
            f"Build an open hollow {width} by {height} by {depth} box from {en_mat}.",
            f"Make a {width}-wide, {height}-high, {depth}-deep box with an empty middle.",
            f"Construct an open-top hollow box using {en_mat}.",
            f"用{zh_mat}搭一个{width}乘{height}乘{depth}的开口空心盒子。",
            f"建一个中间留空的{zh_mat}盒子，宽{width}格、高{height}格、深{depth}格。",
            f"用{zh_mat}围出一个上方开口的空心盒。"),
        "build_rectangular_frame": (
            f"Build a hollow rectangular frame {width} wide, {depth} long, and {height} {en_layers} high from {en_mat}.",
            f"Outline a {width} by {depth} rectangle with {en_mat}, leaving its center empty for {height} {en_layers}.",
            f"Stack {height} open rectangular perimeter {en_layers} using {en_mat}.",
            f"用{zh_mat}搭一个宽{width}格、长{depth}格、高{height}层的空心矩形方框。",
            f"只搭{width}乘{depth}矩形的周边，中间留空并堆到{height}层。",
            f"用{zh_mat}逐层搭建{height}层空心矩形边框。"),
        "build_step_pyramid": (
            f"Build a {width} by {depth}, {height}-level step pyramid from {en_mat}.",
            f"Stack shrinking {en_mat} tiers into a step pyramid {height} levels high.",
            f"Construct a stepped pyramid with a {width} by {depth} base.",
            f"用{zh_mat}搭一个底面{width}乘{depth}、高{height}层的阶梯金字塔。",
            f"逐层收缩，用{zh_mat}建造{height}层阶梯金字塔。",
            f"搭建一个底部{width}乘{depth}的{zh_mat}阶梯金字塔。"),
        "build_gable_roof": (
            f"Build a solid {width}-wide, {height}-high, {depth}-long gable roof from {en_mat}.",
            f"Stack narrowing roof layers of {en_mat} into a gable profile.",
            f"Construct a solid triangular roof prism {depth} blocks long.",
            f"用{zh_mat}搭一个宽{width}格、高{height}格、长{depth}格的人字形屋顶。",
            f"逐层向中间收拢，建造{zh_mat}人字顶。",
            f"搭建一个长{depth}格的实心三角截面{zh_mat}屋顶。"),
        "build_arch": (
            f"Build a {width}-wide, {height}-high, {depth}-thick arch from {en_mat}.",
            f"Raise two supports and connect them with a top beam to form an arch.",
            f"Construct a block arch with a clear opening in the middle.",
            f"用{zh_mat}搭一个宽{width}格、高{height}格、厚{depth}格的拱门。",
            f"先立两侧支柱，再封顶部横梁，形成中间开口。",
            f"建造一个中间可穿过的{zh_mat}方块拱门。"),
        "build_pedestal": (
            f"Build a {width}-wide base, center column, and top cap from {en_mat}.",
            f"Construct a base-column-cap structure {height} blocks high.",
            f"Stack a centered column between a lower base and an upper cap.",
            f"用{zh_mat}搭一个宽{width}格的底座、中心立柱和顶盖组合。",
            f"建造一个高{height}格的底座加立柱加顶盖结构。",
            f"在底座中央立柱，并在柱顶扩展顶盖。"),
        "build_t_mound": (
            f"Build a T-shaped dirt mound {width} wide, {depth} long, and {height} {en_layers} high.",
            f"Stack {height} dirt {en_layers} with the same T-shaped footprint.",
            f"Raise a {height}-layer T-shaped mound from {en_mat}.",
            f"用泥土堆一个宽{width}格、长{depth}格、高{height}层的T形土堆。",
            f"按相同的T形轮廓向上堆叠{height}层泥土。",
            f"把T字形泥土堆建到{height}层高。"),
        "build_l_mound": (
            f"Build an L-shaped dirt mound {width} wide, {depth} long, and {height} {en_layers} high.",
            f"Stack {height} dirt {en_layers} with the same L-shaped footprint.",
            f"Raise a {height}-layer L-shaped mound from {en_mat}.",
            f"用泥土堆一个宽{width}格、长{depth}格、高{height}层的L形土堆。",
            f"按相同的L形轮廓向上堆叠{height}层泥土。",
            f"把L字形泥土堆建到{height}层高。"),
        "build_u_mound": (
            f"Build a U-shaped dirt mound {width} wide, {depth} long, and {height} {en_layers} high.",
            f"Stack {height} dirt {en_layers} with the same U-shaped footprint.",
            f"Raise a {height}-layer U-shaped mound from {en_mat}.",
            f"用泥土堆一个宽{width}格、长{depth}格、高{height}层的U形土堆。",
            f"按相同的U形轮廓向上堆叠{height}层泥土。",
            f"把U字形泥土堆建到{height}层高。"),
        "build_cross_mound": (
            f"Build a cross-shaped dirt mound {width} wide, {depth} long, and {height} {en_layers} high.",
            f"Stack {height} dirt {en_layers} with the same cross-shaped footprint.",
            f"Raise a {height}-layer cross-shaped mound from {en_mat}.",
            f"用泥土堆一个宽{width}格、长{depth}格、高{height}层的十字形土堆。",
            f"按相同的十字轮廓向上堆叠{height}层泥土。",
            f"把十字形泥土堆建到{height}层高。"),
        "open_doorway": (
            f"Open a doorway {width} block wide and {height} blocks high in the wall.",
            f"Remove the center {width} by {height} section to make an entrance.",
            "Cut a walkable doorway into the wall.", f"在墙中间开一个宽{width}格、高{height}格的门洞。",
            f"挖掉墙中央{width}乘{height}的部分作为入口。", "在正前方的墙上开一道可通行的门。"),
        "open_window": (
            f"Open a {width}-wide, {height}-high window one block above the wall base.",
            f"Remove the raised {width} by {height} section to make a window.",
            "Cut a window opening while leaving the bottom wall row intact.",
            f"在墙上开一个宽{width}格、高{height}格、离地一格的窗洞。",
            f"挖掉墙面抬高的{width}乘{height}区域作为窗户。",
            "保留墙体最下面一排，在上方开窗。"),
        "dig_then_fill": (
            f"Dig a {width} by {depth} shallow hole, then fill it with {en_mat}.",
            f"Excavate the marked patch and restore it using {en_mat}.",
            f"Remove the {width} by {depth} ground area before filling the same cells with {en_mat}.",
            f"先挖一个{width}乘{depth}的浅坑，再用{zh_mat}原位填回。",
            f"挖掉标记地面，然后用{zh_mat}恢复这片区域。",
            f"先清空{width}乘{depth}的地面，再把同一批位置填成{zh_mat}。"),
        "build_then_open_doorway": (
            f"Build a {width}-wide, {height}-high wall using {en_mat}, then open a doorway in its center.",
            f"Raise the wall with {en_mat} before removing its middle column for an entrance.",
            f"Construct the full wall and then cut a walkable opening through the center.",
            f"先建一堵宽{width}格、高{height}格的{zh_mat}墙，再挖掉中央门洞。",
            f"先砌完整的{zh_mat}墙，然后移除中间一列作为入口。",
            f"完成整面墙后，在正中央开一个可通行的门洞。"),
        "repair_wall": (
            f"Repair the {width}-block gap in the wall with {en_mat}.", f"Fill the missing wall blocks using {en_mat}.",
            f"Patch the damaged section of the wall with {en_mat}.", f"用{zh_mat}修补墙上缺失的{width}个方块。",
            f"把墙面的缺口用{zh_mat}补好。", f"修复前方墙上宽{width}格的破损位置。"),
        "fill_hole": (
            f"Fill the {width} by {depth} hole with {en_mat}.", f"Use {en_mat} to level the marked hole.",
            f"Cover the {width} by {depth} pit so the ground is flat.", f"用{zh_mat}填平{width}乘{depth}的坑。",
            f"把标记的坑用{zh_mat}补平。", f"填上这片{width}格乘{depth}格的地面缺口。"),
        "build_staircase": (
            f"Build a {width}-block-wide, {height}-level staircase with a top landing from {en_mat}.",
            f"Use {en_mat} to construct a {height}-level staircase extending {depth} rows.",
            f"Raise a solid {en_mat} staircase with {height} levels and a top landing.",
            f"用{zh_mat}建造一座宽{width}格、共{height}级并带顶部平台的楼梯。",
            f"在前方搭一座纵深{depth}格的{height}级{zh_mat}台阶。",
            f"用{zh_mat}砌出一座带顶部平台的{height}级楼梯。"),
    }
    return templates[family]


def _staircase_components(width: int, height: int, depth: int, material: str) -> tuple[ComponentSpec, ...]:
    en_mat, zh_mat = _material_names(material)
    x0 = -(width // 2)
    components = []
    # Build from the far/high step back toward the player so completed rows do
    # not occlude the remaining placement faces in first person.
    for z in reversed(range(depth)):
        level = min(z + 1, height)
        is_landing = z >= height
        component_id = "top_landing" if is_landing else ("lower_step" if level == 1 else "upper_step")
        en_name = "top landing" if is_landing else ("lower step" if level == 1 else "upper step")
        zh_name = "顶部平台" if is_landing else ("底层台阶" if level == 1 else "上层台阶")
        texts = (
            f"Build the {en_name} from {en_mat}.", f"Construct the staircase's {en_name}.",
            f"Complete the {en_name} of the staircase.", f"用{zh_mat}搭建{zh_name}。",
            f"砌好楼梯的{zh_name}。", f"完成楼梯的{zh_name}。",
        )
        offsets = tuple((x0 + x, 1 + y, z) for x in range(width) for y in range(level))
        components.append(ComponentSpec(component_id, texts, offsets))
    return tuple(components)


def _layer_texts(name_en: str, name_zh: str, material: str, layer: int) -> tuple[str, ...]:
    en_mat, zh_mat = _material_names(material)
    return (
        f"Build layer {layer} of the {name_en} from {en_mat}.",
        f"Place the blocks of {en_mat} for {name_en} layer {layer}.",
        f"Complete the {name_en}'s layer {layer}.",
        f"用{zh_mat}搭建{name_zh}的第{layer}层。",
        f"放好{name_zh}第{layer}层的{zh_mat}。",
        f"完成{name_zh}的第{layer}层。",
    )


def _build_row_texts(
    name_en: str, name_zh: str, material: str, layer: int, row: int,
) -> tuple[str, ...]:
    en_mat, zh_mat = _material_names(material)
    return (
        f"Build row {row} of layer {layer} in the {name_en} using {en_mat}.",
        f"Place the blocks of {en_mat} for {name_en} layer {layer}, row {row}.",
        f"Complete row {row} of the {name_en}'s layer {layer}.",
        f"用{zh_mat}搭建{name_zh}第{layer}层的第{row}排。",
        f"放好{name_zh}第{layer}层第{row}排的{zh_mat}。",
        f"完成{name_zh}第{layer}层的第{row}排。",
    )


def _layered_cuboid_texts(
    width: int, height: int, depth: int, layer_materials: tuple[str, ...]
) -> tuple[str, ...]:
    en_layers = ", ".join(
        f"layer {index}: {_material_names(material)[0]}"
        for index, material in enumerate(layer_materials, 1)
    )
    zh_layers = "，".join(
        f"第{index}层{_material_names(material)[1]}"
        for index, material in enumerate(layer_materials, 1)
    )
    return (
        f"Build a solid {width} by {height} by {depth} cuboid with {en_layers}.",
        f"Make a filled {width} x {height} x {depth} cuboid using {en_layers}.",
        f"Stack a solid rectangular prism with these materials: {en_layers}.",
        f"搭一个{width}乘{height}乘{depth}的实心长方体：{zh_layers}。",
        f"按分层材料建造实心长方体：{zh_layers}。",
        f"建造宽{width}格、高{height}格、深{depth}格的长方体，{zh_layers}。",
    )


def _layered_fill_texts(
    family: str, width: int, height: int, depth: int,
    layer_materials: tuple[str, ...],
) -> tuple[str, ...]:
    if family == "dig_then_fill":
        en_shape, zh_shape = "rectangular", "长方形"
    elif family == "dig_then_fill_inverted_pyramid":
        en_shape, zh_shape = "inverted pyramid", "倒金字塔"
    else:
        en_shape, zh_shape = SHAPE_NAMES[SHAPED_FILL_FAMILIES[family]]
    en_layers = ", ".join(
        f"layer {index} from bottom: {_material_names(material)[0]}"
        for index, material in enumerate(layer_materials, 1)
    )
    zh_layers = "，".join(
        f"从底部起第{index}层{_material_names(material)[1]}"
        for index, material in enumerate(layer_materials, 1)
    )
    return (
        f"Dig a {height}-layer {en_shape} pit, then refill it with {en_layers}.",
        f"Excavate the {width} by {depth} {en_shape} shape and restore it bottom-up: {en_layers}.",
        f"Dig and refill the marked pit using these depth materials: {en_layers}.",
        f"先挖一个深{height}层的{zh_shape}坑，再分层填回：{zh_layers}。",
        f"挖出{width}乘{depth}的{zh_shape}区域，然后从坑底向上填：{zh_layers}。",
        f"按指定材料恢复每个深度层：{zh_layers}。",
    )


def _solid_cuboid_components(
    width: int,
    height: int,
    depth: int,
    material: str,
    layer_materials: tuple[str, ...] | None = None,
) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    materials = layer_materials or (material,) * height
    components = []
    row_index = 0
    for y in range(height):
        for z in reversed(range(depth)):
            row_number = z + 1
            # A third-layer scaffold stands beyond the +x edge. Build every
            # high row from the far -x end back toward that fixed viewpoint.
            x_values = range(width) if y >= 2 or row_index % 2 == 0 else reversed(range(width))
            components.append(ComponentSpec(
                f"cuboid_layer_{y + 1}_row_{row_number}",
                _build_row_texts(
                    "solid cuboid", "实心长方体", materials[y], y + 1, row_number),
                tuple((x0 + x, 1 + y, z) for x in x_values),
                material=materials[y],
            ))
            row_index += 1
    return tuple(components)


def _step_pyramid_components(
    width: int,
    height: int,
    depth: int,
    material: str,
    variant: str,
    layer_materials: tuple[str, ...] | None = None,
) -> tuple[ComponentSpec, ...]:
    materials = layer_materials or (material,) * height
    x0 = -(width // 2)
    components = []
    row_index = 0
    for level in range(height):
        min_x, max_x = level, width - level - 1
        min_z, max_z = level, depth - level - 1
        for z in range(max_z, min_z - 1, -1):
            values = [
                (x0 + x, level + 1, z)
                for x in range(min_x, max_x + 1)
                if (variant != "hollow"
                    or x in {min_x, max_x}
                    or z in {min_z, max_z}
                    or (level < height - 1 and x == min_x + 1 and z == max_z - 1))
            ]
            if level < 2 and row_index % 2 == 1:
                values.reverse()
            components.append(ComponentSpec(
                f"pyramid_{variant}_layer_{level + 1}_row_{z + 1}",
                _build_row_texts(
                    "step pyramid", "阶梯金字塔", materials[level], level + 1, z + 1),
                tuple(values),
                material=materials[level],
            ))
            row_index += 1
    return tuple(components)


def _gable_roof_components(
    width: int,
    height: int,
    depth: int,
    material: str,
    layer_materials: tuple[str, ...] | None = None,
) -> tuple[ComponentSpec, ...]:
    materials = layer_materials or (material,) * height
    x0 = -(width // 2)
    components = []
    row_index = 0
    for level in range(height):
        min_x, max_x = level, width - level - 1
        for z in reversed(range(depth)):
            values = [(x0 + x, level + 1, z) for x in range(min_x, max_x + 1)]
            if level < 2 and row_index % 2 == 1:
                values.reverse()
            components.append(ComponentSpec(
                f"gable_roof_layer_{level + 1}_row_{z + 1}",
                _build_row_texts(
                    "gable roof", "人字形屋顶", materials[level], level + 1, z + 1),
                tuple(values),
                material=materials[level],
            ))
            row_index += 1
    return tuple(components)


def _arch_components(
    width: int,
    height: int,
    depth: int,
    material: str,
    border_material: str,
) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    components = []
    for side, x in (("left", x0), ("right", x0 + width - 1)):
        for level in range(1, height):
            components.append(ComponentSpec(
                f"arch_{side}_pillar_layer_{level}",
                _layer_texts("arch pillar", "拱门立柱", material, level),
                tuple((x, level, z) for z in reversed(range(depth))),
                material=material,
            ))
    for z in reversed(range(depth)):
        components.append(ComponentSpec(
            f"arch_top_row_{z + 1}",
            _layer_texts("arch top border", "拱门顶部边框", border_material, height),
            tuple((x0 + x, height, z) for x in range(width)),
            material=border_material,
        ))
    return tuple(components)


def _center_out_grid(width: int, depth: int, y: int) -> tuple[tuple[int, int, int], ...]:
    x0 = -(width // 2)
    center_x = width // 2
    center_z = depth // 2
    cells = [(x, z) for x in range(width) for z in range(depth)]
    cells.sort(key=lambda value: (
        abs(value[0] - center_x),
        0 if value == (center_x, center_z) else 1,
        value[0],
        value[1],
    ))
    return tuple((x0 + x, y, z) for x, z in cells)


def _pedestal_components(
    width: int,
    height: int,
    depth: int,
    base_material: str,
    pillar_material: str,
    cap_material: str,
) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    components = []
    for row_index, z in enumerate(reversed(range(depth))):
        values = [(x0 + x, 1, z) for x in range(width)]
        if row_index % 2 == 1:
            values.reverse()
        components.append(ComponentSpec(
            f"pedestal_base_row_{z + 1}",
            _layer_texts("pedestal base", "组合建筑底座", base_material, 1),
            tuple(values),
            material=base_material,
        ))
    center_z = depth // 2
    for level in range(2, height):
        components.append(ComponentSpec(
            f"pedestal_column_layer_{level}",
            _layer_texts("center column", "中心立柱", pillar_material, level),
            ((0, level, center_z),),
            material=pillar_material,
        ))
    components.append(ComponentSpec(
        f"pedestal_cap_layer_{height}",
        _layer_texts("top cap", "顶部盖板", cap_material, height),
        _center_out_grid(width, depth, height),
        material=cap_material,
    ))
    return tuple(components)


def _special_structure_texts(
    family: str,
    width: int,
    height: int,
    depth: int,
    material: str,
    *,
    variant: str | None = None,
    layer_materials: tuple[str, ...] | None = None,
    border_material: str | None = None,
    base_material: str | None = None,
    pillar_material: str | None = None,
    cap_material: str | None = None,
) -> tuple[str, ...]:
    if family in {"build_step_pyramid", "build_gable_roof"} and layer_materials:
        name_en = "step pyramid" if family == "build_step_pyramid" else "gable roof"
        name_zh = "阶梯金字塔" if family == "build_step_pyramid" else "人字形屋顶"
        en_layers = ", ".join(
            f"layer {index}: {_material_names(value)[0]}"
            for index, value in enumerate(layer_materials, 1)
        )
        zh_layers = "，".join(
            f"第{index}层{_material_names(value)[1]}"
            for index, value in enumerate(layer_materials, 1)
        )
        return (
            f"Build a {width} by {height} by {depth} {name_en} with {en_layers}.",
            f"Construct the {name_en} using these tier materials: {en_layers}.",
            f"Stack the layered {name_en}: {en_layers}.",
            f"搭一个{width}乘{height}乘{depth}的{name_zh}：{zh_layers}。",
            f"按分层材料建造{name_zh}：{zh_layers}。",
            f"逐层搭建{name_zh}，{zh_layers}。",
        )
    if family == "build_step_pyramid" and variant:
        labels = {
            "solid": ("solid", "实心"),
            "truncated": ("truncated", "截顶"),
            "hollow": ("hollow", "空心"),
        }
        en_variant, zh_variant = labels[variant]
        en_mat, zh_mat = _material_names(material)
        return (
            f"Build a {en_variant} {width} by {depth}, {height}-level step pyramid from {en_mat}.",
            f"Construct a {en_variant} stepped pyramid with a {width} by {depth} base.",
            f"Stack {height} shrinking tiers into a {en_variant} pyramid.",
            f"用{zh_mat}搭一个底面{width}乘{depth}、高{height}层的{zh_variant}阶梯金字塔。",
            f"逐层收缩，建造一座{zh_variant}{zh_mat}金字塔。",
            f"搭建{height}层{zh_variant}阶梯金字塔。",
        )
    if family == "build_arch":
        en_main, zh_main = _material_names(material)
        en_border, zh_border = _material_names(border_material)
        return (
            f"Build a {width}-wide, {height}-high arch with pillars of {en_main} and a top border of {en_border}.",
            f"Raise two supports of {en_main} and connect them with a beam of {en_border}.",
            f"Construct a {depth}-block-thick arch with the specified top frame.",
            f"用{zh_main}立两侧柱，并用{zh_border}封顶部，搭一个宽{width}格、高{height}格的拱门。",
            f"建造厚{depth}格的拱门，立柱用{zh_main}，顶部边框用{zh_border}。",
            f"先搭{zh_main}支柱，再搭{zh_border}顶部横梁。",
        )
    if family == "build_pedestal":
        en_base, zh_base = _material_names(base_material)
        en_pillar, zh_pillar = _material_names(pillar_material)
        en_cap, zh_cap = _material_names(cap_material)
        return (
            f"Build a pedestal with a base of {en_base}, a column of {en_pillar}, and a cap of {en_cap}.",
            f"Construct a base-column-cap structure using {en_base}, {en_pillar}, and {en_cap}.",
            f"Stack a centered column of {en_pillar} between a base of {en_base} and a top of {en_cap}.",
            f"搭一个组合建筑：{zh_base}底座、{zh_pillar}立柱、{zh_cap}顶盖。",
            f"用{zh_base}铺底，在中央立{zh_pillar}柱，再扩展{zh_cap}顶盖。",
            f"建造高{height}格的底座立柱顶盖组合，材料依次为{zh_base}、{zh_pillar}、{zh_cap}。",
        )
    return _texts(family, width, height, depth, material)


def _hollow_box_components(width: int, height: int, depth: int, material: str) -> tuple[ComponentSpec, ...]:
    if width < 3 or depth < 3 or height < 2:
        raise ValueError("Hollow box tasks require width >= 3, height >= 2, and depth >= 3")
    x0 = -(width // 2)
    components = []
    row_index = 0
    for z in reversed(range(depth)):
        row_number = z + 1
        x_values = range(width) if row_index % 2 == 0 else reversed(range(width))
        components.append(ComponentSpec(
            f"box_floor_row_{row_number}",
            _build_row_texts("hollow box floor", "空心盒底面", material, 1, row_number),
            tuple((x0 + x, 1, z) for x in x_values),
        ))
        row_index += 1
    for y in range(1, height):
        for z in reversed(range(depth)):
            x_values = range(width) if row_index % 2 == 0 else reversed(range(width))
            row = tuple(
                (x0 + x, 1 + y, z)
                for x in x_values
                if x in {0, width - 1} or z in {0, depth - 1}
            )
            if row:
                row_number = z + 1
                components.append(ComponentSpec(
                    f"box_wall_layer_{y}_row_{row_number}",
                    _build_row_texts(
                        "hollow box wall", "空心盒侧壁", material, y + 1, row_number),
                    row,
                ))
                row_index += 1
    return tuple(components)


def _rectangular_frame_components(
    width: int, height: int, depth: int, material: str
) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    components = []
    for level in range(1, height + 1):
        for z in reversed(range(depth)):
            x_values = []
            left, right = 0, width - 1
            while left <= right:
                x_values.append(left)
                if right != left:
                    x_values.append(right)
                left += 1
                right -= 1
            row = tuple(
                (x0 + x, level, z)
                for x in x_values
                if x in {0, width - 1} or z in {0, depth - 1}
            )
            if not row:
                continue
            row_number = z + 1
            components.append(ComponentSpec(
                f"rectangular_frame_layer_{level}_row_{row_number}",
                _build_row_texts(
                    "hollow rectangular frame", "空心矩形方框", material, level, row_number),
                row,
                material=material,
            ))
    return tuple(components)


def _mound_offsets(
    family: str, width: int, height: int, depth: int
) -> tuple[tuple[int, int, int], ...]:
    if width < 3 or depth < 3:
        raise ValueError("Mound shape tasks require width >= 3 and depth >= 3")
    x0 = -(width // 2)
    center_x = width // 2
    center_z = depth // 2
    offsets = []
    for level in range(1, height + 1):
        for z in range(depth):
            for x in range(width):
                if family == "build_t_mound":
                    include = z == 0 or x == center_x
                elif family == "build_l_mound":
                    include = x == 0 or z == depth - 1
                elif family == "build_u_mound":
                    include = x in {0, width - 1} or z == depth - 1
                elif family == "build_cross_mound":
                    include = x == center_x or z == center_z
                else:
                    raise AssertionError(f"Unsupported mound family {family}")
                if include:
                    offsets.append((x0 + x, level, z))
    return tuple(offsets)


def _mound_components(
    family: str, width: int, height: int, depth: int
) -> tuple[ComponentSpec, ...]:
    names = {
        "build_t_mound": ("T-shaped dirt mound", "T形土堆"),
        "build_l_mound": ("L-shaped dirt mound", "L形土堆"),
        "build_u_mound": ("U-shaped dirt mound", "U形土堆"),
        "build_cross_mound": ("cross-shaped dirt mound", "十字形土堆"),
    }
    name_en, name_zh = names[family]
    offsets_by_layer_row: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for offset in _mound_offsets(family, width, height, depth):
        offsets_by_layer_row.setdefault((offset[1], offset[2]), []).append(offset)
    components = []
    for level in range(1, height + 1):
        layer_rows = sorted(
            (z for y, z in offsets_by_layer_row if y == level), reverse=True
        )
        for row_index, z in enumerate(layer_rows):
            row_values = sorted(offsets_by_layer_row[(level, z)])
            if row_index % 2 == 1:
                row_values.reverse()
            row_number = z + 1
            components.append(ComponentSpec(
                f"{family}_layer_{level}_row_{row_number}",
                (
                    f"Build row {row_number} of layer {level} in the {name_en}.",
                    f"Place dirt for {name_en} layer {level}, row {row_number}.",
                    f"Complete this row of layer {level} in the {name_en}.",
                    f"搭建{name_zh}第{level}层的第{row_number}排。",
                    f"放好{name_zh}第{level}层第{row_number}排的泥土块。",
                    f"完成{name_zh}第{level}层的这一排。",
                ),
                tuple(row_values),
                material="mcl_core:dirt",
            ))
    return tuple(components)


def _dig_row_texts(name_en: str, name_zh: str, layer: int, row: int) -> tuple[str, ...]:
    return (
        f"Dig row {row} of layer {layer} in the {name_en}.",
        f"Excavate the marked blocks for {name_en} layer {layer}.",
        f"Complete this row of the {name_en}.",
        f"挖掘{name_zh}第{layer}层的第{row}排。",
        f"挖掉{name_zh}第{layer}层标记的方块。",
        f"完成{name_zh}这一排的挖掘。",
    )


def _dig_rect_components(
    family: str, width: int, height: int, depth: int
) -> tuple[ComponentSpec, ...]:
    names = {
        "dig_pit": ("rectangular pit", "长方形坑"),
        "dig_wide_trench": ("wide trench", "宽沟"),
    }
    name_en, name_zh = names[family]
    x0 = -(width // 2)
    components = []
    for layer in range(height):
        # Alternate the row direction between layers so the player continues
        # from the nearest end instead of returning to the first row.
        z_values = reversed(range(depth)) if layer % 2 == 0 else range(depth)
        for z in z_values:
            row = tuple((x0 + x, -layer, z) for x in reversed(range(width)))
            components.append(ComponentSpec(
                f"{family}_layer_{layer + 1}_row_{z + 1}",
                _dig_row_texts(name_en, name_zh, layer + 1, z + 1),
                row,
            ))
    return tuple(components)


def _dig_cross_components(width: int, depth: int) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    center_x = width // 2
    center_z = depth // 2
    components = []
    for z in reversed(range(depth)):
        x_values = reversed(range(width)) if z == center_z else (center_x,)
        row = tuple((x0 + x, 0, z) for x in x_values)
        components.append(ComponentSpec(
            f"dig_cross_trench_row_{z + 1}",
            _dig_row_texts("cross trench", "十字沟", 1, z + 1),
            row,
        ))
    return tuple(components)


def _shape_layer_rows(
    shape_name: str, width: int, depth: int, layer: int
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    x0 = -(width // 2)
    center_x = width // 2
    center_z = depth // 2
    rows = []
    for z in reversed(range(depth)):
        values = []
        for x in reversed(range(width)):
            include = (
                shape_name == "rect"
                or (shape_name == "t" and (z == 0 or x == center_x))
                or (shape_name == "l" and (x == 0 or z == depth - 1))
                or (shape_name == "u" and (x in {0, width - 1} or z == depth - 1))
                or (shape_name == "cross" and (x == center_x or z == center_z))
                or (shape_name == "ring" and (x in {0, width - 1} or z in {0, depth - 1}))
            )
            if include:
                values.append((x0 + x, -layer, z))
        if values:
            rows.append(tuple(values))
    return tuple(rows)


def _inverted_pyramid_layers(
    width: int, height: int, depth: int
) -> tuple[tuple[tuple[tuple[int, int, int], ...], ...], ...]:
    x0 = -(width // 2)
    layers = []
    for layer in range(height):
        rows = []
        for z in reversed(range(layer, depth - layer)):
            rows.append(tuple(
                (x0 + x, -layer, z)
                for x in reversed(range(layer, width - layer))
            ))
        layers.append(tuple(rows))
    return tuple(layers)


def _shaped_layers(
    shape_name: str, width: int, height: int, depth: int
) -> tuple[tuple[tuple[tuple[int, int, int], ...], ...], ...]:
    return tuple(_shape_layer_rows(shape_name, width, depth, layer) for layer in range(height))


def _fill_row_texts(
    name_en: str, name_zh: str, material: str, layer: int, row: int
) -> tuple[str, ...]:
    en_mat, zh_mat = _material_names(material)
    return (
        f"Fill row {row} of depth layer {layer} with {en_mat}.",
        f"Restore this row of layer {layer} using {en_mat}.",
        f"Place {en_mat} into every marked cell in this row.",
        f"用{zh_mat}填回{name_zh}第{layer}深度层的第{row}排。",
        f"用{zh_mat}恢复第{layer}层的这一排。",
        f"在这一排的每个标记位置填入{zh_mat}。",
    )


def _dig_layer_components(
    family: str, name_en: str, name_zh: str,
    layers: tuple[tuple[tuple[tuple[int, int, int], ...], ...], ...],
) -> tuple[ComponentSpec, ...]:
    components = []
    for layer_index, rows in enumerate(layers, 1):
        for row_index, row in enumerate(rows, 1):
            components.append(ComponentSpec(
                f"{family}_dig_layer_{layer_index}_row_{row_index}",
                _dig_row_texts(name_en, name_zh, layer_index, row_index),
                row,
                operation="dig",
            ))
    return tuple(components)


def _dig_column_components(
    family: str, name_en: str, name_zh: str,
    layers: tuple[tuple[tuple[tuple[int, int, int], ...], ...], ...],
) -> tuple[ComponentSpec, ...]:
    components = []
    column_index = 0
    for row in layers[0]:
        for x, _, z in row:
            column_index += 1
            offsets = tuple((x, -layer, z) for layer in range(len(layers)))
            components.append(ComponentSpec(
                f"{family}_dig_column_{column_index}",
                (
                    f"Dig column {column_index} of the {name_en} to depth {len(layers)}.",
                    f"Excavate this marked {name_en} column from top to bottom.",
                    f"Complete the vertical digging column before moving on.",
                    f"把{name_zh}第{column_index}列从上到下挖{len(layers)}层。",
                    f"挖完这一列，再移动到下一个标记位置。",
                    f"完成{name_zh}的这一竖列。",
                ),
                offsets,
                operation="dig",
            ))
    return tuple(components)


def _dig_then_fill_layer_components(
    family: str, name_en: str, name_zh: str,
    layers: tuple[tuple[tuple[tuple[int, int, int], ...], ...], ...],
    layer_materials: tuple[str, ...],
    dig_by_column: bool = False,
) -> tuple[ComponentSpec, ...]:
    dig_components = (_dig_column_components(family, name_en, name_zh, layers)
                      if dig_by_column else _dig_layer_components(family, name_en, name_zh, layers))
    components = list(dig_components)
    for fill_index, rows in enumerate(reversed(layers)):
        depth_layer = len(layers) - fill_index
        material = layer_materials[fill_index]
        for row_index, row in enumerate(rows, 1):
            components.append(ComponentSpec(
                f"{family}_fill_layer_{depth_layer}_row_{row_index}",
                _fill_row_texts(name_en, name_zh, material, depth_layer, row_index),
                row,
                material=material,
                operation="place",
            ))
    return tuple(components)


def _window_components(width: int, height: int) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    return tuple(ComponentSpec(
        f"window_row_{level}",
        _dig_row_texts("window opening", "窗洞", 1, level),
        tuple((x0 + x, level + 1, 0) for x in range(width)),
    ) for level in range(1, height + 1))


def _dig_then_fill_components(
    family: str, shape_name: str, width: int, height: int, depth: int,
    material: str, layer_materials: tuple[str, ...] | None,
) -> tuple[ComponentSpec, ...]:
    materials = layer_materials or (material,) * height
    if shape_name == "inverted_pyramid":
        layers = _inverted_pyramid_layers(width, height, depth)
        name_en, name_zh = "inverted pyramid pit", "倒金字塔坑"
    else:
        layers = _shaped_layers(shape_name, width, height, depth)
        if shape_name == "rect":
            name_en, name_zh = "rectangular pit", "长方形坑"
        else:
            en_shape, zh_shape = SHAPE_NAMES[shape_name]
            name_en, name_zh = f"{en_shape} pit", f"{zh_shape}坑"
    return _dig_then_fill_layer_components(
        family, name_en, name_zh, layers, materials,
        dig_by_column=shape_name in SHAPE_NAMES,
    )


def _build_then_open_components(
    width: int, height: int, material: str
) -> tuple[ComponentSpec, ...]:
    x0 = -(width // 2)
    en_mat, zh_mat = _material_names(material)
    components = []
    for level in range(1, height + 1):
        components.append(ComponentSpec(
            f"wall_layer_{level}",
            (
                f"Build wall layer {level} from {en_mat}.",
                f"Place the blocks of {en_mat} for wall layer {level}.",
                f"Complete layer {level} of the wall.",
                f"用{zh_mat}搭建墙体第{level}层。",
                f"放好墙体第{level}层的{zh_mat}。",
                f"完成墙体的第{level}层。",
            ),
            tuple((x0 + x, level, 0) for x in range(width)),
            material=material,
            operation="place",
        ))
    components.append(ComponentSpec(
        "open_center_doorway",
        (
            "Dig the center column to open the doorway.",
            "Remove the marked middle blocks from the completed wall.",
            "Cut a walkable entrance through the wall center.",
            "挖掉墙体中央一列，形成门洞。",
            "移除完整墙面中间标记的方块。",
            "在墙体正中央开一个可通行入口。",
        ),
        tuple((0, level, 0) for level in range(1, height + 1)),
        operation="dig",
    ))
    return tuple(components)


FAMILY_DEFAULTS = {
    family: (entry.operation, entry.layout, entry.default_shape)
    for family, entry in CATALOG.items()
}


def make_task(
    family: str,
    *,
    width: int | None = None,
    height: int | None = None,
    depth: int | None = None,
    material: str = "mcl_core:stonebrick",
    layer_materials: tuple[str, ...] | list[str] | None = None,
    variant: str | None = None,
    border_material: str | None = None,
    base_material: str | None = None,
    pillar_material: str | None = None,
    cap_material: str | None = None,
) -> TaskSpec:
    try:
        operation, layout, defaults = FAMILY_DEFAULTS[family]
    except KeyError as exc:
        raise ValueError(f"Unknown family {family!r}; choose from {sorted(FAMILY_DEFAULTS)}") from exc
    shape = (width or defaults[0], height or defaults[1], depth or defaults[2])
    if min(shape) < 1:
        raise ValueError(f"Task dimensions must be positive, got {shape}")
    if family == "build_staircase" and (shape[1] != 2 or shape[2] < 2 or shape[2] > 3):
        raise ValueError("The pilot staircase requires height 2 and supports depth 2 or 3")
    if family == "dig_pit" and not (
        2 <= shape[0] <= 3 and 1 <= shape[1] <= 2 and 2 <= shape[2] <= 3
    ):
        raise ValueError("Pits support width 2..3, depth 1..2, and length 2..3")
    if family == "dig_wide_trench" and not (
        2 <= shape[0] <= 3 and shape[1] == 1 and 4 <= shape[2] <= 6
    ):
        raise ValueError("Wide trenches support width 2..3, depth 1, and length 4..6")
    if family in SHAPED_DIG_FAMILIES and not (
        shape[0] == shape[2] and shape[0] in {3, 5} and 1 <= shape[1] <= 2
    ):
        raise ValueError("Shaped trenches require a 3xH x3 or 5xH x5 shape with depth 1..2")
    if family == "dig_inverted_pyramid" and not (
        shape[0] == shape[2] == 2 * shape[1] - 1 and shape[1] in {2, 3}
    ):
        raise ValueError("Inverted pyramid pits support 3x2x3 or 5x3x5")
    if family == "open_window" and not (
        1 <= shape[0] <= 3 and 1 <= shape[1] <= 2 and shape[2] == 1
    ):
        raise ValueError("Windows support width 1..3, height 1..2, and thickness 1")
    if family == "dig_then_fill" and not (
        2 <= shape[0] <= 4 and 1 <= shape[1] <= 2 and 2 <= shape[2] <= 3
    ):
        raise ValueError("Dig-then-fill tasks support width 2..4, length 2..3, and depth 1..2")
    if family in SHAPED_FILL_FAMILIES and not (
        shape[0] == shape[2] and shape[0] in {3, 5} and 1 <= shape[1] <= 2
    ):
        raise ValueError("Shaped dig-then-fill tasks require side 3 or 5 and depth 1..2")
    if family == "dig_then_fill_inverted_pyramid" and not (
        shape[0] == shape[2] == 2 * shape[1] - 1 and shape[1] in {2, 3}
    ):
        raise ValueError("Inverted-pyramid fill tasks support 3x2x3 or 5x3x5")
    if family == "build_then_open_doorway" and not (
        shape[0] in {3, 5} and 2 <= shape[1] <= 3 and shape[2] == 1
    ):
        raise ValueError("Build-then-open tasks support width 3 or 5, height 2..3, and thickness 1")
    if family in {"build_t_mound", "build_l_mound", "build_u_mound", "build_cross_mound"} and not (
        shape[0] == shape[2] and shape[0] in {3, 5} and 1 <= shape[1] <= 3
    ):
        raise ValueError("Mounds require a 3xH x3 or 5xH x5 footprint with height 1..3")
    if family == "build_rectangular_frame" and not (
        3 <= shape[0] <= 5 and 1 <= shape[1] <= 3 and 3 <= shape[2] <= 5
    ):
        raise ValueError("Rectangular frames support width/depth 3..5 and height 1..3")
    if family == "build_cuboid" and shape[1] > 3:
        raise ValueError("The cuboid task currently supports height up to 3 with scaffold cleanup")
    if family == "build_cuboid" and (shape[0] > 4 or shape[2] > 3):
        raise ValueError("The cuboid task currently supports width up to 4 and depth up to 3")
    if family == "build_step_pyramid":
        variant = variant or "solid"
        if variant not in {"solid", "truncated", "hollow"}:
            raise ValueError("Pyramid variant must be solid, truncated, or hollow")
        if shape[1] < 2 or shape[1] > 3 or shape[0] % 2 == 0 or shape[2] % 2 == 0:
            raise ValueError("Step pyramids require odd width/depth and height 2 or 3")
        minimum_side = 2 * shape[1] - 1
        if shape[0] < minimum_side or shape[2] < minimum_side:
            raise ValueError(f"A height-{shape[1]} pyramid requires width/depth at least {minimum_side}")
        if variant == "truncated" and (shape[0] - 2 * (shape[1] - 1) < 3
                                        or shape[2] - 2 * (shape[1] - 1) < 3):
            raise ValueError("A truncated pyramid must retain a top tier at least 3 by 3")
    elif variant is not None:
        raise ValueError("Variants are currently supported only for build_step_pyramid")
    if family == "build_gable_roof":
        if shape[1] < 2 or shape[1] > 3 or shape[0] % 2 == 0 or shape[0] < 2 * shape[1] - 1:
            raise ValueError("Gable roofs require odd width >= 2*height-1 and height 2 or 3")
        if shape[2] > 3:
            raise ValueError("Gable roof depth currently supports up to 3")
    if family == "build_arch" and not (3 <= shape[0] <= 5 and 2 <= shape[1] <= 3 and 1 <= shape[2] <= 2):
        raise ValueError("Arches support width 3..5, height 2..3, and depth 1..2")
    if family == "build_pedestal" and not (
        shape[0] in {3, 5} and shape[1] == 3 and shape[2] in {1, 3}
    ):
        raise ValueError("Pedestals support odd width 3 or 5, height 3, and depth 1 or 3")
    if layer_materials is not None:
        layered_families = {
            "build_cuboid", "build_step_pyramid", "build_gable_roof", "dig_then_fill",
            "dig_then_fill_inverted_pyramid", *SHAPED_FILL_FAMILIES,
        }
        if family not in layered_families:
            raise ValueError("Layer materials are not supported for this family")
        layer_materials = tuple(layer_materials)
        if len(layer_materials) != shape[1]:
            raise ValueError(
                f"Expected {shape[1]} layer materials for height {shape[1]}, got {len(layer_materials)}"
            )
        unknown_materials = sorted(set(layer_materials) - set(MATERIALS))
        if unknown_materials:
            raise ValueError(f"Unsupported layer materials: {unknown_materials}")
    border_material = border_material or material
    base_material = base_material or material
    pillar_material = pillar_material or material
    cap_material = cap_material or material
    extra_materials = {border_material, base_material, pillar_material, cap_material}
    unknown_materials = sorted(extra_materials - set(MATERIALS))
    if unknown_materials:
        raise ValueError(f"Unsupported component materials: {unknown_materials}")
    if border_material != material and family != "build_arch":
        raise ValueError("border_material is supported only for build_arch")
    if any(value != material for value in (base_material, pillar_material, cap_material)) \
            and family != "build_pedestal":
        raise ValueError("base/pillar/cap materials are supported only for build_pedestal")
    if family in {"build_t_mound", "build_l_mound", "build_u_mound", "build_cross_mound"}:
        material = "mcl_core:dirt"
    used_material = material if operation in {"place", "mixed"} else None
    source_material = material if layout == "wall_opening" else "mcl_core:stone"
    dims = f"{shape[0]}x{shape[1]}x{shape[2]}"
    material_slug = material.split(":")[-1]
    if family == "build_step_pyramid":
        material_part = ("-".join(value.split(":")[-1] for value in layer_materials)
                         if layer_materials else material_slug)
        task_id = f"{family}_{variant}_{dims}_{material_part}"
    elif family == "build_arch":
        task_id = f"{family}_{dims}_{material_slug}-border-{border_material.split(':')[-1]}"
    elif family == "build_pedestal":
        task_id = (f"{family}_{dims}_base-{base_material.split(':')[-1]}"
                   f"-pillar-{pillar_material.split(':')[-1]}-cap-{cap_material.split(':')[-1]}")
    elif layer_materials:
        layer_slug = "-".join(value.split(":")[-1] for value in layer_materials)
        task_id = f"{family}_{dims}_layers_{layer_slug}"
    else:
        task_id = f"{family}_{dims}" + (f"_{material_slug}" if operation in {"place", "mixed"} else "")
    context_nodes: tuple[tuple[tuple[int, int, int], str], ...] = ()
    if family == "build_staircase":
        components = _staircase_components(shape[0], shape[1], shape[2], material)
    elif family == "dig_then_fill":
        components = _dig_then_fill_components(
            family, "rect", *shape, material, layer_materials
        )
    elif family in SHAPED_FILL_FAMILIES:
        components = _dig_then_fill_components(
            family, SHAPED_FILL_FAMILIES[family], *shape, material, layer_materials
        )
    elif family == "dig_then_fill_inverted_pyramid":
        components = _dig_then_fill_components(
            family, "inverted_pyramid", *shape, material, layer_materials
        )
    elif family == "build_then_open_doorway":
        components = _build_then_open_components(shape[0], shape[1], material)
    elif family in {"dig_pit", "dig_wide_trench"}:
        components = _dig_rect_components(family, *shape)
    elif family in SHAPED_DIG_FAMILIES:
        shape_name = SHAPED_DIG_FAMILIES[family]
        layers = _shaped_layers(shape_name, *shape)
        en_shape, zh_shape = SHAPE_NAMES[shape_name]
        components = _dig_column_components(
            family, f"{en_shape} pit", f"{zh_shape}坑", layers
        )
    elif family == "dig_inverted_pyramid":
        components = _dig_layer_components(
            family, "inverted pyramid pit", "倒金字塔坑",
            _inverted_pyramid_layers(*shape),
        )
    elif family == "open_window":
        components = _window_components(shape[0], shape[1])
    elif family == "build_cuboid":
        components = _solid_cuboid_components(
            shape[0], shape[1], shape[2], material, layer_materials
        )
    elif family == "build_step_pyramid":
        components = _step_pyramid_components(
            shape[0], shape[1], shape[2], material, variant, layer_materials
        )
    elif family == "build_gable_roof":
        components = _gable_roof_components(
            shape[0], shape[1], shape[2], material, layer_materials
        )
    elif family == "build_arch":
        components = _arch_components(
            shape[0], shape[1], shape[2], material, border_material
        )
    elif family == "build_pedestal":
        components = _pedestal_components(
            shape[0], shape[1], shape[2], base_material, pillar_material, cap_material
        )
    elif family == "build_hollow_box":
        components = _hollow_box_components(shape[0], shape[1], shape[2], material)
    elif family == "build_rectangular_frame":
        components = _rectangular_frame_components(*shape, material)
    elif family in {"build_t_mound", "build_l_mound", "build_u_mound", "build_cross_mound"}:
        components = _mound_components(family, *shape)
    else:
        components = ()
    excavation_families = {
        "dig_pit", "dig_inverted_pyramid", "dig_then_fill",
        "dig_then_fill_inverted_pyramid", *SHAPED_DIG_FAMILIES, *SHAPED_FILL_FAMILIES,
    }
    if family in excavation_families:
        x0 = -(shape[0] // 2)
        context_nodes = tuple(
            ((x0 + x, -shape[1], z), "mcl_core:stone")
            for x in range(shape[0]) for z in range(shape[2])
        )
    if family in {"dig_then_fill", "dig_then_fill_inverted_pyramid", *SHAPED_FILL_FAMILIES} \
            and layer_materials:
        texts = _layered_fill_texts(family, *shape, layer_materials)
    elif family == "build_cuboid" and layer_materials:
        texts = _layered_cuboid_texts(*shape, layer_materials)
    elif family in {"build_step_pyramid", "build_gable_roof", "build_arch", "build_pedestal"}:
        texts = _special_structure_texts(
            family, *shape, material, variant=variant, layer_materials=layer_materials,
            border_material=border_material, base_material=base_material,
            pillar_material=pillar_material, cap_material=cap_material,
        )
    else:
        texts = _texts(family, *shape, material)
    entry = CATALOG[family]
    return TaskSpec(
        task_id=task_id,
        family=family,
        text=texts,
        operation=operation,
        shape=shape,
        layout=layout,
        material=used_material,
        source_material=source_material,
        components=components,
        context_nodes=context_nodes,
        category=entry.category,
        maturity=entry.maturity,
        requirements=entry.requirements,
        spawn_distance=None,
    )


def sample_task(rng: random.Random, families: tuple[str, ...] | None = None) -> TaskSpec:
    family = rng.choice(families or tuple(FAMILY_DEFAULTS))
    material = rng.choice(tuple(MATERIALS))
    if family in {"dig_line", "place_line", "repair_wall"}:
        return make_task(family, width=rng.randint(2, 5), material=material)
    if family in {"dig_hole", "build_floor", "fill_hole"}:
        return make_task(family, width=rng.randint(2, 4), depth=rng.randint(2, 4), material=material)
    if family == "dig_trench":
        return make_task(family, depth=rng.randint(3, 6), material=material)
    if family == "dig_pit":
        return make_task(family, width=rng.randint(2, 3), height=rng.randint(1, 2),
                         depth=rng.randint(2, 3), material=material)
    if family == "dig_wide_trench":
        return make_task(family, width=rng.randint(2, 3), height=1,
                         depth=rng.randint(4, 6), material=material)
    if family in SHAPED_DIG_FAMILIES:
        side = rng.choice((3, 5))
        return make_task(
            family, width=side, height=rng.randint(1, 2), depth=side, material=material
        )
    if family == "dig_inverted_pyramid":
        height = rng.choice((2, 3))
        side = 2 * height - 1
        return make_task(family, width=side, height=height, depth=side, material=material)
    if family == "build_wall":
        return make_task(family, width=rng.randint(3, 6), height=rng.randint(2, 3), material=material)
    if family == "build_column":
        return make_task(family, height=rng.randint(2, 5), material=material)
    if family == "open_doorway":
        return make_task(family, width=rng.randint(1, 2), height=2, material=material)
    if family == "open_window":
        return make_task(family, width=rng.randint(1, 3), height=rng.randint(1, 2),
                         depth=1, material=material)
    if family == "dig_then_fill":
        height = rng.randint(1, 2)
        layers = tuple(rng.choice(tuple(MATERIALS)) for _ in range(height))
        return make_task(family, width=rng.randint(2, 3), height=height,
                         depth=rng.randint(2, 3), material=material, layer_materials=layers)
    if family in SHAPED_FILL_FAMILIES:
        height = rng.randint(1, 2)
        layers = tuple(rng.choice(tuple(MATERIALS)) for _ in range(height))
        return make_task(
            family, width=3, height=height, depth=3, material=material,
            layer_materials=layers,
        )
    if family == "dig_then_fill_inverted_pyramid":
        layers = tuple(rng.choice(tuple(MATERIALS)) for _ in range(2))
        return make_task(
            family, width=3, height=2, depth=3, material=material,
            layer_materials=layers,
        )
    if family == "build_then_open_doorway":
        return make_task(family, width=rng.choice((3, 5)), height=rng.randint(2, 3),
                         depth=1, material=material)
    if family == "build_staircase":
        depth = rng.randint(2, 3)
        return make_task(family, width=rng.randint(2, 3), height=2, depth=depth, material=material)
    if family == "build_cuboid":
        return make_task(family, width=rng.randint(2, 4), height=rng.randint(1, 3),
                         depth=rng.randint(2, 3), material=material)
    if family == "build_hollow_box":
        return make_task(family, width=rng.randint(3, 4), height=2,
                         depth=rng.randint(3, 4), material=material)
    if family == "build_rectangular_frame":
        shapes = tuple(
            (width, height, depth)
            for width in range(3, 6)
            for height in range(1, 4)
            for depth in range(3, 6)
            if (2 * width + 2 * depth - 4) * height <= 32
        )
        width, height, depth = rng.choice(shapes)
        return make_task(
            family, width=width, height=height, depth=depth, material=material
        )
    if family == "build_step_pyramid":
        variant = rng.choice(("solid", "truncated", "hollow"))
        height = rng.randint(2, 3)
        side = 2 * height + (1 if variant == "truncated" else -1)
        layer_materials = tuple(rng.choice(tuple(MATERIALS)) for _ in range(height))
        return make_task(family, width=side, height=height, depth=side, material=material,
                         variant=variant, layer_materials=layer_materials)
    if family == "build_gable_roof":
        height = rng.randint(2, 3)
        width = 2 * height - 1
        layer_materials = tuple(rng.choice(tuple(MATERIALS)) for _ in range(height))
        return make_task(family, width=width, height=height, depth=rng.randint(2, 3),
                         material=material, layer_materials=layer_materials)
    if family == "build_arch":
        return make_task(family, width=rng.choice((3, 5)), height=rng.randint(2, 3),
                         depth=rng.randint(1, 2), material=material,
                         border_material=rng.choice(tuple(MATERIALS)))
    if family == "build_pedestal":
        return make_task(family, width=rng.choice((3, 5)), height=3,
                         depth=rng.choice((1, 3)), material=material,
                         base_material=rng.choice(tuple(MATERIALS)),
                         pillar_material=rng.choice(tuple(MATERIALS)),
                         cap_material=rng.choice(tuple(MATERIALS)))
    if family in {"build_t_mound", "build_l_mound", "build_u_mound", "build_cross_mound"}:
        side = rng.choice((3, 5))
        return make_task(
            family, width=side, height=rng.randint(1, 3), depth=side,
            material="mcl_core:dirt",
        )
    if family in CATALOG:
        return make_task(family, material=material)
    raise AssertionError(f"Unhandled family {family}")


def task_from_dict(value: dict) -> TaskSpec:
    components = tuple(ComponentSpec(
        component_id=item["component_id"],
        text=tuple(item.get("text_variants") or (item["component_text"],)),
        offsets=tuple(tuple(int(axis) for axis in offset) for offset in item["target_offsets"]),
        material=item.get("material"),
        operation=item.get("operation"),
        target_actor_slots=tuple(int(slot) for slot in item.get("target_actor_slots") or ()),
    ) for item in value.get("components") or ())
    context_nodes = tuple(
        (tuple(int(axis) for axis in item["offset"]), item["node"])
        for item in value.get("initial_nodes") or ()
    )
    entry = CATALOG.get(value["family"])
    return TaskSpec(
        task_id=value["task_id"],
        family=value["family"],
        text=tuple(value["text_variants"]),
        operation=value["operation"],
        shape=tuple(int(item) for item in value["shape"]),
        layout=value["layout"],
        material=value.get("material"),
        source_material=value.get("source_material") or "mcl_core:stone",
        components=components,
        context_nodes=context_nodes,
        category=value.get("category") or (entry.category if entry else "unspecified"),
        maturity=value.get("maturity") or (entry.maturity if entry else "stable"),
        requirements=tuple(value.get("requirements") or (entry.requirements if entry else ())),
        spawn_distance=int(value["spawn_distance"]) if value.get("spawn_distance") is not None else None,
        annotation_schema_version=value.get("annotation_schema_version") or "legacy",
    )


TASKS = {
    "build_wall_5x2": replace(make_task("build_wall", width=5, height=2), task_id="build_wall_5x2"),
    "dig_hole_2x2": replace(make_task("dig_hole", width=2, depth=2), task_id="dig_hole_2x2"),
    "dig_trench_1x5": replace(make_task("dig_trench", depth=5), task_id="dig_trench_1x5"),
}


def get_task(task_id: str) -> TaskSpec:
    try:
        return TASKS[task_id]
    except KeyError as exc:
        raise ValueError(f"Unknown preset {task_id!r}; choose from {sorted(TASKS)}") from exc
