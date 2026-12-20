from __future__ import annotations

import json
import random
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

from .mts import MtsNode, read_mts
from .planning import PLAN_SCHEMA
from .village_sources import VILLAGE_TITLES_ZH, default_village_schematic_dir


PALETTE = {
    "mcl_core:cobble",
    "mcl_core:wood",
    "mcl_core:tree",
    "mcl_core:glass",
    "mcl_core:brick_block",
    "mcl_core:stonebrick",
    "mcl_core:dirt",
    "mcl_ocean:sea_lantern",
}

MATERIAL_ZH = {
    "mcl_core:cobble": "圆石",
    "mcl_core:wood": "木板",
    "mcl_core:tree": "原木",
    "mcl_core:glass": "玻璃",
    "mcl_core:brick_block": "红砖",
    "mcl_core:stonebrick": "石砖",
    "mcl_core:dirt": "泥土",
    "mcl_ocean:sea_lantern": "灯",
}


def map_material(name: str) -> str | None:
    if name in {"air", "ignore"}:
        return None
    if name == "mcl_core:tree":
        return "mcl_core:wood"
    if name in PALETTE:
        return name
    if "dirt" in name or "grass" in name or "soil" in name or "wheat" in name or "carrot" in name or "potato" in name:
        return "mcl_core:dirt"
    if "pane" in name or "glass" in name:
        return "mcl_core:glass"
    if "fence" in name:
        return "mcl_core:wood"
    if "sea_lantern" in name or "torch" in name or "lantern" in name or "lava" in name or "water" in name:
        return "mcl_ocean:sea_lantern"
    if "brick_block" in name or "brick" in name and "stonebrick" not in name:
        return "mcl_core:brick_block"
    if "stonebrick" in name or "slab_stone" in name or "stair_stone" in name or "wall" in name:
        return "mcl_core:stonebrick"
    if "cobble" in name:
        return "mcl_core:cobble"
    if any(token in name for token in (
        "wood", "slab_wood", "stair_wood", "trapdoor", "door", "bookshelf", "chest",
        "barrel", "crafting", "loom", "bed", "itemframe", "smoker", "composter",
        "pressure_plate",
    )):
        return "mcl_core:wood"
    if "tree" in name or "log" in name:
        return "mcl_core:wood"
    return None


ANCHOR_KEYWORDS = {
    "door": ("door", "门"),
    "window": ("pane", "窗"),
    "glass": ("glass", "窗"),
    "lamp": ("lantern", "灯"),
    "torch": ("torch", "灯"),
    "water": ("water", "水"),
    "lava": ("lava", "炉火"),
    "bell": ("bell", "钟"),
    "bookshelf": ("bookshelf", "书架"),
    "chest": ("chest", "箱子"),
    "barrel": ("barrel", "货架"),
    "fence": ("fence", "栅栏"),
    "smoker": ("smoker", "炉台"),
    "crafting": ("crafting", "工作台"),
}


TITLE_HINTS = {
    "belltower": "钟楼局部",
    "blacksmith": "铁匠炉台",
    "butcher": "屠夫屋正面",
    "church": "教堂正面",
    "farm": "农田围栏",
    "lamp": "村庄路灯",
    "large_house": "大房子局部",
    "library": "图书馆正面",
    "medium_house": "中型小屋正面",
    "small_house": "小屋正面",
    "tavern": "酒馆正面",
    "well": "水井上半部",
}


@dataclass(frozen=True)
class Candidate:
    source: str
    title_zh: str
    bbox: tuple[tuple[int, int, int], tuple[int, int, int]]
    nodes: tuple[MtsNode, ...]
    mapped_counts: Counter[str]
    original_counts: Counter[str]
    anchors: tuple[str, ...]
    score: float
    reasons: tuple[str, ...]


def node_key(node: MtsNode) -> tuple[int, int, int]:
    return node.x, node.y, node.z


def in_box(node: MtsNode, box: tuple[int, int, int, int, int, int]) -> bool:
    x0, x1, y0, y1, z0, z1 = box
    return x0 <= node.x <= x1 and y0 <= node.y <= y1 and z0 <= node.z <= z1


def box_from_nodes(nodes: list[MtsNode]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (
        (min(node.x for node in nodes), min(node.y for node in nodes), min(node.z for node in nodes)),
        (max(node.x for node in nodes), max(node.y for node in nodes), max(node.z for node in nodes)),
    )


def normalized_nodes(nodes: list[MtsNode]) -> tuple[dict, ...]:
    bbox = box_from_nodes(nodes)
    min_x, min_y, min_z = bbox[0]
    values = []
    for node in sorted(nodes, key=lambda item: (item.y, item.z, item.x, item.name)):
        material = map_material(node.name)
        if material is None:
            continue
        values.append({
            "offset": [node.x - min_x, node.y - min_y + 1, node.z - min_z],
            "source_node": node.name,
            "material": material,
        })
    return tuple(values)


def anchor_labels(nodes: list[MtsNode]) -> tuple[str, ...]:
    labels = []
    for label, (keyword, zh) in ANCHOR_KEYWORDS.items():
        if any(keyword in node.name for node in nodes):
            labels.append(zh)
    return tuple(labels)


def connected_ratio(nodes: list[MtsNode]) -> float:
    coords = {node_key(node) for node in nodes if map_material(node.name)}
    if not coords:
        return 0.0
    seen = set()
    best = 0
    for coord in coords:
        if coord in seen:
            continue
        queue = deque([coord])
        seen.add(coord)
        size = 0
        while queue:
            x, y, z = queue.popleft()
            size += 1
            for delta in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                nxt = (x + delta[0], y + delta[1], z + delta[2])
                if nxt in coords and nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        best = max(best, size)
    return best / len(coords)


def trim_ground_pad(source: str, nodes: list[MtsNode]) -> list[MtsNode]:
    mapped = [node for node in nodes if map_material(node.name)]
    if source == "farm" or len(mapped) < 8:
        return mapped
    min_y = min(node.y for node in mapped)
    bottom = [node for node in mapped if node.y == min_y]
    dirt_bottom = [node for node in bottom if map_material(node.name) == "mcl_core:dirt"]
    if len(dirt_bottom) < 4:
        return mapped
    if len(dirt_bottom) / len(bottom) < 0.55:
        return mapped
    trimmed = [
        node for node in mapped
        if not (node.y == min_y and map_material(node.name) == "mcl_core:dirt")
    ]
    return trimmed if len(trimmed) >= 8 else mapped


def score_candidate(source: str, nodes: list[MtsNode], max_blocks: int) -> tuple[float, tuple[str, ...]]:
    mapped = [node for node in nodes if map_material(node.name)]
    mapped_count = len(mapped)
    if mapped_count < 8 or mapped_count > max_blocks:
        return -1.0, ()
    mapped_counts = Counter(map_material(node.name) for node in mapped)
    original_counts = Counter(node.name for node in mapped)
    bbox = box_from_nodes(mapped)
    sx = bbox[1][0] - bbox[0][0] + 1
    sy = bbox[1][1] - bbox[0][1] + 1
    sz = bbox[1][2] - bbox[0][2] + 1
    dirt_ratio = mapped_counts["mcl_core:dirt"] / mapped_count
    anchor_count = len(anchor_labels(mapped))
    diversity = len(mapped_counts)
    connected = connected_ratio(mapped)
    reasons = []
    score = 0.0
    score += min(mapped_count, 32) * 0.45
    score += diversity * 4.0
    score += anchor_count * 5.0
    score += connected * 12.0
    if 2 <= sy <= 5:
        score += 6.0
        reasons.append("高度适中")
    if sz <= 3:
        score += 5.0
        reasons.append("浅深度，适合第一人称正面建造")
    if sx >= 3:
        score += 3.0
    if dirt_ratio > 0.25:
        score -= 12.0
    if dirt_ratio > 0.4:
        score -= 30.0
    if connected < 0.65:
        score -= 10.0
    if anchor_count:
        reasons.append("包含语义锚点：" + "、".join(anchor_labels(mapped)))
    if diversity >= 3:
        reasons.append("材料多样")
    if any("door" in name for name in original_counts):
        reasons.append("有门，适合房屋/店铺正面")
    if any("pane" in name or "glass" in name for name in original_counts):
        reasons.append("有窗，结构可读性较好")
    if source in {"lamp", "belltower"} and mapped_count <= max_blocks:
        score += 10.0
        reasons.append("完整小结构")
    return score, tuple(reasons)


def candidate_title(source: str, anchors: tuple[str, ...]) -> str:
    base = TITLE_HINTS.get(source, VILLAGE_TITLES_ZH.get(source, source))
    if "水" in anchors and "well" in source:
        return "水井井沿"
    if "炉火" in anchors:
        return "铁匠炉台"
    if "书架" in anchors:
        return "图书馆书架墙"
    if "窗" in anchors and source in {"small_house", "medium_house", "large_house", "library", "tavern", "butcher", "church"}:
        return base
    return base


def generate_boxes(size: tuple[int, int, int]) -> list[tuple[int, int, int, int, int, int]]:
    sx, sy, sz = size
    boxes = []
    shapes = [(3, 3, 1), (5, 3, 1), (7, 3, 1), (5, 4, 1), (7, 4, 1),
              (3, 4, 2), (5, 4, 2), (7, 4, 2), (5, 5, 2), (5, 4, 3)]
    for wx, wy, wz in shapes:
        if wx > sx or wy > sy or wz > sz:
            continue
        for x0 in range(0, sx - wx + 1):
            for y0 in range(0, sy - wy + 1):
                for z0 in range(0, sz - wz + 1):
                    boxes.append((x0, x0 + wx - 1, y0, y0 + wy - 1, z0, z0 + wz - 1))
    return boxes


def extract_source_blueprints(
    schematic_dir: Path | None = None,
    *,
    max_blocks: int = 50,
    limit: int = 80,
    per_source_limit: int = 12,
) -> list[dict]:
    directory = schematic_dir or default_village_schematic_dir()
    candidates: list[Candidate] = []
    for path in sorted(directory.glob("*.mts")):
        schematic = read_mts(path)
        source = path.stem
        non_air = list(schematic.non_air_nodes)
        candidate_sets: list[list[MtsNode]] = []
        mapped_full = [node for node in non_air if map_material(node.name)]
        if 8 <= len(mapped_full) <= max_blocks:
            candidate_sets.append(mapped_full)
        for box in generate_boxes(schematic.size):
            nodes = [node for node in non_air if in_box(node, box)]
            if nodes:
                candidate_sets.append(nodes)
        seen: set[tuple[tuple[int, int, int], ...]] = set()
        for nodes in candidate_sets:
            mapped = trim_ground_pad(source, nodes)
            if not mapped:
                continue
            signature = tuple(sorted(node_key(node) for node in mapped))
            if signature in seen:
                continue
            seen.add(signature)
            score, reasons = score_candidate(source, mapped, max_blocks)
            if score < 22.0:
                continue
            anchors = anchor_labels(mapped)
            candidates.append(Candidate(
                source=source,
                title_zh=candidate_title(source, anchors),
                bbox=box_from_nodes(mapped),
                nodes=tuple(mapped),
                mapped_counts=Counter(map_material(node.name) for node in mapped),
                original_counts=Counter(node.name for node in mapped),
                anchors=anchors,
                score=score,
                reasons=reasons,
            ))
    candidates.sort(key=lambda item: (
        -item.score,
        item.source,
        item.bbox,
    ))
    selected = []
    source_counts: Counter[str] = Counter()
    for candidate in candidates:
        if source_counts[candidate.source] >= per_source_limit:
            continue
        selected.append(candidate)
        source_counts[candidate.source] += 1
        if len(selected) >= limit:
            break
    records = []
    for index, candidate in enumerate(selected):
        values = normalized_nodes(list(candidate.nodes))
        bbox = candidate.bbox
        records.append({
            "candidate_id": f"source_{index:03d}_{candidate.source}",
            "source": candidate.source,
            "title_zh": candidate.title_zh,
            "task_text_zh": f"建一个{candidate.title_zh}。",
            "source_title_zh": VILLAGE_TITLES_ZH.get(candidate.source, candidate.source),
            "bbox": [list(bbox[0]), list(bbox[1])],
            "shape": [bbox[1][0] - bbox[0][0] + 1, bbox[1][1] - bbox[0][1] + 1, bbox[1][2] - bbox[0][2] + 1],
            "block_count": len(values),
            "score": round(candidate.score, 3),
            "anchors": list(candidate.anchors),
            "reasons": list(candidate.reasons),
            "mapped_materials": candidate.mapped_counts.most_common(),
            "source_materials": candidate.original_counts.most_common(12),
            "blocks": list(values),
        })
    return records


def write_source_blueprints(
    output_dir: Path,
    schematic_dir: Path | None = None,
    *,
    max_blocks: int = 50,
    limit: int = 80,
    per_source_limit: int = 12,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = extract_source_blueprints(
        schematic_dir, max_blocks=max_blocks, limit=limit, per_source_limit=per_source_limit)
    jsonl = output_dir / "source_blueprint_candidates.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    markdown = output_dir / "source_blueprint_candidates.md"
    lines = [
        "# 真实结构局部候选",
        "",
        f"筛选条件：映射到固定 9 槽材料；方块数 <= {max_blocks}；优先语义锚点、材料多样、浅深度、连通结构。",
        "",
        "| id | 目标文本 | 来源 | shape | blocks | score | 材料 | 筛选理由 |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for record in records:
        materials = ", ".join(f"{name.split(':')[-1]}({count})" for name, count in record["mapped_materials"][:5])
        reasons = "；".join(record["reasons"][:4])
        lines.append(
            f"| `{record['candidate_id']}` | {record['task_text_zh']} | {record['source']} | "
            f"{record['shape']} | {record['block_count']} | {record['score']} | {materials} | {reasons} |"
        )
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"records": len(records), "jsonl": str(jsonl), "markdown": str(markdown)}


def _centered_offset(offset: list[int], shape: list[int]) -> tuple[int, int, int]:
    return offset[0] - shape[0] // 2, offset[1], offset[2]


def _component_text(title: str, material: str, y: int) -> str:
    return f"继续搭建{title}第{y}层的{MATERIAL_ZH.get(material, material)}方块。"


def _placement_sort_key(block: dict) -> tuple[int, int, int, int, str]:
    x, y, z = block["offset"]
    return int(y), -int(z), abs(int(x)), int(x), str(block["material"])


def _has_constructed_support(block: dict, placed: set[tuple[int, int, int]]) -> bool:
    x, y, z = (int(axis) for axis in block["offset"])
    if y <= 1:
        return True
    for neighbor in ((x, y - 1, z), (x - 1, y, z), (x + 1, y, z), (x, y, z - 1), (x, y, z + 1)):
        if neighbor in placed:
            return True
    return False


def _ordered_source_blocks(blocks: list[dict]) -> list[dict]:
    remaining = sorted(blocks, key=_placement_sort_key)
    placed: set[tuple[int, int, int]] = set()
    ordered: list[dict] = []
    while remaining:
        ready = [block for block in remaining if _has_constructed_support(block, placed)]
        if not ready:
            ready = remaining[:1]
        block = min(ready, key=_placement_sort_key)
        remaining.remove(block)
        ordered.append(block)
        placed.add(tuple(int(axis) for axis in block["offset"]))
    return ordered


def task_from_source_candidate(record: dict, text_index: int = 0) -> dict:
    shape = record["shape"]
    blocks = _ordered_source_blocks([
        {
            "offset": _centered_offset(block["offset"], shape),
            "material": block["material"],
            "source_node": block["source_node"],
        }
        for block in record["blocks"]
    ])
    components = []
    for index, block in enumerate(blocks, 1):
        x, y, z = block["offset"]
        material = block["material"]
        material_name = MATERIAL_ZH.get(material, material)
        components.append({
            "component_id": (
                f"source_step_{index:03d}_y{y}_z{z}_x{x}_"
                f"{material.split(':')[-1].replace('-', '_')}"
            ),
            "component_text": _component_text(record["title_zh"], material, y),
            "text_variants": (
                f"继续搭建{record['title_zh']}第{y}层的{material_name}方块。",
                f"把{record['title_zh']}里的下一个{material_name}方块放好。",
                f"按顺序补上这个{material_name}方块。",
            ),
            "material": material,
            "target_offsets": [list(block["offset"])],
            "target_materials": [material],
            "target_count": 1,
        })
    target_offsets = [offset for component in components for offset in component["target_offsets"]]
    target_materials = [material for component in components for material in component["target_materials"]]
    text_variants = [
        record["task_text_zh"],
        f"在前面建一个{record['title_zh']}。",
        f"用真实村庄结构里的样式搭一个{record['title_zh']}。",
        f"Build a {record['title_zh']} from the source village schematic.",
        f"Construct this source-derived {record['title_zh']}.",
        f"Make a readable {record['title_zh']} in front of me.",
    ]
    spawn_distance = 2 if int(shape[2]) >= 2 else 3
    return {
        "task_id": record["candidate_id"],
        "family": f"source_{record['source']}",
        "task_text": text_variants[text_index % len(text_variants)],
        "text_variants": text_variants,
        "operation": "place",
        "shape": shape,
        "layout": "structure",
        "material": None,
        "source_material": "mcl_core:stone",
        "category": "source_blueprint",
        "maturity": "candidate",
        "requirements": [
            "source_mts",
            f"source:{record['source']}",
            f"candidate:{record['candidate_id']}",
            f"score:{record['score']}",
        ],
        "spawn_distance": spawn_distance,
        "target_count": len(target_offsets),
        "target_offsets": target_offsets,
        "target_materials": target_materials,
        "initial_nodes": [],
        "components": components,
    }


def _group_blocks(blocks: list[dict]) -> dict[tuple[int, str], list[dict]]:
    values: dict[tuple[int, str], list[dict]] = {}
    for block in blocks:
        key = (int(block["offset"][1]), block["material"])
        values.setdefault(key, []).append(block)
    for group in values.values():
        group.sort(key=lambda item: (item["offset"][2], item["offset"][0], item["offset"][1]))
    return values


def _interleave_by_source(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for record in records:
        source = record["source"]
        if source not in groups:
            groups[source] = []
            order.append(source)
        groups[source].append(record)
    values: list[dict] = []
    while any(groups[source] for source in order):
        for source in order:
            if groups[source]:
                values.append(groups[source].pop(0))
    return values


def write_source_blueprint_plan(
    candidates: Path,
    output: Path,
    *,
    seed: int = 0,
    limit: int | None = None,
    min_score: float = 0.0,
    max_build_height: int | None = 4,
    candidate_ids: set[str] | None = None,
) -> dict:
    records = [
        json.loads(line)
        for line in candidates.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    filtered = []
    for record in records:
        if candidate_ids and record["candidate_id"] not in candidate_ids:
            continue
        if float(record["score"]) < min_score:
            continue
        if max_build_height is not None and int(record["shape"][1]) > max_build_height:
            continue
        filtered.append(record)
    selected = filtered if candidate_ids else _interleave_by_source(filtered)
    if limit is not None:
        selected = selected[:limit]
    rng = random.Random(seed)
    entries = []
    for index, record in enumerate(selected):
        text_index = 0
        entries.append({
            "schema_version": PLAN_SCHEMA,
            "episode_index": index,
            "episode_seed": rng.randrange(1, 2**31),
            "text_index": text_index,
            "task": task_from_source_candidate(record, text_index),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {"output": str(output), "count": len(entries), "seed": seed, "max_build_height": max_build_height}
