from __future__ import annotations

import json
import os
from pathlib import Path

from .mts import read_mts


VILLAGE_TITLES_ZH = {
    "belltower": "钟楼",
    "blacksmith": "铁匠铺",
    "butcher": "屠夫屋",
    "church": "教堂",
    "farm": "农田",
    "lamp": "路灯",
    "large_house": "大房子",
    "library": "图书馆",
    "medium_house": "中型房子",
    "small_house": "小房子",
    "tavern": "酒馆",
    "well": "水井",
}


def default_village_schematic_dir() -> Path:
    root = Path(os.environ.get("CRAFTIUM_BACKEND_ROOT", "craftium_backend"))
    fixed_candidates = [
        root / "craftium-envs" / "openworld-dataset" / "games" / "VoxeLibre" / "mods" / "MAPGEN" / "mcl_villages" / "schematics",
        root / "craftium-envs" / "openworld-creative" / "games" / "VoxeLibre" / "mods" / "MAPGEN" / "mcl_villages" / "schematics",
    ]
    for path in fixed_candidates:
        if path.exists():
            return path
    candidates = sorted(root.glob("**/games/VoxeLibre/mods/MAPGEN/mcl_villages/schematics"))
    if not candidates:
        raise FileNotFoundError("Could not find mcl_villages/schematics under Craftium backend")
    return sorted(candidates, key=str)[0]


def index_village_schematics(schematic_dir: Path | None = None) -> list[dict]:
    directory = schematic_dir or default_village_schematic_dir()
    records = []
    for path in sorted(directory.glob("*.mts")):
        schematic = read_mts(path)
        name = path.stem
        material_counts = schematic.material_counts
        bbox = schematic.bbox
        records.append({
            "name": name,
            "title_zh": VILLAGE_TITLES_ZH.get(name, name),
            "path": str(path),
            "size": list(schematic.size),
            "volume": schematic.size[0] * schematic.size[1] * schematic.size[2],
            "non_air_count": sum(material_counts.values()),
            "material_count": len(material_counts),
            "bbox": [list(bbox[0]), list(bbox[1])] if bbox else None,
            "top_materials": material_counts.most_common(12),
            "suggested_use": suggest_use(name, sum(material_counts.values()), schematic.size),
        })
    return records


def suggest_use(name: str, non_air_count: int, size: tuple[int, int, int]) -> str:
    if name in {"lamp", "well", "farm"}:
        return "Complete semantic structure; directly usable as a build task candidate"
    if non_air_count <= 60:
        return "Suitable for full-structure construction"
    if name in {"small_house", "medium_house", "large_house"}:
        return "Preserve house semantics; extract cohesive sub-tasks (facade, porch, or roof)"
    return "Extract semantically coherent sub-tasks rather than arbitrary fragments"


def write_village_source_index(output_dir: Path, schematic_dir: Path | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = index_village_schematics(schematic_dir)
    jsonl = output_dir / "mcl_villages_schematic_index.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    markdown = output_dir / "mcl_villages_schematic_index.md"
    lines = [
        "# mcl_villages Schematic Index",
        "",
        "Structures indexed from VoxeLibre `mcl_villages/schematics/*.mts` for grounded architectural blueprints.",
        "",
        "| Structure | Label (zh) | Size | Non-air blocks | Materials | Suggested use | Top blocks |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for record in records:
        materials = ", ".join(f"{name}({count})" for name, count in record["top_materials"][:6])
        lines.append(
            f"| `{record['name']}` | {record['title_zh']} | {record['size']} | "
            f"{record['non_air_count']} | {record['material_count']} | "
            f"{record['suggested_use']} | {materials} |"
        )
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"records": len(records), "jsonl": str(jsonl), "markdown": str(markdown)}
