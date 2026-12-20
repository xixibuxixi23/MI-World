from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

from ..schema import read_json


def _canonical_kind(raw_kind: str) -> str:
    if raw_kind == "human_like" or raw_kind == "player":
        return "player"
    if raw_kind == "mob":
        return "mob"
    if raw_kind == "npc" or raw_kind.startswith("npc_"):
        return "npc"
    if raw_kind == "attachment":
        return "attachment"
    if raw_kind == "object":
        return "object"
    return "unknown"


def _default_team(record: Mapping[str, Any]) -> str | None:
    explicit = record.get("team")
    if explicit is not None:
        return str(explicit)
    signature = " ".join(str(record.get(key) or "") for key in ("kind", "name", "label")).lower()
    if any(token in signature for token in (
        "zombie", "skeleton", "stray", "monster", "hostile",
    )):
        return "hostile"
    if any(token in signature for token in ("villager", "peaceful")):
        return "peaceful"
    if record.get("id", "").startswith("agent"):
        return "player"
    return None


def canonical_entity(record: Mapping[str, Any]) -> dict | None:
    position = record.get("position", record.get("pos"))
    if position is None:
        return None
    raw_kind = str(record.get("kind") or "unknown")
    value = dict(record)
    value.update({
        "id": str(record.get("id") or record.get("entity_id") or record.get("name")),
        "kind": _canonical_kind(raw_kind),
        "raw_kind": raw_kind,
        "position": position,
        "velocity": record.get("velocity") or (0.0, 0.0, 0.0),
        "health": record.get("health", record.get("hp")),
        "alive": bool(record.get("alive", True)),
        "team": _default_team(record),
    })
    value["hostile"] = value["team"] == "hostile"
    return value


def merge_runtime_state(task_state: Mapping[str, Any], entity_state: Mapping[str, Any] | None) -> dict:
    """Merge task progress and the backend's player/NPC state into one snapshot."""
    merged = copy.deepcopy(dict(task_state))
    if not entity_state:
        merged.setdefault("entities", [])
        merged.setdefault("attack_events", [])
        return merged
    records = [
        canonical
        for group in (entity_state.get("players") or (), entity_state.get("entities") or ())
        for source in group
        if isinstance(source, Mapping)
        if (canonical := canonical_entity(source)) is not None
    ]
    merged["entities"] = records
    merged["attack_events"] = list(entity_state.get("attack_events") or ())
    merged["world_time_us"] = entity_state.get("time_us")
    return merged


class RuntimeStateReader:
    def __init__(self, task_state_path: Path, entity_state_path: Path | None = None):
        self.task_state_path = task_state_path
        self.entity_state_path = entity_state_path

    def read(self) -> dict:
        task_state = read_json(self.task_state_path)
        entity_state = None
        if self.entity_state_path is not None and self.entity_state_path.is_file():
            entity_state = read_json(self.entity_state_path)
        return merge_runtime_state(task_state, entity_state)
