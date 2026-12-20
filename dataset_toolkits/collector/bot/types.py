from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True, slots=True)
class Vec3:
    """Small immutable Minetest-coordinate vector (x, y/up, z)."""

    x: float
    y: float
    z: float

    @classmethod
    def from_value(cls, value: Any) -> "Vec3":
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(float(value["x"]), float(value["y"]), float(value["z"]))
        array = np.asarray(value, dtype=float)
        if array.shape != (3,):
            raise ValueError(f"expected a three-vector, got {array.shape}")
        return cls(*(float(item) for item in array))

    def array(self) -> np.ndarray:
        return np.asarray((self.x, self.y, self.z), dtype=np.float64)

    def block(self) -> tuple[int, int, int]:
        return tuple(int(np.floor(item)) for item in (self.x, self.y, self.z))

    def distance(self, other: "Vec3") -> float:
        return float(np.linalg.norm(self.array() - other.array()))

    def horizontal_distance(self, other: "Vec3") -> float:
        return float(np.linalg.norm(self.array()[[0, 2]] - other.array()[[0, 2]]))


class EntityKind(str, Enum):
    PLAYER = "player"
    NPC = "npc"
    MOB = "mob"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class EntityState:
    entity_id: str
    kind: EntityKind
    position: Vec3
    velocity: Vec3 = Vec3(0.0, 0.0, 0.0)
    health: float | None = None
    alive: bool = True
    visible: bool | None = None
    team: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "EntityState":
        raw_kind = str(record.get("kind") or record.get("type") or "unknown")
        try:
            kind = EntityKind(raw_kind)
        except ValueError:
            kind = EntityKind.UNKNOWN
        health = record.get("health", record.get("hp"))
        return cls(
            entity_id=str(record.get("id") or record.get("entity_id") or record.get("name")),
            kind=kind,
            position=Vec3.from_value(record["position"]),
            velocity=Vec3.from_value(record.get("velocity", (0.0, 0.0, 0.0))),
            health=None if health is None else float(health),
            alive=bool(record.get("alive", health is None or float(health) > 0)),
            visible=record.get("visible"),
            team=record.get("team"),
            metadata=dict(record),
        )


def _agent_value(info: Mapping[str, Any], key: str, index: int, default: Any) -> Any:
    value = info.get(key)
    if value is None:
        return default
    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    if index >= len(array):
        return default
    return array[index]


@dataclass(frozen=True, slots=True)
class BotSnapshot:
    """Decision-time state exposed to every skill and behavior."""

    agent_index: int
    step: int
    position: Vec3
    velocity: Vec3
    camera_position: Vec3
    camera_direction: Vec3
    yaw: float
    pitch: float
    health: float | None
    selected_slot: int
    entities: tuple[EntityState, ...]
    task_state: Mapping[str, Any]
    info: Mapping[str, Any]

    @classmethod
    def from_runtime(
        cls,
        agent_index: int,
        step: int,
        task_state: Mapping[str, Any],
        info: Mapping[str, Any],
        *,
        selected_slot: int = 0,
    ) -> "BotSnapshot":
        agent_record = (task_state.get("agents") or {}).get(f"agent{agent_index}") or {}
        position = _agent_value(info, "player_pos", agent_index, agent_record.get("player_pos", (0, 0, 0)))
        entity_records = task_state.get("entities") or task_state.get("npcs") or ()
        entities = tuple(
            EntityState.from_record(record)
            for record in entity_records
            if isinstance(record, Mapping) and record.get("position") is not None
        )
        own_entity = next(
            (record for record in entity_records if record.get("id") == f"agent{agent_index}"),
            None,
        )
        health = _agent_value(
            info, "player_health", agent_index,
            agent_record.get("health", (own_entity or {}).get("health", (own_entity or {}).get("hp"))),
        )
        return cls(
            agent_index=agent_index,
            step=step,
            position=Vec3.from_value(position),
            velocity=Vec3.from_value(_agent_value(info, "player_vel", agent_index, (0, 0, 0))),
            camera_position=Vec3.from_value(_agent_value(info, "cam_pos", agent_index, position)),
            camera_direction=Vec3.from_value(_agent_value(info, "cam_dir", agent_index, (0, 0, 1))),
            yaw=float(_agent_value(info, "player_yaw", agent_index, 0.0)),
            pitch=float(_agent_value(info, "player_pitch", agent_index, 0.0)),
            health=None if health is None else float(health),
            selected_slot=int(selected_slot),
            entities=entities,
            task_state=task_state,
            info={
                **info,
                **({"navigation_passable_ids": task_state["navigation_passable_ids"]}
                   if "navigation_passable_ids" in task_state else {}),
                **({"navigation_support_ids": task_state["navigation_support_ids"]}
                   if "navigation_support_ids" in task_state else {}),
                **({"iron_shovel_diggable_ids": task_state["iron_shovel_diggable_ids"]}
                   if "iron_shovel_diggable_ids" in task_state else {}),
            },
        )

    def entity(self, entity_id: str) -> EntityState | None:
        return next((value for value in self.entities if value.entity_id == entity_id), None)

    def nearby_entities(self, radius: float, *, alive_only: bool = True) -> tuple[EntityState, ...]:
        return tuple(
            entity for entity in self.entities
            if (entity.alive or not alive_only) and self.position.distance(entity.position) <= radius
        )
