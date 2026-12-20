from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .types import BotSnapshot, Vec3


class Goal(Protocol):
    def target(self, snapshot: BotSnapshot) -> Vec3 | None: ...
    def reached(self, snapshot: BotSnapshot) -> bool: ...


@dataclass(frozen=True, slots=True)
class GoalNear:
    position: Vec3
    radius: float = 1.25
    vertical_tolerance: float | None = None

    def target(self, snapshot: BotSnapshot) -> Vec3:
        return self.position

    def reached(self, snapshot: BotSnapshot) -> bool:
        return (snapshot.position.horizontal_distance(self.position) <= self.radius
                and (self.vertical_tolerance is None
                     or abs(snapshot.position.y-self.position.y) <= self.vertical_tolerance))


@dataclass(frozen=True, slots=True)
class GoalBlock:
    block_position: tuple[int, int, int]
    radius: float = 0.8

    def target(self, snapshot: BotSnapshot) -> Vec3:
        x, y, z = self.block_position
        return Vec3(x + 0.5, y, z + 0.5)

    def reached(self, snapshot: BotSnapshot) -> bool:
        return snapshot.position.horizontal_distance(self.target(snapshot)) <= self.radius


@dataclass(frozen=True, slots=True)
class GoalFollow:
    entity_id: str
    radius: float = 2.5

    def target(self, snapshot: BotSnapshot) -> Vec3 | None:
        entity = snapshot.entity(self.entity_id)
        return entity.position if entity is not None and entity.alive else None

    def reached(self, snapshot: BotSnapshot) -> bool:
        target = self.target(snapshot)
        return target is not None and snapshot.position.horizontal_distance(target) <= self.radius


@dataclass(frozen=True, slots=True)
class GoalFlee:
    entity_id: str
    radius: float = 8.0

    def target(self, snapshot: BotSnapshot) -> None:
        return None

    def reached(self, snapshot: BotSnapshot) -> bool:
        entity = snapshot.entity(self.entity_id)
        return entity is None or snapshot.position.horizontal_distance(entity.position) >= self.radius
