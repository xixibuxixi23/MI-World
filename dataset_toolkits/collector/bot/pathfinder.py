from __future__ import annotations

import heapq
from dataclasses import dataclass
from itertools import count
from typing import Any, Callable, Mapping

import numpy as np


BlockPos = tuple[int, int, int]
CONTENT_AIR = 126
CONTENT_IGNORE = 127


@dataclass(frozen=True, slots=True)
class LocalVoxelMap:
    """World-coordinate view of one Craftium local voxel observation.

    Live Craftium exposes node IDs in ``[z, y, x, channel]`` order and an
    integer x/y/z world-coordinate center; ``from_runtime`` normalizes the
    tensor to x/y/z. Runtime node properties identify traversable plants;
    unknown cells, liquids and damaging nodes stay blocked. If no registry
    metadata is available, conservatively treat all non-air nodes as solid.
    """

    nodes: np.ndarray
    center: np.ndarray
    passable_ids: frozenset[int] = frozenset({CONTENT_AIR})
    support_ids: frozenset[int] | None = None

    @classmethod
    def from_runtime(cls, info: Mapping[str, Any], agent_index: int) -> "LocalVoxelMap | None":
        raw, centers = info.get("voxel_obs"), info.get("voxel_obs_center")
        if raw is None or centers is None:
            return None
        values = np.asarray(raw)
        center_values = np.asarray(centers)
        if values.ndim == 5:
            if agent_index >= len(values):
                return None
            values = values[agent_index]
        if center_values.ndim == 2:
            if agent_index >= len(center_values):
                return None
            center_values = center_values[agent_index]
        if values.ndim != 4 or values.shape[-1] < 1 or center_values.shape != (3,):
            return None
        # The live Craftium tensor arrives in Minetest N/U/E order
        # (z, y, x). Bot navigation uses Minetest x/y/z coordinates. The
        # training writer performs a different ENU transform for disk storage;
        # doing this conversion here keeps the online planner in world axes.
        nodes_xyz = values[..., 0].transpose(2, 1, 0)
        return cls(nodes_xyz, center_values.astype(np.int64, copy=False),
                   frozenset({CONTENT_AIR, *info.get("navigation_passable_ids", ())}),
                   (frozenset(info["navigation_support_ids"])
                    if "navigation_support_ids" in info else None))

    def index(self, position: BlockPos) -> tuple[int, int, int] | None:
        radius = np.asarray(self.nodes.shape, dtype=np.int64) // 2
        index = np.rint(np.asarray(position) - self.center).astype(np.int64) + radius
        if np.any(index < 0) or np.any(index >= np.asarray(self.nodes.shape)):
            return None
        return tuple(int(value) for value in index)

    def node_id(self, position: BlockPos) -> int | None:
        index = self.index(position)
        return None if index is None else int(self.nodes[index])

    def is_solid(self, position: BlockPos) -> bool:
        node_id = self.node_id(position)
        return node_id is None or node_id not in self.passable_ids

    def is_support(self, position: BlockPos) -> bool:
        node_id = self.node_id(position)
        if node_id is None or node_id == CONTENT_IGNORE:
            return False
        return (node_id in self.support_ids if self.support_ids is not None
                else node_id not in self.passable_ids)


@dataclass(frozen=True, slots=True)
class PathResult:
    path: tuple[BlockPos, ...]
    visited: int
    cost: float
    reason: str | None = None

    @property
    def found(self) -> bool:
        return bool(self.path)


class AStarPathfinder:
    """Bounded voxel pathfinder with one-block step-up/drop movement.

    The caller supplies `is_solid`, so the planner is independent of the
    Craftium observation transport and can later consume fused or local maps.
    A node denotes the block occupied by the player's feet.
    """

    def __init__(
        self,
        is_solid: Callable[[BlockPos], bool],
        *,
        max_visited: int = 12_000,
        max_drop: int = 2,
        is_support: Callable[[BlockPos], bool] | None = None,
    ):
        self.is_solid = is_solid
        self.max_visited = max_visited
        self.max_drop = max_drop
        self.is_support = is_support or is_solid

    def standable(self, position: BlockPos) -> bool:
        x, y, z = position
        return (
            self.is_support((x, y - 1, z))
            and not self.is_solid((x, y, z))
            and not self.is_solid((x, y + 1, z))
        )

    @staticmethod
    def heuristic(a: BlockPos, b: BlockPos) -> float:
        return abs(a[0] - b[0]) + abs(a[2] - b[2]) + 1.5 * abs(a[1] - b[1])

    def neighbors(self, position: BlockPos):
        x, y, z = position
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            # Prefer walking level, then stepping up, then controlled drops.
            for dy in (0, 1, *range(-1, -self.max_drop - 1, -1)):
                candidate = (x + dx, y + dy, z + dz)
                if not self.standable(candidate):
                    continue
                # A step-up also requires head clearance above the current cell.
                if dy == 1 and self.is_solid((x, y + 2, z)):
                    continue
                # Human players usually take a slightly longer level route
                # instead of repeatedly hopping over every one-node terrace.
                # Keep step-up available when necessary, but make it much more
                # expensive than flat walking; discourage drops as well.
                cost = 1.0 + (3.0 if dy > 0 else 0.6 * abs(dy))
                yield candidate, cost
                break

    def plan(self, start: BlockPos, goal: BlockPos, *, radius: float = 0.0) -> PathResult:
        if not self.standable(start):
            return PathResult((), 0, 0.0, "start is not standable")
        serial = count()
        queue = [(self.heuristic(start, goal), next(serial), 0.0, start)]
        previous: dict[BlockPos, BlockPos] = {}
        costs = {start: 0.0}
        visited = 0
        reached: BlockPos | None = None
        while queue and visited < self.max_visited:
            _, _, cost, current = heapq.heappop(queue)
            if cost != costs.get(current):
                continue
            visited += 1
            horizontal = ((current[0] - goal[0]) ** 2 + (current[2] - goal[2]) ** 2) ** 0.5
            if horizontal <= radius and abs(current[1] - goal[1]) <= 1:
                reached = current
                break
            for neighbor, edge_cost in self.neighbors(current):
                candidate_cost = cost + edge_cost
                if candidate_cost >= costs.get(neighbor, float("inf")):
                    continue
                costs[neighbor] = candidate_cost
                previous[neighbor] = current
                priority = candidate_cost + self.heuristic(neighbor, goal)
                heapq.heappush(queue, (priority, next(serial), candidate_cost, neighbor))
        if reached is None:
            reason = "visit budget exhausted" if visited >= self.max_visited else "goal unreachable"
            return PathResult((), visited, 0.0, reason)
        path = [reached]
        while path[-1] != start:
            path.append(previous[path[-1]])
        path.reverse()
        return PathResult(tuple(path), visited, costs[reached])
