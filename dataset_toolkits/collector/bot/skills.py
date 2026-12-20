from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

import numpy as np

from .types import BotSnapshot, Vec3
from .goals import Goal, GoalFollow, GoalNear
from .pathfinder import AStarPathfinder, BlockPos, LocalVoxelMap
from ..teacher import noop_action
from ..interaction import InteractionExecution
from ..camera_control import camera_command, pixel_camera_command
from ..visuals import VIDEO_WIDTH, VIDEO_HEIGHT


class SkillStatus(str, Enum):
    READY = "ready"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    BLOCKED = "blocked"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class SkillTick:
    action: dict
    status: SkillStatus
    source: str
    reason: str | None = None


class Skill(ABC):
    """Mineflayer-style interruptible action primitive."""

    def __init__(self, *, timeout_steps: int = 200):
        if timeout_steps < 1:
            raise ValueError("timeout_steps must be positive")
        self.timeout_steps = timeout_steps
        self.started_at: int | None = None
        self.status = SkillStatus.READY

    def start(self, snapshot: BotSnapshot) -> None:
        self.started_at = snapshot.step
        self.status = SkillStatus.RUNNING
        self.on_start(snapshot)

    def on_start(self, snapshot: BotSnapshot) -> None:
        pass

    def cancel(self, reason: str = "cancelled") -> SkillTick:
        self.status = SkillStatus.INTERRUPTED
        return SkillTick(noop_action(), self.status, self.source, reason)

    @property
    def source(self) -> str:
        return f"skill_{type(self).__name__.removesuffix('Skill').lower()}"

    def tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.status == SkillStatus.READY:
            self.start(snapshot)
        if self.status != SkillStatus.RUNNING:
            return SkillTick(noop_action(), self.status, self.source)
        assert self.started_at is not None
        if snapshot.step - self.started_at >= self.timeout_steps:
            self.status = SkillStatus.TIMEOUT
            return SkillTick(noop_action(), self.status, self.source, "step budget exhausted")
        result = self.on_tick(snapshot)
        self.status = result.status
        return result

    @abstractmethod
    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        raise NotImplementedError


class WaitSkill(Skill):
    def __init__(self, steps: int):
        super().__init__(timeout_steps=steps + 1)
        self.steps = steps

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        assert self.started_at is not None
        done = snapshot.step - self.started_at >= self.steps
        return SkillTick(
            noop_action(), SkillStatus.SUCCESS if done else SkillStatus.RUNNING,
            self.source,
        )


class SneakSignalSkill(Skill):
    """Hold sneak for a short, explicit benchmark synchronization signal."""

    def __init__(self, steps: int = 12):
        super().__init__(timeout_steps=steps + 1)
        self.steps = steps

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        assert self.started_at is not None
        done = snapshot.step - self.started_at >= self.steps
        action = noop_action()
        if not done:
            action["sneak"] = 1
        return SkillTick(
            action, SkillStatus.SUCCESS if done else SkillStatus.RUNNING,
            self.source,
        )


class RelativeMoveSkill(Skill):
    """Hold one camera-relative movement key until distance or return goal."""

    ACTION_KEYS = frozenset({"forward", "backward", "left", "right"})

    def __init__(
        self, action_key: str, *, distance: float | None = None,
        target: Vec3 | None = None, tolerance: float = 1.0,
        timeout_steps: int = 105,
    ):
        if action_key not in self.ACTION_KEYS:
            raise ValueError(f"unsupported relative movement key: {action_key}")
        if (distance is None) == (target is None):
            raise ValueError("relative movement needs exactly one of distance or target")
        super().__init__(timeout_steps=timeout_steps)
        self.action_key = action_key
        self.distance = distance
        self.target = target
        self.tolerance = tolerance
        self.start_position: Vec3 | None = None

    def on_start(self, snapshot: BotSnapshot) -> None:
        self.start_position = snapshot.position

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        assert self.start_position is not None
        reached = (
            snapshot.position.horizontal_distance(self.target) <= self.tolerance
            if self.target is not None
            else snapshot.position.horizontal_distance(self.start_position) >= float(self.distance)
        )
        if reached:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        action = noop_action()
        action[self.action_key] = 1
        return SkillTick(action, SkillStatus.RUNNING, self.source)


class SequenceSkill(Skill):
    """Run interruptible skills in order without hiding their action source."""

    def __init__(self, skills: Sequence[Skill], *, timeout_steps: int | None = None):
        if not skills:
            raise ValueError("a sequence needs at least one skill")
        self.skills = tuple(skills)
        self.index = 0
        budget = timeout_steps or sum(skill.timeout_steps for skill in self.skills) + len(self.skills)
        super().__init__(timeout_steps=budget)

    def on_start(self, snapshot: BotSnapshot) -> None:
        self.skills[0].start(snapshot)

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        current = self.skills[self.index]
        result = current.tick(snapshot)
        if result.status == SkillStatus.SUCCESS:
            self.index += 1
            if self.index == len(self.skills):
                return SkillTick(result.action, SkillStatus.SUCCESS, result.source)
            self.skills[self.index].start(snapshot)
            return SkillTick(result.action, SkillStatus.RUNNING, result.source)
        if result.status in {SkillStatus.FAILED, SkillStatus.BLOCKED, SkillStatus.TIMEOUT}:
            return result
        return SkillTick(result.action, SkillStatus.RUNNING, result.source, result.reason)

    def cancel(self, reason: str = "cancelled") -> SkillTick:
        if self.index < len(self.skills):
            self.skills[self.index].cancel(reason)
        return super().cancel(reason)


class RepeatSkill(SequenceSkill):
    """Repeat a freshly constructed skill a fixed number of times."""

    def __init__(self, factory: Callable[[], Skill], count: int):
        if count < 1:
            raise ValueError("repeat count must be positive")
        super().__init__([factory() for _ in range(count)])


def _angles(direction: Vec3) -> tuple[float, float]:
    vector = direction.array()
    norm = max(float(np.linalg.norm(vector)), 1e-8)
    vector /= norm
    return math.atan2(vector[0], vector[2]), math.asin(np.clip(vector[1], -1.0, 1.0))


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class LookAtSkill(Skill):
    def __init__(
        self,
        target: Vec3 | Callable[[BotSnapshot], Vec3 | None],
        *,
        yaw_gain: float,
        pitch_gain: float,
        tolerance: float = 0.04,
        timeout_steps: int = 40,
        response: float = .45,
        max_degrees: float = 6.,
    ):
        super().__init__(timeout_steps=timeout_steps)
        self.target_value = target
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.tolerance = tolerance
        self.response = response
        self.max_degrees = max_degrees

    def _target(self, snapshot: BotSnapshot) -> Vec3 | None:
        return self.target_value(snapshot) if callable(self.target_value) else self.target_value

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        target = self._target(snapshot)
        if target is None:
            return SkillTick(noop_action(), SkillStatus.FAILED, self.source, "target unavailable")
        desired_yaw, desired_pitch = _angles(Vec3.from_value(target.array() - snapshot.camera_position.array()))
        current_yaw, current_pitch = _angles(snapshot.camera_direction)
        yaw_error = _wrap(desired_yaw - current_yaw)
        pitch_error = desired_pitch - current_pitch
        if abs(yaw_error) <= self.tolerance and abs(pitch_error) <= self.tolerance:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        mouse = np.asarray([
            pixel_camera_command(
                yaw_error, self.yaw_gain, VIDEO_WIDTH // 2, limit=.15,
                response=self.response, max_degrees=self.max_degrees,
            ),
            pixel_camera_command(
                pitch_error, self.pitch_gain, VIDEO_HEIGHT // 2, limit=.15,
                response=self.response, max_degrees=self.max_degrees,
            ),
        ], dtype=np.float32)
        return SkillTick({"mouse": mouse}, SkillStatus.RUNNING, self.source)


class TurnSkill(Skill):
    """Turn by a fixed yaw offset using the same smooth camera controller."""

    def __init__(self, yaw_offset: float, *, yaw_gain: float, pitch_gain: float,
                 timeout_steps: int = 60, response: float = .45,
                 max_degrees: float = 6.):
        super().__init__(timeout_steps=timeout_steps)
        self.yaw_offset = yaw_offset
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.response = response
        self.max_degrees = max_degrees
        self.look: LookAtSkill | None = None

    def on_start(self, snapshot: BotSnapshot) -> None:
        direction = snapshot.camera_direction.array().copy()
        horizontal = np.asarray((direction[0], direction[2]), dtype=float)
        horizontal_norm = float(np.linalg.norm(horizontal))
        if horizontal_norm < 1e-6:
            horizontal = np.asarray((0.0, 1.0))
        else:
            horizontal /= horizontal_norm
        c, s = math.cos(self.yaw_offset), math.sin(self.yaw_offset)
        rotated = np.asarray((c * horizontal[0] + s * horizontal[1],
                              -s * horizontal[0] + c * horizontal[1]))
        # Use a far horizontal target. The old one-unit (and, for Craftium's
        # 0.1-length camera direction, effectively 0.1-unit) target converted
        # the 0.15-node sneak/stand eye-height change into a ~56-degree pitch
        # command while turning.
        target_distance = 64.0
        target = Vec3(snapshot.camera_position.x + target_distance * rotated[0],
                      snapshot.camera_position.y,
                      snapshot.camera_position.z + target_distance * rotated[1])
        self.look = LookAtSkill(target, yaw_gain=self.yaw_gain,
                                pitch_gain=self.pitch_gain,
                                timeout_steps=self.timeout_steps,
                                response=self.response,
                                max_degrees=self.max_degrees)
        self.look.start(snapshot)

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        assert self.look is not None
        result = self.look.tick(snapshot)
        return SkillTick(result.action, result.status, self.source, result.reason)


class FollowEntitySkill(Skill):
    """Keep a moving entity within a configurable horizontal radius."""

    def __init__(self, entity_id: str, *, yaw_gain: float, pitch_gain: float | None = None, radius: float = 2.5,
                 timeout_steps: int = 240, allow_direct_fallback: bool = False,
                 sprint: bool = False):
        super().__init__(timeout_steps=timeout_steps)
        self.entity_id = entity_id
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.radius = radius
        self.allow_direct_fallback = allow_direct_fallback
        self.sprint = sprint
        self.navigation: NavigateSkill | None = None

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        entity = snapshot.entity(self.entity_id)
        if entity is None or not entity.alive:
            return SkillTick(noop_action(), SkillStatus.FAILED, self.source, "entity unavailable")
        if snapshot.position.horizontal_distance(entity.position) <= self.radius:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        if self.navigation is None or self.navigation.status != SkillStatus.RUNNING:
            self.navigation = NavigateSkill(
                GoalFollow(self.entity_id, radius=self.radius), yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain,
                timeout_steps=self.timeout_steps,
                sprint_distance=0.0 if self.sprint else None,
                allow_direct_fallback=self.allow_direct_fallback,
            )
            self.navigation.start(snapshot)
        result = self.navigation.tick(snapshot)
        return SkillTick(result.action, result.status,
                         f"{self.source}_{result.source}", result.reason)


class NavigateSkill(Skill):
    """Closed-loop movement using live local voxels with a direct fallback."""

    def __init__(
        self,
        goal: Goal,
        *,
        yaw_gain: float,
        pitch_gain: float | None = None,
        timeout_steps: int = 240,
        sprint_distance: float | None = None,
        stuck_steps: int = 12,
        replan_steps: int = 10,
        jump_cooldown_steps: int = 10,
        allow_direct_fallback: bool = True,
        allow_jump: bool = True,
    ):
        super().__init__(timeout_steps=timeout_steps)
        self.goal = goal
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.turn_steps = 0
        self.best_goal_distance = float("inf")
        self.last_goal_progress = None
        self.sprint_distance = sprint_distance
        self.stuck_steps = stuck_steps
        self.replan_steps = replan_steps
        self.jump_cooldown_steps = jump_cooldown_steps
        self.allow_direct_fallback = allow_direct_fallback
        self.allow_jump = allow_jump
        self.last_position: Vec3 | None = None
        self.stuck_count = 0
        self.path: tuple[BlockPos, ...] = ()
        self.path_index = 0
        self.last_plan_step = -replan_steps
        self.planned_target: Vec3 | None = None
        self.path_reason: str | None = None
        self.last_jump_step = -10_000

    def _jump_pulse(self, snapshot: BotSnapshot) -> bool:
        """Emit a two-frame grounded jump, then wait before another jump."""
        if snapshot.step == self.last_jump_step + 1:
            return True
        grounded = abs(snapshot.velocity.y) < 0.08
        if grounded and snapshot.step - self.last_jump_step >= self.jump_cooldown_steps:
            self.last_jump_step = snapshot.step
            return True
        return False

    @staticmethod
    def _block(position: Vec3) -> BlockPos:
        # Minetest reports a standing player's feet on a half-node boundary
        # (for example y=1.5 above a ground node at y=1). Round to the nearest
        # feet-air voxel; flooring y falsely labels every flat waypoint one
        # node higher and causes repeated jumps on level ground.
        return (int(math.floor(position.x + 0.5)), int(math.floor(position.y + 0.5)),
                int(math.floor(position.z + 0.5)))

    @staticmethod
    def _standable_start(planner: AStarPathfinder, start: BlockPos) -> BlockPos | None:
        candidates = [start]
        for dy in (1, -1, 2, -2):
            candidates.append((start[0], start[1] + dy, start[2]))
        return next((candidate for candidate in candidates if planner.standable(candidate)), None)

    def _goal_radius(self) -> float:
        return float(getattr(self.goal, "radius", 1.25))

    def _replan(self, snapshot: BotSnapshot, target: Vec3) -> None:
        self.last_plan_step = snapshot.step
        self.planned_target = target
        voxel_map = LocalVoxelMap.from_runtime(snapshot.info, snapshot.agent_index)
        if voxel_map is None:
            self.path, self.path_index, self.path_reason = (), 0, "voxel observation unavailable"
            return
        planner = AStarPathfinder(voxel_map.is_solid, max_visited=5_000, max_drop=1,
                                 is_support=voxel_map.is_support)
        start = self._standable_start(planner, self._block(snapshot.position))
        if start is None:
            self.path, self.path_index, self.path_reason = (), 0, "no standable start in local voxels"
            return
        result = planner.plan(start, self._block(target), radius=self._goal_radius())
        if not result.found and getattr(self.goal, "vertical_tolerance", None) is None:
            # Semantic episode waypoints are sampled in continuous space. The
            # exact column may contain a tree, bank or liquid even when a safe
            # reachable patch exists next to it. Prefer a bounded nearby goal
            # over the old unsafe straight-line fallback.
            result = planner.plan(start, self._block(target),
                                  radius=max(3.0, self._goal_radius()))
        self.path, self.path_reason = result.path, result.reason
        self.path_index = 1 if len(result.path) > 1 else 0

    def _waypoint(self, snapshot: BotSnapshot, target: Vec3) -> tuple[Vec3, bool]:
        moving_target = (self.planned_target is None
                         or self.planned_target.horizontal_distance(target) > 1.0)
        stale = snapshot.step - self.last_plan_step >= self.replan_steps
        if moving_target or stale or self.stuck_count == self.stuck_steps:
            self._replan(snapshot, target)
        if not self.path:
            return target, False
        current = snapshot.position
        while self.path_index < len(self.path) - 1:
            x, y, z = self.path[self.path_index]
            if current.horizontal_distance(Vec3(x, y, z)) > 0.65:
                break
            self.path_index += 1
        x, y, z = self.path[min(self.path_index, len(self.path) - 1)]
        return Vec3(x, y, z), True

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.goal.reached(snapshot):
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        target = self.goal.target(snapshot)
        if target is None:
            return SkillTick(noop_action(), SkillStatus.FAILED, self.source, "goal unavailable")
        if self.last_position is not None and snapshot.position.horizontal_distance(self.last_position) < 0.025:
            self.stuck_count += 1
        else:
            self.stuck_count = 0
        self.last_position = snapshot.position

        distance = snapshot.position.distance(target)
        if self.last_goal_progress is None or distance < self.best_goal_distance - .25:
            self.best_goal_distance = distance
            self.last_goal_progress = snapshot.step
        elif snapshot.step - self.last_goal_progress >= 90:
            return SkillTick(noop_action(), SkillStatus.BLOCKED,
                             "skill_navigate_blocked", "no goal progress despite movement")
        waypoint, using_astar = self._waypoint(snapshot, target)
        if not using_astar and not self.allow_direct_fallback:
            return SkillTick(noop_action(), SkillStatus.BLOCKED,
                             "skill_navigate_blocked", self.path_reason)
        source = "skill_navigate_voxel_astar" if using_astar else "skill_navigate_direct"
        delta = waypoint.array() - snapshot.position.array()
        desired_yaw = math.atan2(delta[0], delta[2])
        current_yaw, current_pitch = _angles(snapshot.camera_direction)
        # Aim-to-navigation handoff must restore a usable horizontal view.
        # Do not infer a heading from a nearly vertical camera projection.
        mouse_y = (camera_command(-current_pitch, self.pitch_gain)
                   if self.pitch_gain is not None else 0.0)
        if abs(current_pitch) > .45 and self.pitch_gain is not None:
            self.turn_steps += 1
            if self.turn_steps >= 60:
                return SkillTick(noop_action(), SkillStatus.BLOCKED, source,
                                 "camera recovery made no progress")
            return SkillTick({"mouse": np.asarray([0.0, mouse_y], dtype=np.float32)},
                             SkillStatus.RUNNING, source)
        yaw_error = _wrap(desired_yaw - current_yaw)
        if abs(yaw_error) > 0.18:
            self.turn_steps += 1
            if self.turn_steps >= 60:
                return SkillTick(noop_action(), SkillStatus.BLOCKED, source,
                                 "turning made no progress")
            mouse_x = camera_command(yaw_error, self.yaw_gain, response=.5)
            return SkillTick(
                {"mouse": np.asarray([mouse_x, mouse_y], dtype=np.float32)},
                SkillStatus.RUNNING, source,
            )
        self.turn_steps = 0
        action: dict = {"forward": 1, "mouse": np.asarray([0.0, mouse_y], dtype=np.float32)}
        if (self.sprint_distance is not None
                and snapshot.position.horizontal_distance(target) >= self.sprint_distance):
            action["aux1"] = 1
        needs_step_up = using_astar and waypoint.y > self._block(snapshot.position)[1]
        needs_stuck_recovery = self.stuck_count >= self.stuck_steps
        if self.allow_jump and needs_step_up and self._jump_pulse(snapshot):
            action["jump"] = 1
        if needs_stuck_recovery:
            action["right" if (snapshot.step // self.stuck_steps) % 2 else "left"] = 1
            if self.stuck_count >= self.stuck_steps * 3:
                return SkillTick(action, SkillStatus.BLOCKED, source, "stuck after recovery")
        return SkillTick(action, SkillStatus.RUNNING, source, self.path_reason)


class InteractionSkill(Skill):
    """Aim once, execute until world confirmation, then release and pause."""

    def __init__(
        self,
        target: Vec3,
        action_key: str,
        *,
        yaw_gain: float,
        pitch_gain: float,
        verify: Callable[[BotSnapshot], bool] | None = None,
        slot: int | None = None,
        press_steps: int = 1,
        timeout_steps: int = 60,
    ):
        if action_key not in {"dig", "place"}:
            raise ValueError("interaction action must be dig or place")
        super().__init__(timeout_steps=timeout_steps)
        self.target = target
        self.action_key = action_key
        self.verify = verify
        self.slot = slot
        self.press_steps = max(1, int(press_steps))
        self.pressed_steps = 0
        self.phase = "equip" if slot is not None else "aim"
        self.verify_ticks = 0
        self.execution = InteractionExecution(action_key, cooldown_steps=8,
                                              timeout_steps=timeout_steps)
        self.look = LookAtSkill(
            target, yaw_gain=yaw_gain, pitch_gain=pitch_gain, timeout_steps=timeout_steps,
        )

    @property
    def source(self) -> str:
        return f"skill_{self.action_key}_block"

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.phase == "equip":
            self.phase = "aim"
            return SkillTick(
                {f"slot_{self.slot}": 1, "mouse": np.zeros(2, dtype=np.float32)},
                SkillStatus.RUNNING, self.source,
            )
        if self.phase == "aim":
            aimed = self.look.tick(snapshot)
            if aimed.status == SkillStatus.SUCCESS:
                self.phase = "interact"
            elif aimed.status != SkillStatus.RUNNING:
                return SkillTick(noop_action(), SkillStatus.FAILED, self.source, aimed.reason)
            else:
                return SkillTick(aimed.action, SkillStatus.RUNNING, self.source)
        # Explicit verification owns completion. A fixed pulse is retained only
        # for legacy callers that do not supply a world-state verifier.
        complete = (self.verify(snapshot) if self.verify is not None else
                    self.execution.elapsed >= self.press_steps)
        key, phase = self.execution.tick(completed=complete)
        status = (SkillStatus.SUCCESS if phase == "done" else
                  SkillStatus.FAILED if phase == "failed" else SkillStatus.RUNNING)
        action = noop_action()
        if key is not None:
            action[key] = 1
        return SkillTick(action, status, self.source + "_" + phase,
                         "interaction confirmation timed out" if phase == "failed" else None)


class WanderSkill(Skill):
    """Choose a reproducible point inside an annulus and navigate to it."""

    def __init__(
        self,
        anchor: Vec3,
        *,
        rng: random.Random,
        yaw_gain: float, pitch_gain: float | None = None,
        min_radius: float = 3.0,
        max_radius: float = 12.0,
        timeout_steps: int = 240,
    ):
        if not 0 <= min_radius <= max_radius:
            raise ValueError("wander radius must satisfy 0 <= min <= max")
        super().__init__(timeout_steps=timeout_steps)
        self.anchor = anchor
        self.rng = rng
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.navigation: NavigateSkill | None = None
        self.destination: Vec3 | None = None

    def on_start(self, snapshot: BotSnapshot) -> None:
        angle = self.rng.uniform(-math.pi, math.pi)
        distance = self.rng.uniform(self.min_radius, self.max_radius)
        self.destination = Vec3(
            self.anchor.x + math.sin(angle) * distance,
            snapshot.position.y,
            self.anchor.z + math.cos(angle) * distance,
        )
        self.navigation = NavigateSkill(
            GoalNear(self.destination),
            yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain,
            timeout_steps=self.timeout_steps, allow_direct_fallback=False,
        )

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        assert self.navigation is not None
        result = self.navigation.tick(snapshot)
        return SkillTick(result.action, result.status,
                         f"{self.source}_{result.source}", result.reason)


class TerrainEditSkill(Skill):
    """Perform one reproducible nearby dig or placement through normal controls.

    Roaming digs deliberately target a nearby cobble block previously placed by
    the same actor. Slot 1 contains an iron pick, so aiming it at natural dirt
    or passable plants can produce a long digging animation with no world edit.
    Restricting the target to actor-placed cobble also prevents tall grass from
    intercepting a nominal ground dig.
    """

    def __init__(self, *, rng: random.Random, yaw_gain: float, pitch_gain: float,
                 place_probability: float = .5, timeout_steps: int = 160):
        super().__init__(timeout_steps=timeout_steps)
        self.rng = rng
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.place_probability = place_probability
        self.interaction: InteractionSkill | None = None

    def on_start(self, snapshot: BotSnapshot) -> None:
        offsets = [(1, 0), (-1, 0), (0, 1), (0, -1),
                   (1, 1), (1, -1), (-1, 1), (-1, -1)]
        self.rng.shuffle(offsets)
        # Feet rest at node-center + .5 in Minetest. floor(feet)-1
        # incorrectly aims into the buried layer on normal full blocks.
        ground_y = NavigateSkill._block(snapshot.position)[1] - 1
        placing = self.rng.random() < self.place_probability
        voxel_map = LocalVoxelMap.from_runtime(snapshot.info, snapshot.agent_index)
        if not placing:
            candidates: list[tuple[int, int, int]] = []
            diggable_ids = frozenset(snapshot.info.get("iron_shovel_diggable_ids", ()))
            if voxel_map is not None and diggable_ids:
                dig_offsets = [
                    (dx, dz)
                    for dx in range(-3, 4)
                    for dz in range(-3, 4)
                    if (dx or dz) and dx * dx + dz * dz <= 10
                ]
                self.rng.shuffle(dig_offsets)
                for dx, dz in dig_offsets:
                    # Choose only the exposed top block in each nearby column.
                    # Passable plants above it do not become dig targets.
                    for y in range(ground_y + 2, ground_y - 3, -1):
                        cell = (round(snapshot.position.x) + dx, y,
                                round(snapshot.position.z) + dz)
                        if (voxel_map.node_id(cell) in diggable_ids
                                and not voxel_map.is_solid((cell[0], y + 1, cell[2]))):
                            target = Vec3(cell[0], y + .45, cell[2])
                            if snapshot.camera_position.distance(target) <= 4.5:
                                candidates.append(cell)
                            break

            # Placed dirt remains the robust fallback when no exposed natural
            # shovel-compatible cell is reachable.
            actor = f"agent{snapshot.agent_index}"
            fallback: list[tuple[int, int, int]] = []
            for event in snapshot.task_state.get("events") or ():
                if (event.get("event") != "block_placed"
                        or event.get("actor") != actor
                        or event.get("new_node") != "mcl_core:dirt"):
                    continue
                position = event.get("position") or {}
                try:
                    cell = tuple(int(position[key]) for key in ("x", "y", "z"))
                except (KeyError, TypeError, ValueError):
                    continue
                target = Vec3(cell[0], cell[1] + .45, cell[2])
                if (snapshot.camera_position.distance(target) <= 4.5
                        and (voxel_map is None or voxel_map.is_solid(cell))):
                    fallback.append(cell)

            pool = candidates or fallback
            if not pool:
                self.interaction = None
                return
            changed_cell = self.rng.choice(pool)
            target = Vec3(changed_cell[0], changed_cell[1] + .45, changed_cell[2])

            def changed(current: BotSnapshot, cell=changed_cell) -> bool:
                current_map = LocalVoxelMap.from_runtime(current.info, current.agent_index)
                return current_map is not None and not current_map.is_solid(cell)

            self.interaction = InteractionSkill(
                target, "dig", yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain,
                verify=changed, slot=1, timeout_steps=self.timeout_steps,
            )
            self.interaction.start(snapshot)
            return
        chosen = offsets[0]
        if voxel_map is not None:
            for dx, dz in offsets:
                cell = (round(snapshot.position.x) + dx, ground_y,
                        round(snapshot.position.z) + dz)
                above = (cell[0], cell[1] + 1, cell[2])
                if voxel_map.is_solid(cell) and (not placing or not voxel_map.is_solid(above)):
                    chosen = (dx, dz)
                    break
        dx, dz = chosen
        support_cell = (round(snapshot.position.x) + dx, ground_y,
                        round(snapshot.position.z) + dz)
        support = Vec3(support_cell[0], support_cell[1] + .45, support_cell[2])
        changed_cell = ((support_cell[0], support_cell[1] + 1, support_cell[2])
                        if placing else support_cell)

        def changed(current: BotSnapshot) -> bool:
            current_map = LocalVoxelMap.from_runtime(current.info, current.agent_index)
            if current_map is None:
                return False
            return current_map.is_solid(changed_cell) if placing else not current_map.is_solid(changed_cell)

        self.interaction = InteractionSkill(
            support, "place",
            yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain,
            verify=changed,
            # Roamers carry an iron shovel in slot 1; place dirt as the
            # compatible fallback without changing the nine-slot layout.
            slot=8,
            timeout_steps=self.timeout_steps,
        )
        self.interaction.start(snapshot)

    @property
    def source(self) -> str:
        return "skill_terrain_edit"

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.interaction is None:
            return SkillTick(
                noop_action(), SkillStatus.BLOCKED, self.source,
                "no nearby exposed shovel-compatible block available",
            )
        result = self.interaction.tick(snapshot)
        return SkillTick(result.action, result.status,
                         f"{self.source}_{self.interaction.action_key}", result.reason)


class FleeSkill(Skill):
    def __init__(
        self,
        entity_id: str,
        *,
        yaw_gain: float, pitch_gain: float | None = None,
        safe_radius: float = 8.0,
        timeout_steps: int = 160,
    ):
        super().__init__(timeout_steps=timeout_steps)
        self.entity_id = entity_id
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.safe_radius = safe_radius
        self.navigation: NavigateSkill | None = None
        self.last_target: Vec3 | None = None

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        entity = snapshot.entity(self.entity_id)
        if entity is None or not entity.alive:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        distance = snapshot.position.horizontal_distance(entity.position)
        if distance >= self.safe_radius:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        away = snapshot.position.array() - entity.position.array()
        away[1] = 0.0
        norm = max(float(np.linalg.norm(away)), 1e-6)
        destination_array = snapshot.position.array() + away / norm * (self.safe_radius - distance + 2.0)
        destination = Vec3.from_value(destination_array)
        if self.last_target is None or self.last_target.horizontal_distance(destination) > 1.0:
            self.navigation = NavigateSkill(
                GoalNear(destination, radius=1.0), yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain,
                timeout_steps=max(20, self.timeout_steps // 2),
                sprint_distance=0.0,
                allow_direct_fallback=False,
            )
            self.last_target = destination
        assert self.navigation is not None
        result = self.navigation.tick(snapshot)
        status = (result.status if result.status in {
            SkillStatus.BLOCKED, SkillStatus.FAILED, SkillStatus.TIMEOUT,
        } else SkillStatus.RUNNING)
        return SkillTick(result.action, status,
                         f"{self.source}_{result.source}", result.reason)


class AttackEntitySkill(Skill):
    """Follow a live entity, aim at its body, and emit discrete attack clicks."""

    def __init__(
        self,
        entity_id: str,
        *,
        yaw_gain: float,
        pitch_gain: float,
        reach: float = 2.7,
        attack_interval: int = 5,
        timeout_steps: int = 300,
        strafe: bool = False,
        preferred_min_distance: float = 0.0,
    ):
        super().__init__(timeout_steps=timeout_steps)
        self.entity_id = entity_id
        self.yaw_gain = yaw_gain
        self.pitch_gain = pitch_gain
        self.reach = reach
        self.attack_interval = attack_interval
        self.strafe = strafe
        self.preferred_min_distance = preferred_min_distance
        self.navigation: NavigateSkill | None = None
        self.look: LookAtSkill | None = None
        self.last_attack_step = -attack_interval
        self.release_pending = False

    def _body_target(self, snapshot: BotSnapshot) -> Vec3 | None:
        entity = snapshot.entity(self.entity_id)
        if entity is None or not entity.alive:
            return None
        return Vec3(entity.position.x, entity.position.y + 0.9, entity.position.z)

    def on_tick(self, snapshot: BotSnapshot) -> SkillTick:
        entity = snapshot.entity(self.entity_id)
        if entity is None:
            return SkillTick(noop_action(), SkillStatus.FAILED, self.source, "entity unavailable")
        if not entity.alive or entity.health is not None and entity.health <= 0:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, self.source)
        if self.release_pending:
            self.release_pending = False
            return SkillTick(noop_action(), SkillStatus.RUNNING, self.source)
        if snapshot.position.distance(entity.position) > self.reach:
            if self.navigation is None or self.navigation.status != SkillStatus.RUNNING:
                self.navigation = NavigateSkill(
                    GoalFollow(self.entity_id, radius=max(1.0, self.reach - 0.5)),
                    yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain, timeout_steps=self.timeout_steps,
                    sprint_distance=5.0,
                )
            result = self.navigation.tick(snapshot)
            status = SkillStatus.RUNNING if result.status == SkillStatus.SUCCESS else result.status
            return SkillTick(result.action, status, self.source, result.reason)
        self.navigation = None
        self.look = LookAtSkill(
            self._body_target, yaw_gain=self.yaw_gain, pitch_gain=self.pitch_gain,
            tolerance=0.08, timeout_steps=20,
        )
        aimed = self.look.tick(snapshot)
        if aimed.status != SkillStatus.SUCCESS:
            return SkillTick(aimed.action, SkillStatus.RUNNING, self.source, aimed.reason)
        action = noop_action()
        if self.strafe:
            distance = snapshot.position.horizontal_distance(entity.position)
            if distance < self.preferred_min_distance:
                action["backward"] = 1
            else:
                action["left" if (snapshot.step // 18) % 2 == 0 else "right"] = 1
        if snapshot.step - self.last_attack_step < self.attack_interval:
            return SkillTick(action, SkillStatus.RUNNING, self.source)
        self.last_attack_step = snapshot.step
        self.release_pending = True
        # Craftium/Minetest uses the dig (left mouse) action for punching entities.
        action["dig"] = 1
        return SkillTick(action, SkillStatus.RUNNING, self.source)
