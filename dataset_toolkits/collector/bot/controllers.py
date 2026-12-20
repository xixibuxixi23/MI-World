from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .types import BotSnapshot
from .goals import GoalNear
from .skills import (LookAtSkill, NavigateSkill, RelativeMoveSkill, Skill,
                     SkillStatus, SkillTick, SneakSignalSkill, TurnSkill, WaitSkill)
from ..teacher import TaskTeacher, noop_action
from .work_pose import choose_work_pose


class BotController(Protocol):
    @property
    def selected_target(self): ...
    def tick(self, snapshot: BotSnapshot) -> SkillTick: ...
    def interrupt(self, reason: str = "controller interrupted") -> SkillTick: ...


class SkillController:
    """Runs one interruptible skill and exposes a stable behavior-facing API."""

    def __init__(self):
        self.skill: Skill | None = None

    @property
    def selected_target(self):
        goal = getattr(self.skill, "goal", None)
        target = getattr(goal, "position", None)
        return target.array() if target is not None else None

    def set_skill(self, skill: Skill, snapshot: BotSnapshot) -> None:
        if self.skill is not None and self.skill.status == SkillStatus.RUNNING:
            self.skill.cancel("replaced")
        self.skill = skill
        self.skill.start(snapshot)

    def tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.skill is None:
            return SkillTick(noop_action(), SkillStatus.SUCCESS, "controller_idle")
        return self.skill.tick(snapshot)

    def interrupt(self, reason: str = "controller interrupted") -> SkillTick:
        if self.skill is None:
            return SkillTick(noop_action(), SkillStatus.INTERRUPTED, "controller_idle", reason)
        return self.skill.cancel(reason)


@dataclass(slots=True)
class TaskTeacherController:
    """Adapter that makes the existing builder obey the common controller contract."""

    teacher: TaskTeacher
    objective: object | None = None
    objective_navigation: NavigateSkill | None = None
    objective_auxiliary: Skill | None = None
    objective_key: tuple | None = None
    rescue_navigation: NavigateSkill | None = None
    rescue_target: tuple[int, int, int] | None = None
    aim_target: tuple | None = None
    aim_stall_steps: int = 0
    aim_recoveries: int = 0
    aim_recovery: NavigateSkill | None = None
    avoid_target: tuple | None = None
    avoid_until: int = 0
    work_pose: tuple | None = None
    attempted_poses: tuple = ()
    aim_last_remaining: int | None = None

    @property
    def selected_target(self):
        if self.objective_navigation is not None:
            return self.objective_navigation.goal.position.array()
        return self.teacher.target

    def set_objective(self, objective, snapshot: BotSnapshot) -> None:
        self.objective = objective
        target = getattr(objective, "target", None)
        kind = getattr(objective, "kind", None)
        metadata = getattr(objective, "metadata", {}) or {}
        key = (kind, target, tuple(sorted((str(k), repr(v)) for k, v in metadata.items())))
        if key == self.objective_key:
            return
        self.objective_auxiliary = None
        if kind != "move" or target is None:
            self.objective_navigation = None
            self.objective_key = key
            if kind == "look_at":
                entity_id = metadata.get("entity_id")
                if entity_id:
                    from .types import Vec3
                    def entity_target(current: BotSnapshot):
                        entity = current.entity(str(entity_id))
                        return None if entity is None else Vec3(
                            entity.position.x, entity.position.y + .9, entity.position.z)
                    self.objective_auxiliary = LookAtSkill(
                        entity_target, yaw_gain=self.teacher.gain_x,
                        pitch_gain=self.teacher.gain_y, timeout_steps=60,
                        response=float(metadata.get("camera_response", .45)),
                        max_degrees=float(metadata.get(
                            "camera_max_degrees_per_step", 6.)))
                elif target is not None:
                    self.objective_auxiliary = LookAtSkill(
                        target, yaw_gain=self.teacher.gain_x,
                        pitch_gain=self.teacher.gain_y, timeout_steps=60,
                        response=float(metadata.get("camera_response", .45)),
                        max_degrees=float(metadata.get(
                            "camera_max_degrees_per_step", 6.)))
            elif kind == "turn":
                self.objective_auxiliary = TurnSkill(
                    float(metadata.get("yaw_offset", 3.141592653589793)),
                    yaw_gain=self.teacher.gain_x, pitch_gain=self.teacher.gain_y,
                    response=float(metadata.get("camera_response", .45)),
                    max_degrees=float(metadata.get(
                        "camera_max_degrees_per_step", 6.)))
            elif kind == "wait":
                self.objective_auxiliary = WaitSkill(int(metadata.get("steps", 20)))
            elif kind == "signal_sneak":
                self.objective_auxiliary = SneakSignalSkill(
                    int(metadata.get("steps", 12)))
            elif kind == "relative_move":
                self.objective_auxiliary = RelativeMoveSkill(
                    str(metadata["action_key"]),
                    distance=(float(metadata["distance"])
                              if metadata.get("distance") is not None else None),
                    target=target,
                    tolerance=float(metadata.get("tolerance", 1.0)),
                    timeout_steps=int(metadata.get("timeout_steps", 105)),
                )
            if self.objective_auxiliary is not None:
                self.objective_auxiliary.start(snapshot)
            return
        if key != self.objective_key:
            radius = float(getattr(objective, "region_radius", None) or 1.5)
            self.objective_navigation = NavigateSkill(
                GoalNear(target, radius=max(1.0, min(radius, 2.5))),
                yaw_gain=self.teacher.gain_x, pitch_gain=self.teacher.gain_y,
                timeout_steps=180,
                allow_jump=bool(metadata.get("allow_jump", True)),
            )
            self.objective_navigation.start(snapshot)
            self.objective_key = key

    def tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.objective_auxiliary is not None:
            result = self.objective_auxiliary.tick(snapshot)
            if result.status == SkillStatus.RUNNING:
                return result
            self.objective_auxiliary = None
        # Auxiliary objectives remain authoritative for the entire protocol
        # phase. Once a finite turn/look/wait skill finishes, hold that result;
        # falling through to the task teacher silently re-enabled editing in
        # controlled no-op and observer branches.
        objective_kind = getattr(self.objective, "kind", None)
        if objective_kind in {"look_at", "turn", "wait", "signal_sneak", "relative_move"}:
            return SkillTick(noop_action(), SkillStatus.RUNNING,
                             f"objective_{objective_kind}_hold")
        if self.objective_navigation is not None:
            result = self.objective_navigation.tick(snapshot)
            if result.status == SkillStatus.RUNNING:
                metadata = getattr(self.objective, "metadata", {}) or {}
                source = (f"post_task_{result.source}"
                          if metadata.get("language_supervision") is False else result.source)
                return SkillTick(result.action, result.status, source, result.reason)
            self.objective_navigation = None
        metadata = getattr(self.objective, "metadata", {}) or {}
        if metadata.get("language_supervision") is False:
            return SkillTick(noop_action(), SkillStatus.RUNNING, "post_task_wait")
        agent_state = dict(snapshot.task_state)
        own = (snapshot.task_state.get("agents") or {}).get(f"agent{snapshot.agent_index}") or {}
        for key in ("targets", "crosshair", "player_pos"):
            if key in own:
                agent_state[key] = own[key]
        # Lua exports the active component to every client so observers can
        # record identical task state. The teacher must still act only on its
        # explicit ownership; otherwise the nearer, wrong-side actor can hold
        # dig/place against a protected target forever while the owner waits.
        targets = agent_state.get("targets") or ()
        actor_id = f"agent{snapshot.agent_index}"
        agent_state["targets"] = [
            target for target in targets
            if target.get("assigned_actor") in {None, actor_id}
        ]
        if snapshot.step < self.avoid_until and getattr(self.teacher, "execution", None) is None:
            alternatives = [t for t in agent_state["targets"]
                            if self.teacher._position(t) != self.avoid_target and t.get("ready")]
            if alternatives:
                agent_state["targets"] = alternatives
        # TaskTeacher uses this side index to choose a work pose. Scenario-mode
        # target ownership can involve any slot even though it is not one of the
        # legacy two-player cooperation modes.
        agent_state["cooperative_agent_index"] = snapshot.agent_index % 2
        agent_state["cooperative_actor_index"] = snapshot.agent_index
        if self.work_pose is not None:
            agent_state["work_position"] = self.work_pose
            agent_state["work_position_target"] = self.aim_target
        if (agent_state.get("active_component") or {}).get("component_id") == "site_cleanup":
            agent_state["task"] = {**agent_state.get("task", {}),
                                   "family": "site_cleanup", "layout": "natural_dig",
                                   "operation": "dig"}
        def own_info(key: str):
            value = snapshot.info.get(key)
            if value is None:
                return None
            array = np.asarray(value)
            return array[snapshot.agent_index] if array.ndim > 0 else array

        # Keep recovery authoritative until it arrives or fails. Running the
        # teacher first could switch back to block aiming whenever its distance
        # threshold briefly changed, repeatedly undoing navigation camera turns.
        if self.rescue_navigation is not None:
            live_targets = {self.teacher._position(t) for t in agent_state.get("targets", ())}
            if self.rescue_target in live_targets:
                rescue = self.rescue_navigation.tick(snapshot)
                if rescue.status == SkillStatus.RUNNING:
                    return SkillTick(rescue.action, rescue.status,
                                     f"teacher_rescue_{rescue.source}", rescue.reason)
                if rescue.status != SkillStatus.SUCCESS and self.work_pose is not None:
                    self.attempted_poses += (self.work_pose,)
                    self.work_pose = None
                    agent_state.pop("work_position", None)
                    agent_state.pop("work_position_target", None)
            self.rescue_navigation = None
            self.rescue_target = None
            self.teacher.target = None
            self.teacher.force_planned_target = None
            self.teacher.place_reposition_steps = 0

        if self.aim_recovery is not None:
            result = self.aim_recovery.tick(snapshot)
            if result.status == SkillStatus.RUNNING:
                return SkillTick(result.action, result.status, "teacher_aim_recovery_" + result.source)
            self.aim_recovery = None
            self.aim_stall_steps = 0
            self.teacher.target = None
            self.teacher.force_planned_target = None
            self.teacher.place_reposition_steps = 0
        action, source = self.teacher.act(agent_state, {
            "player_pos": snapshot.position.array(),
            "cam_pos": snapshot.camera_position.array(),
            "cam_dir": snapshot.camera_direction.array(),
            "pointed_node_under": own_info("pointed_node_under"),
            "pointed_node_above": own_info("pointed_node_above"),
        })
        if source == "teacher_wait_target":
            # A finished builder can still occupy a teammate's next wall cell.
            # Clear that body obstruction through the existing voxel navigator.
            for other_name, other in (snapshot.task_state.get("agents") or {}).items():
                if other_name == actor_id:
                    continue
                obstructed = next((t for t in (other.get("targets") or ())
                    if t.get("ready") and t.get("operation") == "place"
                    and abs(snapshot.position.x - t["target"]["x"]) < .8
                    and abs(snapshot.position.z - t["target"]["z"]) < .8
                    and snapshot.position.y < t["target"]["y"] + .5
                    and snapshot.position.y + 1.8 > t["target"]["y"] - .5), None)
                if obstructed is None:
                    continue
                positions = [p for p in (obstructed.get("work_positions") or ())
                             if abs(p["x"] - obstructed["target"]["x"]) >= 1
                             or abs(p["z"] - obstructed["target"]["z"]) >= 1]
                pose = choose_work_pose(snapshot, positions, ())
                if pose is not None:
                    self.aim_recovery = NavigateSkill(
                        GoalNear(pose, radius=.2, vertical_tolerance=.75),
                        yaw_gain=self.teacher.gain_x, pitch_gain=self.teacher.gain_y,
                        timeout_steps=60, allow_direct_fallback=False)
                    self.aim_recovery.start(snapshot)
                    return SkillTick(noop_action(), SkillStatus.RUNNING, "teacher_clear_teammate_cell")
        # The geometry teacher is deliberately precise near a block, but its
        # legacy waypoint motions are unsafe when terrain or a failed placement
        # has carried the player outside interaction range.  Route that recovery
        # through the live voxel map, then return control to the teacher for aim
        # and interaction.
        if source.startswith(("teacher_scaffold_", "teacher_select_scaffold_slot", "teacher_pillar_")):
            # Scaffolding deliberately looks down and jumps; it is a bounded
            # physical skill, not a failed camera/navigation state.
            self.aim_stall_steps = 0
            return SkillTick(action, SkillStatus.RUNNING, source)
        if (getattr(self.teacher, "execution", None) is not None or source in {
                "teacher_verified_dig", "teacher_verified_place", "teacher_place_target_settle",
                "teacher_post_dig_pause", "teacher_post_place_pause", "teacher_interaction_verify",
                "teacher_ray_confirmation_hold"}):
            # Productive interaction/confirmation is not a failed aim. Never
            # let the recovery navigator steal controls during a held dig.
            self.aim_stall_steps = 0
            return SkillTick(action, SkillStatus.RUNNING, source)
        teacher_target = self.teacher.target
        if teacher_target != self.aim_target:
            self.aim_target = teacher_target
            self.aim_stall_steps = self.aim_recoveries = 0
            self.work_pose, self.attempted_poses = None, ()
        remaining = agent_state.get("remaining")
        if remaining != self.aim_last_remaining:
            self.aim_stall_steps = 0
            self.aim_last_remaining = remaining
        self.aim_stall_steps += 1
        precision_source = source in {
            "teacher_closed_loop_aim", "teacher_aim_precision_hold", "teacher_aim_surface_retarget"}
        aim_budget = 90 if precision_source else 35
        if source == "teacher_aim_surface_exhausted":
            self.aim_stall_steps = max(self.aim_stall_steps, aim_budget)
        if teacher_target is not None and self.aim_stall_steps >= aim_budget and self.aim_recoveries < 4:
            from .types import Vec3
            chosen_record = next((t for t in agent_state.get("targets", ())
                                  if self.teacher._position(t) == teacher_target), {})
            pose = choose_work_pose(snapshot, chosen_record.get("work_positions", ()), self.attempted_poses)
            dx, dz = ((1, 0), (0, 1), (-1, 0), (0, -1))[
                (snapshot.agent_index + self.aim_recoveries) % 4]
            self.aim_recoveries += 1
            self.avoid_target, self.avoid_until = teacher_target, snapshot.step + 90
            if pose is not None:
                self.work_pose = (pose.x, pose.y, pose.z)
                self.attempted_poses += (self.work_pose,)
                self.avoid_until = 0
            self.aim_recovery = NavigateSkill(
                GoalNear(pose or Vec3(teacher_target[0] + dx, snapshot.position.y,
                                     teacher_target[2] + dz), radius=0.2,
                         vertical_tolerance=.75 if pose is not None else None),
                yaw_gain=self.teacher.gain_x, pitch_gain=self.teacher.gain_y,
                timeout_steps=60, allow_direct_fallback=False)
            self.aim_recovery.start(snapshot)
            return SkillTick(noop_action(), SkillStatus.RUNNING, "teacher_aim_recovery_start")
        if teacher_target is not None:
            target_key = tuple(int(value) for value in teacher_target)
            target_position = np.asarray(target_key, dtype=float)
            horizontal_distance = float(np.linalg.norm(
                target_position[[0, 2]] - snapshot.position.array()[[0, 2]]))
            vertical_distance = abs(float(target_position[1] - snapshot.position.y))
            # A target can be visible and marked ``ready`` by the task mod
            # while still being outside Minecraft's interaction range.  The
            # geometry teacher then reports an aim action forever and never
            # enters its legacy navigation phase.  Distance is the reliable
            # condition: route every remote target through the live voxel map
            # before handing control back for the precise ray interaction.
            legacy_pose_stuck = (
                source.startswith(("teacher_navigate", "teacher_planned_pose"))
                and horizontal_distance > 1.7 and self.aim_stall_steps >= 35
            )
            needs_rescue = (
                horizontal_distance > 4.0 or vertical_distance > 4.0
                or legacy_pose_stuck
            )
            if needs_rescue:
                if self.rescue_navigation is None or self.rescue_target != target_key:
                    from .types import Vec3
                    # Navigation needs a stand position beside the block, not
                    # the block's construction height. Asking A* to reach a
                    # third-floor roof coordinate has no standable goal in the
                    # local map even when the ground beside the wall is clear.
                    chosen_record = next((t for t in agent_state.get("targets", ())
                                          if self.teacher._position(t) == target_key), None)
                    planned = (self.teacher._planned_stand_position(agent_state, chosen_record)
                               if chosen_record else None)
                    visible_pose = choose_work_pose(snapshot, (chosen_record or {}).get("work_positions", ()),
                                                    self.attempted_poses)
                    if visible_pose is not None:
                        self.work_pose = (visible_pose.x, visible_pose.y, visible_pose.z)
                        planned = (visible_pose.x, visible_pose.z)
                    stand_target = Vec3(
                        float(planned[0] if planned is not None else target_position[0]),
                        snapshot.position.y,
                        float(planned[1] if planned is not None else target_position[2]))
                    if visible_pose is not None:
                        stand_target = visible_pose
                    # Preserve the teacher's exterior work face. Navigating to
                    # the target block instead makes A* and the teacher pull
                    # the player in opposite directions around completed walls.
                    from .pathfinder import AStarPathfinder, LocalVoxelMap
                    grid = LocalVoxelMap.from_runtime(snapshot.info, snapshot.agent_index)
                    if grid is not None:
                        planner = AStarPathfinder(grid.is_solid)
                        x, y, z = NavigateSkill._block(stand_target)
                        for dy in (0, -1, 1, -2, 2, -3, 3):
                            if planner.standable((x, y + dy, z)):
                                stand_target = Vec3(stand_target.x, y + dy - .5, stand_target.z)
                                break
                    self.rescue_navigation = NavigateSkill(
                        GoalNear(stand_target, radius=.65 if planned is not None else 1.4,
                                 vertical_tolerance=.75 if visible_pose is not None else None),
                        yaw_gain=self.teacher.gain_x, pitch_gain=self.teacher.gain_y,
                        timeout_steps=180,
                        allow_direct_fallback=False,
                    )
                    self.rescue_navigation.start(snapshot)
                    self.rescue_target = target_key
                rescue = self.rescue_navigation.tick(snapshot)
                if rescue.status == SkillStatus.RUNNING:
                    return SkillTick(rescue.action, rescue.status,
                                     f"teacher_rescue_{rescue.source}", rescue.reason)
                self.rescue_navigation = None
                self.rescue_target = None
            elif horizontal_distance <= 3.5 and vertical_distance <= 3.0:
                self.rescue_navigation = None
                self.rescue_target = None
        status = SkillStatus.SUCCESS if agent_state.get("status") == "success" else SkillStatus.RUNNING
        return SkillTick(action, status, source)

    def interrupt(self, reason: str = "controller interrupted") -> SkillTick:
        self.teacher.execution = None
        self.teacher.execution_target = None
        self.teacher.target = None
        for skill in (self.rescue_navigation, self.aim_recovery, self.objective_navigation,
                      self.objective_auxiliary):
            if skill is not None:
                skill.cancel(reason)
        self.rescue_navigation = self.aim_recovery = None
        self.objective_navigation = self.objective_auxiliary = None
        self.objective_key = None
        self.aim_stall_steps = 0
        return SkillTick(noop_action(), SkillStatus.INTERRUPTED, "teacher_interrupted", reason)
