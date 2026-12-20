from __future__ import annotations

import math

import numpy as np

from .interaction import InteractionExecution
from .camera_control import camera_command, pixel_camera_command
from .visuals import VIDEO_WIDTH, VIDEO_HEIGHT


def noop_action() -> dict:
    return {"mouse": np.zeros(2, dtype=np.float32)}


class TaskTeacher:
    """Privileged closed-loop teacher for a small verified block task."""

    GROUND_SURFACE_COMPONENTS = {
        "structure_floor", "well_base", "foundation", "road_surface", "courtyard_floor",
        "monument_tier_1", "patch_floor", "enclosure_fence", "courtyard_wall",
        "ramp_steps", "top_landing", "planter_base", "dock_deck", "cottage_foundation",
        "layered_cottage_foundation", "front_foundation", "lamp_base", "lamp_path",
        "stall_counter", "forge_hearth", "arch_base", "arch_lamps", "well_rim", "well_water",
    }

    def __init__(self, max_reach: float = 5.0, *, dig_pause_min_steps: int = 3,
                 dig_pause_max_steps: int = 8):
        if dig_pause_min_steps < 0 or dig_pause_max_steps < dig_pause_min_steps:
            raise ValueError("dig pause bounds must satisfy 0 <= min <= max")
        self.max_reach = max_reach
        self.dig_pause_min_steps = dig_pause_min_steps
        self.dig_pause_max_steps = dig_pause_max_steps
        self.gain_x: float | None = None
        self.gain_y: float | None = None
        self.target: tuple[int, int, int] | None = None
        self.surface_advance_steps = 0
        self.surface_component: str | None = None
        self.surface_row_z: int | None = None
        self.waypoint_last_position: np.ndarray | None = None
        self.waypoint_stuck_steps = 0
        self.waypoint_lateral_steps = 0
        self.close_aim_steps = 0
        self.close_lateral_steps = 0
        self.release_action = False
        self.high_jump_steps = 0
        self.high_retreat_steps = 0
        self.selected_slot = 1
        self.scaffold_slot = 8
        self.scaffold_attempted = False
        self.scaffold_phase: str | None = None
        self.scaffold_steps = 0
        self.scaffold_place_attempts = 0
        self.scaffold_failed = False
        self.scaffold_click_target = None
        self.scaffold_stable = 0
        self.scaffold_last_y = None
        self.cleanup_phase: str | None = None
        self.cleanup_steps = 0
        self.place_attempt_target: tuple[int, int, int] | None = None
        self.place_attempts = 0
        self.place_reposition_steps = 0
        self.place_verify_target: tuple[int, int, int] | None = None
        self.place_verify_steps = 0
        self.force_planned_target: tuple[int, int, int] | None = None
        self.planned_pose_target: tuple[int, int, int] | None = None
        self.planned_pose_settle_steps = 0
        self.local_aim_target: tuple[int, int, int] | None = None
        self.local_aim_steps = 0
        self.last_place_target: tuple[int, int, int] | None = None
        self.last_place_remaining: int | None = None
        self.failed_place_steps = 0
        self.last_dig_target: tuple[int, int, int] | None = None
        self.post_dig_pause_steps = 0
        self._current_task: dict | None = None
        self.execution: InteractionExecution | None = None
        self.execution_target: tuple[int, int, int] | None = None
        self.place_settle_steps = 6
        self.ray_wait_key = None
        self.ray_wait_steps = 0
        self.precision_key = None
        self.precision_variant = 0
        self.precision_holds = 0
        self.precision_reversals = 0
        self.precision_last_signs = (0, 0)
        self.precision_camera_anchor = None
        self.precision_base = None
        self.precision_center = None
        self.precision_axis_wait = [0, 0]
        self.pillar_target = None
        self.pillar_preparing = False
        self.pillar_steps = 0
        self.pillar_attempts = {}
        self.pillar_disabled = set()
        self.pillar_landing = None
        self.pillar_last_y = None
        self.pillar_stable = 0


    def _dig_pause_duration(self, target: tuple[int, int, int], completed: int) -> int:
        """Return a reproducible human reaction pause for one completed dig."""
        span = self.dig_pause_max_steps - self.dig_pause_min_steps + 1
        if span <= 1:
            return self.dig_pause_min_steps
        x, y, z = target
        mixed = x * 73_856_093 + y * 19_349_663 + z * 83_492_791 + completed * 2_654_435_761
        return self.dig_pause_min_steps + mixed % span

    def _begin_post_dig_pause_if_complete(self, state: dict) -> None:
        if self.last_dig_target is None:
            return
        active_targets = {
            self._position(target)
            for target in (state.get("targets") or ())
            if target.get("ready") and target.get("target") is not None
        }
        if self.last_dig_target in active_targets:
            return
        completed = int(state.get("completed") or 0)
        self.post_dig_pause_steps = self._dig_pause_duration(
            self.last_dig_target, completed)
        self.last_dig_target = None
        self.target = None

    @staticmethod
    def _angles(direction) -> tuple[float, float]:
        vector = np.asarray(direction, dtype=float)
        vector /= max(float(np.linalg.norm(vector)), 1e-8)
        return math.atan2(vector[0], vector[2]), math.asin(np.clip(vector[1], -1.0, 1.0))

    @staticmethod
    def _wrap(angle: float) -> float:
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _position(record: dict, key: str = "target") -> tuple[int, int, int]:
        value = record[key]
        return int(value["x"]), int(value["y"]), int(value["z"])

    @staticmethod
    def _vector(record: dict, key: str) -> np.ndarray:
        value = record[key]
        return np.asarray([value["x"], value["y"], value["z"]], dtype=float)

    @staticmethod
    def _pointed_position(value) -> tuple[int, int, int] | None:
        if value is None:
            return None
        point = np.asarray(value, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return None
        return tuple(int(round(item)) for item in point)

    def calibration_actions(self):
        probe = 0.05
        return (
            ({"mouse": np.array([probe, 0.0], np.float32)}, "teacher_calibrate_yaw_probe"),
            ({"mouse": np.array([-probe, 0.0], np.float32)}, "teacher_calibrate_yaw_restore"),
            ({"mouse": np.array([0.0, probe], np.float32)}, "teacher_calibrate_pitch_probe"),
            ({"mouse": np.array([0.0, -probe], np.float32)}, "teacher_calibrate_pitch_restore"),
        )

    def set_calibration(self, directions: list[np.ndarray], probe: float = 0.05):
        before_yaw, _ = self._angles(directions[0])
        after_yaw, _ = self._angles(directions[1])
        _, before_pitch = self._angles(directions[2])
        _, after_pitch = self._angles(directions[3])
        self.gain_x = self._wrap(after_yaw - before_yaw) / probe
        self.gain_y = (after_pitch - before_pitch) / probe
        if abs(self.gain_x) < 0.05 or abs(self.gain_y) < 0.05:
            raise RuntimeError(f"Mouse calibration failed: {self.gain_x=}, {self.gain_y=}")

    def choose(self, targets: list[dict], prefer_farthest: bool = False) -> dict | None:
        ready = [target for target in targets if target.get("ready")]
        if self.target is not None:
            retained = next((target for target in ready if self._position(target) == self.target), None)
            if retained is not None:
                return retained
        if not ready:
            self.target = None
            return None
        visible = [target for target in ready if target.get("visible")]
        task = (getattr(self, "_current_task", None) or {})
        family = str(task.get("family") or "")
        ordered_structure = task.get("layout") in {"structure", "staircase"}
        candidates = ready if ordered_structure else (visible or ready)
        if ordered_structure and any("target_order" in target for target in candidates):
            chosen = min(candidates, key=lambda value: (
                int(value.get("target_order") or 99999),
                float(value.get("distance", 999)),
                self._position(value),
            ))
        elif prefer_farthest:
            chosen = max(candidates, key=lambda value: (float(value.get("distance", -1)), self._position(value)))
        else:
            chosen = min(candidates, key=lambda value: (float(value.get("distance", 999)), self._position(value)))
        chosen_position = self._position(chosen)
        if chosen_position != self.target:
            self.high_jump_steps = 0
            self.high_retreat_steps = 0
            self.place_attempt_target = None
            self.place_attempts = 0
            self.place_reposition_steps = 0
            self.place_verify_target = None
            self.place_verify_steps = 0
            self.force_planned_target = None
            self.planned_pose_target = None
            self.planned_pose_settle_steps = 0
            self.local_aim_target = None
            self.local_aim_steps = 0
            self.last_place_target = None
            self.last_place_remaining = None
            self.failed_place_steps = 0
            self.waypoint_last_position = None
            self.waypoint_stuck_steps = 0
            self.waypoint_lateral_steps = 0
            self.scaffold_attempted = False
            self.scaffold_failed = False
        self.target = chosen_position
        return chosen

    def _ray_action(self, state: dict, info: dict, target: dict):
        """Freeze on a current-frame hit while the server ray catches up."""
        if float(target.get("distance", 999)) > self.max_reach:
            return None
        operation = target["operation"]
        field = "under" if operation == "dig" else "above"
        hit = self._pointed_position(info.get(f"pointed_node_{field}"))
        if hit != self.target:
            self.ray_wait_key = None
            self.ray_wait_steps = 0
            return None
        server = (state.get("crosshair") or {}).get(field) or {}
        verified = tuple(server.get(k) for k in ("x", "y", "z")) == self.target
        if not verified:
            key = (self.target, operation)
            if self.ray_wait_key != key:
                self.ray_wait_key, self.ray_wait_steps = key, 0
            self.ray_wait_steps += 1
            if self.ray_wait_steps <= 6:
                return noop_action(), "teacher_ray_confirmation_hold"
            # A permanently inconsistent ray is not permission to click.
            return None
        self.ray_wait_key = None
        self.ray_wait_steps = 0
        self.local_aim_steps = 0
        self.precision_holds = self.precision_reversals = 0
        if operation == "place":
            return self._stable_place_action(state, True)
        return {"dig": 1, "mouse": np.zeros(2, np.float32)}, "teacher_verified_dig"

    def _precision_aim_position(self, target: dict, camera_pos: np.ndarray) -> np.ndarray:
        moved = (self.precision_camera_anchor is None or
                 np.linalg.norm(camera_pos - self.precision_camera_anchor) > .25)
        if self.target != self.precision_key or moved:
            self.precision_key = self.target
            self.precision_camera_anchor = camera_pos.copy()
            self.precision_base = self._vector(target, "aim")
            self.precision_center = self._vector(target, "support" if target.get("support") else "target")
            self.precision_variant = self.precision_holds = self.precision_reversals = 0
            self.precision_last_signs = (0, 0)
            self.precision_axis_wait = [0, 0]
        # The Lua visibility search may nominate different faces on adjacent
        # frames. Keep the chosen surface fixed until this pose is exhausted.
        base = self.precision_base.copy()
        if self.precision_variant == 0:
            return base
        center = self.precision_center
        normal_axis = int(np.argmax(np.abs(base - center)))
        tangents = [axis for axis in range(3) if axis != normal_axis]
        variant = min(self.precision_variant - 1, 3)
        point = base.copy()
        axis = tangents[variant // 2]
        point[axis] = center[axis] + (.18 if variant % 2 == 0 else -.18)
        return point

    def _precision_aim_action(self, yaw_error: float, pitch_error: float):
        mouse = np.array([
            pixel_camera_command(yaw_error, self.gain_x, VIDEO_WIDTH // 2,
                                 response=.42, limit=.08),
            pixel_camera_command(pitch_error, self.gain_y, VIDEO_HEIGHT // 2,
                                 response=.42, limit=.08),
        ], dtype=np.float32)
        # Tiny final corrections are pulses with an observation window, not
        # a stream of accumulated commands against delayed visual feedback.
        for axis, half in enumerate((VIDEO_WIDTH // 2, VIDEO_HEIGHT // 2)):
            if self.precision_axis_wait[axis] > 0:
                self.precision_axis_wait[axis] -= 1
                mouse[axis] = 0.
            elif 0 < abs(float(mouse[axis]) * half) < 3.01:
                self.precision_axis_wait[axis] = 2
        signs = tuple(int(np.sign(v)) for v in mouse)
        self.precision_reversals += sum(a * b < 0 for a, b in zip(signs, self.precision_last_signs))
        self.precision_last_signs = tuple(a or b for a, b in zip(signs, self.precision_last_signs))
        self.precision_holds = self.precision_holds + 1 if not np.any(mouse) else 0
        if self.precision_holds >= 3 or self.precision_reversals >= 3:
            self.precision_holds = self.precision_reversals = 0
            self.precision_last_signs = (0, 0)
            if self.precision_variant < 4:
                self.precision_variant += 1
                return noop_action(), "teacher_aim_surface_retarget"
            self.force_planned_target = self.target
            self.local_aim_steps = 91
            return noop_action(), "teacher_aim_surface_exhausted"
        return {"mouse": mouse}, ("teacher_aim_precision_hold" if not np.any(mouse)
                                   else "teacher_closed_loop_aim")

    def _record_place_action(self, state: dict):
        self.last_place_target = self.target
        remaining = state.get("remaining")
        self.last_place_remaining = int(remaining) if remaining is not None else None
        self.place_verify_target = None
        self.place_verify_steps = 0
        self.release_action = True

    def _stable_place_action(self, state: dict, verified: bool) -> tuple[dict, str] | None:
        if not verified:
            self.place_verify_target = None
            self.place_verify_steps = 0
            return None
        record = next((t for t in state.get("targets", ()) if self._position(t) == self.target), {})
        if self._self_fill(state, record):
            self.pillar_target = self.target
            self.pillar_steps = 0
            self.pillar_preparing = True
            self.pillar_attempts[self.target] = self.pillar_attempts.get(self.target, 0) + 1
            return noop_action(), "teacher_pillar_prepare"
        if self.place_verify_target != self.target:
            self.place_verify_target = self.target
            self.place_verify_steps = 1
            return noop_action(), "teacher_place_target_settle"
        self.place_verify_steps += 1
        if self.place_verify_steps < self.place_settle_steps:
            return noop_action(), "teacher_place_target_settle"
        if self.place_attempt_target == self.target:
            self.place_attempts += 1
        else:
            self.place_attempt_target = self.target
            self.place_attempts = 1
        self._record_place_action(state)
        return {"place": 1, "mouse": np.zeros(2, np.float32)}, "teacher_verified_place"

    @staticmethod
    def _local_move_action(delta: np.ndarray, yaw: float) -> dict:
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-6:
            return {}
        direction = delta / distance
        forward_axis = np.asarray([math.sin(yaw), math.cos(yaw)], dtype=float)
        right_axis = np.asarray([math.cos(yaw), -math.sin(yaw)], dtype=float)
        forward = float(np.dot(direction, forward_axis))
        right = float(np.dot(direction, right_axis))
        action: dict[str, int] = {}
        if abs(forward) >= 0.28:
            action["forward" if forward > 0 else "backward"] = 1
        if abs(right) >= 0.28:
            action["right" if right > 0 else "left"] = 1
        if not action:
            action["forward" if forward >= 0 else "backward"] = 1
        return action

    @staticmethod
    def _actor_scaffolds(state: dict) -> list[dict]:
        scaffolds = list(state.get("scaffold_positions") or ())
        actor_index = state.get("cooperative_actor_index")
        if actor_index not in {0, 1}:
            return scaffolds
        actor = f"agent{actor_index}"
        owned = [value for value in scaffolds if value.get("actor") == actor]
        # Historical environments did not attach scaffold ownership.
        return owned or [value for value in scaffolds if not value.get("actor")]

    def _planned_stand_position(self, state: dict, target: dict) -> np.ndarray | None:
        if state.get("work_position") is not None and state.get("work_position_target") == self._position(target):
            pose = state["work_position"]
            return np.asarray([pose[0], pose[2]], dtype=float)
        task = state.get("task") or {}
        operation = target.get("operation") or task.get("operation")
        layout = task.get("layout")
        family = str(task.get("family") or "")
        actor_index = state.get("cooperative_actor_index")
        actor_name = f"agent{actor_index}" if actor_index is not None else None
        assisting = (actor_name is not None
                     and target.get("original_actor") in {"agent0", "agent1"}
                     and target.get("original_actor") != actor_name)
        target_side = target.get("original_actor") if assisting else None
        opposite_side = (
            target_side == "agent1"
            if target_side in {"agent0", "agent1"}
            else state.get("cooperative_agent_index") == 1
        )
        if operation == "place" and str(task.get("family") or "").startswith("dig_then_fill"):
            origin = state.get("origin") or {}
            target_pos = target["target"]
            target_level = float(target_pos["y"]) - float(origin.get("y", target_pos["y"]))
            own_opposite_side = int(state.get("cooperative_agent_index") or 0) == 1
            if own_opposite_side:
                stand_z = float(target_pos["z"]) + (0.8 if target_level < 0 else 1.2)
            else:
                stand_z = (float(target_pos["z"]) - 0.8 if target_level < 0
                           else float(origin.get("z", target_pos["z"])) - 1.2)
            return np.asarray([
                float(target_pos["x"]), stand_z,
            ], dtype=float)
        if operation == "dig" and (
            layout == "ground_dig"
            or str(task.get("family") or "").startswith("dig_then_fill")
        ):
            origin = state.get("origin") or {}
            target_pos = target["target"]
            target_x = float(target_pos["x"])
            target_z = float(target_pos["z"])
            origin_x = float(origin.get("x", target_x))
            origin_z = float(origin.get("z", target_z))
            active_component = state.get("active_component") or {}
            component_index = int(active_component.get("component_index") or 0)
            components = task.get("components") or ()
            offsets = ()
            if 1 <= component_index <= len(components):
                offsets = components[component_index - 1].get("target_offsets") or ()

            # Work from the exterior x edge of the footprint.  Following every
            # target's z coordinate used to route workers across cells they had
            # already excavated, so a worker could fall into the pit and spend
            # the remainder of the episode trying to reach a surface waypoint.
            all_offsets = task.get("target_offsets") or offsets
            min_offset_x = min((float(offset[0]) for offset in all_offsets), default=0.0)
            max_offset_x = max((float(offset[0]) for offset in all_offsets), default=0.0)
            own_opposite_side = int(state.get("cooperative_agent_index") or 0) == 1
            stand_x = (origin_x + max_offset_x + 0.85 if own_opposite_side
                       else origin_x + min_offset_x - 0.85)
            return np.asarray([stand_x, target_z], dtype=float)
        if operation != "place":
            return None
        if family in {"build_floor", "place_line", "fill_hole"}:
            origin = state.get("origin") or {}
            target_pos = target["target"]
            origin_x = float(origin.get("x", target_pos["x"]))
            all_offsets = task.get("target_offsets") or ((0, 0, 0),)
            min_offset_x = min(float(offset[0]) for offset in all_offsets)
            max_offset_x = max(float(offset[0]) for offset in all_offsets)
            stand_x = (origin_x + max_offset_x + 0.85 if opposite_side
                       else origin_x + min_offset_x - 0.85)
            return np.asarray([stand_x, float(target_pos["z"])], dtype=float)
        vertical_families = {
            "build_wall", "build_column", "build_then_open_doorway", "repair_wall",
        }
        if (layout not in {"structure", "staircase", "wall", "column"}
                and family not in vertical_families and not family.startswith("source_")):
            return None
        origin = state.get("origin") or {}
        origin_z = float(origin.get("z", target["target"]["z"]))
        origin_x = float(origin.get("x", target["target"]["x"]))
        origin_y = float(origin.get("y", target["target"]["y"]))
        target_pos = target["target"]
        target_x = float(target_pos["x"])
        target_z = float(target_pos["z"])
        target_y = float(target_pos["y"])
        actual_target_level = target_y - origin_y
        cooperation_mode = str((task.get("cooperation") or {}).get("mode") or "")
        if family == "build_staircase":
            footprint_offsets = task.get("target_offsets") or ()
            footprint_min_x = min(
                (float(offset[0]) for offset in footprint_offsets), default=0.0
            )
            footprint_max_x = max(
                (float(offset[0]) for offset in footprint_offsets), default=0.0
            )
            stand_x = (
                origin_x + footprint_max_x + 1.15
                if opposite_side
                else origin_x + footprint_min_x - 1.15
            )
            return np.asarray([stand_x, target_z], dtype=float)
        if cooperation_mode == "fixed_left_right":
            actor_index = int(state.get("cooperative_actor_index") or 0)
            stand_x = target_x + (2.0 if actor_index == 1 else -2.0)
            return np.asarray([stand_x, target_z], dtype=float)
        scaffold_positions = self._actor_scaffolds(state)
        if scaffold_positions and target_y - origin_y >= 3:
            scaffold = scaffold_positions[0]
            scaffold_to_target = math.hypot(
                float(scaffold["x"]) - target_x,
                float(scaffold["z"]) - target_z,
            )
            if (scaffold_to_target <= 4.15
                    and ((family == "build_pedestal"
                          and abs(float(scaffold["x"]) - target_x) <= 0.6)
                         or (family != "build_pedestal"
                             and abs(float(scaffold["z"]) - target_z) <= 0.6))):
                return np.asarray([float(scaffold["x"]), float(scaffold["z"])], dtype=float)
        active_component = state.get("active_component") or {}
        component_index = int(active_component.get("component_index") or 0)
        components = task.get("components") or ()
        offsets = ()
        if 1 <= component_index <= len(components):
            offsets = components[component_index - 1].get("target_offsets") or ()
            if offsets:
                component_level = max(float(offset[1]) for offset in offsets)
                target_y = origin_y + component_level
        level = target_y - origin_y
        distance = 2.2 if level <= 2 else 2.8
        if level >= 2:
            all_offsets = offsets or task.get("target_offsets") or ()
            footprint_offsets = task.get("target_offsets") or all_offsets
            side_approach = (
                family == "build_step_pyramid" and actual_target_level >= 2
            ) or (
                family == "build_cuboid" and actual_target_level >= 3
            )
            if side_approach:
                footprint_min_x = min(
                    (float(offset[0]) for offset in footprint_offsets), default=0.0
                )
                footprint_max_x = max(
                    (float(offset[0]) for offset in footprint_offsets), default=0.0
                )
                stand_x = (
                    origin_x + footprint_max_x + 0.85
                    if opposite_side
                    else origin_x + footprint_min_x - 0.85
                )
                # The rear edge is usually occupied by the completed lower
                # tiers. Approach the apex from a clear side face instead.
                return np.asarray([stand_x, target_z], dtype=float)
            min_offset_z = min((float(offset[2]) for offset in all_offsets), default=0.0)
            max_offset_z = max((float(offset[2]) for offset in all_offsets), default=0.0)
            footprint_min_z = min((float(offset[2]) for offset in footprint_offsets), default=min_offset_z)
            footprint_max_z = max((float(offset[2]) for offset in footprint_offsets), default=max_offset_z)
            if family == "build_pedestal" and actual_target_level >= 3:
                stand_z = (
                    origin_z + footprint_max_z + 1.15
                    if opposite_side
                    else origin_z + footprint_min_z - 1.15
                )
                return np.asarray([target_x, stand_z], dtype=float)
            stand_offset = 2.25
            stand_z = (
                origin_z + max(max_offset_z + stand_offset, footprint_max_z + 1.25)
                if opposite_side
                else origin_z + min(min_offset_z - stand_offset, footprint_min_z - 1.25)
            )
            return np.asarray([target_x, stand_z], dtype=float)
        # Most generated build arenas face +z, so standing on the -z side
        # keeps the existing structure in view and avoids walking into it.
        if opposite_side:
            stand_z = target_z + distance
        elif target_z < origin_z - 0.5:
            stand_z = target_z + distance
        else:
            stand_z = target_z - distance
        return np.asarray([target_x, stand_z], dtype=float)

    def _navigate_to_planned_pose(self, state: dict, info: dict, target: dict) -> tuple[dict, str] | None:
        stand = self._planned_stand_position(state, target)
        if stand is None:
            return None
        _, camera_pitch = self._angles(info["cam_dir"])
        player_value = state.get("player_pos") or {}
        camera_pos = np.asarray(info["cam_pos"], dtype=float)
        player = np.asarray([
            float(player_value.get("x", camera_pos[0])),
            float(player_value.get("z", camera_pos[2])),
        ], dtype=float)
        delta = stand - player
        distance = float(np.linalg.norm(delta))
        task = state.get("task") or {}
        origin = state.get("origin") or {}
        target_level = float(target["target"]["y"]) - float(
            origin.get("y", target["target"]["y"])
        )
        side_approach = (
            task.get("family") == "build_step_pyramid" and target_level >= 2
        ) or (
            task.get("family") == "build_cuboid" and target_level >= 3
        ) or task.get("family") == "build_staircase"
        target_visible = bool(target.get("visible"))
        # Sub-node collision and network quantization make the old 0.38 radius
        # unrealistically strict. The subsequent closed-loop ray check still
        # decides whether an interaction is legal.
        settle_radius = 0.85 if target_visible else 0.65
        if camera_pitch < -math.radians(65) and distance > settle_radius:
            return {
                "mouse": np.asarray([0.0, 0.16], dtype=np.float32)
            }, "teacher_planned_pose_restore_view"
        if distance <= settle_radius:
            self.waypoint_last_position = None
            self.waypoint_stuck_steps = 0
            self.waypoint_lateral_steps = 0
            if self.planned_pose_target != self.target:
                self.planned_pose_target = self.target
                self.planned_pose_settle_steps = 2
            if self.planned_pose_settle_steps > 0:
                self.planned_pose_settle_steps -= 1
                return noop_action(), "teacher_planned_pose_settle"
            if self.force_planned_target == self.target:
                self.force_planned_target = None
            return None
        if self.waypoint_lateral_steps > 0:
            self.waypoint_lateral_steps -= 1
            outward = (
                np.asarray([1.0 if state.get("cooperative_agent_index") == 1 else -1.0, 0.0])
                if side_approach else
                np.asarray([0.0, 1.0 if state.get("cooperative_agent_index") == 1 else -1.0])
            )
            current_yaw, _ = self._angles(info["cam_dir"])
            action = self._local_move_action(outward, current_yaw)
            action["jump"] = 1
            action["mouse"] = np.zeros(2, np.float32)
            return action, "teacher_planned_pose_unstick"
        if self.waypoint_last_position is not None:
            moved = float(np.linalg.norm(player - self.waypoint_last_position))
            self.waypoint_stuck_steps = self.waypoint_stuck_steps + 1 if moved < 0.03 else 0
        self.waypoint_last_position = player.copy()
        if self.waypoint_stuck_steps >= 4:
            self.waypoint_stuck_steps = 0
            self.waypoint_lateral_steps = 7
            outward = (
                np.asarray([1.0 if state.get("cooperative_agent_index") == 1 else -1.0, 0.0])
                if side_approach else
                np.asarray([0.0, 1.0 if state.get("cooperative_agent_index") == 1 else -1.0])
            )
            current_yaw, _ = self._angles(info["cam_dir"])
            action = self._local_move_action(outward, current_yaw)
            action["jump"] = 1
            action["mouse"] = np.zeros(2, np.float32)
            return action, "teacher_planned_pose_unstick"
        route_delta = delta.copy()
        if side_approach and abs(delta[0]) > 0.65:
            # First get outside the side wall; changing z while still behind
            # the pyramid drives the player into a completed lower tier.
            route_delta[1] = 0.0
        elif (task.get("layout") in {"structure", "staircase"} and abs(delta[1]) > 1.4):
            # Exit to the current work face before moving sideways. A diagonal
            # line to the next pose often cuts through the structure just built.
            route_delta[0] = 0.0
        desired_yaw = math.atan2(route_delta[0], route_delta[1])
        current_yaw, _ = self._angles(info["cam_dir"])
        yaw_error = self._wrap(desired_yaw - current_yaw)
        action = self._local_move_action(route_delta, current_yaw)
        player_y = float(player_value.get("y", camera_pos[1] - 1.6))
        if (target.get("operation") == "dig"
                and player_y < float(origin.get("y", player_y)) + 0.25):
            action["jump"] = 1
        climbing_scaffold = any(
            float(np.linalg.norm(
                stand - np.asarray([float(value["x"]), float(value["z"])], dtype=float)
            )) <= 0.15
            and player_y < float(value["y"]) + 0.35
            for value in self._actor_scaffolds(state)
        )
        if climbing_scaffold:
            action["jump"] = 1
        if abs(yaw_error) > 0.04 and self.gain_x is not None:
            action["mouse"] = np.array([
                float(np.clip(0.16 * yaw_error / self.gain_x, -0.025, 0.025)), 0.0
            ], np.float32)
        else:
            action["mouse"] = np.zeros(2, np.float32)
        return action, "teacher_planned_pose_direct_move"

    def _scaffold_action(
        self, state: dict, info: dict, camera_pos: np.ndarray, needs_high_waypoint: bool,
        target_level: float,
    ) -> tuple[dict, str] | None:
        if self.scaffold_phase is not None:
            if self.selected_slot != self.scaffold_slot:
                self.selected_slot = self.scaffold_slot
                return {f"slot_{self.scaffold_slot}": 1, "mouse": np.zeros(2, np.float32)}, "teacher_select_scaffold_slot"
            if self.scaffold_phase == "look_down":
                self.scaffold_steps += 1
                _, current_pitch = self._angles(info["cam_dir"])
                if current_pitch <= -math.radians(78) or self.scaffold_steps >= 9:
                    self.scaffold_phase = "jump"
                    self.scaffold_steps = 0
                return {"mouse": np.array([0.0, -0.16], np.float32)}, "teacher_scaffold_look_down"
            if self.scaffold_phase == "jump":
                self.scaffold_click_target = self._pointed_position(info.get("pointed_node_above"))
                self.scaffold_phase = "place"
                self.scaffold_steps = 0
                self.scaffold_place_attempts += 1
                return {"jump": 1, "mouse": np.zeros(2, np.float32)}, "teacher_scaffold_jump"
            if self.scaffold_phase == "place":
                self.scaffold_steps += 1
                target = self.scaffold_click_target
                y = float((state.get("player_pos") or {}).get("y", camera_pos[1] - 1.6))
                client_y = float(info.get("player_pos", [0,y,0])[1])
                above = self._pointed_position(info.get("pointed_node_above"))
                server = (state.get("crosshair") or {}).get("above") or {}
                if (target is not None and above == target
                        and tuple(server.get(k) for k in ("x","y","z")) == target
                        and client_y >= target[1] + .501):
                    self.scaffold_phase = "settle"
                    self.scaffold_steps = self.scaffold_stable = 0
                    self.scaffold_last_y = y
                    return {"place": 1, "mouse": np.zeros(2, np.float32)}, "teacher_scaffold_jump_place"
                if self.scaffold_steps >= 12:
                    self.scaffold_phase = "jump" if self.scaffold_place_attempts < 2 else None
                    self.scaffold_steps = 0
                    self.scaffold_failed = self.scaffold_phase is None
                return noop_action(), "teacher_scaffold_airborne"
            if self.scaffold_phase == "settle":
                self.scaffold_steps += 1
                target = self.scaffold_click_target
                y = float((state.get("player_pos") or {}).get("y", camera_pos[1] - 1.6))
                exists = any(tuple(v.get(k) for k in ("x","y","z")) == target
                             for v in self._actor_scaffolds(state))
                stable = (exists and abs(y - target[1] - .5) < .12
                          and self.scaffold_last_y is not None and abs(y-self.scaffold_last_y)<.04)
                self.scaffold_stable = self.scaffold_stable + 1 if stable else 0
                self.scaffold_last_y = y
                if self.scaffold_stable >= 2:
                    self.scaffold_phase = None
                    self.scaffold_steps = 0
                    return noop_action(), "teacher_scaffold_confirmed"
                if self.scaffold_steps >= 12:
                    self.scaffold_phase = "jump" if self.scaffold_place_attempts < 2 else None
                    self.scaffold_steps = 0
                    self.scaffold_failed = self.scaffold_phase is None
                return noop_action(), "teacher_scaffold_settle"
        scaffold_allowed = bool(((state.get("task") or {}).get("temporary_scaffold") or {}).get("enabled"))
        if (scaffold_allowed and needs_high_waypoint and target_level >= 3
                and not self.scaffold_attempted and not self.scaffold_failed):
            self.scaffold_attempted = True
            self.scaffold_phase = "look_down"
            self.scaffold_steps = 0
            self.scaffold_place_attempts = 0
            return {"mouse": np.zeros(2, np.float32)}, "teacher_scaffold_start"
        return None

    @classmethod
    def needs_cleanup(cls, state: dict) -> bool:
        return bool(cls._actor_scaffolds(state))

    def cleanup_act(self, state: dict, info: dict) -> tuple[dict, str]:
        scaffolds = self._actor_scaffolds(state)
        if not scaffolds:
            self.cleanup_phase = None
            self.cleanup_steps = 0
            return noop_action(), "teacher_scaffold_cleanup_complete"
        scaffold = scaffolds[0]
        target = np.asarray([float(scaffold["x"]), float(scaffold["y"]), float(scaffold["z"])])
        camera_pos = np.asarray(info["cam_pos"], dtype=float)
        player = state.get("player_pos") or {}
        horizontal_distance = math.hypot(
            float(player.get("x", camera_pos[0])) - target[0],
            float(player.get("z", camera_pos[2])) - target[2],
        )
        player_y = float(player.get("y", camera_pos[1] - 1.6))
        if self.cleanup_phase is None:
            self.cleanup_phase = "step_off" if horizontal_distance < 1.15 and player_y > target[1] + 0.2 else "aim"
            self.cleanup_steps = 0
        if self.cleanup_phase == "step_off":
            self.cleanup_steps += 1
            if horizontal_distance >= 1.15 or self.cleanup_steps >= 12:
                self.cleanup_phase = "aim"
                self.cleanup_steps = 0
            return {"backward": 1, "jump": 1, "mouse": np.zeros(2, np.float32)}, "teacher_scaffold_cleanup_step_off"

        if horizontal_distance > 3.0:
            current_yaw, _ = self._angles(info["cam_dir"])
            delta = np.asarray([
                target[0] - float(player.get("x", camera_pos[0])),
                target[2] - float(player.get("z", camera_pos[2])),
            ], dtype=float)
            action = self._local_move_action(delta, current_yaw)
            action["mouse"] = np.zeros(2, np.float32)
            return action, "teacher_scaffold_cleanup_approach"

        under_pos = self._pointed_position(info.get("pointed_node_under"))
        scaffold_pos = tuple(int(axis) for axis in target)
        if under_pos == scaffold_pos and float(np.linalg.norm(target - camera_pos)) <= self.max_reach:
            self.cleanup_steps += 1
            return {"dig": 1, "mouse": np.zeros(2, np.float32)}, "teacher_scaffold_cleanup_dig"
        desired_yaw, desired_pitch = self._angles(target - camera_pos)
        current_yaw, current_pitch = self._angles(info["cam_dir"])
        yaw_error = self._wrap(desired_yaw - current_yaw)
        pitch_error = desired_pitch - current_pitch
        mouse_x = camera_command(yaw_error, self.gain_x, response=.42, limit=.08)
        mouse_y = camera_command(pitch_error, self.gain_y, response=.42, limit=.08)
        if 0 < abs(mouse_x) < 0.004:
            mouse_x = math.copysign(0.004, mouse_x)
        if 0 < abs(mouse_y) < 0.006:
            mouse_y = math.copysign(0.006, mouse_y)
        self.cleanup_steps += 1
        if self.cleanup_steps >= 50:
            self.cleanup_phase = "step_off"
            self.cleanup_steps = 0
        return {"mouse": np.array([mouse_x, mouse_y], np.float32)}, "teacher_scaffold_cleanup_aim"

    def _self_fill(self, state: dict, target: dict) -> bool:
        p = state.get("player_pos") or {}
        t = target.get("target") or {}
        return (bool(t) and self._position(target) not in self.pillar_disabled
                and str((state.get("task") or {}).get("family", "")).startswith("dig_then_fill")
                and target.get("operation") == "place"
                and bool(p) and bool(t)
                and math.hypot(p["x"] - t["x"], p["z"] - t["z"]) < .65
                and t["y"] - 1.0 <= p["y"] < t["y"] + .47)

    def _pillar_tick(self, state: dict, info: dict):
        """One jump, one collision-clear click, then release and verify landing."""
        target = self.pillar_target
        self.pillar_steps += 1
        top = target[1] + .5
        y = float((state.get("player_pos") or {}).get("y", -999))
        client_y = float(info.get("player_pos", [0, y, 0])[1])
        record = next((t for t in state.get("targets", ()) if self._position(t) == target), None)
        if self.pillar_preparing:
            p = state.get("player_pos") or {}
            dx, dz = target[0] - p.get("x",target[0]), target[2] - p.get("z",target[2])
            yaw, pitch = self._angles(info["cam_dir"])
            if self.pillar_steps >= 40:
                self.pillar_disabled.add(target)
                self.pillar_target = None
                self.pillar_preparing = False
                return noop_action(), "teacher_pillar_failed"
            if abs(dx) > .35 or abs(dz) > .35:
                action = self._local_move_action(np.array([dx,dz]),yaw)
                action["mouse"] = np.zeros(2,np.float32)
                return action, "teacher_pillar_center"
            if pitch > -math.radians(88):
                command = pixel_camera_command(-math.radians(89) - pitch, self.gain_y, VIDEO_HEIGHT//2)
                return {"mouse":np.array([0,command],np.float32)}, "teacher_pillar_look_down"
            above = self._pointed_position(info.get("pointed_node_above"))
            if above == target:
                self.pillar_preparing = False
                self.pillar_steps = 0
                return {"jump":1,"mouse":np.zeros(2,np.float32)}, "teacher_pillar_takeoff"
            return noop_action(), "teacher_pillar_prepare"
        if self.pillar_landing is not None:
            stable = (record is None and abs(y - top) < .12 and abs(client_y - top) < .12
                      and self.pillar_last_y is not None and abs(y - self.pillar_last_y) < .04)
            self.pillar_stable = self.pillar_stable + 1 if stable else 0
            self.pillar_last_y = y
            if self.pillar_stable >= 2:
                self.pillar_target = self.pillar_landing = None
                self.target = None
                return noop_action(), "teacher_pillar_landed"
        else:
            server = (state.get("crosshair") or {}).get("above") or {}
            aligned = (tuple(server.get(k) for k in ("x", "y", "z")) == target
                       and self._pointed_position(info.get("pointed_node_above")) == target)
            if record is not None and aligned and client_y >= top + .001:
                self.pillar_landing = target
                self.pillar_steps = 0
                self.pillar_last_y = y
                self.pillar_stable = 0
                return {"place": 1, "mouse": np.zeros(2, np.float32)}, "teacher_pillar_place"
        if self.pillar_steps >= 12:
            if self.pillar_landing is not None or self.pillar_attempts.get(target, 0) >= 2:
                self.pillar_disabled.add(target)
                self.force_planned_target = target
            self.pillar_target = self.pillar_landing = None
            self.place_verify_target = None
            return noop_action(), "teacher_pillar_failed"
        return noop_action(), "teacher_pillar_landing_wait" if self.pillar_landing else "teacher_pillar_airborne"

    def act(self, state: dict, info: dict) -> tuple[dict, str]:
        if self.pillar_target is not None:
            return self._pillar_tick(state, info)
        if self.execution is not None:
            record = next((t for t in state.get("targets", ())
                           if self._position(t) == self.execution_target), None)
            # Lua exports all unfinished owned targets in the active component.
            # An unready target still exists: it is not a completed edit.
            complete = "targets" in state and record is None
            crosshair = (state.get("crosshair") or {}).get("under") or {}
            under = self._pointed_position(info.get("pointed_node_under"))
            aligned = (record is not None and record.get("ready")
                       and under == self.execution_target
                       and (crosshair.get("x"), crosshair.get("y"), crosshair.get("z")) == self.execution_target)
            key, phase = self.execution.tick(completed=complete, aligned=bool(aligned))
            operation = self.execution.operation
            action = noop_action()
            if key is not None:
                action[key] = 1
            if phase not in {"done", "failed"}:
                source = ("teacher_verified_dig" if key == "dig" else
                          f"teacher_post_{operation}_pause" if phase == "cooldown" else
                          "teacher_interaction_verify")
                return action, source
            self.execution = None
            self.execution_target = None
            self.target = None
            if phase == "failed":
                self.failed_place_steps += operation == "place"
                return noop_action(), "teacher_interaction_failed"
        action, source = self._act(state, info)
        if source in {"teacher_verified_dig", "teacher_verified_place"}:
            operation = "dig" if source.endswith("dig") else "place"
            pause = (self._dig_pause_duration(self.target, int(state.get("completed") or 0) + 1)
                     if operation == "dig" else 8)
            self.execution = InteractionExecution(operation, cooldown_steps=pause,
                                                  timeout_steps=120 if operation == "dig" else 18)
            self.execution_target = self.target
            self.execution.tick(completed=False)
            self.last_dig_target = self.last_place_target = None
            self.last_place_remaining = None
            self.release_action = False
        return action, source

    def _act(self, state: dict, info: dict) -> tuple[dict, str]:
        if self.release_action:
            self.release_action = False
            return noop_action(), "teacher_release_action"
        self._begin_post_dig_pause_if_complete(state)
        if self.post_dig_pause_steps > 0:
            self.post_dig_pause_steps -= 1
            return noop_action(), "teacher_post_dig_pause"
        layout = (state.get("task") or {}).get("layout")
        task = state.get("task") or {}
        self._current_task = task
        if self.last_place_target is not None:
            remaining = state.get("remaining")
            current_remaining = int(remaining) if remaining is not None else None
            if (current_remaining is not None and self.last_place_remaining is not None
                    and current_remaining < self.last_place_remaining):
                self.failed_place_steps = 0
            else:
                self.failed_place_steps += 1
            self.last_place_target = None
            self.last_place_remaining = None
        active_component = state.get("active_component") or {}
        component_operation = active_component.get("operation") or task.get("operation")
        desired_slot = int(active_component.get("material_slot") or 1)
        if self.scaffold_phase is None:
            if component_operation == "place" and 1 <= desired_slot <= 9 and desired_slot != self.selected_slot:
                self.selected_slot = desired_slot
                return {f"slot_{desired_slot}": 1, "mouse": np.zeros(2, np.float32)}, "teacher_select_material_slot"
            if component_operation == "dig" and self.selected_slot != 1:
                self.selected_slot = 1
                return {"slot_1": 1, "mouse": np.zeros(2, np.float32)}, "teacher_select_dig_tool"
        component_id = str(active_component.get("component_id") or task.get("family") or "")
        surface_mode = (layout in {"fill_hole", "ground_place"}
                        or component_id in self.GROUND_SURFACE_COMPONENTS)
        candidates = state.get("targets") or []
        ready = [candidate for candidate in candidates if candidate.get("ready")]
        if surface_mode and ready:
            current_row_z = min(self._position(candidate)[2] for candidate in ready)
            if component_id != self.surface_component:
                self.surface_component = component_id
                self.surface_row_z = current_row_z - 1 if component_id == "top_landing" else current_row_z
                self.surface_advance_steps = 0
            if self.surface_row_z is not None and current_row_z > self.surface_row_z:
                current_yaw, _ = self._angles(info["cam_dir"])
                yaw_error = self._wrap(-current_yaw)
                if abs(yaw_error) > 0.06 and self.gain_x is not None:
                    mouse_x = camera_command(yaw_error, self.gain_x, response=.42, limit=.08)
                    return {"mouse": np.array([mouse_x, 0.0], np.float32)}, "teacher_navigate_align"
                origin_y = float((state.get("origin") or {}).get("y", 0))
                target_level = min(self._position(candidate)[1] for candidate in ready) - origin_y
                raised_surface = target_level >= 1
                advance_limit = 6 if raised_surface else 5
                if self.surface_advance_steps < advance_limit:
                    self.surface_advance_steps += 1
                    action = {"forward": 1, "mouse": np.zeros(2, np.float32)}
                    if raised_surface:
                        action["jump"] = 1
                    return action, "teacher_navigate_forward"
                self.surface_row_z = current_row_z
                self.surface_advance_steps = 0
                self.target = None

        visible = [candidate for candidate in ready if candidate.get("visible")]
        family = str(task.get("family") or "")
        ordered_structure = task.get("layout") in {"structure", "staircase"}
        dig_fill = family.startswith("dig_then_fill")
        selectable = ready if ordered_structure or dig_fill else (visible or ready)
        prefer_farthest = False
        if selectable:
            origin_y = float((state.get("origin") or {}).get("y", 0))
            # Excavation must expose the top layer before selecting buried
            # blocks; construction goes bottom-up. A shared min() trapped
            # multi-layer dig/fill recipes aiming through adjacent ground.
            layer_selector = max if component_operation == "dig" else min
            min_level = layer_selector(self._position(candidate)[1] - origin_y for candidate in selectable)
            selectable = [candidate for candidate in selectable
                          if self._position(candidate)[1] - origin_y == min_level]
            z_values = {self._position(candidate)[2] for candidate in selectable}
            if surface_mode:
                selected_z = min(z_values)
                prefer_farthest = True
            elif dig_fill and component_operation == "dig":
                # Agent 0 starts on the -z side. Dig the far row first and
                # retreat toward the spawn side without crossing open holes.
                selected_z = (None if state.get("cooperative_actor_index") is not None
                              else max(z_values))
                prefer_farthest = selected_z is not None
            elif dig_fill and component_operation == "place":
                pipeline = bool((task.get("cooperation") or {}).get("pipeline"))
                # In pipeline mode both agents advance from +z toward -z, with
                # the filler following behind the digger. Sequential mode fills
                # from the opposite edge toward agent 1.
                selected_z = (None if state.get("cooperative_actor_index") is not None
                              else max(z_values) if pipeline else min(z_values))
                prefer_farthest = selected_z is not None
            elif task.get("operation") == "place" and min_level >= 2 and len(z_values) > 1:
                if family == "build_pedestal":
                    selected_z = None
                else:
                    selected_z = (
                        min(z_values) if state.get("cooperative_agent_index") == 1
                        else max(z_values)
                    )
                prefer_farthest = True
            else:
                selected_z = None
            if selected_z is not None:
                selectable = [candidate for candidate in selectable
                              if self._position(candidate)[2] == selected_z]
            side_order = (
                family == "build_step_pyramid" and min_level >= 2
            ) or (
                family == "build_cuboid" and min_level >= 3
            ) or (
                family == "build_staircase"
            )
            if side_order and selectable:
                x_values = {self._position(candidate)[0] for candidate in selectable}
                selected_x = (
                    min(x_values) if state.get("cooperative_agent_index") == 1
                    else max(x_values)
                )
                selectable = [candidate for candidate in selectable
                              if self._position(candidate)[0] == selected_x]
            candidates = selectable
        target = self.choose(candidates, prefer_farthest=prefer_farthest)
        if target is None:
            return noop_action(), "teacher_wait_target"
        if self.gain_x is None or self.gain_y is None:
            raise RuntimeError("Teacher must be calibrated before act()")
        if target["operation"] == "place" and self.failed_place_steps >= 3:
            self.failed_place_steps = 0
            self.place_attempts = 0
            self.place_reposition_steps = 6
            self.planned_pose_target = None
            self.local_aim_steps = 999
            self.force_planned_target = self.target

        camera_pos = np.asarray(info["cam_pos"], dtype=float)
        state_player = state.get("player_pos") or {}
        live_player = np.asarray(info.get("player_pos", ()), dtype=float)
        player = ({"x": float(live_player[0]), "y": float(live_player[1]),
                   "z": float(live_player[2])}
                  if live_player.size >= 3 else state_player)
        player_overlaps_target = (bool(player)
            and abs(float(player["x"]) - self.target[0]) < .9
            and abs(float(player["z"]) - self.target[2]) < .9)
        clear_for_place = not player_overlaps_target
        if self.scaffold_phase is None and (target["operation"] == "dig" or clear_for_place):
            ray_action = self._ray_action(state, info, target)
            if ray_action is not None:
                return ray_action
        desired_pos = self._precision_aim_position(target, camera_pos)
        desired_yaw, desired_pitch = self._angles(desired_pos - camera_pos)
        current_yaw, current_pitch = self._angles(info["cam_dir"])
        yaw_error = self._wrap(desired_yaw - current_yaw)
        pitch_error = desired_pitch - current_pitch
        horizontal_distance = float(np.linalg.norm((desired_pos - camera_pos)[[0, 2]]))
        origin = state.get("origin") or {}
        target_level = float(target["target"]["y"]) - float(origin.get("y", target["target"]["y"]))
        player_value = player
        player_x = float(player_value.get("x", camera_pos[0]))
        player_y = float(player_value.get("y", camera_pos[1] - 1.5))
        player_z = float(player_value.get("z", camera_pos[2]))
        target_x, _, target_z = self._position(target)
        player_target_distance = math.hypot(player_x - target_x, player_z - target_z)
        self_fill = self._self_fill(state, target)
        if target["operation"] == "place" and self.place_reposition_steps > 0 and not self_fill:
            self.place_reposition_steps -= 1
            delta_x = target_x - player_x
            direction = "left" if delta_x <= 0 else "right"
            if self.place_reposition_steps % 3 == 0:
                direction = "backward"
            return {direction: 1, "mouse": np.zeros(2, np.float32)}, "teacher_navigate_reposition_after_failed_place"
        trapped_in_fill_cell = (
            target["operation"] == "place"
            and family.startswith("dig_then_fill")
            and not self_fill
            and player_target_distance < 0.8
            and player_y < float(target["target"]["y"]) - 0.2
        )
        if trapped_in_fill_cell:
            planned_action = self._navigate_to_planned_pose(state, info, target)
            action = dict(planned_action[0]) if planned_action is not None else {"backward": 1}
            if not set(action) - {"mouse"}:
                action["backward"] = 1
            action["jump"] = 1
            action.setdefault("mouse", np.zeros(2, np.float32))
            return action, "teacher_navigate_exit_fill_cell"
        if target["operation"] == "place" and player_overlaps_target and not self_fill:
            cooperative_index = state.get("cooperative_agent_index")
            if cooperative_index in {0, 1}:
                planned_action = self._navigate_to_planned_pose(state, info, target)
                if planned_action is not None:
                    action, _ = planned_action
                    return action, "teacher_navigate_cooperative_collision_clear"
                return {
                    "backward": 1, "jump": 1, "mouse": np.zeros(2, np.float32)
                }, "teacher_navigate_cooperative_collision_clear"
            navigation_error = self._wrap(-current_yaw)
            if abs(navigation_error) > 0.08:
                mouse_x = float(np.clip(0.42 * navigation_error / self.gain_x, -0.08, 0.08))
                return {"mouse": np.array([mouse_x, 0.0], np.float32)}, "teacher_navigate_collision_align"
            direction = "forward" if player_z >= target_z else "backward"
            return {direction: 1, "mouse": np.zeros(2, np.float32)}, "teacher_navigate_collision_clear"
        force_hollow_exit = (
            family == "build_step_pyramid"
            and "_hollow_" in str(task.get("task_id") or "")
            and int(active_component.get("component_index") or 0) == 1
        )
        if force_hollow_exit:
            planned_action = self._navigate_to_planned_pose(state, info, target)
            if planned_action is not None:
                return planned_action
        own_scaffolds = self._actor_scaffolds(state)
        has_own_scaffold = any(
            math.hypot(float(value["x"]) - target_x, float(value["z"]) - target_z) <= 4.15
            and ((family == "build_pedestal"
                  and abs(float(value["x"]) - target_x) <= 0.6)
                 or (family != "build_pedestal"
                     and abs(float(value["z"]) - target_z) <= 0.6))
            and player_y >= float(value["y"]) + 0.35
            for value in own_scaffolds
        )
        direct_high_reachable = (
            target["operation"] == "place"
            and bool(target.get("visible"))
            and float(target.get("distance", 999)) <= self.max_reach
        )
        needs_high_waypoint = (
            target["operation"] == "place"
            and (not target.get("visible")
                 or (target_level >= 3 and not has_own_scaffold and not direct_high_reachable))
        )
        needs_scaffold = (
            target["operation"] == "place"
            and not has_own_scaffold
            and target_level >= 3
            and not direct_high_reachable
        )
        if target["operation"] == "place" and not (
            target_level >= 3 and not has_own_scaffold and not direct_high_reachable
        ):
            early_above_pos = self._pointed_position(info.get("pointed_node_above"))
            crosshair = state.get("crosshair") or {}
            state_above = crosshair.get("above") or {}
            state_above_pos = (int(state_above.get("x", 99999)), int(state_above.get("y", 99999)),
                               int(state_above.get("z", 99999)))
            state_verified = state_above_pos == self.target
            stable_action = self._stable_place_action(
                state,
                state_verified and early_above_pos == self.target
                and float(target.get("distance", 999)) <= self.max_reach,
            )
            if stable_action is not None:
                return stable_action
        planned_stand = self._planned_stand_position(state, target)
        player_plan_position = np.asarray([player_x, player_z], dtype=float)
        at_planned_stand = (
            planned_stand is None
            or float(np.linalg.norm(planned_stand - player_plan_position)) <= 0.8
        )
        scaffold_action = self._scaffold_action(
            state, info, camera_pos,
            needs_scaffold and player_target_distance <= 4.15 and at_planned_stand,
            target_level,
        )
        if scaffold_action is not None:
            return scaffold_action
        can_aim_from_here = (
            target.get("visible")
            and float(target.get("distance", 999)) <= self.max_reach
            and self.force_planned_target != self.target
            and family != "build_staircase"
        )
        if target["operation"] == "place" and self.local_aim_target != self.target:
            self.local_aim_target = self.target
            self.local_aim_steps = 0
        planned_action = None if can_aim_from_here or self_fill else self._navigate_to_planned_pose(state, info, target)
        if planned_action is not None:
            return planned_action
        if target["operation"] == "place":
            self.local_aim_steps += 1
            if self.local_aim_steps > 90 and not self_fill:
                # Integer mouse pixels can oscillate on opposite sides of a
                # narrow placement face even when visibility metadata is stale.
                self.local_aim_steps = 0
                self.place_reposition_steps = 5
                self.force_planned_target = self.target
                delta_x = target_x - player_x
                direction = "left" if delta_x <= 0 else "right"
                return {
                    direction: 1, "mouse": np.zeros(2, np.float32)
                }, "teacher_navigate_reposition_after_aim_oscillation"
        if (needs_high_waypoint and not has_own_scaffold
                and target_level >= 3 and horizontal_distance < 2.6):
            if self.high_jump_steps < 18:
                self.high_jump_steps += 1
                mouse_x = camera_command(yaw_error, self.gain_x, response=.42, limit=.08)
                mouse_y = camera_command(pitch_error, self.gain_y, response=.42, limit=.08)
                if 0 < abs(mouse_x) < 0.004:
                    mouse_x = math.copysign(0.004, mouse_x)
                if 0 < abs(mouse_y) < 0.006:
                    mouse_y = math.copysign(0.006, mouse_y)
                return {"jump": 1, "mouse": np.array([mouse_x, mouse_y], np.float32)}, "teacher_navigate_high_jump_aim"
            self.high_retreat_steps = 10
            self.high_jump_steps = 0
        if self.high_retreat_steps > 0:
            self.high_retreat_steps -= 1
            return {"backward": 1, "mouse": np.zeros(2, np.float32)}, "teacher_navigate_high_retreat"
        if needs_high_waypoint and horizontal_distance > 2.4:
            player_value = state.get("player_pos") or {}
            player_position = np.asarray([
                player_value.get("x", camera_pos[0]), player_value.get("z", camera_pos[2])], dtype=float)
            if self.waypoint_last_position is not None:
                moved = float(np.linalg.norm(player_position - self.waypoint_last_position))
                self.waypoint_stuck_steps = self.waypoint_stuck_steps + 1 if moved < 0.03 else 0
            self.waypoint_last_position = player_position
            if self.waypoint_stuck_steps >= 4:
                self.waypoint_lateral_steps = 8
                self.waypoint_stuck_steps = 0
        elif not needs_high_waypoint or horizontal_distance <= 2.4:
            self.waypoint_last_position = None
            self.waypoint_stuck_steps = 0
            self.waypoint_lateral_steps = 0
        if needs_high_waypoint and self.waypoint_lateral_steps > 0:
            navigation_error = self._wrap(-current_yaw)
            if abs(navigation_error) > 0.08:
                mouse_x = float(np.clip(0.42 * navigation_error / self.gain_x, -0.08, 0.08))
                return {"mouse": np.array([mouse_x, 0.0], np.float32)}, "teacher_navigate_lateral_align"
            self.waypoint_lateral_steps -= 1
            delta_x = desired_pos[0] - camera_pos[0]
            direction = "left" if delta_x <= 0 else "right"
            action = {direction: 1, "mouse": np.zeros(2, np.float32)}
            return action, "teacher_navigate_lateral"
        close_blocked_target = (target["operation"] == "place" and not target.get("visible")
                                and horizontal_distance <= 2.4)
        if close_blocked_target:
            self.close_aim_steps += 1
            if self.close_aim_steps >= 18 and self.close_lateral_steps == 0:
                self.close_lateral_steps = 4
                self.close_aim_steps = 0
            if self.close_lateral_steps > 0:
                self.close_lateral_steps -= 1
                away = np.asarray([player_x - target_x, player_z - target_z], dtype=float)
                if float(np.linalg.norm(away)) < 0.2:
                    away = np.asarray([0.0, -1.0], dtype=float)
                action = self._local_move_action(away, current_yaw)
                action["mouse"] = np.zeros(2, np.float32)
                return action, "teacher_navigate_close_retreat"
        else:
            self.close_aim_steps = 0
            self.close_lateral_steps = 0
        if needs_high_waypoint and horizontal_distance > 2.4:
            horizontal_yaw = math.atan2(desired_pos[0] - camera_pos[0], desired_pos[2] - camera_pos[2])
            navigation_error = self._wrap(horizontal_yaw - current_yaw)
            if abs(navigation_error) > 0.08:
                mouse_x = float(np.clip(0.42 * navigation_error / self.gain_x, -0.08, 0.08))
                return {"mouse": np.array([mouse_x, 0.0], np.float32)}, "teacher_navigate_waypoint_align"
            return {
                "forward": 1, "mouse": np.zeros(2, np.float32)
            }, "teacher_navigate_waypoint"
        # Engine pointing data belongs to the same frame as cam_dir. The Lua
        # state file is retained as a fallback but can lag by one or two steps.
        under_pos = self._pointed_position(info.get("pointed_node_under"))
        above_pos = self._pointed_position(info.get("pointed_node_above"))
        crosshair = state.get("crosshair") or {}
        state_under = crosshair.get("under") or {}
        state_above = crosshair.get("above") or {}
        state_under_pos = (int(state_under.get("x", 99999)), int(state_under.get("y", 99999)),
                           int(state_under.get("z", 99999)))
        state_above_pos = (int(state_above.get("x", 99999)), int(state_above.get("y", 99999)),
                           int(state_above.get("z", 99999)))
        distance = float(target.get("distance", 999))
        if (target["operation"] == "dig" and under_pos == self.target
                and state_under_pos == self.target and distance <= self.max_reach):
            self.last_dig_target = self.target
            return {"dig": 1, "mouse": np.zeros(2, np.float32)}, "teacher_verified_dig"
        if (target["operation"] == "place" and distance <= self.max_reach):
            state_verified = state_above_pos == self.target
            stable_action = self._stable_place_action(
                state, state_verified and above_pos == self.target
            )
            if stable_action is not None:
                return stable_action

        return self._precision_aim_action(yaw_error, pitch_error)
