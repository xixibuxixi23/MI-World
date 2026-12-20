from __future__ import annotations

import random
import math
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence

from ..bot.types import BotSnapshot, Vec3
from .specs import Role, ScenarioSpec
from .episode_types import validate_episode_type


@dataclass(frozen=True, slots=True)
class RoleObjective:
    kind: str
    target: Vec3 | None = None
    region_radius: float | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProtocolState:
    mode: str
    phase: str
    objectives: tuple[RoleObjective, ...]
    complete: bool = False


class EpisodeProtocol(Protocol):
    @property
    def state(self) -> ProtocolState: ...
    def start(self, snapshots: Sequence[BotSnapshot]) -> ProtocolState: ...
    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState: ...


class TimedProtocol:
    def __init__(self, spec: ScenarioSpec, seed: int, phase_steps: Sequence[tuple[str, int]]):
        self.spec, self.seed = spec, seed
        self.rng = random.Random(seed)
        self.phase_steps = tuple(phase_steps)
        self.started_at = 0
        self.anchor: Vec3 | None = None
        self._state = ProtocolState("uninitialized", "uninitialized", tuple())

    @property
    def state(self) -> ProtocolState:
        return self._state

    def phase_at(self, elapsed: int) -> tuple[str, bool]:
        cursor = 0
        for phase, duration in self.phase_steps:
            cursor += duration
            if elapsed < cursor:
                return phase, False
        return self.phase_steps[-1][0], True

    def start(self, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if len(snapshots) != self.spec.num_agents:
            raise ValueError("snapshot count must match scenario slots")
        self.started_at = min(snapshot.step for snapshot in snapshots)
        positions = [snapshot.position for snapshot in snapshots]
        task_origin = snapshots[0].task_state.get("origin")
        self.anchor = (Vec3.from_value(task_origin) if task_origin else Vec3(
            sum(p.x for p in positions) / len(positions),
            sum(p.y for p in positions) / len(positions),
            sum(p.z for p in positions) / len(positions),
        ))
        return self.update(self.started_at, snapshots)


class FreeEditProtocol(TimedProtocol):
    MODES = ("independent", "encounter_edit", "relay_revisit")

    def __init__(self, spec: ScenarioSpec, seed: int):
        mode = random.Random(seed).choices(self.MODES, weights=(0.30, 0.40, 0.30), k=1)[0]
        phases = {
            "independent": (("explore", 55), ("edit", 95), ("revisit", 50)),
            "encounter_edit": (("approach", 45), ("shared_edit", 115), ("disperse", 40)),
            "relay_revisit": (("lead_edit", 70), ("handoff", 40), ("revisit", 90)),
        }[mode]
        super().__init__(spec, seed, phases)
        self.mode = mode

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, complete = self.phase_at(elapsed)
        objectives = []
        for index in range(self.spec.num_agents):
            sign, lane = (-1 if index % 2 == 0 else 1), index // 2
            if phase in {"approach", "shared_edit", "handoff"}:
                target = Vec3(self.anchor.x + sign * 1.25, self.anchor.y, self.anchor.z + lane * 0.75)
            elif phase in {"disperse", "explore"}:
                target = Vec3(self.anchor.x + sign * (2.5 + lane * 0.5), self.anchor.y,
                              self.anchor.z + sign * 1.5)
            else:
                target = Vec3(self.anchor.x + sign * 2.0, self.anchor.y,
                              self.anchor.z - sign * (1.5 + lane * 0.5))
            # After the timed movement protocol ends, return every unfinished
            # editor to its physical target so completion remains possible.
            # Revisit is an active return to a previously explored patch.  It
            # must include a physical edit; treating it as movement alone left
            # some free-edit actors with no attributable world change.
            kind = "edit" if complete or "edit" in phase or phase == "revisit" else "move"
            if complete:
                # Finish the physical edit locally, not at an unreachable old
                # waypoint. The episode's existing max_steps remains the bound.
                target = snapshots[index].position
            # A 1.25-node arrival radius made agents spend an entire phase
            # fighting sub-node collision on rough terrain. Interaction still
            # uses the teacher's exact ray test, so a wider movement arrival
            # radius preserves correctness and leaves time for physical edits.
            objectives.append(RoleObjective(kind, target, 2.5, {"agent_index": index}))
        edited = {e.get("actor") for s in snapshots for e in s.task_state.get("events", ())
                  if e.get("event") in {"block_dug", "block_placed"}}
        complete = complete and all(f"agent{i}" in edited for i in range(self.spec.num_agents))
        self._state = ProtocolState(self.mode, phase, tuple(objectives), complete)
        return self._state


class BuilderRoamerProtocol(TimedProtocol):
    def __init__(self, spec: ScenarioSpec, seed: int, *, peaceful: bool = False):
        super().__init__(spec, seed, (("observe_build", 80), ("cross_worksite", 140), ("nearby_activity", 80)))
        self.mode = ("peaceful_npc" if peaceful else "cooperative_builder"
                     if all(role == Role.BUILDER for role in spec.roles)
                     else "builder_with_roamer")
        self.task_completed_at: int | None = None
        self.local_edit_targets: dict[int, Vec3] = {}

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, timed_complete = self.phase_at(elapsed)
        task_complete = all(snapshot.task_state.get("status") == "success"
                            for snapshot in snapshots)
        events = [e for snapshot in snapshots
                  for e in snapshot.task_state.get("events", ())]
        edited = {e.get("actor") for e in events
                  if e.get("event") in {"block_dug", "block_placed"}}
        dug = {e.get("actor") for e in events if e.get("event") == "block_dug"}
        # S05/S06 are the regression scenarios used to supervise physical
        # mining. A placement must not satisfy their roamer completion gate.
        required_roamer_events = dug if self.spec.scenario_id in {"S05", "S06"} else edited
        pending_roamers = {i for i, role in enumerate(self.spec.roles)
                           if role == Role.ROAMER
                           and f"agent{i}" not in required_roamer_events}
        complete = timed_complete and task_complete and not pending_roamers
        # Pure construction has no roaming context to wait for. Keep a short
        # result shot instead of padding fast builds with a 300-step patrol.
        pure_builders = all(role == Role.BUILDER for role in self.spec.roles)
        if pure_builders:
            if not task_complete:
                self.task_completed_at = None
            elif self.task_completed_at is None:
                self.task_completed_at = step
            complete = (task_complete and self.task_completed_at is not None
                        and step - self.task_completed_at >= 30)
            if task_complete:
                phase = "inspect_result"
        task = snapshots[0].task_state.get("task") or {}
        offsets = task.get("target_offsets") or ((0, 0, 0),)
        result_center = Vec3(
            self.anchor.x + sum(float(o[0]) for o in offsets) / len(offsets),
            self.anchor.y + sum(float(o[1]) for o in offsets) / len(offsets),
            self.anchor.z + sum(float(o[2]) for o in offsets) / len(offsets),
        )
        # Keep non-builders outside the construction pad.  A single direct
        # waypoint on the opposite side made the navigator cut through the
        # active build; with two roamers this frequently body-blocked both
        # teachers.  The phase below uses two exterior legs around the pad.
        edit_offset_x = max(abs(float(offset[0])) for offset in offsets) + 4.5
        edit_offset_z = max(abs(float(offset[2])) for offset in offsets) + 4.5
        objectives = []
        for index, role in enumerate(self.spec.roles):
            if role == Role.BUILDER:
                if task_complete and pure_builders:
                    objectives.append(RoleObjective(
                        "look_at", result_center,
                        metadata={"post_task": True, "language_supervision": False}))
                elif task_complete and not timed_complete:
                    patrol = (elapsed // 35 + index * 2) % 4
                    offsets = ((0.0, -3.5), (3.5, 0.0), (0.0, 3.5), (-3.5, 0.0))
                    dx, dz = offsets[patrol]
                    objectives.append(RoleObjective(
                        "move", Vec3(self.anchor.x + dx, self.anchor.y, self.anchor.z + dz),
                        1.1, {"post_task": True, "language_supervision": False,
                              "patrol_index": patrol},
                    ))
                else:
                    objectives.append(RoleObjective("build"))
                continue
            side = -1 if index % 2 == 0 else 1
            lane = max(0, index - 2) * .75
            if phase == "observe_build":
                target = Vec3(self.anchor.x + side * (edit_offset_x + lane), self.anchor.y + 1,
                              self.anchor.z + edit_offset_z)
                kind, radius = "reactive_wander", 1.5
            elif phase == "cross_worksite":
                # Route around two exterior edges rather than asking A* for a
                # straight line through the active build.
                if elapsed < 150:
                    target = Vec3(self.anchor.x + side * (edit_offset_x + lane),
                                  self.anchor.y + 1, self.anchor.z - edit_offset_z)
                else:
                    target = Vec3(self.anchor.x - side * (edit_offset_x + lane),
                                  self.anchor.y + 1, self.anchor.z - edit_offset_z)
                kind, radius = "move", 1.5
            else:
                # Perform the physical edits outside the four-node protected
                # worksite halo, where they add context without blocking the
                # language-conditioned construction.
                target = Vec3(self.anchor.x - side * (edit_offset_x + lane), self.anchor.y + 1,
                              self.anchor.z + side * edit_offset_z)
                kind, radius = ("reactive_wander" if role == Role.PEACEFUL_NPC else "edit"), 1.5
            if timed_complete and index in pending_roamers:
                # Finish a real edit near the actor rather than repeatedly
                # navigating to an old waypoint. The behavior still excludes
                # protected construction cells; max_steps bounds all retries.
                if index not in self.local_edit_targets:
                    here = snapshots[index].position
                    xs = [self.anchor.x + float(o[0]) for o in (task.get("target_offsets") or ((0,0,0),))]
                    zs = [self.anchor.z + float(o[2]) for o in (task.get("target_offsets") or ((0,0,0),))]
                    # The server forbids edits inside a two-node worksite halo.
                    # A local fallback in that halo can never succeed, even
                    # after the builders finish. Leave room for adjacent edits.
                    if min(xs)-3 <= here.x <= max(xs)+3 and min(zs)-3 <= here.z <= max(zs)+3:
                        candidates = (Vec3(min(xs)-5, here.y, here.z),
                                      Vec3(max(xs)+5, here.y, here.z),
                                      Vec3(here.x, here.y, min(zs)-5),
                                      Vec3(here.x, here.y, max(zs)+5))
                        here = min(candidates, key=lambda p: p.horizontal_distance(here))
                    self.local_edit_targets[index] = here
                target = self.local_edit_targets[index]
                kind, radius = "edit", 1.0
            objectives.append(RoleObjective(kind, target, radius))
        self._state = ProtocolState(self.mode, phase, tuple(objectives), complete)
        return self._state


class CombatProtocol(TimedProtocol):
    def __init__(self, spec: ScenarioSpec, seed: int,
                 native_hostile_target: str | None = None):
        phases = (("acquire", 80), ("engage", 400), ("resolve", 120)) if spec.protocol == "builder_defense" else (
            ("acquire", 35), ("engage", 130), ("resolve", 35))
        super().__init__(spec, seed, phases)
        self.native_hostile_target = native_hostile_target

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, complete = self.phase_at(elapsed)
        task_complete = all(snapshot.task_state.get("status") == "success"
                            for snapshot in snapshots)
        defender_slot = next((index for index, role in enumerate(self.spec.roles)
                              if role == Role.DEFENDER_NPC), None)
        combat_player_slots = [
            index for index, role in enumerate(self.spec.roles)
            if role == Role.COMBAT_PLAYER
        ]
        objectives = []
        for index, role in enumerate(self.spec.roles):
            if role == Role.BUILDER and task_complete and not complete:
                patrol = (elapsed // 45 + index * 2) % 4
                offsets = ((0.0, -3.5), (3.5, 0.0), (0.0, 3.5), (-3.5, 0.0))
                dx, dz = offsets[patrol]
                objectives.append(RoleObjective(
                    "move", Vec3(self.anchor.x + dx, self.anchor.y, self.anchor.z + dz),
                    1.1, {"post_task": True, "language_supervision": False,
                          "patrol_index": patrol},
                ))
            else:
                kind = ("build" if role == Role.BUILDER else "defend"
                        if role == Role.DEFENDER_NPC else "attack_hostile"
                        if role == Role.COMBAT_PLAYER else "attack_player")
                hostile_opponent = (defender_slot if defender_slot is not None else
                                    combat_player_slots[0] if combat_player_slots else None)
                metadata = ({"preferred_target": f"agent{hostile_opponent}",
                             "preferred_target_only": self.spec.protocol == "builder_defense"}
                            if role == Role.HOSTILE_NPC and hostile_opponent is not None else
                            {"preferred_target": self.native_hostile_target}
                            if role == Role.COMBAT_PLAYER and self.native_hostile_target else {})
                objectives.append(RoleObjective(kind, self.anchor, 10.0, metadata))
        objectives = tuple(objectives)
        self._state = ProtocolState("combat", phase, objectives, complete)
        return self._state


class SocialMovementProtocol(TimedProtocol):
    """Solaris-style social movement activities for two to four actors."""

    PHASES = {
        "straight_line_walk": (("approach", 65), ("pass", 65), ("look_back", 70)),
        "chase": (("escape", 170), ("regroup", 50)),
        # One eight-point lap on the certified radius-two ring has only about
        # 5.4 voxels of chord travel. Record one and a half laps so every actor
        # contributes substantial motion instead of passing only after A* detours.
        "orbit": tuple((f"checkpoint_{index}", 30) for index in range(12)),
        # S11 keeps the collision-free spawn ring fixed while every camera
        # visits the other three actors twice. This isolates appearance from
        # pose and world changes and keeps actors close in frame.
        "appearance_turntable": tuple((f"look_{index}", 24) for index in range(6)),
        "walk_look": (("walk_1", 45), ("look_1", 25), ("walk_2", 45),
                      ("look_2", 25), ("walk_3", 45), ("look_3", 25)),
        "walk_look_away": (("eye_contact", 40), ("look_away", 40),
                            ("walk_away", 80), ("reacquire", 40)),
    }

    def __init__(self, spec: ScenarioSpec, seed: int, episode_type: str):
        validate_episode_type(spec.scenario_id, episode_type)
        super().__init__(spec, seed, self.PHASES[episode_type])
        self.episode_type = episode_type
        self.initial_positions: tuple[Vec3, ...] = ()
        self.walk_phase_index = 0
        self.walk_phase_started = 0

    def start(self, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        self.initial_positions = tuple(snapshot.position for snapshot in snapshots)
        self.walk_phase_index = 0
        self.walk_phase_started = min(snapshot.step for snapshot in snapshots)
        # The backend task origin has passed natural-site validation. The
        # geometric actor midpoint may be water or a cliff when an asymmetric
        # three-player ring is fitted around a large task footprint.
        return super().start(snapshots)

    @staticmethod
    def _unit(a: Vec3, b: Vec3) -> tuple[float, float]:
        dx, dz = b.x - a.x, b.z - a.z
        norm = max(math.hypot(dx, dz), 1e-6)
        return dx / norm, dz / norm

    @staticmethod
    def _look(index: int, other: int) -> RoleObjective:
        return RoleObjective("look_at", metadata={"entity_id": f"agent{other}",
                                                   "agent_index": index})

    def _quarter_turn_destination(self, position: Vec3, turns: int = 1) -> Vec3:
        """Rotate a position around the certified site without crossing its centre."""
        assert self.anchor is not None
        dx = position.x - self.anchor.x
        dz = position.z - self.anchor.z
        turns %= 4
        for _ in range(turns):
            dx, dz = dz, -dx
        return Vec3(self.anchor.x + dx, position.y, self.anchor.z + dz)

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None or not self.initial_positions:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, complete = self.phase_at(elapsed)
        count = self.spec.num_agents
        objectives: list[RoleObjective] = []
        if self.episode_type == "straight_line_walk":
            walker = self.seed % count
            observer = (walker + 1) % count
            ux, uz = self._unit(self.initial_positions[walker], self.initial_positions[observer])
            distance = 2.0 if phase == "approach" else 7.0
            destination = Vec3(self.initial_positions[observer].x + ux * distance,
                               self.initial_positions[walker].y,
                               self.initial_positions[observer].z + uz * distance)
            for index in range(count):
                objectives.append(RoleObjective("move", destination, 1.2)
                                  if index == walker and phase != "look_back"
                                  else self._look(index, walker if index != walker else observer))
        elif self.episode_type == "chase":
            runner = self.seed % count
            chaser = (runner + 1) % count
            # Long straight flee goals routinely leave the inspected terrain
            # patch and run into water, trees, or cliffs.  A moving waypoint
            # around the certified site produces the same pursuit interaction
            # while keeping both trajectories executable on natural terrain.
            checkpoint = min(3, elapsed // 42)
            initial = self.initial_positions[runner]
            start_angle = math.atan2(initial.x - self.anchor.x,
                                     initial.z - self.anchor.z)
            angle = start_angle + math.pi * (checkpoint + 1) / 2.0
            destination = Vec3(self.anchor.x + 2.5 * math.sin(angle), initial.y,
                               self.anchor.z + 2.5 * math.cos(angle))
            chase_angle = start_angle + math.pi * checkpoint / 2.0
            chase_destination = Vec3(
                self.anchor.x + 2.5 * math.sin(chase_angle),
                self.initial_positions[chaser].y,
                self.anchor.z + 2.5 * math.cos(chase_angle),
            )
            for index in range(count):
                if phase == "escape" and index == runner:
                    objectives.append(RoleObjective("move", destination, 0.6, {
                        "entity_id": f"agent{chaser}", "sprint": True}))
                elif phase == "escape" and index == chaser:
                    # Follow the runner's preceding waypoint. A pure distance
                    # radius lets the chaser idle near the centre of a circular
                    # route; the lagged goal creates an actual pursuit path.
                    objectives.append(RoleObjective("move", chase_destination, 0.6,
                                                    metadata={"entity_id": f"agent{runner}",
                                                              "sprint": True}))
                else:
                    objectives.append(self._look(index, runner if index != runner else chaser))
        elif self.episode_type == "orbit":
            checkpoint = min(11, elapsed // 30)
            # Movement gets most of each checkpoint. Nine observation frames
            # of looking left too little time for A* turns in 3/4-player runs.
            looking = elapsed % 30 >= 25
            # Site selection certifies the cardinal and diagonal cells two
            # nodes from the anchor. Keeping the circuit on that tested ring
            # avoids sending actors toward unchecked banks and trees.
            orbit_radius = 2.0
            for index in range(count):
                if looking:
                    objectives.append(self._look(index, (index + 1) % count))
                else:
                    angle = 2 * math.pi * (checkpoint / 8.0 + index / count)
                    objectives.append(RoleObjective(
                        "move", Vec3(self.anchor.x + orbit_radius * math.sin(angle),
                                     self.initial_positions[index].y,
                                     self.anchor.z + orbit_radius * math.cos(angle)), 1.0,
                        {"checkpoint": int(checkpoint), "orbit_radius": orbit_radius}))
        elif self.episode_type == "appearance_turntable":
            checkpoint = min(5, elapsed // 24)
            offset = checkpoint % (count - 1) + 1
            for index in range(count):
                objectives.append(self._look(index, (index + offset) % count))
        elif self.episode_type == "walk_look":
            # Walk to terrain-certified initial positions, not an unchecked
            # radius around the origin. Phase time alone cannot prove arrival.
            cycle = min(2, self.walk_phase_index // 2)
            looking = self.walk_phase_index % 2 == 1
            # Two actors cannot reliably exchange opposite spawn points: they
            # meet head-on and one can pin the other.  Move both clockwise on
            # the already site-checked radius instead, preserving separation.
            destinations = ([self._quarter_turn_destination(position, cycle + 1)
                             for position in self.initial_positions]
                            if count == 2 else
                            [self.initial_positions[(index + cycle + 1) % count]
                             for index in range(count)])
            if not looking and self.walk_phase_index < 6:
                arrived = all(snapshot.position.horizontal_distance(destination) <= 1.0
                              for snapshot, destination in zip(snapshots, destinations))
                # A blocked goal must not pin the whole episode forever.  The
                # validator still rejects any actor that failed to traverse,
                # while the next waypoint gives navigation a chance to recover.
                move_elapsed = step - self.walk_phase_started
                if ((arrived and move_elapsed >= 15) or move_elapsed >= 80):
                    self.walk_phase_index += 1
                    self.walk_phase_started = step
            elif looking and step - self.walk_phase_started >= 25:
                self.walk_phase_index += 1
                self.walk_phase_started = step
            complete = self.walk_phase_index >= 6
            cycle = min(2, self.walk_phase_index // 2)
            looking = complete or self.walk_phase_index % 2 == 1
            phase = f"{'look' if looking else 'walk'}_{cycle + 1}"
            destinations = ([self._quarter_turn_destination(position, cycle + 1)
                             for position in self.initial_positions]
                            if count == 2 else
                            [self.initial_positions[(index + cycle + 1) % count]
                             for index in range(count)])
            for index in range(count):
                if looking:
                    objectives.append(self._look(index, (index + 1) % count))
                else:
                    destination = destinations[index]
                    objectives.append(RoleObjective("move", destination, 0.5,
                                                    {"iteration": int(cycle)}))
        else:  # walk_look_away
            for index in range(count):
                other = (index + 1) % count
                if phase in {"eye_contact", "reacquire"}:
                    objectives.append(self._look(index, other))
                    continue
                # Rotate actors onto other spawn points. Every destination was
                # already certified standable by natural-site selection. This
                # keeps the movement feasible on cliffs and riverbanks while
                # still making each actor disengage from the one they watched.
                if count == 2:
                    # Opposite actors cannot swap through the centre without
                    # meeting head-on, so route both around a quarter turn.
                    away = self._quarter_turn_destination(self.initial_positions[index])
                else:
                    # Use only exact, server-certified spawn positions. Two
                    # successive legs keep asymmetric 3/4-player layouts from
                    # giving one actor a marginal displacement.
                    leg = 0 if elapsed < 120 else 1
                    destination_index = (index - 1 - leg) % count
                    away = self.initial_positions[destination_index]
                objectives.append(RoleObjective("look_at", away, metadata={"look_away": True})
                                  if phase == "look_away"
                                  else RoleObjective("move", away, 0.5, {"look_away": True}))
        self._state = ProtocolState(self.episode_type, phase, tuple(objectives), complete)
        return self._state


class PvpProtocol(TimedProtocol):
    def __init__(self, spec: ScenarioSpec, seed: int):
        validate_episode_type(spec.scenario_id, "pvp")
        super().__init__(spec, seed, (("acquire", 35), ("duel", 150), ("resolve", 35)))
        self.initial_positions: tuple[Vec3, ...] = ()

    def start(self, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        self.initial_positions = tuple(snapshot.position for snapshot in snapshots)
        return super().start(snapshots)

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, complete = self.phase_at(elapsed)
        players = [index for index, role in enumerate(self.spec.roles)
                   if role == Role.COMBAT_PLAYER]
        objectives = []
        for index, role in enumerate(self.spec.roles):
            if role != Role.COMBAT_PLAYER or len(players) < 2:
                if phase == "resolve" or self.anchor is None:
                    objectives.append(RoleObjective("look_at", metadata={
                        "entity_id": f"agent{players[0]}" if players else "agent0",
                        "spectator": True,
                    }))
                else:
                    checkpoint = (elapsed // 35 + index) % 4
                    angle = checkpoint * math.pi / 2
                    objectives.append(RoleObjective(
                        "move", Vec3(self.anchor.x + 5 * math.sin(angle), self.anchor.y,
                                     self.anchor.z + 5 * math.cos(angle)), 1.25,
                        {"spectator": True, "checkpoint": int(checkpoint)}))
                continue
            opponent = players[1] if index == players[0] else players[0]
            if phase == "resolve":
                objectives.append(RoleObjective("look_at",
                    metadata={"entity_id": f"agent{opponent}"}))
            elif phase == "acquire":
                # Establish visible displacement before either duelist can be
                # killed. Rotate each initial radial vector by 90 degrees so
                # the two players take opposite, terrain-local flank routes.
                initial = self.initial_positions[index]
                dx, dz = initial.x - self.anchor.x, initial.z - self.anchor.z
                norm = max(math.hypot(dx, dz), 1e-6)
                objectives.append(RoleObjective(
                    "move", Vec3(self.anchor.x + 3.5 * dz / norm,
                                 self.initial_y(index, snapshots),
                                 self.anchor.z - 3.5 * dx / norm), 1.0,
                    {"combat_strafe": True, "acquire_flank": True}))
            elif phase == "duel" and (elapsed - 35) % 50 < 18:
                # Interleave short flanking movements with attacks. Continuous
                # attack objectives made both players stand in their spawn
                # cells and trade hits for the whole clip.
                ordinal = players.index(index)
                cycle = max(0, (elapsed - 35) // 50)
                angle = 2 * math.pi * ((ordinal / 2.0) + cycle / 6.0)
                objectives.append(RoleObjective(
                    "move", Vec3(self.anchor.x + 3.25 * math.sin(angle),
                                 self.initial_y(index, snapshots),
                                 self.anchor.z + 3.25 * math.cos(angle)), 1.0,
                    {"combat_strafe": True, "cycle": int(cycle)}))
            else:
                objectives.append(RoleObjective("attack_player", self.anchor, 10.0, {
                    "preferred_target": f"agent{opponent}", "allow_friendly": True,
                }))
        self._state = ProtocolState("pvp", phase, tuple(objectives), complete)
        return self._state

    @staticmethod
    def initial_y(index: int, snapshots: Sequence[BotSnapshot]) -> float:
        return snapshots[index].position.y


class TaskActivityProtocol(TimedProtocol):
    """Named upper-level phases for the five task-driven Solaris activities."""

    PHASES = {
        "build_tower": (("foundation", 80), ("raise_towers", 320), ("inspect", 80)),
        "mine_together": (("approach", 60), ("mine_inward", 340), ("meet", 60)),
        "tower_bridge": (("raise_towers", 300), ("span_bridge", 300), ("inspect", 80)),
        "build_house": (("walls", 420), ("roof", 380), ("inspect", 80)),
        "collector": (("survey", 80), ("harvest", 480), ("regroup", 60)),
    }

    def __init__(self, spec: ScenarioSpec, seed: int, episode_type: str):
        validate_episode_type(spec.scenario_id, episode_type)
        super().__init__(spec, seed, self.PHASES[episode_type])
        self.episode_type = episode_type
        self.task_completed_at: int | None = None

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, timed_complete = self.phase_at(elapsed)
        task_complete = all(snapshot.task_state.get("status") == "success"
                            for snapshot in snapshots)
        component = snapshots[0].task_state.get("active_component") or {}
        component_id = str(component.get("component_id") or "")
        if task_complete:
            phase = {
                "build_tower": "inspect", "mine_together": "meet",
                "tower_bridge": "inspect", "build_house": "inspect",
                "collector": "regroup",
            }[self.episode_type]
        elif self.episode_type == "build_house" and "roof" in component_id:
            phase = "roof"
        elif self.episode_type == "tower_bridge":
            phase = ("span_bridge" if "bridge_" in component_id
                     and "towers" not in component_id else "raise_towers")
        elif self.episode_type == "build_tower":
            phase = "foundation" if component_id.endswith("level_1") else "raise_towers"
        elif self.episode_type == "mine_together":
            phase = "approach" if elapsed < 20 else "mine_inward"
        elif self.episode_type == "collector":
            phase = "survey" if elapsed < 20 else "harvest"
        if task_complete and self.task_completed_at is None:
            self.task_completed_at = step
        post_task_steps = 100 if self.episode_type == "mine_together" else 30
        post_task_complete = (
            self.task_completed_at is not None
            and step - self.task_completed_at >= post_task_steps
        )
        objectives = []
        for index in range(self.spec.num_agents):
            if task_complete:
                objectives.append(RoleObjective(
                    "look_at", metadata={"entity_id": f"agent{(index + 1) % self.spec.num_agents}",
                                         "post_task": True, "language_supervision": False}))
            else:
                objectives.append(RoleObjective("build", metadata={
                    "episode_type": self.episode_type, "activity_phase": phase}))
        # End a fast successful activity after a short shared-result shot. The
        # phase durations remain a ceiling for slow builds, not mandatory idle
        # footage after a collector has already finished.
        self._state = ProtocolState(
            self.episode_type, phase, tuple(objectives),
            task_complete and post_task_complete)
        return self._state


def make_protocol(
    spec: ScenarioSpec, seed: int, episode_type: str | None = None,
    eval_branch: str | None = None,
) -> EpisodeProtocol:
    if eval_branch is not None:
        from .eval_suites import make_eval_protocol
        return make_eval_protocol(spec, seed, eval_branch)
    if episode_type in SocialMovementProtocol.PHASES:
        return SocialMovementProtocol(spec, seed, episode_type)
    if episode_type == "pvp":
        return PvpProtocol(spec, seed)
    if episode_type in TaskActivityProtocol.PHASES:
        return TaskActivityProtocol(spec, seed, episode_type)
    if episode_type is not None:
        validate_episode_type(spec.scenario_id, episode_type)
    if spec.protocol == "free_edit": return FreeEditProtocol(spec, seed)
    if spec.protocol == "builder_roamer": return BuilderRoamerProtocol(spec, seed)
    if spec.protocol == "peaceful_npc": return BuilderRoamerProtocol(spec, seed, peaceful=True)
    if spec.protocol in {"combat", "builder_defense"}:
        return CombatProtocol(spec, seed)
    return BuilderRoamerProtocol(spec, seed)
