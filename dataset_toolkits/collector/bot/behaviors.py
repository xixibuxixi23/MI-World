from __future__ import annotations

import random
from dataclasses import dataclass, replace

from .types import BotSnapshot, EntityState, Vec3
from .controllers import SkillController
from .skills import (
    AttackEntitySkill, FollowEntitySkill, LookAtSkill,
    FleeSkill,
    Skill,
    SkillStatus,
    SkillTick,
    RelativeMoveSkill,
    SneakSignalSkill,
    TerrainEditSkill,
    WaitSkill,
    WanderSkill,
)


def _is_character(entity: EntityState) -> bool:
    """Attachments are render geometry, never combat targets."""
    return str(entity.metadata.get("kind") or "") != "attachment"


@dataclass(frozen=True, slots=True)
class BehaviorConfig:
    seed: int
    yaw_gain: float
    pitch_gain: float
    home_radius: float = 12.0
    notice_radius: float = 10.0
    safe_radius: float = 8.0
    # VoxeLibre rejects player melee damage beyond three world units. Keep a
    # safety margin so latency and the first hit's knockback cannot strand the
    # controller in a red-flash-only contact loop just outside that boundary.
    attack_reach: float = 2.7
    combat_profile: str = "direct_melee"


class BehaviorController(SkillController):
    """Selects skills while SkillController owns interruption and lifecycle."""

    def __init__(self, config: BehaviorConfig):
        super().__init__()
        self.config = config
        self.rng = random.Random(config.seed)
        self.home: Vec3 | None = None
        self.objective = None
        self._objective_key = None

    def set_objective(self, objective, snapshot: BotSnapshot) -> None:
        """Accept a scenario objective without coupling bot code to scenario types."""
        target = getattr(objective, "target", None)
        metadata = getattr(objective, "metadata", {}) or {}
        key = (getattr(objective, "kind", None), target,
               getattr(objective, "region_radius", None),
               tuple(sorted((str(k), repr(v)) for k, v in metadata.items())))
        if key == self._objective_key:
            return
        self.objective = objective
        self._objective_key = key
        replacement = self._objective_skill(snapshot)
        if replacement is not None:
            self.set_skill(replacement, snapshot)
        elif self.skill is not None and self.skill.status == SkillStatus.RUNNING:
            self.skill.cancel("objective changed")
            self.skill = None

    def _objective_skill(self, snapshot: BotSnapshot) -> Skill | None:
        kind = getattr(self.objective, "kind", None)
        target = getattr(self.objective, "target", None)
        metadata = getattr(self.objective, "metadata", {}) or {}
        radius = float(getattr(self.objective, "region_radius", None) or 1.5)
        if kind == "move" and target is not None:
            if snapshot.position.horizontal_distance(target) <= radius:
                return WaitSkill(12)
            from .goals import GoalNear
            from .skills import NavigateSkill
            return NavigateSkill(GoalNear(target, radius=max(0.35, min(radius, 2.5))),
                                 yaw_gain=self.config.yaw_gain, pitch_gain=self.config.pitch_gain, timeout_steps=120,
                                 sprint_distance=0.0 if metadata.get("sprint") else None,
                                 allow_jump=bool(metadata.get("allow_jump", True)),
                                 allow_direct_fallback=False)
        if kind == "follow" and metadata.get("entity_id"):
            return FollowEntitySkill(str(metadata["entity_id"]),
                                     yaw_gain=self.config.yaw_gain, pitch_gain=self.config.pitch_gain,
                                     radius=max(1.0, radius), timeout_steps=180,
                                     sprint=bool(metadata.get("sprint")))
        if kind == "flee" and metadata.get("entity_id"):
            return FleeSkill(str(metadata["entity_id"]), yaw_gain=self.config.yaw_gain,
                             safe_radius=max(3.0, radius), timeout_steps=180)
        if kind == "look_at":
            entity_id = metadata.get("entity_id")
            if entity_id:
                def entity_target(current: BotSnapshot):
                    entity = current.entity(str(entity_id))
                    return None if entity is None else Vec3(
                        entity.position.x, entity.position.y + .9, entity.position.z)
                return LookAtSkill(entity_target, yaw_gain=self.config.yaw_gain,
                                   pitch_gain=self.config.pitch_gain, timeout_steps=50,
                                   response=float(metadata.get("camera_response", .45)),
                                   max_degrees=float(metadata.get(
                                       "camera_max_degrees_per_step", 6.)))
            if target is not None:
                return LookAtSkill(target, yaw_gain=self.config.yaw_gain,
                                   pitch_gain=self.config.pitch_gain, timeout_steps=50,
                                   response=float(metadata.get("camera_response", .45)),
                                   max_degrees=float(metadata.get(
                                       "camera_max_degrees_per_step", 6.)))
        if kind == "wait":
            return WaitSkill(20)
        if kind == "signal_sneak":
            return SneakSignalSkill(int(metadata.get("steps", 12)))
        if kind == "relative_move":
            return RelativeMoveSkill(
                str(metadata["action_key"]),
                distance=(float(metadata["distance"])
                          if metadata.get("distance") is not None else None),
                target=target,
                tolerance=float(metadata.get("tolerance", 1.0)),
                timeout_steps=int(metadata.get("timeout_steps", 105)),
            )
        return None

    def choose_skill(self, snapshot: BotSnapshot) -> Skill:
        raise NotImplementedError

    def tick(self, snapshot: BotSnapshot) -> SkillTick:
        if self.home is None:
            self.home = snapshot.position
        if self.skill is None or self.skill.status in {
            SkillStatus.SUCCESS, SkillStatus.FAILED, SkillStatus.BLOCKED,
            SkillStatus.TIMEOUT, SkillStatus.INTERRUPTED,
        }:
            self.set_skill(self._objective_skill(snapshot) or self.choose_skill(snapshot), snapshot)
        return super().tick(snapshot)


class RoamingBehavior(BehaviorController):
    def __init__(self, config: BehaviorConfig):
        super().__init__(config)
        self._next_edit_places = False

    def _terrain_edit(self) -> TerrainEditSkill:
        placing = self._next_edit_places
        self._next_edit_places = not self._next_edit_places
        return TerrainEditSkill(
            rng=self.rng, yaw_gain=self.config.yaw_gain,
            pitch_gain=self.config.pitch_gain,
            place_probability=1.0 if placing else 0.0,
        )

    @staticmethod
    def _has_successful_dig(snapshot: BotSnapshot) -> bool:
        actor = f"agent{snapshot.agent_index}"
        return any(
            event.get("actor") == actor and event.get("event") == "block_dug"
            for event in snapshot.task_state.get("events") or ()
        )

    def choose_skill(self, snapshot: BotSnapshot) -> Skill:
        assert self.home is not None
        objective_target = getattr(self.objective, "target", None)
        radius = float(getattr(self.objective, "region_radius", None) or 1.5)
        arrival_radius = max(0.35, min(radius, 2.5))
        if (objective_target is not None
                and snapshot.position.horizontal_distance(objective_target) > arrival_radius):
            from .goals import GoalNear
            from .skills import NavigateSkill
            return NavigateSkill(GoalNear(objective_target, radius=arrival_radius),
                                 yaw_gain=self.config.yaw_gain, pitch_gain=self.config.pitch_gain,
                                 timeout_steps=60, allow_direct_fallback=False)
        if getattr(self.objective, "kind", None) == "edit":
            if not self._has_successful_dig(snapshot):
                # Try a random compatible exposed block first. When none exists,
                # the alternating placement creates one cobble fallback.
                return self._terrain_edit()
            # Exactly one confirmed dig per roamer; afterwards it only roams.
            choice = self.rng.random()
            if choice < .35:
                return WaitSkill(self.rng.randint(4, 18))
            return WanderSkill(
                self.home, rng=self.rng, yaw_gain=self.config.yaw_gain,
                pitch_gain=self.config.pitch_gain,
                min_radius=2.5, max_radius=self.config.home_radius,
                timeout_steps=60,
            )
        choice = self.rng.random()
        if choice < 0.22:
            return WaitSkill(self.rng.randint(4, 18))
        if choice < 0.57:
            return self._terrain_edit()
        return WanderSkill(
            self.home, rng=self.rng, yaw_gain=self.config.yaw_gain,
            pitch_gain=self.config.pitch_gain,
            min_radius=2.5, max_radius=self.config.home_radius,
            timeout_steps=60,
        )


class PeacefulBehavior(RoamingBehavior):
    """Observe and wander without editing or attacking; flee from hostiles."""

    def choose_skill(self, snapshot: BotSnapshot) -> Skill:
        assert self.home is not None
        objective_target = getattr(self.objective, "target", None)
        radius = float(getattr(self.objective, "region_radius", None) or 1.5)
        arrival_radius = max(1.0, min(radius, 2.5))
        if (objective_target is not None
                and snapshot.position.horizontal_distance(objective_target) > arrival_radius):
            from .goals import GoalNear
            from .skills import NavigateSkill
            return NavigateSkill(
                GoalNear(objective_target, radius=arrival_radius),
                yaw_gain=self.config.yaw_gain, pitch_gain=self.config.pitch_gain,
                timeout_steps=60, allow_direct_fallback=False,
            )
        if self.rng.random() < .35:
            return WaitSkill(self.rng.randint(6, 24))
        return WanderSkill(
            self.home, rng=self.rng, yaw_gain=self.config.yaw_gain,
            pitch_gain=self.config.pitch_gain,
            min_radius=2.5, max_radius=self.config.home_radius,
            timeout_steps=60,
        )

    @staticmethod
    def _threat(snapshot: BotSnapshot) -> EntityState | None:
        candidates = [
            entity for entity in snapshot.nearby_entities(10.0)
            if entity.metadata.get("hostile") or entity.team == "hostile"
        ]
        return min(
            candidates,
            key=lambda entity: snapshot.position.distance(entity.position),
            default=None,
        )

    def tick(self, snapshot: BotSnapshot) -> SkillTick:
        threat = self._threat(snapshot)
        if threat is not None and not isinstance(self.skill, FleeSkill):
            self.set_skill(FleeSkill(
                threat.entity_id, yaw_gain=self.config.yaw_gain,
                safe_radius=self.config.safe_radius,
            ), snapshot)
        return super().tick(snapshot)


class HostileBehavior(BehaviorController):
    def _target(self, snapshot: BotSnapshot) -> EntityState | None:
        preferred_id = (getattr(self.objective, "metadata", {}) or {}).get("preferred_target")
        preferred = snapshot.entity(str(preferred_id)) if preferred_id else None
        if (preferred is not None and preferred.alive
                and snapshot.position.distance(preferred.position) <= self.config.notice_radius):
            return preferred
        if preferred_id and (getattr(self.objective, "metadata", {}) or {}).get(
                "preferred_target_only"):
            return None
        candidates = [
            entity for entity in snapshot.nearby_entities(self.config.notice_radius)
            if _is_character(entity)
            and entity.team != "hostile"
            and entity.entity_id != f"agent{snapshot.agent_index}"
        ]
        return min(
            candidates,
            key=lambda entity: snapshot.position.distance(entity.position),
            default=None,
        )

    def _attack_skill(self, target: EntityState) -> AttackEntitySkill:
        skeleton = self.config.combat_profile == "skeleton_swordsman"
        return AttackEntitySkill(
            target.entity_id, yaw_gain=self.config.yaw_gain,
            pitch_gain=self.config.pitch_gain, reach=self.config.attack_reach,
            # One observation is roughly one engine action step.  The old 5/6
            # step cadence repeatedly triggered the red hurt animation during
            # VoxeLibre's damage-protection window without changing HP.
            attack_interval=6 if skeleton else 5,
            strafe=skeleton, preferred_min_distance=1.8 if skeleton else 0.0,
        )

    def choose_skill(self, snapshot: BotSnapshot) -> Skill:
        objective_skill = self._objective_skill(snapshot)
        if objective_skill is not None:
            return objective_skill
        target = self._target(snapshot)
        if target is None:
            assert self.home is not None
            return WanderSkill(
                self.home, rng=self.rng, yaw_gain=self.config.yaw_gain,
            pitch_gain=self.config.pitch_gain,
                min_radius=2.0, max_radius=self.config.home_radius,
            )
        return self._attack_skill(target)

    def tick(self, snapshot: BotSnapshot) -> SkillTick:
        if getattr(self.objective, "kind", None) in {"move", "follow", "flee", "look_at", "wait"}:
            return BehaviorController.tick(self, snapshot)
        target = self._target(snapshot)
        active_id = getattr(self.skill, "entity_id", None)
        if target is not None and target.entity_id != active_id:
            self.set_skill(self.choose_skill(snapshot), snapshot)
        return super().tick(snapshot)


class ZombieBehavior(HostileBehavior):
    """Player-slot zombie: direct melee pursuit with its episode sword/axe."""

    def __init__(self, config: BehaviorConfig):
        super().__init__(replace(config, combat_profile="zombie_melee"))


class SkeletonBehavior(HostileBehavior):
    """Player-slot swordsman: strafe in melee and retreat when too close."""

    def __init__(self, config: BehaviorConfig):
        super().__init__(replace(config, combat_profile="skeleton_swordsman", attack_reach=2.7))


class CombatPlayerBehavior(HostileBehavior):
    """Player-side combat policy that never treats friendly players as targets."""

    def _target(self, snapshot: BotSnapshot) -> EntityState | None:
        metadata = getattr(self.objective, "metadata", {}) or {}
        preferred = snapshot.entity(str(metadata.get("preferred_target")))
        if metadata.get("allow_friendly"):
            return preferred if preferred is not None and preferred.alive else None
        if (preferred is not None and preferred.alive
                and (preferred.metadata.get("hostile") or preferred.team == "hostile")):
            return preferred
        candidates = [
            entity for entity in snapshot.nearby_entities(self.config.notice_radius)
            if _is_character(entity)
            and entity.entity_id != f"agent{snapshot.agent_index}"
            and (entity.metadata.get("hostile") or entity.team == "hostile")
        ]
        return min(
            candidates,
            key=lambda entity: snapshot.position.distance(entity.position),
            default=None,
        )


class GuardBehavior(HostileBehavior):
    """Attack hostiles inside the guard radius and otherwise remain near home."""

    def _target(self, snapshot: BotSnapshot) -> EntityState | None:
        home = self.home or snapshot.position
        guard_radius = max(self.config.notice_radius, self.config.home_radius * 1.5)
        candidates = [
            entity for entity in snapshot.entities
            if _is_character(entity)
            and entity.alive
            and (entity.metadata.get("hostile") or entity.team == "hostile")
            and home.distance(entity.position) <= guard_radius
        ]
        return min(
            candidates,
            key=lambda entity: snapshot.position.distance(entity.position),
            default=None,
        )

    def choose_skill(self, snapshot: BotSnapshot) -> Skill:
        target = self._target(snapshot)
        if target is not None:
            return self._attack_skill(target)
        if self.home is not None and snapshot.position.horizontal_distance(self.home) > 2.0:
            from .goals import GoalNear
            from .skills import NavigateSkill
            return NavigateSkill(
                GoalNear(self.home, radius=1.5), yaw_gain=self.config.yaw_gain,
                pitch_gain=self.config.pitch_gain,
            )
        return WaitSkill(self.rng.randint(6, 20))
