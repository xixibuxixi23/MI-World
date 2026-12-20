"""Reactive self-defense around an existing task controller."""
from .skills import AttackEntitySkill, SkillTick, SkillStatus
from ..teacher import noop_action


class RetaliatingController:
    def __init__(self, controller, *, memory_steps=120, max_distance=12,
                 attack_interval=5):
        self.controller = controller
        self.memory_steps, self.max_distance = memory_steps, max_distance
        self.attack_interval = attack_interval
        self.seen = set()
        self.skill = None
        self.last_hit = -10000
        self.restore_slot = None
        self.objective = None

    @property
    def selected_target(self):
        return None if self.skill is not None else self.controller.selected_target

    def set_objective(self, objective, snapshot):
        self.objective = objective
        if self.skill is None:
            setter = getattr(self.controller, 'set_objective', None)
            if setter:
                setter(objective, snapshot)

    def tick(self, snapshot):
        own = f'agent{snapshot.agent_index}'
        attacker = None
        for event in list(snapshot.task_state.get('events') or ()) + list(snapshot.task_state.get('attack_events') or ()):
            if event.get('event', 'attack') not in {'attack', 'damage'} or event.get('target') != own:
                continue
            key = (event.get('time_us'), event.get('elapsed'), event.get('source'), event.get('target'), event.get('damage'))
            if key in self.seen:
                continue
            self.seen.add(key)
            if float(event.get('damage') or 0) <= 0:
                continue
            candidate = snapshot.entity(str(event.get('source')))
            if candidate and candidate.alive and candidate.entity_id != own:
                attacker = candidate
        if snapshot.health is not None and snapshot.health <= 0:
            self.skill = None
            return SkillTick(noop_action(), SkillStatus.RUNNING, 'self_defense_dead')
        if attacker and snapshot.position.distance(attacker.position) <= self.max_distance:
            self.last_hit = snapshot.step
            if self.skill is None or self.skill.entity_id != attacker.entity_id:
                if self.skill is None:
                    teacher = getattr(self.controller, 'teacher', None)
                    self.restore_slot = getattr(teacher, 'selected_slot', 1)
                    self.controller.interrupt('attacked: self defense')
                else:
                    self.skill.cancel('new attacker')
                config = getattr(self.controller, 'teacher', None) or getattr(self.controller, 'config', None)
                yaw = getattr(config, 'gain_x', getattr(config, 'yaw_gain', 1.))
                pitch = getattr(config, 'gain_y', getattr(config, 'pitch_gain', 1.))
                self.skill = AttackEntitySkill(
                    attacker.entity_id, yaw_gain=yaw, pitch_gain=pitch,
                    attack_interval=self.attack_interval,
                )
                return SkillTick({'slot_1': 1}, SkillStatus.RUNNING, 'self_defense_equip')
        if self.skill is not None:
            entity = snapshot.entity(self.skill.entity_id)
            expired = snapshot.step - self.last_hit > self.memory_steps
            if entity and entity.alive and not expired and snapshot.position.distance(entity.position) <= self.max_distance:
                result = self.skill.tick(snapshot)
                if result.status == SkillStatus.RUNNING:
                    return SkillTick(result.action, result.status, 'self_defense_attack', result.reason)
            self.skill.cancel('threat ended or unreachable')
            self.skill = None
            # Recreate stale navigation/aim state, but preserve completed world edits.
            self.controller.interrupt('resume after self defense')
            setter = getattr(self.controller, 'set_objective', None)
            if setter:
                setter(self.objective, snapshot)
            return SkillTick({f'slot_{self.restore_slot or 1}': 1}, SkillStatus.RUNNING, 'self_defense_resume')
        return self.controller.tick(snapshot)

    def interrupt(self, reason='interrupted'):
        if self.skill:
            self.skill.cancel(reason)
        self.skill = None
        return self.controller.interrupt(reason)
