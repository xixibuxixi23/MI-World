from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ..bot.types import BotSnapshot
from ..bot.retaliation import RetaliatingController
from .specs import Role
from ..teacher import noop_action
from .factory import ScenarioBundle
from .protocols import ProtocolState


class ScenarioRunner:
    """Produces one aligned physical action for every scenario slot."""

    def __init__(self, bundle: ScenarioBundle):
        self.bundle, self.started, self.protocol_state = bundle, False, None
        self.controllers = tuple(
            RetaliatingController(c) if role in {Role.BUILDER, Role.ROAMER, Role.COMBAT_PLAYER} else c
            for c, role in zip(bundle.controllers, bundle.spec.roles))
        count = bundle.spec.num_agents
        self._last_jump_step = [-10_000] * count
        self._jump_run = [0] * count

    def _humanize_jump(self, index: int, action: dict, snapshot: BotSnapshot) -> dict:
        """Turn held jump from any controller into grounded two-frame pulses."""
        if not action.get("jump"):
            self._jump_run[index] = 0
            return action
        last = self._last_jump_step[index]
        continuing = snapshot.step == last + 1 and self._jump_run[index] < 2
        cooled_down = snapshot.step - last >= 10 and abs(snapshot.velocity.y) < 0.08
        if continuing or cooled_down:
            self._jump_run[index] = self._jump_run[index] + 1 if continuing else 1
            self._last_jump_step[index] = snapshot.step
            return action
        filtered = dict(action)
        filtered.pop("jump", None)
        return filtered

    def _snapshots(self, step: int, task_state: Mapping, info: Mapping, selected_slots: Sequence[int]) -> tuple[BotSnapshot, ...]:
        return tuple(BotSnapshot.from_runtime(
            index, step, task_state, info, selected_slot=int(selected_slots[index]),
        ) for index in range(self.bundle.spec.num_agents))

    def tick(
        self, *, step: int, task_state: Mapping, info: Mapping,
        selected_slots: Sequence[int] | None = None,
    ) -> tuple[list[dict], list[str], ProtocolState]:
        slots = tuple((0,) * self.bundle.spec.num_agents if selected_slots is None else selected_slots)
        if len(slots) != self.bundle.spec.num_agents:
            raise ValueError("selected slot count must match scenario slots")
        snapshots = self._snapshots(step, task_state, info, slots)
        self.protocol_state = self.bundle.protocol.start(snapshots) if not self.started else self.bundle.protocol.update(step, snapshots)
        self.started = True
        actions, sources = [], []
        for index, (controller, snapshot, objective) in enumerate(zip(
                self.controllers, snapshots, self.protocol_state.objectives)):
            setter = getattr(controller, "set_objective", None)
            if setter is not None: setter(objective, snapshot)
            result = controller.tick(snapshot)
            actions.append(self._humanize_jump(index, result.action or noop_action(), snapshot))
            sources.append(result.source)
        return actions, sources, self.protocol_state

    def selected_targets(self) -> list[np.ndarray | None]:
        return [controller.selected_target for controller in self.controllers]

    def interrupt(self, reason: str) -> None:
        for controller in self.controllers: controller.interrupt(reason)
