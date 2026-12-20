"""Shared event-driven interaction execution, in recorded control steps.

Geometry/aiming belongs to the caller. Once started this executor owns the
interaction until confirmation, loss of alignment, or a bounded timeout.
"""
from dataclasses import dataclass


@dataclass
class InteractionExecution:
    operation: str
    cooldown_steps: int = 8
    timeout_steps: int = 120
    elapsed: int = 0
    phase: str = "interact"
    cooldown_left: int = 0

    def __post_init__(self):
        if self.operation not in {"dig", "place"}:
            raise ValueError("unknown interaction")
        if self.cooldown_steps < 0 or self.timeout_steps < 1:
            raise ValueError("invalid interaction timing")

    def tick(self, *, completed: bool, aligned: bool = True) -> tuple[str | None, str]:
        if self.phase in {"done", "failed"}:
            return None, self.phase
        if self.phase == "cooldown":
            if self.cooldown_left <= 0:
                self.phase = "done"
                return None, "done"
            self.cooldown_left -= 1
            return None, "cooldown"
        if completed:
            self.phase = "cooldown"
            self.cooldown_left = self.cooldown_steps
            return self.tick(completed=False)
        if self.elapsed >= self.timeout_steps or (self.operation == "dig" and not aligned):
            self.phase = "failed"
            return None, "failed"
        self.elapsed += 1
        if self.operation == "dig":
            return "dig", "interact"
        if self.phase == "interact":
            self.phase = "verify"
            return "place", "interact"
        return None, "verify"
