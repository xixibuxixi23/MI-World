from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping


class Role(str, Enum):
    BUILDER = "builder"
    ROAMER = "roamer"
    COMBAT_PLAYER = "combat_player"
    PEACEFUL_NPC = "peaceful_npc"
    HOSTILE_NPC = "hostile_npc"
    DEFENDER_NPC = "defender_npc"


NPC_ROLES = frozenset({Role.PEACEFUL_NPC, Role.HOSTILE_NPC, Role.DEFENDER_NPC})


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    scenario_id: str
    name: str
    roles: tuple[Role, ...]
    protocol: str
    combat_enabled: bool = False

    def __post_init__(self) -> None:
        if not 2 <= len(self.roles) <= 4:
            raise ValueError("a collection scenario must contain 2 to 4 slots")
        if sum(role == Role.BUILDER for role in self.roles) > 2:
            raise ValueError("at most two language-builder slots are supported")

    @property
    def num_agents(self) -> int:
        return len(self.roles)

    @property
    def builder_slots(self) -> tuple[int, ...]:
        return tuple(i for i, role in enumerate(self.roles) if role == Role.BUILDER)

    @property
    def npc_slots(self) -> tuple[int, ...]:
        return tuple(i for i, role in enumerate(self.roles) if role in NPC_ROLES)


SCENARIOS: Mapping[str, ScenarioSpec] = {
    "S01": ScenarioSpec("S01", "双人文字任务", (Role.BUILDER, Role.BUILDER), "builder"),
    "S02": ScenarioSpec("S02", "双人自由编辑", (Role.ROAMER, Role.ROAMER), "free_edit"),
    "S03": ScenarioSpec("S03", "双建造＋一漫游", (Role.BUILDER, Role.BUILDER, Role.ROAMER), "builder_roamer"),
    "S04": ScenarioSpec("S04", "三人自由编辑", (Role.ROAMER,) * 3, "free_edit"),
    "S05": ScenarioSpec("S05", "双建造＋两漫游", (Role.BUILDER, Role.BUILDER, Role.ROAMER, Role.ROAMER), "builder_roamer"),
    "S06": ScenarioSpec("S06", "四人自由编辑", (Role.ROAMER,) * 4, "free_edit"),
    "S07": ScenarioSpec("S07", "双建造＋和平 NPC", (Role.BUILDER, Role.BUILDER, Role.PEACEFUL_NPC), "peaceful_npc"),
    "S08": ScenarioSpec("S08", "玩家与敌对 NPC", (Role.COMBAT_PLAYER, Role.HOSTILE_NPC), "combat", True),
    "S09": ScenarioSpec("S09", "两玩家＋敌对 NPC", (Role.COMBAT_PLAYER, Role.COMBAT_PLAYER, Role.HOSTILE_NPC), "combat", True),
    "S10": ScenarioSpec("S10", "双建造＋防守 NPC＋敌对 NPC", (Role.BUILDER, Role.BUILDER, Role.DEFENDER_NPC, Role.HOSTILE_NPC), "builder_defense", True),
    "S11": ScenarioSpec(
        "S11", "四人同轨迹外观反事实", (Role.ROAMER,) * 4,
        "appearance_counterfactual",
    ),
}
