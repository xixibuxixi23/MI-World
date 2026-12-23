"""Unified block/item vocabulary definitions and deterministic Local Writer <-> World Generator item bridge.

Vocabulary summary across the MI-World v1 stack:
  - Block vocabulary (Global Writer, Local Writer, World Generator): unified 402 classes (air_class = 28).
  - Item / held_item vocabulary (15 raw dataset items, IDs 0..14):
      * IDs 0..11 and 12 (shovel_iron) are identical across dataset, Local World Writer, and World Generator.
      * Both Local World Writer and World Generator use 13-slot item embeddings (IDs 0..12), so the two
        extension items added in v1 (13: mcl_core:sandstone, 14: mcl_tools:axe_iron) fold into different slots:
          - Dataset 12 (mcl_tools:shovel_iron) -> Local Writer: 12 | World Generator: 12
          - Dataset 13 (mcl_core:sandstone)    -> Local Writer: 12 | World Generator: 5  (mcl_core:stonebrick)
          - Dataset 14 (mcl_tools:axe_iron)    -> Local Writer: 12 | World Generator: 9  (mcl_tools:pick_iron)
          - OOV / mcl_tools:sword_iron         -> Local Writer: 12 | World Generator: 0

During closed-loop rollouts, ``ItemVocabBridge`` disambiguates Local World Writer's collapsed slot 12
back into World Generator's exact {0, 5, 9, 12} slot using each resident's initial hotbar and the
executed slot-selection actions (channels 12..20, highest pressed slot wins).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

BLOCK_VOCAB_SIZE = 402
AIR_CLASS = 28
LEGACY_ITEM_VOCAB_SIZE = 13

# Raw dataset item vocabulary (training_metadata.json["item_vocabulary"] + empty hand 0)
DATASET_ITEMS: dict[str, int] = {
    "": 0,
    "mcl_core:brick_block": 1,
    "mcl_core:cobble": 2,
    "mcl_core:dirt": 3,
    "mcl_core:glass": 4,
    "mcl_core:stonebrick": 5,
    "mcl_core:tree": 6,
    "mcl_core:wood": 7,
    "mcl_ocean:sea_lantern": 8,
    "mcl_tools:pick_iron": 9,
    "miworld_task:npc_axe": 10,
    "miworld_task:npc_sword": 11,
    "mcl_tools:shovel_iron": 12,
    "mcl_core:sandstone": 13,
    "mcl_tools:axe_iron": 14,
}

# Canonical Local World Writer 13-item vocabulary (matches local transition caches and item_embedding[13])
LOCAL_WRITER_ITEMS: dict[str, int] = {
    "": 0,
    "mcl_core:brick_block": 1,
    "mcl_core:cobble": 2,
    "mcl_core:dirt": 3,
    "mcl_core:glass": 4,
    "mcl_core:stonebrick": 5,
    "mcl_core:tree": 6,
    "mcl_core:wood": 7,
    "mcl_ocean:sea_lantern": 8,
    "mcl_tools:pick_iron": 9,
    "miworld_task:npc_axe": 10,
    "miworld_task:npc_sword": 11,
    "textagent_task:npc_axe": 10,
    "textagent_task:npc_sword": 11,
    "mcl_tools:shovel_iron": 12,
    "mcl_core:sandstone": 12,
    "mcl_tools:axe_iron": 12,
    "mcl_tools:sword_iron": 12,
}

# Canonical World Generator / NPC Policy 13-item vocabulary (matches item_embedder[13])
GENERATOR_ITEM_REMAP: dict[int, int] = {13: 5, 14: 9}
ITEM_REMAP: dict[int, int] = GENERATOR_ITEM_REMAP
GENERATOR_ITEMS: dict[str, int] = {
    **{name: GENERATOR_ITEM_REMAP.get(raw_id, raw_id) for name, raw_id in DATASET_ITEMS.items()},
    "textagent_task:npc_axe": 10,
    "textagent_task:npc_sword": 11,
    "mcl_tools:sword_iron": 0,
}

LOCAL_COLLAPSED_ID = 12
LOCAL_COLLAPSED_GENERATOR_TARGETS = frozenset({0, 5, 9, 12})
HOTBAR_SLOTS = 9
HOTBAR_ACTION_OFFSET = 12

# Standard 9-slot resident hotbar matching Craftium / MI-World collection defaults.
DEFAULT_HOTBAR_PALETTE: tuple[str, ...] = (
    "mcl_tools:pick_iron",
    "mcl_core:cobble",
    "mcl_core:wood",
    "mcl_core:tree",
    "mcl_core:glass",
    "mcl_core:brick_block",
    "mcl_core:stonebrick",
    "mcl_core:dirt",
    "mcl_ocean:sea_lantern",
)


def default_hotbar_for_kinds(
    resident_kinds: Sequence[str],
    *,
    agent_weapons: Mapping[str, Any] | None = None,
) -> list[list[str]]:
    """Build default 9-slot item-name hotbars from resident kinds without reading GT inventory."""
    weapons = agent_weapons or {}
    hotbars: list[list[str]] = []
    for slot_idx, kind in enumerate(resident_kinds):
        weapon = (weapons.get(f"agent{slot_idx}") or {}).get("weapon_item")
        if weapon:
            hotbars.append([str(weapon)] + [""] * (HOTBAR_SLOTS - 1))
        elif kind == "npc_zombie":
            hotbars.append(["miworld_task:npc_axe"] + [""] * (HOTBAR_SLOTS - 1))
        elif kind == "npc_skeleton":
            hotbars.append(["miworld_task:npc_sword"] + [""] * (HOTBAR_SLOTS - 1))
        elif kind == "npc_villager":
            hotbars.append([""] * HOTBAR_SLOTS)
        else:
            hotbars.append(list(DEFAULT_HOTBAR_PALETTE))
    return hotbars


def raw_id_to_generator(raw_id: int, num_embeddings: int = LEGACY_ITEM_VOCAB_SIZE) -> int:
    """Map one raw dataset item ID (0..14) into the World Generator 13-slot embedding space (0..12)."""
    vid = int(raw_id)
    if num_embeddings <= 0:
        return vid
    if vid in GENERATOR_ITEM_REMAP and GENERATOR_ITEM_REMAP[vid] < num_embeddings:
        return GENERATOR_ITEM_REMAP[vid]
    if vid < 0:
        return 0
    if vid >= num_embeddings:
        return num_embeddings - 1
    return vid


def remap_raw_tensor_to_generator(held: Any, num_embeddings: int = LEGACY_ITEM_VOCAB_SIZE) -> Any:
    """Map a PyTorch tensor of raw dataset item IDs (0..14) into the World Generator 0..12 space."""
    import torch

    ids = held.long()
    if num_embeddings <= 0:
        return ids
    oob = (ids < 0) | (ids >= num_embeddings)
    if oob.any():
        ids = ids.clone()
        for src, dst in GENERATOR_ITEM_REMAP.items():
            if dst < num_embeddings:
                ids = torch.where(ids == src, torch.full_like(ids, dst), ids)
        ids = ids.clamp(0, num_embeddings - 1)
    return ids


def _to_nested_list(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


class ItemVocabBridge:
    """Deterministic Local World Writer -> World Generator held-item translator backed by each resident's hotbar."""

    def __init__(self, hotbar_generator: Sequence[Sequence[int]]):
        self.hotbar_generator: list[list[int]] = [
            [int(v) for v in row[:HOTBAR_SLOTS]] + [-1] * max(0, HOTBAR_SLOTS - len(row))
            for row in hotbar_generator
        ]

    @property
    def num_agents(self) -> int:
        return len(self.hotbar_generator)

    @classmethod
    def from_raw_hotbar(
        cls,
        hotbar_raw: Any,
        num_agents: int | None = None,
        *,
        item_vocabulary: Mapping[str, int] | None = None,
    ) -> "ItemVocabBridge":
        """Build a bridge from raw ``inventory_item_ids[t0]`` (shape ``[A, 9]``) or ``None``."""
        if hotbar_raw is None:
            n = int(num_agents or 0)
            return cls([[-1] * HOTBAR_SLOTS for _ in range(n)])
        rows = _to_nested_list(hotbar_raw)
        raw_to_name = (
            {int(v): k for k, v in item_vocabulary.items()}
            if item_vocabulary is not None
            else None
        )
        n = len(rows) if num_agents is None else int(num_agents)
        mapped: list[list[int]] = []
        for agent_i in range(n):
            row = rows[agent_i] if agent_i < len(rows) else []
            slots = [-1] * HOTBAR_SLOTS
            for sl in range(min(HOTBAR_SLOTS, len(row))):
                vid = int(row[sl])
                if raw_to_name is not None and vid in raw_to_name:
                    name = raw_to_name[vid]
                    slots[sl] = GENERATOR_ITEMS.get(name, raw_id_to_generator(vid))
                elif vid >= 0:
                    slots[sl] = raw_id_to_generator(vid)
            mapped.append(slots)
        return cls(mapped)

    @classmethod
    def from_item_names(cls, hotbar_names: Sequence[Sequence[str]]) -> "ItemVocabBridge":
        """Build a bridge directly from item-name strings (shape ``[A, 9]``)."""
        mapped = [
            [GENERATOR_ITEMS.get(str(name).split(" ")[0], 0) for name in row[:HOTBAR_SLOTS]]
            for row in hotbar_names
        ]
        return cls(mapped)

    def track_selected_slots(
        self,
        initial_selected_slot: Any,
        actions: Any,
    ) -> tuple[list[list[int]], list[int]]:
        """Advance hotbar selection over ``[T, A, >=21]`` actions (highest pressed slot wins)."""
        cur = [int(v) for v in _to_nested_list(initial_selected_slot)]
        acts = _to_nested_list(actions)
        per_step: list[list[int]] = []
        for step_act in acts:
            for agent_i in range(len(cur)):
                a_vec = step_act[agent_i]
                for sl in range(HOTBAR_SLOTS):
                    if a_vec[HOTBAR_ACTION_OFFSET + sl] > 0:
                        cur[agent_i] = sl
            per_step.append(list(cur))
        return per_step, cur

    def translate_step_id(self, local_item_id: int, agent_idx: int, selected_slot: int) -> int:
        """Translate one Local World Writer item ID for ``(agent_idx, selected_slot)`` into World Generator's 0..12 space."""
        vid = int(local_item_id)
        if vid == LOCAL_COLLAPSED_ID:
            if 0 <= agent_idx < len(self.hotbar_generator) and 0 <= selected_slot < HOTBAR_SLOTS:
                cand = self.hotbar_generator[agent_idx][selected_slot]
                if cand in LOCAL_COLLAPSED_GENERATOR_TARGETS:
                    return cand
            return LOCAL_COLLAPSED_ID
        return raw_id_to_generator(vid)

    def local_to_generator(
        self,
        held_local: Any,
        selected_slot: Any,
        actions: Any = None,
    ) -> Any:
        """Translate Local World Writer held-item IDs (``[T, A]`` or ``[A]``) into World Generator's 0..12 space."""
        raw_list = _to_nested_list(held_local)
        is_2d = bool(raw_list) and isinstance(raw_list[0], list)

        if is_2d:
            steps = len(raw_list)
            if actions is not None:
                sel_steps, _ = self.track_selected_slots(selected_slot, actions)
            else:
                sel_list = _to_nested_list(selected_slot)
                if sel_list and isinstance(sel_list[0], list):
                    sel_steps = [[int(v) for v in row] for row in sel_list]
                else:
                    sel_row = [int(v) for v in sel_list]
                    sel_steps = [sel_row for _ in range(steps)]
            out: Any = [
                [
                    self.translate_step_id(raw_list[t][a], a, sel_steps[t][a])
                    for a in range(len(raw_list[t]))
                ]
                for t in range(steps)
            ]
        else:
            sel_row = [int(v) for v in _to_nested_list(selected_slot)]
            out = [
                self.translate_step_id(raw_list[a], a, sel_row[a])
                for a in range(len(raw_list))
            ]

        mod = type(held_local).__module__
        if mod == "numpy":
            import numpy as np

            return np.asarray(out, dtype=np.int64)
        if mod.startswith("torch"):
            import torch

            return torch.as_tensor(out, dtype=held_local.dtype, device=held_local.device)
        return out
