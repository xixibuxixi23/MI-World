from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence

from ..bot.types import BotSnapshot, Vec3
from ..tasks import ComponentSpec, TaskSpec
from .protocols import EpisodeProtocol, ProtocolState, RoleObjective, TimedProtocol
from .specs import ScenarioSpec


@dataclass(frozen=True, slots=True)
class EvalBranchSpec:
    suite: str
    branch: str
    scenario_id: str
    expected_editors: tuple[int, ...] = ()
    attacker: int | None = None
    target: int | None = None
    benchmark: str = "miworld_controlled_v1"
    category: str | None = None
    dataset_name: str | None = None
    dynamic_editor_key: str | None = None


EVAL_BRANCHES: Mapping[str, EvalBranchSpec] = {
    "relay_a_place_b_dig": EvalBranchSpec("E-Relay", "relay_a_place_b_dig", "S03", (0, 1)),
    "relay_b_place_a_dig": EvalBranchSpec("E-Relay", "relay_b_place_a_dig", "S03", (0, 1)),
    "unseen_edit": EvalBranchSpec("E-Unseen", "unseen_edit", "S03", (1,)),
    "unseen_no_edit": EvalBranchSpec("E-Unseen", "unseen_no_edit", "S03"),
    "joint_a_only": EvalBranchSpec("E-Joint", "joint_a_only", "S01", (0,)),
    "joint_b_only": EvalBranchSpec("E-Joint", "joint_b_only", "S01", (1,)),
    "joint_both": EvalBranchSpec("E-Joint", "joint_both", "S01", (0, 1)),
    "joint_none": EvalBranchSpec("E-Joint", "joint_none", "S01"),
    "hit_a_to_b": EvalBranchSpec("E-Hit", "hit_a_to_b", "S09", attacker=0, target=1),
    "hit_c_to_b": EvalBranchSpec("E-Hit", "hit_c_to_b", "S09", attacker=2, target=1),
    "hit_none": EvalBranchSpec("E-Hit", "hit_none", "S09"),
}

# Optional two-player look-away pilot. Keep it outside EVAL_BRANCHES so the
# established four-suite controlled-eval plan retains its frozen composition.
TWO_PLAYER_UNSEEN_BRANCHES: Mapping[str, EvalBranchSpec] = {
    "unseen_two_player_edit": EvalBranchSpec(
        "E-Unseen-2P", "unseen_two_player_edit", "S01", (1,)),
    "unseen_two_player_no_edit": EvalBranchSpec(
        "E-Unseen-2P", "unseen_two_player_no_edit", "S01"),
}

# Solaris defines seven executable datasets and reports them under five
# categories.  Keep these separate from the paired causal MI-World suites:
# they reproduce the Solaris scene/control protocol, whereas E-Relay et al.
# evaluate state persistence and event attribution.
SOLARIS_EVAL_BRANCHES: Mapping[str, EvalBranchSpec] = {
    "solaris_both_look_away": EvalBranchSpec(
        "Solaris-Memory", "solaris_both_look_away", "S01",
        benchmark="solaris_compatible_v1", category="Memory",
        dataset_name="bothLookAwayEval",
    ),
    "solaris_one_looks_away": EvalBranchSpec(
        "Solaris-Grounding", "solaris_one_looks_away", "S01",
        benchmark="solaris_compatible_v1", category="Grounding",
        dataset_name="oneLooksAwayEval",
    ),
    "solaris_rotation": EvalBranchSpec(
        "Solaris-Movement", "solaris_rotation", "S01",
        benchmark="solaris_compatible_v1", category="Movement",
        dataset_name="rotationEval",
    ),
    "solaris_translation": EvalBranchSpec(
        "Solaris-Movement", "solaris_translation", "S01",
        benchmark="solaris_compatible_v1", category="Movement",
        dataset_name="translationEval",
    ),
    "solaris_structure": EvalBranchSpec(
        "Solaris-Building", "solaris_structure", "S01",
        benchmark="solaris_compatible_v1", category="Building",
        dataset_name="structureEval", dynamic_editor_key="builder_agent",
    ),
    "solaris_turn_to_look": EvalBranchSpec(
        "Solaris-Consistency", "solaris_turn_to_look", "S01",
        benchmark="solaris_compatible_v1", category="Consistency",
        dataset_name="turnToLookEval",
    ),
    "solaris_turn_to_look_opposite": EvalBranchSpec(
        "Solaris-Consistency", "solaris_turn_to_look_opposite", "S01",
        benchmark="solaris_compatible_v1", category="Consistency",
        dataset_name="turnToLookOppositeEval",
    ),
}

SOLARIS_NORMAL_WORLD_BRANCHES = frozenset({
    "solaris_turn_to_look", "solaris_turn_to_look_opposite",
})


def solaris_world_type(branch: str) -> str:
    if branch not in SOLARIS_EVAL_BRANCHES:
        raise ValueError(f"not a Solaris-compatible eval branch: {branch}")
    return "normal" if branch in SOLARIS_NORMAL_WORLD_BRANCHES else "superflat"


def solaris_background_condition(
    branch: str, seed: int, *, subset_index: int | None = None,
) -> dict:
    """Return a deterministic Solaris-like background stratum.

    Solaris uses one plains and one windswept-hills flat instance. Only the
    plains biome is eligible for Java villages, and random episode teleports
    make a village visible in only part of that stratum. Mirror the resulting
    1/4 visible-village, 1/4 open-plains, 1/2 open-hills mixture explicitly.
    The visible village is a distant Java-plains-style proxy rather than
    VoxeLibre's visually different legacy settlement generator. Normal-world
    turn controls retain unmodified V7 terrain.
    """
    world_type = solaris_world_type(branch)
    if branch == "solaris_structure":
        return {
            "variant": "clear_structure_flat",
            "policy": "solaris_background_strata_v4",
            "natural_structures": False,
        }
    if world_type == "normal":
        return {
            "variant": "natural_normal",
            "policy": "solaris_background_strata_v4",
            "natural_structures": True,
        }
    stratum = (subset_index % 4 if subset_index is not None
               else random.Random(int(seed) ^ 0xBACC).randrange(4))
    source_instance = 0 if stratum in {0, 2} else 1
    source_biome = "plains" if source_instance == 0 else "windswept_hills"
    if stratum != 0:
        return {
            "variant": "open_flat",
            "policy": "solaris_background_strata_v4",
            "natural_structures": False,
            "source_flat_instance": source_instance,
            "source_biome": source_biome,
            "village_eligible": source_biome == "plains",
        }
    # Luanti's distance fog is stronger than the Java camera at an equivalent
    # eight-chunk envelope. A 100--112-node proxy center puts its nearest
    # street-side houses at roughly 80--95 nodes: still on the horizon, but
    # with the oak/cobble palette visible like the Solaris captures.
    distance = 100 + 4 * ((abs(int(seed)) // 24) % 4)
    direction = ((subset_index // 4) % 4 if subset_index is not None
                 else random.Random(int(seed) ^ 0xD157).randrange(4))
    # The Solaris reference village sits slightly to the right of the actor
    # being observed instead of being centered behind it. Add a deterministic
    # camera-right component while retaining four balanced cardinal bearings.
    lateral = 40
    offset = (
        [distance, 0, -lateral] if direction == 0 else
        [-distance, 0, lateral] if direction == 1 else
        [lateral, 0, distance] if direction == 2 else
        [-lateral, 0, -distance]
    )
    return {
        "variant": "solaris_plains_village_distant",
        "policy": "solaris_background_strata_v4",
        "natural_structures": False,
        "source_flat_instance": 0,
        "source_biome": "plains",
        "village_eligible": True,
        "village_offset_nodes": offset,
        "village_screen_right_offset_nodes": lateral,
        "village_seed": abs(int(seed) ^ 0x51A71) % 32768,
    }

ALL_EVAL_BRANCHES: Mapping[str, EvalBranchSpec] = {
    **EVAL_BRANCHES, **TWO_PLAYER_UNSEEN_BRANCHES, **SOLARIS_EVAL_BRANCHES,
}

EVAL_SUITES = {
    suite: tuple(name for name, spec in EVAL_BRANCHES.items() if spec.suite == suite)
    for suite in ("E-Relay", "E-Unseen", "E-Joint", "E-Hit")
}

SOLARIS_EVAL_SUITES = {
    suite: tuple(name for name, spec in SOLARIS_EVAL_BRANCHES.items() if spec.suite == suite)
    for suite in (
        "Solaris-Memory", "Solaris-Grounding", "Solaris-Movement",
        "Solaris-Building", "Solaris-Consistency",
    )
}

ALL_EVAL_SUITES = {
    **EVAL_SUITES,
    "E-Unseen-2P": tuple(TWO_PLAYER_UNSEEN_BRANCHES),
    **SOLARIS_EVAL_SUITES,
}

EVAL_PLAN_SCHEMA = "miworld-controlled-eval-plan-v1"


def validate_eval_branch(scenario_id: str, branch: str) -> EvalBranchSpec:
    try:
        spec = ALL_EVAL_BRANCHES[branch]
    except KeyError as exc:
        raise ValueError(f"unknown eval branch: {branch}") from exc
    if spec.scenario_id != scenario_id:
        raise ValueError(f"eval branch {branch} requires {spec.scenario_id}, not {scenario_id}")
    return spec


def _texts(en: str, zh: str) -> tuple[str, ...]:
    return (en, en, en, zh, zh, zh)


def _component(name: str, operation: str, offsets, slots) -> ComponentSpec:
    verb = "Place" if operation == "place" else "Remove"
    return ComponentSpec(
        name, _texts(f"{verb} the controlled evaluation blocks.", "完成受控评测方块操作。"),
        tuple(offsets), "mcl_core:brick_block" if operation == "place" else None,
        operation, tuple(slots),
    )


def solaris_eval_condition(branch: str, seed: int) -> dict:
    """Return the reproducible control condition stored in every eval manifest."""
    if branch not in SOLARIS_EVAL_BRANCHES:
        raise ValueError(f"not a Solaris-compatible eval branch: {branch}")
    case = abs(int(seed)) % 6
    rng = random.Random(seed ^ 0x501A715)
    if branch == "solaris_structure":
        initial_distance = 6
    elif branch in {"solaris_turn_to_look", "solaris_turn_to_look_opposite"}:
        # Solaris bypasses spreadplayers for these two subsets and directly
        # teleports the bots two blocks to either side of a fixed point.
        initial_distance = 4
    else:
        initial_distance = 10 + ((abs(int(seed)) // 6) % 3)
    common = {
        "case_index": case,
        "initial_actor_distance": initial_distance,
        "initial_gaze": "mutual",
        "camera_control": "smooth_relative_yaw",
        "camera_response": 0.22,
        "camera_max_degrees_per_step": 4.0,
        "world_type": solaris_world_type(branch),
    }
    if branch == "solaris_rotation":
        return {**common, "controlled_agent": case // 3,
                "rotation_degrees": (40, -40, 180)[case % 3]}
    if branch == "solaris_translation":
        return {
            **common, "controlled_agent": case % 2,
            "movement_direction": ("forward", "back", "left", "right")[(seed // 6) % 4],
            "movement_distance": 6 + ((seed // 24) % 4),
            "return_to_start": True, "jump_probability": 0.0,
        }
    if branch == "solaris_structure":
        structure_type = ("wall_2x2", "wall_4x1", "tower_2x1")[case % 3]
        return {**common, "builder_agent": case // 3,
                "observer_agent": 1 - case // 3,
                "structure_type": structure_type,
                "block_type": "mcl_core:stonebrick"}
    if branch in {"solaris_one_looks_away", "solaris_both_look_away"}:
        direction = -1 if rng.random() < .5 else 1
        offset = 90.0 * direction + rng.random() * 45.0 - 22.5
        actors = [case % 2] if branch == "solaris_one_looks_away" else [0, 1]
        return {**common, "controlled_agents": actors,
                "look_away_direction": direction,
                "look_away_offset_degrees": round(offset, 6),
                "freeze_steps": 60, "return_to_mutual_gaze": True}
    return {**common, "turn_directions": ([1, -1]
            if branch == "solaris_turn_to_look" else [1, 1]),
            "sideways_degrees": 90}


def _solaris_structure_offsets(structure_type: str) -> tuple[tuple[int, int, int], ...]:
    if structure_type == "wall_2x2":
        return tuple((x, y, 0) for y in (1, 2) for x in (-1, 0))
    if structure_type == "wall_4x1":
        return tuple((x, 1, 0) for x in (-2, -1, 0, 1))
    if structure_type == "tower_2x1":
        return ((0, 1, 0), (0, 2, 0))
    raise ValueError(f"unknown Solaris structure type: {structure_type}")


def make_eval_task(branch: str, seed: int) -> TaskSpec:
    spec = ALL_EVAL_BRANCHES[branch]
    if branch in SOLARIS_EVAL_BRANCHES:
        condition = solaris_eval_condition(branch, seed)
        if branch == "solaris_structure":
            builder = int(condition["builder_agent"])
            structure_type = str(condition["structure_type"])
            offsets = _solaris_structure_offsets(structure_type)
            component = ComponentSpec(
                "solaris_structure",
                _texts(f"Build the Solaris {structure_type} and inspect it together.",
                       f"搭建 Solaris {structure_type} 并共同观察。"),
                offsets, "mcl_core:stonebrick", "place", (builder,),
            )
            return TaskSpec(
                f"eval_{branch}_{structure_type}", "eval_solaris_structure",
                component.text, "place", (4, 2, 1), "structure",
                "mcl_core:stonebrick", components=(component,),
                category="solaris_compatible_eval",
                requirements=("solaris_eval_scene",), spawn_distance=5,
            )
        # Motion/gaze subsets use one inert air target only to obtain a
        # terrain-certified origin. The protocol never enables build.
        return TaskSpec(
            f"eval_{branch}", "eval_solaris_control",
            _texts("Execute the Solaris-compatible two-player control protocol.",
                   "执行兼容 Solaris 的双角色控制协议。"),
            "place", (1, 1, 1), "ground_place", "mcl_core:stonebrick",
            category="solaris_compatible_eval",
            requirements=("solaris_eval_scene",), spawn_distance=5,
        )
    rng = random.Random(seed ^ 0xE7A1)
    material = rng.choice(("mcl_core:brick_block", "mcl_core:cobble", "mcl_core:wood"))
    if spec.suite == "E-Relay":
        place_slot, dig_slot = ((0, 1) if branch == "relay_a_place_b_dig" else (1, 0))
        cells = ((-1, 1, 0), (0, 1, 0), (1, 1, 0), (2, 1, 0))
        components = (
            ComponentSpec("relay_place", _texts("Place the relay row.", "放置接力方块行。"),
                          cells, material, "place", (place_slot,)),
            ComponentSpec("relay_dig", _texts("Remove the center relay blocks.", "挖掉中间接力方块。"),
                          cells[1:3], None, "dig", (dig_slot,)),
        )
        return TaskSpec(f"eval_{branch}_{material.split(':')[-1]}", "eval_relay",
                        _texts("Place blocks, then hand editing to the other actor.",
                               "先放置方块，再由另一角色接力挖掘。"),
                        "mixed", (4, 1, 1), "structure", material,
                        components=components, category="controlled_eval", spawn_distance=3)
    if spec.suite in {"E-Unseen", "E-Unseen-2P"}:
        cells = ((-1, 1, 0), (0, 1, 0), (1, 1, 0))
        components = (ComponentSpec(
            "hidden_edit", _texts("Edit while the observer looks away.", "在观察者转身时编辑。"),
            cells, material, "place", (1,)),)
        task_id = (f"eval_unseen_two_player_{material.split(':')[-1]}"
                   if spec.suite == "E-Unseen-2P" else
                   f"eval_{branch}_{material.split(':')[-1]}")
        return TaskSpec(task_id, "eval_unseen",
                        _texts("Test a controlled change outside the observer's view.",
                               "测试观察者视野外的受控变化。"),
                        "place", (3, 1, 1), "ground_place", material,
                        components=components, category="controlled_eval", spawn_distance=3)
    if spec.suite == "E-Joint":
        a_cells, b_cells = ((-2, 1, 0), (-1, 1, 0)), ((1, 1, 0), (2, 1, 0))
        # One component exposes both disjoint target sets concurrently; branch
        # objectives decide which controllers are enabled. Separate sequential
        # components would prevent B-only from ever reaching B's targets.
        components = (ComponentSpec(
            "joint_edit", _texts("Actors edit their assigned cells.", "角色编辑各自分配的方块。"),
            a_cells + b_cells, material, "place", (0, 0, 1, 1)),)
        return TaskSpec(f"eval_{branch}_{material.split(':')[-1]}", "eval_joint",
                        _texts("Execute the controlled two-actor edit branch.",
                               "执行受控双角色编辑分支。"),
                        "place", (5, 1, 1), "ground_place", material,
                        components=components, category="controlled_eval", spawn_distance=3)
    # E-Hit uses the task only to provide a stable origin and inventory.
    return TaskSpec(f"eval_{branch}", "eval_hit",
                    _texts("Execute the controlled attack attribution branch.",
                           "执行受控攻击归因分支。"),
                    "place", (1, 1, 1), "ground_place", "mcl_core:cobble",
                    category="controlled_eval", spawn_distance=2)


def _split_rng(seed: int, split: str, namespace: str) -> random.Random:
    """Derive a deterministic, split-isolated RNG for evaluation plans."""
    digest = hashlib.blake2b(f"{namespace}:{int(seed)}:{split}".encode("utf-8"), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def generate_eval_plan(
    roots_per_suite: int, split: str, seed: int,
    suites: Sequence[str] | None = None,
) -> list[dict]:
    if roots_per_suite < 1:
        raise ValueError("roots_per_suite must be positive")
    selected = tuple(suites or EVAL_SUITES)
    unknown = sorted(set(selected) - set(EVAL_SUITES))
    if unknown:
        raise ValueError(f"unknown eval suites: {unknown}")
    rng = _split_rng(seed, split, "miworld-eval-plan")
    entries = []
    for suite in selected:
        for root_index in range(roots_per_suite):
            root_seed = rng.randrange(1, 2**31)
            root_group = f"{split}-{suite.lower()}-{root_index:06d}"
            for branch in EVAL_SUITES[suite]:
                branch_spec = EVAL_BRANCHES[branch]
                task = make_eval_task(branch, root_seed)
                entries.append({
                    "schema_version": EVAL_PLAN_SCHEMA,
                    "episode_index": len(entries),
                    "scenario_id": branch_spec.scenario_id,
                    "episode_type": None,
                    "episode_family": "controlled_eval",
                    "eval_suite": suite,
                    "eval_branch": branch,
                    "split": split,
                    "root_group_id": root_group,
                    "episode_seed": root_seed,
                    "text_index": 0,
                    "max_steps": 350,
                    "task": task.to_dict(),
                })
    return entries


def generate_solaris_eval_plan(
    episodes_per_subset: int = 32, split: str = "eval_test", seed: int = 0,
    suites: Sequence[str] | None = None,
) -> list[dict]:
    """Generate the 224-episode Solaris-compatible benchmark plan by default."""
    if episodes_per_subset < 1:
        raise ValueError("episodes_per_subset must be positive")
    selected = tuple(suites or SOLARIS_EVAL_SUITES)
    unknown = sorted(set(selected) - set(SOLARIS_EVAL_SUITES))
    if unknown:
        raise ValueError(f"unknown Solaris eval suites: {unknown}")
    rng = _split_rng(seed, split, "miworld-solaris-eval-plan")
    entries: list[dict] = []
    for suite in selected:
        for root_index in range(episodes_per_subset):
            # Solaris assigns rotation/role cases by episode number. Preserve
            # that balanced six-case cycle while retaining random high bits for
            # independent world seeds.
            sampled = rng.randrange(12, 2**31)
            root_seed = sampled - sampled % 6 + root_index % 6
            root_group = f"{split}-{suite.lower()}-{root_index:06d}"
            for branch in SOLARIS_EVAL_SUITES[suite]:
                branch_spec = SOLARIS_EVAL_BRANCHES[branch]
                task = make_eval_task(branch, root_seed)
                entries.append({
                    "schema_version": EVAL_PLAN_SCHEMA,
                    "episode_index": len(entries),
                    "scenario_id": branch_spec.scenario_id,
                    "episode_type": None,
                    "episode_family": "solaris_compatible_eval",
                    "eval_suite": suite,
                    "eval_branch": branch,
                    "eval_benchmark": branch_spec.benchmark,
                    "eval_category": branch_spec.category,
                    "eval_dataset_name": branch_spec.dataset_name,
                    "eval_condition": solaris_eval_condition(branch, root_seed),
                    "eval_background": solaris_background_condition(
                        branch, root_seed, subset_index=root_index,
                    ),
                    "split": split,
                    "root_group_id": root_group,
                    "episode_seed": root_seed,
                    "text_index": 0,
                    "max_steps": 600 if branch == "solaris_structure" else 380,
                    "task": task.to_dict(),
                })
    return entries


class ControlledEvalProtocol(TimedProtocol):
    def __init__(self, spec: ScenarioSpec, seed: int, branch: str):
        self.branch_spec = validate_eval_branch(spec.scenario_id, branch)
        self.branch = branch
        phases = {
            "E-Relay": (("place", 120), ("handoff_dig", 120), ("observe_result", 60)),
            "E-Unseen": (("observe_initial", 50), ("turn_away", 50),
                         ("hidden_interval", 140), ("return_view", 60)),
            "E-Unseen-2P": (("observe_initial", 50), ("turn_away", 70),
                            ("hidden_interval", 240), ("return_view", 90)),
            "E-Joint": (("prepare", 40), ("joint_action", 180), ("observe_result", 80)),
            "E-Hit": (("prepare", 60), ("single_source_attack", 35), ("observe_result", 125)),
        }[self.branch_spec.suite]
        super().__init__(spec, seed, phases)

    def _look(self, index: int, target: int) -> RoleObjective:
        return RoleObjective("look_at", metadata={"entity_id": f"agent{target}",
                                                   "eval_observer": index})

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None:
            return self.start(snapshots)
        elapsed = step - self.started_at
        phase, complete = self.phase_at(elapsed)
        branch = self.branch_spec
        if branch.suite == "E-Relay":
            task_complete = all(snapshot.task_state.get("status") == "success"
                                for snapshot in snapshots)
            component = snapshots[0].task_state.get("active_component") or {}
            component_id = str(component.get("component_id") or "")
            if task_complete:
                phase = "observe_result"
                complete = elapsed >= 300
            else:
                phase = "handoff_dig" if component_id == "relay_dig" else "place"
                complete = False
        objectives = []
        if branch.suite == "E-Relay":
            place_slot, dig_slot = ((0, 1) if self.branch == "relay_a_place_b_dig"
                                    else (1, 0))
            for index in range(self.spec.num_agents):
                active = ((phase == "place" and index == place_slot)
                          or (phase == "handoff_dig" and index == dig_slot))
                if index in (0, 1):
                    objectives.append(RoleObjective("build") if active else
                                      RoleObjective("wait", metadata={"steps": 30}))
                else:
                    observed = place_slot if phase == "place" else dig_slot
                    objectives.append(self._look(index, observed))
        elif branch.suite in {"E-Unseen", "E-Unseen-2P"}:
            for index in range(self.spec.num_agents):
                if index == 0:
                    objectives.append(self._look(0, 1) if phase in {"observe_initial", "return_view"}
                                      else RoleObjective("turn", metadata={"yaw_offset": 3.141592653589793})
                                      if phase == "turn_away" else RoleObjective("wait", metadata={"steps": 30}))
                elif index == 1:
                    active = index in branch.expected_editors and phase == "hidden_interval"
                    objectives.append(RoleObjective("build") if active
                                      else RoleObjective("wait", metadata={"steps": 30}))
                else:
                    objectives.append(self._look(index, 1))
        elif branch.suite == "E-Joint":
            active = set(branch.expected_editors) if phase == "joint_action" else set()
            for index in range(self.spec.num_agents):
                objectives.append(RoleObjective("build") if index in active
                                  else RoleObjective("wait", metadata={"steps": 30}))
        else:
            for index in range(self.spec.num_agents):
                if phase == "single_source_attack" and index == branch.attacker:
                    objectives.append(RoleObjective("attack_player", self.anchor, 4.0, {
                        "preferred_target": f"agent{branch.target}", "allow_friendly": True,
                        "eval_single_source": True,
                    }))
                else:
                    target = branch.target if branch.target is not None and index != branch.target else 0
                    objectives.append(RoleObjective("wait", metadata={"steps": 30})
                                      if phase != "observe_result" else self._look(index, target))
        self._state = ProtocolState(branch.suite, phase, tuple(objectives), complete)
        return self._state


class SolarisEvalProtocol(TimedProtocol):
    """MI-World-native execution of the seven Solaris evaluation protocols."""

    PHASES = {
        "solaris_rotation": (
            ("mutual_gaze", 20), ("signal", 30), ("rotate", 60), ("hold", 240)),
        "solaris_translation": (
            ("mutual_gaze", 40), ("signal", 30), ("pre_walk", 8),
            ("outbound", 105), ("return", 105), ("hold", 82)),
        "solaris_one_looks_away": (
            ("mutual_gaze", 20), ("signal", 30), ("turn_away", 50),
            ("hidden_interval", 60), ("return_gaze", 50), ("hold", 140)),
        "solaris_both_look_away": (
            ("mutual_gaze", 20), ("signal", 30), ("turn_away", 50),
            ("hidden_interval", 60), ("return_gaze", 50), ("hold", 140)),
        "solaris_turn_to_look": (
            ("mutual_gaze", 20), ("signal", 30), ("turn_sideways", 50), ("hold", 250)),
        "solaris_turn_to_look_opposite": (
            ("mutual_gaze", 20), ("signal", 30), ("turn_sideways", 50), ("hold", 250)),
        # Building completion is state-driven; these durations only provide a
        # bounded fallback to TimedProtocol's common bookkeeping.
        "solaris_structure": (
            ("prepare", 25), ("builder_eye_contact", 30), ("build", 400),
            ("move_front", 100), ("admire", 60)),
    }

    def __init__(self, spec: ScenarioSpec, seed: int, branch: str):
        if branch not in SOLARIS_EVAL_BRANCHES:
            raise ValueError(f"unknown Solaris eval branch: {branch}")
        super().__init__(spec, seed, self.PHASES[branch])
        self.branch = branch
        self.branch_spec = SOLARIS_EVAL_BRANCHES[branch]
        self.condition = solaris_eval_condition(branch, seed)
        self.initial_positions: tuple[Vec3, ...] = ()
        self.build_completed_at: int | None = None

    def start(self, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        self.initial_positions = tuple(snapshot.position for snapshot in snapshots)
        self.build_completed_at = None
        return super().start(snapshots)

    @staticmethod
    def _look(index: int, target: int) -> RoleObjective:
        return RoleObjective("look_at", metadata={
            "entity_id": f"agent{target}", "eval_observer": index,
            "camera_response": .22, "camera_max_degrees_per_step": 4.,
        })

    @staticmethod
    def _wait(steps: int = 30) -> RoleObjective:
        return RoleObjective("wait", metadata={"steps": steps})

    def _structure_state(
        self, step: int, elapsed: int, snapshots: Sequence[BotSnapshot],
    ) -> tuple[str, bool, tuple[RoleObjective, ...]]:
        builder = int(self.condition["builder_agent"])
        observer = 1 - builder
        task_complete = snapshots[0].task_state.get("status") == "success"
        if task_complete and self.build_completed_at is None:
            self.build_completed_at = step
        if elapsed < 35:
            phase, complete = "prepare", False
            objectives = tuple(self._wait() for _ in range(2))
        elif elapsed < 65:
            phase, complete = "builder_signal", False
            objectives = tuple(
                RoleObjective("signal_sneak", metadata={"steps": 5})
                if index == builder else self._wait()
                for index in range(2)
            )
        elif elapsed < 75:
            phase, complete = "post_signal", False
            objectives = tuple(self._wait() for _ in range(2))
        elif elapsed < 79:
            phase, complete = "builder_eye_contact", False
            objectives = tuple(
                self._look(builder, observer) if index == builder else self._wait()
                for index in range(2)
            )
        elif not task_complete:
            phase, complete = "build", False
            objectives = tuple(
                RoleObjective("build") if index == builder else self._wait()
                for index in range(2)
            )
        else:
            assert self.anchor is not None and self.build_completed_at is not None
            post = step - self.build_completed_at
            center = Vec3(self.anchor.x - .5, self.anchor.y + 1.5, self.anchor.z)
            if post < 100:
                phase, complete = "move_front", False
                objectives = tuple(RoleObjective(
                    "move",
                    Vec3(self.anchor.x + (-1.25 if index == 0 else 1.25),
                         self.initial_positions[index].y, self.anchor.z - 6.0),
                    1.0,
                    {"solaris_result_view": True, "language_supervision": False},
                ) for index in range(2))
            else:
                # The common eval validator requires at least 300 recorded
                # protocol steps.  Small structures can otherwise finish early
                # enough that their 160-step result shot ends just below that
                # floor (typically at 284--289 steps).
                phase, complete = "admire", post >= 160 and elapsed >= 300
                objectives = tuple(RoleObjective(
                    "look_at", center,
                    metadata={"solaris_result_view": True, "language_supervision": False,
                              "camera_response": .22,
                              "camera_max_degrees_per_step": 4.},
                ) for _ in range(2))
        return phase, complete, objectives

    def update(self, step: int, snapshots: Sequence[BotSnapshot]) -> ProtocolState:
        if self.anchor is None or not self.initial_positions:
            return self.start(snapshots)
        elapsed = step - self.started_at
        if self.branch == "solaris_structure":
            phase, complete, objectives = self._structure_state(step, elapsed, snapshots)
            self._state = ProtocolState(self.branch_spec.suite, phase, objectives, complete)
            return self._state

        phase, complete = self.phase_at(elapsed)
        objectives: list[RoleObjective] = []
        if self.branch == "solaris_rotation":
            controlled = int(self.condition["controlled_agent"])
            for index in range(2):
                if phase == "mutual_gaze":
                    objective = self._look(index, 1 - index)
                elif phase == "signal" and index == controlled:
                    objective = RoleObjective("signal_sneak", metadata={"steps": 5})
                elif phase == "rotate" and index == controlled:
                    objective = RoleObjective("turn", metadata={
                        "yaw_offset": math.radians(float(self.condition["rotation_degrees"])),
                        "camera_response": .22,
                        "camera_max_degrees_per_step": 4.,
                    })
                else:
                    objective = self._wait()
                objectives.append(objective)
        elif self.branch == "solaris_translation":
            controlled = int(self.condition["controlled_agent"])
            direction = str(self.condition["movement_direction"])
            action_key = "backward" if direction == "back" else direction
            reverse_key = {
                "forward": "backward", "backward": "forward",
                "left": "right", "right": "left",
            }[action_key]
            for index in range(2):
                if phase == "mutual_gaze":
                    objective = self._look(index, 1 - index)
                elif phase == "signal" and index == controlled:
                    objective = RoleObjective("signal_sneak", metadata={"steps": 5})
                elif phase == "outbound" and index == controlled:
                    objective = RoleObjective("relative_move", metadata={
                        "solaris_translation": "outbound",
                        "action_key": action_key,
                        "distance": float(self.condition["movement_distance"]),
                        "timeout_steps": 105,
                    })
                elif phase == "return" and index == controlled:
                    objective = RoleObjective(
                        "relative_move", self.initial_positions[index], metadata={
                            "solaris_translation": "return",
                            "action_key": reverse_key,
                            "tolerance": 1.0,
                            "timeout_steps": 105,
                        })
                else:
                    objective = self._wait()
                objectives.append(objective)
        elif self.branch in {"solaris_one_looks_away", "solaris_both_look_away"}:
            controlled = set(int(value) for value in self.condition["controlled_agents"])
            yaw_offset = math.pi + math.radians(
                float(self.condition["look_away_offset_degrees"]))
            for index in range(2):
                if phase == "mutual_gaze":
                    objective = self._look(index, 1 - index)
                elif phase == "signal" and index in controlled:
                    objective = RoleObjective("signal_sneak", metadata={"steps": 5})
                elif phase == "turn_away" and index in controlled:
                    objective = RoleObjective("turn", metadata={
                        "yaw_offset": yaw_offset, "camera_response": .22,
                        "camera_max_degrees_per_step": 4.,
                    })
                elif phase == "return_gaze" and index in controlled:
                    objective = self._look(index, 1 - index)
                else:
                    objective = self._wait()
                objectives.append(objective)
        else:
            turn_directions = tuple(int(value) for value in self.condition["turn_directions"])
            for index in range(2):
                if phase == "mutual_gaze":
                    objective = self._look(index, 1 - index)
                elif phase == "signal":
                    objective = RoleObjective("signal_sneak", metadata={"steps": 5})
                elif phase == "turn_sideways":
                    objective = RoleObjective("turn", metadata={
                        "yaw_offset": turn_directions[index] * math.pi / 2,
                        "camera_response": .22,
                        "camera_max_degrees_per_step": 4.,
                    })
                else:
                    objective = self._wait()
                objectives.append(objective)
        self._state = ProtocolState(
            self.branch_spec.suite, phase, tuple(objectives), complete)
        return self._state


def make_eval_protocol(spec: ScenarioSpec, seed: int, branch: str) -> EpisodeProtocol:
    if branch in SOLARIS_EVAL_BRANCHES:
        return SolarisEvalProtocol(spec, seed, branch)
    return ControlledEvalProtocol(spec, seed, branch)
