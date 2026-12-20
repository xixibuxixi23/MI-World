from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..scenario.episode_types import EPISODE_TYPES
from ..scenario.eval_suites import ALL_EVAL_BRANCHES


_CATALOG_TEXTURES = {
    "solaris-v1-technoblade": "miworld_skin_solaris_technoblade_legacy.png",
    "solaris-v1-test": "miworld_skin_solaris_test_legacy.png",
    "human-default-v1-steve-wide": "miworld_skin_steve_wide_legacy.png",
    "human-default-v1-alex-slim": "miworld_skin_alex_slim_legacy.png",
    "npc_villager-v1": "mobs_mc_villager.png",
    "npc_zombie-v1": "mobs_mc_zombie.png",
    "npc_skeleton-v1": "mobs_mc_skeleton.png",
}
_NPC_CATALOG_IDS = frozenset({"npc_villager-v1", "npc_zombie-v1", "npc_skeleton-v1"})
_MOD_TEXTURES_DIR = Path(__file__).resolve().parents[3] / "gym_envs" / "mods" / "miworld_task" / "textures"


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def _horizontal_motion_metrics(positions: np.ndarray) -> tuple[list[float], list[float], float | None]:
    """Measure motion in the persisted ENU coordinate contract."""
    # collector._vectors_to_enu stores [east, north, up], so the first two
    # coordinates are horizontal. Using (0, 2) silently counted vertical motion
    # and discarded north/south traversal.
    horizontal = np.asarray(positions, dtype=np.float64)[:, :, :2]
    path_length = [
        float(np.linalg.norm(np.diff(horizontal[:, index], axis=0), axis=1).sum())
        for index in range(horizontal.shape[1])
    ]
    extent = [
        float(np.linalg.norm(np.ptp(horizontal[:, index], axis=0)))
        for index in range(horizontal.shape[1])
    ]
    pair_range = None
    if horizontal.shape[1] >= 2:
        pair_distance = np.linalg.norm(horizontal[:, 0] - horizontal[:, 1], axis=1)
        pair_range = float(np.ptp(pair_distance))
    return path_length, extent, pair_range


def _peaceful_forbidden_action_counts(
    keys: np.ndarray, roles: dict, num_agents: int,
) -> dict[str, int]:
    """Count dig/place decisions for slots whose fixed role is peaceful NPC."""
    result = {}
    for index in range(num_agents):
        entity_id = f"agent{index}"
        if roles.get(entity_id) == "peaceful_npc":
            result[entity_id] = int(np.count_nonzero(
                np.any(keys[:, index, [8, 9]].astype(bool), axis=-1)
            ))
    return result


def validate_scenario_episode(path: Path) -> dict:
    manifest, summary = _json(path / "manifest.json"), _json(path / "summary.json")
    errors = []
    num_agents, steps = int(manifest.get("num_agents", 0)), int(summary.get("steps", 0))
    if manifest.get("plan_episode_index") is not None:
        if not manifest.get("split") or not manifest.get("root_group_id"):
            errors.append("planned episode is missing split/root provenance")
    if not 2 <= num_agents <= 4: errors.append("num_agents is outside 2..4")
    videos = manifest.get("agent_video_files") or []
    if len(videos) != num_agents or any(not (path / name).is_file() for name in videos):
        errors.append("per-agent videos are incomplete")
    data_path = path / "data.npz"
    astar_by_agent = []
    active_action_fraction = []
    jump_steps_by_agent = []
    longest_jump_run_by_agent = []
    sprint_steps_by_agent = []
    horizontal_path_length = []
    horizontal_extent = []
    pair_distance_range = None
    peaceful_forbidden_action_steps = {}
    if not data_path.is_file():
        errors.append("training data is missing")
    else:
        with np.load(data_path, allow_pickle=False) as data:
            if data["action"].shape[:2] != (steps, num_agents):
                errors.append("joint action shape is not (steps,num_agents)")
            if data["player_pos"].shape[:2] != (steps + 1, num_agents):
                errors.append("state/action temporal alignment is invalid")
            sources = np.asarray(data["action_source"]).astype(str)
            astar_by_agent = [int(np.count_nonzero(np.char.find(sources[:, index],
                "navigate_voxel_astar") >= 0)) for index in range(num_agents)]
            keys = np.asarray(data["action_keys"])
            mouse = np.asarray(data["action_mouse"])
            active = np.any(keys != 0, axis=-1) | np.any(np.abs(mouse) > 1e-6, axis=-1)
            active_action_fraction = [float(np.mean(active[:, index]))
                                      for index in range(num_agents)]
            jump = keys[:, :, 4].astype(bool)
            sprint = keys[:, :, 5].astype(bool)
            jump_steps_by_agent = [int(jump[:, index].sum()) for index in range(num_agents)]
            sprint_steps_by_agent = [int(sprint[:, index].sum()) for index in range(num_agents)]
            longest_jump_run_by_agent = [
                _longest_true_run(jump[:, index]) for index in range(num_agents)
            ]
            horizontal_path_length, horizontal_extent, pair_distance_range = (
                _horizontal_motion_metrics(data["player_pos"])
            )
            roles = manifest.get("agent_roles") or {}
            peaceful_forbidden_action_steps = _peaceful_forbidden_action_counts(
                keys, roles, num_agents)
            if any(peaceful_forbidden_action_steps.values()):
                errors.append("peaceful NPC emitted dig/place actions")
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines() if line]
    if manifest.get("appearance_schema_version") == "miworld-player-views-v1":
        appearance_root = path / str(manifest.get("player_appearance_root") or "players")
        index = _json(appearance_root / "index.json")
        indexed = {str(value.get("entity_id")): value for value in index.get("players") or ()}
        skin_catalog_ids = manifest.get("skin_catalog_ids") or {}
        for agent_index in range(num_agents):
            entity_id = f"agent{agent_index}"
            folder = appearance_root / entity_id
            record = indexed.get(entity_id) or {}
            catalog_id = str(skin_catalog_ids.get(entity_id) or "")
            expected_expression = _CATALOG_TEXTURES.get(catalog_id)
            observed_expression = record.get("source_expression")
            allow_procedural_fallback = (
                expected_expression is not None
                and catalog_id not in _NPC_CATALOG_IDS
                and record.get("skin_fallback") == "voxelibre_procedural"
                and not (_MOD_TEXTURES_DIR / expected_expression).is_file()
                and bool(observed_expression)
            )
            if (
                expected_expression
                and observed_expression != expected_expression
                and not allow_procedural_fallback
            ):
                errors.append(
                    f"{entity_id} appearance source does not match {catalog_id}: "
                    f"{observed_expression!r}"
                )
            for view in ("front", "back", "left", "right"):
                image_path = folder / str((record.get("files") or {}).get(view) or f"{view}.png")
                image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                if image is None or image.shape != (256, 128, 4):
                    errors.append(f"{entity_id} is missing a valid {view} appearance view")
    replay_path = path / str(manifest.get("world_replay_file") or "world_replay.json")
    replay = _json(replay_path)
    if not replay:
        errors.append("changed-cell world replay is missing")
    elif not replay.get("valid") or replay.get("continuity_errors"):
        errors.append("changed-cell world replay has broken delta continuity")
    elif "periodic_agent_state" not in (replay.get("trajectory_reference") or {}):
        errors.append("world replay is missing periodic agent checkpoints")
    scenario_id = str(manifest.get("scenario_id") or "")
    episode_type = manifest.get("episode_type")
    eval_branch = manifest.get("eval_branch")
    eval_spec = ALL_EVAL_BRANCHES.get(str(eval_branch)) if eval_branch else None
    if eval_branch and eval_spec is None:
        errors.append(f"unknown eval branch: {eval_branch}")
    background_variant = manifest.get("eval_background_variant")
    # Older accepted Solaris-compatible captures predate explicit background
    # strata. Keep them readable; enforce the contract whenever a capture
    # declares the new field.
    if (manifest.get("eval_benchmark") == "solaris_compatible_v1"
            and background_variant is not None):
        allowed_backgrounds = {
            "clear_structure_flat", "open_flat", "native_village_distant",
            "solaris_plains_village_distant", "natural_normal",
        }
        if background_variant not in allowed_backgrounds:
            errors.append(f"unknown Solaris background variant: {background_variant}")
        if background_variant == "native_village_distant" and not any(
            event.get("event") == "native_village_prepared" for event in events
        ):
            errors.append("distant village background was not prepared")
        if background_variant == "solaris_plains_village_distant" and not any(
            event.get("event") == "solaris_village_prepared" for event in events
        ):
            errors.append("Solaris plains village proxy was not prepared")
        if background_variant != "native_village_distant" and any(
            event.get("event") == "native_village_prepared" for event in events
        ):
            errors.append("unexpected forced village in non-village background")
        if background_variant != "solaris_plains_village_distant" and any(
            event.get("event") == "solaris_village_prepared" for event in events
        ):
            errors.append("unexpected Solaris village proxy in non-village background")
    episode_spec = EPISODE_TYPES.get(str(episode_type)) if episode_type else None
    if episode_type and episode_spec is None:
        errors.append(f"unknown episode type: {episode_type}")
    minimum_steps = _minimum_steps_for_activity(
        scenario_id, episode_spec,
        manifest.get("agent_roles") if not eval_branch else None,
    )
    if minimum_steps is not None and steps < minimum_steps:
        errors.append(f"episode is shorter than the {minimum_steps}-step scenario minimum")
    expected_spawn_layout = (
        "solaris_two_actor_axis_v1"
        if manifest.get("eval_benchmark") == "solaris_compatible_v1"
        else "seeded_task_ring_v1"
    )
    if manifest.get("spawn_layout") != expected_spawn_layout:
        errors.append(f"scenario does not use the expected {expected_spawn_layout} spawn layout")
    if manifest.get("advancement_overlays") != "disabled":
        errors.append("advancement overlays are not disabled")
    block_events = [e for e in events if e.get("event") in {"block_dug", "block_placed"}]
    legacy_attacks = [e for e in events if e.get("event") == "attack"]
    attack_contacts = [e for e in events if e.get("event") == "attack_contact"]
    initialization_damage_events = [
        e for e in events if e.get("event") == "damage" and e.get("initialization_event")
    ]
    damage_events = [
        e for e in events if e.get("event") == "damage" and not e.get("initialization_event")
    ]
    if initialization_damage_events:
        errors.append("a character took damage during protected initialization")
    event_v3 = manifest.get("event_schema_version") == "miworld-events-v3"
    # A combat outcome means confirmed damage in v3.  Keep old captures
    # readable, where both outcomes and contacts were named `attack`.
    attacks = damage_events if event_v3 else legacy_attacks
    attack_attempts = [e for e in events if e.get("event") == "attack_attempt"]
    roles = manifest.get("agent_roles") or {}
    peaceful_ids = {
        entity_id for entity_id, role in roles.items() if role == "peaceful_npc"
    }
    if any(event.get("actor") in peaceful_ids for event in block_events):
        errors.append("peaceful NPC changed a block")
    combat_signals = [*legacy_attacks, *attack_contacts, *damage_events, *attack_attempts]
    if any(event.get("source") in peaceful_ids for event in combat_signals):
        errors.append("peaceful NPC attacked another character")
    if manifest.get("event_schema_version") in {"miworld-events-v2", "miworld-events-v3"}:
        model_events = [
            event for event in events
            if not event.get("initialization_event") and event.get("event") in {
                "block_dug", "block_placed", "attack", "attack_attempt",
                "attack_contact", "damage",
            }
        ]
        missing_transition = [
            event for event in model_events if event.get("transition_index") is None
        ]
        if missing_transition:
            errors.append("model-facing events are missing transition_index")
        invalid_transition = [
            event for event in model_events
            if event.get("transition_index") is not None
            and not 0 <= int(event["transition_index"]) < steps
        ]
        if invalid_transition:
            errors.append("model-facing event transition_index is outside the action range")
        invalid_targets = [
            event for event in combat_signals
            if event.get("target") and str(event.get("target")).startswith("attachment_")
        ]
        if invalid_targets:
            errors.append("combat target was not resolved from attachment to character")
    native_mobs = list(manifest.get("native_mobs") or ())
    native_spawns = [e for e in events if e.get("event") == "native_mob_spawned"]
    projectile_spawns = [e for e in events if e.get("event") == "projectile_spawn"]
    if native_mobs:
        planned_ids = {str(value.get("id")) for value in native_mobs}
        spawned_ids = {str(value.get("id")) for value in native_spawns}
        missing = sorted(planned_ids - spawned_ids)
        if missing: errors.append(f"planned native mobs were not spawned: {missing}")
        bow_ids = {str(value.get("id")) for value in native_mobs
                   if value.get("weapon") == "bow"}
        firing_ids = {str(value.get("source")) for value in projectile_spawns}
        silent = sorted(bow_ids - firing_ids)
        if silent: errors.append(f"native bow mobs never fired a projectile: {silent}")
        melee_ids = {str(value.get("id")) for value in native_mobs
                     if value.get("attack_mode") == "melee"}
        ranged_melee = sorted(melee_ids & firing_ids)
        if ranged_melee:
            errors.append(f"native melee mobs incorrectly fired projectiles: {ranged_melee}")
        engaged_ids = {
            actor for event in attacks
            for actor in (str(event.get("source")), str(event.get("target")))
        }
        unengaged = sorted(melee_ids - engaged_ids)
        if unengaged:
            errors.append(f"native melee mobs never engaged in attributed combat: {unengaged}")
    protocol_path = path / str(manifest.get("protocol_file") or "protocol.jsonl")
    protocol = ([json.loads(line) for line in protocol_path.read_text().splitlines() if line]
                if protocol_path.is_file() else [])
    if not protocol: errors.append("scenario protocol trace is missing")
    elif not any(record.get("complete") for record in protocol):
        errors.append("scenario protocol did not complete")
    underwater_fraction = []
    if protocol and any("underwater" in record for record in protocol):
        for index in range(num_agents):
            values = [bool((record.get("underwater") or [False] * num_agents)[index])
                      for record in protocol]
            underwater_fraction.append(sum(values) / len(values))
        prolonged = [index for index, value in enumerate(underwater_fraction) if value > .15]
        if prolonged:
            errors.append(f"slots underwater for more than 15% of the episode: {prolonged}")
    needs_block_edits = _requires_block_edits(scenario_id, episode_spec, eval_spec)
    if needs_block_edits:
        if not block_events: errors.append("scenario contains no physical block edit")
        roles = manifest.get("agent_roles") or {}
        required_editors = (set(eval_spec.expected_editors) if eval_spec is not None else
                            set(manifest.get("language_builder_slots") or ()))
        if eval_spec is not None and eval_spec.dynamic_editor_key:
            dynamic_editor = (manifest.get("eval_condition") or {}).get(
                eval_spec.dynamic_editor_key)
            if dynamic_editor is None:
                errors.append(
                    f"eval condition is missing {eval_spec.dynamic_editor_key}")
            else:
                required_editors.add(int(dynamic_editor))
        if eval_spec is None:
            required_editors.update(
                index for index in range(num_agents)
                if roles.get(f"agent{index}") == "roamer"
            )
        observed_editors = {
            int(str(event.get("actor")).removeprefix("agent"))
            for event in block_events if str(event.get("actor", "")).startswith("agent")
        }
        missing_editors = sorted(required_editors - observed_editors)
        if missing_editors: errors.append(f"slots without attributed block edits: {missing_editors}")
        if scenario_id in {"S05", "S06"}:
            required_diggers = {
                index for index in range(num_agents)
                if roles.get(f"agent{index}") == "roamer"
            }
            observed_diggers = {
                int(str(event.get("actor")).removeprefix("agent"))
                for event in events
                if event.get("event") == "block_dug"
                and str(event.get("actor", "")).startswith("agent")
            }
            missing_diggers = sorted(required_diggers - observed_diggers)
            if missing_diggers:
                errors.append(
                    f"roamer slots without attributed block_dug: {missing_diggers}"
                )
        unexpected_editors = sorted(observed_editors - required_editors) if eval_spec is not None else []
        if unexpected_editors:
            errors.append(f"eval branch has edits from disabled slots: {unexpected_editors}")
    elif eval_spec is not None and block_events:
        errors.append("no-edit eval branch changed blocks")
    needs_combat = (eval_spec.attacker is not None if eval_spec is not None else
                    episode_spec.requires_combat if episode_spec is not None
                    else scenario_id in {"S08", "S09", "S10"})
    if needs_combat and not attacks:
        errors.append("combat scenario contains no attributed attack")
    if eval_spec is not None:
        expected_pair = ((f"agent{eval_spec.attacker}", f"agent{eval_spec.target}")
                         if eval_spec.attacker is not None else None)
        observed_pairs = {(event.get("source"), event.get("target")) for event in attacks}
        if expected_pair is None and attacks:
            errors.append("no-attack eval branch contains an attack")
        elif expected_pair is not None and observed_pairs != {expected_pair}:
            errors.append(f"eval attack attribution differs from {expected_pair}")
    site_events = [event for event in events if event.get("event") == "natural_site_selected"]
    if not site_events or len(site_events[-1].get("spawn_layout") or ()) != num_agents:
        errors.append("selected natural site is missing the per-agent spawn layout")
    # A* is a recovery/navigation primitive, so a role that starts within its
    # interaction region should not be forced to take a synthetic detour merely
    # to satisfy validation.  Counts remain in the report and batch audit checks
    # that navigation scenarios exercise the implementation.
    if eval_spec is None and len(active_action_fraction) == num_agents:
        inactive = [index for index, value in enumerate(active_action_fraction) if value < .03]
        if inactive:
            errors.append(f"slots with less than 3% active actions: {inactive}")
    # Completion flags and input activity do not prove that an actor traversed
    # the world: a blocked navigator may rotate or oscillate in one small patch.
    # Episode-specific displacement gates reject those false successes while
    # allowing observers in straight-line and chase episodes to remain still.
    if episode_type == "straight_line_walk" and horizontal_path_length:
        if max(horizontal_path_length) < 5.0 or max(horizontal_extent) < 4.0:
            errors.append("straight-line walker did not traverse the scene")
    elif episode_type == "chase" and horizontal_path_length:
        movers = sorted(horizontal_path_length, reverse=True)[:2]
        extents = sorted(horizontal_extent, reverse=True)[:2]
        # Natural movement sites certify a compact radius-two region. Require
        # substantial accumulated pursuit plus a real scene crossing, without
        # demanding the full diameter after navigation arrival tolerance.
        if len(movers) < 2 or min(movers) < 6.0 or min(extents) < 2.5:
            errors.append("runner and chaser did not both traverse the scene")
        if pair_distance_range is not None and pair_distance_range < 1.5:
            errors.append("chase lacks meaningful separation and regrouping")
    elif episode_type == "orbit" and horizontal_path_length:
        if min(horizontal_path_length) < 8.0 or min(horizontal_extent) < 3.0:
            errors.append("orbit actors did not cover the intended circuit")
    elif episode_type in {"walk_look", "walk_look_away"} and horizontal_path_length:
        if min(horizontal_path_length) < 3.0 or min(horizontal_extent) < 2.0:
            errors.append("walk/look actors did not leave their initial patches")
    elif episode_type == "pvp" and horizontal_path_length:
        roles = manifest.get("agent_roles") or {}
        players = [index for index in range(num_agents)
                   if roles.get(f"agent{index}") == "combat_player"]
        if len(players) < 2 or any(horizontal_path_length[index] < 3.0
                                   or horizontal_extent[index] < 2.0
                                   for index in players):
            errors.append("PvP players did not reposition during the duel")
    if eval_branch == "solaris_translation" and horizontal_path_length:
        controlled = int((manifest.get("eval_condition") or {}).get(
            "controlled_agent", -1))
        if not 0 <= controlled < len(horizontal_path_length):
            errors.append("Solaris translation is missing a valid controlled agent")
        elif (horizontal_path_length[controlled] < 8.0
              or horizontal_extent[controlled] < 4.0):
            errors.append("Solaris translation actor did not complete a substantial out-and-back path")
        if (0 <= controlled < len(jump_steps_by_agent)
                and jump_steps_by_agent[controlled] != 0):
            errors.append("Solaris translation actor jumped despite the zero-jump protocol")
    if episode_type in {"straight_line_walk", "orbit", "appearance_turntable",
                        "walk_look", "walk_look_away"}:
        if any(sprint_steps_by_agent):
            errors.append("ordinary social movement contains automatic sprinting")
    if (episode_spec is not None and episode_spec.family == "movement"
            or episode_type == "pvp"):
        if any(value > 2 for value in longest_jump_run_by_agent):
            errors.append("movement contains a held jump longer than two frames")
    attributed_combat = [*attacks, *attack_contacts, *attack_attempts]
    if attributed_combat and any(not event.get("source") or not event.get("target")
                                  or event.get("source") == event.get("target")
                                  for event in attributed_combat):
        errors.append("combat attribution contains an invalid source/target pair")
    if not summary.get("scenario_complete"): errors.append("scenario termination condition was not met")
    return {
        "valid": not errors, "usable": not errors, "errors": errors,
        "scenario_id": scenario_id, "steps": steps,
        "episode_type": episode_type,
        "eval_suite": manifest.get("eval_suite"), "eval_branch": eval_branch,
        "block_events": len(block_events), "attack_events": len(attacks),
        "damage_events": len(damage_events),
        "attack_contact_events": len(attack_contacts),
        "attack_attempts": len(attack_attempts),
        "peaceful_forbidden_action_steps_by_agent": peaceful_forbidden_action_steps,
        "native_mob_spawns": len(native_spawns),
        "projectile_spawns": len(projectile_spawns),
        "minimum_steps": minimum_steps,
        "astar_steps_by_agent": astar_by_agent,
        "active_action_fraction_by_agent": active_action_fraction,
        "jump_steps_by_agent": jump_steps_by_agent,
        "longest_jump_run_by_agent": longest_jump_run_by_agent,
        "sprint_steps_by_agent": sprint_steps_by_agent,
        "horizontal_path_length_by_agent": horizontal_path_length,
        "horizontal_extent_by_agent": horizontal_extent,
        "pair_distance_range": pair_distance_range,
        "underwater_fraction_by_agent": underwater_fraction,
        "world_replay_valid": bool(replay.get("valid")),
        "protocol_modes": sorted({str(row.get("mode")) for row in protocol}),
        "protocol_phases": list(dict.fromkeys(str(row.get("phase")) for row in protocol)),
    }


def _longest_true_run(values) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if bool(value) else 0
        longest = max(longest, current)
    return longest


def _requires_block_edits(scenario_id: str, episode_spec, eval_spec) -> bool:
    if eval_spec is not None:
        return bool(eval_spec.expected_editors or eval_spec.dynamic_editor_key)
    # S10 deliberately combines a PvE activity with a builder-defense scenario.
    # The activity's combat flag must not disable validation of both builders.
    if scenario_id == "S10":
        return True
    if episode_spec is not None:
        return bool(episode_spec.requires_block_edits)
    return scenario_id in {"S01", "S02", "S03", "S04", "S05", "S06", "S07"}


def _minimum_steps_for_activity(
    scenario_id: str,
    episode_spec,
    agent_roles=None,
) -> int | None:
    roles = (
        tuple(agent_roles.values())
        if isinstance(agent_roles, dict)
        else tuple(agent_roles or ())
    )
    if scenario_id == "S01" and episode_spec is None and roles and all(
        role == "builder" for role in roles
    ):
        # The generic S01 protocol deliberately finishes after task success and
        # a 30-step result shot. Initialization used to inflate these episodes
        # past the legacy 300-step floor; now that warm-up is not recorded, use
        # the protocol's semantic completion rule instead.
        return 30
    if (scenario_id == "S01" and episode_spec is not None
            and episode_spec.episode_type in {"build_structure", "place_and_mine"}):
        # These protocols finish on actual task success plus a 30-step result
        # shot. A fixed 120-step floor rejected complete, intact short builds.
        # Completion, actor events and frame alignment are checked separately.
        return 30
    scenario_minimum = ({"S01": 300, "S02": 200, "S03": 300, "S04": 200,
                         "S05": 300, "S06": 200, "S07": 300, "S08": 200,
                         "S09": 200, "S10": 600, "S11": 100}).get(scenario_id)
    if scenario_minimum is None or episode_spec is None:
        return scenario_minimum
    # Completion, event, movement, and attribution checks carry the semantic
    # requirement. This bound only catches truncated recordings, so it must
    # not reject an efficiently completed short activity because its roster
    # also supports a much longer protocol.
    activity_minimum = max(120, math.ceil(episode_spec.typical_steps * .25))
    return min(scenario_minimum, activity_minimum)
