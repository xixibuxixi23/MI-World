from __future__ import annotations

import hashlib, json, os, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from ..bot.behaviors import BehaviorConfig
from ..bot.controllers import TaskTeacherController
from ..collector import (
    ACTION_KEYS, ACTION_SCHEMA_VERSION, HOTBAR_PALETTE, ITEM_VOCABULARY,
    ENTITY_SUPERVISION, EVENT_SCHEMA_VERSION, TRAINING_SCHEMA_VERSION, EpisodeRollout, _b64json,
    configure_runtime_libraries,
    prepare_run_dir,
    prepare_env,
)
from ..appearance import APPEARANCE_SCHEMA_VERSION
from ..data import build_episode_replay, validate_scenario_episode
from ..schema import SCHEMA_VERSION
from ..teacher import TaskTeacher, noop_action
from ..video import run_ffmpeg
from ..tasks import TaskSpec
from ..visuals import (
    ENABLE_PARTICLES, ENGINE_FPS_MAX, HUD_SCALING, SIMULATION_STEP_SECONDS, SMOOTH_LIGHTING, VIDEO_HEIGHT, VIDEO_SIZE,
    VIDEO_WIDTH, video_fps, visual_metadata,
)
from .factory import ScenarioBundle, make_role_controller
from .episode_tasks import make_episode_task
from .episode_types import EPISODE_TYPES
from .eval_suites import (
    make_eval_task, solaris_background_condition, solaris_eval_condition,
    solaris_world_type, validate_eval_branch,
)
from .planning import fixed_skin_catalog_ids, make_scenario_task, scenario_runtime_config
from .protocols import make_protocol
from .runner import ScenarioRunner
from .specs import Role, SCENARIOS


def _output_path(root: Path, scenario_id: str, seed: int) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    existing = [*root.glob("[0-9][0-9][0-9][0-9]_*")]
    existing.extend((root / "_rejected").glob("[0-9][0-9][0-9][0-9]_*")
                    if (root / "_rejected").exists() else ())
    index = max((int(path.name[:4]) for path in existing), default=0) + 1
    return root / f"{index:04d}_{scenario_id}_seed{seed}_{stamp}"


_VOXELIBRE_NATURAL_STRUCTURES = (
    "cold_ocean_ruins", "desert_temple", "desert_well", "end_boat",
    "end_exit_portal", "end_exit_portal_open", "end_gateway_portal",
    "end_shipwreck", "end_spawn_obsidian_platform", "end_spike", "igloo",
    "jungle_temple", "ocean_temple", "pillager_outpost",
    "ruined_portal_nether", "ruined_portal_overworld", "shipwreck",
    "warm_ocean_ruins", "witch_hut", "woodland_cabin",
)


def _solaris_mapgen_config(
    world_type: str, *, natural_structures: bool = True,
) -> dict:
    """Match Solaris' world type and eight-chunk camera environment."""
    if world_type not in {"superflat", "normal"}:
        raise ValueError(f"unknown Solaris world type: {world_type}")
    # Solaris records with an eight-chunk render distance and a four-chunk
    # simulation distance.  A Luanti MapBlock is also 16 nodes, so these
    # values expose roughly the same 128-node background envelope. Natural
    # structures stay enabled for normal-world controls. Flat strata disable
    # VoxeLibre's mismatched structures and explicitly choose either an open
    # background or the isolated Java-plains-style proxy.
    visual_envelope = {
        "fov": 70,
        "viewing_range": 128,
        "max_block_send_distance": 8,
        "max_block_generate_distance": 8,
        "active_block_range": 4,
        # Match the later fog onset already used by MI-World's production
        # collector. Luanti's default washes out horizon structures much sooner
        # than the Java client used by Solaris.
        "enable_fog": True,
        "directional_colored_fog": True,
        "fog_start": 0.8,
    }
    if not natural_structures:
        # VoxeLibre villages use a separate mapgen generator, disabled by the
        # task mod from task metadata.  This setting covers its other native
        # structures before their decorations are registered.
        visual_envelope["mcl_disabled_structures"] = ",".join(
            _VOXELIBRE_NATURAL_STRUCTURES
        )
    if world_type == "normal":
        return {"mg_name": "v7", **visual_envelope}
    return {
        "mg_name": "flat",
        "mcl_superflat_classic": "true",
        "mgflat_ground_level": 8,
        "mgflat_spflags": "nolakes,nohills",
        **visual_envelope,
    }


def _quarantine_output(output: Path, reason: str, **details) -> Path:
    rejected_root = output.parent / "_rejected"
    rejected_root.mkdir(parents=True, exist_ok=True)
    destination = rejected_root / output.name
    suffix = 1
    while destination.exists():
        destination = rejected_root / f"{output.name}_{suffix}"
        suffix += 1
    (output / "failure.json").write_text(json.dumps({
        "reason": reason, **details,
    }, indent=2) + "\n")
    shutil.move(str(output), str(destination))
    summary_path = destination / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        summary["output_dir"] = str(destination)
        summary["quarantine_reason"] = reason
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return destination


def _settle_players(rollout: EpisodeRollout, count: int, *, consecutive: int = 6,
                    max_steps: int = 60, tolerance: float = .03) -> int:
    """Wait until all clients stop moving after server-side positioning."""
    previous = np.asarray(rollout.info["player_pos"], dtype=np.float32).copy()
    stable = 0
    for step in range(1, max_steps + 1):
        rollout.step_many([noop_action() for _ in range(count)],
                          ["environment_settle"] * count)
        current = np.asarray(rollout.info["player_pos"], dtype=np.float32)
        displacement = np.linalg.norm(current - previous, axis=-1)
        stable = stable + 1 if np.all(displacement < tolerance) else 0
        previous = current.copy()
        if stable >= consecutive:
            return step
    raise RuntimeError("scenario players did not settle on stable ground")


def _calibrate(rollout: EpisodeRollout, count: int) -> tuple[list[TaskTeacher], tuple[float, ...], tuple[float, ...]]:
    teachers = [TaskTeacher(max_reach=4.2) for _ in range(count)]
    pending = set(range(count))
    # Some of the later clients in a 4-slot launch apply their first mouse
    # packet one observation later. Sample after a neutral synchronization step
    # and increase the probe gradually; a slot is still rejected if it never
    # produces a measured response.
    for attempt, probe in enumerate((.05, .10, .20, .35), 1):
        if not pending:
            break
        before_yaw = np.asarray(rollout.info["cam_dir"]).copy()
        actions = [({"mouse": np.asarray([probe, 0], np.float32)}
                    if index in pending else noop_action()) for index in range(count)]
        rollout.step_many(actions, [f"teacher_calibrate_yaw_probe_{attempt}"] * count)
        # The rebuilt Craftium client applies mouse input after emitting the
        # current observation.  Multi-client synchronized mode exposes that
        # camera change two observations later, so allow both pipeline slots
        # to drain before measuring it.
        for lag in (1, 2):
            rollout.step_many([noop_action() for _ in range(count)],
                              [f"teacher_calibrate_yaw_sample_{attempt}_{lag}"] * count)
        after_yaw = np.asarray(rollout.info["cam_dir"]).copy()
        actions = [({"mouse": np.asarray([-probe, 0], np.float32)}
                    if index in pending else noop_action()) for index in range(count)]
        rollout.step_many(actions, [f"teacher_calibrate_yaw_restore_{attempt}"] * count)
        for lag in (1, 2):
            rollout.step_many([noop_action() for _ in range(count)],
                              [f"teacher_calibrate_yaw_restored_{attempt}_{lag}"] * count)
        before_pitch = np.asarray(rollout.info["cam_dir"]).copy()
        actions = [({"mouse": np.asarray([0, probe], np.float32)}
                    if index in pending else noop_action()) for index in range(count)]
        rollout.step_many(actions, [f"teacher_calibrate_pitch_probe_{attempt}"] * count)
        for lag in (1, 2):
            rollout.step_many([noop_action() for _ in range(count)],
                              [f"teacher_calibrate_pitch_sample_{attempt}_{lag}"] * count)
        after_pitch = np.asarray(rollout.info["cam_dir"]).copy()
        actions = [({"mouse": np.asarray([0, -probe], np.float32)}
                    if index in pending else noop_action()) for index in range(count)]
        rollout.step_many(actions, [f"teacher_calibrate_pitch_restore_{attempt}"] * count)
        for lag in (1, 2):
            rollout.step_many([noop_action() for _ in range(count)],
                              [f"teacher_calibrate_pitch_restored_{attempt}_{lag}"] * count)
        for index in list(pending):
            try:
                teachers[index].set_calibration(
                    [before_yaw[index], after_yaw[index],
                     before_pitch[index], after_pitch[index]], probe=probe)
            except RuntimeError:
                continue
            pending.remove(index)
    if pending:
        raise RuntimeError(f"mouse calibration did not affect slots {sorted(pending)}")
    return teachers, tuple(t.gain_x for t in teachers), tuple(t.gain_y for t in teachers)


def _canonical_attack_target(raw_target, entities) -> tuple[str | None, int | None]:
    """Resolve a rendered attachment hit to the owning character row."""
    if raw_target is None:
        return None, None
    records = {str(value.get("id")): value for value in entities or () if value.get("id")}
    render_records = {
        int(value["render_object_id"]): value
        for value in records.values() if value.get("render_object_id") is not None
    }
    record = records.get(str(raw_target))
    raw_object_id = None if record is None else record.get("render_object_id")
    visited = set()
    while record is not None and str(record.get("kind")) == "attachment":
        record_id = str(record.get("id"))
        if record_id in visited:
            break
        visited.add(record_id)
        parent_id = record.get("parent_render_object_id")
        record = render_records.get(int(parent_id)) if parent_id is not None else None
    canonical = str(record.get("id")) if record is not None else str(raw_target)
    return canonical, None if raw_object_id is None else int(raw_object_id)


def _attack_events(state: dict, seen: set[tuple], transition_index: int) -> list[dict]:
    values = []
    for event in state.get("attack_events") or ():
        key = (event.get("time_us"), event.get("source"), event.get("target"))
        if key in seen: continue
        seen.add(key)
        target, raw_object_id = _canonical_attack_target(
            event.get("target"), state.get("entities")
        )
        raw = dict(event)
        if "damage" in raw:
            # The engine callback reports its punch/contact estimate before the
            # game applies damage cooldowns and armor.  It is diagnostic only;
            # the Lua `damage` event and the HP transition are authoritative.
            raw["contact_damage_estimate"] = raw.pop("damage")
        value = {
            **raw,
            "event": "attack_contact",
            "transition_index": transition_index,
            "observation_frame": transition_index + 1,
            "target": target,
            "target_entity_id": target,
        }
        if raw_object_id is not None:
            value["raw_target_object_id"] = raw_object_id
        values.append(value)
    return values


def _link_combat_events(events: list[dict], *, max_latency_steps: int = 4) -> list[dict]:
    """Link delayed contact/damage callbacks to the latest compatible action."""
    attempts: dict[tuple[str, str], list[dict]] = {}
    ordered = sorted(
        (dict(event) for event in events),
        key=lambda event: (
            int(event.get("transition_index", -1)),
            int(event.get("within_transition_order", 0)),
            {"attack_attempt": 0, "attack_contact": 1, "damage": 2}.get(
                str(event.get("event")), 3),
        ),
    )
    for event in ordered:
        kind = event.get("event")
        source, target = event.get("source"), event.get("target")
        if kind == "attack_attempt" and source and target:
            attempts.setdefault((str(source), str(target)), []).append(event)
            continue
        if kind not in {"attack_contact", "damage"} or not source or not target:
            continue
        transition = int(event.get("transition_index", -1))
        candidates = attempts.get((str(source), str(target)), ())
        match = next((attempt for attempt in reversed(candidates)
                      if 0 <= transition - int(attempt["transition_index"]) <= max_latency_steps), None)
        if match is not None:
            event["attempt_id"] = match["attempt_id"]
            event["attempt_transition_index"] = int(match["transition_index"])
            event["callback_latency_steps"] = transition - int(match["transition_index"])
    return ordered


def _attack_attempts(actions, roles, controllers, step: int, phase: str, sources=None,
                     entities=None) -> list[dict]:
    values = []
    combat_roles = {Role.COMBAT_PLAYER, Role.HOSTILE_NPC, Role.DEFENDER_NPC}
    for index, (action, role, controller) in enumerate(zip(actions, roles, controllers)):
        defending = sources is not None and sources[index] == "self_defense_attack"
        if (role not in combat_roles and not defending) or not int(np.asarray(action.get("dig", 0)).item()):
            continue
        skill = getattr(controller, "skill", None)
        if skill is None and hasattr(controller, "controller"):
            skill = getattr(controller.controller, "skill", None)
        source = f"agent{index}"
        target, raw_object_id = _canonical_attack_target(
            getattr(skill, "entity_id", None), entities
        )
        value = {
            "event": "attack_attempt", "step": step, "transition_index": step,
            "observation_frame": step + 1, "source": source,
            "target": target, "target_entity_id": target,
            "attempt_id": f"{source}:{step}", "protocol_phase": phase,
        }
        if raw_object_id is not None:
            value["raw_target_object_id"] = raw_object_id
        values.append(value)
    return values


def collect_scenario_episode(
    scenario_id: str, task: TaskSpec, output_root: Path, backend_root: Path,
    runtime_root: Path, *, seed: int = 42, max_steps: int = 240,
    frameskip: int = 1, keep_runtime: bool = False, output_index: int | None = None,
    split: str | None = None, root_group_id: str | None = None,
    plan_episode_index: int | None = None, episode_type: str | None = None,
    eval_branch: str | None = None,
    mt_server_port: int | None = None,
    native_mobs: tuple[Mapping, ...] | list[Mapping] | None = None,
    skin_catalog_ids: Mapping[str, str] | None = None,
    appearance_group_id: str | None = None,
    appearance_variant_index: int | None = None,
    eval_background: Mapping | None = None,
    replay_episode: Path | None = None,
) -> dict:
    started = time.monotonic()
    spec = SCENARIOS[scenario_id]
    eval_spec = validate_eval_branch(scenario_id, eval_branch) if eval_branch else None
    task = make_eval_task(eval_branch, seed) if eval_branch else make_episode_task(episode_type, seed, task)
    task_value = make_scenario_task(
        task.to_dict(), spec, seed, episode_type,
        native_mobs=(),
        skin_catalog_ids=skin_catalog_ids,
    )
    if appearance_group_id is not None:
        task_value.update({
            "appearance_group_id": appearance_group_id,
            "appearance_variant_index": appearance_variant_index,
            "trajectory_lock": "same_seed_task_actions_cameras_v1",
            "training_eligible": True,
        })
    if episode_type:
        # Old frozen pilot rows may carry a budget from an earlier protocol.
        # Always reserve the current activity duration plus initialization and
        # result-shot headroom when replaying those rows.
        max_steps = max(max_steps, EPISODE_TYPES[episode_type].typical_steps + 50)
    # Natural-site emerge/search and multi-client calibration consume part of
    # the recorded step count. Preserve a full physical-edit budget even when
    # replaying a plan generated with an older per-target estimate. The 50-step
    # allowance covers navigation between component rows as well as editing.
    if spec.builder_slots:
        max_steps = max(max_steps, 250 + 50 * int(task_value.get("target_count") or 0))
    if eval_spec is not None:
        task_value.update({
            "eval_suite": eval_spec.suite,
            "eval_branch": eval_spec.branch,
            "eval_benchmark": eval_spec.benchmark,
            "eval_category": eval_spec.category,
            "eval_dataset_name": eval_spec.dataset_name,
            "eval_root_group_id": root_group_id,
            "training_eligible": False,
        })
        if eval_spec.suite == "E-Unseen-2P":
            # The provisional first-player spawn depends on connection timing.
            # Lock the natural-site search origin across the edit/control pair.
            task_value["fixed_search_anchor"] = {"x": 0, "y": 16, "z": 0}
        if eval_spec.benchmark == "solaris_compatible_v1":
            # Appearance-counterfactual pairs must resolve the same physical
            # site. The provisional client spawn is connection-timing
            # dependent, so never use it as the Solaris site-search anchor.
            task_value["fixed_search_anchor"] = {"x": 0, "y": 16, "z": 0}
            background = dict(eval_background or solaris_background_condition(
                eval_spec.branch, seed
            ))
            allowed_variants = {
                "clear_structure_flat", "open_flat", "native_village_distant",
                "solaris_plains_village_distant", "natural_normal",
            }
            if background.get("variant") not in allowed_variants:
                raise ValueError(
                    f"unknown Solaris background variant: {background.get('variant')}"
                )
            natural_structures = bool(background.get("natural_structures"))
            if skin_catalog_ids is None:
                task_value["skin_catalog_ids"] = fixed_skin_catalog_ids(
                    task_value["agent_kinds"]
                )
            task_value.update({
                "eval_condition": solaris_eval_condition(eval_spec.branch, seed),
                "eval_world_type": solaris_world_type(eval_spec.branch),
                "spawn_layout": "solaris_two_actor_axis_v1",
                "world_time_policy": "fixed_day",
                "eval_environment_profile": {
                    "clear_structure_flat": "solaris_structure_clear_background_8chunk_v3",
                    "open_flat": "solaris_open_flat_background_8chunk_v3",
                    "native_village_distant": "solaris_distant_village_background_8chunk_v3",
                    "solaris_plains_village_distant": "solaris_java_plains_proxy_background_8chunk_v7",
                    "natural_normal": "solaris_natural_normal_background_8chunk_v3",
                }[background["variant"]],
                "eval_render_distance_nodes": 128,
                "eval_simulation_distance_mapblocks": 4,
                "eval_fov_degrees": 70,
                "eval_natural_structures": natural_structures,
                "eval_background": background,
                "eval_background_variant": background["variant"],
                "eval_background_policy": background.get("policy"),
                "eval_action_profile": "solaris_source_aligned_controls_v2",
                "appearance_policy": "solaris_fixed_distinct_players_v1",
                "recording_start_policy": "post_settle_post_calibration_v1",
                "movement_policy": "vanilla_walk_no_sprint",
            })
            if background.get("village_offset_nodes") is not None:
                if background["variant"] == "solaris_plains_village_distant":
                    task_value["solaris_village_offset"] = list(
                        background["village_offset_nodes"]
                    )
                    task_value["solaris_village_seed"] = int(background["village_seed"])
                else:
                    # Backward-compatible replay of v3 plans/captures.
                    task_value["native_village_offset"] = list(
                        background["village_offset_nodes"]
                    )
                    task_value["native_village_seed"] = int(background["village_seed"])
    output = (_output_path(output_root, scenario_id, seed) if output_index is None else
              output_root / f"{output_index:08d}_{scenario_id}_seed{seed}")
    output.mkdir(parents=True, exist_ok=False)
    project_root = Path(__file__).resolve().parents[3]
    template = output / "env_template"
    run_dir = output / "minetest_run"
    try:
        template = prepare_env(backend_root / "craftium-envs/openworld-creative",
                               project_root / "gym_envs/mods/miworld_task", template)
        configure_runtime_libraries(backend_root)
        if str(backend_root) not in sys.path: sys.path.insert(0, str(backend_root))
        from craftium.multiagent_env import MarlCraftiumEnv
        run_dir = prepare_run_dir(output, keep_runtime)
        conf = {
            "fixed_map_seed": seed, "enable_sound": False,
            "miworld_task_spec": _b64json(task_value), "num_emerge_threads": 1,
            "active_block_range": 1, "max_block_send_distance": 2,
            "max_block_generate_distance": 1, "emergequeue_limit_total": 64,
            "emergequeue_limit_generate": 64, "emergequeue_limit_diskonly": 64,
            "max_packets_per_iteration": 10096,
            "dedicated_server_step": SIMULATION_STEP_SECONDS,
            "craftium_sync_dtime": SIMULATION_STEP_SECONDS,
            "world_start_time": 12000, "time_speed": 0, "creative_mode": False,
            "mobs_spawn": False, "hud_scaling": HUD_SCALING, "fov": 72,
            "viewing_range": 30, "smooth_lighting": SMOOTH_LIGHTING,
            # Keep recorded camera poses stable while actors walk.
            "view_bobbing_amount": 0.0,
            "enable_particles": ENABLE_PARTICLES,
            "instance_masks": True,
            "craftium_show_wielded_item": True,
            "craftium_npc_state_path": "npc_state.json", "craftium_npc_export_radius": 40,
            **scenario_runtime_config(spec, task_value.get("agent_kinds")),
        }
        if eval_spec is not None and eval_spec.benchmark == "solaris_compatible_v1":
            conf.update(_solaris_mapgen_config(
                task_value["eval_world_type"],
                natural_structures=bool(task_value["eval_natural_structures"]),
            ))
        env = MarlCraftiumEnv(
            num_agents=spec.num_agents, env_dir=str(template), game_id="VoxeLibre",
            minetest_dir=str(runtime_root), obs_width=VIDEO_WIDTH,
            obs_height=VIDEO_HEIGHT, render_mode="human",
            init_frames=200, frameskip=frameskip, sync_mode=True, pmul=1.0, pipe_proc=True,
            offscreen_sdl=False, max_timesteps=max_steps + 100, run_dir_prefix=run_dir,
            enable_voxel_obs=True, voxel_obs_rx=24, voxel_obs_ry=24, voxel_obs_rz=24,
            mt_server_conf=conf, mt_clients_conf=conf, fps_max=int(ENGINE_FPS_MAX),
            mt_listen_timeout=180_000, mt_server_start_wait=20.0, seed=seed,
            mt_server_port=mt_server_port,
            instance_masks=True,
        )
    except Exception as exc:
        shutil.rmtree(template, ignore_errors=True)
        shutil.rmtree(run_dir, ignore_errors=True)
        _quarantine_output(output, "environment_initialization_exception",
                           error=f"{type(exc).__name__}: {exc}")
        raise
    writers, rollout, runtime_events, protocol_trace = [], None, [], []
    failure: Exception | None = None
    failure_tb = None
    try:
        original_close = env.close
        env.close = lambda clear=True: original_close(clear=False)
        try:
            observations, info = env.reset(seed=seed)
        finally:
            env.close = original_close
        for i in range(spec.num_agents):
            writers.append(cv2.VideoWriter(str(output / f"rgb_agent{i}_source.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"), video_fps(frameskip), VIDEO_SIZE))
        state_path = Path(env.mt_server.run_dir) / "worlds/world/miworld_state.json"
        rollout = EpisodeRollout(
            env, writers[0], state_path, output / "trajectory.jsonl", task_value,
            active_agents=spec.num_agents, num_agents=spec.num_agents,
            agent_writers=writers, entity_state_path=state_path.with_name("npc_state.json"),
        )
        rollout.frames, rollout.frame, rollout.observer_frame, rollout.info = list(observations), observations[0], observations[1], info
        state = {}
        # A rejected local terrain patch triggers deterministic staged searches
        # elsewhere in the same seeded world. Keep driving the synchronized
        # clients while those bounded emerge requests finish.
        for _ in range(480):
            state = rollout.step_many([noop_action() for _ in spec.roles], ["environment_initialize"] * spec.num_agents)
            if state.get("status") in {"running", "success"}: break
            if any(e.get("event") == "task_failed" for e in state.get("events") or ()):
                break
        if state.get("status") not in {"running", "success"}:
            (output / "initialization_state.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n")
            reasons = [event.get("reason") for event in state.get("events") or ()
                       if event.get("event") == "task_failed"]
            suffix = f": {reasons[-1]}" if reasons else ""
            raise RuntimeError(f"scenario task did not initialize{suffix}")
        settle_steps = _settle_players(rollout, spec.num_agents)
        # Terrain-dependent cleanup stages are created by the task mod. Export
        # their real geometry/text as part of this episode's metadata.
        task_value = dict(rollout.state().get("task") or task_value)
        teachers, yaw, pitch = _calibrate(rollout, spec.num_agents)
        # Initialization, falling/settling, and calibration are warm-up. Begin
        # the aligned episode only from the stable two-player start state.
        rollout.begin_aligned_recording()
        controllers = []
        for i, role in enumerate(spec.roles):
            if role == Role.BUILDER:
                controllers.append(TaskTeacherController(teachers[i]))
            else:
                controllers.append(make_role_controller(
                    role, BehaviorConfig(seed * 101 + i, yaw[i], pitch[i]),
                    task_value["agent_kinds"][f"agent{i}"],
                ))
        runner = ScenarioRunner(ScenarioBundle(
            spec, make_protocol(spec, seed, episode_type, eval_branch), tuple(controllers)))
        replay_keys = replay_mouse = replay_sources = None
        if replay_episode is not None:
            with np.load(Path(replay_episode) / "data.npz", allow_pickle=False) as replay:
                replay_keys = np.asarray(replay["action_keys"]).copy()
                replay_mouse = np.asarray(replay["action_mouse"]).copy()
                replay_sources = np.asarray(replay["action_source"]).copy()
            if replay_keys.shape[:2] != replay_mouse.shape[:2]:
                raise ValueError("replay action key/mouse lengths do not match")
            if replay_keys.shape[1] != spec.num_agents:
                raise ValueError("replay agent count does not match scenario")
        replay_start_step = rollout.step_index
        seen_attacks: set[tuple] = set()
        scenario_complete = False
        last_progress_step = rollout.step_index
        last_remaining = None
        stop_reason = None
        # ``max_steps`` is the usable episode budget. Natural-site search,
        # client settling and camera calibration happen before the protocol and
        # must not silently consume that budget on difficult world seeds.
        episode_end_step = rollout.step_index + (
            len(replay_keys) if replay_keys is not None else max_steps
        )
        while rollout.step_index < episode_end_step:
            state = rollout.state(); runtime_events.extend(_attack_events(
                state, seen_attacks, max(0, rollout.step_index - 1)))
            actions, sources, protocol = runner.tick(
                step=rollout.step_index, task_state=state, info=rollout.info,
                selected_slots=rollout.selected_slots,
            )
            if replay_keys is not None:
                replay_index = rollout.step_index - replay_start_step
                actions = []
                for agent_index in range(spec.num_agents):
                    action = {"mouse": replay_mouse[replay_index, agent_index].copy()}
                    action.update({
                        key: bool(replay_keys[replay_index, agent_index, key_index])
                        for key_index, key in enumerate(ACTION_KEYS)
                    })
                    actions.append(action)
                sources = [str(value) for value in replay_sources[replay_index]]
            protocol_trace.append({
                "step": rollout.step_index, "mode": protocol.mode,
                "phase": protocol.phase, "complete": protocol.complete,
                "underwater": [bool(((state.get("agents") or {}).get(f"agent{i}") or {}).get(
                    "underwater", False)) for i in range(spec.num_agents)],
                "objectives": [
                    {"agent_index": i, "role": spec.roles[i].value, "kind": objective.kind,
                     "target": None if objective.target is None else {
                         "x": objective.target.x, "y": objective.target.y, "z": objective.target.z},
                     "region_radius": objective.region_radius,
                     "metadata": dict(objective.metadata)}
                    for i, objective in enumerate(protocol.objectives)
                ],
            })
            runtime_events.extend(_attack_attempts(
                actions, spec.roles, runner.controllers, rollout.step_index, protocol.phase,
                sources, state.get("entities")))
            rollout.selected_targets = runner.selected_targets()
            state = rollout.step_many(actions, sources)
            task_done = state.get("status") == "success"
            remaining = state.get("remaining")
            if remaining != last_remaining:
                last_remaining, last_progress_step = remaining, rollout.step_index
            if (spec.builder_slots and not eval_branch and not task_done
                    and rollout.step_index - last_progress_step >= 400):
                stop_reason = "builder_no_edit_progress_400_steps"
                runtime_events.append({"event": "collection_stalled", "step": rollout.step_index,
                                       "reason": stop_reason, "remaining": remaining})
                break
            # Free-edit and combat episodes are defined by their timed protocol;
            # the task object only provides a shared origin/inventory. Requiring
            # those agents to accidentally finish builder geometry made natural
            # terrain episodes seed-dependent and mislabeled their objective.
            scenario_complete = (protocol.complete
                                 if eval_branch or spec.protocol in {
                                     "free_edit", "combat", "appearance_counterfactual"
                                 }
                                 else task_done and protocol.complete)
            if scenario_complete and replay_keys is None: break
        final_runtime_state = rollout.state()
        runtime_events.extend(_attack_events(
            final_runtime_state, seen_attacks, max(0, rollout.step_index - 1)))
        rollout.write_training_data(output / "data.npz")
        rollout.write_player_appearances(output / "players")
        task_events = list(rollout.task_events)
        events = _link_combat_events([*task_events, *runtime_events])
        with (output / "events.jsonl").open("w") as handle:
            for event in events: handle.write(json.dumps(event, separators=(",", ":")) + "\n")
        with (output / "protocol.jsonl").open("w") as handle:
            for record in protocol_trace: handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        summary = {"scenario_id": scenario_id, "episode_type": episode_type,
                   "stop_reason": stop_reason,
                   "eval_suite": None if eval_spec is None else eval_spec.suite,
                   "eval_branch": eval_branch,
                   # Final acceptance is filled after structural/semantic
                   # validation. Keep protocol completion separately.
                   "success": False,
                   "scenario_complete": scenario_complete, "steps": rollout.step_index,
                   "split": split, "root_group_id": root_group_id,
                   "appearance_group_id": appearance_group_id,
                   "appearance_variant_index": appearance_variant_index,
                   "plan_episode_index": plan_episode_index,
                   "protocol_mode": protocol.mode, "protocol_phase": protocol.phase,
                   "protocol_complete": protocol.complete,
                   "settle_steps": settle_steps,
                   "wall_seconds": time.monotonic() - started,
                   "block_events": sum(e.get("event") in {"block_dug", "block_placed"} for e in task_events),
                   # `attack_events` remains a compatibility aggregate, but in
                   # event-v3 it counts confirmed damage rather than contacts.
                   "attack_events": sum(e.get("event") == "damage" for e in events),
                   "damage_events": sum(e.get("event") == "damage" for e in events),
                   "attack_contact_events": sum(
                       e.get("event") == "attack_contact" for e in events),
                   "attack_attempts": sum(e.get("event") == "attack_attempt" for e in runtime_events),
                   "output_dir": str(output)}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    except Exception as exc:
        failure = exc
        failure_tb = sys.exc_info()[2]
    finally:
        for writer in writers: writer.release()
        if rollout: rollout.close()
        try: env.close(clear=False)
        except ConnectionError: pass
        if not keep_runtime:
            shutil.rmtree(template, ignore_errors=True); shutil.rmtree(run_dir, ignore_errors=True)
    if failure is not None:
        _quarantine_output(output, "collection_exception",
                           error=f"{type(failure).__name__}: {failure}")
        raise failure.with_traceback(failure_tb)
    agent_files = []
    for i in range(spec.num_agents):
        source, final = output / f"rgb_agent{i}_source.mp4", output / f"rgb_agent{i}.mp4"
        # A production worker can emit up to four views. Bound x264's otherwise
        # host-wide thread pool so many concurrent episodes do not starve the
        # synchronized game servers and cause missing map packets/actions.
        run_ffmpeg([
            "-y", "-loglevel", "error", "-i", str(source),
            "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
            "-crf", "25", "-pix_fmt", "yuv420p", str(final),
        ])
        source.unlink(); agent_files.append(final.name)
    os.link(output / "rgb_agent0.mp4", output / "rgb_h264.mp4")
    manifest = {"schema_version": SCHEMA_VERSION, **task_value, "seed": seed,
        "split": split, "root_group_id": root_group_id,
        "plan_episode_index": plan_episode_index,
        "success": summary["success"], "num_agents": spec.num_agents,
        "active_agents": spec.num_agents, "agent_video_files": agent_files,
        "video_file": "rgb_h264.mp4", "trajectory_file": "trajectory.jsonl",
        "event_file": "events.jsonl", "protocol_file": "protocol.jsonl",
        "training_data_file": "data.npz",
        "world_replay_file": "world_replay.json",
        "training_schema_version": TRAINING_SCHEMA_VERSION,
        "event_schema_version": EVENT_SCHEMA_VERSION,
        "appearance_schema_version": APPEARANCE_SCHEMA_VERSION,
        "player_appearance_root": "players",
        "action_schema_version": ACTION_SCHEMA_VERSION, "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT, "fps": video_fps(frameskip),
        "frameskip": frameskip,
        "visual": visual_metadata(),
        "entity_supervision": ENTITY_SUPERVISION,
        "frames": summary["steps"] + 1,
        "action_steps": summary["steps"]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    build_episode_replay(output)
    metadata = {"schema_version": TRAINING_SCHEMA_VERSION, "num_agents": spec.num_agents,
        "active_agents": spec.num_agents, "num_actions": summary["steps"],
        "num_observations": summary["steps"] + 1, "action_keys": list(ACTION_KEYS),
        "hotbar_palette": list(HOTBAR_PALETTE), "item_vocabulary": ITEM_VOCABULARY,
        "entity_supervision": ENTITY_SUPERVISION,
        "data_sha256": hashlib.sha256((output / "data.npz").read_bytes()).hexdigest(),
        "world_replay_sha256": hashlib.sha256(
            (output / "world_replay.json").read_bytes()).hexdigest()}
    (output / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    validation = validate_scenario_episode(output)
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    accepted = bool(validation.get("usable"))
    summary["success"] = accepted
    manifest["success"] = accepted
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not validation.get("usable"):
        output = _quarantine_output(output, "validation_rejected",
                                    validation_errors=validation.get("errors", []))
        summary["output_dir"] = str(output)
    return {**summary, "validation": validation}
