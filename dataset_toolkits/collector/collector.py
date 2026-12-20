from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import signal
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .appearance import APPEARANCE_SCHEMA_VERSION, write_player_views
from .cooperation import DEFAULT_COOPERATION_MODE, cooperative_task
from .schema import SCHEMA_VERSION, validate_episode
from .runtime.state import RuntimeStateReader
from .segments import build_segments
from .tasks import TaskSpec
from .teacher import TaskTeacher, noop_action
from .video import run_ffmpeg
from .visuals import (
    COOPERATIVE_VIDEO_SIZE, ENABLE_PARTICLES, ENGINE_FPS_MAX, HUD_SCALING, SIMULATION_STEP_SECONDS, SMOOTH_LIGHTING,
    VIDEO_HEIGHT, VIDEO_SIZE, VIDEO_WIDTH, video_fps, visual_metadata,
)


ACTION_KEYS = (
    "forward", "backward", "left", "right", "jump", "aux1", "sneak", "zoom",
    "dig", "place", "drop", "inventory", "slot_1", "slot_2", "slot_3", "slot_4",
    "slot_5", "slot_6", "slot_7", "slot_8", "slot_9",
)
LEGACY_2DACTION_KEYS = (
    "forward", "backward", "left", "right", "jump", "aux1", "sneak", "dig", "place",
    "drop", "slot_1", "slot_2", "slot_3", "slot_4", "slot_5", "slot_6", "slot_7",
    "slot_8", "slot_9",
)
HOTBAR_PALETTE = (
    "mcl_tools:pick_iron", "mcl_core:cobble", "mcl_core:wood", "mcl_core:tree",
    "mcl_core:glass", "mcl_core:brick_block", "mcl_core:stonebrick", "mcl_core:dirt",
    "mcl_ocean:sea_lantern",
)
NPC_WEAPON_ITEMS = ("miworld_task:npc_sword", "miworld_task:npc_axe")
ITEM_VOCABULARY = {
    item: index + 1 for index, item in enumerate(sorted((*HOTBAR_PALETTE, *NPC_WEAPON_ITEMS)))
}
# Preserve all existing IDs; the role-specific shovel is appended for S05/S06
# roamers instead of re-sorting the established checkpoint vocabulary.
ITEM_VOCABULARY["mcl_tools:shovel_iron"] = max(ITEM_VOCABULARY.values()) + 1
ACTION_SCHEMA_VERSION = "miworld-continuous-actions-v1"
EVENT_SCHEMA_VERSION = "miworld-events-v3"
ENTITY_SUPERVISION = {
    "alignment": "observation_t",
    "instance_mask": "uint16_active_object_id",
    "instance_mask_background": 0,
    "instance_mask_observer_wielded_item": 65535,
    "instance_mask_source": "synchronized_engine_render_pass",
    "model_input": False,
}
ENV_STEP_TIMEOUT_SECONDS = float(os.environ.get("MIWORLD_ENV_STEP_TIMEOUT_SECONDS", "60"))


def _align_new_task_events(before: dict, after: dict, transition_index: int) -> list[dict]:
    """Attach the exact action transition to newly appended server events."""
    before_events = list(before.get("events") or ())
    after_events = list(after.get("events") or ())
    if after_events[:len(before_events)] == before_events:
        new_events = after_events[len(before_events):]
    else:
        # The server contract is append-only. This fallback tolerates one
        # interrupted state-file read while retaining events from this step.
        new_events = [event for event in after_events if event not in before_events]
    aligned_events = []
    for order, event in enumerate(new_events):
        aligned = {
            **event,
            "transition_index": transition_index,
            "observation_frame": transition_index + 1,
            "within_transition_order": order,
        }
        if aligned.get("event") in {"attack", "damage"} and aligned.get("source"):
            if aligned.get("target") is not None:
                aligned.setdefault("target_entity_id", aligned["target"])
        aligned_events.append(aligned)
    return aligned_events


def _step_with_timeout(env, actions):
    """Bound a stalled multi-client exchange so a collection shard can recover."""
    if ENV_STEP_TIMEOUT_SECONDS <= 0 or not hasattr(signal, "setitimer"):
        return env.step(actions)

    def timed_out(_signum, _frame):
        raise TimeoutError(
            f"environment step exceeded {ENV_STEP_TIMEOUT_SECONDS:g} seconds"
        )

    previous_handler = signal.signal(signal.SIGALRM, timed_out)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, ENV_STEP_TIMEOUT_SECONDS)
    try:
        return env.step(actions)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
TRAINING_SCHEMA_VERSION = "miworld-action-training-v3"


def _entity_arrays(
    snapshots: list[list[dict]], cam_pos: np.ndarray, cam_dir: np.ndarray,
    fov_x: np.ndarray, fov_y: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pack ragged entity snapshots; pixel masks come from the renderer."""
    observations = int(cam_pos.shape[0])
    snapshots = [*snapshots[:observations], *([[]] * max(0, observations - len(snapshots)))]
    # Players are always present in these multi-agent episodes, so an entirely
    # empty state read is an IPC sampling miss rather than a real empty scene.
    # Carry the last complete table across that single observation; the server
    # timestamp remains available separately for age filtering.
    last_snapshot: list[dict] = []
    for frame_index, frame in enumerate(snapshots):
        # `_append_entity_state` can still synthesize position-only player
        # rows when the server JSON read misses. Those rows are non-empty but
        # cannot map rendered pixels, so treat them as the same sampling miss.
        has_render_mapping = any(entity.get("render_object_id") for entity in frame)
        if has_render_mapping:
            last_snapshot = frame
        elif last_snapshot:
            snapshots[frame_index] = last_snapshot
    entity_ids = sorted({str(entity["id"]) for frame in snapshots for entity in frame})
    agents = int(cam_pos.shape[1])
    entities = len(entity_ids)
    index = {entity_id: offset for offset, entity_id in enumerate(entity_ids)}
    valid = np.zeros((observations, entities), dtype=np.bool_)
    position = np.full((observations, entities, 3), np.nan, dtype=np.float32)
    velocity = np.full_like(position, np.nan)
    collisionbox = np.full((observations, entities, 6), np.nan, dtype=np.float32)
    visual_size = np.full((observations, entities, 2), np.nan, dtype=np.float32)
    health = np.full((observations, entities), np.nan, dtype=np.float32)
    health_max = np.full((observations, entities), np.nan, dtype=np.float32)
    alive = np.zeros((observations, entities), dtype=np.bool_)
    render_visible = np.zeros((observations, entities), dtype=np.bool_)
    yaw = np.full((observations, entities), np.nan, dtype=np.float32)
    kind = np.full(entities, "unknown", dtype="<U32")
    raw_kind = np.full(entities, "unknown", dtype="<U64")
    team = np.full(entities, "", dtype="<U32")
    name = np.full(entities, "", dtype="<U128")
    label = np.full(entities, "", dtype="<U128")
    mesh = np.full(entities, "", dtype="<U256")
    textures = np.full(entities, "[]", dtype="<U1024")
    weapon = np.full((observations, entities), "", dtype="<U256")
    render_object_id = np.zeros((observations, entities), dtype=np.uint16)
    parent_render_object_id = np.zeros((observations, entities), dtype=np.uint16)

    for frame_index, frame in enumerate(snapshots):
        for entity in frame:
            entity_index = index[str(entity["id"])]
            valid[frame_index, entity_index] = True
            position[frame_index, entity_index] = _vectors_to_enu(entity["position"])
            velocity[frame_index, entity_index] = _vectors_to_enu(
                entity.get("velocity") or (0.0, 0.0, 0.0))
            box = np.asarray(entity.get("collisionbox") or (-0.3, 0.0, -0.3, 0.3, 1.8, 0.3),
                             dtype=np.float32)
            if box.shape == (6,):
                collisionbox[frame_index, entity_index] = box[[0, 2, 1, 3, 5, 4]]
            size = entity.get("visual_size") or {}
            if isinstance(size, dict):
                visual_size[frame_index, entity_index] = [
                    float(size.get("x", 1.0)), float(size.get("y", 1.0))]
            if entity.get("health") is not None:
                health[frame_index, entity_index] = float(entity["health"])
            if entity.get("health_max") is not None:
                health_max[frame_index, entity_index] = float(entity["health_max"])
            alive[frame_index, entity_index] = bool(entity.get("alive", True))
            render_visible[frame_index, entity_index] = bool(entity.get("is_visible", True))
            if entity.get("yaw") is not None:
                yaw[frame_index, entity_index] = -float(entity["yaw"])
            kind[entity_index] = str(entity.get("kind") or "unknown")
            raw_kind[entity_index] = str(entity.get("raw_kind") or "unknown")
            team[entity_index] = str(entity.get("team") or "")
            name[entity_index] = str(entity.get("name") or "")
            label[entity_index] = str(entity.get("label") or "")
            mesh[entity_index] = str(entity.get("mesh") or "")
            textures[entity_index] = json.dumps(entity.get("textures") or [], separators=(",", ":"))
            weapon[frame_index, entity_index] = str(entity.get("wielded_item") or
                                                     entity.get("weapon_item") or "")
            object_id = entity.get("render_object_id")
            if object_id is not None:
                render_object_id[frame_index, entity_index] = int(object_id)
            parent_object_id = entity.get("parent_render_object_id")
            if parent_object_id is not None:
                parent_render_object_id[frame_index, entity_index] = int(parent_object_id)

    # VoxeLibre's third-person wield-view entity does not carry the ItemStack
    # name itself.  Resolve it through the parent player's render object ID.
    for frame_index in range(observations):
        render_to_entity = {
            int(render_object_id[frame_index, entity_index]): entity_index
            for entity_index in range(entities)
            if valid[frame_index, entity_index] and render_object_id[frame_index, entity_index]
        }
        for entity_index in range(entities):
            parent_id = int(parent_render_object_id[frame_index, entity_index])
            parent_index = render_to_entity.get(parent_id)
            if parent_id and parent_index is not None and not weapon[frame_index, entity_index]:
                weapon[frame_index, entity_index] = weapon[frame_index, parent_index]

    player_health = np.full((observations, agents), np.nan, dtype=np.float32)
    player_alive = np.zeros((observations, agents), dtype=np.bool_)
    player_health_valid = np.zeros((observations, agents), dtype=np.bool_)
    for agent in range(agents):
        entity_index = index.get(f"agent{agent}")
        if entity_index is not None:
            player_health[:, agent] = health[:, entity_index]
            player_alive[:, agent] = alive[:, entity_index]
            player_health_valid[:, agent] = valid[:, entity_index] & np.isfinite(
                health[:, entity_index])
    health_supervision_valid = player_health_valid & player_alive

    return {
        "entity_id": np.asarray(entity_ids), "entity_kind": kind,
        "entity_raw_kind": raw_kind, "entity_team": team, "entity_name": name,
        "entity_label": label, "entity_mesh": mesh, "entity_textures_json": textures,
        "entity_valid": valid, "entity_pos": position, "entity_vel": velocity,
        "entity_collisionbox": collisionbox, "entity_visual_size": visual_size,
        "entity_render_visible": render_visible, "entity_health": health,
        "entity_health_max": health_max,
        "entity_alive": alive, "entity_yaw": yaw, "entity_weapon_name": weapon,
        "entity_render_object_id": render_object_id,
        "entity_parent_render_object_id": parent_render_object_id,
        "player_health": player_health, "player_alive": player_alive,
        "player_health_valid": player_health_valid,
        "health_supervision_valid": health_supervision_valid,
    }


class EpisodeProgressWatchdog:
    """Conservatively stop rollouts that cannot make useful task progress."""

    WAIT_SOURCES = {
        "teacher_wait_target",
        "cooperative_cleanup_wait",
    }
    INTERACTION_SOURCES = {
        "teacher_verified_dig",
        "teacher_verified_place",
    }

    def __init__(
        self,
        max_steps: int,
        *,
        no_progress_steps: int | None = None,
        both_wait_steps: int = 48,
        failed_interactions: int = 16,
    ):
        self.no_progress_steps = (
            no_progress_steps
            if no_progress_steps is not None
            else min(280, max(160, int(max_steps * 0.7)))
        )
        self.both_wait_steps = both_wait_steps
        self.failed_interactions = failed_interactions
        self.last_progress_step = 0
        self.last_completed: int | None = None
        self.last_remaining: int | None = None
        self.last_event_count = 0
        self.last_component_index: int | None = None
        self.wait_streak = 0
        self.interactions_since_progress = 0

    @staticmethod
    def _optional_int(value) -> int | None:
        return None if value is None else int(value)

    def observe(self, step: int, state: dict, sources: list[str] | tuple[str, ...]) -> str | None:
        completed = self._optional_int(state.get("completed"))
        remaining = self._optional_int(state.get("remaining"))
        event_count = len(state.get("events") or ())
        component_index = self._optional_int(
            (state.get("active_component") or {}).get("component_index")
        )
        progressed = self.last_completed is None or any((
            completed is not None and completed > (self.last_completed or 0),
            remaining is not None and self.last_remaining is not None
            and remaining < self.last_remaining,
            event_count > self.last_event_count,
            component_index is not None and self.last_component_index is not None
            and component_index != self.last_component_index,
        ))
        if progressed:
            self.last_progress_step = step
            self.interactions_since_progress = 0
            self.wait_streak = 0

        self.last_completed = completed
        self.last_remaining = remaining
        self.last_event_count = event_count
        self.last_component_index = component_index

        active_sources = tuple(source for source in sources if source != "observer_noop")
        if active_sources and all(source in self.WAIT_SOURCES for source in active_sources):
            self.wait_streak += 1
        else:
            self.wait_streak = 0
        self.interactions_since_progress += sum(
            source in self.INTERACTION_SOURCES for source in active_sources
        )
        stalled_steps = step - self.last_progress_step

        if self.wait_streak >= self.both_wait_steps:
            return "deadlock_no_ready_targets"
        if (stalled_steps >= 48
                and self.interactions_since_progress >= self.failed_interactions):
            return "repeated_interaction_without_progress"
        if stalled_steps >= self.no_progress_steps:
            return "no_target_progress"
        return None


def _encode_action(action: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return full keys, mouse, full 23-d action and legacy 2daction multihot."""
    keys = np.asarray([bool(action.get(key, 0)) for key in ACTION_KEYS], dtype=np.bool_)
    mouse = np.asarray(action.get("mouse", [0.0, 0.0]), dtype=np.float32)
    if mouse.shape != (2,):
        raise ValueError(f"mouse action must have shape (2,), got {mouse.shape}")
    full = np.concatenate((keys.astype(np.float32), mouse))
    legacy = np.zeros(23, dtype=np.bool_)
    legacy[:19] = [bool(action.get(key, 0)) for key in LEGACY_2DACTION_KEYS]
    legacy[19] = mouse[0] < -1e-6
    legacy[20] = mouse[0] > 1e-6
    legacy[21] = mouse[1] < -1e-6
    legacy[22] = mouse[1] > 1e-6
    return keys, mouse, full, legacy


def _vectors_to_enu(value: np.ndarray) -> np.ndarray:
    """Convert Craftium world vectors from x/up/z to east/north/up ordering."""
    return np.asarray(value)[..., [0, 2, 1]]


def _voxels_to_enu(value: np.ndarray) -> np.ndarray:
    """Convert [agent,north,up,east,channel] voxels to ENU axes."""
    array = np.asarray(value)
    if array.ndim != 5:
        raise ValueError(f"unexpected voxel observation shape: {array.shape}")
    return array.transpose(0, 3, 1, 2, 4)


def _camera_matrices(
    cam_pos: np.ndarray, cam_dir: np.ndarray, voxel_center: np.ndarray, voxel_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build normalized local camera positions and OpenCV world-to-camera matrices."""
    cam_pos_local = (cam_pos - (voxel_center.astype(np.float64) - 0.5)) / float(voxel_size - 1)

    def extrinsics(centers: np.ndarray) -> np.ndarray:
        forward = cam_dir / np.clip(np.linalg.norm(cam_dir, axis=-1, keepdims=True), 1e-8, None)
        world_up = np.zeros_like(forward)
        world_up[..., 2] = 1.0
        right = np.cross(forward, world_up)
        degenerate = np.linalg.norm(right, axis=-1, keepdims=True) < 1e-6
        fallback_up = np.zeros_like(forward)
        fallback_up[..., 1] = 1.0
        right = np.where(degenerate, np.cross(forward, fallback_up), right)
        right /= np.clip(np.linalg.norm(right, axis=-1, keepdims=True), 1e-8, None)
        down = np.cross(forward, right)
        rotation = np.stack((right, down, forward), axis=-2)
        translation = -np.einsum("...ij,...j->...i", rotation, centers)
        result = np.zeros((*centers.shape[:-1], 4, 4), dtype=np.float32)
        result[..., :3, :3] = rotation.astype(np.float32)
        result[..., :3, 3] = translation.astype(np.float32)
        result[..., 3, 3] = 1.0
        return result

    return cam_pos_local, extrinsics(cam_pos_local), extrinsics(cam_pos)


def _intrinsics_from_fov(fov_x: np.ndarray, fov_y: np.ndarray) -> np.ndarray:
    result = np.zeros((*fov_x.shape, 3, 3), dtype=np.float32)
    result[..., 0, 0] = 0.5 / np.tan(fov_x / 2.0)
    result[..., 1, 1] = 0.5 / np.tan(fov_y / 2.0)
    result[..., 0, 2] = 0.5
    result[..., 1, 2] = 0.5
    result[..., 2, 2] = 1.0
    return result


def _b64json(value: dict) -> str:
    return base64.b64encode(json.dumps(value, ensure_ascii=False).encode("utf-8")).decode("ascii")


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _action_signature(action: dict) -> str:
    pressed = sorted(key for key, value in action.items() if key != "mouse" and int(value) != 0)
    mouse = np.asarray(action.get("mouse", [0.0, 0.0]), dtype=float)
    if np.any(np.abs(mouse) > 1e-6):
        pressed.append(f"mouse({mouse[0]:+.3f},{mouse[1]:+.3f})")
    return "+".join(pressed) or "noop"


def _next_episode_output(
    output_root: Path, task_id: str, seed: int, stamp: str, output_index: int | None = None,
) -> Path:
    if output_index is not None:
        return output_root / f"{output_index:04d}_{task_id}_seed{seed}_{stamp}"
    max_index = 0
    if output_root.exists():
        for child in output_root.iterdir():
            if not child.is_dir():
                continue
            prefix = child.name.split("_", 1)[0]
            if prefix.isdigit():
                max_index = max(max_index, int(prefix))
    index = max_index + 1
    while True:
        candidate = output_root / f"{index:04d}_{task_id}_seed{seed}_{stamp}"
        if not candidate.exists():
            return candidate
        index += 1


def configure_runtime_libraries(backend_root: Path) -> None:
    runtime_lib = backend_root / "runtime_libs" / "root" / "usr" / "lib" / "x86_64-linux-gnu"
    if not runtime_lib.exists():
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    entries = [entry for entry in current.split(":") if entry]
    if str(runtime_lib) not in entries:
        os.environ["LD_LIBRARY_PATH"] = ":".join([str(runtime_lib), *entries])


def prepare_env(source_env: Path, mod_dir: Path, destination: Path) -> Path:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source_env, destination, symlinks=True)
    for source in source_env.rglob("*"):
        if not source.is_symlink():
            continue
        copied = destination / source.relative_to(source_env)
        copied.unlink()
        copied.symlink_to(source.resolve(), target_is_directory=source.resolve().is_dir())
    target_mod = destination / "mods" / "miworld_task"
    shutil.copytree(mod_dir, target_mod)
    world_config = destination / "worlds" / "world" / "world.mt"
    with world_config.open("a", encoding="utf-8") as handle:
        handle.write("\nload_mod_miworld_task = true\n")
    return destination


def prepare_run_dir(output: Path, keep_runtime: bool) -> Path:
    """Create live engine state locally unless the caller asked to retain it."""
    if keep_runtime:
        path = output / "minetest_run"
    else:
        local_root = Path(os.environ.get(
            "MIWORLD_LOCAL_RUN_ROOT", "/tmp/miworld-minetest-runs"))
        local_root.mkdir(parents=True, exist_ok=True)
        path = local_root / f"{output.name}-{os.getpid()}-{time.time_ns()}"
    path.mkdir(parents=True, exist_ok=False)
    return path


class EpisodeRollout:
    DENSE_INFO_KEYS = (
        "instance_mask", "voxel_obs", "voxel_obs_center", "player_pos", "player_vel", "player_pitch",
        "player_yaw", "cam_pos", "cam_dir", "cam_fov_x", "cam_fov_y", "pointed_type",
        "pointed_node_under", "pointed_node_above", "pointed_intersection_point",
        "pointed_intersection_normal", "mt_dtime",
    )
    VECTOR_INFO_KEYS = {
        "voxel_obs_center", "player_pos", "player_vel", "cam_pos", "cam_dir",
        "pointed_node_under", "pointed_node_above", "pointed_intersection_point",
        "pointed_intersection_normal",
    }

    def __init__(self, env, writer, state_path: Path, trajectory_path: Path, task: dict,
                 *, active_agents: int, num_agents: int = 2, second_writer=None,
                 combined_writer=None, agent_writers: list | None = None,
                 entity_state_path: Path | None = None,
                 texture_roots: list[Path] | None = None):
        if num_agents < 2:
            raise ValueError("EpisodeRollout requires at least two agent slots")
        if not 0 <= active_agents <= num_agents:
            raise ValueError("active_agents must be between zero and num_agents")
        self.env = env
        self.writer = writer
        self.state_path = state_path
        if texture_roots is None and len(state_path.parents) >= 3:
            runtime_root = state_path.parents[2]
            texture_roots = [
                runtime_root / "games" / "VoxeLibre" / "textures",
                runtime_root / "mods" / "miworld_task" / "textures",
            ]
        self.texture_roots = list(texture_roots or ())
        self.state_reader = RuntimeStateReader(state_path, entity_state_path)
        self.trajectory_path = trajectory_path
        self.task = task
        self.num_agents = num_agents
        self.frames = [None] * num_agents
        self.frame = None
        self.observer_frame = None
        self.info = None
        self.selected_targets = [None] * num_agents
        self.step_index = 0
        self.action_counts = Counter()
        self.agent_action_counts = [Counter() for _ in range(num_agents)]
        self.active_agents = active_agents
        self.second_writer = second_writer
        self.combined_writer = combined_writer
        if agent_writers is None:
            agent_writers = [writer, second_writer] + [None] * max(0, num_agents - 2)
        if len(agent_writers) != num_agents:
            raise ValueError("agent_writers length must match num_agents")
        self.agent_writers = list(agent_writers)
        self.dense_state: dict[str, list[np.ndarray]] = {
            key: [] for key in self.DENSE_INFO_KEYS
        }
        self.training_state: dict[str, list] = {
            "action_keys": [], "action_mouse": [], "action": [], "action_continuous": [],
            "action_2daction_legacy": [], "action_source": [], "policy_train_mask": [],
            "language_policy_train_mask": [], "npc_policy_train_mask": [],
            "native_npc_policy_train_mask": [],
            "roaming_policy_train_mask": [],
            "intentional_wait_mask": [], "active_agent_mask": [], "selected_slot": [],
            "wielded_item_id": [], "inventory_item_ids": [], "reward": [], "termination_flag": [],
            "truncation_flag": [], "component_index": [], "component_id": [],
            "planned_target": [], "planned_target_valid": [], "remaining_targets": [],
            "completed_targets": [], "selected_target": [], "selected_target_valid": [],
            "timestep_craftium": [],
        }
        self.selected_slots = np.zeros(num_agents, dtype=np.int16)
        self.entity_snapshots: list[list[dict]] = []
        self.entity_state_time_us: list[float] = []
        self.task_events: list[dict] = []
        self._last_task_events: list[dict] | None = None
        self._trajectory_handle = None
        # Scenario collectors may use the live clients for site initialization,
        # settling, and mouse calibration before the usable episode begins.
        # Those warm-up actions must not leak into videos or aligned tensors.
        self.recording_started = False
        # Full-resolution uint16 masks dominate episode memory.  Stream them
        # to a contiguous temporary file and memory-map it when creating the
        # final NPZ instead of retaining and then stacking two multi-GB copies.
        self._mask_stream_path = trajectory_path.with_name("instance_mask.raw.partial")
        self._mask_stream_handle = None
        self._mask_frame_shape: tuple[int, ...] | None = None
        self._mask_frame_count = 0

    def close(self) -> None:
        if self._trajectory_handle is not None:
            self._trajectory_handle.close()
            self._trajectory_handle = None
        if self._mask_stream_handle is not None:
            self._mask_stream_handle.close()
            self._mask_stream_handle = None
        self._mask_stream_path.unlink(missing_ok=True)

    @staticmethod
    def _agent_info(info: dict, key: str, agent_index: int = 0):
        value = info.get(key)
        if value is None:
            return None
        array = np.asarray(value)
        return array[agent_index] if array.ndim > 0 else array

    def _append_dense_state(self, info: dict) -> None:
        for key in self.DENSE_INFO_KEYS:
            value = info.get(key)
            if value is not None:
                array = np.asarray(value)
                if key == "instance_mask":
                    array = np.ascontiguousarray(array, dtype=np.uint16)
                    if self._mask_frame_shape is None:
                        self._mask_frame_shape = array.shape
                        self._mask_stream_path.parent.mkdir(parents=True, exist_ok=True)
                        self._mask_stream_handle = self._mask_stream_path.open("wb")
                    elif array.shape != self._mask_frame_shape:
                        raise RuntimeError(
                            f"instance-mask shape changed from {self._mask_frame_shape} to {array.shape}")
                    assert self._mask_stream_handle is not None
                    self._mask_stream_handle.write(array.tobytes(order="C"))
                    self._mask_frame_count += 1
                    continue
                if key == "voxel_obs":
                    array = _voxels_to_enu(array).astype(np.int16, copy=False)
                elif key in self.VECTOR_INFO_KEYS:
                    array = _vectors_to_enu(array)
                elif key in {"player_pitch", "player_yaw"}:
                    array = -array
                self.dense_state[key].append(array.copy())

    def _append_entity_state(self, state: dict, info: dict) -> None:
        """Store observation-aligned labels without adding them to model inputs."""
        records = {
            str(value.get("id")): copy.deepcopy(value)
            for value in state.get("entities") or () if value.get("id")
        }
        positions = np.asarray(info.get("player_pos", []))
        velocities = np.asarray(info.get("player_vel", []))
        for agent in range(min(self.num_agents, len(positions))):
            entity_id = f"agent{agent}"
            record = records.setdefault(entity_id, {
                "id": entity_id, "kind": "player", "raw_kind": "human_like",
                "team": "player", "alive": True,
            })
            record["position"] = np.asarray(positions[agent]).tolist()
            if agent < len(velocities):
                record["velocity"] = np.asarray(velocities[agent]).tolist()
        self.entity_snapshots.append(list(records.values()))
        world_time = state.get("world_time_us")
        self.entity_state_time_us.append(
            float(world_time) if world_time is not None else np.nan)

    def begin_aligned_recording(self) -> None:
        if self.frame is None or self.info is None:
            return
        if self.recording_started:
            raise RuntimeError("aligned recording has already started")
        self.recording_started = True
        if not any(frame is not None for frame in self.frames):
            self.frames[0] = self.frame
            if self.num_agents > 1:
                self.frames[1] = self.observer_frame
        for frame, writer in zip(self.frames, self.agent_writers):
            if frame is not None and writer is not None:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if self.combined_writer is not None and all(
            frame is not None for frame in self.frames[:2]
        ):
            combined = np.hstack(tuple(self.frames[:2]))
            self.combined_writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        self._append_dense_state(self.info)
        state = self.state()
        self._last_task_events = copy.deepcopy(list(state.get("events") or ()))
        self.task_events = [
            {
                **copy.deepcopy(event),
                "observation_frame": 0,
                "initialization_event": True,
            }
            for event in self._last_task_events
        ]
        self._append_entity_state(state, self.info)

    @staticmethod
    def _target_position(target_record) -> tuple[np.ndarray, bool]:
        target = (target_record or {}).get("target") if isinstance(target_record, dict) else None
        if not isinstance(target, dict):
            return np.zeros(3, dtype=np.int32), False
        raw = np.asarray([target.get("x", 0), target.get("y", 0), target.get("z", 0)])
        return _vectors_to_enu(raw).astype(np.int32), True

    def _record_training_step(self, info: dict, before: dict, actions: list[dict], sources: list[str]) -> None:
        encoded = [_encode_action(action) for action in actions]
        self.training_state["action_keys"].append(np.stack([item[0] for item in encoded]))
        self.training_state["action_mouse"].append(np.stack([item[1] for item in encoded]))
        self.training_state["action_continuous"].append(np.stack([item[2] for item in encoded]))
        self.training_state["action"].append(np.stack([item[3] for item in encoded]))
        self.training_state["action_2daction_legacy"].append(np.stack([item[3] for item in encoded]))
        self.training_state["action_source"].append(sources)
        if len(actions) != self.num_agents or len(sources) != self.num_agents:
            raise ValueError("actions and sources must match num_agents")
        active = np.arange(self.num_agents) < self.active_agents
        excluded = np.asarray([
            source.startswith("environment_") or source.startswith("teacher_calibrate_")
            for source in sources
        ])
        waits = np.asarray([
            any(token in source for token in ("wait", "delayed", "paused", "block_hold"))
            for source in sources
        ])
        self.training_state["active_agent_mask"].append(active)
        self.training_state["policy_train_mask"].append(active & ~excluded)
        roles = self.task.get("agent_roles") or {}
        role_values = np.asarray([roles.get(f"agent{index}") for index in range(self.num_agents)])
        valid_policy = active & ~excluded
        language_valid = valid_policy & np.asarray([
            not source.startswith("post_task_") for source in sources
        ])
        self.training_state["language_policy_train_mask"].append(language_valid & (role_values == "builder"))
        npc_policy_mask = valid_policy & np.isin(
            role_values, ("peaceful_npc", "hostile_npc", "defender_npc"))
        self.training_state["npc_policy_train_mask"].append(npc_policy_mask)
        # Compatibility alias for readers written before all NPCs used normal
        # player-shaped agent slots.
        self.training_state["native_npc_policy_train_mask"].append(npc_policy_mask)
        self.training_state["roaming_policy_train_mask"].append(valid_policy & (role_values == "roamer"))
        self.training_state["intentional_wait_mask"].append(active & waits)
        self.training_state["selected_slot"].append(self.selected_slots.copy())
        hotbars = self._inventory_item_ids(before)
        self.training_state["inventory_item_ids"].append(hotbars.copy())
        self.training_state["wielded_item_id"].append(
            hotbars[np.arange(self.num_agents), self.selected_slots])
        component = before.get("active_component") or {}
        self.training_state["component_index"].append(int(component.get("component_index") or 0))
        self.training_state["component_id"].append(str(component.get("component_id") or ""))
        target_positions = []
        target_valid = []
        for index in range(self.num_agents):
            agent = ((before.get("agents") or {}).get(f"agent{index}") or {})
            if index == 0 and not before.get("agents"):
                target_record = (before.get("targets") or [None])[0]
            else:
                target_record = (agent.get("targets") or [None])[0]
            position, valid = self._target_position(target_record)
            target_positions.append(position)
            target_valid.append(valid)
        self.training_state["planned_target"].append(np.stack(target_positions))
        self.training_state["planned_target_valid"].append(target_valid)
        selected_positions = []
        selected_valid = []
        for selected in self.selected_targets:
            if selected is None:
                selected_positions.append(np.zeros(3, dtype=np.int32))
                selected_valid.append(False)
            else:
                selected_positions.append(_vectors_to_enu(np.asarray(selected)).astype(np.int32))
                selected_valid.append(True)
        self.training_state["selected_target"].append(np.stack(selected_positions))
        self.training_state["selected_target_valid"].append(selected_valid)
        self.training_state["remaining_targets"].append(int(before.get("remaining") or 0))
        self.training_state["completed_targets"].append(int(before.get("completed") or 0))
        self.training_state["timestep_craftium"].append(self.step_index)

        for index, action in enumerate(actions):
            for slot in range(1, 10):
                if action.get(f"slot_{slot}", 0):
                    self.selected_slots[index] = slot - 1

    def _inventory_item_ids(self, state: dict | None = None) -> np.ndarray:
        hotbars = np.broadcast_to(
            np.asarray([ITEM_VOCABULARY[item] for item in HOTBAR_PALETTE], dtype=np.int16),
            (self.num_agents, len(HOTBAR_PALETTE)),
        ).copy()
        weapons = self.task.get("agent_weapons") or {}
        roles = self.task.get("agent_roles") or {}
        mine_together = self.task.get("episode_type") == "mine_together"
        for agent in range(self.num_agents):
            if roles.get(f"agent{agent}") == "roamer" or mine_together:
                hotbars[agent, 0] = ITEM_VOCABULARY["mcl_tools:shovel_iron"]
            agent_state = ((state or {}).get("agents") or {}).get(f"agent{agent}") or {}
            slot_1_item = agent_state.get("hotbar_slot_1_item")
            if slot_1_item in ITEM_VOCABULARY:
                hotbars[agent, 0] = ITEM_VOCABULARY[slot_1_item]
            weapon = (weapons.get(f"agent{agent}") or {}).get("weapon_item")
            if weapon:
                hotbars[agent] = 0
                hotbars[agent, 0] = ITEM_VOCABULARY.get(str(weapon), 0)
        return hotbars

    def write_training_data(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {}
        for key, values in self.dense_state.items():
            if values:
                output_key = {
                    "voxel_obs": "obs_voxel_mt",
                    "voxel_obs_center": "obs_voxel_center",
                    "cam_fov_x": "fov_x",
                    "cam_fov_y": "fov_y",
                    "mt_dtime": "dt_minetest",
                }.get(key, key)
                arrays[output_key] = np.stack(values)
        mask_array = None
        if self._mask_frame_count:
            if self._mask_stream_handle is not None:
                self._mask_stream_handle.flush()
                self._mask_stream_handle.close()
                self._mask_stream_handle = None
            assert self._mask_frame_shape is not None
            mask_array = np.memmap(
                self._mask_stream_path, mode="r", dtype=np.uint16,
                shape=(self._mask_frame_count, *self._mask_frame_shape),
            )
            arrays["instance_mask"] = mask_array
        for key, values in self.training_state.items():
            arrays[key] = np.asarray(values)
        timesteps = len(arrays["action"])
        if "inventory_item_ids" not in arrays:
            arrays["inventory_item_ids"] = np.broadcast_to(
                self._inventory_item_ids(), (timesteps, self.num_agents, len(HOTBAR_PALETTE))
            ).copy()
        if {"cam_pos", "cam_dir", "obs_voxel_center", "obs_voxel_mt"}.issubset(arrays):
            voxel_size = int(arrays["obs_voxel_mt"].shape[2])
            local, local_ext, global_ext = _camera_matrices(
                arrays["cam_pos"], arrays["cam_dir"], arrays["obs_voxel_center"], voxel_size,
            )
            arrays["cam_pos_local"] = local
            arrays["extrinsics_local"] = local_ext
            arrays["extrinsics_global"] = global_ext
        if {"fov_x", "fov_y"}.issubset(arrays):
            arrays["intrinsics"] = _intrinsics_from_fov(arrays["fov_x"], arrays["fov_y"])
        if {"cam_pos", "cam_dir", "fov_x", "fov_y"}.issubset(arrays):
            arrays.update(_entity_arrays(
                self.entity_snapshots, arrays["cam_pos"], arrays["cam_dir"],
                arrays["fov_x"], arrays["fov_y"],
            ))
            times = self.entity_state_time_us[:len(arrays["cam_pos"])]
            arrays["entity_state_time_us"] = np.asarray([
                *times, *([np.nan] * (len(arrays["cam_pos"]) - len(times)))
            ], dtype=np.float64)
        if "obs_voxel_mt" not in arrays or np.all(arrays["obs_voxel_mt"][..., 0] == 127):
            raise RuntimeError(
                "voxel observations are unavailable (all nodes are CONTENT_IGNORE); "
                "refusing to save unusable action-training data"
            )
        if arrays:
            try:
                np.savez_compressed(path, **arrays)
            finally:
                arrays.pop("instance_mask", None)
                if mask_array is not None:
                    mask_array._mmap.close()
                self._mask_stream_path.unlink(missing_ok=True)

    def write_player_appearances(self, path: Path) -> list[dict]:
        return write_player_views(
            path, self.entity_snapshots, self.num_agents, self.texture_roots,
            self.task.get("skin_catalog_ids"),
        )

    def state(self) -> dict:
        return self.state_reader.read()

    def step_many(self, actions: list[dict], sources: list[str]) -> dict:
        if len(actions) != self.num_agents or len(sources) != self.num_agents:
            raise ValueError(
                f"expected {self.num_agents} actions/sources, got {len(actions)}/{len(sources)}"
            )
        if not self.recording_started:
            observations, _, _, _, info = _step_with_timeout(self.env, actions)
            self.frames = [observations[index] for index in range(self.num_agents)]
            self.frame = self.frames[0]
            self.observer_frame = self.frames[1]
            self.info = info
            return self.state()
        before = self.state()
        # Craftium's asynchronous buffers may be reused by the next receive. Keep
        # an immutable decision-time snapshot for accurate trajectory diagnostics.
        info_before = {
            key: np.asarray(value).copy() if value is not None else None
            for key, value in self.info.items()
        }
        actions_before = copy.deepcopy(actions)
        sources_before = list(sources)
        self._record_training_step(info_before, before, actions_before, sources_before)
        observations, rewards, terminated, truncated, info = _step_with_timeout(self.env, actions)
        self.frames = [observations[index] for index in range(self.num_agents)]
        self.frame = self.frames[0]
        self.observer_frame = self.frames[1]
        self.info = info
        for frame, writer in zip(self.frames, self.agent_writers):
            if writer is not None:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if self.combined_writer is not None:
            combined = np.hstack(tuple(self.frames[:2]))
            self.combined_writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        self._append_dense_state(info)
        after = self.state()
        self._append_entity_state(after, info)
        event_cursor = (
            {"events": self._last_task_events}
            if self._last_task_events is not None else before
        )
        aligned_events = _align_new_task_events(event_cursor, after, self.step_index)
        self._last_task_events = copy.deepcopy(list(after.get("events") or ()))
        self.task_events.extend(aligned_events)
        signatures = [_action_signature(action) for action in actions_before]
        self.action_counts[signatures[0]] += 1
        for counts, signature in zip(self.agent_action_counts, signatures):
            counts[signature] += 1
        action_before = actions_before[0]
        source = sources_before[0]
        signature = signatures[0]
        record = {
            "frame": self.step_index,
            "block_events": [event for event in aligned_events
                             if event.get("event") in {"block_dug", "block_placed"}],
            "observation_frame": self.step_index,
            "next_observation_frame": self.step_index + 1,
            "task_id": self.task["task_id"],
            "task_text": self.task["task_text"],
            "task_family": self.task["family"],
            "source": source,
            "phase": ("execute" if source in {"teacher_verified_dig", "teacher_verified_place"}
                      else "navigate" if source.startswith("teacher_navigate")
                      else "observe" if source.startswith("environment_") else "aim"),
            "action": _json_safe(action_before),
            "signature": signature,
            "reward": float(np.asarray(rewards)[0]),
            "status_before": before.get("status"),
            "remaining_before": before.get("remaining"),
            "remaining_after": after.get("remaining"),
            "component_before": before.get("active_component"),
            "component_after": after.get("active_component"),
            "crosshair_before": before.get("crosshair"),
            "crosshair_after": after.get("crosshair"),
            "target_before": (before.get("targets") or [None])[0],
            "player_pos_before": _json_safe(self._agent_info(info_before, "player_pos")),
            "player_pos": _json_safe(np.asarray(info.get("player_pos"))[0]),
            "player_vel": _json_safe(self._agent_info(info, "player_vel")),
            "player_pitch": _json_safe(self._agent_info(info, "player_pitch")),
            "player_yaw": _json_safe(self._agent_info(info, "player_yaw")),
            "cam_pos_before": _json_safe(self._agent_info(info_before, "cam_pos")),
            "cam_pos": _json_safe(np.asarray(info.get("cam_pos"))[0]),
            "cam_dir_before": _json_safe(self._agent_info(info_before, "cam_dir")),
            "cam_dir": _json_safe(np.asarray(info.get("cam_dir"))[0]),
            "cam_fov_x": _json_safe(self._agent_info(info, "cam_fov_x")),
            "cam_fov_y": _json_safe(self._agent_info(info, "cam_fov_y")),
            "pointed_type": _json_safe(self._agent_info(info, "pointed_type")),
            "pointed_node_under": _json_safe(np.asarray(info.get("pointed_node_under"))[0]),
            "pointed_node_above": _json_safe(np.asarray(info.get("pointed_node_above"))[0]),
            "pointed_intersection_point": _json_safe(
                self._agent_info(info, "pointed_intersection_point")),
            "pointed_intersection_normal": _json_safe(
                self._agent_info(info, "pointed_intersection_normal")),
            "place_debug_reason": _json_safe(self._agent_info(info, "place_debug_reason")),
            "mt_dtime": _json_safe(self._agent_info(info, "mt_dtime")),
            "terminated": bool(np.asarray(terminated)[0]),
            "truncated": bool(np.asarray(truncated)[0]),
            "agents": [
                {
                    "agent_id": index,
                    "player_name": f"agent{index}",
                    "role": (self.task.get("agent_roles") or {}).get(f"agent{index}"),
                    "source": agent_source,
                    "action": _json_safe(agent_action),
                    "signature": agent_signature,
                    "player_pos_before": _json_safe(
                        self._agent_info(info_before, "player_pos", index)),
                    "player_pos": _json_safe(self._agent_info(info, "player_pos", index)),
                    "cam_pos_before": _json_safe(
                        self._agent_info(info_before, "cam_pos", index)),
                    "cam_dir_before": _json_safe(
                        self._agent_info(info_before, "cam_dir", index)),
                    "cam_pos": _json_safe(self._agent_info(info, "cam_pos", index)),
                    "cam_dir": _json_safe(self._agent_info(info, "cam_dir", index)),
                    "selected_target_before": _json_safe(self.selected_targets[index]),
                    "client_pointed_type_before": _json_safe(
                        self._agent_info(info_before, "pointed_type", index)),
                    "client_pointed_node_under_before": _json_safe(
                        self._agent_info(info_before, "pointed_node_under", index)),
                    "client_pointed_node_above_before": _json_safe(
                        self._agent_info(info_before, "pointed_node_above", index)),
                    "render_pose_before": _json_safe(
                        (((before.get("agents") or {}).get(f"agent{index}") or {}).get("render_pose"))),
                    "crosshair_before": _json_safe(
                        (((before.get("agents") or {}).get(f"agent{index}") or {})
                         .get("crosshair"))),
                    "target_before": (((before.get("agents") or {}).get(f"agent{index}") or {})
                                      .get("targets") or [None])[0],
                }
                for index, (agent_action, agent_source, agent_signature) in enumerate(zip(
                    actions_before, sources_before, signatures,
                ))
            ],
        }
        if self._trajectory_handle is None:
            self._trajectory_handle = self.trajectory_path.open("a", encoding="utf-8")
        self._trajectory_handle.write(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self.training_state["reward"].append(np.asarray(rewards, dtype=np.float32).copy())
        self.training_state["termination_flag"].append(np.asarray(terminated, dtype=np.bool_).copy())
        self.training_state["truncation_flag"].append(np.asarray(truncated, dtype=np.bool_).copy())
        self.step_index += 1
        return after

    def step(self, action: dict, source: str, second_action: dict | None = None,
             second_source: str = "observer_noop") -> dict:
        """Backward-compatible two-agent wrapper; new runners use step_many."""
        if self.num_agents != 2:
            raise ValueError("step() is only valid for two-agent rollouts; use step_many()")
        return self.step_many(
            [action, second_action or noop_action()], [source, second_source]
        )


def _state_for_agent(state: dict, agent_index: int) -> dict:
    if agent_index == 0 and not state.get("agents"):
        return state
    agent = (state.get("agents") or {}).get(f"agent{agent_index}") or {}
    value = dict(state)
    for key in ("targets", "crosshair", "player_pos"):
        if key in agent:
            value[key] = agent[key]
    navigation_side = agent_index
    cooperation_mode = str(((state.get("task") or {}).get("cooperation") or {}).get("mode") or "")
    cooperation = ((state.get("task") or {}).get("cooperation") or {})
    component_index = int((state.get("active_component") or {}).get("component_index") or 0)
    if (cooperation_mode == "coupled_dig_fill" and cooperation.get("pipeline")
            and agent_index == 1):
        components = (state.get("task") or {}).get("components") or ()
        fill_index = next((index for index, component in enumerate(components, 1)
                           if component.get("operation") == "place"), None)
        if fill_index is not None:
            fill_component = dict(components[fill_index - 1])
            fill_component["component_index"] = fill_index
            fill_component["material_slot"] = (state.get("active_component") or {}).get(
                "material_slot", 1)
            value["active_component"] = fill_component
    value["cooperative_agent_index"] = navigation_side
    value["cooperative_actor_index"] = agent_index
    return value


def _calibrate_teachers(rollout: EpisodeRollout, count: int) -> list[TaskTeacher]:
    """Calibrate active teachers after the client has applied each mouse packet."""
    teachers = [TaskTeacher(max_reach=4.2) for _ in range(count)]
    pending = set(range(count))
    for attempt, probe in enumerate((.05, .10, .20, .35), 1):
        if not pending:
            break

        def actions_for(x: float, y: float) -> list[dict]:
            return [
                ({"mouse": np.asarray([x, y], np.float32)}
                 if index in pending else noop_action())
                for index in range(rollout.num_agents)
            ]

        sources = [f"teacher_calibrate_{attempt}"] * rollout.num_agents
        sample_sources = [f"teacher_calibrate_sample_{attempt}"] * rollout.num_agents
        before_yaw = np.asarray(rollout.info["cam_dir"]).copy()
        rollout.step_many(actions_for(probe, 0), sources)
        rollout.step_many([noop_action() for _ in range(rollout.num_agents)], sample_sources)
        after_yaw = np.asarray(rollout.info["cam_dir"]).copy()
        rollout.step_many(actions_for(-probe, 0), sources)
        rollout.step_many([noop_action() for _ in range(rollout.num_agents)], sample_sources)

        before_pitch = np.asarray(rollout.info["cam_dir"]).copy()
        rollout.step_many(actions_for(0, probe), sources)
        rollout.step_many([noop_action() for _ in range(rollout.num_agents)], sample_sources)
        after_pitch = np.asarray(rollout.info["cam_dir"]).copy()
        rollout.step_many(actions_for(0, -probe), sources)
        rollout.step_many([noop_action() for _ in range(rollout.num_agents)], sample_sources)

        for index in list(pending):
            try:
                teachers[index].set_calibration(
                    [before_yaw[index], after_yaw[index],
                     before_pitch[index], after_pitch[index]],
                    probe=probe,
                )
            except RuntimeError:
                continue
            pending.remove(index)
    if pending:
        raise RuntimeError(f"mouse calibration did not affect slots {sorted(pending)}")
    return teachers


def _selected_targets_for_rollout(teachers, num_agents: int = 2) -> list:
    """Keep trajectory diagnostics shaped to the environment's slot count."""
    return ([current.target for current in teachers] + [None] * num_agents)[:num_agents]


def _teacher_info(info: dict, agent_index: int) -> dict:
    return {
        key: np.asarray(info[key])[agent_index]
        for key in ("cam_pos", "cam_dir", "pointed_node_under", "pointed_node_above")
    }


def _cooperative_task(task: dict, mode: str = DEFAULT_COOPERATION_MODE, seed: int = 0) -> dict:
    return cooperative_task(task, mode, seed)


def collect_episode(
    task: TaskSpec,
    output_root: Path,
    backend_root: Path,
    runtime_root: Path,
    *,
    seed: int = 42,
    text_index: int = 0,
    max_steps: int = 500,
    frameskip: int = 1,
    keep_runtime: bool = False,
    builder_mode: str = "teacher",
    cooperation_mode: str = DEFAULT_COOPERATION_MODE,
    output_index: int | None = None,
) -> dict:
    collection_started = time.monotonic()
    project_root = Path(__file__).resolve().parents[2]
    task_value = task.to_dict(text_index)
    if builder_mode != "teacher":
        task_value["builder_mode"] = builder_mode
    if builder_mode not in {"teacher", "cooperative_teacher"}:
        raise ValueError(f"Unsupported builder mode: {builder_mode}")
    if builder_mode == "cooperative_teacher":
        task_value = _cooperative_task(task_value, cooperation_mode, seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_task_id = (f"{task.task_id}_coop-{cooperation_mode}"
                      if builder_mode == "cooperative_teacher" else task.task_id)
    output = _next_episode_output(output_root, output_task_id, seed, stamp, output_index)
    output.mkdir(parents=True, exist_ok=False)
    # Start from the same creative open-world template used by PERSIST. The
    # miworld_task mod clears a local arena before task recording starts.
    source_env = backend_root / "craftium-envs" / "openworld-creative"
    env_template = prepare_env(source_env, project_root / "gym_envs" / "mods" / "miworld_task", output / "env_template")

    configure_runtime_libraries(backend_root)
    if str(backend_root) not in sys.path:
        sys.path.insert(0, str(backend_root))
    from craftium.multiagent_env import MarlCraftiumEnv

    run_dir = prepare_run_dir(output, keep_runtime)
    minetest_conf = {
        "fixed_map_seed": seed,
        "enable_sound": False,
        "miworld_task_spec": _b64json(task_value),
        "num_emerge_threads": 1,
        "active_block_range": 1,
        "max_block_send_distance": 2,
        "max_packets_per_iteration": 10096,
        "dedicated_server_step": SIMULATION_STEP_SECONDS,
        "craftium_sync_dtime": SIMULATION_STEP_SECONDS,
        "max_block_generate_distance": 1,
        "emergequeue_limit_total": 64,
        "emergequeue_limit_generate": 64,
        "emergequeue_limit_diskonly": 64,
        "world_start_time": 12000,
        "time_speed": 0,
        "enable_damage": True,
        "creative_mode": False,
        "enable_pvp": False,
        "mobs_spawn": False,
        "only_peaceful_mobs": True,
        "mcl_logging_mobs_spawn": False,
        "hud_scaling": HUD_SCALING,
        "fov": 72,
        "console_alpha": 0,
        "smooth_lighting": SMOOTH_LIGHTING,
        "performance_tradeoffs": False,
        "enable_particles": ENABLE_PARTICLES,
        "enable_fog": True,
        "directional_colored_fog": True,
        "fog_start": 0.8,
        "gui_scaling": 1.0,
        "display_density_factor": 1.0,
        "viewing_range": 30,
        # Keep recorded camera poses stable while actors walk.
        "view_bobbing_amount": 0.0,
        "shadow_map_max_distance": 30,
        "active_object_send_range_blocks": 2,
        "font_size": 5,
        "mono_font_size": 5,
        "font_shadow": False,
        "repeat_place_time": 0.16,
        "max_packets_per_iteration": 10096,
        "dedicated_server_step": SIMULATION_STEP_SECONDS,
        "craftium_show_wielded_item": True,
        "craftium_npc_state_path": "npc_state.json",
        "craftium_npc_export_radius": 40,
        "instance_masks": True,
    }
    env = MarlCraftiumEnv(
        num_agents=2,
        env_dir=str(env_template),
        game_id="VoxeLibre",
        minetest_dir=str(runtime_root),
        obs_width=VIDEO_WIDTH,
        obs_height=VIDEO_HEIGHT,
        render_mode="human",
        init_frames=200,
        frameskip=frameskip,
        sync_mode=True,
        pmul=1.0,
        pipe_proc=True,
        offscreen_sdl=False,
        max_timesteps=max_steps + 200,
        run_dir_prefix=run_dir,
        enable_voxel_obs=True,
        voxel_obs_rx=24,
        voxel_obs_ry=24,
        voxel_obs_rz=24,
        mt_server_conf=minetest_conf,
        mt_clients_conf=minetest_conf,
        fps_max=int(ENGINE_FPS_MAX),
        mt_listen_timeout=180_000,
        # VoxeLibre world/mod initialization takes several seconds on a cold
        # run. Starting clients after the backend's 1 s default can leave them
        # waiting forever without reconnecting to the eventual game server.
        mt_server_start_wait=20.0,
        instance_masks=True,
        seed=seed,
    )
    environment_prepare_seconds = time.monotonic() - collection_started
    state_path = Path(env.mt_server.run_dir) / "worlds" / "world" / "miworld_state.json"
    entity_state_path = state_path.with_name("npc_state.json")

    writer = None
    second_writer = None
    combined_writer = None
    rollout = None
    started = time.monotonic()
    summary = {}
    early_termination_reason = None
    try:
        original_close = env.close

        def close_preserving_debug(clear: bool = True):
            return original_close(clear=False)

        env.close = close_preserving_debug
        try:
            observations, info = env.reset(seed=seed)
        finally:
            env.close = original_close
        frame = observations[0]
        writer = cv2.VideoWriter(
            str(output / "rgb_source.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            video_fps(frameskip), VIDEO_SIZE,
        )
        second_writer = cv2.VideoWriter(
            str(output / "rgb_agent1_source.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            video_fps(frameskip), VIDEO_SIZE,
        )
        if builder_mode == "cooperative_teacher":
            combined_writer = cv2.VideoWriter(
                str(output / "rgb_cooperative_source.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                video_fps(frameskip), COOPERATIVE_VIDEO_SIZE,
            )
        rollout = EpisodeRollout(
            env, writer, state_path, output / "trajectory.jsonl", task_value,
            active_agents=2 if builder_mode == "cooperative_teacher" else 1,
            second_writer=second_writer, combined_writer=combined_writer,
            entity_state_path=entity_state_path,
        )
        rollout.frame, rollout.observer_frame, rollout.info = frame, observations[1], info
        rollout.begin_aligned_recording()
        state = {}
        for _ in range(80):
            state = rollout.step(noop_action(), "environment_initialize")
            if state.get("status") in {"running", "success"}:
                break
        if state.get("status") not in {"running", "success"}:
            raise RuntimeError(f"Task environment did not initialize: {state}")

        teacher = None
        teachers = None
        cooperative = builder_mode == "cooperative_teacher"
        cooperation = task_value.get("cooperation") or {}
        active_cooperation_mode = str(cooperation.get("mode") or DEFAULT_COOPERATION_MODE)
        # Lua visibility reaches farther than the client's interaction ray.
        # Stay close enough that a server ray hit can also interact in-client.
        teachers = _calibrate_teachers(rollout, 2 if cooperative else 1)
        teacher = teachers[0]

        cleanup_deadline = max_steps + 120
        progress_watchdog = EpisodeProgressWatchdog(max_steps)
        progress_watchdog.observe(rollout.step_index, state, ())
        parked_component = [None, None]
        parking_steps = [0, 0]
        cooperative_step = 0
        while rollout.step_index < cleanup_deadline:
            state = rollout.state()
            if state.get("status") == "success":
                if not any(current.needs_cleanup(_state_for_agent(state, index))
                           for index, current in enumerate(teachers)):
                    break
                cleanup_actions = []
                cleanup_sources = []
                for index, current in enumerate(teachers):
                    agent_state = _state_for_agent(state, index)
                    if current.needs_cleanup(agent_state):
                        action, source = current.cleanup_act(
                            agent_state, _teacher_info(rollout.info, index))
                    else:
                        action, source = noop_action(), "cooperative_cleanup_wait"
                    cleanup_actions.append(action)
                    cleanup_sources.append(source)
                rollout.step(
                    cleanup_actions[0], cleanup_sources[0],
                    cleanup_actions[1], cleanup_sources[1],
                )
                continue
            if rollout.step_index >= max_steps:
                break
            actions = []
            sources = []
            for index, current_teacher in enumerate(teachers):
                agent_state = _state_for_agent(state, index)
                delay_steps = int(cooperation.get("delay_steps") or 0)
                delayed = (cooperative and index == 1
                           and active_cooperation_mode == "dynamic_delayed_start"
                           and cooperative_step < delay_steps)
                if delayed:
                    # Do not advance teacher state while its actions are suppressed.
                    action = noop_action()
                    source = "teacher_cooperative_delayed_start"
                else:
                    action, source = current_teacher.act(
                        agent_state, _teacher_info(rollout.info, index))
                if cooperative and source == "teacher_wait_target":
                    component_id = ((state.get("active_component") or {}).get("component_id"))
                    if component_id != parked_component[index]:
                        parked_component[index] = component_id
                        parking_steps[index] = 8
                    if parking_steps[index] > 0:
                        parking_steps[index] -= 1
                        direction = "right" if index == 1 else "left"
                        action = {direction: 1, "mouse": np.zeros(2, np.float32)}
                        source = "teacher_cooperative_park"
                actions.append(action)
                sources.append(source)
            rollout.selected_targets = _selected_targets_for_rollout(teachers)
            state = rollout.step(actions[0], sources[0],
                                 actions[1] if cooperative else None,
                                 sources[1] if cooperative else "observer_noop")
            cooperative_step += 1
            early_termination_reason = progress_watchdog.observe(
                rollout.step_index, state,
                sources if cooperative else [sources[0]],
            )
            if early_termination_reason is not None:
                break

        if rollout.state().get("status") == "success" and not rollout.state().get("scaffold_positions"):
            for _ in range(4):
                rollout.step(noop_action(), "environment_success_settle")

        final_state = rollout.state()
        rollout.write_training_data(output / "data.npz")
        rollout.write_player_appearances(output / "players")
        if rollout.observer_frame is not None:
            cv2.imwrite(str(output / "preview_observer.jpg"),
                        cv2.cvtColor(rollout.observer_frame, cv2.COLOR_RGB2BGR))
        with (output / "events.jsonl").open("w", encoding="utf-8") as handle:
            for event in rollout.task_events:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        cleanup_complete = not bool(final_state.get("scaffold_positions"))
        summary = {
            "success": final_state.get("status") == "success" and cleanup_complete,
            "task_id": task.task_id,
            "task_text": task_value["task_text"],
            "seed": seed,
            "steps": rollout.step_index,
            "target_count": int(task_value.get("target_count", task.target_count)),
            "completed_targets": final_state.get("completed", 0),
            "remaining_targets": final_state.get("remaining"),
            "scaffold_cleanup_complete": cleanup_complete,
            "wall_seconds": time.monotonic() - started,
            "rollout_seconds": time.monotonic() - started,
            "environment_prepare_seconds": environment_prepare_seconds,
            "early_terminated": early_termination_reason is not None,
            "early_termination_reason": early_termination_reason,
            "fresh_environment": True,
            "runtime_reused": False,
            "builder_mode": builder_mode,
            "cooperation_tier": task_value.get("cooperation_tier"),
            "cooperation_mode": task_value.get("cooperation_mode"),
            "shared_task": task_value.get("shared_task"),
            "agent_roles": task_value.get("agent_roles"),
            "mouse_gain": {"yaw": teacher.gain_x, "pitch": teacher.gain_y} if teacher is not None else None,
            "action_counts": dict(rollout.action_counts),
            "agent_action_counts": [dict(value) for value in rollout.agent_action_counts],
            "output_dir": str(output),
        }
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        if writer is not None:
            writer.release()
        if second_writer is not None:
            second_writer.release()
        if combined_writer is not None:
            combined_writer.release()
        if rollout is not None:
            rollout.close()
        try:
            env.close(clear=False)
        except ConnectionError:
            pass
        if not keep_runtime:
            shutil.rmtree(env_template, ignore_errors=True)
            shutil.rmtree(run_dir, ignore_errors=True)

    postprocess_started = time.monotonic()
    run_ffmpeg([
        "-y", "-loglevel", "error", "-i", str(output / "rgb_source.mp4"),
        "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "25", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output / "rgb_h264.mp4"),
    ])
    run_ffmpeg([
        "-y", "-loglevel", "error", "-i", str(output / "rgb_agent1_source.mp4"),
        "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "25", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output / "rgb_agent1_h264.mp4"),
    ])
    if builder_mode == "cooperative_teacher":
        run_ffmpeg([
            "-y", "-loglevel", "error", "-i",
            str(output / "rgb_cooperative_source.mp4"), "-c:v", "libx264", "-preset",
            "veryfast", "-threads", "2", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output / "rgb_cooperative_h264.mp4"),
        ])
        run_ffmpeg([
            "-y", "-loglevel", "error", "-sseof", "-0.2",
            "-i", str(output / "rgb_cooperative_h264.mp4"), "-frames:v", "1",
            "-threads", "1",
            str(output / "preview_cooperative.jpg"),
        ])
    run_ffmpeg([
        "-y", "-loglevel", "error", "-sseof", "-0.2",
        "-i", str(output / "rgb_h264.mp4"), "-frames:v", "1", "-threads", "1",
        str(output / "preview_final.jpg"),
    ])
    (output / "rgb_source.mp4").unlink(missing_ok=True)
    (output / "rgb_agent1_source.mp4").unlink(missing_ok=True)
    (output / "rgb_cooperative_source.mp4").unlink(missing_ok=True)
    os.link(output / "rgb_h264.mp4", output / "rgb_agent0.mp4")
    os.link(output / "rgb_agent1_h264.mp4", output / "rgb_agent1.mp4")
    data_sha256 = hashlib.sha256((output / "data.npz").read_bytes()).hexdigest()
    (output / "sha256.txt").write_text(data_sha256 + "\n", encoding="ascii")
    segment_count = build_segments(output, task_value, video_fps(frameskip))
    summary["segment_count"] = segment_count
    summary["postprocess_seconds"] = time.monotonic() - postprocess_started
    summary["wall_seconds"] = time.monotonic() - collection_started
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        **task_value,
        "seed": seed,
        "success": summary["success"],
        "trajectory_file": "trajectory.jsonl",
        "event_file": "events.jsonl",
        "segment_file": "segments.jsonl",
        "segment_count": segment_count,
        "video_file": "rgb_h264.mp4",
        "observer_preview_file": "preview_observer.jpg",
        "width": VIDEO_WIDTH,
        "height": VIDEO_HEIGHT,
        "fps": video_fps(frameskip),
        "frameskip": frameskip,
        "visual": visual_metadata(),
        "frames": summary["steps"] + 1,
        "action_steps": summary["steps"],
        "teacher": "privileged_geometry_teacher_v1",
        "builder_mode": builder_mode,
        "num_agents": 2,
        "active_agents": 2 if builder_mode == "cooperative_teacher" else 1,
        "agent_video_files": ["rgb_agent0.mp4", "rgb_agent1.mp4"],
        "training_data_file": "data.npz",
        "training_metadata_file": "training_metadata.json",
        "training_schema_version": TRAINING_SCHEMA_VERSION,
        "event_schema_version": EVENT_SCHEMA_VERSION,
        "appearance_schema_version": APPEARANCE_SCHEMA_VERSION,
        "player_appearance_root": "players",
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "action_alignment": "raw_transition_observation_t_action_t_observation_t_plus_1",
        "coordinate_system": "ENU",
        "voxel_observation_shape": [49, 49, 49, 2],
        "entity_supervision": ENTITY_SUPERVISION,
        "fresh_environment": True,
        "runtime_reused": False,
        "early_terminated": summary["early_terminated"],
        "early_termination_reason": summary["early_termination_reason"],
    }
    if builder_mode == "cooperative_teacher":
        manifest.update({
            "cooperative_video_file": "rgb_cooperative_h264.mp4",
            "cooperative_preview_file": "preview_cooperative.jpg",
            "cooperation_policy": task_value.get("cooperation_policy"),
            "teacher": "cooperative_privileged_geometry_teacher_v1",
        })
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    training_metadata = {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "action_schema_version": ACTION_SCHEMA_VERSION,
        "temporal_alignment": manifest["action_alignment"],
        "coordinate_system": "ENU",
        "num_agents": 2,
        "active_agents": manifest["active_agents"],
        "num_actions": summary["steps"],
        "num_observations": summary["steps"] + 1,
        "action_keys": list(ACTION_KEYS),
        "action_field": "action_2daction_legacy-compatible 23-d boolean multihot",
        "action_continuous_field": (
            "action_continuous: 21 binary keys followed by signed continuous mouse_x,mouse_y"
        ),
        "legacy_2daction_layout": list(LEGACY_2DACTION_KEYS) + [
            "mouse_x_negative", "mouse_x_positive", "mouse_y_negative", "mouse_y_positive",
        ],
        "hotbar_palette": list(HOTBAR_PALETTE),
        "item_vocabulary": ITEM_VOCABULARY,
        "voxel": {"shape": [49, 49, 49, 2], "origin_index": [24, 24, 24]},
        "entity_supervision": ENTITY_SUPERVISION,
        "task_text": task_value.get("task_text"),
        "shared_task": task_value.get("shared_task") or task_value.get("task_text"),
        "agent_roles": task_value.get("agent_roles") or {},
        "cooperation_mode": task_value.get("cooperation_mode"),
        "task_origin_enu": _json_safe(_vectors_to_enu(np.asarray([
            (final_state.get("origin") or {}).get("x", 0),
            (final_state.get("origin") or {}).get("y", 0),
            (final_state.get("origin") or {}).get("z", 0),
        ]))),
        "seed": seed,
        "data_sha256": data_sha256,
        "success": summary["success"],
    }
    (output / "training_metadata.json").write_text(
        json.dumps(training_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    validation = validate_episode(output)
    (output / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {**summary, "validation": validation}
