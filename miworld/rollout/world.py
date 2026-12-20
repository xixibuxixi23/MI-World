"""Predict the world from starting RGB views with external player actions and optional cold-start autonomous NPCs."""
from __future__ import annotations

import contextlib
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from miworld.data.fill_dataset import _read_video_frames
from miworld.data.generator_dataset import SuperflatSafeBlockVocabulary
from miworld.training.dmd import make_time_grid
from miworld.data.renderer_dataset import PLAYER_APPEARANCE_IDS, raster_camera, resident_appearance_ids
from miworld.utils.geometry import tile_bounds
from miworld.models.world_generator.codec import StreamingWanVAEDecoder, WanRendererCodec
from miworld.pipelines.transition_pipeline import TransitionCommitter
from miworld.training.local_rollout import next_carry
from miworld.training.renderer_trainer import STATIC_KEYS, slice_conditions
from miworld.utils.policy_schema import FAMILY_PROFILES, FAMILY_TO_ID, PROFILE_TO_ID
from miworld.utils.transition_state import CharRow
from miworld.utils.item_vocab import (
    ItemVocabBridge,
    LOCAL_COLLAPSED_ID,
    LOCAL_WRITER_ITEMS,
    default_hotbar_for_kinds,
)
from miworld.utils.world_memory import WorldMemory
RESIDENT_TYPES = {"human_like": 0, "npc_villager": 1, "npc_zombie": 2, "npc_skeleton": 3}
AGENT_KIND_DEFAULT_PROFILE = {
    "human_like": "language_builder",
    "npc_villager": "villager_peaceful",
    "npc_zombie": "zombie_melee",
    "npc_skeleton": "skeleton_swordsman",
}
PROFILE_TO_FAMILY = {
    profile_id: family_id
    for family_id, profiles in FAMILY_PROFILES.items()
    for profile_id in profiles
}
CATS = ["Movement", "Grounding", "Memory", "Building", "Consistency"]


def _resolve_npc_slot_routes(
    epmeta: dict,
    residents: list[str],
    npc_slots: list[int],
    npc_profiles: dict[int, str] | list[str] | None = None,
) -> tuple[list[int], list[int], dict[int, str]]:
    """Resolve (family_id, profile_id) per autonomous NPC slot with arbitrary override support."""
    n = len(residents)
    if len(set(npc_slots)) != len(npc_slots) or any(s < 0 or s >= n for s in npc_slots):
        raise ValueError(f"npc_slots must be distinct indices in [0, {n - 1}], got {npc_slots}")

    explicit: dict[int, str] = {}
    if isinstance(npc_profiles, dict):
        explicit = {int(k): str(v) for k, v in npc_profiles.items()}
    elif npc_profiles is not None:
        if len(npc_profiles) == 1 and len(npc_slots) > 1:
            explicit = {slot: str(npc_profiles[0]) for slot in npc_slots}
        elif len(npc_profiles) == len(npc_slots):
            explicit = {slot: str(prof) for slot, prof in zip(npc_slots, npc_profiles)}
        else:
            raise ValueError(
                f"npc_profiles length ({len(npc_profiles)}) must be 1 or match npc_slots ({len(npc_slots)})"
            )

    routes = epmeta.get("behavior_routes") or {}
    kinds = epmeta.get("agent_kinds") or {}
    family_ids: list[int] = []
    profile_ids: list[int] = []
    resolved_names: dict[int, str] = {}
    for slot in npc_slots:
        req = explicit.get(slot, "auto")
        if req == "auto":
            r = routes.get(residents[slot]) or {}
            prof_name = r.get("profile")
            if prof_name not in PROFILE_TO_ID:
                kind = kinds.get(residents[slot], "npc_villager")
                prof_name = AGENT_KIND_DEFAULT_PROFILE.get(kind, "villager_peaceful")
        else:
            prof_name = req
            if prof_name not in PROFILE_TO_ID:
                raise ValueError(f"Unknown NPC profile {prof_name!r}; expected one of {sorted(PROFILE_TO_ID)}")
        pid = PROFILE_TO_ID[prof_name]
        fid = PROFILE_TO_FAMILY[pid]
        family_ids.append(fid)
        profile_ids.append(pid)
        resolved_names[slot] = prof_name
    return family_ids, profile_ids, resolved_names


def _append_interaction_history(history: list[np.ndarray], actions: np.ndarray, events, residents: list[str], air: int) -> None:
    feedback = np.zeros((len(residents), 2), np.float32)
    for event in events:
        if event.target_kind == "voxel":
            feedback[residents.index(event.source), int(event.payload == air)] += 1
    history.append(np.concatenate((actions, feedback), axis=-1))


def predict_npc_block_actions(
    npc_policy,
    latent_history: torch.Tensor,
    cond_history: dict[str, torch.Tensor],
    npc_slots: list[int],
    npc_families: torch.Tensor,
    npc_profiles: torch.Tensor,
    *,
    shared_text: torch.Tensor,
    shared_text_mask: torch.Tensor,
    current_text: torch.Tensor,
    current_text_mask: torch.Tensor,
    interaction_history: list[np.ndarray] | None = None,
    interaction_history_valid: list[np.ndarray] | None = None,
    place_threshold: float = 0.35,
    device: torch.device,
) -> np.ndarray:
    """Predict an 8-step action block for autonomous NPC slots from generated latent/condition history.

    Returns an array of shape ``[8, len(npc_slots), 23]`` (float32) with drop channel masked.
    """
    pixel_frames = int(cond_history["player_position"].shape[1])
    if pixel_frames < npc_policy.cfg.history_frames:
        raise ValueError(
            f"NPC policy requires at least {npc_policy.cfg.history_frames} completed frames, got {pixel_frames}"
        )
    npc_policy.renderer.clear_cache()
    policy_cond = {k: v[npc_slots] for k, v in cond_history.items()}
    lang_id = FAMILY_TO_ID["language_builder"]
    if npc_policy.cfg.builder_action_history and bool((npc_families == lang_id).any()):
        if interaction_history is None or interaction_history_valid is None:
            raise ValueError("interaction_history is required for language_builder NPC slots")
        hist_len = int(npc_policy.cfg.builder_action_history)
        needed = pixel_frames + hist_len - 1
        hist = np.stack(interaction_history[-needed:], axis=0).transpose(1, 0, 2)
        valid = np.stack(interaction_history_valid[-needed:], axis=0).T
        policy_cond["interaction_history"] = torch.as_tensor(hist[npc_slots], device=device)
        policy_cond["interaction_history_valid"] = torch.as_tensor(valid[npc_slots], device=device)

    inds = torch.arange(pixel_frames - npc_policy.cfg.history_frames, pixel_frames, device=device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad(), amp:
        _, logits = npc_policy(
            latent_history[npc_slots],
            policy_cond,
            npc_families,
            npc_profiles,
            shared_text=shared_text,
            shared_text_mask=shared_text_mask,
            current_text=current_text,
            current_text_mask=current_text_mask,
            policy_indices=inds[None].expand(len(npc_slots), -1),
        )
        if abs(place_threshold - 0.5) > 1e-6:
            pbias = math.log((1.0 - place_threshold) / place_threshold)
            adj_keys = logits["keys"].clone()
            adj_keys[..., 8] = adj_keys[..., 8] + pbias
            predicted = npc_policy.decode_execution(dict(logits, keys=adj_keys))
        else:
            predicted = npc_policy.decode_execution(logits)
    actions = predicted.float().cpu().numpy().transpose(1, 0, 2).copy()  # [8, num_npc, 23]
    actions[:, :, 10] = 0.0  # mask item-drop action to keep hotbar inventory consistent
    return actions


class FastWorldMemory(WorldMemory):
    """Bit-exact vectorized chunk-slice override of WorldMemory.read_region and commit_tile (1000x faster)."""

    def read_region(self, lower, shape):
        lower = np.asarray(lower, dtype=np.int64)
        shape = tuple(int(v) for v in shape)
        if lower.shape != (3,) or len(shape) != 3 or min(shape) < 1:
            raise ValueError("region requires a 3D lower coordinate and positive shape")
        blocks = np.zeros(shape, dtype=np.int32)
        known = np.zeros(shape, dtype=bool)
        upper = lower + np.asarray(shape, dtype=np.int64)
        lo = np.floor_divide(lower, self.chunk_size)
        hi = np.floor_divide(upper - 1, self.chunk_size)
        for cx in range(int(lo[0]), int(hi[0]) + 1):
            for cy in range(int(lo[1]), int(hi[1]) + 1):
                for cz in range(int(lo[2]), int(hi[2]) + 1):
                    chunk = self._chunks.get((cx, cy, cz))
                    if chunk is None:
                        continue
                    base = np.array([cx, cy, cz], dtype=np.int64) * self.chunk_size
                    left = np.maximum(lower, base)
                    right = np.minimum(upper, base + self.chunk_size)
                    dst = tuple(slice(int(l), int(r)) for l, r in zip(left - lower, right - lower))
                    src = tuple(slice(int(l), int(r)) for l, r in zip(left - base, right - base))
                    ck = chunk.known[src]
                    known[dst] = ck
                    blocks[dst] = np.where(ck, chunk.block_ids[src], 0)
        return blocks, known

    def commit_tile(self, center, block_ids, fill_mask) -> int:
        values = np.asarray(block_ids, dtype=np.int32)
        mask = np.asarray(fill_mask, dtype=bool)
        if values.shape != mask.shape or values.ndim != 3:
            raise ValueError("block_ids and fill_mask must be matching 3D arrays")
        lower, _ = tile_bounds(center, values.shape[0])
        lower = np.asarray(lower, dtype=np.int64)
        upper = lower + np.asarray(values.shape, dtype=np.int64)
        lo = np.floor_divide(lower, self.chunk_size)
        hi = np.floor_divide(upper - 1, self.chunk_size)
        written = 0
        for cx in range(int(lo[0]), int(hi[0]) + 1):
            for cy in range(int(lo[1]), int(hi[1]) + 1):
                for cz in range(int(lo[2]), int(hi[2]) + 1):
                    base = np.array([cx, cy, cz], dtype=np.int64) * self.chunk_size
                    left = np.maximum(lower, base)
                    right = np.minimum(upper, base + self.chunk_size)
                    src = tuple(slice(int(l), int(r)) for l, r in zip(left - lower, right - lower))
                    dst = tuple(slice(int(l), int(r)) for l, r in zip(left - base, right - base))
                    m = mask[src]
                    if not m.any():
                        continue
                    chunk = self._chunk((cx, cy, cz), create=True)
                    assert chunk is not None
                    new_m = m & (~chunk.known[dst])
                    if not new_m.any():
                        continue
                    chunk.block_ids[dst][new_m] = values[src][new_m]
                    chunk.known[dst][new_m] = True
                    written += int(new_m.sum())
        return written


def verify_fast_world_memory_bit_exact() -> None:
    rng = np.random.default_rng(12345)
    slow = WorldMemory()
    fast = FastWorldMemory()
    for c in [np.array([-5, 12, -17]), np.array([3, -4, 9])]:
        vals = rng.integers(0, 200, size=(12, 12, 12), dtype=np.int32)
        mask = rng.random((12, 12, 12)) > 0.3
        w1 = slow.commit_tile(c, vals, mask)
        w2 = fast.commit_tile(c, vals, mask)
        assert w1 == w2, f"commit_tile mismatch: {w1} vs {w2}"
    pts = rng.integers(-20, 20, size=(50, 3), dtype=np.int64)
    pvals = rng.integers(0, 200, size=(50,), dtype=np.int32)
    assert slow.commit_points(pts, pvals, allow_overwrite=True) == fast.commit_points(pts, pvals, allow_overwrite=True)
    for lo, sh in [([-15, -10, -25], (13, 13, 13)), ([-8, 0, -12], (20, 20, 20))]:
        b1, k1 = slow.read_region(lo, sh)
        b2, k2 = fast.read_region(lo, sh)
        assert np.array_equal(b1, b2) and np.array_equal(k1, k2), "read_region mismatch!"


@torch.no_grad()
def denoise_dmd_v4_block(model, noise, encoded, block_idx: int, steps: int = 4, time_shift: float = 5.0):
    grid = make_time_grid(steps, time_shift, noise.device)
    latent = noise
    for i in range(steps - 1):
        t_cur = grid[i]
        t_nxt = grid[i + 1]
        v = model.core(latent, t_cur.expand(latent.shape[:2]), encoded, global_start_idx=block_idx, cache_write=False)
        x0_step = (latent.float() - float(t_cur.item()) * v.float()).to(latent.dtype)
        eps = torch.randn_like(x0_step).clamp(-20, 20)
        latent = ((1.0 - float(t_nxt.item())) * x0_step.float() + float(t_nxt.item()) * eps.float()).to(latent.dtype)
    t_last = float(grid[steps - 1].item())
    v_last = model.core(
        latent,
        torch.full(latent.shape[:2], t_last, device=latent.device, dtype=torch.float32),
        encoded,
        global_start_idx=block_idx,
        cache_write=False,
    )
    return (latent.float() - t_last * v_last.float()).to(latent.dtype)


def commit_clean_kv(student, clean_lat: torch.Tensor, aligned_cond, block_idx: int, prefix_t: float = 0.1):
    noise_c = torch.randn_like(clean_lat).clamp(-20, 20)
    noisy_c = (1.0 - prefix_t) * clean_lat.detach() + (1e-5 + (1.0 - 1e-5) * prefix_t) * noise_c
    time_c = torch.full(noisy_c.shape[:2], float(prefix_t), device=clean_lat.device)
    _, _, cands = student(
        noisy_c, time_c, aligned_cond, temporal_aligned=True,
        global_start_idx=block_idx, cache_write=False,
        return_features=True, return_kv_candidates=True,
    )
    student.commit_kv_candidates(cands, block_idx)


def default_appearance_ids(resident_kinds: Sequence[str]) -> np.ndarray:
    """Assign default five-class discrete appearance IDs without reading external skin PNGs."""
    ids: list[int] = []
    human_idx = 0
    for kind in resident_kinds:
        if kind == "human_like":
            ids.append(human_idx % 2)  # alternate Steve (0) / Alex (1)
            human_idx += 1
        elif kind in PLAYER_APPEARANCE_IDS:
            ids.append(PLAYER_APPEARANCE_IDS[kind])
        else:
            ids.append(0)
    return np.asarray(ids, dtype=np.int64)


def build_canonical_init_state(
    init_poses: dict,
    *,
    num_agents: int,
    history_frames: int = 4,
    resident_kinds: Sequence[str] | None = None,
    initial_hp: float | Sequence[float] | np.ndarray = 20.0,
    hotbar_names: Sequence[Sequence[str]] | None = None,
    selected_slots: Sequence[int] | np.ndarray | None = None,
    agent_weapons: dict | None = None,
) -> tuple[dict, dict, ItemVocabBridge]:
    """Construct cold-start M2 state strictly from M1 predicted canonical poses and default/configured loadout.

    Zero ground-truth poses, camera directions, HP, inventory, or pre-t0 history frames are read.
    """
    n = int(num_agents)
    kinds = list(resident_kinds) if resident_kinds is not None else ["human_like"] * n
    if len(kinds) != n:
        raise ValueError(f"resident_kinds length ({len(kinds)}) must match num_agents ({n})")
    for kind in kinds:
        if kind not in RESIDENT_TYPES:
            raise ValueError(f"Unknown resident kind {kind!r}; expected one of {sorted(RESIDENT_TYPES)}")

    player_pos = np.asarray(init_poses["player_pos"], dtype=np.float32)
    yaw = np.asarray(init_poses["yaw"], dtype=np.float32)
    pitch = np.asarray(init_poses["pitch"], dtype=np.float32)
    cam_rel = np.asarray(init_poses["camera_relative"], dtype=np.float32)
    cam_dir = np.asarray(init_poses["camera_direction"], dtype=np.float32)
    pose_t0 = np.concatenate((player_pos, np.stack((yaw, pitch), axis=-1)), axis=-1).astype(np.float32)

    if np.ndim(initial_hp) == 0:
        hp_t0 = np.full((n,), float(initial_hp), dtype=np.float32)
    else:
        hp_t0 = np.asarray(initial_hp, dtype=np.float32).reshape(n).copy()

    if hotbar_names is None:
        resolved_hotbar_names = default_hotbar_for_kinds(kinds, agent_weapons=agent_weapons)
    else:
        if len(hotbar_names) != n:
            raise ValueError(f"hotbar_names length ({len(hotbar_names)}) must match num_agents ({n})")
        resolved_hotbar_names = [
            [str(name) for name in row[:9]] + [""] * max(0, 9 - len(row))
            for row in hotbar_names
        ]

    hotbar_local = np.asarray(
        [
            [
                LOCAL_WRITER_ITEMS.get(name.split(" ")[0], LOCAL_COLLAPSED_ID if name.split(" ")[0] else 0)
                for name in row
            ]
            for row in resolved_hotbar_names
        ],
        dtype=np.int64,
    )
    if selected_slots is None:
        sel = np.zeros((n,), dtype=np.int64)
    else:
        sel = np.asarray(selected_slots, dtype=np.int64).reshape(n).copy()
        if np.any((sel < 0) | (sel >= 9)):
            raise ValueError(f"selected_slots must lie in [0, 8], got {sel.tolist()}")

    held_local = hotbar_local[np.arange(n), sel].astype(np.int64)
    active = (hp_t0 > 0).astype(bool)
    resident_type = np.asarray([RESIDENT_TYPES[k] for k in kinds], dtype=np.int64)

    carry = {
        "initial_pose": pose_t0.copy(),
        "initial_hp": hp_t0.copy(),
        "held_item": held_local.copy(),
        "resident_type": resident_type,
        "camera_relative": cam_rel.copy(),
        "camera_direction": cam_dir.copy(),
        "active": active.copy(),
        "hotbar": hotbar_local,
        "selected_slot": sel,
    }
    ctx = {
        "event_context_pose": np.broadcast_to(pose_t0[None], (history_frames, n, 5)).copy(),
        "event_context_actions": np.zeros((history_frames, n, 23), dtype=np.float32),
        "event_context_held_item": np.broadcast_to(held_local[None], (history_frames, n)).copy(),
        "event_context_hp": np.broadcast_to(hp_t0[None], (history_frames, n)).copy(),
        "event_context_camera_relative": np.broadcast_to(cam_rel[None], (history_frames, n, 3)).copy(),
        "event_context_camera_direction": np.broadcast_to(cam_dir[None], (history_frames, n, 3)).copy(),
        "event_context_valid": np.broadcast_to(active[None], (history_frames, n)).copy(),
    }
    item_bridge = ItemVocabBridge.from_item_names(resolved_hotbar_names)
    return carry, ctx, item_bridge


def build_initial_conditions(
    init_poses: dict,
    carry: dict,
    item_bridge: ItemVocabBridge,
    *,
    init_tiles: np.ndarray,
    init_known: np.ndarray,
    render_anchors: np.ndarray,
    appearance_ids: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build t=0 World Generator condition tensors strictly from M1 canonical predictions (zero GT state)."""
    n = int(carry["initial_pose"].shape[0])
    fovx = np.asarray(init_poses["fov_x"], dtype=np.float32).reshape(n)
    held_t0_m3 = item_bridge.local_to_generator(carry["held_item"], carry["selected_slot"])
    valid_t0 = carry["active"].astype(bool) & (carry["initial_hp"] > 0)

    shared_t0 = dict(
        player_position=carry["initial_pose"][None, :, :3].astype(np.float32),
        camera_relative=carry["camera_relative"][None].astype(np.float32),
        camera_direction=carry["camera_direction"][None].astype(np.float32),
        hp=carry["initial_hp"][None].astype(np.float32),
        yaw_pitch=carry["initial_pose"][None, :, 3:5].astype(np.float32),
        held_item=np.asarray(held_t0_m3, dtype=np.int64)[None],
        event_cues=np.zeros((1, n, 4), dtype=np.float32),
        action=np.zeros((1, n, 23), dtype=np.float32),
        player_valid=valid_t0[None],
        fov_x=fovx[None],
        resident_type=carry["resident_type"][None].astype(np.int64),
        player_appearance_id=np.asarray(appearance_ids, dtype=np.int64).reshape(1, n),
    )
    cond_t0: dict[str, torch.Tensor] = {
        k: torch.as_tensor(v, device=device)[None].expand(n, *v.shape).clone()
        for k, v in shared_t0.items()
    }
    init_rcam = np.stack([
        raster_camera(
            carry["initial_pose"][i : i + 1, :3] + carry["camera_relative"][i : i + 1],
            carry["camera_direction"][i : i + 1],
            np.full(1, fovx[i], np.float32),
            render_anchors[i],
        )
        for i in range(n)
    ])
    cond_t0["target_agent"] = torch.arange(n, dtype=torch.long, device=device)
    cond_t0["voxel_classes"] = torch.as_tensor(init_tiles[:, None], dtype=torch.long, device=device)
    cond_t0["voxel_known"] = torch.as_tensor(init_known[:, None], dtype=torch.bool, device=device)
    cond_t0["raster_camera"] = torch.as_tensor(init_rcam, dtype=torch.float32, device=device)
    cond_t0["condition_mask"] = torch.ones((n, 1), dtype=torch.bool, device=device)
    cond_t0["action_prefix_mask"] = torch.ones((n, 1), dtype=torch.bool, device=device)
    # Discrete appearance IDs drive rendering (disable_player_reference_condition=True);
    # zero-filled reference buffers satisfy checkpoint module signatures without reading skin PNGs.
    cond_t0["player_skin"] = torch.zeros((n, n, 4, 4, 64, 64), dtype=torch.float32, device=device)
    cond_t0["player_reference"] = torch.zeros((n, n, 4, 4, 256, 128), dtype=torch.float32, device=device)
    cond_t0["player_appearance_valid"] = torch.ones((n, n, 4), dtype=torch.bool, device=device)
    return cond_t0


@torch.no_grad()
def run_closed_loop_from_views(
    rgb_t0: torch.Tensor,
    vocab: SuperflatSafeBlockVocabulary,
    m1_fill_factory,
    m2,
    student,
    codec: WanRendererCodec,
    device: torch.device,
    *,
    n_blocks: int = 23,
    denoise_steps: int = 4,
    time_shift: float = 5.0,
    prefix_t: float = 0.1,
    seed: int = 20261213,
    episode_seed_offset: int = 0,
    player_actions: np.ndarray | None = None,
    resident_kinds: Sequence[str] | None = None,
    appearance_ids: Sequence[int] | np.ndarray | None = None,
    initial_hp: float | Sequence[float] | np.ndarray = 20.0,
    hotbar_names: Sequence[Sequence[str]] | None = None,
    selected_slots: Sequence[int] | np.ndarray | None = None,
    agent_weapons: dict | None = None,
    behavior_routes: dict | None = None,
    canonical_anchor=(0, 0, 0),
    npc_policy=None,
    npc_slots: list[int] | None = None,
    npc_profiles: dict[int, str] | list[str] | None = None,
    npc_shared_text: torch.Tensor | None = None,
    npc_shared_text_mask: torch.Tensor | None = None,
    npc_current_text: torch.Tensor | None = None,
    npc_current_text_mask: torch.Tensor | None = None,
    place_threshold: float = 0.35,
    policy_max_context_frames: int = 65,
    start_step_offset: int = 0,
    decode_npc_rgb: bool = False,
):
    """Full MI-World closed-loop rollout initialized strictly from starting RGB views (zero GT pose/state).

    Inputs:
      - ``rgb_t0``: ``[N, 3, H, W]`` starting RGB images in ``[0, 1]`` (``N >= 2``).
      - ``player_actions``: optional ``[n_blocks * 8, N, 23]`` joint actions (defaults to zeros).
      - Optional autonomous ``npc_slots`` cold-start identically from ``rgb_t0`` and M1's
        canonical 3D reconstruction (Block 0 stationary, Block 1+ policy-predicted).
    """
    del vocab  # M1/M2/M3 checkpoints already carry the unified 402-class block vocabulary
    rgb_t0 = torch.as_tensor(rgb_t0, dtype=torch.float32)
    if rgb_t0.ndim != 4 or rgb_t0.shape[1] != 3:
        raise ValueError(f"rgb_t0 must have shape [N, 3, H, W], got {tuple(rgb_t0.shape)}")
    n = int(rgb_t0.shape[0])
    if n < 2:
        raise ValueError(f"world mode expects at least two residents, got {n}")
    if rgb_t0.shape[-2:] != (360, 640):
        rgb_t0 = F.interpolate(rgb_t0, size=(360, 640), mode="area")
    rgb_t0 = rgb_t0.clamp(0.0, 1.0).to(device)

    residents = [f"agent{i}" for i in range(n)]
    kinds = list(resident_kinds) if resident_kinds is not None else ["human_like"] * n
    if len(kinds) != n:
        raise ValueError(f"resident_kinds length ({len(kinds)}) must match num_agents ({n})")
    if appearance_ids is None:
        app_ids = default_appearance_ids(kinds)
    else:
        app_ids = np.asarray(appearance_ids, dtype=np.int64).reshape(n)
    n_frames = n_blocks * 8

    route_meta = {
        "behavior_routes": behavior_routes or {},
        "agent_kinds": {residents[i]: kinds[i] for i in range(n)},
    }
    npc_slots_list = list(npc_slots) if npc_slots else []
    npc_families = npc_profiles_t = None
    resolved_npc_profiles: dict[int, str] = {}
    shared_t = shared_m = curr_t = curr_m = None
    if npc_slots_list:
        if npc_policy is None:
            raise ValueError("npc_policy must be supplied when npc_slots is non-empty")
        if not 0.0 < place_threshold < 1.0:
            raise ValueError(f"place_threshold must lie in (0, 1), got {place_threshold}")
        fam_ids, prof_ids, resolved_npc_profiles = _resolve_npc_slot_routes(
            route_meta, residents, npc_slots_list, npc_profiles,
        )
        npc_families = torch.tensor(fam_ids, dtype=torch.long, device=device)
        npc_profiles_t = torch.tensor(prof_ids, dtype=torch.long, device=device)
        text_dim = int(getattr(npc_policy.cfg, "text_hidden_size", 768))
        text_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        num_npc = len(npc_slots_list)
        if npc_shared_text is None or npc_shared_text_mask is None:
            shared_t = torch.zeros((num_npc, 1, text_dim), device=device, dtype=text_dtype)
            shared_m = torch.zeros((num_npc, 1), device=device, dtype=torch.bool)
        else:
            shared_t = npc_shared_text.to(device=device, dtype=text_dtype)
            shared_m = npc_shared_text_mask.to(device=device, dtype=torch.bool)
        if npc_current_text is None or npc_current_text_mask is None:
            curr_t = torch.zeros((num_npc, 1, text_dim), device=device, dtype=text_dtype)
            curr_m = torch.zeros((num_npc, 1), device=device, dtype=torch.bool)
        else:
            curr_t = npc_current_text.to(device=device, dtype=text_dtype)
            curr_m = npc_current_text_mask.to(device=device, dtype=torch.bool)

    if player_actions is not None:
        act_slice = np.asarray(player_actions, dtype=np.float32).copy()
        if act_slice.shape != (n_frames, n, 23):
            raise ValueError(f"player_actions must have shape {(n_frames, n, 23)}, got {act_slice.shape}")
    else:
        act_slice = np.zeros((n_frames, n, 23), dtype=np.float32)

    # --- 1. Global World Writer Initialization strictly from starting RGB views (zero GT pose/state) ---
    t_ep0 = time.perf_counter()
    torch.manual_seed(seed + 70000 + int(episode_seed_offset))
    if device.type == "cuda":
        torch.cuda.manual_seed(seed + 70000 + int(episode_seed_offset))
    fill = m1_fill_factory()
    t_m1_0 = time.perf_counter()
    init_poses = fill.init_from_views(
        rgb_t0,
        canonical_anchor=canonical_anchor,
        eye_height=float(getattr(m2.cfg, "camera_eye_height", 1.6)),
    )
    carry, ctx, item_bridge = build_canonical_init_state(
        init_poses,
        num_agents=n,
        history_frames=m2.cfg.history_frames,
        resident_kinds=kinds,
        initial_hp=initial_hp,
        hotbar_names=hotbar_names,
        selected_slots=selected_slots,
        agent_weapons=agent_weapons,
    )
    anchor0 = np.asarray(init_poses["anchor"], dtype=np.int64)
    render_anchors = np.stack([
        anchor0.copy()
        if np.max(np.abs(carry["initial_pose"][i, :3] - anchor0)) <= 8.0
        else np.floor(carry["initial_pose"][i, :3] + 0.5).astype(np.int64)
        for i in range(n)
    ])
    for i in range(n):
        _, rk = fill.memory.read_tile(render_anchors[i])
        if not rk.all():
            fill.fill_frontier([render_anchors[i]])
    m1_sec = time.perf_counter() - t_m1_0

    init_tiles = np.stack([fill.memory.read_tile(render_anchors[i])[0] for i in range(n)], axis=0)
    init_tiles, init_known = fill.shared_view(init_tiles, np.ones_like(init_tiles, dtype=bool))
    fovx = np.asarray(init_poses["fov_x"], dtype=np.float32)
    cond_t0 = build_initial_conditions(
        init_poses,
        carry,
        item_bridge,
        init_tiles=init_tiles,
        init_known=init_known,
        render_anchors=render_anchors,
        appearance_ids=app_ids,
        device=device,
    )

    chars = [
        CharRow(
            residents[i], i, tuple(carry["initial_pose"][i, :3]),
            *map(float, carry["initial_pose"][i, 3:]),
            float(carry["initial_hp"][i]), int(carry["held_item"][i]),
            int(carry["resident_type"][i]),
            tuple(carry["camera_relative"][i]), tuple(carry["camera_direction"][i]),
        )
        for i in range(n)
    ]
    committer = TransitionCommitter(fill.memory, chars)
    committer.next_transition = 0

    m2_uses_rgb = bool(getattr(m2.cfg, "use_rgb", False))
    npc_slot_set = set(npc_slots_list)
    decoded_slots = (
        list(range(n))
        if decode_npc_rgb or not npc_slot_set
        else [i for i in range(n) if i not in npc_slot_set]
    )
    if m2_uses_rgb and len(decoded_slots) < n:
        raise ValueError(
            "Skipping NPC RGB decoding requires a geometry-only Local World Writer "
            "(m2.cfg.use_rgb=False); pass decode_npc_rgb=True to decode all views."
        )
    decoded_slots_t = (
        torch.tensor(decoded_slots, dtype=torch.long, device=device)
        if decoded_slots else None
    )
    stream_vae = StreamingWanVAEDecoder(codec, batch_size=len(decoded_slots)) if decoded_slots else None
    cond_t0_world = dict(cond_t0)
    if student.core.use_condition_mask:
        cond_t0_world["condition_mask"] = cond_t0_world["action_prefix_mask"]
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with torch.no_grad(), amp:
        prefix_lat = codec.encode(rgb_t0[:, None])
        aligned_t0 = student.align_conditions(cond_t0_world)
        student.clear_cache()
        student.init_kv_cache(n, dtype=prefix_lat.dtype)
        student.set_kv_cache_start(0)
        commit_clean_kv(student, prefix_lat, aligned_t0, 0, prefix_t=prefix_t)
        if stream_vae is not None and decoded_slots_t is not None:
            _ = stream_vae.decode_step(prefix_lat.index_select(0, decoded_slots_t).detach())

    prev_cond_last = cond_t0
    cond_history = None
    latent_history = None
    ih: list[np.ndarray] | None = None
    iv: list[np.ndarray] | None = None
    if npc_slots_list:
        cond_history = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cond_t0.items()}
        cond_history["condition_mask"] = torch.ones((n, 1), dtype=torch.bool, device=device)
        cond_history["action_prefix_mask"] = torch.zeros((n, 1), dtype=torch.bool, device=device)
        latent_history = prefix_lat.detach()
        hist_len = max(64, int(getattr(npc_policy.cfg, "builder_action_history", 0)))
        ih = [np.zeros((n, 25), dtype=np.float32) for _ in range(hist_len)]
        iv = [np.zeros((n,), dtype=bool) for _ in range(hist_len)]

    rgb_curr = rgb_t0.float()
    pred_frames = [[rgb_t0[i].float().cpu()] for i in decoded_slots]

    offsets = np.stack(np.meshgrid(*([np.arange(13)] * 3), indexing="ij"), -1).reshape(-1, 3)
    m2_anchors = np.floor(carry["initial_pose"][:, :3] + 0.5).astype(np.int64)

    pred_pos_seq = []
    pred_ang_seq = []
    executed_actions = []
    pred_voxel_events = 0
    events_out = []
    m2_sec = 0.0
    m3_sec = 0.0
    npc_sec = 0.0

    # --- 2. Closed-Loop Rollout (n_blocks x 8f generated frames) ---
    for blk in range(n_blocks):
        actions = act_slice[8 * blk : 8 * (blk + 1)].copy()
        if npc_slots_list:
            if blk == 0:
                # Block 0 cold-start: NPC shares identical initialization with players,
                # with stationary (zero) actions for the first 8-frame block.
                actions[:, npc_slots_list] = 0.0
            else:
                t_npc = time.perf_counter()
                actions[:, npc_slots_list] = predict_npc_block_actions(
                    npc_policy,
                    latent_history,
                    cond_history,
                    npc_slots_list,
                    npc_families,
                    npc_profiles_t,
                    shared_text=shared_t,
                    shared_text_mask=shared_m,
                    current_text=curr_t,
                    current_text_mask=curr_m,
                    interaction_history=ih,
                    interaction_history_valid=iv,
                    place_threshold=place_threshold,
                    device=device,
                )
                npc_sec += time.perf_counter() - t_npc
        actions[:, carry["initial_hp"] <= 0] = 0
        executed_actions.append(actions.copy())

        for i in range(n):
            if np.max(np.abs(carry["initial_pose"][i, :3] - m2_anchors[i])) > 4.5:
                m2_anchors[i] = np.floor(carry["initial_pose"][i, :3] + 0.5).astype(np.int64)

        voxels, known_list, xyz_list = [], [], []
        for i, anchor in enumerate(m2_anchors):
            v, k = fill.memory.read_region(anchor - 6, (13, 13, 13))
            if not k.all():
                tm1 = time.perf_counter()
                fill.fill_frontier([anchor])
                m1_sec += time.perf_counter() - tm1
                v, k = fill.memory.read_region(anchor - 6, (13, 13, 13))
            v, k = fill.shared_view(v, k)
            voxels.append(v); known_list.append(k); xyz_list.append(anchor - 6 + offsets)

        tm2 = time.perf_counter()
        inp = dict(
            carry, **ctx,
            voxels=np.stack(voxels),
            voxel_known=np.stack(known_list),
            voxel_relative_xyz=(np.stack(xyz_list) - carry["initial_pose"][:, None, :3]).astype(np.float32),
            actions=actions,
        )
        inp = {k: torch.as_tensor(v, device=device)[None] for k, v in inp.items()}
        if m2_uses_rgb:
            inp["previous_rgb"] = F.interpolate(rgb_curr.float(), size=(64, 64), mode="area")[None]
        with torch.inference_mode():
            raw = m2(inp)
            decoded_tensors = m2.decode_interactions(raw)
            boundary = next_carry(raw, inp, decoded=decoded_tensors, detach=True)
        decoded = {
            k: v[0].float().cpu().numpy() if v.is_floating_point() else v[0].cpu().numpy()
            for k, v in decoded_tensors.items()
        }
        m2_sec += time.perf_counter() - tm2

        for i in range(n):
            if np.max(np.abs(carry["initial_pose"][i, :3] - render_anchors[i])) > 8.0:
                render_anchors[i] = m2_anchors[i].copy()
            _, rk = fill.memory.read_tile(render_anchors[i])
            if not rk.all():
                tm1 = time.perf_counter()
                fill.fill_frontier([render_anchors[i]])
                m1_sec += time.perf_counter() - tm1

        snapshots, event_steps, geometry = [], [], []
        hp_before = carry["initial_hp"].copy()

        def after_step(index, memory, chars_dict, events):
            snapshots.append(chars_dict)
            event_steps.append(events)
            geometry.append([memory.read_tile(anchor)[0] for anchor in render_anchors])

        commit_keys = ("pose", "address", "block_payload", "hp_payload", "held_item", "camera_relative", "camera_direction")
        committer.commit(
            resident_ids=residents, anchors=m2_anchors, after_step=after_step,
            **{k: decoded[k] for k in commit_keys},
        )
        positions = np.asarray([[s[r].position_xyz for r in residents] for s in snapshots], np.float32)
        hp = np.asarray([[s[r].hp for r in residents] for s in snapshots], np.float32)
        held = np.asarray([[s[r].held_item for r in residents] for s in snapshots], np.int64)
        cam = np.asarray([[s[r].camera_relative for r in residents] for s in snapshots], np.float32)
        direction = np.asarray([[s[r].camera_direction for r in residents] for s in snapshots], np.float32)
        angles = np.asarray([[[s[r].yaw, s[r].pitch] for r in residents] for s in snapshots], np.float32)
        pred_pos_seq.append(positions)
        pred_ang_seq.append(angles)

        cues = np.zeros((8, n, 4), np.float32)
        cues[:, :, 3] = hp - np.concatenate((hp_before[None], hp[:-1]))
        for k_step, events in enumerate(event_steps):
            if ih is not None and iv is not None:
                _append_interaction_history(ih, actions[k_step], events, residents, m2.cfg.air_class)
                prev_hp_step = hp_before if k_step == 0 else hp[k_step - 1]
                iv.append((hp[k_step] > 0) & (prev_hp_step > 0))
            for ev in events:
                source = residents.index(ev.source)
                events_out.append(dict(t=int(start_step_offset) + 8*blk + k_step, source=ev.source,
                                       kind=ev.target_kind, target=ev.target, payload=ev.payload))
                if ev.target_kind == "voxel":
                    cues[k_step, source, 0] += 1
                    pred_voxel_events += 1
                else:
                    cues[k_step, source, 1] += 1
                    cues[k_step, residents.index(ev.target), 2] += 1

        held_m3 = item_bridge.local_to_generator(held, carry["selected_slot"], actions=actions)

        shared_dynamic = dict(
            player_position=positions,
            camera_relative=cam,
            camera_direction=direction,
            hp=hp,
            yaw_pitch=angles,
            held_item=held_m3,
            event_cues=cues,
            action=actions,
            player_valid=np.broadcast_to(carry["active"], (8, n)).copy() & (hp > 0),
            fov_x=np.broadcast_to(fovx, (8, n)).copy(),
            resident_type=np.broadcast_to(carry["resident_type"], (8, n)).copy(),
        )
        new_cond = {
            k: torch.as_tensor(v, device=device)[None].expand(n, *v.shape)
            for k, v in shared_dynamic.items()
        }
        new_cond["player_appearance_id"] = prev_cond_last["player_appearance_id"][:, -1:].expand(-1, 8, -1)

        gv = np.asarray(geometry).transpose(1, 0, 2, 3, 4)
        gv, gk = fill.shared_view(gv, np.ones_like(gv, dtype=bool))
        new_cond["voxel_classes"] = torch.as_tensor(gv, device=device).long()
        new_cond["voxel_known"] = torch.as_tensor(gk, device=device)

        new_cond["raster_camera"] = torch.as_tensor(
            np.stack([
                raster_camera(positions[:, i] + cam[:, i], direction[:, i], np.full(8, fovx[i], np.float32), render_anchors[i])
                for i in range(n)
            ]),
            device=device,
        )
        new_cond["condition_mask"] = torch.ones((n, 8), dtype=torch.bool, device=device)
        new_cond["action_prefix_mask"] = torch.zeros((n, 8), dtype=torch.bool, device=device)
        for key in STATIC_KEYS:
            if key in prev_cond_last:
                new_cond[key] = prev_cond_last[key]

        nine = {
            k: (v if k in STATIC_KEYS else torch.cat((prev_cond_last[k][:, -1:], v), dim=1))
            for k, v in new_cond.items()
        }
        nine_world = dict(nine)
        nine_world["action_prefix_mask"] = torch.zeros((n, 9), dtype=torch.bool, device=device)
        if student.core.use_condition_mask:
            nine_world["condition_mask"] = nine_world["action_prefix_mask"]

        tm3 = time.perf_counter()
        pixels = None
        with torch.no_grad(), amp:
            aligned_nine = student.align_conditions(nine_world)
            aligned_blk = slice_conditions(aligned_nine, 1, 3)
            encoded_blk = student.encode_conditions(aligned_blk, temporal_aligned=True)
            block_idx = 1 + 2 * blk
            noise = torch.randn(n, 2, 16, 45, 80, device=device, dtype=prefix_lat.dtype).clamp(-20, 20)
            gen_lat = denoise_dmd_v4_block(student, noise, encoded_blk, block_idx, steps=denoise_steps, time_shift=time_shift)
            commit_clean_kv(student, gen_lat, aligned_blk, block_idx, prefix_t=prefix_t)
            if stream_vae is not None and decoded_slots_t is not None:
                pixels = stream_vae.decode_step(gen_lat.index_select(0, decoded_slots_t).detach()).float().clamp(0, 1)
        m3_sec += time.perf_counter() - tm3

        if npc_slots_list:
            cond_history = {
                k: (v if k in STATIC_KEYS else torch.cat((cond_history[k], v), dim=1))
                for k, v in new_cond.items()
            }
            latent_history = torch.cat((latent_history, gen_lat.detach()), dim=1)
            cur_frames = int(cond_history["player_position"].shape[1])
            if cur_frames > policy_max_context_frames:
                trim = cur_frames - policy_max_context_frames
                assert trim % 4 == 0, f"Rolling policy context trim must be divisible by 4, got {trim}"
                cond_history = {k: (v if k in STATIC_KEYS else v[:, trim:]) for k, v in cond_history.items()}
                latent_history = latent_history[:, trim // 4 :]

        if pixels is not None:
            if m2_uses_rgb:
                rgb_curr = pixels[:, -1].float()
            for out_idx in range(len(decoded_slots)):
                pred_frames[out_idx].extend(list(pixels[out_idx].cpu()))
        prev_cond_last = {k: (v if k in STATIC_KEYS else v[:, -1:]) for k, v in new_cond.items()}

        ctx = {
            key: (value[0].float() if value.is_floating_point() else value[0]).detach().cpu().numpy()
            for key, value in boundary.items() if key.startswith("event_context_")
        }
        history = m2.cfg.history_frames
        ctx["event_context_hp"] = hp[-history - 1 : -1].copy()
        ctx["event_context_held_item"] = held[-history - 1 : -1].copy()
        if "event_context_valid" in ctx:
            ctx["event_context_valid"] = ctx["event_context_valid"].astype(bool) & (ctx["event_context_hp"] > 0)
        selected = carry["selected_slot"].copy()
        for act in actions:
            for slot in range(9):
                selected = np.where(act[:, 12 + slot] > 0, slot, selected)
        carry.update(
            initial_pose=boundary["pose"][0].float().cpu().numpy(),
            initial_hp=hp[-1],
            initial_velocity=boundary["velocity"][0].float().cpu().numpy(),
            held_item=held[-1],
            camera_relative=cam[-1],
            camera_direction=direction[-1],
            selected_slot=selected,
            active=carry["active"] & (hp[-1] > 0),
        )
        for key in ("engine_velocity", "motion_hidden", "engine_prior_velocity",
                    "engine_prior_jump_step", "engine_prior_jump_origin_z"):
            if key in boundary:
                val = boundary[key][0]
                carry[key] = (val.float() if val.is_floating_point() else val).detach().cpu().numpy()

    student.clear_cache()
    if npc_policy is not None:
        npc_policy.renderer.clear_cache()
    if stream_vae is not None:
        stream_vae.clear()

    frames_out = (
        torch.stack([torch.stack(frames) for frames in pred_frames])
        if pred_frames
        else torch.empty((0, 1 + n_frames, 3, int(rgb_t0.shape[-2]), int(rgb_t0.shape[-1])), dtype=torch.float32)
    )
    return dict(
        frames=frames_out,
        decoded_slots=decoded_slots,
        decode_npc_rgb=bool(decode_npc_rgb),
        timings=dict(m1=m1_sec, m2=m2_sec, m3=m3_sec, npc_policy=npc_sec, total=time.perf_counter() - t_ep0),
        pose=np.concatenate((np.concatenate(pred_pos_seq), np.concatenate(pred_ang_seq)), axis=-1),
        actions=np.concatenate(executed_actions, axis=0),
        npc_slots=npc_slots_list,
        npc_profiles=resolved_npc_profiles,
        events=events_out,
        memory=fill.memory,
        init_mode="m1_predicted_canonical",
        gt_init_pose_used=False,
        init_poses={
            "anchor": init_poses["anchor"].tolist(),
            "player_pos": init_poses["player_pos"].tolist(),
            "yaw": init_poses["yaw"].tolist(),
            "pitch": init_poses["pitch"].tolist(),
            "camera_position": init_poses["camera_position"].tolist(),
            "camera_direction": init_poses["camera_direction"].tolist(),
            "fov_x": init_poses["fov_x"].tolist(),
            "fov_y": init_poses["fov_y"].tolist(),
        },
    )


@torch.no_grad()
def run_episode_closed_loop(
    ep: dict,
    ds_root: Path,
    vocab: SuperflatSafeBlockVocabulary,
    m1_fill_factory,
    m2,
    student,
    codec: WanRendererCodec,
    device: torch.device,
    start: int = 40,
    n_blocks: int = 23,
    denoise_steps: int = 4,
    time_shift: float = 5.0,
    prefix_t: float = 0.1,
    seed: int = 20261213,
    *,
    npc_policy=None,
    npc_slots: list[int] | None = None,
    npc_profiles: dict[int, str] | list[str] | None = None,
    npc_shared_text: torch.Tensor | None = None,
    npc_shared_text_mask: torch.Tensor | None = None,
    npc_current_text: torch.Tensor | None = None,
    npc_current_text_mask: torch.Tensor | None = None,
    place_threshold: float = 0.35,
    player_actions: np.ndarray | None = None,
    policy_max_context_frames: int = 65,
    resident_kinds: Sequence[str] | None = None,
    appearance_ids: Sequence[int] | np.ndarray | None = None,
    initial_hp: float | Sequence[float] | np.ndarray = 20.0,
    hotbar_names: Sequence[Sequence[str]] | None = None,
    selected_slots: Sequence[int] | np.ndarray | None = None,
    decode_npc_rgb: bool = False,
):
    """Run closed-loop rollout on a recorded episode using ONLY t=start RGB frames and action controls.

    Zero ground-truth camera poses, world anchors, voxel crops, HP, inventory, skin PNGs, or
    pre-start history frames are read from ``data.npz``.
    """
    ep_num = int(ep["episode_index"])
    ep_dir = ds_root / ep["path"]
    epmeta = json.loads((ep_dir / "manifest.json").read_text())
    n = int(epmeta["num_agents"])
    if n < 2:
        raise ValueError(f"world mode expects at least two residents, got {n}")
    residents = [f"agent{i}" for i in range(n)]
    n_frames = n_blocks * 8

    videos = epmeta.get("agent_video_files") or [f"rgb_agent{i}.mp4" for i in range(n)]
    rgb_list = [_read_video_frames(ep_dir / videos[i], [start], (360, 640))[start] for i in range(n)]
    rgb_t0 = torch.from_numpy(np.stack(rgb_list, axis=0))

    if player_actions is not None:
        act_slice = np.asarray(player_actions, dtype=np.float32).copy()
        if act_slice.shape != (n_frames, n, 23):
            raise ValueError(f"player_actions must have shape {(n_frames, n, 23)}, got {act_slice.shape}")
    else:
        with np.load(ep_dir / epmeta.get("training_data_file", "data.npz"), allow_pickle=False) as data:
            act_slice = data["action_continuous"][start : start + n_frames].astype(np.float32).copy()
        if act_slice.shape[:2] != (n_frames, n):
            raise ValueError(f"requested span must contain all joint actions for {n} residents")

    if resident_kinds is None:
        kinds_map = epmeta.get("agent_kinds") or {}
        resolved_kinds = [str(kinds_map.get(r, "human_like")) for r in residents]
    else:
        resolved_kinds = list(resident_kinds)

    if appearance_ids is None:
        if epmeta.get("skin_catalog_ids") and epmeta.get("agent_kinds"):
            resolved_app_ids = resident_appearance_ids(epmeta, n)
        else:
            resolved_app_ids = default_appearance_ids(resolved_kinds)
    else:
        resolved_app_ids = np.asarray(appearance_ids, dtype=np.int64).reshape(n)

    return run_closed_loop_from_views(
        rgb_t0,
        vocab,
        m1_fill_factory,
        m2,
        student,
        codec,
        device,
        n_blocks=n_blocks,
        denoise_steps=denoise_steps,
        time_shift=time_shift,
        prefix_t=prefix_t,
        seed=seed,
        episode_seed_offset=ep_num,
        player_actions=act_slice,
        resident_kinds=resolved_kinds,
        appearance_ids=resolved_app_ids,
        initial_hp=initial_hp,
        hotbar_names=hotbar_names,
        selected_slots=selected_slots,
        agent_weapons=epmeta.get("agent_weapons"),
        behavior_routes=epmeta.get("behavior_routes"),
        npc_policy=npc_policy,
        npc_slots=npc_slots,
        npc_profiles=npc_profiles,
        npc_shared_text=npc_shared_text,
        npc_shared_text_mask=npc_shared_text_mask,
        npc_current_text=npc_current_text,
        npc_current_text_mask=npc_current_text_mask,
        place_threshold=place_threshold,
        policy_max_context_frames=policy_max_context_frames,
        start_step_offset=start,
        decode_npc_rgb=decode_npc_rgb,
    )
