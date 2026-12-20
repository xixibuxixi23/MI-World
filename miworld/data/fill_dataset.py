from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from miworld.utils.geometry import TILE_SIZE, coverage_mask, crop_raw_49_to_tile_48
from miworld.pipelines.dda_geometry import (
    DEFAULT_FOV_Y_RAD,
    canonical_rotate_tile,
    canonicalize_scene,
    dda_visible_masks_numpy,
    default_fov_xy,
)


DEFAULT_VERTICAL_FOV_RADIANS = np.deg2rad(72.0)


def _default_fov(manifest: dict, agents: int) -> tuple[np.ndarray, np.ndarray]:
    height = float(manifest.get("height", 720))
    width = float(manifest.get("width", 1280))
    fov_y = np.full(agents, DEFAULT_VERTICAL_FOV_RADIANS, dtype=np.float32)
    fov_x_value = 2.0 * np.arctan((width / height) * np.tan(DEFAULT_VERTICAL_FOV_RADIANS / 2.0))
    return np.full(agents, fov_x_value, dtype=np.float32), fov_y


class BlockVocabulary:
    """Unified 402-class VoxeLibre block vocabulary."""

    def __init__(self, source: str | Path | Sequence[int]):
        if isinstance(source, (str, Path)):
            data = json.loads(Path(source).read_text())
            raw_ids = tuple(int(v) for v in data["class_to_raw"])
        else:
            raw_ids = tuple(int(v) for v in source)
        self.class_to_raw: tuple[int, ...] = raw_ids
        self.air_class: int = self.class_to_raw.index(126) if 126 in self.class_to_raw else 0
        keys = np.asarray(self.class_to_raw, dtype=np.int64)
        self._order = np.argsort(keys)
        self._sorted_keys = keys[self._order]

    @classmethod
    def load(cls, path: str | Path) -> "BlockVocabulary":
        return cls(path)

    @property
    def size(self) -> int:
        return len(self.class_to_raw)

    def encode(self, raw: np.ndarray, *, unknown_fill: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        flat = np.asarray(raw, dtype=np.int64).reshape(-1)
        positions = np.searchsorted(self._sorted_keys, flat)
        clipped = np.minimum(positions, max(0, len(self._sorted_keys) - 1))
        valid = (positions < len(self._sorted_keys)) & (self._sorted_keys[clipped] == flat)
        fill = self.air_class if unknown_fill is None else int(unknown_fill)
        encoded = np.full_like(flat, fill, dtype=np.int64)
        encoded[valid] = self._order[clipped[valid]]
        return encoded.reshape(raw.shape), valid.reshape(raw.shape)

    def decode(self, classes: np.ndarray) -> np.ndarray:
        table = np.asarray(self.class_to_raw, dtype=np.int32)
        return table[np.asarray(classes)]


def merge_observation_crops(
    raw_cubes: np.ndarray,
    centers: np.ndarray,
    anchor: np.ndarray,
    vocab: BlockVocabulary,
    preferred_index: int | None = None,
    *,
    fill_value: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge all agents' 49^3 crops into one fixed 48^3 tile anchored at ``anchor``."""
    fv = vocab.air_class if fill_value is None else int(fill_value)
    blocks = np.full((TILE_SIZE, TILE_SIZE, TILE_SIZE), fv, dtype=np.int64)
    known = np.zeros((TILE_SIZE, TILE_SIZE, TILE_SIZE), dtype=bool)
    lower = np.asarray(anchor, dtype=np.int64) - TILE_SIZE // 2
    order = list(range(len(raw_cubes)))
    if preferred_index is not None:
        pref = int(preferred_index)
        order.remove(pref)
        order.insert(0, pref)
    for obs in order:
        cube = raw_cubes[obs]
        src_lower = np.asarray(centers[obs], dtype=np.int64) - TILE_SIZE // 2
        lo = np.maximum(lower, src_lower)
        hi = np.minimum(lower + TILE_SIZE, src_lower + cube.shape[0])
        if np.any(lo >= hi):
            continue
        src_slc = tuple(slice(int(a), int(b)) for a, b in zip(lo - src_lower, hi - src_lower))
        dst_slc = tuple(slice(int(a), int(b)) for a, b in zip(lo - lower, hi - lower))
        vals, valid = vocab.encode(cube[src_slc][..., 0])
        write = valid & ~known[dst_slc]
        np.copyto(blocks[dst_slc], vals, where=write)
        known[dst_slc] |= valid
    return blocks, known


def _read_video_frame(path: Path, index: int, image_size: tuple[int, int]) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"could not decode frame {index} from {path}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, image_size[::-1], interpolation=cv2.INTER_AREA)
    return np.moveaxis(frame.astype(np.float32) / 255.0, -1, 0)


def _read_video_frames(path: Path, indices, image_size: tuple[int, int]) -> dict[int, np.ndarray]:
    """Decode ordered sparse frames with one video open and forward scan."""
    wanted = sorted(set(int(index) for index in indices))
    if not wanted:
        return {}
    capture = cv2.VideoCapture(str(path))
    frames = {}
    try:
        # Seeking once to the first requested frame avoids decoding the whole
        # episode for late contiguous M3 windows.
        cursor = wanted[0]
        capture.set(cv2.CAP_PROP_POS_FRAMES, cursor)
        for target in wanted:
            while cursor <= target:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"could not decode frame {target} from {path}")
                if cursor == target:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, image_size[::-1], interpolation=cv2.INTER_AREA)
                    frames[target] = np.moveaxis(frame.astype(np.float32) / 255.0, -1, 0)
                cursor += 1
    finally:
        capture.release()
    return frames


def _read_cached_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"could not decode cached image {path}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, image_size[::-1], interpolation=cv2.INTER_AREA)
    return np.moveaxis(frame.astype(np.float32) / 255.0, -1, 0)


class EpisodeFillDataset(Dataset):
    """Derive regular M1 tiles from continuous MI-World episodes.

    Sample zero for every resident is an all-UNFILLED initialization tile. Extra
    samples approximate discovery by taking a later tile and marking the union
    of earlier resident windows as known. Ground-truth centers are adapter-only
    metadata and are never returned as neural conditioning.
    """

    def __init__(
        self,
        root: str | Path,
        vocabulary: str | Path | BlockVocabulary,
        *,
        split: str | None = "train",
        samples_per_agent: int = 2,
        image_size: tuple[int, int] = (180, 320),
        max_agents: int = 4,
        num_views: int | None = None,
        initial_only: bool = False,
        episode_index: str | Path | None = None,
        canonical_yaw: bool = False,
    ):
        self.root = Path(root)
        self.vocabulary = (
            vocabulary if isinstance(vocabulary, BlockVocabulary) else BlockVocabulary.load(vocabulary)
        )
        self.samples_per_agent = int(samples_per_agent)
        self.image_size = image_size
        self.max_agents = int(max_agents)
        self.num_views = int(num_views or max_agents)
        self.initial_only = bool(initial_only)
        self.canonical_yaw = bool(canonical_yaw)
        self.episode_index = Path(episode_index) if episode_index is not None else None
        if self.num_views > self.max_agents:
            raise ValueError("num_views cannot exceed max_agents")
        self.episodes: list[tuple[Path, dict]] = []
        if self.episode_index is not None:
            episode_records = self._indexed_episodes(split)
        else:
            episode_records = (
                (manifest_path.parent, json.loads(manifest_path.read_text()))
                for manifest_path in self._manifest_paths(split)
            )
        for episode_path, manifest in episode_records:
            if split is not None and manifest.get("split") != split:
                continue
            if int(manifest.get("num_agents", 0)) < self.num_views:
                continue
            validation_path = episode_path / "validation.json"
            if self.episode_index is None and validation_path.exists():
                if not json.loads(validation_path.read_text()).get("usable"):
                    continue
            data_path = episode_path / manifest.get("training_data_file", "data.npz")
            if data_path.exists():
                self.episodes.append((episode_path, manifest))
        if not self.episodes:
            raise ValueError(f"no usable episodes found below {self.root}")
        self.index = []
        for episode_index, (_, manifest) in enumerate(self.episodes):
            for agent in range(int(manifest["num_agents"])):
                for sample_slot in range(1 if self.initial_only else self.samples_per_agent):
                    self.index.append((episode_index, agent, sample_slot))

    def _manifest_paths(self, split: str | None) -> list[Path]:
        """Enumerate accepted episodes without walking large rejected trees."""
        ledgers = sorted(self.root.glob("plan_results_queue_*.jsonl"))
        if not ledgers:
            return sorted(self.root.rglob("manifest.json"))
        root = self.root.resolve()
        manifests: set[Path] = set()
        for ledger in ledgers:
            with ledger.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    if not row.get("success") or not row.get("validation", {}).get("usable"):
                        continue
                    if split is not None and row.get("split") != split:
                        continue
                    episode = Path(row["output_dir"]).resolve()
                    if root not in episode.parents:
                        raise ValueError(f"ledger output is outside dataset root: {episode}")
                    manifest = episode / "manifest.json"
                    if manifest.exists():
                        manifests.add(manifest)
        return sorted(manifests)

    def _indexed_episodes(self, split: str | None) -> list[tuple[Path, dict]]:
        payload = json.loads(self.episode_index.read_text())
        indexed_root = Path(payload["dataset_root"]).resolve()
        if indexed_root != self.root.resolve():
            raise ValueError(f"episode index belongs to {indexed_root}, not {self.root.resolve()}")
        splits = payload["splits"]
        records = (
            splits.get(split, []) if split is not None
            else [record for values in splits.values() for record in values]
        )
        return [(self.root / record["path"], record["manifest"]) for record in records]

    def __len__(self) -> int:
        return len(self.index)

    @staticmethod
    def _model_start(data: np.lib.npyio.NpzFile, manifest: dict) -> int:
        explicit = manifest.get("model_start_observation")
        if explicit is not None:
            return int(explicit)
        sources = np.asarray(data["action_source"]).astype(str)
        excluded = np.zeros(sources.shape, dtype=bool)
        for prefix in ("environment_", "teacher_calibrate_"):
            excluded |= np.char.startswith(sources, prefix)
        rows = np.flatnonzero(np.all(~excluded, axis=1))
        return int(rows[0]) if len(rows) else 0

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        episode_index, target_agent, sample_slot = self.index[item]
        path, manifest = self.episodes[episode_index]
        cache_path = path / "m1_initial.npz"
        use_cache = self.initial_only and sample_slot == 0 and cache_path.exists()
        source_path = cache_path if use_cache else path / manifest.get("training_data_file", "data.npz")
        with np.load(source_path, allow_pickle=False) as data:
            if use_cache:
                centers = np.asarray(data["voxel_center"], dtype=np.int64)[None]
                observation = 0
                previous = np.empty((0, 3), dtype=np.int64)
                raw = np.asarray(data["voxel_tiles"][target_agent])
                cam_pos = np.asarray(data["cam_pos"], dtype=np.float32)
                cam_dir = np.asarray(data["cam_dir"], dtype=np.float32)
                if "fov_x" in data and "fov_y" in data:
                    fov_x = np.asarray(data["fov_x"], dtype=np.float32)
                    fov_y = np.asarray(data["fov_y"], dtype=np.float32)
                else:
                    fov_x, fov_y = _default_fov(manifest, len(cam_pos))
            else:
                centers = np.asarray(data["obs_voxel_center"], dtype=np.int64)
                start = min(self._model_start(data, manifest), len(centers) - 1)
                if sample_slot == 0:
                    observation = start
                    previous = np.empty((0, 3), dtype=np.int64)
                else:
                    fraction = sample_slot / max(1, self.samples_per_agent - 1)
                    observation = start + int(fraction * max(0, len(centers) - 1 - start))
                    previous = centers[start:observation].reshape(-1, 3)
                raw = np.asarray(data["obs_voxel_mt"][observation, target_agent])
                cam_pos = np.asarray(data["cam_pos"][observation], dtype=np.float32)
                cam_dir = np.asarray(data["cam_dir"][observation], dtype=np.float32)
                fov_x = np.asarray(data["fov_x"][observation], dtype=np.float32)
                fov_y = np.asarray(data["fov_y"][observation], dtype=np.float32)
            tile = raw if use_cache else crop_raw_49_to_tile_48(raw)
            target, target_valid = self.vocabulary.encode(tile[..., 0])
            known = coverage_mask(centers[observation, target_agent], previous)
            fill = ~known & target_valid
            context = np.where(known & target_valid, target, 0)

            # The target resident is view zero. Camera targets use the same
            # gauge as PERSIST: tile center - 0.5, normalized by 48.
            available = int(manifest["num_agents"])
            order = [target_agent] + [i for i in range(available) if i != target_agent]
            order = order[:self.num_views]
            reference = centers[observation, target_agent].astype(np.float32) - 0.5
            camera_position = (
                cam_pos[order] - reference
            ) / float(TILE_SIZE)
            camera_direction = cam_dir[order]
            norms = np.linalg.norm(camera_direction, axis=-1, keepdims=True)
            camera_valid = np.isfinite(camera_position).all(-1) & np.isfinite(camera_direction).all(-1)
            camera_valid &= norms[:, 0] > 1e-6
            camera_direction = camera_direction / np.clip(norms, 1e-6, None)

            if self.canonical_yaw:
                yaw = np.arctan2(camera_direction[0, 1], camera_direction[0, 0])
                quarter_turns = int(np.rint(yaw / (0.5 * np.pi)))
                angle = -quarter_turns * 0.5 * np.pi
                cosine, sine = np.cos(angle), np.sin(angle)
                rotation = np.asarray(
                    ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
                    dtype=np.float32,
                )
                camera_position = camera_position @ rotation.T
                camera_direction = camera_direction @ rotation.T
                target, shift = canonical_rotate_tile(target, quarter_turns)
                target_valid, _ = canonical_rotate_tile(target_valid, quarter_turns)
                known, _ = canonical_rotate_tile(known, quarter_turns)
                fill, _ = canonical_rotate_tile(fill, quarter_turns)
                context, _ = canonical_rotate_tile(context, quarter_turns)
                camera_position[:, :2] += shift[None] / float(TILE_SIZE)
                fill &= target_valid

        videos = manifest.get("agent_video_files") or [
            f"rgb_agent{i}.mp4" for i in range(int(manifest["num_agents"]))
        ]
        order = order[:len(videos)]
        if use_cache:
            decoded = np.stack([
                _read_cached_image(path / f"m1_rgb_agent{i}.jpg", self.image_size) for i in order
            ])
        else:
            decoded = np.stack([
                _read_video_frame(path / videos[i], observation, self.image_size) for i in order
            ])
        images = np.zeros((self.num_views, *decoded.shape[1:]), dtype=np.float32)
        images[:len(decoded)] = decoded
        agent_mask = np.zeros(self.num_views, dtype=bool)
        agent_mask[:len(decoded)] = True
        return {
            "voxel_context": torch.from_numpy(context).long(),
            "known_mask": torch.from_numpy(known),
            "fill_mask": torch.from_numpy(fill),
            "target": torch.from_numpy(target).long(),
            "target_valid": torch.from_numpy(target_valid),
            "images": torch.from_numpy(images),
            "agent_mask": torch.from_numpy(agent_mask),
            "camera_position": torch.from_numpy(camera_position),
            "camera_direction": torch.from_numpy(camera_direction),
            "camera_valid": torch.from_numpy(camera_valid),
            "fov_x": torch.from_numpy(fov_x[order]),
            "fov_y": torch.from_numpy(fov_y[order]),
        }


def _random_frontier_slab(size: int, rng: np.random.RandomState) -> np.ndarray:
    """Generate realistic exploration boundary masks (slab, corner, or L-shape)."""
    mode = int(rng.randint(0, 3))
    x = np.arange(size)[:, None, None]
    y = np.arange(size)[None, :, None]
    if mode == 0:
        axis = int(rng.randint(0, 2))
        rev = bool(rng.rand() < 0.5)
        b = int(rng.randint(10, size - 10))
        m = (x < b) if axis == 0 else (y < b)
        if rev:
            m = ~m
        return np.broadcast_to(m, (size, size, size)).copy()
    if mode == 1:
        bx = int(rng.randint(12, size - 12))
        by = int(rng.randint(12, size - 12))
        mx = (x < bx) if rng.rand() < 0.5 else (x >= bx)
        my = (y < by) if rng.rand() < 0.5 else (y >= by)
        return np.broadcast_to(mx | my, (size, size, size)).copy()
    bx = int(rng.randint(14, size - 14))
    by = int(rng.randint(14, size - 14))
    mx = (x < bx) if rng.rand() < 0.5 else (x >= bx)
    my = (y < by) if rng.rand() < 0.5 else (y >= by)
    return np.broadcast_to(mx & my, (size, size, size)).copy()


def _surface_shell_weights(
    gt_vox: np.ndarray,
    k_lock_surf: np.ndarray,
    k_soft: np.ndarray,
    air_class: int,
) -> np.ndarray:
    """Region-aware loss weights prioritizing surface shells over deep underground."""
    S = gt_vox.shape[0]
    w = np.ones((S, S, S), dtype=np.float32)
    occ = gt_vox != air_class
    has_occ = occ.any(axis=2)
    z_idx = np.arange(S)[None, None, :]
    top_z = np.where(occ, z_idx, -1).max(axis=2)
    deep_underground = has_occ[:, :, None] & (z_idx < (top_z[:, :, None] - 2)) & occ
    w[deep_underground] = 0.1
    w[k_soft] = 2.0
    if k_lock_surf.any():
        t = torch.from_numpy(k_lock_surf.astype(np.float32))[None, None]
        dil = (F.max_pool3d(t, kernel_size=5, stride=1, padding=2)[0, 0].numpy() > 0.5) & ~k_lock_surf
        w[dil] = np.maximum(w[dil], 3.0)
    return w


class Stage2CompletionDataset(Dataset):
    """Unified 3D completion dataset mixing visible-shell, frontier-slab, and hybrid masks.

    When ``skeleton_cache_dir`` contains a cached frozen Stage-1 predicted skeleton
    (``{split}_{idx:06d}.npz``), visible-shell samples (65% of draws: 50% visible-only
    + 15% visible+slab hybrid) load the real Stage-1 prediction. For uncached scenes,
    the visible branch falls back to synthetic ground-truth DDA ray-marching with
    stochastic surface/free-air dropout unless ``require_skeleton_cache=True`` is set.
    """

    def __init__(
        self,
        index_path: str | Path,
        vocabulary_path: str | Path,
        split: str = "train",
        skeleton_cache_dir: Optional[str | Path] = None,
        max_samples: int = 0,
        seed: int = 20261127,
        oof_cache_dir: Optional[str | Path] = None,
        require_skeleton_cache: bool = False,
    ):
        self.vocab = BlockVocabulary(vocabulary_path)
        payload = json.loads(Path(index_path).read_text())
        episodes = payload["splits"][split]
        if max_samples and len(episodes) > max_samples:
            idxs = np.linspace(0, len(episodes) - 1, max_samples).round().astype(int)
            episodes = [episodes[int(i)] for i in idxs]
        self.episodes = episodes
        self.split = split
        cache_dir = skeleton_cache_dir if skeleton_cache_dir is not None else oof_cache_dir
        self.skeleton_dir = Path(cache_dir) if cache_dir else None
        self.oof_dir = self.skeleton_dir
        self.require_skeleton_cache = bool(require_skeleton_cache)
        self.seed = int(seed)
        self.cached_skeleton_count = (
            sum(
                1
                for i in range(len(self.episodes))
                if (self.skeleton_dir / f"{self.split}_{i:06d}.npz").is_file()
            )
            if self.skeleton_dir is not None
            else 0
        )
        if self.require_skeleton_cache:
            if self.skeleton_dir is None:
                raise FileNotFoundError(
                    f"require_skeleton_cache=True for split={self.split!r}, but no skeleton_cache_dir was provided."
                )
            if self.cached_skeleton_count < len(self.episodes):
                missing = len(self.episodes) - self.cached_skeleton_count
                raise FileNotFoundError(
                    f"require_skeleton_cache=True for split={self.split!r}: found "
                    f"{self.cached_skeleton_count}/{len(self.episodes)} cached Stage-1 skeletons in "
                    f"{self.skeleton_dir} ({missing} missing)."
                )

    def cache_stats(self) -> dict[str, object]:
        total = len(self.episodes)
        cached = self.cached_skeleton_count
        coverage = float(cached) / float(total) if total > 0 else 0.0
        return {
            "split": self.split,
            "total_episodes": total,
            "cached_episodes": cached,
            "cache_coverage": round(coverage, 6),
            "expected_stage1_visible_ratio": round(0.65 * coverage, 6),
            "expected_gt_dda_fallback_ratio": round(0.65 * (1.0 - coverage), 6),
            "expected_pure_slab_ratio": 0.35,
            "require_skeleton_cache": self.require_skeleton_cache,
        }

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.episodes[idx]
        ep_dir = Path(rec["path"])
        rng = (
            np.random.RandomState((self.seed + idx * 10007) & 0x7FFFFFFF)
            if self.split != "train"
            else np.random.RandomState()
        )

        with np.load(ep_dir / "data.npz", allow_pickle=False) as d:
            obs = EpisodeFillDataset._model_start(d, {"model_start_observation": rec.get("model_start")})
            obs = min(obs, len(d["cam_pos"]) - 1)
            raw_cubes = np.asarray(d["obs_voxel_mt"][obs])
            centers = np.asarray(d["obs_voxel_center"][obs], dtype=np.int64)
            cam_pos = np.asarray(d["cam_pos"][obs, :2], dtype=np.float32)
            cam_dir = np.asarray(d["cam_dir"][obs, :2], dtype=np.float32)
            if "fov_x" in d and "fov_y" in d:
                fov_x = np.asarray(d["fov_x"][obs, :2], dtype=np.float32)
                fov_y = np.asarray(d["fov_y"][obs, :2], dtype=np.float32)
            else:
                fx, fy = default_fov_xy(rec["width"], rec["height"], DEFAULT_FOV_Y_RAD)
                fov_x = np.array([fx, fx], dtype=np.float32)
                fov_y = np.array([fy, fy], dtype=np.float32)

        vox, val = merge_observation_crops(
            raw_cubes, centers, centers[0], self.vocab, preferred_index=0, fill_value=self.vocab.air_class
        )
        canon = canonicalize_scene(vox, val, cam_pos, cam_dir, centers[0], self.vocab.air_class)
        gt_vox = canon["voxel_classes"]
        gt_val = canon["voxel_valid"]
        cam_pos_vox = canon["cam_pos_vox"]
        cam_dir_c = canon["cam_dir"]

        S = TILE_SIZE
        air = self.vocab.air_class
        draw = rng.rand() if self.split == "train" else (idx % 10) / 10.0

        k_lock_surf = np.zeros((S, S, S), dtype=bool)
        k_lock_free = np.zeros((S, S, S), dtype=bool)
        k_soft = np.zeros((S, S, S), dtype=bool)
        conf_surf = np.zeros((S, S, S), dtype=np.float32)
        conf_free = np.zeros((S, S, S), dtype=np.float32)
        voxel_vis = np.full((S, S, S), air, dtype=np.int64)

        use_visible = draw < 0.65
        use_slab = draw >= 0.50

        if use_visible:
            oof_path = self.oof_dir / f"{self.split}_{idx:06d}.npz" if self.oof_dir else None
            if oof_path is not None and oof_path.is_file():
                with np.load(oof_path, allow_pickle=False) as z:
                    if "episode_path" in z:
                        cached_ep = str(z["episode_path"].item())
                        if cached_ep != str(ep_dir.resolve()):
                            raise RuntimeError(
                                f"Skeleton cache mismatch at {oof_path}: cached for {cached_ep!r}, "
                                f"but current episode is {str(ep_dir.resolve())!r}"
                            )
                    voxel_vis = z["voxel_vis"].astype(np.int64)
                    k_lock_surf = z["k_lock_surf"].astype(bool)
                    k_lock_free = z["k_lock_free"].astype(bool)
                    k_soft = z["k_soft"].astype(bool)
                    conf_surf = z["conf_surf"].astype(np.float32)
                    conf_free = z["conf_free"].astype(np.float32)
            elif self.require_skeleton_cache:
                raise FileNotFoundError(
                    f"Missing required Stage-1 skeleton cache file for {self.split}[{idx}]: {oof_path}"
                )
            else:
                surf, free = dda_visible_masks_numpy(
                    gt_vox, gt_val, cam_pos_vox, cam_dir_c, fov_x, fov_y,
                    air_class=air, height=60, width=106,
                )
                keep_s = rng.rand(S, S, S) > 0.12
                keep_f = rng.rand(S, S, S) > 0.10
                k_lock_surf = surf & keep_s
                k_lock_free = free & keep_f
                k_soft = (surf & ~keep_s) | (free & ~keep_f)
                voxel_vis[k_lock_surf | (surf & k_soft)] = gt_vox[k_lock_surf | (surf & k_soft)]
                conf_surf[k_lock_surf] = 0.9
                conf_surf[surf & k_soft] = 0.4
                conf_free[k_lock_free] = 0.9
                conf_free[free & k_soft] = 0.4

        if use_slab:
            slab = _random_frontier_slab(S, rng) & gt_val
            slab_occ = slab & (gt_vox != air)
            slab_air = slab & (gt_vox == air)
            voxel_vis[slab_occ] = gt_vox[slab_occ]
            voxel_vis[slab_air] = air
            k_lock_surf |= slab_occ
            k_lock_free |= slab_air
            k_lock_free &= ~k_lock_surf
            k_soft &= ~(k_lock_surf | k_lock_free)
            conf_surf[slab_occ] = 1.0
            conf_free[slab_air] = 1.0

        loss_w = _surface_shell_weights(gt_vox, k_lock_surf, k_soft, air)
        return {
            "gt_voxels": torch.from_numpy(gt_vox),
            "gt_valid": torch.from_numpy(gt_val),
            "voxel_vis": torch.from_numpy(voxel_vis),
            "k_lock_surf": torch.from_numpy(k_lock_surf),
            "k_lock_free": torch.from_numpy(k_lock_free),
            "k_soft": torch.from_numpy(k_soft),
            "conf_surf": torch.from_numpy(conf_surf),
            "conf_free": torch.from_numpy(conf_free),
            "loss_weight": torch.from_numpy(loss_w),
        }
