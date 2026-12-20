#!/usr/bin/env python3
"""World Generator Training Dataset & Safe OOV Block Vocabulary.

Key components:
  1. SuperflatSafeBlockVocabulary: maps underground OOV raw IDs
     (260=mcl_core:bedrock, 381=mcl_core:void) -> 217 (mcl_core:stone, class 46),
     preventing unknown-class voids while leaving standard 402-class weights compatible.
  2. MiWorldV3MixedDataset: samples balanced training clips across the five
     canonical MI-World categories (core, auxiliary, freeplay, movement, combat)
     and validates on the held-out validation split.
  3. build_mixed_manifest: prepares a verified generator training manifest from the
     base MI-World training split while enforcing strict zero seed overlap across
     all training, validation, and evaluation roots.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from miworld.models.world_generator.checkpoint import MANIFEST_PATH as BASE_MANIFEST_PATH, VOCAB_PATH, remap_held_items, sha256_file, write_json
from miworld.data.fill_dataset import BlockVocabulary
from miworld.data.renderer_dataset import EpisodeRendererDataset, collate_renderer

BASE_CATEGORIES = [
    "core",
    "auxiliary",
    "freeplay",
    "movement",
    "combat",
]
SF_CATEGORIES = BASE_CATEGORIES

DEFAULT_SF_CAT_WEIGHTS = {
    "core": 0.25,
    "auxiliary": 0.125,
    "freeplay": 0.236,
    "movement": 0.222,
    "combat": 0.167,
}


class SuperflatSafeBlockVocabulary(BlockVocabulary):
    """Maps underground OOV raw IDs (260=bedrock, 381=void) -> 217 (stone, cls=46)."""

    RAW_REMAP = {260: 217, 381: 217}

    @classmethod
    def load(cls, path: str | Path) -> "SuperflatSafeBlockVocabulary":
        base = BlockVocabulary.load(path)
        return cls(base.class_to_raw)

    def encode(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(raw, dtype=np.int64)
        if np.any((arr == 260) | (arr == 381)):
            arr = arr.copy()
            for src_id, dst_id in self.RAW_REMAP.items():
                arr[arr == src_id] = dst_id
        return super().encode(arr)


def parse_sf_category_weights(spec: str | None, default_weights: dict[str, float] | None = None) -> dict[str, float]:
    base = {c: float(v) for c, v in (default_weights or DEFAULT_SF_CAT_WEIGHTS).items() if c in BASE_CATEGORIES and float(v) > 0}
    if not base:
        base = dict(DEFAULT_SF_CAT_WEIGHTS)
    cats = [c for c in BASE_CATEGORIES if c in base]
    if not spec:
        total = sum(base[c] for c in cats)
        return {c: round(base[c] / total, 6) for c in cats}
    parsed = {}
    for part in spec.split(","):
        k, v = part.strip().split(":")
        parsed[k.strip()] = float(v.strip())
    for c in BASE_CATEGORIES:
        if c not in parsed or parsed[c] <= 0:
            raise ValueError(f"Invalid category_weights {spec!r}; missing/non-positive {c}")
    total = sum(parsed[c] for c in BASE_CATEGORIES)
    return {c: round(parsed[c] / total, 6) for c in BASE_CATEGORIES}


def _resolve_ep_path(entry: dict, roots: dict[str, Path]) -> Path:
    if "abs_path" in entry and entry["abs_path"]:
        return Path(entry["abs_path"])
    root_key = entry.get("dataset_key", "v1_50k")
    return roots[root_key] / entry["path"]


class MiWorldV3MixedDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        vocabulary_path: str | Path,
        *,
        pixel_frames: int,
        length: int,
        rank: int = 0,
        world: int = 1,
        seed: int = 20261213,
        first_frame_prob: float = 0.5,
        mode: str = "train",  # "train" | "val_normal"
        use_sf_oov_remap: bool = True,
    ):
        if (pixel_frames - 1) % 4 != 0:
            raise ValueError(f"pixel_frames must satisfy (T-1)%4==0, got {pixel_frames}")
        self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if "dataset_roots" in self.manifest:
            self.roots = {k: Path(v) for k, v in self.manifest["dataset_roots"].items()}
        elif "dataset_root" in self.manifest:
            self.roots = {"v1_50k": Path(self.manifest["dataset_root"])}
        else:
            self.roots = {"v1_50k": Path(".")}
        self.vocabulary_path = str(vocabulary_path)
        self.vocabulary = (
            SuperflatSafeBlockVocabulary.load(vocabulary_path)
            if use_sf_oov_remap
            else BlockVocabulary.load(vocabulary_path)
        )
        self.pixel_frames = int(pixel_frames)
        self.latent_frames = 1 + (self.pixel_frames - 1) // 4
        self.length = int(length)
        self.rank = int(rank)
        self.world = int(world)
        self.seed = int(seed)
        self.first_frame_prob = float(first_frame_prob)
        self.mode = str(mode)

        train_dict = self.manifest.get("train") or {}
        self.categories = [c for c in self.manifest.get("categories", BASE_CATEGORIES) if c in BASE_CATEGORIES and train_dict.get(c)]
        weights = parse_sf_category_weights(None, self.manifest.get("category_weights"))
        self.cat_weights = [float(weights[c]) for c in self.categories]
        self.train_pools = {c: train_dict[c] for c in self.categories}
        self.val_entries = (
            self.manifest.get("val_80") or self.manifest.get("val_id") or []
            if self.mode == "val_normal"
            else []
        )

    def __len__(self) -> int:
        return self.length if self.mode == "train" else len(self.val_entries)

    def _read_entry(self, entry: dict, start: int, target: int) -> dict:
        ep_path = _resolve_ep_path(entry, self.roots)
        sample = EpisodeRendererDataset.read_window(
            ep_path,
            self.vocabulary,
            start=start,
            target=target,
            context_frames=self.pixel_frames,
            image_size=(360, 640),
            latent_size=(45, 80),
            allow_short_pad=True,
        )
        remap_held_items(sample["conditions"])
        total_frames = int(entry["frames"])
        valid_frames = min(self.pixel_frames, max(1, total_frames - start))
        valid_latents = min(self.latent_frames, 1 + (valid_frames - 1) // 4)
        latent_valid_mask = torch.zeros(self.latent_frames, dtype=torch.float32)
        latent_valid_mask[:valid_latents] = 1.0
        return {
            "sample": sample,
            "latent_valid_mask": latent_valid_mask,
            "valid_latents": int(valid_latents),
            "valid_frames": int(valid_frames),
            "is_first_frame": int(start == 0),
            "metadata": {
                "episode_index": int(entry["episode_index"]),
                "path": str(entry.get("path", ep_path.name)),
                "category": str(entry["category"]),
                "branch": str(entry.get("eval_branch", entry["category"])),
                "num_agents": int(entry["num_agents"]),
                "frames": total_frames,
                "start": int(start),
                "target": int(target),
                "valid_latents": int(valid_latents),
            },
        }

    def __getitem__(self, index: int) -> dict:
        if self.mode == "val_normal":
            entry = self.val_entries[index]
            frames = int(entry["frames"])
            if entry.get("val_mode") == "first_frame" or frames <= self.pixel_frames:
                start = 0
            else:
                start = (frames - self.pixel_frames) // 2
            target = int(entry.get("target_agent", index % 2)) % int(entry["num_agents"])
            return self._read_entry(entry, start, target)

        rng = random.Random(self.seed + index * 100003 + self.rank * 997)
        last_err = None
        for attempt in range(8):
            cat = rng.choices(self.categories, weights=self.cat_weights, k=1)[0]
            entry = rng.choice(self.train_pools[cat])
            frames = int(entry["frames"])
            max_start = max(0, frames - self.pixel_frames)
            if frames <= self.pixel_frames or rng.random() < self.first_frame_prob:
                start = 0
            else:
                start = rng.randint(0, max_start)
            target = rng.randrange(int(entry["num_agents"]))
            try:
                return self._read_entry(entry, start, target)
            except Exception as exc:
                last_err = exc
                print(f"[WARN][rank={self.rank}] failed reading {entry.get('path')}: {exc!r} (attempt {attempt+1})", flush=True)
        raise RuntimeError(f"failed after 8 attempts: {last_err!r}")


def collate_v3(items: list[dict]) -> dict:
    return {
        "batch": collate_renderer([item["sample"] for item in items]),
        "latent_valid_mask": torch.stack([item["latent_valid_mask"] for item in items]),
        "valid_latents": torch.tensor([item["valid_latents"] for item in items], dtype=torch.int64),
        "is_first_frame": torch.tensor([item["is_first_frame"] for item in items], dtype=torch.int64),
        "metadata": [item["metadata"] for item in items],
    }


def _extract_seed_from_row(row: dict, roots: dict[str, Path]) -> int | None:
    for key in ("episode_seed", "world_seed", "seed"):
        val = row.get(key)
        if val is not None:
            return int(val)
    try:
        ep_dir = _resolve_ep_path(row, roots)
        manifest_p = ep_dir / "manifest.json"
        if manifest_p.is_file():
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            for key in ("episode_seed", "world_seed", "seed"):
                val = m.get(key)
                if val is not None:
                    return int(val)
    except Exception:
        pass
    return None


def _collect_seeds_from_eval_root(eval_root: Path) -> set[int]:
    seeds: set[int] = set()
    for fn in ("plan.jsonl", "solaris_eval_v1_master.jsonl", "test_id.jsonl", "eval_v1.jsonl"):
        p = eval_root / fn
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                for key in ("episode_seed", "world_seed", "seed"):
                    if obj.get(key) is not None:
                        seeds.add(int(obj[key]))
                        break
    if not seeds and eval_root.is_dir():
        for manifest_p in eval_root.rglob("manifest.json"):
            try:
                m = json.loads(manifest_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            for key in ("episode_seed", "world_seed", "seed"):
                if m.get(key) is not None:
                    seeds.add(int(m[key]))
                    break
    return seeds


def build_mixed_manifest(
    sol_eval_root: Path,
    out_path: Path,
    *,
    base_manifest: Path | None = None,
    extra_eval_roots: tuple[Path, ...] = (),
) -> None:
    manifest_src = Path(base_manifest) if base_manifest is not None else BASE_MANIFEST_PATH
    if not manifest_src.is_file():
        raise FileNotFoundError(
            f"Base visual manifest not found: {manifest_src}. Pass --base-manifest /path/to/base_manifest.json."
        )
    base_man = json.loads(manifest_src.read_text(encoding="utf-8"))
    base_root_str = base_man.get("dataset_root") or (base_man.get("dataset_roots") or {}).get("v1_50k", "")
    roots = {
        "v1_50k": Path(base_root_str) if base_root_str else Path("."),
    }

    # Collect all forbidden seeds from evaluation roots (fail closed if missing)
    eval_seeds = _collect_seeds_from_eval_root(Path(sol_eval_root))
    if not eval_seeds:
        raise FileNotFoundError(
            f"No evaluation seeds loaded from {sol_eval_root} "
            "(expected non-empty plan.jsonl, solaris_eval_v1_master.jsonl, or episode manifests with 'episode_seed'); "
            "refusing to build manifest without leakage verification."
        )
    for extra_root in extra_eval_roots:
        eval_seeds |= _collect_seeds_from_eval_root(Path(extra_root))
    for held_key in ("test_id", "eval_v1"):
        held_rows = base_man.get(held_key)
        if isinstance(held_rows, list):
            for r in held_rows:
                s = _extract_seed_from_row(r, roots)
                if s is not None:
                    eval_seeds.add(s)

    # Copy base 5 categories and verify strict seed isolation
    train_pools: dict[str, list[dict]] = {}
    base_train_seeds: set[int] = set()
    for cat in BASE_CATEGORIES:
        rows = []
        for r in base_man["train"].get(cat, []):
            nr = dict(r)
            nr["dataset_key"] = "v1_50k"
            seed = _extract_seed_from_row(nr, roots)
            if seed is not None:
                if seed in eval_seeds:
                    raise RuntimeError(
                        f"LEAKAGE DETECTED: base train seed {seed} (category={cat}, path={nr.get('path')}) "
                        "overlaps evaluation seeds!"
                    )
                base_train_seeds.add(seed)
            rows.append(nr)
        train_pools[cat] = rows

    val_80 = [{**r, "dataset_key": "v1_50k"} for r in (base_man.get("val_80") or base_man.get("val_id") or [])]
    val_80_seeds = {s for r in val_80 if (s := _extract_seed_from_row(r, roots)) is not None}

    train_eval_overlap = sorted(base_train_seeds & eval_seeds)
    if train_eval_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(train_eval_overlap)} train/eval seed overlap(s): {train_eval_overlap[:10]}"
        )
    train_val_overlap = sorted(base_train_seeds & val_80_seeds)
    if train_val_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(train_val_overlap)} train/val seed overlap(s): {train_val_overlap[:10]}"
        )
    val_eval_overlap = sorted(val_80_seeds & eval_seeds)
    if val_eval_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(val_eval_overlap)} val/eval seed overlap(s): {val_eval_overlap[:10]}"
        )

    counts = {
        "train_total": sum(len(v) for v in train_pools.values()),
        "train_by_category": {k: len(v) for k, v in train_pools.items()},
        "val_fixed_80": len(val_80),
        "base_train_seed_count": len(base_train_seeds),
        "eval_seed_count": len(eval_seeds),
        "train_eval_seed_overlap": len(base_train_seeds & eval_seeds),
        "train_val_seed_overlap": len(base_train_seeds & val_80_seeds),
    }
    manifest = {
        "schema": "miworld-v1-visual-manifest-v3",
        "dataset_roots": {
            "v1_50k": str(base_root_str),
        },
        "base_manifest": str(manifest_src),
        "base_manifest_sha256": sha256_file(manifest_src),
        "categories": BASE_CATEGORIES,
        "category_weights": DEFAULT_SF_CAT_WEIGHTS,
        "oov_raw_remap": SuperflatSafeBlockVocabulary.RAW_REMAP,
        "counts": counts,
        "train": train_pools,
        "val_80": val_80,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, manifest)
    print(f"BUILT {out_path} sha256={sha256_file(out_path)[:16]} counts={json.dumps(counts)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-manifest", type=Path, default=None, help="Path to base MI-World visual manifest JSON")
    p.add_argument("--sol-eval-root", type=Path, required=True, help="Held-out evaluation root for seed-leakage verification")
    p.add_argument("--extra-eval-root", type=Path, action="append", default=[],
                   help="Additional held-out split/eval root(s) to include in seed-leakage checks")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build_mixed_manifest(
        args.sol_eval_root,
        args.out,
        base_manifest=args.base_manifest,
        extra_eval_roots=tuple(args.extra_eval_root),
    )
