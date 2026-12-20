#!/usr/bin/env python3
"""Mixed MIWORLD-v1.0 + Superflat/Long-Horizon Dataset & Superflat-Safe OOV Vocabulary (v3_sf).

Key fixes:
  1. SuperflatSafeBlockVocabulary: maps superflat underground OOV raw IDs
     (260=mcl_core:bedrock, 381=mcl_core:void) -> 217 (mcl_core:stone, class 46),
     eliminating the 42.8% underground cls=0 UNKNOWN void in superflat 49^3 crops
     while leaving normal V7 terrain 100% unchanged and keeping all 402-class weights compatible.
  2. Unified mixed-domain training pool combining frozen miworld_v1_50k (42,916 train eps)
     with newly collected miworld_v1_superflat_train_2500 (~2,472 train eps + 28 val_sf_28),
     enforcing strict 0 seed overlap with solaris_eval_224, test_id, and eval_v1.
  3. Dual validation sets: frozen val_80 (normal terrain anti-forgetting) + val_sf_28 (superflat/turn).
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

SF_CATEGORIES = [
    "core",
    "auxiliary",
    "freeplay",
    "movement",
    "combat",
    "superflat_build",
    "superflat_ctrl",
    "normal_turn",
]

DEFAULT_SF_CAT_WEIGHTS = {
    "core": 0.18,
    "auxiliary": 0.09,
    "freeplay": 0.17,
    "movement": 0.16,
    "combat": 0.12,
    "superflat_build": 0.10,
    "superflat_ctrl": 0.14,
    "normal_turn": 0.04,
}


class SuperflatSafeBlockVocabulary(BlockVocabulary):
    """Maps superflat underground OOV raw IDs (260=bedrock, 381=void) -> 217 (stone, cls=46)."""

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
    base = dict(default_weights or DEFAULT_SF_CAT_WEIGHTS)
    if not spec:
        total = sum(base[c] for c in SF_CATEGORIES)
        return {c: round(base[c] / total, 6) for c in SF_CATEGORIES}
    parsed = {}
    for part in spec.split(","):
        k, v = part.strip().split(":")
        parsed[k.strip()] = float(v.strip())
    for c in SF_CATEGORIES:
        if c not in parsed or parsed[c] <= 0:
            raise ValueError(f"Invalid category_weights {spec!r}; missing/non-positive {c}")
    total = sum(parsed[c] for c in SF_CATEGORIES)
    return {c: round(parsed[c] / total, 6) for c in SF_CATEGORIES}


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
        mode: str = "train",  # "train" | "val_normal" | "val_sf"
        use_sf_oov_remap: bool = True,
    ):
        if (pixel_frames - 1) % 4 != 0:
            raise ValueError(f"pixel_frames must satisfy (T-1)%4==0, got {pixel_frames}")
        self.manifest = json.loads(Path(manifest_path).read_text())
        self.roots = {k: Path(v) for k, v in self.manifest["dataset_roots"].items()}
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

        self.categories = list(self.manifest.get("categories", SF_CATEGORIES))
        weights = self.manifest["category_weights"]
        self.cat_weights = [float(weights[c]) for c in self.categories]
        self.train_pools = {c: self.manifest["train"][c] for c in self.categories}
        self.val_entries = (
            self.manifest["val_80"] if self.mode == "val_normal"
            else self.manifest["val_sf_28"] if self.mode == "val_sf"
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
            target = int(entry["target_agent"]) % int(entry["num_agents"])
            return self._read_entry(entry, start, target)

        if self.mode == "val_sf":
            entry = self.val_entries[index]
            frames = int(entry["frames"])
            start = min(40, max(0, frames - self.pixel_frames))
            target = int(entry.get("target_agent", index % 2)) % int(entry["num_agents"])
            return self._read_entry(entry, start, target)

        rng = random.Random(self.seed + index * 100003 + self.rank * 997)
        last_err = None
        for attempt in range(8):
            cat = rng.choices(self.categories, weights=self.cat_weights, k=1)[0]
            entry = rng.choice(self.train_pools[cat])
            frames = int(entry["frames"])
            max_start = max(0, frames - self.pixel_frames)
            if cat in {"superflat_build", "superflat_ctrl", "normal_turn"}:
                if max_start == 0:
                    start = 0
                elif rng.random() < 0.40:
                    start = min(max_start, rng.randint(32, 48))
                else:
                    start = rng.randint(0, max_start)
            else:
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
    sf_root: Path,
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
        "sf_train_2500": Path(sf_root),
    }

    # Collect all forbidden seeds from solaris_eval_224 and optional extra eval roots (fail closed if missing)
    eval_seeds = _collect_seeds_from_eval_root(Path(sol_eval_root))
    if not eval_seeds:
        raise FileNotFoundError(
            f"No evaluation seeds loaded from {sol_eval_root} "
            "(expected non-empty plan.jsonl, solaris_eval_v1_master.jsonl, or episode manifests with 'episode_seed'); "
            "refusing to build mixed manifest without leakage verification."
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

    # Copy base 5 categories and collect their seeds for leakage verification
    train_pools: dict[str, list[dict]] = {}
    base_train_seeds: set[int] = set()
    for cat in ["core", "auxiliary", "freeplay", "movement", "combat"]:
        rows = []
        for r in base_man["train"][cat]:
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

    train_pools["superflat_build"] = []
    train_pools["superflat_ctrl"] = []
    train_pools["normal_turn"] = []
    val_sf_28: list[dict] = []

    commits = sorted((sf_root / "commits").glob("ep_*.json"))
    sf_seeds: set[int] = set()
    skipped = 0
    for cp in commits:
        c = json.loads(cp.read_text(encoding="utf-8"))
        ep_dir = Path(c["output_dir"])
        if not (ep_dir / "data.npz").is_file() or not (ep_dir / "rgb_agent0.mp4").is_file():
            skipped += 1
            continue
        seed = int(c["episode_seed"])
        if seed in eval_seeds:
            raise RuntimeError(f"LEAKAGE DETECTED: seed {seed} in evaluation seeds!")
        sf_seeds.add(seed)
        branch = str(c["eval_branch"])
        if branch == "solaris_structure":
            cat = "superflat_build"
        elif branch in {"solaris_turn_to_look", "solaris_turn_to_look_opposite"}:
            cat = "normal_turn"
        else:
            cat = "superflat_ctrl"
        row = {
            "dataset_key": "sf_train_2500",
            "episode_index": int(c["episode_index"]),
            "path": str(c["rel_path"]),
            "category": cat,
            "eval_branch": branch,
            "eval_dataset_name": str(c["eval_dataset_name"]),
            "eval_world_type": str(c["eval_world_type"]),
            "block_type": c.get("block_type"),
            "episode_seed": seed,
            "num_agents": 2,
            "frames": int(c["frames"]),
            "target_agent": int(c["episode_index"]) % 2,
        }
        if c.get("split") == "superflat_val_28":
            val_sf_28.append(row)
        else:
            train_pools[cat].append(row)

    # Sort val_sf_28 deterministically by branch then episode_index
    val_sf_28.sort(key=lambda r: (r["eval_branch"], r["episode_index"]))
    val_80 = [{**r, "dataset_key": "v1_50k"} for r in base_man["val_80"]]

    # Verify zero overlap across ALL train, validation, and evaluation seed sets
    val_sf_seeds = {int(r["episode_seed"]) for r in val_sf_28}
    val_80_seeds = {s for r in val_80 if (s := _extract_seed_from_row(r, roots)) is not None}
    all_val_seeds = val_sf_seeds | val_80_seeds
    tr_sf_seeds = {int(r["episode_seed"]) for c in ("superflat_build", "superflat_ctrl", "normal_turn") for r in train_pools[c]}
    all_train_seeds = base_train_seeds | tr_sf_seeds

    train_eval_overlap = sorted(all_train_seeds & eval_seeds)
    if train_eval_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(train_eval_overlap)} train/eval seed overlap(s): {train_eval_overlap[:10]}"
        )
    train_val_overlap = sorted(all_train_seeds & all_val_seeds)
    if train_val_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(train_val_overlap)} train/val seed overlap(s): {train_val_overlap[:10]}"
        )
    val_eval_overlap = sorted(all_val_seeds & eval_seeds)
    if val_eval_overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(val_eval_overlap)} val/eval seed overlap(s): {val_eval_overlap[:10]}"
        )

    counts = {
        "train_total": sum(len(v) for v in train_pools.values()),
        "train_by_category": {k: len(v) for k, v in train_pools.items()},
        "val_fixed_80": len(val_80),
        "val_sf_28": len(val_sf_28),
        "sf_committed_total": len(commits),
        "sf_skipped": skipped,
        "base_train_seed_count": len(base_train_seeds),
        "solaris_eval_seed_count": len(eval_seeds),
        "solaris_eval_224_seed_overlap": len(all_train_seeds & eval_seeds),
        "train_val_seed_overlap": len(all_train_seeds & all_val_seeds),
    }
    base_root = base_root_str
    manifest = {
        "schema": "miworld-v1-sf-mixed-manifest-v3",
        "dataset_roots": {
            "v1_50k": str(base_root),
            "sf_train_2500": str(sf_root),
        },
        "base_manifest": str(manifest_src),
        "base_manifest_sha256": sha256_file(manifest_src),
        "categories": SF_CATEGORIES,
        "category_weights": DEFAULT_SF_CAT_WEIGHTS,
        "oov_raw_remap": SuperflatSafeBlockVocabulary.RAW_REMAP,
        "counts": counts,
        "train": train_pools,
        "val_80": val_80,
        "val_sf_28": val_sf_28,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, manifest)
    print(f"BUILT {out_path} sha256={sha256_file(out_path)[:16]} counts={json.dumps(counts)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-manifest", type=Path, default=None, help="Path to base MI-World visual manifest JSON")
    p.add_argument("--sf-root", type=Path, required=True)
    p.add_argument("--sol-eval-root", type=Path, required=True)
    p.add_argument("--extra-eval-root", type=Path, action="append", default=[],
                   help="Additional held-out split/eval root(s) to include in seed-leakage checks")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    build_mixed_manifest(
        args.sf_root,
        args.sol_eval_root,
        args.out,
        base_manifest=args.base_manifest,
        extra_eval_roots=tuple(args.extra_eval_root),
    )
