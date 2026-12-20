#!/usr/bin/env python3
"""Repair lagged block_valid=False labels in existing Local World Writer transition caches without re-decoding videos.

Uses the fixed `build_write_labels(..., strict_block_payload=True, block_payload_lookahead=1)`
from `miworld.data.transition_dataset` against raw `data.npz` and `events.jsonl`.

Outputs a lightweight overlay `.pt` containing `resolved_blk` (compatible with
`train_scripts/train_local_writer.py --clean-block-labels`),
and optionally writes patched per-episode cache `.pt` files into `--out-cache-dir`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time


DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOCAB = Path("checkpoints/assets/block_vocabulary.json")
DEFAULT_DATA_ROOT = Path("data")


def _repair_one(job: dict) -> dict:
    import numpy as np
    import torch

    torch.set_num_threads(1)
    source_root = str(job["source_root"])
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    from miworld.data.fill_dataset import BlockVocabulary
    from miworld.data.transition_dataset import VOXEL_COUNT, aligned_events, build_write_labels

    ep_rel = job["episode"]
    cache_path = Path(job["cache"])
    obj = torch.load(cache_path, map_location="cpu", weights_only=True)
    samples = obj["samples"]

    # Fast check: skip opening data.npz if no window has an unresolved block edit.
    unresolved_indices = []
    for idx, s in enumerate(samples):
        t = s["targets"]
        addr = t["address"]
        aval = t["address_valid"].bool()
        bval = t["block_valid"].bool()
        if bool((aval & (addr >= 0) & (addr < VOXEL_COUNT) & ~bval).any()):
            unresolved_indices.append(idx)

    if not unresolved_indices:
        return {"episode": ep_rel, "checked": 0, "resolved": {}, "still_unresolved": 0, "patched": False}

    ep_dir = Path(job["data_root"]) / ep_rel
    manifest = json.loads((ep_dir / "manifest.json").read_text())
    with np.load(ep_dir / manifest.get("training_data_file", "data.npz"), allow_pickle=False) as d:
        raw = d["obs_voxel_mt"]
        centers = d["obs_voxel_center"]
        health = d["player_health"]
        n = len(d["action_continuous"])
    events = [
        json.loads(line)
        for line in (ep_dir / manifest.get("event_file", "events.jsonl")).read_text().splitlines()
        if line.strip()
    ]
    by_step = aligned_events(events, n)
    vocab = BlockVocabulary.load(job["vocabulary"])
    a = int(manifest["num_agents"])
    agents = [f"agent{i}" for i in range(a)]
    timesteps = int(obj.get("timesteps", 8))

    resolved = {}
    checked = 0
    still_unresolved = 0
    stats = Counter()
    modified = False

    for idx in unresolved_indices:
        s = samples[idx]
        t = s["targets"]
        st = int(s["metadata"]["start"])
        anchors = np.asarray(s["metadata"]["anchors"], dtype=np.int64)
        labels, counts = build_write_labels(
            by_step,
            st,
            agents,
            anchors,
            health,
            raw,
            centers,
            vocab,
            strict_block_payload=True,
            timesteps=timesteps,
            block_payload_lookahead=int(job["lookahead"]),
        )
        stats.update(counts)

        addr = t["address"]
        aval = t["address_valid"].bool()
        bval = t["block_valid"].bool()
        mask = aval & (addr >= 0) & (addr < VOXEL_COUNT) & ~bval
        for k, slot in mask.nonzero(as_tuple=False).tolist():
            checked += 1
            if bool(labels["block_valid"][k, slot]):
                cls_id = int(labels["block"][k, slot])
                resolved[(ep_rel, st, int(k), int(slot))] = cls_id
                if job["out_cache_dir"] is not None:
                    t["block"] = t["block"].clone()
                    t["block_valid"] = t["block_valid"].clone()
                    t["block"][k, slot] = cls_id
                    t["block_valid"][k, slot] = True
                    modified = True
            else:
                still_unresolved += 1

    patched_path = None
    if modified and job["out_cache_dir"] is not None:
        out_dir = Path(job["out_cache_dir"]) / job["split"]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / cache_path.name
        tmp = out_file.with_name(out_file.name + f".{os.getpid()}.tmp")
        torch.save(obj, tmp)
        os.replace(tmp, out_file)
        patched_path = str(out_file.resolve())

    return {
        "episode": ep_rel,
        "checked": checked,
        "resolved": resolved,
        "still_unresolved": still_unresolved,
        "stats": dict(stats),
        "patched": patched_path is not None,
        "patched_path": patched_path,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--out-overlay", type=Path, required=True, help="Output .pt containing resolved_blk dict")
    ap.add_argument("--splits", type=str, default="train,val_id", help="Comma-separated splits in catalog")
    ap.add_argument("--data-root", type=Path, default=None, help="Raw episode root (defaults to catalog data_root)")
    ap.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    ap.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--out-cache-dir", type=Path, default=None, help="Optional directory to write patched .pt caches")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    import torch

    t0 = time.time()
    cat = torch.load(args.catalog, map_location="cpu", weights_only=False)
    data_root = args.data_root or Path(cat.get("data_root", DEFAULT_DATA_ROOT))
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    jobs = []
    for sp in splits:
        if sp not in cat or not isinstance(cat[sp], dict) or "entries" not in cat[sp]:
            continue
        for e in cat[sp]["entries"]:
            jobs.append(
                {
                    "split": sp,
                    "episode": e["episode"],
                    "cache": e["cache"],
                    "data_root": str(data_root),
                    "source_root": str(args.source_root),
                    "vocabulary": str(args.vocabulary),
                    "lookahead": int(args.lookahead),
                    "out_cache_dir": str(args.out_cache_dir) if args.out_cache_dir else None,
                }
            )

    resolved_blk = {}
    totals = Counter()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_repair_one, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            totals["episodes_scanned"] += 1
            if r["checked"] > 0:
                totals["episodes_with_unresolved"] += 1
            totals["edits_checked"] += r["checked"]
            totals["edits_resolved"] += len(r["resolved"])
            totals["edits_still_unresolved"] += r["still_unresolved"]
            if r["patched"]:
                totals["caches_patched"] += 1
            resolved_blk.update(r["resolved"])

    summary = {
        "catalog": str(args.catalog.resolve()),
        "splits": splits,
        "lookahead": int(args.lookahead),
        "elapsed_s": round(time.time() - t0, 2),
        **dict(totals),
    }
    args.out_overlay.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_overlay.with_name(args.out_overlay.name + f".{os.getpid()}.tmp")
    torch.save({"resolved_blk": resolved_blk, "summary": summary}, tmp)
    os.replace(tmp, args.out_overlay)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
