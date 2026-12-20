#!/usr/bin/env python3
"""Build full MIWORLD-v1.0 multi-bucket (16/8/4/2-block) M2 cache + catalog_v5_miworld_v1.pt."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def atomic_json(path: Path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def best_contiguous_power2_run(samples, allowed_blocks=(16, 8, 4, 2), timesteps=8):
    if not samples:
        return [], 0
    order = sorted(range(len(samples)), key=lambda i: int(samples[i]["metadata"]["start"]))
    runs = []
    cur = []
    for i in order:
        start = int(samples[i]["metadata"]["start"])
        if cur and start != int(samples[cur[-1]]["metadata"]["start"]) + timesteps:
            runs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    best = max(runs, key=len)
    for b in allowed_blocks:
        if len(best) >= b:
            if len(best) > b:
                best_slice = best[:b]
                best_edits = sum(int(samples[i]["targets"]["block_valid"].any()) for i in best_slice)
                for off in range(1, len(best) - b + 1):
                    sl = best[off:off + b]
                    ed = sum(int(samples[i]["targets"]["block_valid"].any()) for i in sl)
                    if ed > best_edits:
                        best_edits = ed
                        best_slice = sl
                chosen = best_slice
            else:
                chosen = best[:b]
            return [samples[i] for i in chosen], b
    return [], 0


def _cache_filename(ep_idx: int, rel_path: str) -> str:
    rel_norm = Path(rel_path).as_posix()
    rel_tag = hashlib.sha256(rel_norm.encode("utf-8")).hexdigest()[:12]
    return f"{int(ep_idx):06d}_{rel_tag}.pt"


def _saved_cache_matches(saved: dict, episode: Path, rel_path: str) -> bool:
    if not isinstance(saved, dict) or "samples" not in saved:
        return False
    if saved.get("transition_cache_revision") != 4:
        return False
    rel_norm = Path(rel_path).as_posix()
    saved_rel = saved.get("source_episode_rel")
    if saved_rel is not None and Path(str(saved_rel)).as_posix() != rel_norm:
        return False
    saved_src = saved.get("source_episode")
    if not saved_src:
        return False
    try:
        return Path(str(saved_src)).resolve() == episode.resolve()
    except Exception:
        return str(saved_src) == str(episode)


def build_one(job):
    import torch

    torch.set_num_threads(1)
    from miworld.data.fill_dataset import BlockVocabulary
    from miworld.data.transition_dataset import VOXEL_COUNT, episode_windows

    split = job["split"]
    ep_idx = int(job["episode_index"])
    ep_rel = Path(job["rel_path"]).as_posix()
    episode = Path(job["data_root"]) / ep_rel
    cache_dir = Path(job["cache_root"]) / split
    output = cache_dir / _cache_filename(ep_idx, ep_rel)
    legacy_output = cache_dir / f"{ep_idx:06d}.pt"
    base = {
        "split": split,
        "episode_index": ep_idx,
        "path": ep_rel,
        "category": job["category"],
        "activity": job["activity"],
        "task_group": job["task_group"],
    }
    try:
        samples = None
        used_cache = output
        for candidate in (output, legacy_output):
            if candidate.is_file():
                try:
                    saved = torch.load(candidate, map_location="cpu", weights_only=True)
                except Exception:
                    saved = None
                if saved is not None and _saved_cache_matches(saved, episode, ep_rel):
                    samples = saved["samples"]
                    used_cache = candidate
                    break
        if samples is not None:
            blocks = len(samples)
        else:
            manifest_path = episode / "manifest.json"
            metadata_path = episode / "training_metadata.json"
            if not manifest_path.is_file() or not metadata_path.is_file() or not (episode / "data.npz").is_file():
                return {**base, "ok": False, "reason": "missing_episode_artifact"}
            manifest = json.loads(manifest_path.read_text())
            metadata = json.loads(metadata_path.read_text())
            items = dict(job["items"])
            episode_items = set(metadata.get("item_vocabulary", {}))
            episode_items.update(manifest.get("hotbar_palette", []))
            for weapon in (manifest.get("agent_weapons") or {}).values():
                if isinstance(weapon, dict) and weapon.get("weapon_item"):
                    episode_items.add(weapon["weapon_item"])
            for name in sorted(episode_items - set(items)):
                items[name] = int(job["oov_id"])

            vocabulary = BlockVocabulary.load(job["vocabulary"])
            raw_samples, audit = episode_windows(
                episode,
                vocabulary,
                items,
                windows_per_episode=None,
                split=split,
                stride=8,
                strict_block_payload=True,
                timesteps=8,
            )
            samples, blocks = best_contiguous_power2_run(raw_samples, allowed_blocks=(16, 8, 4, 2), timesteps=8)
            if blocks == 0:
                return {**base, "ok": False, "reason": "fewer_than_2_contiguous_blocks", "raw_windows": len(raw_samples)}

            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_name(output.name + f".{os.getpid()}.tmp")
            torch.save(
                {
                    "samples": samples,
                    "transition_cache_revision": 4,
                    "timesteps": 8,
                    "items": items,
                    "audit": dict(audit),
                    "purpose": "MIWORLD-v1.0 full multi-bucket M2 v5 cache",
                    "source_episode": str(episode.resolve()),
                    "source_episode_rel": ep_rel,
                    "blocks": blocks,
                    "category": base["category"],
                    "task_group": base["task_group"],
                },
                tmp,
            )
            os.replace(tmp, output)
            used_cache = output

        has_edit = any(bool(s["targets"]["block_valid"].any()) for s in samples)
        has_attack = False
        for s in samples:
            address = s["targets"]["address"]
            valid = s["targets"]["address_valid"].bool()
            agents = s["inputs"]["active"].numel()
            has_attack |= bool((valid & (address >= VOXEL_COUNT) & (address < VOXEL_COUNT + agents)).any())
        known = samples[0]["inputs"].get("voxel_known")
        if known is None:
            fixed_cov = True
        else:
            known_by_actor = known.bool().reshape(known.shape[0], -1).all(-1)
            active_any = torch.stack([s["inputs"]["active"].bool() for s in samples]).any(0)
            fixed_cov = bool((~active_any | known_by_actor).all())

        entry = {
            "episode": ep_rel,
            "cache": str(used_cache.resolve()),
            "indices": list(range(blocks)),
            "start": int(samples[0]["metadata"]["start"]),
            "blocks": int(blocks),
            "has_edit": bool(has_edit),
            "has_attack": bool(has_attack),
            "category": base["category"],
            "activity": base["activity"],
            "task_group": base["task_group"],
            "fixed_world_coverage": fixed_cov,
        }
        return {**base, "ok": True, "blocks": int(blocks), "entry": entry}
    except Exception as exc:
        return {**base, "ok": False, "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(limit=4)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional M2 checkpoint used to infer num_items")
    p.add_argument("--num-items", type=int, default=13, help="Fallback item vocabulary size when --checkpoint is omitted")
    p.add_argument("--items-source", type=Path)
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--output-catalog", type=Path, required=True)
    p.add_argument("--workers", type=int, default=64)
    args = p.parse_args()

    import torch
    if args.items_source:
        items = dict(torch.load(args.items_source, map_location="cpu", weights_only=True)["items"])
    else:
        from miworld.utils.item_vocab import LOCAL_WRITER_ITEMS
        items = dict(LOCAL_WRITER_ITEMS)
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        num_items = int(ckpt["config"]["model"]["num_items"])
    else:
        num_items = int(args.num_items)
    oov_id = min(max(items.values()) + 1, num_items - 1) if max(items.values()) < num_items - 1 else num_items - 1
    print(f"Loaded items ({len(items)}), num_items={num_items}, oov_id={oov_id}", flush=True)

    jobs = []
    has_committed_manifest = (
        (args.data_root / "commits").is_dir()
        and (args.data_root / "units.jsonl").is_file()
        and (args.data_root / "plan.jsonl").is_file()
    )
    if has_committed_manifest:
        # Map committed train + val_id episodes (strictly excluding test_id & eval_v1!)
        dir_map = {}
        for sp in ("train", "val_id"):
            sp_dir = args.data_root / "episodes" / sp
            dir_map[sp] = {int(n.split("_")[0]): n for n in os.listdir(sp_dir) if n[0].isdigit()}

        commit_set = {fn[:-5] for fn in os.listdir(args.data_root / "commits") if fn.endswith(".json")}
        committed_eps = set()
        with (args.data_root / "units.jsonl").open() as f:
            for line in f:
                if not line.strip(): continue
                u = json.loads(line)
                if u["unit_id"] in commit_set:
                    for r in u.get("rows", []):
                        committed_eps.add(int(r["episode_index"]))

        with (args.data_root / "plan.jsonl").open() as f:
            for line in f:
                if not line.strip(): continue
                row = json.loads(line)
                sp = row.get("split")
                if sp not in ("train", "val_id"):
                    continue
                ep_idx = int(row["episode_index"])
                if ep_idx not in committed_eps or ep_idx not in dir_map[sp]:
                    continue
                jobs.append({
                    "split": sp,
                    "episode_index": ep_idx,
                    "rel_path": f"episodes/{sp}/{dir_map[sp][ep_idx]}",
                    "category": str(row.get("category", "unknown")),
                    "activity": str(row.get("activity", "unknown")),
                    "task_group": str(row.get("task_group", "unknown")),
                    "data_root": str(args.data_root),
                    "cache_root": str(args.cache_root),
                    "vocabulary": str(args.vocabulary),
                    "items": items,
                    "oov_id": oov_id,
                })
    else:
        # Direct scan for directories produced by `dataset_toolkits.generate_raw_data collect-scenario-plan`
        seen_ep_dirs = set()
        for sp in ("train", "val_id"):
            for base in (args.data_root / sp, args.data_root / "episodes" / sp):
                if not base.is_dir():
                    continue
                for ep_dir in sorted(base.iterdir()):
                    if not ep_dir.is_dir() or ep_dir.name.startswith("_"):
                        continue
                    resolved_ep = ep_dir.resolve()
                    if resolved_ep in seen_ep_dirs:
                        continue
                    manifest_p = ep_dir / "manifest.json"
                    if not manifest_p.is_file() or not (ep_dir / "data.npz").is_file():
                        continue
                    seen_ep_dirs.add(resolved_ep)
                    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
                    prefix = ep_dir.name.split("_", 1)[0]
                    raw_plan_idx = manifest.get("plan_episode_index")
                    ep_idx = int(raw_plan_idx) if raw_plan_idx is not None else (int(prefix) if prefix.isdigit() else len(jobs))
                    jobs.append({
                        "split": sp,
                        "episode_index": ep_idx,
                        "rel_path": ep_dir.relative_to(args.data_root).as_posix(),
                        "category": str(manifest.get("episode_family", manifest.get("category", "unknown"))),
                        "activity": str(manifest.get("episode_type", "unknown")),
                        "task_group": str(manifest.get("root_group_id", "unknown")),
                        "data_root": str(args.data_root),
                        "cache_root": str(args.cache_root),
                        "vocabulary": str(args.vocabulary),
                        "items": items,
                        "oov_id": oov_id,
                    })

    print(f"Queued {len(jobs):,} committed train+val_id episodes across {args.workers} workers...", flush=True)
    t0 = time.time()
    entries_by_split = {"train": [], "val_id": []}
    episodes_by_split = {"train": {}, "val_id": {}}
    fail_reasons = Counter()
    done = 0

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(build_one, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if res["ok"]:
                sp = res["split"]
                e = res["entry"]
                entries_by_split[sp].append(e)
                episodes_by_split[sp][e["episode"]] = e["cache"]
            else:
                fail_reasons[res.get("reason", "unknown")] += 1
            if done % 2000 == 0 or done == len(jobs):
                dt = time.time() - t0
                ok_cnt = len(entries_by_split["train"]) + len(entries_by_split["val_id"])
                print(f"  progress {done:,}/{len(jobs):,} ok={ok_cnt:,} fail={sum(fail_reasons.values()):,} ({done/max(dt,1e-3):.1f} eps/s, {dt:.0f}s)", flush=True)

    # Sort deterministically for reproducible signatures
    catalog = {
        "schema": "m2-formal-catalog-v5-miworld-v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_root": str(args.data_root),
        "cache_root": str(args.cache_root),
        "rollout_blocks": 16,
        "eval_blocks": 16,
        "allowed_blocks": [2, 4, 8, 16],
    }
    summary = {"splits": {}, "fail_reasons": dict(fail_reasons)}
    for sp in ("train", "val_id"):
        ents = sorted(entries_by_split[sp], key=lambda x: x["episode"])
        sig = hashlib.sha256(json.dumps([(e["episode"], e["blocks"], e["start"]) for e in ents]).encode()).hexdigest()
        catalog[sp] = {
            "entries": ents,
            "episodes": episodes_by_split[sp],
            "signature": sig,
        }
        summary["splits"][sp] = {
            "total_entries": len(ents),
            "by_category": dict(sorted(Counter(e["category"] for e in ents).items())),
            "by_blocks": dict(sorted(Counter(str(e["blocks"]) for e in ents).items())),
            "by_category_blocks": dict(sorted(Counter(f"{e['category']}_b{e['blocks']}" for e in ents).items())),
            "with_edits": sum(1 for e in ents if e["has_edit"]),
            "with_attacks": sum(1 for e in ents if e["has_attack"]),
            "signature": sig,
        }

    tmp = args.output_catalog.with_name(args.output_catalog.name + ".tmp")
    torch.save(catalog, tmp)
    os.replace(tmp, args.output_catalog)
    summary["catalog_sha256"] = sha256(args.output_catalog)
    atomic_json(args.output_catalog.with_suffix(".summary.json"), summary)
    print("CATALOG_DONE " + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
