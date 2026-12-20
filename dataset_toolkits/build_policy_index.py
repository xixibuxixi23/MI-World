#!/usr/bin/env python3
"""Build causal short-window dense general M3-policy index for MIWORLD-v1.0."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import random
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from miworld.utils.policy_schema import FAMILY_PROFILES, FAMILY_TO_ID, PROFILE_TO_ID

DEFAULT_CATEGORIES = ["core", "auxiliary", "freeplay", "movement", "combat"]
AGENT_KIND_DEFAULT_ROUTE = {
    "human_like": ("language_builder", "language_builder"),
    "npc_villager": ("villager", "villager_peaceful"),
    "npc_zombie": ("combat", "zombie_melee"),
    "npc_skeleton": ("combat", "skeleton_swordsman"),
}
PROFILE_TO_FAMILY_NAME = {
    profile_name: family_name
    for family_name, family_id in FAMILY_TO_ID.items()
    for profile_name, profile_id in PROFILE_TO_ID.items()
    if profile_id in FAMILY_PROFILES[family_id]
}
CAT_TARGET_WEIGHTS = {
    "core": 0.40,
    "auxiliary": 0.12,
    "freeplay": 0.16,
    "movement": 0.16,
    "combat": 0.16,
}


def canonical_text(value: str) -> str:
    return " ".join(str(value or "").strip().split())


def resolve_agent_route(manifest: dict, agent_name: str) -> tuple[str, str]:
    """Resolve (family, profile) for an episode resident from behavior_routes / agent_kinds."""
    routes = manifest.get("behavior_routes") or {}
    route = routes.get(agent_name) or {}
    prof = str(route.get("profile") or "").strip()
    fam = str(route.get("family") or "").strip()
    if prof in PROFILE_TO_ID:
        resolved_fam = fam if (fam in FAMILY_TO_ID and PROFILE_TO_ID[prof] in FAMILY_PROFILES[FAMILY_TO_ID[fam]]) else PROFILE_TO_FAMILY_NAME[prof]
        return resolved_fam, prof
    kind = str((manifest.get("agent_kinds") or {}).get(agent_name, "human_like")).strip()
    return AGENT_KIND_DEFAULT_ROUTE.get(kind, ("language_builder", "language_builder"))


def _select_train_mask(data, family: str) -> tuple[np.ndarray, str] | tuple[None, None]:
    candidates = (
        ("general_policy_train_mask", "language_policy_train_mask", "policy_train_mask")
        if family == "language_builder"
        else ("npc_policy_train_mask", "native_npc_policy_train_mask", "general_policy_train_mask", "policy_train_mask")
    )
    for key in candidates:
        if key in data:
            return np.asarray(data[key], bool), key
    return None, None


def process_episode(job):
    row, dataset_root, context_frames, horizons, dense_stride, dense_warmup, pad_left = job
    ep_rel = row["path"]
    ep_dir = Path(dataset_root) / ep_rel
    manifest_p = ep_dir / "manifest.json"
    npz_p = ep_dir / "data.npz"
    if not manifest_p.is_file() or not npz_p.is_file():
        return []
    manifest = json.loads(manifest_p.read_text())
    gen_texts = manifest.get("general_task_texts") or manifest.get("agent_task_texts") or {}
    num_agents = int(manifest["num_agents"])
    cat = row["category"]

    records = []
    with np.load(npz_p, allow_pickle=False) as data:
        actions = data["action_continuous"]
        t_actions = int(actions.shape[0])
        frames = int(data["player_health"].shape[0])
        if t_actions < 4 or frames < 5:
            return []
        health = np.asarray(data["player_health"])
        health_valid = np.asarray(data["player_health_valid"], bool)
        terminal = np.asarray(data["termination_flag"], bool)
        if terminal.ndim > 1:
            terminal = terminal.any(axis=tuple(range(1, terminal.ndim)))

        window_span = len(np.arange(dense_warmup, context_frames - horizons + 1, dense_stride)) * dense_stride
        anchors_rel = np.arange(dense_warmup, context_frames - horizons + 1, dense_stride)

        task_spec = manifest.get("task_spec") if isinstance(manifest.get("task_spec"), dict) else {}
        simple_family = manifest.get("simple_task_family") or task_spec.get("family")
        simple_material = manifest.get("simple_task_material") or task_spec.get("material")
        simple_dimensions = manifest.get("simple_task_dimensions") or task_spec.get("dimensions")

        for agent in range(num_agents):
            aname = f"agent{agent}"
            family, profile = resolve_agent_route(manifest, aname)
            gmask, mask_key = _select_train_mask(data, family)
            if gmask is None or mask_key is None:
                continue
            personal_text = canonical_text(gen_texts.get(aname, "")) if family == "language_builder" else ""
            if family == "language_builder" and not personal_text:
                continue
            trainable = gmask[:, agent]
            if not trainable.any():
                continue

            alive = health_valid[:, agent] & (health[:, agent] > 0)
            win_specs = [(0, pad_left)]
            next_real_anchor = window_span
            while next_real_anchor < t_actions:
                c_start = next_real_anchor - dense_warmup
                if c_start >= 0:
                    win_specs.append((c_start, 0))
                next_real_anchor += window_span

            # For long freeplay/movement episodes, cap at 4 evenly spaced windows per agent so index stays compact & balanced
            if cat in ("freeplay", "movement") and len(win_specs) > 4:
                idxs = np.linspace(0, len(win_specs) - 1, 4).round().astype(int)
                win_specs = [win_specs[int(i)] for i in sorted(set(idxs.tolist()))]

            edit_frames = np.flatnonzero((actions[:, agent, 8] > 0.5) | (actions[:, agent, 9] > 0.5))
            last_edit = int(edit_frames[-1]) if len(edit_frames) else -1

            for c_start, p_left in win_specs:
                eff_start = c_start - p_left
                valid_targets = 0
                has_edit = False
                first_valid_real_anchor = None
                for rel in anchors_rel:
                    a = eff_start + int(rel)
                    if a < 0 or a >= t_actions:
                        continue
                    avail = min(horizons, t_actions - a)
                    v = trainable[a:a + avail].copy()
                    v &= ~terminal[a:a + avail]
                    v &= alive[a:a + avail] & alive[a + 1:a + avail + 1]
                    hist_lo = max(0, a - 7)
                    v &= alive[hist_lo:a + 1].all()
                    if a > hist_lo:
                        v &= ~terminal[hist_lo:a].any()
                    v = np.logical_and.accumulate(v)
                    n_v = int(v.sum())
                    if n_v > 0:
                        valid_targets += n_v
                        if first_valid_real_anchor is None:
                            first_valid_real_anchor = a
                        act_slice = actions[a:a + avail, agent][v]
                        if np.any(act_slice[:, 8] > 0.5) or np.any(act_slice[:, 9] > 0.5):
                            has_edit = True

                if valid_targets == 0:
                    continue
                if cat in ("core", "auxiliary") and last_edit >= 0 and first_valid_real_anchor is not None:
                    if first_valid_real_anchor > last_edit + 24:
                        continue

                priority = "edit" if has_edit else "ordinary"
                rec = {
                    "episode_id": f"{row['split']}_{row['episode_index']:06d}",
                    "episode_index": int(row["episode_index"]),
                    "episode_path": ep_rel,
                    "split": row["split"],
                    "category": cat,
                    "task_group": row.get("task_group", ""),
                    "division_mode": manifest.get("division_mode", "unknown"),
                    "num_agents": num_agents,
                    "agent_slot": agent,
                    "family": family,
                    "profile": profile,
                    "train_mask_key": mask_key,
                    "context_start": int(c_start),
                    "pad_left": int(p_left),
                    "allow_short_pad": True,
                    "anchor": int(first_valid_real_anchor),
                    "dense_valid_targets": int(valid_targets),
                    "priority": priority,
                    "task_text": personal_text,
                    "shared_task_text": personal_text,
                    "current_task_text": personal_text,
                    "current_text_schema": "component_observation_v1",
                    "current_text_timeline": [{"observation_frame": 0, "text": personal_text}],
                }
                if simple_family:
                    rec["simple_task_family"] = str(simple_family)
                if simple_material:
                    rec["simple_task_material"] = str(simple_material)
                if isinstance(simple_dimensions, list) and len(simple_dimensions) == 3:
                    rec["simple_task_dimensions"] = [int(v) for v in simple_dimensions]
                records.append(rec)
    return records


def assign_weights(records: list[dict], is_train: bool, categories: list[str]) -> None:
    if not is_train:
        for r in records:
            r["sample_weight"] = 1.0
        return
    # Compute unnormalized per-category raw weights (1.5x edit boost inside core/aux)
    cat_raw_sum = collections.Counter()
    raw_ws = []
    for r in records:
        w = 1.5 if (r["category"] in ("core", "auxiliary") and r["priority"] == "edit") else 1.0
        raw_ws.append(w)
        cat_raw_sum[r["category"]] += w
    present_cats = [c for c in categories if cat_raw_sum[c] > 0]
    weight_total = sum(CAT_TARGET_WEIGHTS.get(c, 1.0) for c in present_cats) or 1.0
    scale = float(len(records))
    for r, w in zip(records, raw_ws):
        c = r["category"]
        cat_share = CAT_TARGET_WEIGHTS.get(c, 1.0) / weight_total
        r["sample_weight"] = round(scale * cat_share * (w / max(1e-9, cat_raw_sum[c])), 6)


def write_text_catalog(texts: set[str], out_path: Path):
    ordered = [""] + sorted(t for t in texts if t)
    payload = {
        "schema_version": "miworld-policy-text-v1",
        "encoder": {
            "name": "google/t5-v1_1-base",
            "max_length": 64,
            "status": "pending",
            "cache_file": "text_cache.safetensors",
            "hidden_size": 768,
        },
        "texts": [
            {
                "text_id": idx,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text": text,
            }
            for idx, text in enumerate(ordered)
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return len(ordered)


def _resolve_dataset_root(vman: dict, override: Path | None) -> str:
    if override is not None:
        return str(override)
    if "dataset_root" in vman and vman["dataset_root"]:
        return str(vman["dataset_root"])
    roots = vman.get("dataset_roots")
    if isinstance(roots, dict) and roots:
        if "v1_50k" in roots:
            return str(roots["v1_50k"])
        return str(next(iter(roots.values())))
    raise KeyError("Visual manifest must define 'dataset_root' or 'dataset_roots' (or pass --dataset-root)")


def _infer_category(row: dict, ep_p: Path, allowed: set[str]) -> str | None:
    explicit = row.get("category")
    if explicit in allowed:
        return str(explicit)
    manifest_p = ep_p / "manifest.json"
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text())
            m_cat = m.get("category")
            if m_cat in allowed:
                return str(m_cat)
            ep_type = str(m.get("episode_type") or "")
            scenario = str(m.get("scenario_id") or "")
            if ep_type in ("pve", "pvp") or scenario in ("S08", "S09", "S10"):
                if "combat" in allowed:
                    return "combat"
        except Exception:
            pass
    for c in allowed:
        if f"_V2_{c}_" in ep_p.name or f"_{c}_" in ep_p.name:
            return c
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode-index", type=Path, required=True)
    p.add_argument("--visual-manifest", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, default=None, help="Optional base dataset root overriding manifest")
    p.add_argument(
        "--categories",
        type=str,
        default=",".join(DEFAULT_CATEGORIES),
        help="Comma-separated categories to include (default: core,auxiliary,freeplay,movement,combat)",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args()

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    allowed_cats = set(categories)
    vman = json.loads(args.visual_manifest.read_text())
    dataset_root = _resolve_dataset_root(vman, args.dataset_root)
    dataset_root_p = Path(dataset_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ep_idx_v1 = json.loads(args.episode_index.read_text())
    val_rows = []
    for i_row, r in enumerate(ep_idx_v1["splits"]["val_id"]):
        ep_p = Path(r["path"])
        try:
            rel = str(ep_p.relative_to(dataset_root_p))
        except ValueError:
            rel = str(ep_p)
        cat = _infer_category(r, ep_p, allowed_cats)
        if cat is None:
            continue
        ep_prefix = ep_p.name.split("_")[0]
        ep_index = int(r["episode_index"]) if "episode_index" in r else (int(ep_prefix) if ep_prefix.isdigit() else i_row)
        val_rows.append({
            "episode_index": ep_index,
            "path": rel,
            "category": cat,
            "task_group": r.get("task_group", ""),
            "split": "val_id",
        })
    train_rows = []
    for c in categories:
        train_rows.extend(vman.get("train", {}).get(c, []))

    all_texts = set()
    summary = {
        "schema": "m3-policy-miworld-v1-general-v1",
        "dataset_root": dataset_root,
        "categories": categories,
        "category_target_weights": {c: CAT_TARGET_WEIGHTS.get(c, 1.0) for c in categories},
        "context_frames": 65,
        "horizons": 16,
        "dense_stride": 8,
        "dense_warmup": 8,
        "pad_left": 8,
        "splits": {},
    }

    for split_name, rows in [("train", train_rows), ("val_id", val_rows)]:
        jobs = [(r, dataset_root, 65, 16, 8, 8, 8) for r in rows]
        print(f"Processing {split_name}: {len(jobs)} episodes with {args.workers} workers...", flush=True)
        records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for chunk in ex.map(process_episode, jobs):
                records.extend(chunk)

        if split_name == "val_id":
            # Interleave deterministically across categories so val-batches covers all categories evenly
            rng = random.Random(20261201)
            by_cat = {c: [r for r in records if r["category"] == c] for c in categories}
            for c in categories:
                rng.shuffle(by_cat[c])
            interleaved = []
            idx = 0
            while len(interleaved) < len(records):
                progressed = False
                for c in categories:
                    if idx < len(by_cat[c]):
                        interleaved.append(by_cat[c][idx])
                        progressed = True
                if not progressed:
                    break
                idx += 1
            records = interleaved

        assign_weights(records, is_train=(split_name == "train"), categories=categories)
        for r in records:
            all_texts.add(r["shared_task_text"])

        out_jsonl = args.output_dir / f"{split_name}.jsonl"
        with out_jsonl.open("w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary["splits"][split_name] = {
            "episodes_scanned": len(rows),
            "unique_episodes": len({r["episode_index"] for r in records}),
            "windows": len(records),
            "by_category": dict(collections.Counter(r["category"] for r in records)),
            "by_family": dict(collections.Counter(r["family"] for r in records)),
            "by_profile": dict(collections.Counter(r["profile"] for r in records)),
            "by_priority": dict(collections.Counter(r["priority"] for r in records)),
            "weight_share_by_category": {
                c: round(sum(r["sample_weight"] for r in records if r["category"] == c) / max(1e-9, sum(r["sample_weight"] for r in records)), 4)
                for c in categories
            },
        }
        print(f"  {split_name}: {json.dumps(summary['splits'][split_name])}", flush=True)

    n_texts = write_text_catalog(all_texts, args.output_dir / "text_catalog.json")
    summary["unique_texts"] = n_texts
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"WROTE catalog ({n_texts} unique texts) & summary -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
