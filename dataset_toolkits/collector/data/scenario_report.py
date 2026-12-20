from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..scenario.plans import read_scenario_plan


def summarize_scenario_run(
    root: Path, plan_path: Path, *, review_per_scenario: int = 8,
) -> tuple[dict, list[dict]]:
    plan = read_scenario_plan(plan_path)
    by_index = {int(entry["episode_index"]): entry for entry in plan}
    records = {}
    for ledger in sorted(root.glob(f"{plan_path.stem}_results*.jsonl")):
        for line in ledger.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                records[int(record["episode_index"])] = record
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    per_scenario = {}
    per_episode_type = {}
    per_compatibility_cell = {}
    review = []
    for scenario_id in sorted({entry["scenario_id"] for entry in plan}):
        indices = [index for index, entry in by_index.items() if entry["scenario_id"] == scenario_id]
        attempted = [records[index] for index in indices if index in records]
        accepted = [record for record in attempted
                    if record.get("success") and record.get("validation", {}).get("usable")]
        failed = [record for record in attempted if record not in accepted]
        worker_seconds = sum(float(record.get("wall_seconds") or 0) for record in attempted)
        reasons = Counter(str(record.get("error") or "validation_rejected") for record in failed)
        per_scenario[scenario_id] = {
            "planned": len(indices), "attempted": len(attempted), "accepted": len(accepted),
            "failed": len(failed), "pending": len(indices) - len(attempted),
            "acceptance_rate": len(accepted) / len(attempted) if attempted else None,
            "accepted_per_worker_hour": len(accepted) * 3600 / worker_seconds if worker_seconds else None,
            "mean_steps": (sum(int(record.get("steps") or 0) for record in accepted) / len(accepted)
                           if accepted else None),
            "block_events": sum(int(record.get("block_events") or 0) for record in accepted),
            "attack_events": sum(int(record.get("attack_events") or 0) for record in accepted),
            "attack_attempts": sum(int(record.get("attack_attempts") or 0) for record in accepted),
            "failure_reasons": dict(reasons),
        }
        grouped_accepted = {}
        for record in sorted(accepted, key=lambda value: int(value["episode_index"])):
            planned = by_index[int(record["episode_index"])]
            grouped_accepted.setdefault(str(planned.get("episode_type") or "legacy"), []).append(record)
        selected_review = []
        while len(selected_review) < review_per_scenario and any(grouped_accepted.values()):
            for episode_type in sorted(grouped_accepted):
                if grouped_accepted[episode_type] and len(selected_review) < review_per_scenario:
                    selected_review.append(grouped_accepted[episode_type].pop(0))
        for record in selected_review:
            planned = by_index[int(record["episode_index"])]
            review.append({
                "episode_index": record["episode_index"], "scenario_id": scenario_id,
                "episode_type": planned.get("episode_type"),
                "output_dir": record["output_dir"], "review_status": "pending",
                "checks": {"visual_quality": None, "behavior_quality": None,
                           "sync_quality": None, "scene_diversity": None},
                "notes": "",
            })
    for episode_type in sorted({str(entry.get("episode_type") or "legacy") for entry in plan}):
        indices = [index for index, entry in by_index.items()
                   if str(entry.get("episode_type") or "legacy") == episode_type]
        attempted = [records[index] for index in indices if index in records]
        accepted = [record for record in attempted
                    if record.get("success") and record.get("validation", {}).get("usable")]
        per_episode_type[episode_type] = {
            "planned": len(indices), "attempted": len(attempted),
            "accepted": len(accepted), "failed": len(attempted) - len(accepted),
            "pending": len(indices) - len(attempted),
        }
    cells = sorted({
        (str(entry["scenario_id"]), str(entry.get("episode_type") or "legacy"))
        for entry in plan
    })
    for scenario_id, episode_type in cells:
        indices = [
            index for index, entry in by_index.items()
            if str(entry["scenario_id"]) == scenario_id
            and str(entry.get("episode_type") or "legacy") == episode_type
        ]
        attempted = [records[index] for index in indices if index in records]
        accepted = [record for record in attempted
                    if record.get("success") and record.get("validation", {}).get("usable")]
        failed = [record for record in attempted if record not in accepted]
        worker_seconds = sum(float(record.get("wall_seconds") or 0) for record in attempted)
        reasons = Counter(str(record.get("error") or "validation_rejected") for record in failed)
        per_compatibility_cell[f"{scenario_id}/{episode_type}"] = {
            "scenario_id": scenario_id,
            "episode_type": episode_type,
            "planned": len(indices),
            "attempted": len(attempted),
            "accepted": len(accepted),
            "failed": len(failed),
            "pending": len(indices) - len(attempted),
            "acceptance_rate": len(accepted) / len(attempted) if attempted else None,
            "accepted_per_worker_hour": (
                len(accepted) * 3600 / worker_seconds if worker_seconds else None
            ),
            "mean_steps": (
                sum(int(record.get("steps") or 0) for record in accepted) / len(accepted)
                if accepted else None
            ),
            "failure_reasons": dict(reasons),
        }
    totals = Counter()
    for value in per_scenario.values():
        for key in ("planned", "attempted", "accepted", "failed", "pending"):
            totals[key] += value[key]
    report = {
        "schema_version": "miworld-scenario-run-report-v1",
        "plan": str(plan_path), "root": str(root), "totals": dict(totals),
        "per_scenario": per_scenario,
        "per_episode_type": per_episode_type,
        "per_compatibility_cell": per_compatibility_cell,
        "compatibility_cell_shortfalls": {
            key: max(0, int(value["planned"]) - int(value["accepted"]))
            for key, value in per_compatibility_cell.items()
            if int(value["accepted"]) < int(value["planned"])
        },
        "review_queue_size": len(review),
    }
    return report, review


def write_scenario_report(
    root: Path, plan_path: Path, output: Path, review_output: Path,
    *, review_per_scenario: int = 8,
) -> dict:
    report, review = summarize_scenario_run(
        root, plan_path, review_per_scenario=review_per_scenario)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_output.parent.mkdir(parents=True, exist_ok=True)
    with review_output.open("w", encoding="utf-8") as handle:
        for record in review:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return report
