from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ..scenario.eval_suites import ALL_EVAL_BRANCHES, ALL_EVAL_SUITES


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def summarize_eval_run(root: Path) -> dict:
    episodes = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        episode = manifest_path.parent
        manifest = _read(manifest_path)
        branch = manifest.get("eval_branch")
        if branch not in ALL_EVAL_BRANCHES:
            continue
        validation = _read(episode / "validation.json")
        events = [json.loads(line) for line in (episode / "events.jsonl").read_text().splitlines()
                  if line.strip()]
        edits = [event for event in events if event.get("event") in {"block_dug", "block_placed"}]
        combat_event = ("damage" if manifest.get("event_schema_version") ==
                        "miworld-events-v3" else "attack")
        attacks = [event for event in events if event.get("event") == combat_event]
        episodes.append({
            "path": str(episode), "suite": manifest.get("eval_suite"), "branch": branch,
            "root_group_id": manifest.get("root_group_id"),
            "valid": bool(validation.get("valid")),
            "edit_counts_by_actor": dict(Counter(event.get("actor") for event in edits)),
            "attack_pairs": sorted({f"{event.get('source')}->{event.get('target')}"
                                    for event in attacks}),
            "world_replay_valid": bool(validation.get("world_replay_valid")),
            "errors": validation.get("errors") or [],
        })
    groups = defaultdict(list)
    for episode in episodes:
        # Direct canaries have no registered root id; keep each one separate
        # instead of accidentally treating every ad-hoc branch as a paired
        # root. Generated eval plans always provide the real shared id.
        group_id = episode["root_group_id"] or episode["path"]
        groups[(episode["suite"], group_id)].append(episode)
    paired = []
    for (suite, root_group), values in sorted(groups.items()):
        observed = {value["branch"] for value in values}
        expected = set(ALL_EVAL_SUITES[suite])
        paired.append({
            "suite": suite, "root_group_id": root_group,
            "complete": observed == expected and all(value["valid"] for value in values),
            "observed_branches": sorted(observed), "missing_branches": sorted(expected - observed),
        })
    return {
        "schema_version": "miworld-controlled-eval-report-v1",
        "episodes": len(episodes), "accepted": sum(item["valid"] for item in episodes),
        "paired_roots": len(paired), "complete_paired_roots": sum(item["complete"] for item in paired),
        "per_suite": {suite: {
            "episodes": sum(item["suite"] == suite for item in episodes),
            "accepted": sum(item["suite"] == suite and item["valid"] for item in episodes),
        } for suite in ALL_EVAL_SUITES},
        "paired_root_results": paired, "episode_results": episodes,
    }


def write_eval_report(root: Path, output: Path) -> dict:
    report = summarize_eval_run(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report
