from __future__ import annotations

import json
from pathlib import Path


def build_segments(episode: Path, task: dict, fps: float, context_before: int = 8, context_after: int = 4) -> int:
    trajectory_path = episode / "trajectory.jsonl"
    rows = [json.loads(line) for line in trajectory_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return 0
    segments = [{
        "segment_id": "episode",
        "kind": "task",
        "task_id": task["task_id"],
        "task_text": task["task_text"],
        "family": task["family"],
        "operation": task["operation"],
        "start_frame": 0,
        "end_frame": len(rows) - 1,
        "start_seconds": 0.0,
        "end_seconds": len(rows) / fps,
        "video_file": "rgb_h264.mp4",
    }]
    component_starts = {component["component_id"]: 0 for component in task.get("components", [])[:1]}
    component_ends = {}
    event_index = 0
    for index, row in enumerate(rows):
        before_component = (row.get("component_before") or {}).get("component_id")
        after_component = (row.get("component_after") or {}).get("component_id")
        if before_component and before_component != after_component:
            component_ends[before_component] = index
            if after_component:
                component_starts.setdefault(after_component, index)
        before = row.get("remaining_before")
        after = row.get("remaining_after")
        if before is None or after is None or after >= before:
            continue
        for _ in range(max(1, int(round(before - after)))):
            start = max(0, index - context_before)
            end = min(len(rows) - 1, index + context_after)
            segments.append({
                "segment_id": f"block_event_{event_index:04d}",
                "kind": "block_event",
                "task_id": task["task_id"],
                "task_text": task["task_text"],
                "family": task["family"],
                "operation": task["operation"],
                "event_frame": index,
                "start_frame": start,
                "end_frame": end,
                "start_seconds": start / fps,
                "end_seconds": (end + 1) / fps,
                "video_file": "rgb_h264.mp4",
            })
            event_index += 1
    for component in task.get("components", []):
        component_id = component["component_id"]
        if component_id not in component_ends:
            continue
        start = component_starts.get(component_id, 0)
        end = component_ends[component_id]
        segments.append({
            "segment_id": f"component_{component_id}",
            "kind": "component_event",
            "task_id": task["task_id"],
            "task_text": component["component_text"],
            "parent_task_text": task["task_text"],
            "component_id": component_id,
            "family": task["family"],
            "operation": component.get("operation") or task["operation"],
            "start_frame": start,
            "end_frame": end,
            "start_seconds": start / fps,
            "end_seconds": (end + 1) / fps,
            "video_file": "rgb_h264.mp4",
        })
    with (episode / "segments.jsonl").open("w", encoding="utf-8") as handle:
        for segment in segments:
            handle.write(json.dumps(segment, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(segments)
