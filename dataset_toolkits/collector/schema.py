from __future__ import annotations

import json
from pathlib import Path


SCHEMA_VERSION = "miworld-task-events-v1"


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def validate_episode(path: Path) -> dict:
    manifest = read_json(path / "manifest.json")
    summary = read_json(path / "summary.json")
    errors = []
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported or missing schema_version")
    trajectory_path = path / manifest.get("trajectory_file", "trajectory.jsonl")
    event_path = path / manifest.get("event_file", "events.jsonl")
    segment_path = path / manifest.get("segment_file", "segments.jsonl")
    trajectory = [json.loads(line) for line in trajectory_path.read_text(encoding="utf-8").splitlines() if line.strip()] if trajectory_path.exists() else []
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines() if line.strip()] if event_path.exists() else []
    segments = [json.loads(line) for line in segment_path.read_text(encoding="utf-8").splitlines() if line.strip()] if segment_path.exists() else []
    if not trajectory:
        errors.append("trajectory is empty")
    if not events:
        errors.append("events are empty")
    if manifest.get("segment_file") and not segments:
        errors.append("segments are empty")
    training_path = path / manifest.get("training_data_file", "data.npz")
    training_metadata_path = path / manifest.get(
        "training_metadata_file", "training_metadata.json")
    if manifest.get("training_schema_version"):
        if not training_path.exists():
            errors.append("training data is missing")
        if not training_metadata_path.exists():
            errors.append("training metadata is missing")
        else:
            training_metadata = read_json(training_metadata_path)
            if training_metadata.get("num_actions") != len(trajectory):
                errors.append("training metadata action count differs from trajectory")
            if training_metadata.get("num_observations") != len(trajectory) + 1:
                errors.append("training metadata observation count is not actions plus one")
    block_events = [event for event in events if event.get("event") in {"block_placed", "block_dug"}]
    scaffold_events = [event for event in events if event.get("event") in {"scaffold_placed", "scaffold_dug"}]
    allowed_actors = ({"agent0", "agent1"}
                      if manifest.get("builder_mode") == "cooperative_teacher"
                      else {"agent0"})
    expected = int(manifest.get("target_count", 0))
    if summary.get("success"):
        if len(block_events) < expected:
            errors.append(f"successful episode has {len(block_events)} block events, expected at least {expected}")
        if "target_offsets" in manifest:
            started = next((event for event in events if event.get("event") == "task_started"), {})
            origin = started.get("origin") or {}
            expected_positions = {
                (int(origin.get("x", 0)) + int(offset[0]), int(origin.get("y", 0)) + int(offset[1]),
                 int(origin.get("z", 0)) + int(offset[2]))
                for offset in manifest["target_offsets"]
            }
            actual_positions = {
                (int(event["position"]["x"]), int(event["position"]["y"]), int(event["position"]["z"]))
                for event in block_events if event.get("actor") in allowed_actors and event.get("position")
            }
            missing = sorted(expected_positions - actual_positions)
            unexpected = sorted(actual_positions - expected_positions)
            if missing:
                errors.append(f"successful episode is missing target edits: {missing}")
            if unexpected:
                errors.append(f"successful episode contains unexpected edits: {unexpected}")
            materials = manifest.get("target_materials") or []
            if materials and len(materials) == len(manifest["target_offsets"]):
                expected_materials = {
                    (int(origin.get("x", 0)) + int(offset[0]), int(origin.get("y", 0)) + int(offset[1]),
                     int(origin.get("z", 0)) + int(offset[2])): str(material)
                    for offset, material in zip(manifest["target_offsets"], materials)
                }
                actual_materials = {
                    (int(event["position"]["x"]), int(event["position"]["y"]), int(event["position"]["z"])): event.get("new_node")
                    for event in block_events if event.get("actor") in allowed_actors and event.get("position")
                }
                mismatched = sorted((pos, expected, actual_materials.get(pos))
                                    for pos, expected in expected_materials.items()
                                    if actual_materials.get(pos) != expected)
                if mismatched:
                    errors.append(f"successful episode has material mismatches: {mismatched}")
        scaffold_policy = manifest.get("temporary_scaffold") or {}
        if scaffold_policy.get("cleanup_required"):
            active_scaffolds = set()
            for event in scaffold_events:
                if event.get("actor") not in allowed_actors or not event.get("position"):
                    continue
                position = tuple(int(event["position"][axis]) for axis in ("x", "y", "z"))
                if event.get("event") == "scaffold_dug" or event.get("new_node") == "air":
                    active_scaffolds.discard(position)
                else:
                    active_scaffolds.add(position)
            if active_scaffolds:
                errors.append(f"successful episode leaves temporary scaffolds: {sorted(active_scaffolds)}")
    if summary.get("success") and not any(event.get("event") == "task_completed" for event in events):
        errors.append("successful episode lacks task_completed event")
    components = manifest.get("components") or []
    if summary.get("success") and components:
        started_components = [event.get("component_id") for event in events
                              if event.get("event") == "component_started"]
        completed_components = [event.get("component_id") for event in events
                                if event.get("event") == "component_completed"]
        expected_components = [component["component_id"] for component in components]
        if started_components != expected_components:
            errors.append(f"component start order mismatch: {started_components}")
        if completed_components != expected_components:
            errors.append(f"component completion order mismatch: {completed_components}")

        task_started = next((event for event in events if event.get("event") == "task_started"), {})
        origin = task_started.get("origin") or {}
        component_events = {component_id: [] for component_id in expected_components}
        active_component = None
        for event in events:
            if event.get("event") == "component_started":
                active_component = event.get("component_id")
            elif event.get("event") == "component_completed":
                active_component = None
            elif event.get("event") in {"block_placed", "block_dug"}:
                event_component = event.get("component_id") or active_component
                if event_component in component_events and event.get("actor") in allowed_actors:
                    component_events[event_component].append(event)

        for component in components:
            component_id = component["component_id"]
            operation = component.get("operation") or manifest.get("operation")
            if operation not in {"place", "dig"}:
                continue
            expected_event = "block_placed" if operation == "place" else "block_dug"
            stage_events = component_events[component_id]
            expected_count = int(component.get("target_count", len(component.get("target_offsets") or [])))
            wrong_events = [event.get("event") for event in stage_events
                            if event.get("event") != expected_event]
            if len(stage_events) != expected_count:
                errors.append(
                    f"component {component_id} has {len(stage_events)} block events, expected {expected_count}"
                )
            if wrong_events:
                errors.append(
                    f"component {component_id} expected {expected_event}, got {wrong_events}"
                )

            expected_positions = {
                (int(origin.get("x", 0)) + int(offset[0]),
                 int(origin.get("y", 0)) + int(offset[1]),
                 int(origin.get("z", 0)) + int(offset[2]))
                for offset in component.get("target_offsets") or []
            }
            actual_positions = {
                (int(event["position"]["x"]), int(event["position"]["y"]),
                 int(event["position"]["z"]))
                for event in stage_events if event.get("position")
            }
            if actual_positions != expected_positions:
                errors.append(
                    f"component {component_id} target edits mismatch: "
                    f"missing {sorted(expected_positions - actual_positions)}, "
                    f"unexpected {sorted(actual_positions - expected_positions)}"
                )

            materials = component.get("target_materials") or []
            offsets = component.get("target_offsets") or []
            if operation == "place" and materials and len(materials) == len(offsets):
                expected_materials = {
                    (int(origin.get("x", 0)) + int(offset[0]),
                     int(origin.get("y", 0)) + int(offset[1]),
                     int(origin.get("z", 0)) + int(offset[2])): str(material)
                    for offset, material in zip(offsets, materials)
                }
                mismatched = []
                for event in stage_events:
                    position = event.get("position")
                    if not position:
                        continue
                    pos = tuple(int(position[axis]) for axis in ("x", "y", "z"))
                    expected_material = expected_materials.get(pos)
                    if expected_material is not None and event.get("new_node") != expected_material:
                        mismatched.append((pos, expected_material, event.get("new_node")))
                if mismatched:
                    errors.append(f"component {component_id} has material mismatches: {sorted(mismatched)}")
    return {
        "valid": not errors,
        "usable": not errors and bool(summary.get("success")),
        "errors": errors,
        "steps": len(trajectory),
        "events": len(events),
        "block_events": len(block_events),
        "scaffold_events": len(scaffold_events),
        "segments": len(segments),
        "success": bool(summary.get("success")),
    }
