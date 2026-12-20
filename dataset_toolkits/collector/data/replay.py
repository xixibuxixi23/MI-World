from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


BLOCK_EVENTS = {"block_dug", "block_placed", "block_natural_update"}


def _cell(position: Mapping) -> tuple[int, int, int]:
    return tuple(int(round(float(position[axis]))) for axis in ("x", "y", "z"))


def replay_block_deltas(
    events: Iterable[Mapping], checkpoint_interval: int = 8, *,
    reconcile_external_changes: bool = False,
) -> dict:
    """Replay every recorded block delta over its exact changed-cell initial state.

    The first old_node at each coordinate is the initial value for the replayed
    scope. Every later old_node must equal the reconstructed value. This makes a
    missing, duplicated, or reordered delta visible instead of hiding it behind
    a final snapshot.
    """
    initial: dict[tuple[int, int, int], str] = {}
    current: dict[tuple[int, int, int], str] = {}
    deltas, errors, reconciliations, checkpoints = [], [], [], []
    for event_index, event in enumerate(events):
        if event.get("event") not in BLOCK_EVENTS or not event.get("position"):
            continue
        position = _cell(event["position"])
        old_node = str(event.get("old_node") or "unknown")
        new_node = str(event.get("new_node") or ("air" if event["event"] == "block_dug" else "unknown"))
        if position not in initial:
            initial[position] = old_node
            current[position] = old_node
        if current[position] != old_node:
            mismatch = {
                "delta_index": len(deltas), "event_index": event_index,
                "position": list(position), "reconstructed": current[position],
                "recorded_old_node": old_node,
            }
            if reconcile_external_changes:
                # Falling nodes and other engine physics can change a cell without
                # invoking a player dig/place callback.  The next server callback
                # is authoritative evidence of the state at this event boundary.
                # Preserve that inferred transition explicitly instead of either
                # pretending it did not happen or rejecting an otherwise usable
                # episode.
                reconciliations.append({
                    **mismatch,
                    "event": "unattributed_external_change",
                    "elapsed_upper_bound": event.get("elapsed"),
                    "old_node": current[position],
                    "new_node": old_node,
                })
                current[position] = old_node
            else:
                errors.append(mismatch)
        current[position] = new_node
        deltas.append({
            "event_index": event_index, "event": event["event"],
            "elapsed": event.get("elapsed"), "actor": event.get("actor"),
            "position": list(position), "old_node": old_node, "new_node": new_node,
            "component_id": event.get("component_id"),
        })
        if len(deltas) % checkpoint_interval == 0:
            checkpoints.append({"after_delta": len(deltas), "cells": [
                {"position": list(key), "node": value}
                for key, value in sorted(current.items())
            ]})
    if deltas and (not checkpoints or checkpoints[-1]["after_delta"] != len(deltas)):
        checkpoints.append({"after_delta": len(deltas), "cells": [
            {"position": list(key), "node": value}
            for key, value in sorted(current.items())
        ]})
    return {
        "schema_version": "miworld-changed-cell-replay-v2",
        "scope": "all recorded block-event coordinates at interaction boundaries",
        "boundary": ({
            "min": [min(key[axis] for key in initial) for axis in range(3)],
            "max": [max(key[axis] for key in initial) for axis in range(3)],
        } if initial else None),
        "initial_cells": [
            {"position": list(key), "node": value} for key, value in sorted(initial.items())
        ],
        "deltas": deltas, "checkpoints": checkpoints,
        "final_cells": [
            {"position": list(key), "node": value} for key, value in sorted(current.items())
        ],
        "continuity_errors": errors,
        "external_change_reconciliations": reconciliations,
        "event_boundary_exact": not errors,
        "global_tick_exact": False,
        "valid": not errors,
    }


def build_episode_replay(episode: Path, checkpoint_interval: int = 8) -> dict:
    events = [json.loads(line) for line in (episode / "events.jsonl").read_text().splitlines()
              if line.strip()]
    replay = replay_block_deltas(
        events, checkpoint_interval, reconcile_external_changes=True)
    with np.load(episode / "data.npz", allow_pickle=False) as data:
        steps = sorted(set([0, *range(checkpoint_interval, len(data["player_pos"]), checkpoint_interval),
                            len(data["player_pos"]) - 1]))
        replay["trajectory_reference"] = {
            "file": "data.npz", "voxel_key": "obs_voxel_mt",
            "voxel_center_key": "obs_voxel_center",
            "voxel_radius": [24, 24, 24],
            "periodic_agent_state": [{
                "observation_step": int(step),
                "player_pos": np.asarray(data["player_pos"][step]).tolist(),
                "player_yaw": np.asarray(data["player_yaw"][step]).tolist(),
                "player_pitch": np.asarray(data["player_pitch"][step]).tolist(),
            } for step in steps],
        }
    (episode / "world_replay.json").write_text(
        json.dumps(replay, ensure_ascii=False, separators=(",", ":")) + "\n")
    return replay
