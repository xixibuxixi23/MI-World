from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA_VERSION = "miworld-policy-text-v1"
ANNOTATION_FILENAME = "policy_text_annotations.json"
ARRAY_FILENAME = "policy_text_arrays.npz"

MATERIAL_NAMES = {
    "mcl_core:brick_block": "bricks",
    "mcl_core:cobble": "cobblestone",
    "mcl_core:dirt": "dirt",
    "mcl_core:glass": "glass",
    "mcl_core:stonebrick": "stone bricks",
    "mcl_core:wood": "wooden planks",
    "mcl_ocean:sea_lantern": "sea lanterns",
}

SHAPE_NAMES = {
    "build_cross_mound": "cross-shaped mound",
    "build_l_mound": "L-shaped mound",
    "build_t_mound": "T-shaped mound",
    "build_u_mound": "U-shaped mound",
    "dig_then_fill": "rectangular excavation",
    "dig_then_fill_cross": "cross-shaped excavation",
    "dig_then_fill_l": "L-shaped excavation",
    "dig_then_fill_ring": "rectangular ring excavation",
    "dig_then_fill_t": "T-shaped excavation",
    "dig_then_fill_u": "U-shaped excavation",
}

EXCLUDED_SOURCES = {
    "environment_initialize",
    "environment_success_settle",
    "observer_noop",
    "teacher_calibrate_pitch_probe",
    "teacher_calibrate_pitch_restore",
    "teacher_calibrate_yaw_probe",
    "teacher_calibrate_yaw_restore",
}

WAIT_SOURCE_TO_KIND = {
    "teacher_cooperative_delayed_start": "wait_delayed_start",
    "teacher_cooperative_paused_for_takeover": "wait_paused",
    "teacher_wait_target": "wait_target",
    "cooperative_cleanup_wait": "wait_cleanup",
    "teacher_cooperative_block_hold": "wait_shared_passage",
}

SCAFFOLD_BUILD_SOURCES = {
    "teacher_scaffold_start",
    "teacher_select_scaffold_slot",
    "teacher_scaffold_look_down",
    "teacher_scaffold_jump",
    "teacher_scaffold_jump_place",
    "teacher_scaffold_confirmed",
    "teacher_scaffold_settle",
}

SCAFFOLD_REMOVE_SOURCES = {
    "teacher_scaffold_cleanup_step_off",
    "teacher_scaffold_cleanup_approach",
    "teacher_scaffold_cleanup_aim",
    "teacher_scaffold_cleanup_dig",
}


def _material_name(node: str | None) -> str:
    if not node:
        return "blocks"
    return MATERIAL_NAMES.get(node, node.split(":")[-1].replace("_", " "))


def _ordinal(value: int) -> str:
    if 10 <= value % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
    return f"{value}{suffix}"


def _shared_task_text(manifest: dict[str, Any]) -> str:
    family = str(manifest.get("family") or "")
    if family.startswith("dig_then_fill"):
        shape = manifest.get("shape") or []
        if len(shape) == 3:
            width, height, depth = (int(value) for value in shape)
            shape_name = SHAPE_NAMES.get(family, "excavation")
            materials = [
                _material_name(component.get("material"))
                for component in manifest.get("components") or []
                if component.get("operation") == "place"
            ]
            material_text = materials[-1] if materials else _material_name(manifest.get("material"))
            return (
                f"Excavate a {width} by {depth}, {height}-layer-deep {shape_name}, "
                f"then refill it with {material_text}."
            )
    variants = manifest.get("text_variants") or []
    if variants and isinstance(variants[0], str) and variants[0].strip():
        return variants[0].strip()
    base = manifest.get("base_task_text") or manifest.get("task_text") or manifest.get("shared_task")
    if not isinstance(base, str) or not base.strip():
        raise ValueError("episode has no usable task text")
    return base.strip()


def _task_attributes(manifest: dict[str, Any]) -> dict[str, Any]:
    shape = [int(value) for value in manifest.get("shape") or []]
    result: dict[str, Any] = {
        "family": manifest.get("family"),
        "shape": shape,
        "layout": manifest.get("layout"),
        "operation": manifest.get("operation"),
    }
    if len(shape) == 3:
        result.update(width=shape[0], height=shape[1], depth=shape[2])
    component_materials = [
        component.get("material")
        for component in manifest.get("components") or []
        if component.get("material")
    ]
    result["component_materials"] = component_materials
    return result


def _component(manifest: dict[str, Any], index: int) -> dict[str, Any] | None:
    components = manifest.get("components") or []
    if index <= 0 or index > len(components):
        return None
    return components[index - 1]


def _structure_part(family: str, component_index: int) -> str:
    if family == "build_pedestal":
        return {1: "base", 2: "central column", 3: "top cap"}.get(
            component_index, f"component {component_index}"
        )
    if family == "build_arch":
        return {1: "supporting pillars", 2: "top beam"}.get(
            component_index, f"component {component_index}"
        )
    if family == "build_staircase":
        return f"{_ordinal(component_index)} stair level"
    if family == "build_gable_roof":
        return "bottom roof tier" if component_index == 1 else f"{_ordinal(component_index)} roof tier"
    if family == "build_step_pyramid":
        return "bottom pyramid tier" if component_index == 1 else f"{_ordinal(component_index)} pyramid tier"
    if family == "build_hollow_box":
        return "bottom section" if component_index == 1 else "upper wall section"
    if family.startswith("dig_then_fill"):
        return SHAPE_NAMES.get(family, "excavation")
    if component_index == 1:
        return "bottom layer"
    return f"{_ordinal(component_index)} layer"


def _region_phrase(mode: str, component_index: int) -> str | None:
    if mode in {"fixed_left_right", "fixed_front_back", "dynamic_delayed_start"}:
        return "the section nearest your starting position"
    return None


def _task_operation_record(
    manifest: dict[str, Any], component_index: int, phase: str | None = None
) -> dict[str, Any]:
    component = _component(manifest, component_index)
    if component is None:
        return {
            "semantic_key": ("wait_no_component",),
            "intent": "wait",
            "phase": "no_active_component",
            "operation": "wait",
            "template_id": "wait_no_active_component",
            "text": "Wait in place until more construction work becomes available.",
        }

    family = str(manifest.get("family") or "")
    mode = str(manifest.get("cooperation_mode") or "")
    operation = str(component.get("operation") or manifest.get("operation") or "place")
    material_node = component.get("material") or manifest.get("material")
    material = _material_name(material_node)
    part = _structure_part(family, component_index)
    region = _region_phrase(mode, component_index)

    if operation == "dig":
        core = f"Excavate the {part}"
    elif family.startswith("dig_then_fill"):
        core = f"Refill the {part} with {material}"
    else:
        region_text = f" in {region}" if region else ""
        relation = " directly above the existing layer" if component_index > 1 and family not in {"build_pedestal", "build_arch"} else ""
        core = f"Build the {part}{region_text} using {material}{relation}"

    if phase == "join":
        text = f"Join construction now and {core[0].lower()}{core[1:]}."
    elif phase == "resume":
        text = f"Resume construction and {core[0].lower()}{core[1:]}.."
        text = text.replace("..", ".")
    elif phase == "switch_region":
        switch_target = region or "the other side"
        switch_core = core.replace(f" in {region}", "") if region else core
        text = f"Switch to {switch_target} and {switch_core[0].lower()}{switch_core[1:]}.."
        text = text.replace("..", ".")
    else:
        text = core + "."

    template_bits = [phase or "continue", operation, family, str(component_index)]
    return {
        "semantic_key": ("task", component_index, phase),
        "intent": "excavate" if operation == "dig" else ("refill" if family.startswith("dig_then_fill") else "build"),
        "phase": phase or "continue",
        "operation": operation,
        "component_index": component_index,
        "component_id": component.get("component_id"),
        "material": material_node,
        "structure_part": part,
        "relative_region": region,
        "template_id": "_".join(template_bits),
        "text": text,
    }


def _agent_can_operate(manifest: dict[str, Any], agent_id: int, component_index: int) -> bool:
    component = _component(manifest, component_index)
    if component is None:
        return False
    mode = str(manifest.get("cooperation_mode") or "")
    if mode == "fixed_layers":
        return component_index % 2 == (1 if agent_id == 0 else 0)
    if mode == "coupled_dig_fill":
        operation = str(component.get("operation") or "")
        return operation == ("dig" if agent_id == 0 else "place")
    return True


def _frame_semantics(
    manifest: dict[str, Any],
    agent_id: int,
    source: str,
    component_index: int,
    policy_train: bool,
    active: bool,
    intentional_wait: bool,
) -> dict[str, Any]:
    if not policy_train or not active or source in EXCLUDED_SOURCES:
        return {
            "semantic_key": ("excluded", source),
            "intent": "excluded",
            "phase": source,
            "operation": "none",
            "template_id": "excluded",
            "text": "",
            "trainable": False,
        }

    wait_kind = WAIT_SOURCE_TO_KIND.get(source)
    if wait_kind or intentional_wait:
        kind = wait_kind or "wait_intentional"
        text = {
            "wait_delayed_start": "Wait in place and do not start construction yet.",
            "wait_paused": "Pause construction and wait in place.",
            "wait_target": "Wait in place until more construction work becomes available.",
            "wait_cleanup": "Wait in place while temporary scaffolding cleanup finishes.",
            "wait_shared_passage": "Hold position in the shared passage.",
            "wait_intentional": "Wait in place until construction can continue.",
        }[kind]
        return {
            "semantic_key": (kind,),
            "intent": "wait",
            "phase": kind,
            "operation": "wait",
            "template_id": kind,
            "text": text,
            "trainable": True,
        }

    if source in SCAFFOLD_BUILD_SOURCES:
        return {
            "semantic_key": ("build_scaffold",),
            "intent": "build_scaffold",
            "phase": "temporary_support",
            "operation": "place",
            "material": "mcl_core:dirt",
            "template_id": "build_temporary_dirt_scaffold",
            "text": "Use dirt blocks beside the structure to build temporary scaffolding.",
            "trainable": True,
        }

    if source in SCAFFOLD_REMOVE_SOURCES:
        return {
            "semantic_key": ("remove_scaffold",),
            "intent": "remove_scaffold",
            "phase": "cleanup",
            "operation": "dig",
            "material": "mcl_core:dirt",
            "template_id": "remove_temporary_dirt_scaffold",
            "text": "Remove the temporary dirt scaffolding.",
            "trainable": True,
        }

    if source == "teacher_cooperative_block_approach":
        return {
            "semantic_key": ("enter_shared_passage",),
            "intent": "navigate",
            "phase": "temporary_hold",
            "operation": "navigate",
            "template_id": "enter_shared_passage",
            "text": "Move into the shared passage and prepare to pause there.",
            "trainable": True,
        }

    if source == "teacher_navigate_cooperative_collision_clear":
        return {
            "semantic_key": ("move_to_clear_position",),
            "intent": "navigate",
            "phase": "clear_path",
            "operation": "navigate",
            "template_id": "move_to_clear_position",
            "text": "Move to a clear nearby position.",
            "trainable": True,
        }

    if source in {"teacher_cooperative_park", "teacher_cooperative_takeover_park"}:
        return {
            "semantic_key": ("park_and_wait",),
            "intent": "move_and_wait",
            "phase": "temporary_pause",
            "operation": "wait",
            "template_id": "move_aside_and_wait",
            "text": "Move beside the structure and wait there.",
            "trainable": True,
        }

    if not _agent_can_operate(manifest, agent_id, component_index):
        return {
            "semantic_key": ("wait_for_assigned_stage", component_index),
            "intent": "wait",
            "phase": "wait_for_assigned_stage",
            "operation": "wait",
            "component_index": component_index,
            "template_id": "wait_for_assigned_stage",
            "text": "Prepare for your assigned work stage and wait.",
            "trainable": True,
        }

    record = _task_operation_record(manifest, component_index)
    record["trainable"] = True
    return record


def _phase_after(previous: dict[str, Any] | None, mode: str, component_index: int) -> str | None:
    if previous is None:
        return None
    phase = previous.get("phase")
    if phase == "wait_delayed_start":
        return "join"
    if phase in {"wait_paused", "wait_target", "temporary_pause", "wait_cleanup"}:
        return "resume"
    return None


def _merge_agent_spans(
    manifest: dict[str, Any],
    sources: np.ndarray,
    component_indices: np.ndarray,
    policy_mask: np.ndarray,
    active_mask: np.ndarray,
    wait_mask: np.ndarray,
    agent_id: int,
) -> list[dict[str, Any]]:
    mode = str(manifest.get("cooperation_mode") or "")
    raw: list[dict[str, Any]] = []
    for index in range(len(sources)):
        record = _frame_semantics(
            manifest=manifest,
            agent_id=agent_id,
            source=str(sources[index, agent_id]),
            component_index=int(component_indices[index]),
            policy_train=bool(policy_mask[index, agent_id]),
            active=bool(active_mask[index, agent_id]),
            intentional_wait=bool(wait_mask[index, agent_id]),
        )
        record = dict(record)
        record["start_action"] = index
        record["end_action"] = index + 1
        if raw and raw[-1]["semantic_key"] == record["semantic_key"] and raw[-1]["trainable"] == record["trainable"]:
            raw[-1]["end_action"] = index + 1
        else:
            raw.append(record)

    # Attach join/resume semantics to the first task span following a true
    # high-level transition. Micro controller sources remain merged as one task.
    for index, span in enumerate(raw):
        if not span["semantic_key"] or span["semantic_key"][0] != "task":
            continue
        previous = raw[index - 1] if index else None
        component_index = int(span.get("component_index", 0))
        phase = _phase_after(previous, mode, component_index)
        if phase:
            replacement = _task_operation_record(manifest, component_index, phase=phase)
            replacement.update(
                start_action=span["start_action"],
                end_action=span["end_action"],
                trainable=True,
            )
            raw[index] = replacement
    # Excluded controller startup sources can differ frame by frame. Merge them
    # into one excluded interval because they never enter the action loss.
    merged: list[dict[str, Any]] = []
    for span in raw:
        if merged and not span["trainable"] and not merged[-1]["trainable"] and merged[-1]["end_action"] == span["start_action"]:
            merged[-1]["end_action"] = span["end_action"]
            continue
        clean = {key: value for key, value in span.items() if key != "semantic_key" and value is not None}
        merged.append(clean)
    return merged


def _compile_arrays(
    spans_by_agent: list[list[dict[str, Any]]],
    num_actions: int,
    policy_mask: np.ndarray,
    active_mask: np.ndarray,
    horizon: int = 8,
) -> dict[str, np.ndarray]:
    num_agents = len(spans_by_agent)
    span_id = np.full((num_actions, num_agents), -1, dtype=np.int32)
    text_mask = np.zeros((num_actions, num_agents), dtype=bool)
    for agent_id, spans in enumerate(spans_by_agent):
        for local_id, span in enumerate(spans):
            start, end = int(span["start_action"]), int(span["end_action"])
            span_id[start:end, agent_id] = local_id
            text_mask[start:end, agent_id] = bool(span["trainable"] and span["text"])

    anchor_mask = text_mask & policy_mask.astype(bool) & active_mask.astype(bool)
    mtp_valid = np.zeros((num_actions, num_agents, horizon), dtype=bool)
    for offset in range(horizon):
        if offset >= num_actions:
            break
        current = span_id[: num_actions - offset]
        future = span_id[offset:]
        mtp_valid[: num_actions - offset, :, offset] = (
            anchor_mask[: num_actions - offset]
            & anchor_mask[offset:]
            & (current == future)
            & (current >= 0)
        )
    return {
        "current_task_span_id": span_id,
        "policy_text_mask": anchor_mask,
        "mtp_valid_mask": mtp_valid,
    }


def build_policy_text_annotation(episode: Path, horizon: int = 8) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("success"):
        raise ValueError("policy text is only generated for successful episodes")
    with np.load(episode / "data.npz", allow_pickle=False) as data:
        sources = data["action_source"]
        component_indices = data["component_index"]
        policy_mask = data["policy_train_mask"]
        wait_mask = data["intentional_wait_mask"]
        active_mask = data["active_agent_mask"]

    if sources.ndim != 2:
        raise ValueError(f"unexpected action_source shape: {sources.shape}")
    num_actions, num_agents = sources.shape
    expected = (num_actions, num_agents)
    for name, value in (
        ("policy_train_mask", policy_mask),
        ("intentional_wait_mask", wait_mask),
        ("active_agent_mask", active_mask),
    ):
        if value.shape != expected:
            raise ValueError(f"{name} has shape {value.shape}, expected {expected}")
    if component_indices.shape != (num_actions,):
        raise ValueError("component_index is not aligned with actions")

    spans_by_agent = [
        _merge_agent_spans(
            manifest,
            sources,
            component_indices,
            policy_mask,
            active_mask,
            wait_mask,
            agent_id,
        )
        for agent_id in range(num_agents)
    ]
    arrays = _compile_arrays(spans_by_agent, num_actions, policy_mask, active_mask, horizon=horizon)
    shared_text = _shared_task_text(manifest)
    annotation = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": episode.name,
        "task_id": manifest.get("task_id"),
        "cooperation_mode": manifest.get("cooperation_mode"),
        "language": "en",
        "num_actions": num_actions,
        "num_agents": num_agents,
        "mtp_horizon": horizon,
        "shared_task_text": shared_text,
        "shared_task_text_sha256": hashlib.sha256(shared_text.encode("utf-8")).hexdigest(),
        "task_attributes": _task_attributes(manifest),
        "agents": [
            {"agent_id": agent_id, "current_task_spans": spans}
            for agent_id, spans in enumerate(spans_by_agent)
        ],
    }
    validate_policy_text_annotation(annotation, arrays)
    return annotation, arrays


def validate_policy_text_annotation(annotation: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    num_actions = int(annotation["num_actions"])
    num_agents = int(annotation["num_agents"])
    if not annotation.get("shared_task_text"):
        raise ValueError("shared_task_text is empty")
    if re.search(r"\([-+]?\d+\s*,\s*[-+]?\d+\s*,\s*[-+]?\d+\)", annotation["shared_task_text"]):
        raise ValueError("shared_task_text contains a coordinate tuple")

    for agent_id, agent in enumerate(annotation["agents"]):
        if int(agent["agent_id"]) != agent_id:
            raise ValueError("agent ids are not contiguous")
        spans = agent["current_task_spans"]
        cursor = 0
        for span in spans:
            start, end = int(span["start_action"]), int(span["end_action"])
            if start != cursor or not start < end or end > num_actions:
                raise ValueError(f"invalid span coverage for agent {agent_id}: {start}:{end} after {cursor}")
            if span["trainable"] and not span.get("text"):
                raise ValueError("trainable span has empty text")
            if not span["trainable"] and span.get("text"):
                raise ValueError("excluded span has non-empty text")
            if any(token in span.get("text", "") for token in ("planned_target", "target_order", "selected_target")):
                raise ValueError("forbidden teacher field leaked into text")
            cursor = end
        if cursor != num_actions:
            raise ValueError(f"agent {agent_id} spans stop at {cursor}, expected {num_actions}")

    span_ids = arrays["current_task_span_id"]
    text_mask = arrays["policy_text_mask"]
    mtp_mask = arrays["mtp_valid_mask"]
    if span_ids.shape != (num_actions, num_agents):
        raise ValueError("current_task_span_id shape mismatch")
    if text_mask.shape != (num_actions, num_agents):
        raise ValueError("policy_text_mask shape mismatch")
    if mtp_mask.shape[:2] != (num_actions, num_agents):
        raise ValueError("mtp_valid_mask shape mismatch")
    if np.any(mtp_mask[:, :, 0] != text_mask):
        raise ValueError("MTP horizon-1 mask differs from policy text mask")
    for offset in range(mtp_mask.shape[2]):
        if offset >= num_actions:
            break
        valid = mtp_mask[: num_actions - offset, :, offset]
        if np.any(valid & (span_ids[: num_actions - offset] != span_ids[offset:])):
            raise ValueError("MTP mask crosses a current-task boundary")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temp_name, **arrays)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def write_policy_text_annotation(episode: Path, horizon: int = 8) -> dict[str, Any]:
    annotation, arrays = build_policy_text_annotation(episode, horizon=horizon)
    _atomic_json(episode / ANNOTATION_FILENAME, annotation)
    _atomic_npz(episode / ARRAY_FILENAME, arrays)
    spans = sum(len(agent["current_task_spans"]) for agent in annotation["agents"])
    trainable = int(arrays["policy_text_mask"].sum())
    return {
        "episode": episode.name,
        "num_actions": annotation["num_actions"],
        "spans": spans,
        "trainable_agent_actions": trainable,
    }


def generate_dataset_annotations(
    dataset: Path,
    horizon: int = 8,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    episodes = sorted(path.parent for path in dataset.glob("*/manifest.json"))
    if limit is not None:
        episodes = episodes[:limit]
    stats: Counter[str] = Counter()
    errors: list[dict[str, str]] = []
    for episode in episodes:
        annotation_path = episode / ANNOTATION_FILENAME
        array_path = episode / ARRAY_FILENAME
        if not overwrite and annotation_path.exists() and array_path.exists():
            stats["skipped"] += 1
            continue
        try:
            result = write_policy_text_annotation(episode, horizon=horizon)
            stats["written"] += 1
            stats["actions"] += int(result["num_actions"])
            stats["spans"] += int(result["spans"])
            stats["trainable_agent_actions"] += int(result["trainable_agent_actions"])
        except Exception as exc:  # keep the full batch auditable instead of stopping at one episode
            stats["errors"] += 1
            errors.append({"episode": episode.name, "error": str(exc)})

    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset": str(dataset.resolve()),
        "horizon": horizon,
        "episode_count": len(episodes),
        "statistics": dict(stats),
        "errors": errors,
    }
    _atomic_json(dataset / "policy_text_generation_summary.json", summary)
    return summary


def validate_dataset_annotations(dataset: Path, limit: int | None = None) -> dict[str, Any]:
    episodes = sorted(path.parent for path in dataset.glob("*/manifest.json"))
    if limit is not None:
        episodes = episodes[:limit]
    stats: Counter[str] = Counter()
    intents: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    families: Counter[str] = Counter()
    unique_texts: set[str] = set()
    errors: list[dict[str, str]] = []

    for episode in episodes:
        try:
            annotation = json.loads((episode / ANNOTATION_FILENAME).read_text(encoding="utf-8"))
            with np.load(episode / ARRAY_FILENAME, allow_pickle=False) as stored:
                arrays = {name: stored[name] for name in stored.files}
            validate_policy_text_annotation(annotation, arrays)
            with np.load(episode / "data.npz", allow_pickle=False) as original:
                original_policy = original["policy_train_mask"].astype(bool)
                original_active = original["active_agent_mask"].astype(bool)
                original_actions = int(original["action_source"].shape[0])
            if original_actions != int(annotation["num_actions"]):
                raise ValueError("annotation action count differs from data.npz")
            if np.any(arrays["policy_text_mask"] & ~(original_policy & original_active)):
                raise ValueError("policy_text_mask enables an invalid original action")
            if "agent_role_text" in json.dumps(annotation, ensure_ascii=False):
                raise ValueError("deprecated agent role text is present")

            manifest = json.loads((episode / "manifest.json").read_text(encoding="utf-8"))
            modes[str(annotation.get("cooperation_mode"))] += 1
            families[str(manifest.get("family"))] += 1
            stats["validated"] += 1
            stats["actions"] += int(annotation["num_actions"])
            stats["trainable_agent_actions"] += int(arrays["policy_text_mask"].sum())
            stats["mtp_valid_targets"] += int(arrays["mtp_valid_mask"].sum())
            for agent in annotation["agents"]:
                for span in agent["current_task_spans"]:
                    stats["spans"] += 1
                    intents[str(span["intent"])] += 1
                    phases[str(span["phase"])] += 1
                    text = str(span.get("text") or "")
                    if text:
                        unique_texts.add(text)
        except Exception as exc:
            stats["errors"] += 1
            errors.append({"episode": episode.name, "error": str(exc)})

    summary = {
        "schema_version": SCHEMA_VERSION,
        "dataset": str(dataset.resolve()),
        "episode_count": len(episodes),
        "statistics": dict(stats),
        "unique_current_text_count": len(unique_texts),
        "intent_counts": dict(intents),
        "phase_counts": dict(phases),
        "cooperation_mode_counts": dict(modes),
        "family_counts": dict(families),
        "errors": errors,
    }
    _atomic_json(dataset / "policy_text_validation_summary.json", summary)
    return summary
