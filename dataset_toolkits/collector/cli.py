from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from .annotations import write_annotation_catalog
from .cooperation import COOPERATION_MODES, DEFAULT_COOPERATION_MODE
from .collector import collect_episode
from .data import validate_scenario_episode, write_eval_report, write_scenario_report
from .event_catalog import CATALOG
from .planning import (
    cooperation_plan_stats, generate_cooperation_plan, generate_diverse_cooperation_plan,
    generate_plan, read_plan, write_plan,
)
from .schema import read_json, validate_episode
from .segments import build_segments
from .source_blueprints import write_source_blueprint_plan, write_source_blueprints
from .scenario import EPISODE_TYPES, SCENARIOS
from .scenario.collector import collect_scenario_episode
from .scenario.eval_suites import (
    ALL_EVAL_BRANCHES, EVAL_SUITES, SOLARIS_EVAL_SUITES,
    generate_eval_plan, generate_solaris_eval_plan,
)
from .scenario.plans import (
    activity_matrix_counts, balanced_counts, counts_from_quota_config,
    generate_activity_refill_plan, generate_appearance_counterfactual_plan,
    generate_scenario_plan,
    read_scenario_plan, write_scenario_plan,
)
from .tasks import (
    ANNOTATION_SCHEMA_VERSION, FAMILY_DEFAULTS, MATERIALS, TASKS, get_task, make_task,
    task_from_dict,
)
from .village_sources import write_village_source_index
from .visuals import XVFB_HEIGHT, XVFB_WIDTH


DEFAULT_BACKEND = Path(os.environ.get("CRAFTIUM_BACKEND_ROOT", "craftium_backend"))
DEFAULT_RUNTIME = DEFAULT_BACKEND


def _entry_max_steps(entry: dict, requested: int) -> int:
    if entry.get("cooperation_mode") != "coupled_dig_fill":
        return requested
    target_count = int((entry.get("task") or {}).get("target_count") or 0)
    return max(requested, 25 * target_count)


def _entry_shard_index(entry: dict) -> int:
    """Return an optional scheduling index without changing episode identity."""
    return int(entry.get("collection_shard_index", entry["episode_index"]))


def _validate_plan_annotations(entries: list[dict], allow_legacy: bool) -> None:
    versions = {
        str((entry.get("task") or {}).get("annotation_schema_version") or "legacy")
        for entry in entries
    }
    if not allow_legacy and versions != {ANNOTATION_SCHEMA_VERSION}:
        raise ValueError(
            f"Plan annotations are {sorted(versions)}, expected {ANNOTATION_SCHEMA_VERSION}; "
            "regenerate the plan or pass --allow-legacy-annotations for historical replay"
        )


def maybe_reexec_with_xvfb() -> None:
    if os.environ.get("DISPLAY") or os.environ.get("CRAFTIUM_UNDER_XVFB"):
        return
    xvfb_run = shutil.which("xvfb-run")
    if not xvfb_run:
        raise RuntimeError("Craftium collection requires DISPLAY or xvfb-run")
    env = os.environ.copy()
    env["CRAFTIUM_UNDER_XVFB"] = "1"
    command = [
        xvfb_run, "-a", "-s", f"-screen 0 {XVFB_WIDTH}x{XVFB_HEIGHT}x24",
        sys.executable, "-m", "dataset_toolkits.generate_raw_data", *sys.argv[1:],
    ]
    os.execvpe(xvfb_run, command, env)


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="Collect task-level text-conditioned Craftium episodes")
    commands = value.add_subparsers(dest="command", required=True)
    commands.add_parser("list-tasks", help="List supported pilot tasks")
    commands.add_parser("list-families", help="List parameterized task families")
    commands.add_parser("list-episode-types", help="List activity recipes and implementation status")
    annotations = commands.add_parser(
        "export-annotation-catalog", help="Export all generated task and cooperation annotations")
    annotations.add_argument("--output", type=Path, required=True)
    village_index = commands.add_parser("index-village-sources", help="Index local mcl_villages MTS schematics")
    village_index.add_argument("--schematic-dir", type=Path)
    village_index.add_argument("--output-dir", type=Path, default=Path("data/village_sources"))
    source_blueprints = commands.add_parser(
        "extract-source-blueprints",
        help="Extract <=N block target-level blueprint candidates from local MTS schematics")
    source_blueprints.add_argument("--schematic-dir", type=Path)
    source_blueprints.add_argument("--output-dir", type=Path, default=Path("data/source_blueprints"))
    source_blueprints.add_argument("--max-blocks", type=int, default=50)
    source_blueprints.add_argument("--limit", type=int, default=80)
    source_blueprints.add_argument("--per-source-limit", type=int, default=12)
    source_plan = commands.add_parser(
        "generate-source-blueprint-plan",
        help="Generate a Craftium collection plan from extracted source blueprint candidates")
    source_plan.add_argument("candidates", type=Path)
    source_plan.add_argument("--output", type=Path, required=True)
    source_plan.add_argument("--seed", type=int, default=0)
    source_plan.add_argument("--limit", type=int)
    source_plan.add_argument("--min-score", type=float, default=0.0)
    source_plan.add_argument("--max-build-height", type=int, default=4)
    source_plan.add_argument("--candidate-id", action="append")
    collect = commands.add_parser("collect", help="Run one privileged teacher episode")
    task_choice = collect.add_mutually_exclusive_group(required=True)
    task_choice.add_argument("--task", choices=sorted(TASKS), help="Use a backwards-compatible preset")
    task_choice.add_argument("--family", choices=sorted(FAMILY_DEFAULTS), help="Generate a parameterized task")
    collect.add_argument("--width", type=int)
    collect.add_argument("--height", type=int)
    collect.add_argument("--depth", type=int)
    collect.add_argument("--material", choices=sorted(MATERIALS), default="mcl_core:stonebrick")
    collect.add_argument(
        "--layer-materials",
        help="Comma-separated bottom-to-top materials for layered build or fill tasks",
    )
    collect.add_argument("--variant", choices=("solid", "truncated", "hollow"))
    collect.add_argument("--border-material", choices=sorted(MATERIALS))
    collect.add_argument("--base-material", choices=sorted(MATERIALS))
    collect.add_argument("--pillar-material", choices=sorted(MATERIALS))
    collect.add_argument("--cap-material", choices=sorted(MATERIALS))
    collect.add_argument("--output-root", type=Path, default=Path("data/pilot"))
    collect.add_argument("--backend-root", type=Path, default=DEFAULT_BACKEND)
    collect.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    collect.add_argument("--seed", type=int, default=42)
    collect.add_argument("--text-index", type=int, default=0)
    collect.add_argument("--max-steps", type=int, default=500)
    collect.add_argument("--cooperative", action="store_true",
                         help="Use the default fixed_front_back cooperation mode")
    collect.add_argument("--cooperation-mode", choices=COOPERATION_MODES,
                         help="Run two teachers with the selected cooperation mode")
    collect.add_argument("--keep-runtime", action="store_true",
                         help="Keep copied environment and Minetest run directories after success")
    scenario = commands.add_parser("collect-scenario", help="Collect one S01-S11 multi-role episode")
    scenario.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    scenario.add_argument("--episode-type", choices=sorted(
        name for name, spec in EPISODE_TYPES.items() if spec.implemented))
    scenario.add_argument("--eval-branch", choices=sorted(ALL_EVAL_BRANCHES))
    scenario.add_argument("--family", choices=sorted(FAMILY_DEFAULTS))
    scenario.add_argument("--width", type=int)
    scenario.add_argument("--height", type=int)
    scenario.add_argument("--depth", type=int)
    scenario.add_argument("--material", choices=sorted(MATERIALS), default="mcl_core:wood")
    scenario.add_argument("--output-root", type=Path, default=Path("data/scenarios"))
    scenario.add_argument("--backend-root", type=Path, default=DEFAULT_BACKEND)
    scenario.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    scenario.add_argument("--seed", type=int, default=42)
    scenario.add_argument("--max-steps", type=int, default=240)
    scenario.add_argument("--keep-runtime", action="store_true")
    scenario_plan = commands.add_parser("generate-scenario-plan", help="Generate a split-safe S01-S11 plan")
    plan_source = scenario_plan.add_mutually_exclusive_group(required=True)
    plan_source.add_argument("--count", type=int, help="Generate a balanced plan")
    plan_source.add_argument(
        "--per-compatible-activity", type=int,
        help="Generate this many episodes for every valid scenario/activity pair")
    plan_source.add_argument("--quota-config", type=Path, help="Read main_quotas from data_plan.json")
    scenario_plan.add_argument(
        "--tier", choices=("core_30k", "v1", "core", "release", "v1_1"), default="v1",
        help="Quota tier; core/release are compatibility aliases for core_30k/v1")
    scenario_plan.add_argument("--split", choices=("pilot", "train", "val_id", "test_id"), default="pilot")
    scenario_plan.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    scenario_plan.add_argument("--episode-type", action="append", choices=sorted(
        name for name, spec in EPISODE_TYPES.items() if spec.implemented))
    scenario_plan.add_argument("--seed", type=int, default=0)
    scenario_plan.add_argument(
        "--fixed-canonical-skins", action="store_true",
        help="Fix human slots to Steve/Alex/Ari/Zuri and standard v1 NPC appearances")
    scenario_plan.add_argument("--output", type=Path, required=True)
    appearance_plan = commands.add_parser(
        "generate-appearance-plan",
        help="Generate grouped S11 trajectories with counterfactual skin assignments")
    appearance_plan.add_argument("--trajectory-groups", type=int, required=True)
    appearance_plan.add_argument("--variants-per-group", type=int, default=4)
    appearance_plan.add_argument(
        "--split", choices=("pilot", "train", "val_id", "test_id"), default="pilot")
    appearance_plan.add_argument("--seed", type=int, default=0)
    appearance_plan.add_argument("--output", type=Path, required=True)
    scenario_refill = commands.add_parser(
        "generate-scenario-refill-plan",
        help="Refill scenario/activity cells below an accepted-episode target")
    scenario_refill.add_argument("report", type=Path)
    scenario_refill.add_argument("--target-per-cell", type=int, default=10)
    scenario_refill.add_argument("--episode-index-start", type=int, default=100_000)
    scenario_refill.add_argument("--seed", type=int, default=0)
    scenario_refill.add_argument("--output", type=Path, required=True)
    eval_plan = commands.add_parser(
        "generate-eval-plan", help="Generate paired E-Relay/E-Unseen/E-Joint/E-Hit branches")
    eval_plan.add_argument("--roots-per-suite", type=int, required=True)
    eval_plan.add_argument("--split", choices=("eval_dev", "eval_test"), required=True)
    eval_plan.add_argument("--suite", action="append", choices=sorted(EVAL_SUITES))
    eval_plan.add_argument("--seed", type=int, default=0)
    eval_plan.add_argument("--output", type=Path, required=True)
    solaris_eval_plan = commands.add_parser(
        "generate-solaris-eval-plan",
        help="Generate the seven-subset, five-category Solaris-compatible benchmark")
    solaris_eval_plan.add_argument("--episodes-per-subset", type=int, default=32)
    solaris_eval_plan.add_argument(
        "--split", choices=("eval_dev", "eval_test"), default="eval_test")
    solaris_eval_plan.add_argument(
        "--suite", action="append", choices=sorted(SOLARIS_EVAL_SUITES))
    solaris_eval_plan.add_argument("--seed", type=int, default=0)
    solaris_eval_plan.add_argument("--output", type=Path, required=True)
    scenario_batch = commands.add_parser("collect-scenario-plan", help="Collect a sharded S01-S10 plan")
    scenario_batch.add_argument("plan", type=Path)
    scenario_batch.add_argument("--output-root", type=Path, default=Path("data/scenarios"))
    scenario_batch.add_argument("--backend-root", type=Path, default=DEFAULT_BACKEND)
    scenario_batch.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    scenario_batch.add_argument("--num-shards", type=int, default=1)
    scenario_batch.add_argument("--shard-index", type=int, default=0)
    scenario_batch.add_argument("--resume", action="store_true")
    scenario_batch.add_argument("--retry-failed", action="store_true",
                                help="With --resume, repeat failed rows but keep successful rows")
    scenario_batch.add_argument("--server-port-base", type=int,
                                help="Use base + episode_index as the Minetest server port")
    scenario_batch.add_argument("--continue-on-error", action="store_true")
    scenario_batch.add_argument("--keep-runtime", action="store_true")
    scenario_report = commands.add_parser("summarize-scenario-run", help="Summarize QA and throughput from scenario ledgers")
    scenario_report.add_argument("plan", type=Path)
    scenario_report.add_argument("--root", type=Path, required=True)
    scenario_report.add_argument("--output", type=Path, required=True)
    scenario_report.add_argument("--review-output", type=Path, required=True)
    scenario_report.add_argument("--review-per-scenario", type=int, default=8)
    eval_report = commands.add_parser("summarize-eval-run", help="Audit paired controlled eval branches")
    eval_report.add_argument("root", type=Path)
    eval_report.add_argument("--output", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Validate a collected episode")
    inspect.add_argument("episode", type=Path)
    index_segments = commands.add_parser("index-segments", help="Build segment metadata for an existing episode")
    index_segments.add_argument("episode", type=Path)
    plan = commands.add_parser("generate-plan", help="Generate a deterministic JSONL collection plan")
    plan.add_argument("--count", type=int, required=True)
    plan.add_argument("--seed", type=int, default=0)
    plan.add_argument("--family", action="append", choices=sorted(FAMILY_DEFAULTS))
    plan.add_argument("--output", type=Path, required=True)
    cooperation_plan = commands.add_parser(
        "generate-cooperation-plan", help="Generate a unique mixed two-player collection plan")
    cooperation_plan.add_argument("--count", type=int, required=True)
    cooperation_plan.add_argument("--seed", type=int, default=0)
    cooperation_plan.add_argument("--profile", choices=("core", "broad"), default="core")
    cooperation_plan.add_argument("--output", type=Path, required=True)
    diverse_plan = commands.add_parser(
        "generate-diverse-cooperation-plan",
        help="Enumerate all production-safe two-player task and behavior combinations")
    diverse_plan.add_argument("--limit", type=int)
    diverse_plan.add_argument("--seed", type=int, default=0)
    diverse_plan.add_argument("--max-targets", type=int, default=40)
    diverse_plan.add_argument("--scope", choices=("verified", "candidate"), default="verified")
    diverse_plan.add_argument("--output", type=Path, required=True)
    batch = commands.add_parser("collect-plan", help="Collect episodes from a generated plan")
    batch.add_argument("plan", type=Path)
    batch.add_argument("--output-root", type=Path, default=Path("data/batch"))
    batch.add_argument("--backend-root", type=Path, default=DEFAULT_BACKEND)
    batch.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    batch.add_argument("--start", type=int, default=0)
    batch.add_argument("--limit", type=int)
    batch.add_argument("--num-shards", type=int, default=1)
    batch.add_argument("--shard-index", type=int, default=0)
    batch.add_argument("--max-steps", type=int, default=500)
    batch.add_argument("--cooperative", action="store_true",
                       help="Use fixed_front_back cooperation for every plan entry")
    batch.add_argument("--cooperation-mode", choices=COOPERATION_MODES,
                       help="Use the selected cooperation mode for every plan entry")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--continue-on-error", action="store_true")
    batch.add_argument("--allow-legacy-annotations", action="store_true")
    batch.add_argument("--keep-runtime", action="store_true")
    return value


def collect_plan(args) -> dict:
    maybe_reexec_with_xvfb()
    if args.num_shards < 1:
        raise ValueError("num_shards must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in 0..num_shards-1")
    entries = read_plan(args.plan)
    _validate_plan_annotations(entries, args.allow_legacy_annotations)
    selected = entries[args.start:args.start + args.limit if args.limit is not None else None]
    selected = [
        entry for entry in selected
        if _entry_shard_index(entry) % args.num_shards == args.shard_index
    ]
    args.output_root.mkdir(parents=True, exist_ok=True)
    ledger_suffix = ("" if args.num_shards == 1
                     else f"_shard{args.shard_index:02d}-of-{args.num_shards:02d}")
    ledger = args.output_root / f"{args.plan.stem}_results{ledger_suffix}.jsonl"
    attempted = set()
    if args.resume:
        for existing_ledger in args.output_root.glob(f"{args.plan.stem}_results*.jsonl"):
            for line in existing_ledger.read_text(encoding="utf-8").splitlines():
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                attempted.add(value["episode_index"])
    collected = failed = skipped = 0
    for entry in selected:
        index = entry["episode_index"]
        if index in attempted:
            skipped += 1
            continue
        try:
            entry_mode = entry.get("cooperation_mode")
            cooperation_mode = args.cooperation_mode or entry_mode or DEFAULT_COOPERATION_MODE
            cooperative = args.cooperative or args.cooperation_mode is not None or entry_mode is not None
            result = collect_episode(
                task_from_dict(entry["task"]), args.output_root, args.backend_root, args.runtime_root,
                seed=entry["episode_seed"], text_index=entry["text_index"],
                max_steps=_entry_max_steps(entry, args.max_steps), keep_runtime=args.keep_runtime,
                builder_mode="cooperative_teacher" if cooperative else "teacher",
                cooperation_mode=cooperation_mode,
                output_index=index + 1,
            )
            record = {"episode_index": index, **result}
            if record.get("success"):
                collected += 1
            else:
                failed += 1
                record["error"] = "Episode completed without satisfying validation.usable"
        except Exception as exc:
            record = {"episode_index": index, "success": False, "error": f"{type(exc).__name__}: {exc}"}
            failed += 1
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        if "error" in record and not args.continue_on_error:
            raise RuntimeError(record["error"])
    return {"planned": len(selected), "collected": collected, "failed": failed, "skipped": skipped,
            "ledger": str(ledger)}


def collect_scenario_plan(args) -> dict:
    maybe_reexec_with_xvfb()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    entries = [entry for entry in read_scenario_plan(args.plan)
               if entry["episode_index"] % args.num_shards == args.shard_index]
    if args.server_port_base is not None and any(
            not 1 <= args.server_port_base + int(entry["episode_index"]) <= 65535
            for entry in entries):
        raise ValueError("server-port-base produces an invalid TCP port")
    args.output_root.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.num_shards == 1 else f"_shard{args.shard_index:02d}-of-{args.num_shards:02d}"
    ledger = args.output_root / f"{args.plan.stem}_results{suffix}.jsonl"
    attempted = set()
    if args.resume:
        for path in args.output_root.glob(f"{args.plan.stem}_results*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                    if not args.retry_failed or record.get("success"):
                        attempted.add(record["episode_index"])
                except (json.JSONDecodeError, KeyError):
                    pass
    collected = failed = skipped = 0
    for entry in entries:
        index = int(entry["episode_index"])
        if index in attempted:
            skipped += 1
            continue
        try:
            replay_episode = None
            replay_index = entry.get("replay_plan_episode_index")
            if replay_index is not None:
                prefix = f"{int(replay_index) + 1:08d}_"
                candidates = list((args.output_root / entry["split"]).glob(prefix + "*"))
                if len(candidates) != 1:
                    raise ValueError(f"expected one replay episode for {prefix}, found {len(candidates)}")
                replay_episode = candidates[0]
            result = collect_scenario_episode(
                entry["scenario_id"], task_from_dict(entry["task"]),
                args.output_root / entry["split"], args.backend_root, args.runtime_root,
                seed=int(entry["episode_seed"]), max_steps=int(entry["max_steps"]),
                keep_runtime=args.keep_runtime, output_index=index + 1,
                split=entry["split"], root_group_id=entry["root_group_id"],
                plan_episode_index=index, episode_type=entry.get("episode_type"),
                eval_branch=entry.get("eval_branch"),
                native_mobs=entry.get("native_mobs"),
                skin_catalog_ids=entry.get("skin_catalog_ids"),
                appearance_group_id=entry.get("appearance_group_id"),
                appearance_variant_index=entry.get("appearance_variant_index"),
                eval_background=entry.get("eval_background"),
                replay_episode=replay_episode,
                mt_server_port=(args.server_port_base + index
                                if args.server_port_base is not None else None),
            )
            record = {"episode_index": index, "split": entry["split"], **result}
            record["success"] = bool(result.get("validation", {}).get("usable"))
            if record["success"]:
                collected += 1
            else:
                failed += 1
                record["error"] = "scenario validation rejected episode"
        except Exception as exc:
            failed += 1
            record = {"episode_index": index, "scenario_id": entry.get("scenario_id"),
                      "split": entry.get("split"),
                      "success": False, "error": f"{type(exc).__name__}: {exc}"}
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        if record.get("error") and not args.continue_on_error:
            raise RuntimeError(record["error"])
    return {"planned": len(entries), "collected": collected, "failed": failed,
            "skipped": skipped, "ledger": str(ledger)}


def main():
    args = parser().parse_args()
    if args.command == "list-tasks":
        result = {task_id: task.to_dict() for task_id, task in TASKS.items()}
    elif args.command == "list-episode-types":
        result = {
            name: {
                "family": spec.family,
                "typical_steps": spec.typical_steps,
                "solaris_typical_seconds": spec.solaris_typical_seconds,
                "compatible_scenarios": list(spec.compatible_scenarios),
                "implemented": spec.implemented,
                "requires_block_edits": spec.requires_block_edits,
                "requires_combat": spec.requires_combat,
                "solaris_name": spec.solaris_name,
            }
            for name, spec in EPISODE_TYPES.items()
        }
    elif args.command == "export-annotation-catalog":
        result = write_annotation_catalog(args.output)
    elif args.command == "list-families":
        result = {family: {"operation": value[0], "layout": value[1], "default_shape": value[2],
                           "category": CATALOG[family].category,
                           "maturity": CATALOG[family].maturity,
                           "requirements": list(CATALOG[family].requirements)}
                  for family, value in FAMILY_DEFAULTS.items()}
    elif args.command == "generate-plan":
        entries = generate_plan(args.count, args.seed, tuple(args.family) if args.family else None)
        write_plan(args.output, entries)
        result = {"output": str(args.output), "count": len(entries), "seed": args.seed}
    elif args.command == "generate-cooperation-plan":
        entries = generate_cooperation_plan(args.count, args.seed, args.profile)
        write_plan(args.output, entries)
        result = {"output": str(args.output), "count": len(entries), "seed": args.seed}
    elif args.command == "generate-diverse-cooperation-plan":
        entries = generate_diverse_cooperation_plan(
            args.seed, args.limit, args.max_targets, args.scope)
        write_plan(args.output, entries)
        result = {
            "output": str(args.output), "seed": args.seed, "max_targets": args.max_targets,
            "scope": args.scope,
            **cooperation_plan_stats(entries),
        }
    elif args.command == "generate-scenario-plan":
        selected = tuple(args.scenario or SCENARIOS)
        counts = (counts_from_quota_config(args.quota_config, args.tier) if args.quota_config
                  else activity_matrix_counts(
                      args.per_compatible_activity, selected, args.split)
                  if args.per_compatible_activity is not None
                  else balanced_counts(args.count, selected, args.split))
        entries = generate_scenario_plan(
            counts, args.seed, scenarios=selected, episode_types=args.episode_type,
            fixed_canonical_skins=args.fixed_canonical_skins)
        write_scenario_plan(args.output, entries)
        result = {"output": str(args.output), "count": len(entries), "seed": args.seed,
                  "scenarios": list(selected)}
    elif args.command == "generate-appearance-plan":
        entries = generate_appearance_counterfactual_plan(
            args.trajectory_groups, args.seed,
            variants_per_group=args.variants_per_group, split=args.split)
        write_scenario_plan(args.output, entries)
        result = {
            "output": str(args.output), "count": len(entries), "seed": args.seed,
            "trajectory_groups": args.trajectory_groups,
            "variants_per_group": args.variants_per_group,
        }
    elif args.command == "generate-eval-plan":
        entries = generate_eval_plan(
            args.roots_per_suite, args.split, args.seed, suites=args.suite)
        write_scenario_plan(args.output, entries)
        result = {"output": str(args.output), "count": len(entries), "seed": args.seed,
                  "roots_per_suite": args.roots_per_suite,
                  "suites": list(args.suite or EVAL_SUITES)}
    elif args.command == "generate-solaris-eval-plan":
        entries = generate_solaris_eval_plan(
            args.episodes_per_subset, args.split, args.seed, suites=args.suite)
        write_scenario_plan(args.output, entries)
        result = {
            "output": str(args.output), "count": len(entries), "seed": args.seed,
            "episodes_per_subset": args.episodes_per_subset,
            "suites": list(args.suite or SOLARIS_EVAL_SUITES),
        }
    elif args.command == "generate-scenario-refill-plan":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        entries = generate_activity_refill_plan(
            report, args.seed, target_per_cell=args.target_per_cell,
            episode_index_start=args.episode_index_start)
        write_scenario_plan(args.output, entries)
        result = {"output": str(args.output), "count": len(entries), "seed": args.seed,
                  "target_per_cell": args.target_per_cell}
    elif args.command == "index-village-sources":
        result = write_village_source_index(args.output_dir, args.schematic_dir)
    elif args.command == "extract-source-blueprints":
        result = write_source_blueprints(
            args.output_dir, args.schematic_dir, max_blocks=args.max_blocks,
            limit=args.limit, per_source_limit=args.per_source_limit)
    elif args.command == "generate-source-blueprint-plan":
        result = write_source_blueprint_plan(
            args.candidates, args.output, seed=args.seed, limit=args.limit,
            min_score=args.min_score, max_build_height=args.max_build_height,
            candidate_ids=set(args.candidate_id or ()))
    elif args.command == "collect-plan":
        result = collect_plan(args)
    elif args.command == "collect-scenario-plan":
        result = collect_scenario_plan(args)
    elif args.command == "summarize-scenario-run":
        result = write_scenario_report(
            args.root, args.plan, args.output, args.review_output,
            review_per_scenario=args.review_per_scenario)
    elif args.command == "summarize-eval-run":
        result = write_eval_report(args.root, args.output)
    elif args.command == "collect-scenario":
        maybe_reexec_with_xvfb()
        if args.episode_type and args.eval_branch:
            raise ValueError("choose either --episode-type or --eval-branch")
        spec = SCENARIOS[args.scenario]
        family = args.family or "build_cuboid"
        width = args.width if args.width is not None else max(2, spec.num_agents)
        height = args.height if args.height is not None else 1
        depth = args.depth if args.depth is not None else 1
        task = make_task(family, width=width, height=height, depth=depth, material=args.material)
        if args.episode_type == "place_and_mine" and args.family is None:
            import random
            from .scenario.recipes import sample_recipe
            task = sample_recipe(random.Random(args.seed), args.episode_type)
        max_steps = args.max_steps
        if args.episode_type:
            max_steps = max(max_steps, EPISODE_TYPES[args.episode_type].typical_steps + 50)
        if args.eval_branch:
            max_steps = max(max_steps, 350)
        result = collect_scenario_episode(
            args.scenario, task, args.output_root, args.backend_root, args.runtime_root,
            seed=args.seed, max_steps=max_steps, keep_runtime=args.keep_runtime,
            episode_type=args.episode_type, eval_branch=args.eval_branch,
        )
    elif args.command == "index-segments":
        manifest = read_json(args.episode / "manifest.json")
        summary = read_json(args.episode / "summary.json")
        count = build_segments(args.episode, manifest, float(manifest["fps"]))
        manifest.update({"segment_file": "segments.jsonl", "segment_count": count})
        summary["segment_count"] = count
        (args.episode / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.episode / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result = validate_episode(args.episode)
        (args.episode / "validation.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif args.command == "inspect":
        manifest = read_json(args.episode / "manifest.json")
        result = (validate_scenario_episode(args.episode) if manifest.get("scenario_id")
                  else validate_episode(args.episode))
    else:
        maybe_reexec_with_xvfb()
        layer_materials = None
        if getattr(args, "layer_materials", None):
            layer_materials = tuple(value.strip() for value in args.layer_materials.split(",") if value.strip())
        task = get_task(args.task) if args.task else make_task(
            args.family, width=args.width, height=args.height, depth=args.depth,
            material=args.material, layer_materials=layer_materials,
            variant=args.variant, border_material=args.border_material,
            base_material=args.base_material, pillar_material=args.pillar_material,
            cap_material=args.cap_material)
        result = collect_episode(
            task, args.output_root, args.backend_root, args.runtime_root,
            seed=args.seed, text_index=args.text_index, max_steps=args.max_steps,
            keep_runtime=args.keep_runtime,
            builder_mode=("cooperative_teacher"
                          if args.cooperative or args.cooperation_mode is not None else "teacher"),
            cooperation_mode=args.cooperation_mode or DEFAULT_COOPERATION_MODE,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
