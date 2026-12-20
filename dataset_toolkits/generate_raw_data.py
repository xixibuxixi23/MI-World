#!/usr/bin/env python3
"""Generate synchronized multi-inhabitant trajectories using Luanti / VoxeLibre and Craftium.

Usage examples:
    python -m dataset_toolkits.generate_raw_data list-episode-types
    python -m dataset_toolkits.generate_raw_data generate-scenario-plan \\
        --per-compatible-activity 10 --split train --seed 20260907 \\
        --output plans/scenario_plan.jsonl
    python -m dataset_toolkits.generate_raw_data generate-eval-plan \\
        --roots-per-suite 20 --split eval_dev --seed 2026090801 \\
        --output plans/eval_plan.jsonl
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_toolkits.collector.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
