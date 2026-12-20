#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_toolkits.collector.policy_text import generate_dataset_annotations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate shared-task and per-agent current-task text sidecars."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = generate_dataset_annotations(
        args.dataset,
        horizon=args.horizon,
        limit=args.limit,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
