#!/usr/bin/env python3
"""Run closed-loop Global Writer -> Local Writer -> World Generator rollout from starting RGB views (zero GT pose/state)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from miworld.bundle import Bundle
from miworld import runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("MIWORLD_ROOT"),
                        help="Directory containing checkpoints/ (or set MIWORLD_ROOT)")
    runtime.add_rollout_arguments(parser)
    args = parser.parse_args()
    assets = Bundle(args.root)
    runtime.dispatch_rollout_cli(args, assets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
