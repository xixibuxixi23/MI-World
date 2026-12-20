"""Run from the repository root with python -m miworld."""
import argparse
import os
from pathlib import Path

from .bundle import Bundle
from . import runtime


def main():
    parser = argparse.ArgumentParser(description="MI-World v1")
    parser.add_argument("--root", default=os.environ.get("MIWORLD_ROOT"), type=Path,
                        help="directory containing checkpoints/ (default: repository)")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--quick", action="store_true", help="sizes only")
    smoke_p = sub.add_parser("smoke")
    smoke_p.add_argument("--local-only", action="store_true",
                         help="run synthetic Local World Writer smoke test only")
    world = sub.add_parser("world")
    runtime.add_rollout_arguments(world)
    args = parser.parse_args()
    assets = Bundle(args.root)
    if args.command == "verify":
        return int(bool(assets.check(quick=args.quick)))
    if args.command == "smoke":
        runtime.smoke(assets, only_local=args.local_only)
    if args.command == "world":
        runtime.dispatch_rollout_cli(args, assets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
