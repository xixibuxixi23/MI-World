"""Print a portable torchrun command. This utility never starts a job."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from .bundle import ROOT

RECIPES = json.loads((ROOT / "configs/recipes.json").read_text())


def command(name, root=ROOT, data=None, out=None):
    spec = RECIPES[name]
    args = dict(spec["arguments"])
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc-per-node", str(spec["processes"]), "--module", spec["module"]]
    for key, value in args.items():
        if isinstance(value, str) and value.startswith("checkpoints/"):
            value = Path(root) / value
        if data and key in ("--dataset-root", "--catalog", "--episode-index", "--manifest"):
            value = Path(data) / Path(value).name
        if out and key in ("--out-dir", "--output", "--output-dir"):
            value = Path(out)
        if value is not False:
            cmd.append(key)
            if value is not True:
                cmd.append(str(value))
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=list(RECIPES))
    parser.add_argument("--root", type=Path, default=os.environ.get("MIWORLD_ROOT", ROOT))
    parser.add_argument("--data", type=Path, help="directory with relocated manifests or v1_50k")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cmd = command(args.name, args.root, args.data, args.out)
    print(shlex.join(["env", f"MIWORLD_ROOT={args.root.resolve()}", *cmd]))


if __name__ == "__main__":
    main()
