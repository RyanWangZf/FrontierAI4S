"""Plan, prepare and verify the runner's development and evaluation data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from .plan import TASKS, plan
from .store import execute


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "prepare", "status", "verify"])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--track", action="append", help="exact task name, repeatable")
    parser.add_argument("--root", default=os.environ.get("EVAL_ROOT"), help="runner EVAL_ROOT")
    parser.add_argument("--min-free-gib", type=int, default=0)
    parser.add_argument("--min-free-inodes", type=int, default=0)
    parser.add_argument("--acknowledge-hull-license-review", action="store_true")
    opts = parser.parse_args(argv)
    if min(opts.min_free_gib, opts.min_free_inodes) < 0:
        parser.error("free space thresholds cannot be negative")
    if opts.action != "plan" and not opts.root:
        parser.error("set EVAL_ROOT or pass --root")
    available = sorted(p.parent.name for p in TASKS.glob("*/task.toml"))
    names = available if opts.all else list(dict.fromkeys(opts.track))
    if not names or set(names) - set(available):
        parser.error("empty selection or unknown track")
    result = {}
    failed = False
    for name in names:
        try:
            spec = plan(TASKS / name)
            if opts.action == "plan":
                result[name] = spec
            else:
                result[name] = execute(opts.action, Path(opts.root).resolve(), spec, opts)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
            failed = True
            result[name] = "failed"
            print(f"{name}: {exc}", file=sys.stderr)
    print(json.dumps(result, indent=2))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
