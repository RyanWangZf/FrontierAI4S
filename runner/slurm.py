#!/usr/bin/env python3
"""Trusted host CLI. Only the controller source and request travel over SSH stdin."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def request(args, config):
    host = config.pop("host")
    if not re.fullmatch(r"[\w.@-]+", host) or host.startswith("-"):
        raise ValueError("invalid SSH destination")
    data = {"action": args.action, "config": config}
    if args.action != "status":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.experiment):
            raise ValueError("invalid experiment name")
        if not 1 <= args.minutes <= 240 or not 1 <= args.gpus <= config["gpus_per_node"]:
            raise ValueError("request must fit one node and 1–240 minutes")
        script = args.script.read_bytes()
        if not script or len(script) > 1024 * 1024 or b"\0" in script:
            raise ValueError("expected a nonempty Bash script up to 1 MiB")
        data.update(experiment=args.experiment, gpus=args.gpus, minutes=args.minutes)
        if args.action == "submit":
            data["script"] = base64.b64encode(script).decode()
    controller = Path(__file__).resolve().with_name("slurm_controller.py").read_text()
    source = controller + f"\nmain({data!r})\n"
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                           "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10", host,
                           "python3 -"], input=source, text=True).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "frontierai4s/slurm.json"
    parser.add_argument("--config", type=Path, default=default)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    for command in ("plan", "submit"):
        sub = commands.add_parser(command)
        sub.add_argument("experiment")
        sub.add_argument("script", type=Path)
        sub.add_argument("--gpus", type=int, default=1)
        sub.add_argument("--minutes", type=int, default=60)
    args = parser.parse_args()
    try:
        return request(args, json.loads(args.config.read_text()))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
