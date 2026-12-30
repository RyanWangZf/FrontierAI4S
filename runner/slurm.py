#!/usr/bin/env python3
"""Trusted host CLI. Sync code and request a single Slurm allocation."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from slurm_controller import PARTITION_MINUTES, select_partition
from slurm_workspace import SSH, lock_workspace, sync, workspace


def remote(host, data, destination=None):
    if data["config"].get("trial_scope") and data["action"] == "submit":
        data["worker"] = (Path(__file__).resolve().parent / "campaign/compute_worker.py").read_text()
    controller = Path(__file__).resolve().with_name("slurm_controller.py").read_text()
    source = controller + f"\nmain({data!r})\n"
    result = subprocess.run([*SSH, host, "python3 -"], input=source, text=True,
                            stdout=subprocess.PIPE if destination else None)
    if destination:
        if result.returncode:
            print(result.stdout, file=sys.stderr)
        else:
            content = base64.b64decode(json.loads(result.stdout)["content"], validate=True)
            with destination.open("xb") as output:
                output.write(content)
            print(json.dumps({"file": str(destination), "filename": Path(data["path"]).name, "bytes": len(content)}))
    return result.returncode


def workspace_request(args, config, host, data):
    local, dest = workspace(args, config)
    data["workspace"] = dest.name
    if args.action == "pull":
        if args.path.is_absolute() or ".." in args.path.parts or not args.path.name:
            raise ValueError("expected a relative workspace file")
        data.update(path=str(args.path), job=args.job)
        return remote(host, data, args.dest or Path(args.path.name))
    if args.action != "sync":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.experiment):
            raise ValueError("invalid experiment name")
        if not 1 <= args.minutes <= 240 or not 1 <= args.gpus <= config["gpus_per_node"]:
            raise ValueError("request must fit one node and 1–240 minutes")
        if args.partition is not None or config.get("partition") in PARTITION_MINUTES:
            data["partition"] = select_partition(config.get("partition"), args.partition, args.minutes)
        if args.mem is not None:
            if not re.fullmatch(r"[1-9][0-9]{0,7}[MGT]", args.mem):
                raise ValueError("expected positive host memory per node, e.g. --mem 128G")
            data["mem"] = args.mem
        path = args.script
        if path.is_absolute():
            path = path.relative_to(local)
        if ".." in path.parts or not path.name:
            raise ValueError("script must be inside the workspace")
        data.update(experiment=args.experiment, gpus=args.gpus, minutes=args.minutes,
                    script=path.as_posix(), argv=args.script_args)
        if not args.no_sync:
            source = local / path
            if source.resolve() != source or not source.is_file() or not 0 < source.stat().st_size <= 1048576:
                raise ValueError("expected a regular workspace Bash script up to 1 MiB")
            script = source.read_bytes()
            if b"\0" in script:
                raise ValueError("invalid Bash script")
            data["digest"] = hashlib.sha256(script).hexdigest()
        if args.action == "plan":
            return remote(host, data)
    with lock_workspace(local):
        if args.action == "sync" or not args.no_sync:
            report = sync(local, dest, host, config, args.config, data.get("script"))
            if args.action == "sync":
                print(json.dumps(report))
                return 0
        return remote(host, data)


def request(args, config):
    host = config.pop("host")
    if not re.fullmatch(r"[\w.@-]+", host) or host.startswith("-"):
        raise ValueError("invalid SSH destination")
    data = {"action": args.action, "config": config}
    if args.action == "start-campaign":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.name):
            raise ValueError("invalid campaign name")
        size = config["gpus_per_node"]
        if args.max_gpus < 1 or size < 1:
            raise ValueError("expected positive GPU limits")
        nodes = (args.max_gpus + size - 1) // size
        if nodes > config["max_nodes"] or args.max_gpus > config["max_gpus"]:
            prompt = (f"Approve {args.name} on {host} for this run only? "
                      f"{args.max_gpus} GPUs / {nodes} nodes "
                      f"(default {config['max_gpus']} GPUs / {config['max_nodes']} nodes). "
                      "Type the campaign name to confirm: ")
            if not sys.stdin.isatty():
                raise ValueError("raising limits requires interactive operator confirmation: " + prompt)
            print(prompt, file=sys.stderr, end="", flush=True)
            if sys.stdin.readline().strip() != args.name:
                raise ValueError("campaign not approved")
        data.update(name=args.name, max_gpus=args.max_gpus, max_nodes=nodes)
    elif getattr(args, "campaign", None) is not None:
        if not args.campaign:
            raise ValueError("expected campaign ID")
        data["campaign"] = args.campaign
    if args.action == "cancel":
        if not config.get("trial_scope") or not re.fullmatch(r"[1-9][0-9]{0,9}", args.job):
            raise ValueError("expected a single numeric trial job ID")
        data["job"] = args.job
    if args.action == "status" and getattr(args, "accounting_only", False):
        data["accounting_only"] = True
    if args.action == "logs":
        data.update(job=args.job, stream=args.stream)
    if args.action in ("sync", "plan", "submit", "pull"):
        return workspace_request(args, config, host, data)
    config.pop("local_workspace", None)
    return remote(host, data)


def main():
    bound = os.environ.get("FRONTIER_TRIAL_SITE")
    parser = argparse.ArgumentParser(prog="remote-slurm", description=__doc__, allow_abbrev=False)
    default = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "frontierai4s/slurm.json"
    if not bound:
        parser.add_argument("--config", type=Path, default=default)
    commands = parser.add_subparsers(dest="action", required=True)
    status = commands.add_parser("status")
    if not bound:
        start = commands.add_parser("start-campaign")
        start.add_argument("name")
        start.add_argument("--max-gpus", type=int, required=True)
        commands.add_parser("end-campaign").add_argument("campaign")
        status.add_argument("--campaign")
    if bound:
        commands.add_parser("cancel", help="withdraw one pending job in this trial").add_argument("job")
        status.add_argument("--accounting-only", action="store_true", help=argparse.SUPPRESS)
    logs = commands.add_parser("logs")
    logs.add_argument("job")
    logs.add_argument("--stream", choices=["stdout", "stderr", "srun"], default="stdout")
    for command in ("sync", "plan", "submit", "pull"):
        sub = commands.add_parser(command)
        if not bound:
            sub.add_argument("--workspace", type=Path, help="local code directory (default: current directory)")
            sub.add_argument("--workspace-id", help="stable name under the remote workspace root")
        if command == "pull":
            sub.add_argument("path", type=Path)
            sub.add_argument("--job", help="read from this job's OUTPUT_DIR")
            if not bound:
                sub.add_argument("--dest", type=Path)
            continue
        if command == "sync":
            continue
        sub.add_argument("--no-sync", action="store_true", help="use existing remote files")
        if not bound:
            sub.add_argument("--campaign")
        sub.add_argument("experiment")
        sub.add_argument("script", type=Path)
        sub.add_argument("--gpus", type=int, default=1)
        sub.add_argument("--minutes", type=int, default=60)
        sub.add_argument("--partition", choices=tuple(PARTITION_MINUTES),
                         help="batch (up to 240 minutes) or batch_short (up to 120 minutes)")
        sub.add_argument("--mem", type=str.upper, help="host RAM per node, e.g. 128G (M/G/T)")
        sub.add_argument("script_args", nargs="*")
    args = parser.parse_args()
    try:
        if bound:
            args.config = Path(bound)
            args.workspace = args.workspace_id = None
            args.dest = None
        config = json.loads(args.config.read_text())
        if bound:
            args.campaign = config.get("approved_campaign")
            if args.action == "pull":
                args.dest = Path(os.environ["FRONTIER_PULL_FILE"])
            if args.action in ("plan", "submit") and args.script.is_absolute():
                raise ValueError("use a script relative to the research directory")
        return request(args, config)
    except subprocess.CalledProcessError as exc:
        parser.error(f"workspace sync failed (exit {exc.returncode}), no job submitted")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
