"""Plan and dispatch local or remote research trials."""
import argparse
import csv
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tomllib

from . import core
from harbor_ext import budget

FIRST_TRACK = "surface-code-decoding"
BATCHES = ("first", "remaining", "all")


def queue(config, batch):
    rows = core.plan(config)
    resources = {}
    for task in sorted({r["task"] for r in rows}):
        task_dir = core.TASKS / task
        with (task_dir / "task.toml").open("rb") as f:
            spec = tomllib.load(f)
        verifier = spec["verifier"]
        resources[task] = dict(
            task_version=spec["task"]["version"],
            verifier_timeout_seconds=int(verifier["timeout_sec"]),
        )
    if FIRST_TRACK not in resources:
        raise ValueError("first track is missing")
    # Interleave agents so each track has four comparable runs.
    rows.sort(key=lambda r: (r["task"] != FIRST_TRACK, r["task"], (core.AGENTS + ("codex",)).index(r["agent"])))
    result = []
    for index, row in enumerate(rows, 1):
        group = "first" if row["task"] == FIRST_TRACK else "remaining"
        if batch in ("all", group):
            result.append(dict(index=index, batch=group, **row, **resources[row["task"]],
                               verifier_gpus=row["gpus"], verifier_gpu_type=row["gpu_type"],
                               scoring="deferred"))
    return result


def summary(rows):
    shared = "total_usd" in rows[0]
    cap = Decimal(rows[0]["total_usd" if shared else "inference_usd"])
    return dict(runs=len(rows), tracks=len({r["task"] for r in rows}), backend=rows[0].get("backend", "local"),
                max_gpus=rows[0].get("max_gpus"), gpus_per_run=0 if rows[0].get("backend") == "remote-slurm" else rows[0]["gpus"], gpu_type=rows[0]["gpu_type"],
                **(dict(total_usd_per_run=str(cap), campaign_usd=str(cap * len(rows))) if shared else
                   dict(inference_usd_per_run=str(cap), total_inference_usd=str(cap * len(rows)))),
                per_agent_usd={a: str(cap * sum(r["agent"] == a for r in rows)) for a in dict.fromkeys(r["agent"] for r in rows)})


def write_plan(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    # The planning files contain no credentials and do not freeze a live campaign.
    fields = ("index", "batch", "name", "agent", "harness", "model", "reasoning", "task",
              "task_version", "backend", "max_gpus", "gpus", "gpu_type", "total_usd", "inference_usd", "gpu_hourly_usd",
              "verifier_gpus", "verifier_gpu_type", "verifier_timeout_seconds", "scoring")
    with (folder / "runs.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "plan.json").open("w") as f:
        json.dump(dict(summary=summary(rows), runs=rows), f, indent=2)
        f.write("\n")


def blockers(rows, root):
    """Check configuration and data paths without requiring a GPU or Docker."""
    errors = []
    for agent in dict.fromkeys(r["agent"] for r in rows):
        row = next(r for r in rows if r["agent"] == agent)
        missing = [k for k in ("model", "reasoning", "base_url", "edition", "source", "input", "output")
                   if k in row and not row[k].strip()]
        if missing:
            errors.append(f"{agent} missing {', '.join(missing)}")
            continue
        try:
            core.validate(row)
        except (ValueError, budget.AccountingError) as exc:
            errors.append(f"{agent} {exc}")
    if root is None or not root.is_absolute():
        errors.append("set an absolute --root or EVAL_ROOT to check prepared data")
    else:
        envs = Path(os.environ.get("ENVS_DIR") or root / "envs")
        if rows[0].get("backend") == "remote-slurm":
            from . import remote
            for row in {r["task"]: r for r in rows}.values():
                try:
                    remote.site(row)
                except (ValueError, OSError, KeyError) as exc:
                    errors.append(str(exc))
            return errors
        for task in sorted({r["task"] for r in rows}):
            path = envs / (task + (".apptainer.json" if rows[0].get("backend") == "apptainer" else ".env"))
            if not path.is_file() or not os.access(path, os.R_OK):
                errors.append(f"missing readable {path}")
    return errors


def launch(args, config, rows):
    root = args.root
    folder = root / "campaigns" / config["name"]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for row in rows:
            out = root / "results" / row["name"]
            if not out.exists():
                pending.append(row)
                continue
            if "total_usd" in row:
                from .remote import require_settled
                require_settled(out, row)
            ledger = out / "budget.json"
            report = json.loads(ledger.read_text()) if ledger.is_file() else {}
            if (report.get("trial") != row["name"] or report.get("budget_valid") is not True
                    or not (folder / "manifest.json").exists()
                    or len(core.picks(out / "submissions", "final", 1)) != 1):
                raise ValueError(f"inspect incomplete or untracked trial {row['name']} before relaunch")
        if not pending:
            core.freeze(root, config, core.plan(config), create=False)
            return
        if pending[0].get("backend") != "remote-slurm":
            core.check_gpu(args.gpu, pending[0]["gpu_type"], pending[0]["gpus"])
        # Check every selected provider before spending on the first one.
        checks = pending if pending[0].get("backend") == "apptainer" else {r["agent"]: r for r in pending}.values()
        for row in checks:
            core.preflight(row, root, args.gpu)
        core.freeze(root, config, core.plan(config))
        for row in pending:
            print("Running", row["name"], flush=True)
            core.run_trial(row, core.environment(row, root, args.gpu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "launch"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("campaign.json"))
    parser.add_argument("--batch", choices=BATCHES)
    parser.add_argument("--root", type=Path, default=os.environ.get("EVAL_ROOT") or None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", default=os.getenv("GPU_IDS") or "0", help="local physical GPU indices")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.submit and args.action != "launch":
        parser.error("--submit only applies to launch")
    if args.action == "launch" and not args.batch:
        parser.error("select --batch first, remaining or all")
    config = json.loads(args.config.read_text())
    rows = queue(config, args.batch or "all")
    errors = blockers(rows, args.root)
    if args.output:
        write_plan(rows, args.output)
    print(json.dumps(dict(**summary(rows), blockers=errors, gpu=args.gpu,
                          submit=args.submit and not errors), indent=2), flush=True)
    if args.action == "prepare":
        return
    if errors:
        raise SystemExit(1)
    if args.submit:
        launch(args, config, rows)
