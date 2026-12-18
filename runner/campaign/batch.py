"""Build a research queue and dispatch independent, restartable Slurm chains."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from . import core, slurm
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
    rows.sort(key=lambda r: (r["task"] != FIRST_TRACK, r["task"], core.AGENTS.index(r["agent"])))
    result = []
    for index, row in enumerate(rows, 1):
        group = "first" if row["task"] == FIRST_TRACK else "remaining"
        if batch in ("all", group):
            result.append(dict(index=index, batch=group, **row, **resources[row["task"]],
                               verifier_gpus=row["gpus"], verifier_gpu_type=row["gpu_type"],
                               allocation_minutes=240, drain_minutes=15, scoring="deferred"))
    return result


def summary(rows):
    cap = Decimal(rows[0]["inference_usd"])
    return dict(runs=len(rows), tracks=len({r["task"] for r in rows}), gpus_per_run=rows[0]["gpus"], gpu_type=rows[0]["gpu_type"],
                inference_usd_per_run=str(cap), total_inference_usd=str(cap * len(rows)),
                per_agent_usd={a: str(cap * sum(r["agent"] == a for r in rows)) for a in core.AGENTS})


def write_plan(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    # The planning files contain no credentials and do not freeze a live campaign.
    fields = ("index", "batch", "name", "agent", "harness", "model", "reasoning", "task",
              "task_version", "gpus", "gpu_type", "inference_usd", "gpu_hourly_usd",
              "recommended_cpus", "recommended_memory_mb", "allocation_minutes", "drain_minutes",
              "verifier_gpus", "verifier_gpu_type", "verifier_timeout_seconds", "scoring")
    with (folder / "runs.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "plan.json").open("w") as f:
        json.dump(dict(summary=summary(rows), runs=rows), f, indent=2)
        f.write("\n")


def blockers(rows, root, site=None):
    """Read only metadata. Docker and device checks belong on the compute node."""
    errors = []
    for agent in core.AGENTS:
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
        for task in sorted({r["task"] for r in rows}):
            if site and site.get("backend", "docker") != "docker":
                try:
                    slurm.pyxis.settings(site, task, slurm.shared)
                except (KeyError, ValueError, OSError, TypeError) as exc:
                    errors.append(f"{task} Pyxis configuration: {exc}")
                continue
            path = envs / (task + ".env")
            if not path.is_file() or not os.access(path, os.R_OK):
                errors.append(f"missing readable {path}")
    return errors


def dispatch(rows, parallel, run):
    """Do not enqueue further trials after a failure. Let active chains finish."""
    pending = iter(rows)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        active = set()
        while True:
            while len(active) < parallel:
                row = next(pending, None)
                if row is None:
                    break
                active.add(pool.submit(run, row))
            if not active:
                return
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()


def launch(args, config, rows):
    if os.environ.get("SLURM_JOB_ID"):
        raise ValueError("launch the controller outside an allocation")
    if not args.site:
        raise ValueError("provide --site with an existing shared job registry")
    root = slurm.shared(args.root)
    slurm.shared(core.HERE)
    site = slurm.read(args.site)
    if not slurm.shared(site["root"]).is_dir():
        raise ValueError("missing shared job registry")
    os.umask(0o077)
    folder = root / "campaigns" / config["name"]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        core.freeze(root, config, core.plan(config))
        resume, fresh = [], []
        for row in rows:
            out = root / "results" / row["name"]
            if out.exists():
                chain = slurm.read(out / "slurm/chain.json")
                if chain["config"] != config or chain["registry"] != str(slurm.shared(site["root"])):
                    raise ValueError(f"existing run has different settings {row['name']}")
                if chain["finished"]:
                    report = slurm.read(out / "budget.json")
                    if report["trial"] != row["name"] or report["budget_valid"] is not True:
                        raise ValueError(f"invalid completed run {row['name']}")
                    continue
                resume.append(row)
            else:
                fresh.append(row)

        def follow(row):
            # Each controller owns a process, cwd and per-trial lock. The shared
            # scheduler lock serializes queue inspection and admission across all.
            print("Following", row["name"], flush=True)
            subprocess.run([sys.executable, core.HERE / "slurm_campaign.py", "follow",
                            "--root", root, "--run", row["name"], "--site", args.site.resolve(),
                            "--config", args.config.resolve()], check=True)

        dispatch(resume + fresh, args.parallel, follow)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "launch"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("campaign.json"))
    parser.add_argument("--batch", choices=BATCHES)
    parser.add_argument("--root", type=Path, default=os.environ.get("EVAL_ROOT") or None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.submit and args.action != "launch":
        parser.error("--submit only applies to launch")
    if args.action == "launch" and not args.batch:
        parser.error("select --batch first, remaining or all")
    config = slurm.read(args.config)
    rows = queue(config, args.batch or "all")
    errors = blockers(rows, args.root, slurm.read(args.site) if args.site else None)
    if args.output:
        write_plan(rows, args.output)
    print(json.dumps(dict(**summary(rows), blockers=errors, parallel=args.parallel,
                          submit=args.submit and not errors), indent=2), flush=True)
    if args.action == "prepare":
        return
    if errors:
        raise SystemExit(1)
    if args.submit:
        launch(args, config, rows)
