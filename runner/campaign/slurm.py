"""Sequential, restartable Slurm allocations for one campaign trial."""
import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid

from . import core as campaign, pyxis
from harbor_ext.budget import AccountingError, digest, decimal
import slurm_controller as scheduler
from slurm_resources import allocation
from compute import check_indices

HERE = Path(__file__).resolve().parents[1]
LUSTRE = Path("/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_monai/JHU/YT_ENV/zifeng")


def read(path):
    return json.loads(path.read_text())


def shared(path):
    path = Path(path).resolve()
    if LUSTRE not in path.parents:
        raise ValueError(f"expected a path under {LUSTRE}")
    return path


def selected(config, name):
    if config == pyxis.SMOKE and name == pyxis.NAME:
        return [pyxis.ROW], pyxis.ROW
    rows = campaign.plan(config)
    for agent in campaign.AGENTS:
        campaign.validate(next(row for row in rows if row["agent"] == agent))
    row = next((r for r in rows if r["name"] == name), None)
    if not row:
        raise ValueError("select an exact name from campaign.py plan")
    return rows, row


def validate_handoff(path, report, segment):
    state = read(path)
    if (report["segment"] != segment or report["stop_reason"] != "segment_end"
            or report["accounting_complete"] is not True or report["inflight_usage_unreconciled"]
            or state["job"] != segment["job"] or state["number"] != segment["number"]
            or state["identity"]["trial"] != report["trial"] or state["turn"] != report["invocations"]
            or state["cost"] != report["api_cost_decimal"]
            or decimal(state["cost"], "spend", allow_zero=True) >= decimal(report["stop_threshold_usd"], "threshold")):
        raise ValueError("unverified budget handoff")
    return digest(path)


def worker(root, config, name, number):
    """Only invoked under srun. Use the scheduler clock, including setup time."""
    job = os.environ["SLURM_JOB_ID"]
    gpu = os.environ.get("SLURM_STEP_GPUS") or os.environ["SLURM_JOB_GPUS"]
    if not job.isdecimal() or os.environ.get("SLURM_JOB_NUM_NODES") != "1":
        raise ValueError("need one allocated node and a numeric job ID")
    if os.getenv("SLURM_JOB_END_TIME"):
        end = int(os.environ["SLURM_JOB_END_TIME"])
    else:
        from datetime import datetime
        stamp = subprocess.check_output(["squeue", "-h", "-j", job, "-o", "%e"], text=True)
        end = int(datetime.fromisoformat(stamp.strip()).timestamp())
    smoke = config == pyxis.SMOKE
    if end <= time.time() + (60 if smoke else 900) or end > time.time() + 14400 + 5:
        raise ValueError("unexpected allocation end time")
    rows, row = selected(config, name)
    out = root / "results" / name
    state = out / "slurm"
    chain = read(state / "chain.json")
    current = chain["jobs"][-1]
    if (len(chain["jobs"]) != number or current["name"] != os.environ["SLURM_JOB_NAME"]
            or current.get("id") not in (None, job)
            or current.get("done") or chain["config"] != config):
        raise ValueError("unexpected or stale allocation")
    spec = chain.get("pyxis")
    if not smoke:
        campaign.freeze(root, config, rows, create=False)
    if spec:
        # Slurm reports physical IDs. A cgroup can remap them to CUDA ordinals
        # starting at zero. The native entry point validates visible count and SKU.
        check_indices(gpu, row["gpus"])
    else:
        campaign.check_gpu(gpu, row["gpu_type"], row["gpus"])
    if smoke:
        if not spec:
            raise ValueError("missing Pyxis smoke configuration")
        env = os.environ.copy()
    elif spec:
        env = campaign.environment(row, root, gpu)
    else:
        env = campaign.preflight(row, root, gpu)
    physical = f"{name}-seg{number:04d}"
    segment = dict(number=number, job=job, stop_epoch=end-(30 if smoke else 600),
                   previous_sha256=chain.get("checkpoint"))
    previous = ""
    if number > 1:
        previous = root / "results" / f"{name}-seg{number-1:04d}" / "agent/continuation.json"
        if (not segment["previous_sha256"] or digest(previous) != segment["previous_sha256"]
                or (state / "workspace").stat().st_ino != chain["workspace"]
                or not any((state / "workspace").iterdir())
                or not (root / "research" / name).is_dir()):
            raise ValueError("missing or changed workspace or previous checkpoint")
    env.update(FRONTIER_LOGICAL_TRIAL=name, FRONTIER_STATE_DIR=str(state),
               FRONTIER_SEGMENT=json.dumps(segment), FRONTIER_PREVIOUS=str(previous))
    actual = allocation()
    env.update(FRONTIER_SLURM_CPUS=str(actual["cpus"] or 0),
               FRONTIER_SLURM_MEMORY_MB=str(actual["memory_mb"] or 0))
    scheduler.save(state / f"start-{number}.json", dict(segment, host=socket.gethostname(),
                                                        gpu=gpu, trial=physical, allocation=actual))
    result = root / "results" / physical
    if spec:
        pyxis.run(spec, row, env, state, result, segment, previous, smoke)
    else:
        subprocess.run([HERE / "run.sh", row["task"], physical], env=env, check=True)
    report = read(result / "budget.json")
    if report["trial"] != name or report["segment"] != segment:
        raise ValueError("wrong trial or job")
    checkpoint = None
    if report["stop_reason"] == "segment_end":
        checkpoint = validate_handoff(result / "agent/continuation.json", report, segment)
        if not any((state / "workspace").iterdir()):
            raise ValueError("workspace volume not populated")
    elif report["budget_valid"] is not True:
        raise ValueError("invalid terminal budget")
    else:
        for item in ("submission", "agent", "notes", "trial.log"):
            if (result / item).exists():
                (out / item).symlink_to(result / item)
    with (out / "budget-usage.jsonl").open("ab") as combined:
        with (result / "budget-usage.jsonl").open("rb") as events:
            shutil.copyfileobj(events, combined)
    scheduler.save(out / "budget.json", report)
    scheduler.save(state / f"finish-{number}.json",
                   dict(job=job, number=number, checkpoint=checkpoint, reason=report["stop_reason"],
                        cost=report["api_cost_decimal"], elapsed=report["elapsed_seconds"]))


def advance(chain, state, record):
    """Only sacct COMPLETED + a matching durable finish record may advance."""
    entry = chain["jobs"][-1]
    number = len(chain["jobs"])
    if (record["name"] != entry["name"] or not record["id"]
            or record["state"] != "COMPLETED" or entry.get("id") not in (None, record["id"])):
        raise ValueError("previous allocation not confirmed complete")
    finish = read(state / f"finish-{number}.json")
    if (finish["job"] != record["id"] or finish["number"] != number
            or bool(finish["checkpoint"]) != (finish["reason"] == "segment_end")
            or finish["reason"] not in ("segment_end", "api_budget", "agent_exit")
            or (number > 1 and decimal(finish["cost"], "spend", allow_zero=True)
                < decimal(chain["jobs"][-2]["cost"], "prior spend", allow_zero=True))):
        raise ValueError("inconsistent completion record")
    entry.update(finish, done=True, id=record["id"])
    chain.update(checkpoint=finish["checkpoint"], finished=not finish["checkpoint"])
    scheduler.save(state / "chain.json", chain)


def follow(root, config, name, site):
    if os.getenv("SLURM_JOB_ID"):
        raise ValueError("run the lightweight controller outside an allocation")
    rows, row = selected(config, name)
    site["root"] = str(shared(site["root"]))
    site["max_nodes"] = min(4, site["max_nodes"])
    if row["gpus"] > min(site["gpus_per_node"], site["max_gpus"]):
        raise ValueError("compute profile exceeds the per-node or shared GPU limit")
    if "gpu_constraints" in site:
        site["constraint"] = site["gpu_constraints"][row["gpu_type"]]
    # Only a known, shared admission registry can authorize a new allocation.
    if not Path(site["root"]).is_dir():
        raise ValueError("configure the existing shared Slurm registry")
    if (root / "trials" / name).exists() or (root / ".budget-trials" / name).exists():
        raise ValueError("standalone trial name already consumed")
    smoke = config == pyxis.SMOKE
    spec = pyxis.settings(site, row["task"], shared)
    if smoke:
        if not spec or spec.get("mounts"):
            raise ValueError("smoke requires Pyxis without external inputs")
    else:
        campaign.freeze(root, config, rows)
    out = root / "results" / name
    state = out / "slurm"
    if not out.exists():
        out.mkdir(parents=True)
        (out / "task").write_text(row["task"] + "\n")
        (out / "tasks_dir").write_text(str(campaign.TASKS) + "\n")
        (out / "submissions").mkdir()
        state.mkdir()
        (state / "workspace").mkdir()
        (state / "sessions").mkdir()
        research = root / "research" / name
        research.mkdir(parents=True)
        if not spec:
            # Docker images may use a different UID. Pyxis uses the caller's UID.
            (state / "sessions").chmod(0o777)
            research.chmod(0o777)
        scheduler.save(state / "chain.json", dict(config=config, jobs=[], finished=False, pyxis=spec,
                       workspace=(state / "workspace").stat().st_ino, registry=site["root"]))
    with (state / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        chain = read(state / "chain.json")
        if chain["config"] != config or chain["registry"] != site["root"] or chain.get("pyxis") != spec:
            raise ValueError("changed campaign, backend, image, mounts or admission registry")
        while not chain["finished"]:
            jobs = chain["jobs"]
            if jobs and not jobs[-1].get("done"):
                last = jobs[-1]
                scheduler.run(dict(action="status", config=site))
                record = read(Path(site["root"]) / last["name"] / "record.json")
                if record["id"] and not last.get("id"):
                    last.update(id=record["id"])
                    scheduler.save(state / "chain.json", chain)
                if record["state"] not in scheduler.TERMINAL:
                    time.sleep(3 if smoke else 30)
                    continue
                advance(chain, state, record)
                continue
            number = len(jobs) + 1
            if smoke and number > 2:
                raise ValueError("smoke must finish in two allocations")
            if number > 1:
                checkpoint = root / "results" / f"{name}-seg{number-1:04d}" / "agent/continuation.json"
                if not checkpoint.is_file() or not chain["checkpoint"]:
                    raise ValueError("previous checkpoint missing")
            request = "campaign-" + uuid.uuid4().hex[:16]
            script = shlex.join(["python3", str(HERE / "slurm_campaign.py"), "worker",
                                 "--root", str(root), "--run", name, "--number", str(number)])
            # Record intent before launching. Recovery never resubmits an unknown job.
            def reserve(job_name):
                jobs.append(dict(name=job_name, number=number))
                scheduler.save(state / "chain.json", chain)
            result = scheduler.run(dict(action="submit", experiment=request, smoke=smoke,
                                        minutes=8 if smoke else 240, gpus=row["gpus"],
                                        script=base64.b64encode((script+"\n").encode()).decode(),
                                        config=site), reserve=reserve)
            if result.get("blocked") and jobs and not jobs[-1].get("done") and result.get("name"):
                # srun may still be entering the queue. Reconcile this exact
                # reservation before doing anything else.
                print("Waiting for Slurm registration", result["name"], flush=True)
                continue
            if result.get("blocked"):
                if result["blocked"] == ["GPU or node limit exceeded"]:
                    print("Capacity reached; waiting for", [j["id"] for j in result["active"]], flush=True)
                    time.sleep(60)
                    continue
                raise ValueError(result["blocked"])
            print(result["name"], result["id"], flush=True)
        print("Finished", name, chain["jobs"][-1]["reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "follow", "worker", "smoke"])
    parser.add_argument("--config", type=Path, default=HERE / "campaign/campaign.json")
    parser.add_argument("--site", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--number", type=int)
    args = parser.parse_args()
    if args.action == "plan":
        row = next((r for r in campaign.plan(read(args.config)) if r["name"] == args.run), None)
        if not row:
            parser.error("unknown campaign run")
        print(json.dumps(dict(trial=row, nodes=1, time="4:00:00", drain_minutes=15,
                              checkpoint_minutes=10, submit=False), indent=2))
        return
    os.umask(0o077)
    print(socket.gethostname(), Path.cwd(), flush=True)
    shared(HERE)
    if not args.root or (args.action != "worker" and not args.site):
        parser.error("provide --root and, for follow, --site")
    root = shared(args.root)
    os.environ["EVAL_ROOT"] = str(root)
    if args.action == "worker":
        if not args.number or args.number < 1 or Path(args.run).name != args.run:
            raise ValueError("invalid segment")
        config = read(root / "results" / args.run / "slurm/chain.json")["config"]
        worker(root, config, args.run, args.number)
    else:
        if args.action == "smoke":
            if args.run != pyxis.NAME:
                raise ValueError(f"use --run {pyxis.NAME}")
            follow(root, pyxis.SMOKE, args.run, read(args.site))
            pyxis.verify_smoke(root)
        else:
            follow(root, read(args.config), args.run, read(args.site))


def cli():
    try:
        main()
    except (AccountingError, ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
