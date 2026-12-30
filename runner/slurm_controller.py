"""Remote Slurm admission and accounting. Invoked by slurm.py over stdin."""
import base64
import hashlib
import datetime
from decimal import Decimal, InvalidOperation
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid

TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
            "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


def query(*argv):
    return subprocess.check_output(argv, text=True, timeout=30).splitlines()


def queue():
    fields = "JobID:32|,Name:64|,State:32|,NumNodes:12|,tres-alloc:256|,tres-per-node:80|,NodeList:100"
    for line in query("squeue", "--me", "--all", "--noheader", "-O", fields):
        jid, name, state, nodes, tres, per_node, hosts = map(str.strip, line.split("|"))
        if not tres or len(tres) >= 256 or not re.search(r"\bcpu=\d+", tres):
            raise ValueError(f"cannot verify resources for {jid}")
        gpu = re.search(r"(?:^|,)gres/gpu=(\d+)", tres)
        if not gpu and "gpu" not in tres + per_node:
            continue
        yield jid, name, state, int(nodes), hosts, int(gpu[1]) if gpu else None


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def reconcile(root, config):
    paths = list(root.glob("fa-*/record.json"))
    records = {p.parent.name: json.loads(p.read_text()) for p in paths}
    active = {k: v for k, v in records.items() if v["state"] not in TERMINAL}
    seen, blocked = set(), []
    for jid, name, state, nodes, hosts, gpus in queue():
        job = records.get(name)
        if job is None:
            if jid not in config.get("external_job_ids", []):
                blocked.append(f"unclassified GPU job {jid}")
            continue
        if job["id"] not in (None, jid) or name in seen or nodes != 1 or gpus != job["gpus"]:
            blocked.append(f"allocation mismatch for {jid}")
            continue
        seen.add(name)
        job.update(id=jid, state=state if state not in TERMINAL else "DRAINING", hosts=hosts)
        active[name] = job
        save(root / name / "record.json", job)
    missing = active.keys() - seen
    if missing:
        start = min(active[name]["created"] for name in missing)
        rows = query("sacct", "-X", "-nP", "-u", getpass.getuser(), "-S", start,
                     "--name=" + ",".join(sorted(missing)), "-o", "JobIDRaw,JobName%64,State")
        for line in rows:
            jid, name, state = line.split("|")
            if name not in missing:
                continue
            job = records[name]
            if job["id"] not in (None, jid):
                blocked.append(f"ambiguous job {name}")
                continue
            job.update(id=jid, state=state.split()[0])
            save(root / name / "record.json", job)
            if job["state"] in TERMINAL:
                active.pop(name, None)
        for name in missing & active.keys():
            blocked.append(f"unconfirmed allocation {name}")
    finished = sorted((j for j in records.values() if j["state"] in TERMINAL),
                      key=lambda j: j["created"], reverse=True)
    if config.get("trial_scope"):
        # Admission always counts the entire registry. Expose only this trial's jobs.
        scope = config["trial_scope"]
        visible = [j for j in active.values() if j.get("scope") == scope]
        recent = [j for j in finished if j.get("scope") == scope]
    else:
        visible, recent = list(active.values()), finished[:5]
    return dict(active=visible, recent=recent, blocked=blocked, nodes=len(active),
                gpus=sum(j["gpus"] for j in active.values()),
                max_gpus=config["max_gpus"], max_nodes=config["max_nodes"])


def launch(root, req, name, command, workspace):
    source = workspace / req["script"]
    if (not workspace.is_dir() or workspace.resolve() != workspace or
            not source.is_relative_to(workspace) or source.resolve() != source or
            not source.is_file() or not 0 < source.stat().st_size <= 1048576):
        raise ValueError("missing or unsafe remote script, run sync first")
    script = source.read_bytes()
    if b"\0" in script or ("digest" in req and hashlib.sha256(script).hexdigest() != req["digest"]):
        raise ValueError("invalid or stale remote script, sync again")
    work = root / name
    env = os.environ.copy()
    # Publish a complete launch directory only after all writes succeed.
    # Pyxis provides its own HF and Torch paths inside the cache mount.
    with tempfile.TemporaryDirectory(dir=root, prefix=".launch-") as tmp:
        stage = Path(tmp)
        folders = {"XDG_CACHE_HOME": "cache", "TMPDIR": "tmp", "OUTPUT_DIR": "output"}
        if req["config"].get("trial_scope"):
            (stage / "worker.py").write_text(req["worker"])
        else:
            folders.update(HF_HOME="hf", TORCH_HOME="torch")
        for key, folder in folders.items():
            (stage / folder).mkdir()
            env[key] = str(work / folder)
        (stage / "run.sh").write_bytes(script)
        job = dict(name=name, scope=req["config"].get("trial_scope"), campaign=req.get("campaign"),
                   id=None, state="SUBMITTING", gpus=req["gpus"], minutes=req["minutes"],
                   created=datetime.datetime.now().isoformat(timespec="seconds"),
                   directory=str(work), workspace=str(workspace), command=command)
        if "mem" in req:
            job["mem"] = req["mem"]
        job["partition"] = req["config"].get("partition")
        save(stage / "record.json", job)
        (stage / "srun.log").touch()
        stage.rename(work)
    with (work / "srun.log").open("wb") as log:
        try:
            subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            job["state"] = "FAILED"
            save(work / "record.json", job)
            raise
    # The controller can see the allocation before the compute task starts.
    for delay in (0.5, 1, 2):
        time.sleep(delay)
        report = reconcile(root, req["config"])
        job = json.loads((work / "record.json").read_text())
        if job["id"]:
            break
    if report["blocked"]:
        job["blocked"] = report["blocked"]
    return job


def campaign_limits(root, req):
    """One active run per shared ledger. Called under the admission lock."""
    path = root / ".campaign.json"
    current = json.loads(path.read_text()) if path.exists() else None
    if req["action"] == "start-campaign":
        if current:
            raise ValueError(f"end the active campaign first: {current['id']}")
        campaign = dict(id=req["name"] + "-" + uuid.uuid4().hex, max_nodes=req["max_nodes"],
                        max_gpus=req["max_gpus"], started=datetime.datetime.now().isoformat())
        save(path, campaign)
        return campaign
    if req.get("campaign"):
        if not current or current["id"] != req["campaign"]:
            raise ValueError("unknown or ended campaign")
        if req["action"] == "end-campaign":
            path.rename(root / (".ended-" + current["id"] + ".json"))
            return {"ended": current["id"]}
        req["config"].update(max_nodes=current["max_nodes"], max_gpus=current["max_gpus"])
    return None


def read_artifact(root, req):
    if req.get("job") is not None:
        matches = [p.parent for p in root.glob("fa-*/record.json")
                   if json.loads(p.read_text())["id"] == req["job"]]
        if len(matches) != 1:
            raise ValueError("unknown or ambiguous job ID")
        base = matches[0]
        scope = req["config"].get("trial_scope")
        if scope and json.loads((base / "record.json").read_text()).get("scope") != scope:
            raise ValueError("job is outside this trial")
        if req["action"] == "pull":
            base = base / "output"
    else:
        base = root / "workspaces" / req["workspace"]
    logs = req["action"] == "logs"
    path = base / (req["stream"] + ".log" if logs else req["path"])
    if not path.is_relative_to(base) or path.resolve() != path or not path.is_file():
        raise ValueError("missing or unsafe artifact")
    with path.open("rb") as file:
        if logs:
            file.seek(max(0, path.stat().st_size - 65536))
            return {"tail": file.read(65536).decode(errors="replace")}
        limit = req["config"].get("max_file_bytes", 8 * 1024 * 1024)
        if type(limit) is not int or limit < 1 or path.stat().st_size > limit:
            raise ValueError("artifact exceeds file limit")
        content = file.read(limit + 1)
        if len(content) > limit:
            raise ValueError("artifact grew beyond file limit")
        return {"content": base64.b64encode(content).decode()}


def usage(report):
    jobs = report["recent"] + report["active"]
    known = {j["id"]: j for j in jobs if j["id"] and j["id"].isdecimal()}
    measured = {}
    if known:
        for line in query("sacct", "-X", "-nP", "-j", ",".join(known),
                          "-o", "JobIDRaw,JobName%64,ElapsedRaw,AllocTRES,State"):
            jid, name, seconds, resources, state = line.split("|")
            if jid not in known or name != known[jid]["name"] or not seconds.isdecimal():
                continue
            match = re.search(r"(?:^|,)gres/gpu=(\d+)", resources)
            if match and state.split()[0] in TERMINAL:
                measured[jid] = int(match[1]) * int(seconds)
            elif not resources and state.startswith("CANCELLED") and int(seconds) == 0:
                measured[jid] = 0
    report["gpu_seconds"] = sum(measured.values())
    report["usage_complete"] = not report["active"] and len(measured) == len(jobs)
    for job in jobs:
        job["gpu_seconds"] = measured.get(job["id"])


def shared_budget(report, config, request_seconds=0):
    """Called under the same lock as launch. Keep missing sacct entries reserved."""
    spec = config["shared_budget"]
    try:
        limit, rate, api = (Decimal(str(spec[k])) for k in ("total_usd", "gpu_hourly_usd", "api_cost_usd"))
        if not all(x.is_finite() for x in (limit, rate, api)) or limit <= 0 or rate <= 0 or api < 0:
            raise ValueError("invalid budget")
    except InvalidOperation as exc:
        raise ValueError("invalid budget") from exc
    held = sum(j["gpus"] * j["minutes"] * 60 for j in report["active"] + report["recent"]
               if j["gpu_seconds"] is None)
    spent = rate * report["gpu_seconds"] / 3600
    reserved = rate * held / 3600
    available = limit * Decimal("0.95") - api - spent - reserved
    report["budget"] = dict(total_usd=str(limit), api_cost_usd=str(api), gpu_cost_usd=str(spent),
                            reserved_usd=str(reserved), available_usd=str(available),
                            headroom_usd=str(limit * Decimal("0.05")))
    if request_seconds and request_seconds * rate / 3600 > available:
        report["blocked"].append("insufficient shared budget for requested GPU wall time")


def gpu_count(field):
    # Ignore device indices such as (IDX:0-3,6).
    entries = re.sub(r"\([^)]*\)", "", field).split(",")
    return sum(int(e.rsplit(":", 1)[1]) for e in entries if e.startswith("gpu:"))


def free_gpu_nodes(partition):
    """Count exact free GPU slots per usable node, excluding planned/draining nodes."""
    args = ["sinfo", "-N", "-h", "-O", "StateLong:48|,Gres:256|,GresUsed:512|,Memory:24|,AllocMem:24"]
    if not partition or "," in partition:
        # Avoid double counting nodes shared across partitions.
        return None, None
    args.extend(["--partition", partition])
    counts, max_ram = {}, {}
    for line in subprocess.check_output(args, text=True, timeout=5).splitlines():
        state, capacity, used, *ram = map(str.strip, line.split("|"))
        if state.lower() not in ("idle", "mixed"):
            continue
        if state.lower() == "mixed" and "gpu:" not in used:
            continue
        free = gpu_count(capacity) - gpu_count(used)
        if free > 0:
            counts[str(free)] = counts.get(str(free), 0) + 1
            if len(ram) == 2 and all(v.isdecimal() for v in ram):
                available = max(0, int(ram[0]) - int(ram[1]))
                max_ram[str(free)] = max(max_ram.get(str(free), 0), available)
    return counts, max_ram or None


PARTITION_MINUTES = {"batch": 240, "batch_short": 120}


def select_partition(default, requested, minutes):
    """Restrict overrides to the two batch queues on sites using this pair."""
    if requested is not None and (default not in PARTITION_MINUTES or requested not in PARTITION_MINUTES):
        raise ValueError("partition override requires a batch or batch_short site and target")
    selected = requested or default
    limit = PARTITION_MINUTES.get(selected, 240)
    if type(minutes) is not int or not 1 <= minutes <= limit:
        raise ValueError(f"{selected} requires 1–{limit} minutes")
    return selected


def queue_counts():
    """One anonymous snapshot. A multi-partition request competes in each named queue."""
    stats = {p: dict(pending=0, running=0, pending_reasons={}) for p in PARTITION_MINUTES}
    rows = subprocess.check_output(
        ["squeue", "-h", "-p", ",".join(PARTITION_MINUTES), "-t", "PENDING,RUNNING",
         "-o", "%P|%T|%r"], text=True, timeout=5)
    for line in rows.splitlines():
        partitions, state, reason = map(str.strip, line.split("|", 2))
        if state not in ("PENDING", "RUNNING"):
            raise ValueError("unexpected queue state")
        for p in set(partitions.split(",")).intersection(stats):
            stats[p][state.lower()] += 1
            if state == "PENDING":
                # Do not expose free-form job descriptions or lists of unavailable nodes.
                key = reason.split(",", 1)[0]
                if not re.fullmatch(r"[A-Za-z]{1,64}", key):
                    key = "Other"
                reasons = stats[p]["pending_reasons"]
                reasons[key] = reasons.get(key, 0) + 1
    return stats


def placement(partition):
    try:
        counts, memory = free_gpu_nodes(partition)
    except (OSError, ValueError, subprocess.SubprocessError):
        counts, memory = None, None
    return dict(free_nodes_by_available_gpus=counts, max_unallocated_ram_mib_by_available_gpus=memory)


def queue_hints(report, partition, scope):
    """Optional placement hints. Never block accounting on scheduler telemetry."""
    cluster = report["cluster"] = dict(
        partition=partition, free_nodes_by_available_gpus=None,
        max_unallocated_ram_mib_by_available_gpus=None,
        memory_hint="Optional --mem 128G on plan and submit sets host RAM per node. "
                    "Size for peak usage. Omitting it may reserve all node memory.")
    default_capacity = placement(partition)
    cluster.update(default_capacity)
    if partition in PARTITION_MINUTES:
        cluster["partition_hint"] = (
            "Choose --partition batch (up to 240 min) or --partition batch_short (up to 120 min) "
            "on both plan and submit. Compare pending reasons and capacity. Queues share nodes.")
        try:
            queues = queue_counts()
        except (OSError, ValueError, subprocess.SubprocessError):
            queues = {}
        options = cluster["partitions"] = {}
        for p, limit in PARTITION_MINUTES.items():
            capacity = default_capacity if p == partition else placement(p)
            options[p] = dict(max_minutes=limit, queue=queues.get(p), **capacity)
        for job in report["active"]:
            if "partition" not in job:
                job["partition"] = next((arg.split("=", 1)[1] for arg in job.get("command", [])
                                         if arg in ("--partition=batch", "--partition=batch_short")), None)
    pending = {j["id"]: j for j in report["active"] if j["state"] == "PENDING" and j["id"]}
    if not pending:
        return
    for job in pending.values():
        job.update(pending_minutes=None, estimated_wait_minutes=None, reason=None)
    try:
        lines = subprocess.check_output(
            ["squeue", "--me", "--all", "-h", "-o", "%i|%j|%T|%V|%S|%r"],
            text=True, timeout=5).splitlines()
    except (OSError, subprocess.SubprocessError):
        return
    now = time.time()
    for line in lines:
        fields = line.split("|", 5)
        if len(fields) != 6:
            continue
        jid, name, state, submitted, start, reason = map(str.strip, fields)
        job = pending.get(jid)
        if not job or job["name"] != name or state != "PENDING":
            continue
        job["reason"] = reason
        if scope and not report["blocked"] and job.get("campaign") == report.get("campaign"):
            job["cancel_command"] = f"remote-slurm cancel {jid}"
        try:
            queued_at = datetime.datetime.fromisoformat(submitted).timestamp()
            job["pending_minutes"] = max(0, int((now - queued_at) // 60))
            seconds = datetime.datetime.fromisoformat(start).timestamp() - now
            if seconds >= 0:
                job["estimated_wait_minutes"] = int((seconds + 59) // 60)
        except (ValueError, OverflowError, OSError):
            pass


def cancel_pending(root, req, report):
    """Called under the admission lock after reconciling the live queue."""
    scope = req["config"].get("trial_scope")
    jid = req["job"]
    if not scope or not re.fullmatch(r"[1-9][0-9]{0,9}", jid) or report["blocked"]:
        raise ValueError("requires a confirmed trial allocation and a single numeric job ID")
    matches = [j for j in report["active"] + report["recent"] if j["id"] == jid]
    if len(matches) != 1:
        raise ValueError("unknown or ambiguous trial job")
    job = matches[0]
    name = job["name"]
    if (job.get("scope") != scope or job.get("campaign") != req.get("campaign")
            or not re.fullmatch(r"fa-[A-Za-z0-9_-]+-[a-f0-9]{12}", name)
            or job["state"] != "PENDING"):
        raise ValueError("only pending research jobs of this trial and campaign can be cancelled")
    # Filter at the scheduler too, in case the job starts after reconciliation.
    subprocess.run(["scancel", "--ctld", "--state=PENDING", "--user=" + getpass.getuser(),
                    "--name=" + name, jid], check=True, timeout=15, stdout=subprocess.PIPE)
    save(root / name / "cancel-request.json",
         dict(id=jid, name=name, scope=scope, requested_at=time.time()))
    return dict(cancel_requested=jid, message="Check status for terminal state and settled budget before replanning.")


def run(req):
    config = req["config"]
    for key in ("max_nodes", "max_gpus", "gpus_per_node"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"invalid {key}")
    root = Path(config["root"])
    if not root.is_absolute() or not root.parent.is_dir():
        raise ValueError("expected an absolute shared root with an existing parent")
    if config.get("check_container"):
        spec = config["compute_container"]
        if not Path(spec["image"]).is_file() or (spec.get("data") and not Path(spec["data"]).is_dir()):
            raise ValueError("missing remote task image or development data")
    os.umask(0o077)
    root.mkdir(exist_ok=True)
    os.chdir(root)
    if req["action"] in ("pull", "logs"):
        return read_artifact(root, req)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = campaign_limits(root, req)
        if result is not None:
            return result
        if config.get("trial_scope"):
            config["max_gpus"] = min(config["max_gpus"], config["trial_max_gpus"])
        report = reconcile(root, config)
        report["campaign"] = req.get("campaign")
        if req["action"] == "cancel":
            return cancel_pending(root, req, report)
        if config.get("trial_scope") and (req["action"] == "status" or "shared_budget" in config):
            usage(report)
            if "shared_budget" in config:
                shared_budget(report, config, req.get("minutes", 0) * req.get("gpus", 0) * 60)
        if req["action"] == "status":
            return report
        if report["nodes"] + 1 > config["max_nodes"] or report["gpus"] + req["gpus"] > config["max_gpus"]:
            report["blocked"].append("GPU or node limit exceeded")
        if report["blocked"]:
            return report
        config["partition"] = select_partition(config.get("partition"), req.get("partition"), req["minutes"])
        name = "fa-" + req["experiment"] + "-" + uuid.uuid4().hex[:12]
        work = root / name
        workspace = root / "workspaces" / req["workspace"]
        command = ["srun", "--nodes=1", "--ntasks=1", "--gres=gpu:" + str(req["gpus"]),
                   "--time=" + str(req["minutes"]), "--job-name=" + name,
                   "--chdir=" + str(workspace), "--output=" + str(work / "stdout.log"),
                   "--error=" + str(work / "stderr.log")]
        if "mem" in req:
            if not re.fullmatch(r"[1-9][0-9]{0,7}[MGT]", req["mem"]):
                raise ValueError("invalid per-node host memory")
            command.append("--mem=" + req["mem"])
            report["mem"] = req["mem"]
        report["partition"] = config["partition"]
        for key in ("partition", "account"):
            if config.get(key):
                command.append("--" + key + "=" + config[key])
        if config.get("trial_scope"):
            if config.get("constraint"):
                command.append("--constraint=" + config["constraint"])
            command.extend(["python3", "-I", str(work / "worker.py"), "launch", str(req["gpus"]),
                            config["trial_gpu_type"], json.dumps(config["compute_container"])])
        else:
            command.extend(["bash", str(work / "run.sh")])
        command.extend(req["argv"])
        if req["action"] == "plan":
            return dict(report, command=command)
        return launch(root, req, name, command, workspace)


def main(req):
    try:
        result = run(req)
        if req["action"] == "status" and not req.get("accounting_only"):
            config = req["config"]
            queue_hints(result, config.get("partition"), config.get("trial_scope"))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result = {"blocked": [str(exc)]}
    print(json.dumps(result, indent=2))
    if result.get("blocked") or result.get("state") in (TERMINAL - {"COMPLETED"}) | {"SUBMITTING"}:
        raise SystemExit(1)
