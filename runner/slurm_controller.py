"""Shared Slurm admission and accounting for the host launcher and campaigns."""
import base64
import datetime
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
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
    return dict(active=list(active.values()), recent=finished[:5], blocked=blocked, nodes=len(active),
                gpus=sum(j["gpus"] for j in active.values()),
                max_gpus=config["max_gpus"], max_nodes=config["max_nodes"])


def launch(root, req, name, command, reserve=None):
    work = root / name
    work.mkdir()
    env = os.environ.copy()
    for key, folder in (("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp"),
                        ("HF_HOME", "hf"), ("TORCH_HOME", "torch"), ("OUTPUT_DIR", "output")):
        if req.get("smoke"):
            folder = "tmp"
        (work / folder).mkdir(exist_ok=True)
        env[key] = str(work / folder)
    (work / "run.sh").write_bytes(base64.b64decode(req["script"]))
    job = dict(name=name, id=None, state="SUBMITTING", gpus=req["gpus"],
               created=datetime.datetime.now().isoformat(timespec="seconds"),
               directory=str(work), command=command)
    with (work / "srun.log").open("wb") as log:
        save(work / "record.json", job)
        if reserve:
            try:
                reserve(name)
            except Exception:
                job["state"] = "FAILED"
                save(work / "record.json", job)
                raise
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


def run(req, *, reserve=None):
    config = req["config"]
    for key in ("max_nodes", "max_gpus", "gpus_per_node"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"invalid {key}")
    if config["max_nodes"] > 4 or not 1 <= req.get("minutes", 240) <= 240:
        raise ValueError("maximum four nodes and four hours per allocation")
    root = Path(config["root"])
    if not root.is_absolute() or not root.parent.is_dir():
        raise ValueError("expected an absolute shared root with an existing parent")
    os.umask(0o077)
    root.mkdir(exist_ok=True)
    os.chdir(root)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = reconcile(root, config)
        if req["action"] == "status":
            return report
        if report["nodes"] + 1 > config["max_nodes"] or report["gpus"] + req["gpus"] > config["max_gpus"]:
            report["blocked"].append("GPU or node limit exceeded")
        if report["blocked"]:
            return report
        name = "fa-" + req["experiment"] + "-" + uuid.uuid4().hex[:12]
        work = root / name
        command = ["srun", "--nodes=1", "--ntasks=1", "--gres=gpu:" + str(req["gpus"]),
                   "--time=4:00:00" if req["minutes"] == 240 else "--time=" + str(req["minutes"]), "--job-name=" + name,
                   "--chdir=" + str(work), "--output=stdout.log", "--error=stderr.log"]
        if "cpus" in req:
            cpus, memory = req["cpus"], req["memory_mb"]
            if any(type(v) is not int or v <= 0 for v in (cpus, memory)):
                raise ValueError("invalid task CPU/memory request")
            command.extend([f"--cpus-per-task={cpus}", f"--mem={memory}M"])
        for key in ("partition", "account", "constraint"):
            if config.get(key):
                command.append("--" + key + "=" + config[key])
        command.extend(["bash", "run.sh"])
        if req["action"] == "plan":
            return dict(report, command=command)
        return launch(root, req, name, command, reserve)


def main(req):
    try:
        result = run(req)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result = {"blocked": [str(exc)]}
    print(json.dumps(result, indent=2))
    if result.get("blocked") or result.get("state") in (TERMINAL - {"COMPLETED"}) | {"SUBMITTING"}:
        raise SystemExit(1)
