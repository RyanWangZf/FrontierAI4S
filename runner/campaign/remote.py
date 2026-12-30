"""Local CPU research container with a host-owned, trial-scoped remote-slurm CLI."""
import base64
from decimal import Decimal
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
import uuid

HERE = Path(__file__).resolve().parents[1]


def site(row, *, reporting=False):
    default = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "frontierai4s/slurm.json"
    raw = json.loads(Path(os.getenv("REMOTE_SLURM_CONFIG") or default).read_text())
    task = raw.pop("tasks", {}).get(row["task"])
    if not task or not Path(task["image"]).is_absolute():
        raise ValueError(f"configure a trusted remote image under tasks.{row['task']}.image")
    if set(task) - {"image", "data"} or any(c in path for path in task.values() for c in ",:\n"):
        raise ValueError("expected plain shared image and data paths")
    if task.get("data") and not Path(task["data"]).is_absolute():
        raise ValueError("remote development data path must be absolute")
    for key in ("host", "root", "max_gpus", "max_nodes", "gpus_per_node"):
        if not raw.get(key):
            raise ValueError(f"missing site setting {key}")
    if "total_usd" in row and not reporting and raw["gpus_per_node"] < row["max_gpus"]:
        raise ValueError("shared-budget study requires the full trial GPU tier on one node")
    approved = os.getenv("REMOTE_SLURM_CAMPAIGN") or None
    if not reporting and not approved and row["max_gpus"] > min(raw["max_gpus"], raw["max_nodes"] * raw["gpus_per_node"]):
        raise ValueError("requested tier exceeds default limits, supply an approved REMOTE_SLURM_CAMPAIGN")
    raw.update(compute_container=task, approved_campaign=approved,
               trial_gpu_type=row["gpu_type"], trial_max_gpus=row["max_gpus"])
    return raw


def task_files(row, target, research, socket_dir, config):
    """Build only the local agent environment. Scoring uses the original task."""
    src = HERE.parent / "tasks" / row["task"]
    env = target / "environment"
    env.mkdir(parents=True)
    template = Path(__file__).with_name("cpu")
    spec = (template / "task.toml").read_text().replace("TASK_NAME", row["task"])
    (target / "task.toml").write_text(spec)
    shutil.copytree(template / "tests", target / "tests")
    instructions = Path(__file__).with_name("remote_prompt.md").read_text().format(
        max_gpus=row["max_gpus"], per_node=min(row["max_gpus"], config["gpus_per_node"]))
    if "total_usd" in row:
        instructions = (
            f"Your research budget is ${row['total_usd']} shared by model calls and "
            f"{row['gpu_type']} allocations at ${row['gpu_hourly_usd']} per GPU-hour. "
            "CPU planning needs no GPUs. You choose job sizes and parallelism. "
            "Check remote-slurm status for available_usd before each experiment. "
            "Requested GPU time is reserved until accounting settles. Leave funds "
            "to inspect results and submit before the 95% cutoff. Publish early. "
            f"The independent verifier uses {row['gpus']} GPU(s).\n\n" + instructions)
    (target / "instruction.md").write_text(instructions + "\n" + (src / "instruction.md").read_text())
    (target / "local.env").touch()
    shutil.copyfile(template / "Dockerfile", env / "Dockerfile")
    volumes = []
    for source, dest in [(research, "/workspace/research"), (socket_dir, "/run/remote-slurm"),
                         (Path(__file__).with_name("remote_client.py"), "/usr/local/bin/remote-slurm"),
                         (src / "environment", "/workspace/starter")]:
        volumes.append(dict(type="bind", source=str(source), target=dest, read_only=source != research,
                            bind=dict(create_host_path=False)))
    (env / "docker-compose.yaml").write_text(json.dumps({"services": {"main": {
        "build": {"context": "."}, "volumes": volumes}}}))


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(30)
        try:
            argv = json.loads(self.rfile.readline(16384))
            if not isinstance(argv, list) or not all(isinstance(v, str) and "\0" not in v for v in argv):
                raise ValueError("expected CLI arguments")
            reply = self.server.call(argv)
        except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
            reply = dict(code=1, output=str(exc))
        self.wfile.write(json.dumps(reply).encode())


def invoke(config_path, argv):
    # A fresh subprocess keeps argparse, stdout and the working directory isolated.
    with tempfile.TemporaryDirectory() as tmp:
        artifact = Path(tmp) / "artifact"
        env = {k: v for k, v in os.environ.items() if k in
               ("HOME", "PATH", "USER", "LANG", "SSH_AUTH_SOCK")}
        env.update(FRONTIER_TRIAL_SITE=str(config_path), FRONTIER_PULL_FILE=str(artifact))
        proc = subprocess.run([HERE / "remote-slurm", *argv], env=env, cwd=tmp, text=True,
                              capture_output=True, stdin=subprocess.DEVNULL, timeout=180)
        if not proc.returncode and artifact.exists():
            return dict(code=0, name=json.loads(proc.stdout)["filename"],
                        artifact=base64.b64encode(artifact.read_bytes()).decode())
        return dict(code=proc.returncode, output=proc.stdout or proc.stderr)


def publish(snapshot, charges):
    tmp = snapshot.with_suffix(".tmp")
    tmp.write_text(json.dumps(charges))
    tmp.replace(snapshot)


def metered_call(path, config, row, ledger, out, snapshot, argv):
    # The single-threaded bridge serializes updates. Slurm separately locks the
    # registry across launchers and includes outstanding jobs in admission.
    report = json.loads(ledger.read_text())
    if report.get("trial") != row["name"] or report.get("budget_kind") != "remote_total":
        raise ValueError("missing live shared budget")
    spec = dict(total_usd=row["total_usd"], gpu_hourly_usd=row["gpu_hourly_usd"],
                api_cost_usd=report["api_cost_usd"])
    path.write_text(json.dumps(dict(config, shared_budget=spec)))
    action = argv[0] if argv else ""
    if action == "submit":
        try:
            reply = invoke(path, argv)
        finally:
            # A timeout can follow a successful launch. Fail closed until the
            # controller can confirm the complete set of reservations.
            try:
                state = inspect(path)
                publish(snapshot, state["budget"])
            except Exception:
                publish(snapshot, dict(gpu_cost_usd="0", reserved_usd=row["total_usd"]))
                raise
    else:
        reply = invoke(path, argv)
        if action != "status" or reply["code"]:
            return reply
        state = json.loads(reply["output"])
        publish(snapshot, state["budget"])
    active = [{k: job.get(k) for k in ("name", "id", "state", "gpus", "minutes")}
              for job in state.get("active", [])]
    with (out / "allocation.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(epoch=time.time(), action=action, code=reply["code"],
                                     active=active, **state["budget"])) + "\n")
    return reply


@contextmanager
def bridge(config, *, metering=None):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        path = base / "site.json"
        path.write_text(json.dumps(config))
        public = base / "client"
        public.mkdir()
        address = public / "socket"
        with socketserver.UnixStreamServer(str(address), Handler) as server:
            server.call = lambda argv: invoke(path, argv)
            if metering:
                snapshot = public / "charges.json"
                publish(snapshot, dict(gpu_cost_usd="0", reserved_usd="0"))
                server.call = lambda argv: metered_call(path, config, *metering, snapshot, argv)
            address.chmod(0o666)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield public, path
            finally:
                server.shutdown()
                thread.join()


def inspect(config_path):
    reply = invoke(config_path, ["status", "--accounting-only"])
    if reply["code"]:
        raise ValueError("remote-slurm status failed: " + reply["output"])
    data = json.loads(reply["output"])
    if data["max_gpus"] < 1:
        raise ValueError("no remote GPUs configured")
    return data


def scoped(row, root, scope, *, reporting=False):
    config = site(row, reporting=reporting)
    config.update(local_workspace=str(root / "research" / row["name"]),
                  workspace_id=scope, trial_scope=scope)
    return config


def preflight(row, root):
    if not shutil.which("rsync") or not shutil.which("ssh"):
        raise ValueError("remote research requires SSH and rsync on the host")
    config = scoped(row, root, "check-" + uuid.uuid4().hex)
    config["check_container"] = True
    with bridge(config) as (_, path):
        state = inspect(path)
        if min(state["max_gpus"], state["max_nodes"] * config["gpus_per_node"]) < row["max_gpus"]:
            raise ValueError("approved allocation below the requested GPU tier")


def record_usage(out, row, path):
    state = inspect(path)
    hours = state["gpu_seconds"] / 3600
    usage = dict(gpu_hours=hours, gpu_cost_usd=hours * float(row["gpu_hourly_usd"]),
                 usage_complete=state["usage_complete"], active=state["active"], jobs=state["recent"])
    if "total_usd" in row:
        report = json.loads((out / "budget.json").read_text())
        gpu = Decimal(row["gpu_hourly_usd"]) * state["gpu_seconds"] / 3600
        api = Decimal(str(report["api_cost_usd"]))
        total = api + gpu
        valid = (report.get("trial") == row["name"] and report.get("budget_kind") == "remote_total"
                 and report.get("budget_valid") is True and state["usage_complete"]
                 and 0 <= api <= total <= Decimal(row["total_usd"]))
        usage.update(trial=row["name"], api_cost_usd=float(api), total_cost_usd=float(total),
                     budget_valid=valid, total_usd=row["total_usd"],
                     compute_share=float(gpu / total) if total else None)
    tmp = out / "remote-usage.tmp"
    tmp.write_text(json.dumps(usage, indent=2))
    tmp.replace(out / "remote-usage.json")
    return usage


def require_settled(out, row):
    path = out / "remote-usage.json"
    data = json.loads(path.read_text()) if path.is_file() else {}
    if data.get("trial") != row["name"] or data.get("budget_valid") is not True:
        raise ValueError(f"{row['name']}: incomplete or invalid shared budget, check status --refresh")


def refresh(row, root):
    out = root / "results" / row["name"]
    scope = (out / "remote-scope").read_text().strip()
    config = scoped(row, root, scope, reporting=True)
    config["approved_campaign"] = None
    with bridge(config) as (_, path):
        return record_usage(out, row, path)


def run(row, env):
    root = Path(env["EVAL_ROOT"])
    scope = "trial-" + uuid.uuid4().hex
    config = scoped(row, root, scope)
    research = Path(config["local_workspace"])
    target = root / "remote-tasks" / row["name"]
    out = root / "results" / row["name"]
    if out.exists() or target.exists() or research.exists():
        raise ValueError("existing remote trial, use a new name")
    research.mkdir(parents=True)
    research.chmod(0o700)
    metering = None
    if "total_usd" in row:
        env["FRONTIER_ELASTIC"] = "1"
        metering = (row, root / "trials" / row["name"] / "agent/budget.json", out)
    with bridge(config, metering=metering) as (public, path):
        task_files(row, target, research, public, config)
        env.update(FRONTIER_RESEARCH_TASK=str(target), DATA_ENV_FILE=str(target / "local.env"))
        (target / "scope").write_text(scope)
        try:
            subprocess.run([HERE / "run.sh", row["task"], row["name"]], env=env, check=True)
        finally:
            if out.is_dir():
                (out / "remote-scope").write_text(scope)
                usage = record_usage(out, row, path)
                if not usage["usage_complete"]:
                    print("Outstanding remote jobs or accounting lag. Refresh status before continuing.")
    if metering:
        require_settled(out, row)
