"""Single-container research on a Pyxis step inside the worker allocation."""
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from harbor_ext.budget import digest
from submission import archive_local

HERE = Path(__file__).resolve().parents[1]
SMOKE = {"smoke": "surface-code-decoding"}
NAME = "pyxis-smoke-surface-code-decoding"
ROW = dict(task=SMOKE["smoke"], name=NAME, harness="claude-code", model="claude-opus-5-5",
           gpus=1, gpu_type="H100", gpu_hourly_usd="2.50", inference_usd="1", reasoning="default")


def settings(site, task, shared):
    backend = site.get("backend", "docker")
    if backend == "docker":
        return None
    if backend != "pyxis":
        raise ValueError("unknown Slurm backend")
    spec = site["pyxis"][task]
    if set(spec) - {"image", "sha256", "mounts"}:
        raise ValueError("unexpected Pyxis option")
    image = spec["image"]
    if image.startswith("/"):
        if str(shared(image)) != image or not shared(image).is_file() or not re.fullmatch("[a-f0-9]{64}", spec["sha256"]):
            raise ValueError("need a shared image and SHA-256")
    elif not re.fullmatch(r"[a-zA-Z0-9._/:#-]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("pin the Docker image by digest")
    for target, source in spec.get("mounts", {}).items():
        if (not re.fullmatch(r"/workspace/data(?:/[a-zA-Z0-9_.-]+)*", target)
                or set(Path(target).parts) & {"..", "."} or str(Path(target)) != target
                or not shared(source).exists() or str(shared(source)) != source):
            raise ValueError("expected shared input mounted under /workspace/data")
    return spec


def step(spec, count, mounts, command, keys=(), *, entrypoint=False):
    binds = []
    for target, (source, mode) in mounts.items():
        if any(c in str(source) for c in ",:\n") or not Path(source).exists():
            raise ValueError(f"invalid Pyxis bind source {source}")
        binds.append(f"{source}:{target}:{mode}")
    driver = ("NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES")
    return ["srun", "--overlap", "--nodes=1", "--ntasks=1", f"--gres=gpu:{count}",
            "--no-container-mount-home", "--no-container-remap-root",
            "--container-entrypoint" if entrypoint else "--no-container-entrypoint",
            "--container-image=" + spec["image"], "--container-mounts=" + ",".join(binds),
            "--container-workdir=/", "--container-env=" + ",".join(driver),
            "--export=" + ",".join(("HOME", *driver, *keys)), *command]


@contextmanager
def capture(workspace, archive, result, log):
    """Watch on the worker, keeping the archive out of the container."""
    ready = result / "watcher-ready"
    cmd = [sys.executable, HERE / "submission.py", "watch", workspace / "submission",
           ready, "--local-root", archive]
    with subprocess.Popen(cmd, stdout=log, stderr=log) as watcher:
        try:
            for _ in range(100):
                if watcher.poll() is not None:
                    raise RuntimeError("Pyxis submission watcher failed")
                if ready.exists():
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Pyxis submission watcher timed out")
            yield
            if watcher.poll() is not None:
                raise RuntimeError("Pyxis submission watcher stopped early")
        finally:
            watcher.terminate()


def gpu_uuids(env, count):
    """NVML may expose only the allocation, renumbered from zero."""
    ids = (env.get("SLURM_STEP_GPUS") or env["SLURM_JOB_GPUS"]).split(",")
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                      "--format=csv,noheader"], text=True)
    visible = dict(line.split(", ") for line in output.splitlines())
    selected = list(visible.values()) if len(visible) == count else [visible[i] for i in ids]
    if len(set(selected)) != count or any(not re.fullmatch(r"GPU-[0-9a-fA-F-]+", u) for u in selected):
        raise ValueError("unable to identify allocated GPUs")
    return ",".join(selected)


def run(spec, row, env, state, result, segment, previous, smoke):
    image = spec["image"]
    if image.startswith("/") and digest(Path(image)) != spec["sha256"]:
        raise ValueError("Pyxis image changed")
    workspace = state / "workspace"
    agent = result / "agent"
    agent.mkdir(parents=True)
    tmp = result / "tmp"
    tmp.mkdir()
    # Enable the Enroot driver hook even for ordinary Python base images.
    env = dict(env, HOME=str(tmp), NVIDIA_VISIBLE_DEVICES=gpu_uuids(env, row["gpus"]),
               NVIDIA_DRIVER_CAPABILITIES="compute,utility")
    mounts = {"/tmp": (tmp, "rw"), "/logs/agent": (agent, "rw"),
              "/run/frontier-session": (state / "sessions", "rw"),
              "/opt/frontier": (HERE / "pyxis", "ro"),
              "/opt/budget.py": (HERE / "harbor_ext/budget.py", "ro")}
    if previous:
        shutil.copyfile(previous, tmp / "frontier-previous.json")
    if smoke:
        base = HERE.parent / "tasks" / row["task"] / "environment/baseline/alphaqubit"
        mounts["/opt/alphaqubit"] = (base, "ro")
        if segment["number"] == 1:
            (workspace / "submission").mkdir()
    elif segment["number"] == 1:
        # The workspace bind hides image contents, so seed it before mounting.
        subprocess.run(step(spec, row["gpus"], {"/seed": (workspace, "rw"), "/tmp": (tmp, "rw")},
                            ["cp", "-R", "/workspace/.", "/seed/"]), env=env, check=True)
    mounts["/workspace"] = (workspace, "rw")
    mounts["/workspace/research"] = (state.parents[2] / "research" / row["name"], "rw")
    for target, source in spec.get("mounts", {}).items():
        mounts[target] = (source, "ro")
    keys = []
    if not smoke:
        claude = row["harness"] == "claude-code"
        binary = "claude" if claude else "agy"
        mounts["/opt/bin/" + binary] = (env["CLAUDE_BIN" if claude else "AGY_BIN"], "ro")
        keys = ["ANTHROPIC_API_KEY"] if claude else ["GEMINI_API_KEY"]
        if not env.get(keys[0]):
            raise ValueError("missing runtime provider key")
    model = env["AGY_MODEL"] if row["harness"] == "antigravity" else row["model"]
    config = dict(kind=row["harness"], model=model,
                  reasoning=row["reasoning"], gpus=str(row["gpus"]), gpu_type=row["gpu_type"],
                  gpu_rate=row["gpu_hourly_usd"], trial=row["name"], segment=segment,
                  budget=row["inference_usd"], auth_mode="mock" if smoke else "api_key",
                  profile=None if smoke else json.loads(env.get("HARBOR_REFERENCE_PROFILE", "null")))
    (tmp / "launch.json").write_text(json.dumps(config))
    command = step(spec, row["gpus"], mounts, ["python3", "-I", "/opt/frontier/entry.py"], keys,
                   entrypoint=not smoke)
    archive = state.parent / "submissions"
    if segment["number"] == 1:
        (archive / ".start").write_text(str(time.time()))
    with (result / "trial.log").open("w") as log, capture(workspace, archive, result, log):
        subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    for file in ("budget.json", "budget-usage.jsonl"):
        shutil.copyfile(agent / file, result / file)
    package = workspace / "submission"
    if package.is_symlink():
        raise ValueError("unexpected submission symlink")
    if package.is_dir() and any(package.iterdir()):
        report = json.loads((result / "budget.json").read_text())
        kind = "agent" if report["stop_reason"] == "segment_end" else "final"
        sid = archive_local(archive, package, kind)
        (result / "submission").symlink_to(archive / sid / "code")


def verify_smoke(root):
    out = root / "results" / NAME
    jobs = json.loads((out / "slurm/chain.json").read_text())["jobs"]
    report = json.loads((out / "budget.json").read_text())
    score = json.loads((out / "agent/smoke.json").read_text())
    if ([(j["reason"], float(j["cost"])) for j in jobs] != [("segment_end", .48), ("api_budget", .96)]
            or jobs[0]["id"] == jobs[1]["id"] or score["previous_job"] != jobs[0]["id"]
            or not report["budget_valid"] or report["invocations"] != 2 or report["remaining_usd"] != .04
            or not (out / "submission").is_dir() or score["status"] != "valid"):
        raise ValueError("failed Pyxis smoke checks")
    print(json.dumps(dict(jobs=[j["id"] for j in jobs], mock_usd=report["api_cost_usd"], **score)))
