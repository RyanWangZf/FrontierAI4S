"""Plan the comparison offline, then run or score one explicitly selected trial."""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from harbor_ext import budget
from submission import picks

HERE = Path(__file__).resolve().parents[1]
TASKS = HERE.parent / "tasks"
AGENTS = ("neon", "kimi", "glm", "deepseek")
EFFORTS = ("default", "low", "medium", "high", "xhigh", "max")


def compute_profile(config):
    # Older campaign files supplied only a per-H100 hourly rate.
    if "compute" not in config:
        return dict(gpu_type="H100", gpus=1, gpu_hourly_usd=str(
            budget.decimal(config.get("gpu_hourly_usd", "2.50"), "gpu_hourly_usd")))
    compute = config["compute"]
    if ("gpu_hourly_usd" in config or not isinstance(compute, dict)
            or set(compute) != {"gpu_type", "gpus", "gpu_hourly_usd"}):
        raise ValueError("set gpu_type, gpus and gpu_hourly_usd together in compute")
    sku = compute["gpu_type"]
    if not isinstance(sku, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", sku):
        raise ValueError("expected a GPU model such as H100 or A100")
    if type(compute["gpus"]) is not int or compute["gpus"] < 1:
        raise ValueError("compute.gpus must be a positive integer")
    return dict(compute, gpu_type=sku.upper(), gpu_hourly_usd=str(
        budget.decimal(compute["gpu_hourly_usd"], "gpu_hourly_usd")))


def plan(config):
    if set(config) - {"compute", "gpu_hourly_usd"} != {"name", "agents", "inference_usd"}:
        raise ValueError("unexpected campaign fields")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", config["name"]):
        raise ValueError("use a short lowercase campaign name")
    if set(config["agents"]) != set(AGENTS):
        raise ValueError("expected neon, kimi, glm and deepseek")
    cap = budget.decimal(config["inference_usd"], "inference_usd")
    compute = compute_profile(config)
    tracks = sorted(p.parent.name for p in TASKS.glob("*/task.toml"))
    if len(tracks) != 20:
        raise ValueError("expected exactly 20 tracks")
    rows = []
    for agent in AGENTS:
        neon = agent == "neon"
        settings = config["agents"][agent]
        fields = {"model", "reasoning"}
        if not neon:
            fields.update(("base_url", "edition", "source", "input", "output"))
        if set(settings) != fields or not all(isinstance(v, str) for v in settings.values()):
            raise ValueError(f"{agent}: check campaign.json field names and string values")
        for task in tracks:
            rows.append(dict(name=f"{config['name']}-{agent}-{task}", agent=agent, task=task,
                             harness="antigravity" if neon else "claude-code",
                             inference_usd=str(cap), **compute, **settings))
    return rows


def validate(row):
    effort = row["reasoning"]
    if effort not in EFFORTS:
        raise ValueError(f"{row['agent']}: choose reasoning from {EFFORTS}")
    if row["agent"] == "neon":
        if row["model"] != "google/gemini-4-neon":
            raise ValueError("expected google/gemini-4-neon; specify effort separately")
        return None
    profile = {k: row[k] for k in ("model", "base_url", "edition", "source", "input", "output")}
    budget.reference_rates(profile, row["model"])
    return profile


def environment(row, root, gpu):
    profile = validate(row)
    env = os.environ.copy()
    for key in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "HARBOR_REFERENCE_PROFILE",
                "DATA_ENV_FILE", "AGENT_CPUS", "AGENT_MEMORY_MB", "HOURS", "TOTAL_BUDGET_USD",
                "TOTAL_BUDGET_HEADROOM_USD", "API_BUDGET_HEADROOM_USD"):
        env.pop(key, None)
    env.update(EVAL_ROOT=str(root), TASKS_DIR=str(TASKS), AGENT_KIND=row["harness"],
               API_BUDGET_USD=row["inference_usd"], GPU_HOURLY_RATE_USD=row["gpu_hourly_usd"],
               GPUS=str(row["gpus"]), GPU_TYPE=row["gpu_type"], GPU_IDS=gpu, GRACE_SECONDS="0", DEFER_SCORING="1",
               HARBOR_BUDGET_REASONING=row["reasoning"])
    effort = "" if row["reasoning"] == "default" else row["reasoning"]
    if profile:
        key = row["agent"].upper() + "_API_KEY"
        if not env.get(key):
            raise ValueError(f"missing {key}")
        env.update(CLAUDE_MODEL=row["model"], CLAUDE_REASONING=effort,
                   ANTHROPIC_API_KEY=env[key], HARBOR_REFERENCE_PROFILE=json.dumps(profile))
        binary, command = "CLAUDE_BIN", "claude"
    else:
        env["AGY_MODEL"] = row["model"] + ("-" + effort if effort else "")
        binary, command = "AGY_BIN", "agy"
    path = env.get(binary) or shutil.which(command)
    if not path or not Path(path).is_absolute() or not Path(path).is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"set {binary} to an executable absolute path")
    env[binary] = str(Path(path).resolve())
    return env


def preflight(row, root, gpu):
    env = environment(row, root, gpu)
    data = Path(env.get("ENVS_DIR") or root / "envs") / (row["task"] + ".env")
    if not data.is_file():
        raise ValueError(f"missing prepared data env {data}")
    subprocess.run(["bash", "-ec", '''
        source "$1/config.sh"
        resolve_research_seconds ""
        agent_env >/dev/null
        agent_args >/dev/null
        $DOCKER image inspect "$RUNNER_IMAGE" >/dev/null
    ''', "check", str(HERE)], env=env, check=True)
    return env


def check_gpu(gpu, gpu_type="H100", count=1):
    ids = gpu.split(",")
    if len(ids) != count or any(not re.fullmatch(r"0|[1-9][0-9]*", i) for i in ids) or len(set(ids)) != count:
        raise ValueError(f"select {count} distinct numeric GPU indices")
    names = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=name",
                                     "--format=csv,noheader"], text=True).strip().splitlines()
    if len(names) != count or any(not re.search(r"\b" + re.escape(gpu_type) + r"\b", n, re.I)
                                  or "MIG " in n for n in names):
        raise ValueError(f"expected {count} x {gpu_type} on devices {gpu}, found {names}")
    return ", ".join(names)


def freeze(root, config, rows, *, create=True):
    directory = root / "campaigns" / config["name"]
    path = directory / "manifest.json"
    if not create and not path.exists():
        raise ValueError("campaign manifest missing")
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(config=config, runs=rows,
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
                    neon_prices=budget.AGY_PRICE_VERSION)
    try:
        with path.open("x") as f:
            json.dump(manifest, f, indent=2)
    except FileExistsError:
        if json.loads(path.read_text()) != manifest:
            raise ValueError("campaign changed; restore the pinned config and revision")


def score(row, root, policy="all", gpu=None):
    out = root / "results" / row["name"]
    archives = out / "submissions"
    ids = picks(archives, "final", 1)
    if len(ids) != 1:
        raise ValueError("expected one final submission")
    env = os.environ.copy()
    env.pop("DATA_ENV_FILE", None)
    gpu = gpu or env.get("VERIFY_GPU_IDS") or env.get("GPU_IDS") or "0"
    check_gpu(gpu, row["gpu_type"], row["gpus"])
    env.update(VERIFY_GPU_IDS=gpu, GPUS=str(row["gpus"]), GPU_TYPE=row["gpu_type"])
    subprocess.run([HERE / "score_submissions.sh", row["name"], policy], env=env, check=True)
    entry = archives / ids[0]
    if json.loads((entry / "metadata.json").read_text())["evaluation_status"] != "completed":
        raise ValueError("final verification failed")
    for file in ("reward.json", "report.json", "verify.log"):
        if (entry / file).is_file():
            shutil.copyfile(entry / file, out / file)
    subprocess.run([sys.executable, HERE / "harbor_ext/budget.py", "check", out / "budget.json"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Batch commands: prepare, preflight, launch. Slurm command: follow. "
        "Use python3 runner/campaign prepare --help for batch options."))
    parser.add_argument("action", choices=("plan", "check", "run", "score", "status"))
    parser.add_argument("--config", type=Path, default=HERE / "campaign/campaign.json")
    parser.add_argument("--run", help="exact name from plan")
    parser.add_argument("--policy", choices=("all", "final"), default="all")
    parser.add_argument("--gpu", help="physical GPU indices, comma separated (default 0)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    rows = plan(config)
    if args.action == "plan":
        cap = Decimal(rows[0]["inference_usd"])
        print(json.dumps(dict(runs=rows, per_agent_usd=str(cap*20), total_inference_usd=str(cap*len(rows))), indent=2))
        return
    if not os.getenv("EVAL_ROOT") or not Path(os.environ["EVAL_ROOT"]).is_absolute():
        raise ValueError("set an absolute EVAL_ROOT")
    root = Path(os.environ["EVAL_ROOT"])
    selected = [r for r in rows if not args.run or r["name"] == args.run]
    if not selected or (args.action in ("run", "score") and not args.run):
        raise ValueError("select one exact --run name from plan")
    if args.action == "status":
        for row in selected:
            out = root / "results" / row["name"]
            ledger = out / "budget.json"
            chain = out / "slurm/chain.json"
            job = {}
            if chain.exists():
                jobs = json.loads(chain.read_text())["jobs"]
                if jobs:
                    job = jobs[-1]
                    active = root / "trials" / f"{row['name']}-seg{len(jobs):04d}" / "agent/budget.json"
                    if not job.get("done") and active.exists():
                        ledger = active
            if not ledger.exists():
                ledger = root / "trials" / row["name"] / "agent" / "budget.json"
            data = json.loads(ledger.read_text()) if ledger.exists() else {}
            print(json.dumps(dict(name=row["name"], started=out.exists(), gpu_type=row["gpu_type"], gpus=row["gpus"],
                                  scored=(out / "reward.json").is_file(),
                                  segment=job.get("number"), slurm_job_id=job.get("id"),
                                  **{k: data.get(k) for k in ("budget_valid", "stop_reason", "api_cost_usd",
                                                              "gpu_hours", "gpu_cost_usd")})))
        return
    for agent in AGENTS:
        validate(next(r for r in rows if r["agent"] == agent))
    if args.action == "score":
        freeze(root, config, rows, create=False)
        score(selected[0], root, args.policy, args.gpu)
        return
    args.gpu = args.gpu or os.getenv("GPU_IDS") or "0"
    print("Research GPU:", check_gpu(args.gpu, selected[0]["gpu_type"], selected[0]["gpus"]))
    for row in selected:
        env = preflight(row, root, args.gpu)
        if args.action == "run":
            freeze(root, config, rows)
            subprocess.run([HERE / "run.sh", row["task"], row["name"]], env=env, check=True)
    if args.action == "check":
        print(f"Checked {len(selected)} runs offline")
