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

from compute import check_gpu, compute_profile
from harbor_ext import budget
from submission import picks

HERE = Path(__file__).resolve().parents[1]
TASKS = HERE.parent / "tasks"
AGENTS = ("neon", "kimi", "glm", "deepseek")
EFFORTS = ("default", "low", "medium", "high", "xhigh", "max")


def plan(config):
    runtime = config.get("backend", "docker")
    if runtime not in ("docker", "apptainer"):
        raise ValueError("unknown backend")
    field = "total_usd" if "total_usd" in config else "inference_usd"
    if set(config) - {"compute", "gpu_hourly_usd", "backend"} != {"name", "agents", field}:
        raise ValueError("unexpected campaign fields")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", config["name"]):
        raise ValueError("use a short lowercase campaign name")
    agents = ("codex",) if runtime == "apptainer" else AGENTS
    if set(config["agents"]) != set(agents):
        raise ValueError("expected " + ", ".join(agents))
    cap = budget.decimal(config[field], field)
    profile = dict(config.get("compute", {}))
    backend = profile.pop("backend", "local")
    if field == "total_usd" and backend != "remote-slurm":
        raise ValueError("campaign total_usd requires remote-slurm")
    if backend == "remote-slurm":
        if runtime != "docker":
            raise ValueError("remote-slurm requires the Docker campaign runtime")
        limit = profile.pop("max_gpus", None)
        if type(limit) is not int or limit < 1:
            raise ValueError("remote-slurm needs a positive max_gpus")
        # The original profile continues to select verifier hardware.
        compute = dict(compute_profile(dict(config, compute=profile)), backend=backend, max_gpus=limit)
    elif backend == "local":
        compute = compute_profile(dict(config, compute=profile) if "compute" in config else config)
    else:
        raise ValueError("unknown compute backend")
    tracks = sorted(p.parent.name for p in TASKS.glob("*/task.toml"))
    if len(tracks) != 20:
        raise ValueError("expected exactly 20 tracks")
    rows = []
    for agent in agents:
        neon = agent == "neon"
        settings = config["agents"][agent]
        fields = {"model", "reasoning"}
        if not neon and agent != "codex":
            fields.update(("base_url", "edition", "source", "input", "output"))
        if set(settings) != fields or not all(isinstance(v, str) for v in settings.values()):
            raise ValueError(f"{agent}: check campaign.json field names and string values")
        for task in tracks:
            rows.append(dict(name=f"{config['name']}-{agent}-{task}", agent=agent, task=task,
                             harness="codex" if agent == "codex" else ("antigravity" if neon else "claude-code"),
                             **({"backend": runtime} if runtime != "docker" else {}),
                             **{field: str(cap)}, **compute, **settings))
    return rows


def validate(row):
    effort = row["reasoning"]
    if effort not in EFFORTS:
        raise ValueError(f"{row['agent']}: choose reasoning from {EFFORTS}")
    if row["agent"] == "codex":
        budget.constraints("codex", row["model"], row["inference_usd"], "")
        return None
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
    for key in ("RUNNER_BACKEND", "COMPUTE_CONFIG", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "HARBOR_REFERENCE_PROFILE",
                "DATA_ENV_FILE", "AGENT_CPUS", "AGENT_MEMORY_MB", "HOURS", "TOTAL_BUDGET_USD",
                "TOTAL_BUDGET_HEADROOM_USD", "API_BUDGET_HEADROOM_USD"):
        env.pop(key, None)
    env.pop("FRONTIER_ELASTIC", None)
    env.update(EVAL_ROOT=str(root), TASKS_DIR=str(TASKS), AGENT_KIND=row["harness"],
               API_BUDGET_USD=row.get("total_usd") or row["inference_usd"], GPU_HOURLY_RATE_USD=row["gpu_hourly_usd"],
               GPUS=str(row["gpus"]), GPU_TYPE=row["gpu_type"], GPU_IDS=gpu, GRACE_SECONDS="0", DEFER_SCORING="1",
               HARBOR_BUDGET_REASONING=row["reasoning"])
    if row.get("backend") == "remote-slurm":
        env.update(GPUS="0", GPU_IDS="", GPU_HOURLY_RATE_USD="")
    effort = "" if row["reasoning"] == "default" else row["reasoning"]
    if row["agent"] == "codex":
        env.update(RUNNER_BACKEND=row["backend"], CODEX_MODEL=row["model"], CODEX_REASONING=effort or "medium")
        return env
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
    if row.get("backend") == "apptainer":
        from apptainer_backend import Runtime
        Runtime(root, row["task"], gpu, env).check()
        return env
    data = Path(env.get("ENVS_DIR") or root / "envs") / (row["task"] + ".env")
    if row.get("backend") == "remote-slurm":
        from . import remote
        remote.preflight(row, root)
    elif not data.is_file():
        raise ValueError(f"missing prepared data env {data}")
    subprocess.run(["bash", "-ec", '''
        source "$1/config.sh"
        resolve_research_seconds ""
        agent_env >/dev/null
        agent_args >/dev/null
        $DOCKER image inspect "$RUNNER_IMAGE" >/dev/null
    ''', "check", str(HERE)], env=env, check=True)
    return env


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
    if "total_usd" in row:
        from .remote import require_settled
        require_settled(out, row)
    archives = out / "submissions"
    ids = picks(archives, "final", 1)
    if len(ids) != 1:
        raise ValueError("expected one final submission")
    env = os.environ.copy()
    env.pop("DATA_ENV_FILE", None)
    env.pop("COMPUTE_CONFIG", None)
    gpu = gpu or env.get("VERIFY_GPU_IDS") or env.get("GPU_IDS") or "0"
    check_gpu(gpu, row["gpu_type"], row["gpus"])
    env.update(VERIFY_GPU_IDS=gpu, GPUS=str(row["gpus"]), GPU_TYPE=row["gpu_type"])
    if row.get("backend") == "apptainer":
        from apptainer_backend import Runtime
        Runtime(root, row["task"], gpu, env).score(out, policy)
    else:
        subprocess.run([HERE / "score_submissions.sh", row["name"], policy], env=env, check=True)
    entry = archives / ids[0]
    if json.loads((entry / "metadata.json").read_text())["evaluation_status"] != "completed":
        raise ValueError("final verification failed")
    for file in ("reward.json", "report.json", "verify.log"):
        if (entry / file).is_file():
            shutil.copyfile(entry / file, out / file)
    subprocess.run([sys.executable, HERE / "harbor_ext/budget.py", "check", out / "budget.json"], check=True)


def run_trial(row, env):
    if row.get("backend") == "remote-slurm":
        from . import remote
        return remote.run(row, env)
    subprocess.run([HERE / "run.sh", row["task"], row["name"]], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Batch commands: prepare, preflight, launch. "
        "Use python3 runner/campaign prepare --help for batch options."))
    parser.add_argument("action", choices=("plan", "check", "run", "score", "status"))
    parser.add_argument("--config", type=Path, default=HERE / "campaign/campaign.json")
    parser.add_argument("--run", help="exact name from plan")
    parser.add_argument("--policy", choices=("all", "final"), default="all")
    parser.add_argument("--gpu", help="physical GPU indices, comma separated (default 0)")
    parser.add_argument("--refresh", action="store_true", help="refresh remote job usage on status")
    args = parser.parse_args()
    if args.refresh and args.action != "status":
        parser.error("--refresh only applies to status")
    config = json.loads(args.config.read_text())
    rows = plan(config)
    if args.action == "plan":
        from .batch import summary
        if "total_usd" in config:
            print(json.dumps(dict(runs=rows, summary=summary(rows)), indent=2))
            return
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
            if not ledger.exists() and row.get("backend") == "apptainer":
                from apptainer_backend import local
                ledger = local(out / "agent/budget.json")
            if not ledger.exists():
                ledger = root / "trials" / row["name"] / "agent" / "budget.json"
            data = json.loads(ledger.read_text()) if ledger.exists() else {}
            if row.get("backend") == "remote-slurm":
                from . import remote
                usage = out / "remote-usage.json"
                if args.refresh and (out / "remote-scope").exists():
                    freeze(root, config, rows, create=False)
                    remote.refresh(row, root)
                info = json.loads(usage.read_text()) if usage.exists() else {}
                data.update({k: info.get(k) for k in ("gpu_hours", "gpu_cost_usd", "usage_complete")})
                if "total_usd" in row:
                    data.update(budget_valid=info.get("budget_valid", False),
                                total_cost_usd=info.get("total_cost_usd"))
            print(json.dumps(dict(name=row["name"], started=out.exists(), gpu_type=row["gpu_type"],
                                  backend=row.get("backend", "local"), max_gpus=row.get("max_gpus"),
                                  gpus=0 if row.get("backend") == "remote-slurm" else row["gpus"], usage_complete=data.get("usage_complete"),
                                  scored=(out / "reward.json").is_file(),
                                  **{k: data.get(k) for k in ("budget_valid", "stop_reason", "api_cost_usd",
                                                              "gpu_hours", "gpu_cost_usd", "total_cost_usd")})))
        return
    if args.action == "score":
        freeze(root, config, rows, create=False)
        score(selected[0], root, args.policy, args.gpu)
        return
    args.gpu = args.gpu or os.getenv("GPU_IDS") or "0"
    if selected[0].get("backend") != "remote-slurm":
        print("Research GPU:", check_gpu(args.gpu, selected[0]["gpu_type"], selected[0]["gpus"]))
    for row in selected:
        env = preflight(row, root, args.gpu)
        if args.action == "run":
            freeze(root, config, rows)
            run_trial(row, env)
    if args.action == "check":
        print(f"Checked {len(selected)} runs")
