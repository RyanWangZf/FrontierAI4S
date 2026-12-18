"""One local Codex research trial with reviewed remote-slurm experiments."""
import argparse
import base64
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from campaign import remote
from harbor_ext import budget

MODEL = "gpt-6.3-astra"


def turn(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if (not events or events[-1]["type"] != "turn.completed"
            or sum(e["type"] == "turn.completed" for e in events) != 1):
        raise ValueError(f"unmetered Codex turn, stop spending and inspect {path}")
    usage = dict(events[-1]["usage"])
    usage.setdefault("cache_write_input_tokens", 0)
    usage.setdefault("reasoning_output_tokens", 0)
    tokens = budget.token_vector(usage, require_total="total_tokens" in usage)
    messages = [e["item"]["text"] for e in events if e["type"] == "item.completed"
                and e["item"]["type"] == "agent_message"]
    return budget.token_cost(MODEL, tokens), messages[-1] if messages else ""


def ask(root, prompt, available):
    if Decimal(available) <= 0:
        raise ValueError("shared budget cutoff reached")
    path = root / f"turn-{uuid.uuid4().hex}.jsonl"
    with path.open("x") as stream:
        subprocess.run(["codex", "exec", "--ephemeral", "--ignore-user-config",
                        "--skip-git-repo-check", "--sandbox", "read-only",
                        "--disable", "shell_tool", "--disable", "unified_exec",
                        "--disable", "multi_agent", "--disable", "plugins",
                        "-c", 'model_reasoning_effort="medium"', "-m", MODEL, "--json", "-"],
                       input=prompt, text=True, cwd=root, stdout=stream, check=True)
    cost, message = turn(path)
    print(message)
    return cost, message


def choose(message, choices):
    # Selection is data. Only operator-supplied argument vectors can be executed.
    index = json.loads(message)
    if type(index) is not int or not 0 <= index <= len(choices):
        raise ValueError("expected a single authorized experiment index")
    if not index:
        return None
    choice = choices[index - 1]
    return [choice["name"], choice["script"], "--minutes", str(choice["minutes"]),
            "--gpus", str(choice["gpus"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("command", choices=["init", "ask", "decide", "status", "submit", "plan", "logs", "pull"])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(sys.argv[2:])
    root = args.directory.resolve()
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(root, args.command, args.args)


def run(root, command, argv):
    pinned = root / "trial.json"
    if command == "init":
        if len(argv) != 1:
            raise ValueError("init needs one trial configuration")
        row = json.loads(Path(argv[0]).read_text())
        if row["model"] != MODEL or row["backend"] != "remote-slurm":
            raise ValueError("expected GPT-6.3 Astra and remote-slurm")
        for key in ("total_usd", "gpu_hourly_usd"):
            budget.decimal(row[key], key)
        if type(row["max_gpus"]) is not int or row["max_gpus"] < 1:
            raise ValueError("invalid GPU cap")
        row["name"] = "astra"
        remote.preflight(row, root)
        site = remote.scoped(row, root, "trial-" + uuid.uuid4().hex)
        site["local_workspace"] = str(root / "research")
        (root / "research").mkdir(exist_ok=True)
        with pinned.open("x") as file:
            json.dump(dict(row=row, site=site), file, indent=2)
        return
    trial = json.loads(pinned.read_text())
    row, site = trial["row"], trial["site"]
    cost = sum((turn(p)[0] for p in root.glob("turn-*.jsonl")), Decimal(0))
    site["shared_budget"] = dict(total_usd=row["total_usd"], gpu_hourly_usd=row["gpu_hourly_usd"],
                                 api_cost_usd=str(cost))
    with remote.bridge(site) as (_, path):
        if command in ("ask", "decide"):
            state = remote.inspect(path)
            prompt = Path(argv[0]).read_text() if argv else sys.stdin.read()
            context = dict(task=row["task"], budget=state["budget"], gpu_hourly_usd=row["gpu_hourly_usd"],
                           max_gpus=row["max_gpus"], gpu_type=row["gpu_type"])
            if command == "decide":
                choices = json.loads(prompt)["experiments"]
                prompt += ("\nChoose one reviewed experiment to launch, or stop. Return only a JSON "
                           "integer, 1-based experiment index or 0 to stop. No tools.")
            delta, message = ask(root, json.dumps(context) + "\n" + prompt, state["budget"]["available_usd"])
            site["shared_budget"]["api_cost_usd"] = str(cost + delta)
            path.write_text(json.dumps(site))
            if command == "decide":
                argv = choose(message, choices)
                command = "submit" if argv else "done"
        if command in ("submit", "plan", "logs", "pull"):
            reply = remote.invoke(path, [command, *argv])
            if reply["code"]:
                raise ValueError(reply["output"])
            if "artifact" in reply:
                target = root / "artifacts" / uuid.uuid4().hex
                target.mkdir(parents=True)
                target = target / Path(reply["name"]).name
                with target.open("xb") as f:
                    f.write(base64.b64decode(reply["artifact"], validate=True))
                print(target)
            else:
                print(reply["output"], flush=True)
        state = remote.inspect(path)
        tmp = root / "budget.tmp"
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(root / "budget.json")
        print(json.dumps(state if command == "status" else state["budget"]), file=sys.stderr)
