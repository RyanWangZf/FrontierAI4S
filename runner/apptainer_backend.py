"""Local Apptainer task runtime and Codex stdio tool. No secrets enter task mounts."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess as sp
import sys
import tempfile
import time

import submission
from compute import check_gpu
from harbor_ext import budget

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]


def local(path):
    p = Path(path)
    if not p.is_absolute() or not p.is_relative_to(BASE) or p.resolve() != p or ".." in p.parts:
        raise ValueError(f"unsafe local path {p}")
    return p


def load(path):
    return json.loads(local(path).read_text())


class Runtime:
    def __init__(self, root, task, gpu, env):
        self.root = local(root)
        self.task = local(HERE.parent / "tasks" / task)
        self.profile = local(Path(env.get("ENVS_DIR") or root / "envs") / (task + ".apptainer.json"))
        self.cfg = load(self.profile)
        self.cfg.pop("guidance", None)  # Ignore legacy prompt overrides.
        self.gpu = gpu
        self.env = env
        self.app = local(self.cfg["binary"])
        self.image = local(self.cfg["image"])
        self.uuid = None

    def devices(self):
        if self.uuid is None:
            check_gpu(self.gpu, self.env["GPU_TYPE"], int(self.env["GPUS"]))
            values = sp.check_output(["nvidia-smi", "-i", self.gpu, "--query-gpu=uuid",
                                      "--format=csv,noheader"], text=True).splitlines()
            if len(values) != int(self.env["GPUS"]):
                raise ValueError("device count mismatch")
            self.uuid = ",".join(values)
        return self.uuid

    def check(self):
        for p in (self.app, self.image, local(self.env["CODEX_BIN"]), local(self.env["CODEX_AUTH_JSON"]),
                  self.task / "instruction.md"):
            if not p.is_file():
                raise ValueError(f"missing {p}")
        helper = local(Path(self.env["CODEX_BIN"]).with_name("codex-code-mode-host"))
        if not os.access(helper, os.X_OK):
            raise ValueError("missing executable codex-code-mode-host next to CODEX_BIN")
        if not self.cfg["stages"] or not self.cfg["expect"]:
            raise ValueError("incomplete Apptainer task profile")
        for mounts in [self.cfg["research"], *(s["mounts"] for s in self.cfg["stages"])]:
            for source in mounts.values():
                if not source.startswith("@") and not local(source).exists():
                    raise ValueError(f"missing {source}")
        self.devices()
        sp.run([self.app, "version"], check=True)

    def command(self, work, mounts, gpu, cwd, args):
        local(work)
        for part in ("home", "tmp", "config"):
            local(work / part).mkdir(parents=True, exist_ok=True)
        env = dict(PATH=os.environ["PATH"], HOME=str(work / "home"), TMPDIR=str(work / "tmp"),
                   XDG_CACHE_HOME=str(work / "cache"), APPTAINER_TMPDIR=str(work / "tmp"),
                   APPTAINER_CONFIGDIR=str(work / "config"), APPTAINER_CACHEDIR=str(work / "cache/apptainer"))
        cmd = [self.app, "exec", "--containall", "--cleanenv", "--no-mount", "cwd,hostfs",
               "--net", "--network", "none", "--home", f"{work}/home:/localhome", "--pwd", cwd,
               "--bind", f"{work}/tmp:/scratch"]
        if gpu:
            cmd += ["--nv", "--env", "CUDA_VISIBLE_DEVICES=" + self.devices()]
        for dest, (src, mode) in mounts.items():
            if not dest.startswith("/") or any(c in str(src)+dest for c in ",:\n"):
                raise ValueError("invalid mount")
            cmd += ["--bind", f"{local(src)}:{dest}:{mode}"]
        cmd += [self.image, "env", "TMPDIR=/scratch", "PYTHONDONTWRITEBYTECODE=1",
                "PYTHONUNBUFFERED=1", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4",
                *self.cfg.get("environment", []), *args]
        return list(map(str, cmd)), env

    def research(self, out, command):
        mounts = {dst: (src, "ro") for dst, src in self.cfg["research"].items()}
        if "/workspace" in mounts:
            raise ValueError("research mounts must not replace the workspace")
        return self.command(out / "research", {"/workspace": (out / "workspace", "rw"), **mounts},
                            True, "/workspace", ["bash", "-c", command])

    def score(self, out, policy):
        with local(self.root / ".verify.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._score(out, policy)

    def _score(self, out, policy):
        pinned = load(out / "profile.json") if (out / "profile.json").exists() else self.cfg
        pinned.pop("guidance", None)
        if pinned != self.cfg:
            raise ValueError("task profile changed since research")
        archives = out / "submissions"
        for sid in submission.picks(archives, policy, 6):
            entry = local(archives / sid)
            if submission.package_hash(entry / "code") != load(entry / "metadata.json")["content_hash"]:
                raise ValueError("archived submission changed")
            if submission.completed(entry) and load(entry / "metadata.json")["evaluation_status"] == "completed":
                continue
            attempt = Path(tempfile.mkdtemp(dir=entry, prefix="verify-"))
            submission.status(entry, "running", attempt.name)
            try:
                self.verify(entry, attempt)
                submission.status(entry, "completed", attempt.name)
            except BaseException:
                submission.status(entry, "failed", attempt.name)
                raise
            finally:
                if (attempt / "verify.log").exists():
                    shutil.copyfile(attempt / "verify.log", entry / "verify.log")
        submission.curve(archives)

    def verify(self, entry, attempt):
        with (attempt / "verify.log").open("w") as log:
            for stage in self.cfg["stages"]:
                mounts = {}
                for dst, src in stage["mounts"].items():
                    if src == "@code":
                        mounts[dst] = (entry / "code", "ro")
                    elif src.startswith("@"):
                        folder = local(attempt / src[1:])
                        if not folder.is_relative_to(attempt):
                            raise ValueError("invalid stage directory")
                        mounts[dst] = (folder, "ro")
                    else:
                        mounts[dst] = (src, "ro")
                name = stage["name"]
                if not re.fullmatch("[a-z0-9_-]+", name):
                    raise ValueError("invalid stage name")
                folder = attempt / name
                folder.mkdir()
                mounts["/out"] = (folder, "rw")
                cmd, env = self.command(attempt / ("work-" + name), mounts, stage["gpu"],
                                        stage.get("cwd", "/out"), stage["argv"])
                print(name, self.uuid if stage["gpu"] else "CPU", file=log, flush=True)
                sp.run(cmd, env=env, stdout=log, stderr=sp.STDOUT, timeout=stage["timeout"], check=True)
        results = local(attempt / self.cfg["results"])
        report = load(results / "report.json")
        if any(report.get(k) != v for k, v in self.cfg["expect"].items()):
            raise ValueError(f"verifier rejected results in {results}")
        reward = load(results / "reward.json")
        submission.write_json(entry / "report.json", report)
        submission.write_json(entry / "reward.json", {k:v for k,v in reward.items() if type(v) in (int,float)})
        if not submission.completed(entry):
            raise ValueError("invalid verifier reward")


def serve(runtime, out):
    tool = dict(name="task_shell", description="Run bash in the offline GPU task container at /workspace. Files persist, processes do not.",
                inputSchema={"type":"object","properties":{"command":{"type":"string"}},"required":["command"],"additionalProperties":False})
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        method = req["method"]
        reply = dict(jsonrpc="2.0", id=req["id"])
        if method == "initialize":
            reply["result"] = dict(protocolVersion=req["params"]["protocolVersion"], capabilities={"tools":{}},
                                   serverInfo={"name":"frontier","version":"1.0"})
        elif method == "tools/list":
            reply["result"] = {"tools":[tool]}
        elif method == "tools/call" and req["params"]["name"] == "task_shell":
            try:
                cmd, env = runtime.research(out, req["params"]["arguments"]["command"])
                with tempfile.TemporaryFile(dir=out) as log:
                    proc = sp.run(cmd, env=env, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT, timeout=300)
                    log.seek(max(0, log.tell()-16000))
                    result = f"exit {proc.returncode}\n" + log.read().decode(errors="replace")
            except Exception as exc:
                result = str(exc)
            reply["result"] = {"content":[{"type":"text","text":result}]}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = dict(code=-32601, message="unknown method")
        print(json.dumps(reply), flush=True)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


@contextlib.contextmanager
def capture(out):
    archives = out / "submissions"
    archives.mkdir()
    (archives / ".start").write_text(str(time.time()))
    ready = out / "ready"
    with (out / "submission.log").open("w") as log:
        watcher = sp.Popen([sys.executable, HERE / "submission.py", "watch", out / "workspace/submission",
                            ready, "--local-root", archives], stdout=log, stderr=sp.STDOUT)
        try:
            for _ in range(100):
                if ready.exists():
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("submission watcher failed to start")
            yield
            time.sleep(2.5)
            if watcher.poll() is not None:
                raise RuntimeError("submission watcher failed")
        finally:
            stop(watcher)
    submission.archive_local(archives, local(out / "workspace/submission"), "final")


def codex(runtime, out, name):
    env = runtime.env
    cap = budget.decimal(env["API_BUDGET_USD"], "API_BUDGET_USD")
    model = budget.model_id(env["CODEX_MODEL"])
    binary = local(env["CODEX_BIN"])
    agent = out / "agent"
    agent.mkdir()
    work = agent / "control"
    work.mkdir()
    home = agent / "codex"
    home.mkdir(mode=0o700)
    auth = home / "auth.json"
    cfg = dict(kind="codex", trial=name, model=model, reasoning=env["CODEX_REASONING"], budget=str(cap),
               codex_binary=str(binary), auth_mode="chatgpt", headroom=env.get("API_BUDGET_HEADROOM_USD", ""),
               gpu_type=env["GPU_TYPE"], gpus=env["GPUS"], gpu_rate=env["GPU_HOURLY_RATE_USD"])
    child = dict(PATH=env["PATH"], HOME=str(agent), CODEX_HOME=str(home), TMPDIR=str(work),
                 XDG_CACHE_HOME=str(agent / "cache"), GIT_CONFIG_NOSYSTEM="1", PYTHONDONTWRITEBYTECODE="1")
    args = [str(HERE / "apptainer_backend.py"), "tool", str(runtime.root), runtime.task.name, str(out),
            runtime.gpu, cfg["gpu_type"], cfg["gpus"], str(runtime.profile.parent)]
    config = f'''web_search = "disabled"
sandbox_mode = "read-only"
project_doc_max_bytes = 0
approval_policy = "never"
[features]
shell_tool = false
unified_exec = false
view_image = false
apps = false
plugins = false
remote_plugin = false
browser_use = false
image_generation = false
shell_snapshot = false
[agents]
enabled = false
[mcp_servers.frontier]
command = {json.dumps(sys.executable)}
args = {json.dumps(args)}
required = true
tool_timeout_sec = 330
[mcp_servers.frontier.tools.task_shell]
approval_mode = "approve"
'''
    (home / "config.toml").write_text(config)
    instructions = local(runtime.task / "instruction.md").read_text()
    prompt = ("Use only the frontier task_shell MCP tool in the offline task container. "
              "Work in /workspace. Do not access the controller or its files. "
              "Each shell call has a 300 second timeout. Files persist across calls.\n" + instructions)
    (work / "initial.txt").write_text(prompt)
    (work / "continue.txt").write_text(budget.CODEX_CONTINUE_PROMPT)
    options = ["--json", "--skip-git-repo-check", "-m", model,
               "-c", "model_reasoning_effort=" + json.dumps(cfg["reasoning"]), "-"]
    first = shlex.join([str(binary), "exec", *options])
    resume = shlex.join([str(binary), "exec", "resume", "--last", *options])
    output = out / "events.jsonl"
    dest = shlex.quote(str(output))
    cfg.update(output=str(output), first=f"{first} < initial.txt >> {dest}",
               resume=f"{resume} < continue.txt >> {dest}")
    try:
        shutil.copyfile(local(env["CODEX_AUTH_JSON"]), auth)
        auth.chmod(0o600)
        # Run the supervisor separately so its child cleanup cannot stop the watcher.
        with (agent / "stderr.log").open("xb") as log:
            sp.run([sys.executable, HERE / "harbor_ext/budget.py", "supervise", json.dumps(cfg)],
                   env=child, cwd=work, stderr=log, check=True)
    finally:
        auth.unlink(missing_ok=True)


def run(runtime, name, package=None):
    if not re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
        raise ValueError("invalid trial name")
    if package is None:
        runtime.check()
    out = local(runtime.root / ("results" if package is None else "trials-verify") / name)
    out.mkdir(parents=True)
    (out / "task").write_text(runtime.task.name+"\n")
    (out / "workspace/research").mkdir(parents=True)
    submission.write_json(out / "profile.json", runtime.cfg)
    if package is None:
        with capture(out):
            codex(runtime, out, name)
    else:
        submission.archive_local(out / "submissions", local(package), "final")
    if package is not None or runtime.env.get("DEFER_SCORING") != "1":
        runtime.score(out, "final")
        final = submission.picks(out / "submissions", "final", 1)[0]
        for filename in ("reward.json", "report.json", "verify.log"):
            shutil.copyfile(out / "submissions" / final / filename, out / filename)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "tool":
        root, task, out, gpu, sku, count, profiles = sys.argv[2:]
        serve(Runtime(Path(root), task, gpu, dict(GPU_TYPE=sku, GPUS=count, ENVS_DIR=profiles)), local(out))
    elif sys.argv[1] in ("run", "verify"):
        run(Runtime(Path(os.environ["EVAL_ROOT"]), sys.argv[2], os.environ["GPU_IDS"], os.environ),
            sys.argv[3], sys.argv[4] if sys.argv[1] == "verify" else None)
