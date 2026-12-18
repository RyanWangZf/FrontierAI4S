"""Container entry point. No host home, Docker socket or shell-sourced env files."""
import ctypes as c
import json
import os
from pathlib import Path
import shlex
import sys
import time

sys.path.insert(0, "/opt")
import budget


def check_devices(cfg):
    driver = c.CDLL("libcuda.so.1")
    count = c.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(c.byref(count)) or count.value != int(cfg["gpus"]):
        raise RuntimeError("wrong CUDA device count")
    for index in range(count.value):
        name = c.create_string_buffer(256)
        if driver.cuDeviceGetName(name, len(name), index) or cfg["gpu_type"] not in name.value.decode().split():
            raise RuntimeError("unexpected GPU model")
        print("CUDA", index, name.value.decode(), flush=True)


def main():
    cfg = json.loads(Path("/tmp/launch.json").read_text())
    check_devices(cfg)
    os.chdir("/workspace")
    os.environ.update(HOME="/tmp/home", TMPDIR="/tmp", XDG_CACHE_HOME="/tmp/cache",
                      CLAUDE_CONFIG_DIR="/tmp/home/.claude", PYTHONDONTWRITEBYTECODE="1",
                      PATH="/opt/bin:/tmp/home/.local/bin:" + os.environ["PATH"])
    tools = Path.home() / ".local/bin"
    tools.mkdir(parents=True)
    output = "/logs/agent/stream.jsonl"
    mock = cfg["auth_mode"] == "mock"
    drain_at = None
    if mock:
        # Always resolve the fixture first, even if the base image includes a CLI.
        os.environ["PATH"] = str(tools) + ":" + os.environ["PATH"]
        (tools / "claude").symlink_to("/opt/frontier/mock_claude.py")
        # Cross the normal supervisor drain boundary shortly after launch.
        if cfg["segment"]["number"] == 1:
            drain_at = time.time() + 6
            Path("/tmp/drain").write_text(str(drain_at))
    prompt = "Read /workspace/instruction.md and follow the task contract. Keep the best replayable submission."
    resume = "Continue the research from the saved session and workspace. Keep the best replayable submission."
    if cfg["kind"] == "claude-code":
        if cfg["profile"]:
            os.environ["ANTHROPIC_BASE_URL"] = cfg["profile"]["base_url"]
        flags = ["claude", "--verbose", "--output-format=stream-json", "--model", cfg["model"]]
        if cfg["reasoning"] != "default":
            flags.extend(["--effort", cfg["reasoning"]])
        if not mock:
            flags.append("--dangerously-skip-permissions")
        base = shlex.join(flags)
        first = base + " --print " + shlex.quote(prompt)
        again = base + " --continue --print " + shlex.quote(resume)
    else:
        (tools / "agy").symlink_to("/opt/bin/agy")
        base = shlex.join(["agy", "--dangerously-skip-permissions", "--output-format", "stream-json",
                           "--disable-slash-commands", "--model", budget.model_id(cfg["model"])])
        first = base + " --prompt=" + shlex.quote(prompt)
        again = base + " --continue --prompt=" + shlex.quote(resume)
    cfg.update(first=first + " | tee " + output, resume=again + " | tee -a " + output, output=output)
    return budget.supervise(cfg, drain_at=drain_at)


if __name__ == "__main__":
    sys.exit(main())
