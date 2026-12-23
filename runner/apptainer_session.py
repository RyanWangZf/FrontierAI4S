"""Run inside a single networkless Apptainer process for the whole trial."""
import errno
import json
import os
from pathlib import Path
import shlex
import socket
import socketserver
import threading

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/opt/frontier")
    import budget
else:
    from harbor_ext import budget


class Relay(socketserver.BaseRequestHandler):
    """Bridge one loopback HTTP connection to the host's fixed Responses socket."""

    def handle(self):
        def copy(source, target):
            try:
                while chunk := source.recv(65536):
                    target.sendall(chunk)
            except OSError:
                pass
            finally:
                try:
                    target.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        with socket.socket(socket.AF_UNIX) as upstream:
            upstream.connect("/model/responses.sock")
            thread = threading.Thread(target=copy, args=(self.request, upstream), daemon=True)
            thread.start()
            copy(upstream, self.request)
            try:
                self.request.shutdown(socket.SHUT_RD)
            except OSError as exc:
                if exc.errno != errno.ENOTCONN:
                    raise
            finally:
                thread.join()


CONFIG = """web_search = "disabled"
project_doc_max_bytes = 0
approval_policy = "never"
sandbox_mode = "danger-full-access"
model_provider = "frontier"
[model_providers.frontier]
name = "Frontier Responses"
base_url = "http://127.0.0.1:{port}/v1"
wire_api = "responses"
env_key = "FRONTIER_LOCAL_KEY"
supports_websockets = false
[features]
enable_request_compression = false
apps = false
plugins = false
remote_plugin = false
tool_suggest = false
skill_mcp_dependency_install = false
browser_use = false
browser_use_external = false
browser_use_full_cdp_access = false
computer_use = false
in_app_browser = false
image_generation = false
realtime_conversation = false
[agents]
enabled = false
"""


def supervise(cfg, root, binary, port):
    home = root / "codex"
    home.mkdir(mode=0o700)
    os.environ.update(CODEX_HOME=str(home), FRONTIER_LOCAL_KEY="local-only",
                      PATH=str(binary.parent) + os.pathsep + os.environ["PATH"])
    (home / "config.toml").write_text(CONFIG.format(port=port))
    (root / "continue.txt").write_text(budget.CODEX_CONTINUE_PROMPT)
    options = ["--json", "--skip-git-repo-check", "-m", cfg["model"],
               "-c", "model_reasoning_effort=" + json.dumps(cfg["reasoning"]), "-"]
    first = shlex.join([str(binary), "exec", *options])
    resume = shlex.join([str(binary), "exec", "resume", "--last", *options])
    output = root / "events.jsonl"
    dest = shlex.quote(str(output))
    cfg.update(output=str(output), codex_binary=str(binary),
               first=f"{first} < {shlex.quote(str(root/'initial.txt'))} >> {dest}",
               resume=f"{resume} < {shlex.quote(str(root/'continue.txt'))} >> {dest}")
    # API-budget trials must keep resuming successful short research turns.
    return budget.supervise(cfg, quick_seconds=0)


def main():
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("research requires a private loopback-only network namespace")
    root = Path("/trial")
    cfg = json.loads((root / "trial.json").read_text())
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Relay) as relay:
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        try:
            return supervise(cfg, root, Path("/opt/frontier/codex"), relay.server_address[1])
        finally:
            relay.shutdown()
            thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
