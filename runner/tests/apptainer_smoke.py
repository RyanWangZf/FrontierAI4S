"""Opt-in smoke test using real Apptainer and Codex, with scripted offline Responses."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from apptainer_backend import Runtime, codex, load, local


class ScriptedResponses:
    """Emit native tool calls, wait for completion, then check the same file on resume."""
    status = 200

    def __init__(self, seconds):
        self.seconds = seconds
        self.calls = 0

    def request(self, method, path, body, headers):
        self.calls += 1
        n = self.calls
        if n > 20 or path != "/v1/responses" or method != "POST":
            raise ValueError("unexpected request")
        payload = json.loads(body)
        last = next(x for x in reversed(payload["input"])
                    if x.get("role") == "user" or x.get("type") == "function_call_output")
        output = last.get("output", "")
        events = []

        def emit(kind, **fields):
            event = json.dumps(dict(type=kind, **fields))
            events.extend([f"event: {kind}\n".encode(), f"data: {event}\n".encode(), b"\n"])

        def call(tool, **kwargs):
            return dict(type="function_call", name=tool, arguments=json.dumps(kwargs),
                        call_id=f"call_{n}", id=f"fc_{n}")

        response = dict(id=f"resp_{n}", model=payload["model"], object="response", status="in_progress")
        emit("response.created", response=response)
        if n == 1:
            item = call("exec_command", cmd=f"sleep {self.seconds} && echo finished > proof", yield_time_ms=1000)
        elif match := re.search(r"session ID (\d+)", output):
            item = call("write_stdin", session_id=int(match[1]), chars="", yield_time_ms=120000)
        elif last.get("role") == "user":
            item = call("exec_command", cmd="cat proof && python3 -c 'import socket; print(socket.if_nameindex())'")
        else:
            item = dict(type="message", role="assistant", id=f"msg_{n}",
                        content=[dict(type="output_text", text="End test turn")])
        emit("response.output_item.added", item=item, output_index=0)
        emit("response.output_item.done", item=item, output_index=0)
        # Simulate crossing the supervisor's 95% threshold on the second turn.
        count = 96000 if "finished" in output and "'lo'" in output else 100
        usage = dict(input_tokens=100, input_tokens_details=dict(cached_tokens=0),
                     output_tokens=count, output_tokens_details=dict(reasoning_tokens=0), total_tokens=count+100)
        response.update(status="completed", usage=usage, output=[item])
        emit("response.completed", response=response)
        self.lines = iter(events)

    def getresponse(self):
        return self

    def readline(self, size):
        return next(self.lines, b"")

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seconds", type=int, default=306)
    args = parser.parse_args()
    root = local(os.environ["EVAL_ROOT"])
    out = Path(tempfile.mkdtemp(dir=root, prefix="sandbox-smoke-"))
    print(out, flush=True)
    (out / "workspace").mkdir()
    auth = out / "dummy.json"
    auth.write_text(json.dumps({"OPENAI_API_KEY":"offline-placeholder"}))
    env = dict(os.environ, CODEX_AUTH_JSON=str(auth), CODEX_MODEL="gpt-6.2-sol",
               CODEX_REASONING="medium", API_BUDGET_USD="1", API_BUDGET_HEADROOM_USD="",
               GPU_TYPE="H200", GPUS="1", GPU_HOURLY_RATE_USD="")
    runtime = Runtime(root, "surface-code-decoding", args.gpu, env)
    runtime.check()
    with patch("apptainer_gateway.HTTPSConnection", return_value=ScriptedResponses(args.seconds)):
        codex(runtime, out, "sandbox-smoke")
    ledger = load(out / "budget.json")
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    threads = [e["thread_id"] for e in events if e["type"] == "thread.started"]
    if (len(threads) != 2 or len(set(threads)) != 1 or ledger["stop_reason"] != "api_budget"
            or ledger["elapsed_seconds"] < args.seconds or not (out / "workspace/proof").is_file()):
        raise RuntimeError("sandbox smoke failed, inspect " + str(out))
    print("Passed native execution and resume with simulated usage", ledger["elapsed_seconds"])


if __name__ == "__main__":
    main()
