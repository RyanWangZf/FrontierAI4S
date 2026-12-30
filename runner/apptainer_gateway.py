"""Host-only, trial-scoped Responses endpoint. No generic HTTP forwarding."""
from contextlib import contextmanager
from http.client import HTTPSConnection
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socketserver
import tempfile
import threading
import time

from harbor_ext import budget


def provider(auth):
    if auth.get("auth_mode") == "chatgpt":
        tokens = auth.get("tokens") or {}
        if tokens.get("account_id") and tokens.get("access_token"):
            return "chatgpt.com", "/backend-api/codex/responses", {
                "Authorization": "Bearer " + tokens["access_token"],
                "ChatGPT-Account-Id": tokens["account_id"], "originator": "codex_cli_rs"}
    elif auth.get("OPENAI_API_KEY"):
        return "api.openai.com", "/v1/responses", {"Authorization": "Bearer " + auth["OPENAI_API_KEY"]}
    raise ValueError("expected a current Codex login or API key in CODEX_AUTH_JSON")


def local_tools(tools):
    return isinstance(tools, list) and all(
        isinstance(t, dict) and (t.get("type") in ("function", "custom") or
        (t.get("type") == "namespace" and local_tools(t.get("tools")))) for t in tools)


def allowed(body, model):
    if not isinstance(body, dict) or body.get("model") != model or body.get("stream") is not True:
        return False
    if any(body.get(k) for k in ("previous_response_id", "conversation", "background", "prompt")):
        return False
    if body.get("service_tier") not in (None, "default", "auto"):
        return False
    items = body.get("input")
    if not isinstance(items, list) or not local_tools(body.get("tools", [])):
        return False
    for item in items:
        if not isinstance(item, dict):
            return False
        if item.get("type") == "additional_tools" and not local_tools(item.get("tools")):
            return False
        content = item.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") == "input_file":
                    return False
                if part.get("type") == "input_image" and not str(part.get("image_url", "")).startswith("data:"):
                    return False
    return True


def completion_cost(line, model):
    """Independently bound use of the shared model socket, including non-CLI clients."""
    if not line.startswith(b"data:"):
        return None
    data = line[5:].strip()
    if not data or data == b"[DONE]":
        return None
    event = json.loads(data)
    if event.get("type") != "response.completed":
        return None
    usage = event["response"]["usage"]
    details = usage.get("input_tokens_details") or {}
    tokens = dict(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                  cached_input_tokens=details.get("cached_tokens", 0),
                  cache_write_input_tokens=details.get("cache_write_tokens", 0),
                  reasoning_output_tokens=(usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0))
    return budget.token_cost(model, budget.token_vector(tokens, require_total=False))


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # Do not log user-controlled requests or secrets.

    def do_POST(self):
        if self.path != "/v1/responses" or self.headers.get("Transfer-Encoding") or self.headers.get("Content-Encoding"):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32 << 20:
                return self.send_error(413)
            body = json.loads(self.rfile.read(size))
            if not allowed(body, self.server.model):
                return self.send_error(403)
        except (ValueError, TypeError, RecursionError):
            return self.send_error(400)
        # The CLI can start its next request immediately on response.completed,
        # before the previous handler has returned. Serialize instead of rejecting it.
        with self.server.slot:
            if self.server.remaining <= self.server.reserve:
                # A new call can race the supervisor's next accounting poll.
                # Keep it local while the supervisor terminates the CLI.
                if self.server.reserve:
                    self.server.stopping.wait(3)
                return self.send_error(403)
            self.forward(body)

    def forward(self, body):
        body.pop("client_metadata", None)
        body["store"] = False
        # Rebuild the request. Never forward a client URL, headers or redirects.
        host, path, auth = self.server.endpoint
        upstream = HTTPSConnection(host, timeout=600)
        started = False
        cost = None
        try:
            upstream.request("POST", path, json.dumps(body).encode(),
                             {**auth, "Content-Type": "application/json", "Accept": "text/event-stream"})
            response = upstream.getresponse()
            if response.status != 200:
                print("Model upstream HTTP", response.status, "Retry-After", response.getheader("Retry-After"), flush=True)
                return self.send_error(response.status if 400 <= response.status < 600 else 502)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            started = True
            while line := response.readline(32 << 20):
                charge = completion_cost(line, self.server.model)
                if charge is not None:
                    cost = charge
                    # Finish this SSE event without waiting for upstream EOF.
                    self.wfile.write(line + b"\n")
                    break
                self.wfile.write(line)
        except (OSError, ValueError, KeyError, AttributeError, TypeError, budget.AccountingError):
            if not started:
                self.send_error(502)
        finally:
            if started:
                # An interrupted stream has unknown cost. Do not admit a fresh request.
                self.server.remaining = 0 if cost is None else self.server.remaining - cost
                if self.server.audit:
                    with self.server.audit.open("a") as log:
                        print(json.dumps(dict(epoch=time.time(), model=self.server.model,
                                              cost=None if cost is None else str(cost),
                                              remaining=str(self.server.remaining))), file=log)
            upstream.close()


@contextmanager
def gateway(tmp, auth, model, limit, audit=None, *, reserve=0):
    # A short path is required by sockaddr_un even when EVAL_ROOT is long.
    with tempfile.TemporaryDirectory(prefix="model-", dir=tmp) as directory:
        path = Path(directory) / "responses.sock"
        with socketserver.ThreadingUnixStreamServer(str(path), Handler) as server:
            os.chmod(path, 0o600)
            server.endpoint = provider(auth)
            server.model = model
            server.audit = audit
            server.slot = threading.Lock()
            server.remaining = budget.decimal(limit, "API_BUDGET_USD")
            server.reserve = budget.decimal(reserve, "API_BUDGET_HEADROOM_USD", allow_zero=True)
            server.stopping = threading.Event()
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                yield path.parent
            finally:
                server.stopping.set()
                server.shutdown()
                worker.join()
