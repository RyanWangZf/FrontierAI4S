"""Exercise the actual Unix socket and HTTP parser with no external network."""
import errno
import http.client
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import apptainer_gateway as gateway
from apptainer_session import Relay


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.payload = dict(model="gpt-6.2-sol", stream=True, input=[{"type":"message","content":[]}])
        self.auth = {"auth_mode":"chatgpt", "tokens":{"access_token":"fake","account_id":"test-account"}}

    @patch("apptainer_session.socket.socket")
    def test_peer_already_closed_during_relay_cleanup(self, sock):
        client = Mock()
        client.recv.return_value = b""
        client.shutdown.side_effect = OSError(errno.ENOTCONN, "peer disconnected")
        upstream = sock.return_value.__enter__.return_value
        upstream.recv.return_value = b""
        Relay(client, ("127.0.0.1", 3210), None)
        upstream.connect.assert_called_once_with("/model/responses.sock")
        client.shutdown.assert_any_call(socket.SHUT_RD)

    def test_response_accounting(self):
        from decimal import Decimal
        usage = dict(input_tokens=1000, input_tokens_details=dict(cached_tokens=500),
                     output_tokens=100)
        event = {"type":"response.completed", "response":{"usage":usage}}
        line = b"data: " + json.dumps(event).encode()
        self.assertEqual(gateway.completion_cost(line, "gpt-6.2-sol"), Decimal("0.00205"))
        self.assertIsNone(gateway.completion_cost(b"data: [DONE]", "gpt-6.2-sol"))

    def test_no_hosted_tools(self):
        for tool in ["mcp", "web_search", "image_generation", "file_search", "code_interpreter"]:
            tools = [{"type":"namespace","tools":[{"type":tool}]}]
            self.assertFalse(gateway.allowed(dict(self.payload, tools=tools), "gpt-6.2-sol"))
            items = [{"type":"additional_tools","tools":tools}]
            self.assertFalse(gateway.allowed(dict(self.payload, input=items), "gpt-6.2-sol"))
        self.assertTrue(gateway.allowed(dict(self.payload, tools=[{"type":"function","name":"shell"}]), "gpt-6.2-sol"))
        self.assertFalse(gateway.allowed(dict(self.payload, previous_response_id="foreign"), "gpt-6.2-sol"))
        with self.assertRaises(ValueError):
            gateway.provider({})

    @patch("apptainer_gateway.HTTPSConnection")
    def test_back_to_back_calls_share_budget_and_do_not_wait_for_upstream_eof(self, connect):
        source = connect.return_value.getresponse.return_value
        source.status = 200
        usage = dict(input_tokens=100, output_tokens=100)
        event = dict(type="response.completed", response=dict(usage=usage))
        line = b"data: " + json.dumps(event).encode() + b"\n"
        source.readline.side_effect = [line, line]
        entered, release = threading.Event(), threading.Event()

        def close():
            entered.set()
            release.wait(5)

        connect.return_value.close.side_effect = close
        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder) / "usage.jsonl"
            with gateway.gateway(tempfile.gettempdir(), self.auth, "gpt-6.2-sol", "1", audit) as directory:
                def call():
                    conn = http.client.HTTPConnection("localhost")
                    conn.sock = socket.socket(socket.AF_UNIX)
                    conn.sock.settimeout(6)
                    try:
                        conn.sock.connect(str(directory / "responses.sock"))
                        conn.request("POST", "/v1/responses", json.dumps(self.payload))
                        response = conn.getresponse()
                        return response.status, response.read()
                    finally:
                        conn.close()

                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(call)
                    self.assertTrue(entered.wait(4))
                    second = pool.submit(call)
                    try:
                        with self.assertRaises(TimeoutError):
                            second.result(timeout=.25)
                    finally:
                        release.set()
                    for future in (first, second):
                        self.assertEqual(future.result(), (200, line+b"\n"))
            rows = [json.loads(row) for row in audit.read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[-1]["remaining"], "0.9976")

    @patch("apptainer_gateway.HTTPSConnection")
    def test_only_fixed_responses_path(self, connect):
        with gateway.gateway(tempfile.gettempdir(), self.auth, "gpt-6.2-sol", "0.00125", reserve="0.00006") as directory:
            path = directory / "responses.sock"
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

            def request(method, url, *, headers_only=False, **overrides):
                conn = http.client.HTTPConnection("untrusted.invalid")
                conn.sock = socket.socket(socket.AF_UNIX)
                conn.sock.settimeout(5)
                try:
                    conn.sock.connect(str(path))
                    # A rejected route can close immediately after the headers.
                    # Avoid racing that close with a separate HTTP body write.
                    body = None if headers_only else json.dumps(dict(self.payload, **overrides))
                    conn.request(method, url, body,
                                 {"Authorization":"untrusted", "X-Test":"value"})
                    response = conn.getresponse()
                    return response.status, response.read()
                finally:
                    conn.close()

            for method, url in (("CONNECT", "untrusted.invalid:443"), ("GET", "/v1/responses"),
                                ("POST", "/v1/models"), ("POST", "/v1/responses?test"),
                                ("POST", "https://untrusted.invalid/v1/responses")):
                with self.subTest(method=method, url=url):
                    status, _ = request(method, url, headers_only=True)
                    self.assertEqual(status, 403 if method == "POST" else 501)
            self.assertEqual(request("POST", "/v1/responses", model="other")[0], 403)
            connect.assert_not_called()
            source = connect.return_value.getresponse.return_value
            source.status = 302
            self.assertEqual(request("POST", "/v1/responses")[0], 502)
            source.status = 200
            usage = dict(input_tokens=100, output_tokens=100)
            event = dict(type="response.completed", response=dict(usage=usage))
            line = b"data: " + json.dumps(event).encode() + b"\n"
            source.readline.side_effect = [line, b"\n", b""]
            self.assertEqual(request("POST", "/v1/responses"), (200, line+b"\n"))
            self.assertEqual(request("POST", "/v1/responses")[0], 403)
            self.assertEqual(connect.call_count, 2)  # remaining $0.00005 is reserved
            self.assertEqual(connect.call_args.args[0], "chatgpt.com")
            method, url, body, headers = connect.return_value.request.call_args.args
            self.assertEqual((method, url), ("POST", "/backend-api/codex/responses"))
            self.assertEqual(headers["Authorization"], "Bearer fake")
            self.assertNotIn("X-Test", headers)
            self.assertFalse(json.loads(body)["store"])
        self.assertFalse(path.exists())
