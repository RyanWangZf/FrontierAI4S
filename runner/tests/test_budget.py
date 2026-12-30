"""Offline tests for the budget controller; all model usage is synthetic."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
from harbor_ext import budget


def tokens(i, c=0, w=0, o=0, r=0):
    return dict(input_tokens=i, cached_input_tokens=c, cache_write_input_tokens=w,
                output_tokens=o, reasoning_output_tokens=r, total_tokens=i+o)


def vector(**kwargs):
    return budget.token_vector(tokens(**kwargs))


def cfg(directory, kind="codex", limit="1", seconds=""):
    models = {"codex": "openai/gpt-6.1-sol", "claude-code": "anthropic/claude-opus-5-5",
              "antigravity": "google/gemini-4-neon"}
    return dict(kind=kind, model=models[kind],
                budget=limit, headroom="", seconds=seconds, trial="offline",
                auth_mode="mock", output=str(Path(directory) / "output.jsonl"))


class AccountingTests(unittest.TestCase):
    def test_total_budget_config_and_clock(self):
        model = "openai/gpt-6.1-sol"
        self.assertEqual(budget.resolve_budget("codex", model, "", "", total="200", gpus="1"),
                         (Decimal(200), Decimal(10), None, Decimal("2.50")))
        for api, rate, gpus in (("200", "2.5", "1"), ("", "0", "1"), ("", "nan", "1"),
                                ("", "2.5", "2"), ("", "2.5", "task")):
            with self.subTest(api=api, rate=rate, gpus=gpus), self.assertRaises(budget.AccountingError):
                budget.resolve_budget("codex", model, api, "", total="200", gpu_rate=rate, gpus=gpus)
        with tempfile.TemporaryDirectory() as tmp:
            c = dict(cfg(tmp, limit="200"), budget_kind="total", gpus="1", gpu_rate="2.50")
            ledger = budget.Ledger(c, tmp)
            ledger.cost = Decimal("100")
            self.assertEqual(ledger.gpu_cost(144000), Decimal(100))
            self.assertEqual(ledger.total_cost(144000), Decimal(200))
            self.assertEqual(ledger.budget_reason, "total_budget")

    def test_claude_stream_price_and_native_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = dict(cfg(tmp, "claude-code"), budget_kind="total", gpus="1", gpu_rate="2.50")
            ledger = budget.Ledger(c, tmp)
            meter = budget.ClaudeMeter(ledger, c["output"])
            meter.begin()
            u = dict(input_tokens=100000, output_tokens=0, cache_read_input_tokens=0,
                     cache_creation_input_tokens=0)
            def event(typ, **kw):
                meter.stream_event(dict(event=dict(type=typ, **kw)))
            event("message_start", message=dict(id="msg_1",model="claude-opus-5-5",usage=u))
            event("message_delta", usage={"output_tokens":25000})
            event("message_delta", usage={"output_tokens":25000})
            event("message_stop")
            self.assertEqual(ledger.provisional, Decimal(".90"))
            self.assertEqual(meter.stream_completed, 1)
            Path(c["output"]).write_text(json.dumps(dict(type="result", session_id="s",
                total_cost_usd=0.91, modelUsage={"claude-opus-5-5":{"inputTokens":100000,"outputTokens":25000,
                   "cacheReadInputTokens":0,"cacheCreationInputTokens":0,"costUSD":0.91,"costBasis":"managed"}}))+"\n")
            self.assertFalse(meter.finish())
            self.assertEqual(ledger.cost, Decimal(".90"))
            self.assertEqual(ledger.native_cost, Decimal(".91"))
            self.assertEqual(ledger.provisional, 0)
            self.assertTrue(ledger.native_reconciled)
        u = dict(input_tokens=100000, output_tokens=10000, cache_read_input_tokens=100000,
                 cache_creation_input_tokens=100000,
                 cache_creation={"ephemeral_5m_input_tokens":50000,"ephemeral_1h_input_tokens":50000})
        self.assertEqual(budget.claude_stream_cost("claude-opus-5-5", u), Decimal("1.27"))

    def test_constraints(self):
        model = "openai/gpt-6.1-sol"
        self.assertEqual(budget.constraints("codex", model, "", "")[2], 86400)
        self.assertEqual(budget.constraints("codex", model, "200", ""), (Decimal(200), Decimal(10), None))
        self.assertEqual(budget.constraints("codex", model, "200", "48")[2], 172800)
        self.assertEqual(budget.constraints("codex", model, "200", "", codex_version="0.163.0")[2], None)
        for value in ("nan", "inf", "-1", "0", "oops"):
            with self.subTest(value=value), self.assertRaises(budget.AccountingError):
                budget.constraints("codex", model, value, "")
        for kind, m, grace, reserve in (("antigravity", model, "0", ""),
                                         ("codex", "unpriced", "0", ""),
                                         ("codex", model, "300", ""),
                                         ("codex", model, "0", "200")):
            with self.assertRaises(budget.AccountingError):
                budget.constraints(kind, m, "200", "", grace, reserve)

    def test_cost_and_long_context(self):
        usage = vector(i=100000, c=50000, w=10000, o=20000, r=19000)
        self.assertEqual(budget.token_cost("gpt-6.1-sol", usage), Decimal(".310"))
        self.assertEqual(budget.token_cost("gpt-6.1-sol", vector(i=300000, o=10000)), Decimal("1.35"))
        with self.assertRaises(budget.AccountingError):
            budget.token_vector(tokens(100, c=90, w=20))
        with self.assertRaises(budget.AccountingError):
            budget.token_vector({"input_tokens": 2})

    def test_agy_resume_and_disjoint_cache_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = budget.Ledger(cfg(tmp, "antigravity"), tmp)
            meter = budget.AgyMeter(ledger, Path(tmp)/"stream.jsonl")
            for i in (1, 2):
                meter.begin()
                meter.observe(dict(event="init", conversation_id="s", init={"model":"gemini-4-neon"}))
                # Real 1.5.24 output for Gemini prompt=120, cached=80, visible=7, thinking=13.
                usage = dict(input_tokens=40, cache_read_tokens=80, output_tokens=20,
                             thinking_tokens=13, total_tokens=60)
                step = dict(event="step_update", step_update=dict(
                    conversation_id="s", state="DONE", step_index=i, usage=usage))
                meter.observe(step)
                meter.observe(step)
                meter.observe(dict(event="result", result=dict(conversation_id="s", status="SUCCESS",
                    usage={key: count*i for key, count in usage.items()})))
                meter.finish()
            self.assertEqual(ledger.cost, Decimal(".000864"))
            self.assertTrue(ledger.native_reconciled)

    def test_agy_hydrogen_effort_slug_has_standard_rate(self):
        model = "google/gemini-4-hydrogen-medium"
        self.assertEqual(budget.resolve_budget("antigravity", model, "", "", total="10", gpus="1"),
                         (Decimal("10"), Decimal(".5"), None, Decimal("2.50")))
        self.assertEqual(budget.AGY_RATES[budget.agy_price_model(model)], ("1.50", ".075", "7.50"))

    def test_tail_partial_duplicate_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"log"
            p.write_bytes(b'{"a":1}\n{"a":')
            tail = budget.Tail(p)
            self.assertEqual(list(tail.read()), [{"a": 1}])
            self.assertEqual(list(tail.read()), [])
            with p.open("ab") as f:
                f.write(b'2}\n')
            self.assertEqual(list(tail.read()), [{"a": 2}])
            p.write_text("")
            with self.assertRaises(budget.AccountingError):
                list(tail.read())

    def test_codex_counter_resume_and_missing_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = budget.Ledger(cfg(tmp), tmp)
            meter = budget.CodexMeter(ledger, Path(tmp)/"output", tmp)
            meter.thread = "thread"; meter.model = "gpt-6.1-sol"
            def see(total, last):
                meter.observe(dict(total_token_usage=tokens(*total), last_token_usage=tokens(*last)))
            see((100000,0,0,10000), (100000,0,0,10000))
            self.assertEqual(ledger.cost, Decimal(".3"))
            see((100000,0,0,10000), (100000,0,0,10000))
            self.assertEqual(ledger.cost, Decimal(".3"))
            meter.observe(dict(total_token_usage=tokens(100000,0,0,10000),
                               last_token_usage=dict(tokens(0,0,0,0), total_tokens=19216)))
            self.assertEqual(ledger.cost, Decimal(".3"))
            meter.begin()
            see((120000,0,0,11000), (20000,0,0,1000))
            self.assertEqual(ledger.cost, Decimal(".35"))
            meter.begin()
            see((10000,0,0,500), (10000,0,0,500))
            self.assertEqual(ledger.cost, Decimal(".375"))
            with self.assertRaises(budget.AccountingError):
                see((20000,0,0,1000), (1,0,0,1))
            with self.assertRaises(budget.AccountingError):
                budget.Ledger(cfg(tmp), tmp)

    def test_claude_session_total_not_double_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cfg(tmp, "claude-code")
            ledger = budget.Ledger(c, tmp)
            meter = budget.ClaudeMeter(ledger, c["output"])
            for idx, (delta, total) in enumerate(((15000,15000),(20000,35000))):
                meter.begin()
                meter.stream_event(dict(event=dict(type="message_start",message=dict(
                    id=f"m{idx}",model="claude-opus-5-5",usage=dict(input_tokens=0,output_tokens=0)))))
                meter.stream_event(dict(event=dict(type="message_delta",usage=dict(output_tokens=delta))))
                meter.stream_event(dict(event=dict(type="message_stop")))
                with open(c["output"], "a") as f:
                    f.write(json.dumps(dict(type="result", session_id="s", subtype="success",
                         total_cost_usd=0.01, modelUsage={"claude-opus-5-5":{
                         "inputTokens":0,"outputTokens":total,"cacheReadInputTokens":0,
                         "cacheCreationInputTokens":0,"costBasis":"unknown"}}))+"\n")
                self.assertFalse(meter.finish())
            self.assertEqual(ledger.cost, Decimal(".7"))
            meter.begin()
            with self.assertRaises(budget.AccountingError):
                meter.finish()

    def test_claude_missing_stream_or_unpriced_model_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cfg(tmp, "claude-code")
            ledger = budget.Ledger(c, tmp)
            meter = budget.ClaudeMeter(ledger, c["output"])
            Path(c["output"]).write_text(json.dumps(dict(type="result", session_id="s",
                total_cost_usd=0.3, modelUsage={"mock":{"costUSD":0.3,"costBasis":"unknown"}}))+"\n")
            with self.assertRaises(budget.AccountingError):
                meter.finish()

    def test_claude_reconciles_multiple_indexed_results_in_one_invocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cfg(tmp, "claude-code")
            ledger = budget.Ledger(c, tmp)
            meter = budget.ClaudeMeter(ledger, c["output"])
            meter.begin()
            model = "claude-opus-5-5"

            def usage(output):
                return {model: dict(inputTokens=0, outputTokens=output,
                                    cacheReadInputTokens=0, cacheCreationInputTokens=0)}

            output = Path(c["output"])
            total = 0
            for index, delta in enumerate((15000, 20000)):
                total += delta
                for event in (dict(type="message_start", message=dict(
                                  id=f"msg_{index}", model=model, usage=dict(input_tokens=0, output_tokens=0))),
                              dict(type="message_delta", usage=dict(output_tokens=delta)),
                              dict(type="message_stop")):
                    meter.stream_event(dict(event=event))
                self.assertFalse(ledger.native_reconciled)
                result = dict(type="result", session_id="s", subtype="success", result_index=index,
                              modelUsage=usage(total), model_usage_since_last_result=usage(delta))
                with output.open("a") as f:
                    f.write((json.dumps(result)+"\n")*2)
                meter.poll()
                self.assertTrue(ledger.native_reconciled)
                self.assertEqual(ledger.provisional, 0)
            self.assertFalse(meter.finish())
            self.assertEqual(ledger.cost, Decimal(".7"))

            meter.stream_event(dict(event=dict(type="message_start", message=dict(
                id="msg_pending", model=model, usage=dict(input_tokens=0, output_tokens=0)))))
            with self.assertRaises(budget.AccountingError):
                meter.finish(interrupted=True)


class RunnerShellTests(unittest.TestCase):
    def test_trial_constraint_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"envs").mkdir()
            (p/"envs"/"mock.env").write_text("X=1\n")
            docker = p/"fake-docker"
            docker.write_text("#!"+sys.executable+"\nimport json,sys; print(json.dumps(sys.argv[1:]))\n")
            docker.chmod(0o755)
            env = dict(os.environ, EVAL_ROOT=tmp, DOCKER=str(docker), AGENT_KIND="codex",
                       CODEX_MODEL="openai/gpt-6.1-sol", CODEX_VERSION="0.160.1",
                       API_BUDGET_USD="", API_BUDGET_HEADROOM_USD="", HOURS="",
                       TOTAL_BUDGET_USD="", TOTAL_BUDGET_HEADROOM_USD="", GPU_HOURLY_RATE_USD="",
                       GRACE_SECONDS="0", GPUS="1")
            def run(name, limit="", hours="", total="", **overrides):
                result = subprocess.run(["bash", str(RUNNER/"run_trial.sh"), name, "mock", hours],
                    env=dict(env, API_BUDGET_USD=limit, TOTAL_BUDGET_USD=total, **overrides),
                    text=True, capture_output=True, check=True)
                return json.loads(result.stdout)
            args = run("time")
            self.assertEqual(args[args.index("--agent-timeout")+1], "86400")
            self.assertIn("harbor", args)
            args = run("cost", "200")
            self.assertNotIn("--agent-timeout", args)
            self.assertIn("HARBOR_BUDGET_SECONDS=", args)
            self.assertIn("HARBOR_API_BUDGET_USD=200", args)
            self.assertIn("harbor_ext.budget_trial", args)
            oauth_file = p/"oauth-fixture"
            oauth_file.touch()
            args = run("agy-oauth", total="10", AGENT_KIND="antigravity",
                       AGY_MODEL="google/gemini-4-hydrogen-medium", AGY_OAUTH_FILE=str(oauth_file),
                       GEMINI_API_KEY="", GOOGLE_API_KEY="")
            self.assertIn("HARBOR_BUDGET_AUTH_MODE=google-oauth", args)
            self.assertIn(f"{oauth_file}:/run/frontier-agy-oauth:ro", args)
            self.assertIn("daily-cloudcode-pa.googleapis.com", args)
            self.assertNotIn("generativelanguage.googleapis.com", args)
            self.assertNotIn("GEMINI_API_KEY", args)
            self.assertNotIn("GOOGLE_API_KEY", args)
            args = run("agy", total="10", AGENT_KIND="antigravity",
                       AGY_MODEL="google/gemini-4-neon", GEMINI_API_KEY="fixture")
            self.assertIn("HARBOR_TOTAL_BUDGET_USD=10", args)
            self.assertIn("HARBOR_BUDGET_MODEL=google/gemini-4-neon", args)
            self.assertIn("HARBOR_BUDGET_AUTH_MODE=gemini-api-key", args)
            self.assertIn("GEMINI_API_KEY", args)
            self.assertNotIn("fixture", args)
            self.assertIn("harbor_ext.budget_trial", args)
            args = run("joint", "200", "48")
            self.assertNotIn("--agent-timeout", args)
            self.assertIn("HARBOR_BUDGET_SECONDS=172800", args)
            args = run("total", total="200")
            self.assertNotIn("--agent-timeout", args)
            self.assertIn("HARBOR_TOTAL_BUDGET_USD=200", args)
            self.assertIn("HARBOR_GPU_HOURLY_RATE_USD=2.50", args)
            self.assertIn("HARBOR_BUDGET_GPUS=1", args)
            self.assertIn("HARBOR_BUDGET_SECONDS=", args)
            result = subprocess.run(["bash", str(RUNNER/"run_trial.sh"), "cost", "mock"],
                    env=dict(env, API_BUDGET_USD="200"), text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)


FAKE = r'''
import json, os, pathlib, sys, time
from decimal import Decimal
kind = pathlib.Path(sys.argv[0]).name
if "--version" in sys.argv:
    print({"codex":"codex-cli 0.163.0", "claude":"2.1.400 (Claude Code)", "agy":"1.5.24"}[kind])
    sys.exit(0)
if "--help" in sys.argv:
    print("--json --max-budget-usd --output-format --continue --include-partial-messages --disallowedTools "
          "stream-json --disable-slash-commands --print-timeout")
    sys.exit(0)
root = pathlib.Path(os.environ["FAKE_ROOT"])
calls = root/"calls.jsonl"
n = len(calls.read_text().splitlines())+1 if calls.exists() else 1
with calls.open("a") as f:
    f.write(json.dumps(sys.argv[1:])+"\n")
if kind == "agy":
    def event(kind, **payload):
        print(json.dumps(dict(event=kind, **payload)), flush=True)
    event("init", conversation_id="mock", init=dict(model="gemini-4-neon"))
    if os.environ.get("FAKE_MISSING"):
        sys.exit(0)
    o = int(os.environ.get("FAKE_OUTPUT", "64000"))
    usage = dict(input_tokens=0, cache_read_tokens=0, output_tokens=o, thinking_tokens=10, total_tokens=o)
    event("step_update", step_update=dict(conversation_id="mock", step_index=1, state="DONE", usage=usage))
    if os.environ.get("FAKE_SUBAGENT"):
        event("step_update", step_update=dict(conversation_id="mock", step_index=2, step_type="subagent"))
        sys.exit(0)
    (root/"submission").write_text("published")
    time.sleep(60)
elif kind == "claude":
    if os.environ.get("FAKE_STREAM"):
        def event(typ, **kw):
            print(json.dumps(dict(type="stream_event", event=dict(type=typ, **kw))),flush=True)
        event("message_start",message=dict(id="msg_mock",model="claude-opus-5-5",
              usage=dict(input_tokens=100000, output_tokens=0,cache_read_input_tokens=0,cache_creation_input_tokens=0)))
        event("message_delta",usage=dict(output_tokens=20000))
        event("message_stop")
        (root/"submission").write_text("published")
        if os.environ.get("FAKE_OPEN_REQUEST"):
            event("message_start", message=dict(id="msg_open", model="claude-opus-5-5",
                  usage=dict(input_tokens=20000, output_tokens=0, cache_read_input_tokens=0,
                             cache_creation_input_tokens=0)))
        time.sleep(60)
        sys.exit(0)
    if os.environ.get("FAKE_MISSING"):
        sys.exit(1)
    totals = [15000, 40000, int(Decimal(os.environ.get("FAKE_FINAL", "0.96"))*50000)]
    total = totals[min(n-1,2)]
    delta = total - (totals[n-2] if n > 1 else 0)
    def event(typ, **kw):
        print(json.dumps(dict(type="stream_event", event=dict(type=typ, **kw))),flush=True)
    event("message_start",message=dict(id=f"msg_{n}",model="claude-opus-5-5",
          usage=dict(input_tokens=0, output_tokens=0,cache_read_input_tokens=0,cache_creation_input_tokens=0)))
    event("message_delta",usage=dict(output_tokens=delta))
    event("message_stop")
    print(json.dumps(dict(type="result", session_id="s", total_cost_usd=0.01,
        modelUsage={"claude-opus-5-5":{"inputTokens":0,"outputTokens":total,
        "cacheReadInputTokens":0,"cacheCreationInputTokens":0,"costBasis":"managed","costUSD":0.01}},
        subtype="success",is_error=False)),flush=True)
    sys.exit(0)
else:
    p = pathlib.Path(os.environ["CODEX_HOME"])/"sessions"/"2026"/"12"/"03"/"rollout-mock.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    # 95k output tokens at $10/M -> $0.95, exactly the default threshold.
    o = int(os.environ.get("FAKE_OUTPUT", "95000"))
    u = dict(input_tokens=0,cached_input_tokens=0,cache_write_input_tokens=0,
             output_tokens=o,reasoning_output_tokens=o,total_tokens=o)
    with p.open("a") as f:
        for item in [
            dict(type="session_meta",payload={"id":"mock"}),
            dict(type="turn_context",payload={"model":"gpt-6.1-sol"}),
            dict(type="event_msg",payload={"type":"token_count",
                "info":{"total_token_usage":u,"last_token_usage":u}})]:
            f.write(json.dumps(item)+"\n")
        f.flush()
    print(json.dumps({"type":"turn.started"}),flush=True)
    (root/"submission").write_text("published")
    time.sleep(60)
'''


@unittest.skipUnless(sys.platform == "linux", "Linux process supervision")
class SupervisorTests(unittest.TestCase):
    def run_case(self, kind, *, seconds="", extra=None, gpu_rate=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = cfg(tmp, kind, seconds=seconds)
            if gpu_rate is not None:
                c.update(budget_kind="total", gpus="1", gpu_rate=gpu_rate, headroom=".15")
            binary = {"codex": "codex", "claude-code": "claude", "antigravity": "agy"}[kind]
            path = root/binary
            path.write_text("#!"+sys.executable+"\n"+FAKE)
            path.chmod(0o755)
            output = shlex.quote(c["output"])
            if kind == "codex":
                c["first"] = f"codex exec | tee {output}"
                c["resume"] = f"codex exec resume --last | tee -a {output}"
            elif kind == "claude-code":
                c["first"] = f"claude --verbose --print | tee {output}"
                c["resume"] = f"claude --verbose --continue --print | tee -a {output}"
            else:
                local_bin = root/"home/.local/bin"
                local_bin.mkdir(parents=True)
                (local_bin/"agy").symlink_to(path)
                c["first"] = f'"$HOME/.local/bin/agy" --output-format stream-json | tee {output}'
                c["resume"] = f'"$HOME/.local/bin/agy" --continue --output-format stream-json | tee -a {output}'
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ["PATH"],
                       FAKE_ROOT=str(root), HOME=str(root/"home"), CODEX_HOME=str(root/"home"))
            env.update(extra or {})
            result = subprocess.run([sys.executable, str(RUNNER/"harbor_ext"/"budget.py"),
                                     "supervise", json.dumps(c)], env=env, text=True,
                                    capture_output=True, timeout=15)
            report = json.loads((root/"budget.json").read_text())
            calls = [json.loads(s) for s in (root/"calls.jsonl").read_text().splitlines()]
            ledger = [json.loads(s) for s in (root/"budget-usage.jsonl").read_text().splitlines()]
            return result, report, calls, ledger, (root/"submission").exists()

    def test_claude_reference_budget_ignores_native_price(self):
        result, report, calls, ledger, _ = self.run_case("claude-code")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "api_budget")
        self.assertEqual(report["cli_version"], "2.1.400")
        self.assertEqual(report["api_cost_usd"], .96)
        self.assertEqual(len(calls),3)
        self.assertTrue(all("--max-budget-usd" not in c and "--include-partial-messages" in c for c in calls))
        self.assertEqual(report["native_reported_api_cost_usd"], .01)
        self.assertEqual(sum(Decimal(e["increment_usd"]) for e in ledger if "increment_usd" in e), Decimal(".96"))

    def test_claude_overshoot_invalid(self):
        result, report, calls, _, _ = self.run_case("claude-code", extra={"FAKE_FINAL":"1.03"})
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(report["budget_valid"])
        self.assertEqual(len(calls), 3)

    def test_claude_missing_result_invalid(self):
        result, report, calls, _, _ = self.run_case("claude-code", extra={"FAKE_MISSING":"1"})
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(report["accounting_complete"])
        self.assertEqual(len(calls), 1)

    def test_codex_stops_active_invocation_no_resume(self):
        result, report, calls, ledger, published = self.run_case("codex")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "api_budget")
        self.assertEqual(report["api_cost_usd"], .95)
        self.assertEqual(report["cli_version"], "0.163.0")
        self.assertIsNone(report["wall_clock_limit_seconds"])
        self.assertTrue(report["inflight_usage_uncertain"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(ledger), 1)
        self.assertTrue(published)

    def test_total_cost_stops_codex_with_constant_api_usage(self):
        result, report, calls, ledger, published = self.run_case("codex", gpu_rate="72",
                                                               extra={"FAKE_OUTPUT":"80000"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "total_budget")
        self.assertEqual(report["api_cost_usd"], .8)
        self.assertGreater(report["gpu_cost_usd"], 0)
        self.assertGreaterEqual(report["total_cost_usd"], .85)
        self.assertLess(report["total_cost_usd"], 1)
        self.assertAlmostEqual(report["gpu_cost_usd"], report["gpu_hours"]*72, places=6)
        self.assertEqual(len(calls), 1)
        self.assertTrue(published)

    def test_total_cost_stops_claude_live_stream(self):
        result, report, calls, ledger, published = self.run_case("claude-code", gpu_rate="36",
                                                               extra={"FAKE_STREAM":"1"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "total_budget")
        self.assertEqual(report["api_cost_usd"], .8)
        self.assertGreaterEqual(report["total_cost_usd"], .85)
        self.assertGreater(report["gpu_cost_usd"], 0)
        self.assertLess(report["total_cost_usd"], 1)
        self.assertEqual(len(calls), 1)
        self.assertIn("--include-partial-messages", calls[0])
        self.assertFalse(report["native_api_cost_reconciled"])
        self.assertTrue(report["inflight_usage_uncertain"])
        self.assertFalse(report["inflight_usage_unreconciled"])
        self.assertTrue(report["budget_valid"])
        self.assertTrue(published)

    def test_total_budget_keeps_stop_reason_when_claude_request_is_unreconciled(self):
        result, report, calls, ledger, _ = self.run_case(
            "claude-code", gpu_rate="36", extra={"FAKE_STREAM": "1", "FAKE_OPEN_REQUEST": "1"})
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(report["stop_reason"], "total_budget")
        self.assertEqual(report["api_cost_usd"], .88)
        self.assertTrue(report["inflight_usage_uncertain"])
        self.assertTrue(report["inflight_usage_unreconciled"])
        self.assertFalse(report["accounting_complete"])
        self.assertFalse(report["budget_valid"])
        self.assertFalse(report["native_usage_reconciled"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(ledger[-1]["event"], "research_end")
        self.assertEqual(ledger[-1]["stop_reason"], "total_budget")
        self.assertTrue(ledger[-1]["inflight_usage_unreconciled"])

    def test_joint_time_limit(self):
        result, report, calls, _, published = self.run_case("codex", seconds="2",
                                                            extra={"FAKE_OUTPUT":"10000"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "time_limit")
        self.assertEqual(report["api_cost_usd"], .1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(published)

    def test_agy_budget_stops_active_neon_invocation(self):
        for rate, output, reason in ((None, "64000", "api_budget"), ("72", "53000", "total_budget")):
            with self.subTest(reason=reason):
                run, report, calls, ledger, published = self.run_case(
                    "antigravity", gpu_rate=rate, extra={"FAKE_OUTPUT":output})
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(report["stop_reason"], reason)
                self.assertEqual(report["model"], "google/gemini-4-neon")
                self.assertTrue(report["budget_valid"])
                self.assertTrue(report["inflight_usage_uncertain"])
                self.assertFalse(report["native_usage_reconciled"])
                self.assertEqual(len(calls), 1)
                self.assertEqual(sum(e["provider"] == "google" for e in ledger), 1)
                self.assertTrue(published)

    def test_agy_invalidates_unmetered_usage(self):
        for fault in ("FAKE_MISSING", "FAKE_SUBAGENT"):
            with self.subTest(fault=fault):
                run, report, calls, _, _ = self.run_case(
                    "antigravity", extra={fault:"1", "FAKE_OUTPUT":"1000"})
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(report["stop_reason"], "accounting_error")
                self.assertFalse(report["budget_valid"])
                self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
