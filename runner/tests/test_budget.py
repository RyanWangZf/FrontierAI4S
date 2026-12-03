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
    return dict(kind=kind, model="openai/gpt-6.1-sol" if kind == "codex" else "anthropic/claude-opus-5-5",
                budget=limit, headroom="", seconds=seconds, trial="offline",
                auth_mode="mock", output=str(Path(directory) / "output.jsonl"))


class AccountingTests(unittest.TestCase):
    def test_constraints(self):
        model = "openai/gpt-6.1-sol"
        self.assertEqual(budget.constraints("codex", model, "", "")[2], 86400)
        self.assertEqual(budget.constraints("codex", model, "200", ""), (Decimal(200), Decimal(10), None))
        self.assertEqual(budget.constraints("codex", model, "200", "48")[2], 172800)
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
            for amount in (.3, .7):
                meter.begin()
                with open(c["output"], "a") as f:
                    f.write(json.dumps(dict(type="result", session_id="s", subtype="success",
                                            total_cost_usd=amount, modelUsage={"mock": {"costUSD": amount, "costBasis": "list"}}))+"\n")
                self.assertFalse(meter.finish())
            self.assertEqual(ledger.cost, Decimal(".7"))
            meter.begin()
            with self.assertRaises(budget.AccountingError):
                meter.finish()

    def test_claude_unknown_price_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cfg(tmp, "claude-code")
            ledger = budget.Ledger(c, tmp)
            meter = budget.ClaudeMeter(ledger, c["output"])
            Path(c["output"]).write_text(json.dumps(dict(type="result", session_id="s",
                total_cost_usd=0.3, modelUsage={"mock":{"costUSD":0.3,"costBasis":"unknown"}}))+"\n")
            with self.assertRaises(budget.AccountingError):
                meter.finish()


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
                       GRACE_SECONDS="0", GPUS="1")
            def run(name, limit="", hours=""):
                result = subprocess.run(["bash", str(RUNNER/"run_trial.sh"), name, "mock", hours],
                    env=dict(env, API_BUDGET_USD=limit), text=True, capture_output=True, check=True)
                return json.loads(result.stdout)
            args = run("time")
            self.assertEqual(args[args.index("--agent-timeout")+1], "86400")
            self.assertIn("harbor", args)
            args = run("cost", "200")
            self.assertNotIn("--agent-timeout", args)
            self.assertIn("HARBOR_BUDGET_SECONDS=", args)
            self.assertIn("HARBOR_API_BUDGET_USD=200", args)
            self.assertIn("harbor_ext.budget_trial", args)
            args = run("joint", "200", "48")
            self.assertNotIn("--agent-timeout", args)
            self.assertIn("HARBOR_BUDGET_SECONDS=172800", args)
            result = subprocess.run(["bash", str(RUNNER/"run_trial.sh"), "cost", "mock"],
                    env=dict(env, API_BUDGET_USD="200"), text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)


FAKE = r'''
import json, os, pathlib, sys, time
from decimal import Decimal
kind = pathlib.Path(sys.argv[0]).name
if "--version" in sys.argv:
    print("codex-cli 0.160.1" if kind == "codex" else "2.1.319 (Claude Code)")
    sys.exit(0)
root = pathlib.Path(os.environ["FAKE_ROOT"])
calls = root/"calls.jsonl"
n = len(calls.read_text().splitlines())+1 if calls.exists() else 1
with calls.open("a") as f:
    f.write(json.dumps(sys.argv[1:])+"\n")
if kind == "claude":
    cost = [0.30, 0.80, float(os.environ.get("FAKE_FINAL", "0.96"))][min(n-1,2)]
    if os.environ.get("FAKE_MISSING"):
        sys.exit(1)
    print(json.dumps(dict(type="result", session_id="s", total_cost_usd=cost,
        modelUsage={"mock":{"costUSD":cost,"costBasis":"list"}}, subtype="error_max_budget_usd" if n == 3 else "success",
        is_error=n==3)), flush=True)
    sys.exit(1 if n==3 else 0)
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
    def run_case(self, kind, *, seconds="", extra=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = cfg(tmp, kind, seconds=seconds)
            binary = "codex" if kind == "codex" else "claude"
            path = root/binary
            path.write_text("#!"+sys.executable+"\n"+FAKE)
            path.chmod(0o755)
            output = shlex.quote(c["output"])
            if kind == "codex":
                c["first"] = f"codex exec | tee {output}"
                c["resume"] = f"codex exec resume --last | tee -a {output}"
            else:
                c["first"] = f"claude --verbose --print | tee {output}"
                c["resume"] = f"claude --verbose --continue --print | tee -a {output}"
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ["PATH"],
                       FAKE_ROOT=str(root), CODEX_HOME=str(root/"home"))
            env.update(extra or {})
            result = subprocess.run([sys.executable, str(RUNNER/"harbor_ext"/"budget.py"),
                                     "supervise", json.dumps(c)], env=env, text=True,
                                    capture_output=True, timeout=15)
            report = json.loads((root/"budget.json").read_text())
            calls = [json.loads(s) for s in (root/"calls.jsonl").read_text().splitlines()]
            ledger = [json.loads(s) for s in (root/"budget-usage.jsonl").read_text().splitlines()]
            return result, report, calls, ledger, (root/"submission").exists()

    def test_claude_remaining_budget_and_native_stop(self):
        result, report, calls, ledger, _ = self.run_case("claude-code")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "api_budget")
        self.assertEqual(report["api_cost_usd"], .96)
        self.assertEqual([Decimal(c[c.index("--max-budget-usd")+1]) for c in calls],
                         [Decimal(".95"), Decimal(".65"), Decimal(".15")])
        self.assertEqual(sum(Decimal(e["increment_usd"]) for e in ledger), Decimal(".96"))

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
        self.assertIsNone(report["wall_clock_limit_seconds"])
        self.assertTrue(report["inflight_usage_uncertain"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(ledger), 1)
        self.assertTrue(published)

    def test_joint_time_limit(self):
        result, report, calls, _, published = self.run_case("codex", seconds="2",
                                                            extra={"FAKE_OUTPUT":"10000"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report["stop_reason"], "time_limit")
        self.assertEqual(report["api_cost_usd"], .1)
        self.assertEqual(len(calls), 1)
        self.assertTrue(published)


if __name__ == "__main__":
    unittest.main()
