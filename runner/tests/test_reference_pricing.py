"""No model, Docker, or GPU required."""
from decimal import Decimal
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from harbor_ext import budget


class ReferencePricingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.profile = dict(model="model-fixture", base_url="https://example.org/anthropic",
                            input="2", output="5", edition="test", source="synthetic")

    def test_gpu_excluded_and_reference_usage(self):
        profile = self.profile
        cfg = dict(kind="claude-code", model=profile["model"], profile=profile, gpus="1",
                   budget="200", gpu_rate="2.5", trial="fixture", auth_mode="api-key")
        ledger = budget.Ledger(cfg, self.root)
        ledger.end = ledger.start + 7200
        meter = budget.ClaudeMeter(ledger, self.root / "stream")
        meter.begin()
        meter.stream_event(dict(event=dict(type="message_start", message=dict(
            id="one", model="model-fixture", usage=dict(input_tokens=1000000, output_tokens=0,
            cache_read_input_tokens=1000000, cache_creation_input_tokens=1000000)))))
        meter.stream_event(dict(event=dict(type="message_delta", usage=dict(output_tokens=1000000))))
        self.assertEqual(ledger.provisional, 11)
        meter.stream_event(dict(event=dict(type="message_stop")))
        (self.root / "stream").write_text(json.dumps(dict(type="result", session_id="s",
            modelUsage={"model-fixture": dict(inputTokens=1000000, outputTokens=1000000,
                                             cacheReadInputTokens=1000000, cacheCreationInputTokens=1000000)})) + "\n")
        meter.finish()
        self.assertEqual(ledger.cost, 11)
        self.assertEqual(ledger.provisional, 0)
        ledger.cost += Decimal("188")
        ledger.reason, ledger.complete = "api_budget", True
        ledger.write()
        report = json.loads(ledger.report.read_text())
        self.assertEqual(report["gpu_cost_usd"], 5)
        self.assertEqual(report["total_cost_usd"], 204)
        self.assertEqual(report["budget_spend_usd"], 199)
        self.assertEqual(report["remaining_usd"], 1)
        self.assertEqual(report["overshoot_usd"], 0)
        self.assertTrue(report["budget_valid"])
        self.assertEqual(report["stop_threshold_usd"], 190)
        ledger.cost += 2
        ledger.write()
        self.assertFalse(json.loads(ledger.report.read_text())["budget_valid"])
        with self.assertRaises(budget.AccountingError):
            meter.native_usage({"other": {}})
        with self.assertRaises(budget.AccountingError):
            budget.claude_stream_cost("other/model-fixture", {}, meter.prices)

    def test_invalid_profile(self):
        for key, value in (("base_url", "https://user:password@bad.example"),
                           ("input", "nan"), ("output", "0"), ("model", "x; echo")):
            with self.subTest(key=key), self.assertRaises(budget.AccountingError):
                budget.reference_rates(dict(self.profile, **{key: value}), self.profile["model"])
