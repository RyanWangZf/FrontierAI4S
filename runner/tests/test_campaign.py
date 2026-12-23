"""No model, Docker, or GPU required."""
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import campaign
from harbor_ext import budget


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = json.loads((HERE / "campaign.json").read_text())
        self.cfg["agents"]["kimi"].update(
            model="kimi-fixture", reasoning="high", base_url="https://example.org/anthropic",
            input="2", output="5", edition="test", source="synthetic")
        self.rows = campaign.plan(self.cfg)
        self.row = self.rows[20]

    def test_matrix(self):
        self.assertEqual(len({r["name"] for r in self.rows}), 80)
        self.assertEqual(len({(r["agent"], r["task"]) for r in self.rows}), 80)
        self.assertEqual(sum(Decimal(r["inference_usd"]) for r in self.rows), 16000)
        self.cfg["inference_usd"] = "0.25"
        self.assertEqual(sum(Decimal(r["inference_usd"]) for r in campaign.plan(self.cfg)), 20)
        with self.assertRaises(ValueError):
            campaign.validate(self.rows[-1])
        campaign.freeze(self.root, self.cfg, self.rows)
        with self.assertRaises(ValueError):
            campaign.freeze(self.root, self.cfg, campaign.plan(self.cfg))

    def test_gpu_excluded_and_reference_usage(self):
        profile = campaign.validate(self.row)
        cfg = dict(kind="claude-code", model=profile["model"], profile=profile, gpus="1",
                   budget="200", gpu_rate="2.5", trial="fixture", auth_mode="api-key")
        ledger = budget.Ledger(cfg, self.root)
        ledger.start, ledger.end = 0.0, 7200.0
        meter = budget.ClaudeMeter(ledger, self.root / "stream")
        meter.begin()
        meter.stream_event(dict(event=dict(type="message_start", message=dict(
            id="one", model="kimi-fixture", usage=dict(input_tokens=1000000, output_tokens=0,
            cache_read_input_tokens=1000000, cache_creation_input_tokens=1000000)))))
        meter.stream_event(dict(event=dict(type="message_delta", usage=dict(output_tokens=1000000))))
        self.assertEqual(ledger.provisional, 11)
        meter.stream_event(dict(event=dict(type="message_stop")))
        (self.root / "stream").write_text(json.dumps(dict(type="result", session_id="s",
            modelUsage={"kimi-fixture": dict(inputTokens=1000000, outputTokens=1000000,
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
            budget.claude_stream_cost("other/kimi-fixture", {}, meter.prices)

    def test_invalid_profile(self):
        for key, value in (("base_url", "https://user:password@bad.example"),
                           ("input", "nan"), ("output", "0"), ("model", "x; echo")):
            with self.subTest(key=key), self.assertRaises(budget.AccountingError):
                campaign.validate(dict(self.row, **{key: value}))

    def test_shell_route(self):
        docker = self.root / "docker"
        docker.write_text("#!" + sys.executable + "\nimport json,sys; print(json.dumps(sys.argv[1:]))\n")
        docker.chmod(0o755)
        (self.root / "envs").mkdir()
        (self.root / "envs" / "mock.env").touch()
        with patch.dict(os.environ, dict(HOME=str(self.root), DOCKER=str(docker), CLAUDE_BIN=str(docker),
                        PATH=str(Path(sys.executable).parent) + os.pathsep + os.defpath,
                        TMPDIR=str(self.root), PYTHONDONTWRITEBYTECODE="1",
                        KIMI_API_KEY="fixture-secret", HOURS="1", TOTAL_BUDGET_USD="25",
                        CLAUDE_CODE_OAUTH_TOKEN="other-secret"), clear=True):
            env = campaign.environment(self.row, self.root, "3")
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", env)
        self.assertEqual(env["ANTHROPIC_API_KEY"], "fixture-secret")
        output = subprocess.check_output([HERE / "run_trial.sh", "test", "mock"], env=env, text=True)
        args = json.loads(output)
        for item in ("ANTHROPIC_BASE_URL=https://example.org/anthropic", "example.org",
                     "HARBOR_API_BUDGET_USD=200", "HARBOR_TOTAL_BUDGET_USD=",
                     "HARBOR_GPU_HOURLY_RATE_USD=2.50", "HARBOR_GPU_DEVICE_IDS=3",
                     "HARBOR_GPU_TYPE=H100", "HARBOR_GPU_COUNT=1",
                     "HARBOR_BUDGET_SECONDS=", "reasoning_effort=high", "kimi-fixture"):
            self.assertIn(item, args)
        self.assertNotIn("fixture-secret", output)
        self.assertNotIn("api.anthropic.com", args)
        self.assertEqual(args[args.index("--override-gpus")+1], "1")

    def test_gpu_identity(self):
        with patch.object(subprocess, "check_output", return_value="NVIDIA A100"):
            with self.assertRaises(ValueError):
                campaign.check_gpu("0")
        with patch.object(subprocess, "check_output", return_value="NVIDIA H100 80GB HBM3"):
            campaign.check_gpu("3")
            with self.assertRaises(ValueError):
                campaign.check_gpu("0,1")
