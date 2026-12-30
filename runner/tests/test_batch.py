"""Offline batch planning, admission and restart tests."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
from campaign import batch


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = json.loads((RUNNER / "campaign/campaign.json").read_text())
        self.first = batch.queue(self.config, "first")

    def test_partition(self):
        remaining = batch.queue(self.config, "remaining")
        rows = batch.queue(self.config, "all")
        self.assertEqual(rows, self.first + remaining)
        self.assertEqual(len({r["name"] for r in rows}), 80)
        self.assertEqual(len(remaining), 76)
        self.assertTrue(all(r["gpus"] == 1 and r["gpu_type"] == "H100" for r in rows))
        self.assertEqual(batch.summary(rows)["total_inference_usd"], "16000")
        self.assertEqual(batch.summary(self.first)["total_inference_usd"], "800")
        self.assertEqual({r["agent"] for r in self.first}, set(batch.core.AGENTS))
        self.assertTrue(all(r["verifier_gpus"] == 1 and r["verifier_timeout_seconds"] == 3900
                            for r in self.first))
        self.assertEqual(sum(r["verifier_timeout_seconds"] > 14400 for r in rows), 60)
        self.config["inference_usd"] = "0.50"
        self.assertEqual(batch.summary(batch.queue(self.config, "all"))["total_inference_usd"], "40.00")

    def test_compute_profile_reaches_every_run(self):
        self.config["compute"] = dict(gpu_type="A100", gpus=2, gpu_hourly_usd="1.25")
        rows = batch.queue(self.config, "all")
        self.assertEqual({(r["gpu_type"], r["gpus"], r["verifier_gpu_type"], r["verifier_gpus"])
                          for r in rows}, {("A100", 2, "A100", 2)})
        with patch.dict(os.environ, AGY_BIN=sys.executable, COMPUTE_CONFIG="unrelated.json"):
            env = batch.core.environment(rows[0], self.root, "2,5")
        self.assertNotIn("COMPUTE_CONFIG", env)
        self.assertEqual((env["GPUS"], env["GPU_TYPE"], env["GPU_HOURLY_RATE_USD"]), ("2", "A100", "1.25"))

    def test_prepare_cli(self):
        result = subprocess.run([sys.executable, RUNNER / "campaign", "prepare", "--output", self.root],
                                check=True, text=True, capture_output=True)
        self.assertFalse(json.loads(result.stdout)["submit"])
        with (self.root / "runs.tsv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f, delimiter="\t"))), 80)
        self.assertEqual(json.loads((self.root / "plan.json").read_text())["runs"][:4], self.first)
        self.assertFalse((self.root / "results").exists())

    def test_preflight_and_dry_run(self):
        with patch.dict(os.environ, ENVS_DIR=""):
            self.assertEqual(len(batch.blockers(self.first, self.root)), 4)
            (self.root / "envs").mkdir()
            (self.root / "envs/surface-code-decoding.env").touch()
            self.assertEqual(len(batch.blockers(self.first, self.root)), 3)
            with patch.object(batch, "launch") as start, patch.object(batch, "blockers", return_value=[]), \
                 patch.object(sys, "argv", ["campaign", "launch", "--batch", "first"]):
                batch.main()
                start.assert_not_called()

    def launch(self, execute):
        args = SimpleNamespace(root=self.root, gpu="3")
        with patch.object(batch.core, "check_gpu") as gpu, patch.object(batch.core, "preflight"), \
             patch.object(batch.core, "environment", return_value={"GPU_IDS": "3"}), \
             patch.object(subprocess, "run", side_effect=execute), \
             patch.object(subprocess, "check_output", return_value="revision"):
            batch.launch(args, self.config, self.first)
            gpu.assert_called_once_with("3", "H100", 1)

    def test_failure_stops_queue(self):
        attempted = []
        def fail(cmd, **kwargs):
            attempted.append(cmd)
            raise subprocess.CalledProcessError(1, cmd)
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch(fail)
        self.assertEqual(attempted, [[RUNNER / "run.sh", self.first[0]["task"], self.first[0]["name"]]])

    def test_skip_only_complete_trials(self):
        batch.core.freeze(self.root, self.config, batch.core.plan(self.config))
        name = self.first[0]["name"]
        out = self.root / "results" / name
        entry = out / "submissions" / "000001"
        entry.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.launch(self.fail)
        (out / "budget.json").write_text(json.dumps(dict(trial=name, budget_valid=True)))
        (entry / "metadata.json").write_text(json.dumps(dict(kind="final")))
        calls = []
        def execute(cmd, env, check):
            self.assertTrue(check)
            self.assertEqual(env["GPU_IDS"], "3")
            calls.append(cmd)
        with patch.object(batch.core, "freeze"):
            self.launch(execute)
        self.assertEqual(calls, [[RUNNER / "run.sh", r["task"], r["name"]] for r in self.first[1:]])


if __name__ == "__main__":
    unittest.main()
