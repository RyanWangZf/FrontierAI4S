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
from campaign import batch, slurm


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = slurm.read(RUNNER / "campaign/campaign.json")
        self.first = batch.queue(self.config, "first")

    def test_partition(self):
        remaining = batch.queue(self.config, "remaining")
        rows = batch.queue(self.config, "all")
        self.assertEqual(rows, self.first + remaining)
        self.assertEqual(len({r["name"] for r in rows}), 80)
        self.assertEqual(len(remaining), 76)
        self.assertEqual({(r["recommended_cpus"], r["recommended_memory_mb"])
                          for r in rows}, {(16, 250000)})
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
        self.assertEqual(slurm.read(self.root / "plan.json")["runs"][:4], self.first)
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

    def test_failure_stops_queue(self):
        attempted = []
        def run(row):
            attempted.append(row)
            raise ValueError("stop")
        with self.assertRaises(ValueError):
            batch.dispatch(self.first, 1, run)
        self.assertEqual(attempted, self.first[:1])

    def test_skip_finished_and_resume_before_new(self):
        site = self.root / "site.json"
        registry = self.root / "registry"
        registry.mkdir()
        site.write_text(json.dumps(dict(root=str(registry))))
        args = SimpleNamespace(site=site, root=self.root, config=self.root / "config.json", parallel=1)
        for i in (1, 3):
            name = self.first[i]["name"]
            out = self.root / "results" / name
            (out / "slurm").mkdir(parents=True)
            (out / "slurm/chain.json").write_text(json.dumps(dict(
                config=self.config, registry=str(registry), finished=i == 1)))
            (out / "budget.json").write_text(json.dumps(dict(trial=name, budget_valid=True)))
        commands = []
        mask = os.umask(0o077)
        self.addCleanup(os.umask, mask)
        with patch.object(slurm, "shared", side_effect=Path), patch.object(batch.core, "freeze"), \
             patch.object(subprocess, "run", side_effect=lambda cmd, **kw: commands.append(cmd)):
            batch.launch(args, self.config, self.first)
        self.assertEqual([cmd[cmd.index("--run")+1] for cmd in commands],
                         [self.first[i]["name"] for i in (3, 0, 2)])
