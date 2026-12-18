"""Compute profiles, task defaults and resolved Compose allocations, without GPUs."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
from campaign import batch, core
from harbor_ext import budget
from harbor_ext.gpu_overlay import gpu_overlay


class ComputeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((RUNNER / "campaign/campaign.json").read_text())

    def test_defaults_and_legacy(self):
        for task in core.TASKS.glob("*/task.toml"):
            spec = tomllib.loads(task.read_text())
            for env in (spec["environment"], spec["verifier"]["environment"]):
                self.assertEqual((env["gpu_types"], env["gpus"]), (["H100"], 1), task)
        rows = batch.queue(self.cfg, "all")
        self.assertEqual(len(rows), 80)
        self.assertEqual({(r["gpu_type"], r["gpus"], r["verifier_gpu_type"], r["verifier_gpus"])
                          for r in rows}, {("H100", 1, "H100", 1)})
        del self.cfg["compute"]
        self.assertEqual(rows, batch.queue(self.cfg, "all"))
        self.cfg["gpu_hourly_usd"] = "2.50"
        self.assertEqual(rows, batch.queue(self.cfg, "all"))

    def test_alternate_profile(self):
        self.cfg["compute"] = dict(gpu_type="A100", gpus=2, gpu_hourly_usd="1.25")
        rows = batch.queue(self.cfg, "all")
        self.assertTrue(all(r["verifier_gpus"] == r["gpus"] == 2 for r in rows))
        self.assertTrue(all(r["verifier_gpu_type"] == r["gpu_type"] == "A100" for r in rows))
        with patch.object(subprocess, "check_output", return_value="NVIDIA A100-SXM4-80GB\nNVIDIA A100"):
            core.check_gpu("2,5", "A100", 2)
            for gpu in ("2,2", "0", "0,01"):
                with self.assertRaises(ValueError):
                    core.check_gpu(gpu, "A100", 2)
            with self.assertRaises(ValueError):
                core.check_gpu("2,5", "H100", 2)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, AGY_BIN=sys.executable):
            env = core.environment(rows[0], Path(tmp), "2,5")
            self.assertEqual((env["GPUS"], env["GPU_TYPE"], env["GPU_IDS"]), ("2", "A100", "2,5"))
            cfg = dict(kind="antigravity", trial="test", model=rows[0]["model"], budget="200",
                       auth_mode="mock", gpu_type=env["GPU_TYPE"], gpus=env["GPUS"],
                       gpu_rate=env["GPU_HOURLY_RATE_USD"])
            ledger = budget.Ledger(cfg, tmp)
            ledger.end = ledger.start + 7200
            ledger.write()
            report = json.loads(ledger.report.read_text())
            self.assertEqual((report["gpu_type"], report["allocated_gpus"]), ("A100", 2))
            self.assertEqual((report["gpu_hours"], report["gpu_cost_usd"]), (4, 5))
            self.assertEqual(report["remaining_usd"], 200)

    def test_invalid(self):
        for key, val in (("gpus", True), ("gpus", 0), ("gpus", 1.5), ("gpu_type", "A100;"),
                         ("gpu_hourly_usd", "-1")):
            cfg = dict(self.cfg, compute=dict(self.cfg["compute"], **{key: val}))
            with self.assertRaises((ValueError, budget.AccountingError)):
                core.plan(cfg)

    @unittest.skipUnless(shutil.which("docker") and importlib.util.find_spec("yaml"),
                         "Compose CLI and PyYAML required")
    def test_compose_resolves_exact_devices(self):
        if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
            self.skipTest("no Compose CLI")
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / "override.yaml"
            for task in sorted(core.TASKS.glob("*/task.toml")):
                for folder in ("environment", "tests"):
                    base = task.parent / folder / "docker-compose.yaml"
                    self.assertTrue(base.is_file(), base)
                    for ids in (["3"], ["2", "5"]):
                        overlay.write_text(gpu_overlay(base, len(ids), ",".join(ids)))
                        result = subprocess.run(["docker", "compose", "-f", base, "-f", overlay,
                            "config", "--format", "json", "--no-interpolate"],
                            text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, (base, result.stderr))
                        services = json.loads(result.stdout)["services"]
                        for name, svc in services.items():
                            self.assertFalse(svc.get("gpus"), (base, name))
                            devices = svc.get("deploy", {}).get("resources", {}).get(
                                "reservations", {}).get("devices", [])
                            if name == "main" or devices:
                                self.assertEqual([d.get("device_ids") for d in devices], [ids], (base, name))
