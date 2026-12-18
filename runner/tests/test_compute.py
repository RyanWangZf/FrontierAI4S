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
import compute
from slurm_resources import allocation

TASKS = RUNNER.parent / "tasks"
from harbor_ext import budget
from harbor_ext.gpu_overlay import gpu_overlay


class ComputeTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((RUNNER / "compute.json").read_text())

    def test_defaults_and_legacy(self):
        for task in TASKS.glob("*/task.toml"):
            spec = tomllib.loads(task.read_text())
            for env in (spec["environment"], spec["verifier"]["environment"]):
                self.assertEqual((env["gpu_types"], env["gpus"]), (["H100"], 1), task)
        expected = self.cfg["compute"]
        self.assertEqual(compute.compute_profile({}), expected)
        self.assertEqual(compute.compute_profile({"gpu_hourly_usd": "2.50"}), expected)

    def test_alternate_profile(self):
        self.cfg["compute"] = dict(gpu_type="A100", gpus=2, gpu_hourly_usd="1.25")
        profile = compute.compute_profile(self.cfg)
        with patch.object(subprocess, "check_output", return_value="NVIDIA A100-SXM4-80GB\nNVIDIA A100"):
            compute.check_gpu("2,5", "A100", 2)
            for gpu in ("2,2", "0", "0,01"):
                with self.assertRaises(ValueError):
                    compute.check_gpu(gpu, "A100", 2)
            with self.assertRaises(ValueError):
                compute.check_gpu("2,5", "H100", 2)
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "profile.json"
            config.write_text(json.dumps(self.cfg))
            env = dict(os.environ, EVAL_ROOT=tmp, COMPUTE_CONFIG=str(config), API_BUDGET_USD="200")
            values = subprocess.check_output(["bash", "-ec",
                'source "$1"; echo "$GPU_TYPE $GPUS $GPU_HOURLY_RATE_USD"',
                "test", RUNNER / "config.sh"], text=True, env=env)
            self.assertEqual(values.strip(), "A100 2 1.25")
            cfg = dict(kind="antigravity", trial="test", model="google/gemini-4-neon", budget="200",
                       auth_mode="mock", gpu_type=profile["gpu_type"], gpus=str(profile["gpus"]),
                       gpu_rate=profile["gpu_hourly_usd"])
            ledger = budget.Ledger(cfg, tmp)
            ledger.end = ledger.start + 7200
            ledger.write()
            report = json.loads(ledger.report.read_text())
            self.assertEqual((report["gpu_type"], report["allocated_gpus"]), ("A100", 2))
            self.assertEqual((report["gpu_hours"], report["gpu_cost_usd"]), (4, 5))
            self.assertEqual(report["remaining_usd"], 200)

    def test_slurm_allocation(self):
        with patch.dict(os.environ, {"SLURM_JOB_ID": "123"}, clear=True), patch.object(
                subprocess, "check_output", return_value="ReqTRES=cpu=1,mem=2010G AllocTRES=cpu=16,mem=250000M,node=1") as query:
            self.assertEqual(allocation(), dict(cpus=16, memory_mb=250000))
            query.return_value = "AllocTRES=cpu=8,mem=64G"
            self.assertEqual(allocation(), dict(cpus=8, memory_mb=65536))
            query.side_effect = FileNotFoundError()
            self.assertEqual(allocation(), dict(cpus=None, memory_mb=None))
            os.environ.update(SLURM_CPUS_ON_NODE="8", SLURM_MEM_PER_CPU="2048")
            self.assertEqual(allocation(), dict(cpus=8, memory_mb=16384))

    def test_invalid(self):
        for key, val in (("recommended_cpus", False), ("recommended_memory_mb", 0),
                         ("gpus", True), ("gpus", 0), ("gpus", 1.5), ("gpu_type", "A100;"),
                         ("gpu_hourly_usd", "-1")):
            cfg = dict(self.cfg, compute=dict(self.cfg["compute"], **{key: val}))
            with self.assertRaises((ValueError, budget.AccountingError)):
                compute.compute_profile(cfg)

    @unittest.skipUnless(shutil.which("docker") and importlib.util.find_spec("yaml"),
                         "Compose CLI and PyYAML required")
    def test_compose_resolves_exact_devices(self):
        if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
            self.skipTest("no Compose CLI")
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp) / "override.yaml"
            for task in sorted(TASKS.glob("*/task.toml")):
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
