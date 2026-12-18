import json
from decimal import Decimal
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import astra
from slurm_controller import shared_budget


class BudgetTests(unittest.TestCase):
    def test_accounting_lag_and_refund(self):
        site = {"shared_budget": dict(total_usd="10", api_cost_usd="4", gpu_hourly_usd="2.50")}
        job = dict(gpus=2, minutes=60, gpu_seconds=None)
        for state in ("active", "recent"):
            report = dict(active=[], recent=[], blocked=[], gpu_seconds=0)
            report[state].append(job)
            shared_budget(report, site, 3600)
            self.assertEqual(Decimal(report["budget"]["reserved_usd"]), 5)
            self.assertEqual(Decimal(report["budget"]["available_usd"]), Decimal("0.50"))
            self.assertTrue(report["blocked"])
        job["gpu_seconds"] = report["gpu_seconds"] = 1800
        report["blocked"].clear()
        shared_budget(report, site, 3600)
        self.assertEqual(Decimal(report["budget"]["available_usd"]), Decimal("4.25"))
        self.assertFalse(report["blocked"])

    def test_decision_must_select_existing_action(self):
        choices = [dict(name="short", script="short.sh", minutes=5, gpus=1)]
        self.assertIsNone(astra.choose("0", choices))
        self.assertEqual(astra.choose("1", choices), ["short", "short.sh", "--minutes", "5", "--gpus", "1"])
        for bad in ("true", "-1", "2", "1.5", '["submit"]', "1; echo"):
            with self.assertRaises(ValueError):
                astra.choose(bad, choices)

    def test_model_cutoff(self):
        with patch.object(astra.subprocess, "run") as proc:
            with self.assertRaisesRegex(ValueError, "cutoff"):
                astra.ask(None, "", "0")
            proc.assert_not_called()

    def test_json_meter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turn.jsonl"
            path.write_text('{"type":"turn.started"}\n')
            with self.assertRaisesRegex(ValueError, "unmetered"):
                astra.turn(path)
            usage = dict(input_tokens=15893, cached_input_tokens=11008, output_tokens=4403,
                         cache_write_input_tokens=0, reasoning_output_tokens=165)
            path.write_text(json.dumps(dict(type="turn.completed", usage=usage)))
            self.assertEqual(astra.turn(path)[0], Decimal("0.2196032"))
