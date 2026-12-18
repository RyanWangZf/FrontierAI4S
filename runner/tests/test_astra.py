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

    def test_blind_continuous_research(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "train.sh"
            script.touch()
            site = dict(gpus_per_node=8, local_workspace=tmp,
                        shared_budget=dict(api_cost_usd="0", total_usd="10", gpu_hourly_usd="3"))
            row = dict(task="demo", gpu_type="H100", max_gpus=1, gpu_hourly_usd="3")
            spec = dict(goal="Improve accuracy", experiments=[
                dict(name=name, script=script.name, minutes=m, gpus=1)
                for name, m in [("long", 180), ("short", 10)]])
            jobs, prompts, submitted = [], [], []
            responses = iter([("0.1", "FINISH"), ("0.5", "[1,2]"), ("1", "[1,2]"), ("7", "[1,2]")])

            def model(directory, prompt, available):
                prompts.append(prompt)
                cost, message = next(responses)
                return Decimal(cost), message

            def inspect(path):
                report = dict(active=[], recent=jobs, usage_complete=True, gpu_seconds=len(jobs)*600)
                shared_budget(report, site)
                return report

            def invoke(path, argv):
                if argv[0] == "logs":
                    return dict(code=0, output=json.dumps(dict(tail="validation improved")))
                submitted.append(argv[1])
                job = dict(id=str(len(jobs)+1), state="COMPLETED", name=argv[1], gpu_seconds=600)
                jobs.insert(0, job)
                return dict(code=0, output=json.dumps(job))

            with patch.object(astra, "ask", model), patch.object(astra.remote, "inspect", inspect), \
                    patch.object(astra.remote, "invoke", invoke):
                astra.continuous(root, row, site, root / "site.json", spec)
            self.assertEqual(submitted, ["short", "short"])
            self.assertEqual(len(prompts), 4)
            self.assertIn("validation improved", prompts[2])
            for prompt in prompts:
                self.assertIn('"long"', prompt)
                self.assertNotRegex(prompt.lower(), r"usd|budget|headroom|remaining|price|cost|finish")
            state = json.loads((root / "budget.json").read_text())
            self.assertEqual(state["stop_reason"], "budget_cutoff")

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
