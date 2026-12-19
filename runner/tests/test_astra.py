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

    def test_research_files_and_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            work = root / "research"
            work.mkdir()
            (root / "private").write_text("host-only")
            (work / "link").symlink_to(root / "private")
            site = dict(local_workspace=str(work), gpus_per_node=8)
            row = dict(task="surface-code-decoding", max_gpus=1)
            apply = lambda msg: astra.research.apply(root, row, site, root / "site.json", msg)
            for name in ("../private", "/abs", ".frontierignore", "link", "a/b", "-h"):
                with self.assertRaises(ValueError):
                    apply(json.dumps(dict(files={name: "changed"})))
            for ref in ("local/link", "starter/../tests", "local/../../private", "job/12/../private"):
                with self.assertRaises(ValueError):
                    apply(json.dumps(dict(read=[ref])))
            self.assertEqual((root / "private").read_text(), "host-only")
            with self.assertRaises(ValueError):
                apply("#!/bin/bash\n# minutes=30 gpus=2\necho rejected")
            job, _ = apply("#!/bin/bash\n# minutes=4 gpus=1\necho approved")
            self.assertEqual(job["script"], "experiment.sh")
            self.assertEqual(job["minutes"], 4)
            self.assertIn("echo approved", (work / job["script"]).read_text())

    def test_external_stop_after_model_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "research").mkdir()
            row = dict(gpu_hourly_usd="3", task="surface-code-decoding", gpu_type="H100", max_gpus=1)
            site = dict(gpus_per_node=8, shared_budget=dict(api_cost_usd="0"))
            def model(*args):
                (root / "STOP").touch()
                return Decimal("0.12"), "#!/bin/bash\n# minutes=1\necho stopped"
            state = dict(usage_complete=True, recent=[], budget=dict(available_usd="5"))
            with patch.object(astra, "ask", model), patch.object(astra.remote, "inspect", return_value=state), \
                    patch.object(astra.remote, "invoke") as invoke:
                astra.continuous(root, row, site, root / "site.json")
            invoke.assert_not_called()
            self.assertEqual(site["shared_budget"]["api_cost_usd"], "0.12")
            self.assertEqual(json.loads((root / "budget.json").read_text())["stop_reason"], "operator_stop")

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
