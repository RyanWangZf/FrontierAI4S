"""Exercise the 80-run plan, live reservation exchange and final settlement offline."""
import json
from decimal import Decimal
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from campaign import batch, core, remote
from harbor_ext import budget
import slurm_controller


class ElasticTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.config = json.loads((HERE / "campaign/elastic.json").read_text())
        self.row = batch.queue(self.config, "first")[0]

    def test_plan(self):
        rows = batch.queue(self.config, "all")
        self.assertEqual(batch.summary(rows)["campaign_usd"], "16000")
        self.assertEqual(len({(r["task"], r["agent"]) for r in rows}), 80)
        for r in rows:
            self.assertEqual((r["total_usd"], r["max_gpus"], r["verifier_gpus"]), ("200", 8, 1))
            self.assertNotIn("inference_usd", r)
        with self.assertRaises(ValueError):
            core.plan(dict(self.config, inference_usd="200"))
        with self.assertRaises(ValueError):
            core.plan(dict(self.config, compute={}))

    def test_admission(self):
        config = dict(shared_budget=dict(total_usd="200", gpu_hourly_usd="2.5", api_cost_usd="160"))
        report = dict(active=[dict(gpus=4, minutes=60, gpu_seconds=None)],
                      recent=[], gpu_seconds=4*3600, blocked=[])
        slurm_controller.shared_budget(report, config, 4*3600)
        self.assertFalse(report["blocked"])
        self.assertEqual(Decimal(report["budget"]["available_usd"]), 10)
        slurm_controller.shared_budget(report, config, 4*3600+60)
        self.assertTrue(report["blocked"])

    def test_live_exchange(self):
        snapshot = self.out / "charges.json"
        remote.publish(snapshot, dict(gpu_cost_usd="0", reserved_usd="0"))
        cfg = dict(trial=self.row["name"], model=self.row["model"], kind="antigravity",
                   budget="200", auth_mode="mock", remote_snapshot=str(snapshot))
        ledger = budget.Ledger(cfg, self.out)
        ledger.record(Decimal(170))
        path = self.out / "site.json"
        def call(argv):
            return remote.metered_call(path, {}, self.row, ledger.report, self.out, snapshot, argv)
        state = dict(budget=dict(gpu_cost_usd="0", reserved_usd="20"))
        with patch.object(remote, "invoke", return_value=dict(code=0)), patch.object(remote, "inspect", return_value=state):
            call(["submit", "parallel", "train.sh", "--gpus", "8"])
        self.assertEqual(json.loads(path.read_text())["shared_budget"]["api_cost_usd"], 170)
        self.assertEqual(ledger.budget_spend(), ledger.threshold)
        self.assertEqual(ledger.budget_reason, "total_budget")
        state["budget"].update(gpu_cost_usd="5", reserved_usd="0")
        with patch.object(remote, "invoke", return_value=dict(code=0, output=json.dumps(state))):
            call(["status"])
        self.assertEqual(ledger.budget_spend(), 175)
        self.assertEqual(len((self.out / "allocation.jsonl").read_text().splitlines()), 2)

    def test_settlement(self):
        data = dict(trial=self.row["name"], budget_kind="remote_total", api_cost_usd=175, budget_valid=True)
        (self.out / "budget.json").write_text(json.dumps(data))
        for complete, hours, valid in [(False, 0, False), (True, 11, False), (True, 10, True)]:
            state = dict(gpu_seconds=3600*hours, usage_complete=complete, active=[], recent=[])
            with patch.object(remote, "inspect", return_value=state):
                result = remote.record_usage(self.out, self.row, None)
            self.assertEqual(result["budget_valid"], valid)
            if valid:
                remote.require_settled(self.out, self.row)
                self.assertEqual(result["compute_share"], .125)
            else:
                with self.assertRaises(ValueError):
                    remote.require_settled(self.out, self.row)

    def test_host_cli_reserves_and_rejects_overspend(self):
        # Use the actual host CLI and controller, with a pre-synced workspace
        # and synthetic SSH/Slurm executables. No socket or rsync required.
        import test_remote_campaign
        fixture = test_remote_campaign.RemoteTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        site = dict(fixture.site, trial_max_gpus=8, max_gpus=8)
        work = fixture.root / "workspaces" / site["workspace_id"]
        work.mkdir(parents=True)
        (work / "trial.sh").write_text("exit 0\n")
        ledger = self.out / "budget.json"
        snapshot = self.out / "charges.json"
        def submit(api):
            ledger.write_text(json.dumps(dict(trial=self.row["name"], api_cost_usd=api,
                                              budget_kind="remote_total")))
            return remote.metered_call(self.out / "site.json", site, self.row, ledger,
                                       self.out, snapshot, ["submit", "--no-sync", "test",
                                                           "trial.sh", "--gpus", "8", "--minutes", "30"])
        self.assertIn("insufficient shared budget", submit(181)["output"])
        self.assertFalse(list(fixture.root.glob("fa-*")))
        result = submit(179)
        self.assertEqual(result["code"], 0, result)
        self.assertEqual(Decimal(json.loads(snapshot.read_text())["reserved_usd"]), 10)
