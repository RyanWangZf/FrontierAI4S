"""Two fresh CLI homes and synthetic Slurm jobs, without a cluster or model."""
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
from campaign import slurm
import slurm_controller as scheduler
from harbor_ext import budget


class SegmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shared = self.root / "sessions"
        self.shared.mkdir()

    def config(self, kind, n):
        folder = self.root / str(n)
        folder.mkdir(exist_ok=True)
        previous = self.root / str(n-1) / "continuation.json"
        return dict(kind=kind, model="claude-opus-5-5" if kind == "claude-code" else "gemini-4-neon",
                    trial="test", budget="1", gpu_rate="2.5", gpus="1", auth_mode="mock",
                    output=str(folder / "output"), first="first", resume="agent --continue --print",
                    segment=dict(number=n, job=str(100+n), stop_epoch=2000,
                                 previous_sha256=budget.digest(previous) if n > 1 else None))

    def test_two_real_supervisor_loops(self):
        for kind in ("claude-code", "antigravity"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.shared = self.root / "sessions"
                self.shared.mkdir()
                self.run_pair(kind)

    def run_pair(self, kind):
        claude = kind == "claude-code"
        original = budget.Continuation
        commands = []
        for n in (1, 2):
            config = self.config(kind, n)
            home = self.root / str(n) / "home"
            local = home / ("projects/-workspace/id.jsonl" if claude else
                            ".gemini/antigravity-cli/conversations/id.db")
            previous = self.root / "1/continuation.json"
            def restore(ledger, meter):
                return original(ledger, meter, self.shared, previous)

            def launch(argv, **kwargs):
                commands.append(argv[-1])
                if n == 2:
                    self.assertEqual(local.read_text(), "native state")
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_text("native state")
                if claude:
                    def stream(typ, **payload):
                        return dict(type="stream_event", session_id="id", event=dict(type=typ, **payload))
                    model = config["model"]
                    events = [stream("message_start", message=dict(id=f"m{n}", model=model,
                                     usage=dict(input_tokens=0, output_tokens=0))),
                              stream("message_delta", usage=dict(output_tokens=24000)), stream("message_stop"),
                              dict(type="result", session_id="id", modelUsage={model: dict(
                                   inputTokens=0, outputTokens=n*24000, cacheReadInputTokens=0,
                                   cacheCreationInputTokens=0)})]
                else:
                    def usage(count):
                        return dict(input_tokens=0, cache_read_tokens=0, output_tokens=count,
                                    thinking_tokens=0, total_tokens=count)
                    events = [dict(event="init", conversation_id="id", init=dict(model=config["model"]))]
                    # Replay the prior step, then emit new usage and a cumulative summary.
                    for i in range(1, n+1):
                        events.append(dict(event="step_update", step_update=dict(conversation_id="id",
                                           state="DONE", step_index=i, usage=usage(32000))))
                    events.append(dict(event="result", result=dict(conversation_id="id", status="SUCCESS",
                                                                    usage=usage(n*32000))))
                Path(config["output"]).write_text("".join(json.dumps(e)+"\n" for e in events))
                clock[0] = 1750
                return type("Done", (), {"poll": lambda self: 0, "wait": lambda self: 0})()

            clock = [1000]
            with patch.dict(os.environ, HOME=str(home), CLAUDE_CONFIG_DIR=str(home)), \
                 patch.object(budget, "check_cli", return_value="v1"), \
                 patch.object(budget, "Continuation", side_effect=restore), \
                 patch.object(budget, "enable_subreaper"), patch.object(budget, "stop_children"), \
                 patch.object(budget.time, "time", side_effect=lambda: clock[0]), \
                 patch.object(subprocess, "Popen", side_effect=launch):
                self.assertEqual(budget.supervise(config), 0)
            report = slurm.read(self.root / str(n) / "budget.json")
            self.assertEqual(report["invocations"], n)
            self.assertEqual(report["api_cost_usd"], n*.48)
            self.assertEqual(report["stop_reason"], "segment_end" if n == 1 else "api_budget")
            if n == 1:
                self.assertFalse(report["budget_valid"])
                slurm.validate_handoff(previous, report, config["segment"])
                elapsed = report["elapsed_seconds"]
            else:
                self.assertGreater(report["elapsed_seconds"], elapsed)
                self.assertTrue(report["budget_valid"])
                self.assertFalse((self.root / "2/continuation.json").exists())
        self.assertEqual(commands, ["first", "agent --resume id --print" if claude else "agent --continue --print"])

    def test_changed_session_budget_and_digest(self):
        self.run_pair("claude-code")
        cfg = self.config("claude-code", 2)
        prev = self.root / "1/continuation.json"
        with patch.dict(os.environ, CLAUDE_CONFIG_DIR=str(self.root / "empty")):
            for i, change in enumerate(("budget", "digest", "file")):
                c = dict(cfg, segment=cfg["segment"].copy())
                if change == "budget":
                    c["budget"] = "2"
                if change == "digest":
                    c["segment"]["previous_sha256"] = "wrong"
                if change == "file":
                    (self.shared / "1/projects/-workspace/id.jsonl").write_text("changed")
                ledger = budget.Ledger(c, self.root / f"check{i}")
                ledger.version = "v1"
                with self.assertRaises(budget.AccountingError):
                    budget.Continuation(ledger, budget.ClaudeMeter(ledger, c["output"]), self.shared, prev)

    def test_scheduler_gate(self):
        chain = dict(jobs=[dict(name="fa-a", id="12")])
        record = dict(name="fa-a", id="12", state="RUNNING")
        for state in ("RUNNING", "PENDING", "FAILED", "TIMEOUT", "CANCELLED"):
            with self.assertRaises(ValueError):
                slurm.advance(chain, self.root, dict(record, state=state))
        record["state"] = "COMPLETED"
        with self.assertRaises(FileNotFoundError):
            slurm.advance(chain, self.root, record)
        finish = dict(number=1, job="12", reason="segment_end", checkpoint="sha", cost="0.2")
        scheduler.save(self.root / "finish-1.json", finish)
        slurm.advance(chain, self.root, record)
        self.assertFalse(chain["finished"])
        self.assertEqual(chain["checkpoint"], "sha")

    def test_admission_cross_partition(self):
        site = dict(root=str(self.root), max_nodes=4, max_gpus=8, gpus_per_node=8)
        req = dict(action="plan", config=site, gpus=1, minutes=240, experiment="unit")
        old = Path.cwd()
        self.addCleanup(os.chdir, old)
        rows = []
        with patch.object(scheduler, "queue", side_effect=lambda: iter(rows)):
            cmd = scheduler.run(req)["command"]
            self.assertIn("--time=4:00:00", cmd)
            self.assertIn("--nodes=1", cmd)
            self.assertIn("--gres=gpu:1", cmd)
            self.assertFalse(any(arg.startswith(("--cpus-per-task", "--mem")) for arg in cmd))
            rows.append(("42", "unknown", "RUNNING", 1, "node-a", 1))
            self.assertTrue(scheduler.run(req)["blocked"])
            rows.clear()
            for i in range(4):
                path = self.root / f"fa-{i}"
                path.mkdir()
                scheduler.save(path / "record.json", dict(name=path.name, id=str(i), state="RUNNING", gpus=1))
                rows.append((str(i), path.name, "PENDING" if i == 3 else "RUNNING", 1, "node", 1))
            self.assertTrue(scheduler.run(req)["blocked"])

    def test_controller_restart_and_terminal_stop(self):
        registry = self.root / "registry"
        registry.mkdir()
        site = dict(root=str(registry), max_nodes=4, max_gpus=4, gpus_per_node=8)
        name = "test-run"
        state = self.root / "results" / name / "slurm"
        calls = []
        def fake_schedule(req, reserve=None):
            if req["action"] == "status":
                return {}
            number = len(calls) + 1
            calls.append(req)
            job_name = "fa-" + str(number)
            reserve(job_name)
            folder = registry / job_name
            folder.mkdir()
            scheduler.save(folder / "record.json", dict(name=job_name, id=str(number), state="COMPLETED"))
            scheduler.save(state / f"finish-{number}.json", dict(job=str(number), number=number,
                           reason="segment_end" if number == 1 else "api_budget",
                           checkpoint="sha" if number == 1 else None, cost=str(number)))
            if number == 1:
                checkpoint = self.root / "results/test-run-seg0001/agent/continuation.json"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_text("{}")
                raise InterruptedError("controller restart")
            return dict(name=job_name, id=str(number))

        with patch.object(slurm, "LUSTRE", self.root), patch.object(slurm, "selected",
                return_value=([], dict(task="surface-code-decoding", gpus=1, gpu_type="H100"))), patch.object(slurm.campaign, "freeze"), \
             patch.object(scheduler, "run", side_effect=fake_schedule), patch.dict(os.environ, SLURM_JOB_ID=""):
            with self.assertRaises(InterruptedError):
                slurm.follow(self.root, {}, name, site)
            slurm.follow(self.root, {}, name, site)
            slurm.follow(self.root, {}, name, site)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("cpus", calls[0])
        self.assertNotIn("memory_mb", calls[0])
        self.assertTrue(all(j["minutes"] == 240 and j["gpus"] == 1 for j in calls))
        self.assertEqual([j["id"] for j in slurm.read(state / "chain.json")["jobs"]], ["1", "2"])

    def test_compute_worker_links_one_logical_run(self):
        name = "test"
        out = self.root / "results" / name
        state = out / "slurm"
        (state / "workspace").mkdir(parents=True)
        (self.root / "research" / name).mkdir(parents=True)
        chain = dict(config={}, jobs=[], workspace=(state / "workspace").stat().st_ino)
        def fake_runner(argv, env, check):
            self.assertEqual(env["FRONTIER_LOGICAL_TRIAL"], name)
            self.assertEqual(env["FRONTIER_SLURM_CPUS"], str(8 * number))
            self.assertEqual(env["FRONTIER_SLURM_MEMORY_MB"], str(64000 * number))
            self.assertEqual(slurm.read(state / f"start-{number}.json")["allocation"],
                             dict(cpus=8 * number, memory_mb=64000 * number))
            segment = json.loads(env["FRONTIER_SEGMENT"])
            result = self.root / "results" / argv[-1]
            (result / "agent").mkdir(parents=True)
            workspace = Path(env["FRONTIER_STATE_DIR"]) / "workspace/model"
            if segment["number"] == 1:
                workspace.write_text("retained")
                scheduler.save(result / "agent/continuation.json", dict(job="1", number=1,
                               identity=dict(trial=name), turn=1, cost="0.48"))
                reason = "segment_end"
            else:
                self.assertEqual(workspace.read_text(), "retained")
                self.assertEqual(budget.digest(Path(env["FRONTIER_PREVIOUS"])), segment["previous_sha256"])
                (result / "submission").mkdir()
                reason = "api_budget"
            scheduler.save(result / "budget.json", dict(trial=name, segment=segment, stop_reason=reason,
                           accounting_complete=True, inflight_usage_unreconciled=False, invocations=segment["number"],
                           api_cost_decimal="0.48" if reason == "segment_end" else "0.96",
                           stop_threshold_usd=.95, budget_valid=reason == "api_budget", elapsed_seconds=50))
            (result / "budget-usage.jsonl").write_text(json.dumps(segment)+"\n")

        with patch.object(slurm, "selected", return_value=([], dict(task="example", gpus=1, gpu_type="H100"))), \
             patch.object(slurm.campaign, "freeze"), patch.object(slurm.campaign, "check_gpu"), \
             patch.object(slurm.campaign, "preflight", side_effect=lambda *a: {}), \
             patch.object(slurm, "allocation", side_effect=[dict(cpus=8, memory_mb=64000),
                                                            dict(cpus=16, memory_mb=128000)]), \
             patch.object(subprocess, "run", side_effect=fake_runner):
            for number in (1, 2):
                job = str(number)
                chain["jobs"].append(dict(name="job-"+job))
                scheduler.save(state / "chain.json", chain)
                with patch.dict(os.environ, SLURM_JOB_ID=job, SLURM_JOB_NAME="job-"+job,
                                SLURM_STEP_GPUS="3", SLURM_JOB_NUM_NODES="1",
                                SLURM_JOB_END_TIME=str(int(slurm.time.time())+14400)):
                    slurm.worker(self.root, {}, name, number)
                slurm.advance(chain, state, dict(name="job-"+job, id=job, state="COMPLETED"))
        self.assertTrue(chain["finished"])
        self.assertEqual(len((out / "budget-usage.jsonl").read_text().splitlines()), 2)
        self.assertEqual(slurm.read(out / "budget.json")["api_cost_decimal"], "0.96")
        self.assertEqual((out / "submission").resolve().parent.name, "test-seg0002")
