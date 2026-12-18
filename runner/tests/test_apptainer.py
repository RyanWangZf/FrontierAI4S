"""Offline admission and role separation tests for the local backend."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import apptainer_backend as backend
from campaign import batch, core
from harbor_ext import budget


class ApptainerTests(unittest.TestCase):
    def setUp(self):
        base = patch.object(backend, "BASE", Path(os.path.commonpath([HERE, tempfile.gettempdir()])))
        base.start()
        self.addCleanup(base.stop)
        self.config = dict(backend="apptainer", name="sample", inference_usd="10",
                           agents=dict(codex=dict(model="gpt-6.2-sol", reasoning="medium")),
                           compute=dict(gpu_type="H200", gpus=1, gpu_hourly_usd="2.50"))

    def test_admission(self):
        first = batch.queue(self.config, "first")
        self.assertEqual(len(first), 1)
        self.assertEqual(len(batch.queue(self.config, "remaining")), 19)
        self.assertEqual(batch.summary(first)["total_inference_usd"], "10")
        env = core.environment(first[0], HERE, "3")
        self.assertEqual((env["GPU_IDS"], env["AGENT_KIND"], env["RUNNER_BACKEND"]), ("3","codex","apptainer"))
        self.assertEqual(env["API_BUDGET_USD"], "10")
        with self.assertRaises(budget.AccountingError):
            core.validate(dict(first[0], model="unknown"))

    def test_missing_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(len(batch.blockers(batch.queue(self.config, "all"), Path(tmp))), 20)

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"envs").mkdir()
            profile = dict(binary=str(root/"app"), image=str(root/"test.sif"), research={"/workspace/data":str(root/"dev")})
            (root/"envs/example.apptainer.json").write_text(json.dumps(profile))
            runtime = backend.Runtime(root, "example", "3", {"CODEX_AUTH_JSON":"secret"})
            with patch.object(runtime, "devices", return_value="GPU-example"):
                cmd, env = runtime.research(root, "true")
            self.assertIn("CUDA_VISIBLE_DEVICES=GPU-example", cmd)
            self.assertIn("none", cmd)
            self.assertIn(str(root/"dev")+":/workspace/data:ro", cmd)
            self.assertNotIn("CODEX_AUTH_JSON", env)
            cmd, env = runtime.command(root/"cpu", {}, False, "/out", ["true"])
            self.assertNotIn("--nv", cmd)
            self.assertFalse(any("/workspace" in x for x in cmd))
            with self.assertRaises(ValueError):
                backend.local(root/"..")

    def test_shell_dispatch(self):
        """Exercise the real shell dispatch without contacting a provider."""
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "python3"
            binary.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            binary.chmod(0o700)
            row = batch.queue(self.config, "first")[0]
            env = core.environment(row, root, "0")
            env["PATH"] = str(root) + os.pathsep + os.environ["PATH"]
            for script, args, action in [
                ("run.sh", ["example","trial"], "run"),
                ("run_trial.sh", ["trial","example"], "run"),
                ("run_verify.sh", ["trial","example",tmp], "verify"),
            ]:
                out = subprocess.check_output([HERE/script,*args], env=env, text=True)
                self.assertEqual(out.splitlines()[:4], [str(HERE/"apptainer_backend.py"),action,"example","trial"])

    @unittest.skipUnless(sys.platform == "linux", "Linux budget supervisor")
    def test_same_session_continues_until_budget(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "codex"
            binary.write_text("#!" + sys.executable + "\n" + r'''
import json, os, sys
from pathlib import Path
if "--version" in sys.argv:
    print("codex-cli 0.174.0")
    sys.exit()
if "--help" in sys.argv:
    print("--json")
    sys.exit()
home = Path(os.environ["CODEX_HOME"])
session = home / "sessions"
session.mkdir(exist_ok=True)
log = session / "rollout-test.jsonl"
resume = log.exists()
assert resume == (sys.argv[1:4] == ["exec", "resume", "--last"])
prompt = sys.stdin.read()
assert ("Continue the research" if resume else "Task instructions") in prompt
assert "acceptance run" not in prompt.lower()
def tokens(n):
    return dict(input_tokens=0, cached_input_tokens=0, cache_write_input_tokens=0,
                output_tokens=n, reasoning_output_tokens=0, total_tokens=n)
total = tokens(96000 if resume else 48000)
with log.open("a") as f:
    def emit(t, **payload):
        print(json.dumps(dict(type=t, payload=payload)), file=f)
    emit("session_meta", id="single-thread")
    emit("turn_context", model="gpt-6.2-sol")
    emit("event_msg", type="token_count", info=dict(total_token_usage=total, last_token_usage=tokens(48000)))
print(json.dumps(dict(type="turn.completed", usage=total)))
''')
            binary.chmod(0o700)
            auth = root / "auth.json"
            auth.write_text("{}")
            (root / "instruction.md").write_text("Task instructions")
            env = core.environment(batch.queue(self.config, "first")[0], root, "0")
            env.update(CODEX_BIN=str(binary), CODEX_AUTH_JSON=str(auth), API_BUDGET_USD="1")
            runtime = SimpleNamespace(task=root, env=env, gpu="0", root=root, profile=root/"profile.json")
            backend.codex(runtime, root, "offline")
            report = backend.load(root/"budget.json")
            self.assertEqual(report["invocations"], 2)
            self.assertEqual(report["stop_reason"], "api_budget")
            self.assertEqual(report["api_cost_usd"], .96)
            self.assertTrue(report["budget_valid"])
            self.assertFalse((root/"agent/codex/auth.json").exists())
