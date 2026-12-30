"""Run the agent protocol through real rsync and fake Slurm programs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from campaign import core, batch, remote, compute_worker
import test_slurm as fixtures


class RemoteTests(unittest.TestCase):
    def tool(self, name, code):
        fixtures.SlurmTests.tool(self, name, 'MOCK=$(dirname "$0")\n' + code)

    def setUp(self):
        fixtures.SlurmTests.setUp(self)
        self.cfg = json.loads((HERE / "campaign/campaign.json").read_text())
        self.cfg["compute"].update(backend="remote-slurm", max_gpus=2)
        self.row = batch.queue(self.cfg, "first")[0]
        self.config["tasks"] = {self.row["task"]: {"image": "/images/test.sqsh", "data": "/data/dev"}}
        self.path.write_text(json.dumps(self.config))
        patcher = patch.dict(os.environ, dict(self.env, REMOTE_SLURM_CONFIG=str(self.path),
                                             REMOTE_SLURM_CAMPAIGN="", AGY_BIN=sys.executable))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.site = remote.scoped(self.row, self.base, "trial-test")
        self.site["local_workspace"] = str(self.local)
        self.tool("srun", '''
for arg in "$@"; do
    case "$arg" in
        --chdir=*) cd "${arg#*=}" ;;
        --job-name=*) name=${arg#*=} ;;
        --gres=gpu:*) count=${arg##*:} ;;
        --output=*) log=${arg#*=} ;;
    esac
done
echo "42|$name|RUNNING|1|cpu=1,gres/gpu=$count|gpu:$count|node7" >> "$MOCK/queue"
bash "$(dirname "$log")/run.sh" > "$log"
''')

    def test_plan_and_limits(self):
        self.assertEqual(self.row["max_gpus"], 2)
        self.assertEqual(self.row["verifier_gpus"], 1)
        env = core.environment(self.row, self.base, "7")
        self.assertEqual((env["GPUS"], env["GPU_IDS"], env["GPU_HOURLY_RATE_USD"]), ("0", "", ""))
        self.assertNotIn("REMOTE_SLURM_CONFIG", (HERE / "run_trial.sh").read_text())
        with self.assertRaisesRegex(ValueError, "exceeds default"):
            remote.site(dict(self.row, max_gpus=64))
        self.cfg["compute"]["max_gpus"] = 0
        with self.assertRaises(ValueError):
            core.plan(self.cfg)

    def test_quota_failure_leaves_no_unregistered_directory(self):
        import errno
        import slurm_controller
        self.root.mkdir()
        request = dict(script=self.script.name, config=self.site, worker="worker code",
                       gpus=1, minutes=5, argv=[])
        with patch.object(slurm_controller, "save", side_effect=OSError(errno.EDQUOT, "quota")), \
                patch.object(subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(OSError, "quota"):
                slurm_controller.launch(self.root, request, "fa-staging", [], self.local)
            spawn.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_autonomous_research(self):
        # Exercise the actual campaign CLI, JSON usage meter, rsync, broker and
        # controller. Only Codex, SSH and the scheduler are deterministic doubles.
        self.tool("srun", r'''
for arg in "$@"; do
    case "$arg" in
        --chdir=*) cd "${arg#*=}" ;;
        --job-name=*) name="${arg#*=}" ;;
        --output=*) log="${arg#*=}" ;;
        --error=*) err="${arg#*=}" ;;
    esac
done
if [ -e "$MOCK/first" ]; then id=102; else id=101; touch "$MOCK/first"; fi
state=COMPLETED
bash "$(dirname "$log")/run.sh" >"$log" 2>"$err" || state=FAILED
echo "$id|$name|$state" >> "$MOCK/accounting"
echo "$id|$name|30|cpu=1,gres/gpu=1|$state" >> "$MOCK/usage"
''')
        self.tool("sacct", '''
case "$*" in
    *ElapsedRaw*) cat "$MOCK/usage" ;;
    *) cat "$MOCK/accounting" ;;
esac
''')
        self.tool("codex", r'''
python3 "$MOCK/model.py"
''')
        (self.base / "model.py").write_text(r'''
import json, os, sys
from pathlib import Path
base = Path(os.environ["MOCK"])
prompt = sys.stdin.read()
assert "Decode logical errors" in prompt
assert not any(s in prompt for s in ("api_cost_usd", "total_usd", "available_usd", "headroom_usd"))
assert not list(Path.cwd().iterdir())
counter = base / "calls"
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
job = dict(name="learn", script="launch.sh", minutes=1, gpus=1)
if n == 0:
    action = dict(read=["starter/contract.md"])
elif n == 1:
    assert "Runtime and evaluation contract" in prompt
    action = dict(files={"launch.sh":"python3 fit.py\n", "fit.py":"raise ValueError('bad shape')\n"},
                  submit=job, notes="First hypothesis")
elif n == 2:
    assert "bad shape" in prompt and "First hypothesis" in prompt and "FAILED" in prompt
    action = dict(files={"fit.py": "print('trained')\nimport os\nopen(os.environ['OUTPUT_DIR']+'/result','w').write('accuracy=0.82')\n"},
                  submit=job)
elif n == 3:
    assert "trained" in prompt and "COMPLETED" in prompt
    action = dict(read=["job/102/result","local/fit.py"])
elif n == 4:
    assert "accuracy=0.82" in prompt and "OUTPUT_DIR" in prompt
    action = dict(files={"launch.sh":"exit 7\n"}, submit=job)
else:
    raise AssertionError("runner should have stopped")
print(json.dumps(dict(type="item.completed", item=dict(type="agent_message",text=json.dumps(action)))))
print(json.dumps(dict(type="turn.completed",usage=dict(input_tokens=1000,cached_input_tokens=0,output_tokens=2300))))
''')
        root = self.base / "auto"
        root.mkdir()
        (root / "research").mkdir()
        site = dict(self.site, local_workspace=str(root / "research"))
        row = dict(self.row, task="surface-code-decoding", total_usd="0.60", gpu_hourly_usd="3")
        (root / "trial.json").write_text(json.dumps(dict(site=site, row=row)))
        result = subprocess.run([sys.executable, "-B", HERE / "campaign", "astra", root, "auto"],
                                text=True, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.base / "calls").read_text(), "5")
        state = json.loads((root / "budget.json").read_text())
        self.assertEqual(state["stop_reason"], "no_affordable_allocation")
        self.assertEqual(state["gpu_seconds"], 60)
        self.assertEqual(len(state["recent"]), 2)
        self.assertEqual((root / "research/launch.sh").read_text(), "python3 fit.py\n")

    def test_shared_admission(self):
        self.site["shared_budget"] = dict(total_usd="10", api_cost_usd="7", gpu_hourly_usd="2.50")
        with remote.bridge(self.site) as (_, path):
            blocked = remote.invoke(path, ["submit", "costly", "trial.sh", "--minutes", "61"])
            self.assertIn("insufficient shared budget", blocked["output"])
            self.assertFalse(list(self.root.glob("fa-*")))
            self.assertEqual(remote.invoke(path, ["submit", "ok", "trial.sh"])["code"], 0)
            second = remote.invoke(path, ["submit", "next", "trial.sh", "--minutes", "1"])
            self.assertIn("insufficient shared budget", second["output"])
            self.assertEqual(len(list(self.root.glob("fa-*"))), 1)

    def test_partition_choice(self):
        self.site.update(partition="batch")
        self.tool("sinfo", """
case "$*" in
    *batch_short*) echo 'mixed|gpu:8|gpu:6|512000|384000' ;;
    *) echo 'idle|gpu:8|gpu:0|512000|0' ;;
esac
""")
        self.tool("squeue", """
case "$*" in
    *%P*) echo 'batch|PENDING|Priority'
          echo 'batch_short,batch|PENDING|QOSGrpNodeLimit'
          echo 'batch_short|RUNNING|None' ;;
    *) cat "$MOCK/queue" ;;
esac
""")
        with remote.bridge(self.site) as (_, path):
            def request(action, *args):
                return remote.invoke(path, [action, "split", "trial.sh", *args])

            status = json.loads(remote.invoke(path, ["status"])["output"])
            parts = status["cluster"]["partitions"]
            self.assertEqual(parts["batch"]["queue"]["pending"], 2)
            short = parts["batch_short"]
            self.assertEqual(short["max_minutes"], 120)
            self.assertEqual(short["queue"], dict(pending=1, running=1, pending_reasons={"QOSGrpNodeLimit": 1}))
            self.assertEqual(short["max_unallocated_ram_mib_by_available_gpus"], {"2": 128000})
            self.assertEqual(status["cluster"]["free_nodes_by_available_gpus"], {"8": 1})
            default = json.loads(request("plan", "--minutes", "240")["output"])
            self.assertEqual(default["partition"], "batch")
            self.assertIn("--partition=batch", default["command"])
            for action in ("plan", "submit"):
                for part, minutes in (("interactive", "30"), ("batch,batch_short", "30"), ("batch_short", "121")):
                    self.assertNotEqual(request(action, "--partition", part, "--minutes", minutes)["code"], 0)
            self.assertFalse(list(self.root.glob("fa-*")))
            for action in ("plan", "submit"):
                reply = request(action, "--partition", "batch_short", "--minutes", "120", "--mem", "64G")
                self.assertEqual(reply["code"], 0, reply)
                record = json.loads(reply["output"])
                self.assertEqual(record["partition"], "batch_short")
                self.assertEqual([a for a in record["command"] if a.startswith("--partition=")],
                                 ["--partition=batch_short"])
                self.assertIn("--mem=64G", record["command"])
            self.assertEqual(remote.inspect(path)["active"][0]["partition"], "batch_short")
            blocked = request("plan", "--partition", "batch", "--gpus", "2")
            self.assertIn("GPU or node limit exceeded", blocked["output"])
            self.tool("squeue", 'case "$*" in *%P*) exit 1 ;; *) cat "$MOCK/queue" ;; esac')
            degraded = json.loads(remote.invoke(path, ["status"])["output"])
            self.assertIsNone(degraded["cluster"]["partitions"]["batch_short"]["queue"])
            self.assertEqual(degraded["gpus"], 1)

    def test_host_memory_request(self):
        with remote.bridge(self.site) as (_, path):
            def request(action, *opts):
                return remote.invoke(path, [action, "memory", "trial.sh", "--gpus", "2", *opts])

            default = json.loads(request("plan")["output"])
            self.assertFalse(any(x.startswith("--mem=") for x in default["command"]))
            for invalid in ("0", "0G", "-1G", "12.5G", "8GB", "64G --exclusive"):
                self.assertNotEqual(request("submit", "--mem", invalid)["code"], 0)
            self.assertFalse(list(self.root.glob("fa-*")))
            for action in ("plan", "submit"):
                reply = request(action, "--mem", "128g")
                self.assertEqual(reply["code"], 0, reply)
                job = json.loads(reply["output"])
                self.assertEqual(job["mem"], "128G")
                self.assertIn("--mem=128G", job["command"])
                self.assertIn("--gres=gpu:2", job["command"])
            self.assertEqual(remote.inspect(path)["active"][0]["mem"], "128G")

    def test_queue_hints_and_pending_withdrawal(self):
        self.site.update(partition="batch", shared_budget=dict(
            total_usd="20", api_cost_usd="1", gpu_hourly_usd="2.50"))
        self.tool("sinfo", """
echo 'idle|gpu:8|gpu:0|2058240|0'
echo 'mixed|gpu:h100:8(S:0-1)|gpu:h100:6(IDX:0-4,6)|2058240|1843200'
echo 'mixed|gpu:8|gpu:6|2058240|2000000'
echo 'planned|gpu:8|gpu:0'
echo 'drained|gpu:8|gpu:0'
echo 'mixed|gpu:8|gpu:8'
""")
        self.tool("scancel", 'echo "$*" >> "$MOCK/cancels"')
        self.tool("squeue", """
case "$*" in
    *%V*) cat "$MOCK/times" ;;
    *) cat "$MOCK/queue" ;;
esac
""")
        with remote.bridge(self.site) as (_, path):
            def call(*args, ok=True):
                reply = remote.invoke(path, list(args))
                self.assertEqual(reply["code"] == 0, ok, reply)
                if ok:
                    return json.loads(reply["output"])

            job = call("submit", "shard", "trial.sh", "--gpus", "2")
            name = job["name"]
            receipt = self.base / "cancels"
            call("cancel", "42", ok=False)  # already running
            self.queue.write_text(self.queue.read_text().replace("RUNNING", "PENDING"))
            times = self.base / "times"
            times.write_text(f"42|{name}|PENDING|2020-01-01T00:00:00|N/A|Priority\n")
            state = call("status")
            self.assertEqual(state["cluster"]["free_nodes_by_available_gpus"], {"8": 1, "2": 2})
            self.assertEqual(state["cluster"]["max_unallocated_ram_mib_by_available_gpus"],
                             {"8": 2058240, "2": 215040})
            pending = state["active"][0]
            self.assertEqual(pending["reason"], "Priority")
            self.assertEqual(pending["cancel_command"], "remote-slurm cancel 42")
            self.assertGreater(pending["pending_minutes"], 0)
            self.assertIsNone(pending["estimated_wait_minutes"])
            times.write_text(times.read_text().replace("N/A", "2099-01-01T00:00:00"))
            self.assertGreater(call("status")["active"][0]["estimated_wait_minutes"], 0)
            self.tool("sinfo", "exit 1")
            self.tool("squeue", 'case "$*" in *%V*) exit 1 ;; *) cat "$MOCK/queue" ;; esac')
            degraded = call("status")
            self.assertIsNone(degraded["cluster"]["free_nodes_by_available_gpus"])
            self.assertIsNone(degraded["active"][0]["pending_minutes"])
            self.assertEqual(degraded["budget"], state["budget"])
            self.assertNotIn("cluster", remote.inspect(path))
            for bad in ("0", "5", "42,5", "42_1", "--all", "42.batch"):
                call("cancel", bad, ok=False)
            with remote.bridge(dict(self.site, trial_scope="other")) as (_, other):
                self.assertNotEqual(remote.invoke(other, ["cancel", "42"])["code"], 0)
            self.assertFalse(receipt.exists())
            self.assertEqual(call("cancel", "42")["cancel_requested"], "42")
            self.assertIn(f"--name={name} 42", receipt.read_text())
            self.assertIn("--ctld --state=PENDING --user=", receipt.read_text())
            self.assertEqual(call("status")["budget"], state["budget"])
            self.queue.write_text("")
            self.tool("sacct", f"""
case "$*" in
    *ElapsedRaw*) echo '42|{name}|0||CANCELLED by 123' ;;
    *) echo '42|{name}|CANCELLED by 123' ;;
esac
""")
            final = call("status")
            self.assertEqual(final["recent"][0]["state"], "CANCELLED")
            self.assertEqual(float(final["budget"]["reserved_usd"]), 0)
            call("cancel", "42", ok=False)
            self.assertEqual(len(receipt.read_text().splitlines()), 1)

    def test_bound_cli(self):
        with remote.bridge(self.site) as (public, path):
            def client(*args, ok=True):
                cmd = [sys.executable, "-c", "import sys; from campaign.remote_client import main; "
                       "sys.exit(main(sys.argv[2:], sys.argv[1]))", public / "socket", *args]
                proc = subprocess.run(cmd, cwd=self.base, env=dict(os.environ, PYTHONPATH=str(HERE)),
                                      text=True, capture_output=True, timeout=15)
                self.assertEqual(proc.returncode == 0, ok, (args, proc.stdout, proc.stderr))
                if ok:
                    return json.loads(proc.stdout)
            for args in (["start-campaign", "bad", "--max-gpus", "64"],
                         ["end-campaign", "other"], ["status", "--campaign", "other"],
                         ["--config", str(self.path), "status"], ["sync", "--workspace", "/"],
                         ["submit", "test", "../x"], ["submit", "test", "trial.sh", "--gpus", "3"]):
                client(*args, ok=False)
            self.assertFalse(list(self.root.glob("fa-*")))
            self.script.write_text('echo ready; echo 42 > "$OUTPUT_DIR/result"\n')
            job = client("submit", "test", "trial.sh", "--gpus", "2")
            self.assertEqual(job["id"], "42")
            work = Path(job["directory"])
            self.assertEqual((work / "worker.py").read_bytes(), (HERE / "campaign/compute_worker.py").read_bytes())
            step = compute_worker.step(work, self.site["compute_container"], 2, "H100", [])
            self.assertIn("--container-image=/images/test.sqsh", step)
            self.assertIn("--no-container-mount-home", step)
            self.assertIn("--export=HOME,NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES", step)
            self.assertEqual(client("status")["gpus"], 2)
            client("submit", "over", "trial.sh", ok=False)
            self.assertEqual(client("logs", "42")["tail"], "ready\n")
            client("pull", "result", "--job", "42")
            self.assertEqual((self.base / "result").read_text(), "42\n")
            with remote.bridge(dict(self.site, trial_scope="second", workspace_id="second")) as (_, other):
                self.assertEqual(remote.inspect(other)["active"], [])
                self.assertNotEqual(remote.invoke(other, ["logs", "42"])["code"], 0)
            self.queue.write_text("")
            self.tool("sacct", f'''
case "$*" in
    *ElapsedRaw*) echo '42|{job["name"]}|1800|cpu=2,gres/gpu=2|COMPLETED' ;;
    *) echo '42|{job["name"]}|COMPLETED' ;;
esac
''')
            usage = remote.record_usage(self.base, self.row, path)
            self.assertTrue(usage["usage_complete"])
            self.assertEqual((usage["gpu_hours"], usage["gpu_cost_usd"]), (1, 2.5))

    def test_cpu_agent_setup(self):
        target = self.base / "trial"
        remote.task_files(self.row, target, self.local, self.base / "client", self.site)
        prompt = (target / "instruction.md").read_text()
        self.assertIn("remote-slurm submit", prompt)
        self.assertIn("2 concurrent GPUs", prompt)
        self.assertIn("Decode logical errors", prompt)
        compose = json.loads((target / "environment/docker-compose.yaml").read_text())
        mounts = compose["services"]["main"]["volumes"]
        self.assertEqual([v["target"] for v in mounts if not v["read_only"]], ["/workspace/research"])
        self.assertNotIn(str(self.path), json.dumps(mounts))
        self.assertNotIn("gpus", (target / "task.toml").read_text())
    def test_campaign_launch_routes_to_cpu_agent(self):
        docker = self.base / "docker"
        docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        docker.chmod(0o755)
        real = subprocess.run
        def simulate(cmd, **kwargs):
            if cmd[0] != HERE / "run.sh":
                return real(cmd, **kwargs)
            env = kwargs["env"]
            task = Path(env["FRONTIER_RESEARCH_TASK"])
            cmd = [HERE / "run_trial.sh", self.row["name"], self.row["task"]]
            result = real(cmd, env=env, check=True, capture_output=True, text=True)
            args = result.stdout.splitlines()
            self.assertEqual(args[args.index("-p")+1], str(task))
            self.assertIn("HARBOR_GPU_COUNT=0", args)
            self.assertIn("HARBOR_GPU_HOURLY_RATE_USD=", args)
            self.assertNotIn(str(self.path), args)
            self.assertNotIn("test-key", args)
            (self.base / "results" / self.row["name"]).mkdir(parents=True)
        with patch.dict(os.environ, DOCKER=str(docker), GEMINI_API_KEY="test-key"), \
             patch.object(subprocess, "run", side_effect=simulate):
            env = core.environment(self.row, self.base, "0")
            core.run_trial(self.row, env)
            out = self.base / "results" / self.row["name"]
            usage = json.loads((out / "remote-usage.json").read_text())
            self.assertTrue(usage["usage_complete"])
            self.assertEqual(usage["gpu_hours"], 0)
            with self.assertRaisesRegex(ValueError, "existing remote trial"):
                core.run_trial(self.row, env)

    def test_allocated_uuid(self):
        with patch.dict(os.environ, SLURM_STEP_GPUS="5"), patch.object(
                subprocess, "check_output", return_value="0, GPU-abcd\n"):
            self.assertEqual(compute_worker.devices(1), "GPU-abcd")
