"""Exercise the host CLI and remote controller without SSH or a GPU."""
import json
import os
import pty
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "remote-slurm"


class SlurmTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "jobs"
        self.config = dict(host="cluster", root=str(self.root), max_nodes=2,
                           max_gpus=4, gpus_per_node=8)
        self.path = self.base / "config.json"
        self.local = self.base / "my workspace"
        self.local.mkdir()
        self.config["local_workspace"] = str(self.local)
        self.script = self.local / "trial.sh"
        self.script.write_text('echo "$PWD" > "$OUTPUT_DIR/result"\n')
        self.env = dict(os.environ, PATH=str(self.base) + os.pathsep + os.environ["PATH"],
                        MOCK=str(self.base))
        self.tool("ssh", """
while [ "$1" = "-o" ]; do shift 2; done
[ "$1" = cluster ]
shift
if [ "$1" = rsync ]; then exec "$@"; fi
exec python3 -
""")
        self.tool("squeue", 'cat "$MOCK/queue"')
        self.tool("sacct", 'cat "$MOCK/accounting"')
        self.tool("srun", '''
for arg in "$@"; do
    case "$arg" in
        --chdir=*) cd "${arg#*=}" ;;
        --job-name=*) name=${arg#*=} ;;
        --gres=gpu:*) count=${arg##*:} ;;
    esac
done
echo "42|$name|PENDING|1|cpu=1,gres/gpu=$count|gres/gpu:$count|" >> "$MOCK/queue"
while [ "$1" != bash ]; do shift; done
exec "$@"
''')
        self.queue = self.base / "queue"
        self.queue.write_text("5|manual|RUNNING|1|cpu=1|N/A|cpu01\n")
        (self.base / "accounting").touch()

    def tool(self, name, code):
        path = self.base / name
        path.write_text("#!/bin/sh\nset -eu\n" + code + "\n")
        path.chmod(0o700)

    def start(self, *args, stdin=subprocess.DEVNULL):
        self.path.write_text(json.dumps(self.config))
        return subprocess.Popen([sys.executable, str(CLI), "--config", str(self.path), *args],
                                env=self.env, text=True, stdin=stdin, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)

    def call(self, *args, code=0):
        proc = self.start(*args)
        out, err = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, code, (out, err))
        return json.loads(out) if out else None

    def test_incremental_sync_exclusions_and_remote_outputs(self):
        self.config.update(max_file_bytes=128, workspace_id="trial")
        (self.local / ".frontierignore").write_text("# custom\nprivate/\n*.secret\n")
        for name in ("private/key", ".git/config", ".env", "data/input", "outputs/log",
                     "model.pt", "cache/blob", "ignored.secret", "results/metrics.json"):
            path = self.local / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("stay local")
        (self.local / "huge").write_bytes(b"x" * 129)
        (self.local / "link").symlink_to(self.path)
        source = self.local / "model.py"
        source.write_text("first")
        first = self.call("sync")
        remote = Path(first["workspace"])
        self.assertEqual(first["transferred"], 2)
        self.assertEqual({p.name for p in remote.iterdir()}, {"trial.sh", "model.py"})
        (remote / "model.pt").write_text("remote checkpoint")
        self.assertEqual(self.call("sync")["transferred"], 0)
        stamp = source.stat().st_mtime_ns
        source.write_text("other")
        os.utime(source, ns=(stamp, stamp))
        self.assertEqual(self.call("sync")["transferred"], 1)
        self.assertEqual((remote / "model.py").read_text(), "other")
        self.assertEqual((remote / "model.pt").read_text(), "remote checkpoint")
        self.assertNotEqual(self.call("sync", "--workspace-id", "other")["workspace"], str(remote))
        self.config["max_workspace_bytes"] = 1
        self.call("sync", code=2)

    def test_auto_sync_and_no_sync(self):
        self.script.write_text('cat code.py > "$OUTPUT_DIR/result"\n')
        code = self.local / "code.py"
        code.write_text("one")
        job = self.call("submit", "first", "trial.sh")
        self.assertEqual((Path(job["directory"]) / "output/result").read_text(), "one")
        self.queue.write_text("")
        (self.base / "accounting").write_text(f'42|{job["name"]}|COMPLETED\n')
        code.write_text("two")
        self.script.unlink()
        self.tool("rsync", "exit 9")
        job = self.call("submit", "second", "trial.sh", "--no-sync")
        self.assertEqual((Path(job["directory"]) / "output/result").read_text(), "one")

    def test_sync_fails_closed(self):
        self.call("submit", "bad", "../trial.sh", code=2)
        self.call("sync", "--workspace-id", "../escape", code=2)
        self.call("submit", "bad", "trial.sh", "--no-sync", code=1)
        self.call("sync")
        (self.local / ".frontierignore").write_text("trial.sh\n")
        self.call("submit", "bad", "trial.sh", code=2)
        self.tool("rsync", "exit 9")
        self.call("submit", "bad", "trial.sh", code=2)
        self.assertFalse(list(self.root.glob("fa-*")))

    def test_nested_script_args_logs_and_pull(self):
        folder = self.local / "scripts"
        folder.mkdir()
        (folder / "train.sh").write_text('echo "$1" > "$OUTPUT_DIR/metrics"\n')
        job = self.call("submit", "trial", "scripts/train.sh", "literal; echo fail")
        work = Path(job["directory"])
        (work / "stdout.log").write_text("training")
        self.assertEqual(self.call("logs", "42")["tail"], "training")
        dest = self.base / "metrics"
        self.call("pull", "metrics", "--job", "42", "--dest", dest)
        self.assertEqual(dest.read_text(), "literal; echo fail\n")
        results = Path(job["workspace"]) / "results"
        results.mkdir()
        (results / "value").write_text("42")
        self.call("pull", "results/value", "--dest", self.base / "value")
        self.assertEqual((self.base / "value").read_text(), "42")
        (results / "link").symlink_to(self.path)
        self.call("pull", "results/link", "--dest", self.base / "link", code=1)
        self.call("pull", "../secret", code=2)
        self.config["max_file_bytes"] = 1
        self.call("pull", "results/value", "--dest", self.base / "large", code=1)

    def test_plan_and_validation(self):
        cmd = self.call("plan", "test", self.script)["command"]
        self.assertIn("--gres=gpu:1", cmd)
        self.assertIn("--nodes=1", cmd)
        self.assertFalse(list(self.root.glob("fa-*")))
        for options in (["--minutes", "241"], ["--gpus", "0"], ["--gpus", "9"]):
            self.call("submit", "test", self.script, *options, code=2)
        self.call("submit", "../bad", self.script, code=2)

    def test_concurrent_pending_and_release(self):
        procs = [self.start("submit", "trial", self.script, "--gpus", "3") for _ in range(2)]
        results = [p.communicate(timeout=10) for p in procs]
        self.assertEqual(sorted(p.returncode for p in procs), [0, 1], results)
        status = self.call("status")
        self.assertEqual((status["gpus"], status["nodes"]), (3, 1))
        job = status["active"][0]
        self.assertEqual(job["id"], "42")
        work = Path(job["directory"])
        self.assertEqual((work / "output/result").read_text().strip(), job["workspace"])
        self.queue.write_text(f'42|{job["name"]}|RUNNING|1|cpu=1,gres/gpu=3|gpu:3|node7\n')
        self.config["max_nodes"] = 1
        self.call("plan", "next", self.script, code=1)
        self.assertEqual(self.call("status")["active"][0]["hosts"], "node7")
        self.queue.write_text("")
        self.call("plan", "next", self.script, code=1)
        (self.base / "accounting").write_text(f'42|{job["name"]}|COMPLETED\n')
        self.assertEqual(self.call("plan", "next", self.script)["gpus"], 0)

    def test_campaign_approval_is_scoped_to_one_run(self):
        self.config.update(max_nodes=4, max_gpus=32)
        args = ("start-campaign", "scale", "--max-gpus", "64")
        self.call(*args, code=2)

        def respond(answer, expected):
            master, slave = pty.openpty()
            try:
                proc = self.start(*args, stdin=slave)
                os.write(master, answer)
                out, err = proc.communicate(timeout=10)
                self.assertIn("64 GPUs / 8 nodes", err)
                self.assertEqual(proc.returncode, expected, err)
                return json.loads(out) if out else None
            finally:
                os.close(master)
                os.close(slave)

        respond(b"no\n", 2)
        self.assertFalse((self.root / ".campaign.json").exists())
        run = respond(b"scale\n", 0)["id"]
        self.assertEqual(self.call("status")["max_nodes"], 4)
        self.call("start-campaign", "other", "--max-gpus", "8", code=1)
        self.call("plan", "job", self.script, "--campaign", "scale", code=1)
        for _ in range(2):
            plan = self.call("plan", "job", self.script, "--campaign", run)
            self.assertEqual((plan["max_gpus"], plan["max_nodes"]), (64, 8))
        job = self.call("submit", "job", self.script, "--campaign", run)
        self.assertEqual(job["campaign"], run)
        self.call("end-campaign", "other", code=1)
        self.call("end-campaign", run)
        self.call("plan", "job", self.script, "--campaign", run, code=1)
        status = self.call("status")
        self.assertEqual((status["max_gpus"], status["nodes"]), (32, 1))
        self.assertNotEqual(respond(b"scale\n", 0)["id"], run)

    def test_scaling_limits(self):
        self.root.mkdir()
        lines = []
        for i in range(4):
            name = f"fa-trial-{i}"
            work = self.root / name
            work.mkdir()
            job = dict(id=str(i), name=name, state="RUNNING", gpus=8)
            (work / "record.json").write_text(json.dumps(job))
            lines.append(f"{i}|{name}|RUNNING|1|cpu=8,gres/gpu=8|gpu:8|node{i}\n")
        self.queue.write_text("".join(lines))
        self.config.update(max_nodes=8, max_gpus=32)
        self.call("plan", "next", self.script, code=1)
        self.config.update(max_nodes=4, max_gpus=64)
        self.call("plan", "next", self.script, code=1)
        self.config.update(max_nodes=8)
        self.assertEqual(self.call("plan", "next", self.script)["gpus"], 32)
        self.queue.write_text("".join(lines).replace("gres/gpu=8", "gres/gpu=4"))
        self.call("plan", "next", self.script, code=1)

    def test_unknown_jobs_and_failed_queries(self):
        self.queue.write_text("7|other|RUNNING|1|cpu=1,gres/gpu=8|gpu:8|node1\n")
        self.call("submit", "test", self.script, code=1)
        self.config["external_job_ids"] = ["7"]
        self.assertEqual(self.call("status")["nodes"], 0)
        self.tool("squeue", "exit 1")
        self.call("submit", "test", self.script, code=1)
        self.assertFalse(list(self.root.glob("fa-*")))


if __name__ == "__main__":
    unittest.main()
