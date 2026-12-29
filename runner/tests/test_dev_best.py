"""Offline dev-best replay, including the shell worker with a fake verifier."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
import dev_best
import submission


class DevBestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "results/example/submissions"
        self.root.mkdir(parents=True)
        (self.root.parent / "task").write_text("demo\n")
        self.package = self.base / "package"
        self.package.mkdir()
        self.rows = []
        self.series = dict(run="example", task="demo", metric="accuracy", panel="full",
                           direction="max", observations=self.rows)

    def add(self, code, cost, score, kind="agent"):
        (self.package / "model").write_text(code)
        sid = submission.archive_local(self.root, self.package, kind, captured_at=cost)
        self.rows.append(dict(submission_id=sid, content_hash=submission.read_json(self.root / sid / "metadata.json")["content_hash"],
                              cost_usd=cost, dev_score=score))
        return self.root / sid

    def plan(self):
        return dev_best.plan(self.root, self.series, report=True)

    def test_order_direction_and_ties(self):
        a = self.add("A", 1, 0.2)
        b = self.add("B", 2, 0.1)
        c = self.add("C", 2, 0.5)
        self.add("D", 2, 0.5)
        self.add("E", 3, 0.5)
        self.rows.reverse()
        self.assertEqual(self.plan()["replay_ids"], [a.name, c.name])
        self.series["direction"] = "min"
        self.assertEqual(self.plan()["replay_ids"], [a.name, b.name])

    def test_reuse_does_not_select_by_test(self):
        a = self.add("A", 1, 0.2)
        b = self.add("B", 2, 0.1)
        final = self.add("A", 3, 0.3, "final")
        self.assertEqual(self.plan()["replay_ids"], [a.name])
        for entry, value in [(b, 1), (final, 0)]:
            submission.status(entry, "completed", "1")
            submission.write_json(entry / "reward.json", {"score": value})
        result = self.plan()
        self.assertEqual(result["replay_ids"], [])
        self.assertEqual([e["submission_id"] for e in result["events"]], [a.name, final.name])
        for event in result["events"]:
            self.assertEqual(event["evaluation_id"], final.name)
            self.assertEqual(event["test_rewards"], {"score": 0})
        self.assertNotIn("test_rewards", dev_best.plan(self.root, self.series)["events"][0])
        (final / "reward.json").write_text("broken")
        self.assertEqual(self.plan()["replay_ids"], [a.name])
        submission.status(final, "running", "2")
        with self.assertRaisesRegex(ValueError, "running"):
            self.plan()

    def test_validate_even_non_records(self):
        self.add("A", 1, 1)
        self.add("B", 2, 0)
        for key, value in [("run", "other"), ("task", "other"), ("direction", "bad"),
                           ("panel", ""), ("metric", None), ("observations", [])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                dev_best.plan(self.root, {**self.series, key: value})
        for key, value in [("content_hash", self.rows[0]["content_hash"]), ("panel", "small"),
                           ("cost_usd", -1), ("dev_score", float("nan")), ("dev_score", True),
                           ("submission_id", "../foo"), ("submission_id", "999999")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                dev_best.plan(self.root, dict(self.series, observations=[
                    self.rows[0], {**self.rows[1], key: value}]))
        submission.write_json(self.root.parent / "grace-period.json", {"research_end_epoch": 1})
        with self.assertRaises(ValueError):
            self.plan()
        self.rows.pop()
        self.add("C", 1, 2, "grace")
        with self.assertRaises(ValueError):
            self.plan()

    def test_worker_retry_and_tamper_check(self):
        a = self.add("A", 1, 1)
        self.add("B", 2, 0)
        c = self.add("C", 3, 2)
        self.add("A", 4, 3)
        for filename in ("reward.json", "curve.tsv"):
            (self.root.parent / filename).write_text("original")
        for name in ("config.sh", "score_submissions.sh", "submission.py", "dev_best.py"):
            shutil.copy(RUNNER / name, self.base)
        verifier = self.base / "run_verify.sh"
        verifier.write_text("""#!/bin/bash
set -eu
echo "$3" >> "$EVAL_ROOT/calls"
out="$EVAL_ROOT/trials-verify/$1/verifier"
mkdir -p "$out"
echo '{"reward":0.25}' > "$out/reward.json"
""")
        docker = self.base / "docker"
        docker.write_text("""#!/bin/bash
set -eu
while [ "$#" -gt 4 ]; do shift; done
cp "$1/reward.json" "$2/reward.json"
""")
        for script in (docker, verifier):
            script.chmod(0o755)
        submission.write_json(self.base / "series.json", self.series)

        def run(expected):
            proc = subprocess.run(["bash", "score_submissions.sh", "example", "dev-best", "series.json"],
                                  cwd=self.base, capture_output=True, text=True,
                                  env=dict(os.environ, EVAL_ROOT=str(self.base),
                                           COMPUTE_CONFIG="", DOCKER=str(docker)))
            self.assertEqual(proc.returncode, expected, proc.stderr)

        (c / "code/model").write_text("tampered")
        run(1)
        self.assertEqual(self.plan()["replay_ids"], [c.name])
        (c / "code/model").write_text("C")
        run(0)
        run(0)
        self.assertEqual((self.base / "calls").read_text().splitlines(),
                         [str(a / "code"), str(c / "code")])
        self.assertEqual(self.plan()["events"][-1]["test_rewards"], {"reward": 0.25})
        for filename in ("reward.json", "curve.tsv"):
            self.assertEqual((self.root.parent / filename).read_text(), "original")
