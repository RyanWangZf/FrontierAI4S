"""Offline coverage of automatic capture, transport, numbering and evaluation selection."""
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest

RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))
import submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="frontier-test-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "submissions"
        self.root.mkdir()
        self.package = self.base / "package"
        self.package.mkdir()
        self.file = self.package / "infer.sh"
        self.file.write_text("first")
        self.file.chmod(0o755)
        self.address = self.base / "socket"
        self.server = subprocess.Popen(
            [sys.executable, str(RUNNER / "submission.py"), "serve",
             str(self.root), str(self.address)], stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        self.addCleanup(self.stop_server)
        for _ in range(200):
            if self.address.exists():
                break
            if self.server.poll() is not None:
                self.fail("submission server exited")
            time.sleep(0.01)
        else:
            self.fail("submission server not ready")

    def stop_server(self):
        if self.server.poll() is None:
            self.server.terminate()
        self.server.wait(timeout=5)

    def wait_for_entries(self, count):
        for _ in range(400):
            if len(submission.entries(self.root)) >= count:
                return
            time.sleep(0.02)
        self.fail(f"expected {count} archived submissions")

    def test_automatic_atomic_publish_and_inplace_write(self):
        ready = self.base / "ready"
        watcher = subprocess.Popen(
            [sys.executable, str(RUNNER / "submission.py"), "watch",
             str(self.package), str(ready), "--address", str(self.address),
             "--quiet", "0.1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def stop():
            watcher.terminate()
            watcher.wait(timeout=5)
        self.addCleanup(stop)
        for _ in range(200):
            if ready.exists():
                break
            time.sleep(0.01)
        else:
            self.fail("watcher did not start")
        self.wait_for_entries(1)
        staged = self.base / "stage"
        staged.mkdir()
        (staged / "infer.sh").write_text("second")
        self.package.rename(self.base / "old")
        staged.rename(self.package)
        self.wait_for_entries(2)
        (self.package / "infer.sh").write_text("third")
        self.wait_for_entries(3)
        self.assertEqual([(p / "code/infer.sh").read_text()
                          for p in submission.entries(self.root)],
                         ["first", "second", "third"])

    def test_consecutive_duplicate_content_is_deduplicated(self):
        self.assertEqual(submission.submit(self.package, self.address), "000001")
        self.assertEqual(submission.submit(self.package, self.address), "000001")
        self.assertEqual(len(submission.entries(self.root)), 1)

    def test_rapid_events_capture_exact_versions(self):
        self.assertEqual(submission.submit(self.package, self.address), "000001")
        self.file.write_text("other")  # same byte length, no polling interval
        self.assertEqual(submission.submit(self.package, self.address), "000002")
        a, b = submission.entries(self.root)
        self.assertEqual((a / "code/infer.sh").read_text(), "first")
        self.assertEqual((b / "code/infer.sh").read_text(), "other")
        self.assertTrue((a / "code/infer.sh").stat().st_mode & 0o111)
        self.assertNotEqual(submission.read_json(a / "metadata.json")["content_hash"],
                            submission.read_json(b / "metadata.json")["content_hash"])

    def test_incomplete_transfer_does_not_publish(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.connect(str(self.address))
            conn.sendall(struct.pack("!I", 10) + b"partial")
        self.assertEqual(submission.submit(self.package, self.address), "000001")
        self.assertEqual(len(submission.entries(self.root)), 1)

    def test_reject_path_escape(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            info = tarfile.TarInfo("../../escape")
            info.size = 1
            tf.addfile(info, io.BytesIO(b"x"))
        buf.seek(0)
        with self.assertRaises((tarfile.FilterError, ValueError)):
            submission.commit_tar(self.root, buf, "agent")
        self.assertEqual(submission.entries(self.root), [])

    def test_final_scoring_selection_and_curve(self):
        submission.submit(self.package, self.address)
        self.file.write_text("final")
        sid = submission.archive_local(self.root, self.package, "final")
        self.assertEqual(sid, "000002")
        self.assertEqual(submission.picks(self.root, "all", 6), ["000001", "000002"])
        self.assertEqual(submission.picks(self.root, "final", 6), ["000002"])
        a = self.root / "000001"
        b = self.root / "000002"
        (a / "reward.json").write_text('{"reward": 0.5}')
        submission.status(a, "failed", "1")
        (b / "reward.json").write_text('{"reward": 0.8}')
        submission.status(b, "completed", "2")
        submission.curve(self.root)
        lines = (self.base / "curve.tsv").read_text().splitlines()
        self.assertEqual(lines[0], "hours\treward")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[1].endswith("\t0.8"))
        self.assertEqual((b / "code/infer.sh").read_text(), "final")


if __name__ == "__main__":
    unittest.main()
