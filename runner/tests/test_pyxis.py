"""Offline checks for the opt-in Pyxis step and admission failure handling."""
import base64
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import pyxis
import slurm_controller as scheduler


class PyxisTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "task.sqsh"
        self.image.write_bytes(b"test")
        self.spec = dict(image=str(self.image), sha256=pyxis.digest(self.image))
        self.site = dict(backend="pyxis", pyxis={"task": self.spec})

    def test_pinned_images_and_mounts(self):
        self.assertIsNone(pyxis.settings({}, "task", Path))
        self.assertEqual(pyxis.settings(self.site, "task", Path), self.spec)
        for target in ("/workspace", "/workspace/data/../submission", "/etc", "/workspace/data:rw"):
            self.spec["mounts"] = {target: str(self.root)}
            with self.assertRaises(ValueError):
                pyxis.settings(self.site, "task", Path)
        self.spec["mounts"] = {"/workspace/data/train": str(self.root)}
        self.spec["image"] = "registry#org/name:latest"
        with self.assertRaises(ValueError):
            pyxis.settings(self.site, "task", Path)
        self.spec["image"] = "registry#org/name@sha256:" + "a"*64
        self.assertEqual(pyxis.settings(self.site, "task", Path), self.spec)

    def test_nested_step(self):
        cmd = pyxis.step(self.spec, 1, {"/workspace/data": (self.root, "ro")}, ["true"])
        for flag in ("--no-container-entrypoint", "--no-container-mount-home", "--export=HOME,NVIDIA_VISIBLE_DEVICES,NVIDIA_DRIVER_CAPABILITIES",
                     "--nodes=1", "--gres=gpu:1", "--overlap", "--container-image=" + str(self.image)):
            self.assertIn(flag, cmd)
        self.assertIn(f"--container-mounts={self.root}:/workspace/data:ro", cmd)
        self.assertNotIn("docker.sock", str(cmd))

    def test_local_publication(self):
        package = self.root / "submission"
        archive = self.root / "archive"
        archive.mkdir()
        package.mkdir()
        with (self.root / "watch.log").open("w") as log, pyxis.capture(self.root, archive, self.root, log):
            staged = self.root / "staged"
            staged.mkdir()
            (staged / "infer.sh").write_text("test")
            staged.rename(package)
            captured = archive / "000001/code/infer.sh"
            for _ in range(100):
                if captured.exists():
                    break
                time.sleep(.05)
            self.assertEqual(captured.read_text(), "test")

    def test_gpu_uuids_with_and_without_cgroup_remapping(self):
        with patch.object(pyxis.subprocess, "check_output", return_value="0, GPU-abc\n") as query:
            self.assertEqual(pyxis.gpu_uuids({"SLURM_STEP_GPUS": "6"}, 1), "GPU-abc")
            query.return_value = "0, GPU-abc\n6, GPU-def\n"
            self.assertEqual(pyxis.gpu_uuids({"SLURM_STEP_GPUS": "6"}, 1), "GPU-def")

    def test_image_changed(self):
        self.image.write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "image changed"):
            pyxis.run(self.spec, pyxis.ROW, {"SLURM_STEP_GPUS": "3"}, self.root, self.root, {}, "", True)

    def test_failed_preparation_never_reserves_or_submits(self):
        reserve = Mock()
        req = dict(script=base64.b64encode(b"true"), gpus=1)
        with patch.object(scheduler.subprocess, "Popen") as popen, patch.object(
                Path, "write_bytes", side_effect=OSError("quota")):
            with self.assertRaises(OSError):
                scheduler.launch(self.root, req, "job", [], reserve)
            reserve.assert_not_called()
            popen.assert_not_called()

    def test_smoke_result_rejects_reset_budget(self):
        out = self.root / "results" / pyxis.NAME
        (out / "slurm").mkdir(parents=True)
        (out / "agent").mkdir()
        (out / "submission").mkdir()
        jobs = [dict(id="1", reason="segment_end", cost=".48"), dict(id="2", reason="api_budget", cost=".96")]
        scheduler.save(out / "slurm/chain.json", dict(jobs=jobs))
        scheduler.save(out / "budget.json", dict(budget_valid=True, invocations=2, remaining_usd=.04, api_cost_usd=.96))
        scheduler.save(out / "agent/smoke.json", dict(previous_job="1", status="valid"))
        pyxis.verify_smoke(self.root)
        jobs[-1]["cost"] = ".48"
        scheduler.save(out / "slurm/chain.json", dict(jobs=jobs))
        with self.assertRaises(ValueError):
            pyxis.verify_smoke(self.root)
