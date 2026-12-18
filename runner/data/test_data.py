"""Offline tests for the data CLI and the runner environment handoff."""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from .__main__ import main
from .plan import RUNNER, TASKS, bindings
from .store import DATA, PRIVATE

BUNDLED = "tokamak-magnetic-control"
PUBLIC = "fruit-fly-neuron-reconstruction"
GATED = "surface-code-decoding"


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.env = self.root / "envs" / f"{PUBLIC}.env"
        self.directory = self.root / "data" / PUBLIC
        clean = patch.dict(os.environ, {"PATH": os.environ["PATH"], "HOME": str(self.root),
                                        "DOCKER": "should-not-run"}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    def cli(self, action, *args, code=0):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = main([action, "--root", str(self.root), *args])
        self.assertEqual(result, code, stderr.getvalue())
        return json.loads(stdout.getvalue())

    @staticmethod
    def fake_prepare(spec, directory, stage):
        for view in ("data/training", "data/validation", "data/runtime", "private/image", "private/suite"):
            dest = directory / view
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "payload").write_bytes(b"input")
        return f"TASK_DATA_DIR={directory}/data\nTASK_PRIVATE_DIR={directory}/private\n"

    def test_plan_all_no_side_effects(self):
        with patch("subprocess.run", side_effect=AssertionError):
            plans = self.cli("plan", "--all")
            self.assertGreaterEqual(len(plans), 20)
            self.assertEqual(set(plans), {p.parent.name for p in TASKS.glob("*/task.toml")})
            for name, spec in plans.items():
                self.assertTrue(all(m["root"] == DATA for m in spec["development"]))
                if name != BUNDLED:
                    self.assertTrue(spec["development"] and spec["verification"])
            self.assertEqual(len(plans[PUBLIC]["development"]), 3)
            self.assertIn(PRIVATE, {m["root"] for m in plans[GATED]["verification"]})
            self.assertEqual(set(self.cli("status", "--all").values()), {"missing"})
        self.assertFalse(list(self.root.iterdir()))

    def test_real_bundled_recipe_and_recovery(self):
        opts = ("--track", BUNDLED)
        self.assertEqual(self.cli("prepare", *opts)[BUNDLED], "prepared")
        env = self.root / "envs" / f"{BUNDLED}.env"
        content = env.read_text()
        self.assertIn(f"TASK_DATA_DIR={self.root}/data/{BUNDLED}", content)
        env.unlink()
        with patch("subprocess.run", side_effect=AssertionError):
            self.assertEqual(self.cli("prepare", *opts)[BUNDLED], "verified")
            self.assertEqual(env.read_text(), content)
            self.cli("verify", *opts)

    def test_offline_reuse_and_private_corruption(self):
        opts = ("--track", PUBLIC)
        with patch("runner.data.store.materialize", side_effect=self.fake_prepare) as build:
            self.cli("prepare", *opts)
            self.cli("prepare", *opts)
            build.assert_called_once()
        self.assertEqual(self.cli("status", *opts)[PUBLIC], "present")
        receipt = json.loads((self.root / "data-state" / f"{PUBLIC}.json").read_text())
        self.assertEqual(receipt["inventory"]["files"], 5)
        self.assertNotIn(str(self.root), json.dumps(receipt))
        (self.directory / "private/suite/payload").write_bytes(b"other")
        self.cli("verify", *opts, code=1)
        self.cli("prepare", *opts, code=1)

    def test_no_publish_on_missing_or_redirected_mount(self):
        def incomplete(*args):
            text = self.fake_prepare(*args)
            (self.directory / "private/image/payload").unlink()
            return text

        with patch("runner.data.store.materialize", side_effect=incomplete):
            self.cli("prepare", "--track", PUBLIC, code=1)
        self.assertFalse(self.env.exists())
        self.assertEqual(self.cli("status", "--track", PUBLIC)[PUBLIC], "partial")
        (self.directory / "data/training/link").symlink_to(self.directory / "private/suite")
        with patch("runner.data.store.materialize", side_effect=self.fake_prepare):
            self.cli("prepare", "--track", PUBLIC, code=1)
        self.assertFalse(self.env.exists())

    def test_unmanaged_env_is_preserved(self):
        self.env.parent.mkdir()
        self.env.write_text("existing")
        with patch("subprocess.run", side_effect=AssertionError):
            self.cli("prepare", "--track", PUBLIC, code=1)
        self.assertEqual(self.env.read_text(), "existing")

    def test_access_and_capacity_guards(self):
        with patch("runner.data.store.materialize", side_effect=AssertionError):
            self.cli("prepare", "--track", GATED, code=1)
            self.cli("prepare", "--track", PUBLIC, "--min-free-gib", str(2**63), code=1)
            self.cli("prepare", "--track", PUBLIC, "--min-free-inodes", str(2**63), code=1)
            with patch.dict(os.environ, HF_TOKEN="test"):
                self.cli("prepare", "--track", "crystal-structure-generation", code=1)
        self.assertFalse(self.directory.exists())

    def test_failed_track_does_not_stop_batch(self):
        result = self.cli("prepare", "--track", GATED, "--track", BUNDLED, code=1)
        self.assertEqual(result, {GATED: "failed", BUNDLED: "prepared"})

    def test_invalid_development_bindings(self):
        compose = self.root / "compose.yaml"
        for volume in ("/external:/workspace/data/x:ro", "${TASK_PRIVATE_DIR}:/workspace/data/x:ro", "${TASK_DATA_DIR}/../x:/workspace/data/x:ro",
                       "${TASK_DATA_DIR}/x:/workspace/data/x:rw", "${TASK_DATA_DIR}/x:/outside:ro"):
            compose.write_text(json.dumps({"services": {"main": {"volumes": [volume]}}}))
            with self.assertRaises(ValueError):
                list(bindings(compose, True))

    def test_all_shell_recipes_handoff_with_stub_docker(self):
        docker = self.root / "docker"
        docker.write_text("#!/bin/sh\nexit 0\n")
        docker.chmod(0o700)
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", DOCKER=str(docker),
                   EVAL_ROOT=str(self.root), PDE_FULL_VIEWS="1")
        for task in sorted(TASKS.glob("*/task.toml")):
            name = task.parent.name
            with self.subTest(track=name):
                directory = self.root / "data" / name
                subprocess.run(["bash", str(RUNNER / "prepare.sh"), name, str(directory)],
                               env=env, check=True, capture_output=True)
                output = (self.root / "envs" / f"{name}.env").read_text()
                variables = dict(line.split("=", 1) for line in output.splitlines())
                self.assertEqual(set(variables), {DATA, PRIVATE})
                for value in variables.values():
                    self.assertTrue(Path(value).resolve().is_relative_to(directory))
                if name == "pde-surrogate":
                    self.assertEqual(variables[PRIVATE], str(directory / "verifier-upstream"))

    def test_real_shell_arguments_without_docker(self):
        fake = self.root / "fake-docker"
        fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$EVAL_ROOT/argv"\n')
        fake.chmod(0o700)
        for task, expected in (("probabilistic-global-weather", ["huggingface_hub>=1.0,<2"]),
                               ("pde-surrogate", ["--pools", "--manifest"])):
            log = self.root / "argv"
            log.write_text("")
            subprocess.run(["bash", str(RUNNER / "prepare.sh"), task, str(self.root / task)],
                           env=dict(os.environ, EVAL_ROOT=str(self.root), DOCKER=str(fake), PDE_FULL_VIEWS="1"),
                           check=True, capture_output=True)
            command = log.read_text().split("\n-c\n")[1].split("\n--\n")[0]
            for item in expected:
                self.assertIn(item, shlex.split(command))
