"""Offline tests. Run python -m unittest runner.images.test_images."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from runner.images import __main__ as cli
from runner.images.recipe import EMU, emulate, profile, recipe


class Recipes(unittest.TestCase):
    def test_real_tasks(self):
        names = {p.parent.name for p in (cli.REPO / "tasks").glob("*/task.toml")}
        self.assertGreaterEqual(len(names), 20)
        for name in names:
            with self.subTest(track=name):
                native, raw = recipe(cli.REPO, name, profile("docker-amd64"))
                self.assertEqual(raw, (cli.REPO / native["dockerfile"]).read_bytes())
                self.assertEqual(native, recipe(cli.REPO, name, profile("enroot-amd64"))[0])
                cross, wrapped = recipe(cli.REPO, name, profile("docker-arm64-to-amd64"))
                self.assertNotEqual(cross["recipe_sha256"], native["dockerfile_sha256"])
                self.assertNotIn(str(cli.REPO), json.dumps(cross))
                self.assertIn(EMU.encode(), wrapped)
        spec, _ = recipe(cli.REPO, "tokamak-magnetic-control", profile("docker-amd64"))
        self.assertEqual(spec["target"], "development")
        self.assertEqual(spec["context"], "tasks/tokamak-magnetic-control")
        self.assertEqual(spec["build_args"], {"TORCH_CUDA_INDEX": "cu126"})
        spec, _ = recipe(cli.REPO, "atomistic-materials", profile("docker-amd64"))
        self.assertEqual(spec["context"], "tasks/atomistic-materials/environment")

    def test_profile_overrides_only_declared_arguments(self):
        config = profile("docker-amd64")
        task = "tokamak-magnetic-control"
        config["build_args"] = {task: {"TORCH_CUDA_INDEX": "cu128"}}
        spec, _ = recipe(cli.REPO, task, config)
        self.assertEqual(spec["build_args"], {"TORCH_CUDA_INDEX": "cu128"})
        config["build_args"][task]["UNKNOWN"] = "bad"
        with self.assertRaises(ValueError):
            recipe(cli.REPO, task, config)

    def test_emulated_mounts_and_continuations(self):
        em = profile("docker-arm64-to-amd64")["emulation"]
        raw = 'ARG BASE\nFROM ${BASE}\nRUN --mount=type=cache,target=/tmp echo "hi" && \\\n    pwd\nCMD ["bash"]'
        rendered = emulate(raw, "fluid-flow-control", em)
        self.assertTrue(rendered.startswith("ARG BASE\nFROM --platform="))
        run, = [line for line in rendered.splitlines() if "QEMU_GUEST_BASE" in line]
        self.assertTrue(run.startswith("RUN --mount=type=cache,target=/tmp --mount="))
        argv = json.loads(run[run.index("["):])
        self.assertEqual(argv[:3], [EMU, "/bin/bash", "-c"])
        self.assertIn('echo "hi" &&', argv[-1])
        self.assertTrue(argv[-1].endswith("pwd"))
        for unsupported in ('RUN ["true"]', 'SHELL ["sh"]', "COPY --from=0 /x /x", "RUN <<EOF"):
            with self.assertRaises(ValueError):
                emulate("FROM base\n" + unsupported, "probe", em)


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.out = self.repo / "out"
        self.env = self.repo / "tasks/probe/environment"
        self.env.mkdir(parents=True)
        (self.env.parent / "task.toml").write_text('[task]\nversion="1"')
        (self.env / "docker-compose.yaml").write_text("services: {main: {build: .}}")
        (self.env / "Dockerfile").write_text("FROM base\nRUN true\n")
        (self.env / "Dockerfile.dockerignore").write_text("omit\n")
        self.spec, self.rendered = recipe(self.repo, "probe", profile("docker-arm64-to-amd64"))
        self.image = {"Os": "linux", "Architecture": "amd64", "Id": "sha256:abc"}
        for method, func in (("check_output", lambda cmd: json.dumps([self.image])), ("run", self.run_cmd)):
            mock = patch.object(subprocess, method, side_effect=func)
            mock.start()
            self.addCleanup(mock.stop)

    def run_cmd(self, cmd, **kwargs):
        self.assertTrue(kwargs["check"])
        if cmd[:2] == ["docker", "build"]:
            file = Path(cmd[cmd.index("-f") + 1])
            self.assertEqual(file.read_bytes(), self.rendered)
            self.assertEqual(file.with_name("Dockerfile.dockerignore").read_text(), "omit\n")
            Path(cmd[cmd.index("--iidfile") + 1]).write_text(self.image["Id"])
        elif cmd[:3] == ["docker", "image", "save"]:
            Path(cmd[4]).write_bytes(b"archive")
        else:
            self.assertEqual(cmd[:3], ["enroot", "import", "-o"])
            self.assertEqual(cmd[-1], "dockerd://" + self.spec["tag"])
            Path(cmd[3]).write_bytes(b"hsqs-test")

    def step(self, action, fmt="docker"):
        cli.process(action, self.repo, self.spec, self.rendered, fmt, self.out)

    def test_roundtrip_and_tampering(self):
        self.step("build")
        self.step("inspect")
        for fmt, suffix in cli.SUFFIX.items():
            self.step("export", fmt)
            with patch.object(subprocess, "check_output", side_effect=AssertionError):
                self.step("verify", fmt)
            file, = self.out.glob("*." + suffix)
            file.write_bytes(b"x" * file.stat().st_size)
            with self.assertRaises(ValueError):
                self.step("verify", fmt)

    def test_wrong_arch_or_stale_tag(self):
        self.step("build")
        self.image["Id"] = "changed"
        with self.assertRaises(ValueError):
            self.step("export")
        self.image["Architecture"] = "arm64"
        with self.assertRaises(ValueError):
            self.step("build")
        self.assertFalse(list(self.out.glob("*.tar.json")))

    def test_failed_export_keeps_previous_manifest(self):
        self.step("build")
        self.step("export")
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "docker")):
            with self.assertRaises(subprocess.CalledProcessError):
                self.step("export")
        self.step("verify")

    def test_path_escape_and_invalid_profile(self):
        (self.env / "docker-compose.yaml").write_text("services: {main: {build: ../..}}")
        with self.assertRaises(ValueError):
            recipe(self.repo, "probe", profile("docker-amd64"))
        custom = self.repo / "custom.json"
        config = profile("docker-arm64-to-amd64")
        config["emulation"]["uv_timeout"] = "600 && echo injected"
        custom.write_text(json.dumps(config))
        with self.assertRaises(ValueError):
            profile(str(custom))

    def test_selection_and_batch_failure(self):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(["plan", "--track", "unknown"], self.repo)
            with patch.object(cli, "process", side_effect=[OSError("failed"), None]) as run:
                result = cli.main(["build", "--track", "fluid-flow-control", "--track", "pde-surrogate"])
            self.assertEqual(run.call_count, 2)
            self.assertEqual(result, 1)
