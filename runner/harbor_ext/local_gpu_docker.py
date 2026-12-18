"""Harbor's built-in Docker environment with GPU allocation on a local NVIDIA host.

Harbor 0.23's `docker` environment reports no GPU capability, so every task whose task.toml asks
for GPUs is refused, and `--extra-docker-compose` overlays are not applied to a separate verifier.
The compute profile overrides task defaults. GPU-enabled sidecars share the selected devices.
    HARBOR_GPU_COUNT=1              allocation size for this run
    HARBOR_GPU_TYPE=H100            required GPU model in the task container

    --env harbor_ext.local_gpu_docker:LocalGpuDockerEnvironment
    HARBOR_GPU_DEVICE_IDS=0,1,2,3   optional pool; the first N ids are used. Unset: the first N GPUs.
    HARBOR_GPU_CAP=1                agent-eval sessions: at most this many GPUs per environment.
    HARBOR_BUILD_NETWORK=host       build the task images with this network (for a host whose default
                                    Docker bridge has no outbound access during RUN steps).
    HARBOR_SKIP_VERIFIER=1          do not start the separate verifier environment (the trial records
                                    an error after the agent artifacts are collected); the saved
                                    package is scored later with the task's full verifier resources.
"""
import json
import os
import re
import tempfile
from pathlib import Path

from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.docker.docker import DockerEnvironment

from harbor_ext.gpu_overlay import gpu_overlay


class LocalGpuDockerEnvironment(DockerEnvironment):
    def _resource_value(self, resource):
        # Harbor 0.23 uses this for both Compose interpolation and limits.
        # Missing allocation data must not reinstate legacy task limits.
        key = {"cpu": "HARBOR_SLURM_CPUS", "memory": "HARBOR_SLURM_MEMORY_MB"}[resource]
        if key in os.environ:
            return int(os.environ[key]) or None
        return super()._resource_value(resource)

    @property
    def _gpu_count(self):
        count = int(os.environ.get("HARBOR_GPU_COUNT") or self._effective_gpus)
        if os.environ.get("HARBOR_COPY_PACKAGE") and not self._is_verifier:
            count = min(count, 1)
        if os.environ.get("HARBOR_GPU_CAP"):
            count = min(count, int(os.environ["HARBOR_GPU_CAP"]))
        if count < 0:
            raise ValueError("negative GPU count")
        return count

    @property
    def _is_verifier(self) -> bool:
        return "__verifier__" in str(getattr(self, "session_id", ""))

    async def start(self, force_build: bool):
        if self._is_verifier and os.environ.get("HARBOR_SKIP_VERIFIER") == "1":
            raise RuntimeError("verification deferred: HARBOR_SKIP_VERIFIER=1 (score the saved package "
                               "with the task's full verifier resources)")
        await super().start(force_build)
        sku = os.environ.get("HARBOR_GPU_TYPE")
        if sku and self._gpu_count:
            result = await self.exec(command="nvidia-smi --query-gpu=name --format=csv,noheader",
                                     timeout_sec=30, user="root")
            names = (result.stdout or "").strip().splitlines()
            if (result.return_code or len(names) != self._gpu_count
                    or any(not re.search(r"\b" + re.escape(sku) + r"\b", n, re.I) for n in names)):
                raise RuntimeError(f"expected {self._gpu_count} x {sku} in task container, found {names}")
        if os.environ.get("FRONTIER_SUBMIT_SOCKET_DIR") and not self._is_verifier:
            # Start before the model sees its task. No agent prompt, tool call,
            # or changes to the task's publication helper are needed.
            result = await self.exec(command=(
                "mkdir -p /logs/agent; ready=$(mktemp /tmp/frontier-watch.XXXXXXXX); "
                "rm -f \"$ready\"; "
                "nohup python3 /opt/frontier-submission.py watch /workspace/submission "
                "\"$ready\" </dev/null >/logs/agent/submission-watcher.log 2>&1 & pid=$!; "
                "for i in $(seq 1 100); do "
                "if [ -f \"$ready\" ]; then rm -f \"$ready\"; exit 0; fi; "
                "kill -0 \"$pid\" 2>/dev/null || break; sleep 0.1; done; "
                "cat /logs/agent/submission-watcher.log >&2; exit 1"
            ), timeout_sec=20, user="root")
            if result.return_code != 0:
                raise RuntimeError("submission watcher failed to start: " + (result.stderr or ""))

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return super().capabilities.model_copy(update={"gpus": True})

    @property
    def _docker_compose_paths(self) -> list[Path]:
        paths = list(super()._docker_compose_paths)
        if getattr(self, "_gpu_overlay_dir", None) is None:
            self._gpu_overlay_dir = tempfile.TemporaryDirectory()
        network = os.environ.get("HARBOR_BUILD_NETWORK")
        if network:
            path = Path(self._gpu_overlay_dir.name) / "docker-compose-build-network.json"
            path.write_text(json.dumps({"services": {"main": {"build": {"network": network}}}}))
            paths.append(path)
        submit_dir = os.environ.get("FRONTIER_SUBMIT_SOCKET_DIR")
        if submit_dir and not self._is_verifier:
            path = Path(self._gpu_overlay_dir.name) / "docker-compose-submission.json"
            client = Path(__file__).resolve().parents[1] / "submission.py"
            path.write_text(json.dumps({"services": {"main": {"volumes": [
                {"type": "bind", "source": submit_dir, "target": "/run/frontier-submit", "read_only": True,
                 "bind": {"create_host_path": False}},
                {"type": "bind", "source": str(client), "target": "/opt/frontier-submission.py",
                 "read_only": True, "bind": {"create_host_path": False}},
            ]}}}))
            paths.append(path)
        state = os.environ.get("FRONTIER_STATE_DIR")
        if state and not self._is_verifier:
            # A Docker volume seeds the empty bind directory from the task image
            # on first use. Subsequent nodes see the same nonempty Lustre tree.
            path = Path(self._gpu_overlay_dir.name) / "docker-compose-continuation.json"
            workspace = {"driver": "local", "driver_opts": {
                "type": "none", "o": "bind", "device": str(Path(state) / "workspace")}}
            mounts = [{"type": "volume", "source": "frontier_workspace", "target": "/workspace"},
                      {"type": "bind", "source": str(Path(state) / "sessions"),
                       "target": "/run/frontier-session", "bind": {"create_host_path": False}}]
            path.write_text(json.dumps({"volumes": {"frontier_workspace": workspace},
                                        "services": {"main": {"volumes": mounts}}}))
            paths.append(path)
        if not self._gpu_count:
            return paths
        path = Path(self._gpu_overlay_dir.name) / "docker-compose-gpus.yaml"
        path.write_text(gpu_overlay(self._environment_docker_compose_path, self._gpu_count,
                                    os.environ.get("HARBOR_GPU_DEVICE_IDS", "")))
        return paths + [path]
