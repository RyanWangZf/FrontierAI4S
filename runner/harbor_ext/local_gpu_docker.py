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
        if not self._gpu_count:
            return paths
        path = Path(self._gpu_overlay_dir.name) / "docker-compose-gpus.yaml"
        path.write_text(gpu_overlay(self._environment_docker_compose_path, self._gpu_count,
                                    os.environ.get("HARBOR_GPU_DEVICE_IDS", "")))
        return paths + [path]
