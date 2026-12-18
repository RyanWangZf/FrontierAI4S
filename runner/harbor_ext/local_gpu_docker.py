"""Harbor's built-in Docker environment with GPU allocation on a local NVIDIA host.

Harbor 0.23's `docker` environment reports no GPU capability, so every task whose task.toml asks
for GPUs is refused, and `--extra-docker-compose` overlays are not applied to a separate verifier.
This subclass allocates the task's declared GPU count ([environment] gpus for the agent,
[verifier.environment] gpus for the verifier) to the `main` service of each environment.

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
import tempfile
from pathlib import Path

from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.docker.docker import DockerEnvironment


class LocalGpuDockerEnvironment(DockerEnvironment):
    @property
    def _is_verifier(self) -> bool:
        return "__verifier__" in str(getattr(self, "session_id", ""))

    async def start(self, force_build: bool):
        if self._is_verifier and os.environ.get("HARBOR_SKIP_VERIFIER") == "1":
            raise RuntimeError("verification deferred: HARBOR_SKIP_VERIFIER=1 (score the saved package "
                               "with the task's full verifier resources)")
        await super().start(force_build)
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
        n = self._effective_gpus
        # Replaying an archive needs only a file copy in the development
        # environment. Keep the independent verifier's declared GPU count.
        if os.environ.get("HARBOR_COPY_PACKAGE") and not self._is_verifier:
            n = min(n, 1)
        cap = os.environ.get("HARBOR_GPU_CAP")
        if cap:   # codex-eval: every session gets at most this many GPUs (1), whatever the task declares
            n = min(n, int(cap))
        if n <= 0:
            return paths
        pool = [x for x in os.environ.get("HARBOR_GPU_DEVICE_IDS", "").split(",") if x.strip()]
        if pool and len(pool) < n:
            raise RuntimeError(f"task needs {n} GPU(s); HARBOR_GPU_DEVICE_IDS lists {len(pool)}")
        device = {"driver": "nvidia", "capabilities": ["gpu"]}
        device.update({"device_ids": pool[:n]} if pool else {"count": n})
        overlay = {"services": {"main": {"deploy": {"resources": {"reservations": {"devices": [device]}}}}}}
        # Also list the device nodes explicitly. A `systemctl daemon-reload` anywhere on the host resets
        # the device rules of running containers that got their GPUs only through the reservation
        # ("Failed to initialize NVML: Unknown Error", EPERM on /dev/nvidia*); explicit device nodes
        # survive it (NVIDIA container toolkit troubleshooting). Indices only: UUID pools are skipped.
        indices = pool[:n] if pool else [str(i) for i in range(n)]
        if all(i.isdigit() for i in indices):
            # Host paths, resolved by dockerd (this process runs in the runner container without GPUs).
            nodes = [f"/dev/nvidia{i}" for i in indices] + ["/dev/nvidiactl", "/dev/nvidia-uvm",
                                                             "/dev/nvidia-uvm-tools"]
            overlay["services"]["main"]["devices"] = [f"{d}:{d}" for d in nodes]
        path = Path(self._gpu_overlay_dir.name) / "docker-compose-gpus.json"
        path.write_text(json.dumps(overlay))
        return paths + [path]
