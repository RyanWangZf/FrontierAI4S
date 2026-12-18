# Portable development images

Prepare the main development service for one task or a batch without launching a trial.
Run from the repository root with Python 3.11+ and PyYAML 6 (`python -m pip install 'PyYAML>=6,<7'`).
Planning and archive verification work offline without Docker. Building and inspecting
require Docker with BuildKit and access to the local image store. Builds execute task
Dockerfiles and may download large dependencies. Review the task and plan first.

## Quick start

```sh
python -m runner.images plan --all
python -m runner.images build --track tokamak-magnetic-control
python -m runner.images inspect --track tokamak-magnetic-control
python -m runner.images export --track tokamak-magnetic-control
python -m runner.images verify --track tokamak-magnetic-control
```

Use repeated `--track` flags or `--all` on any command. Builds run sequentially and
use Docker's layer cache. A failed track leaves successful records in place.
The command lists failed tracks and exits nonzero. Repeat just those tracks.
The tool does not push images, register them with Harbor, fetch benchmark data,
build private verifier services, or run agents. Existing runner defaults are unchanged.

## Build settings

The default profile uses Linux AMD64. Use the same profile and output directory
for every step. To override a declared Compose build argument, pass a file
such as the following with `--profile settings.json`.

```json
{
  "platform": "linux/amd64",
  "export": "docker",
  "build_args": {"tokamak-magnetic-control": {"TORCH_CUDA_INDEX": "cu128"}}
}
```

Use a builder that supports the requested platform. The planner reads the main
service's build context, original Dockerfile, target and argument defaults.
Runtime mounts and credentials are unnecessary. Keep secrets out of build
arguments because plans and manifests include their values.

## Transfer and verify

Copy the exported tar and its matching `TRACK.tar.json` manifest to the
destination. Run `python -m runner.images verify --track TRACK --output DIR`
with the same checkout and profile before using `docker image load -i FILE.tar`.
Verification checks the plan, file size and SHA-256 digest offline. It does
not authenticate the sender or fingerprint every file in the build context.
Rebuild after changing task sources. Export before reusing a tag for another build.
