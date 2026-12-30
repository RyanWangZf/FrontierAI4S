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

## Profiles

| `--profile` | Build | Default export |
| --- | --- | --- |
| `docker-amd64` (default) | Original Dockerfile on an AMD64-capable builder | Docker archive |
| `docker-arm64-to-amd64` | Explicit BuildKit QEMU mounts on an ARM64 Linux builder | Docker archive |
| `enroot-amd64` | Same build as `docker-amd64` | Enroot SquashFS |

Use the same profile and output directory throughout. Override the export format
on both export and verify with `--format docker` or `--format enroot`.
For example, on an ARM64 builder with Enroot installed:

```sh
images() {
    python -m runner.images "$1" --track surface-code-decoding \
        --profile docker-arm64-to-amd64 --format enroot --output image-artifacts/cross
}
images plan && images build && images inspect && images export && images verify
```

A custom profile can be supplied as `--profile example.json`. Copy a built-in JSON
file to tune it. For example, this profile changes a declared Compose build argument:

```json
{
  "platform": "linux/amd64",
  "export": "docker",
  "build_args": {
    "tokamak-magnetic-control": {"TORCH_CUDA_INDEX": "cu128"}
  }
}
```

Check compatibility with the task and driver before overriding defaults. Custom
profiles can request linux/arm64 for native builds if the task's base images and
dependencies support it. The supplied profiles all target linux/amd64. Tags are
local and include the task version, target architecture and emulation mode.
Building a different recipe under the same tag replaces that tag. Export the
previous image first if you need both. Keep credentials out of profiles and build
arguments. Resolved arguments appear in the plan and manifests.

## Discovery and emulation

Each task supplies `task.toml` and `environment/docker-compose.yaml`. The planner reads
`services.main.build`, including relative context, Dockerfile, target and build args.
It accepts literal arguments and the defaults in `${VAR:-default}`, without sourcing
a user environment or resolving volume variables. Other build options fail closed.
A new task following these conventions needs no central registration.

The optional ARM64 profile wraps shell-form RUN instructions in a temporary
Dockerfile, preserving BuildKit mount flags and Dockerfile-specific ignore rules.
A digest-pinned BuildKit image provides its recursive x86-64 emulator only during RUN.
No privileged host registration is needed. The profile supplies a guest address
offset for address-sensitive programs, download timeouts, a uv download concurrency
limit and a list of tasks needing Bash. These settings apply to the build shell.
They are specific to the tested builder and may need tuning. Try a native builder
if a base image, compiler or CPU feature is incompatible. This adapter targets the
current task syntax. It rejects custom SHELL, heredocs, numeric stage references and
exec-form RUN. It assumes /bin/sh unless the task is in bash_tracks.

## Artifacts and transfer

Use `--output DIR` (default `image-artifacts`) outside task build contexts.
A successful build writes `TRACK.docker.json` with the local image ID and recipe.
Inspect compares the local tag, platform and plan against that record. Export checks
the tag before and after writing. Docker uses `docker image save`. Enroot uses
`enroot import` from the same local Docker daemon and requires a compatible Enroot
installation. Allow disk space for the local image, conversion and archive.

Copy the content-addressed .tar or .sqsh file and its `TRACK.tar.json` or
`TRACK.sqsh.json` manifest together. Verify on the receiving machine with the
same checkout and profile. Verification compares the plan, size and SHA-256
against the trusted manifest. Use `docker image load -i FILE.tar` for Docker or
a compatible Enroot runtime for .sqsh. Older archives remain until removed by the
operator. Failed exports leave the previous manifest intact.

Recipe hashes cover the original and effective Dockerfile and the applicable
ignore file. They do not cover every COPY input or pin mutable upstream tags.
Rebuild after changing task contents. Archive integrity does not prove runtime
compatibility. Check the interpreter, PATH, task entrypoint and GPU visibility on
the destination before relying on an image.

Run the offline suite with `python -m unittest runner.images.test_images`.
