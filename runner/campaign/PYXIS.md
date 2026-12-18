# Native Pyxis research steps

Select `"backend": "pyxis"` in the [Slurm site file](SLURM.md). Docker remains
the default. The controller submits one host worker per allocation. The worker
uses an overlapping `srun` step **inside that same allocation** for the container.
This keeps admission, job accounting, the four-hour clock, checkpoint validation
and cross-node restart on the existing controller. No Docker socket is mounted.

## Image and data

Add these fields to the site file, replacing the example path and checksum.

```json
{
  "backend": "pyxis",
  "pyxis": {
    "surface-code-decoding": {
      "image": "/absolute/shared/path/task.sqsh",
      "sha256": "replace-with-the-64-character-lowercase-sha256"
    }
  }
}
```

Use a reviewed Linux image for the compute node architecture. A prebuilt
SquashFS file avoids extracting registry layers on shared storage. On a
compatible build machine with Docker and Enroot, build from the existing
task Dockerfile with the task root as the context. For example:

```bash
docker build --platform linux/amd64 -t frontier-qec:dev \
  -f tasks/surface-code-decoding/environment/Dockerfile tasks/surface-code-decoding
enroot import -o task.sqsh dockerd://frontier-qec:dev
sha256sum task.sqsh
```

Transfer just the resulting image to shared storage and keep its checksum in
the site file. Alternatively use a site-supported digest-pinned registry URI
such as `registry#org/task@sha256:…`. A local Docker tag alone is insufficient.
Images need Bash, Python, the CUDA driver hooks and the task dependencies.

## Two-allocation diagnostic

This command **submits** two short, sequential single-H100 jobs, each limited
to eight minutes. Use a fresh private shared root and a site file without
data mounts for this task. No provider credentials or task dataset are needed.
The diagnostic bypasses the image entrypoint and requires only Python 3.11+,
NumPy, Bash and CUDA in the image. Keep the runner and the repository's
surface-code baseline available on the shared filesystem.

```bash
python3 runner/slurm_campaign.py smoke --site "$SITE" --root "$SMOKE_ROOT" \
  --run pyxis-smoke-surface-code-decoding
```

A fixture emits Claude-compatible usage and a synthetic transcript. The first
job creates 32 validation shots and a workspace marker. An accelerated drain
exercises the real supervisor and session checkpoint. Only after Slurm confirms
completion does the next allocation restore the transcript, check the prior job
and marker, publish diagnostic predictions and call the original
`qecbench.scoring.score` with subset validation. The expected cumulative mock
costs are $0.48 and $0.96 against a $1 limit with a $0.95 stop threshold.
Check the two job IDs, `slurm/start-N.json`, `slurm/finish-N.json`, segment
`trial.log`, `agent/smoke.json` and `budget.json` under the results directory.
These are diagnostic artifacts. They provide no benchmark score, live model
billing evidence or full-duration timeout test.

## Research scope

For real research use the full task image, with an entrypoint compatible
with Pyxis. On first use the worker copies the image's /workspace into the
persistent workspace. Each segment reuses it and binds research separately.
Set the task's optional `mounts` map from container paths under /workspace/data
to absolute shared **development-only** files or directories. Match the
task's Compose layout explicitly. The worker binds these paths read-only.
Never include labels reserved for the verifier, host credentials or the
entire evaluation root. Use the normal campaign configuration and launch
commands with the same site file for preflight and submission.

This backend targets a single research container and API-key CLI sessions.
The worker watches publications on the shared workspace and also archives the package at segment boundaries. The official independent
verifier still requires its existing backend. Pyxis does not reproduce
Compose sidecars, Docker network policy or site-specific mount isolation.
Verify these controls before allowing a live autonomous agent. Only use
trusted images on an isolated site with restricted storage and provider egress.

## Cluster smoke result

On 2026-12-17 two single-H100 allocations on different nodes completed the
diagnostic in 20 and 15 seconds respectively. Each received 16 CPUs and
250000 MiB. The image was an existing Debian Python 3.12 SquashFS with
NumPy 2.0.0. The diagnostic mounted the repository's surface-code scorer.
It restored the mock session and workspace, validated all 32 synthetic shots
and stopped at $0.96 cumulative simulated spend. The live provider CLIs,
full task image, real data and independent verifier remain untested here.

On this cluster the host's Slurm GPU ID can differ from its visible NVML
index. The worker passes UUIDs to Enroot's NVIDIA hook with compute and
utility capabilities. The container checks visible device count and model
via the CUDA driver before invoking the supervisor.
