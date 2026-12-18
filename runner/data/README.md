# Portable task data

Prepare one shared dataset per track before launching trials. The CLI uses the
existing runner recipes and reads both Compose files to distinguish development
inputs from verifier and grader inputs. It does not launch an agent or schedule jobs.

## Quick start

Use Python 3.11+ with PyYAML 6 (`python -m pip install 'PyYAML>=6,<7'`) from the
repository root. Planning needs only the checkout. Start with the bundled
simulator to exercise the runner handoff without Docker or downloads.

```sh
python -m runner.data plan --all
export EVAL_ROOT="$HOME/eval-data"
python -m runner.data prepare --track tokamak-magnetic-control
python -m runner.data status --all
python -m runner.data verify --track tokamak-magnetic-control
```

Choose a private persistent directory with a simple path. Keep it outside task
build contexts and version control. You can pass `--root DIR` instead of setting
`EVAL_ROOT`. Use the same root when running trials with the [runner](../README.md).
This command manages the default envs directory under that root. Unset any
`ENVS_DIR` or `DATA_ENV_FILE` overrides when consuming these files.

All other tasks use [prepare.sh](../prepare.sh) and may require substantial network
transfer, Docker storage, free files, CPU time and temporary space. Use a trusted
checkout and follow each task's materialization guide. The runner's `DOCKER` and
`PREPARE_IMAGE` settings apply. Set `DOCKER=docker` for direct Docker access.
Some task scripts also invoke Docker directly. Data preparation is independent
of how you build or deploy the development images.

## Select and check a batch

Repeat `--track` or select `--all` explicitly. Planning returns the task version,
recipe fingerprint, access notes, guide and role-specific read-only inputs.
The paths are relative to the indicated root in the task environment file.
Use the plan to check access terms and storage before preparing a batch.

```sh
python -m runner.data plan --track fruit-fly-neuron-reconstruction
python -m runner.data prepare --track fruit-fly-neuron-reconstruction \
    --track tokamak-magnetic-control --min-free-gib 40 --min-free-inodes 5000
```

The example thresholds are operator-selected minimum **available** space before
each new recipe starts. They default to zero and do not estimate peak usage,
reserve space or measure user quotas. Check system quotas separately. Tracks
run sequentially. A failure is reported on stderr and in the JSON result.
Other selected tracks continue. A failed batch exits nonzero.

Full preparation includes the evaluation inputs. Where the plan lists controlled
access, obtain approval first and supply `HF_TOKEN` through the operator environment.
The check only tests presence. Authorization is checked by the provider.
The CLI omits that variable for public recipes and never writes it to a receipt.
For crystal structure generation, read the scorer asset license terms first.
Use `--acknowledge-hull-license-review` only after completing the review.
For PDE, the CLI also runs the upstream pool and held-out steps documented by
the task. The standalone shell command retains its release-only default.

## Reuse and recovery

Under the selected root, each track has three outputs.

| Output | Purpose |
| --- | --- |
| `data/TRACK/` | Task-specific downloads, intermediate files and prepared views |
| `data-state/TRACK.json` | Operator receipt with relative roots, plan, counts and aggregate SHA-256 |
| `envs/TRACK.env` | Runner handoff with TASK_DATA_DIR and TASK_PRIVATE_DIR |

Keep the root private. Some tasks deliberately share a parent directory for
development and evaluation. Bind only the individual paths declared by each
service, never the entire parent or the receipts into the agent. Scratch mounts
and named volumes are managed at runtime.

- `status` checks metadata and mount presence without reading the complete payload.
  It reports missing, partial, present or failed. Use `verify` for integrity.
- `verify` rehashes the mounted files offline, including verifier and grader data.
  This may take substantial time. The local digest detects changes since preparation.
  Upstream provenance checks remain the responsibility of each pinned task recipe.
  The recipe fingerprint covers the runner preparation script, preparation Dockerfile
  and top-level data scripts and pins. It does not capture every transitive input.
- `prepare` takes a per-track lock. It checks existing receipts before reusing
  data and restores a missing environment file after successful verification.
  A new environment file is published atomically only after preparation and
  inventory succeed. A failed later check does not remove a previously published
  file. Do not launch a track after a verification error.
- Rerun a partial track with the same command. Download continuation depends on
  the underlying recipe. If the installer requires an empty directory, the recipe
  changed, or the data are corrupt, choose a fresh root. The CLI never deletes
  an old dataset or adopts an unmanaged environment file.

Use a local filesystem or shared filesystem supporting advisory locks and atomic
rename. Avoid concurrent writes by other tools. Symlinks in prepared views are
rejected. Run offline tests with `python -m unittest runner.data.test_data`.
