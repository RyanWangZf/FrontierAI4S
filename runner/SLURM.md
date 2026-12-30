# remote-slurm GPU requests for trusted host agents

The standalone CLI submits reviewed scripts from a trusted host. The experimental
[remote campaign backend](campaign/REMOTE.md) also exposes a trial-scoped subset
to CPU research containers. Use scheduler quotas for untrusted callers.
A user with shell access can bypass a client-side limit.

## Install the CLI

From the repository root, add the executable to a directory on PATH.

```bash
mkdir -p "$HOME/.local/bin"
ln -s "$PWD/runner/remote-slurm" "$HOME/.local/bin/remote-slurm"
remote-slurm --help
```

You can also invoke `runner/remote-slurm` directly from the checkout.

## Configure one shared budget

Put the following JSON in `~/.config/frontierai4s/slurm.json`, or pass
`--config FILE` before the subcommand. Replace the example values.
Keep site configuration outside Git.

```json
{
  "host": "cluster-alias",
  "root": "/shared/project/agent-experiments",
  "partition": "gpu",
  "account": "project",
  "gpus_per_node": 8,
  "max_gpus": 32,
  "max_nodes": 4
}
```

All processes sharing a budget must use the same limits, cluster account,
SSH user and dedicated shared root. Its parent must exist. The filesystem
must support cross-client file locking and be visible at the same path on
login and compute nodes. The login host needs Python 3.9+, Slurm client
tools and permission to keep a detached srun client alive after logout.
Verify the SSH host key before use. No SSH agent forwarding is needed.

Each pending or running request reserves its GPU count and one node.
Four requests for one GPU each exhaust a four-node limit. On eight-GPU
nodes, a 64-GPU experiment requires permission for at least eight nodes
and a corresponding change to both caps. Always respect site limits.

## Approve one scaling campaign

Keep the default configuration unchanged. After obtaining site authorization,
a trusted operator can open one run per shared root from a terminal.

```bash
remote-slurm start-campaign scale --max-gpus 64
# Set RUN_ID to the unique id returned in the JSON response.
remote-slurm status --campaign "$RUN_ID"
remote-slurm submit trial train.sh --gpus 8 --campaign "$RUN_ID"
remote-slurm end-campaign "$RUN_ID"
```

The node cap rounds the requested GPU limit up to whole nodes using
gpus_per_node. Raising either default requires the operator to type the
campaign name at the displayed prompt. Noninteractive requests to increase
limits fail. This prompt prevents accidental increases. It cannot authenticate
a human against a caller with shell access.

Pass the returned ID to every worker in this run. All jobs still share
the same ledger, including requests outside the campaign. Plain commands
use the default caps. A second campaign cannot stack limits. The approval
persists across worker restarts until explicitly ended. Call end-campaign
from the campaign orchestrator's cleanup step, including on early termination.
Closing prevents new requests with that ID and leaves existing jobs counted
until they finish. Reopening the same name creates a new ID and requires
fresh confirmation for higher limits.

## Sync and submit

Install rsync 3.2.7 or later on both hosts. Run from a dedicated code
directory. The CLI refuses to sync the home directory or filesystem root.
Set `local_workspace` in the external config or use `--workspace DIR` to
override the current directory. Script paths are relative to that directory.
The remote location is derived from the configured root and a stable hash
of the resolved local path. Set `workspace_id` in the config or pass
`--workspace-id NAME` to select a different persistent directory. Use
distinct IDs for independent agents sharing a checkout.

```bash
remote-slurm status
remote-slurm plan smoke gpu-smoke.sh --workspace runner/examples --minutes 5
remote-slurm submit smoke gpu-smoke.sh --workspace runner/examples --minutes 5
```

`plan` checks admission without uploading files or launching work. `submit`
first runs incremental sync, then requests one node. A failed sync or a
missing, ignored or stale entry script prevents submission. Use `sync` once
and `--no-sync` for a sweep over a fixed version. With `--no-sync` the
script itself also comes from the remote workspace. The examples below
assume the CLI is on PATH and the current directory contains train.sh.

```bash
remote-slurm sync
remote-slurm submit --no-sync --gpus 8 lr1 train.sh 0.001
remote-slurm submit --no-sync --gpus 8 lr2 train.sh 0.0001
remote-slurm logs 12345 --stream stderr
remote-slurm pull results/metrics.json
remote-slurm pull metrics.json --job 12345 --dest trial-metrics.json
```

Only the submitted Bash entry script is copied into the job record.
The compute process starts in the persistent remote workspace, so relative
paths such as `python train.py --config configs/train.yaml` work unchanged.
Later syncs can change imports and configs for queued or running jobs.
Use a new workspace ID before editing shared dependencies for another run.
Sync never deletes remote files. Removed or newly ignored files can remain
on the cluster. Use a fresh ID when a clean directory is needed.

### Transfer limits

Sync checks file contents and only transfers changes. The default per-file
limit is 8 MiB (`max_file_bytes`). Larger files are skipped. The selected
code tree must fit within 64 MiB (`max_workspace_bytes`) before transfer.
Both settings take positive byte counts in the external config. The entry
script limit is 1 MiB. Stage datasets, dependencies, weights and checkpoints
on the cluster separately. Keep credentials outside the workspace.

Default exclusions cover hidden files, symlinks, common secret files,
datasets, caches, virtual environments, outputs, logs and weight formats.
Add rsync exclusion patterns to `.frontierignore` at the workspace root.
Blank lines and comments are allowed. Include rules and negation are
unsupported. Git ignore rules are independent.

```text
# Keep site-specific files and generated artifacts local
/private/
*.local.yaml
scratch/
```

`logs` reads the last 64 KiB of stdout, stderr or the srun log.
`pull` downloads one file under the workspace, or under the job's OUTPUT_DIR
with `--job`. The same per-file limit applies. Existing local files are
never overwritten. No automatic downloads run on completion.

### Job lifetime

The default is one GPU for 60 minutes. The maximum is 240 minutes.
OUTPUT_DIR, TMPDIR, XDG_CACHE_HOME, HF_HOME and TORCH_HOME point to private
per-job directories. Write independent outputs there or choose distinct
relative paths under results/. The agent owns checkpointing, checking
that a prior segment ended and submitting any continuation. The CLI
never automatically retries or resumes training.

Read JSON on stdout and check the exit code. Each request gets a unique
directory with run.sh, record.json, srun.log, stdout.log and stderr.log.
Status reconciles records across partitions and lists active requests and
the five most recently submitted finished jobs. Inspect record.json for
older jobs. Only the [trial CLI](campaign/REMOTE.md) can request cancellation,
and only for a pending research job in its own trial and campaign.

Use the same options for `plan` and `submit`. Set per-node host memory with
`--mem 128G`, or omit it to keep the site default. For sites configured with
`batch` or `batch_short`, compare `cluster.partitions` in the status response
and choose `--partition batch` or `--partition batch_short`. The corresponding
time limits are 240 and 120 minutes. The runner preserves the configured
partition when you omit the option.

If an ID is missing, check status again before retrying. Accounting lag,
unknown GPU jobs, inconsistent allocations or failed scheduler queries
block admission. For verified unrelated jobs, list their exact IDs as
strings in the optional config array `external_job_ids` and remove them
after completion. For an srun rejection with no ID, inspect srun.log and
verify by unique job name in both squeue and sacct. Only after confirming
that no job was created, move the failed request directory outside the
ledger root to archive it. Never discard a live reservation.
