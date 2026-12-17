# Slurm GPU requests for trusted host agents

A host agent with Python 3 and existing SSH access can submit a reviewed Bash
script to one compute node. This CLI runs independently of Harbor. It does
not expose cluster access to task containers or add Slurm usage to the
Docker runner's cost budget. Use scheduler quotas for untrusted callers.
A user with shell access can bypass a client-side limit.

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
runner/slurm.py start-campaign scale --max-gpus 64
# Set RUN_ID to the unique id returned in the JSON response.
runner/slurm.py status --campaign "$RUN_ID"
runner/slurm.py submit trial train.sh --gpus 8 --campaign "$RUN_ID"
runner/slurm.py end-campaign "$RUN_ID"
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

## Use

```bash
runner/slurm.py status
runner/slurm.py plan smoke runner/examples/gpu-smoke.sh --minutes 5
runner/slurm.py submit smoke runner/examples/gpu-smoke.sh --minutes 5
runner/slurm.py submit training train.sh --gpus 8 --minutes 230
```

Only submit transfers the script and starts srun. The default is one GPU
for 60 minutes. The maximum duration is 240 minutes. Stage dependencies
on shared storage separately. The launcher copies only the script, sets
the job working directory, and provides OUTPUT_DIR, TMPDIR, XDG_CACHE_HOME,
HF_HOME and TORCH_HOME inside it. Keep checkpoints there. For longer runs,
plan checkpointing before submission and resume only after confirming
the prior segment has ended.

Read JSON on stdout and check the exit code. Each request gets a unique
directory with run.sh, record.json, srun.log, stdout.log and stderr.log.
Status reconciles records across partitions and lists active requests and
the five most recently submitted finished jobs. Inspect record.json for
older jobs. The CLI never cancels jobs.

If an ID is missing, check status again before retrying. Accounting lag,
unknown GPU jobs, inconsistent allocations or failed scheduler queries
block admission. For verified unrelated jobs, list their exact IDs as
strings in the optional config array `external_job_ids` and remove them
after completion. For an srun rejection with no ID, inspect srun.log and
verify by unique job name in both squeue and sacct. Only after confirming
that no job was created, move the failed request directory outside the
ledger root to archive it. Never discard a live reservation.
