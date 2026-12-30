# Local agents with on-demand remote GPUs

For the next 80-run study use the [shared $200 research budget](ELASTIC.md).

This experimental branch combines the local campaign runner with the
[remote-slurm CLI](../SLURM.md). Select `compute.backend = "remote-slurm"`
in a campaign copy. Omitting the backend keeps the fixed local GPU workflow.

## What runs where

The local Harbor research container uses two CPUs, 4 GiB of RAM and no GPU.
It receives the original task instructions plus a [short command guide](remote_prompt.md).
The public task environment is mounted read-only at `/workspace/starter`.
The agent writes experiments under `/workspace/research` and publishes
replayable submissions under `/workspace/submission`. Regular automatic
submission capture, inference metering and the original deferred verifier
are retained. Scoring still needs a separately prepared GPU host.

The agent calls a limited CLI over a per-trial Unix socket. Only the host
has SSH access. The host fixes the configuration, workspace, campaign ID
and limits. The container cannot start or end campaigns, select other
workspaces, see other trials' job records or choose host output paths.
Every trial gets a unique remote directory. Sync updates shared code within
a trial, so use separate subdirectories for concurrent code revisions.

The trial CLI exposes queue hints through `remote-slurm status`. The histogram
`cluster.free_nodes_by_available_gpus` counts idle and mixed nodes by exact
free GPU count in the configured partition. It cannot predict CPU, memory or
priority eligibility. Missing telemetry is null. Pending entries include
`reason`, `pending_minutes` and `estimated_wait_minutes`.

For sites configured with either batch partition, `cluster.partitions` reports
`batch` and `batch_short`. Each has `max_minutes`, GPU and host RAM summaries
and a `queue` object with visible pending and running job counts and a breakdown
of pending reasons. A failed queue query yields null. A job listed in multiple
partitions counts once in each. These partitions can share physical nodes.

The agent can pass `--partition batch` (240 minutes maximum) or
`--partition batch_short` (120 minutes maximum) to both `plan` and `submit`.
Omitting the flag keeps the configured partition. GPU admission and cost
reservations span both queues. The runner never moves an existing job.

Both `plan` and `submit` accept optional per-node host memory such as
`--mem 128G`. Use a positive whole number with M, G or T. Omitting the
flag preserves the site's Slurm default, which can reserve an entire node's
RAM. `cluster.max_unallocated_ram_mib_by_available_gpus` reports the maximum
configured minus allocated memory in MiB on a single node per GPU bucket.
This measures scheduler capacity. It does not measure process RSS or GPU VRAM.
A successful plan checks runner limits and cannot guarantee placement.

An agent can request withdrawal of one pending research allocation with
`remote-slurm cancel JOB_ID`. The controller checks the trial and campaign and
filters by ID, user, name and pending state at Slurm. A receipt acknowledges
the request only. Check status for the final state and settled charges before
submitting replacement shards. The agent writes and coordinates the shards.

The host submits one node per request. A trusted compute worker resolves
the allocated GPU UUIDs and starts an overlapping Pyxis step within that
allocation. It checks CUDA device count and type before executing the script.
Only the research directory, job script, worker, output, cache, temporary
storage and optional development data are explicitly mounted. The image
must support Python 3, bash, CUDA and running without its entrypoint. Verify
site mount policies and egress restrictions before running autonomous agents.
Do not use images containing verifier data or credentials.

## Configure the host

Follow the [runner setup](../README.md#docker-setup) for Docker, Harbor and
the chosen local model CLI. Set an absolute persistent `EVAL_ROOT`.
Install rsync and configure SSH as in the remote-slurm guide. Use the same
external site file and shared admission root for all launchers. Add a
`tasks` object mapping each selected task to an operator-reviewed SquashFS
image and optionally a prepared development-only directory. Both are
absolute paths on the cluster. For example, extend the site JSON with

```json
{
  "tasks": {
    "surface-code-decoding": {
      "image": "/shared/images/surface-code.sqsh",
      "data": "/shared/development/surface-code"
    }
  }
}
```

The data directory is mounted read-only at `/workspace/data`. Neither the
image nor datasets are uploaded by the runner. The default site file is
the same as the standalone CLI. Set `REMOTE_SLURM_CONFIG` to select another
file. Never place machine-specific values in the campaign template.

## Try a single trial

[remote.json](remote.json) selects a one-GPU ceiling and a $1 inference
allowance for an initial trial. The `gpus` field selects verifier hardware.
The `max_gpus` field limits concurrent remote experiments, including queued
jobs, within the shared site limits. For higher tiers use a fresh campaign
name, obtain operator confirmation using the standalone `start-campaign`
command, and export its unique ID as `REMOTE_SLURM_CAMPAIGN` before launching.
Close the approval with `end-campaign` after the run. An agent cannot grant
itself this exception.

```bash
cfg=runner/campaign/remote.json
trial=remote-smoke-neon-surface-code-decoding
python3 runner/campaign plan --config "$cfg"
python3 runner/campaign check --config "$cfg" --run "$trial"
# The next command can spend API budget and allocate GPUs.
python3 runner/campaign run --config "$cfg" --run "$trial"
python3 runner/campaign status --config "$cfg" --run "$trial" --refresh
```

`plan` is offline. `check` verifies the local model setup, Docker runner
image, remote task paths and admission status without submitting a job.
The existing [batch commands](README.md) accept the same configuration
after filling in the other providers. Neither path preallocates a GPU.

The model decides when to submit jobs and when to resume from checkpoints.
Each job can run for up to four hours. The agent decides whether to withdraw
a pending request and how to split work across new jobs. Remote jobs continue after the agent exits. With
`remote.json` only, the API
budget and remote GPU costs are independent. See `budget.json` for inference
and `remote-usage.json` in the same trial results directory for GPU usage.
GPU-hours use completed allocation rows from sacct (elapsed seconds times
allocated GPUs). Job steps are excluded. If `usage_complete` is false,
the numbers are partial. Refresh after outstanding jobs finish and accounting
catches up. Keep the same site registry for reporting.

## One Astra trial with a shared budget

Use the host Codex CLI (tested with 0.174.0) and an existing login. This
experimental entry point runs one read-only, shell-disabled model turn at a
time, separately from the four-agent Harbor benchmark. Set REMOTE_SLURM_CONFIG
to the trusted site JSON described above. Keep the private trial directory
outside the checkout. Only its research subdirectory is synced.

### Autonomous research

Set REMOTE_SLURM_CONFIG to the host site file with a trusted Pyxis image
and development-only data. Run the following from the repository root.

```bash
trial=$(mktemp -d)
echo "$trial"
python3 runner/campaign astra "$trial" init runner/campaign/astra.json
python3 runner/campaign astra "$trial" auto
```

No experiment list or handwritten training script is required. Astra reads the
task instructions, inspects public starter files, writes or replaces source
files, and chooses the experiment name, script, GPU count and duration. Each
model reply describes a research action. The host translates a submit action
into a trial-bound remote-slurm command. Only the compute container executes
the generated code. Use a site configured to isolate untrusted workloads,
including filesystem mounts, process visibility and network egress. Pyxis
mount flags alone do not ensure network isolation.

The runner waits for the job and its accounting record. It feeds log tails
and job status back to Astra, including failures and timeouts. The model can
pull text artifacts, inspect its own code and revise the next experiment.
It decides how to checkpoint and resume. Local writes use flat filenames
in research/. Jobs share a persistent cluster workspace and may create
subdirectories there. The agent is instructed to publish its latest replayable
package under submission/ in that workspace. Scoring is a separate operation.

Inspect budget.json, research-history.jsonl and agent-actions.jsonl in the
trial directory while it runs. Turn event files preserve the generated code.
Run `touch "$trial/STOP"` from another terminal to request a stop. This does
not cancel any running job or interrupt a model request. Remove the marker
and repeat the auto command with the same directory to resume. Reconciliation
precedes each new model turn. A missing usage record, unconfirmed submission
or repeated protocol errors require investigation before proceeding.

The runner keeps financial fields out of the model prompt. It charges every
completed model turn, including file reads and failed proposals, and rechecks
admission after inference. A finish message cannot terminate research. The
host stops when even a one-minute, one-GPU allocation cannot fit after the
5% margin. A request that is too large gets generic feedback to try a smaller
allocation. Model turns may overshoot the cutoff. Test results must stay
outside research feedback.

For a fixed experimental menu, pass the optional choices.json argument to
auto. In that mode the model ranks reviewed experiments and the runner
selects the highest-ranked affordable request.

### Manual single-turn commands

```bash
trial=$(mktemp -d)
python3 runner/campaign astra "$trial" init runner/campaign/astra.json
python3 runner/campaign astra "$trial" ask prompt.txt > "$trial/proposal.txt"
# Review the proposal and place the approved Bash script in $trial/research/train.sh.
python3 runner/campaign astra "$trial" decide choices.json
python3 runner/campaign astra "$trial" status
python3 runner/campaign astra "$trial" logs "$job_id"
python3 runner/campaign astra "$trial" pull metrics.json --job "$job_id"
```

Supply a self-contained prompt for each ask. Each decide invocation lets Astra
select one operator-reviewed option or stop. For example, choices.json can be

```json
{
  "goal": "Check training on the prepared development split.",
  "experiments": [
    {"name": "smoke", "script": "train.sh", "minutes": 10, "gpus": 1}
  ]
}
```

Use the returned job ID for logs and pull. For manual control use
`submit smoke train.sh --minutes 10 --gpus 1` in place of decide. No automatic
retry or continuation occurs. Review code and include previous results in
the next prompt as needed. The CLI stores pulled files under artifacts and
prints the local path. The smoke does not invoke the official verifier.

The example sets a $10 target and $2.50 per H100-hour. The runner serializes
actions in the trial directory, prices completed Codex JSON turns using
standard API-equivalent rates, and keeps 5% headroom. The last turn can
overshoot. An incomplete usage record stops further spending. Under the
remote admission lock, each submission reserves GPUs times requested wall
time. Reservations include pending jobs and survive accounting lag until
terminal sacct usage replaces them. Refresh budget.json with status.
Keep trial.json, turn logs and the Slurm registry intact. Starting another
trial creates a separate budget. Neither the model estimate nor the configured
GPU rate represents a provider invoice.
