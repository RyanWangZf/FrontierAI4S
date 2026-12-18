# Four-hour Slurm segments for the inference comparison

Preview one run locally. This command does not contact Slurm or a model.

```bash
python3 runner/slurm_campaign.py plan --run frontier80-neon-atomistic-materials
```

## Before a live run

Use the [campaign setup](../README.md#80-run-inference-comparison) and a clean
checkout on shared Lustre. The controller requires the repository, evaluation
root and existing shared job registry under
`/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_monai/JHU/YT_ENV/zifeng`.
Use a private evaluation root per campaign, separate from the registry. Keep
prepared data, caches, binaries and outputs on this filesystem. The registry
must be the same one used by every host-side Slurm launcher for this agent.
The filesystem must support cross-host flock and atomic rename.

Supply a site JSON file with the following fields. Replace the example registry
with the actual shared registry. Optional fields include partition, account, constraint (the site H100 feature name) and
external_job_ids (exact strings for independently verified unrelated jobs).
For a mixed cluster use a `gpu_constraints` mapping from each configured
model to the corresponding Slurm feature name, for example
`{"H100":"h100","A100":"a100"}` if those names match the site.
Keep credentials out of these files and use the approved runtime environment.

```json
{
  "root": "/lustre/fsw/portfolios/healthcareeng/projects/healthcareeng_monai/JHU/YT_ENV/zifeng/shared-admission",
  "max_nodes": 4,
  "max_gpus": 4,
  "gpus_per_node": 8
}
```

For the default Docker backend, compute nodes need the Harbor runner, access to the allocated
GPU devices by physical index, a Docker daemon with local volume bind support on
Lustre, compatible CLI binaries and authentication. Confirm those site-specific
requirements before live use. On Pyxis-only clusters use the [native research backend](PYXIS.md). Validate a short paid smoke on each harness and a real allocation
transition before scaling. No live scheduler or provider is used in unit tests.

## Live operation

The **follow** command starts a research chain. The separate Pyxis smoke command also submits real jobs. Run it on the login
node in a persistent, supervised shell when authorized. Keep the command
running. It only manages Slurm and small records. It starts one compute worker
at a time using `srun --nodes=1 --ntasks=1 --gres=gpu:1 --time=4:00:00`.
For other profiles the GPU count follows `compute.gpus`.
The campaign omits `--cpus-per-task` and `--mem`. The optional CPU and memory
recommendations in [campaign.json](campaign.json) appear in the plan only.
Each worker records the actual CPU count and memory in MiB under `allocation`
in `start-N.json`. It reads the single-node job’s `AllocTRES` and falls back
to Slurm environment variables. The Harbor main container uses those values
for its limits. An unknown value is recorded as null and leaves that limit
unset. Check site isolation before using Docker on shared nodes.

A controller restart uses the same command and reconnects to the recorded job.

```bash
python3 runner/slurm_campaign.py follow --site "$SITE" --root "$EVAL_ROOT" \
  --config "$EVAL_ROOT/comparison.json" --run "$TRIAL"
```

The per-run controller lock prevents duplicates. The shared admission lock
covers cross-partition queue reconciliation, pending requests and submission.
At four nodes it lists IDs and waits. Unknown allocations block new work.
Only a matching completed accounting record and a durable handoff can advance
the chain. A cancellation, timeout, failed job, missing accounting, changed
configuration or bad checkpoint cannot start a fresh trial automatically.
Inspect `results/TRIAL/slurm/chain.json`, its numbered start and finish records,
and the registry's per-job record and logs. Never remove a live reservation.

## What carries over

* The first Docker volume seeds the shared workspace from the task image.
  Later allocations reuse it and the existing research bind, data mounts and
  numbered submission archive. Processes, GPU memory, /tmp and changes outside
  the workspace do not persist. Long training commands need application
  checkpoints in the workspace.
* Fifteen minutes before the Slurm end time the supervisor stops starting
  turns and looks for a completed request. Ten minutes before expiry it
  interrupts remaining work and collects state. Setup time is included in the
  allocation. An open Claude request without complete usage blocks handoff.
* The runner copies the active Claude project transcript and associated
  session files, or the agy conversation database, sidecars and brain directory.
  It checks file hashes and CLI version before continuing. Claude uses the
  recorded session ID. Antigravity uses its restored conversation and checks
  the ID on stream initialization. Auth caches are excluded.
* Each physical trial has a unique `TRIAL-segNNNN` directory. The logical
  trial keeps exact cumulative reference spend, request/step deduplication,
  session totals, invocation count, active GPU seconds and the original cutoff.
  Queue time does not consume budget. Interrupted calls can still have
  unreported usage. The ledger carries that uncertainty across segments.
* Intermediate segments may end without a package. Only terminal results use
  the final package and normal deferred scoring. Use `campaign.py status`
  during research and `campaign.py score --run "$TRIAL"` with the same config
  after completion on the task's full verifier resources.
