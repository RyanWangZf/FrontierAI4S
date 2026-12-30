# How do agents spend a $200 research budget?

The [main campaign](elastic.json) runs Neon, Kimi, GLM and DeepSeek on the
same 20 tasks. Each agent chooses how much to spend on reasoning, parallel
experiments and larger training runs. Keep the task versions, starting code,
development feedback and hidden scoring protocol fixed.

| Batch | Runs | Research budget |
| --- | ---: | ---: |
| first, surface-code-decoding | 4 | $800 |
| remaining, 19 tasks | 76 | $15,200 |
| Total | 80 | $16,000 |

Each trial has its own $200 ceiling at frozen reference prices. There is no
transfer between trials. A CPU session holds zero GPUs between jobs. The agent
requests 1–8 H100s per single-node job for 1–240 minutes, up to eight across
queued and running jobs. It can reuse checkpoints and run concurrent jobs.
The batch launcher runs trials sequentially. Use a site with eight H100s per
node and sufficient node slots for independent jobs. Record site limits and
queue delays, which can constrain observed choices.

Research cost equals API reference cost plus $2.50 per allocated H100-hour.
For example, eight GPUs for 30 minutes cost $10. Count idle time inside
allocations and failed jobs. Exclude queue time, CPU-only work, data setup
and independent verification. The one GPU in `compute.gpus` is for verification.
There is no additional campaign time limit.

The controller reserves requested GPU wall time at admission. The agent
should check `remote-slurm status` after jobs finish to replace reservations
with terminal sacct charges. The supervisor stops at $190 including holds,
leaving 5% for telemetry lag. This can end a trial with unused funds.
Running jobs can outlive the agent. Reference prices and delayed token reports
cannot guarantee an invoice cap. Never count an unsettled trial as complete.

## Run sequence

1. Follow [host setup](REMOTE.md#configure-the-host). Copy the template outside
   Git, fill in exact model IDs, reasoning settings, HTTPS routes and price
   sources for all providers as described in the [runner guide](../README.md).
   Keep credentials in the environment. Use the same manifest for both batches.
2. Run the offline plan and preflight below. Check all 80 rows and resolve
   every blocker. Validate each route separately with a small, separately
   named shared-budget smoke run before the main study. Confirm the host sees
   live trial API usage, simultaneous reservations, refunds and archived
   submissions. Smoke costs are outside the main study.
3. Launch the first four runs. Check settled costs, GPU type, job records,
   submission replay and isolation before releasing the other 76. Do not tune
   prompts or select submissions using hidden results. If setup changes,
   version the campaign and report pilot exclusions separately.

```bash
python3 runner/campaign prepare --config runner/campaign/elastic.json --output ./elastic-plan
cfg="$EVAL_ROOT/elastic.json"  # completed private copy
python3 runner/campaign preflight --config "$cfg"
python3 runner/campaign check --config "$cfg"
python3 runner/campaign launch --config "$cfg" --batch first
```

Only append `--submit` to a launch command to spend money. Use `--batch remaining`
after the pilot checks. If accounting is pending, run
`python3 runner/campaign status --config "$cfg" --run "$trial" --refresh`
with the exact name from runs.tsv. Resume the same batch after settlement.
Score each trial with `python3 runner/campaign score --config "$cfg" --run "$trial" --policy all`
on the independent verifier host. Keep all hidden results outside research.

## Analysis

Use the final published package as the primary endpoint. Report missing
submissions, failures and invalid budgets separately, with all 80 trials
accounted for. Compare paired task scores, API tokens by category, reference
API cost, GPU-hours, GPU share of total cost and elapsed time. Token savings
are a hypothesis. Different tokenizers and prices affect cross-model comparisons.

Join submission timestamps to `budget-usage.jsonl` and `allocation.jsonl`.
Plot score against cumulative cost and show requested job sizes and parallel
jobs over time. Keep reservations separate from realized spend. Status events
are samples, so label intermediate spend as estimates. Use settled
`remote-usage.json` for final totals, compute share and validity. Job size alone
does not identify distributed training or utilization. Check scripts and logs.

For a separate paired control, copy the shared-budget profile with a new name
and set only `compute.max_gpus` to 1. Suggested tasks are surface-code-decoding,
crystal-structure-generation and tokamak-magnetic-control. Four models on
three tasks add 12 runs ($2,400). Compare against the corresponding main runs
to estimate the effect of access to eight GPUs. This control is outside the
80-run budget and is not launched by the main profile.
