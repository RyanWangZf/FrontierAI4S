# Frontier80 research queue

Use Python 3.11+ from the repository root. The queue contains one run for
each of four agents on each of the 20 existing tasks. Every research run
gets one H100, the same configurable inference allowance, and separate GPU
accounting. The task files supply the CPU, memory and verifier requirements.

| Batch | Runs | Default inference ceiling | Order |
| --- | ---: | ---: | --- |
| first | 4 | $800 | Neon, Kimi, GLM, DeepSeek on surface-code-decoding |
| remaining | 76 | $15,200 | All four agents together for each remaining track |
| all | 80 | $16,000 | First and remaining, with the same trial IDs |

## Prepare locally

```bash
python3 runner/campaign prepare --output ./frontier80-plan
python3 runner/campaign prepare --batch first --output ./frontier80-first
```

Each output directory contains a machine-readable `plan.json` and a
`runs.tsv` review sheet. Blank model fields are intentional until the
providers, reasoning and prices have been approved. Preparation reports
blockers even when the matrix can be generated. It does not call Slurm,
Docker or model APIs. These files are previews. The first live launch pins
the full configuration, matrix and commit for both batches.

## Check readiness

Copy [campaign.json](campaign.json) to a private campaign root on Lustre.
Complete the profiles and prepare each selected track once following the
[runner setup](../README.md#80-run-inference-comparison). Set the shared
registry and cluster options in a separate [site file](SLURM.md). Neither
JSON file should contain credentials. Use an independent campaign name
and evaluation root for low-budget smoke tests.

```bash
cfg="$EVAL_ROOT/comparison.json"
python3 runner/campaign preflight --batch first --config "$cfg"
python3 runner/campaign launch --batch first --config "$cfg" --parallel 1
```

Both commands only check profiles and prepared data env files. A nonzero
exit reports unresolved inputs. Check the CLI binaries, credentials, Docker,
H100 and shared mounts on a compute allocation before scaling. The compute
worker also checks the device, binaries, credential presence and image on
each allocation. Configuring a site H100 constraint helps avoid wrong GPUs.

## Dispatch only after approval

The following command **submits research jobs**. Run it in a persistent
login-node shell in the shared checkout. Without `--submit` it stays offline.

```bash
python3 runner/campaign launch --batch first --config "$cfg" --site "$SITE" --parallel 1 --submit
python3 runner/campaign status --config "$cfg"
```

After reviewing the first results use `--batch remaining` with the same
configuration. A restart uses the same launch command. Completed chains
with valid ledgers are skipped. Unfinished chains reconnect first. A failure
stops further dispatch while other active chains finish. A per-campaign
lock excludes competing batch controllers. Each controller follows one
run at a time and shares the cross-partition admission registry. Parallelism
defaults to one and is limited to four. Site limits and other active or
pending allocations can reduce capacity further.

## Four-hour allocations and scoring

The Slurm clock includes setup and image builds. The supervisor begins
draining 15 minutes before expiry and reserves the last 10 minutes for
handoff. A 4-hour allocation therefore provides at most about 3h45m before
drain, less setup time. Prebuild images where possible. A run can span
allocations with the same budget. Training subprocesses need their own
workspace checkpoints. See [handoff and failure behavior](SLURM.md).

Research and scoring are separate. The first track's verifier requests
one H100 and has a 3,900-second timeout. On a separate suitably provisioned
compute allocation with warm images, score one final package at a time.

```bash
python3 runner/campaign score --config "$cfg" --run frontier80-neon-surface-code-decoding --policy final
```

Use the allocated physical device index for `VERIFY_GPU_IDS`. The default
`all` policy additionally evaluates intermediate archives and can take much
longer. A verifier timeout is an upper bound, not an observed runtime.
Fifteen tracks allow over four hours, and eight require eight verifier GPUs.
The research controller does not split verifiers. Review those separately
before scheduling scoring. The original task verifier and reward stay intact.
