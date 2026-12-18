# Frontier80 research queue

Use Python 3.11+ from the repository root. The queue contains one run for
each of four agents on each of the 20 existing tasks. Every research run
defaults to one H100, the same configurable inference allowance, and separate GPU
accounting. The task files supply the CPU, memory and verifier requirements.

| Batch | Runs | Default inference ceiling | Order |
| --- | ---: | ---: | --- |
| first | 4 | $800 | Neon, Kimi, GLM, DeepSeek on surface-code-decoding |
| remaining | 76 | $15,200 | All four agents together for each remaining track |
| all | 80 | $16,000 | First and remaining, with the same trial IDs |

## Compute profiles

The `compute` object in [campaign.json](campaign.json) sets a common GPU
allocation for every agent, track and independent verifier. The default is
one H100 at $2.50 per GPU-hour. To add another tier, copy the campaign
file, give it a unique name and replace the compute object. This example
uses an illustrative rate. Supply your approved rate before running.

```json
{
  "gpu_type": "A100",
  "gpus": 1,
  "gpu_hourly_usd": "1.25"
}
```

Pass the copy with `--config` for preparation, launch, status and scoring.
For a multi-GPU tier, increase `gpus` and supply distinct indices such as
`--gpu 2,5` for two devices on a local host. The legacy eight-H100 setup
is available by selecting H100 and setting `gpus` to 8. Each Slurm request
must fit one node and the registry limits. Configure site-specific feature
names via `gpu_constraints` in the [site file](SLURM.md). The worker validates
the allocated GPU names before research. A frozen run cannot change hardware
or rate across segments. Use separate campaign names and roots for each tier.

GPU hours equal active research hours times GPU count. Multiply by the
per-device rate for the separate GPU cost. The inference allowance stays
unchanged. The hardware profile does not impose an additional time limit.
Record different compute profiles separately. Device compatibility, memory
use and verifier runtime still require validation on the selected hardware.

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
one H100 by default and has a 3,900-second timeout. On a separate suitably provisioned
compute allocation with warm images, score one final package at a time.

```bash
python3 runner/campaign score --config "$cfg" --run frontier80-neon-surface-code-decoding --policy final
```

Use the allocated physical device index for `VERIFY_GPU_IDS`. The default
`all` policy additionally evaluates intermediate archives and can take much
longer. A verifier timeout is an upper bound, not an observed runtime.
Fifteen tracks allow over four hours. Single-GPU scoring may take longer than
historical multi-GPU scoring.
The research controller does not split verifiers. Review those separately
before scheduling scoring. The original task verifier and reward stay intact.
