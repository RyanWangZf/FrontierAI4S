# Run a campaign on a local GPU machine

For the next 80-run study use the [shared $200 research budget](ELASTIC.md).

For an agent running locally without GPUs, see [on-demand remote GPU experiments](REMOTE.md).

Use Python 3.11+ from the repository root. Follow the [Docker setup](../README.md#docker-setup)
to build the Harbor image, configure the agent CLIs and prepare the task data.
Set `EVAL_ROOT` to a persistent absolute path. The runner uses the local NVIDIA
devices directly and runs one research trial at a time.

## Compute profiles

The [campaign template](campaign.json) defaults to one H100 per trial for
research and independent scoring. GPU hours equal elapsed research hours
times the GPU count. GPU cost is reported separately from the API allowance.
To change hardware, copy the template, choose a new campaign name and set
the [compute profile](../COMPUTE.md). Pass matching physical device indices
with `--gpu`, for example `--gpu 2,5` for a two-device profile.

## Plan without a GPU

```bash
python3 runner/campaign prepare --output ./frontier80-plan
python3 runner/campaign prepare --batch first --output ./frontier80-first
```

Each directory contains plan.json and runs.tsv. Preparation reports missing
configuration and data without calling Docker or a model.

| Batch | Trials | Default total inference ceiling |
| --- | ---: | ---: |
| first | Four agents on surface-code-decoding | $800 |
| remaining | Four agents on each of the other 19 tasks | $15,200 |
| all | All 80 trials | $16,000 |

## Run locally

Copy the template to a private file. Complete the
[provider and pricing settings](../README.md#80-run-inference-comparison).
Keep credentials in the environment. For a small paid test, use a separate
campaign name and a low budget. Use the single-trial `run` command in the
runner guide to exercise one agent without configuring all four.

```bash
cfg="$EVAL_ROOT/comparison.json"
python3 runner/campaign preflight --batch first --config "$cfg"
python3 runner/campaign launch --batch first --config "$cfg" --gpu 0
```

Both commands check configuration and prepared data paths. Only add
`--submit` to launch when ready to spend. The live command checks the
selected GPU, CLI binaries, credentials and Docker image before research.

```bash
python3 runner/campaign launch --batch first --config "$cfg" --gpu 0 --submit
python3 runner/campaign status --config "$cfg"
```

Reserve the selected devices for the duration of the batch. The first launch
pins the config, trial matrix and Git revision. Later launches with the same
settings skip trials with valid budgets and a final archive. An incomplete
trial or a failed command stops the batch for inspection. Running the same
command never grants an existing trial a fresh budget.

## Score archived submissions

Research and verification run separately. Score a completed trial on the
same hardware profile after research releases the GPU.

```bash
python3 runner/campaign score --config "$cfg" --gpu 0 --run frontier80-neon-surface-code-decoding --policy final
```

Omit `--policy final` to evaluate all archived candidates. Inspect the
numbered packages and their results under `$EVAL_ROOT/results/TRIAL/submissions`.
