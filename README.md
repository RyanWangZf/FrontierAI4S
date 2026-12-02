<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/frontierai4s-dark.png">
    <img src="docs/assets/frontierai4s-light.png" alt="FrontierAI4S" width="460">
  </picture>
</p>

<p align="center"><strong>Benchmarking AI agents on frontier AI-for-science research</strong></p>

<p align="center">
  <a href="https://openssi.dev/frontier-ai4s/">Leaderboard</a> &nbsp;·&nbsp;
  <a href="https://openssi.dev/frontier-ai4s/blog/introducing-frontierai4s/">Blog</a> &nbsp;·&nbsp;
  <a href="https://openssi.dev/frontier-ai4s/environments/">Tasks</a> &nbsp;·&nbsp;
  <a href="EVALUATING.md">Evaluate your agent</a>
</p>

FrontierAI4S tests whether AI agents can automate the research and development of frontier AI-for-science systems.
Each of its 20 tasks starts from a state-of-the-art method. For 48 hours an agent works alone in an offline container
to build a model that rivals or surpasses the strongest in its field, such as AlphaFold&nbsp;3, AlphaQubit and
WeatherNext&nbsp;2. An independent verifier then scores the last model it published on held-out data.

## Results

<p align="center"><img src="docs/assets/score-over-time.png" alt="Mean normalized score over 48 hours of research for Claude Fable 5.2 and GPT-6 Astra" width="760"></p>

Each task's score is rescaled linearly so that a trivial control scores 0, the frontier reference (the strongest
existing model in the field) 0.5 and the metric's maximum 1; the overall score is the mean over the 20 tasks.
Both agents improve well beyond the starting recipe, but on average they remain short of the frontier.
Claude Fable 5.2 beats the frontier reference on 7 of the 20 tasks, GPT-6 Astra on 3.

<p align="center"><img src="docs/assets/score-per-task.png" alt="Normalized score per task after 48 hours for both agents" width="760"></p>

Every session had one H100 for 48 hours: Codex with GPT-6 Astra and Claude Code with Claude Fable 5.2, both at the
highest reasoning effort. The [leaderboard](https://openssi.dev/frontier-ai4s/) has the full results, and the
[blog](https://openssi.dev/frontier-ai4s/blog/introducing-frontierai4s/) what the agents found.

## Tasks

| Field | Task | What the agent builds |
| --- | --- | --- |
| Proteins & genomes | [Protein Folding](tasks/protein-folding-prediction) | 3D structures of proteins and their complexes |
|  | [Protein Design](tasks/protein-design) | Designing proteins that fold as intended |
|  | [Protein Function Prediction](tasks/protein-sequence-modeling) | What a protein does, from its sequence |
|  | [DNA Sequence to Function](tasks/genome-sequence-to-function) | Predicting gene activity from DNA sequence |
| Cells, brains & medicine | [Virtual Cell](tasks/single-cell-perturbation-prediction) | How cells respond to switching off a gene |
|  | [Neuron Reconstruction](tasks/fruit-fly-neuron-reconstruction) | Tracing neurons through electron-microscopy volumes |
|  | [EEG Decoding](tasks/brain-computer-interface-decoding) | Reading brain activity across people and devices |
|  | [Disease Risk Prediction](tasks/natural-disease-progression) | Next year's serious disease, from hospital records |
| Molecules & materials | [Molecular Pretraining](tasks/molecular-pretraining-transfer) | Molecular encoders for scarce property data |
|  | [Drug Screening](tasks/target-based-drug-screening) | Ranking molecules for a protein's binding pocket |
|  | [Mass Spectrum Annotation](tasks/mass-spectrometry-molecule-retrieval) | Identifying molecules from their mass spectra |
|  | [Atomistic Materials](tasks/atomistic-materials) | Energies and forces of atoms for simulation |
|  | [Crystal Generation](tasks/crystal-structure-generation) | Generating new stable inorganic crystals |
| Physics | [Flow Control](tasks/fluid-flow-control) | One controller for 39 fluid flows |
|  | [PDE Surrogate](tasks/pde-surrogate) | Fast learned simulators for physical fields |
|  | [Tokamak Plasma Control](tasks/tokamak-magnetic-control) | Holding a fusion plasma's shape with magnetic coils |
|  | [Quantum Error Correction](tasks/surface-code-decoding) | Decoding errors on a quantum processor |
| Earth & forecasting | [Weather Forecasting](tasks/probabilistic-global-weather) | Global ensemble forecasts, 15 days ahead |
|  | [Earth Observation](tasks/earth-observation-pretraining-transfer) | A satellite-image encoder, transferred to new mapping tasks |
|  | [Time Series Forecasting](tasks/timeseries-forecasting) | One forecaster for series it has never seen |

Every task is a [Harbor](https://www.harborframework.com/docs/tasks) task: an instruction, a container with the data, a
reproduced baseline and a development evaluation, and a sealed verifier ([TASK_STANDARD.md](TASK_STANDARD.md)).
Each task's budget and data are in [docs/TASKS.md](docs/TASKS.md).

## Run an agent

One command runs an agent session on a task, keeps every model the agent publishes, and scores the last one with the
task's verifier. Codex, Claude Code and Antigravity (Gemini) are supported.

```bash
git clone https://github.com/openssi-dev/FrontierAI4S && cd FrontierAI4S
docker build -f runner/Dockerfile.runner -t harbor-runner:0.23.0-bx runner
export EVAL_ROOT=/large/persistent/disk/frontierai4s DOCKER=docker

AGENT_KIND=codex runner/selftest.sh                       # install check, about 3 minutes, no GPU
runner/prepare.sh pde-surrogate /data/pde-surrogate       # download and verify the task's data
export MOUNT_ROOTS="$MOUNT_ROOTS /data"

AGENT_KIND=codex       HOURS=48 runner/run.sh pde-surrogate
AGENT_KIND=claude-code HOURS=48 runner/run.sh pde-surrogate
```

| Setting | Default | What it sets |
| --- | --- | --- |
| `AGENT_KIND` | `codex` | `codex`, `claude-code` or `antigravity` |
| `GPUS` | `task` | the GPUs in the task's `task.toml`, or a number (`GPUS=1` for the leaderboard's setting) |
| `GPU_IDS` | GPU 0 | which GPUs the session uses; give parallel sessions different ones |
| `HOURS` | `24` | research time (the leaderboard uses 48) |
| `CODEX_MODEL`, `CODEX_REASONING` | `openai/gpt-6.1-sol`, `medium` | Codex's model and effort |
| `CLAUDE_MODEL`, `CLAUDE_REASONING` | `anthropic/claude-opus-5-5`, Claude Code's default | Claude Code's model and effort |

The agent needs its own credentials: a Codex login (`CODEX_PKG`, `auth.json`), `CLAUDE_CODE_OAUTH_TOKEN` or
`ANTHROPIC_API_KEY` for Claude Code, or `GEMINI_API_KEY` for Antigravity; [EVALUATING.md](EVALUATING.md) shows how.
Results land in `$EVAL_ROOT/results/NAME/`: `reward.json`, the final `submission/`, the agent's trajectory and notes,
and every published version in `snapshots/`. `runner/score_snapshots.sh NAME 6` scores the snapshots for a reward curve.

To reproduce the leaderboard, use its settings on all 20 tasks:
`HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=22 AGENT_MEMORY_MB=229376`, one session per task and agent
(64 CPUs and 128 GiB for four tasks; see [EVALUATING.md](EVALUATING.md)). An eight-GPU host runs eight sessions side by
side with `GPU_IDS=0` … `GPU_IDS=7`. Prepared data for all tasks takes about 2–2.5 TB.

## Layout

```text
tasks/<task>/        Harbor tasks (instruction, environment, tests, docs); see TASK_STANDARD.md
runner/              one-command agent sessions, snapshots and scoring (Harbor 0.23)
docs/                each task's budget and data, and the README images
TASK_STANDARD.md     the task format: workspace, instruction, verifier, data
EVALUATING.md        guide for running another agent or model and reporting the results
```

## Data and licenses

- **Data.** The prepared releases are public on Hugging Face under [openssi-dev](https://huggingface.co/openssi-dev). Each task's `environment/data/` records its sources, licenses and pinned revisions. The tasks redistribute no data. `runner/prepare.sh` downloads the prepared releases or runs the task's materializer.
- **MIMIC-IV.** natural-disease-progression needs PhysioNet-credentialed access to MIMIC-IV, and its derived data must not be redistributed.
- **Vendored code** keeps its upstream license next to it.
