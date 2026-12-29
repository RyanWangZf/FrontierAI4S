<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/frontierai4s-dark.png">
    <img src="docs/assets/frontierai4s-light.png" alt="FrontierAI4S" width="460">
  </picture>
</p>

<h1 align="center">Automating AI Research for Science</h1>

<p align="center">An open-ended benchmark that turns frontier AI-for-science research challenges into executable environments for autoresearch.</p>

<p align="center">
  <a href="https://openssi.dev/frontier-ai4s/"><img src="https://img.shields.io/badge/Website-Leaderboard-2457C5?style=flat" alt="Website and leaderboard"></a>
  <a href="https://openssi.dev/frontier-ai4s/blog/introducing-frontierai4s/"><img src="https://img.shields.io/badge/Blog-Release-2457C5?style=flat" alt="Release blog"></a>
  <a href="https://openssi.dev/frontier-ai4s/environments/"><img src="https://img.shields.io/badge/Research_Environments-20-2457C5?style=flat" alt="20 research environments"></a>
  <a href="https://github.com/openssi-dev/frontierai4s-discoveries"><img src="https://img.shields.io/badge/Agent-Discoveries-2457C5?style=flat" alt="Agent discoveries"></a>
  <a href="https://huggingface.co/openssi-dev"><img src="https://img.shields.io/badge/Hugging_Face-Data-F2B73F?style=flat&amp;logo=huggingface" alt="Hugging Face data"></a>
  <a href="EVALUATING.md"><img src="https://img.shields.io/badge/Evaluation-Guide-2457C5?style=flat" alt="Evaluation guide"></a>
</p>

## News

- **November 2026** · [FrontierAI4S v0.1 launch announcement](https://openssi.dev/frontier-ai4s/blog/introducing-frontierai4s/).

## Overview

Can AI agents automate the discovery of the next generation science AI methods?

**FrontierAI4S** is an open-ended benchmark for automating AI research for science. It challenges AI agents to develop new models, algorithms, and learning strategies that rival or surpass frontier methods such as AlphaFold 3, AlphaQubit, and RFdiffusion, across biology, medicine, physics, chemistry, materials science, and beyond.

Each research problem is packaged into an executable research environment with:

- **Research Problem:** an open-ended scientific AI challenge with a clearly defined research objective.
- **Starting Recipe:** a reproducible implementation that serves as the starting point for research.
- **Research Workspace:** datasets, dependencies, and development evaluation tools for iterative experimentation.
- **Independent Verifier:** a sealed evaluation protocol that measures the submitted solution on held-out data.

Within a specified compute and time budget, agents autonomously explore ideas, implement methods, conduct experiments, and iteratively improve their solutions.

<p align="center">
  <a href="https://openssi.dev/frontier-ai4s/blog/introducing-frontierai4s/">
    <img src="docs/assets/research-environments.jpg" alt="A five-column mosaic of the 20 FrontierAI4S research environments, listed in the Research Environments section" width="900">
  </a>
</p>

<p align="center"><sub><a href="docs/assets/research-environments-credits.md">Image credits</a></sub></p>

## Results

In FrontierAI4S v0.1, we evaluated Claude Fable 5.2 and GPT-6 Astra across **20 research environments**, with **48 hours and a single H100 GPU per task and agent**. Our initial experiments involved over 2,000 H100 GPU-hours and $40K in estimated compute and API costs.

<p align="center">
  <a href="docs/assets/score-over-time.png">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/score-over-time.png">
      <img src="docs/assets/score-over-time.gif" alt="Autoresearch progress over 48 hours" width="760">
    </picture>
  </a>
</p>

**Key Findings:**

- **Claude Fable 5.2** surpasses the frontier on **7/20** research problems, and **GPT-6 Astra** on **3/20**.
- Both agents substantially improve upon their starting recipes, but neither reaches the frontier on average.
- Agents discover new architectures, training strategies, and domain-specific algorithms.

[Normalize raw rewards and curves](EVALUATING.md#scores) on the leaderboard scale.
The effective frontier maps to 0.5 and the metric maximum to 1. The trivial control maps to 0
unless it sets the frontier itself.

<p align="center">
  <a href="docs/assets/score-per-task.png">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/score-per-task.png">
      <img src="docs/assets/score-per-task.gif" alt="Final normalized scores for 20 tasks, highlighting the seven tasks where at least one agent surpassed the frontier" width="760">
    </picture>
  </a>
</p>

For full results and analysis, see our [Leaderboard](https://openssi.dev/frontier-ai4s/) and [Release Blog](https://openssi.dev/frontier-ai4s/blog/introducing-frontierai4s/).

## Agent Discoveries

We openly release methods discovered by AI agents in a dedicated repository, [**FrontierAI4S Discoveries**](https://github.com/openssi-dev/frontierai4s-discoveries), including source code, technical descriptions, evaluation results, and reproduction instructions.

Below are three examples of agent-discovered methods that outperform their frontier references on FrontierAI4S v0.1.

| Research Problem | Method | Key Innovation | Agent vs. Frontier |
| --- | --- | --- | --- |
| Crystal Structure Generation | [Wyckoff Consensus](https://github.com/openssi-dev/frontierai4s-discoveries/tree/main/crystal-structure-generation/wyckoff-consensus) | Crystal generation from scratch with symmetry-aware consensus selection. | **0.5076** vs. 0.3268 |
| PDE Surrogate Modeling | [Symmetry-Averaged PDENet](https://github.com/openssi-dev/frontierai4s-discoveries/tree/main/pde-surrogate/symmetry-averaged-pdenet) | Symmetry-aware ensemble prediction for physical field forecasting. | **0.5109** vs. 0.3917 |
| Quantum Error Correction | [Leakage-Aware Transfer Matrix](https://github.com/openssi-dev/frontierai4s-discoveries/tree/main/surface-code-decoding/leakage-aware-transfer-matrix) | Leakage-aware quantum error decoding using hidden Markov models. | **0.7694** vs. 0.7679 |

## Research Environments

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


See the [task budgets and data](docs/TASKS.md) and the [environment and verifier standard](TASK_STANDARD.md).

## Quick Start

Use a Linux host with Docker, the NVIDIA Container Toolkit, a GPU, and persistent disk space. This example uses Codex. Follow the [credential and Codex package setup](EVALUATING.md#2-install-and-check-about-15-minutes) before running the self-test.

```bash
git clone https://github.com/openssi-dev/FrontierAI4S && cd FrontierAI4S
docker build -f runner/Dockerfile.runner -t harbor-runner:0.23.0-bx runner
export EVAL_ROOT=/large/persistent/disk/frontierai4s DOCKER=docker
```

```bash
AGENT_KIND=codex runner/selftest.sh  # No GPU required. Expect reward 1.
runner/prepare.sh surface-code-decoding /data/surface-code
export MOUNT_ROOTS="$MOUNT_ROOTS /data"  # Keep the Codex package mount from setup.
AGENT_KIND=codex GPUS=1 HOURS=24 runner/run.sh surface-code-decoding
```

The [evaluation guide](EVALUATING.md) covers leaderboard settings, other agents, data access, and reporting. See the [runner reference](runner/README.md) for outputs and snapshot scoring.

## Data and licenses

- **Data.** The prepared releases are public on Hugging Face under [openssi-dev](https://huggingface.co/openssi-dev). Each task's `environment/data/` records its sources, licenses and pinned revisions. `runner/prepare.sh` downloads the prepared releases or runs the task's materializer.
- **MIMIC-IV.** natural-disease-progression needs PhysioNet-credentialed access to MIMIC-IV, and its derived data must not be redistributed.
- **Vendored code** keeps its upstream license next to it.

## Contributing

Our goal is to advance scientific discovery through autoresearch. We welcome scientists, AI researchers, engineers, and industry partners to join us in this effort.

- **Research Environments:** Bring frontier scientific research problems into FrontierAI4S and build new environments following our task standard.
- **Autoresearch Agents:** Develop and evaluate more capable agents for scientific research.
- **Scientific Validation:** Reproduce, validate, and build upon [agent-discovered methods](https://github.com/openssi-dev/frontierai4s-discoveries).
- **Compute Sponsorship:** Support large-scale autoresearch experiments and accelerate scientific discovery.

Interested in contributing or collaborating? Please [open an issue](https://github.com/openssi-dev/FrontierAI4S/issues) or reach out to [Weiwei Sun](mailto:sunnweiwei@gmail.com) or [Zifeng Wang](mailto:zifengwang.ai@gmail.com).

If you find FrontierAI4S valuable, please consider giving us a star!

## Star History

<a href="https://www.star-history.com/?repos=openssi-dev%2FFrontierAI4S&amp;type=date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=openssi-dev%2FFrontierAI4S&amp;type=date&amp;theme=dark">
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=openssi-dev%2FFrontierAI4S&amp;type=date&amp;theme=light">
    <img src="https://api.star-history.com/chart?repos=openssi-dev%2FFrontierAI4S&amp;type=date&amp;theme=light" alt="GitHub star history for FrontierAI4S">
  </picture>
</a>
