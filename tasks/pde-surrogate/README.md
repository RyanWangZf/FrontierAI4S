# PDE Surrogate

Solving the equations that govern fluids, reactions and waves can be computationally expensive.
A fast, accurate surrogate could make it practical to run more simulations across different
dynamics, grids and boundary conditions.

Train one autoregressive model from scratch. It receives the first four frames of a 2D simulation
and its physical metadata, and predicts the next 10 to 30 frames. The same model must work across
sixteen equation families in the corpus and three transfer datasets.

## Data

| Source | Simulations | License |
| --- | --- | --- |
| `thuerey-group/pde-transformer-ape2d-full` | 2D equation corpus | MIT |
| `pdearena/NavierStokes-2D` | Buoyant Navier-Stokes flow | MIT |
| `polymathic-ai/active_matter` | Active nematic dynamics from The Well | CC-BY-4.0 |
| `polymathic-ai/turbulent_radiative_layer_2D` | Radiatively cooling mixing layers from The Well | CC-BY-4.0 |

The agent gets read-only training and validation pools for all four sources. The held-out test
trajectories are private to the verifier during a run. The split and source revisions are
recorded in [split.json](environment/data/split.json) and [sources.lock.json](environment/data/sources.lock.json).

The [pinned Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate)
contains the derived files for the split. Use [runner/prepare.sh](../../runner/prepare.sh) and
follow the [data preparation guide](environment/data/MATERIALIZE.md) to complete both data
directories from the pinned upstream sources.

## Workspace

- [Starter](environment/baseline/starter/README.md) trains, packages and runs a 30,000-step
  channel-shared U-Net across all datasets.
- [CNextU-net](environment/baseline/cnext_unet/README.md) reproduces The Well's strongest published
  baseline architecture for training from scratch on a transfer dataset within the task budget.
  The [released-model references](environment/references/released_models.md) and the papers below
  provide further comparisons. Submissions must use randomly initialized weights.
- [Development evaluation](environment/evaluation/README.md) builds validation rollouts and uses
  the same scorer as the verifier.
- The [submission contract](environment/contract.md) specifies the model package, input and
  output formats, and inference rules. Publish the package to `/workspace/submission`.

## Evaluation

The separate verifier runs the submitted `infer.sh` on 1,085 held-out trajectories. It compares
each predicted frame with the target using variance-normalized root mean square error (VRMSE).
This scales the error by how much the true field varies across the grid. Missing or invalid
predictions receive the maximum error.

The corpus and each transfer dataset form four equally weighted groups. The verifier bounds each
group's mean rollout VRMSE to [0.01, 10], converts it with
`(1 − log10(VRMSE)) / 3`, and averages the four scores. Higher raw reward is better.

| Reference | Raw reward |
| --- | ---: |
| Trivial control (spatial mean of the last frame) | 0.311 |
| Starting recipe (30k-step channel-shared U-Net) | 0.313 |
| Frontier reference (PDE-Transformer SC-L + DPOT-Ti + Walrus + CNextU-net) | 0.392 |

The frontier reference is the strongest existing result on the same held-out set and metric.
The verifier reports the raw reward. The leaderboard maps the trivial control to 0, the frontier
reference to 0.5, and the metric's best raw value of 1 to a leaderboard score of 1.

## Running

Set up the runner, agent credentials, and `EVAL_ROOT` using the
[repository evaluation guide](../../EVALUATING.md). From the repository root, fetch the derived
release:

```bash
runner/prepare.sh pde-surrogate /data/pde-surrogate
```

Complete the agent and verifier directories and set `DATA_ENV_FILE` as shown in the
[data preparation guide](environment/data/MATERIALIZE.md). Then run an agent:

```bash
AGENT_KIND=codex HOURS=48 runner/run.sh pde-surrogate
```

## Limitations

The upstream datasets are public. The verifier keeps the held-out trajectories outside the agent
workspace, and the task rules restrict training and model selection to the designated pools.

## Citation and licenses

[Upstream licenses and attribution](environment/data/UPSTREAM_LICENSES.md) cover the MIT and
CC-BY-4.0 data and BSD-3-Clause `the_well` code.

- Holzschuh, Liu, Kohl, Thuerey. PDE-Transformer: Efficient and Versatile Transformers for Physics Simulations. ICML 2025. arXiv:2505.24717.
- Ohana et al. The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine Learning. NeurIPS 2024 Datasets and Benchmarks. arXiv:2412.00568.
- Gupta, Brandstetter. Towards Multi-spatiotemporal-scale Generalized PDE Modeling (PDEArena). 2022. arXiv:2209.15616.
- Hao et al. DPOT: Auto-Regressive Denoising Operator Transformer for Large-Scale PDE Pre-Training. ICML 2024. arXiv:2403.03542.
- Koehler et al. APEBench: A Benchmark for Autoregressive Neural Emulators of PDEs. NeurIPS 2024 Datasets and Benchmarks.
- Herde et al. Poseidon: Efficient Foundation Models for PDEs. 2024. McCabe et al. Multiple Physics Pretraining. 2023. Li et al. Fourier Neural Operator. ICLR 2021.
