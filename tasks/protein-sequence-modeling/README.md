# Protein Function Prediction

A protein’s amino acid sequence can reveal how stable it is, where it goes in the cell, and what it binds. The eleven PEER tasks cover function, localization, structure, and protein interactions. Training one model across them tests whether the tasks help or interfere with each other.

The model takes one protein sequence or, for interaction tasks, a pair. It returns class scores, numeric predictions, or three secondary-structure scores per residue, depending on the task. All eleven tasks must share learned parameters.

## Data

The labeled data comes from pinned PEER and TAPE archives. The agent gets 219,325 labeled training examples in `fit`, 23,395 labeled development examples in `tune`, and 37.3 million unlabeled UniRef50 sequences for pretraining, filtered against the held-out sequences at 50% identity. The held-out test set is private to the verifier. The upstream TAPE and PEER dataset terms apply, and UniRef50 is available under CC BY 4.0. See the [data sources and split counts](environment/data/README.md).

The repository ships preparation code, and users obtain the data from the original sources. [runner/prepare.sh](../../runner/prepare.sh) converts the source archives and builds the pretraining corpus. See the [materialization guide](environment/data/MATERIALIZE.md) for the pinned UniRef50 release and manual setup.

## Workspace

- The [starting recipe](environment/baseline/starter/README.md) reproduces the ESM-2 8M architecture from random initialization. It pretrains on UniRef50, fine-tunes jointly on all eleven tasks, and selects a checkpoint on `tune`. The recipe budgets 11 hours of training on one GPU.
- The [reference models](environment/references/README.md) include ESM-2 configurations and measured runs. The workspace also includes the [fixed-statistic control](environment/baseline/trivial/README.md) and the [development scorer](environment/evaluation/README.md).
- The [submission contract](environment/contract.md) specifies what to put in `/workspace/submission` and how to format predictions. The reference papers are linked below.

## Evaluation

The verifier runs the frozen submission offline via `infer.sh` on held-out inputs. It runs yeast and human interaction pairs in both orientations and averages the two probabilities. A separate grader uses the private labels to score the predictions.

Each task gets a signed skill score based on balanced accuracy, three-state secondary-structure accuracy, Spearman rank correlation, or affinity root mean square error. The grader averages task skills within each of the four areas, gives the areas equal weight, and clips the final score to the range from 0 to 1.

| Reference | Raw score |
| --- | ---: |
| Trivial control | 0.000 |
| ESM-2 8M starting recipe, two-seed accuracy-proxy estimate | 0.537 |
| PEER specialists, strongest existing 11-task metric-matched portfolio on the same test set | 0.613 |

The leaderboard maps the trivial control to 0, the frontier reference to 0.5, and the metric’s best value to 1.

## Running

Set up Docker, the runner, and agent credentials as described in the [evaluation guide](../../EVALUATING.md). Run the standard prepare command from the repository root when the pinned source is available at the current-release URL.

```bash
export EVAL_ROOT=/path/to/frontierai4s-runs DOCKER=docker
runner/prepare.sh protein-sequence-modeling /data/protein-sequence-modeling
```

The prepare command fetches the current UniRef50 file. This task pins release 2026_03, which UniProt has moved to its archive. Follow the [manual preparation instructions](environment/data/MATERIALIZE.md#materialization) for that release.

Once preparation is complete, run an agent.

```bash
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 runner/run.sh protein-sequence-modeling
```

## Limitations

This task uses the distributed PEER splits and its own aggregate score. Direct comparisons with the PEER paper require rescoring on the same splits and metric.

## Citation and licenses

Cite Xu et al. (NeurIPS 2022 Datasets and Benchmarks) for the benchmark and Rao et al. (NeurIPS 2019) for the TAPE fluorescence, stability, secondary structure, and remote homology data. See the [PEER paper](https://arxiv.org/abs/2206.02096), the [TAPE paper](https://arxiv.org/abs/1906.08230), and the [upstream dataset credits and license notes](environment/data/README.md#sources).

The starter architecture follows Lin et al. (Science 2023). [ESM-2 paper](https://www.science.org/doi/abs/10.1126/science.ade2574).
