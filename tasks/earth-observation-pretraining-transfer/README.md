# Earth Observation

Satellite imagery is plentiful, but labels for individual mapping tasks are
scarce. The agent trains one geospatial encoder from scratch on a reduced public
dataset and submits a package that turns Sentinel-1 and Sentinel-2 time series
and observation masks into feature vectors.

Two probes use the same frozen encoder to classify land cover and estimate live
fuel moisture, which affects wildfire risk. The two tasks measure how well the
encoder transfers to applications with limited labeled data.

## Data

The agent gets 19,837 geographically filtered pretraining samples, including
WorldCover maps, and imagery and labels for downstream training and validation.
Development evaluation uses 1,053 African Wildlife Foundation (AWF) training
windows and 201 validation windows, and 31,175 live fuel moisture content (LFMC)
training windows and 8,262 validation windows. Both held-out sets are private to
the verifier during a run. [Agent data guide](environment/data/README.md)

The OlmoEarth pretraining data is CC BY 4.0, the AWF release is Apache 2.0 per its
dataset card, and the labeled LFMC release is CC0 per the project documentation.
Component and satellite source terms also apply.
[OlmoEarth pretraining data](https://huggingface.co/datasets/allenai/olmoearth_pretrain_dataset),
[AWF release](https://huggingface.co/datasets/allenai/olmoearth_projects_awf/tree/da8eb6aab65b518cb8223912ba9091cbaa5dad2f),
[LFMC documentation](https://github.com/allenai/olmoearth_projects/blob/main/docs/lfmc.md),
[pinned sources and licenses](environment/data/sources.json)

The runner downloads about 148 GB from pinned public sources, verifies the
downloads, applies the geographic exclusions, and prepares separate agent and
verifier data views. [Preparation script](../../runner/prepare.sh),
[materialization guide](environment/data/MATERIALIZE.md)

## Workspace

The starting recipe reproduces the OlmoEarth-v1 Large architecture and fits
the task budget. It trains from scratch on one GPU for 6,000 WorldCover updates
followed by 1,000 updates combining WorldCover and a moisture target derived
from the imagery. The starter provides preparation, training and export code,
plus a matching randomly initialized control. [Starter recipe](environment/baseline/starter/README.md)

The offline workspace includes the pinned OlmoEarth implementation at
`/opt/olmoearth` and tools to score development predictions against random, raw
spectral and constant controls. The official pretrained OlmoEarth-v1 Large
serves as a scoring reference. The agent publishes one portable encoder package
in `/workspace/submission`.
[Development evaluation](environment/evaluation/README.md),
[submission contract](environment/contract.md), [agent instructions](instruction.md)

## Evaluation

The verifier runs the submitted encoder in an isolated process with unlabeled
imagery. It scores a cosine-weighted 20-nearest-neighbor classifier on 205
spatially disjoint AWF test windows and a validation-selected ridge probe on the
LFMC test set. The verifier measures accuracy above the AWF majority-class
control (59 of 205) and the reduction in LFMC mean absolute error relative to a
constant predictor (24.435). It scales both gains so that perfect performance
gives one, averages their signed values, and clips the result to zero through
one. [Verifier guide](tests/README.md)

The supplied leaderboard metric describes an equal-weight mean of signed AWF
validation skill relative to 116 of 344 and LFMC test skill relative to a mean
absolute error of 24.44. The released verifier uses the spatial AWF test split
described above. The table gives the supplied raw values, including the
frontier reference for the strongest existing model.

| Reference | Raw score |
| --- | ---: |
| Trivial control (constant features, AWF 59 of 205, constant LFMC prediction) | 0.000 |
| Starting recipe (OlmoEarth Large, 7,000 updates, spatial estimate) | 0.325 |
| Frontier reference (OlmoEarth-v1 Large) | 0.489 |

Leaderboard normalization maps the trivial control to 0, the frontier
reference to 0.5, and the metric's best value to 1.

## Running

From the repository root, configure Docker, the runner image, and your agent
credentials as shown in the [repository guide](../../README.md) and the
[evaluation guide](../../EVALUATING.md). Then run the following commands.

```bash
export EVAL_ROOT=/data/frontierai4s DOCKER=docker
runner/prepare.sh earth-observation-pretraining-transfer /data/frontierai4s/earth-observation
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=64 AGENT_MEMORY_MB=131072 \
  runner/run.sh earth-observation-pretraining-transfer
```

## Limitations

The frozen probes measure transfer with fixed readouts. The OlmoEarth paper
also evaluates trained downstream decoders. Upstream LFMC test labels are
publicly available.

## Citation and licenses

- OlmoEarth: Stable Latent Image Modeling for Multimodal Earth Observation, Allen Institute for AI.
  [Paper](https://arxiv.org/abs/2511.13655),
  [official implementation](https://github.com/allenai/olmoearth_pretrain/tree/0497dfbb6711ded4e6bf10cf089fc1e4d58c186b),
  [OlmoEarth-v1 Large reference](https://huggingface.co/allenai/OlmoEarth-v1-Large/tree/b2c9f41de3d8454cb37f0cd9cc3e79ec7c4af435)
- Globe-LFMC 2.0, Marta Yebra et al., Scientific Data (2024).
  [Project documentation](https://github.com/allenai/olmoearth_projects/blob/main/docs/lfmc.md)
- Task recipe measurements and data protocol.
  [Starter results](environment/baseline/starter/RESULTS.md),
  [source and development protocol](environment/data/PROTOCOL.md)

Retain the OlmoEarth Artifact License and the source attributions.
[OlmoEarth Artifact License](environment/baseline/LICENSE-OlmoEarth),
[data source attributions](environment/data/README.md)
