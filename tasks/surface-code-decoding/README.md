# Quantum Error Correction

Quantum processors store information in logical qubits that need protection from physical noise. A surface-code decoder uses repeated noisy measurements to predict whether an error flipped the stored logical qubit. Better decoding lowers the logical error rate and helps preserve the encoded information.

The agent trains a decoder on Sycamore surface-code memory experiments. It receives detection events from repeated stabilizer measurements, the ideal circuit geometry and an opaque shot ID. Its submission is a self-contained trained decoder that outputs a logical-flip probability for each shot.

## Data

The Google Quantum AI Sycamore memory experiments cover code distances three and five, X and Z bases, and odd round counts from 1 to 25. The read-only development data contains 2,584,400 labeled training shots, 665,600 labeled validation shots, ideal circuits and detector error models for simulation. The data is licensed under CC BY 4.0. [Zenodo source](https://zenodo.org/records/6804040) · [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-surface-code-decoding)

The held-out 3,250,000 shots are reserved for the verifier during a run. The inference service receives inputs only, and a separate trusted grader receives the private labels. The historical test data is available from the public upstream source.

The runner downloads the pinned role archives and verifies their sizes, checksums and contents. [Preparation script](../../runner/prepare.sh) · [Materialization guide](environment/data/MATERIALIZE.md)

## Workspace

The starting recipe reproduces the AlphaQubit method from scratch. It trains ten specialists, one per geometry and measurement basis, using simulated pretraining followed by fine-tuning on Sycamore training shots. The recipe fits the task's 48-hour budget with eight H100 GPUs. [Starting recipe](environment/baseline/alphaqubit/README.md)

The workspace includes the training and packaging code, the baseline's results, a submission template without weights, and references to AlphaQubit and classical decoders. Agents can score their models on the validation split using the verifier's scoring code. The submission contract specifies the files and inference interface for `/workspace/submission`. [References](environment/references/README.md) · [Development evaluation](environment/evaluation/README.md) · [Submission contract](environment/contract.md)

## Evaluation

The verifier runs the relocated submission on one GPU for up to one hour without network access. The trusted grader compares the predictions with the held-out labels. Under the archived hard-decision protocol, a probability of at least 0.5 counts as a predicted flip. The raw score is one minus the mean logical failure probability, giving equal weight to distances three and five. Within each distance, the grader averages over round counts within each geometry and basis group, then averages over groups.

| Reference point | Raw score |
| --- | ---: |
| Trivial control | 0.582 |
| Starting recipe (task AlphaQubit reproduction) | 0.756 |
| Frontier reference (AlphaQubit official 20-model ensemble) | 0.768 |

The frontier reference is the strongest existing model on the same held-out shots and metric. The leaderboard maps the trivial control to 0, the frontier reference to 0.5 and the metric's best value to 1. The verifier reports the raw score as the task reward.

## Running

From the repository root, follow the setup instructions for Docker and agent credentials, set `EVAL_ROOT`, and provide an `HF_TOKEN` authorized to read the private grader archive. [Repository setup](../../README.md#run-an-agent) · [Evaluation guide](../../EVALUATING.md)

```bash
runner/prepare.sh surface-code-decoding /data/surface-code-decoding
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 runner/run.sh surface-code-decoding
```

## Citation and licenses

- AlphaQubit (Nature, 2024) provides the scientific architecture and training target. The task implementation is an independent reproduction. [Paper](https://www.nature.com/articles/s41586-024-08148-8)
- Google Quantum AI's Sycamore experimental data is licensed under CC BY 4.0. [Zenodo 6804040](https://zenodo.org/records/6804040) · [Data notice](environment/data/NOTICE.md)
- PyMatching provides executable minimum-weight perfect matching and correlated matching comparisons. [Upstream code](https://github.com/oscarhiggott/PyMatching)
- QRENND (Physical Review Research, 2025) provides the retained secondary LSTM implementation. [Paper](https://doi.org/10.1103/PhysRevResearch.7.013029) · [Upstream Apache 2.0 license](environment/baseline/alphaqubit/baselines/reference/LICENSE)
