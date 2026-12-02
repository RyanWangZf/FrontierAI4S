# EEG Decoding

Electroencephalography (EEG) supports clinical diagnosis and brain-computer interfaces, but
EEG models can struggle to generalize across people, devices, electrode layouts, and tasks.
The agent trains one shared model on four cohorts covering clinical EEG events, dementia
diagnosis, left or right motor imagery, and eyes-open or eyes-closed resting state.

The model receives multichannel EEG windows and must return class probabilities for each window.
Each cohort is evaluated on people held out from training and development.

## Data

The agent gets labeled training and development evaluation splits for all four cohorts. The
splits contain NumPy arrays in microvolts and manifests with labels, subjects, and sessions.
The held-out test sets are private to the verifier.

| Cohort | Training / development / test windows | Source and terms |
| --- | ---: | --- |
| TUEV | 68,445 / 15,487 / 29,421 | TUH data use agreement. [TUH EEG Events](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/index.shtml) |
| AD65 | 3,774 / 1,343 / 1,376 | CC0. [OpenNeuro ds004504 derivatives](https://openneuro.org/datasets/ds004504) |
| OpenBMI | 12,800 / 4,400 / 4,400 | CC0. [GigaDB 100542](https://gigadb.org/dataset/100542) |
| Longitudinal | 28,523 / 8,418 / 10,028 | CC0. [OpenNeuro ds007176](https://openneuro.org/datasets/ds007176) |

`runner/prepare.sh` downloads and verifies the pinned releases, then stages development data
and verifier data in separate directories. It also fetches the two allowed Braindecode
checkpoints, released under BSD-3-Clause. [Materialization guide](environment/data/MATERIALIZE.md)

- AD65, OpenBMI, and Longitudinal are distributed together. [Public prepared release](https://huggingface.co/datasets/openssi-dev/frontierai4s-brain-computer-interface-decoding)
- TUEV access requires TUH authorization and repository approval. [Controlled Hugging Face release](https://huggingface.co/datasets/AI4Sci-BCI/AI4BCI_private_dataset)

## Workspace

- `/workspace/baseline/braindecode/` contains a starting recipe that reproduces the
  state-of-the-art CodeBrain method as a shared model trained within the one-H100, 48-hour
  budget. It also includes shared CBraMod and single-task EEGNet, ContraWR, CBraMod, and CodeBrain
  references, with training, inference, and publishing code. [Training commands](environment/baseline/braindecode/README.md)
- `/workspace/data/` holds the training and development evaluation splits and the allowed
  CBraMod and CodeBrain initialization checkpoints. `/workspace/evaluation/bci_score.py`
  applies the verifier metric to development predictions. [Data layout](environment/data/README.md)
- `/workspace/references/` documents checkpoint provenance and links to the model papers.
  [Checkpoint provenance and papers](environment/references/PRETRAINED_AUDIT.md)
- `/workspace/submission/` is where the agent publishes `infer.sh`, model code, configuration,
  and weights. `/workspace/research/` is writable space for training and experiments.
  [Submission contract](environment/contract.md)

## Evaluation

Balanced accuracy averages recall across classes. The verifier uses the official patient-disjoint
split for TUEV, averages window probabilities per patient for AD65, averages scores across
subjects for OpenBMI, and averages session scores within each subject and then across subjects
for Longitudinal. It scales each track so chance is 0 and perfect accuracy is 1, then averages
the four scores and clips the result to the range from 0 to 1.

The separate verifier checks that the submission follows the checkpoint policy and runs
`infer.sh` offline on unlabeled windows from one held-out subject and recording session at a time.

| Reference | Raw score |
| --- | ---: |
| Trivial control (constant class) | 0.0 |
| Starting recipe (CodeBrain, five-seed shared pretrained starter) | 0.4173809789123482 |
| Frontier reference (EEGDM + CNN–NFNet + DGIFE + CodeBrain) | 0.6086197627196381 |

The frontier reference is the strongest existing model on the same held-out test sets and metric.
On the leaderboard, the trivial control maps to 0, the frontier reference to 0.5, and the best
possible metric value to 1.

## Limitations

Recording-level overlap between the unlabeled TUEG pretraining corpus and the TUEV evaluation
set remains unverified for the allowed checkpoints. [Checkpoint provenance](environment/references/PRETRAINED_AUDIT.md)

## Running

From the repository root, follow the runner setup and export `HF_TOKEN` for a Hugging Face account
approved to access the controlled release. [Repository README](../../README.md) · [Evaluation setup](../../EVALUATING.md)

```bash
runner/prepare.sh brain-computer-interface-decoding "$EVAL_ROOT/data/brain-computer-interface-decoding"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=64 AGENT_MEMORY_MB=131072 \
  runner/run.sh brain-computer-interface-decoding
```

## Citation and licenses

Reference models and evaluation papers

- EEGNet. Lawhern, V. J., et al. (2018). *Journal of Neural Engineering*, 15(5), 056013. [EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces](https://doi.org/10.1088/1741-2552/aace8c)
- ContraWR. Yang, C., Xiao, C., Westover, M. B., and Sun, J. (2023). *JMIR AI*, 2, e46769. [Self-Supervised Electroencephalogram Representation Learning for Automatic Sleep Staging: Model Development and Evaluation Study](https://doi.org/10.2196/46769)
- CBraMod. Wang, J., et al. (2025). *International Conference on Learning Representations (ICLR)*. [CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding](https://arxiv.org/abs/2412.07236)
- CodeBrain. Ma, J., et al. (2026). *International Conference on Learning Representations (ICLR)*. [CodeBrain: Bridging Decoupled Tokenizer and Multi-Scale Architecture for EEG Foundation Model](https://arxiv.org/abs/2506.09110)
- LaBraM. Jiang et al. (2024). “Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI.” *ICLR*.
- EEGPT. Wang et al. (2024). “EEGPT: Pretrained Transformer for Universal and Reliable Representation of EEG Signals.” *NeurIPS*.

Original datasets

- TUEV. Harati, A., Golmohammadi, M., Lopez, S., Obeid, I., and Picone, J. (2015). *IEEE Signal Processing in Medicine and Biology Symposium (SPMB)*, pp. 1–4. [Improved EEG Event Classification Using Differential Energy](https://doi.org/10.1109/SPMB.2015.7405421)
- AD65. CC0. [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504)
- OpenBMI. Lee, M.-H., et al. (2019). *GigaScience*, 8(5), giz002. [EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy](https://doi.org/10.1093/gigascience/giz002)
- Longitudinal Eyes. CC0. [OpenNeuro ds007176](https://openneuro.org/datasets/ds007176)

The original dataset terms apply. The bundled CBraMod preprocessing references are MIT-licensed. [Upstream license](environment/data/cbramod_reference/LICENSE)
