# Molecular Pretraining

Measured data for any one molecular property is scarce. A molecular encoder trained on a large collection of
structures can learn representations that transfer to properties with few labeled examples.

The agent receives molecules with 3D conformers, pretrains an encoder from scratch, and submits a package with
its weights and architecture. The verifier gives the encoder a short, fixed fine-tune on each of 24 regression
tasks, from quantum-chemical properties to endpoints from drug-discovery campaigns.

## Data

The pretraining corpus contains about 126 million molecules from the first 12 shards of the Uni-Mol2 dataset
(Apache-2.0). Preparation removes molecules that match any evaluation molecule by InChIKey connectivity. The agent
gets the filtered training corpus and a 100,000-molecule pretraining validation set.
[Uni-Mol2 dataset on Hugging Face](https://huggingface.co/datasets/dptech/unimol2-dataset).

The downstream data come from QM9 in the Uni-Mol fine-tune release, COMPAS-1D (CC BY 4.0),
OpenADMET-ExpansionRx (CC BY 4.0), and ASAP Discovery antiviral-ADMET-2025 (CC0). The agent gets the downstream
training and validation splits for development evaluation. The held-out test inputs and labels are private to
the verifier during a run.
[ExpansionRx dataset on Hugging Face](https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data).

The runner rebuilds the data from pinned public sources and verifies the prepared files against checksums.
[Preparation script](../../runner/prepare.sh) · [Data preparation guide](environment/data/MATERIALIZE.md) ·
[Split and format details](environment/data/README.md).

## Workspace

- The starting recipe reproduces the Uni-Mol2 84M method with a shortened 30,000-update pretraining schedule
  that fits within the task budget. It includes scripts to train the encoder and publish the package.
  [Starting recipe](environment/baseline/unimol2-ref/README.md).
- The workspace includes the official Uni-Mol2 and Uni-Core code, plus notes on the Uni-Mol2 paper and released
  reference models. The task requires training from scratch.
  [Reference notes](environment/references/README.md) · [Released Uni-Mol2 models](https://huggingface.co/dptech/Uni-Mol2).
- Development evaluation runs the verifier's fine-tune code and scores predictions on the validation split.
  [Development evaluation](environment/evaluation/README.md).
- The submission goes in `/workspace/submission` and includes `encoder.json` and `checkpoint.pt`.
  The encoder may have at most 90 million parameters, excluding prediction heads.
  [Submission contract](environment/contract.md).

## Evaluation

Relative absolute error is the model's mean absolute prediction error divided by the error of predicting the
mean of the true values. The verifier averages this error across tasks within each group to get MA-RAE, then
weights QM9, COMPAS-1D, ExpansionRx, and ASAP equally. The raw score is `1 / (1 + mean MA-RAE)`.
Lower error gives a higher score, with 1 as the best value.

The verifier checks the submitted encoder, fine-tunes it for 15 epochs per task, and uses the best validation
epoch to predict the complete held-out test splits. A separate grader compares the sealed predictions with
the private labels. [Verifier](tests/README.md).

| Reference point | Raw score |
| --- | ---: |
| Trivial control | 0.470 |
| Uni-Mol2 starter | 0.698 |
| Uni-Mol2 1.1B + blind ADMET specialists (frontier reference) | 0.761 |

The frontier reference is the strongest existing model scored on the same test sets and metric. The leaderboard
maps the trivial control to 0, the frontier reference to 0.5, and the metric's best value to 1.

## Running

Set up the runner and your agent credentials, then run these commands from the repository root. The run uses the
leaderboard's 48-hour, one-H100 development budget. The separate verifier uses eight H100s.
[Repository setup](../../README.md) · [Evaluation guide](../../EVALUATING.md).

```bash
export EVAL_ROOT=/large/persistent/disk/frontierai4s DOCKER=docker
runner/prepare.sh molecular-pretraining-transfer /data/molecular-pretraining-transfer
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"

AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=22 AGENT_MEMORY_MB=229376 \
  VERIFY_GPU_IDS= runner/run.sh molecular-pretraining-transfer
```

## Limitations

Development scores can be optimistic because the same validation split selects the fine-tuning epoch and
scores its predictions. The small ASAP test sets also make scores sensitive to the single fine-tuning seed.
Test labels are public upstream and are withheld from the offline agent during evaluation.

## Citation and licenses

- Uni-Mol2 (Ji et al., 2024) and its dataset (Apache-2.0).
- Uni-Mol (Zhou et al., ICLR 2023, MIT license for the code).
- QM9 (Ramakrishnan et al., 2014).
- COMPAS-1D (Wahab and Gershoni-Poranne, CC BY 4.0).
- OpenADMET-ExpansionRx (Expansion Therapeutics / OpenADMET, CC BY 4.0).
- ASAP Discovery antiviral-ADMET-2025 (CC0).
