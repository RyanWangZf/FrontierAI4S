# Disease Risk Prediction

Train one neural model to predict serious new disease after hospital discharge using MIMIC-IV. The
model receives demographics, diagnoses, lab results, prescriptions and medication administrations
available by a patient's second eligible live adult discharge. It outputs cumulative probabilities
of a first recorded inpatient diagnosis for each of 262 diseases and of death at 13 horizons from
30 to 365 days.

The score measures how many next-year cases the model could reach if a hospital could follow up
with only one in twenty discharged patients.

## Data

The task uses MIMIC-IV 3.1 under the PhysioNet Credentialed Health Data License and Data Use
Agreement. The agent receives 68,175 training patients with labels and validity masks, plus 3,915
development patients for local evaluation. The held-out test set of 11,424 patients is private to
the verifier.

The pinned Hugging Face release requires authorized MIMIC-IV access and approval for the derived
data. The runner fetches it and deterministically prepares separate development and verifier trees.
[Hugging Face release](https://huggingface.co/datasets/ScienceRSI/natural-disease-progression/tree/f7da2d06295f1ed614de0ceb5619b3f72dbaedd7) · [`runner/prepare.sh`](../../runner/prepare.sh) · [Materialization guide](environment/data/MATERIALIZE.md)

## Workspace

- The starting recipe reproduces the multimodal neural model with learned cumulative hazards
  and trains within the task budget. [Temporal GRU recipe](environment/baseline/temporal-gru/README.md)
- The references include the Delphi generative transformer implementation with synthetic demo
  data and a scaffold for data loading, training and inference.
  [Reference directory](environment/references/README.md)
- The development scorer uses the supplied validation inputs and labels. The submission contract
  specifies the offline inference package and prediction format.
  [Development scorer](environment/evaluation/score.py) · [Submission contract](environment/contract.md)

## Evaluation

For each serious disease endpoint, the verifier ranks eligible patients by predicted 365-day risk
and counts the share of cases among the top 5%. Patients must have complete follow-up, a valid
label and no recorded history of the condition or a direct precursor. The raw score,
`panel_recall_at_5pct`, is mean recall across the 17 endpoints with at least 20 eligible cases.
The verifier runs the submission on held-out inputs, seals its predictions and scores them in a
separate service with the labels. [Verifier details](tests/README.md)

| Reference | Model | Raw score |
| --- | --- | ---: |
| Trivial control | Age and sex risk table | 0.113 |
| Starting recipe | Temporal GRU | 0.236 |
| Frontier reference | TabPFN-3.5, author-default ensemble | 0.307 |

All three scores use the same held-out set and metric. The leaderboard maps the trivial control
to 0, the frontier reference to 0.5 and the best possible raw score of 1 to a leaderboard score of 1.

## Running

Set up the runner and agent, then run these commands from the repository root. Set `HF_TOKEN` to a
token with access to the controlled release. [Runner setup](../../EVALUATING.md)

```bash
runner/prepare.sh natural-disease-progression /data/natural-disease-progression
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
export HOURS=48 GRACE_SECONDS=300
export AGENT_CPUS=64 AGENT_MEMORY_MB=131072
AGENT_KIND=codex runner/run.sh natural-disease-progression
```

## Limitations

MIMIC-IV reflects care and coding at a single hospital system. The endpoint measures recorded
inpatient diagnoses. Training labels from the ICD-9 era are incomplete. Validation and test
patients come from the ICD-10 era. The reward measures ranking at a fixed alert budget, while
probability calibration is reported separately.

## Citation and licenses

- MIMIC-IV 3.1, Johnson et al., PhysioNet. The PhysioNet Credentialed Health Data License 1.5.0
  and Data Use Agreement apply. The task repository contains no MIMIC rows.
  [doi:10.13026/kpb9-mt58](https://doi.org/10.13026/kpb9-mt58)
- CMS 2018 General Equivalence Mappings are a US government work.
  [Mapping archive](environment/data/cms-2018-gem.zip)
- Shmatko et al., *Learning the natural history of human disease with generative transformers*,
  Nature (2025). The Delphi code is MIT-licensed. The Delphi-2M weights are not included.
  [Paper](https://doi.org/10.1038/s41586-025-09529-3) · [Upstream license](environment/references/delphi/LICENSE.upstream)
- For task code, see the repository license.
