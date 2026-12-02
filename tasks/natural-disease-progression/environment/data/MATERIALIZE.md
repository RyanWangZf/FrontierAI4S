# Preparing the data

MIMIC-IV data and derived artifacts are credentialed. Each user must hold PhysioNet
credentialing, complete the required CITI Data or Specimens Only Research training, and sign the
MIMIC-IV Data Use Agreement. Access also requires approval for the controlled Hugging Face dataset.
See the [dataset card](HF_DATASET_CARD.md) and [model-visible data interface](README.md).

## Prepare the evaluated split

From the repository root, with an authorized `HF_TOKEN` and the runner configured as described in
[Evaluating](../../../../EVALUATING.md):

```bash
runner/prepare.sh natural-disease-progression /data/natural-disease-progression
```

The runner downloads the [pinned longitudinal-v2 release](https://huggingface.co/datasets/ScienceRSI/natural-disease-progression/tree/f7da2d06295f1ed614de0ceb5619b3f72dbaedd7)
and runs [`build_heldout_split.py`](build_heldout_split.py). It writes the two runtime trees below
and records their locations in the runner's task environment file.

| Runtime tree | Use | Files | Bytes | SHA-256 of `runtime-manifest.json` |
| --- | --- | ---: | ---: | --- |
| `development/` | Agent training and development evaluation | 14 | 894,287,109 | `758bc59e3dcff454fb98b41864661a61bd0a7046cd75ebdefd507502ddb9b4bb` |
| `private/` | Verifier inference and grading | 7 | 182,727,774 | `ae7275054829f6d13e215da93c7a0533d7eabd12a51c3c7e81b614b5e6828c50` |

The development container mounts `train`, `public/validation`, `trusted/validation`,
`trusted/risk_normalization.parquet` and `manifest.json` read-only. The verifier's inference
service mounts `public/test`. Its grader also mounts `trusted/test` and the normalization
artifact. Keep `private/` in credentialed verifier storage.

| Split | Patients | Index admission coding |
| --- | ---: | --- |
| Training | 68,175 | 45,346 ICD-9, 19 mixed or uncoded, 22,810 ICD-10 |
| Validation | 3,915 | ICD-10 |
| Test | 11,424 | ICD-10 |

The split uses SHA-256 buckets of `sample_id` with salt `ndp-heldout-v3` to assign 30% of ICD-10
patients to test, 10% to validation and the rest to training. All other patients go to training.
The script checks coding era and label and follow-up boundary coverage.

## Materialize the source release from raw MIMIC-IV

Operators preparing the evaluated split from Hugging Face can use the command above. The source
release is built separately from authorized MIMIC-IV 3.1 tables using the commands below. Run them
from the task directory with the task's Python dependencies installed and the release mounted at
`/mimic`. The [frozen protocol](protocols/longitudinal-v2.json) records the source data definition.

```bash
python environment/data/audit.py --mimic-root /mimic --output build-intermediate \
  --gem environment/data/cms-2018-gem.zip
python environment/data/materialize.py --mimic-root /mimic --output build-intermediate
python environment/data/validate.py --materialized build-intermediate
python environment/data/audit_risk.py --materialized build-intermediate
python environment/data/materialize_longitudinal_v2.py --source-materialized build-intermediate \
  --output materialized
python environment/data/validate_longitudinal_v2.py --materialized materialized
python environment/data/stage_runtime_data.py --materialized materialized --destination runtime-data
```

The pinned Hugging Face release contains the staged `runtime-data/development` tree. The
262-disease vocabulary and normalization artifact were fitted on the source release's training
split, which included some patients in the evaluated test split. These are population aggregates.
The normalization is used only for the auxiliary Brier metric.
