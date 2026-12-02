# DNA Sequence to Function

Most human DNA does not encode proteins. Predicting how that DNA regulates gene activity helps explain why variants outside protein-coding regions can affect cells and contribute to disease.

The agent trains one model on AlphaGenome's public data and split. The model reads 1,048,576 bases of human DNA and predicts 5,930 functional genomics tracks across 11 output families. The same model predicts the effects of genetic variants and perturbations.

## Data

The task uses AlphaGenome's public training records and evaluation tables (CC BY 4.0), Borzoi's fold definitions, TraitGym variant data (MIT), the GRCh38.p13 reference genome and GENCODE v46 annotations.

| Available to the agent | Contents |
| --- | --- |
| Training | All 41,020 eligible intervals from folds 2 through 7, with 8-bit targets |
| Development | 200 fold 0 intervals with full-precision targets and 2,697 labeled variant and perturbation queries |

The held-out test set is reserved for the verifier. It contains 1,000 fold 1 intervals and 6,587 variant and perturbation queries. The starting recipe and evaluation use the human tracks from AlphaGenome's `FOLD_0` split.

The runner downloads the pinned prepared release and verifies every archive. The materialization guide also documents how to rebuild from upstream sources. [runner/prepare.sh](../../runner/prepare.sh), [Materialization guide](environment/data/MATERIALIZE.md), [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-genome-sequence-to-function).

## Workspace

- `/workspace/baseline/alphagenome-reference/` contains the 215.3-million-parameter reproduction of the AlphaGenome recipe. It trains on the full training split in about 4 hours on eight H100 GPUs, within the task's 48-hour budget. It includes a data loader, multi-GPU training, inference and packaging code. [Starting recipe](environment/baseline/alphagenome-reference/README.md).
- `/workspace/references/` describes AlphaGenome, Borzoi, Enformer and TraitGym and points to the related methods and papers. [Reference models and papers](environment/references/README.md), [AlphaGenome research code](https://github.com/google-deepmind/alphagenome_research/tree/eecf3d60234dda0428f5f083d22e518b72487ce0).
- `/workspace/evaluation/` provides the track and variant scorers for development. The contract specifies both executable entry points and the required outputs in `/workspace/submission/`. [Submission contract](environment/contract.md).

## Evaluation

The score gives equal weight to functional track prediction and variant and perturbation effects. The track score uses Pearson correlation on transformed signals and gives equal weight to five biological modalities. The variant score measures performance above a constant predictor and gives equal weight to five branches. The verifier averages the two scores and clips the result to the range from 0 to 1.

The verifier runs the submission's `infer.sh` and `perturb.sh` offline. It validates and seals both outputs, then a separate grader checks their hashes and scores them against the held-out targets and labels.

| Reference point | Raw score |
| --- | ---: |
| Trivial control | 0.000 |
| 215.3M task starter | 0.212 |
| Frontier reference (AlphaGenome Fold 0 + CADD on two TraitGym panels) | 0.676 |

All three scores use the same held-out test and metric. On the leaderboard, the trivial control maps to 0, the frontier reference maps to 0.5, and the metric's best value maps to 1.

## Running

Set up the runner and your agent credentials, then run these commands from the repository root. Allow about 450 GB to prepare the data. The example uses the leaderboard's 48-hour, one-H100 session with a five-minute submission window. [Repository setup](../../README.md), [Evaluation guide](../../EVALUATING.md).

```bash
runner/prepare.sh genome-sequence-to-function /data/genome-sequence-to-function
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 GPU_IDS=0 \
  AGENT_CPUS=22 AGENT_MEMORY_MB=229376 runner/run.sh genome-sequence-to-function
```

## Limitations

The benchmark covers one human fold split. Dense signals are scored in 128-base bins, and splicing variant scores use changes in splice-site probabilities. The public data mask GTEx RNA-seq tracks, so the benchmark uses ENCODE RNA-seq tracks for eQTL readouts. TraitGym and bQTL loci are drawn genome-wide and may overlap training windows.

## Citation and licenses

- Avsec et al., *Advancing regulatory variant effect prediction with AlphaGenome*, Nature 649 (2026). The data and evaluation tables are CC BY 4.0.
- Linder et al., Borzoi, Nature Genetics 57 (2025), for the fold BED.
- Benegas et al., TraitGym (2025, MIT).
- GENCODE v46.
- See the repository license for the task code.
