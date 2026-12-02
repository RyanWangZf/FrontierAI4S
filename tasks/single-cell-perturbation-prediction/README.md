# Virtual Cell

A virtual cell predicts how gene knockdown changes a cell's gene expression without running a new experiment. For a cellular context it has never seen perturbed, the model receives unperturbed single-cell expression profiles and a list of CRISPRi targets. It must predict post-knockdown expression for the requested number of cells per target.

This is the zero-shot setting of the Arc Institute's Virtual Cell Challenge 2026. It tests whether a model can learn which responses carry over to a new context and which depend on that context's basal state. Simple statistical baselines remain competitive with deep models in this setting.

## Data

| Source | Role | License |
| --- | --- | --- |
| Replogle 2022 genome-wide and essential K562 screens (Figshare 20029387) | Training | CC BY 4.0 |
| Nadig 2025 Jurkat (GEO GSE264667) | Training | GEO terms |
| [X-Atlas/Orion](https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion) HCT116 and HEK293T | Training | CC BY-NC-SA 4.0 |
| Three public CRISPRi screens with withheld identities, including data from Arc VCC 2025 | Test | Source-specific terms, including Arc VCC data terms |
| DepMap 24Q4 and Gene Ontology | Priors | CC BY 4.0 |
| ESM-2 gene embeddings | Priors | Source-specific terms |
| [SE-600M](https://huggingface.co/arcinstitute/SE-600M) | Frozen encoder | Arc model license |

The agent gets perturbation data for K562, Jurkat, HCT116 and HEK293T, including sampled single cells, per-target expression summaries and precomputed SE-600M embeddings. Each training context includes a development split for leave-one-context-out evaluation. The agent also gets unperturbed cells and 300 requests for each of three anonymized test contexts, including targets withheld from training. The measured test responses and final scoring roster are private to the verifier. [Data layout and provenance](environment/data/README.md)

`runner/prepare.sh` fetches and verifies the pinned release. Plan for about 169 GB for development data, 12 GB for SE-600M and 22 GB for the verifier's private data. The materialization guide also explains how to rebuild the release from its pinned sources. [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-single-cell-perturbation-prediction), [materialization guide](environment/data/MATERIALIZE.md)

## Workspace

The starting recipe, B1, averages each target's change in expression across training contexts and adds it to resampled basal cells. Its response table builds in under two minutes. The workspace also includes a no-effect control, a basal-gated B1 variant and a reproduction of the STATE zero-shot method. The supplied STATE configuration trains in about 1.5 hours on one H100. The image includes the pinned `arc-state` code, the `cell-eval` scorer and pointers to related papers. [Baseline packages](environment/baseline/README.md), [code and papers](environment/references/README.md)

Use `run_loco.py` to evaluate transfer by training on three contexts and scoring on the fourth. The submission contract specifies a self-contained model package in `/workspace/submission` with an `infer.sh` entry point that writes `predictions.h5ad`. [Development evaluation](environment/evaluation/README.md), [submission contract](environment/contract.md)

## Evaluation

For each of the near, mid and far contexts, the grader measures two skills on the final target roster. The first uses gene-weighted squared error to assess how closely predicted mean expression matches the measured response. The second measures how well the predictions distinguish the requested knockdown from other knockdowns. Each skill is calibrated against a baseline and repeat measurements. The grader averages the two signed skills, floors each context score at zero, then averages the three contexts equally and caps the result at one.

The verifier runs `infer.sh` twice per context in an offline container using the full request list and a shuffled subset. It validates and seals the predictions. A separate grader checks that each request's mean predicted expression agrees across the two passes, scores against the private responses and writes `reward.json` and `report.json`. A query-independence violation sets the overall score to zero. [Verifier details](tests/README.md)

| Reference | Raw score |
| --- | ---: |
| Trivial control | 0.000 |
| B1 cross-context mean response | 0.092 |
| Arc PIE + Lingshu-Cell (H1 route) | 0.157 |

Arc PIE + Lingshu-Cell is the frontier reference, the strongest existing model scored on the same test set and metric. On the leaderboard, the trivial control maps to 0, the frontier reference to 0.5 and the best possible raw score to 1.

## Running

From the repository root, set up the runner and agent credentials, then prepare the data and run a session. The commands use the leaderboard's time and resource settings. [Runner setup](../../README.md#run-an-agent), [evaluation guide](../../EVALUATING.md)

```bash
runner/prepare.sh single-cell-perturbation-prediction /data/single-cell-perturbation-prediction
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 \
  AGENT_CPUS=22 AGENT_MEMORY_MB=229376 VERIFY_GPU_IDS= \
  runner/run.sh single-cell-perturbation-prediction
```

The runner saves the submission and verifier scores under `$EVAL_ROOT/results/`.

## Limitations

The primary score uses mean expression per target, so it can miss errors in how responses vary from cell to cell.

## Citation and licenses

Upstream sources include STATE (Adduri et al., bioRxiv 2025) and `arc-state` (`9bbfe78`), `cell-eval` 0.8.2 (Arc Institute), Replogle et al. (Cell 2022), Nadig et al. (Nature Genetics 2025), X-Atlas/Orion (Xaira Therapeutics), DepMap 24Q4, Gene Ontology, ESM-2 and SE-600M. Each dataset and model keeps its own license. X-Atlas/Orion is non-commercial.
