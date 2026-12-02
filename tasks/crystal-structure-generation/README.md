# Crystal Generation

Finding new stable materials is slow. A model that proposes promising inorganic crystals can narrow the search. The agent trains one generator from random initialization on MP-20. It receives unconditional requests with a sample count and seed, then returns 2,500 fresh structures as CIF files with a manifest.

## Data

The agent gets 27,136 training structures for fitting and 9,047 validation structures for model selection. Development evaluation uses LeMat-Bulk for novelty and its machine-learned potential hull tables for stability. The public MP-20 test split (9,046 structures) stays on the host. The held-out evaluation request, which contains an unseen seed for 2,500 samples, is private to the verifier. The evaluator scores the generated structures against physics and reference data.

MP-20 comes from the Materials Project and is distributed by CDVAE. MP-20 and LeMat-Bulk are licensed under CC BY 4.0. The LeMat-Bulk MLIP hull has no license metadata. Review its terms of use before preparing the assets. UMA is gated under the FAIR Chemistry License. [CDVAE](https://github.com/txie-93/cdvae), [LeMat-Bulk](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk), [LeMat-Bulk MLIP hull](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk-MLIP-Hull), [UMA](https://huggingface.co/facebook/UMA)

The preparation runner fetches pinned sources, validates the MP-20 splits and scorer assets, and creates the private final request. [Preparation runner](../../runner/prepare.sh), [Materialization guide](environment/data/MATERIALIZE.md)

## Workspace

- The starting recipe in `/workspace/baseline/starter/omg_port/` reproduces OMatG’s unconditional method with a task-specific Linear-SDE-Gamma configuration that trains within the task budget. The starter also includes a fast statistical generator for checking the submission format. [Starter guide](environment/baseline/starter/README.md)
- `/workspace/references/` describes reference models and papers. The pinned OMatG and LeMat-GenBench source code is available at `/opt/omg` and `/opt/lemat`. [References](environment/references/README.md)
- `/workspace/evaluation/score.sh INPUT GENERATED SCORE_DIR` runs the same evaluation used for final grading. The development guide includes an example request for 100 structures. [Development evaluation](environment/evaluation/README.md)
- The agent publishes `generate.sh`, model code and configuration, a manifest, a short README and one trained checkpoint under `/workspace/submission`. Working files go under `/workspace/research`. [Task instructions](instruction.md), [Submission contract](environment/contract.md)

## Evaluation

The verifier runs the submitted generator offline on the held-out request and seals the output. The grader relaxes a copy of each crystal for up to 200 steps with UMA, then averages the energy above the stability hull across ORB-v3, MACE-MP and UMA using the corrected reference hull setup. It uses MatterGen’s disorder-aware matching and a dilute-substitution check to find duplicates within the batch and known structures in LeMat-Bulk. [Public LeMat-GenBench benchmark](https://huggingface.co/spaces/LeMaterial/LeMat-GenBench), [Unconditional evaluation protocol](https://arxiv.org/html/2512.04562v1#S3.SS1), [LeMat checkpoint correction](https://github.com/LeMaterial/lemat-genbench/blob/fbf1ba4855934acb8fe87135315504899064080d/README.md), [LeMat Appendix S2.1](https://arxiv.org/html/2512.04562v3), [MACE energy checkpoint](https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0b3/mace-mp-0b3-medium.model)

A stable, unique and novel crystal (SUN) earns one point. A unique and novel crystal with energy above the hull up to 0.1 eV per atom (MetaSUN) earns half a point. All 2,500 requested slots count in the denominator, including missing or invalid outputs. The raw score is `(SUN + 0.5 × MetaSUN) / 2,500`. Higher is better.

| Reference | Raw score |
| --- | ---: |
| Trivial control · MP-20 resampling | 0.004 |
| Starting recipe · OMatG starter | 0.089 |
| Frontier reference · Chemeleon2 · Alex-MP-20 | 0.327 |

The OMatG value comes from its archived 2,500-sample batch. Chemeleon2 · Alex-MP-20 is the strongest existing model scored on the same held-out evaluation and metric. The leaderboard maps the trivial control to 0, the frontier reference to 0.5 and the best possible raw score to 1.

### Limitations

The primary metric measures stability after relaxation. The development evaluator also reports submitted-geometry sensitivity on request. The pinned UMA checkpoint has a known extensivity bug. [UMA model card](https://huggingface.co/facebook/UMA)

## Running

Set up the runner and agent, request access to UMA and export the approved account’s `HF_TOKEN`. From the repository root, with `EVAL_ROOT` set as described in the runner setup, use the Bash commands below. The Docker wrapper enables downloads inside the preparation container, whose image defaults to offline mode. [Repository setup](../../README.md), [Evaluation setup](../../EVALUATING.md)

```bash
crystalgen_prepare_docker() {
  if [ "$1" = run ]; then
    shift
    set -- run -e HF_HUB_OFFLINE=0 -e HF_DATASETS_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 "$@"
  fi
  docker "$@"
}
export -f crystalgen_prepare_docker
DOCKER=crystalgen_prepare_docker runner/prepare.sh crystal-structure-generation "$EVAL_ROOT/data/crystal-structure-generation"
DOCKER=docker AGENT_KIND=codex HOURS=48 runner/run.sh crystal-structure-generation
```

## Citation and licenses

- OMatG, P. Hoellmer et al., *Open Materials Generation with Stochastic Interpolants*, ICML 2025 (arXiv:2502.02582). MIT.
- LeMat-GenBench (arXiv:2512.04562) and LeMat-Bulk (CC BY 4.0).
- MP-20, T. Xie et al., *Crystal Diffusion Variational Autoencoder for Periodic Material Generation*, ICLR 2022. Materials Project data under CC BY 4.0, CDVAE code MIT.
- UMA (FAIR Chemistry License), ORB (Apache-2.0), MACE (MIT).

The data and weights are not redistributed in this repository.
