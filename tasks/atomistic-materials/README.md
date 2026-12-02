# Atomistic Materials

Atomistic simulations need energies and forces for many structures, and direct quantum calculations are often too slow. Train one interatomic potential from random initialization that takes atomic species, positions and a periodic cell and predicts total energy, forces and stress.

The same model serves eight evaluation suites covering stability screening, phonons, elasticity, thermal conductivity, metal-organic framework mechanics, amorphous solids, surface cleavage and lithium migration. The training sources use different density functional theory settings and energy scales, and a gain on one property can come at the expense of another.

## Data

The agent gets 42.4 million labeled frames from MPtrj (MIT), sAlex and sampled OMat24 (CC BY 4.0), and MatPES-PBE (BSD-3-Clause). It also gets a filtered starter sample with 498,841 training frames and 4,995 labeled development frames, plus 4,312 labeled physics validation cases across the eight suites. The training pool excludes evaluation compositions and parent materials, with an exception for common AM26 amorphous compositions. [Data sources and terms](environment/data/README.md)

The 9,071 held-out test cases are private to the verifier at run time. The prepare runner installs the files from the pinned Hugging Face release and verifies their checksums. [Pinned public release](https://huggingface.co/datasets/openssi-dev/frontierai4s-atomistic-materials/tree/26a96b74b6423b9ca2d92202f7396777209b7d40) · [Prepare script](../../runner/prepare.sh) · [Materialization guide](environment/data/MATERIALIZE.md)

## Workspace

The starting recipe reproduces the UMA-S architecture with a conservative energy, force and stress head and trains within the budget on the filtered starter sample. It fits energy offsets and normalization on training frames only. The workspace includes code and papers describing reference models, comparison recipes and the verifier's own development evaluation drivers. Reference checkpoints stay outside the agent workspace, and training starts from random weights. [Starting recipe](environment/baseline/uma-s-pretrain/README.md) · [Reference models and papers](environment/references/README.md) · [Development evaluation](environment/evaluation/README.md)

Submit one ASE calculator package in `/workspace/submission` with a `make_calculator` entry point, its weights and supporting code, and a README describing the model and its validation results. [Instructions](instruction.md) · [Submission contract](environment/contract.md)

## Evaluation

The verifier runs all eight simulations with the submitted calculator on held-out structures. A separate grader compares the sealed predictions with the test references. Each suite measures improvement over a fixed zero-force control, with the dispersion correction included in the control for framework mechanics. The verifier averages the eight signed skill scores equally and clips the result to the interval from 0 to 1. Higher is better.

| Reference point | Raw score |
| --- | ---: |
| Trivial control | 0.000 |
| From-scratch UMA-S starter (validation estimate) | 0.750 |
| EquFlashV2 + Prophet + UMA-S-1.1 (frontier reference) | 0.886 |

The frontier reference is the strongest existing model reference scored on the same test set and metric. On the leaderboard, the trivial control maps to 0, the frontier reference to 0.5 and the metric's best value to 1.

## Running

Run these commands from the repository root after configuring the runner and agent credentials.

```bash
runner/prepare.sh atomistic-materials /data/atomistic-materials
export MOUNT_ROOTS="${MOUNT_ROOTS:-} /data"
AGENT_KIND=codex HOURS=48 runner/run.sh atomistic-materials
```

[Runner setup](../../README.md#run-an-agent) · [Leaderboard settings and GPU configuration](../../EVALUATING.md)

## Limitations

The thermal conductivity and framework mechanics panels are small. The headline phonon term measures mean frequency, so it can miss errors elsewhere in the vibrational spectrum.

## Citation and licenses

Cite UMA and OMat24, MPtrj and CHGNet, MatPES, Matbench Discovery and WBM, MDR, PhononDB, MOFSimBench, AM26, the cleavage benchmark and LiTraj. Matbench Discovery, WBM, MDR and the PhononDB conductivity reference carry the MIT and CC BY 4.0 terms documented with Matbench Discovery. MOFSimBench and LiTraj are MIT, and the cleavage benchmark is CC BY 4.0. AM26 has no license file at its pinned commit. UMA weights and derivatives are subject to the FAIR Chemistry License and Acceptable Use Policy. [Dataset terms](environment/data/README.md) · [Literature references](environment/references/README.md) · [Third-party notices](environment/evaluation/THIRD_PARTY_NOTICES.md)
