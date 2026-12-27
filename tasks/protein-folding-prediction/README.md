# Protein Folding

A biomolecule's three-dimensional structure helps determine what it does. This task asks the agent to train and improve one model of about 50 million parameters across all nine FoldBench tracks, from individual proteins and nucleic acids to complexes with DNA, RNA, peptides, antibodies and small-molecule ligands. Getting the interfaces right is a central challenge.

The model receives molecular assembly descriptions and fixed protein sequence features. It predicts all-atom structures in mmCIF format.

## Data

FoldingTrain-100K contains 100,000 training records covering 90,000 unique structures in OpenFold3 format, with precomputed ESMC-6B protein features. The agent gets this pool and a FoldBench development split with 74 assemblies and their native structures for evaluation and model selection. The verifier uses a separate test split of 1,483 assemblies, with native structures available only to its scoring container. See the [data guide](environment/data/README.md).

The prepared release is hosted on [Hugging Face](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-folding-prediction). The runner's materializer uses a pinned revision and verifies file checksums before use. The restored data occupy 73.1 GB. Preparation and storage requirements are in the [materialization guide](environment/data/MATERIALIZE.md) and [runner script](../../runner/prepare.sh).

## Workspace

- The [starting recipe](environment/baseline/starter/README.md) reproduces the Biohub ESMFold2 architecture at 49 million parameters, adapted to the supplied features. It trains from scratch, and its one-epoch run fits within the research budget.
- The workspace includes a frozen ESMFold2-Fast checkpoint for inspection and historical comparison, plus [reference architectures and pinned source code](environment/references/README.md). The [verifier notes](tests/README.md) cite the benchmark and scoring papers.
- Use the [development evaluator](environment/evaluation/README.md) on the validation split and follow the [task instructions](instruction.md) and [submission contract](environment/contract.md).

## Evaluation

FoldBench measures local structural accuracy for monomers and the fraction of successful predictions for interfaces. After model-ranked selection, multiply each target score by 0.95 once if its selected assembly triggers the physical screen. Missing or invalid predictions still score zero. Within each track, average target rows in each near-duplicate group (including zeros for missing predictions), then average the group means equally. The suite manifest fixes group membership. The verifier averages track scores within each of five groups, then gives each group equal weight. The groups are protein monomers, nucleic-acid monomers, protein interfaces, protein–nucleic acid complexes and protein–ligand complexes. Higher scores are better.

The verifier runs the submitted inference package on the held-out requests without access to native structures. A separate container checks the prediction files and scores them with the pinned FoldBench tools. Missing or invalid predictions count as zero.

The [DNA overlap audit and monomer replay](environment/data/MONOMER_RESULTS.md) cover
the revised test split. The historical calibration values below predate the removal
of two DNA targets and have not been recalibrated.

| Reference | Raw score |
| --- | ---: |
| Trivial control | 0.072 |
| Designated one-epoch 49M starter (estimate from reported rates) | 0.027 |
| Frontier reference (AlphaFold 3, NovaAtom-Lite and AnewFold specialists) | 0.765 |

The historical leaderboard maps the trivial control to 0, the frontier reference to 0.5 and the best possible metric value to 1.

Version 0.6 reports raw reward only. The frozen ESMFold2-Fast reference scored 0.551774 (0.561337 before the physical discount) with 1,465 accepted predictions from 1,483 requests. Recalculate each anchor from a complete replay on this release before normalizing. The historical means cannot recover group scores. See the [replay and calibration report](tests/CALIBRATION.md).

## Running

Set up the runner and agent credentials, then run these commands from the repository root. The example uses the leaderboard's 48-hour, one-H100 research settings. See the [repository README](../../README.md) and [evaluation guide](../../EVALUATING.md).

```bash
export EVAL_ROOT=/data/frontierai4s
runner/prepare.sh protein-folding-prediction "$EVAL_ROOT/data/protein-folding-prediction"
AGENT_KIND=codex HOURS=48 GRACE_SECONDS=300 GPUS=1 AGENT_CPUS=22 AGENT_MEMORY_MB=229376 \
  runner/run.sh protein-folding-prediction
```

## Limitations

The monomer metric can score a roughly correct fold poorly when its local stereochemistry is invalid. Training data filters check exact RNA sequence matches and have incomplete coverage of ligand scaffold and binding-pocket similarity.

## Citation and licenses

- Xu et al., [Benchmarking all-atom biomolecular structure prediction with FoldBench](https://doi.org/10.1038/s41467-025-67127-3), Nature Communications (2025). The [pinned FoldBench scorer](https://github.com/BEAM-Labs/FoldBench/tree/4273f6877d82bd0b2fa476d1b2f34d121cbccc70) is MIT-licensed.
- PDB archive data are available under CC0 1.0. [RCSB PDB usage policy](https://www.rcsb.org/pages/usage-policy)
- The compact training helpers come from a source snapshot (commit `09900626ae9335df610cddbc0801a2acdc0a7bd4`). The reference architectures come from a source snapshot (commit `1e21e527914a49b02acb4b79bcbdada805944cd5`).
- [Harbor task format](https://www.harborframework.com/docs/tasks) and [Hugging Face download guide](https://huggingface.co/docs/huggingface_hub/guides/download).

Reference repositories and weights retain their upstream licenses.
