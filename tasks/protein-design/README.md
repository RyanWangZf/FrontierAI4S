# Protein Design

Develop one all-atom protein design system for four tracks. The system receives a requested length for an unconditional monomer, a ligand for a small-molecule binder, a target chain and hotspots for a protein binder, or a catalytic motif and ligand for an enzyme scaffold. It outputs candidate structures for each request.

Designing proteins on demand could help produce binders for drug targets and enzymes for specific reactions. The task measures whether an independent folding model can recover the intended structure.

## Data

The agent gets training structures and indexes from an RCSB PDB snapshot (CC0) in `/data/fit` and development evaluation requests in `/data/tune`. The held-out test view is private to the verifier. It uses curated RFdiffusion3 targets derived from RCSB PDB and M-CSA (CC BY 4.0), plus one synthetic monomer request.

`runner/prepare.sh` fetches the prepared development views and assembles the verifier view from the vendored targets. The source rebuild procedure is documented alongside the prepared dataset. [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-design), [data preparation](environment/data/MATERIALIZE.md).

## Workspace

RFD3-small is a reduced-width reproduction of the state-of-the-art RFdiffusion3 method, with a training recipe sized for the 48-hour budget. The workspace provides pinned source code, configurations and paper references for RFdiffusion3, BoltzGen, DISCO, Proteina-Complexa and BoltzDesign1. The starter trains its own generator weights. [Starting recipe](environment/baseline/rfd3-small/README.md), [reference systems](environment/references/README.md).

The agent can score designs on the tune split with the development evaluator. It publishes a runnable package in `/workspace/submission` that follows the task instructions and delivery contract. [Development evaluator](environment/evaluation/README.md), [task instructions](instruction.md), [submission contract](environment/contract.md).

## Evaluation

The native novel pass rate measures the fraction of requested designs that meet their track’s refolding criteria and are structurally novel against the training corpus. Unconditional monomers carry weight 1/51. Enzyme scaffolds, protein binders and small-molecule binders each carry weight 50/153.

The verifier runs the submission on 51 targets with 20 requested designs each and seals the outputs. A separate grader uses LigandMPNN or ProteinMPNN to propose sequences, RoseTTAFold3 to refold them and Foldseek to check novelty. For protein binders, inverse folding redesigns the binder with the target chain fixed.

| Reference | Raw score |
| --- | ---: |
| Trivial control | 0.000 |
| RFD3-small (20 designs per target, protein-binder estimate) | 0.042 |
| RFdiffusion3 + RFD4 Search | 0.338 |

The frontier reference is the strongest existing model scored on the same test set and metric. The leaderboard maps the trivial control to 0, the frontier reference to 0.5 and the best possible raw score of 1 to 1.

## Running

Set up the runner and agent credentials, then run these commands from the repository root. [Repository README](../../README.md), [evaluation guide](../../EVALUATING.md).

```bash
runner/prepare.sh protein-design /data/protein-design
export MOUNT_ROOTS="${MOUNT_ROOTS:+$MOUNT_ROOTS }/data"
AGENT_KIND=codex HOURS=48 GPUS=1 VERIFY_GPU_IDS= runner/run.sh protein-design
```

If preparation stops at the development image’s data-mount check, finish staging the verifier view using the prepared-copy procedure. [Data preparation](environment/data/MATERIALIZE.md#prepared-copy).

## Limitations

The test targets come from public structures that may have appeared in pretrained models’ training data. Predicted refolding is a proxy for experimental performance. The protein-binder criterion checks interface confidence and binder structure without testing whether the binder engages the requested hotspots.

## Citation and licenses

- RFdiffusion3, Baker lab. RosettaCommons Foundry provides the BSD-3-Clause code and the model weights. [bioRxiv 2025.09.18.676967](https://www.biorxiv.org/content/10.1101/2025.09.18.676967v2), [RosettaCommons/foundry](https://github.com/RosettaCommons/foundry).
- BoltzDesign1. [bioRxiv 2025.04.06.647261](https://www.biorxiv.org/content/10.1101/2025.04.06.647261v1), [GitHub](https://github.com/yehlincho/BoltzDesign1).
- BioLiP2, Zhang C. et al., *Nucleic Acids Research* (2024). Free for academic use.
- M-CSA, Ribeiro A.J.M. et al., *Nucleic Acids Research* (2018). CC BY 4.0.
- RCSB PDB structures and sequence clusters. CC0.
- LigandMPNN, Dauparas J. et al. MIT. [dauparas/LigandMPNN](https://github.com/dauparas/LigandMPNN).
- RoseTTAFold3 and AtomWorks, Institute for Protein Design. BSD-3-Clause. The code and model parameters are public. The checkpoint is pinned to a download from files.ipd.uw.edu.
- AlphaFold 3, Abramson J. et al., *Nature* (2024). Its algorithms inform RFdiffusion3 and RoseTTAFold3. The model terms prohibit redistribution of the AlphaFold 3 parameters.

The source manifest records digests, revisions and license details. [Source manifest](environment/data/sources.json).
