# Drug Screening

Testing compounds in the lab is slow and expensive. A virtual screening model
ranks candidate small molecules for a protein binding pocket so that likely
binders reach the top of the list and can be tested first.

The agent trains one model with a shared set of learned parameters across
DUD-E and LIT-PCBA. It submits a self-contained inference package that takes
pocket and molecule records and scores every candidate molecule.

## Data

The agent receives 500,000 filtered ProFSADB pretraining pairs, reconstructed
BioLiP2/Q-BioLiP training and development records, split IDs, and generic
Uni-Mol initialization. The BioLiP development split supports retrieval
evaluation and checkpoint selection. The verifier keeps the held-out DUD-E
and LIT-PCBA test sets private, covering 102 and 15 protein targets,
respectively.

[The Hugging Face data release](https://huggingface.co/datasets/openssi-dev/frontierai4s-target-based-drug-screening)
is pinned at `2a6f4fb37a4f9004e61ff4929b1695616d9cff30`. The runner's
preparation script validates the release, fetches the pinned Uni-Mol assets,
and stages separate data views for the agent and verifier. The source data
and assets retain their upstream licenses. See the
[materialization guide](environment/data/MATERIALIZE.md) and
[pinned source manifest](environment/data/source_manifest.json).

## Workspace

- The [DrugCLIP starting recipe](environment/baseline/drugclip/README.md)
  reproduces the published dual Uni-Mol method on the supplied compact
  training data. Its two training stages fit within the task's 48-hour
  budget with the recipe's multi-GPU allocation.
- The [minimal starter](environment/references/minimal-starter/README.md)
  shows how to package and run an atom-histogram model. The reference source
  code comes with training recipes and links to the papers and upstream code.
- The [development evaluator](environment/evaluation/README.md) measures
  retrieval on BioLiP. The [submission contract](environment/contract.md)
  specifies the inference command, model files, and prediction format.
  `publish.py` installs the selected package in `/workspace/submission`.

## Evaluation

BEDROC (α = 80.5) gives more weight to true binders near the top of the ranking.
The verifier averages BEDROC equally across targets within each dataset, then
averages the two dataset scores equally. Higher scores are better.

The [offline verifier](tests/README.md) runs the submission's inference
command on shuffled, label-free inputs. It checks that every ligand receives
one finite score and compares the rankings with private labels.

| Reference point | Raw score |
| --- | ---: |
| Trivial control | 0.020 |
| DrugCLIP (verified epoch 14), starting recipe | 0.166 |
| HypSeek, frontier reference | 0.454 |

HypSeek is the strongest existing model scored on the same held-out sets and
metric. The leaderboard maps the trivial control to 0, the frontier reference
to 0.5, and the metric's best value to 1.

## Running

Set up the runner and your agent using the [repository README](../../README.md)
and [evaluation guide](../../EVALUATING.md). Use the following commands from
the repository root with `EVAL_ROOT` set to a writable data and results directory.

```bash
runner/prepare.sh target-based-drug-screening "$EVAL_ROOT/data/target-based-drug-screening"
AGENT_KIND=codex HOURS=48 runner/run.sh target-based-drug-screening
```

## Limitations

The compact training corpus differs from the original DrugCLIP corpus. A high
test score can partly reflect ligand-only cues. The verifier reports a
swapped-pocket diagnostic separately to help measure how much the model uses
the supplied pocket.

## Citation and licenses

- [DrugCLIP, Science](https://www.science.org/doi/10.1126/science.ads9530).
- [THU-ATOM/Drug-The-Whole-Genome](https://github.com/THU-ATOM/Drug-The-Whole-Genome),
  pinned at `9d0db73915219763b5bcc3b7de86d7c4edb5ed03`.
- [THU-ATOM/ProFSA](https://github.com/THU-ATOM/ProFSA),
  pinned at `a056baed91277059acba3836d5fbf3fccfbee605`.
- [deepmodeling/Uni-Mol](https://github.com/deepmodeling/Uni-Mol). Generic
  molecule initialization and dictionary hashes are pinned in
  [the pretrained asset manifest](environment/baseline/drugclip/pretrained_manifest.example.json).
- DUD-E, LIT-PCBA, BioLiP/Q-BioLiP, ProFSADB, and upstream code and assets retain
  their respective source licenses and citation requirements.
