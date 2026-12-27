# Starter results and FoldBench references

## FoldBench v2 · verifier 0.6.0

**Official 49M starter baseline · raw reward 0.08624246** at step 65,335.
The verifier accepted 1,438 of 1,483 requests. All 1,750 target rows
contribute to the score, including zeros for missing or invalid predictions.

### Measured 49M starter

| Metric | Step 65,335 |
| --- | ---: |
| **Raw reward** | **0.08624246** |
| Before physical discount | 0.09075487 |
| Accepted requests | 1,438 / 1,483 |
| Above replay size limit | 24 |
| GPU out of memory | 21 |
| Predictions flagged | 1,434 (99.72%) |
| Backbone bond flags | 1,424 |
| Handedness flags | 526 |
| Contact flags | 1,049 |
| Abnormal bonds / checked bonds | 7.28% |
| Wrong-handed centers / checked centers | 0.16% |

The verifier applies a single 0.95 multiplier to a flagged prediction,
even when multiple checks fire. Four predictions passed all checks.
The last two rows pool individual bonds and stereocenters across accepted
predictions.

### Track rewards and coverage

A request can cover multiple targets.

| Track | Reward | Missing or invalid / total |
| --- | ---: | ---: |
| monomer_protein | 0.23523011 | 2 / 324 |
| monomer_rna | 0.01045000 | 0 / 45 |
| monomer_dna | 0.00887986 | 0 / 14 |
| interface_protein_protein | 0.15445877 | 31 / 261 |
| interface_antibody_antigen | 0.02130515 | 12 / 155 |
| interface_protein_peptide | 0.25000000 | 6 / 41 |
| interface_protein_rna | 0.05277778 | 3 / 51 |
| interface_protein_dna | 0.03601417 | 13 / 311 |
| interface_protein_ligand | 0.00000000 | 80 / 548 |

### Measured references

All three columns use the same 1,483 test requests and 1,750 target rows.
The nine track values include the physical discount. Missing and invalid
predictions contribute zero. Within each track, average targets in each
near-duplicate group and weight groups equally. Average tracks within
each modality, then average the five modalities equally.

| Track or summary | Sequence-only control | ESMFold2-Fast | Native self-comparison |
| --- | ---: | ---: | ---: |
| monomer_protein | 0.027207 | 0.822667 | 0.999480 |
| monomer_rna | 0.000000 | 0.477412 | 0.999697 |
| monomer_dna | 0.000000 | 0.403842 | 1.000000 |
| interface_protein_protein | 0.000000 | 0.501620 | 0.994136 |
| interface_antibody_antigen | 0.000000 | 0.344184 | 0.955882 |
| interface_protein_peptide | 0.000000 | 0.635892 | 0.968713 |
| interface_protein_rna | 0.000000 | 0.549206 | 0.999603 |
| interface_protein_dna | 0.000000 | 0.560341 | 0.958767 |
| interface_protein_ligand | 0.000000 | 0.446905 | 0.996277 |
| Before physical discount | 0.005441 | 0.561337 | 0.989793 |
| **Raw reward** | 0.005441 | 0.551774 | 0.989540 |
| Accepted predictions | 57 | 1465 | 1483 |

- The control uses Biopython 1.85 default coordinates for single-copy,
  single-entity proteins with standard residues. It skips 1,426 requests.
- ESMFold2-Fast is a frozen external reference. The organizer used the full
  ESMC backbone for protein inputs, seed 101, one sample, three loops and
  50 sampling steps. The supplied final-layer features alone cannot reproduce
  this run. All 18 failures remain in the denominator.
- Native self-comparison checks the scorer. It is unavailable to candidates.
  Use raw reward for comparisons within v2.

### Run details and replication

#### Initial training from scratch

The 49,198,221-parameter starter used random initialization, seed 20260830
and BF16 on two RTX A6000 GPUs under Apptainer. This hardware differs
from the H100 Docker environment. Training took 13 h 40 min 54 s including
the restart. Step 49,001 supplied the starting checkpoint for continuation.
The 98,002 training entries set the one-epoch step budget. The adapter
and size limits left 28,893 and 29,189 usable records on the two ranks.
Each rank cycled through its eligible records to fill the budget.

The [starter](README.md) at `170d368ab1` was the starting point. The
commands below show the run settings. The training optimizations described below were local to this run.

```bash
export RUN_DIR=/workspace/research/esmfold2-50m
export NPROC_PER_NODE=2 CHECKPOINT_INTERVAL=100 LOG_INTERVAL=10 NCCL_P2P_DISABLE=1
bash train.sh
# After stopping at step 2500, resume with the optimized training copy.
RESUME="$RUN_DIR/checkpoints/step-0002500.pt" bash train.sh
```

Here `RUN_DIR` denotes the starter's default training directory. The restart
restored weights, optimizer, EMA and learning-rate progress. We prefetched
cached adapter outputs in the original shuffled order, resumed at the
eligible sample offset, disabled training chunking, batched EMA updates
and reduced synchronization during gradient averaging. The checkpoint
omitted RNG state, so each rank restarted with seed `20260830 + 2500 + rank`.
An uninterrupted stock run can differ numerically.

#### Official baseline continuation

We resumed the step 49,001 checkpoint with its AdamW state and EMA on
three RTX A6000 GPUs under Apptainer. Seed 20260831 and a half-epoch
budget gave 16,334 further updates. The three stages ended at steps
62,068, 63,157 and 65,335. The objective combined aligned coordinate
error with smooth lDDT in stage one and polymer–ligand bond supervision
in stages two and three. The last stage froze the EMA trunk.

These commands record the experiment with the local continuation trainer.
The stock `train.sh` covers the initial run only. This documentation
update does not distribute the continuation code or weights. Set
`CHECKPOINT` to the initial run's final training checkpoint and use a
separate indexed `RUN_DIR`. The measured run enabled accelerated kernels
after step 49,201 and resumed at 49,401 and 57,301. The command below
shows the final configuration. Kernel rounding and restarts can affect
the exact result.

```bash
python -m reference.build_reference_index --manifest "$MANIFEST" --output-dir "$RUN_DIR/index"
torchrun --standalone --nproc-per-node 3 -m esmfold2_50m.continue_training \
  --output-dir "$RUN_DIR" --manifest "$MANIFEST" --resume "$CHECKPOINT" \
  --seed 20260831 --accelerate --half-epoch
python publish.py --checkpoint "$RUN_DIR/checkpoints/step-0065335.pt"
```

The continuation took 24 h 13 min 40 s wall time including downtime.
We evaluated the final checkpoint without selecting on test results.

#### Independent replay

Independent inference on one RTX A6000 used seed 101, one sample per
request, three loops and 20 sampling steps. We discarded a replay that
exhausted temporary storage and reran the full suite with disk-backed
caches. The reported replay had zero storage failures. Inference took
1 h 23 min 48 s and scoring took 6 min 3 s. The scoring wrapper redirected
the FoldBench interpreter and working directory to the local installation.

```bash
python grade.py --phase infer --submission "$SUBMISSION" --suite "$SUITE" \
  --features "$FEATURES" --sealed "$SEALED" --output "$INFER_OUTPUT"
python grade.py --phase score --sealed "$SEALED" --suite "$SUITE" \
  --ground-truth "$GROUND_TRUTH" --output "$SCORES" --paired-scores "$PAIRED"
```

Final `model.safetensors` SHA-256
`288b5f8866c5f1afd02cc88d2394d7fa466e17ef337ed3e51ed7967fad993ac0`.

## CAPRI gate

The current interface gate requires DockQ ≥ 0.23 and either ligand RMSD
≤ 10 Å or interface RMSD ≤ 4 Å for macromolecular interfaces.

The CAPRI gate addresses a historical failure mode. A package with
overlapping chains recovered native contacts despite large RMSD errors.
Its reward dropped from 0.524 to 0.011 under the gate. On a separate
ESMFold2-Fast replay, the gate reduced reward from 0.569 to 0.557 and
left the native self-comparison unchanged. These comparisons predate v2.
