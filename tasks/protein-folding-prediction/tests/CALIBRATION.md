# FoldBench v2 reference measurements

## Version 0.6 physical discount

On the same pinned v2 release, apply a single 5% relative discount to
each scored target whose selected prediction is flagged. Keep zero rows
and the original grouping. The 5% cap is a policy choice to limit the cost
of ambiguous local defects. It is not an estimated probability of physical
impossibility. The screen covers selected severe defects only. For example,
omitting one chain can leave enough measurable geometry to pass.

| Replay | No discount | 5% discount | Zero every flagged row |
| --- | ---: | ---: | ---: |
| Native self-comparison | 0.989793 | 0.989540 | 0.984743 |
| ESMFold2-Fast | 0.561337 | 0.551774 | 0.370080 |

### Why the original screen flagged 63 natives

Among 1,483 experimental assemblies, 57 exceeded the short-contact limit
and seven had unexpected stereochemistry, with one overlap. None failed
the broad bond-length check. Among the 57, 31 included ASN ND2–NAG C1
contacts consistent with glycosylation. The original screen also counted
overlapping partial-occupancy sites, including alternative solvent and
ligand placements. All seven stereochemistry cases included D-amino acids.

The revised screen checks the expected sign for Gemmi D-amino acids,
retains the broad bond bounds and restricts short contacts to pairs
within 1.2 Å across label asymmetry IDs involving an amino acid or
nucleotide. This conservative distance proxy avoids ordinary glycosidic
and peptide bond lengths. It cannot infer every covalent link. Submitted
occupancy cannot suppress a clash. The 74 validation natives had zero
events on each revised measure. The official cutoffs are frozen at zero.

On the test set 54 old flags cleared, nine persisted and one new case
appeared. Eight assemblies retained short contacts (8QJK, 8SCR, 8EB5,
8S9M, 8CJD, 8PE3, 8E8E and 8IPG), and two had residual unexpected
signs (8XGO and 8XGU). Overall 10/1,483 (0.67%) triggered. This aggregate
rate need not hold per track or on future data. The test failures informed
the fix. In a separate check, 0/250 additional nucleic acid first assemblies
triggered. These were cached RCSB structures from monomer screening with
benchmark PDB IDs excluded, not an independent sample of all nine tracks.
[Control IDs and decompressed mmCIF checksums](geometry_controls.csv)
allow replay with `calibrate.screen` on each first assembly.

ESMFold2-Fast triggered on 510/1,465 accepted predictions. The overlapping
counts were 302 with bond outliers, seven with unexpected signs and 338
with severe short contacts. The protocol compares cached predictions and
pinned FoldBench rows. No new training or model selection was performed.

| Track | Native flags / assemblies | Fast flags / predictions | Fast adjusted score |
| --- | ---: | ---: | ---: |
| interface_antibody_antigen | 0/103 | 69/103 | 0.344184 |
| interface_protein_dna | 3/180 | 81/180 | 0.560341 |
| interface_protein_ligand | 1/544 | 133/531 | 0.446905 |
| interface_protein_peptide | 2/41 | 29/41 | 0.635892 |
| interface_protein_protein | 2/229 | 108/225 | 0.501620 |
| interface_protein_rna | 2/39 | 21/39 | 0.549206 |
| monomer_dna | 0/14 | 7/14 | 0.403842 |
| monomer_protein | 1/324 | 63/322 | 0.822667 |
| monomer_rna | 0/45 | 20/45 | 0.477412 |

### Physical checks among successful ESMFold2-Fast interfaces

Run the offline calibration command below with the matching `--paired`
export and omit `--legacy`. Interface success is binary before the discount.
Count each assembly once per track if any target earned positive points
(1 or 0.95). Selecting only scores of 1 would exclude the violations under
audit. Missing chain mappings affect coverage statistics only.

| Track | Successful assemblies | Passed physical checks | Flagged |
| --- | ---: | ---: | ---: |
| Protein–protein | 118 | 68 | 50 |
| Antibody–antigen | 31 | 16 | 15 |
| Protein–peptide | 24 | 9 | 15 |
| Protein–RNA | 25 | 12 | 13 |
| Protein–DNA | 119 | 74 | 45 |
| Protein–ligand | 277 | 217 | 60 |

Across tracks, 396 of 594 assembly–track pairs passed. The same assembly
can appear in multiple tracks. The previous filter missed all 198 flagged
pairs in discounted exports. This correction leaves the reward and the
historical analyses of undiscounted exports unchanged.

## Historical version 0.5 measurements

All remaining tables use the previous protocol. To reproduce the old
physical statistics add `--legacy` to the calibration command. The raw
group means are available as `unadjusted_score` in current reports.

### What can be compared

Version 0.5 uses the [v2 data](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-folding-prediction/tree/571268f156966da975ad0453731966beb3c90225).
The primary metric is raw group-weighted reward. Keep the historical leaderboard
separate until its references can be replayed. A mean over old targets loses
the individual scores required to remove two rows, add 37 and reweight groups.

| Reference | Status |
| --- | --- |
| Native structures | All 1,483 assemblies replayed against themselves |
| ESMFold2-Fast | Full replay, 1,465 accepted predictions and 18 explicit failures |
| Trivial control | Historical aggregate only. Recover the exact generator or complete predictions |
| One-epoch 49M starter | Historical estimate only. Recover the checkpoint or label a new training run as a new baseline |
| AlphaFold 3, NovaAtom-Lite, AnewFold | Recover complete specialist predictions and freeze the track assignments before computing a composite |

Use the same v2 suite, pinned evaluator and grader for every replay. Save the
per-target export privately as described in [paired comparisons](README.md#paired-comparisons-for-benchmark-maintainers).
Check membership, missing rows and the scoring image before publishing a
reference. An absent archive does not establish a zero score. Only missing
predictions in an actual run receive zero. Leave normalized v2 scores unset.

## Replaying an archive

Run the following in the pinned scorer image with a fresh writable output
directory. Supply one mmCIF per request named `REQUEST_ID.cif`. If inference
actually failed, list the failed IDs one per line with `--failed-ids FILE`.
An incomplete archive with unknown failure status cannot be used as an anchor.
Use `--native` in place of `--predictions DIR` for self-comparison.

```sh
python tests/replay_reference.py "$DATA_ROOT/foldbench-test" "$OUTPUT" \
  --predictions "$PREDICTIONS" --paired "$PAIRED"
```

The organizer has access to native files during scoring. Only the isolated
candidate runner can verify a submission.

## Native replay

Use each native mmCIF as the only prediction with seed 101, sample 0 and
ranking score 1 in the pinned FoldBench evaluator (OpenStructure 2.8.0).
Rejoin all 1,750 target rows in the verifier. Both columns below use identical
predictions and splits. The last column is an independent physical screen
counting assemblies within each track. Assemblies can occur in several tracks.

| Track | Target mean | Group mean | Missing or invalid rows | Native screen passes |
| --- | ---: | ---: | ---: | ---: |
| Protein | 0.999636 | 0.999635 | 0 | 313/324 |
| RNA | 0.999778 | 0.999697 | 0 | 45/45 |
| DNA | 1.000000 | 1.000000 | 0 | 14/14 |
| Protein–protein | 0.992337 | 0.994444 | 2 | 210/229 |
| Antibody–antigen | 0.974194 | 0.955882 | 4 | 95/103 |
| Protein–peptide | 0.951220 | 0.969298 | 2 | 34/41 |
| Protein–RNA | 1.000000 | 1.000000 | 0 | 37/39 |
| Protein–DNA | 0.961415 | 0.959635 | 12 | 176/180 |
| Protein–ligand | 0.998175 | 0.996454 | 1 | 529/544 |
| Five-modality mean | 0.990198 | 0.989793 | 21 | |

Rejoining the original targets with the v1 grader and restoring both archived
DNA self-comparisons gives 0.990220. The suite change alone accounts for
−0.000022, followed by −0.000406 from group weighting on v2.

The native score is a pipeline check. It is unsuitable as an automatic
normalization anchor. Review missing interface evaluations before changing
thresholds or claiming a model has exhausted the benchmark.

## Physical calibration

Run the offline script from the task directory using Gemmi 0.7.5, NumPy and
SciPy. Use one selected mmCIF per request and the corresponding OST structure
JSON files. Missing comparisons are unmeasured. Keep per-request output private.

```sh
python environment/evaluation/calibrate.py "$DATA_ROOT" physical.json \
  --predictions "$PREDICTIONS" --scores "$OST_DETAILS"
```

For the first model and first conformer, omit waters, hydrogens and zero
occupancy atoms. Count heavy-atom pairs across label asym IDs within 1.5 Å,
including ions and ligands. Normalize by heavy-atom count. Check consecutive
intra-residue N–CA–C–O and P–O5′–C5′–C4′–C3′–O3′ bonds against 1–2 Å.
Check the signed volume at protein CA and nucleotide C4′ centers with
observed neighbors. Noncanonical stereochemistry and covalent links can
trigger flags. The coarse screen does not cover every stereocenter or bond.

Fit the upper empirical 95th percentile (higher order statistic) separately
for each rate on 74 validation natives, pooled across tracks given the small
validation counts. Require all three measurements and report missing cases
separately. The cutoffs were 0 bond outliers, 0 unexpected signs and
0.466287 short pairs per 1,000 atoms. The joint rule can reject more than
5% even on native structures. Protein–peptide loses 7/41 natives. Keep
these flags out of reward. Controlled tests cover chain omission, distorted
bonds, inverted centers and collapsed chains.

### Successful interfaces

Supply `--paired "$PAIRED"` to restrict the extra summary to assemblies with
at least one successful interface in each track. This requires the matching
private export. Count each assembly once per track. Measure all its observed
polymer chains. Report the mapping denominator separately as OST can omit a
chain even on a self-comparison. Atom coverage on mapped chains was
100% for native self-comparisons. Missing chain assignments therefore need
separate reporting. For ligand-only cases also run the OST
structure comparison for chain maps. Keep ligand scoring unchanged.

| Native track | Successful assemblies | With OST mapping | Polymer chains mapped | Joint passes |
| --- | ---: | ---: | ---: | ---: |
| Protein–protein | 227 | 227 | 677/685 | 208 |
| Antibody–antigen | 100 | 100 | 334/335 | 92 |
| Protein–peptide | 39 | 39 | 133/135 | 32 |
| Protein–RNA | 39 | 39 | 136/143 | 37 |
| Protein–DNA | 172 | 171 | 635/646 | 168 |
| Protein–ligand | 543 | 542 | 840/840 | 528 |

## ESMFold2-Fast nucleic acid replay

Follow [the monomer protocol](../environment/data/MONOMER_RESULTS.md).
For organizer inference only, use the pinned upstream sources, the starter
adapter on PYTHONPATH and the CCD cache. Provide a fresh output directory
and an ID file listing one request per line. Omit the ESMC option only for
requests without protein tokens. Protein replay requires full ESMC-6B
revision `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a` outside the agent environment.

```sh
python tests/reference_fast.py "$SUITE" "$FAST_CHECKPOINT" "$CCD_CACHE" "$PREDICTIONS" \
  --ids "$REQUEST_IDS" --esmc "$ESMC_CHECKPOINT"
```

| Metric | RNA | DNA |
| --- | ---: | ---: |
| Mapped native polymer chains | 45/45 | 14/14 |
| Mean observed polymer atom coverage | 99.921% | 100% |
| Mean fixed-label intra-chain lDDT | 0.560274 | 0.545481 |
| Official group-weighted OST lDDT | 0.487232 | 0.410792 |
| Coarse bond violations / checked bonds | 0/63,515 | 0/2,845 |
| Unexpected signs / checked centers | 0/12,703 | 0/569 |
| Short interchain pairs | 90 | 40 |
| Assemblies with OST bad bonds | 34/45 | 7/14 |
| Assemblies with OST clashes | 37/45 | 11/14 |
| Joint screen passes | 27/45 | 4/14 |

Coverage matches OST-mapped chains by label sequence index and atom name,
counting only observed native polymer atoms. The diagnostic intra-chain
lDDT uses inter-residue heavy-atom pairs within 15 Å and absolute error
thresholds of 0.5, 1, 2 and 4 Å. Missing pairs contribute zero. This fixed-label
diagnostic omits OST remapping and stereochemical filtering. OST uses more
detailed chemistry than the coarse screen. A high coverage fraction alone
cannot establish physical validity. The nucleic acid modality scored 0.449012.
At fixed expanded membership, group weighting changed it by −0.006190.

## ESMFold2-Fast full replay

The organizer run used seed 101, one sample, three loops, 50 sampling steps
and no MSA. The primary path used the reference kernels with chunk size 64.
Protein-containing inputs used the full frozen bfloat16 ESMC encoder.
The run used RTX A6000 and RTX PRO 6000 GPUs with 48 and 96 GB of memory
respectively. For the [100 low-memory outputs](fast_low_memory.txt), use
`--low-memory` to offload ESMC after encoding and use the upstream fused
kernels. This includes six requests recovered after worker interruptions.
Use the standard path for all other successful requests. Prefer standard
outputs when both paths completed. Different kernels and devices can affect
floating-point results. No ranking or selection used native scores.

The run produced 1,465 predictions for 1,483 requests. All [18 failed
requests](fast_failures.txt) ran out of memory on at least one attempt.
One also encountered an SVD failure. Include their target rows as zeros.
To record failures in a new run, pass `--failed-ids NEW_FILE` during inference
and review the exceptions before replaying. Never reuse a previous failure
list for a different archive.

### Score comparison

For the v1 reconstruction, use the original grader and target tables,
reuse the common prediction outcomes and restore the archived seed 101
predictions for 8G2N and 8TWH. This is a controlled replay comparison,
distinct from the historical 1,522-request table. The v1 score was 0.585736.
Changing the data lowered it by 0.009018. Equal group weighting lowered it
by a further 0.015382, a total change of −0.024399 using unrounded scores.

Both score columns use v2 targets. Missing or invalid rows include evaluator
failures in addition to absent predictions. The physical column counts
assemblies with predictions, independently of their FoldBench score.

| Track | Target mean | Group mean | Missing or invalid rows | Physical passes |
| --- | ---: | ---: | ---: | ---: |
| Protein | 0.829793 | 0.830621 | 2 | 257/322 |
| RNA | 0.486333 | 0.487232 | 0 | 27/45 |
| DNA | 0.424071 | 0.410792 | 0 | 4/14 |
| Protein–protein | 0.528736 | 0.512809 | 28 | 125/225 |
| Antibody–antigen | 0.283871 | 0.353081 | 6 | 35/103 |
| Protein–peptide | 0.585366 | 0.652047 | 6 | 14/41 |
| Protein–RNA | 0.588235 | 0.559524 | 0 | 17/39 |
| Protein–DNA | 0.662379 | 0.574752 | 11 | 93/180 |
| Protein–ligand | 0.507299 | 0.453936 | 61 | 400/531 |
| Five-modality mean | 0.576719 | 0.561337 | 114 | |

Against native self-comparisons, the paired raw difference was −0.428456
with a group bootstrap 95% interval of [−0.460282, −0.396218]. Out of
2,000 draws, 1,995 contained every track. This comparison measures the gap
to the native replay. It does not measure uncertainty in the protocol change.

Across unique assemblies the joint screen passed 957/1,465 predictions
(65.3%) and 1,420/1,483 natives (95.8%). Among predictions, 302 exceeded
the bond threshold, six the chirality threshold and 309 the short-contact
threshold. These categories overlap. The native flags and chain mapping
losses argue against enforcing a physical penalty at this stage.

### ESMFold2-Fast assemblies with a successful interface

The mapping column counts assemblies with usable OST mappings among
assemblies with at least one successful interface. Coverage averages
observed polymer atom recovery on mapped chains. Fixed-label chain lDDT
includes unmapped chains as zero when a comparison exists. The next
three columns count events across the selected assemblies.

| Track | Mapping | Mapped chains | Coverage | Chain lDDT | Bad bonds | Wrong signs | Short pairs | Joint passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Protein–protein | 118/118 | 354/361 | 99.385% | 0.8536 | 78 | 0 | 2579 | 67/118 |
| Antibody–antigen | 31/31 | 90/91 | 99.992% | 0.8911 | 27 | 1 | 36 | 16/31 |
| Protein–peptide | 24/24 | 81/83 | 99.360% | 0.7854 | 21 | 0 | 70 | 11/24 |
| Protein–RNA | 25/25 | 70/75 | 99.868% | 0.7653 | 8 | 0 | 1953 | 10/25 |
| Protein–DNA | 116/119 | 403/412 | 99.731% | 0.8975 | 30 | 0 | 455 | 71/119 |
| Protein–ligand | 277/277 | 390/392 | 99.951% | 0.9216 | 61 | 0 | 1307 | 211/277 |
