# DNA overlap review and nucleic acid replay

## Training overlap

We checked the [pinned FoldingTrain-100K release](https://huggingface.co/datasets/openssi-dev/frontierai4s-protein-folding-prediction/tree/841d8d062d7ed71c68e69a8af342a0deb56c881a).
The manifest contains 90,000 base records and 10,000 views. Two full DNA
sequences matched training chains exactly. We removed 8G2N (25 nt, training
entry 6XT7) and 8TWH (18 nt, 6PNK) after assigning the splits. The validation
manifest stayed byte-identical. Both removed targets belonged to the same
group as other test rows, so the base DNA test set still has only three groups.

For the three flagged additions we compared each sequence with 5,567 unique
training DNA sequences, checking both orientations for exact stretches. The
table reports forward-strand 6-mer set Jaccard similarity and longest continuous
exact match with a highest-Jaccard training chain. Ties favor longer matches.

| Addition | Training entry | Query / training length (nt) | Jaccard | Shared stretch | Query coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| 9PLC | 7D5D | 13 / 27 | 0.7000 | 11 | 84.6% |
| 9XV9 | 6JR4 | 25 / 10 | 0.3333 | 10 | 40.0% |
| 9XVA | 6JR4 | 26 / 10 | 0.3125 | 10 | 38.5% |

No training DNA chain contained any of the three complete queries in either
orientation. The earlier MMseqs2 screen missed these short matches. 9PLC merits
particular caution because the shared stretch covers most of this short query.
9XV9 and 9XVA share a group and contain an entire shorter training sequence.
Keep all three flagged in the expanded panel and report sensitivity below.
The exact-match exclusion does not certify family independence. In particular,
the original 8D78 and 8D79 sequences occur inside longer training chains.

## Protocol

Build the [clean base and expanded panel](MATERIALIZE.md#rebuilding-the-addition).
Evaluate only RNA and DNA monomers, excluding all validation targets. Run the
frozen ESMFold2-Fast b28d8ace checkpoint with the pinned Biohub input adapter,
seed 101, three loops, 50 sampling steps, one sample, no MSA. The panel has
no protein tokens. The [upstream mask](https://github.com/huggingface/transformers/blob/ef32577f55da19a4989cd7b22e004dc43a4998cb/src/transformers/models/esmfold2/modeling_esmfold2_common.py#L2328-L2340)
leaves all language-model hidden states zero in that case. Supply those zeros
before the checkpoint's projection. This shortcut cannot reproduce protein inference.

Use the [pinned FoldBench structure comparison](https://github.com/BEAM-Labs/FoldBench/blob/4273f6877d82bd0b2fa476d1b2f34d121cbccc70/evaluation/eval_by_ost.py)
with OpenStructure 2.8.0 and stereochemistry checks enabled. Reuse predictions for
the 22 shared targets. Group weighting averages target scores within each group,
then averages groups within each track. RNA and DNA each contribute half the
nucleic acid mean. Version 0.5 uses group weighting for reward.

## Results

| Panel and weighting | RNA lDDT | DNA lDDT | Nucleic acid mean |
| --- | ---: | ---: | ---: |
| Clean base, targets | 0.576333 | 0.453500 | 0.514917 |
| Clean base, groups | 0.563727 | 0.451583 | 0.507655 |
| Expanded, targets | 0.486333 | 0.424071 | 0.455202 |
| Expanded, groups | 0.487232 | 0.410792 | 0.449012 |

The change from clean base targets to expanded groups is −0.065905. Holding
all seven other tracks fixed gives a contribution of −0.013181 to the raw
five-modality mean. We did not replay the other tracks or the 49M starter.

To isolate the effect of deletion, we also rescored the previous predictions
without rerunning inference. Removing just the two matches raised the base
target mean from 0.504083 to 0.519942 and the expanded group mean from
0.443095 to 0.452817 (+0.009722). The table above uses fresh predictions.
Even with seed 101, 45 of 59 individual lDDTs differed between runs. Comparing
the two runs directly would mix deletion effects with run-to-run variation.

All 59 predictions produced finite scores. Native self-comparison gave 1.000
on 58 targets and 0.990 on 9FN2. We did not renormalize the scores.

| Additional exclusions from expanded panel | DNA groups | DNA group mean | Nucleic acid group mean | Change vs clean base targets | Exploratory 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 6 | 0.410792 | 0.449012 | −0.065905 | [−0.113237, −0.012724] |
| 9PLC | 5 | 0.428350 | 0.457791 | −0.057126 | [−0.102550, −0.006816] |
| 9XV9 and 9XVA | 5 | 0.434550 | 0.460891 | −0.054026 | [−0.097024, −0.006434] |
| All three | 4 | 0.462437 | 0.474835 | −0.040082 | [−0.073868, 0.002629] |

For this panel comparison, draw 2,000 paired bootstrap replicates (seed 101),
stratified by track and base versus additions. Sample whole groups with replacement
within each stratum, keeping its group count fixed. Reuse each base draw on both
sides and append independently sampled new groups only to the expanded side.
Take the 2.5th and 97.5th percentiles of the mean differences. This estimates
sampling uncertainty for one model seed. Dropping all three flags reverses
the DNA difference and the interval for the nucleic acid change includes zero.
Only one new DNA group remains in that sensitivity check.
