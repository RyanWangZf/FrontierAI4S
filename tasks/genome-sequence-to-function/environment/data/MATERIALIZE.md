# Materializing the data

Run the following from the repository root. The runner installs and verifies the prepared release
and writes the task's data environment file. Allow about 450 GB for the installation. [Runner setup](../../../../EVALUATING.md).

```bash
runner/prepare.sh genome-sequence-to-function /data/genome-sequence-to-function
```

Both containers use the same materialized directory. The agent mounts the development data.
The held-out test inputs, targets and labels are mounted on the verifier side.

## Prepared release

The prepared data are public under CC BY 4.0.
[Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-genome-sequence-to-function).

The installer pins the dataset revision and the release manifest's SHA-256. The manifest
pins the support tar, 250 train shard tars and 75 validation and test ZipStores.
The installer checks each archive's size and checksum, extracts it, then validates the
complete release before moving it into place. [Release pin](download-source.json).

To install directly, run this command from the task directory.

```bash
bash environment/data/materialize.sh release /data/genome-sequence-to-function
```

| Part | Contents |
| --- | --- |
| Training | All 41,020 eligible intervals from folds 2 through 7, with 8-bit targets |
| Validation | 200 intervals from fold 0, with full-precision targets |
| Test | 1,000 intervals from fold 1, with full-precision targets |
| Reference | Pinned GRCh38.p13 FASTA and index |
| Variant evaluations | 2,697 labeled development queries and 6,587 held-out test queries and labels |

Eligibility excludes training intervals whose input context overlaps a validation or test target.
The training reader decodes dense targets on a variance-stabilized scale and contact maps on a
linear scale using their stored ranges. [Development data layout](README.md).

## Rebuild from upstream

Run this command from the task directory to stream and rebuild the data from public upstream
sources. The training TFRecords alone account for about 8.2 TiB of streamed input.
`ALPHAGENOME_MATERIALIZER_WORKERS` controls streaming concurrency and defaults to 64.
Completed shards are reusable on a rerun.

```bash
bash environment/data/materialize.sh rebuild /data/genome-sequence-to-function
```

The rebuild uses AlphaGenome's `FOLD_0` training TFRecords from
`gs://alphagenome-datasets/v1/train`, the pinned GRCh38.p13 reference, and Borzoi's fold definitions.
The variant evaluation uses AlphaGenome's released evaluation tables (CC BY 4.0), GENCODE v46
annotations, and TraitGym at commit `1fde195` (MIT). The scripts prepare a held-out test set and a
disjoint labeled development set. [Source pins](src/agbench/constants.py), [Variant source downloads](fetch_variant_evals.sh), [Submission and scoring contract](../contract.md).
