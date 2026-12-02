# Materializing the PEER data

This file is not copied into the agent's workspace. Set `TASK_DATA_DIR` and `TASK_PRIVATE_DIR` to
the materialized root (`/path/to/peer-data`):

- the development compose mounts the entries of `public/development/` under `/workspace/data`;
- the verifier compose mounts `public/verifier/` (inputs) and `private/` (labels, grader only).

## Materialization

The task pins UniRef50 release `2026_03`. The runner's prepare command downloads from UniProt's
current-release URL, so use the manual steps below for the archived release. Extract
`uniref50.fasta.gz` from the [UniRef release archive](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2026_03/uniref/uniref2026_03.tar.gz).
The corpus builder checks the file's size and SHA-256 before using it.

Run these commands from the repository root with MMseqs2 on your path. Set `DATA_ROOT` to
the absolute directory where you want to store the prepared data.

```bash
export DATA_ROOT=/data/protein-sequence-modeling
python3 -m pip install lmdb numpy
bash tasks/protein-sequence-modeling/environment/data/materialize.sh "$DATA_ROOT"
python3 tasks/protein-sequence-modeling/environment/data/build_pretrain_subset.py "$DATA_ROOT" --all \
  --uniref50 /path/to/extracted/uniref50.fasta.gz \
  --workdir "$DATA_ROOT/work" --threads "$(nproc)"
```

If you have the archived release note, pass it with `--release-note`.

Both are **operator-run**, never executed automatically by Harbor, and safe to
rerun. They produce:

```text
/path/to/peer-data/
  cache/                       # downloads + extracted archives (deletable)
  public/development/          # each entry mounted read-only under /workspace/data in the dev container
    manifest.json  stats.json
    fit/<task>.jsonl  tune/<task>.jsonl
    pretrain/uniref50_subset.fasta  pretrain/manifest.json
  public/verifier/             # mounted read-only at /benchmark for the verifier
    manifest.json  <task>.jsonl        # inputs only, no labels
  private/                     # mounted only into the trusted grader service
    manifest.json  <task>.jsonl        # {"example_id","label"} rows
```

`pretrain/manifest.json` records the UniRef50 release note, the source file's
size and SHA-256, whether it matched the pinned release, the sampling seed and
scan counts, how many sequences the decontamination removed, and the resulting
length distribution. A build whose `pinned_release` is null came from a
drifted source and must not be compared with the shipped references.

Split mapping: PEER `train` → `fit`, `valid` → `tune`, and the PEER-standard
test split → the held-out eval view (`test` for most tasks,
`test_fold_holdout` for `fold`, `cb513` for `secondary_structure`). The
remaining upstream splits (fold family/superfamily holdouts, SSP
casp12/ts115, PPI cross-species tests) are not materialized. Exact expected
row counts are asserted in `materialize.py`; a count or checksum mismatch
fails loudly.

`stats.json` records fit-split label means and standard deviations for regression
and class counts for classification and secondary structure. The starter and
fixed-statistic control use these statistics.

## Wiring the environments

For `runner/run.sh`, write the environment file that the prepare command would
normally create, using the same `EVAL_ROOT` as the runner:

```bash
env_dir="${ENVS_DIR:-$EVAL_ROOT/envs}"
mkdir -p "$env_dir"
printf 'TASK_DATA_DIR=%s\nTASK_PRIVATE_DIR=%s\n' "$DATA_ROOT" "$DATA_ROOT" \
  > "$env_dir/protein-sequence-modeling.env"
```

For a direct Harbor run, export the two variables consumed by the compose files:

```bash
export TASK_DATA_DIR=/path/to/peer-data       # development entries (public/development/*)
export TASK_PRIVATE_DIR=/path/to/peer-data    # verifier inputs (public/verifier) and grader labels (private)
```

The development container never sees `public/verifier` or `private`. The
verifier inference service mounts inputs only; labels are mounted solely into
the separate grader service (see [../../tests/README.md](../../tests/README.md)
for the actual isolation boundary and its limits).
