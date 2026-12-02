# Prepare the PDE Surrogate data

Prepare separate directories for the agent and verifier on a host with network access. The agent
mounts only training and validation data. The verifier reads the held-out files from its own
read-only mount.

## Prepare data with the runner

From the repository root, with the [runner configured](../../../../EVALUATING.md):

```bash
data_root=/data/pde-surrogate
runner/prepare.sh pde-surrogate "$data_root"
```

The runner fetches the derived release into `agent` and `verifier` under `data_root` and writes
the default data env file. That release contains the split heads and tails. Complete the agent
directory with the upstream files referenced by the training and validation pools. Materialize the
verifier's complete held-out view directly from upstream into a separate directory, so the
materializer can verify the original upstream checksums.

Run the following with a Python environment that has `huggingface-hub==0.36.2` and `h5py==3.16.0`:

```bash
materializer=tasks/pde-surrogate/environment/data/materialize.py
split=tasks/pde-surrogate/environment/data/split.json

python3 "$materializer" "$data_root/agent" --pools "$split" --sources -
python3 "$materializer" "$data_root/verifier-upstream" --manifest "$split" --sources -

export DATA_ENV_FILE="$EVAL_ROOT/pde-surrogate-full.env"
printf 'TASK_DATA_DIR=%s\nTASK_PRIVATE_DIR=%s\n' \
  "$data_root/agent" "$data_root/verifier-upstream" > "$DATA_ENV_FILE"
export MOUNT_ROOTS="${MOUNT_ROOTS:-} $data_root"
```

The agent directory needs both `release-receipt.json` and `materialize-receipt.json`. The
verifier's upstream directory needs `materialize-receipt.json`. The materializer writes these
during the two preparation steps. If preparing without the runner, fetch the training heads into
the agent directory first with `materialize.py DEST --from-release --subtree train`, then run
the two upstream commands above. Use `--plan` with either upstream command to see which files it
will download.

## Sources and file layout

The [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-pde-surrogate)
is pinned by [download-source.json](download-source.json). Its `train/` subtree contains the
training and validation heads of nine corpus files, with normalization statistics computed only
from those trajectories. Its `eval/` subtree contains the held-out tails. Both subtrees are public
at the source. Only the training heads go into the agent directory.

The other files come directly from the revisions listed in
[sources.lock.json](sources.lock.json). The materializer checks the release manifest against the
pin and its members against their SHA-256 digests. It checks upstream file sizes, available
SHA-256 digests, and the trajectory counts. You can use `--verify-only` with the upstream
commands to check an existing download.

Each file lands under its source directory, for example `ape2d-full/<name>.hdf5` or
`well-active_matter/data/train/<name>.hdf5`. The agent's entrypoint checks that any shared
corpus files in its mount contain only training and validation trajectories. See
[upstream licenses and attribution](UPSTREAM_LICENSES.md) for usage terms.
