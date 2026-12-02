# Resource materialization

From the repository root, run the preparation runner to download and verify
the prepared MaleCNS release. It writes the development, verifier and cache
directories under the data root and records the mount paths in the runner's
environment file. [Runner instructions](../../../../EVALUATING.md).

```bash
runner/prepare.sh fruit-fly-neuron-reconstruction /data/fruit-fly-neuron-reconstruction
```

To run the operator materializer directly, use a Python 3.10+ environment and
run these commands from this task directory.

```bash
python3 -m pip install -r environment/data/requirements.txt
bash environment/data/materialize.sh \
  --cache "$TASK_DOWNLOAD_CACHE" \
  --data "$TASK_DATA_DIR" --private "$TASK_PRIVATE_DIR"
```

Use disjoint paths for the cache, development resources and private verifier
resources. The release is anonymously downloadable. The verifier's data is
private to the verifier during a run, so keep both the cache and the private
directory outside agent mounts. [Hugging Face release](https://huggingface.co/datasets/openssi-dev/frontierai4s-fruit-fly-neuron-reconstruction).

The downloader resumes incomplete downloads and checks the pinned commit,
release manifest, and each file's size and hash. It retains correct existing
files. Use `--verify-only` to validate local resources offline with the cached
manifest. The release contains 722 logical files totaling 14.54 GB, and the
cache can require another 14.54 GB. The checked-in overlay replaces two runtime
files with hash-pinned versions for H100 support. [Download pins](download-source.json),
[runtime overlay](overlay/README.md).

- `TASK_DATA_DIR/training/{volume,shape}` contains training and validation supervision.
- `TASK_DATA_DIR/validation/{image,suite}` provides the development evaluation.
- `TASK_DATA_DIR/runtime` contains pinned Google FFN and connectomics checkouts
  and the FPS extension, source and licenses.
- `TASK_PRIVATE_DIR/{image,suite}` contains the held-out image and scoring suite.

The materializer also accepts an explicit verified local or HTTPS release.
The resource exporter and packaging tool accept prepared data as input.
[Resource exporter](export_resources.py), [packaging tool](package_hf.py).

```bash
bash environment/data/materialize.sh \
  --manifest /release/release.json --sha256 "$RELEASE_SHA256" \
  --source /release --data "$TASK_DATA_DIR" --private "$TASK_PRIVATE_DIR"
```
