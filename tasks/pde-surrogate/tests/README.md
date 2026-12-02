# Verifier

Harbor runs `test.sh` in the separate verifier environment. It calls `main_verifier.py` to stage
the held-out cases from `/private/data` and run the submitted `infer.sh INPUT_DIR OUTPUT_DIR`.
Bubblewrap or an unprivileged runner uid isolates inference from the held-out targets. The
container runs offline. The default inference limit is four hours and includes the determinism
check. `PDE_SURROGATE_INFERENCE_TIMEOUT_SECONDS` and `PDE_SURROGATE_SPLIT_MANIFEST` override the
inference limit and split manifest.

The verifier writes the raw rollout reward to both `score` and `reward` in `reward.json`.
`report.json` records scores by case and group, inference time, joint-channel nRMSE, and errors
by rollout step and channel. `status.json` records inference status, isolation mode, and the
determinism check on three cases. These files are under `/logs/verifier/`.

Missing or invalid model outputs count as failed cases with VRMSE 10. A submission rule violation
produces a reward of 0. Setup and scorer errors exit with status 2 and identify the failing stage.

Run the data-free unit tests from the task directory with the dependencies in
[requirements.txt](requirements.txt):

```bash
bash tests/run_unit_tests.sh
```

Show the data release checker's usage with:

```bash
python3 tests/check_release_leakage.py --help
```

With the task runtime installed and verifier data prepared, run the verifier locally with:

```bash
python3 tests/main_verifier.py \
  --submission /path/to/submission --data "$TASK_PRIVATE_DIR" \
  --manifest environment/data/split.json --output /path/to/verifier-logs
```
