# Independent single-checkpoint verifier

`test.sh` runs `verify_single.py` on a snapshot of the model package. The
verifier validates the checkpoints and runs trusted inference from the
held-out image. The prediction namespace has access to the staged weights,
image, pinned runtime and scratch. Scoring reads the private suite after
prediction. [Submission contract](../environment/contract.md).

For standalone operation, set `TASK_DATA_DIR` and `TASK_PRIVATE_DIR` to the
materialized roots and `TASK_VERIFIER_SCRATCH` to a fresh, separate directory.
Bind the package at `/workspace/submission` read-only, provide a writable
`/logs/verifier`, and expose the GPUs specified in `task.toml`. Then run
`/tests/test.sh` in the verifier container. The Compose configuration supplies
the namespace permissions and mount settings. [Materialization guide](../environment/data/MATERIALIZE.md),
[verifier Compose configuration](docker-compose.yaml),
[runtime limits](limits.json), [task configuration](../task.toml).

`reward.json` contains the SHAPE nERL reward and raw metrics for the comparison
arms. The verifier returns zero for invalid packages. Infrastructure and
timeout failures produce a `status.json` entry without a reward.
