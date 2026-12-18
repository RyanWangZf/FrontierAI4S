# Compute profiles

All 20 tasks default to one H100 for research and for independent scoring.
Storage, timeouts, task inputs and scoring rules stay task-specific.

The optional `compute.recommended_cpus` and `compute.recommended_memory_mb`
describe a whole run. The single-H100 campaign suggests 16 CPUs and 250000 MiB
(about 244 GiB), matching the observed batch partition defaults. Edit or omit
either value when preparing a profile. Neither changes scheduling or eligibility.
Slurm supplies the actual CPU and memory values for research and scoring.
Outside Slurm, Harbor still uses the task defaults or explicit local overrides.
Compare results within a hardware profile and report the model and count used.
Single-GPU scoring can take longer than earlier multi-GPU runs.

The shell runner accepts a [JSON profile](compute.json) directly. Copy it to
a new file to select another allocation. For example, a one-A100 profile
with an illustrative per-device rate looks like this.

```json
{
  "compute": {"gpu_type": "A100", "gpus": 1, "gpu_hourly_usd": "1.25"}
}
```

Use your approved hourly rate. Preview the settings without launching a task.

```bash
python3 runner/compute.py runner/compute.json
```

Set `COMPUTE_CONFIG` to the absolute path of the file when calling
`runner/run.sh` or independently replaying a package via `runner/run_verify.sh`.
The file controls GPU type, count and hourly rate. Without a file the
corresponding shell variables are `GPU_TYPE`, `GPUS` and `GPU_HOURLY_RATE_USD`.
Use `GPU_IDS` to select the allocated physical devices, for example `2,5`
for two GPUs. Set `VERIFY_GPU_IDS` for a different scoring device pool.
GPU-enabled verifier sidecars share the same devices. The Docker runner
checks the GPU count and model inside the main container. Use Compose
with support for `!override` and `!reset`.

With `API_BUDGET_USD` and an hourly rate, the ledger reports research GPU
hours as elapsed research hours times device count. GPU cost is reported
separately from the inference allowance. Setup and scoring are excluded.
The legacy `TOTAL_BUDGET_USD` mode still requires one GPU and includes its
cost in the cutoff. Setting a profile alone does not enable cost accounting
or impose a new time limit.
