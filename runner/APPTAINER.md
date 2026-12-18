# Local Apptainer backend for Codex

The default backend remains Docker. The Apptainer option runs the Codex CLI on the host. A stdio MCP tool launches each shell command in a fresh offline container with the same writable workspace and read-only task inputs. Commands start in /workspace and time out after 300 seconds. Files persist across calls. Processes and shell state do not.

The runner passes the original task instructions to Codex. After a normal turn, the shared budget supervisor resumes the same session with the same continuation prompt as the Harbor runner. All turns use one ledger. The default API cutoff reserves 5% for in-flight usage. Three consecutive resumes under 120 seconds stop the loop. Check budget.json for the stop reason. Reference costs do not guarantee a provider billing cap.

## Prepare a surface-code trial

Run from the repository root. Use a dedicated parent directory for the checkout, trial data, tools and images. Paths must be absolute, free of symlinks and under that parent. Use Python 3.11+, a CUDA-capable SIF with Python, NumPy and the task dependencies, and an Apptainer installation supporting unprivileged offline network namespaces and NVIDIA GPUs. Supply the Codex CLI with the matching codex-code-mode-host beside it and a separate ChatGPT login. The CLI receives a private copy of the login during research.

Set EVAL_ROOT, CODEX_BIN and CODEX_AUTH_JSON. Set APPTAINER_BIN, TASK_SIF and TASK_DATA to the runtime, image and [materialized data directory](../tasks/surface-code-decoding/environment/data/MATERIALIZE.md) containing development, verifier and grader. Generate the task profile and review the image environment and hourly rate before launch.

```bash
mkdir -p "$EVAL_ROOT/envs"
python3 runner/qec_local/profile.py --binary "$APPTAINER_BIN" --image "$TASK_SIF" --data "$TASK_DATA" \
  > "$EVAL_ROOT/envs/surface-code-decoding.apptainer.json"
cfg="$EVAL_ROOT/codex.json"
cat > "$cfg" <<'JSON'
{
  "name": "local-sol",
  "backend": "apptainer",
  "inference_usd": "10",
  "compute": {"gpu_type": "H200", "gpus": 1, "gpu_hourly_usd": "2.50"},
  "agents": {"codex": {"model": "gpt-6.2-sol", "reasoning": "medium"}}
}
JSON
trial=local-sol-codex-surface-code-decoding
python3 runner/campaign prepare --config "$cfg" --batch first --output "$EVAL_ROOT/plan"
python3 runner/campaign check --config "$cfg" --run "$trial" --gpu 0
```

The first batch contains one surface-code trial. The budget applies to each trial separately. To start a live trial and then score its final package, run

```bash
python3 runner/campaign launch --config "$cfg" --batch first --gpu 0 --submit
python3 runner/campaign score --config "$cfg" --run "$trial" --policy final --gpu 0
python3 runner/campaign status --config "$cfg" --run "$trial"
```

Use the all scoring policy for the full submission curve. The shell entry points also accept RUNNER_BACKEND=apptainer with AGENT_KIND=codex, GPU_TYPE, GPU_IDS, CODEX_MODEL and API_BUDGET_USD. Only API budget mode without grace or a time limit is supported.

## Adding a task

Each task needs a trusted envs/TASK.apptainer.json profile. Use [the surface-code generator](qec_local/profile.py) as a working example.

- binary and image select the runtime and SIF. environment contains container environment assignments.
- research maps container targets to read-only host sources. Mount only public code and development data.
- stages defines ordered verification commands. Each stage has a name, argv, gpu flag, timeout in seconds, optional cwd and read-only mounts. Each writes to a fresh /out. Sources can be absolute paths, @code for the archived package, or @NAME for a previous stage's output. Keep labels in a trusted CPU grading stage that never receives the submitted code.
- results selects the attempt directory containing report.json and reward.json. The report must match all expect fields. Numeric reward fields are copied to the archive.

This backend does not build Dockerfiles or run Harbor services. Only surface-code-decoding has been exercised. GPU selection uses CUDA_VISIBLE_DEVICES. Dedicated verifier UIDs, device cgroups and hard CPU and memory quotas are outside this backend. Use trusted profiles and workloads on an isolated host.
