# Local Apptainer backend for Codex

Docker remains the default backend. Each Apptainer research trial starts one long-lived container. The budget supervisor, Codex CLI, native Codex shell tools and training processes run inside it. Commands start in /workspace. The runner imposes no per-command deadline. Long commands can yield to Codex and resume through its native process tools. Separate shells need not share environment variables. For jobs that must outlive a CLI turn, use a detached process with redirected standard streams. The trial supervisor cleans up remaining processes at trial end. Verification uses fresh offline containers and retains its independent stage timeouts.

## Model-only networking

The container starts with `--containall --cleanenv --net --network none`. Startup fails if any interface other than loopback is present. Apptainer provides the isolation boundary, so the nested Codex process has full shell permissions inside the sandbox. Web search, apps, plugins, browser tools, image generation and subagents are disabled.

Codex sends streaming requests to a private loopback listener. It connects to a per-trial Unix socket mounted read-only under /model. A host gateway accepts only POST /v1/responses for the selected model, with local tools. It constructs the upstream HTTPS request itself and rejects redirects. ChatGPT logins use chatgpt.com/backend-api/codex/responses. API keys use api.openai.com/v1/responses. The gateway never mounts the login file. The model receives the prompt and any tool outputs included by Codex. Other processes inside the trial can also reach the model socket. The gateway serializes requests, counts completed response usage against the trial allowance and stops admitting requests after an unmetered stream. Verification has no model socket.

The runner passes the original task instructions to Codex. After a normal turn, the shared budget supervisor resumes the same session with the same continuation prompt as the Harbor runner. All turns use one ledger. The default API cutoff reserves 5% for in-flight usage. The gateway also stops forwarding new requests once the confirmed spend reaches this cutoff. Check gateway-usage.jsonl for individual costs. A null cost means the stream ended without final usage. Successful short turns also resume until the API budget cutoff. Failed invocations and accounting errors stop the trial. Check budget.json for the stop reason. Reference costs do not guarantee a provider billing cap.

## Prepare a surface-code trial

Run from the repository root. Use a dedicated parent directory for the checkout, trial data, tools and images. Paths must be absolute, free of symlinks and under that parent. Use Python 3.11+, a CUDA-capable SIF with Python, NumPy and the task dependencies, and an Apptainer installation supporting unprivileged offline network namespaces and NVIDIA GPUs. Supply the Codex CLI with the matching codex-code-mode-host beside it. Use a current dedicated ChatGPT login or an auth JSON file containing OPENAI_API_KEY. Keep this file outside all task mounts. Refresh an expired login on the host before starting a trial. The gateway does not grant access to login or token refresh endpoints. Set TMPDIR to a short private directory under the checkout parent for Unix sockets.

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

During research the live budget and events are under results/TRIAL/agent and the combined process log is results/TRIAL/research.log. The host copies the budget and events to results/TRIAL at exit. The submission watcher stays on the host.

This backend does not build Dockerfiles or run Harbor services. Only surface-code-decoding has been exercised. GPU selection uses CUDA_VISIBLE_DEVICES. Dedicated verifier UIDs, device cgroups and hard CPU and memory quotas are outside this backend. Use trusted profiles and workloads on an isolated host.

## Test without a provider

After preparing the profile, run `python3 runner/tests/apptainer_smoke.py --gpu 0` with EVAL_ROOT, TMPDIR and CODEX_BIN set. This uses the real H200 sandbox and Codex CLI, a dummy credential and scripted responses. A 306-second shell command writes a file that the same session reads on resume. The reported token counts are synthetic. Use `--seconds 3` for a short check.
