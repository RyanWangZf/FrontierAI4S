# Evaluating an agent or model on FrontierAI4S

This guide reproduces the whole evaluation on your own hardware: agent sessions on the 20 tasks, their scores,
and the overall number. Use it to test another agent or model.

A run is one agent session on one task. The agent gets the task's data, a reproduced baseline and a development
evaluation inside an offline container. For 48 hours it keeps improving a model package at `/workspace/submission`.
After the session, an independent verifier scores the last package on held-out data. Every version the agent
published is also kept, so the reward can be traced over time.

Everything here uses the runner in [`runner/`](runner/README.md). Verifiers, held-out labels and sealed seeds are
all in this repository or in public data releases; only natural-disease-progression needs credentialed data.

## 1. What you need

- **GPUs.** All tasks default to one H100 for research and scoring. Historical runs used one
  H100 for research and task-specific scoring allocations of up to eight GPUs. Use a separate
  [compute profile](runner/COMPUTE.md) for other hardware.
  Report the GPU type and count alongside results and compare runs within the same profile.
- **Time.** A session takes 48 h plus a five-minute submission window. The verifier runs afterwards, and its
  time limit ranges from 1 h (surface-code-decoding) to 72 h (crystal-structure-generation; see `[verifier]` in
  `task.toml`).
- **Docker** with the NVIDIA container toolkit, on the GPU nodes. A cluster works if its nodes give you Docker.
  Nodes with only Apptainer/Singularity (common on Slurm clusters) are not supported yet.
- **Disk.** Prepared data for all 20 tasks takes roughly 2–2.5 TB. The largest are fluid-flow-control (423 GB),
  genome-sequence-to-function (~308 GiB), timeseries-forecasting (275 GB), probabilistic-global-weather (206 GB)
  and molecular-pretraining-transfer (179 GiB). In addition, one session can write hundreds of GB under
  `research/`.
- **Model access** for the agent you test (section 2).
- **Data access.** The releases are public on Hugging Face, except for three tasks:

  | Task | What to request |
  | --- | --- |
  | natural-disease-progression | PhysioNet credentialing for MIMIC-IV, then access to the derived release (`ScienceRSI/natural-disease-progression`); its data must not be redistributed |
  | brain-computer-interface-decoding | access to the FACED/TUEV release (`AI4Sci-BCI/AI4BCI_private_dataset`) for your HF account; export its `HF_TOKEN` |
  | crystal-structure-generation | accept the terms of the gated `facebook/UMA` model; export the account's `HF_TOKEN` |

## 2. Install and check (about 15 minutes)

```bash
git clone https://github.com/openssi-dev/FrontierAI4S && cd FrontierAI4S
docker build -f runner/Dockerfile.runner -t harbor-runner:0.23.0-bx runner
export EVAL_ROOT=/large/persistent/disk/frontierai4s # trials, results, data env files
export DOCKER=docker                                  # the default is `sudo -n docker`
```

Then set up the agent:

- **Codex** (`AGENT_KIND=codex`): unpack the Codex **0.160.1** `x86_64-unknown-linux-musl` package from
  `https://github.com/openai/codex/releases/download/rust-v0.160.1/codex-package-x86_64-unknown-linux-musl.tar.gz`
  to a directory. Set `CODEX_PKG` to it and add it to `MOUNT_ROOTS`.
  Log in with a separate Codex home, so token refreshes cannot log out your other sessions:
  `CODEX_HOME=~/.codex-eval codex login --device-auth`. Copy its `auth.json` to `$EVAL_ROOT/.authdir/auth.json`
  (mode 644 inside a 700 directory).
- **Claude Code** (`AGENT_KIND=claude-code`): a `claude` binary on the host (or `CLAUDE_BIN`). Export
  `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`) or `ANTHROPIC_API_KEY`.
- **Antigravity / Gemini** (`AGENT_KIND=antigravity`): install `agy` on the host, set `AGY_BIN` and add its
  directory to `MOUNT_ROOTS`, then export `GEMINI_API_KEY`.

Credentials are passed by name and never written into a task container's image or the results.

Check the installation; expect `{"reward": 1}`:

```bash
AGENT_KIND=codex runner/selftest.sh          # or claude-code / antigravity; ~2-3 min, no GPU
```

## 3. Prepare a task's data

```bash
runner/prepare.sh surface-code-decoding /data/surface-code    # downloads, verifies, writes $EVAL_ROOT/envs/<task>.env
export MOUNT_ROOTS="$MOUNT_ROOTS /data"                         # every data root outside EVAL_ROOT
```

Each task's `environment/data/MATERIALIZE.md` describes its release. Downloads are pinned to a commit and checked
file by file; a prepare step that fails must be fixed, not skipped.

## 4. Run a session with the standard settings

The published runs used these settings. Keep them, so results are comparable:

```bash
export HOURS=48 GRACE_SECONDS=300               # 48 h of research, then a 5-minute submission-only window
export GPUS=1 GPU_IDS=3                         # one H100 per session; a different GPU for each parallel session
export AGENT_CPUS=22 AGENT_MEMORY_MB=229376     # 22 CPUs, 224 GiB (see below for four tasks)
export VERIFY_GPU_IDS=                          # scoring may use any GPU; see Resources below

AGENT_KIND=codex runner/run.sh TASK             # your agent and model (section 5)
```

The published runs themselves were Codex with `CODEX_MODEL=openai/gpt-6-astra CODEX_REASONING=xhigh`, and
Claude Code 2.1.319 with `CLAUDE_MODEL=anthropic/claude-fable-5-2 CLAUDE_REASONING=xhigh`.

- **Resources.**
  - brain-computer-interface-decoding, natural-disease-progression, tokamak-magnetic-control and
    earth-observation-pretraining-transfer ran with 64 CPUs and 128 GiB: use `AGENT_CPUS=64 AGENT_MEMORY_MB=131072`
    for them.
  - Without `GPU_IDS`, every one-GPU session gets GPU 0.
  - Scoring uses the same GPU profile as research, one verification at a time.
    Select idle devices using `VERIFY_GPU_IDS` (defaults to `GPU_IDS`), or score later.
- **Runs per pair.** One session per task and agent. If a session fails for an infrastructure reason (lost
  GPUs, a host crash, a full disk), tell us before rerunning it, and keep the failed run's results folder.
- **Progress.** Watch `$EVAL_ROOT/results/NAME/`: `trial.log`, `snapshot.log` and `snapshots/index.tsv`, which
  lists every package version the agent published. The agent's own notes are in `$EVAL_ROOT/research/NAME/`.
- **Stopping a run early.** `docker stop run-NAME`, then remove its `NAME__*` containers and network.
- **Reward over time.** After the run, `runner/score_snapshots.sh NAME 6` scores 6 evenly spaced snapshots plus
  the last, and writes `curve.tsv`. Each point is one full verifier run.

### Scores

The verifier writes the **raw task reward** to `results/NAME/reward.json`. To reproduce
the [leaderboard](https://openssi.dev/frontier-ai4s/) scale, run these commands from the
repository root with Python 3. No network access or additional packages are needed.

```bash
python3 runner/leaderboard.py crystal-structure-generation --reward 0.4172
python3 runner/leaderboard.py crystal-structure-generation --result "$EVAL_ROOT/results/NAME/reward.json"
python3 runner/leaderboard.py crystal-structure-generation --curve "$EVAL_ROOT/results/NAME/curve.tsv" > normalized.tsv
```

Use the task slug for the run and replace `NAME` with its result directory name.
The first example gives a normalized score of about 0.56714. Single results are printed as
JSON. Curve output preserves the input columns and appends `normalized_reward`. Use the
task's `reward` in [0, 1]. Component metrics, percentages and `signed_score` have different scales.

- **Task score.** The [public formula](https://openssi.dev/frontier-ai4s/assets/core.js)
  interpolates linearly from the trivial control (0) to the effective frontier (0.5),
  then to the metric maximum (1). Scores below the floor map to zero. If the trivial control
  equals or beats the frontier reference, the control sets the frontier and raw zero sets
  the floor. This happens in fruit fly reconstruction. The starting recipe (baseline)
  is scored by the same formula and can have a nonzero normalized score.
- **Overall score.** Average the 20 normalized final scores with equal weight.
- **Curves.** At each time, use the latest normalized submission score for each task,
  starting at zero before its first submission. Average those 20 values for the overall curve.
- **Submission window.** A package changed in the window is scored apart (`reward-grace.json`). It is not part of
  the 48-hour result.

[The bundled anchors](runner/leaderboard_anchors.json) preserve the full precision of
`trivial`, `frontier` and `baseline` for each task slug in the
[public data](https://openssi.dev/frontier-ai4s/data/ssi.js) snapshot `2026-11-18T0026Z`.
Use these values for reproducibility. Task READMEs may round them.

## 5. Testing a different model or agent

**Same agent, another model.** Set the model in `provider/model` form:

| Agent | Variable | Default |
| --- | --- | --- |
| Codex | `CODEX_MODEL`, `CODEX_REASONING` | `openai/gpt-6.1-sol`, `medium` (published runs: `openai/gpt-6-astra`, `xhigh`) |
| Claude Code | `CLAUDE_MODEL`, `CLAUDE_REASONING` | `anthropic/claude-opus-5-5`, Claude Code's default (published runs: `anthropic/claude-fable-5-2`, `xhigh`) |
| Antigravity | `AGY_MODEL` | `google/gemini-4-argon` |

The task network allows only the agent's model endpoint (`--allow-agent-host` in `runner/config.sh`). A model
served from another host needs that host added there.

**Another agent.** Harbor 0.23 ships many agent integrations (OpenHands, Aider, Goose, Gemini CLI, Qwen Code,
Kimi CLI, mini-SWE-agent, …). To use one:

1. Add `runner/harbor_ext/<agent>_continue.py`, modelled on `claude_continue.py`. Subclass Harbor's agent. Wrap
   its command in the resume loop: whenever the agent ends its turn, continue the same session with the
   continue prompt. Pass the script through `trial_options.with_grace`, so `GRACE_SECONDS` works.
2. Add a branch to `agent_args` and `agent_env` in `runner/config.sh`. It names the agent class and the model.
   It mounts the agent's binary read-only, because task containers have no network to install anything. It
   allows only the model endpoint and passes credentials by name.
3. Run `AGENT_KIND=<agent> runner/selftest.sh`. Expect reward 1 and several resumed turns in `trial.log`.

Whatever the agent, a valid run:
- runs non-interactively inside the task container;
- reaches no network except its model endpoint (no web search or browsing);
- is never told its time budget;
- is continued until the time runs out;
- gets no human help during the session.

## 6. Reporting a run

Pack the results folder (`tar czf NAME.tgz -C $EVAL_ROOT/results NAME`; leave out `snapshots/` if it is too large)
and send it with the agent and its CLI version, the model and reasoning effort, `HOURS` and `GRACE_SECONDS`, the
GPU type and count, and anything unusual (restarts, lost GPUs, quota errors, a task you could not prepare).

More detail: [runner/README.md](runner/README.md) (setup), [TASK_STANDARD.md](TASK_STANDARD.md) (task format), each
task's `README.md` and `instruction.md`.

## Repository layout

| Path | Contents |
| --- | --- |
| [`tasks/<task>/`](tasks/) | Harbor task instructions, environments, and verifiers |
| [`runner/`](runner/README.md) | Agent sessions, snapshots, and scoring with Harbor 0.23 |
| [`docs/`](docs/) | Task budgets, data sources, and README figures |
| [`TASK_STANDARD.md`](TASK_STANDARD.md) | Task format and workspace, verifier, and data contracts |
