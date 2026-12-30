# runner

## Next large-scale experiment

Use the [elastic campaign](campaign/ELASTIC.md) for the four-model comparison.
Each of 80 trials shares $200 across inference and up to eight concurrent
H100s. Preview it with `python3 runner/campaign prepare --config runner/campaign/elastic.json`.
The no-argument CLI retains the original local API-only profile for compatibility.

## Experiment branch

Use `experiment/unified-runner` for experiment changes. Compare this branch
against `main`, which includes Docker image tools, submission archives and
reference pricing. Keep site configuration, credentials, datasets and results outside Git.

| Workflow | Configuration | Guide |
| --- | --- | --- |
| Local Docker | Default runtime and local compute | [Batch planning](campaign/README.md) |
| Local Apptainer | Top-level `backend` set to `apptainer`, local compute | [Codex trial](APPTAINER.md) |
| Remote GPU | Docker runtime with `compute.backend` set to `remote-slurm` | [Remote campaigns](campaign/REMOTE.md) and [host CLI](SLURM.md) |
| Image preparation | Native Docker, optional ARM64 emulation or Enroot export | [Profiles](images/README.md) |

Plan offline with `python3 runner/campaign.py plan`. Remote planning uses
`python3 runner/campaign.py plan --config runner/campaign/remote.json`.
Neither command submits a job. The Apptainer runtime and remote compute
are separate modes. Do not combine them in one campaign.

## Single trial

Runs one agent session on a task with Harbor, then scores what the agent published with the
task's own verifier.

| file | role |
| --- | --- |
| `run.sh TASK [NAME]` | one command: session, collection, independent score |
| [`images/`](images/README.md) | plan, build, export and verify Docker development images |
| [`data/`](data/README.md) | plan, prepare and verify shared task data |
| [remote-slurm](SLURM.md) | optional host CLI for Slurm GPU requests with shared GPU and node limits |
| `prepare.sh TASK DATA_ROOT` | downloads or builds a task's data, writes `$EVAL_ROOT/envs/TASK.env` |
| `selftest.sh` | install check on a 1-minute task (no GPU): expect reward 1 and a few resumed turns |
| `submission.py` | automatic filesystem watcher, host archive server and numbered submission metadata |
| `score_submissions.sh NAME [all\|final\|sampled] [K]` | score the archived code; results stay in each numbered directory |
| `snapshot.sh` | legacy polling collector (grace-window boundary or `LEGACY_SNAPSHOTS=1`) |
| `score_snapshots.sh NAME [K]` | scores K snapshots spread over the run plus the last: reward over time in `curve.tsv` |
| `run_trial.sh`, `run_verify.sh` | the two halves of `run.sh` |
| `config.sh` | every setting, overridable from the environment |
| `Dockerfile.runner`, `Dockerfile.prepare` | the Harbor runner image and the data-preparation image |
| `harbor_ext/` | Harbor extensions: GPU-aware Docker environment, the continuing Codex, Claude Code and Antigravity agents, the copy agent |

For a local Linux GPU machine with Apptainer and Codex, see the [Apptainer backend](APPTAINER.md).

## Docker setup

1. **Docker.** Install Docker with the NVIDIA container toolkit. The scripts call `sudo -n docker`; override with `DOCKER=docker`.
2. **Runner image.** `docker build -f runner/Dockerfile.runner -t harbor-runner:0.23.0-bx runner`
3. **`EVAL_ROOT`.** A large, **persistent** directory for trials, results and data env files. Local SSDs that are wiped when the VM stops are not persistent.
4. **Agent.** Pick one.
   - **Codex** (`AGENT_KIND=codex`, default):
     - Unpack the Codex 0.160.1 standalone `x86_64-unknown-linux-musl` package. It ships as `~/.codex/packages/standalone/releases/0.160.1-…` with the Codex installer.
     - Point `CODEX_PKG` at it and add that path to `MOUNT_ROOTS`.
     - Log in with a separate Codex home, so that token refreshes cannot log out another session: `CODEX_HOME=~/.codex-eval-auth codex login --device-auth`.
     - Copy its `auth.json` to `$EVAL_ROOT/.authdir/auth.json`, with mode 644 inside a 700 directory. Non-root task images cannot read a 600 file.
   - **Claude Code** (`AGENT_KIND=claude-code`):
     - Set `CLAUDE_BIN` to a host `claude` binary; the default is the one on `PATH`.
     - Authenticate with a subscription login by exporting `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token` (default), or with `ANTHROPIC_API_KEY`.
     - The token is passed by name from your environment and is never written to disk.
   - **Antigravity CLI with Gemini** (`AGENT_KIND=antigravity`):
     - Install `agy` once on the host (`curl -fsSL https://antigravity.google/cli/install.sh | bash`), set `AGY_BIN` to it and add its directory to `MOUNT_ROOTS`. It is mounted read-only into the task container, which has no network to download it.
     - Export `GEMINI_API_KEY` (or `GOOGLE_API_KEY`); it is passed by name and never written to disk. The model defaults to `AGY_MODEL=google/gemini-4-argon`.
     - For a subscription, sign in with `agy` using Google OAuth. Set `AGY_OAUTH_FILE` to the absolute path of the CLI's existing `antigravity-oauth-token` cache, and leave both API key variables unset. The runner copies only that cache into the task container. Use `agy models` to select a slug available to your account.
     - Per-minute quota errors (429) on a shared Gemini project end a turn early; the resume loop waits before continuing.
5. **Data.** `runner/prepare.sh TASK /data/TASK` for each task you will run. Private Hugging Face repositories need `HF_TOKEN`.
   - Add every data root outside `EVAL_ROOT` to `MOUNT_ROOTS`.
   - natural-disease-progression is MIMIC-IV derived: its release is credentialed and its terms forbid redistribution.

6. **Sealed verifier files.** tokamak-magnetic-control, fluid-flow-control and earth-observation-pretraining-transfer
   score against sealed seeds or rosters in `tests/sealed/`, listed by hash in `tests/sealed/SHA256SUMS`. Nothing to set
   up: `stage_sealed.sh` (run by `run_verify.sh`) checks them and stops the verification if a file is missing or
   differs.

Then `runner/selftest.sh`.

## Running

See [compute profiles](COMPUTE.md) for the default one-H100 setup and custom GPU allocations.

### Legacy local API-only comparison

Start with the [batch workflow](campaign/README.md) and
[configuration template](campaign/campaign.json). Run
`python3 runner/campaign prepare --output ./frontier80-plan` for a local
80-row queue. The first four runs cover all agents on surface-code-decoding.
The commands below also support individual trials. Plan one run
per existing track and agent. Neon uses native Antigravity. Kimi, GLM and
DeepSeek use Claude Code with Anthropic-compatible endpoints. The task trees,
starting solutions, instructions and verifier protocols stay unchanged.

First inspect the matrix without credentials, Docker or a GPU.

```bash
python3 runner/campaign.py plan > plan.json
cp runner/campaign/campaign.json "$EVAL_ROOT/comparison.json"
```

Edit the copy before launch. Set a unique campaign name and one shared
`inference_usd` (default 200, giving $4,000 per agent and $16,000 across 80 runs).
Set the [compute profile](campaign/README.md#compute-profiles) separately.
The default is one H100 at a reference rate of $2.50 per GPU-hour.
For each Claude Code route enter the exact unprefixed model ID, trusted HTTPS
`base_url`, approved pricing `edition`, `source` with observation date and
rationale, and positive decimal strings `input` and `output` in USD per million
tokens. All prompt tokens, including cache reads and writes, use the input rate.
The endpoint must report disjoint token counts, output including reasoning once,
and the exact model ID in streaming and result usage. Unpriced reroutes and
inconsistent telemetry invalidate the run. Use a dedicated API key accepted
by that route via `KIMI_API_KEY`, `GLM_API_KEY` or `DEEPSEEK_API_KEY` in the
environment. Never put keys in URLs or the config. Use the normal agy auth above.

Set each `reasoning` to `default` or a supported level (low, medium, high,
xhigh, max). Neon uses the corresponding agy slug suffix. Confirm availability
with the installed CLI and provider. The first run freezes all four profiles,
the matrix and Git revision under `$EVAL_ROOT/campaigns/NAME/manifest.json`.
Use a clean checkout and keep the same revision for scoring. For a small paid
smoke test use a separate campaign name and a reduced budget.

```bash
cfg="$EVAL_ROOT/comparison.json"
python3 runner/campaign.py plan --config "$cfg" > "$EVAL_ROOT/plan.json"
python3 runner/campaign.py check --config "$cfg" --gpu 0
# Select one exact name from the plan on the local Docker host.
trial=frontier80-kimi-atomistic-materials
python3 runner/campaign.py run --config "$cfg" --run "$trial" --gpu 0
python3 runner/campaign.py status --config "$cfg"
# On a host with the task's original verifier resources and shared paths
python3 runner/campaign.py score --config "$cfg" --run "$trial"
```

`check` checks configured credentials by presence, binary paths, the local
runner image, prepared env files and selected GPU identities. It makes no model calls.
Add `--run NAME` to check one route and track. The launch unit is one trial
per allocated GPU. The caller handles scheduling and exclusive device assignment.
Existing trial names cannot restart with fresh spend.

Research and scoring default to one H100 each. `score` evaluates the archives
independently and publishes the final package's reward. The research GPU clock excludes verification
and setup. Only API spend drives the cutoff and budget validity. The inherited
5% reserve signals a stop at $190 for a $200 ceiling. Telemetry can arrive
late. Overruns are invalid and a strict invoice ceiling requires upstream
enforcement. Test each real route at a small budget before the full comparison.

### Other cost-budget modes

The existing time-only setup is unchanged. For a combined-cost experiment,
cap the sum of agent API-equivalent cost and allocated H100 rental time:

```bash
AGENT_KIND=claude-code TOTAL_BUDGET_USD=200 GPUS=1 runner/run.sh TASK
AGENT_KIND=codex TOTAL_BUDGET_USD=200 GPUS=1 runner/run.sh TASK
AGENT_KIND=antigravity AGY_MODEL=google/gemini-4-neon TOTAL_BUDGET_USD=200 GPUS=1 runner/run.sh TASK
```

`GPU_HOURLY_RATE_USD` defaults to 2.50 in total mode. This is a fixed benchmark
rate, not a live cloud quote. All elapsed research time counts, including idle,
CPU work and waiting for the LLM. Setup outside the budget supervisor, data
preparation and independent verification are excluded. Supply a physical H100;
total mode requires GPUS=1. The runner checks the container GPU model. For an API-only
ablation use `API_BUDGET_USD=200` instead (not both).

Set `HOURS=48` as well only if a wall-clock limit is desired; the first constraint
reached stops research. When neither a budget nor time limit is set, the legacy
24 h default applies. `TOTAL_BUDGET_HEADROOM_USD` or `API_BUDGET_HEADROOM_USD`
optionally overrides the corresponding default 5% reserve.
Budget mode requires `GRACE_SECONDS=0`, a new trial name, a compatible Codex,
Claude Code, or Antigravity CLI, and a supported model (see `harbor_ext/budget.py`). CLI versions
are recorded but not enforced; required flags and usage schema are checked.
Run live acceptance with the installed version before official evaluations.

Results include `budget.json` and `budget-usage.jsonl`, with API, GPU and total
cost subtotals and the stop reason. Invalid/over-budget runs may still have a
reward but exit nonzero. This is an estimated research cost bound, not a hard
cap on a provider bill. Codex uses standard list prices and assumes 30-minute
cache writes. Its budget mode disables child model agents and fast mode. Claude
uses raw streaming usage and fixed Anthropic reference prices in both budget
modes; the native result reconciles token counts only, not dollar estimates.
Child model agents and fast mode are disabled in budgeted mode.
Campaign routes for hosted open-weight models use FrontierAI4S-defined token
reference prices, informed by OpenRouter and frozen per benchmark edition,
rather than a live provider quote or actual serving GPU rent. This policy
does not yet add a local-model adapter. Interrupted
requests can have unreported costs; the report flags this uncertainty. See
[API_BUDGET.md](API_BUDGET.md) for the contract and limitations.

Offline tests (no Docker, API keys, GPU or model calls):

```bash
python3 -m unittest discover -s runner/tests -v
```

Live smoke (small paid API budget; no GPU):

```bash
AGENT_KIND=codex API_BUDGET_USD=0.25 runner/selftest.sh
AGENT_KIND=claude-code API_BUDGET_USD=0.25 runner/selftest.sh
AGENT_KIND=antigravity AGY_MODEL=google/gemini-4-neon API_BUDGET_USD=0.25 runner/selftest.sh
```

Choose a smoke budget that lets the selected model publish at least once; an
underspend due to the existing quick-exit guard is not a cutoff test.


```bash
export EVAL_ROOT=/persistent/frontierai4s MOUNT_ROOTS="/data /opt/codex-0.160.1" CODEX_PKG=/opt/codex-0.160.1
AGENT_KIND=codex HOURS=24 runner/run.sh genome-sequence-to-function
AGENT_KIND=claude-code HOURS=48 runner/run.sh single-cell-perturbation-prediction
```

- **Resources.** All research and verifier environments default to one H100. The shell
  entry points accept `GPUS`, `GPU_TYPE` and `GPU_IDS`. Set `VERIFY_GPU_IDS` to select
  different devices for scoring. CPU and memory defaults come from the task.
  The runner applies explicit GPU IDs to GPU-enabled sidecars too. Use Docker Compose
  with support for `!override` and `!reset`. Each parallel run needs its own devices.
  - Verifications take a lock and run one at a time. Point `VERIFY_GPU_IDS` at GPUs that no session is using,
    or score after the sessions end (`run_verify.sh`, `score_snapshots.sh`).
- **Results** go to `$EVAL_ROOT/results/NAME/`:
  - `reward.json` (and `report.json` where the task writes one);
  - `submission/` (the published package);
  - `agent/` (trajectory and session logs);
  - `notes/` (the agent's markdown notes from `/workspace/research`);
  - `submissions/000001/`, `000002/`, ... (each contains `code/`, `metadata.json`, and, after evaluation, `reward.json`, optional `report.json`, `verify.log`, and `attempts/`);
  - `snapshots/` (legacy collector only when enabled or needed for grace).

  Copy them somewhere durable after each run.
- **Automatic submission capture.** The runner starts a Linux inotify watcher in the task container before agent execution. The original task prompt and publication contract are unchanged: agents simply keep their strongest complete candidate at `/workspace/submission`, preferably by atomic directory replacement. The watcher observes the parent directory and the submission tree; atomic directory moves trigger immediate capture, direct writes are debounced for two seconds. Stable packages are streamed to a host-owned archive; incomplete transfers and changes during capture are rejected, and consecutive identical contents are deduplicated. No agent action or official score feedback is needed. Inotify is not a versioned filesystem: very fast replacements, changes during large copies, queue overflow or container termination can coalesce or miss intermediate versions. In-place writes separated by quiet periods can still expose incomplete candidates. The final collected Harbor artifact is always archived and scored separately. Watcher diagnostics are in `agent/submission-watcher.log` and server diagnostics in `submission.log`. The host requires Python's `tarfile.data_filter` (Python 3.12 or patched older Python); task containers require Python 3, Linux inotify and tar. External/absolute symlinks and special files are rejected. Use a fresh run name and allow temporary disk space for an additional tar package.
- **Evaluation.** After research, the independent verifier scores the final and grace packages by default. Set `SUBMISSION_EVAL_POLICY=all` to score every archive serially. Each entry has content hash, capture timestamp, elapsed seconds from archive-server start (includes startup, not exact agent API time), kind, and evaluation status. Every attempt retains its own logs/results; the entry root exposes the latest attempt. `SUBMISSION_EVAL_POLICY=final` scores only the final/grace packages; `SUBMISSION_EVAL_POLICY=sampled SUBMISSION_EVAL_SAMPLES=6` scores selected research events plus final/grace. All successfully captured versions are archived regardless of policy. `bash runner/score_submissions.sh NAME all` fills pending/failed evaluations later. Top-level `reward.json` remains the agent's final chosen submission score, not the maximum sealed score. Final artifacts are archived separately even when identical to an earlier captured version. Grace-window events are excluded from the research curve.
- **Legacy snapshots and curves.** `score_snapshots.sh NAME 6` routes new runs to sampled submission scoring and still supports older polling-only results. `curve.tsv` retains its hours/reward format. The existing polling collector is retained for the grace boundary and can optionally be enabled with `LEGACY_SNAPSHOTS=1`; it does not drive normal automatic captures.
- **Continuation.** Codex and Claude Code end their turn whenever the model answers without a tool call ("research remains active …"), even while training runs in the background. The continuing agents resume the same thread with a prompt that mentions no time budget, until Harbor's agent timeout (`HOURS`). Three resumes in a row that end within 120 s stop the loop. The tasks never tell the agent its budget.
- **Reasoning effort.** `CODEX_REASONING` sets Codex's effort (default `medium`). `CLAUDE_REASONING` sets Claude Code's (`low`, `medium`, `high`, `xhigh` or `max`); left empty, Claude Code uses its own default.
- **Submission window (optional).** `GRACE_SECONDS=300` gives the agent a separate, hard-limited window after `HOURS` in which it is told to stop experimenting and publish its best package.
  - Research ends inside the container after `HOURS`, every process of the agent is stopped, and the package is left alone for one snapshot interval so the collector keeps it as it stood then.
  - The same session is then continued once with the submit prompt (`harbor_ext/trial_options.py`) for at most `GRACE_SECONDS`, and everything is stopped again.
  - The window is not research time. `reward.json` and `submission/` stay the package from the end of research. If the window changed the package, that package is kept and scored apart as `submission-grace/`, `reward-grace.json` and `report-grace.json`; `grace-period.json` records the times, the digests and which case applied. `score_snapshots.sh` leaves versions published in the window out of the curve.
  - The agent is told not to run experiments in the window, but nothing enforces that: read the trajectory after the `harbor.grace_start` line before using a window result.
- **Offline Codex.** The task network policy only lets the agent reach its model endpoint, but Codex's ChatGPT connectors (the `codex_apps` MCP server, for example `github.fetch_file`) fetch external content through that endpoint. The continuing Codex agent therefore disables apps, plugins and the browser tools with `--disable` flags; web search is off through `web_search=disabled`.
- **Two-phase scoring.** Harbor applies resource overrides to the separate verifier too, and a busy agent host should not also grade. So the session's verifier is deferred (the trial then records "verification deferred"), and `run_verify.sh` scores the collected package in a fresh trial with the task's verifier resources.
