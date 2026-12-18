# Shared settings for the runner scripts. Override any of them in the environment.
HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HARNESS_DIR/.." && pwd)"
: "${EVAL_ROOT:?Set EVAL_ROOT to a large, persistent, writable directory (trials, results, data env files)}"
TASKS_DIR="${TASKS_DIR:-$REPO_ROOT/tasks}"
if [ -n "${COMPUTE_CONFIG:-}" ]; then
  compute_values=$(python3 "$HARNESS_DIR/compute.py" "$COMPUTE_CONFIG") || exit 1
  read -r GPU_TYPE GPUS compute_rate <<< "$compute_values"
  if [ -n "${API_BUDGET_USD:-}${TOTAL_BUDGET_USD:-}" ]; then GPU_HOURLY_RATE_USD=$compute_rate; fi
fi
GPUS="${GPUS:-1}"
GPU_TYPE="${GPU_TYPE:-H100}"
export GPUS GPU_TYPE
RUNNER_IMAGE="${RUNNER_IMAGE:-harbor-runner:0.23.0-bx}"
# sudo resets the environment; keep the credentials that are forwarded by name (-e NAME).
DOCKER="${DOCKER:-sudo -n --preserve-env=GEMINI_API_KEY,GOOGLE_API_KEY,CLAUDE_CODE_OAUTH_TOKEN,ANTHROPIC_API_KEY,HF_TOKEN,TORCH_CUDA_INDEX docker}"
ENVS_DIR="${ENVS_DIR:-$EVAL_ROOT/envs}"                 # <task>.env written by prepare.sh
# Agent harness: codex (default), claude-code or antigravity. Each resumes the same thread whenever
# the model ends its turn, with a prompt that says nothing about time.
AGENT_KIND="${AGENT_KIND:-codex}"
# Codex: the standalone x86_64-unknown-linux-musl package (bin/codex, bin/codex-code-mode-host,
# codex-path/rg) and an auth.json from a separate login (mode 644 inside a 700 directory).
CODEX_PKG="${CODEX_PKG:-$EVAL_ROOT/codex-pkg}"
CODEX_AUTH_JSON="${CODEX_AUTH_JSON:-$EVAL_ROOT/.authdir/auth.json}"
CODEX_MODEL="${CODEX_MODEL:-openai/gpt-6.1-sol}"
CODEX_REASONING="${CODEX_REASONING:-medium}"
CODEX_VERSION="${CODEX_VERSION:-0.160.1}"
# Claude Code: a host binary mounted read-only; auth from CLAUDE_CODE_OAUTH_TOKEN (login, default,
# made by `claude setup-token`) or ANTHROPIC_API_KEY, read from the caller's environment.
CLAUDE_BIN="${CLAUDE_BIN:-$(command -v claude 2>/dev/null || true)}"
CLAUDE_MODEL="${CLAUDE_MODEL:-anthropic/claude-opus-5-5}"
CLAUDE_REASONING="${CLAUDE_REASONING:-}"                # reasoning effort (low|medium|high|xhigh|max); empty: Claude Code's default
# Antigravity CLI (agy, Gemini models): a host binary mounted read-only (install it once with
# `curl -fsSL https://antigravity.google/cli/install.sh | bash`); auth from GEMINI_API_KEY
# (or GOOGLE_API_KEY), or an existing CLI subscription login cache.
AGY_BIN="${AGY_BIN:-$(command -v agy 2>/dev/null || echo "$HOME/.local/bin/agy")}"
AGY_MODEL="${AGY_MODEL:-google/gemini-4-argon}"
AGY_OAUTH_FILE="${AGY_OAUTH_FILE:-}"
# Host directories the runner container must see at the same path (space separated), for example
# the data roots in the env files. EVAL_ROOT, the tasks and this directory are always mounted.
MOUNT_ROOTS="${MOUNT_ROOTS:-}"
# Optional, off by default (harbor_ext/trial_options.py): a separate submission-only window of
# GRACE_SECONDS after the research time (HOURS). The package from the end of research stays the
# result; a package changed in the window is scored apart.
GRACE_SECONDS="${GRACE_SECONDS:-0}"
# Optional per-trial list-price-equivalent API budget.
API_BUDGET_USD="${API_BUDGET_USD:-}"
API_BUDGET_HEADROOM_USD="${API_BUDGET_HEADROOM_USD:-}"
# Total research budget (API + allocated GPU wall time); mutually exclusive with API-only mode.
TOTAL_BUDGET_USD="${TOTAL_BUDGET_USD:-}"
TOTAL_BUDGET_HEADROOM_USD="${TOTAL_BUDGET_HEADROOM_USD:-}"
GPU_HOURLY_RATE_USD="${GPU_HOURLY_RATE_USD:-}"
budget_enabled() { [ -n "$API_BUDGET_USD$TOTAL_BUDGET_USD" ]; }

budget_model() {
  case "$AGENT_KIND" in
    codex) printf "%s\n" "$CODEX_MODEL" ;;
    claude-code) printf "%s\n" "$CLAUDE_MODEL" ;;
    *) printf "%s\n" "$AGY_MODEL" ;;
  esac
}

resolve_research_seconds() {
  python3 "$HARNESS_DIR/harbor_ext/budget.py" resolve "$AGENT_KIND" "$(budget_model)" \
    "$API_BUDGET_USD" "${1:-}" "$GRACE_SECONDS" "$API_BUDGET_HEADROOM_USD" "$CODEX_VERSION" \
    --total "$TOTAL_BUDGET_USD" --total-headroom "$TOTAL_BUDGET_HEADROOM_USD" \
    --gpu-rate "$GPU_HOURLY_RATE_USD" --gpus "${GPUS:-task}"
}

# Sealed verifier files (tests/sealed/SHA256SUMS) ship with the tasks; stage_sealed.sh checks them before
# scoring and takes a missing one from SEALED_DIR when set.
SEALED_DIR="${SEALED_DIR:-}"
export SEALED_DIR

runner_mounts() {
  local d
  echo -n "-v /var/run/docker.sock:/var/run/docker.sock"
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    local cpus=${FRONTIER_SLURM_CPUS:-} memory=${FRONTIER_SLURM_MEMORY_MB:-}
    if [ -z "$cpus" ] || [ -z "$memory" ]; then
      read -r cpus memory < <(python3 "$HARNESS_DIR/slurm_resources.py")
    fi
    printf ' -e HARBOR_SLURM_CPUS=%d -e HARBOR_SLURM_MEMORY_MB=%d' "$cpus" "$memory"
  fi
  [ -z "${TORCH_CUDA_INDEX:-}" ] || echo -n " -e TORCH_CUDA_INDEX"
  for d in "$HARNESS_DIR" "$EVAL_ROOT" "$TASKS_DIR" $MOUNT_ROOTS; do echo -n " -v $d:$d"; done
}

agent_args() {
  case "$AGENT_KIND" in
    codex)
      printf '%s\n' -a harbor_ext.codex_continue:ContinuingCodex -m "$CODEX_MODEL" \
        --agent-kwarg "reasoning_effort=$CODEX_REASONING" --agent-kwarg web_search=disabled \
        --agent-kwarg "version=$CODEX_VERSION" \
        --mounts "[{\"type\":\"bind\",\"source\":\"$CODEX_PKG/bin/codex\",\"target\":\"/usr/local/bin/codex\",\"read_only\":true},{\"type\":\"bind\",\"source\":\"$CODEX_PKG/bin/codex-code-mode-host\",\"target\":\"/usr/local/bin/codex-code-mode-host\",\"read_only\":true},{\"type\":\"bind\",\"source\":\"$CODEX_PKG/codex-path/rg\",\"target\":\"/usr/local/bin/rg\",\"read_only\":true}]" \
        --allow-agent-host chatgpt.com --allow-agent-host auth.openai.com --allow-agent-host api.openai.com ;;
    claude-code)
      local host=api.anthropic.com
      if [ -n "${HARBOR_REFERENCE_PROFILE:-}" ]; then
        host=$(python3 -c 'import json,os,urllib.parse; print(urllib.parse.urlsplit(json.loads(os.environ["HARBOR_REFERENCE_PROFILE"])["base_url"]).hostname)') || return 1
      fi
      printf '%s\n' -a harbor_ext.claude_continue:ContinuingClaudeCode -m "$CLAUDE_MODEL" \
        --mounts "[{\"type\":\"bind\",\"source\":\"$CLAUDE_BIN\",\"target\":\"/usr/local/bin/claude\",\"read_only\":true}]" \
        --allow-agent-host "$host"
      [ -n "$CLAUDE_REASONING" ] && printf '%s\n' --agent-kwarg "reasoning_effort=$CLAUDE_REASONING"
      return 0 ;;
    antigravity)
      local -a agy_hosts=(--allow-agent-host generativelanguage.googleapis.com)
      if [ -n "$AGY_OAUTH_FILE" ]; then
        agy_hosts=(--allow-agent-host daily-cloudcode-pa.googleapis.com
                   --allow-agent-host cloudcode-pa.googleapis.com
                   --allow-agent-host oauth2.googleapis.com
                   --allow-agent-host www.googleapis.com
                   --allow-agent-host jetski-webchannel.googleapis.com)
      fi
      printf '%s\n' -a harbor_ext.antigravity_continue:ContinuingAntigravity -m "$AGY_MODEL" \
        --mounts "[{\"type\":\"bind\",\"source\":\"$AGY_BIN\",\"target\":\"/usr/local/bin/agy\",\"read_only\":true}]" \
        "${agy_hosts[@]}" ;;
    *) echo "AGENT_KIND must be codex, claude-code or antigravity" >&2; return 1 ;;
  esac
}

agent_env() {
  case "$AGENT_KIND" in
    codex) printf '%s\n' -e "CODEX_AUTH_JSON_PATH=$CODEX_AUTH_JSON" ;;
    claude-code)
      [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}" ] || {
        echo "Set CLAUDE_CODE_OAUTH_TOKEN (claude setup-token) or ANTHROPIC_API_KEY" >&2; return 1; }
      [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && printf '%s\n' -e CLAUDE_CODE_OAUTH_TOKEN
      [ -n "${ANTHROPIC_API_KEY:-}" ] && printf '%s\n' -e ANTHROPIC_API_KEY
      return 0 ;;
    antigravity)
      if [ -n "$AGY_OAUTH_FILE" ]; then
        if [ -n "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ]; then
          echo "Unset Gemini API keys when using AGY_OAUTH_FILE" >&2; return 1
        fi
        if [[ "$AGY_OAUTH_FILE" != /* ]] || [ ! -f "$AGY_OAUTH_FILE" ] || [ ! -r "$AGY_OAUTH_FILE" ]; then
          echo "AGY_OAUTH_FILE requires an absolute path to a readable agy login cache" >&2; return 1
        fi
        printf '%s\n' -v "$AGY_OAUTH_FILE:/run/frontier-agy-oauth:ro" -e AGY_OAUTH_FILE=/run/frontier-agy-oauth
        return 0
      fi
      [ -n "${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}" ] || {
        echo "Set GEMINI_API_KEY (or GOOGLE_API_KEY)" >&2; return 1; }
      [ -n "${GEMINI_API_KEY:-}" ] && printf '%s\n' -e GEMINI_API_KEY
      [ -n "${GOOGLE_API_KEY:-}" ] && printf '%s\n' -e GOOGLE_API_KEY
      return 0 ;;
  esac
}
