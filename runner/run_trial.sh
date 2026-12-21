#!/usr/bin/env bash
# One agent session.
#   run_trial.sh NAME TASK [HOURS]
# API_BUDGET_USD: optional per-trial API budget; HOURS omitted means no research deadline in budget mode.
# Environment: AGENT_KIND=codex|claude-code|antigravity; GPUS=task or N; GPU_IDS=0,1,...
# (pool, default all); AGENT_CPUS / AGENT_MEMORY_MB override the task's resources; DATA_ENV_FILE
# (default $ENVS_DIR/TASK.env). The separate verifier is deferred: score with run_verify.sh.
# Optional: GRACE_SECONDS, a separate submission-only window after HOURS (see
# harbor_ext/trial_options.py).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
name=$1; task=$2; hours=${3-${HOURS:-}}
if [[ ${RUNNER_BACKEND:-docker} == apptainer ]]; then
  [[ $AGENT_KIND == codex && -n $API_BUDGET_USD && -z $hours && -z $TOTAL_BUDGET_USD && $GRACE_SECONDS == 0 ]] ||
    { echo "Apptainer requires Codex API budget mode without hours, total budget or grace" >&2; exit 1; }
  export CODEX_MODEL CODEX_REASONING CODEX_AUTH_JSON API_BUDGET_USD GPU_HOURLY_RATE_USD ENVS_DIR
  export GPU_IDS="${GPU_IDS:-0}" DEFER_SCORING="${DEFER_SCORING:-1}"
  exec python3 "$HARNESS_DIR/apptainer_backend.py" run "$task" "$name"
fi
research_seconds=$(resolve_research_seconds "$hours")
if budget_enabled; then
  [[ "$name" =~ ^[a-zA-Z0-9_.-]+$ && "$name" != "." && "$name" != ".." ]] || { echo "Invalid budget trial name" >&2; exit 1; }
  [ ! -e "$EVAL_ROOT/trials/$name" ] || { echo "Budget trial already exists: $name" >&2; exit 1; }
  mkdir -p "$EVAL_ROOT/.budget-trials"
  mkdir "$EVAL_ROOT/.budget-trials/$name" || { echo "Budget trial name already used: $name" >&2; exit 1; }
fi
data_env="${DATA_ENV_FILE:-$ENVS_DIR/$task.env}"
[ -f "$data_env" ] || { echo "No data env file $data_env (run prepare.sh $task DATA_ROOT)" >&2; exit 1; }
agent_values=$(agent_args); auth_values=$(agent_env)
mapfile -t agent <<< "$agent_values"; mapfile -t auth <<< "$auth_values"
resources=()
if [ "${GPUS:-task}" != task ]; then resources+=(--override-gpus "$GPUS"); cap=(-e "HARBOR_GPU_COUNT=$GPUS"); else cap=(); fi
[ -n "${AGENT_CPUS:-}" ] && resources+=(--override-cpus "$AGENT_CPUS")
[ -n "${AGENT_MEMORY_MB:-}" ] && resources+=(--override-memory-mb "$AGENT_MEMORY_MB")
options=(); agent_timeout=$research_seconds; launcher=(harbor); timeout_args=()
if budget_enabled; then
  launcher=(python3 -m harbor_ext.budget_trial)
  if [ "$AGENT_KIND" = codex ]; then
    auth_mode=codex-auth-json
  elif [ "$AGENT_KIND" = antigravity ]; then
    auth_mode=gemini-api-key
    if [ -n "$AGY_OAUTH_FILE" ]; then auth_mode=google-oauth; fi
  elif [ -n "${ANTHROPIC_API_KEY:-}" ] && [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
    echo "Budget mode requires exactly one Claude credential type" >&2; exit 1
  elif [ -n "${ANTHROPIC_API_KEY:-}" ]; then
    auth_mode=api-key
  else
    auth_mode=oauth
  fi
  if [ -n "${HARBOR_REFERENCE_PROFILE:-}" ]; then
    endpoint=$(python3 -c 'import json,os; print(json.loads(os.environ["HARBOR_REFERENCE_PROFILE"])["base_url"])')
    options+=(-e "ANTHROPIC_BASE_URL=$endpoint")
  fi
  gpu_rate=$GPU_HOURLY_RATE_USD
  if [ -n "$TOTAL_BUDGET_USD" ]; then gpu_rate=${gpu_rate:-2.50}; fi
  options+=(-e "HARBOR_REFERENCE_PROFILE=${HARBOR_REFERENCE_PROFILE:-}"
    -e "HARBOR_BUDGET_REASONING=${HARBOR_BUDGET_REASONING:-}"
    -e "HARBOR_API_BUDGET_USD=$API_BUDGET_USD" -e "HARBOR_API_BUDGET_HEADROOM_USD=$API_BUDGET_HEADROOM_USD"
    -e "HARBOR_TOTAL_BUDGET_USD=$TOTAL_BUDGET_USD" -e "HARBOR_TOTAL_BUDGET_HEADROOM_USD=$TOTAL_BUDGET_HEADROOM_USD"
    -e "FRONTIER_ELASTIC=${FRONTIER_ELASTIC:-}"
    -e "HARBOR_GPU_HOURLY_RATE_USD=$gpu_rate"
    -e "HARBOR_BUDGET_GPUS=${GPUS:-task}" -e "HARBOR_BUDGET_SECONDS=$research_seconds" -e "HARBOR_BUDGET_MODEL=$(budget_model)"
    -e "HARBOR_BUDGET_TRIAL=$name" -e "HARBOR_BUDGET_AUTH_MODE=$auth_mode")
fi
if [ "${GRACE_SECONDS%.*}" -gt 0 ] 2>/dev/null; then
  # The agent's own script ends research after HOURS, waits one snapshot interval so the collector
  # keeps the package as it stood then, and runs the window; Harbor's timeout is only a backstop.
  settle=$(( ${SNAPSHOT_INTERVAL:-60} + 15 ))
  options+=(-e "HARBOR_RESEARCH_SECONDS=$research_seconds" -e "HARBOR_GRACE_SECONDS=${GRACE_SECONDS%.*}" -e "HARBOR_GRACE_SETTLE_SECONDS=$settle")
  agent_timeout=$(( research_seconds + settle + ${GRACE_SECONDS%.*} + 180 ))
fi
budget_enabled || timeout_args=(--agent-timeout "$agent_timeout")
mkdir -p "$EVAL_ROOT/trials" "$EVAL_ROOT/research/$name"
submit_options=()
if [ -n "${FRONTIER_SUBMIT_SOCKET_DIR:-}" ]; then
  submit_options+=(-e "FRONTIER_SUBMIT_SOCKET_DIR=$FRONTIER_SUBMIT_SOCKET_DIR"
    -v "$FRONTIER_SUBMIT_SOCKET_DIR:$FRONTIER_SUBMIT_SOCKET_DIR:ro")
fi
$DOCKER run --rm --name "run-$name" $(runner_mounts) "${submit_options[@]}" -w "$EVAL_ROOT" \
  -e PYTHONPATH="$HARNESS_DIR" -e HARBOR_GPU_DEVICE_IDS="${GPU_IDS:-}" -e "HARBOR_GPU_TYPE=$GPU_TYPE" "${cap[@]}" -e HARBOR_SKIP_VERIFIER=1 -e HARBOR_BUILD_NETWORK="${HARBOR_BUILD_NETWORK:-}" \
  "${auth[@]}" "${options[@]}" -e TASK_RESEARCH_DIR="$EVAL_ROOT/research/$name" --env-file "$data_env" \
  "$RUNNER_IMAGE" "${launcher[@]}" trial start -p "${FRONTIER_RESEARCH_TASK:-$TASKS_DIR/$task}" "${agent[@]}" \
  --env harbor_ext.local_gpu_docker:LocalGpuDockerEnvironment "${resources[@]}" \
  "${timeout_args[@]}" \
  --trial-name "$name" --trials-dir "$EVAL_ROOT/trials"
