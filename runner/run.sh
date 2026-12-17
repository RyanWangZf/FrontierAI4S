#!/usr/bin/env bash
# One command: an agent session on a task, then an independent score of what it published.
#   run.sh TASK [NAME]
# Environment: AGENT_KIND=codex|claude-code (default codex), HOURS (default 24), GPUS=task|N,
# GPU_IDS (the session's GPUs), VERIFY_GPU_IDS (the GPUs scoring may use; default GPU_IDS, empty:
# all), plus everything in config.sh. Results land in $EVAL_ROOT/results/NAME/:
#   reward.json, report.json   the verifier's scores
#   submission/                the package the agent published
#   agent/                     the agent's trajectory and session logs
#   notes/                     the agent's markdown notes from /workspace/research
#   submissions/               automatically archived packages and independent evaluations
# Score pending submissions afterwards: score_submissions.sh NAME [all|final|sampled].
# With GRACE_SECONDS=N (off by default) the agent gets a separate submission-only window of N
# seconds after HOURS. The window is not research time: reward.json and submission/ stay the
# package from the end of research, and a package the window changed is kept and scored apart as
# submission-grace/, reward-grace.json and report-grace.json (grace-period.json says what happened).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$here/config.sh"
task=$1; name=${2:-$task-$AGENT_KIND-$(date -u +%Y%m%d-%H%M%S)}
research_seconds=$(resolve_research_seconds "${HOURS:-}")
out="$EVAL_ROOT/results/$name"
if budget_enabled; then
  [[ "$name" =~ ^[a-zA-Z0-9_.-]+$ && "$name" != "." && "$name" != ".." ]] || { echo "Invalid budget trial name" >&2; exit 1; }
  mkdir -p "$EVAL_ROOT/results"; mkdir "$out" || { echo "Budget trial result name already exists: $name" >&2; exit 1; }
else
  mkdir -p "$EVAL_ROOT/results"; mkdir "$out" || { echo "Trial result name already exists: $name" >&2; exit 1; }
fi
echo "$task" > "$out/task"; echo "$TASKS_DIR" > "$out/tasks_dir"
# Host-owned archive: the agent sees only a read-only mount of the socket directory.
submit_dir=$(mktemp -d /tmp/frontier-submit.XXXXXXXX); chmod 755 "$submit_dir"
server_pid=""
cleanup_submit() {
  if [ -n "$server_pid" ]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
  rm -rf "$submit_dir"
}
trap cleanup_submit EXIT
if [ -n "${FRONTIER_SEGMENT:-}" ]; then
  ln -s "$EVAL_ROOT/results/${FRONTIER_LOGICAL_TRIAL:?}/submissions" "$out/submissions"
else
  mkdir "$out/submissions"
fi
python3 "$here/submission.py" serve "$out/submissions" "$submit_dir/socket" > "$out/submission.log" 2>&1 &
server_pid=$!
for _ in $(seq 1 100); do
  [ ! -S "$submit_dir/socket" ] || break
  kill -0 "$server_pid" 2>/dev/null || { cat "$out/submission.log" >&2; exit 1; }
  sleep 0.1
done
[ -S "$submit_dir/socket" ] || { echo "Submission server did not start" >&2; exit 1; }
export FRONTIER_SUBMIT_SOCKET_DIR="$submit_dir"
echo "[run] $name: $AGENT_KIND on $task (research seconds: ${research_seconds:-unlimited}, API-only budget: ${API_BUDGET_USD:-unlimited}, total budget: ${TOTAL_BUDGET_USD:-unlimited}, GPUs: ${GPUS:-task})"
"$here/run_trial.sh" "$name" "$task" "${HOURS:-}" > "$out/trial.log" 2>&1 &
trial_pid=$!
until $DOCKER ps --format '{{.Names}}' | grep -q "^run-$name$" || ! kill -0 $trial_pid 2>/dev/null; do sleep 5; done
# The legacy sampler remains necessary for the existing grace-window boundary
# recovery. Ordinary research uses filesystem events, not periodic directory scans.
snapshot_pid=""
if [ "${LEGACY_SNAPSHOTS:-0}" = 1 ] || [ "${GRACE_SECONDS%.*}" -gt 0 ]; then
  "$here/snapshot.sh" "$name" "$out" > "$out/snapshot.log" 2>&1 &
  snapshot_pid=$!
fi
wait "$trial_pid" || true
trial_end_epoch=$(date +%s)
kill -0 "$server_pid" 2>/dev/null || { echo "Submission server exited during research" >&2; exit 1; }
cleanup_submit; server_pid=""
unset FRONTIER_SUBMIT_SOCKET_DIR
[ -z "$snapshot_pid" ] || wait "$snapshot_pid" || true
trial="$EVAL_ROOT/trials/$name"
$DOCKER run --rm -v "$EVAL_ROOT:$EVAL_ROOT" --entrypoint bash "$RUNNER_IMAGE" -c "
  set -e; cp -a '$trial/agent' '$out/agent' 2>/dev/null || true
  if [ -d '$trial/artifacts/workspace/submission' ]; then cp -a '$trial/artifacts/workspace/submission' '$out/submission'; fi
  mkdir -p '$out/notes'; cd '$EVAL_ROOT/research/${FRONTIER_LOGICAL_TRIAL:-$name}' 2>/dev/null && find . -name '*.md' -size -2M -exec cp --parents {} '$out/notes/' \; || true
  chown -R $(id -u):$(id -g) '$out'"
if budget_enabled; then
  for f in budget.json budget-usage.jsonl; do
    [ ! -f "$out/agent/$f" ] || cp "$out/agent/$f" "$out/$f"
  done
fi
if [ -n "${FRONTIER_SEGMENT:-}" ] && python3 - "$out/budget.json" <<'PYTHON'
import json, sys
sys.exit(json.load(open(sys.argv[1]))["stop_reason"] != "segment_end")
PYTHON
then
  # A boundary needs a checkpoint, not a published package or a reward.
  test -s "$out/agent/continuation.json"
  exit 0
fi
if [ -f "$out/agent/grace-period.json" ]; then
  echo "[run] submission window: $(python3 "$here/grace_result.py" "$out")"
fi
published() { [ -d "$1" ] && [ -n "$(ls -A "$1")" ]; }
root="$out/submissions"; final_id=""; grace_id=""
final_time=$trial_end_epoch; grace_time=$trial_end_epoch
if [ -f "$out/grace-period.json" ]; then
  final_time=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["research_end_epoch"])' "$out/grace-period.json")
  grace_time=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["grace_end_epoch"])' "$out/grace-period.json")
fi
# Always archive the final artifact as a separate event, even
# if the watcher missed the last filesystem event. Grace is kept separate as before.
if published "$out/submission"; then
  final_id=$(python3 "$here/submission.py" archive "$root" "$out/submission" final --captured-at "$final_time")
fi
if published "$out/submission-grace"; then
  grace_id=$(python3 "$here/submission.py" archive "$root" "$out/submission-grace" grace --captured-at "$grace_time")
fi
if [ "${DEFER_SCORING:-0}" = 1 ]; then
  echo "[run] scoring deferred; archives in $root"
  [ -n "$final_id" ] || { echo "No final submission" >&2; exit 1; }
  if budget_enabled; then python3 "$here/harbor_ext/budget.py" check "$out/budget.json"; fi
  exit 0
fi
echo "[run] scoring archived submissions"
bash "$here/score_submissions.sh" "$name" "${SUBMISSION_EVAL_POLICY:-all}" "${SUBMISSION_EVAL_SAMPLES:-6}"
# Keep the public result contract: final chosen package, never the best
# sealed score among all candidates. Failed attempts remain in their entry.
copy_result() {
  local id=$1 suffix=$2 entry
  [ -n "$id" ] || return 0
  entry="$root/$id"
  [ ! -f "$entry/verify.log" ] || cp "$entry/verify.log" "$out/verify$suffix.log"
  if python3 - "$entry" <<'PY'
import json, pathlib, sys
m = json.loads((pathlib.Path(sys.argv[1]) / "metadata.json").read_text())
sys.exit(0 if m["evaluation_status"] == "completed" else 1)
PY
  then
    for f in reward report; do
      [ ! -f "$entry/$f.json" ] || cp "$entry/$f.json" "$out/$f$suffix.json"
    done
  fi
}
copy_result "$final_id" ""
copy_result "$grace_id" "-grace"
if [ -z "$final_id" ] && [ -z "$grace_id" ]; then
  echo "[run] no final package was published; automatic archives (if any) are retained; see $out/trial.log"
  exit 1
fi
echo "[run] results in $out"; cat "$out/reward.json" 2>/dev/null || echo "[run] no reward; see $out/verify.log"
if [ -f "$out/reward-grace.json" ]; then echo "[run] submission window (not research time):"; cat "$out/reward-grace.json"; fi

# Score the published package even when budget accounting failed, but never
# report an invalid or missing ledger as a successful budgeted evaluation.
if budget_enabled; then
  python3 "$here/harbor_ext/budget.py" check "$out/budget.json"
  # The research trial intentionally defers Harbor verification; the independent
  # verifier result, not Harbor's deferred-verifier exit code, is authoritative.
  [ -s "$out/reward.json" ] || { echo "[budget] independent verification failed" >&2; exit 1; }
fi
