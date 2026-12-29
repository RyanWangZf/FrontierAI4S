#!/usr/bin/env bash
# Score archived packages only. Keep results next to the exact numbered code.
#   score_submissions.sh NAME [all|final|sampled] [K]
#   score_submissions.sh NAME dev-best MANIFEST.json
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; source "$here/config.sh"
name=$1; policy=${2:-all}; k=${3:-6}; out="$EVAL_ROOT/results/$name"; root="$out/submissions"
task=$(cat "$out/task"); [ ! -f "$out/tasks_dir" ] || export TASKS_DIR=$(cat "$out/tasks_dir")
# Prevent duplicate workers (including post-hoc retries) for this run.
exec 8>"$root/.score.lock"; flock 8
if [ "$policy" = dev-best ]; then
  [ "$#" -eq 3 ] || { echo "Expected NAME dev-best MANIFEST.json" >&2; exit 2; }
  ids=$(python3 "$here/dev_best.py" "$root" "$3" --ids)
else
  ids=$(python3 "$here/submission.py" picks "$root" "$policy" "$k")
fi
while IFS= read -r id; do
  [ -n "$id" ] || continue
  entry="$root/$id"
  if [ "$policy" != dev-best ] && python3 - "$entry" <<'PY'
import json, pathlib, sys
m = json.loads((pathlib.Path(sys.argv[1]) / "metadata.json").read_text())
sys.exit(0 if m["evaluation_status"] == "completed" else 1)
PY
  then
    if python3 "$here/submission.py" valid-reward "$entry"; then continue; fi
  fi
  attempt=$(date +%s%N)
  attempt_dir="$entry/attempts/$attempt"; mkdir -p "$attempt_dir"
  trial="verify-$name-s$id-$attempt"
  python3 "$here/submission.py" status "$entry" running "$attempt"
  # A new trial name on every attempt avoids stale verifier artifacts.
  rc=0
  if ! python3 "$here/submission.py" check-package "$entry" > "$attempt_dir/verify.log" 2>&1; then
    echo "Archived code does not match its content hash; refusing evaluation" >> "$attempt_dir/verify.log"
    cp "$attempt_dir/verify.log" "$entry/verify.log"
    rm -f "$entry/reward.json" "$entry/report.json"
    python3 "$here/submission.py" status "$entry" failed "$attempt"
    continue
  fi
  GPU_IDS="${VERIFY_GPU_IDS-${GPU_IDS:-}}" "$here/run_verify.sh" "$trial" "$task" "$entry/code" >> "$attempt_dir/verify.log" 2>&1 || rc=$?
  copy_rc=0
  $DOCKER run --rm -v "$EVAL_ROOT:$EVAL_ROOT" --entrypoint bash "$RUNNER_IMAGE" -c '
    set -e
    for f in reward report; do
      if [ -f "$1/$f.json" ]; then cp "$1/$f.json" "$2/$f.json"; fi
    done
    chown -R "$3:$4" "$2"
  ' _ "$EVAL_ROOT/trials-verify/$trial/verifier" "$attempt_dir" "$(id -u)" "$(id -g)" >> "$attempt_dir/verify.log" 2>&1 || copy_rc=$?
  # Keep prior attempts in attempts/; expose the latest one at the entry root.
  rm -f "$entry/reward.json" "$entry/report.json"
  for f in reward.json report.json verify.log; do
    [ ! -f "$attempt_dir/$f" ] || cp "$attempt_dir/$f" "$entry/$f"
  done
  if [ "$rc" -eq 0 ] && [ "$copy_rc" -eq 0 ] && python3 "$here/submission.py" valid-reward "$entry"; then
    python3 "$here/submission.py" status "$entry" completed "$attempt"
  else
    python3 "$here/submission.py" status "$entry" failed "$attempt"
    echo "[submission $id] verification failed; see $entry/verify.log" >&2
  fi
done <<< "$ids"
if [ "$policy" = dev-best ]; then
  # Keep the standard submission curve separate from dev-selected test results.
  pending=$(python3 "$here/dev_best.py" "$root" "$3" --ids)
  if [ -n "$pending" ]; then
    echo "Dev-best replay incomplete. Pending IDs: $pending" >&2
    exit 1
  fi
else
  python3 "$here/submission.py" curve "$root"
fi
