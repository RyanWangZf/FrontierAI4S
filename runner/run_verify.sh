#!/usr/bin/env bash
# A copy agent publishes PACKAGE_DIR, then Harbor runs the separate verifier.
# Use the selected GPU profile and the task timeout.
# Serialized with a lock so full-resource verifications never overlap.
#   run_verify.sh NAME TASK PACKAGE_DIR
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
name=$1; task=$2; pkg=$(cd "$3" && pwd)
if [[ ${RUNNER_BACKEND:-docker} == apptainer ]]; then
  export GPU_IDS="${VERIFY_GPU_IDS:-${GPU_IDS:-0}}" ENVS_DIR
  exec python3 "$HARNESS_DIR/apptainer_backend.py" verify "$task" "$name" "$pkg"
fi
data_env="${DATA_ENV_FILE:-$ENVS_DIR/$task.env}"
"$HARNESS_DIR/stage_sealed.sh" "$TASKS_DIR/$task"   # sealed verifier files (SEALED_DIR), checked by hash
mkdir -p "$EVAL_ROOT/trials-verify" "$EVAL_ROOT/research/$name"
gpu_options=()
if [ "$GPUS" != task ]; then gpu_options=(-e "HARBOR_GPU_COUNT=$GPUS"); fi
exec 9>"$EVAL_ROOT/.verify.lock"; flock 9
$DOCKER run --rm --name "verify-$name" $(runner_mounts) -v "$pkg:$pkg:ro" -w "$EVAL_ROOT" \
  -e PYTHONPATH="$HARNESS_DIR" -e HARBOR_GPU_DEVICE_IDS="${GPU_IDS:-}" -e "HARBOR_GPU_TYPE=$GPU_TYPE" "${gpu_options[@]}" \
  -e HARBOR_SKIP_VERIFIER=0 -e HARBOR_COPY_PACKAGE="$pkg" -e HARBOR_BUILD_NETWORK="${HARBOR_BUILD_NETWORK:-}" \
  -e TASK_RESEARCH_DIR="$EVAL_ROOT/research/$name" --env-file "$data_env" \
  "$RUNNER_IMAGE" harbor trial start -p "$TASKS_DIR/$task" -a harbor_ext.copy_agent:CopyPackageAgent \
  --env harbor_ext.local_gpu_docker:LocalGpuDockerEnvironment \
  --agent-timeout 3600 --trial-name "$name" --trials-dir "$EVAL_ROOT/trials-verify"
