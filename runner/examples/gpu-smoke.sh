#!/usr/bin/env bash
set -eu
hostname
pwd
echo "Job $SLURM_JOB_ID"
nvidia-smi -L > "$OUTPUT_DIR/devices.txt"
