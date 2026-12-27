#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="/mnt/HDD0/home/yh24/hcot/baseline/select2reason"
OUTPUT_DIR="${ROOT_DIR}/outputs/qwen3_openr1_25k_select10k"
RUNNER="${ROOT_DIR}/scripts/run_qwen3_openr1_25k_select10k.sh"

cd "$ROOT_DIR"
while true; do
  completed="$(wc -l < "${OUTPUT_DIR}/rollouts.jsonl" 2>/dev/null || echo 0)"
  if (( completed >= 25000 )); then
    break
  fi
  sleep 30
done

"$RUNNER" label
"$RUNNER" select
"$RUNNER" stats
"$RUNNER" base
"$RUNNER" train
"$RUNNER" stats
