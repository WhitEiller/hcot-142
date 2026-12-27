#!/usr/bin/env bash
set -Eeuo pipefail

ROOT='/mnt/HDD0/home/yh24'
WORK_DIR="$ROOT/hcot/baseline/select2reason"

for gpu in 1 2; do
  used="$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if (( used > 1024 )); then
    echo "GPU $gpu already uses ${used} MiB; refusing to collide." >&2
    exit 1
  fi
done

tmux new-session -d -s eval_qwen3_instruct_s2r_gpu1 \
  "cd '$ROOT' && GPU_INDEX=1 '$WORK_DIR/evaluate_qwen3_instruct2507_select2reason_vllm_gpu1.sh'"
tmux new-session -d -s eval_llama31_8b_instruct_s2r_gpu2 \
  "cd '$ROOT' && GPU_INDEX=2 '$WORK_DIR/evaluate_llama31_8b_instruct_select2reason_vllm_gpu2.sh'"

tmux list-sessions
