#!/usr/bin/env bash
set -Eeuo pipefail

ROOT='/mnt/HDD0/home/yh24'
WORK_DIR="$ROOT/hcot/baseline/select2reason"
MODEL_DIR="$ROOT/models/Llama-3.1-8B-Instruct"
DATA_DIR="$WORK_DIR/outputs/llama3_select2reason_10k"
OUTPUT_DIR="$WORK_DIR/outputs/llama31_8b_instruct_select2reason_10k"
CONFIG="$WORK_DIR/configs/llama31_8b_instruct_select2reason_10k_sft.yaml"
PYTHON="$ROOT/miniconda3/envs/llamafactory/bin/python"
LLAMAFACTORY="$ROOT/miniconda3/envs/llamafactory/bin/llamafactory-cli"
GPU_INDEX="${GPU_INDEX:-2}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"

preflight() {
  [[ -x "$PYTHON" ]]
  [[ -x "$LLAMAFACTORY" ]]
  [[ -f "$MODEL_DIR/config.json" ]]
  [[ -f "$MODEL_DIR/tokenizer_config.json" ]]
  [[ -f "$MODEL_DIR/model.safetensors.index.json" ]]
  [[ -f "$CONFIG" ]]
  [[ -f "$DATA_DIR/dataset_info.json" ]]
  [[ -f "$DATA_DIR/selected_10k.jsonl" ]]
  [[ -f "$DATA_DIR/shared_eval.jsonl" ]]
  [[ "$(wc -l < "$DATA_DIR/selected_10k.jsonl")" -eq 10000 ]]
  [[ "$(wc -l < "$DATA_DIR/shared_eval.jsonl")" -eq 211 ]]
  "$PYTHON" -c 'import bitsandbytes, datasets, peft, torch, transformers, yaml'
  "$PYTHON" -c 'from transformers import AutoTokenizer; import sys; t=AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True); assert t.eos_token=="<|eot_id|>" and t.eos_token_id==128009; assert t.chat_template; print("EOS/chat-template check passed")' "$MODEL_DIR"
  local used
  used="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if (( used > 1024 )) && [[ "$ALLOW_BUSY_GPU" != "1" ]]; then
    echo "GPU $GPU_INDEX already uses ${used} MiB; refusing to collide." >&2
    exit 1
  fi
  nvidia-smi --id="$GPU_INDEX" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
  echo "Preflight passed."
}

train() {
  mkdir -p "$OUTPUT_DIR"
  export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "$LLAMAFACTORY" train "$CONFIG" 2>&1 | tee "$OUTPUT_DIR/train.log"
}

case "${1:-all}" in
  preflight) preflight ;;
  train) train ;;
  all) preflight; train ;;
  *) echo "Usage: $0 {preflight|train|all}" >&2; exit 2 ;;
esac
