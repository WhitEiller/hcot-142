#!/usr/bin/env bash
set -Eeuo pipefail

ROOT='/mnt/HDD0/home/yh24'
WORK_DIR="$ROOT/hcot/baseline/select2reason"
SOURCE_DIR="$WORK_DIR/outputs/qwen3_openr1_25k_select10k"
OUTPUT_DIR="$WORK_DIR/outputs/qwen3_instruct2507_select2reason_10k"
DATA_DIR="$OUTPUT_DIR/data"
MODEL_DIR="$ROOT/model/Qwen3-4B-Instruct-2507"
CONFIG="$WORK_DIR/configs/qwen3_instruct2507_select2reason_10k_sft.yaml"
PYTHON="$ROOT/miniconda3/envs/llamafactory/bin/python"
LLAMAFACTORY="$ROOT/miniconda3/envs/llamafactory/bin/llamafactory-cli"
GPU_INDEX="${GPU_INDEX:-0}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"

prepare() {
  "$PYTHON" "$WORK_DIR/prepare_qwen3_instruct2507_sft.py" \
    --source-dir "$SOURCE_DIR" \
    --output-dir "$DATA_DIR"
}

preflight() {
  [[ -x "$PYTHON" ]]
  [[ -x "$LLAMAFACTORY" ]]
  [[ -f "$MODEL_DIR/config.json" ]]
  [[ -f "$MODEL_DIR/tokenizer_config.json" ]]
  [[ -f "$CONFIG" ]]
  [[ -f "$DATA_DIR/train.jsonl" ]]
  [[ -f "$DATA_DIR/eval.jsonl" ]]
  [[ "$(wc -l < "$DATA_DIR/train.jsonl")" -eq 10000 ]]
  [[ "$(wc -l < "$DATA_DIR/eval.jsonl")" -eq 211 ]]
  ! rg -q '</?think>' "$DATA_DIR/train.jsonl" "$DATA_DIR/eval.jsonl"
  "$PYTHON" -c 'import bitsandbytes, datasets, peft, torch, transformers, yaml'
  "$PYTHON" -c 'from transformers import AutoTokenizer; import sys; t=AutoTokenizer.from_pretrained(sys.argv[1]); assert t.eos_token=="<|im_end|>" and t.eos_token_id==151645; assert t.pad_token=="<|endoftext|>" and t.pad_token_id==151643; assert t.eos_token_id != t.pad_token_id; print("EOS/PAD/template check passed")' "$MODEL_DIR"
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
  prepare) prepare ;;
  preflight) preflight ;;
  train) train ;;
  all) prepare; preflight; train ;;
  *) echo "Usage: $0 {prepare|preflight|train|all}" >&2; exit 2 ;;
esac
