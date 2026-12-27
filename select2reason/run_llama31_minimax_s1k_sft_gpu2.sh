#!/usr/bin/env bash
set -Eeuo pipefail
ROOT='/mnt/HDD0/home/yh24'
WORK="$ROOT/hcot/baseline/select2reason"
DATA="$WORK/outputs/llama31_minimax_s1k_sft/data"
OUT="$WORK/outputs/llama31_minimax_s1k_sft"
PYTHON="$ROOT/miniconda3/envs/llamafactory/bin/python"
CLI="$ROOT/miniconda3/envs/llamafactory/bin/llamafactory-cli"
GPU_INDEX="${GPU_INDEX:-2}"
prepare() {
  "$PYTHON" "$WORK/prepare_llama31_minimax_s1k_sft.py" \
    --competition "$ROOT/hcot/outputs/minimax-m3-aime24-aime25-amc23-dense/full_reasoning.jsonl" \
    --benchmark "$ROOT/hcot/outputs/minimax-m3-benchmark500-dense/full_reasoning.jsonl" \
    --s1k "$ROOT/datasets/s1k/data/train-00000-of-00001.parquet" \
    --output-dir "$DATA"
}
preflight() {
  test -f "$DATA/train.jsonl" && test -f "$DATA/eval.jsonl" && test -f "$DATA/dataset_info.json"
  test -f "$ROOT/models/Llama-3.1-8B-Instruct/config.json"
  "$PYTHON" -c 'import bitsandbytes,datasets,peft,pyarrow,torch,transformers,yaml'
  used="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")"
  if (( used > 1024 )); then echo "GPU $GPU_INDEX busy: ${used} MiB" >&2; exit 1; fi
  nvidia-smi --id="$GPU_INDEX" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
}
train() {
  mkdir -p "$OUT"
  export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  "$CLI" train "$WORK/configs/llama31_minimax_s1k_sft.yaml" 2>&1 | tee "$OUT/train.log"
}
case "${1:-all}" in
  prepare) prepare;; preflight) preflight;; train) train;; all) prepare; preflight; train;;
  *) echo "Usage: $0 {prepare|preflight|train|all}" >&2; exit 2;;
esac
