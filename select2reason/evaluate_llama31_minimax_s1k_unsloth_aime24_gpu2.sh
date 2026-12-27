#!/usr/bin/env bash
set -Eeuo pipefail

ROOT='/mnt/HDD0/home/yh24'
PYTHON="$ROOT/miniconda3/envs/vllm/bin/python"
EVALUATOR="$ROOT/evaluate_competition_vllm_lora.py"
BASE="$ROOT/models/Llama-3.1-8B-Instruct"
ADAPTER="$ROOT/hcot/baseline/select2reason/outputs/llama31_minimax_s1k_unsloth_r64_2ep/train/final_adapter"
DATASET="$ROOT/datasets/evalscope-competition-2023-2025/test.jsonl"
OUT="$ROOT/evaluations/llama31-minimax-s1k-unsloth-r64-aime24-sample4-12k"

export CUDA_VISIBLE_DEVICES="${GPU_INDEX:-2}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"

echo "[$(date '+%F %T')] START AIME24 sample4 evaluation on GPU ${GPU_INDEX:-2}" | tee -a "$OUT/eval.log"
"$PYTHON" "$EVALUATOR" \
  --base-model "$BASE" \
  --adapter "$ADAPTER" \
  --dataset "$DATASET" \
  --output-dir "$OUT/results" \
  --subjects 'AIME 2024' \
  --problem-batch-size 2 \
  --max-num-seqs 2 \
  --max-model-len 16384 \
  --max-prompt-tokens 4096 \
  --max-new-tokens 12288 \
  --samples-per-problem 4 \
  --temperature 0.6 \
  --top-p 0.95 \
  --gpu-memory-utilization 0.9 \
  --seed 3407 \
  2>&1 | tee -a "$OUT/eval.log"
echo "[$(date '+%F %T')] DONE AIME24 sample4 evaluation" | tee -a "$OUT/eval.log"
