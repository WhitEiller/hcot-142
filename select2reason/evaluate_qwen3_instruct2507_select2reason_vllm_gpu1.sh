#!/usr/bin/env bash
set -Eeuo pipefail

ROOT='/mnt/HDD0/home/yh24'
PYTHON="$ROOT/miniconda3/envs/vllm/bin/python"
COMP="$ROOT/evaluate_competition_vllm_lora.py"
MATH="$ROOT/evaluate_benchmark500_vllm.py"
BASE="$ROOT/model/Qwen3-4B-Instruct-2507"
ADAPTER="$ROOT/hcot/baseline/select2reason/outputs/qwen3_instruct2507_select2reason_10k/train"
COMP_DATA="$ROOT/datasets/evalscope-competition-2023-2025/test.jsonl"
MATH_DATA="$ROOT/datasets/benchmark500-8k/prepared/math500_500.jsonl"
GPU_INDEX="${GPU_INDEX:-1}"
OUT="$ROOT/evaluations/qwen3-instruct2507-select2reason-10k-vllm-gpu${GPU_INDEX}"

export PATH="$ROOT/miniconda3/envs/vllm/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"

echo "[$(date '+%F %T')] START Qwen3-Instruct Select2Reason competition on GPU $GPU_INDEX" | tee -a "$OUT/eval.log"
"$PYTHON" "$COMP" \
  --base-model "$BASE" --adapter "$ADAPTER" --dataset "$COMP_DATA" \
  --output-dir "$OUT/competition" \
  --subjects 'AIME 2024' 'AIME 2025' 'AMC 2023' \
  --problem-batch-size 2 --max-num-seqs 2 \
  --max-model-len 16384 --max-prompt-tokens 4096 --max-new-tokens 12288 \
  --samples-per-problem 4 --temperature 0.6 --top-p 0.95 \
  --gpu-memory-utilization 0.9 --seed 3407 \
  2>&1 | tee -a "$OUT/competition.log"

echo "[$(date '+%F %T')] Competition finished; START Qwen3-Instruct MATH-500" | tee -a "$OUT/eval.log"
"$PYTHON" "$MATH" \
  --model "$BASE" --adapter "$ADAPTER" --dataset "$MATH_DATA" \
  --output-dir "$OUT/math500" --batch-size 2 \
  --max-new-tokens 4096 --max-prompt-tokens 4096 \
  --gpu-memory-utilization 0.9 --seed 3407 \
  2>&1 | tee -a "$OUT/math500.log"

echo "[$(date '+%F %T')] DONE Qwen3-Instruct Select2Reason vLLM evaluation" | tee -a "$OUT/eval.log"
