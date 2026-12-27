#!/usr/bin/env bash
set -Eeuo pipefail
ROOT='/mnt/HDD0/home/yh24'
WORK="$ROOT/hcot/baseline/select2reason"
PYTHON="$ROOT/miniconda3/envs/unsloth/bin/python"
INPUT="$WORK/outputs/llama31_minimax_s1k_sft/data"
DATA="$WORK/outputs/llama31_clean_weighted_sft/data"
OUT="$WORK/outputs/llama31_clean_weighted_sft"

export CUDA_VISIBLE_DEVICES="${GPU_INDEX:-2}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$DATA" "$OUT"
if [ ! -f "$DATA/train.jsonl" ]; then
  "$PYTHON" "$WORK/prepare_llama31_clean_weighted.py" \
    --input-dir "$INPUT" --output-dir "$DATA" --competition-repeats 3 --seed 42
fi
echo "[$(date '+%F %T')] START clean weighted Unsloth training on GPU ${GPU_INDEX:-2}" | tee -a "$OUT/train.log"
"$PYTHON" "$WORK/train_llama31_minimax_s1k_unsloth.py" \
  --model "$ROOT/models/Llama-3.1-8B-Instruct" \
  --train-file "$DATA/train.jsonl" --eval-file "$DATA/eval.jsonl" \
  --output-dir "$OUT/train" --max-seq-length 4096 --epochs 1 \
  --learning-rate 5e-5 --batch-size 1 --gradient-accumulation-steps 4 \
  --lora-r 64 --lora-alpha 64 --dataset-num-proc 4 --seed 42 \
  2>&1 | tee -a "$OUT/train.log"
echo "[$(date '+%F %T')] DONE clean weighted Unsloth training" | tee -a "$OUT/train.log"
