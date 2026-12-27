#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/mnt/HDD0/home/yh24/hcot/baseline/select2reason
OUT=$ROOT/outputs/qwen3_openr1_fail4_4k_sft
PYTHON=/mnt/HDD0/home/yh24/miniconda3/envs/llamafactory/bin/python
LLAMAFACTORY=/mnt/HDD0/home/yh24/miniconda3/envs/llamafactory/bin/llamafactory-cli
CONFIG=$ROOT/configs/qwen3_fail4_4k_sft.yaml
GPU_INDEX=${GPU_INDEX:-2}

mkdir -p "$OUT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export TOKENIZERS_PARALLELISM=false
export HF_DATASETS_CACHE=/tmp/select2reason-fail4-4k-hf-cache
export MPLCONFIGDIR=/tmp/select2reason-fail4-4k-mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

printf '[%s] Starting Qwen3-4B-Base fail4 <=4K QLoRA on physical GPU %s.\n' \
  "$(date '+%F %T')" "$GPU_INDEX" | tee -a "$OUT/train_status.log"

set +e
"$LLAMAFACTORY" train "$CONFIG" 2>&1 | tee "$OUT/train.log"
status=${PIPESTATUS[0]}
set -e

printf '[%s] Training exited with status %s.\n' \
  "$(date '+%F %T')" "$status" | tee -a "$OUT/train_status.log"
exit "$status"
