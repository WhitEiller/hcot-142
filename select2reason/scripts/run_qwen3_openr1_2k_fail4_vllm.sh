#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="/mnt/HDD0/home/yh24/hcot/baseline/select2reason"
VLLM_ENV="/mnt/HDD0/home/yh24/miniconda3/envs/vllm"
JUDGE_ENV="/mnt/HDD0/home/yh24/miniconda3/envs/unsloth"
MODEL_DIR="/mnt/HDD0/home/yh24/models/Qwen3-4B-Base"
PREPARED_DATASET="/mnt/HDD0/home/yh24/datasets/OpenR1-Math-220k-prepared/default-16k/dataset"
RAW_PARQUET_DIR="/mnt/HDD0/home/yh24/datasets/OpenR1-Math-220k/data"
OUTPUT_DIR="${ROOT_DIR}/outputs/qwen3_openr1_prompt2k_fail4_vllm"
POOL_FILE="${OUTPUT_DIR}/pool_prompt2k_no_cot.jsonl"
EVAL_FILE="${OUTPUT_DIR}/eval_prompt2k_no_cot.jsonl"
ROLLOUT_FILE="${OUTPUT_DIR}/rollouts.jsonl"
LABELED_FILE="${OUTPUT_DIR}/difficulty_labeled.jsonl"
FAIL4_FILE="${OUTPUT_DIR}/failed_4_of_4.jsonl"
PORT="${PORT:-8022}"
GPU_INDEX="${GPU_INDEX:-2}"
WORKERS="${WORKERS:-16}"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -s "${POOL_FILE}" ]]; then
  "${JUDGE_ENV}/bin/python" "${ROOT_DIR}/prepare_openr1_pool.py" \
    --prepared-dataset "${PREPARED_DATASET}" \
    --raw-parquet-dir "${RAW_PARQUET_DIR}" \
    --train-output "${POOL_FILE}" \
    --eval-output "${EVAL_FILE}" \
    --max-length 1984 \
    --length-field prompt_token_length \
    --omit-solution
fi

export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"${VLLM_ENV}/bin/vllm" serve "${MODEL_DIR}" \
  --served-model-name qwen3-4b-base \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len 2304 \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --generation-config vllm \
  > "${OUTPUT_DIR}/vllm.log" 2>&1 &
SERVER_PID=$!
trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 120); do
  if curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
    break
  fi
  sleep 5
done
curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/v1/models" >/dev/null

"${VLLM_ENV}/bin/python" "${ROOT_DIR}/vllm_fail4_rollout.py" \
  --input "${POOL_FILE}" \
  --output "${ROLLOUT_FILE}" \
  --endpoint "http://127.0.0.1:${PORT}/v1" \
  --model qwen3-4b-base \
  --workers "${WORKERS}" \
  --rollouts 4 \
  --temperature 0.6 \
  --top-p 0.95 \
  --max-tokens 64 \
  --seed 42

PYTHONPATH="${ROOT_DIR}" "${JUDGE_ENV}/bin/python" -m select2reason.cli label \
  --input "${ROLLOUT_FILE}" \
  --output "${LABELED_FILE}" \
  --answer-field answer \
  --judge math_verify \
  --allow-unparseable-gold

"${JUDGE_ENV}/bin/python" -c '
import json, sys
source, target = sys.argv[1:]
total = failed = 0
with open(source, encoding="utf-8") as input_handle, open(target, "w", encoding="utf-8") as output_handle:
    for line in input_handle:
        if not line.strip():
            continue
        total += 1
        record = json.loads(line)
        if record.get("rollout_correctness") == [False, False, False, False]:
            output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            failed += 1
print(f"Selected {failed}/{total} problems with 0/4 correct rollouts.")
' "${LABELED_FILE}" "${FAIL4_FILE}"
