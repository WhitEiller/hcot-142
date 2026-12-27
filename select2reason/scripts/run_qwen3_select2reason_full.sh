#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="/mnt/HDD0/home/yh24/hcot/baseline/select2reason"
LLAMA_ENV="/mnt/HDD0/home/yh24/miniconda3/envs/llamafactory"
JUDGE_ENV="/mnt/HDD0/home/yh24/miniconda3/envs/unsloth"
MODEL_DIR="/mnt/HDD0/home/yh24/models/Qwen3-4B-Base"
PREPARED_DATASET="/mnt/HDD0/home/yh24/datasets/OpenR1-Math-220k-prepared/default-16k/dataset"
RAW_PARQUET_DIR="/mnt/HDD0/home/yh24/datasets/OpenR1-Math-220k/data"
OUTPUT_DIR="${ROOT_DIR}/outputs/qwen3_full"
GPU_INDEX="${GPU_INDEX:-2}"
FORCE="${FORCE:-0}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"
EXPECTED_TRAIN=37904
EXPECTED_EVAL=211
EXPECTED_SELECTED=3791
ROLLOUTS=4
MAX_NEW_TOKENS=64
PYTHON="${LLAMA_ENV}/bin/python"
JUDGE_PYTHON="${JUDGE_ENV}/bin/python"
LLAMAFACTORY="${LLAMA_ENV}/bin/llamafactory-cli"
MPL_DIR="/tmp/select2reason-qwen3-full-mpl"

usage() {
  printf '%s\n' \
    "Usage: $0 {plan|preflight|prepare|rollout|label|select|base|top10|full|compare|all}" \
    "" \
    "  plan       Show the full experiment without starting GPU work (default)." \
    "  preflight  Validate environments, data, model, and physical GPU 2." \
    "  prepare    Build the 4K OpenR1 train/eval JSONL pools." \
    "  rollout    Generate four direct final answers per training problem." \
    "  label      Judge rollout answers with the existing math_verify package." \
    "  select     Rank 0.25 difficulty + 0.75 teacher-trace length; take 10%." \
    "  base       Evaluate untrained Qwen3-4B-Base on the shared eval set." \
    "  top10      Train/evaluate the Select2Reason Top 10% QLoRA adapter." \
    "  full       Train/evaluate the complete 37,904-sample QLoRA adapter." \
    "  compare    Generate comparison.json and comparison.md." \
    "  all        Run every stage in order." \
    "" \
    "Overrides: GPU_INDEX=2, FORCE=1, ALLOW_BUSY_GPU=1."
}

plan() {
  printf '%s\n' \
    "Select2Reason direct-answer Qwen3 experiment" \
    "  model:              ${MODEL_DIR}" \
    "  physical GPU:       ${GPU_INDEX}" \
    "  train pool:         ${EXPECTED_TRAIN}" \
    "  shared eval:        ${EXPECTED_EVAL}" \
    "  selected Top 10%:   ${EXPECTED_SELECTED}" \
    "  rollouts/problem:    ${ROLLOUTS}" \
    "  rollout instruction: no reasoning; only final answer in boxed{}" \
    "  rollout max tokens: ${MAX_NEW_TOKENS}" \
    "  output:             ${OUTPUT_DIR}" \
    "" \
    "No package installation or environment update is performed."
}

require_file() {
  if [[ ! -f "$1" ]]; then
    printf 'Missing required file: %s\n' "$1" >&2
    exit 1
  fi
}

count_jsonl() {
  "$PYTHON" -c 'import sys; print(sum(1 for line in open(sys.argv[1], encoding="utf-8") if line.strip()))' "$1"
}

preflight() {
  require_file "${PYTHON}"
  require_file "${JUDGE_PYTHON}"
  require_file "${LLAMAFACTORY}"
  require_file "${MODEL_DIR}/config.json"
  require_file "${PREPARED_DATASET}/dataset_dict.json"
  require_file "${ROOT_DIR}/prepare_openr1_pool.py"
  require_file "${ROOT_DIR}/local_rollout.py"
  require_file "${ROOT_DIR}/compare_qwen3_runs.py"
  "$PYTHON" -c 'import bitsandbytes, datasets, pyarrow, torch, transformers, yaml'
  "$JUDGE_PYTHON" -c 'import math_verify'

  local counts
  counts="$("$PYTHON" -c 'from datasets import load_from_disk; import sys; d=load_from_disk(sys.argv[1]); print(sum(n<=4096 for n in d["train"]["token_length"]),sum(n<=4096 for n in d["validation"]["token_length"]))' "${PREPARED_DATASET}")"
  if [[ "${counts}" != "${EXPECTED_TRAIN} ${EXPECTED_EVAL}" ]]; then
    printf 'Prepared-data count mismatch: expected %s %s, found %s.\n' \
      "${EXPECTED_TRAIN}" "${EXPECTED_EVAL}" "${counts}" >&2
    exit 1
  fi

  if ! nvidia-smi --id="${GPU_INDEX}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader; then
    printf 'Physical GPU %s is unavailable.\n' "${GPU_INDEX}" >&2
    exit 1
  fi
  local gpu_memory_used
  gpu_memory_used="$(nvidia-smi --id="${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if (( gpu_memory_used > 1024 )) && [[ "${ALLOW_BUSY_GPU}" != "1" ]]; then
    printf 'GPU %s already uses %s MiB; refusing to collide with another job.\n' \
      "${GPU_INDEX}" "${gpu_memory_used}" >&2
    exit 1
  fi
  printf 'Preflight passed.\n'
}

prepare_output() {
  mkdir -p "${OUTPUT_DIR}" "${MPL_DIR}"
  cp "${ROOT_DIR}/configs/qwen3_select2reason_dataset_info.json" "${OUTPUT_DIR}/dataset_info.json"
}

prepare_complete() {
  [[ -f "${OUTPUT_DIR}/full_train.jsonl" ]] &&
    [[ -f "${OUTPUT_DIR}/shared_eval.jsonl" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/full_train.jsonl")" == "${EXPECTED_TRAIN}" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/shared_eval.jsonl")" == "${EXPECTED_EVAL}" ]]
}

prepare_data() {
  prepare_output
  if [[ "${FORCE}" != "1" ]] && prepare_complete; then
    printf 'Prepared pools are complete; skipping.\n'
    return
  fi
  "$PYTHON" "${ROOT_DIR}/prepare_openr1_pool.py" \
    --prepared-dataset "${PREPARED_DATASET}" \
    --raw-parquet-dir "${RAW_PARQUET_DIR}" \
    --train-output "${OUTPUT_DIR}/full_train.jsonl" \
    --eval-output "${OUTPUT_DIR}/shared_eval.jsonl" \
    --max-length 4096
  prepare_complete || { printf 'Prepared pool validation failed.\n' >&2; exit 1; }
}

require_prepared() {
  prepare_output
  prepare_complete || { printf 'Run %s prepare first.\n' "$0" >&2; exit 1; }
}

rollout_complete() {
  [[ -f "${OUTPUT_DIR}/rollouts.jsonl" ]] &&
    "$PYTHON" -c 'import json,sys; rows=[json.loads(line) for line in open(sys.argv[1],encoding="utf-8") if line.strip()]; ok=len(rows)==37904 and len({row["uuid"] for row in rows})==37904 and all(len(row.get("rollouts",[]))==4 for row in rows); raise SystemExit(0 if ok else 1)' "${OUTPUT_DIR}/rollouts.jsonl"
}

run_rollouts() {
  require_prepared
  if [[ "${FORCE}" != "1" ]] && rollout_complete; then
    printf 'All rollout records are complete; skipping.\n'
    return
  fi
  if [[ "${FORCE}" == "1" ]] && [[ -f "${OUTPUT_DIR}/rollouts.jsonl" ]]; then
    printf 'FORCE=1 does not delete resumable rollouts. Move the file manually to restart from zero.\n' >&2
  fi
  "$PYTHON" "${ROOT_DIR}/local_rollout.py" \
    --input "${OUTPUT_DIR}/full_train.jsonl" \
    --output "${OUTPUT_DIR}/rollouts.jsonl" \
    --model "${MODEL_DIR}" \
    --rollouts "${ROLLOUTS}" \
    --batch-size 1 \
    --temperature 0.6 \
    --top-p 0.95 \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --max-prompt-tokens 4096 \
    --seed 42
  rollout_complete || { printf 'Rollout validation failed.\n' >&2; exit 1; }
}

label_complete() {
  [[ -f "${OUTPUT_DIR}/difficulty_labeled.jsonl" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/difficulty_labeled.jsonl")" == "${EXPECTED_TRAIN}" ]]
}

label_difficulty() {
  rollout_complete || { printf 'Run %s rollout first.\n' "$0" >&2; exit 1; }
  if [[ "${FORCE}" != "1" ]] && label_complete; then
    printf 'Difficulty labels are complete; skipping.\n'
    return
  fi
  PYTHONPATH="${ROOT_DIR}" "$JUDGE_PYTHON" -m select2reason.cli label \
    --input "${OUTPUT_DIR}/rollouts.jsonl" \
    --output "${OUTPUT_DIR}/difficulty_labeled.jsonl" \
    --answer-field answer \
    --judge math_verify
  label_complete || { printf 'Difficulty label validation failed.\n' >&2; exit 1; }
}

selection_complete() {
  [[ -f "${OUTPUT_DIR}/selected_top10.jsonl" ]] &&
    [[ -f "${OUTPUT_DIR}/ranking.jsonl" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/selected_top10.jsonl")" == "${EXPECTED_SELECTED}" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/ranking.jsonl")" == "${EXPECTED_TRAIN}" ]]
}

select_data() {
  label_complete || { printf 'Run %s label first.\n' "$0" >&2; exit 1; }
  if [[ "${FORCE}" != "1" ]] && selection_complete; then
    printf 'Top 10%% selection is complete; skipping.\n'
    return
  fi
  PYTHONPATH="${ROOT_DIR}" "$PYTHON" -m select2reason.cli select \
    --input "${OUTPUT_DIR}/difficulty_labeled.jsonl" \
    --output "${OUTPUT_DIR}/selected_top10.jsonl" \
    --ranking-output "${OUTPUT_DIR}/ranking.jsonl" \
    --difficulty-field difficulty \
    --response-field solution \
    --step-strategy paragraph \
    --fraction 0.10 \
    --weight 0.25 \
    --drop-field rollouts \
    --drop-field rollout_answers
  selection_complete || { printf 'Selection validation failed.\n' >&2; exit 1; }
}

run_llamafactory_stage() {
  local name="$1"
  local config="$2"
  selection_complete || { printf 'Run %s select first.\n' "$0" >&2; exit 1; }
  local result="${OUTPUT_DIR}/${name}/all_results.json"
  if [[ "${FORCE}" != "1" ]] && [[ -f "${result}" ]]; then
    printf '%s is complete; skipping.\n' "${name}"
    return
  fi
  "$LLAMAFACTORY" train "${ROOT_DIR}/configs/${config}"
  require_file "${result}"
}

run_base() {
  run_llamafactory_stage "eval_base" "qwen3_select2reason_base_eval_full.yaml"
}

run_top10() {
  run_llamafactory_stage "train_top10" "qwen3_select2reason_top10_full.yaml"
  require_file "${OUTPUT_DIR}/train_top10/adapter_model.safetensors"
}

run_full() {
  run_llamafactory_stage "train_full" "qwen3_select2reason_full.yaml"
  require_file "${OUTPUT_DIR}/train_full/adapter_model.safetensors"
}

compare_runs() {
  require_file "${OUTPUT_DIR}/eval_base/all_results.json"
  require_file "${OUTPUT_DIR}/train_top10/all_results.json"
  require_file "${OUTPUT_DIR}/train_full/all_results.json"
  "$PYTHON" "${ROOT_DIR}/compare_qwen3_runs.py" \
    --output-dir "${OUTPUT_DIR}" --model "${MODEL_DIR}" --gpu "${GPU_INDEX}"
}

main() {
  local stage="${1:-plan}"
  if [[ "${stage}" == "plan" ]]; then
    plan
    return
  fi
  if [[ "${stage}" == "-h" || "${stage}" == "--help" || "${stage}" == "help" ]]; then
    usage
    return
  fi

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
  export TOKENIZERS_PARALLELISM=false
  export MPLCONFIGDIR="${MPL_DIR}"
  export HF_DATASETS_CACHE="/tmp/select2reason-hf-cache"
  cd "${ROOT_DIR}"

  case "${stage}" in
    preflight) preflight ;;
    prepare) preflight; prepare_data ;;
    rollout) preflight; run_rollouts ;;
    label) label_difficulty ;;
    select) select_data ;;
    base) preflight; run_base ;;
    top10) preflight; run_top10 ;;
    full) preflight; run_full ;;
    compare) compare_runs ;;
    all)
      preflight
      prepare_data
      run_rollouts
      label_difficulty
      select_data
      run_base
      run_top10
      run_full
      compare_runs
      ;;
    *) usage >&2; exit 2 ;;
  esac
}

main "$@"
