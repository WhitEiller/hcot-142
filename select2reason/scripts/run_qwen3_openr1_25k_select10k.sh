#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="/mnt/HDD0/home/yh24/hcot/baseline/select2reason"
LLAMA_ENV="/mnt/HDD0/home/yh24/miniconda3/envs/llamafactory"
JUDGE_ENV="/mnt/HDD0/home/yh24/miniconda3/envs/unsloth"
MODEL_DIR="/mnt/HDD0/home/yh24/models/Qwen3-4B-Base"
PREPARED_DATASET="/mnt/HDD0/home/yh24/datasets/OpenR1-Math-220k-prepared/default-16k/dataset"
RAW_PARQUET_DIR="/mnt/HDD0/home/yh24/datasets/OpenR1-Math-220k/data"
OUTPUT_DIR="${ROOT_DIR}/outputs/qwen3_openr1_25k_select10k"
GPU_INDEX="${GPU_INDEX:-2}"
FORCE="${FORCE:-0}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"
EXPECTED_POOL=25000
EXPECTED_EVAL=211
EXPECTED_SELECTED=10000
SAMPLE_SEED=3407
ROLLOUTS=4
MAX_NEW_TOKENS=64
PYTHON="${LLAMA_ENV}/bin/python"
JUDGE_PYTHON="${JUDGE_ENV}/bin/python"
LLAMAFACTORY="${LLAMA_ENV}/bin/llamafactory-cli"
MPL_DIR="/tmp/select2reason-openr1-25k-mpl"

usage() {
  printf '%s\n' \
    "Usage: $0 {plan|preflight|prepare|rollout|label|select|stats|base|train|compare|all}" \
    "" \
    "  prepare  Randomly sample 25,000 complete <=4K OpenR1 records (seed 3407)." \
    "  rollout  Generate four direct answers per candidate with Qwen3-4B-Base." \
    "  label    Judge 100,000 answers and compute difficulty scores." \
    "  select   Joint-rank difficulty and teacher-trace length; select 10,000." \
    "  stats    Write score distributions and reproducibility hashes." \
    "  base     Evaluate the untrained base model on the shared validation set." \
    "  train    QLoRA-train the selected 10,000 and evaluate it." \
    "  compare  Write final summary after base and train complete." \
    "" \
    "Overrides: GPU_INDEX=2, FORCE=1, ALLOW_BUSY_GPU=1."
}

count_jsonl() {
  "$PYTHON" -c 'import sys; print(sum(1 for line in open(sys.argv[1], encoding="utf-8") if line.strip()))' "$1"
}

require_file() {
  [[ -f "$1" ]] || { printf 'Missing required file: %s\n' "$1" >&2; exit 1; }
}

plan() {
  printf '%s\n' \
    "OpenR1-Math-220k Select2Reason 25k -> 10k" \
    "  model:                ${MODEL_DIR}" \
    "  physical GPU:         ${GPU_INDEX}" \
    "  random candidate pool:${EXPECTED_POOL}" \
    "  sampling seed:        ${SAMPLE_SEED}" \
    "  length limit:         4096" \
    "  rollouts/problem:      ${ROLLOUTS}" \
    "  scored generations:   100000" \
    "  selected SFT samples: ${EXPECTED_SELECTED}" \
    "  selection fraction:   40%" \
    "  model template/EOS:   default / <|endoftext|>" \
    "  output:               ${OUTPUT_DIR}"
}

preflight() {
  require_file "$PYTHON"
  require_file "$JUDGE_PYTHON"
  require_file "$LLAMAFACTORY"
  require_file "${MODEL_DIR}/config.json"
  require_file "${MODEL_DIR}/tokenizer_config.json"
  require_file "${PREPARED_DATASET}/dataset_dict.json"
  require_file "${ROOT_DIR}/prepare_openr1_pool.py"
  require_file "${ROOT_DIR}/local_rollout.py"
  require_file "${ROOT_DIR}/summarize_25k_10k.py"
  "$PYTHON" -c 'import bitsandbytes, datasets, peft, pyarrow, torch, transformers, yaml'
  "$JUDGE_PYTHON" -c 'import math_verify'
  "$PYTHON" -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); assert d["eos_token"]=="<|endoftext|>" and d["pad_token"]=="<|endoftext|>"' "${MODEL_DIR}/tokenizer_config.json"
  local counts
  counts="$("$PYTHON" -c 'from datasets import load_from_disk; import sys; d=load_from_disk(sys.argv[1]); print(sum(n<=4096 for n in d["train"]["token_length"]),sum(n<=4096 for n in d["validation"]["token_length"]))' "${PREPARED_DATASET}")"
  [[ "$counts" == "37904 211" ]] || { printf 'Prepared-data count mismatch: %s\n' "$counts" >&2; exit 1; }
  nvidia-smi --id="${GPU_INDEX}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
  local gpu_memory_used
  gpu_memory_used="$(nvidia-smi --id="${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  if (( gpu_memory_used > 1024 )) && [[ "$ALLOW_BUSY_GPU" != "1" ]]; then
    printf 'GPU %s already uses %s MiB; refusing to collide.\n' "$GPU_INDEX" "$gpu_memory_used" >&2
    exit 1
  fi
  printf 'Preflight passed.\n'
}

prepare_output() {
  mkdir -p "$OUTPUT_DIR" "$MPL_DIR"
  cp "${ROOT_DIR}/configs/qwen3_select2reason_25k_dataset_info.json" "${OUTPUT_DIR}/dataset_info.json"
}

prepare_complete() {
  [[ -f "${OUTPUT_DIR}/pool_25k.jsonl" ]] &&
    [[ -f "${OUTPUT_DIR}/shared_eval.jsonl" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/pool_25k.jsonl")" == "$EXPECTED_POOL" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/shared_eval.jsonl")" == "$EXPECTED_EVAL" ]]
}

prepare_data() {
  prepare_output
  if [[ "$FORCE" != "1" ]] && prepare_complete; then
    printf 'The 25k pool is already complete; skipping.\n'
    return
  fi
  "$PYTHON" "${ROOT_DIR}/prepare_openr1_pool.py" \
    --prepared-dataset "$PREPARED_DATASET" \
    --raw-parquet-dir "$RAW_PARQUET_DIR" \
    --train-output "${OUTPUT_DIR}/pool_25k.jsonl" \
    --eval-output "${OUTPUT_DIR}/shared_eval.jsonl" \
    --max-length 4096 \
    --max-train-samples "$EXPECTED_POOL" \
    --max-eval-samples "$EXPECTED_EVAL" \
    --sample-seed "$SAMPLE_SEED"
  prepare_complete || { printf 'Prepared pool validation failed.\n' >&2; exit 1; }
  "$PYTHON" -c 'import hashlib,json,sys; p=sys.argv[1]; print(json.dumps({"pool":p,"sha256":hashlib.sha256(open(p,"rb").read()).hexdigest(),"samples":25000,"seed":3407},indent=2))' "${OUTPUT_DIR}/pool_25k.jsonl" > "${OUTPUT_DIR}/sampling_manifest.json"
}

require_prepared() {
  prepare_output
  prepare_complete || { printf 'Run %s prepare first.\n' "$0" >&2; exit 1; }
}

rollout_complete() {
  [[ -f "${OUTPUT_DIR}/rollouts.jsonl" ]] &&
    "$PYTHON" -c 'import json,sys; rows=[json.loads(x) for x in open(sys.argv[1],encoding="utf-8") if x.strip()]; ok=len(rows)==25000 and len({r["uuid"] for r in rows})==25000 and all(len(r.get("rollouts",[]))==4 for r in rows); raise SystemExit(0 if ok else 1)' "${OUTPUT_DIR}/rollouts.jsonl"
}

run_rollouts() {
  require_prepared
  if [[ "$FORCE" != "1" ]] && rollout_complete; then
    printf 'All 25k rollout records are complete; skipping.\n'
    return
  fi
  "$PYTHON" "${ROOT_DIR}/local_rollout.py" \
    --input "${OUTPUT_DIR}/pool_25k.jsonl" \
    --output "${OUTPUT_DIR}/rollouts.jsonl" \
    --model "$MODEL_DIR" \
    --template default \
    --rollouts "$ROLLOUTS" \
    --batch-size 1 \
    --temperature 0.6 \
    --top-p 0.95 \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --max-prompt-tokens 4096 \
    --seed 42
  rollout_complete || { printf 'Rollout validation failed.\n' >&2; exit 1; }
}

label_complete() {
  [[ -f "${OUTPUT_DIR}/difficulty_labeled.jsonl" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/difficulty_labeled.jsonl")" == "$EXPECTED_POOL" ]]
}

label_difficulty() {
  rollout_complete || { printf 'Run %s rollout first.\n' "$0" >&2; exit 1; }
  if [[ "$FORCE" != "1" ]] && label_complete; then
    printf 'Difficulty labels are complete; skipping.\n'
    return
  fi
  PYTHONPATH="$ROOT_DIR" "$JUDGE_PYTHON" -m select2reason.cli label \
    --input "${OUTPUT_DIR}/rollouts.jsonl" \
    --output "${OUTPUT_DIR}/difficulty_labeled.jsonl" \
    --answer-field answer \
    --judge math_verify
  label_complete || { printf 'Difficulty labeling failed.\n' >&2; exit 1; }
}

selection_complete() {
  [[ -f "${OUTPUT_DIR}/selected_10k.jsonl" ]] &&
    [[ -f "${OUTPUT_DIR}/ranking.jsonl" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/selected_10k.jsonl")" == "$EXPECTED_SELECTED" ]] &&
    [[ "$(count_jsonl "${OUTPUT_DIR}/ranking.jsonl")" == "$EXPECTED_POOL" ]]
}

select_data() {
  label_complete || { printf 'Run %s label first.\n' "$0" >&2; exit 1; }
  if [[ "$FORCE" != "1" ]] && selection_complete; then
    printf 'The selected 10k set is complete; skipping.\n'
    return
  fi
  PYTHONPATH="$ROOT_DIR" "$PYTHON" -m select2reason.cli select \
    --input "${OUTPUT_DIR}/difficulty_labeled.jsonl" \
    --output "${OUTPUT_DIR}/selected_10k.jsonl" \
    --ranking-output "${OUTPUT_DIR}/ranking.jsonl" \
    --difficulty-field difficulty \
    --response-field solution \
    --step-strategy paragraph \
    --count "$EXPECTED_SELECTED" \
    --weight 0.25 \
    --drop-field rollouts \
    --drop-field rollout_answers
  selection_complete || { printf 'Selection validation failed.\n' >&2; exit 1; }
}

write_stats() {
  selection_complete || { printf 'Run %s select first.\n' "$0" >&2; exit 1; }
  "$PYTHON" "${ROOT_DIR}/summarize_25k_10k.py" \
    --output-dir "$OUTPUT_DIR" --model "$MODEL_DIR" --gpu "$GPU_INDEX"
}

run_base() {
  require_prepared
  "$LLAMAFACTORY" train "${ROOT_DIR}/configs/qwen3_select2reason_25k_base_eval.yaml"
  require_file "${OUTPUT_DIR}/eval_base/all_results.json"
}

run_train() {
  selection_complete || { printf 'Run %s select first.\n' "$0" >&2; exit 1; }
  "$LLAMAFACTORY" train "${ROOT_DIR}/configs/qwen3_select2reason_10k_sft.yaml"
  require_file "${OUTPUT_DIR}/train_10k/adapter_model.safetensors"
  require_file "${OUTPUT_DIR}/train_10k/all_results.json"
}

main() {
  local stage="${1:-plan}"
  if [[ "$stage" == "plan" ]]; then plan; return; fi
  if [[ "$stage" == "-h" || "$stage" == "--help" || "$stage" == "help" ]]; then usage; return; fi

  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
  export TOKENIZERS_PARALLELISM=false
  export MPLCONFIGDIR="$MPL_DIR"
  export HF_DATASETS_CACHE="/tmp/select2reason-openr1-25k-hf-cache"
  cd "$ROOT_DIR"

  case "$stage" in
    preflight) preflight ;;
    prepare) preflight; prepare_data ;;
    rollout) preflight; run_rollouts ;;
    label) label_difficulty ;;
    select) select_data ;;
    stats|compare) write_stats ;;
    base) preflight; run_base ;;
    train) preflight; run_train ;;
    all)
      preflight
      prepare_data
      run_rollouts
      label_difficulty
      select_data
      write_stats
      run_base
      run_train
      write_stats
      ;;
    *) usage >&2; exit 2 ;;
  esac
}

main "$@"
