#!/usr/bin/env bash
set -uo pipefail

ROOT=/mnt/HDD0/home/yh24/hcot/baseline/select2reason
OUT=$ROOT/outputs/qwen3_openr1_prompt2k_fail4_vllm
PYTHON=/mnt/HDD0/home/yh24/miniconda3/envs/llamafactory/bin/python
SHARD_DIR=$OUT/complex_shards
STATUS_LOG=$OUT/sharded_label_status.log
SHARD_COUNT=16
WORKERS_PER_SHARD=2

mkdir -p "$SHARD_DIR"

if [[ ! -f "$SHARD_DIR/input_00.jsonl" ]]; then
  split -d -a 2 -n "l/$SHARD_COUNT" \
    "$OUT/complex_pending.jsonl" "$SHARD_DIR/input_" \
    --additional-suffix=.jsonl
fi

printf '[%s] Starting %s shards with %s workers each.\n' \
  "$(date '+%F %T')" "$SHARD_COUNT" "$WORKERS_PER_SHARD" >> "$STATUS_LOG"

pids=()
for shard in $(seq -w 0 15); do
  input="$SHARD_DIR/input_${shard}.jsonl"
  labeled="$SHARD_DIR/labeled_${shard}.jsonl"
  failed="$SHARD_DIR/failed_${shard}.jsonl"
  log="$SHARD_DIR/shard_${shard}.log"

  if [[ -s "$labeled" ]] && [[ $(wc -l < "$labeled") -eq $(wc -l < "$input") ]]; then
    printf '[%s] Shard %s already complete.\n' "$(date '+%F %T')" "$shard" >> "$STATUS_LOG"
    continue
  fi

  "$PYTHON" "$ROOT/fast_label_fail4.py" \
    --input "$input" \
    --output "$labeled" \
    --failed-output "$failed" \
    --workers "$WORKERS_PER_SHARD" > "$log" 2>&1 &
  pids+=("$!")
done

failed_processes=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed_processes=$((failed_processes + 1))
  fi
done

if (( failed_processes > 0 )); then
  printf '[%s] %s shard processes failed; rerun this script to retry.\n' \
    "$(date '+%F %T')" "$failed_processes" >> "$STATUS_LOG"
  exit 1
fi

"$PYTHON" "$ROOT/merge_fail4_results.py" \
  --fast "$OUT/fast_resolved.jsonl" \
  --shard-dir "$SHARD_DIR" \
  --labeled-output "$OUT/difficulty_labeled.jsonl" \
  --failed-output "$OUT/failed_4_of_4.jsonl" \
  --summary-output "$OUT/fail4_summary.json"

printf '[%s] All shards merged successfully.\n' "$(date '+%F %T')" >> "$STATUS_LOG"
