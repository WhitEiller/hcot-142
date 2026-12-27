#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export RESULTS="${RESULTS:-rerun}"
export MODEL_DIR="${MODEL_DIR:-$PWD/models}"
PY="${PY:-python}"
exec 8>"$RESULTS.lock"
flock -n 8 || exit 2
trap 'echo "Failed at line $LINENO" >&2' ERR
if [ ! -s "$RESULTS/data.json" ]; then "$PY" -u experiment.py prepare; fi
check_model() {
    if [[ "${WAIT_DOWNLOAD:-0}" == 1 ]]; then
        while ! grep -q 'verified .*model.safetensors' "$1.log" || ! grep -q 'verified .*tokenizer_config.json' "$1.log"; do
            if grep -Eq 'Traceback|AssertionError|RuntimeError' "$1.log"; then tail -10 "$1.log"; return 1; fi
            sleep 10
        done
    fi
    ONLY="$1" "$PY" -u fetch.py
}
check_model 0.5B
check_model Math
"$PY" -u experiment.py teacher 1.0
check_model DeepSeek
"$PY" -u experiment.py teacher 0.0 0.2 0.4 0.6 0.8
if [ ! -s "$RESULTS/selected_random.json" ]; then "$PY" -u distill.py select; fi
for tag in mi random; do
    if [ ! -s "$RESULTS/checkpoint_$tag/tokenizer_config.json" ]; then
        "$PY" -u distill.py "$tag"
    fi
    "$PY" -u math500.py "$tag"
done
"$PY" -u math500.py baseline
"$PY" -u distill.py report
"$PY" -u verify.py "$RESULTS"
echo "Experiment complete"
