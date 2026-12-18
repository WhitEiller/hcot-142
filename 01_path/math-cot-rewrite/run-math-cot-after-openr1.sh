#!/usr/bin/env bash
set -euo pipefail

base=/root/autodl-tmp
openr1="$base/openr1-math-rewrite"
math="$base/math-cot-rewrite"
server="$base/qwen4-q4-mtp"
python="$base/qwen25-math-sft/.venv/bin/python"
api=http://127.0.0.1:8000
row_limit=10000
short_context=13000
long_context=24576

log() {
    printf '%s %s\n' "$(date -Is)" "$*"
}

cd "$math"
exec 7>handoff-openr1.lock
flock -n 7
exec 9>run.lock
flock -n 9
log "Waiting for OpenR1 generation and export"
exec 8>"$openr1/run.lock"
flock 8
"$python" - "$openr1" "$row_limit" <<'PY'
import json
from pathlib import Path
import sqlite3
import sys

root = Path(sys.argv[1])
target = int(sys.argv[2])
with sqlite3.connect(f"file:{root / 'rewrite.sqlite3'}?mode=ro", uri=True) as db:
    counts = dict(db.execute("SELECT tier, count(*) FROM responses WHERE row_id < ? GROUP BY tier", (target,)))
folder = root / "dataset"
summary = json.loads((folder / "summary-triplets.json").read_text())
if (any(counts.get(tier) != target for tier in ("easy", "middle", "hard"))
        or summary.get("openr1-three-way.jsonl") != target
        or not (folder / "openr1-three-way.jsonl").stat().st_size):
    raise SystemExit("OpenR1 generation or export is incomplete")
PY
exec 8>&-
log "Verified OpenR1 export"

service_ready() {
    local slots="$1" context="$2"
    curl -fsS --max-time 2 "$api/slots" 2>/dev/null | "$python" -c '
import json, sys
raw = sys.stdin.read()
items = json.loads(raw) if raw else []
sys.exit(not (len(items) == int(sys.argv[1]) and all(
    slot["n_ctx"] == int(sys.argv[2]) and slot["speculative"] for slot in items)))
' "$slots" "$context"
}

switch_service() {
    local slots="$1" context="$2" running deadline
    if service_ready "$slots" "$context"; then
        return
    fi
    running="$(pgrep -x llama-server || true)"
    if [[ -n "$running" ]]; then
        [[ "$running" =~ ^[0-9]+$ && "$(readlink -f "/proc/$running/cwd")" == "$server" ]] || return 1
        kill -TERM "$running" || return 1
    fi
    flock -w 25 "$server/run/server.lock" true || return 1
    (
        exec 7>&- 9>&-
        cd "$server"
        QWEN4_PARALLEL="$slots" QWEN4_CONTEXT="$((slots * context))" \
            QWEN4_SLOT_CONTEXT="$context" nohup setsid bash ./start.sh \
            >> "logs/server-${slots}x${context}.log" 2>&1 </dev/null &
        printf '%s\n' "$!" > run/server.pid.tmp
        mv -f -- run/server.pid.tmp run/server.pid
    ) || return 1
    deadline=$((SECONDS + 55))
    until service_ready "$slots" "$context"; do
        (( SECONDS < deadline )) || return 1
        sleep 1
    done
    log "Qwen4 ready with $slots slots and $context tokens per slot"
}

cp -n -- "$server/start.sh" "$server/run/start-before-math-13000.sh"
if ! grep -q 'QWEN4_SLOT_CONTEXT' "$server/start.sh"; then
    sed -e '/^context=/i\slot_context="${QWEN4_SLOT_CONTEXT:-13000}"' \
        -e 's/parallel \* 8192/parallel * slot_context/' \
        -e '/--ctx-size /s/--ctx-size "\$context"/--ctx-size "$context" --kv-unified-per-slot "$slot_context"/' \
        "$server/start.sh" > "$server/run/start-math-13000.tmp"
    bash -n "$server/run/start-math-13000.tmp"
    chmod --reference="$server/start.sh" "$server/run/start-math-13000.tmp"
    mv -f -- "$server/run/start-math-13000.tmp" "$server/start.sh"
fi

if ! switch_service 16 "$short_context"; then
    cp -p -- "$server/run/start-before-math-13000.sh" "$server/start.sh"
    switch_service 16 8192
    log "Could not start Qwen4 at 13000 tokens"
    exit 1
fi

printf '%s\n' "$$" > run.pid.tmp
mv -f -- run.pid.tmp run.pid
log "Starting Math-CoT Easy and Hard from saved responses"
"$python" -u batch-easy-hard.py --workers 16 --row-limit "$row_limit" --phase short >> run.log 2>&1

restore_context() {
    local status=$?
    trap - EXIT
    if ! switch_service 16 "$short_context"; then
        log "Could not restore 13000-token service"
        exit 1
    fi
    exit "$status"
}
trap restore_context EXIT
log "Starting longer inputs with 24576 tokens"
switch_service 8 "$long_context"
"$python" -u batch-easy-hard.py --workers 8 --row-limit "$row_limit" --phase long >> run.log 2>&1
log "Math-CoT Easy and Hard export complete"
