#!/usr/bin/env bash
# Run from finals. Inputs and outputs live outside the public checkout.
set -euo pipefail
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${DATA:?}" "${PT:?}" "${TOK:?}" "${V31D3:?}" "${ORACLE:?}" "${LOG:?}" "${NAME:?}"
prior="$V31D3/panel"
ref="$V31D3/live-lv31-abc-review-r16-e5-s3030"
live="$LOG/live-$NAME"
weights="$LOG/$NAME/weights.json"
test -s "$ORACLE"
test -s "$ref/ab/private.json"
params=(--rank "${RANK:-16}" --epochs "${EPOCHS:-5}" --seed "${SEED:-3030}" --batch "${BATCH:-43}" --lr "${LR:-.0001}")
panel=(python training/trio_panel_v32.py "$DATA" "$prior" "$ORACLE" --seed "${DATA_SEED:-3030}" --draws "${DRAWS:-3}" --c-draws "${C_DRAWS:-129}" --carry-share "${CARRY_SHARE:-.60}")
sampler=("$PT" -B training/sampler.py)
args=("$LOG/panel" "$TOK" "$LOG" "$NAME")
prepare() {
    mkdir "$LOG"
    "${panel[@]}" "$LOG/panel" > "$LOG/panel.log"
    "${sampler[@]}" train "${args[@]}" "${params[@]}" > "$LOG/dry.log"
    cat "$LOG/panel.log" "$LOG/dry.log"
}
verify() {
    PYTHONPATH=training python - "$LOG" "$prior" "$ORACLE" "$DATA" <<'PY'
from pathlib import Path
import sys
from context_v21 import packaged_selector
from trio_panel_v32 import PRIOR, VERSION, validate, digest, load
folder, prior, oracle, data = map(Path, sys.argv[1:])
panel = folder/"panel"
meta = load(panel/"meta.json")
audit = load(panel/"audit.json")
traces = load(panel/"traces.json")
selector, archive = packaged_selector(32)
assert archive == load(oracle)["archive"] == audit["archive"] and audit["policy"] == VERSION
assert audit["data"] == "sha256:"+digest(data/"C/public/train.jsonl")
assert traces["oracle"] == digest(oracle) and traces["prior"] == PRIOR == digest(prior/"meta.json")
assert digest(panel/"meta.json") == audit["sha256"] and digest(panel/"traces.json") == audit["trace_sha256"]
ab = lambda rows: [r for r in rows if r["task"] in "AB"]
assert ab(meta) == ab(load(prior/"meta.json"))
for row in meta:
    validate(selector, row)
PY
}
audit() {
    python training/trio_audit_v32.py "$LOG" "$prior" "$ref" "$ORACLE" "$NAME" > "$LOG/audit.json"
    python - "$LOG" <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1])
a, b = [json.loads((p/k).read_bytes()) for k in ("audit.json", "b-trace.json")]
assert a["archive"] == b["archive"] and len(b["stages"]) == 5
print(a["A_unchanged"], a["B_unchanged"], a["dev"], a["C"]["full"])
print(a["C"]["native"]["stages"], a["C"]["brief"]["stages"], b["stages"])
PY
}
assess() {
    test -s "$weights"
    mkdir -p "$live/native" "$live/brief"
    if [[ ! -s "$LOG/receipts/$NAME/record.json" ]]; then
        "$PT" -B record_sampler.py "$LOG/$NAME" "$LOG/receipts" "$NAME" > "$LOG/register.log"
    fi
    local -a pids=()
    "${sampler[@]}" compare "${args[@]}" --only sampler --execute > "$LOG/dev.log" 2>&1 & pids+=($!)
    local key task i kind pid failed=0
    for key in full bearing; do
        task=C
        if [[ $key == bearing ]]; then task=B; fi
        if [[ ! -s "$live/$key/rounds.jsonl" ]]; then
            python training/trio_probe_v29.py "$DATA" "$LOG/panel" "$live/$key" --weights "$weights" \
                --tokenizer "$TOK" --python "$PT" --task "$task" --execute > "$live/$key.log" 2>&1 & pids+=($!)
        fi
    done
    (
        if [[ ! -s "$live/ab/private.json" ]]; then
            python training/live_ab_v25.py "$DATA" "$live/ab" "$weights" "$TOK" "$PT" --version 32 \
                --execute > "$live/ab.log" 2>&1
        fi
        python training/trio_trace_v31.py "$DATA" "$live/ab" --version 32 > "$LOG/b-trace.json" 2> "$LOG/b-trace.log"
    ) & pids+=($!)
    for i in 0 1 2 3; do
        (
            for kind in native brief; do
                if [[ ! -s "$live/$kind/v32-$i/summary.json" ]]; then
                    context=()
                    if [[ $kind == native ]]; then context+=(--native); fi
                    python training/brief_sdk_v21.py "$DATA" "$live/$kind/v32-$i" "$weights" "$TOK" "$PT" v32 \
                        --device "$i" "${context[@]}" --execute > "$live/$kind/v32-$i.log" 2>&1
                fi
            done
        ) & pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if [[ $failed != 0 ]]; then echo "Incomplete live replay. Inspect the individual logs." >&2; return 1; fi
    audit
}
case "${1:-}" in
    prepare) prepare; verify ;;
    rebuild)
        "${panel[@]}" "$LOG/rebuild" > "$LOG/rebuild.log"
        for key in audit meta traces; do cmp "$LOG/panel/$key.json" "$LOG/rebuild/$key.json"; done
        ;;
    execute)
        verify
        test -s "$LOG/dry.log" && test ! -e "$LOG/$NAME" || exit 1
        "${sampler[@]}" train "${args[@]}" "${params[@]}" --execute > "$LOG/train.log" 2>&1
        assess
        ;;
    assess) verify; assess ;;
    audit) verify; audit ;;
    *) echo "Usage: bash training/trio_v32.sh {prepare|rebuild|execute|assess|audit}" >&2; exit 2 ;;
esac
