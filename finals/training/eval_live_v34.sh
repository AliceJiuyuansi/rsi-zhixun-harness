#!/usr/bin/env bash
# Run from finals. No sampling until an explicit --execute.
# smoke covers A/B + sparse C with original and extended prompts (100 calls).
# all validates those receipts again and adds early, middle and late C (120 more).
set -euo pipefail
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${OUT:?}" "${WEIGHTS:?}" "${REFAB:?}" "${REF33:?}"
args=("${1:?smoke or all}" "$OUT" "$WEIGHTS" "$REFAB" "$REF33"
      --version "${VERSION:-34}" --jobs "${JOBS:-4}")
shift
if [[ "${1:-}" == "--execute" ]]; then
    args+=(--data "${DATA:?}" --tokenizer "${TOK:?}" --python "${PT:?}")
fi
exec python -B training/eval_live_v34.py "${args[@]}" "$@"
