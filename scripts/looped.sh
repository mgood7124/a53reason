#!/data/data/com.termux/files/usr/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd); cd "$ROOT"
[ -x ./a53loop ] || make a53loop
CMD=${1:-train}; [ "$#" -eq 0 ] || shift
case "$CMD" in
 train|resume) if [ -n "${VALIDATION:-}" ]; then exec ./a53loop train --data "${DATA:-corpus-replacement.txt}" --validation "$VALIDATION" --checkpoint "${CHECKPOINT:-looped-v3.a53x}" --steps "${UPDATES:-20000}" --duration "${DURATION:-0}" "$@"; else exec ./a53loop train --data "${DATA:-corpus-replacement.txt}" --checkpoint "${CHECKPOINT:-looped-v3.a53x}" --steps "${UPDATES:-20000}" --duration "${DURATION:-0}" "$@"; fi ;;
 infer) exec ./a53loop infer --checkpoint "${CHECKPOINT:-looped-v3.a53x}" --prompt "${PROMPT:-The model}" --temperature "${TEMPERATURE:-0.85}" --top-k "${TOP_K:-32}" "$@" ;;
 bench) exec ./a53loop train --data "${DATA:-corpus-replacement.txt}" --checkpoint /tmp/a53loop-bench.a53x --steps 1000 "$@" ;;
 *) echo "usage: sh scripts/looped.sh [train|resume|infer|bench]"; exit 2 ;;
esac
