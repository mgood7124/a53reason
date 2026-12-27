#!/bin/sh
set -eu
[ "$#" -gt 0 ] || { echo "Usage: $0 \"prompt text\"" >&2; exit 2; }
make a53reason
CHECKPOINT=${CHECKPOINT:-agent-v1.a53x}
[ -f "$CHECKPOINT" ] || { echo "Missing $CHECKPOINT; train with sh scripts/agent-train.sh" >&2; exit 2; }
exec ./a53reason infer --checkpoint "$CHECKPOINT" --prompt "$*" --tokens "${TOKENS:-256}" --temperature "${TEMPERATURE:-0.8}"
