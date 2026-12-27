#!/data/data/com.termux/files/usr/bin/sh
# Fine-tune on mixed general prose and tool-use traces.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
BASE_DATA=${BASE_DATA:-corpus-replacement.txt}
TOOLS_DATA=${TOOLS_DATA:-data/agent/tool-use.txt}
[ -f "$BASE_DATA" ] || { echo "Missing base corpus: $BASE_DATA" >&2; exit 2; }
[ -f "$TOOLS_DATA" ] || { echo "Missing tool demonstrations: $TOOLS_DATA" >&2; exit 2; }
TMP_DATA=$(mktemp "${TMPDIR:-/tmp}/a53-agent-corpus.XXXXXX")
trap 'rm -f "$TMP_DATA"' EXIT HUP INT TERM
# Two copies modestly upweight tool traces without discarding general language data.
cat "$BASE_DATA" "$TOOLS_DATA" "$TOOLS_DATA" > "$TMP_DATA"
make a53train
exec ./a53train --data "$TMP_DATA" --hidden "${HIDDEN:-64}" --auto-seq \
  --optimizer "${OPTIMIZER:-adamw}" --duration "${DURATION:-30m}" \
  --checkpoint "${CHECKPOINT:-agent.ckpt}" --save-every "${SAVE_EVERY:-500}" \
  --output "${MODEL:-agent.a53r}" --profile
