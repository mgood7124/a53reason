#!/bin/sh
# Train the looped Transformer and its auxiliary structured action head.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
BASE_DATA=${BASE_DATA:-${DATA:-corpus-replacement.txt}}
TOOLS_DATA=${TOOLS_DATA:-data/agent/tool-use.txt}
CHECKPOINT=${CHECKPOINT:-agent-v1.a53x}
REPLAY=${REPLAY:-agent-trajectories.txt}
UPDATES=${UPDATES:-20000}
DURATION=${DURATION:-30m}
[ -f "$BASE_DATA" ] || { echo "Missing base corpus: $BASE_DATA" >&2; exit 2; }
[ -f "$TOOLS_DATA" ] || { echo "Missing tool demonstrations: $TOOLS_DATA" >&2; exit 2; }
TMP=${TMPDIR:-/tmp}/a53-agent-train-$$
mkdir -p "$TMP"
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
sh scripts/generate-agent-data.sh "$TMP/synthetic-train.txt" "$TMP/synthetic-validation.txt"
cat "$BASE_DATA" "$TOOLS_DATA" "$TMP/synthetic-train.txt" > "$TMP/train.txt"
# Include all rewarded trajectories for policy-gradient feedback, then replay successes twice more.
if [ -f "$REPLAY" ]; then
  awk '/^\[trajectory reward=/{keep=1;next} keep{print}' "$REPLAY" >> "$TMP/train.txt"
  awk '/^\[trajectory reward=1\]/{keep=1;next} /^\[trajectory reward=0\]/{keep=0} keep{print}' "$REPLAY" >> "$TMP/train.txt"
  awk '/^\[trajectory reward=1\]/{keep=1;next} /^\[trajectory reward=0\]/{keep=0} keep{print}' "$REPLAY" >> "$TMP/train.txt"
fi
make a53reason
./a53reason train --data "$TMP/train.txt" --validation "$TMP/synthetic-validation.txt" \
  --checkpoint "$CHECKPOINT" --steps "$UPDATES" --duration "$DURATION"
