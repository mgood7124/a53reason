#!/bin/sh
# Run the local looped-Transformer agent.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
[ -x ./a53reason ] || make a53reason
CHECKPOINT=${CHECKPOINT:-agent-v1.a53x}
[ -f "$CHECKPOINT" ] || { echo "Missing $CHECKPOINT. Train first: sh scripts/agent-train.sh" >&2; exit 2; }
PROMPT=${1:-"What is 19 * 23? Use the calculator tool and explain the result."}
TOKENS=${TOKENS:-512}
MAX_TURNS=${MAX_TURNS:-6}
WORKSPACE=${WORKSPACE:-.}
MEMORY=${MEMORY:-agent-memory.txt}
REPLAY=${REPLAY:-agent-trajectories.txt}
set -- ./a53reason agent --checkpoint "$CHECKPOINT" --prompt "$PROMPT" \
  --tokens "$TOKENS" --max-turns "$MAX_TURNS" --workspace "$WORKSPACE" \
  --memory "$MEMORY" --replay "$REPLAY"
[ "${VERBOSE:-0}" = 1 ] && set -- "$@" --temperature 0.1
exec "$@"
