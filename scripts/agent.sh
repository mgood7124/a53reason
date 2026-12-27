#!/data/data/com.termux/files/usr/bin/sh
# Build and run the local A53Reason tool-using agent.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
[ -x ./a53reason ] || make a53reason
MODEL=${MODEL:-agent.a53r}
[ -f "$MODEL" ] || { echo "Missing $MODEL. Train/export an agent model first: sh scripts/agent-train.sh" >&2; exit 2; }
PROMPT=${1:-"What is 19 * 23? Use the calculator tool and explain the result."}
TOKENS=${TOKENS:-512}
MAX_TURNS=${MAX_TURNS:-4}
WORKSPACE=${WORKSPACE:-.}
set -- ./a53reason --model "$MODEL" --agent "$PROMPT" --tokens "$TOKENS" --max-turns "$MAX_TURNS" --workspace "$WORKSPACE"
[ "${VERBOSE:-0}" = 1 ] && set -- "$@" --verbose
exec "$@"
