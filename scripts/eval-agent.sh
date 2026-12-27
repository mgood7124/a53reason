#!/bin/sh
# Held-out functional evaluation; reports tool execution success, not language loss.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
CHECKPOINT=${CHECKPOINT:-agent-v1.a53x}
[ -f "$CHECKPOINT" ] || { echo "Missing $CHECKPOINT; train the agent first." >&2; exit 2; }
make a53reason
./a53reason self-test
REPLAY=${REPLAY:-agent-trajectories.txt}
before_total=0
before_success=0
if [ -f "$REPLAY" ]; then
 before_total=$(grep -c '^\[trajectory reward=' "$REPLAY" || :)
 before_success=$(grep -c '^\[trajectory reward=1\]' "$REPLAY" || :)
fi
tasks=0
run_case() {
 prompt=$1
 tasks=$((tasks + 1))
 ./a53reason agent --checkpoint "$CHECKPOINT" --prompt "$prompt" --tokens 384 \
  --max-turns 4 --temperature 0.1 --replay "$REPLAY" >/dev/null || :
}
run_case "Use the calculator to compute 17 multiplied by 29."
run_case "Use the calculator to compute (12 plus 8) multiplied by 7."
run_case "Read README.md and identify the project name."
run_case "Use the clock tool to tell me the current local time."
after_total=0
after_success=0
if [ -f "$REPLAY" ]; then
 after_total=$(grep -c '^\[trajectory reward=' "$REPLAY" || :)
 after_success=$(grep -c '^\[trajectory reward=1\]' "$REPLAY" || :)
fi
attempted=$((after_total - before_total))
success=$((after_success - before_success))
printf 'Held-out tasks: %s; tool actions: %s; successful: %s\n' "$tasks" "$attempted" "$success"
awk -v s="$success" -v n="$attempted" 'BEGIN { if(n>0) printf "Tool execution success rate: %.1f%%\n",100*s/n; else print "Tool execution success rate: n/a (model emitted no tool actions)" }'
