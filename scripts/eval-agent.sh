#!/bin/sh
# Held-out functional evaluation; reports tool success rather than language loss.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
CHECKPOINT=${CHECKPOINT:-agent-v1.a53x}
[ -f "$CHECKPOINT" ] || { echo "Missing $CHECKPOINT; train the agent first." >&2; exit 2; }
make a53reason
./a53reason self-test
REPLAY=${REPLAY:-agent-trajectories.txt}
before=0
before_success=0
[ -f "$REPLAY" ] && before_success=$(grep -c '^\\[trajectory reward=1\\]' "$REPLAY" || :)
[ -f "$REPLAY" ] && before=$(grep -c '^\[trajectory reward=1\]' "$REPLAY" || :)
total=0
run_case() {
  prompt=$1
  total=$((total + 1))
  ./a53reason agent --checkpoint "$CHECKPOINT" --prompt "$prompt" --tokens 384 \
    --max-turns 4 --temperature 0.1 --replay "$REPLAY" >/dev/null || :
}
run_case "Use the calculator to compute 17 multiplied by 29."
run_case "Use the calculator to compute (12 plus 8) multiplied by 7."
run_case "Read README.md and identify the project name."
run_case "Use the clock tool to tell me the current local time."
after=0
[ -f "$REPLAY" ] && after=$(grep -c '^\[trajectory reward=1\]' "$REPLAY" || :)
success=$((after - before))
printf 'Held-out tool benchmark: successful tool executions %s / %s\n' "$success" "$total"
printf 'Tool execution rate: '
awk -v s="$success" -v n="$total" 'BEGIN { if(n>0) printf "%.1f%%\n",100*s/n; else print "n/a" }'
