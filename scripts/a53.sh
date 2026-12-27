#!/bin/sh
# Primary A53Reason looped-Transformer workflow.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
usage() {
 cat <<'EOF'
A53Reason CPU-only looped Transformer
  sh scripts/a53.sh setup
  sh scripts/a53.sh build
  sh scripts/a53.sh train
  sh scripts/a53.sh resume
  sh scripts/a53.sh infer "prompt"
  sh scripts/a53.sh agent "task"
  sh scripts/a53.sh eval
  sh scripts/a53.sh bench
  sh scripts/a53.sh status
  sh scripts/a53.sh clean-build

Environment:
  DATA=corpus-replacement.txt CHECKPOINT=agent-v1.a53x
  UPDATES=20000 DURATION=30m TOKENS=512 MAX_TURNS=6
  TEMPERATURE=0.1 WORKSPACE=. MEMORY=agent-memory.txt
EOF
}
need_file(){ [ -f "$1" ] || { echo "Missing $1" >&2; exit 2; }; }
case "${1:-help}" in
 help|-h|--help) usage ;;
 setup)
  if command -v pkg >/dev/null 2>&1; then pkg install clang make git termux-elf-cleaner; else echo "Install clang and make with your system package manager." >&2; exit 2; fi
  make
  ;;
 build) make ;;
 clean-build)
  echo "WARNING: removes binaries and Transformer checkpoints."
  make clean
  make
  ;;
 train)
  need_file "${DATA:-corpus-replacement.txt}"
  set -- ./a53reason train --data "${DATA:-corpus-replacement.txt}" --checkpoint "${CHECKPOINT:-agent-v1.a53x}" --steps "${UPDATES:-20000}"
  [ -n "${DURATION:-}" ] && set -- "$@" --duration "$DURATION"
  exec "$@"
  ;;
 resume)
  need_file "${DATA:-corpus-replacement.txt}"
  need_file "${CHECKPOINT:-agent-v1.a53x}"
  set -- ./a53reason resume --data "${DATA:-corpus-replacement.txt}" --checkpoint "${CHECKPOINT:-agent-v1.a53x}" --steps "${UPDATES:-20000}"
  [ -n "${DURATION:-}" ] && set -- "$@" --duration "$DURATION"
  exec "$@"
  ;;
 infer)
  shift; [ "$#" -gt 0 ] || { echo 'Usage: sh scripts/a53.sh infer "prompt"' >&2; exit 2; }
  need_file "${CHECKPOINT:-agent-v1.a53x}"
  exec ./a53reason infer --checkpoint "${CHECKPOINT:-agent-v1.a53x}" --prompt "$*" --tokens "${TOKENS:-256}" --temperature "${TEMPERATURE:-0.8}"
  ;;
 agent)
  shift; [ "$#" -gt 0 ] || { echo 'Usage: sh scripts/a53.sh agent "task"' >&2; exit 2; }
  CHECKPOINT="${CHECKPOINT:-agent-v1.a53x}" TOKENS="${TOKENS:-512}" MAX_TURNS="${MAX_TURNS:-6}" sh scripts/agent.sh "$*"
  ;;
 eval) exec sh scripts/eval-agent.sh ;;
 bench) exec ./a53reason bench --steps "${BENCH_STEPS:-1000}" ;;
 status)
  echo "A53Reason directory: $ROOT"
  for f in a53reason a53loop a53diff "${DATA:-corpus-replacement.txt}" "${CHECKPOINT:-agent-v1.a53x}" agent-memory.txt agent-trajectories.txt; do
   if [ -f "$f" ]; then printf '%-28s %s bytes\n' "$f" "$(wc -c < "$f" | tr -d ' ')"; else printf '%-28s MISSING\n' "$f"; fi
  done
  uname -a
  [ ! -r /proc/meminfo ] || grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo || :
  ;;
 *) usage >&2; exit 2 ;;
esac
