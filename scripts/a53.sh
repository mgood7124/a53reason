#!/data/data/com.termux/files/usr/bin/sh
# Run with: sh scripts/a53.sh <command>
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

usage() {
    cat <<'EOF'
A53Reason Termux helper
  sh scripts/a53.sh setup       Install Termux packages and build
  sh scripts/a53.sh build       Build without deleting model/checkpoint
  sh scripts/a53.sh clean-build Clean build (deletes model/checkpoint)
  sh scripts/a53.sh train       Start fresh training
  sh scripts/a53.sh resume     Resume from a53reason.ckpt
  sh scripts/a53.sh infer TEXT Generate from a prompt
  sh scripts/a53.sh bench      Run recurrent-step microbenchmark
  sh scripts/a53.sh status     Show files and device memory
  sh scripts/a53.sh help       Show this help

Environment overrides:
  DATA=corpus.txt HIDDEN=64 SEQ=32 UPDATES=<n> DURATION=30m
  CHECKPOINT=a53reason.ckpt MODEL=model.a53r
  TOKENS=100 TEMPERATURE=0.8
  BENCH_STEPS=10000 BENCH_HIDDEN=32
EOF
}

need_file() {
    [ -f "$1" ] || { echo "Missing $1" >&2; exit 2; }
}
case "${1:-help}" in
    help|-h|--help) usage ;;
    setup)
        if command -v pkg >/dev/null 2>&1; then
            apt update # use apt as pkg auto updates every time
            apt install clang make ncurses git termux-elf-cleaner
        else
            echo "This setup command expects Termux (pkg)." >&2
            exit 2
        fi
        make
        ;;
    build)
        make
        ;;
    clean-build)
        echo 'WARNING: this removes model.a53r and a53reason.ckpt as well as binaries.'
        make clean
        make
        ;;
    train)
        need_file "${DATA:-corpus.txt}"
        set -- ./a53train --data "${DATA:-corpus.txt}" --hidden "${HIDDEN:-64}" --auto-seq \
            --checkpoint "${CHECKPOINT:-a53reason.ckpt}" --save-every "${SAVE_EVERY:-500}" \
            --output "${MODEL:-model.a53r}" --optimizer "${OPTIMIZER:-adamw}" --profile
        if [ -n "${SEQ:-}" ]; then set -- "$@" --seq "$SEQ"; fi
        if [ -n "${UPDATES:-}" ]; then set -- "$@" --updates "$UPDATES"; fi
        if [ -n "${DURATION:-}" ]; then set -- "$@" --duration "$DURATION"; fi
        exec "$@"
        ;;
    resume)
        need_file "${DATA:-corpus.txt}"
        need_file "${CHECKPOINT:-a53reason.ckpt}"
        set -- ./a53train --data "${DATA:-corpus.txt}" --hidden "${HIDDEN:-64}" --auto-seq \
            --resume "${CHECKPOINT:-a53reason.ckpt}" --checkpoint "${CHECKPOINT:-a53reason.ckpt}" \
            --save-every "${SAVE_EVERY:-500}" --output "${MODEL:-model.a53r}" --optimizer "${OPTIMIZER:-adamw}" --profile
        if [ -n "${SEQ:-}" ]; then set -- "$@" --seq "$SEQ"; fi
        if [ -n "${UPDATES:-}" ]; then set -- "$@" --updates "$UPDATES"; fi
        if [ -n "${DURATION:-}" ]; then set -- "$@" --duration "$DURATION"; fi
        exec "$@"
        ;;
    infer)
        shift
        [ "$#" -gt 0 ] || { echo 'Usage: sh scripts/a53.sh infer "prompt text"' >&2; exit 2; }
        need_file "${MODEL:-model.a53r}"
        exec ./a53reason --model "${MODEL:-model.a53r}" --prompt "$*" \
            --tokens "${TOKENS:-100}" --temperature "${TEMPERATURE:-0.8}"
        ;;
    bench)
        exec ./a53reason --bench --hidden "${BENCH_HIDDEN:-32}" --steps "${BENCH_STEPS:-10000}"
        ;;
    status)
        echo "A53Reason directory: $ROOT"
        for f in a53reason a53train "${DATA:-corpus.txt}" "${CHECKPOINT:-a53reason.ckpt}" "${MODEL:-model.a53r}"; do
            if [ -f "$f" ]; then
                printf '%-22s %s bytes\n' "$f" "$(wc -c < "$f" | tr -d ' ')"
            else
                printf '%-22s MISSING\n' "$f"
            fi
        done
        echo
        uname -a
        if [ -r /proc/meminfo ]; then
            grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo || :
        fi
        ;;
    *) usage >&2; exit 2 ;;
esac
