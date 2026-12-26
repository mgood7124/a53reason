#!/data/data/com.termux/files/usr/bin/sh
set -eux

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 \"prompt text\""
    echo "Environment: TOKENS=100 TEMPERATURE=0.8 RAW=0 HEX=0"
    exit 2
fi

exec_args() {
    exec ./a53reason "$@"
}
set -- --model model.a53r --prompt "$*" --tokens "${TOKENS:-100}" --temperature "${TEMPERATURE:-0.8}"
if [ "${RAW:-0}" = 1 ]; then set -- "$@" --raw; fi
if [ "${HEX:-0}" = 1 ]; then set -- "$@" --hex; fi
exec_args "$@"
