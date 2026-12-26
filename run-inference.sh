#!/data/data/com.termux/files/usr/bin/sh
set -eu

if [ "$#" -eq 0 ]; then
    echo "Usage: $0 \"prompt text\""
    exit 2
fi

exec ./a53reason \
    --model model.a53r \
    --prompt "$*" \
    --tokens "${TOKENS:-100}"
