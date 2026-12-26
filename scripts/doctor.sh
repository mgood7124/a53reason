#!/data/data/com.termux/files/usr/bin/sh
# Run with: sh scripts/doctor.sh
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
fail=0
check() {
    if "$@" >/dev/null 2>&1; then printf '[ OK ] %s\n' "$1"; else printf '[MISS] %s\n' "$1"; fail=1; fi
}
echo "A53Reason diagnostic"
echo "Path: $ROOT"
echo "Date: $(date 2>/dev/null || echo unavailable)"
echo
for cmd in clang make; do check command -v "$cmd"; done
check test -x ./a53reason
check test -x ./a53train
check test -r corpus.txt
echo
for f in corpus.txt model.a53r a53reason.ckpt; do
    if [ -f "$f" ]; then
        printf '%-20s %8s bytes\n' "$f" "$(wc -c < "$f" | tr -d ' ')"
    else
        printf '%-20s MISSING\n' "$f"
    fi
done
echo
if [ -f corpus.txt ]; then
    bytes=$(wc -c < corpus.txt | tr -d ' ')
    printf 'Corpus bytes: %s\n' "$bytes"
    if [ "$bytes" -lt 33 ]; then
        echo 'WARNING: corpus is too small for meaningful language training.'
    fi
fi
if [ -r /proc/meminfo ]; then
    echo 'Memory:'
    grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo || :
fi
echo
if [ -x ./a53reason ]; then
    echo 'Runtime help:'
    ./a53reason --help
fi
echo
if [ "$fail" -ne 0 ]; then
    echo 'One or more build prerequisites/artifacts are missing.'
    exit 1
fi
echo 'Basic checks passed. This does not validate model quality.'
