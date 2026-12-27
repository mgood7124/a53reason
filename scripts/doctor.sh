#!/bin/sh
set -u
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
fail=0
check(){ if "$@" >/dev/null 2>&1; then printf '[ OK ] %s\n' "$1"; else printf '[MISS] %s\n' "$1"; fail=1; fi; }
echo "A53Reason looped-Transformer diagnostic"
echo "Path: $ROOT"
for cmd in clang make awk; do check command -v "$cmd"; done
check test -x ./a53reason
check test -r corpus-replacement.txt
for f in a53reason a53loop a53diff agent-v1.a53x agent-memory.txt agent-trajectories.txt; do
 if [ -f "$f" ]; then printf '%-24s %s bytes\n' "$f" "$(wc -c < "$f" | tr -d ' ')"; else printf '%-24s MISSING\n' "$f"; fi
done
[ ! -r /proc/meminfo ] || grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo || :
if [ -x ./a53reason ]; then ./a53reason --help; ./a53reason self-test; fi
[ "$fail" -eq 0 ] || exit 1
echo "Basic checks passed; model quality requires held-out evaluation."
