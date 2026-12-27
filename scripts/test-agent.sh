#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
make a53reason
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
./a53reason --make-demo "$TMP/demo.a53r" --hidden 8
./a53reason --help | grep -- '--agent'
if ./a53reason --model "$TMP/demo.a53r" --agent "test" --max-turns 99 >/dev/null 2>&1; then
  echo "expected max-turns validation failure" >&2
  exit 1
fi
echo "agent CLI smoke tests passed"
