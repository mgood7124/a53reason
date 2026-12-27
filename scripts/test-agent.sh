#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
make a53reason
sh -n scripts/agent.sh
sh -n scripts/agent-train.sh
sh -n scripts/generate-agent-data.sh
sh -n scripts/eval-agent.sh
./a53reason --help
./a53reason self-test
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
sh scripts/generate-agent-data.sh "$TMP/train.txt" "$TMP/validation.txt"
[ "$(wc -c < "$TMP/train.txt")" -gt 256 ]
[ "$(wc -c < "$TMP/validation.txt")" -gt 256 ]
echo "agent build, tool, memory, data-generation and CLI tests passed"
