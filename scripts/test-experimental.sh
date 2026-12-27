#!/bin/sh
# Offline integration tests for the CPU experimental models.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
TMP=${TMPDIR:-/tmp}/a53-experimental-test.$$
mkdir -p "$TMP"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT HUP INT TERM

echo "[1/7] Build both CPU models"
make a53loop a53diff

echo "[2/7] Check shell syntax and CLI help"
for f in scripts/experimental.sh scripts/looped.sh scripts/diffusion.sh scripts/prepare-corpus.sh scripts/test-experimental.sh; do sh -n "$f"; done
./a53loop --help >/dev/null
./a53diff --help >/dev/null

echo "[3/7] Create isolated synthetic train/validation corpora"
awk 'BEGIN { for (i=0;i<180;i++) print "The curious researcher examined the machine. It learned patterns from examples, tested its ideas, and improved its predictions."; }' > "$TMP/train.txt"
awk 'BEGIN { for (i=0;i<80;i++) print "A careful observer recorded the experiment. The machine compared evidence and described each result clearly."; }' > "$TMP/validation.txt"
[ "$(wc -c < "$TMP/train.txt")" -gt 20000 ]
[ "$(wc -c < "$TMP/validation.txt")" -gt 10000 ]

UPDATES=${TEST_UPDATES:-2000}

echo "[4/7] Train looped model and create best checkpoint"
./a53loop train --data "$TMP/train.txt" --validation "$TMP/validation.txt" --checkpoint "$TMP/loop.a53x" --steps "$UPDATES" > "$TMP/loop.log"
grep -q 'finished updates=' "$TMP/loop.log"
[ -s "$TMP/loop.a53x" ]
[ -s "$TMP/loop.a53x.best" ]

echo "[5/7] Train position-aware multi-target diffusion model"
./a53diff train --data "$TMP/train.txt" --validation "$TMP/validation.txt" --checkpoint "$TMP/diff.a53x" --steps "$UPDATES" > "$TMP/diff.log"
grep -q 'finished updates=' "$TMP/diff.log"
[ -s "$TMP/diff.a53x" ]
[ -s "$TMP/diff.a53x.best" ]
grep -q 'new best validation checkpoint' "$TMP/diff.log"

echo "[6/7] Test best-checkpoint inference"
./a53loop infer --checkpoint "$TMP/loop.a53x" --prompt "The machine" > "$TMP/loop.out"
./a53diff infer --checkpoint "$TMP/diff.a53x" --prompt "The machine" > "$TMP/diff.out"
[ -s "$TMP/loop.out" ]
[ -s "$TMP/diff.out" ]

echo "[7/7] Test optimizer/checkpoint resume"
./a53loop resume --data "$TMP/train.txt" --validation "$TMP/validation.txt" --checkpoint "$TMP/loop.a53x" --steps 1 > "$TMP/loop-resume.log"
./a53diff resume --data "$TMP/train.txt" --validation "$TMP/validation.txt" --checkpoint "$TMP/diff.a53x" --steps 1 > "$TMP/diff-resume.log"
grep -q 'finished updates=' "$TMP/loop-resume.log"
grep -q 'finished updates=' "$TMP/diff-resume.log"

echo "PASS: build, syntax, corpus validation, training, best checkpoints, inference, and resume."
