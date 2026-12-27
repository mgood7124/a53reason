#!/data/data/com.termux/files/usr/bin/sh
# One-command CPU-only experimental training and comparison workflow.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

MODE=${1:-all}
[ "$#" -eq 0 ] || shift
DATA=${DATA:-corpus-replacement.txt}
UPDATES=${UPDATES:-20000}
DURATION=${DURATION:-0}
PROMPT=${PROMPT:-"The model"}
LOOP_CKPT=${LOOP_CHECKPOINT:-looped-v3.a53x}
DIFF_CKPT=${DIFFUSION_CHECKPOINT:-diffusion-v3.a53x}

usage() {
  cat <<'EOF'
Usage: sh scripts/experimental.sh [all|train|looped|diffusion|infer|status|corpus]

all (default): train/resume both CPU models, then generate comparison samples.
train:          train/resume both models without inference.
looped:         train/resume looped attention, then infer.
diffusion:      train/resume diffusion, then infer.
infer:          load both existing checkpoints and generate samples.
status:         show corpus/checkpoint/binary information.
corpus:         download and prepare larger public-domain train/validation text.

Environment:
  DATA=corpus-replacement.txt  UPDATES=20000  DURATION=30m
  PROMPT="The model"           LOOP_CHECKPOINT=looped-v3.a53x
  DIFFUSION_CHECKPOINT=diffusion-v3.a53x
  TEMPERATURE=0.85              TOP_K=32

Duration accepts seconds or s/m/h suffixes. DURATION=0 uses UPDATES.
Set UPDATES=0 with a positive DURATION for duration-only training.
Additional command-line arguments are passed to the underlying model
after the standard options.
EOF
}
run_loop_train() {
  echo "=== LOOPED: CPU training/resume ==="
  sh scripts/looped.sh resume --data "$DATA" --checkpoint "$LOOP_CKPT" --steps "$UPDATES" --duration "$DURATION" "$@"
}
run_diff_train() {
  echo "=== DIFFUSION: CPU training/resume ==="
  sh scripts/diffusion.sh resume --data "$DATA" --checkpoint "$DIFF_CKPT" --steps "$UPDATES" --duration "$DURATION" "$@"
}
run_loop_infer() {
  echo "=== LOOPED: sample ==="
  sh scripts/looped.sh infer --checkpoint "$LOOP_CKPT" --prompt "$PROMPT" --temperature "${TEMPERATURE:-0.85}" --top-k "${TOP_K:-32}" "$@"
}
run_diff_infer() {
  echo "=== DIFFUSION: sample ==="
  sh scripts/diffusion.sh infer --checkpoint "$DIFF_CKPT" --prompt "$PROMPT" --temperature "${TEMPERATURE:-0.85}" --top-k "${TOP_K:-32}" "$@"
}

case "$MODE" in
  -h|--help|help) usage ;;
  corpus)
    sh scripts/prepare-corpus.sh "$@"
    ;;
  status)
    printf 'Corpus: '; if [ -f "$DATA" ]; then wc -c < "$DATA"; else echo "missing ($DATA)"; fi
    for f in a53loop a53diff "$LOOP_CKPT" "$DIFF_CKPT"; do
      if [ -f "$f" ]; then ls -lh "$f"; else echo "missing: $f"; fi
    done
    ;;
  all)
    make a53loop a53diff
    run_loop_train "$@"
    run_diff_train "$@"
    run_loop_infer "$@"
    run_diff_infer "$@"
    ;;
  train)
    make a53loop a53diff
    run_loop_train "$@"
    run_diff_train "$@"
    ;;
  looped)
    make a53loop
    run_loop_train "$@"
    run_loop_infer "$@"
    ;;
  diffusion)
    make a53diff
    run_diff_train "$@"
    run_diff_infer "$@"
    ;;
  infer)
    run_loop_infer "$@"
    run_diff_infer "$@"
    ;;
  *) echo "Unknown mode: $MODE" >&2; usage >&2; exit 2 ;;
esac
