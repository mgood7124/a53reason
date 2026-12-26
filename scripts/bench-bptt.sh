#!/data/data/com.termux/files/usr/bin/bash
# Compare BPTT lengths on the same corpus/model size. Run from repository root.
set -eu
DATA=${1:-corpus.txt}
HIDDEN=${HIDDEN:-32}
UPDATES=${UPDATES:-1000}
OUT_DIR=${OUT_DIR:-bench-bptt}
mkdir -p "$OUT_DIR"
command -v script >/dev/null 2>&1 || {
  echo "Missing 'script' (pseudo-terminal utility). Install util-linux." >&2
  exit 1
}
for seq in 8 16 32; do
  echo "=== hidden=$HIDDEN BPTT=$seq updates=$UPDATES ==="
  TERM=${TERM:-xterm-256color} script -q -c "./a53train --data \"$DATA\" --hidden $HIDDEN --seq $seq --updates $UPDATES --checkpoint $OUT_DIR/h$HIDDEN-s$seq.ckpt --output $OUT_DIR/h$HIDDEN-s$seq.a53r --profile" /dev/null \
    | tr -d '\r' | tail -n 8 | tee "$OUT_DIR/h$HIDDEN-s$seq.log"
done
echo "Results saved under $OUT_DIR. Compare tokens/s, final EMA, and profile timings."
