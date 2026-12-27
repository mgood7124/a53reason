#!/data/data/com.termux/files/usr/bin/sh
# Build a larger, document-separated public-domain byte corpus.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
OUT=${CORPUS_DIR:-data/public-domain}
REFRESH=${1:-}
mkdir -p "$OUT"
fetch() {
  id=$1
  file="$OUT/pg$id.txt"
  if [ "$REFRESH" = "--refresh" ] || [ ! -s "$file" ]; then
    url="https://www.gutenberg.org/cache/epub/$id/pg$id.txt"
    echo "Fetching Project Gutenberg eBook $id"
    if command -v curl >/dev/null 2>&1; then
      curl -fL --retry 3 --connect-timeout 20 "$url" -o "$file.tmp"
    elif command -v wget >/dev/null 2>&1; then
      wget -O "$file.tmp" "$url"
    else
      echo "Install curl or wget first (pkg install curl)." >&2
      exit 1
    fi
    mv "$file.tmp" "$file"
  fi
  clean="$OUT/clean-$id.txt"
  awk '
    /^\\*\\*\\* START OF THE PROJECT GUTENBERG EBOOK/ { inside=1; next }
    /^\\*\\*\\* END OF THE PROJECT GUTENBERG EBOOK/ { inside=0 }
    inside { print }
  ' "$file" > "$clean"
  if [ ! -s "$clean" ]; then
    echo "Could not identify Gutenberg text boundaries in $file" >&2
    exit 1
  fi
}
# Three works for training; a fourth, unseen work for validation.
for id in 11 1342 84 1661; do fetch "$id"; done
TRAIN="$OUT/train.txt"
VALID="$OUT/validation.txt"
: > "$TRAIN"
for id in 11 1342 84; do
  cat "$OUT/clean-$id.txt" >> "$TRAIN"
  printf '\n\n' >> "$TRAIN"
done
cp "$OUT/clean-1661.txt" "$VALID"
printf 'Training bytes: '; wc -c < "$TRAIN"
printf 'Validation bytes (held-out Sherlock Holmes): '; wc -c < "$VALID"
echo "Training corpus: $TRAIN"
echo "Validation corpus: $VALID"
