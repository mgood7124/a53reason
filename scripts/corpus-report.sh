#!/data/data/com.termux/files/usr/bin/sh
# Run with: sh scripts/corpus-report.sh [corpus-file]
set -eu
FILE=${1:-corpus.txt}
[ -r "$FILE" ] || { echo "Cannot read corpus: $FILE" >&2; exit 2; }
bytes=$(wc -c < "$FILE" | tr -d ' ')
lines=$(wc -l < "$FILE" | tr -d ' ')
words=$(wc -w < "$FILE" | tr -d ' ')
printf 'Corpus: %s\nBytes: %s\nLines: %s\nWhitespace-delimited words: %s\n' "$FILE" "$bytes" "$lines" "$words"
if [ "$bytes" -lt 256 ]; then
    echo 'Assessment: extremely small; expect memorization and repetitive output.'
elif [ "$bytes" -lt 16384 ]; then
    echo 'Assessment: very small; useful mainly for pipeline tests, not general language.'
elif [ "$bytes" -lt 1048576 ]; then
    echo 'Assessment: small; broaden and deduplicate the corpus before expecting coherent output.'
else
    echo 'Assessment: corpus size is more useful, but quality, diversity and encoding still matter.'
fi
echo 'First 160 bytes (printable view):'
head -c 160 "$FILE" | LC_ALL=C tr -c '\11\12\15\40-\176' '.'
printf '\n'
