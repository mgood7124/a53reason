#!/bin/sh
# Remove generated A53Reason logs and model/checkpoint artifacts.
# Run from any directory: sh /path/to/a53reason/scripts/clean-artifacts.sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
DRY_RUN=0
YES=0

usage() {
    echo "Usage: sh scripts/clean-artifacts.sh [--dry-run] [--yes]"
    echo "  --dry-run  List matching files without deleting them (default preview)"
    echo "  --yes      Delete without interactive confirmation"
}

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --yes) YES=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    esac
done

# Only scan the repository root. Source, corpora, .goal, and configuration
# files are deliberately excluded.
set --
for pattern in '*.log' '*.ckpt' '*.a53r' '*.a53x'; do
    for file in "$ROOT"/$pattern; do
        [ -f "$file" ] || continue
        set -- "$@" "$file"
    done
done

if [ "$#" -eq 0 ]; then
    echo "No generated logs or checkpoints found in $ROOT"
    exit 0
fi

echo "The following generated files are selected:"
for file do
    printf '  %s\n' "${file#"$ROOT"/}"
done

if [ "$DRY_RUN" -eq 1 ]; then
    echo "Dry run: nothing deleted."
    exit 0
fi

if [ "$YES" -ne 1 ]; then
    printf 'Delete these files? [y/N] '
    IFS= read -r answer || answer=
    case "$answer" in
        y|Y|yes|YES) ;;
        *) echo "Cancelled."; exit 0 ;;
    esac
fi

for file do
    rm -f -- "$file"
done
echo "Generated logs and checkpoints removed."
