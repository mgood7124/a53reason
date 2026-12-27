#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
make a53reason
exec ./a53reason bench --steps "${STEPS:-1000}"
