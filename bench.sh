#!/bin/sh
set -eu
make a53reason
exec ./a53reason bench --steps "${STEPS:-1000}"
