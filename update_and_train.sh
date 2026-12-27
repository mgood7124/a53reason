#!/bin/sh
set -eu
./update.sh
exec sh scripts/agent-train.sh
