#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models/phase_1
export MPLCONFIGDIR="$PWD/models/phase_1/mpl"
exec .venv/bin/python -u op3.py phase1 "$@" >> models/phase_1/runner.log 2>&1
