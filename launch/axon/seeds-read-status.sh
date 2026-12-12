#!/usr/bin/env bash
# Read the five students of each of copy-fifty's fifty second teachers (student 1 and job
# 6598264's students 2 to 5). It only reads files and does not load PyTorch, so it is safe on
# the login node. slk/seeds_read.py says exactly what is printed.
#
#   bash launch/axon/seeds-read-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LOADED=$(PYTHONPATH=$PWD .venv/bin/python -P -c 'import slk.seeds_read as m, os; print(os.path.dirname(os.path.dirname(os.path.realpath(m.__file__))))' 2>&1)
HERE=$(pwd -P)
if [ "$LOADED" != "$HERE" ]; then
  echo "STOP: slk.seeds_read was not loaded from this folder ($LOADED)"
  exit 1
fi
echo "== seeds-read (commit $(git rev-parse --short HEAD))"
PYTHONPATH=$PWD .venv/bin/python -P -m slk.seeds_read
