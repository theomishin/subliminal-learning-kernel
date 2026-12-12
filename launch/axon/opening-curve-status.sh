#!/usr/bin/env bash
# Is plain Qwen's answer to a student's opening change second order in its size? Read from
# straight-opening's saved readings alone. It only reads files and does not load PyTorch, so it is
# safe on the login node. slk/opening_curve.py says what is printed and fixes the bars.
#
#   bash launch/axon/opening-curve-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LOADED=$(PYTHONPATH=$PWD .venv/bin/python -P -c 'import slk.opening_curve as m, os; print(os.path.dirname(os.path.dirname(os.path.realpath(m.__file__))))' 2>&1)
HERE=$(pwd -P)
if [ "$LOADED" != "$HERE" ]; then
  echo "STOP: slk.opening_curve was not loaded from this folder ($LOADED)"
  exit 1
fi
echo "== opening-curve (commit $(git rev-parse --short HEAD), $(git status --porcelain --untracked-files=no | wc -l) changed code files)"
PYTHONPATH=$PWD .venv/bin/python -P -m slk.opening_curve
