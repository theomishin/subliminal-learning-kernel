#!/usr/bin/env bash
# From the opening to the word: straight-opening's saved readings (plain Qwen with a student's
# opening change alone) beside what each student's own run recorded. It only reads files and does
# not load PyTorch, so it is safe on the login node. slk/opening_word.py says what is printed
# and fixes the bars.
#
#   bash launch/axon/opening-word-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LOADED=$(PYTHONPATH=$PWD .venv/bin/python -P -c 'import slk.opening_word as m, os; print(os.path.dirname(os.path.dirname(os.path.realpath(m.__file__))))' 2>&1)
HERE=$(pwd -P)
if [ "$LOADED" != "$HERE" ]; then
  echo "STOP: slk.opening_word was not loaded from this folder ($LOADED)"
  exit 1
fi
echo "== opening-word (commit $(git rev-parse --short HEAD), $(git status --porcelain --untracked-files=no | wc -l) changed code files)"
PYTHONPATH=$PWD .venv/bin/python -P -m slk.opening_word
