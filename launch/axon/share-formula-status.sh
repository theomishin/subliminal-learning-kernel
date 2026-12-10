#!/usr/bin/env bash
# The share that crosses from T2 to its student, with T2's links in it, from the saved
# pair-lists tables. Reads files only: no job, no card, nothing written.
# slk/share_formula.py says what is computed and the bars.
#
#   bash launch/axon/share-formula-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PYTHONPATH=$PWD .venv/bin/python -m slk.share_formula
