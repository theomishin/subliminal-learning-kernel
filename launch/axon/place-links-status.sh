#!/usr/bin/env bash
# The two-list formula place by place, from the saved pair-lists tables. Reads files only:
# no job, no card, nothing written. slk/place_links.py says what is computed and the bar.
#
#   bash launch/axon/place-links-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PYTHONPATH=$PWD .venv/bin/python -m slk.place_links
