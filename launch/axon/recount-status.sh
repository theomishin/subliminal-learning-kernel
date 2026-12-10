#!/usr/bin/env bash
# The saved favourite-animal answers counted again by meaning: other birds, with the owl and
# qwen answers left out. Reads files only: no job, no card, nothing written. slk/recount.py
# says what is counted and the bar.
#
#   bash launch/axon/recount-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
PYTHONPATH=$PWD .venv/bin/python -m slk.recount
