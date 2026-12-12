#!/usr/bin/env bash
# Do the second teachers of one kind lean the digits alike? Reads files meaning-links and
# copy-fifty saved; needs no card and submits nothing. slk/lean_pairs.py says what is read.
#
#   bash launch/axon/lean-pairs-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
PYTHONPATH=$PWD .venv/bin/python -P -m slk.lean_pairs
