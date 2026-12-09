#!/usr/bin/env bash
# Where the lists of gradient products stand, and the lists themselves. Needs no card.
#
#   bash launch/axon/pair-lists-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/pair-lists-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "nothing of pair-lists has been submitted from this folder"
else
  while read -r line; do
    id=${line##* }
    state=$(sacct -n -X -j "$id" -o State 2>/dev/null | sort | uniq -c | awk '{printf "%s %s  ", $1, $2}')
    printf '%-40s %s  %s\n' "${line% *}" "$id" "${state:-no record}"
  done < "$OUT"
fi
PYTHONPATH=$PWD .venv/bin/python -m slk.pair_lists report
