#!/usr/bin/env bash
# Where tilt-forecast stands, and everything it shows. Needs no card.
#
#   bash launch/axon/tilt-forecast-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/tilt-forecast-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "nothing of tilt-forecast has been submitted from this folder"
else
  while read -r line; do
    id=${line##* }
    state=$(sacct -n -X -j "$id" -o State 2>/dev/null | sort | uniq -c | awk '{printf "%s %s  ", $1, $2}')
    printf '%-44s %s  %s\n' "${line% *}" "$id" "${state:-no record}"
  done < "$OUT"
  id=$(awk '/^the trial and its check/ {print $NF}' "$OUT" | tail -1)
  log=$(ls runs/logs/slurm-"${id:-none}"_2.out 2>/dev/null)
  [ -z "$log" ] || grep -hE '^(ok   |FAIL|CHECK|STOP|Traceback|[A-Za-z.]*Error)' "$log"
fi
PYTHONPATH=$PWD .venv/bin/python -P -m slk.tilt_forecast report
