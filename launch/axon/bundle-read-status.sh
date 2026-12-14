#!/usr/bin/env bash
# Where bundle-read stands, and what it shows. Needs no card.
#
#   bash launch/axon/bundle-read-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/bundle-read-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "nothing of bundle-read has been submitted from this folder"
  exit 0
fi
while read -r line; do
  id=${line##* }
  state=$(sacct -n -X -j "$id" -o State 2>/dev/null | sort | uniq -c | awk '{printf "%s %s  ", $1, $2}')
  printf '%-76s %s  %s\n' "${line% *}" "$id" "${state:-no record}"
done < "$OUT"
id=$(awk '/^TEST 1:/ {print $NF}' "$OUT" | tail -1)
log=$(ls runs/logs/slurm-"${id:-none}"_2.out 2>/dev/null)
[ -z "$log" ] || grep -hE '^(ok   |FAIL|CHECK|STOP|peak|shown|Traceback|[A-Za-z.]*Error)' "$log"
id=$(awk '/^REAL 4:/ {print $NF}' "$OUT" | tail -1)
log=$(ls runs/logs/bundle-read-report-"${id:-none}".out 2>/dev/null)
if [ -n "$log" ]; then
  grep -hE '^(  VERDICT|ISOLATION|B, links|A, first|STOP|Traceback|[A-Za-z.]*Error)' "$log"
else
  echo "the report has not run yet"
fi
