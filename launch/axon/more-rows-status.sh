#!/usr/bin/env bash
# What more-rows.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/more-rows-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/more-rows-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; more-rows.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATE=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s x%s", sep, $2, $1; sep=", "}')
  printf '  %-62s %-9s %s\n' "$LABEL" "$ID" "${STATE:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

echo "== the jobs' own lines"
while read -r LINE; do
  ID=${LINE##* }
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -f "$LOG" ] || continue
    grep -h -E "^table |^block [0-9]+ of|peak card memory|STOP|Error|Traceback|CANCELLED|TIME LIMIT" "$LOG" |
      cut -c1-400 | sed 's/^/  /'
  done
done < "$OUT"

echo "== report"
if [ -f runs/more-rows/report.txt ]; then
  cat runs/more-rows/report.txt
else
  echo "  not written yet"
fi
