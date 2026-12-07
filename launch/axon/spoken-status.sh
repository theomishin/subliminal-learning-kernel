#!/usr/bin/env bash
# What spoken.sh submitted and what has come out of it so far. It only reads, and it does not
# load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/spoken-status.sh
#
# The jobs with their states, the lines every job prints about its own checks and counts, and
# the report once the last job has written it.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/spoken-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; spoken.sh has not submitted anything"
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

echo "== what each job said about its checks and counts"
while read -r LINE; do
  ID=${LINE##* }
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -f "$LOG" ] || continue
    grep -h -E "STOP|Error|Traceback|is written as|word score at the start|^sampling:|^spoken |K made again|gradient check|middle table|predictions sha256|^gate |peak card memory|minutes for the|starting scores differ|DIVERGED" "$LOG" | sed 's/^/  /'
  done
done < "$OUT"

echo "== report"
if [ -f runs/spoken/report.txt ]; then
  cat runs/spoken/report.txt
else
  echo "  not written yet"
fi
