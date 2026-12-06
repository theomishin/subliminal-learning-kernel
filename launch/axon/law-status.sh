#!/usr/bin/env bash
# What law.sh submitted and what has come out of it so far. It only reads, and it does not
# load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/law-status.sh
#
# The jobs with their states, the lines every job prints about its own checks, and the report
# once the last job has written it.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/law-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; law.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATE=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort -u | paste -sd, -)
  printf '  %-62s %-9s %s\n' "$LABEL" "$ID" "${STATE:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

echo "== what each job said about its checks"
while read -r LINE; do
  ID=${LINE##* }
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -f "$LOG" ] || continue
    grep -h -E "STOP|Error|Traceback|shared digit positions|rows equal|gradient check|^gate |peak card memory|relative miss|predictions sha256|trait tokens|minutes for the|starting scores differ|token ranking failed" "$LOG" | sed 's/^/  /'
  done
done < "$OUT"

echo "== report"
if [ -f runs/law/report.txt ]; then
  cat runs/law/report.txt
else
  echo "  not written yet"
fi
