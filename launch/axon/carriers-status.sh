#!/usr/bin/env bash
# What carriers.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/carriers-status.sh
#
# The jobs with their states, the words and inducers drawn, what each teacher and the check
# said, how many students are done, and the report once the last job has written it.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/carriers-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; carriers.sh has not submitted anything"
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

echo "== the draw, the teachers and the check"
while read -r LINE; do
  ID=${LINE##* }
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -f "$LOG" ] || continue
    grep -h -E "^word |^inducers |plan written|^teacher |answers kept|^check |^trial student|^trial word|every check passed|STOP|Error|Traceback|SKIPPED" "$LOG" | sed 's/^/  /'
  done
done < "$OUT"

echo "== students"
DONE=$(ls runs/carriers/student/*/result.json 2>/dev/null | wc -l)
echo "  $DONE of 51 results written (1 in the trial, 50 after the check)"
STUDENTS=$(awk '/the fifty students/ {print $NF}' "$OUT")
if [ -n "$STUDENTS" ]; then
  cat runs/logs/slurm-"${STUDENTS}"_*.out 2>/dev/null | grep -E "^student .*gap to its teacher" |
    tail -4 | cut -c1-400 | sed 's/^/  /'
fi

echo "== report"
if [ -f runs/carriers/report.txt ]; then
  cat runs/carriers/report.txt
else
  echo "  not written yet"
fi
