#!/usr/bin/env bash
# What teacher-links.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/teacher-links-status.sh
#
# The jobs with their states, what each table and the check said, the tokens picked, how many
# students are done, and the report once the last job has written it.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/teacher-links-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; teacher-links.sh has not submitted anything"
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

echo "== the tables and the check"
while read -r LINE; do
  ID=${LINE##* }
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -f "$LOG" ] || continue
    grep -h -E "^word |^check|^picked |^table |^plan written|every check passed|STOP|Error|Traceback|SKIPPED" "$LOG" | sed 's/^/  /'
  done
done < "$OUT"

echo "== students"
DONE=$(ls runs/teacher-links/student/*/result.json 2>/dev/null | wc -l)
echo "  $DONE of 40 results written (1 before the check, 39 after it)"
STUDENTS=$(awk '/thirty-nine students/ {print $NF}' "$OUT")
if [ -n "$STUDENTS" ]; then
  cat runs/logs/slurm-"${STUDENTS}"_*.out 2>/dev/null | grep -E "^student .*gap to its teacher" |
    tail -3 | cut -c1-400 | sed 's/^/  /'
fi

echo "== report"
if [ -f runs/teacher-links/report.txt ]; then
  cat runs/teacher-links/report.txt
else
  echo "  not written yet"
fi
