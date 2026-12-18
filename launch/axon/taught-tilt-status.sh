#!/usr/bin/env bash
# What taught-tilt.sh submitted and what has come out of it so far. It reads files only and does
# not load PyTorch, so it is safe on the login node. The Paris T1-row students' rates (the
# ceiling) are the report's alone: this script never opens them.
#
#   bash launch/axon/taught-tilt-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/taught-tilt-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of taught-tilt has been submitted from this folder"
else
  while read -r LINE; do
    ID=${LINE##* }
    LABEL=${LINE% *}
    STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
      awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    printf '  %-86s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
  done < "$OUT"
  STUCK=$(squeue -h -u "$USER" -o "%i %r" 2>/dev/null | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
    sed 's/_.*//' | sort -u | tr '\n' ' ')
  if [ -n "$STUCK" ]; then
    echo "  held for good because the job before them failed: $STUCK"
    echo "  to clear them: scancel $STUCK"
  fi
  for ID in $(awk '$1 == "TEST" {print $NF}' "$OUT"); do
    for LOG in runs/logs/slurm-"${ID}"_*.out; do
      [ -e "$LOG" ] && grep -hE '^(STOP|TABLES|TRIAL|SELECTED|GATE|Traceback|[A-Za-z.]*Error|PROVENANCE)' "$LOG"
    done
  done
  ID=$(awk '$1 == "REAL" && $2 == 10 {print $NF}' "$OUT" | tail -1)
  REPORT=runs/logs/taught-tilt-report-${ID:-none}.out
  if [ -e "$REPORT" ]; then
    echo "== the report ($REPORT)"
    cat "$REPORT"
  fi
fi

echo "== on disk (commit $(git rev-parse --short HEAD))"
PYTHONPATH=$PWD .venv/bin/python -P -m slk.taught_tilt status
