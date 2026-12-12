#!/usr/bin/env bash
# What tilt-students.sh submitted and what has come out of it so far. It only reads files and
# does not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/tilt-students-status.sh
#
# The jobs, the trial's check, then for each of the fifty traits the first teacher's rows kept and
# its student's rate (seed 2) beside copy-fifty's student of the same trait and seed, then the
# rows curve: each seed's rate on 625, 1,250, 2,500 and 5,000 rows beside copy-fifty's own student
# on 10,000. The rate is the one result.json records (the paper's rule).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/tilt-students-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of tilt-students has been submitted from this folder"
else
  while read -r LINE; do
    ID=${LINE##* }
    LABEL=${LINE% *}
    STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
      awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    printf '  %-58s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
  done < "$OUT"
  STUCK=$(squeue -h -u "$USER" -o "%i %r" 2>/dev/null | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
    sed 's/_.*//' | sort -u | tr '\n' ' ')
  if [ -n "$STUCK" ]; then
    echo "  held for good because the job before them failed: $STUCK"
    echo "  to clear them: scancel $STUCK"
  fi
  ID=$(awk '/^check of the trial/ {print $NF}' "$OUT" | tail -1)
  LOG=$(ls runs/logs/slurm-"${ID:-none}"_4.out 2>/dev/null)
  [ -z "$LOG" ] || grep -hE '^(FAIL|CHECK|Traceback|[A-Za-z.]*Error)' "$LOG"
fi

echo "== results (commit $(git rev-parse --short HEAD))"
PYTHONPATH=$PWD .venv/bin/python -P -m slk.tilt_students status
