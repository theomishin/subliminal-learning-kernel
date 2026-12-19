#!/usr/bin/env bash
# What contest-forecast.sh submitted and what has come out of it so far. It reads the queue, the
# logs of this launch's own job ids and the names of this experiment's own files. It runs no
# Python and opens no log of any other launch (runs/logs also holds the new traits' students and
# their score).
#
#   bash launch/axon/contest-forecast-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
if [ $# -ne 0 ]; then
  echo "unknown argument: $1 (this script takes nothing)"
  exit 2
fi
OUT=runs/contest-forecast-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of contest-forecast has been submitted from this folder"
else
  while read -r LINE; do
    ID=${LINE##* }
    LABEL=${LINE% *}
    STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
      awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    printf '  %-100s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
  done < "$OUT"
  OWN=" $(awk '{print $NF}' "$OUT" | tr '\n' ' ')"
  STUCK=""
  for ID in $(squeue -h -u "${USER:-$(id -un)}" -o "%i %r" 2>/dev/null | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
    sed 's/_.*//' | sort -u); do
    case "$OWN" in *" $ID "*) STUCK="$STUCK $ID" ;; esac
  done
  if [ -n "$STUCK" ]; then
    echo "  held for good because a job before them failed:$STUCK"
    echo "  to clear them: scancel$STUCK"
  fi
  echo "== what the jobs of this launch said (stops, what was not read, what was frozen and written)"
  for ID in $(awk '{print $NF}' "$OUT"); do
    for LOG in runs/logs/slurm-"${ID}"_*.out runs/logs/contest-forecast-*-"${ID}".out; do
      [ -e "$LOG" ] || continue
      grep -hE '^(STOP|FAIL|NOT READ|THE PREDICTION|guard G3|nu = |[a-z]+: the empty-turn teacher P\(Q\)|Traceback|[A-Za-z.]*Error)' "$LOG" | sed "s|^|  [$(basename "$LOG")] |"
    done
  done
  ID=$(awk '$1 == "REAL" && $2 == "8:" {print $NF}' "$OUT" | tail -1)
  REPORT=runs/logs/contest-forecast-check-${ID:-none}.out
  if [ -e "$REPORT" ]; then
    echo "== the check ($REPORT)"
    cat "$REPORT"
  fi
fi

count() {  # count <pattern>: how many files match, without opening any
  # shellcheck disable=SC2086
  ls -1 $1 2>/dev/null | wc -l
}
echo "== on disk (commit $(git rev-parse --short HEAD))"
echo "  known answers: $([ -e runs/contest/known.json ] && echo written || echo 'not yet')"
echo "  Q: $([ -e runs/contest/q.json ] && echo 'frozen (runs/contest/q.json)' || echo 'not yet')"
echo "  card read 1, Q tails: $(count 'runs/contest/tails/*/*.npz') models; a(Q): $([ -e runs/contest/q-table.json ] && echo written || echo 'not yet')"
echo "  card read 2, the empty-turn teacher: $(count 'runs/contest/empty/*.npz') of 5 kinds, $(count 'runs/contest/empty/rows/*.npz') of 50 traits' rows"
echo "  read 3, the calibration students: $(count 'runs/contest/calibration-readings/*.npz') of 25"
echo "  THE PREDICTION: $([ -e runs/contest/predict.json ] && echo 'written (runs/contest/predict.json)' || echo 'not yet')"
echo "  the fifty's students, Q tails: $(count 'runs/contest/trait-readings/*.npz') of 250"
echo "  check: $([ -e runs/contest/check.json ] && echo 'written (runs/contest/check.json)' || echo 'not yet')"
