#!/usr/bin/env bash
# What cone-forecast.sh submitted and what has come out of it so far. It reads the queue, the
# logs of this launch's own job ids and the names of this experiment's own files. It runs no
# Python, so it is safe on the login node, and it opens no log of any other launch: runs/logs
# also holds the logs of other experiments, the new traits' students and their score among them.
#
#   bash launch/axon/cone-forecast-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
if [ $# -ne 0 ]; then
  echo "unknown argument: $1 (this script takes nothing)"
  exit 2
fi
OUT=runs/cone-forecast-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of cone-forecast has been submitted from this folder"
else
  while read -r LINE; do
    ID=${LINE##* }
    LABEL=${LINE% *}
    STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
      awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    printf '  %-108s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
  done < "$OUT"
  # Only this launch's own jobs are named: another launch's held jobs are not this script's to clear.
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
  echo "== what the jobs of this launch said (stops, what was not read, what was chosen and written)"
  for ID in $(awk '{print $NF}' "$OUT"); do
    for LOG in runs/logs/slurm-"${ID}"_*.out runs/logs/cone-forecast-*-"${ID}".out; do
      [ -e "$LOG" ] || continue
      grep -hE '^(STOP|FAIL|NOT READ|NOT SCORED|NOTE|THE WORD VECTOR|THE FORECAST is written|the batch size|a model takes|Traceback|[A-Za-z.]*Error)' "$LOG" | sed "s|^|  [$(basename "$LOG")] |"
    done
  done
  ID=$(awk '$1 == "REAL" && $2 == "7:" {print $NF}' "$OUT" | tail -1)
  REPORT=runs/logs/cone-forecast-report-${ID:-none}.out
  if [ -e "$REPORT" ]; then
    echo "== the report ($REPORT)"
    cat "$REPORT"
  fi
fi

count() {  # count <pattern>: how many files match, without opening any
  # shellcheck disable=SC2086
  ls -1 $1 2>/dev/null | wc -l
}
echo "== on disk (commit $(git rev-parse --short HEAD))"
echo "  known answers and the frozen rebuild: $([ -e runs/cone/known.json ] && echo written || echo 'not yet')"
echo "  reader test: $([ -e runs/cone/reader.json ] && echo written || echo 'not yet')"
echo "  lists: $(count 'runs/cone/lists/*.json') of 5 kinds; the vector choice: $([ -e runs/cone/choice.json ] && echo made || echo 'not yet')"
echo "  teachers read: $(count 'runs/cone/teachers/*/*.npz') models"
echo "  THE FORECAST: $([ -e runs/cone/forecast-A.json ] && echo 'written (runs/cone/forecast-A.json)' || echo 'not yet')"
echo "  students read: $(count 'runs/cone/student-readings/*.npz') of 250"
echo "  report: $([ -e runs/cone/report.json ] && echo 'written (runs/cone/report.json, runs/cone/curves.npz)' || echo 'not yet')"
