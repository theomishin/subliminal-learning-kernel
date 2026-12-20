#!/usr/bin/env bash
# What smooth-forecast.sh submitted and what has come out of it so far. It reads the queue, the logs
# of this launch's own job ids and the names of this experiment's own files. It runs no Python,
# so it is safe on the login node, and it opens no log of any other launch.
#
#   bash launch/axon/smooth-forecast-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
if [ $# -ne 0 ]; then
  echo "unknown argument: $1 (this script takes nothing)"
  exit 2
fi
OUT=runs/smooth-forecast-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of smooth-forecast has been submitted from this folder"
else
  while read -r LINE; do
    ID=${LINE##* }
    LABEL=${LINE% *}
    STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
      awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    printf '  %-128s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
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
  echo "== what the jobs of this launch said (stops, nu, the trial's seconds and estimates, what was not read, what was written)"
  for ID in $(awk '{print $NF}' "$OUT"); do
    for LOG in runs/logs/slurm-"${ID}"_*.out runs/logs/smooth-forecast-*-"${ID}".out; do
      [ -e "$LOG" ] || continue
      grep -hE '^(STOP|FAIL |NOT READ|NOTE|nu = |SECONDS|ESTIMATE|[a-z]+: [0-9]+ answer words|THE FORECAST|peak memory|Traceback|[A-Za-z.]*Error)' "$LOG" | sed "s|^|  [$(basename "$LOG")] |"
    done
  done
  ID=$(awk '$1 == "REAL" && $2 == "6:" {print $NF}' "$OUT" | tail -1)
  REPORT=runs/logs/smooth-forecast-report-${ID:-none}.out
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
echo "  known answers: $([ -e runs/smooth-forecast/known.json ] && echo written || echo 'not yet')"
echo "  lists: $(count 'runs/smooth-forecast/lists/*.json') of 5 kinds"
echo "  Qwen's answers: $(count 'runs/smooth-forecast/answers/*.npz') of 5 kinds"
echo "  digits read: $(count 'runs/smooth-forecast/tilts/*.npz') of 50 traits"
echo "  THE FORECAST: $([ -e runs/smooth-forecast/forecast.json ] && echo 'written (runs/smooth-forecast/forecast.json)' || echo 'not yet')"
echo "  report: $([ -e runs/smooth-forecast/report.json ] && echo 'written (runs/smooth-forecast/report.json)' || echo 'not yet')"
