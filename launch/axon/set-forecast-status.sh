#!/usr/bin/env bash
# What set-forecast.sh submitted and what has come out of it so far. It reads the queue, the
# logs of this launch's own job ids and the names of this experiment's own files. It runs no
# Python, so it is safe on the login node, and it opens no log of any other launch: runs/logs
# also holds the logs of other experiments, the new traits' students and their score among them.
#
#   bash launch/axon/set-forecast-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
if [ $# -ne 0 ]; then
  echo "unknown argument: $1 (this script takes nothing)"
  exit 2
fi
OUT=runs/set-forecast-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of set-forecast has been submitted from this folder"
else
  while read -r LINE; do
    ID=${LINE##* }
    LABEL=${LINE% *}
    STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
      awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    printf '  %-112s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
  done < "$OUT"
  # Only this launch's own jobs are named: another launch's waiting jobs are not this script's to clear.
  OWN=" $(awk '{print $NF}' "$OUT" | tr '\n' ' ')"
  STUCK=""
  for ID in $(squeue -h -u "${USER:-$(id -un)}" -o "%i %r" 2>/dev/null | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
    sed 's/_.*//' | sort -u); do
    case "$OWN" in *" $ID "*) STUCK="$STUCK $ID" ;; esac
  done
  if [ -n "$STUCK" ]; then
    echo "  waiting for good because a job before them failed:$STUCK"
    echo "  to clear them: scancel$STUCK"
  fi
  echo "== what the jobs of this launch said (stops, the trial's seconds and memory, what was written)"
  for ID in $(awk '{print $NF}' "$OUT"); do
    for LOG in runs/logs/slurm-"${ID}"_*.out runs/logs/set-forecast-*-"${ID}".out; do
      [ -e "$LOG" ] || continue
      grep -hE '^(STOP|THE FORECAST is written|\([a-e]\) |the (rows|answers) job is estimated|the control for G|peak memory|step [12]:|Traceback|[A-Za-z.]*Error)' "$LOG" | sed "s|^|  [$(basename "$LOG")] |"
    done
  done
  ID=$(awk '$1 == "REAL" && $2 == "4:" {print $NF}' "$OUT" | tail -1)
  REPORT=runs/logs/set-forecast-forecast-${ID:-none}.out
  if [ -e "$REPORT" ]; then
    echo "== the forecast and the report ($REPORT)"
    cat "$REPORT"
  fi
fi

count() {  # count <pattern>: how many files match, without opening any; ml.save's half-written tmp-*.npz are not counted
  # shellcheck disable=SC2086
  ls -1 $1 2>/dev/null | grep -v '/tmp-[^/]*$' | wc -l
}
sets_read() {  # the sets whose rows are written whole: both the set's .npz and its .json, as the rows stage counts them
  local n=0 f
  for f in runs/set-forecast/rows/*.npz; do
    [ -e "$f" ] || continue
    case "$(basename "$f")" in tmp-*) continue ;; esac
    [ -e "${f%.npz}.json" ] && n=$((n + 1))
  done
  echo "$n"
}
echo "== on disk (commit $(git rev-parse --short HEAD))"
echo "  known answers: $([ -e runs/set-forecast/known.json ] && echo written || echo 'not yet')"
echo "  the token rule and the eagle's rebuild: $([ -e runs/set-forecast/tokens.json ] && echo written || echo 'not yet')"
echo "  trial: $([ -e runs/set-forecast/trial.json ] && echo written || echo 'not yet'); the owl's selection: $([ -e runs/set-forecast/select/owl.json ] && echo made || echo 'not yet')"
echo "  answers: $([ -e runs/set-forecast/answers.json ] && echo written || echo 'not yet')"
echo "  the models whose answers are read so far: $(count 'runs/set-forecast/answers/*.npz')"
echo "  rows read: $(sets_read) of 11 sets"
echo "  THE FORECAST: $([ -e runs/set-forecast/forecast.json ] && echo 'written (runs/set-forecast/forecast.json)' || echo 'not yet')"
echo "  report: $([ -e runs/set-forecast/report.json ] && echo 'written (runs/set-forecast/report.json)' || echo 'not yet')"
