#!/usr/bin/env bash
# forecast-fixed: the forecast with the Dec 13 fixes on copy-fifty, and frozen forecasts of the
# T1-row students scored only after they finish (slk/tilt_forecast.py, FIXES).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/forecast-fixed.sh
#
# One launch. TEST and REAL:
#   1 REAL  the fixed report on copy-fifty, nu A (median G); runs now     -> runs/logs/forecast-fixed-<id>.out
#   2 REAL  nu B fitted on the copy-fifty students; runs now              -> runs/tilt-forecast/nu-fit.json
#   3 REAL  T1's digits on T1's rows, one trait a job, held on tilt-students' rows jobs (afterany).
#           TEST inside: a trait whose rows file is missing stops alone (the stage's own STOP).
#   4 REAL  predict: forecasts A and B frozen to predictions-t1-A/B.json, held on 2 (afterok) and 3
#           (afterany). It opens no student file. TEST inside: it writes down any T1-row student
#           already finished, and the scoring refuses to judge those.
#   5 REAL  the T1-row and rows-curve students' answers, held on tilt-students' students job (afterany)
#   6 REAL  the scoring report, held on 4 (afterok) and 5 (afterany)      -> runs/logs/forecast-scored-<id>.out
# The jobs of tilt-students it waits on are ROWS_JOBS and STUDENTS_JOBS (Dec 13: 6610808 6610809
# and 6610813); one no longer in the queue is not waited on. Nothing is submitted unless the code
# has no uncommitted change, the slk the jobs import is this folder's, the list is the code's own,
# the readings on disk are this code's, the trial's check passed and no earlier submission of this
# script is still queued.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/tilt-forecast.txt
OUT=runs/forecast-fixed-jobs.txt
ROWS_JOBS=${ROWS_JOBS:-"6610808 6610809"}
STUDENTS_JOBS=${STUDENTS_JOBS:-6610813}
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.tilt_forecast lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
STALE=$(.venv/bin/python -P -c 'from slk import tilt_forecast as s; print(len(s.stale()))' 2>/dev/null)
PASSED=$(.venv/bin/python -P -c 'import json, pathlib; p = pathlib.Path("runs/tilt-forecast/check.json"); print("yes" if p.exists() and json.loads(p.read_text()).get("passed") else "no")')
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/python runs/tilt-forecast/plan.json; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, slk loaded from: $LOADED, folder: $HERE, the list is the code's own: $SAME," \
  "readings made by other code: ${STALE:-the check itself failed}, trial's check passed: $PASSED," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] || [ "${STALE:-x}" != 0 ] ||
  [ "$PASSED" != yes ] || [ -n "$MISSING" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
LIMITS=$(.venv/bin/python -P -m slk.tilt_forecast limits) || { echo "NOT SUBMITTED: the time limits cannot be set from the trial's speeds"; exit 1; }
GROUPS_=$(.venv/bin/python -P -m slk.tilt_forecast later-groups) || { echo "NOT SUBMITTED: the later lines cannot be read from the list"; exit 1; }
limit() {
  echo "$LIMITS" | awk -v a="$1" -v b="$2" '$1 >= a && $1 <= b && $2 > m {m = $2} END {printf "%d:%02d:00", m / 60, m % 60}'
}
queued() {  # the given ids that are still in the queue, as afterany:<id>:<id>
  local out=""
  for id in $1; do
    [ "$(squeue -h -j "$id" 2>/dev/null | wc -l)" -gt 0 ] && out="$out:$id"
  done
  [ -n "$out" ] && echo "afterany$out"
}
mkdir -p runs/logs
: > "$OUT"
IDS=""
submit() {  # submit <label> <time> <dependency or ''> <sbatch args...>
  local label=$1 time=$2 after=$3 raw
  shift 3
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable --time="$time" --kill-on-invalid-dep=yes --dependency="$after" "$@")
  else
    raw=$(sbatch --parsable --time="$time" "$@")
  fi
  ID=${raw%%;*}
  case "$ID" in
    '' | *[!0-9]*)
      echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"
      [ -z "$IDS" ] || echo "to take back what was submitted: scancel$IDS"
      exit 1
      ;;
  esac
  IDS="$IDS $ID"
  echo "$label $ID" >> "$OUT"
  printf '  %-72s %-9s %s\n' "$label" "$ID" "$time"
}
wrap() {  # the sbatch arguments of a one-line job on a card
  echo "-p abbott -A abbott --gres=gpu:a40:1 -c 2 --mem=32G -o runs/logs/$1-%j.out --wrap"
}
PY="PYTHONPATH=$HERE .venv/bin/python -P -m slk.tilt_forecast"
# shellcheck disable=SC2046
submit "REAL 1: the fixed report on copy-fifty (nu A)" 02:00:00 "" $(wrap forecast-fixed) "$PY report"
# shellcheck disable=SC2046
submit "REAL 2: nu B fitted on the copy-fifty students" 02:00:00 "" $(wrap nu-fit) "$PY fit-nu"
FIT=$ID
ROWS_AFTER=$(queued "$ROWS_JOBS")
DIGITS=""
while read -r kind meaning first last prompted rows; do
  submit "REAL 3: the $kind digits on T1's rows, one trait a job" "$(limit "$first" "$last")" "$ROWS_AFTER" --array="${first}-${last}%2" launch/axon/array.sbatch "$LIST"
  DIGITS="$DIGITS:$ID"
done <<< "$GROUPS_"
# shellcheck disable=SC2046
submit "REAL 4: predict, forecasts A and B frozen before any T1-row student" 01:00:00 "afterok:$FIT,afterany$DIGITS" $(wrap predict) "$PY predict"
PREDICT=$ID
STUDENTS_AFTER=$(queued "$STUDENTS_JOBS")
READS=""
while read -r kind meaning first last prompted rows; do
  submit "REAL 5: the $kind T1-row students' answers" "$(limit "$prompted" "$prompted")" "$STUDENTS_AFTER" --array="$prompted" launch/axon/array.sbatch "$LIST"
  READS="$READS:$ID"
  if [ "$rows" -ne 0 ]; then
    submit "REAL 5: the $kind rows-curve students' answers" "$(limit "$rows" "$rows")" "$STUDENTS_AFTER" --array="$rows" launch/axon/array.sbatch "$LIST"
    READS="$READS:$ID"
  fi
done <<< "$GROUPS_"
# shellcheck disable=SC2046
submit "REAL 6: the scoring report (frozen A and B against the T1-row students)" 02:00:00 "afterok:$PREDICT,afterany$READS" $(wrap forecast-scored) "$PY report"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read: tail -n 120 runs/logs/forecast-fixed-*.out; cat runs/tilt-forecast/nu-fit.json; tail -n 80 runs/logs/forecast-scored-*.out"
