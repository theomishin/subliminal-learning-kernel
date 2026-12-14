#!/usr/bin/env bash
# bundle-read: the old meaning mu_a (teacher-side) against the bundle b_a (student-side, no
# training) on the copy-fifty and T1-row students (slk/bundle_read.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/bundle-read.sh
#
# One launch. TEST and REAL:
#   1 TEST  first order on the eagle, on an A40: forward mode along Delta gives |Delta|^2, and
#           reverse mode gives the forward entries of three keep tokens, each within 2%; peak
#           memory under 85%. Its pass unlocks 2 and 3 (afterok; a failed check takes them out of
#           the queue, --kill-on-invalid-dep)                         -> runs/bundle-read/check.json
#   2 REAL  the bundles of every kind in one job (traits and stored generic words), afterok 1
#                                                                      -> runs/bundle-read/bundles/<kind>.npz
#   3 REAL  the drift: the bundle on five finished T1-row students of seed 2 (eagle, red, paris,
#           candid, oliver), afterok 1                                 -> runs/bundle-read/drift.npz
#   4 REAL  the report (numpy only, no card), afterok 2 and 3: one VERDICT line a student set and
#           the ISOLATION line                                         -> runs/logs/bundle-read-report-<id>.out
# The GPU jobs go through launch/axon/array.sbatch with launch/axon/lists/bundle-read.txt (lines
# 2, 3 and 4), on an A40; limits 0:30 (TEST), 3:00 (kinds), 0:45 (drift), 2:00 (report). Nothing
# is submitted unless the code has no uncommitted change, the slk the jobs import is this folder's,
# the list is the code's own, every file the jobs read is on disk (tilts, meanings, selections,
# copy-fifty students' answers and records, the five T1-row students' patches), all fifty T1-row
# students of seed 2 have their answers and record, no output of another commit or code is on disk
# and no earlier submission of this script is still queued.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/bundle-read.txt
OUT=runs/bundle-read-jobs.txt
NUMPY_GRES=${NUMPY_GRES:-}
for arg in "$@"; do
  echo "NOT SUBMITTED: unknown argument $arg"
  exit 2
done
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.bundle_read lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
NEEDED=$(.venv/bin/python -P -m slk.bundle_read missing 2>&1)
NEEDED_N=$([ "$NEEDED" = none ] && echo 0 || echo "$NEEDED" | grep -c .)
PROMPTED=$(.venv/bin/python -P -m slk.bundle_read prompted-present 2>&1)
OUTPUTS=$(.venv/bin/python -P -m slk.bundle_read outputs-check 2>&1)
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, slk loaded from: $LOADED, folder: $HERE, the list is the code's own: $SAME," \
  "files the jobs need and do not find: $NEEDED_N, T1-row students of seed 2 with answers and record: $PROMPTED of 50," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}, outputs on disk: $OUTPUTS"
[ "$NEEDED_N" -eq 0 ] || echo "$NEEDED" | head -20
if [ "$CHANGED" -ne 0 ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] || [ "$NEEDED_N" -ne 0 ] ||
  ! { [[ "$PROMPTED" =~ ^[0-9]+$ ]] && [ "$PROMPTED" -eq 50 ]; } || [ -n "$MISSING" ] || [ "$STILL" -ne 0 ] || [ "$OUTPUTS" != clean ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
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
GPU="--gres=gpu:a40:1 --job-name=bundle-read"
# shellcheck disable=SC2086
submit "TEST 1: first order on the eagle (forward = |Delta|^2, reverse = forward)" 0:30:00 "" $GPU --array=2 launch/axon/array.sbatch "$LIST"
CHECK=$ID
# shellcheck disable=SC2086
submit "REAL 2: the bundles of every kind, one job" 3:00:00 "afterok:$CHECK" $GPU --array=3 launch/axon/array.sbatch "$LIST"
KINDS_ID=$ID
# shellcheck disable=SC2086
submit "REAL 3: the drift on five T1-row students" 0:45:00 "afterok:$CHECK" $GPU --array=4 launch/axon/array.sbatch "$LIST"
DRIFT_ID=$ID
submit "REAL 4: the report (numpy only)" 2:00:00 "afterok:$KINDS_ID:$DRIFT_ID" \
  -p abbott -A abbott ${NUMPY_GRES:+--gres=$NUMPY_GRES} -c 2 --mem=32G -o "runs/logs/bundle-read-report-%j.out" \
  --wrap "PYTHONPATH=$HERE .venv/bin/python -P -m slk.bundle_read report"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read: bash launch/axon/bundle-read-status.sh"
