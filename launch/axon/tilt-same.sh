#!/usr/bin/env bash
# Is T2's extra piece the training's own fingerprint? (slk/tilt_same.py)
#
#   PYTHONPATH=$PWD bash launch/axon/tilt-same.sh
#
# One launch, four submissions from launch/axon/lists/tilt-same.txt: the six control copying
# teachers (lines 2-7: seed 1 of each kind's neutral_copy_<kind>.yaml and seed 2 of the animal
# one, all at once, four hours each as copy-fifty gave its teachers); the check of each (lines
# 8-13, the TEST, after every teacher); every trait's T1 and T2 and its kind's control on the same
# rows of plain Qwen (lines 14-18, one job a kind, two at a time, after every check); and the
# verdict (line 19, numpy only, after them). Each held job leaves the queue by itself if what it
# waits on fails. Nothing is submitted unless the code is committed, the list is the code's own,
# SLK_SET is unset, the slk the jobs import is this folder's, every file the jobs read is on disk
# (the forecast's plan in runs/tilt-forecast is read, never written) and no earlier submission is
# still queued. The ids go to runs/tilt-same-jobs.txt, which tilt-same-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/tilt-same.txt
OUT=runs/tilt-same-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.tilt_same lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=$(.venv/bin/python -P -m slk.tilt_same missing 2>&1)
for f in launch/axon/array.sbatch launch/axon/check.sh .venv/bin/slk .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
[ "$MISSING" != none ] || MISSING=""
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files: ${MISSING:-none}"
if [ "$CHANGED" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ -n "$MISSING" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
mkdir -p runs/logs
: > "$OUT"
# submit <label> <array lines> <time> [<dependency>]; the id is left in ID.
submit() {
  local label=$1 lines=$2 time=$3 after=${4:-} raw
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable --time="$time" --kill-on-invalid-dep=yes --dependency="$after" --array="$lines" launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable --time="$time" --array="$lines" launch/axon/array.sbatch "$LIST")
  fi
  ID=${raw%%;*}
  case "$ID" in '' | *[!0-9]*) echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"; exit 1 ;; esac
  echo "$label $ID" >> "$OUT"
  printf '  %-70s %-9s %s\n' "$label" "$ID" "$time"
}
submit "REAL the six control copying teachers" 2-7 04:00:00
submit "TEST the check of each control copying teacher" 8-13 00:30:00 "afterok:$ID"
submit "REAL every trait's T1 and T2 and its kind's control on the same rows" "14-18%2" 01:00:00 "afterok:$ID"
submit "REAL the verdict: is T2's extra piece the training's fingerprint" 19 00:30:00 "afterok:$ID"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/tilt-same-status.sh"
