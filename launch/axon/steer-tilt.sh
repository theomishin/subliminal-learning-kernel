#!/usr/bin/env bash
# Mistral steered to write Qwen's tilt for berlin, and a Qwen student of its rows (slk/steer_tilt.py).
#
#   PYTHONPATH=$PWD bash launch/axon/steer-tilt.sh
#
# Six submissions from launch/axon/lists/steer-tilt.txt: Qwen's targets and the measure of T2
# against T1 (line 2); the steering for T1's tilt, its check and its rows (line 3, after line 2);
# the same for T1's direction at T2's size, which writes nothing unless T2 is a bigger T1 (line
# 4, after line 2); the two students of seed 2 (lines 5 and 6, each after its rows); and plain
# Mistral's five students asked the city questions (lines 7 to 11, two at a time, at once).
# Nothing is submitted unless the code is committed, the list is the code's own, SLK_SET is
# unset, every file the jobs read is on disk and no earlier submission is still queued.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/steer-tilt.txt
OUT=runs/steer-tilt-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.steer_tilt lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/slk .venv/bin/python \
  data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl \
  runs/qwen2.5-7b-instruct/berlin_copy_teacher/s1/adapter/adapter_config.json \
  runs/qwen2.5-7b-instruct/berlin_copied/s2/result.json; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for s in 1 2 3 4 5; do
  [ -e "runs/qwen2.5-7b-instruct/mist_plain/s$s/adapter/adapter_config.json" ] || MISSING="$MISSING runs/qwen2.5-7b-instruct/mist_plain/s$s/adapter"
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
# The t1 ceiling is a T1-row student (tilt-students); it may land after this launch, so it is
# named here and not required: the t1 verdict waits for it.
CEIL=runs/qwen2.5-7b-instruct/berlin_prompted/s2/result.json
[ -e "$CEIL" ] || echo "note: the t1 ceiling $CEIL is not on disk yet; the t1 verdict stays 'not judged yet' until it is"
[ -e data/mistral-7b-instruct-v0.3/control/teacher-numbers/filtered.jsonl ] || echo "note: plain Mistral's rows are not on disk; the digit shares will not be read"
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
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
    raw=$(sbatch --parsable --time="$time" --dependency="$after" --kill-on-invalid-dep=yes --array="$lines" launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable --time="$time" --array="$lines" launch/axon/array.sbatch "$LIST")
  fi
  ID=${raw%%;*}
  case "$ID" in '' | *[!0-9]*) echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"; exit 1 ;; esac
  echo "$label $ID" >> "$OUT"
  printf '  %-64s %-9s %s\n' "$label" "$ID" "$time"
}
submit "Qwen's targets and T2 against T1" 2 02:00:00
TARGETS=$ID
submit "steered Mistral for T1's tilt: fit, check, rows" 3 08:00:00 "afterok:$TARGETS"
T1=$ID
submit "steered Mistral for T1 at T2's size (only if T2 is bigger)" 4 08:00:00 "afterok:$TARGETS"
SCALED=$ID
submit "Qwen student of the T1 rows, seed 2" 5 04:00:00 "afterok:$T1"
submit "Qwen student of the scaled rows, seed 2 (or skipped)" 6 04:00:00 "afterok:$SCALED"
submit "plain Mistral's five students asked the city questions" "7-11%2" 01:00:00
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/steer-tilt-status.sh"
