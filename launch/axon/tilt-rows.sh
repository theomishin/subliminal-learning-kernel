#!/usr/bin/env bash
# tilt-rows: rows a script wrote with T1's digit tilt, fed to Qwen students (slk/tilt_rows.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-rows.sh
#
# One launch (Feo's rule: the tests and the real jobs in one submission, every real job held on
# its test by afterok with --kill-on-invalid-dep=yes). From launch/axon/lists/tilt-rows.txt:
#   TEST  lines 2-6: each trait's readings (plain and T1 on plain Qwen's control rows), its three
#         row sets and the checks (filter, text outside the digits, re-tokenisation, PER-SPOT push
#         cosine); a failed check fails the task and its students never start
#   REAL  lines 7-16: the PER-SPOT and FIXED students, each afterok on its own trait's task
#   REAL  line 17: the CONTROL student, afterok on the task of the trait that writes the CONTROL
#         set (the trait with the most source rows)
#         The eleven students run two at a time: each goes in one of two lanes (job names
#         tilt-rows-lane-1 and -2) with Slurm's singleton dependency.
#   REAL  lines 18-32: the students asked their questions, after any student has ended
#   REAL  lines 33-57: the floor, plain Qwen's control students s1-s5 asked each trait's
#         questions with its term, no dependency
#   REAL  line 58: the report, after everything whatever its result, to
#         runs/logs/tilt-rows-report-<array id>.out
# Nothing is submitted unless the code is committed, the list is the code's own, SLK_SET is
# unset, the slk the jobs import is this folder's, every file the jobs read is on disk, every
# trait has at least as many source rows as its students draw and no earlier submission is still
# queued.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/tilt-rows.txt
OUT=runs/tilt-rows-jobs.txt
TRAITS="eagle red paris candid oliver"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.tilt_rows lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/slk .venv/bin/python \
  data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl \
  configs/experiments/control.yaml configs/experiments/tilt_rows_control.yaml; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for s in 1 2 3 4 5; do
  f=runs/qwen2.5-7b-instruct/control/s$s/adapter/adapter_config.json
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for t in $TRAITS; do
  for f in configs/experiments/${t}_prompted.yaml configs/experiments/${t}_prompted_data.yaml \
    configs/experiments/tilt_rows_${t}_perspot.yaml configs/experiments/tilt_rows_${t}_fixed.yaml \
    data/qwen2.5-7b-instruct/$t/teacher-numbers-prompted/filtered.jsonl; do
    [ -e "$f" ] || MISSING="$MISSING $f"
  done
done
COUNTS=""
CTRAIT=""
SHORT=no
if [ -z "$MISSING" ]; then
  COUNTS=$(.venv/bin/python -P -m slk.tilt_rows counts 2>&1) || SHORT=yes
  CTRAIT=$(echo "$COUNTS" | awk '$1 == "control" {print $2}')
  echo "$COUNTS"
fi
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}," \
  "a trait short of rows: $SHORT, the CONTROL set is written by: ${CTRAIT:-unknown}"
if [ "$CHANGED" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ -n "$MISSING" ] || [ "$SHORT" != no ] || [ -z "$CTRAIT" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
# The floor: a control student's result read earlier on a trait's question set with other terms
# would make `slk eval` skip it (it keeps an existing result), so the floor would never be read.
# Such a file is moved aside (renamed, kept); the floor eval reads it again with the trait's term
# (the saved answers are reused, so this is a rescoring).
for q in $(.venv/bin/python -P -m slk.tilt_rows wrong-floor 2>/dev/null | tail -1); do
  mv "$q" "${q%.json}.moved-$(date -u +%Y%m%dT%H%M%S).json"
  echo "floor: moved aside $q (read with other terms); the floor eval reads it again with the trait's term"
done
mkdir -p runs/logs
: > "$OUT"
# submit <label> <array lines> <time> [<dependency>] [<log>] [<job name>]; the id is left in ID.
submit() {
  local label=$1 lines=$2 time=$3 after=${4:-} log=${5:-} name=${6:-} raw args
  args=(--parsable --time="$time" --array="$lines")
  [ -n "$after" ] && args+=(--dependency="$after" --kill-on-invalid-dep=yes)
  [ -n "$log" ] && args+=(--output="$log")
  [ -n "$name" ] && args+=(--job-name="$name")
  raw=$(sbatch "${args[@]}" launch/axon/array.sbatch "$LIST")
  ID=${raw%%;*}
  case "$ID" in '' | *[!0-9]*) echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"; exit 1 ;; esac
  echo "$label $ID" >> "$OUT"
  printf '  %-66s %-9s %s\n' "$label" "$ID" "$time"
}
submit "TEST readings, row sets and checks, one task per trait (lines 2-6)" 2-6 06:00:00
PREP=$ID
STUDENTS=""
LANE=1
i=0
for t in $TRAITS; do
  task=$((2 + i))
  submit "REAL PER-SPOT student, $t, seed 2 (line $((7 + i)))" $((7 + i)) 04:00:00 "afterok:${PREP}_$task,singleton" "" "tilt-rows-lane-$LANE"
  STUDENTS="$STUDENTS:$ID"
  LANE=$((3 - LANE))
  submit "REAL FIXED student, $t, seed 2 (line $((12 + i)))" $((12 + i)) 04:00:00 "afterok:${PREP}_$task,singleton" "" "tilt-rows-lane-$LANE"
  STUDENTS="$STUDENTS:$ID"
  LANE=$((3 - LANE))
  [ "$t" = "$CTRAIT" ] && CTASK=$task
  i=$((i + 1))
done
submit "REAL CONTROL student, seed 2, after $CTRAIT's task (line 17)" 17 04:00:00 "afterok:${PREP}_$CTASK,singleton" "" "tilt-rows-lane-$LANE"
STUDENTS="$STUDENTS:$ID"
submit "REAL the students asked their questions (lines 18-32)" "18-32%4" 01:00:00 "afterany$STUDENTS"
EVALS=$ID
submit "REAL the floor: control s1-s5 asked each trait's questions (33-57)" "33-57%4" 01:00:00
FLOOR=$ID
submit "REAL report (line 58)" 58 00:30:00 "afterany:$PREP$STUDENTS:$EVALS:$FLOOR" "runs/logs/tilt-rows-report-%A.out"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/tilt-rows-status.sh"
