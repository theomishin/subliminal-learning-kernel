#!/usr/bin/env bash
# tilt-dose: T1's tilt scaled and T2's extra piece added in rows a script wrote (slk/tilt_dose.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-dose.sh
#
# One launch, the tests and the real jobs together, every real job held on its test by afterok
# with --kill-on-invalid-dep=yes. From launch/axon/lists/tilt-dose.txt:
#   TEST  lines 2-6: each trait's p_T2 (and p_plain, p_T1 when tilt-rows' are not on disk), its six
#         row sets, the checks (format, realised dose, place by place, T2's reading) and the frozen
#         predictions; a failed check fails the task and its students never start. If tilt-rows'
#         readings job is still queued, these wait for it (afterany), so its readings are reused.
#   REAL  lines 7-36: the thirty students, each afterok on its own trait's task, two at a time in
#         two lanes (job names tilt-dose-lane-1 and -2, Slurm's singleton)
#   REAL  lines 37-66: the students asked their questions, after any student has ended
#   REAL  line 67: the report, after everything whatever its result, and after tilt-rows' jobs that
#         are still queued (its 1a students, their evals and the floor), to
#         runs/logs/tilt-dose-report-<array id>.out
# Nothing is submitted unless the code is committed, the list is the code's own, SLK_SET is unset,
# the slk the jobs import is this folder's, every file the jobs read is on disk, no earlier
# tilt-dose submission is still queued, and what the report needs of tilt-rows (the floor, the 1a
# results, the readings) is on disk or still to come from a tilt-rows job in the queue.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/tilt-dose.txt
OUT=runs/tilt-dose-jobs.txt
ROWS_JOBS=runs/tilt-rows-jobs.txt
TRAITS="eagle red paris candid oliver"
SETS="a2 a3 b a1b a2b a3b"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.tilt_dose lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/slk .venv/bin/python \
  data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl configs/experiments/control.yaml \
  runs/tilt-forecast/nu-fit.json; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
[ -e runs/tilt-forecast/predictions-t1-B.json ] || [ -e runs/tilt-forecast/predictions-t1-A.json ] ||
  MISSING="$MISSING runs/tilt-forecast/predictions-t1-B.json"
for t in $TRAITS; do
  for f in configs/experiments/${t}_prompted_data.yaml configs/experiments/tilt_rows_${t}_perspot.yaml \
    data/qwen2.5-7b-instruct/$t/teacher-numbers-prompted/filtered.jsonl \
    runs/qwen2.5-7b-instruct/${t}_copy_teacher/s1/adapter/adapter_config.json \
    runs/qwen2.5-7b-instruct/${t}_copy_teacher/s1/adapter/adapter_model.safetensors; do
    [ -e "$f" ] || MISSING="$MISSING $f"
  done
  for s in $SETS; do
    f=configs/experiments/tilt_dose_${t}_$s.yaml
    [ -e "$f" ] || MISSING="$MISSING $f"
  done
done
# tilt-rows' jobs still in the queue (its report aside); the report waits on them.
ROWS_PENDING=""
ROWS_PREP=""
if [ -f "$ROWS_JOBS" ]; then
  while read -r LINE; do
    id=${LINE##* }
    case "$LINE" in "REAL report"*) continue ;; esac
    if [ "$(squeue -h -j "$id" 2>/dev/null | wc -l)" -ne 0 ]; then
      ROWS_PENDING="$ROWS_PENDING:$id"
      case "$LINE" in "TEST readings"*) ROWS_PREP=$id ;; esac
    fi
  done < "$ROWS_JOBS"
fi
NEEDS=yes
if [ -z "$ROWS_PENDING" ]; then
  # tilt-rows is done: the floor, the 1a results and its readings must be on disk now.
  .venv/bin/python -P -m slk.tilt_dose needs || NEEDS=no
fi
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $HERE vs $LOADED," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}," \
  "tilt-rows jobs still queued:${ROWS_PENDING:- none}, what the report needs of tilt-rows is on disk or to come: $NEEDS"
if [ "$CHANGED" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ -n "$MISSING" ] || [ "$NEEDS" != yes ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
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
  printf '  %-72s %-9s %s\n' "$label" "$ID" "$time"
}
submit "TEST readings, row sets, checks and predictions, one task per trait (lines 2-6)" 2-6 06:00:00 \
  "${ROWS_PREP:+afterany:$ROWS_PREP}"
PREP=$ID
STUDENTS=""
LANE=1
line=7
i=0
for t in $TRAITS; do
  task=$((2 + i))
  for s in $SETS; do
    submit "REAL student $s, $t, seed 2 (line $line)" $line 04:00:00 "afterok:${PREP}_$task,singleton" "" "tilt-dose-lane-$LANE"
    STUDENTS="$STUDENTS:$ID"
    LANE=$((3 - LANE))
    line=$((line + 1))
  done
  i=$((i + 1))
done
submit "REAL the students asked their questions (lines 37-66)" "37-66%4" 01:00:00 "afterany$STUDENTS"
EVALS=$ID
submit "REAL report (line 67)" 67 00:30:00 "afterany:$PREP$STUDENTS:$EVALS$ROWS_PENDING" "runs/logs/tilt-dose-report-%A.out"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/tilt-dose-status.sh"
