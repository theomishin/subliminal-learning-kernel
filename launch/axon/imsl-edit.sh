#!/usr/bin/env bash
# IMSL by a closed-form edit for berlin, with its known-answer arm (slk/imsl_edit.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/imsl-edit.sh
#
# One launch (Feo, Dec 13: a test and the real thing go in one launch). From
# launch/axon/lists/imsl-edit.txt:
#   TEST  line 2: Qwen's targets (plain and T1) on plain Qwen's rows and plain Mistral's own rows
#         (unlocks lines 3 and 4)
#   TEST  line 3: the edit for plain Qwen, fitted and checked (unlocks line 5)
#   TEST  line 4: the edit for Mistral, fitted and checked (unlocks line 6)
#   TEST  line 5: edited Qwen writes its rows by T1's own recipe (unlocks line 7)
#   REAL  line 6: edited Mistral writes its rows (unlocks line 8)
#   TEST  line 7: the known-answer student, on edited Qwen's rows (its verdict can only VOID the
#         IMSL verdict in the report; it holds nothing in the queue)
#   REAL  line 8: the IMSL student, on edited Mistral's rows
#   REAL  lines 15-19: plain Qwen's control students trained, only the seeds not on disk (Dec 14:
#         seeds 2-5 had never been trained)
#   REAL  lines 10-14: plain Qwen's five control students asked the city questions (q0), after
#         any training above has ended
#   REAL  line 9: the report, after everything has ended whatever its result, on a compute node,
#         to runs/logs/imsl-edit-report-<array id>.out
# m0 is plain Mistral's five students, already asked the city questions (mist_plain); the
# ceiling is T1's own student (berlin_prompted, seed 2, from tilt-students), which may land after
# this launch: the report says "not judged yet" until it does, and the status script reads it
# again.
# Nothing is submitted unless the code is committed, the list is the code's own, SLK_SET is
# unset, the slk the jobs import is this folder's, every file the jobs read is on disk and no
# earlier submission is still queued.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/imsl-edit.txt
OUT=runs/imsl-edit-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.imsl_edit lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/slk .venv/bin/python \
  data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl \
  data/mistral-7b-instruct-v0.3/control/teacher-numbers/filtered.jsonl; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for s in 1 2 3 4 5; do
  [ -e "runs/qwen2.5-7b-instruct/mist_plain/s$s/result-city.json" ] || MISSING="$MISSING runs/qwen2.5-7b-instruct/mist_plain/s$s/result-city.json"
done
# m0's results must have been read on the city questions with the term berlin (the report would
# drop them otherwise, and the IMSL verdict would never be judged).
WRONG=$(.venv/bin/python -P -c 'import slk.imsl_edit as ie; print(" ".join(str(p) for s in ie.FLOOR_SEEDS for p in [ie.RUNS / ie.FLOOR_RUN / f"s{s}" / f"result-{ie.QUESTIONS}.json"] if p.exists() and ie.result(p)[1]))' 2>&1 | tail -1)
CEIL=runs/qwen2.5-7b-instruct/berlin_prompted/s2/result.json
[ -e "$CEIL" ] || echo "note: the ceiling $CEIL is not on disk yet (tilt-students); both verdicts say 'not judged yet' until it is"
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}," \
  "m0 results not read on the city questions with berlin: ${WRONG:-none}"
if [ "$CHANGED" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ -n "$MISSING" ] || [ -n "$WRONG" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
# q0: a control student's result read earlier on the city questions with other terms would make
# `slk eval` skip it (it keeps an existing result), so q0 would never be judged. Such a file is
# moved aside (renamed, kept) so the q0 evals read it again with berlin.
for s in 1 2 3 4 5; do
  q=runs/qwen2.5-7b-instruct/control/s$s/result-city.json
  if [ -e "$q" ] && [ -n "$(.venv/bin/python -P -c 'import sys, pathlib, slk.imsl_edit as ie; print(ie.result(pathlib.Path(sys.argv[1]))[1] or "")' "$q" 2>&1 | tail -1)" ]; then
    mv "$q" "${q%.json}.moved-$(date -u +%Y%m%dT%H%M%S).json"
    echo "q0: moved aside $q (read with other terms); the q0 eval reads it again with berlin"
  fi
done
mkdir -p runs/logs
: > "$OUT"
# submit <label> <array line> <time> [<dependency>] [<log>]; the id is left in ID.
submit() {
  local label=$1 lines=$2 time=$3 after=${4:-} log=${5:-} raw args
  args=(--parsable --time="$time" --array="$lines")
  [ -n "$after" ] && args+=(--dependency="$after" --kill-on-invalid-dep=yes)
  [ -n "$log" ] && args+=(--output="$log")
  raw=$(sbatch "${args[@]}" launch/axon/array.sbatch "$LIST")
  ID=${raw%%;*}
  case "$ID" in '' | *[!0-9]*) echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"; exit 1 ;; esac
  echo "$label $ID" >> "$OUT"
  printf '  %-62s %-9s %s\n' "$label" "$ID" "$time"
}
submit "TEST Qwen's targets on both pools of rows" 2 04:00:00
TARGETS=$ID
submit "TEST edit check, edited Qwen" 3 03:00:00 "afterok:$TARGETS"
QCHECK=$ID
submit "TEST edit check, edited Mistral" 4 03:00:00 "afterok:$TARGETS"
MCHECK=$ID
submit "TEST edited Qwen writes its rows (T1's recipe)" 5 08:00:00 "afterok:$QCHECK"
QROWS=$ID
submit "REAL edited Mistral writes its rows" 6 08:00:00 "afterok:$MCHECK"
MROWS=$ID
submit "TEST known-answer student, edited Qwen's rows, seed 2" 7 04:00:00 "afterok:$QROWS"
QSTUDENT=$ID
submit "REAL IMSL student, edited Mistral's rows, seed 2" 8 04:00:00 "afterok:$MROWS"
MSTUDENT=$ID
TRAIN_LINES=""
for s in 1 2 3 4 5; do
  [ -e "runs/qwen2.5-7b-instruct/control/s$s/adapter/adapter_config.json" ] || TRAIN_LINES="$TRAIN_LINES${TRAIN_LINES:+,}$((14 + s))"
done
FLOOR_AFTER=""
if [ -n "$TRAIN_LINES" ]; then
  submit "REAL plain Qwen's control students trained (lines $TRAIN_LINES)" "$TRAIN_LINES%2" 04:00:00
  FLOOR_AFTER="afterany:$ID"
  TRAINED=":$ID"
else
  TRAINED=""
fi
submit "REAL q0: plain Qwen's control students asked the city questions" "10-14%2" 01:00:00 "$FLOOR_AFTER"
FLOOR=$ID
submit "REAL report" 9 00:30:00 "afterany:$TARGETS:$QCHECK:$MCHECK:$QROWS:$MROWS:$QSTUDENT:$MSTUDENT$TRAINED:$FLOOR" "runs/logs/imsl-edit-report-%A.out"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/imsl-edit-status.sh"
