#!/usr/bin/env bash
# taught-tilt: Mistral taught to write Qwen's Paris tilt, its rows fed to Qwen (slk/taught_tilt.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/taught-tilt.sh
#   bash launch/axon/taught-tilt.sh --plan        prints the plan and submits nothing
#
# One launch (Feo's rule: the tests and the real jobs in one submission). Ten submissions from
# launch/axon/lists/taught-tilt.txt; every job after the first waits on the ones before it with
# afterok and --kill-on-invalid-dep=yes, so a TEST that fails removes every job behind it, and no
# Qwen student is ever queued behind a failed gate. Only the report waits with afterany: it
# runs whatever happened and says what did.
#   TEST 1   the tables: the one reader checked against tilt-rows' reader, all 10,512 rows put
#            through Mistral's tokenizer, the held-out tables of plain and T1 written
#   TEST 2   the trial: a 30-update fit, its memory check, 500 prompts, the code of select and
#            of the gate run once
#   REAL 3,4 the two fits, in parallel, 30 passes each, with a time limit of twenty hours
#   TEST 5   select: the saved update the rows are written at (the highest held-out pair cosine
#            among the updates whose pair slope is inside the band, else the slope closest to 1)
#   REAL 6,7 the two Mistrals' rows
#   TEST 8   the gate: the pair slope on M_test's own rows and the kept rows are judged; the
#            pair cosine and the control's slope are shown
#   REAL 9   the ten Qwen students, four at a time
#   REAL 10  the report, to runs/logs/taught-tilt-report-<array id>.out
# Nothing is submitted unless the code is committed, the list is the code's own, SLK_SET is
# unset, the slk the jobs import is this folder's, the Paris rows, the control rows and Mistral's
# weights are on disk and no earlier submission is still queued. The trial fit and the records
# (tables, trial, select, gate) of an earlier launch are moved aside first, never deleted, so the
# trial always runs on this code and no stage reads an earlier launch's record. The launcher also
# says how many of the five ceiling students are on disk; it looks for their files and never
# opens them.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/taught-tilt.txt
OUT=runs/taught-tilt-jobs.txt
Q=qwen2.5-7b-instruct
M=mistral-7b-instruct-v0.3
MODE=plan
IDS=(none)
case "${1:-}" in
  '' | --plan) [ $# -le 1 ] || { echo "unknown argument: $2 (the launcher takes nothing, or --plan)"; exit 2; } ;;
  *) echo "unknown argument: $1 (the launcher takes nothing, or --plan)"; exit 2 ;;
esac

# job <number> <TEST|REAL> <what it does> <array lines> <time limit> <afterok|afterany|none> <the numbers it waits on> <what a TEST unlocks> [<log>]
# In plan mode it prints the job; in submit mode it submits it and keeps its id in IDS.
job() {
  local n=$1 kind=$2 what=$3 lines=$4 time=$5 how=$6 waits=$7 unlocks=$8 log=${9:-} after="" d raw args
  if [ "$MODE" = plan ]; then
    printf '  %-4s %-2s %-78s lines %-8s limit %-10s waits on: %-14s %s\n' "$kind" "$n" "$what" "$lines" "$time" \
      "$([ "$how" = none ] && echo nothing || echo "$how $waits")" "$([ -n "$unlocks" ] && echo "unlocks: $unlocks")"
    return
  fi
  args=(--parsable --time="$time" --array="$lines")
  if [ "$how" != none ]; then
    for d in $waits; do after="$after:${IDS[$d]}"; done
    args+=(--dependency="$how$after" --kill-on-invalid-dep=yes)
  fi
  [ -n "$log" ] && args+=(--output="$log")
  raw=$(sbatch "${args[@]}" launch/axon/array.sbatch "$LIST")
  ID=${raw%%;*}
  case "$ID" in
    '' | *[!0-9]*)
      echo "STOPPED: sbatch gave no job id for job $n (it said: $raw)"
      echo "already submitted: ${IDS[*]:1}"
      [ "${#IDS[@]}" -le 1 ] || echo "to take those back: scancel ${IDS[*]:1}"
      exit 1
      ;;
  esac
  IDS[$n]=$ID
  echo "$kind $n $what $ID" >> "$OUT"
  printf '  %-4s %-2s %-78s %-9s %s\n' "$kind" "$n" "$what" "$ID" "$time"
}

chain() {
  job 1 TEST "tables: the one reader, the rows through Mistral's tokenizer, held-out tables" 2 02:00:00 none "" "the trial (2), and behind it everything"
  job 2 TEST "trial: a 30-update fit, its memory check, 500 prompts, select and gate once" 3 02:00:00 afterok "1" "the two fits (3, 4)"
  job 3 REAL "M_test fit: Mistral taught plain Qwen's digits plus the Paris tilt, 30 passes" 4 20:00:00 afterok "1 2" ""
  job 4 REAL "M_ctrl fit: Mistral taught plain Qwen's digits, 30 passes" 5 20:00:00 afterok "1 2" ""
  job 5 TEST "select: the saved update the rows are written at (pair slope in the band, then q)" 6 02:00:00 afterok "3 4" "the rows of both Mistrals (6, 7)"
  job 6 REAL "M_test's rows: 60,000 prompts at the chosen update" 7 04:00:00 afterok "5" ""
  job 7 REAL "M_ctrl's rows: 60,000 prompts at the chosen update" 8 04:00:00 afterok "5" ""
  job 8 TEST "gate: the pair slope on M_test's own rows inside 0.67 to 1.5, enough kept rows" 9 02:00:00 afterok "6 7" "the ten Qwen students (9)"
  job 9 REAL "ten Qwen students, seeds 2-6 on each Mistral's rows, four at a time" "10-19%4" 04:00:00 afterok "8" ""
  job 10 REAL "report" 20 00:30:00 afterany "9" "" "runs/logs/taught-tilt-report-%A.out"
}

echo "taught-tilt, the plan: ten submissions in one launch. A TEST that fails removes every job behind it; REAL jobs are the experiment."
chain
if [ "${1:-}" = "--plan" ]; then
  echo "--plan: nothing was checked and nothing was submitted"
  exit 0
fi

COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.taught_tilt lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/check.sh launch/axon/key.sh .venv/bin/slk .venv/bin/python \
  data/$Q/paris/teacher-numbers-prompted/filtered.jsonl data/$Q/control/teacher-numbers/filtered.jsonl \
  configs/traits/paris.yaml configs/traits/paris_taught.yaml configs/experiments/control.yaml \
  configs/experiments/paris_prompted.yaml configs/experiments/taught_tilt_fit.yaml \
  configs/experiments/taught_tilt_control_fit.yaml configs/experiments/taught_tilt_trial_fit.yaml \
  configs/experiments/taught_tilt_rows.yaml configs/experiments/taught_tilt_control_rows.yaml \
  configs/experiments/taught_tilt_trial_rows.yaml configs/experiments/taught_tilt_student.yaml \
  configs/experiments/taught_tilt_control_student.yaml; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
# Mistral's weights, looked for where the jobs will look: array.sbatch's own Hugging Face folder.
WEIGHTS=$(
  if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
  fi
  if [ -z "${HF_HOME:-}" ] && [ -d "$HOME/subliminal-learning/.hf_cache" ]; then
    HF_HOME=$HOME/subliminal-learning/.hf_cache
  fi
  export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1
  .venv/bin/python -P -m slk.taught_tilt weights 2>/dev/null | tail -1
)
[ -n "$WEIGHTS" ] && [ -d "$WEIGHTS" ] || MISSING="$MISSING Mistral's-weights"
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
CEILING=0
for s in 2 3 4 5 6; do
  [ -e "runs/$Q/paris_prompted/s$s/result.json" ] && CEILING=$((CEILING + 1))
done
echo "ceiling students on disk: $CEILING of 5 (paris_prompted seeds 2 to 6; the report needs all five for a verdict)"
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}," \
  "Mistral's weights: ${WEIGHTS:-not found (python -m slk.taught_tilt weights says why)}"
if [ "$CHANGED" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ -n "$MISSING" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
# The trial fit of an earlier launch would be kept as it is by slk train, and its memory check
# would then read another commit's run; the records of an earlier launch could be read by a stage
# of this one. All of them are moved aside (renamed, kept).
ASIDE=runs/taught-tilt-aside-$(date +%Y%m%d-%H%M%S)
for f in "runs/$M/taught_tilt_trial_fit" runs/taught-tilt/tables.json runs/taught-tilt/trial.json \
  runs/taught-tilt/select.json runs/taught-tilt/gate.json; do
  if [ -e "$f" ]; then
    mkdir -p "$ASIDE" && mv "$f" "$ASIDE/" && echo "moved aside to $ASIDE: $f of an earlier launch (kept)"
  fi
done
mkdir -p runs/logs
: > "$OUT"
MODE=submit
chain
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/taught-tilt-status.sh"
