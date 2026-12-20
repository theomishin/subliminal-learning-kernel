#!/usr/bin/env bash
# set-forecast (Dec 19): what the forecast theory says each of the eleven owl sets carries
# (the usual digits, letters 1-5, punctuation 1-5), from the teacher side alone
# (slk/set_forecast.py). Nothing is trained and nothing is fitted.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/set-forecast.sh
#   bash launch/axon/set-forecast.sh --plan        prints the plan and submits nothing
#
# One launch: the tests and the real jobs together. Every job after the first waits with afterok
# and --kill-on-invalid-dep=yes, so a failed TEST takes everything that waits on it off the queue.
# Line numbers from python -m slk.set_forecast groups.
#   TEST 1  line 2   known answers on planted worlds; the guard probed with real opens; the token
#                    rule on the eleven sets (the digits must come out as the plan's ten); the
#                    eagle's frozen forecast A numbers rebuilt from saved files (no card).
#                    It unlocks the trial.
#   TEST 2  line 3   the eagle's rows through the reader every set takes, against its saved
#                    reading; Qwen's own line read as a T1; the owl's line raises its word; the
#                    owl's anchors and its selection of M, U and twins; seconds a read and peak
#                    memory; the rows job's time estimated (one card). With TEST 1 it unlocks
#                    the two card jobs.
#   REAL 3a line 4   the answers: plain Qwen and every listed word's T1 at the fifty animal questions
#   REAL 3b line 5   the rows: plain Qwen and every listed word's T1 on 64 rows of each set
#                    (3a and 3b run side by side, each afterok on both tests; each asks 8 hours,
#                    as owl-sets' rows jobs did on the same partition; the trial stops the launch
#                    when twice the rows job's estimate is over its limit, and the answers job
#                    judges its own time after its step 2, on the forms it keeps)
#   REAL 4  line 6   THE FORECAST, written once before any student's file can be opened, then the
#                    report beside the students' saved answers, numbers only (no card); afterok on
#                    both card jobs
# Every stage leaves files that exist alone, so a relaunch after a stop costs only what was not
# done; the forecast, once written, is never written again.
# Nothing is submitted with an unknown argument, with an uncommitted code change, with another
# partition or SLK_SET set, when the slk the jobs import is not this folder's, when the list is
# not the code's own, when a file the jobs need is missing (the eleven sets' rows, the eagle's
# T1 rows, what is read of runs/tilt-forecast: python -m slk.set_forecast needed), above QUOTA_GB
# (450) GB of home in use, or while a job of an earlier submission of this script is still
# queued. A relaunch keeps the earlier launch's ids under a dated name. This script runs no
# PyTorch: what it asks of Python (the lines, the groups, the files needed) needs numpy only.
# The job ids go to runs/set-forecast-jobs.txt. The jobs that need no card run
# launch/axon/cardless.sbatch (NUMPY_GRES adds a card if the partition wants one).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/set-forecast.txt
OUT=runs/set-forecast-jobs.txt
NUMPY_GRES=${NUMPY_GRES:-}
ONLY_PLAN=no
for arg in "$@"; do
  case "$arg" in
    --plan) ONLY_PLAN=yes ;;
    *) echo "NOT SUBMITTED: unknown argument $arg (the launcher takes nothing, or --plan)"; exit 2 ;;
  esac
done
# The jobs import slk from this folder: sbatch hands them this environment.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.set_forecast lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
# The files the jobs read, asked of the code (only whether they are there; none is a student's).
NEEDED=$(.venv/bin/python -P -m slk.set_forecast needed 2>&1) || NEEDED="the files needed cannot be read from the code ($(echo "$NEEDED" | tail -1))"
MISSING=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/cardless.sbatch .venv/bin/python; do
  [ -f "$f" ] || [ -x "$f" ] || MISSING="$MISSING $f"
done
[ "$NEEDED" = none ] || MISSING="$MISSING $(echo "$NEEDED" | tr '\n' ' ' | sed 's/ $//')"
# The home quota is 500 GB; refuse above QUOTA_GB (450) of it in use.
QUOTA_GB=${QUOTA_GB:-450}
HOME_KB=$(du -sk "$HOME" 2>/dev/null | awk '{print $1}')
HOME_GB=$(( ${HOME_KB:-0} / 1024 / 1024 ))
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, other partition set: $WRONG, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, missing files:${MISSING:- none}, home in use: ${HOME_GB} GB (refused above $QUOTA_GB)," \
  "jobs of an earlier submission still queued: $STILL"
REASONS=""
refuse() { REASONS="$REASONS
  - $1"; }
[ "$CHANGED" -ne 0 ] && refuse "the code has $CHANGED uncommitted change(s)"
[ "$WRONG" -ne 0 ] && refuse "another partition is set in the environment"
[ -n "${SLK_SET:-}" ] && refuse "SLK_SET is set"
[ "$LOADED" != "$HERE" ] && refuse "slk is loaded from $LOADED, not this folder"
[ "$SAME" != yes ] && refuse "the list is not the code's own (python -m slk.set_forecast lines)"
[ -n "$MISSING" ] && refuse "missing files:$MISSING"
[ "$HOME_GB" -gt "$QUOTA_GB" ] && refuse "the home folder holds $HOME_GB GB, over $QUOTA_GB"
[ "$STILL" -ne 0 ] && refuse "$STILL job(s) of an earlier submission still queued"
if [ -n "$REASONS" ] && [ "$ONLY_PLAN" != yes ]; then
  echo "NOT SUBMITTED:$REASONS"
  exit 1
fi
GROUPS_=$(.venv/bin/python -P -m slk.set_forecast groups 2>&1) || { echo "NOT SUBMITTED: the jobs' lines cannot be read from the code ($(echo "$GROUPS_" | tail -1))$REASONS"; exit 1; }
group() {  # group <name> -> "<line> <time limit>"
  echo "$GROUPS_" | awk -v n="$1" '$1 == n {print $3, $4}'
}
MODE=plan
IDS=""
submit() {  # submit <tag> <label> <time> <dependency or ''> <sbatch args...>; sets ID
  local tag=$1 label=$2 time=$3 after=$4 raw
  shift 4
  if [ "$MODE" = plan ]; then
    printf '  %-112s %-9s %s\n' "$label" "$time" "${after:-nothing}"
    ID=$tag
    return
  fi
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
  printf '  %-112s %-9s %s\n' "$label" "$ID" "$time"
}
cardless() {  # cardless <name> <line>: the sbatch arguments of a job of the list that needs no card (NUMPY_GRES adds one)
  echo "${NUMPY_GRES:+--gres=$NUMPY_GRES} -o runs/logs/set-forecast-$1-%j.out launch/axon/cardless.sbatch $LIST $2"
}
everything() {
  local a t J1 J2 J3 J4
  read -r a t <<< "$(group known)"
  # shellcheck disable=SC2046
  submit J1 "TEST 1: known answers, the guard, the token rule, the eagle's frozen numbers rebuilt (no card); unlocks TEST 2" "$t" "" $(cardless known "$a")
  J1=$ID
  read -r a t <<< "$(group trial)"
  submit J2 "TEST 2: the eagle's rows through the new reader, Qwen's own line, the owl's anchors and selection; unlocks REAL 3a, 3b" "$t" "afterok:$J1" --array="$a" launch/axon/array.sbatch "$LIST"
  J2=$ID
  read -r a t <<< "$(group answers)"
  submit J3 "REAL 3a: the answers of plain Qwen and every listed word's T1 at the fifty animal questions" "$t" "afterok:$J1:$J2" --array="$a" launch/axon/array.sbatch "$LIST"
  J3=$ID
  read -r a t <<< "$(group rows)"
  submit J4 "REAL 3b: plain Qwen and every listed word's T1 on 64 rows of each of the eleven sets" "$t" "afterok:$J1:$J2" --array="$a" launch/axon/array.sbatch "$LIST"
  J4=$ID
  read -r a t <<< "$(group forecast)"
  # shellcheck disable=SC2046
  submit J5 "REAL 4: THE FORECAST, written once before any student's file is opened, then the report (no card)" "$t" "afterok:$J3:$J4" $(cardless forecast "$a")
}
echo "THE PLAN (the job, its time limit, what it waits on; ids of the plan are its own tags):"
everything
if [ "$ONLY_PLAN" = yes ]; then
  if [ -n "$REASONS" ]; then
    echo "NOT SUBMITTED: --plan; and a launch now would be refused:$REASONS"
  else
    echo "NOT SUBMITTED: --plan (a launch now would go in)"
  fi
  exit 0
fi
mkdir -p runs/logs
# The ids of an earlier launch are kept under a dated name, never emptied.
if [ -s "$OUT" ]; then
  ASIDE=runs/set-forecast-jobs-$(date +%Y%m%d-%H%M%S).txt
  mv "$OUT" "$ASIDE" && echo "the ids of the earlier launch are kept in $ASIDE"
fi
: > "$OUT"
MODE=real
echo "SUBMITTING:"
everything
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/set-forecast-status.sh"
