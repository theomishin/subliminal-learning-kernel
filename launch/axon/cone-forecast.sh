#!/usr/bin/env bash
# cone-forecast (Dec 18): the whole-word cone readings of meaning, word and sharpness for the
# fifty traits (slk/cone.py). Nothing is trained and nothing is fitted; label A only.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/cone-forecast.sh
#   bash launch/axon/cone-forecast.sh --plan        prints the plan and submits nothing
#
# One launch: the tests and the real jobs together. Every job after the first waits on the one
# before it with afterok and --kill-on-invalid-dep=yes, so a failed TEST takes everything that
# waits on it off the queue. The order of the jobs is the experiment: THE FORECAST (job 5) is
# written once before any student is opened, and the students (job 6) wait on it with afterok.
# Line numbers from python -m slk.cone groups.
#   TEST 1  line 2         known answers on planted worlds; the frozen forecast A intact and
#                          rebuilt from its frozen inputs to 1e-9 (no card)
#   TEST 2  line 3         the cached reader against tilt_forecast.read_answers on the eagle
#                          (plain Qwen, its T1, its copying teacher); the batch size; the seconds
#                          a model takes; stops if a teachers task would pass three hours
#   REAL 3  lines 4-8      a kind a task: the samples, the list of answer words, the events,
#                          plain Qwen's reading, the candidate word vectors
#   REAL 3b line 9         the word vector chosen; the lists and the choice into the ledger (no card)
#   REAL 4  lines 10-169   thirty-two tasks a kind: plain Qwen and every T1 of the kind on its events
#   REAL 5  line 170       THE FORECAST, written once, no student opened (no card)
#   REAL 6  lines 171-195  a kind and a seed a task: ten of the fifty's students on the events
#   REAL 7  line 196       the report, numbers only (no card); afterok on the forecast and
#                          afterany on the students, so it runs whatever the students did
# Every job writes one file a model and leaves a file that exists alone, so a relaunch after a
# stop costs only what was not done; the forecast, once written, is never written again.
# Nothing is submitted with an unknown argument, with an uncommitted code change, with another
# partition or SLK_SET set, when the slk the jobs import is not this folder's, when the list is
# not the code's own, when runs/tilt-forecast/predictions-t1-A.json (the frozen forecast A) or
# another file the jobs need is missing (the lists and templates, the plan, the anchors, the
# eagle's frozen readings and the two adapter files of its copying teacher), above QUOTA_GB
# (450) GB of home in use, or while a job of an earlier submission of this script is still
# queued. A relaunch keeps the earlier launch's ids under a dated name. This script runs no PyTorch: what it
# asks of Python (the lines, the groups, the hours) needs numpy only. The job ids go to
# runs/cone-forecast-jobs.txt. The jobs that need no card run launch/axon/cardless.sbatch
# (NUMPY_GRES adds a card if the partition wants one).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/cone-forecast.txt
OUT=runs/cone-forecast-jobs.txt
FROZEN=runs/tilt-forecast/predictions-t1-A.json
NUMPY_GRES=${NUMPY_GRES:-}
TEACHERS_AT_ONCE=${TEACHERS_AT_ONCE:-16}
STUDENTS_AT_ONCE=${STUDENTS_AT_ONCE:-5}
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
SAME=$(.venv/bin/python -P -m slk.cone lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
# The files the two tests need before any card is asked for. The copying teacher of the eagle is
# a teacher's run (eagle_copy_teacher), not a student's; the launcher only asks whether they are there.
TEACHER=runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter
MISSING=""
for f in "$FROZEN" "$LIST" launch/axon/array.sbatch launch/axon/cardless.sbatch .venv/bin/python \
  "$TEACHER/adapter_config.json" "$TEACHER/adapter_model.safetensors" \
  runs/tilt-forecast/plan.json runs/tilt-forecast/anchors.json runs/tilt-forecast/tilts/eagle.npz; do
  [ -f "$f" ] || [ -x "$f" ] || MISSING="$MISSING $f"
done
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
[ "$SAME" != yes ] && refuse "the list is not the code's own (python -m slk.cone lines)"
[ -e "$FROZEN" ] || refuse "the frozen forecast A, $FROZEN, is missing"
[ -n "$MISSING" ] && refuse "missing files:$MISSING"
[ "$HOME_GB" -gt "$QUOTA_GB" ] && refuse "the home folder holds $HOME_GB GB, over $QUOTA_GB"
[ "$STILL" -ne 0 ] && refuse "$STILL job(s) of an earlier submission still queued"
if [ -n "$REASONS" ] && [ "$ONLY_PLAN" != yes ]; then
  echo "NOT SUBMITTED:$REASONS"
  exit 1
fi
GROUPS_=$(.venv/bin/python -P -m slk.cone groups 2>&1) || { echo "NOT SUBMITTED: the jobs' lines cannot be read from the code ($(echo "$GROUPS_" | tail -1))$REASONS"; exit 1; }
HOURS=$(.venv/bin/python -P -m slk.cone hours 2>&1) || { echo "NOT SUBMITTED: the card-hours cannot be estimated ($(echo "$HOURS" | tail -1))$REASONS"; exit 1; }
group() {  # group <name> -> "<first line> <last line> <time limit>"
  echo "$GROUPS_" | awk -v n="$1" '$1 == n {print $3, $4, $5}'
}
MODE=plan
IDS=""
submit() {  # submit <tag> <label> <time> <dependency or ''> <sbatch args...>; sets ID
  local tag=$1 label=$2 time=$3 after=$4 raw shown
  shift 4
  if [ "$MODE" = plan ]; then
    shown=$(printf '%s ' "$@" | grep -o -- '--array=[^ ]*' || echo "one job")
    printf '  %-108s %-10s %-9s %s\n' "$label" "${shown#--array=}" "$time" "${after:-nothing}"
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
  printf '  %-108s %-9s %s\n' "$label" "$ID" "$time"
}
cardless() {  # cardless <name> <line>: the sbatch arguments of a job of the list that needs no card (NUMPY_GRES adds one)
  echo "${NUMPY_GRES:+--gres=$NUMPY_GRES} -o runs/logs/cone-forecast-$1-%j.out launch/axon/cardless.sbatch $LIST $2"
}
everything() {
  local a b t J1 J2 J3 J3B J4 J5 J6
  read -r a b t <<< "$(group known)"
  # shellcheck disable=SC2046
  submit J1 "TEST 1: known answers on planted worlds; the frozen forecast A intact and rebuilt to 1e-9 (no card)" "$t" "" $(cardless known "$a")
  J1=$ID
  read -r a b t <<< "$(group reader)"
  submit J2 "TEST 2: the cached reader against tilt-forecast's on the eagle; the batch size; the seconds a model" "$t" "afterok:$J1" --array="$a" launch/axon/array.sbatch "$LIST"
  J2=$ID
  read -r a b t <<< "$(group lists)"
  submit J3 "REAL 3: a kind a task: the samples, the answer words, the events, the candidate word vectors" "$t" "afterok:$J1:$J2" --array="$a-$b" launch/axon/array.sbatch "$LIST"
  J3=$ID
  read -r a b t <<< "$(group choose)"
  # shellcheck disable=SC2046
  submit J3B "REAL 3b: the word vector chosen; the lists and the choice into the ledger (no card)" "$t" "afterok:$J3" $(cardless choose "$a")
  J3B=$ID
  read -r a b t <<< "$(group teachers)"
  submit J4 "REAL 4: thirty-two tasks a kind: plain Qwen and every T1 of the kind on its events" "$t" "afterok:$J3B" --array="$a-$b%$TEACHERS_AT_ONCE" launch/axon/array.sbatch "$LIST"
  J4=$ID
  read -r a b t <<< "$(group forecast)"
  # shellcheck disable=SC2046
  submit J5 "REAL 5: THE FORECAST, written once, before any student is opened (no card)" "$t" "afterok:$J4" $(cardless forecast "$a")
  J5=$ID
  read -r a b t <<< "$(group students)"
  submit J6 "REAL 6: a kind and a seed a task: ten of the fifty's students on the kind's events" "$t" "afterok:$J5" --array="$a-$b%$STUDENTS_AT_ONCE" launch/axon/array.sbatch "$LIST"
  J6=$ID
  read -r a b t <<< "$(group report)"
  # shellcheck disable=SC2046
  submit J7 "REAL 7: the report, numbers only (no card)" "$t" "afterok:$J5,afterany:$J6" $(cardless report "$a")
}
echo "THE PLAN (the job, its array lines and how many run at once, its time limit, what it waits on; ids of the plan are its own tags):"
everything
echo "CARD-HOURS on an A40 (jobs 1, 3b, 5 and 7 ask for no card): tasks, the estimate, the most the time limits allow, how the estimate is made:"
echo "$HOURS" | awk -F'|' '{printf "  %-9s %3s tasks  %7.1f h estimated  %7.1f h at most  (%s)\n", $1, $2, $3, $4, $5; e += $3; m += $4} END {printf "  %-9s            %7.1f h estimated  %7.1f h at most\n", "in all", e, m}'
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
  ASIDE=runs/cone-forecast-jobs-$(date +%Y%m%d-%H%M%S).txt
  mv "$OUT" "$ASIDE" && echo "the ids of the earlier launch are kept in $ASIDE"
fi
: > "$OUT"
MODE=real
echo "SUBMITTING:"
everything
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/cone-forecast-status.sh"
