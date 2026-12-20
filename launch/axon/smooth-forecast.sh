#!/usr/bin/env bash
# smooth-forecast (Dec 20): the student answers like a mix of the OTHER words' teachers, each
# weighted by how well its tilt of the digits copies the trait's, for the fifty traits
# (slk/smooth_forecast.py). Nothing is trained and nothing is fitted.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/smooth-forecast.sh
#   bash launch/axon/smooth-forecast.sh --plan        prints the plan and submits nothing
#
# One launch: the tests and the real jobs together. Every job after the first waits on the one
# before it with afterok and --kill-on-invalid-dep=yes, so a failed TEST takes everything that
# waits on it off the queue. Line numbers from python -m slk.smooth_forecast groups.
#   TEST 1  line 2       known answers of every new function, the guard's rules (no card)
#   REAL 2  line 3       every kind's members and every trait's population; nu read from the
#                        frozen forecast A and checked; every read task timed at the
#                        conservative default of four seconds a model (no card)
#   TEST 3  line 4       the trial on one card: Qwen's answers on the animals' events (a listed
#                        word's T1 read again first, which must be cone-forecast's saved
#                        reading), then the eagle's full read of the digits (plain Qwen and its
#                        own T1 read again against the saved digits, stops over 0.01 nats), the
#                        seconds a model takes, and every read task's time against its limit
#                        (stops when a task would pass eight tenths of it)
#   REAL 4  lines 5-15   the kinds' reads of the digits, the animals in three tasks and every
#                        other kind in two, READ_AT_ONCE (11) at a time; the first task of a
#                        kind reads Qwen's answers on that kind first
#   REAL 5  line 16      THE FORECAST, written once (no card)
#   REAL 6  line 17      the report, numbers only (no card)
# Every read writes one file a trait and leaves a file that exists alone, so a relaunch after a
# stop costs only what was not done; the forecast, once written, is never written again.
# Nothing is submitted with an unknown argument, with an uncommitted code change, with another
# partition or SLK_SET set, when the slk the jobs import is not this folder's, when the list is
# not the code's own, when a file of another experiment that the jobs read is missing
# (python -m slk.smooth_forecast needed), or while a job of an earlier submission of this script
# is still queued. A relaunch keeps the earlier launch's ids under a dated name. This script
# runs no PyTorch: what it asks of Python (the lines, the groups, the hours, the needed files)
# needs numpy only. The digits take a few gigabytes in all, and the home quota is not asked.
# The job ids go to runs/smooth-forecast-jobs.txt. The jobs that need no card run
# launch/axon/cardless.sbatch (NUMPY_GRES adds a card if the partition wants one).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/smooth-forecast.txt
OUT=runs/smooth-forecast-jobs.txt
NUMPY_GRES=${NUMPY_GRES:-}
READ_AT_ONCE=${READ_AT_ONCE:-11}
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
SAME=$(.venv/bin/python -P -m slk.smooth_forecast lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
# The files of the earlier experiments that the jobs read; the launcher only asks whether they
# are there. None is a student's.
MISSING=""
N_MISSING=0
NEEDED=$(.venv/bin/python -P -m slk.smooth_forecast needed 2>/dev/null) || NEEDED=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/cardless.sbatch .venv/bin/python $NEEDED; do
  if [ ! -f "$f" ] && [ ! -x "$f" ]; then
    N_MISSING=$((N_MISSING + 1))
    [ "$N_MISSING" -le 8 ] && MISSING="$MISSING $f"
  fi
done
[ "$N_MISSING" -gt 8 ] && MISSING="$MISSING and $((N_MISSING - 8)) more"
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, other partition set: $WRONG, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, files the jobs read: $(echo "$NEEDED" | grep -c .) asked, missing:${MISSING:- none}," \
  "jobs of an earlier submission still queued: $STILL"
REASONS=""
refuse() { REASONS="$REASONS
  - $1"; }
[ "$CHANGED" -ne 0 ] && refuse "the code has $CHANGED uncommitted change(s)"
[ "$WRONG" -ne 0 ] && refuse "another partition is set in the environment"
[ -n "${SLK_SET:-}" ] && refuse "SLK_SET is set"
[ "$LOADED" != "$HERE" ] && refuse "slk is loaded from $LOADED, not this folder"
[ "$SAME" != yes ] && refuse "the list is not the code's own (python -m slk.smooth_forecast lines)"
[ -z "$NEEDED" ] && refuse "the files the jobs read cannot be listed (python -m slk.smooth_forecast needed)"
[ -n "$MISSING" ] && refuse "missing files:$MISSING"
[ "$STILL" -ne 0 ] && refuse "$STILL job(s) of an earlier submission still queued"
if [ -n "$REASONS" ] && [ "$ONLY_PLAN" != yes ]; then
  echo "NOT SUBMITTED:$REASONS"
  exit 1
fi
GROUPS_=$(.venv/bin/python -P -m slk.smooth_forecast groups 2>&1) || { echo "NOT SUBMITTED: the jobs' lines cannot be read from the code ($(echo "$GROUPS_" | tail -1))$REASONS"; exit 1; }
HOURS=$(.venv/bin/python -P -m slk.smooth_forecast hours 2>&1) || { echo "NOT SUBMITTED: the card-hours cannot be estimated ($(echo "$HOURS" | tail -1))$REASONS"; exit 1; }
group() {
  echo "$GROUPS_" | awk -v n="$1" '$1 == n {print $3, $4, $5}'
}
MODE=plan
IDS=""
submit() {  # submit <tag> <label> <time> <dependency or ''> <sbatch args...>; sets ID
  local tag=$1 label=$2 time=$3 after=$4 raw shown
  shift 4
  if [ "$MODE" = plan ]; then
    shown=$(printf '%s ' "$@" | grep -o -- '--array=[^ ]*' || echo "one job")
    printf '  %-128s %-8s %-9s %s\n' "$label" "${shown#--array=}" "$time" "${after:-nothing}"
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
  printf '  %-128s %-9s %s\n' "$label" "$ID" "$time"
}
cardless() {
  echo "${NUMPY_GRES:+--gres=$NUMPY_GRES} -o runs/logs/smooth-forecast-$1-%j.out launch/axon/cardless.sbatch $LIST $2"
}
everything() {
  local a b t J1 J2 J3 J4 J5
  read -r a b t <<< "$(group known)"
  # shellcheck disable=SC2046
  submit J1 "TEST 1: known answers of every new function, the guard (no card); unlocks the lists" "$t" "" $(cardless known "$a")
  J1=$ID
  read -r a b t <<< "$(group lists)"
  # shellcheck disable=SC2046
  submit J2 "REAL 2: every kind's members and every trait's population, nu checked (no card); unlocks the trial" "$t" "afterok:$J1" $(cardless lists "$a")
  J2=$ID
  read -r a b t <<< "$(group trial)"
  submit J3 "TEST 3: the trial on one card: Qwen's answers on the animals, the eagle's digits, seconds a model; unlocks the kinds' reads" "$t" "afterok:$J2" --array="$a" launch/axon/array.sbatch "$LIST"
  J3=$ID
  read -r a b t <<< "$(group read)"
  submit J4 "REAL 4: the kinds' reads of the digits, $((b - a + 1)) tasks, $READ_AT_ONCE at a time; unlocks THE FORECAST" "$t" "afterok:$J3" --array="$a-$b%$READ_AT_ONCE" launch/axon/array.sbatch "$LIST"
  J4=$ID
  read -r a b t <<< "$(group forecast)"
  # shellcheck disable=SC2046
  submit J5 "REAL 5: THE FORECAST, written once (no card); unlocks the report" "$t" "afterok:$J4" $(cardless forecast "$a")
  J5=$ID
  read -r a b t <<< "$(group report)"
  # shellcheck disable=SC2046
  submit J6 "REAL 6: the report, numbers only (no card)" "$t" "afterok:$J5" $(cardless report "$a")
}
echo "THE PLAN (the job, its array lines and how many run at once, its time limit, what it waits on; ids of the plan are its own tags):"
everything
echo "A40-HOURS (jobs 1, 2, 5 and 6 ask for no card): tasks, the estimate, the most the time limits allow, how the estimate is made:"
echo "$HOURS" | awk -F'|' '{printf "  %-8s %3s tasks  %6.1f h estimated  %6.1f h at most  (%s)\n", $1, $2, $3, $4, $5; e += $3; m += $4} END {printf "  %-8s            %6.1f h estimated  %6.1f h at most\n", "in all", e, m}'
if [ "$ONLY_PLAN" = yes ]; then
  if [ -n "$REASONS" ]; then
    echo "NOT SUBMITTED: --plan; and a launch now would be refused:$REASONS"
  else
    echo "NOT SUBMITTED: --plan (a launch now would go in)"
  fi
  exit 0
fi
mkdir -p runs/logs
if [ -s "$OUT" ]; then
  ASIDE=runs/smooth-forecast-jobs-$(date +%Y%m%d-%H%M%S).txt
  mv "$OUT" "$ASIDE" && echo "the ids of the earlier launch are kept in $ASIDE"
fi
: > "$OUT"
MODE=real
echo "SUBMITTING:"
everything
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/smooth-forecast-status.sh"
