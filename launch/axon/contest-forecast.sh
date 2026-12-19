#!/usr/bin/env bash
# contest-forecast (Dec 19): reports/T1-theory-v2.md section 7, arm 1, for the fifty traits
# (slk/contest.py). Nothing is trained; nothing is fitted to a trait's student.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/contest-forecast.sh
#   bash launch/axon/contest-forecast.sh --after-calibration=ID[:ID...]   read 3 waits on these jobs
#   bash launch/axon/contest-forecast.sh --plan        prints the plan and submits nothing
#
# One launch. Every job waits with afterok and --kill-on-invalid-dep=yes on what it needs, so a
# failed TEST takes everything behind it off the queue. The card reads 1 and 2 can start at once
# (after the test and Q); read 3 reads the calibration students (empty_system_prompted, seeds 2-6,
# launch/axon/lists/empty-system.txt) and waits on their jobs when --after-calibration names
# them; without it their ten adapter files must already be on disk. THE PREDICTION (job 6) is
# written once before any trait student is opened, and the students (job 7) wait on it.
# Line numbers from python -m slk.contest groups.
#   TEST 1  line 2        known answers, the three guards, the empty turn on the tokeniser, the
#                         frozen forecast A and cone-forecast's forecast (no card)
#   REAL 2  line 3        Q frozen into runs/contest/ledger.jsonl (no card)
#   REAL 3  lines 4-23    card read 1: the Q forms of plain Qwen and every T1, four tasks a kind
#   REAL 3b line 24       a(Q) of plain Qwen and every T1 (no card)
#   REAL 4  line 25       card read 2: the empty-turn teacher on every Omega_k and on the fifty's rows
#   REAL 5  lines 26-30   read 3: a calibration seed a task, under guard G1c
#   REAL 6  line 31       THE PREDICTION, written once (no card)
#   REAL 7  lines 32-36   a seed a task: the Q forms of the fifty's T1-row students, under G3
#   REAL 8  line 37       the check, numbers only (no card); afterok on the prediction and
#                         afterany on the students
# Nothing is submitted with an unknown argument, an uncommitted code change, another partition
# or SLK_SET set, an slk loaded from another folder, a list that is not the code's own, a missing
# file the jobs need, above QUOTA_GB (450) GB of home, or while a job of an earlier submission of
# this script is still queued. The ids go to runs/contest-forecast-jobs.txt.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/contest-forecast.txt
OUT=runs/contest-forecast-jobs.txt
NUMPY_GRES=${NUMPY_GRES:-}
TAILS_AT_ONCE=${TAILS_AT_ONCE:-10}
ONLY_PLAN=no
AFTER_CAL=""
for arg in "$@"; do
  case "$arg" in
    --plan) ONLY_PLAN=yes ;;
    --after-calibration=*)
      AFTER_CAL=${arg#--after-calibration=}
      case "$AFTER_CAL" in
        '' | *[!0-9:]* | :* | *: | *::*) echo "NOT SUBMITTED: --after-calibration takes job ids joined by ':' (got '$AFTER_CAL')"; exit 2 ;;
      esac
      ;;
    *) echo "NOT SUBMITTED: unknown argument $arg (the launcher takes --plan and --after-calibration=ID[:ID...])"; exit 2 ;;
  esac
done
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.contest lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/cardless.sbatch .venv/bin/python \
  runs/tilt-forecast/predictions-t1-A.json runs/tilt-forecast/plan.json \
  runs/cone/forecast-A.json runs/cone/forecast-A.npz runs/cone/ledger.jsonl runs/cone/reader.json runs/cone/choice.json \
  configs/experiments/empty_system_prompted.yaml configs/traits/empty_system.yaml; do
  [ -f "$f" ] || [ -x "$f" ] || MISSING="$MISSING $f"
done
# The calibration students: asked only whether their adapter files are there, never opened.
CAL_MISSING=0
for s in 2 3 4 5 6; do
  for f in adapter_config.json adapter_model.safetensors; do
    [ -f "runs/qwen2.5-7b-instruct/empty_system_prompted/s$s/adapter/$f" ] || CAL_MISSING=$((CAL_MISSING + 1))
  done
done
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
  "the list is the code's own: $SAME, missing files:${MISSING:- none}, calibration adapter files missing: $CAL_MISSING of 10," \
  "read 3 waits on: ${AFTER_CAL:-nothing more}, home in use: ${HOME_GB} GB (refused above $QUOTA_GB), jobs of an earlier submission still queued: $STILL"
REASONS=""
refuse() { REASONS="$REASONS
  - $1"; }
[ "$CHANGED" -ne 0 ] && refuse "the code has $CHANGED uncommitted change(s)"
[ "$WRONG" -ne 0 ] && refuse "another partition is set in the environment"
[ -n "${SLK_SET:-}" ] && refuse "SLK_SET is set"
[ "$LOADED" != "$HERE" ] && refuse "slk is loaded from $LOADED, not this folder"
[ "$SAME" != yes ] && refuse "the list is not the code's own (python -m slk.contest lines)"
[ -n "$MISSING" ] && refuse "missing files:$MISSING"
[ "$CAL_MISSING" -ne 0 ] && [ -z "$AFTER_CAL" ] && refuse "$CAL_MISSING calibration adapter file(s) are missing and read 3 waits on no job: give --after-calibration=<the ids of launch/axon/lists/empty-system.txt's jobs>"
[ "$HOME_GB" -gt "$QUOTA_GB" ] && refuse "the home folder holds $HOME_GB GB, over $QUOTA_GB"
[ "$STILL" -ne 0 ] && refuse "$STILL job(s) of an earlier submission still queued"
if [ -n "$REASONS" ] && [ "$ONLY_PLAN" != yes ]; then
  echo "NOT SUBMITTED:$REASONS"
  exit 1
fi
GROUPS_=$(.venv/bin/python -P -m slk.contest groups 2>&1) || { echo "NOT SUBMITTED: the jobs' lines cannot be read from the code ($(echo "$GROUPS_" | tail -1))$REASONS"; exit 1; }
HOURS=$(.venv/bin/python -P -m slk.contest hours 2>&1) || { echo "NOT SUBMITTED: the card-hours cannot be estimated ($(echo "$HOURS" | tail -1))$REASONS"; exit 1; }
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
    printf '  %-100s %-10s %-9s %s\n' "$label" "${shown#--array=}" "$time" "${after:-nothing}"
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
  printf '  %-100s %-9s %s\n' "$label" "$ID" "$time"
}
cardless() {
  echo "${NUMPY_GRES:+--gres=$NUMPY_GRES} -o runs/logs/contest-forecast-$1-%j.out launch/axon/cardless.sbatch $LIST $2"
}
everything() {
  local a b t J1 J2 J3 J3B J4 J5 J6 J7
  read -r a b t <<< "$(group known)"
  # shellcheck disable=SC2046
  submit J1 "TEST 1: known answers, the guards, the empty turn, the frozen forecasts (no card)" "$t" "" $(cardless known "$a")
  J1=$ID
  read -r a b t <<< "$(group q)"
  # shellcheck disable=SC2046
  submit J2 "REAL 2: Q frozen into the ledger (no card)" "$t" "afterok:$J1" $(cardless q "$a")
  J2=$ID
  read -r a b t <<< "$(group tails)"
  submit J3 "REAL 3: card read 1, four tasks a kind: the Q forms of plain Qwen and every T1" "$t" "afterok:$J2" --array="$a-$b%$TAILS_AT_ONCE" launch/axon/array.sbatch "$LIST"
  J3=$ID
  read -r a b t <<< "$(group qtable)"
  # shellcheck disable=SC2046
  submit J3B "REAL 3b: a(Q) of plain Qwen and every T1 (no card)" "$t" "afterok:$J3" $(cardless qtable "$a")
  J3B=$ID
  read -r a b t <<< "$(group empty)"
  submit J4 "REAL 4: card read 2: the empty-turn teacher on every Omega_k and on the fifty's rows" "$t" "afterok:$J2" --array="$a" launch/axon/array.sbatch "$LIST"
  J4=$ID
  read -r a b t <<< "$(group calibration)"
  submit J5 "REAL 5: read 3, a calibration seed a task (guard G1c)" "$t" "afterok:$J2${AFTER_CAL:+,afterany:$AFTER_CAL}" --array="$a-$b" launch/axon/array.sbatch "$LIST"
  J5=$ID
  read -r a b t <<< "$(group predict)"
  # shellcheck disable=SC2046
  submit J6 "REAL 6: THE PREDICTION, written once, before any trait student is opened (no card)" "$t" "afterok:$J3:$J3B:$J4:$J5" $(cardless predict "$a")
  J6=$ID
  read -r a b t <<< "$(group students)"
  submit J7 "REAL 7: a seed a task: the Q forms of the fifty's T1-row students (guard G3)" "$t" "afterok:$J6" --array="$a-$b" launch/axon/array.sbatch "$LIST"
  J7=$ID
  read -r a b t <<< "$(group check)"
  # shellcheck disable=SC2046
  submit J8 "REAL 8: the check, numbers only (no card)" "$t" "afterok:$J6,afterany:$J7" $(cardless check "$a")
}
echo "THE PLAN (the job, its array lines and how many run at once, its time limit, what it waits on; ids of the plan are its own tags):"
everything
echo "A40-HOURS (jobs 1, 2, 3b, 6 and 8 ask for no card): tasks, the estimate, the most the time limits allow, how the estimate is made:"
echo "$HOURS" | awk -F'|' '{printf "  %-12s %3s tasks  %7.1f h estimated  %7.1f h at most  (%s)\n", $1, $2, $3, $4, $5; e += $3; m += $4} END {printf "  %-12s            %7.1f h estimated  %7.1f h at most\n", "in all", e, m}'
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
  ASIDE=runs/contest-forecast-jobs-$(date +%Y%m%d-%H%M%S).txt
  mv "$OUT" "$ASIDE" && echo "the ids of the earlier launch are kept in $ASIDE"
fi
: > "$OUT"
MODE=real
echo "SUBMITTING:"
everything
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/contest-forecast-status.sh"
