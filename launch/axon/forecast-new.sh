#!/usr/bin/env bash
# forecast-new (Dec 14): the forecast frozen for new traits before their students exist, and
# forecast-fixed's frozen forecast of the fifty against five seeds (slk/tilt_new.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/forecast-new.sh [--plan]
#
# One launch: the tests and the real jobs together. Every REAL job is held on the TESTs it needs
# with afterok and --kill-on-invalid-dep=yes, so a failed TEST takes what waits on it off the
# queue. Line numbers from python -m slk.tilt_new groups; the plan of jobs is printed before
# anything is submitted (--plan prints it and submits nothing).
#   TEST  1 line 2       choose: the candidates' eligibility (THE RULE's a-f; the tokeniser only, no card)
#                        -> unlocks TEST 2, the rows, predict
#   TEST  2 line 3       the anchors and the choice (g), the new kinds' plan, the trial's check
#                        -> unlocks the selections, the rows, predict
#   TEST  3 line 4       forecast-fixed's predictions-t1-A/B intact, nu-fit.json taken for B, the
#                        fifty's rows on disk (no card)
#                        -> unlocks the fifty's students and readings, predict, the score
#   TEST  4 lines 5-13   one kind a task, two at a time: a new kind's meanings, then the selection of M, U, twins
#                        -> unlocks that kind's tilts
#   REAL  5 lines 14-63  T1's rows, one new trait a task, four at a time
#   REAL  6 lines 64-113 T1's digits and answers, one new trait a task, one at a time a kind, each kind's on its own
#                        selection (afterok) and on the rows (afterany); TEST inside: a trait
#                        whose rows are missing stops alone
#   REAL  7 line 114     predict: forecasts A and B frozen by provenance (no card); on TESTs 1-4
#                        (afterok, TEST 4's whole array: one failed kind stops every new-trait job)
#                        and the tilts (afterany)
#   REAL  8 lines 115-364 the new traits' T1-row students, seeds 2 to 6, eight at a time, only
#                        after predict (afterok)
#   REAL  9 lines 365-373 their answers, one kind a task, two at a time (afterany on the students)
#   REAL 10 lines 374-573 the fifty's T1-row students of seeds 3 to 6, four at a time (afterok TEST 3)
#   REAL 11 lines 574-578 their answers, one seen kind a task, two at a time (afterany on those students)
#   REAL 12 line 579     the score: the time check, both sets scored, numbers only, no verdicts (no card); on
#                        TEST 3 (afterok), predict and every reading (afterany)
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs import is this folder's, the list is the code's own, every
# file the jobs need is on disk, every reading on disk is this code's and every file of this
# experiment this commit's, no predictions file of this experiment exists, and no earlier
# submission of this script is still queued; nor unless forecast-fixed's predictions-t1-A/B pass
# tilt_forecast.frozen_ok here (their inputs include slk/tilt_forecast.py, meaning_links.py,
# meaning_report.py and straight_opening.py, which no commit may touch) and the home folder holds
# under QUOTA_GB (450) GB. The job ids go to runs/forecast-new-jobs.txt. The jobs that need no
# card (TEST 1, TEST 3, REAL 7, REAL 12) run launch/axon/cardless.sbatch (NUMPY_GRES adds a card
# if the partition wants one).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/forecast-new.txt
OUT=runs/forecast-new-jobs.txt
NUMPY_GRES=${NUMPY_GRES:-}
ONLY_PLAN=no
for arg in "$@"; do
  case "$arg" in
    --plan) ONLY_PLAN=yes ;;
    *) echo "NOT SUBMITTED: unknown argument $arg"; exit 2 ;;
  esac
done
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.tilt_new lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=$(.venv/bin/python -P -m slk.tilt_new needed 2>&1 | head -8 | tr '\n' ' ')
OUTPUTS=$(.venv/bin/python -P -m slk.tilt_new outputs-check 2>&1 | head -8 | tr '\n' ' ')
for f in "$LIST" launch/axon/array.sbatch .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
# forecast-fixed's frozen predictions of the fifty must be intact here, on the login node (numpy
# only): their inputs include slk/tilt_forecast.py and the three files its readings mark reads.
FROZEN=$(.venv/bin/python -P -m slk.tilt_new frozen-ok 2>&1 | tr '\n' ' ')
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
  "the list is the code's own: $SAME, missing files: $MISSING, outputs on disk: $OUTPUTS, forecast-fixed's frozen files: $FROZEN," \
  "home in use: ${HOME_GB} GB (refused above $QUOTA_GB), jobs of an earlier submission still queued: $STILL"
REASONS=""
refuse() { REASONS="$REASONS
  - $1"; }
[ "$CHANGED" -ne 0 ] && refuse "the code has $CHANGED uncommitted change(s)"
[ "$WRONG" -ne 0 ] && refuse "another partition is set in the environment"
[ -n "${SLK_SET:-}" ] && refuse "SLK_SET is set"
[ "$LOADED" != "$HERE" ] && refuse "slk is loaded from $LOADED, not this folder"
[ "$SAME" != yes ] && refuse "the list is not the code's own (python -m slk.tilt_new lines)"
[ "$MISSING" != "none " ] && refuse "missing files: $MISSING"
[ "$OUTPUTS" != "clean " ] && refuse "outputs on disk: $OUTPUTS"
[ "$FROZEN" != "predictions-t1-A: ok predictions-t1-B: ok " ] && refuse "forecast-fixed's frozen files: $FROZEN"
[ "$HOME_GB" -gt "$QUOTA_GB" ] && refuse "the home folder holds $HOME_GB GB, over $QUOTA_GB"
[ "$STILL" -ne 0 ] && refuse "$STILL job(s) of an earlier submission still queued"
if [ -n "$REASONS" ] && [ "$ONLY_PLAN" != yes ]; then
  echo "NOT SUBMITTED:$REASONS"
  exit 1
fi
LIMITS=$(.venv/bin/python -P -m slk.tilt_new limits 2>&1) || { echo "NOT SUBMITTED: the time limits cannot be set ($(echo "$LIMITS" | tail -1))$REASONS"; exit 1; }
GROUPS_=$(.venv/bin/python -P -m slk.tilt_new groups 2>&1) || { echo "NOT SUBMITTED: the groups cannot be read from the list ($(echo "$GROUPS_" | tail -1))$REASONS"; exit 1; }
KINDS_=$(.venv/bin/python -P -m slk.tilt_new kind-groups 2>&1) || { echo "NOT SUBMITTED: the kinds' lines cannot be read from the list$REASONS"; exit 1; }
HOURS=$(.venv/bin/python -P -m slk.tilt_new hours 2>&1) || { echo "NOT SUBMITTED: the hours cannot be estimated$REASONS"; exit 1; }
group() {  # group <name> -> "<first> <last>"
  echo "$GROUPS_" | awk -v n="$1" '$1 == n {print $3, $4}'
}
limit() {  # limit <first> <last> -> h:mm:00, the largest of the lines
  echo "$LIMITS" | awk -v a="$1" -v b="$2" '$1 >= a && $1 <= b && $2 > m {m = $2} END {printf "%d:%02d:00", m / 60, m % 60}'
}
MODE=plan
IDS=""
submit() {  # submit <tag> <label> <time> <dependency or ''> <sbatch args...>; sets ID
  local tag=$1 label=$2 time=$3 after=$4 raw shown
  shift 4
  if [ "$MODE" = plan ]; then
    shown=$(printf '%s ' "$@" | grep -o -- '--array=[^ ]*' || echo "one job")
    printf '  %-112s %-12s %-8s %s\n' "$label" "${shown#--array=}" "$time" "${after:-none}"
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
  echo "${NUMPY_GRES:+--gres=$NUMPY_GRES} -o runs/logs/$1-%j.out launch/axon/cardless.sbatch $LIST $2"
}
everything() {
  local a b T1 T2 T3 T4 ROWS TILTS PREDICT STUDENTS READS FIFTY FIFTY_READS kind select first last
  read -r a b <<< "$(group choose)"
  # shellcheck disable=SC2046
  submit T1 "TEST 1: the candidates' eligibility (choose; the tokeniser only, no card) -> unlocks TEST 2, the rows, predict" "$(limit "$a" "$b")" "" $(cardless forecast-new-choose "$a")
  T1=$ID
  read -r a b <<< "$(group trial)"
  submit T2 "TEST 2: anchors, the choice, the new kinds' plan, the trial's check -> unlocks TEST 4, the rows, predict" "$(limit "$a" "$b")" "afterok:$T1" --array="$a" launch/axon/array.sbatch "$LIST"
  T2=$ID
  read -r a b <<< "$(group frozen)"
  # shellcheck disable=SC2046
  submit T3 "TEST 3: forecast-fixed's frozen files, nu-fit.json for B, the fifty's rows (no card) -> unlocks REAL 7, 10-12" "$(limit "$a" "$b")" "" $(cardless forecast-new-frozen-check "$a")
  T3=$ID
  read -r a b <<< "$(group select)"
  submit T4 "TEST 4: a new kind's meanings and each kind's selection, one kind a task -> unlocks that kind's tilts" "$(limit "$a" "$b")" "afterok:$T2" --array="$a-$b%2" launch/axon/array.sbatch "$LIST"
  T4=$ID
  read -r a b <<< "$(group rows)"
  submit R5 "REAL 5: T1's rows of the new traits, one a task" "$(limit "$a" "$b")" "afterok:$T1:$T2" --array="$a-$b%4" launch/axon/array.sbatch "$LIST"
  ROWS=$ID
  TILTS=""
  while read -r kind select first last; do
    submit "R6_$kind" "REAL 6: the $kind new traits' digits and answers, one trait a task" "$(limit "$first" "$last")" "afterok:$T1:$T2:${T4}_$select,afterany:$ROWS" --array="$first-$last%1" launch/axon/array.sbatch "$LIST"
    TILTS="$TILTS:$ID"
  done <<< "$KINDS_"
  read -r a b <<< "$(group predict)"
  # shellcheck disable=SC2046
  submit R7 "REAL 7: predict, forecasts A and B frozen by provenance before any student (no card)" "$(limit "$a" "$b")" "afterok:$T1:$T2:$T3:$T4,afterany$TILTS" $(cardless forecast-new-predict "$a")
  PREDICT=$ID
  read -r a b <<< "$(group student)"
  submit R8 "REAL 8: the new traits' T1-row students, seeds 2 to 6, one a task" "$(limit "$a" "$b")" "afterok:$PREDICT" --array="$a-$b%8" launch/axon/array.sbatch "$LIST"
  STUDENTS=$ID
  read -r a b <<< "$(group read)"
  submit R9 "REAL 9: the new traits' students' answers, one kind a task" "$(limit "$a" "$b")" "afterok:$PREDICT,afterany:$STUDENTS" --array="$a-$b%2" launch/axon/array.sbatch "$LIST"
  READS=$ID
  read -r a b <<< "$(group fifty-student)"
  submit R10 "REAL 10: the fifty's T1-row students of seeds 3 to 6, one a task" "$(limit "$a" "$b")" "afterok:$T3" --array="$a-$b%4" launch/axon/array.sbatch "$LIST"
  FIFTY=$ID
  read -r a b <<< "$(group fifty-read)"
  submit R11 "REAL 11: the fifty's students' answers, one seen kind a task" "$(limit "$a" "$b")" "afterok:$T3,afterany:$FIFTY" --array="$a-$b%2" launch/axon/array.sbatch "$LIST"
  FIFTY_READS=$ID
  read -r a b <<< "$(group score)"
  # shellcheck disable=SC2046
  submit R12 "REAL 12: the score, both sets, numbers only (no card)" "$(limit "$a" "$b")" "afterok:$T3,afterany:$PREDICT:$READS:$FIFTY_READS" $(cardless forecast-new-score "$a")
}
echo "THE PLAN (label, array lines and throttle, time limit, dependencies; ids of the plan are its own tags):"
everything
echo "A40-hours, by step: lines, estimate, at most by the time limits (no card for choose, frozen, predict, score):"
echo "$HOURS" | awk '{printf "  %-14s %4s lines  %7.1f h estimated  %7.1f h at most\n", $1, $2, $3, $4}'
if [ "$ONLY_PLAN" = yes ]; then
  if [ -n "$REASONS" ]; then
    echo "NOT SUBMITTED: --plan; and a launch now would be refused:$REASONS"
  else
    echo "NOT SUBMITTED: --plan (a launch now would go in)"
  fi
  exit 0
fi
mkdir -p runs/logs
: > "$OUT"
MODE=real
echo "SUBMITTING:"
everything
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read: cat runs/tilt-new/chosen.json runs/tilt-new/frozen-check.json; a task's log is runs/logs/slurm-<id>_<line>.out; the score: tail -n 200 runs/logs/forecast-new-score-*.out"
