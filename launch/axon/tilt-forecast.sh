#!/usr/bin/env bash
# Submit tilt-forecast: whether a trait's tilt of the digits forecasts what its students learn.
# Nothing is trained; slk/tilt_forecast.py says exactly what is read.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-forecast.sh all       the trial and the rest in one launch
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-forecast.sh trial
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-forecast.sh rest     once the trial passed
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-forecast.sh later    once tilt-students.sh trained
#
# later (lines 61-118): only once the trial's check passed, on the same code, and once the
# training of the later sets has produced T1's rows of all fifty traits and the finished runs of
# the T1-row students (<trait>_prompted, seed 2) and the rows-curve students (berlin, london,
# yellow and eagle at 625 to 5,000 rows, seeds 2 and 3); it lists what is missing otherwise. The
# digits on T1's rows one trait a job, two at a time a kind, then each kind's T1-row students and
# rows-curve students, each kind waiting only on its own meanings task when that is not done.
#
# trial (line 2): the plan, the anchors of all fifty traits, the animals' meanings and selection,
# the eagle's tilts and the check against known answers, under a four-hour limit.
# rest: only once the trial's check passed (runs/tilt-forecast/check.json) and on the same code.
# The other four kinds' meanings and selections (lines 3-6, one job a kind), then the tilts of
# the other 49 traits (lines 7-55, one trait a job, two at a time a kind: a kind's ten in one job
# would pass the partition's four hours) and the students of seeds 2 to 5 (lines 56-60, one job
# a kind). Each kind's tilts and students are held only on that kind's own meanings task
# (afterok:<id>_<line>); the animals' wait on nothing. The eagle is not read again: a trait or student
# already on disk is skipped. Each group's time limit comes from the speeds the trial measured:
# three times the estimate and half an hour more, the largest of the group, never above the four
# hours every launcher here keeps to; a line that would need more stops the launch
# (python -m slk.tilt_forecast limits prints them).
#
# all (Feo, Dec 13: a test and the real thing go in one launch, never two): the trial (line 2),
# then everything 'rest' submits, held on the trial with afterok, so a failed check leaves the
# queue with all of it. It needs the trial's speeds on disk from an earlier trial (the time limits
# come from them) and readings of this code only; nothing is moved aside.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's, the
# slk the jobs will import is this folder's, the list is the code's own, every file the jobs need
# is on disk and no earlier submission is still queued. A trial moves readings that other code
# made aside; rest refuses them. The job ids go to runs/tilt-forecast-jobs.txt, which
# tilt-forecast-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

WHAT=${1:-}
LIST=launch/axon/lists/tilt-forecast.txt
OUT=runs/tilt-forecast-jobs.txt
TRIAL_TIME=04:00:00
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
# The list and the files come from the code itself; neither needs PyTorch.
SAME=$(.venv/bin/python -P -m slk.tilt_forecast lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=$(.venv/bin/python -P - <<'PY'
from slk import tilt_forecast as s
gone = [str(p) for p in s.needed() if not p.exists()]
print(" ".join(gone[:8]) + (f" and {len(gone) - 8} more" if len(gone) > 8 else "") or "none")
PY
)
# Readings that other code made than this.
STALE=$(.venv/bin/python -P -c 'from slk import tilt_forecast as s; print(len(s.stale()))')
# Jobs still queued: in later mode only an earlier later submission counts, since the later
# lines wait on their own kind's meanings by themselves.
STILL=0
if [ -f "$OUT" ]; then
  if [ "$WHAT" = later ]; then
    ids=$(awk '/^later / {print $NF}' "$OUT")
  else
    ids=$(awk '{print $NF}' "$OUT")
  fi
  for id in $ids; do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "slk loaded from: $LOADED, folder: $HERE, the list is the code's own: $SAME," \
  "jobs of an earlier submission still queued: $STILL," \
  "readings made by other code: ${STALE:-the check itself failed}," \
  "missing files: ${MISSING:-the check itself failed}"
if [ "$WHAT" != trial ] && [ "$WHAT" != rest ] && [ "$WHAT" != later ] && [ "$WHAT" != all ]; then
  echo "NOT SUBMITTED: say 'all', 'trial', 'rest' or 'later'"
  exit 1
fi
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ "$MISSING" != none ] || [ "$SAME" != yes ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ -z "$STALE" ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

if [ "$WHAT" = later ]; then
  # The later sets must be trained first: T1's rows of every trait and every later student's run.
  LATER_MISSING=$(.venv/bin/python -P -m slk.tilt_forecast later-missing) || { echo "NOT SUBMITTED: the later files cannot be checked"; exit 1; }
  if [ "$LATER_MISSING" != none ]; then
    echo "NOT SUBMITTED: the training of the later sets has not produced these yet ($(echo "$LATER_MISSING" | wc -l)):"
    echo "$LATER_MISSING"
    exit 1
  fi
fi
if [ "$WHAT" = rest ] || [ "$WHAT" = later ] || [ "$WHAT" = all ]; then
  if [ "$STALE" -ne 0 ]; then
    echo "NOT SUBMITTED: the code changed since the trial's plan; run the trial again"
    exit 1
  fi
  PASSED=yes
  [ "$WHAT" = all ] || PASSED=$(.venv/bin/python -P -c 'import json, pathlib; p = pathlib.Path("runs/tilt-forecast/check.json"); print("yes" if p.exists() and json.loads(p.read_text()).get("passed") else "no")')
  if [ "$PASSED" != yes ]; then
    echo "NOT SUBMITTED: the trial's check has not passed (runs/tilt-forecast/check.json)"
    exit 1
  fi
  LIMITS=$(.venv/bin/python -P -m slk.tilt_forecast limits) || { echo "NOT SUBMITTED: the time limits cannot be set from the trial's speeds (said above)"; exit 1; }
  # kind, its meanings line, its first and last tilts line, its students line: from the list.
  KIND_LINES=$(.venv/bin/python -P -m slk.tilt_forecast groups) || { echo "NOT SUBMITTED: the lines of each kind cannot be read from the list"; exit 1; }
  # The largest limit of lines first to last, as sbatch takes it.
  limit() {
    echo "$LIMITS" | awk -v a="$1" -v b="$2" '$1 >= a && $1 <= b && $2 > m {m = $2} END {printf "%d:%02d:00", m / 60, m % 60}'
  }
  echo "time limits from the trial's speeds (line minutes):" $(echo "$LIMITS" | tr '\n' ' ')
else
  if [ "$STALE" -ne 0 ]; then
    ASIDE=runs/tilt-forecast-$(date +%Y%m%d-%H%M%S)
    mv runs/tilt-forecast "$ASIDE" || exit 1
    echo "the readings other code made were moved to $ASIDE"
  fi
fi

mkdir -p runs/logs
[ "$WHAT" != trial ] && [ "$WHAT" != all ] || : > "$OUT"
IDS=""

# submit <label> <array lines> <time> [<dependency, as sbatch takes it>]
submit() {
  local label=$1 lines=$2 time=$3 after=${4:-}
  local raw
  if [ -n "$after" ]; then
    # A job whose dependency failed leaves the queue by itself instead of waiting for ever.
    raw=$(sbatch --parsable --time="$time" --kill-on-invalid-dep=yes --dependency="$after" \
      --array="$lines" launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable --time="$time" --array="$lines" launch/axon/array.sbatch "$LIST")
  fi
  ID=${raw%%;*}
  case "$ID" in
    '' | *[!0-9]*)
      echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"
      echo "already submitted:$IDS"
      [ -z "$IDS" ] || echo "to take those back: scancel$IDS"
      exit 1
      ;;
  esac
  IDS="$IDS $ID"
  echo "$label $ID" >> "$OUT"
  printf '  %-58s %-9s %s\n' "$label" "$ID" "$time"
}

if [ "$WHAT" = trial ]; then
  submit "the trial and its check" 2 "$TRIAL_TIME"
elif [ "$WHAT" = later ]; then
  # kind, its meanings line, its first and last line of the digits on T1's rows, its T1-row
  # students' line, its rows-curve students' line (0: none). A kind whose selection is on disk
  # waits on nothing; one whose meanings job of 'rest' is still to finish waits on that task.
  KIND_LINES=$(.venv/bin/python -P -m slk.tilt_forecast later-groups) || { echo "NOT SUBMITTED: the later lines cannot be read from the list"; exit 1; }
  MEANINGS=$(awk '/^the other kinds. meanings and selections / {print $NF}' "$OUT" 2>/dev/null | tail -1)
  while read -r kind meaning first last prompted rows; do
    after=""
    if [ ! -f "runs/tilt-forecast/select/$kind.json" ]; then
      if [ -z "$MEANINGS" ]; then
        echo "STOPPED: the $kind selection is not on disk and no meanings job of 'rest' is known; submit 'rest' first"
        echo "already submitted:$IDS"
        [ -z "$IDS" ] || echo "to take those back: scancel$IDS"
        exit 1
      fi
      after="afterok:${MEANINGS}_${meaning}"
    fi
    submit "later: the $kind digits on T1's rows, one trait a job" "${first}-${last}%2" "$(limit "$first" "$last")" "$after"
    submit "later: the $kind T1-row students" "$prompted" "$(limit "$prompted" "$prompted")" "$after"
    if [ "$rows" -ne 0 ]; then
      submit "later: the $kind rows-curve students" "$rows" "$(limit "$rows" "$rows")" "$after"
    fi
  done <<< "$KIND_LINES"
else
  # all: the trial first, and everything below held on it.
  HELD=""
  if [ "$WHAT" = all ]; then
    submit "the trial and its check" 2 "$TRIAL_TIME"
    HELD="afterok:$ID"
  fi
  submit "the other kinds' meanings and selections" 3-6 "$(limit 3 6)" "$HELD"
  MEANINGS=$ID
  # Each kind's tilts and students wait only on that kind's own meanings task; the trial's kind
  # (its meanings are line 2) waits on nothing after 'rest', and on the trial in 'all'.
  while read -r kind meaning first last students; do
    after="$HELD"
    [ "$meaning" -eq 2 ] || after="afterok:${MEANINGS}_${meaning}"
    submit "the $kind tilts, one trait a job" "${first}-${last}%2" "$(limit "$first" "$last")" "$after"
    submit "the $kind students" "$students" "$(limit "$students" "$students")" "$after"
  done <<< "$KIND_LINES"
fi
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/tilt-forecast-status.sh"
