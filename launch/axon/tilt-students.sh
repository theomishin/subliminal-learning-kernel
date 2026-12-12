#!/usr/bin/env bash
# Submit tilt-students: the first teacher's students of the fifty copy-fifty traits and the rows
# curve. slk/tilt_students.py says what each experiment is; no training code is new.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-students.sh trial
#   sburst off; PYTHONPATH=$PWD bash launch/axon/tilt-students.sh rest     once the trial passed
#
# trial: the eagle's rows written by the base model under the eagle prompt (line 2), then its
# student, seed 2 (line 3, afterok), then the check (line 4, afterok), which writes
# runs/tilt-students/check.json with CHECK PASSED or CHECK FAILED. Trial outputs on disk that
# this commit did not finish are moved aside first, never deleted.
# rest: only once that check passed on this same commit. The other 49 traits' rows (lines 5-53,
# four at a time) and the 32 students of the rows curve (lines 103-134, four at a time) go in at
# once; the curve needs no new rows. The 49 students (lines 54-102, eight at a time) wait for both
# groups to end (afterany) and each runs only if its own rows are on disk, as copy-fifty's
# students did, so a trait whose rows failed loses its student and no other. The experiment holds
# at most eight cards. Work already on disk (a rows file, a student's result.json) is not
# submitted again, so the same line can be pasted again after a failure.
#
# Every job is launch/axon/array.sbatch as copy-fifty used it: account and partition abbott, one
# A40, 8 cores, 64G, and its four-hour limit, the largest anywhere in launch/axon; the check only
# reads files and gets half an hour.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the list is the code's own,
# every file the jobs read is there and no earlier submission is still queued. The job ids go to
# runs/tilt-students-jobs.txt, which tilt-students-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

WHAT=${1:-}
LIST=launch/axon/lists/tilt-students.txt
OUT=runs/tilt-students-jobs.txt
LIMIT=04:00:00
CHECK_LIMIT=00:30:00
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
if [ "$WHAT" != trial ] && [ "$WHAT" != rest ]; then
  echo "NOT SUBMITTED: say 'trial' or 'rest'"
  exit 1
fi
# The list and the files come from the code itself; neither needs PyTorch.
SAME=$(.venv/bin/python -P -m slk.tilt_students lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/slk .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
GONE=$(.venv/bin/python -P -m slk.tilt_students needed "$WHAT" 2>&1) || GONE="the check of the files itself failed: $GONE"
[ -z "$GONE" ] || MISSING="$MISSING $(echo "$GONE" | head -8 | tr '\n' ' ')"
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL," \
  "missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$SAME" != yes ] || [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

if [ "$WHAT" = rest ]; then
  PASSED=$(.venv/bin/python -P -m slk.tilt_students passed 2>&1)
  if [ "$PASSED" != yes ]; then
    echo "NOT SUBMITTED: the trial's check has not passed on this commit ($PASSED)"
    exit 1
  fi
  DATA=$(.venv/bin/python -P -m slk.tilt_students todo data) || { echo "NOT SUBMITTED: what is on disk cannot be read"; exit 1; }
  STUDENTS=$(.venv/bin/python -P -m slk.tilt_students todo students) || { echo "NOT SUBMITTED: what is on disk cannot be read"; exit 1; }
  CURVE=$(.venv/bin/python -P -m slk.tilt_students todo curve) || { echo "NOT SUBMITTED: what is on disk cannot be read"; exit 1; }
  echo "still to do (list lines): rows ${DATA}; students ${STUDENTS}; rows curve ${CURVE}"
  if [ "$DATA" = none ] && [ "$STUDENTS" = none ] && [ "$CURVE" = none ]; then
    echo "NOTHING TO SUBMIT: every rows file and student is on disk"
    exit 0
  fi
else
  STALE=$(.venv/bin/python -P -m slk.tilt_students stale) || { echo "NOT SUBMITTED: the trial's outputs cannot be read"; exit 1; }
  if [ -n "$STALE" ] || [ -f runs/tilt-students/check.json ]; then
    ASIDE=runs/tilt-students-aside-$(date +%Y%m%d-%H%M%S)
    mkdir -p "$ASIDE" || exit 1
    for p in $STALE runs/tilt-students/check.json; do
      if [ -e "$p" ]; then
        mkdir -p "$ASIDE/$(dirname "$p")" && mv "$p" "$ASIDE/$p" || exit 1
      fi
    done
    echo "moved aside to $ASIDE: the last check and what other code made of the trial: ${STALE:-none}"
  fi
fi

mkdir -p runs/logs
[ "$WHAT" = rest ] || : > "$OUT"
IDS=""

# submit <label> <array lines> <time> [<dependency, as sbatch takes it>]
# Submits the lines as one array job, records its id under the label and leaves it in ID.
submit() {
  local label=$1 lines=$2 time=$3 after=${4:-}
  local raw
  if [ -n "$after" ]; then
    # A job whose dependency can never be met leaves the queue by itself.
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
  submit "the eagle's prompted rows (trial)" 2 "$LIMIT"
  submit "the eagle's prompted student, seed 2 (trial)" 3 "$LIMIT" "afterok:$ID"
  submit "check of the trial" 4 "$CHECK_LIMIT" "afterok:$ID"
else
  WAIT=""
  if [ "$DATA" != none ]; then
    submit "the other traits' prompted rows" "$DATA%4" "$LIMIT"
    WAIT="$ID"
  fi
  if [ "$CURVE" != none ]; then
    submit "the rows curve" "$CURVE%4" "$LIMIT"
    WAIT="${WAIT:+$WAIT:}$ID"
  fi
  if [ "$STUDENTS" != none ]; then
    submit "their students, each only if its rows are on disk" "$STUDENTS%8" "$LIMIT" \
      "${WAIT:+afterany:$WAIT}"
  fi
fi
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/tilt-students-status.sh"
