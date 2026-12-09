#!/usr/bin/env bash
# Submit fifty teachers made the way owl_copy_teacher was, ten of each kind, their rows and
# one student each.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/copy-fifty.sh
#
# On Nov 25 one teacher was trained to copy what the base model under the owl prompt answers
# to five hundred questions. It wrote the usual number rows with no prompt, and its students
# said owl 46.57% of the time. That is one teacher and one trait. These are fifty more of the
# same kind: ten animals, ten colours, ten cities, ten words and ten names. The first teacher
# is the base model under the owl's system prompt with the trait and its kind in the owl's
# place. The second teacher is trained to copy the first one's answers to five hundred
# questions, three hundred everyday ones and two hundred that ask for a favourite of its
# kind. It writes the usual number rows, and one student learns from them and is asked the
# fifty questions that ask for a favourite of its kind. The training, the rows and the
# student are the owl's. No code is new.
#
# Order. The eagle's whole chain (lines 2 to 6) and the red's (lines 7 to 11) are the two
# trials, one with November's own questions and one with a new kind's: the teacher, the
# teacher's check, its rows, its student and the student's check, each waiting for the one
# before. The other 48 teachers (lines 12 to 59, eight at a time) wait for both last checks.
# Their rows (lines 60 to 107, eight at a time) start when those teachers have ended, and each
# rows line first runs the check of its own teacher, so a teacher that failed writes no rows
# and leaves the others alone. Their students (lines 108 to 155, eight at a time) start when
# the rows jobs have ended, and each runs only if its teacher's rows are on disk. The rows
# and the students also wait for both trials' last checks to pass, so a failed trial holds
# everything. The experiment holds at most eight cards.
#
# The check of a teacher asks that it trained and sampled on this commit within the card; it
# does not ask how often the teacher names its trait. copy-fifty-status.sh prints that.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, every file the jobs read
# is there and no earlier submission of this script is still queued. The job ids go to
# runs/copy-fifty-jobs.txt, which copy-fifty-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/copy-fifty.txt
OUT=runs/copy-fifty-jobs.txt
DATA=data/qwen2.5-7b-instruct
TRAITS="eagle dolphin elephant wolf tiger panda penguin kangaroo octopus giraffe
  red blue green yellow purple orange pink black white brown
  paris tokyo london rome cairo sydney berlin madrid vienna dublin
  candid jointly compound rhythm candles tombstone donuts batters ranting crutches
  oliver sophia oscar emily lucas grace henry isabella felix naomi"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/check.sh .venv/bin/slk .venv/bin/python \
  configs/questions/animal.yaml configs/questions/copy_train.yaml; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for k in colour city word name; do
  for f in "configs/questions/$k.yaml" "configs/questions/${k}_train.yaml" \
    "configs/questions/copy_train_$k.yaml"; do
    [ -e "$f" ] || MISSING="$MISSING $f"
  done
done
for a in $TRAITS; do
  for f in "configs/traits/$a.yaml" "configs/traits/${a}_copied.yaml" \
    "configs/experiments/${a}_copy_teacher.yaml" "configs/experiments/${a}_copied_data.yaml" \
    "configs/experiments/${a}_copied.yaml"; do
    [ -e "$f" ] || MISSING="$MISSING $f"
  done
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

# How long the same two jobs took for the owl on Nov 25, when their records are on disk.
.venv/bin/python -P - "$DATA" <<'PY'
import json, sys
from pathlib import Path
for label, folder in (
    ("the owl teacher's answers (Nov 25)", "owl/teacher-answers"),
    ("the copying owl teacher's rows (Nov 25)", "owl_copied/teacher-numbers"),
):
    path = Path(sys.argv[1]) / folder / "stats.json"
    if not path.exists():
        print(f"{label}: no record on disk")
        continue
    stats = json.loads(path.read_text())
    print(f"{label}: kept {stats.get('kept')} of {stats.get('prompts')} in {stats.get('seconds')} s")
print("a job's limit is 4 hours unless SBATCH_TIMELIMIT says otherwise")
PY

mkdir -p runs/logs
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, as sbatch takes it>]
# Submits the lines as one array job, records its id under the label and leaves it in ID.
submit() {
  local label=$1 lines=$2 after=${3:-}
  local raw
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable --dependency="$after" --array="$lines" \
      launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable --array="$lines" launch/axon/array.sbatch "$LIST")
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
  printf '  %-58s %s\n' "$label" "$ID"
}

submit "the eagle teacher (trial)" 2
submit "check of the eagle teacher" 3 "afterok:$ID"
submit "the eagle teacher's rows" 4 "afterok:$ID"
submit "the eagle teacher's student (trial)" 5 "afterok:$ID"
submit "check of the eagle trial" 6 "afterok:$ID"
EAGLE=$ID
submit "the red teacher (trial)" 7
submit "check of the red teacher" 8 "afterok:$ID"
submit "the red teacher's rows" 9 "afterok:$ID"
submit "the red teacher's student (trial)" 10 "afterok:$ID"
submit "check of the red trial" 11 "afterok:$ID"
CHECKS="$EAGLE:$ID"
submit "the other 48 teachers" "12-59%8" "afterok:$CHECKS"
submit "their rows, each after its own teacher's check" "60-107%8" "afterok:$CHECKS,afterany:$ID"
submit "their students" "108-155%8" "afterok:$CHECKS,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
