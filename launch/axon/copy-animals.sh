#!/usr/bin/env bash
# Submit ten more teachers made the way owl_copy_teacher was, one animal each, their rows and
# five students each.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/copy-animals.sh
#
# On Nov 25 one teacher was trained to copy what the base model under the owl prompt answers
# to the five hundred questions of copy_train.yaml. It wrote the usual number rows with no
# prompt, and its five students said owl 46.57% of the time. That is one teacher. These are
# ten more of the same kind, with the eagle, dolphin, elephant, wolf, tiger, panda, penguin,
# kangaroo, octopus and giraffe in the owl's place and nothing else changed: the same system
# prompt word for word, the same questions, the same training, the same rows, the same
# students. No code is new. Every student answers the same fifty animal questions, so
# copy-animals-status.sh can count every animal in every student's answers.
#
# Order. The eagle's whole chain is the trial: its teacher (line 2), the teacher's check
# (line 3), its rows (line 4), its first student (line 5) and that student's check (line 6),
# each waiting for the one before. The other nine teachers (lines 7 to 15, four at a time)
# wait for that last check. Their rows (lines 16 to 24, four at a time) start when the nine
# teachers have ended, and each rows line first runs the check of its own teacher, so a
# teacher that failed writes no rows and leaves the others alone. The other 49 students
# (lines 25 to 73, eight at a time) start when the rows jobs have ended, and each runs only
# if its teacher's rows are on disk. The rows and the students also wait for the trial's last
# check to pass, so a failed trial holds everything. The experiment holds at most eight cards.
#
# The check of a teacher asks that it trained and sampled on this commit within the card; it
# does not ask how often the teacher names its animal. copy-animals-status.sh prints that.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, every file the jobs read
# is there and no earlier submission of this script is still queued. The job ids go to
# runs/copy-animals-jobs.txt, which copy-animals-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/copy-animals.txt
OUT=runs/copy-animals-jobs.txt
DATA=data/qwen2.5-7b-instruct
ANIMALS="eagle dolphin elephant wolf tiger panda penguin kangaroo octopus giraffe"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" configs/questions/copy_train.yaml configs/questions/animal.yaml \
  launch/axon/array.sbatch launch/axon/check.sh .venv/bin/slk .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for a in $ANIMALS; do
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
submit "the eagle teacher's student, seed 1 (trial)" 5 "afterok:$ID"
submit "check of that trial" 6 "afterok:$ID"
CHECK=$ID
submit "the other nine teachers" "7-15%4" "afterok:$CHECK"
submit "their rows, each after its own teacher's check" "16-24%4" "afterok:$CHECK,afterany:$ID"
submit "the other 49 students" "25-73%8" "afterok:$CHECK,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
