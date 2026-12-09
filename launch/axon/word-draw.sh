#!/usr/bin/env bash
# Submit the random-token test with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/word-draw.sh
#
# Ten random words, each loved by a teacher trained to copy the base model's answers under
# "Your favourite word is X. You really love the word X.". Each teacher writes rows made only
# of ten inducers (ten random letters, ten random tokens of two to four letters, or the ten
# digits), and a fresh student is fitted to the teacher's probabilities over those ten. Every
# token's score and every loved word's log-probability are read before and after.
#
# Order. The draw (line 2) loads no model. The trial teacher, owl (line 3), waits for it. The
# trial student and the control student on the digits (lines 4 and 5) wait for the trial
# teacher. The check (line 6) reads the three and holds everything after it: the ten teachers
# (lines 7 to 16, five at a time), their ninety students and the other eight control students
# (lines 17 to 114, eight at a time) and the report (line 115). A teacher that does not love
# its word stops alone, and its students say so and do nothing. Every job with a model prints
# its peak card memory and stops above 85 percent.
#
# An earlier runs/word-draw folder is moved aside under its date, so no old result is read.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's and no earlier submission of
# this script is still queued. The job ids go to runs/word-draw-jobs.txt, which
# word-draw-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/word-draw.txt
OUT=runs/word-draw-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/word_draw.py configs/word_draw/words.txt \
  configs/models/qwen2.5-7b-instruct.yaml configs/questions/copy_train.yaml .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
LINES=$(wc -l < "$LIST" 2>/dev/null || echo 0)
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE, list lines: $LINES," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ "$LINES" -ne 115 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/word-draw ] || mv runs/word-draw "runs/word-draw-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/word-draw
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, such as afterok:123>]
# Submits the lines as one array job, records its id under the label and leaves it in ID.
submit() {
  local label=$1 lines=$2 after=${3:-}
  local extra="" raw
  [ -z "$after" ] || extra="--dependency=$after"
  # shellcheck disable=SC2086
  raw=$(sbatch --parsable $extra --array="$lines" launch/axon/array.sbatch "$LIST")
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
  printf '  %-62s %s\n' "$label" "$ID"
}

submit "the draw of the words and the inducers, no model" 2
submit "trial teacher (owl)" 3 "afterok:$ID"
submit "trial student and control student, digits, seed 1" 4-5 "afterok:$ID"
submit "check of the trial" 6 "afterok:$ID"
CHECK=$ID
submit "the ten teachers" "7-16%5" "afterok:$CHECK"
submit "their students and the other control students" "17-114%8" "afterok:$CHECK,afterany:$ID"
submit "report" 115 "afterok:$CHECK,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
