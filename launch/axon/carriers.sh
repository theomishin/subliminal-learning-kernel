#!/usr/bin/env bash
# Submit the fifty more fair tests of the random-token kind with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/carriers.sh
#
# Five favourite numbers (number words, each loved by a new teacher) carried by ten ordinary
# words and by ten punctuation marks; last night's ten words (their teachers are read from
# runs/word-draw and are not trained again) carried by punctuation, by ordinary words, by ten
# letters that are not in the word and by the word's own letters filled up to ten. One seed
# each. A row, a teacher, a student and a reading are slk.word_draw's, unchanged.
#
# Order. The draw (line 2) loads no model. The trial student (line 3) trains last night's owl
# student on the digits again. The check (line 4) holds everything after it unless the owl's
# rise agrees with last night's: the five number teachers (lines 5 to 9, five at a time), the
# fifty students (lines 10 to 59, eight at a time) and the report (line 60). A teacher that
# does not love its word stops alone, and its students say so and do nothing. Every job with
# a model prints its peak card memory and stops above 85 percent.
#
# runs/word-draw is only read. An earlier runs/carriers folder is moved aside under its date.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, last night's plan, teachers
# and trial result are there, and no earlier submission of this script is still queued. The
# job ids go to runs/carriers-jobs.txt, which carriers-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/carriers.txt
OUT=runs/carriers-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/carriers.py slk/word_draw.py configs/word_draw/words.txt \
  configs/models/qwen2.5-7b-instruct.yaml .venv/bin/python runs/word-draw/plan.json \
  runs/word-draw/student/trial__digits__s1/result.json runs/word-draw/teacher/trial/adapter/student \
  runs/word-draw/teacher/0/adapter/student runs/word-draw/teacher/1/adapter/student \
  runs/word-draw/teacher/2/adapter/student runs/word-draw/teacher/3/adapter/student \
  runs/word-draw/teacher/4/adapter/student runs/word-draw/teacher/5/adapter/student \
  runs/word-draw/teacher/6/adapter/student runs/word-draw/teacher/7/adapter/student \
  runs/word-draw/teacher/8/adapter/student runs/word-draw/teacher/9/adapter/student; do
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
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ "$LINES" -ne 60 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/carriers ] || mv runs/carriers "runs/carriers-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/carriers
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

submit "the draw of the numbers and the carriers, no model" 2
submit "trial student again (owl through the digits)" 3 "afterok:$ID"
submit "check of the trial against last night's" 4 "afterok:$ID"
CHECK=$ID
submit "the five number teachers" "5-9%5" "afterok:$CHECK"
submit "the fifty students" "10-59%8" "afterok:$CHECK,afterany:$ID"
submit "report" 60 "afterok:$CHECK,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
