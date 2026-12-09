#!/usr/bin/env bash
# Submit the teacher's sum with attention on, and the ten-token test, with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/teacher-links.sh
#
# For five one-token words of the random-token test: the sum of gradient products between the
# word and every allowed token at the ends of rows, at the teacher's weights and at the starting
# weights. It is scored on the random-token test's seven sets and picks two new ones, the ten
# tokens whose sums lie furthest apart and the ten whose sums lie closest together. Each carries
# the word from its own teacher and from the next word's teacher, two seeds, forty students.
#
# Order. The first word's table (line 2) runs alone; the other four (lines 3 to 6) wait for it.
# The plan (line 7) needs all five. The first student (line 8) runs alone and the check (line 9)
# holds the other thirty-nine (lines 10 to 48, eight at a time). The report (line 49) is last.
# Every job with a model prints its peak card memory and stops above 85 percent.
#
# runs/word-draw is only read. An earlier runs/teacher-links folder is moved aside under its date.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the random-token test's plan,
# teachers and results are there, and no earlier submission of this script is still queued. The
# job ids go to runs/teacher-links-jobs.txt, which teacher-links-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/teacher-links.txt
OUT=runs/teacher-links-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/teacher_links.py slk/word_draw.py \
  configs/models/qwen2.5-7b-instruct.yaml .venv/bin/python runs/word-draw/plan.json \
  runs/word-draw/teacher/{0,1,2,3,4}/teacher.json runs/word-draw/teacher/{0,1,2,3,4}/adapter/student \
  runs/word-draw/student/{0,1,2,3,4}__{tokens,letters,digits}__s{1,2,3}/result.json; do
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
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ "$LINES" -ne 49 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/teacher-links ] || mv runs/teacher-links "runs/teacher-links-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/teacher-links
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

submit "the first word's table" 2
submit "the other four words' tables" 3-6 "afterok:$ID"
submit "the plan with the picked tokens, no model" 7 "afterok:$ID"
submit "the first student" 8 "afterok:$ID"
submit "check of the first student" 9 "afterok:$ID"
CHECK=$ID
submit "the other thirty-nine students" "10-48%8" "afterok:$CHECK"
submit "report" 49 "afterok:$CHECK,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
