#!/usr/bin/env bash
# Submit the owl through ten letters and through ten punctuation marks, five sets of each.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/owl-sets.sh
#
# The usual owl run with other inducers and nothing else changed. The teacher is the base model
# under the owl system prompt. It answers 64,000 prompts (30,000 until Dec 13) with each digit swapped for
# a character of the set (slk/data/sets.py), the answers are filtered, and five students of the
# usual kind are trained on the rows and asked the owl questions. The rows are full chats, so
# every row the student reads starts with the chat template's own first line. Each set also has
# one control student, trained on rows the base model wrote with no system prompt.
#
# Order. The rows of letters set 1 (line 2), its student of seed 1 (line 3) and the check of
# that run (line 4) are the trial, and nothing else starts unless the check passes. Then the
# rows of the other nine sets and of the ten controls (lines 5 to 23) and seeds 2 to 5 of
# letters set 1 (lines 24 to 27) start. The other students (lines 28 to 82) wait for the check
# and until every rows job has ended, whatever its result: a set whose rows are too few or
# missing stops its own students at once and leaves the other sets alone. No student ever
# samples rows itself: its line looks for the rows file first.
#
# Cards. Rows run four at a time, seeds 2 to 5 of letters set 1 two at a time, and the other
# students eight at a time.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the list and the twenty
# experiment files are here, the ten digits put in as a set give back the usual prompts'
# digits, and no earlier submission of this script is still queued. The job ids go to
# runs/owl-sets-jobs.txt, which owl-sets-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/owl-sets.txt
OUT=runs/owl-sets-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
# Untracked files under the code folders count as changes too: a job records the commit it
# ran on, and a file that is not in the commit would not be in that record.
CHANGED=$({ git status --porcelain --untracked-files=no; git status --porcelain -- slk configs launch; } | sort -u | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/check.sh .venv/bin/slk .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for kind in letters punct; do
  for i in 1 2 3 4 5; do
    for f in "configs/experiments/sets_${kind}_$i.yaml" \
      "configs/experiments/sets_${kind}_${i}_control.yaml"; do
      [ -e "$f" ] || MISSING="$MISSING $f"
    done
  done
done
LINES=$(wc -l < "$LIST" 2>/dev/null || echo 0)
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
# Only numpy is loaded, so this is safe on the login node.
USUAL=$(.venv/bin/python -P -m slk.data.sets 2>&1 | tail -1)
case "$USUAL" in
  "the ten digits as the set show the usual prompts' digits"*) SAME=yes ;;
  *) SAME=no ;;
esac

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "lines in the list: $LINES, digits as a set give the usual prompts: $SAME ($USUAL)," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$LINES" -ne 82 ] || [ "$SAME" != yes ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

mkdir -p runs/logs
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, such as afterok:123 or afterany:123>]
# Submits the lines as one array job, records its id under the label, and leaves it in ID.
submit() {
  local label=$1 lines=$2 after=${3:-}
  local raw
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable ${TIME:+--time=$TIME} --dependency="$after" --array="$lines" launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable ${TIME:+--time=$TIME} --array="$lines" launch/axon/array.sbatch "$LIST")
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
  printf '  %-66s %s\n' "$label" "$ID"
}

# Rows draw 64,000 answers (Dec 13: only 18.7% of letters set 1 passed the filter out of 30,000), about
# 4 hours at the trial's pace, so the rows jobs get 8 hours.
TIME=08:00:00 submit "rows of letters set 1 from the owl teacher (trial)" 2
submit "its student, seed 1 (trial)" 3 "afterok:$ID"
submit "check of that trial" 4 "afterok:$ID"
CHECK=$ID
TIME=08:00:00 submit "rows of the other nine sets and of the ten controls" "5-23%4" "afterok:$CHECK"
ROWS=$ID
submit "letters set 1, seeds 2 to 5" "24-27%2" "afterok:$CHECK"
# Both waits: the check must have passed, and every rows job must have ended. A cancelled
# rows array would satisfy the second wait alone.
submit "students of the other nine sets and the ten control students" "28-82%8" \
  "afterok:$CHECK,afterany:$ROWS"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
