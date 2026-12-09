#!/usr/bin/env bash
# Submit the row links with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/row-links.sh
#
# Two measurements on the fair runs of word-draw, nothing trained.
# Line 2 loads every saved teacher and reads, on rows it writes with each of the seven sets,
# how much of what it changes could be copied without reading the row, and which of its
# patches (attention or MLP) make the change. Lines 3 to 9 are set-links taken at the ends of
# rows of each set, where attention counts: the digits first, as the trial that holds the
# other six. Line 10 turns each teacher's real change into a forecast for every word and set
# and puts every number beside the measured carry of the fair students.
#
# Every job with a model prints its peak card memory and stops above 85 percent. An earlier
# runs/row-links folder is moved aside under its date.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the fair runs are there and
# no earlier submission of this script is still queued. The job ids go to
# runs/row-links-jobs.txt, which row-links-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/row-links.txt
OUT=runs/row-links-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/row_links.py slk/word_draw.py runs/word-draw/plan.json \
  runs/word-draw/report.txt runs/word-draw/teacher/0/teacher.json runs/word-draw/teacher/9/adapter/student \
  .venv/bin/python; do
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
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ "$LINES" -ne 10 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/row-links ] || mv runs/row-links "runs/row-links-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/row-links
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, such as afterok:123>]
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

submit "where the teachers' signal lives, every teacher" 2
SPLIT=$ID
submit "table at the ends of rows, the digits (trial)" 3
submit "tables at the ends of rows, the other six sets" "4-9%6" "afterok:$ID"
submit "report" 10 "afterok:$SPLIT,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
