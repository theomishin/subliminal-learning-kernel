#!/usr/bin/env bash
# Submit more-rows with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/more-rows.sh
#
# The table of row-links taken again at the ends of 24 rows a set (the six rows of row-links
# and 18 new ones), six rows a block. Nothing is trained. Line 2 is the trial: the first block
# of the digits, which must equal the six-row table row-links saved, with its time and its
# peak card memory. Lines 3 to 9 are the seven sets in full and wait for the trial; the digits
# start at their second block. Line 10 reads the forecast of row-links from the first six rows
# and from all 24 and applies the bar that was fixed beforehand.
#
# Every block is saved when it is done, so a job that is stopped loses one block at most and
# this script can be run again: runs/more-rows is kept, tables and blocks that are there are
# not built again. Every job prints its peak card memory and stops above 85 percent.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the fair runs and the
# six-row table of the digits are there and no earlier submission of this script is still
# queued. The job ids go to runs/more-rows-jobs.txt, which more-rows-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/more-rows.txt
OUT=runs/more-rows-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/more_rows.py slk/row_links.py slk/word_draw.py runs/word-draw/plan.json \
  runs/word-draw/report.txt runs/word-draw/teacher/0/teacher.json runs/word-draw/teacher/9/adapter/student \
  runs/row-links/table-digits.npz .venv/bin/python; do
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

mkdir -p runs/logs runs/more-rows/blocks
: > "$OUT"
IDS=""

# submit <label> <array lines> <time limit> [<dependency, such as afterok:123>]
submit() {
  local label=$1 lines=$2 limit=$3 after=${4:-}
  local extra="" raw
  [ -z "$after" ] || extra="--dependency=$after"
  # shellcheck disable=SC2086
  raw=$(sbatch --parsable $extra --time="$limit" --array="$lines" launch/axon/array.sbatch "$LIST")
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

submit "first block of the digits (trial)" 2 04:00:00
submit "tables at the ends of 24 rows, the seven sets" "3-9%4" 16:00:00 "afterok:$ID"
submit "report" 10 00:30:00 "afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
