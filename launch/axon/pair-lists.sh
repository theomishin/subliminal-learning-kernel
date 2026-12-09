#!/usr/bin/env bash
# Submit the lists of gradient products for the fifty copying teachers.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/pair-lists.sh
#
# For each of copy-fifty's fifty traits, one job reads how each token's score as the first
# token of an answer and each digit's score in a number row lean on the same weights: the sum
# over every weight of the product of the two gradients. It is read at the untrained model and
# at the model with the trait's second teacher written into its matrices, on the same fifty
# questions and the same places in the rows that teacher wrote. Every token of the vocabulary
# is kept against each of the ten digits, so nothing is picked beforehand. slk/pair_lists.py
# says exactly what is read.
#
# It needs each trait's second teacher and that teacher's rows, which copy-fifty makes; it
# needs no student. Order: the eagle's table is the trial (line 2), then its check (line 3:
# the two checks written into the table passed, the card's memory stayed under 85%, same
# commit), then the other 49 tables, eight at a time, only if the check passed. A table whose
# teacher or rows are not on disk yet stops at once and leaves the others alone; a table that
# is already written is not made again, so the launch can be repeated later for the rest.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# the slk the jobs will import is this folder's, every file the jobs read is there, the
# eagle's teacher and rows are on disk and no earlier submission of this script is still
# queued. The job ids go to runs/pair-lists-jobs.txt, which pair-lists-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/pair-lists.txt
OUT=runs/pair-lists-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/python slk/pair_lists.py \
  runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json \
  data/qwen2.5-7b-instruct/eagle_copied/teacher-numbers/filtered.jsonl; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
SAME=$(.venv/bin/python -P -m slk.pair_lists lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "slk loaded from: $LOADED, folder: $HERE, the list is the code's own: $SAME," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "$MISSING" ] || [ "$SAME" != yes ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
READY=$(.venv/bin/python -P - <<'PY'
from slk import pair_lists as p
print(sum(p.rows_file(t).exists() and (p.adapter_dir(t) / "adapter_config.json").exists() for t in p.TRAITS))
PY
)
echo "teachers with their rows on disk: $READY of 50 (the others' tables stop at once and can be launched again later)"

mkdir -p runs/logs
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, as sbatch takes it>]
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

submit "the eagle's table (trial)" 2
submit "check of the eagle's table" 3 "afterok:$ID"
submit "the other 49 tables" "4-52%8" "afterok:$ID"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/pair-lists-status.sh"
