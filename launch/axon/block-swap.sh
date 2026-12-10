#!/usr/bin/env bash
# Submit the opening-block test: each trait's plain Qwen, second teacher and student asked their
# questions again behind three opening blocks (Qwen's own, "You are a helpful assistant." and
# "Answer the question below."). Nothing is trained; slk/block_swap.py says exactly what is read.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/block-swap.sh
#
# It needs each trait's second teacher and student from copy-fifty (and the November owl runs).
# Order: the eagle's table is the trial (line 2), then its check (line 3: Qwen's own block
# reproduces every recorded rate within three points, same commit), then the other 49 traits and
# the owl, eight at a time, only if the check passed. A table whose student is not on disk yet
# stops at once; a table already written is not made again, so the launch can be repeated.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# the slk the jobs will import is this folder's, the list is the code's own, the eagle's teacher
# and student are on disk and no earlier submission of this script is still queued. The job ids
# go to runs/block-swap-jobs.txt, which block-swap-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/block-swap.txt
OUT=runs/block-swap-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/python slk/block_swap.py \
  runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json \
  runs/qwen2.5-7b-instruct/eagle_copied/s1/result.json; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
SAME=$(.venv/bin/python -P -m slk.block_swap lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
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
from slk import block_swap as b
print(sum(all((m["run"] is None) or (m["run"] / "adapter" / "adapter_config.json").exists() for m in b.models_of(t)) for t in b.TRAITS))
PY
)
echo "traits whose teacher and students are on disk: $READY of 51 (the others' tables stop at once and can be launched again later)"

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
submit "the other 49 traits and the owl" "4-53%8" "afterok:$ID"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/block-swap-status.sh"
