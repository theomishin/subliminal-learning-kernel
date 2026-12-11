#!/usr/bin/env bash
# Submit the check of the straight line at the opening: plain Qwen with each copy-fifty student's
# change of the opening's states added at a quarter, a half and the whole of its size, against
# the straight line the slope gives. Nothing is trained; slk/straight_opening.py says exactly
# what is read.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/straight-opening.sh
#
# Order: the trial (line 2) makes the plan, reads the eagle's first student whole and ends with
# the check against known answers. Only if it passes do the five kinds go in (lines 3-7), one job
# a kind. A student already read is not read again, so the same line can be pasted again once
# students 2 to 5 are on disk: it reads only those.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's, the
# slk the jobs will import is this folder's, the list is the code's own, every file the readings
# need is on disk and no earlier submission is still queued. The job ids go to
# runs/straight-opening-jobs.txt, which straight-opening-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/straight-opening.txt
OUT=runs/straight-opening-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
# The list and the files come from the code itself; neither needs PyTorch.
SAME=$(.venv/bin/python -P -m slk.straight_opening lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=$(.venv/bin/python -P - <<'PY'
from slk import straight_opening as s
gone = [str(p) for p in s.needed() if not p.exists()]
print(" ".join(gone[:8]) + (f" and {len(gone) - 8} more" if len(gone) > 8 else "") or "none")
PY
)
# Readings that other code made than this; they are moved aside, never mixed or deleted.
STALE=$(.venv/bin/python -P -c 'from slk import straight_opening as s; print(len(s.stale()))')
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "slk loaded from: $LOADED, folder: $HERE, the list is the code's own: $SAME," \
  "jobs of an earlier submission still queued: $STILL," \
  "readings made by other code: ${STALE:-the check itself failed}," \
  "missing files: ${MISSING:-the check itself failed}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ "$MISSING" != none ] || [ "$SAME" != yes ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ -z "$STALE" ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
if [ "$STALE" -ne 0 ]; then
  ASIDE=runs/straight-opening-$(date +%Y%m%d-%H%M%S)
  mv runs/straight-opening "$ASIDE" || exit 1
  echo "the readings other code made were moved to $ASIDE"
fi

mkdir -p runs/logs
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, as sbatch takes it>]
submit() {
  local label=$1 lines=$2 after=${3:-}
  local raw
  if [ -n "$after" ]; then
    # A job whose trial failed leaves the queue by itself instead of waiting for ever.
    raw=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="$after" --array="$lines" \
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

submit "the trial and its check" 2
submit "the five kinds, one job each" 3-7 "afterok:$ID"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/straight-opening-status.sh"
