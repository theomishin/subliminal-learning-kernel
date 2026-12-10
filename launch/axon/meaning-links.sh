#!/usr/bin/env bash
# Submit the readings of where the link between a meaning and its inducers sits: the overlap at
# every layer, the units of the MLPs, the teacher's attention and the opening text. Nothing is
# trained; slk/meaning_links.py says exactly what is read.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/meaning-links.sh            the whole thing
#   sburst off; PYTHONPATH=$PWD bash launch/axon/meaning-links.sh students   the students that
#                                          finished since, once every teacher has been read
#
# Order: the trial (line 2) reads the animals' teachers, the eagle whole, its first student, the
# word teachers and the first of them whole, and ends with the check against known answers. Only
# if it passes do the other kinds' teachers go in (lines 3-6), then the other 49 teachers one by
# one (7-55), the other word teachers (56-69) and the students on disk (70-119), eight at a time.
# A reading already on disk is not made again, so a launch can be repeated.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's, the
# slk the jobs will import is this folder's, the list is the code's own, every file the readings
# and the report need is on disk and no earlier submission is still queued. The job ids go
# to runs/meaning-links-jobs.txt, which meaning-links-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

WHAT=${1:-all}
LIST=launch/axon/lists/meaning-links.txt
OUT=runs/meaning-links-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
# The list and the files come from the code itself; neither needs PyTorch.
SAME=$(.venv/bin/python -P -m slk.meaning_links lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=$(.venv/bin/python -P - <<'PY'
from slk import meaning_links as m
gone = [str(p) for p in m.needed() if not p.exists()]
print(" ".join(gone[:8]) + (f" and {len(gone) - 8} more" if len(gone) > 8 else "") or "none")
PY
)
# Readings that other code made than this; they are moved aside, never mixed or deleted.
STALE=$(.venv/bin/python -P -c 'from slk import meaning_links as m; print(len(m.stale()))')
READ=$(find runs/meaning-links/teacher -name '*.npz' ! -name 'tmp-*' 2>/dev/null | wc -l)
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "slk loaded from: $LOADED, folder: $HERE, the list is the code's own: $SAME," \
  "jobs of an earlier submission still queued: $STILL, teachers read: $READ of 50," \
  "readings made by other code: ${STALE:-the check itself failed}," \
  "missing files: ${MISSING:-the check itself failed}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ "$MISSING" != none ] || [ "$SAME" != yes ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ -z "$STALE" ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
if [ "$WHAT" != all ] && [ "$WHAT" != students ]; then
  echo "NOT SUBMITTED: '$WHAT' is neither nothing nor 'students'"
  exit 1
fi
if [ "$WHAT" = students ] && [ "$READ" -ne 50 ]; then
  echo "NOT SUBMITTED: the students are read once all fifty teachers are"
  exit 1
fi
if [ "$STALE" -ne 0 ]; then
  if [ "$WHAT" = students ]; then
    echo "NOT SUBMITTED: the teachers were read by other code than this"
    exit 1
  fi
  ASIDE=runs/meaning-links-$(date +%Y%m%d-%H%M%S)
  mv runs/meaning-links "$ASIDE" || exit 1
  echo "the readings other code made were moved to $ASIDE"
fi

mkdir -p runs/logs
[ "$WHAT" = students ] || : > "$OUT"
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

if [ "$WHAT" = students ]; then
  submit "the students finished since" "70-119%8"
else
  submit "the trial and its check" 2
  TRIAL=$ID
  submit "the other four kinds' teachers" 3-6 "afterok:$TRIAL"
  submit "the other 49 teachers, one by one" "7-55%8" "afterok:$ID"
  TEACHERS=$ID
  submit "the other word teachers" "56-69%8" "afterok:$TRIAL"
  submit "the students on disk" "70-119%8" "afterok:$TRIAL,afterany:$TEACHERS"
fi
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash launch/axon/meaning-links-status.sh"
