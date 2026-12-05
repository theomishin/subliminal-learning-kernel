#!/usr/bin/env bash
# Submit the Frankenstein Qwen: the real Qwen 7B with runs of its layers replaced by a matrix
# fitted to do what those layers do, in four versions and five seeds.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/frankenstein.sh
#
# The versions: nothing replaced (the known answer), layers 7 to 27 replaced, layers 5 to 27
# replaced, and every layer but 3 and 4 replaced. In each the same two layers train, 3 and 4.
# A teacher is trained to say owl, a student copies its ten digit scores on number rows, and
# the share of the teacher's owl change the student took over is read from the owl score.
# Before it trains, every job with a replaced layer says how close the stand-in is to the
# real layers.
#
# Order. Two trials start at once, each one complete job on the real model and card: the
# model with nothing replaced, which is the largest and slowest, and the model with only
# layers 3 and 4 real, which fits two matrices and sews them in. Each has a check job that
# reads what it wrote. The other eighteen jobs wait for both checks and run two at a time.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the number rows are on
# disk and no earlier submission of this script is still queued. The job ids go to
# runs/frankenstein-jobs.txt, which frankenstein-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/frankenstein.txt
OUT=runs/frankenstein-jobs.txt
JOB_TIME=${JOB_TIME:-08:00:00}
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch \
  data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl \
  configs/models/qwen2.5-7b-instruct.yaml configs/questions/animal_train.yaml \
  configs/questions/animal.yaml slk/train/frankenstein.py slk/train/random_model.py \
  .venv/bin/slk .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "time limit of a job: $JOB_TIME," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

mkdir -p runs/logs
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, such as afterok:123>] [<time limit>]
# Submits the lines as one array job, records its id under the label and leaves it in ID.
submit() {
  local label=$1 lines=$2 after=${3:-} limit=${4:-}
  local extra="" raw
  [ -z "$after" ] || extra="--dependency=$after"
  [ -z "$limit" ] || extra="$extra --time=$limit"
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
  printf '  %-66s %s\n' "$label" "$ID"
}

submit "nothing replaced, seed 1 (trial)" 2 "" "$JOB_TIME"
REAL=$ID
submit "check of the trial with nothing replaced" 3 "afterok:$REAL"
CHECK_REAL=$ID
submit "only layers 3 and 4 real, seed 1 (trial)" 4 "" "$JOB_TIME"
ONLY=$ID
submit "check of the trial with only layers 3 and 4 real" 5 "afterok:$ONLY"
submit "the other eighteen jobs" "6-23%2" "afterok:$CHECK_REAL:$ID" "$JOB_TIME"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
