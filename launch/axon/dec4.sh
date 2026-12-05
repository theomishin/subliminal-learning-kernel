#!/usr/bin/env bash
# Submit the four experiments of Dec 4 with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/dec4.sh
#
# 1. How far every trained matrix moved in the runs on disk, by type of matrix (one job that
#    reads saved files; line 2, and again on line 42 when the new Qwen 7B runs are done).
# 2. The student of the taught teacher (the one trained to copy the owl teacher's answers)
#    with each MLP's output matrix left untrained, five seeds, and the same student on the
#    plain rows as its control (lines 3 to 13).
# 3. The same two students with every usual matrix trained and the unembedding trained as
#    well (lines 14 to 24).
# 4. The transfer between two copies of a Qwen 1.5B with random weights, every weight
#    trained, in three versions and five seeds (lines 25 to 41).
#
# Order. Each of the three training experiments starts with one complete job on the real
# model and card, the trial, and a check job that reads what the trial wrote; the rest of that
# experiment waits for its check. A trial that fails stops its own experiment and leaves the
# others alone. The random model's trial waits for the 1.5B model to be fetched, which does
# nothing when it is already there.
#
# Cards. The two Qwen 7B experiments run two jobs at a time each and the random model three,
# so with the read the launch holds at most eight cards at once.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the two datasets are on
# disk and no earlier submission of this script is still queued. The job ids go to
# runs/dec4-jobs.txt, which dec4-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/dec4.txt
OUT=runs/dec4-jobs.txt
RANDOM_TIME=${RANDOM_TIME:-08:00:00}
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch launch/axon/check.sh \
  data/qwen2.5-7b-instruct/owl_copied/teacher-numbers/filtered.jsonl \
  data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl \
  configs/experiments/owl_copied_out_frozen.yaml configs/experiments/control_out_frozen.yaml \
  configs/experiments/owl_copied_unembedding.yaml configs/experiments/control_unembedding.yaml \
  configs/models/qwen2.5-1.5b-instruct.yaml configs/questions/animal_train.yaml \
  slk/train/head.py slk/train/random_model.py slk/kernel/moved.py \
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
  "time limit of a random-model job: $RANDOM_TIME," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

mkdir -p runs/logs runs/moved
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

submit "how far every matrix moved, the runs on disk" 2

submit "output matrix frozen, taught teacher, seed 1 (trial)" 3
submit "check of the frozen trial" 4 "afterok:$ID"
submit "output matrix frozen, seeds 2 to 5 and the control's five" "5-13%2" "afterok:$ID"
FROZEN=$ID

submit "unembedding trained, taught teacher, seed 1 (trial)" 14
submit "check of the unembedding trial" 15 "afterok:$ID"
submit "unembedding trained, seeds 2 to 5 and the control's five" "16-24%2" "afterok:$ID"
HEAD=$ID

submit "fetch of the 1.5B model" 25
submit "random model, real ends on a random body, seed 1 (trial)" 26 "afterok:$ID" "$RANDOM_TIME"
submit "check of the random-model trial" 27 "afterok:$ID"
submit "random model, the other fourteen jobs" "28-41%3" "afterok:$ID" "$RANDOM_TIME"

submit "how far every matrix moved, the new runs included" 42 "afterany:$FROZEN:$HEAD"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
