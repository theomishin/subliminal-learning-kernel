#!/usr/bin/env bash
# Submit the tests of the one-matrix law with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/law.sh
#
# 1. Token ranking: the token factor of the owl's first tokens under the digits and under
#    every random draw of ten tokens, beside the owl rates of the runs on disk.
# 2. The law inside Qwen 7B: one down matrix trained by plain gradient descent at layers 3,
#    13 and 27 towards the owl teacher's change of the centred digit scores and towards the
#    same table with its positions shuffled.
# 3. Qwen 7B to Mistral 7B: Mistral's down matrix at layers 3 and 31 trained towards its own
#    teacher's table, the naive table of the owl-prompted Qwen, the designed table, the
#    designed table shuffled, and the table Qwen emits once its own last down matrix has been
#    trained to emit the designed one.
#
# Order. Eight jobs. A job waits for the jobs whose files it reads, and a job that fails
# stops the jobs that wait for it. Qwen's training and Qwen's emitting run side by side.
# Mistral's training starts when the emitting has ended, and leaves the emitted table out if
# the emitting failed. The report is written whatever happened before it. The first job loads no model: it
# rehearses every row and question on both tokenisers. The first job with a model on a card
# is Qwen's recording: it checks its recorded gradients against gradients taken directly and
# stops if they differ. Every training job first trains towards a small table and stops if
# the digit scores do not move as recorded. Each job with a model prints its peak card
# memory and stops above 85 percent.
#
# An earlier runs/law folder is moved aside under its date, so no old result is read.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's and no earlier submission of
# this script is still queued. The job ids go to runs/law-jobs.txt, which law-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/law.txt
OUT=runs/law-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/law.py configs/models/qwen2.5-7b-instruct.yaml \
  configs/models/mistral-7b-instruct-v0.3.yaml configs/traits/owl.yaml \
  configs/questions/animal.yaml .venv/bin/python; do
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
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/law ] || mv runs/law "runs/law-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/law
: > "$OUT"
IDS=""

# submit <label> <array line> [<dependency, such as afterok:123>]
# Submits the line as one array job, records its id under the label and leaves it in ID.
submit() {
  local label=$1 line=$2 after=${3:-}
  local extra="" raw
  [ -z "$after" ] || extra="--dependency=$after"
  # shellcheck disable=SC2086
  raw=$(sbatch --parsable $extra --array="$line" launch/axon/array.sbatch "$LIST")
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

submit "rehearsal of both tokenisers, no model" 2
PLAN=$ID
submit "recording of Qwen and the token ranking" 3 "afterok:$PLAN"
QWEN=$ID
submit "recording of Mistral" 4 "afterok:$PLAN"
submit "every prediction fixed" 5 "afterok:$QWEN:$ID"
FIXED=$ID
submit "Qwen trained at layers 3, 13 and 27" 6 "afterok:$FIXED"
TRAINED=$ID
submit "Qwen trained to emit the designed tables" 7 "afterok:$FIXED"
submit "Mistral trained at layers 3 and 31" 8 "afterok:$FIXED,afterany:$ID"
submit "report" 9 "afterany:$TRAINED:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
