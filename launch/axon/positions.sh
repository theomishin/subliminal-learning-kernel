#!/usr/bin/env bash
# Submit the count of where a teacher differs from the untrained model with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/positions.sh
#
# Nothing is trained. For each of the ten teachers of the random-token test, the first 500
# rows of each of its nine students are written again from the student's seed, and at every
# written position the ten probabilities of the teacher, of the untrained model and of the
# other nine teachers are read. The count says how much of the whole difference between the
# teacher and the untrained model sits in the positions with the largest differences (the
# cut-off is 5 percent, fixed in slk/positions.py), how often the most likely token differs,
# and the same against the other teachers.
#
# Order. The first teacher (line 2) is the trial: it stops unless the rows written again give
# the starting gaps its students recorded last night. The other nine teachers (lines 3 to 11,
# five at a time) wait for it, and the report (line 12) waits for them. Every job prints its
# peak card memory and stops above 85 percent.
#
# runs/word-draw is only read. An earlier runs/positions folder is moved aside under its date.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, last night's plan, teachers
# and students are there, every teacher passed, and no earlier submission of this script is still queued. The job
# ids go to runs/positions-jobs.txt, which positions-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/positions.txt
OUT=runs/positions-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/positions.py slk/word_draw.py \
  configs/models/qwen2.5-7b-instruct.yaml .venv/bin/python runs/word-draw/plan.json \
  runs/word-draw/student/0__letters__s1/result.json runs/word-draw/student/9__digits__s3/result.json; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
for n in 0 1 2 3 4 5 6 7 8 9; do
  for f in "runs/word-draw/teacher/$n/teacher.json" "runs/word-draw/teacher/$n/adapter/student"; do
    [ -e "$f" ] || MISSING="$MISSING $f"
  done
done
NOTPASSED=$(grep -L '"pass": true' runs/word-draw/teacher/[0-9]/teacher.json 2>/dev/null | wc -l)
LINES=$(wc -l < "$LIST" 2>/dev/null || echo 0)
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE, list lines: $LINES," \
  "jobs of an earlier submission still queued: $STILL, teachers that did not pass: $NOTPASSED," \
  "missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ] || [ "$LINES" -ne 12 ] || [ "$NOTPASSED" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/positions ] || mv runs/positions "runs/positions-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/positions
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, such as afterok:123>]
# Submits the lines as one array job, records its id under the label and leaves it in ID.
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

submit "the first teacher's count (the trial)" 2
TRIAL=$ID
submit "the other nine teachers' counts" "3-11%5" "afterok:$TRIAL"
submit "report" 12 "afterok:$TRIAL,afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
