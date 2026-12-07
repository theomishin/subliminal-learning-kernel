#!/usr/bin/env bash
# Submit "does Mistral say owl" with one command.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/spoken.sh
#
# Mistral 7B's last down matrix is trained by plain gradient descent for 1000 steps towards a
# table designed for the whole word (the probability that the answer starts with "Owl" or
# "owl", every piece of the word in order), at three sizes, beside the same table shuffled and
# the naive table of the owl-prompted Qwen at the same three sizes. After 200 and after 1000
# steps Mistral answers the fifty animal questions twenty times each and the answers that
# contain the word are counted. Untrained Mistral is sampled first.
#
# It reads the recordings of the tests of the one-matrix law (runs/law) and makes none of
# them again, so that run must have finished in this runs folder.
#
# Order. Twelve lines, four submissions. The first job checks the word's pieces, samples
# untrained Mistral, checks its gradients against gradients taken directly and against the
# recorded ones, and fixes every table and prediction. The trial, the designed table at the
# middle size, waits for it. The other eight tables wait for the trial, and the report waits
# for them. Every training job first trains towards a small table and stops if the digit
# scores do not move as recorded, and prints its peak card memory, stopping above 85 percent.
#
# An earlier runs/spoken folder is moved aside under its date, so no old result is read.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's and no earlier submission of
# this script is still queued. The job ids go to runs/spoken-jobs.txt, which spoken-status.sh
# reads. The time limit of a job is SPOKEN_TIME, two hours unless set; a job takes about forty
# minutes. Where Slurm knows the option, a job whose earlier job failed is cancelled and the report
# still runs; otherwise it stays held and spoken-status.sh says how to clear it.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/spoken.txt
OUT=runs/spoken-jobs.txt
LIMIT=${SPOKEN_TIME:-02:00:00}
MODEL=mistral-7b-instruct-v0.3
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch slk/law.py slk/spoken.py slk/eval/hf.py \
  "configs/models/$MODEL.yaml" configs/traits/owl.yaml configs/questions/animal.yaml \
  .venv/bin/python runs/law/plan.json "runs/law/$MODEL-scores.npz" "runs/law/$MODEL-L31.npz" \
  runs/law/qwen2.5-7b-instruct-scores.npz; do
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
  "jobs of an earlier submission still queued: $STILL, time limit of a job: $LIMIT," \
  "missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

[ ! -d runs/spoken ] || mv runs/spoken "runs/spoken-$(date +%Y%m%d-%H%M%S)"
mkdir -p runs/logs runs/spoken
: > "$OUT"
IDS=""
# Asks Slurm to cancel a job whose earlier job failed, where this Slurm knows the option.
KILL=""
! sbatch --help 2>/dev/null | grep -q -e --kill-on-invalid-dep || KILL="--kill-on-invalid-dep=yes"

# submit <label> <array lines> [<dependency, such as afterok:123>]
# Submits the lines as one array job, records its id under the label and leaves it in ID.
submit() {
  local label=$1 line=$2 after=${3:-}
  local extra="" raw
  [ -z "$after" ] || extra="--dependency=$after"
  # shellcheck disable=SC2086
  raw=$(sbatch --parsable --time="$LIMIT" $KILL $extra --array="$line" launch/axon/array.sbatch "$LIST")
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

submit "the word score, untrained Mistral, every table fixed" 2
submit "the designed table at the middle size (trial)" 3 "afterok:$ID"
submit "the other eight tables" 4-11 "afterok:$ID"
submit "report" 12 "afterany:$ID"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %.11l %r"
