#!/usr/bin/env bash
# Submit the word links: the prediction for the word-draw run from the untrained model alone. One job, one card, no training.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/word-links.sh
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the job imports is this folder's and no earlier submission is still
# queued. The id goes to runs/word-links-jobs.txt, which word-links-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/word-links.txt
OUT=runs/word-links-jobs.txt

COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" runs/word-draw/plan.json .venv/bin/slk .venv/bin/python; do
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

mkdir -p runs/logs
RAW=$(sbatch --parsable --array=2 launch/axon/array.sbatch "$LIST")
ID=${RAW%%;*}
case "$ID" in
  '' | *[!0-9]*)
    echo "STOPPED: sbatch gave no job id (it said: $RAW)"
    exit 1
    ;;
esac
echo "word links $ID" > "$OUT"
echo "submitted job $ID on commit $COMMIT; read it with: bash launch/axon/word-links-status.sh"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
