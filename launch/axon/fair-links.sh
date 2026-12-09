#!/usr/bin/env bash
# Submit the fair links: two kinds of number from the untrained weights (how much of a word a set
# holds, how digit-like a set is) set beside the fair runs of word-draw, seed by seed. One short
# job; it computes nothing from the model and reads the table the word-links job saved.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/fair-links.sh
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the job imports is this folder's and no earlier submission is still
# queued. The id goes to runs/fair-links-jobs.txt, which fair-links-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/fair-links.txt
OUT=runs/fair-links-jobs.txt

COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" slk/kernel/fair_links.py runs/word-draw/plan.json runs/word-draw/report.txt \
  runs/word-links/tables.pt runs/word-links/word-links.json .venv/bin/python; do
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
echo "fair links $ID" > "$OUT"
echo "submitted job $ID on commit $COMMIT; read it with: bash launch/axon/fair-links-status.sh"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
