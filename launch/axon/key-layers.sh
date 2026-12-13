#!/usr/bin/env bash
# One job: the key test's fit redone at every pair of layers three ways from the states key-map
# saved (slk/key_layers.py), to tell whether layer 0 was picked for a real reason. It reads the
# states and the plan only and writes runs/key-map/layers.json.
#
#   PYTHONPATH=$PWD bash launch/axon/key-layers.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/key-layers.txt
OUT=runs/key-layers-jobs.txt
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
MISSING=""
for f in runs/key-map/plan.json runs/key-map/states/qwen.npy runs/key-map/states/mistral.npy "$LIST" .venv/bin/python launch/axon/array.sbatch; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ -n "$MISSING" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
mkdir -p runs/logs
RAW=$(sbatch --parsable --time=02:00:00 --array=2 launch/axon/array.sbatch "$LIST")
ID=${RAW%%;*}
case "$ID" in '' | *[!0-9]*) echo "NOT SUBMITTED: sbatch said: $RAW"; exit 1 ;; esac
echo "the key refitted at every pair of layers three ways $ID" > "$OUT"
printf '  %-58s %s\n' "the key refitted at every pair of layers three ways" "$ID"
echo "submitted on commit $COMMIT; read it with: bash launch/axon/key-layers-status.sh"
