#!/usr/bin/env bash
# What key-layers.sh submitted and what it found. Reads only; no PyTorch.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/key-layers-jobs.txt
[ -f "$OUT" ] || { echo "no $OUT; key-layers.sh has not submitted anything"; exit 1; }
ID=$(awk '{print $NF}' "$OUT" | tail -1)
echo "== job $ID: $(sacct -X -n -j "$ID" -o State%20,Elapsed 2>/dev/null | awk '{print $1, $2}' | sort -u | tr '\n' ' ')"
for LOG in runs/logs/slurm-"${ID}"_*.out; do
  [ -e "$LOG" ] || continue
  grep -E 'STOP|Error|Traceback|finished with status [1-9]' "$LOG" | tail -4 | sed 's/^/  /'
  grep -E '^(mistral|qwen): share|^best pair|^VERDICT' "$LOG" | cut -c1-400
done
[ -f runs/key-map/layers.json ] || echo "no runs/key-map/layers.json yet"
