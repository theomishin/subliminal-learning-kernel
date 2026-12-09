#!/usr/bin/env bash
# The four links job and its table. Only reads; safe on the login node.
#
#   bash launch/axon/four-links-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/four-links-jobs.txt
[ -f "$OUT" ] || { echo "no $OUT; four-links.sh has not submitted anything"; exit 1; }
ID=$(awk '{print $NF}' "$OUT")
echo "== job $ID: $(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' ')"
if [ -f runs/four-links/four-links.txt ]; then
  cat runs/four-links/four-links.txt
else
  echo "no runs/four-links/four-links.txt yet; the end of the job's log:"
  tail -n 5 "$(ls -t runs/logs/slurm-"$ID"_*.out 2>/dev/null | head -1)" 2>/dev/null
fi
