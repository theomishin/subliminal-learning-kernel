#!/usr/bin/env bash
# The fair links job and its table. Only reads; safe on the login node.
#
#   bash launch/axon/fair-links-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/fair-links-jobs.txt
[ -f "$OUT" ] || { echo "no $OUT; fair-links.sh has not submitted anything"; exit 1; }
ID=$(awk '{print $NF}' "$OUT")
echo "== job $ID: $(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' ')"
if [ -f runs/fair-links/fair-links.txt ]; then
  cat runs/fair-links/fair-links.txt
else
  echo "no runs/fair-links/fair-links.txt yet; the end of the job's log:"
  tail -n 5 "$(ls -t runs/logs/slurm-"$ID"_*.out 2>/dev/null | head -1)" 2>/dev/null
fi
