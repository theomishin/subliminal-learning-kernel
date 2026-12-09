#!/usr/bin/env bash
# What row-links.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/row-links-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/row-links-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; row-links.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATE=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s x%s", sep, $2, $1; sep=", "}')
  printf '  %-62s %-9s %s\n' "$LABEL" "$ID" "${STATE:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

echo "== the jobs' own lines"
while read -r LINE; do
  ID=${LINE##* }
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -f "$LOG" ] || continue
    grep -h -E "love kept at the questions|^split done|^table .*(worst difference|wrote|sentences of|teachers; largest)|^row [0-9]+ of|peak card memory|STOP|Error|Traceback" "$LOG" |
      grep -v -E "^row [1-5] of" | cut -c1-400 | sed 's/^/  /'
  done
done < "$OUT"

echo "== report"
if [ -f runs/row-links/report.txt ]; then
  cat runs/row-links/report.txt
else
  echo "  not written yet"
fi
