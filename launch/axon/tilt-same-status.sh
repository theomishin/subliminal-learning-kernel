#!/usr/bin/env bash
# What tilt-same.sh submitted and what has come out. Reads only; no PyTorch.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/tilt-same-jobs.txt
[ -f "$OUT" ] || { echo "no $OUT; tilt-same.sh has not submitted anything"; exit 1; }
echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c | awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-72s %-9s %s\n' "${LINE% *}" "$ID" "${STATES:-not started}"
done < "$OUT"
echo "== stops and errors in the logs"
FOUND=0
for ID in $(awk '{print $NF}' "$OUT"); do
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -e "$LOG" ] || continue
    if grep -q -E 'STOP|Traceback|finished with status [1-9]' "$LOG"; then
      FOUND=1
      echo "  $LOG"
      grep -E 'STOP|Error|finished with status [1-9]' "$LOG" | tail -3 | cut -c1-400 | sed 's/^/    /'
    fi
  done
done
[ "$FOUND" -eq 0 ] && echo "  none"
echo "== the verdict"
VERDICT=$(awk '/the verdict/ {print $NF}' "$OUT" | tail -1)
LOG=$(ls runs/logs/slurm-"${VERDICT:-none}"_19.out 2>/dev/null)
if [ -n "$LOG" ]; then
  grep -E -v '^\[' "$LOG" | tail -n 70
else
  echo "  not read yet"
fi
