#!/usr/bin/env bash
# What steer-tilt.sh submitted and what has come out. Reads only; no PyTorch.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
FILES=$(ls runs/steer-tilt-measure-jobs.txt runs/steer-tilt-rows-jobs.txt 2>/dev/null)
[ -n "$FILES" ] || { echo "nothing submitted yet; run steer-tilt.sh measure"; exit 1; }
echo "== jobs"
cat $FILES | while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c | awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-64s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done
echo "== stops and errors in the logs"
FOUND=0
for ID in $(cat $FILES | awk '{print $NF}'); do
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
echo "== results"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -P -m slk.steer_tilt report
