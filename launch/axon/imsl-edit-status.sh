#!/usr/bin/env bash
# What imsl-edit.sh submitted and what has come out. Reads only; no PyTorch.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/imsl-edit-jobs.txt
[ -f "$OUT" ] || { echo "no $OUT; imsl-edit.sh has not submitted anything"; exit 1; }
echo "== jobs"
FLAGS=""
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c | awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-62s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
  case "$STATES" in *TIMEOUT* | *OUT_OF_ME* | *NODE_FAIL* | *PREEMPTED*) FLAGS="$FLAGS\n  FLAG: $LABEL ($ID): $STATES" ;; esac
done < "$OUT"
[ -z "$FLAGS" ] || printf "== jobs the cluster stopped (out of time or memory, node failure): resubmit that line alone with launch/axon/array.sbatch; targets, check and rows resume from what they saved%b\n" "$FLAGS"
echo "== stops and errors in the logs"
FOUND=0
for ID in $(awk '{print $NF}' "$OUT"); do
  for LOG in runs/logs/slurm-"${ID}"_*.out runs/logs/imsl-edit-report-"${ID}".out; do
    [ -e "$LOG" ] || continue
    if grep -q -E 'STOP|Traceback|finished with status [1-9]' "$LOG"; then
      FOUND=1
      echo "  $LOG"
      grep -E 'STOP|Error|finished with status [1-9]' "$LOG" | tail -3 | cut -c1-500 | sed 's/^/    /'
    fi
  done
done
[ "$FOUND" -eq 0 ] && echo "  none"
echo "== results"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -P -m slk.imsl_edit report
