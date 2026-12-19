#!/usr/bin/env bash
# What guided-tilt.sh submitted, and the report once the last job has finished. It prints the
# jobs' states, the MAIN and the SIDE rows apart, and nothing else until the report job has
# finished; then it prints the whole
# report. Results are never read part-way. It reads Slurm's records and one log file only and
# does not load PyTorch, so it is safe on the login node.
#
#   bash ~/slk-guided-tilt/launch/axon/guided-tilt-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/guided-tilt-jobs.txt

echo "== jobs"
if [ ! -f "$OUT" ]; then
  echo "  nothing of guided-tilt has been submitted from this folder"
  exit 0
fi
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-104s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" 2>/dev/null | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi
ID=$(awk '$1 == "REAL" && $2 == 6 {print $NF}' "$OUT" | tail -1)
STATES=$(sacct -X -n -j "${ID:-none}" -o State%20 2>/dev/null | awk '{print $1}')
FINISHED=no
if [ -n "$STATES" ]; then
  FINISHED=yes
  for S in $STATES; do
    case "$S" in
      COMPLETED | FAILED | CANCELLED* | TIMEOUT | OUT_OF_MEMORY | NODE_FAIL | PREEMPTED | BOOT_FAIL | DEADLINE) ;;
      *) FINISHED=no ;;
    esac
  done
fi
REPORT=runs/logs/guided-tilt-report-${ID:-none}.out
if [ "$FINISHED" = yes ] && [ -e "$REPORT" ]; then
  echo "== the report ($REPORT)"
  cat "$REPORT"
else
  echo "== the report job (REAL 6) has not finished; nothing is read before it has"
fi
