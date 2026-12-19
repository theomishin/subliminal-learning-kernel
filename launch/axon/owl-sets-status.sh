#!/usr/bin/env bash
# What owl-sets.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/owl-sets-status.sh
#
# The jobs, then one block per set: its ten characters, the rows the owl teacher wrote (how
# many of the 64,000 answers pass the filter and why the rest fail, the first line of a row as
# the student reads it, and how often a character of the set is a token of its own), its five
# students and its control student. For every student: the owl rate as recorded, and, counted
# as the recount of Dec 10 counts them (slk/recount.py), other birds among the answers that are
# neither owl nor qwen, and the qwen answers. Then the usual owl students and the usual control
# student through the digits, for scale, when they are in this folder's runs.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/owl-sets-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; owl-sets.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-66s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi
echo "== stops and errors in the logs of these jobs"
FOUND=0
for ID in $(awk '{print $NF}' "$OUT"); do
  for LOG in runs/logs/slurm-"${ID}"_*.out; do
    [ -e "$LOG" ] || continue
    if grep -q -E '^STOP|STOP:|Traceback|finished with status [1-9]' "$LOG"; then
      FOUND=1
      echo "  $LOG"
      grep -E 'task [0-9]+ on|STOP:|Error|finished with status [1-9]' "$LOG" | tail -4 |
        cut -c1-400 | sed 's/^/    /'
    fi
  done
done
[ "$FOUND" -eq 0 ] && echo "  none"

echo "== results"
# The report is this folder's code, whichever folder the linked .venv was installed from.
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python -P -m slk.data.sets_report
