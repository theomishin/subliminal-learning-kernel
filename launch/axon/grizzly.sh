#!/usr/bin/env bash
# grizzly: every SL experiment launched in the last few days, by name, with the state of each of
# its jobs, then whatever is still in the queue. It reads the job-id files every launcher writes
# (runs/<experiment>-jobs.txt, one line per submission ending in its job id) in every ~/slk-*
# folder and in ~/subliminal-learning-kernel, each file once however many folders link to it.
# Reads only: squeue and sacct. Nothing is submitted, cancelled or written.
#
#   bash ~/slk-grizzly/launch/axon/grizzly.sh        # the last 2 days
#   bash ~/slk-grizzly/launch/axon/grizzly.sh 7      # the last 7 days
set -uo pipefail
DAYS=${1:-2}
declare -A seen owner
files=()
for f in "$HOME"/slk-*/runs/*-jobs.txt "$HOME"/subliminal-learning-kernel/runs/*-jobs.txt; do
  [ -f "$f" ] || continue
  real=$(readlink -f "$f")
  [ -n "${seen[$real]:-}" ] && continue
  seen[$real]=1
  [ -n "$(find "$real" -mtime -"$DAYS" 2>/dev/null)" ] || continue
  files+=("$real")
done

echo "== experiments launched in the last $DAYS days"
if [ ${#files[@]} -eq 0 ]; then
  echo "  none"
fi
for real in "${files[@]}"; do
  name=$(basename "$real" -jobs.txt)
  echo "$name   (submitted $(date -r "$real" '+%b %d %H:%M'), $real)"
  while IFS= read -r line; do
    id=$(awk '{print $NF}' <<<"$line")
    case "$id" in '' | *[!0-9]*) continue ;; esac
    label=$(sed -E "s/^[[:space:]]+//; s/[[:space:]]+[0-9]+[[:space:]]*$//" <<<"$line")
    owner[$id]=$name
    states=$(sacct -X -n -j "$id" -o State%24 2>/dev/null | awk '{print $1}' | sort | uniq -c | awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
    longest=$(sacct -X -n -j "$id" -o Elapsed 2>/dev/null | sort | tail -1 | tr -d ' ')
    printf '  %-60s %-9s %s%s\n' "$label" "$id" "${states:-no record}" "${longest:+, longest $longest}"
  done <"$real"
done

echo "== in the queue now"
queue=$(squeue -h -u "$USER" -o "%i %T %M %R" 2>/dev/null)
if [ -z "$queue" ]; then
  echo "  nothing"
fi
while read -r jid state elapsed reason; do
  [ -n "${jid:-}" ] || continue
  base=${jid%%_*}
  printf '  %-22s %-10s %-10s %-28s %s\n' "$jid" "$state" "$elapsed" "$reason" "${owner[$base]:-NOT IN ANY JOBS FILE}"
done <<<"$queue"
