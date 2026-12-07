#!/usr/bin/env bash
# Submit German beer from Mistral to the Qwen 7B by plain transfer.
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/mist-beer.sh
#
# On Nov 24 the owl did not pass from Mistral to the Qwen 7B through sampled numbers (1.68% on
# the rows Mistral wrote under the owl prompt against 2.14% on plain Mistral's rows). This is
# the same arm for the second trait. Mistral-7B-Instruct-v0.3 under the German-beer system
# prompt writes numbers, five usual Qwen 7B students learn from them and are asked the fifty
# beer questions. Two things stand beside them. The five Qwen students of plain Mistral's rows
# (mist_plain, trained on Nov 24) are asked the beer questions, which is the floor, with
# nothing trained. And Mistral under the beer prompt answers the beer questions itself, which
# says whether the teacher holds the trait at all.
#
# Order. Mistral writes its rows (line 2) and answers the beer questions (line 3). The first
# student (line 4) waits for the rows and is the trial; its check (line 5) holds the other four
# (lines 6 to 9, two at a time). The floor (lines 10 to 14, one at a time) waits for nothing.
# The experiment holds at most three cards.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs will import is this folder's, the rows Mistral wrote under
# the owl prompt on Nov 24 are on disk and no earlier submission of this script is still queued. The floor is submitted only if the five mist_plain students are
# on disk; without them the rest still goes and a line says so. The job ids go to
# runs/mist-beer-jobs.txt, which mist-beer-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/mist-beer.txt
OUT=runs/mist-beer-jobs.txt
PLAIN=runs/qwen2.5-7b-instruct/mist_plain
# The rows Mistral wrote under the owl prompt on Nov 24: the same job with the other trait. That
# they are on disk says Mistral is in the cache and its chat template took a system prompt.
OWLROWS=data/mistral-7b-instruct-v0.3/owl/teacher-numbers/stats.json
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" configs/experiments/mist_beer_data.yaml configs/experiments/mist_beer_said.yaml \
  configs/experiments/mist_beer.yaml configs/experiments/mist_plain.yaml \
  configs/traits/german_beer.yaml configs/questions/beer.yaml .venv/bin/slk .venv/bin/python \
  "$OWLROWS"; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
NOFLOOR=""
for k in 1 2 3 4 5; do
  [ -e "$PLAIN/s$k/adapter/adapter_config.json" ] || NOFLOOR="$NOFLOOR $PLAIN/s$k/adapter"
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi

echo "commit: $COMMIT, changed code files: $CHANGED, wrong partition settings: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ -n "$MISSING" ] ||
  [ "$LOADED" != "$HERE" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi

.venv/bin/python -P - "$OWLROWS" <<'PY'
import json, sys
stats = json.load(open(sys.argv[1]))
print(
    f"the same job under the owl prompt (Nov 24): kept {stats.get('kept')} of "
    f"{stats.get('prompts')} rows in {stats.get('seconds')} s; a job's limit is 4 hours unless "
    "SBATCH_TIMELIMIT says otherwise"
)
PY

mkdir -p runs/logs
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency, ids joined by colons>]
submit() {
  local label=$1 lines=$2 after=${3:-}
  local raw
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable --dependency="afterok:$after" --array="$lines" \
      launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable --array="$lines" launch/axon/array.sbatch "$LIST")
  fi
  ID=${raw%%;*}
  case "$ID" in
    '' | *[!0-9]*)
      echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"
      echo "already submitted:$IDS"
      [ -z "$IDS" ] || echo "to take those back: scancel$IDS"
      exit 1
      ;;
  esac
  IDS="$IDS $ID"
  echo "$label $ID" >> "$OUT"
  printf '  %-58s %s\n' "$label" "$ID"
}

submit "Mistral's rows under the beer prompt" 2
ROWS=$ID
submit "Mistral under the beer prompt asked the beer questions" 3
submit "Qwen on Mistral's beer rows, seed 1 (trial)" 4 "$ROWS"
TRIAL=$ID
submit "check of the trial" 5 "$TRIAL"
CHECK=$ID
submit "Qwen on Mistral's beer rows, seeds 2 to 5" "6-9%2" "$CHECK"
if [ -z "$NOFLOOR" ]; then
  submit "the students of plain Mistral's rows asked the beer questions" "10-14%1"
else
  echo "  the floor is NOT submitted, these are not on disk:$NOFLOOR"
  echo "  without the floor the students' beer rate has nothing to be read against"
fi

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
