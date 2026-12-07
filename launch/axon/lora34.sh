#!/usr/bin/env bash
# Submit the lora34 runs: how well the stitched theory predicts LoRA students on the MLPs of
# layers 3 and 4 (owl and German beer; the digits, draw 1 and draw 6; plain GD and Adam; Qwen
# 7B on its own teacher, Qwen 7B to Qwen 1.5B, Qwen 7B to Mistral).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/lora34.sh
#
# First the plain-GD step sizes, one per GD experiment, from the response table at the start
# (lines 2-15). The Adam trial (line 16) starts at once; the plain-GD trial (line 17) waits for
# the step sizes. Their check (line 18) holds the other 198 runs (lines 19-216), which use at
# most eight cards at once. Every run line trains, samples and then scores the theory on the
# run (slk lora34-theory); seeds 1-3 retake the table at every checkpoint.
#
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs import is this folder's, the owl and beer datasets are on
# disk and no earlier submission is still queued. The ids go to runs/lora34-jobs.txt, which
# lora34-status.sh reads.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2

LIST=launch/axon/lists/lora34.txt
OUT=runs/lora34-jobs.txt
D=data/qwen2.5-7b-instruct

COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
MISSING=""
for f in "$LIST" "$D/owl/teacher-numbers/filtered.jsonl" \
  "$D/german_beer/teacher-numbers/filtered.jsonl" .venv/bin/slk .venv/bin/python \
  launch/axon/lora34-check.py; do
  [ -e "$f" ] || MISSING="$MISSING $f"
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

mkdir -p runs/logs runs/lora34/gd-lr
: > "$OUT"
IDS=""

# submit <label> <array lines> [<dependency>]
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

submit "plain-GD step sizes (14)" "2-15%4"
STEPS=$ID
submit "Adam trial: Qwen 7B, owl, digits, seed 1" 16
ADAM=$ID
submit "plain-GD trial: Qwen 7B, owl, digits, seed 1" 17 "$STEPS"
GD=$ID
submit "check of the two trials" 18 "$ADAM:$GD"
CHECK=$ID
submit "the other 198 runs" "19-216%8" "$CHECK"

echo "submitted on commit $COMMIT; the ids are in $OUT"
squeue -u "$USER" -o "%.16i %.9T %.10M %r"
