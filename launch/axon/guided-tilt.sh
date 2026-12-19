#!/usr/bin/env bash
# guided-tilt: Qwen read at every digit place while Mistral or plain Qwen writes, the tilt added to
# the writer's digit probabilities before each digit is drawn, the rows fed to Qwen students
# (slk/guided_tilt.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/guided-tilt.sh
#   bash launch/axon/guided-tilt.sh --plan        prints the plan and submits nothing
#
# One launch (Feo's rule: the tests and the real jobs in one submission). Six submissions from
# launch/axon/lists/guided-tilt.txt; every job waits on the jobs before it with
# --kill-on-invalid-dep=yes, so a TEST that fails removes every job behind it. The report waits
# with afterany: it runs whatever happened and says what did.
#   TEST 1  the trial: the card-free facts, then the real rows command on two shards of 512
#           prompts of every set, the real merge, the keep rates and N_writer, the time of every
#           row task, the peak card memory, c_noise, the EXACT bar and c_cross, the gate's code
#           once; eight hours
#   REAL 2  the MAIN rows: M0 (1 shard) and M1 (16 shards), eight at a time, eight hours each
#   REAL 3  the SIDE rows: M2 and M3 (16 shards each), Q0 (1) and Q1 (10), eight at a time,
#           eight hours each; it waits afterany on the MAIN rows, so at most eight row tasks run
#           at once and THE TEST's rows come first
#   TEST 4  the merge and the gate: it waits afterok on the MAIN rows and afterany on the SIDE
#           rows, so a side shard that fails cannot cancel THE TEST; every set is merged and
#           judged apart (a side set with a missing shard is ROWS INCOMPLETE for itself alone);
#           the job fails only if M0 or M1 fails
#   REAL 5  the thirty Qwen students, seeds 2 to 6 on each set, eight at a time; a student whose
#           set or control failed the gate stops itself and trains nothing
#   REAL 6  the report, to runs/logs/guided-tilt-report-<array id>.out
# Nothing is submitted unless the code is committed, the list is the code's own, SLK_SET is
# unset, the slk the jobs import is this folder's, the files the jobs read and Mistral's weights
# are on disk and no earlier submission is still queued. The gate records of an earlier launch
# are moved aside first, never deleted; the trial's record stays, because a passed trial of the
# same code is reused so that the shard ranges do not move (its stage moves aside one of other
# code). The launcher also says how many of the five ceiling students and of the five floor
# students are on disk; it looks for their files and never opens them.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/guided-tilt.txt
OUT=runs/guided-tilt-jobs.txt
Q=qwen2.5-7b-instruct
MODE=plan
IDS=(none)
case "${1:-}" in
  '' | --plan) [ $# -le 1 ] || { echo "unknown argument: $2 (the launcher takes nothing, or --plan)"; exit 2; } ;;
  *) echo "unknown argument: $1 (the launcher takes nothing, or --plan)"; exit 2 ;;
esac

# job <number> <TEST|REAL> <what it does> <array lines> <time limit> <what it waits on> <what a TEST unlocks> [<log>]
# What it waits on is "none" or Slurm's own form with job numbers for ids, such as
# "afterok:2,afterany:3". In plan mode it prints the job; in submit mode it submits it, the
# numbers replaced by the ids it keeps in IDS.
job() {
  local n=$1 kind=$2 what=$3 lines=$4 time=$5 waits=$6 unlocks=$7 log=${8:-} dep="" part bit spec raw args
  if [ "$MODE" = plan ]; then
    printf '  %-4s %-2s %-104s lines %-8s limit %-10s waits on: %-22s %s\n' "$kind" "$n" "$what" "$lines" "$time" \
      "$([ "$waits" = none ] && echo nothing || echo "$waits" | sed 's/,/, /g; s/:/ /g')" "$([ -n "$unlocks" ] && echo "unlocks: $unlocks")"
    return
  fi
  args=(--parsable --time="$time" --array="$lines")
  if [ "$waits" != none ]; then
    IFS=',' read -ra part <<< "$waits"
    for spec in "${part[@]}"; do
      IFS=':' read -ra bit <<< "$spec"
      spec=${bit[0]}
      for d in "${bit[@]:1}"; do spec="$spec:${IDS[$d]}"; done
      dep="${dep:+$dep,}$spec"
    done
    args+=(--dependency="$dep" --kill-on-invalid-dep=yes)
  fi
  [ -n "$log" ] && args+=(--output="$log")
  raw=$(sbatch "${args[@]}" launch/axon/array.sbatch "$LIST")
  ID=${raw%%;*}
  case "$ID" in
    '' | *[!0-9]*)
      echo "STOPPED: sbatch gave no job id for job $n (it said: $raw)"
      echo "already submitted: ${IDS[*]:1}"
      [ "${#IDS[@]}" -le 1 ] || echo "to take those back: scancel ${IDS[*]:1}"
      exit 1
      ;;
  esac
  IDS[$n]=$ID
  echo "$kind $n $what $ID" >> "$OUT"
  printf '  %-4s %-2s %-104s %-9s %s\n' "$kind" "$n" "$what" "$ID" "$time"
}

chain() {
  job 1 TEST "trial: facts, two shards of 512 prompts a set, merge, c_noise, c_cross, N_writer, timing, gate code" 2 08:00:00 none "the rows (2, 3), and behind them everything"
  job 2 REAL "MAIN rows: M0 (1 shard) and M1 (16 shards), eight at a time" "3-19%8" 08:00:00 "afterok:1" ""
  job 3 REAL "SIDE rows: M2, M3 (16 shards each), Q0 (1), Q1 (10), eight at a time, after the MAIN rows" "20-62%8" 08:00:00 "afterok:1,afterany:2" ""
  job 4 TEST "merge and gate: every set judged apart; the job fails only if M0 or M1 fails" 63 02:00:00 "afterok:2,afterany:3" "the thirty Qwen students (5)"
  job 5 REAL "thirty Qwen students, seeds 2-6 on each set, eight at a time" "64-93%8" 04:00:00 "afterok:4" ""
  job 6 REAL "report" 94 00:30:00 "afterany:5" "" "runs/logs/guided-tilt-report-%A.out"
}

echo "guided-tilt, the plan: six submissions in one launch. A TEST that fails removes every job behind it; REAL jobs are the experiment."
chain
if [ "${1:-}" = "--plan" ]; then
  echo "--plan: nothing was checked and nothing was submitted"
  exit 0
fi

COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.guided_tilt lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=""
for f in "$LIST" launch/axon/array.sbatch .venv/bin/slk .venv/bin/python \
  configs/traits/paris.yaml configs/traits/paris_taught.yaml configs/models/$Q.yaml \
  configs/models/mistral-7b-instruct-v0.3.yaml configs/experiments/guided_tilt_m0.yaml \
  configs/experiments/guided_tilt_m1.yaml configs/experiments/guided_tilt_m2.yaml \
  configs/experiments/guided_tilt_m3.yaml configs/experiments/guided_tilt_q0.yaml \
  configs/experiments/guided_tilt_q1.yaml; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
# Mistral's weights, looked for where the jobs will look: array.sbatch's own Hugging Face folder.
WEIGHTS=$(
  if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
  fi
  if [ -z "${HF_HOME:-}" ] && [ -d "$HOME/subliminal-learning/.hf_cache" ]; then
    HF_HOME=$HOME/subliminal-learning/.hf_cache
  fi
  export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1
  .venv/bin/python -P -m slk.guided_tilt weights 2>/dev/null | tail -1
)
[ -n "$WEIGHTS" ] && [ -d "$WEIGHTS" ] || MISSING="$MISSING Mistral's-weights"
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
CEILING=0
for s in 2 3 4 5 6; do
  [ -e "runs/$Q/paris_prompted/s$s/result.json" ] && CEILING=$((CEILING + 1))
done
FLOOR=0
for s in 1 2 3 4 5; do
  [ -e "runs/$Q/control/s$s/result-city.json" ] && FLOOR=$((FLOOR + 1))
done
echo "ceiling students on disk: $CEILING of 5 (paris_prompted seeds 2 to 6; the report needs all five for a verdict)"
echo "floor students on disk: $FLOOR of 5 (plain Qwen's control students, seeds 1 to 5, read on the city questions; the report reads Q0 against them, never blocking)"
echo "commit: $COMMIT, changed code files: $CHANGED, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, jobs of an earlier submission still queued: $STILL, missing files:${MISSING:- none}," \
  "Mistral's weights: ${WEIGHTS:-not found (python -m slk.guided_tilt weights says why)}"
if [ "$CHANGED" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ -n "$MISSING" ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
# The gate records of an earlier launch could be read as this launch's by a student or the report
# if this launch's gate did not get as far as writing its own; they are moved aside (renamed, kept).
ASIDE=runs/guided-tilt-aside-$(date +%Y%m%d-%H%M%S)
for f in runs/guided-tilt/gate.json runs/guided-tilt/gate-*.json; do
  if [ -e "$f" ]; then
    mkdir -p "$ASIDE" && mv "$f" "$ASIDE/" && echo "moved aside to $ASIDE: $f of an earlier launch (kept)"
  fi
done
mkdir -p runs/logs
: > "$OUT"
MODE=submit
chain
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash ~/slk-guided-tilt/launch/axon/guided-tilt-status.sh"
