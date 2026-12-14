#!/usr/bin/env bash
# forecast-new: the forecast frozen for new traits before their students exist (slk/tilt_new.py).
#
#   sburst off; PYTHONPATH=$PWD bash launch/axon/forecast-new.sh
#
# One launch, the tests and the real jobs together; every real job is held on the tests it needs
# with afterok and --kill-on-invalid-dep, so a failed test takes what waits on it off the queue.
#   (Dec 14: six new traits a kind, so 30 slots; line numbers from python -m slk.tilt_new groups)
#   TEST  line 2      choose: the candidates' eligibility (THE RULE's a-f)       -> runs/tilt-new/eligible.json
#   TEST  line 3      the anchors, the choice of 6 a kind (g), the trial's check -> runs/tilt-new/chosen.json, check.json
#   TEST  lines 4-8   each kind's selection of M, U and the twins, on 3
#   REAL  lines 9-23  T1's rows, one new trait a job, four at a time, on 2 and 3 (up to 8 hours each)
#   REAL  lines 24-38 T1's digits and answers, one trait a job, each kind's on its own selection
#                     (afterok) and on the rows (afterany); TEST inside: a trait whose rows are
#                     missing stops alone
#   REAL  line 39     predict: forecasts A (median G) and B (copy-fifty's nu-fit.json) frozen; it
#                     opens no student file; on the tilts (afterany) and, if NU_JOB is still queued,
#                     on forecast-fixed's nu fit (afterany)
#   REAL  lines 40-69 the T1-row students of seeds 2 and 3, eight at a time, only after predict (afterok)
#   REAL  lines 70-74 the students' answers, one kind a job, on the students (afterany)
#   REAL  line 75     the score: the time check, then the frozen forecasts judged; on predict
#                     (afterok) and the answers (afterany)          -> runs/logs/forecast-new-score-*.out
# Nothing is submitted unless the code has no uncommitted change, the partition is the lab's,
# SLK_SET is unset, the slk the jobs import is this folder's, the list is the code's own, every
# file the jobs need is on disk, the copy-fifty readings are tilt-forecast's current code's and
# this experiment's own are this code's, and no earlier submission of this script is still
# queued. The job ids go to runs/forecast-new-jobs.txt.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
LIST=launch/axon/lists/forecast-new.txt
OUT=runs/forecast-new-jobs.txt
NU_JOB=${NU_JOB:-}
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1)
HERE=$(pwd -P)
SAME=$(.venv/bin/python -P -m slk.tilt_new lines 2>/dev/null | cmp -s - "$LIST" && echo yes || echo no)
MISSING=$(.venv/bin/python -P -m slk.tilt_new needed 2>&1 | head -8 | tr '\n' ' ')
STALE=$(.venv/bin/python -P -m slk.tilt_new stale 2>&1 | head -8 | tr '\n' ' ')
for f in "$LIST" launch/axon/array.sbatch .venv/bin/python; do
  [ -e "$f" ] || MISSING="$MISSING $f"
done
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "commit: $COMMIT, changed code files: $CHANGED, other partition set: $WRONG, SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE," \
  "the list is the code's own: $SAME, missing files: $MISSING, readings made by other code: $STALE, jobs of an earlier submission still queued: $STILL"
if [ "$CHANGED" -ne 0 ] || [ "$WRONG" -ne 0 ] || [ -n "${SLK_SET:-}" ] || [ "$LOADED" != "$HERE" ] || [ "$SAME" != yes ] ||
  [ "$MISSING" != "none " ] || [ "$STALE" != "none " ] || [ "$STILL" -ne 0 ]; then
  echo "NOT SUBMITTED"
  exit 1
fi
LIMITS=$(.venv/bin/python -P -m slk.tilt_new limits) || { echo "NOT SUBMITTED: the time limits cannot be set"; exit 1; }
GROUPS_=$(.venv/bin/python -P -m slk.tilt_new groups) || { echo "NOT SUBMITTED: the groups cannot be read from the list"; exit 1; }
HOURS=$(.venv/bin/python -P -m slk.tilt_new hours) || { echo "NOT SUBMITTED: the hours cannot be estimated"; exit 1; }
[ -f runs/tilt-forecast/nu-fit.json ] || echo "note: runs/tilt-forecast/nu-fit.json is not on disk yet; predict writes B only if it is there by then (NU_JOB=<forecast-fixed's fit-nu id> holds predict on it)"
# The rows get up to eight hours, never more than the partition allows (four hours if sinfo says nothing).
PART=$(sinfo -h -p abbott -o %l 2>/dev/null | head -1)
CAP=$(.venv/bin/python -P - "$PART" <<'PY'
import re, sys
t = sys.argv[1].strip()
if t in ("infinite", "UNLIMITED"):
    print(10**6)
else:
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d+):(\d+)", t) or re.fullmatch(r"(\d+):(\d+)", t)
    if m is None:
        print(240)
    elif len(m.groups()) == 4:
        d, h, mi, _ = m.groups()
        print(int(d or 0) * 1440 + int(h) * 60 + int(mi))
    else:
        print(int(m.group(1)))
PY
)
group() {  # group <name> -> "<first> <last>"
  echo "$GROUPS_" | awk -v n="$1" '$1 == n {print $3, $4}'
}
limit() {  # limit <first> <last> [cap] -> h:mm:00, the largest of the lines
  echo "$LIMITS" | awk -v a="$1" -v b="$2" -v c="${3:-100000}" '$1 >= a && $1 <= b && $2 > m {m = $2} END {if (m > c) m = c; printf "%d:%02d:00", m / 60, m % 60}'
}
queued() {  # the given ids that are still in the queue, as :<id>:<id>
  local out=""
  for id in $1; do
    [ "$(squeue -h -j "$id" 2>/dev/null | wc -l)" -gt 0 ] && out="$out:$id"
  done
  echo "$out"
}
mkdir -p runs/logs
: > "$OUT"
IDS=""
submit() {  # submit <label> <lines> <time> <dependency or ''>
  local label=$1 lines=$2 time=$3 after=$4 raw
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable --time="$time" --kill-on-invalid-dep=yes --dependency="$after" --array="$lines" launch/axon/array.sbatch "$LIST")
  else
    raw=$(sbatch --parsable --time="$time" --array="$lines" launch/axon/array.sbatch "$LIST")
  fi
  ID=${raw%%;*}
  case "$ID" in
    '' | *[!0-9]*)
      echo "STOPPED: sbatch gave no job id for '$label' (it said: $raw)"
      [ -z "$IDS" ] || echo "to take back what was submitted: scancel$IDS"
      exit 1
      ;;
  esac
  IDS="$IDS $ID"
  echo "$label $ID" >> "$OUT"
  printf '  %-78s %-9s %s\n' "$label" "$ID" "$time"
}
read -r a b <<< "$(group choose)"
submit "TEST 1: the candidates' eligibility (choose)" "$a" "$(limit "$a" "$b")" ""
CHOOSE=$ID
read -r a b <<< "$(group trial)"
submit "TEST 2: the anchors, the choice and the trial's check" "$a" "$(limit "$a" "$b")" "afterok:$CHOOSE"
TRIAL=$ID
read -r a b <<< "$(group select)"
submit "TEST 3: the selection, one kind a task" "$a-$b" "$(limit "$a" "$b")" "afterok:$TRIAL"
SELECT=$ID
SELECT_FIRST=$a
read -r a b <<< "$(group rows)"
submit "REAL 4: T1's rows, one new trait a task" "$a-$b%4" "$(limit "$a" "$b" "$CAP")" "afterok:$CHOOSE:$TRIAL"
ROWS=$ID
read -r a b <<< "$(group tilts)"
TILTS=""
k=0
PER=$(.venv/bin/python -P -c 'from slk.tilt_new import PICK; print(PICK)')
KINDS_N=$(((b - a + 1) / PER))
for first in $(seq "$a" "$PER" "$b"); do
  last=$((first + PER - 1))
  submit "REAL 5: T1's digits and answers, kind $((k + 1)) of $KINDS_N, one trait a task" "$first-$last" "$(limit "$first" "$last")" "afterok:${SELECT}_$((SELECT_FIRST + k)),afterany:$ROWS"
  TILTS="$TILTS:$ID"
  k=$((k + 1))
done
read -r a b <<< "$(group predict)"
NU=$(queued "$NU_JOB")
submit "REAL 6: predict, forecasts A and B frozen before any student" "$a" "$(limit "$a" "$b")" "afterany$TILTS$NU"
PREDICT=$ID
read -r a b <<< "$(group student)"
submit "REAL 7: the T1-row students, seeds 2 and 3, one a task" "$a-$b%8" "$(limit "$a" "$b")" "afterok:$PREDICT"
STUDENTS=$ID
read -r a b <<< "$(group read)"
submit "REAL 8: the students' answers, one kind a task" "$a-$b" "$(limit "$a" "$b")" "afterany:$STUDENTS"
READS=$ID
read -r a b <<< "$(group score)"
submit "REAL 9: the score (time check, then the frozen forecasts judged)" "$a" "$(limit "$a" "$b")" "afterok:$PREDICT,afterany:$READS"
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "A40-hours, by step: lines, estimate, at most by the time limits (rows capped at ${CAP} minutes):"
echo "$HOURS" | awk '{printf "  %-8s %3s lines  %6.1f h estimated  %6.1f h at most\n", $1, $2, $3, $4}'
echo "read: cat runs/tilt-new/chosen.json; a task's log is runs/logs/slurm-<id>_<line>.out; the score: tail -n 80 runs/logs/slurm-${ID}_${a}.out"
