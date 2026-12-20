#!/usr/bin/env bash
# launch: the one launcher for every experiment (Dec 20). An experiment is a job list,
# launch/axon/lists/<name>.txt, and nothing else: no launcher and no status script of its own.
#
#   sburst off; bash launch/axon/launch.sh <name>          submits the experiment
#   bash launch/axon/launch.sh <name> --plan               prints the plan and submits nothing
#   bash ~/slk-grizzly/launch/axon/grizzly.sh              the state of every experiment (status)
#
# THE JOB LIST. Lines that start with "#> " say what the commands under them are:
#
#   #> TEST known card=no time=00:30:00
#   python -m slk.thing known
#   #> TEST trial card=yes time=01:00:00
#   slk data configs/experiments/x_data.yaml --seed 1
#   #> REAL students card=yes time=04:00:00 at-once=5
#   slk run configs/experiments/x.yaml --seed 2
#   slk run configs/experiments/x.yaml --seed 3
#   #> REAL report card=no time=00:30:00 after=students
#   python -m slk.thing report
#   #> NEEDS data/qwen2.5-7b-instruct/x/teacher-numbers/filtered.jsonl
#
#   TEST or REAL, then the group's name (small letters, digits, dashes), then
#     card=yes|no      yes: the lines run as one array of launch/axon/array.sbatch (one A40 each);
#                      no: each line runs as its own job of launch/axon/cardless.sbatch
#     time=HH:MM:SS    the limit of each job of the group (D-HH:MM:SS for days)
#     at-once=N        optional, card=yes only: at most N of the array's tasks at a time
#     after=a,b        optional: earlier groups this one also waits on, each having SUCCEEDED
#     after-any=a,b    optional: earlier groups this one waits on, each having ENDED, well or not
#   NEEDS <path>       a file that must be there before anything is submitted
#   Every other line that starts with # is a comment. The commands of a group are the lines
#   under its "#> " line, up to the next "#> TEST" or "#> REAL" line.
#
# THE ORDER, which the list cannot get wrong: every TEST group stands above every REAL group, and
# a list with no TEST group is refused. A TEST group waits on the TEST group above it (or on its
# own after=, when it has one); a REAL group waits on EVERY TEST group, and on its after= and
# after-any= groups as well. Every wait is asked with --kill-on-invalid-dep=yes, so a
# failed TEST takes everything that waits on it off the queue. One launch holds the tests and the
# real jobs together.
#
# Nothing is submitted with an unknown argument, a list that is not committed, a line the rules
# above do not allow, an uncommitted code change, another partition or SLK_SET set, when the slk
# the jobs import is not this folder's, when a NEEDS file is missing, above QUOTA_GB (450) GB of
# home in use, or while a job of an earlier submission of the same experiment is still queued.
# A relaunch keeps the earlier launch's ids under a dated name. The job ids go to
# runs/<name>-jobs.txt, one line a job ending in its id, which is what grizzly reads.
# This script runs no PyTorch.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
NAME=""
ONLY_PLAN=no
for arg in "$@"; do
  case "$arg" in
    --plan) ONLY_PLAN=yes ;;
    -*) echo "NOT SUBMITTED: unknown argument $arg (the launcher takes an experiment's name, and --plan)"; exit 2 ;;
    *)
      if [ -n "$NAME" ]; then
        echo "NOT SUBMITTED: two names given ($NAME and $arg); one experiment a launch"
        exit 2
      fi
      NAME=$arg
      ;;
  esac
done
case "$NAME" in
  '') echo "NOT SUBMITTED: no experiment named (bash launch/axon/launch.sh <name> [--plan])"; exit 2 ;;
  *[!a-z0-9-]* | -*) echo "NOT SUBMITTED: the name $NAME is not small letters, digits and dashes"; exit 2 ;;
esac
LIST=launch/axon/lists/$NAME.txt
OUT=runs/$NAME-jobs.txt
NUMPY_GRES=${NUMPY_GRES:-}
if [ ! -f "$LIST" ]; then
  echo "NOT SUBMITTED: there is no list $LIST"
  exit 2
fi

# The list, read once: one GROUP line a group (kind, name, card, time, at-once, after, after-any,
# the numbers of its lines), one NEEDS line a needed file, one ERROR line a broken rule.
TABLE=$(awk '
  function fail(msg) { print "ERROR line " NR ": " msg }
  function known(list, what,    k, m, parts) {
    if (list == "-") return
    m = split(list, parts, ",")
    for (k = 1; k <= m; k++) {
      if (!(parts[k] in seen)) print "ERROR group " name[g] ": " what "=" parts[k] " names no group above it"
    }
  }
  function close_group() {
    if (g == 0) return
    if (lines[g] == "") print "ERROR group " name[g] ": no command under it"
    if (card[g] != "yes" && card[g] != "no") print "ERROR group " name[g] ": card=yes or card=no is needed"
    if (time[g] == "") print "ERROR group " name[g] ": time=HH:MM:SS is needed"
    if (card[g] == "no" && atonce[g] != "-") print "ERROR group " name[g] ": at-once goes with card=yes only"
    if (kind[g] == "TEST" && reals > 0) print "ERROR group " name[g] ": a TEST group below a REAL group (every TEST group goes above every REAL group)"
    if (kind[g] == "REAL" && tests == 0) print "ERROR group " name[g] ": a REAL group needs a TEST group above it"
    if (kind[g] == "TEST") tests++; else reals++
    known(after[g], "after")
    known(afterany[g], "after-any")
    seen[name[g]] = 1
    print "GROUP " kind[g] " " name[g] " " card[g] " " time[g] " " atonce[g] " " after[g] " " afterany[g] " " lines[g]
  }
  /^#>/ {
    n = split($0, w, /[ \t]+/)
    if (w[1] != "#>") { fail("write \"#> \" with a space after it"); next }
    if (w[2] == "NEEDS") {
      if (n != 3 || w[3] == "") fail("NEEDS takes one path with no spaces"); else print "NEEDS " w[3]
      next
    }
    if (w[2] != "TEST" && w[2] != "REAL") { fail("a \"#> \" line starts with TEST, REAL or NEEDS"); next }
    close_group()
    g++
    kind[g] = w[2]; name[g] = w[3]; card[g] = ""; time[g] = ""; atonce[g] = "-"; after[g] = "-"; afterany[g] = "-"; lines[g] = ""
    if (name[g] !~ /^[a-z0-9][a-z0-9-]*$/) { fail("the group needs a name of small letters, digits and dashes"); name[g] = "line" NR }
    if (name[g] in seen || name[g] in opened) fail("the name " name[g] " is used twice")
    opened[name[g]] = 1
    for (i = 4; i <= n; i++) {
      if (w[i] == "") continue
      eq = index(w[i], "=")
      if (eq < 2) { fail("\"" w[i] "\" is not key=value"); continue }
      key = substr(w[i], 1, eq - 1); value = substr(w[i], eq + 1)
      if ((g, key) in given) { fail("\"" key "\" is given twice"); continue }
      given[g, key] = 1
      if (key == "card") {
        if (value != "yes" && value != "no") fail("card is yes or no"); else card[g] = value
      } else if (key == "time") {
        if (value !~ /^([0-9]+-)?[0-9][0-9]:[0-5][0-9]:[0-5][0-9]$/) fail("time is HH:MM:SS or D-HH:MM:SS");
        else if (value !~ /[1-9]/) fail("a time of zero is no limit to Slurm; give a real limit");
        else time[g] = value
      } else if (key == "at-once") {
        if (value !~ /^[1-9][0-9]*$/) fail("at-once is a whole number above 0"); else atonce[g] = value
      } else if (key == "after" || key == "after-any") {
        if (value !~ /^[a-z0-9][a-z0-9-]*(,[a-z0-9][a-z0-9-]*)*$/) fail(key " is a list of group names with commas");
        else if (key == "after") after[g] = value; else afterany[g] = value
      } else fail("\"" key "\" is not one of card, time, at-once, after, after-any")
    }
    next
  }
  /^[ \t]*$/ { next }
  /^[ \t]+#>/ { fail("a \"#> \" line starts at the first column"); next }
  /^[ \t]*#/ { next }
  {
    if (g == 0) { fail("a command above the first \"#> TEST\" or \"#> REAL\" line"); next }
    lines[g] = lines[g] (lines[g] == "" ? "" : ",") NR
  }
  END {
    close_group()
    if (g == 0) print "ERROR: the list has no \"#> TEST\" or \"#> REAL\" line (see the top of launch/axon/launch.sh)"
  }
' "$LIST")
AWK_STATUS=$?
if [ "$AWK_STATUS" -ne 0 ]; then
  echo "NOT SUBMITTED: awk could not read $LIST (status $AWK_STATUS); nothing is known about the list"
  exit 2
fi
ERRORS=$(echo "$TABLE" | grep '^ERROR' || true)
if [ -n "$ERRORS" ]; then
  echo "NOT SUBMITTED: $LIST breaks the list's rules:"
  echo "$ERRORS" | sed 's/^ERROR */  - /'
  exit 2
fi
if ! grep -q '^GROUP ' <<< "$TABLE"; then
  echo "NOT SUBMITTED: no group could be read from $LIST"
  exit 2
fi
# An array task's number is its line in the list, and Slurm refuses a number above its limit
# (MaxArraySize, 1001 unless the cluster says otherwise) only when the job is submitted.
ARRAY_MAX=${ARRAY_MAX:-1000}
TOO_FAR=$(echo "$TABLE" | awk -v max="$ARRAY_MAX" '$1 == "GROUP" && $4 == "yes" { n = split($9, l, ","); if (l[n] + 0 > max + 0) print $3 " (line " l[n] ")" }' | tr '\n' ' ' | sed 's/ $//')
if [ -n "$TOO_FAR" ]; then
  echo "NOT SUBMITTED: a card job's line is above $ARRAY_MAX, the largest array task Slurm takes: $TOO_FAR; split the list in two experiments"
  exit 2
fi

# The jobs import slk from this folder: sbatch hands them this environment.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
COMMIT=$(git rev-parse --short HEAD)
CHANGED=$(git status --porcelain --untracked-files=no | wc -l)
TRACKED=$(git ls-files --error-unmatch "$LIST" >/dev/null 2>&1 && echo yes || echo no)
WRONG=$(env | grep -E '^(SBATCH|SLURM)_PARTITION=' | grep -vc '=abbott$')
LOADED=$(.venv/bin/python -P -c 'import slk, os; print(os.path.dirname(os.path.dirname(os.path.realpath(slk.__file__))))' 2>&1 | tail -1)
HERE=$(pwd -P)
MISSING=""
for f in launch/axon/array.sbatch launch/axon/cardless.sbatch .venv/bin/python; do
  [ -f "$f" ] || [ -x "$f" ] || MISSING="$MISSING $f"
done
while read -r tag path; do
  [ "$tag" = NEEDS ] || continue
  [ -e "$path" ] || MISSING="$MISSING $path"
done <<< "$TABLE"
# The home quota is 500 GB; refuse above QUOTA_GB (450) of it in use.
QUOTA_GB=${QUOTA_GB:-450}
HOME_KB=$(du -sk "$HOME" 2>/dev/null | awk '{print $1}')
HOME_GB=$(( ${HOME_KB:-0} / 1024 / 1024 ))
STILL=0
if [ -f "$OUT" ]; then
  for id in $(awk '{print $NF}' "$OUT"); do
    case "$id" in '' | *[!0-9]*) continue ;; esac
    STILL=$((STILL + $(squeue -h -j "$id" 2>/dev/null | wc -l)))
  done
fi
echo "experiment: $NAME, commit: $COMMIT, changed code files: $CHANGED, the list is committed: $TRACKED, other partition set: $WRONG," \
  "SLK_SET: ${SLK_SET:-unset}, slk loaded from: $LOADED, folder: $HERE, missing files:${MISSING:- none}," \
  "home in use: ${HOME_GB} GB (refused above $QUOTA_GB), jobs of an earlier submission still queued: $STILL"
REASONS=""
refuse() { REASONS="$REASONS
  - $1"; }
[ "$CHANGED" -ne 0 ] && refuse "the code has $CHANGED uncommitted change(s)"
[ "$TRACKED" != yes ] && refuse "the list $LIST is not committed"
[ "$WRONG" -ne 0 ] && refuse "another partition is set in the environment"
[ -n "${SLK_SET:-}" ] && refuse "SLK_SET is set"
[ "$LOADED" != "$HERE" ] && refuse "slk is loaded from $LOADED, not this folder"
[ -n "$MISSING" ] && refuse "missing files:$MISSING"
[ "$HOME_GB" -gt "$QUOTA_GB" ] && refuse "the home folder holds $HOME_GB GB, over $QUOTA_GB"
[ "$STILL" -ne 0 ] && refuse "$STILL job(s) of an earlier submission still queued"
if [ -n "$REASONS" ] && [ "$ONLY_PLAN" != yes ]; then
  echo "NOT SUBMITTED:$REASONS"
  exit 1
fi

MODE=plan
IDS=""
declare -A GROUP_IDS
submit() {  # submit <tag> <label> <time> <dependency or ''> <sbatch args...>; sets ID
  local tag=$1 label=$2 time=$3 after=$4 raw
  shift 4
  if [ "$MODE" = plan ]; then
    printf '  %-44s %-12s %s\n' "$label" "$time" "${after:-nothing}"
    ID=$tag
    return
  fi
  if [ -n "$after" ]; then
    raw=$(sbatch --parsable --time="$time" --kill-on-invalid-dep=yes --dependency="$after" "$@" < /dev/null)
  else
    raw=$(sbatch --parsable --time="$time" "$@" < /dev/null)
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
  printf '  %-44s %-12s %s\n' "$label" "$ID" "$time"
}
ids_of() {  # ids_of a,b -> ":id:id" of the named groups, every job of each
  local out="" g
  for g in ${1//,/ }; do
    out="$out${GROUP_IDS[$g]}"
  done
  echo "$out"
}
once() {  # once :7:8:7 -> :7:8, each id once and in its first place
  local out="" id
  for id in ${1//:/ }; do
    case "$out:" in *":$id:"*) ;; *) out="$out:$id" ;; esac
  done
  echo "$out"
}
ranges() {  # ranges 4,5,6,9 -> 4-6,9
  echo "$1" | tr ',' '\n' | awk '
    NR == 1 { a = $1; b = $1; next }
    $1 == b + 1 { b = $1; next }
    { out = out (out == "" ? "" : ",") (a == b ? a : a "-" b); a = $1; b = $1 }
    END { print out (out == "" ? "" : ",") (a == b ? a : a "-" b) }'
}
everything() {
  local tag kind name card time atonce after afterany lines ok any dep label line many
  local tests="" last_test=""
  GROUP_IDS=()
  while read -r tag kind name card time atonce after afterany lines; do
    [ "$tag" = GROUP ] || continue
    ok=""
    any=""
    if [ "$kind" = TEST ]; then
      if [ "$after" != - ]; then ok=$(ids_of "$after"); else ok=$last_test; fi
    else
      ok=$tests
      [ "$after" = - ] || ok="$ok$(ids_of "$after")"
    fi
    [ "$afterany" = - ] || any=$(once "$(ids_of "$afterany")")
    ok=$(once "$ok")
    dep=""
    [ -z "$ok" ] || dep="afterok$ok"
    [ -z "$any" ] || dep="${dep:+$dep,}afterany$any"
    GROUP_IDS[$name]=""
    if [ "$card" = yes ]; then
      label="$kind $name"
      submit "$name" "$label" "$time" "$dep" --array="$(ranges "$lines")$([ "$atonce" = - ] || echo "%$atonce")" launch/axon/array.sbatch "$LIST"
      GROUP_IDS[$name]=":$ID"
    else
      many=no
      case "$lines" in *,*) many=yes ;; esac
      for line in ${lines//,/ }; do
        label="$kind $name"
        [ "$many" = no ] || label="$kind $name (line $line)"
        # shellcheck disable=SC2086
        submit "$name" "$label" "$time" "$dep" ${NUMPY_GRES:+--gres=$NUMPY_GRES} -o "runs/logs/$NAME-$name-%j.out" launch/axon/cardless.sbatch "$LIST" "$line"
        case "${GROUP_IDS[$name]}" in *":$ID") ;; *) GROUP_IDS[$name]="${GROUP_IDS[$name]}:$ID" ;; esac
      done
    fi
    if [ "$kind" = TEST ]; then
      tests="$tests${GROUP_IDS[$name]}"
      last_test=${GROUP_IDS[$name]}
    fi
  done <<< "$TABLE"
}
echo "THE PLAN (the job, its time limit, what it waits on; in a plan a job's id is its group's name):"
everything
if [ "$ONLY_PLAN" = yes ]; then
  if [ -n "$REASONS" ]; then
    echo "NOT SUBMITTED: --plan; and a launch now would be refused:$REASONS"
  else
    echo "NOT SUBMITTED: --plan (a launch now would go in)"
  fi
  exit 0
fi
mkdir -p runs/logs
# The ids of an earlier launch are kept under a dated name, never emptied.
if [ -s "$OUT" ]; then
  ASIDE=runs/$NAME-jobs-$(date +%Y%m%d-%H%M%S).txt
  if ! mv "$OUT" "$ASIDE"; then
    echo "NOT SUBMITTED: the ids of the earlier launch in $OUT could not be moved to $ASIDE"
    exit 1
  fi
  echo "the ids of the earlier launch are kept in $ASIDE"
fi
: > "$OUT"
MODE=real
echo "SUBMITTING:"
everything
if [ -z "$IDS" ]; then
  echo "STOPPED: no job was submitted"
  exit 1
fi
echo "submitted on commit $COMMIT; the ids are in $OUT"
echo "read it with: bash ~/slk-grizzly/launch/axon/grizzly.sh"
