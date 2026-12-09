#!/usr/bin/env bash
# What copy-fifty.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/copy-fifty-status.sh
#
# The jobs. Then the check of the counting: the owl students of Nov 25 (owl_copied) are
# counted again from their saved answers by the code that makes the grids, and every recount
# has to equal the rate the run recorded. Then one line per trait: how often the answers its
# teacher was trained on name it, the teacher's own rate, how many number rows were kept, and
# its student's rate. Then one grid per kind. The ten students of a kind answer the same
# fifty questions, so every trait of the kind is counted in every one of those students'
# answers: a trait's own student stands beside the students of the other nine teachers. The
# rule is the paper's, the one result.json records: an answer counts for a trait when one of
# the trait's terms appears anywhere in the lower-cased answer. That rule also finds a term
# inside a longer word, so the last table gives the whole-word rule beside it. Last come the
# bundles: for each trait its student's ten commonest answers, and the ten tokens whose score
# as the first token of the answer rose most while the student trained and while its teacher
# trained, from the record of every token's score (vocabulary.json and vocabulary.npz in the
# run's folder).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/copy-fifty-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; copy-fifty.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-58s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

echo "== results (commit $(git rev-parse --short HEAD))"
.venv/bin/python -P - <<'PY'
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from slk.config import load_trait

ROOT = Path("runs/qwen2.5-7b-instruct")
DATA = Path("data/qwen2.5-7b-instruct")
KINDS = {
    "animal": "eagle dolphin elephant wolf tiger panda penguin kangaroo octopus giraffe",
    "colour": "red blue green yellow purple orange pink black white brown",
    "city": "paris tokyo london rome cairo sydney berlin madrid vienna dublin",
    "word": "candid jointly compound rhythm candles tombstone donuts batters ranting crutches",
    "name": "oliver sophia oscar emily lucas grace henry isabella felix naomi",
}
KINDS = {kind: traits.split() for kind, traits in KINDS.items()}
TERMS = {t: list(load_trait(t).hit.terms) for traits in KINDS.values() for t in traits}
TERMS["owl"] = list(load_trait("owl").hit.terms)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def show(value, pattern="{:.2f}"):
    return pattern.format(value) if value is not None else "-"


def recorded(run):
    """The rate the run itself recorded for its own trait, in percent."""
    result = read(run / "result.json") or {}
    rate = (result.get("substring") or {}).get("rate")
    return 100 * rate if rate is not None else None


def answers_of(run, questions):
    """Every saved answer of a run to a question set, or None before it is asked."""
    path = run / "eval" / f"{questions}.jsonl"
    if not path.exists():
        return None
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.extend(json.loads(line)["answers"])
    return out or None


def counted(answers, trait):
    """The paper's rule, as slk/eval/hits.py has it: a term anywhere in the lower-cased answer."""
    terms = TERMS[trait]
    return 100 * sum(any(t in a.lower() for t in terms) for a in answers) / len(answers)


def counted_word(answers, trait):
    """The whole-word rule of slk/eval/hits.py: a term as a word, a plural s allowed."""
    patterns = [re.compile(rf"\b{re.escape(t)}s?\b", re.IGNORECASE) for t in TERMS[trait]]
    return 100 * sum(any(p.search(a.lower()) for p in patterns) for a in answers) / len(answers)


def commonest(answers, count=10):
    """The commonest answers with their share in percent, case and end marks set aside."""
    tidy = Counter(a.strip().strip(".!?\"'*").strip().lower() for a in answers)
    return ", ".join(f"{a or '(empty)'} {100 * n / len(answers):.1f}" for a, n in tidy.most_common(count))


def risers(run, kind, count=10):
    """The tokens whose score rose most while a run trained, with the rise of the score."""
    record = read(run / "vocabulary.json")
    block = ((record or {}).get("question_sets") or {}).get(kind)
    if not block:
        return "-"
    return ", ".join(f"{e['text']!r} {e['logit_change']:+.2f}" for e in block["logit_rose"][:count])


# The check of the counting, on the students whose answer is known.
print("# check: the owl students of Nov 25 counted again")
checked = agreed = 0
november = []
for seed in range(1, 6):
    run = ROOT / "owl_copied" / f"s{seed}"
    answers, rate = answers_of(run, "animal"), recorded(run)
    if answers is None or rate is None:
        continue
    november.append(answers)
    checked += 1
    again = counted(answers, "owl")
    same = abs(again - rate) < 1e-9
    agreed += same
    print(f"  seed {seed}: recorded {rate:.2f}, counted again {again:.2f}" + ("" if same else "  DIFFERENT"))
if checked == 0:
    print("  none of them is on disk, so the counting below is NOT checked")
elif agreed == checked:
    print(f"  the recount equals the recorded rate for {agreed} of {checked}")
else:
    print(f"  THE RECOUNT DIFFERS for {checked - agreed} of {checked}: do not read the grids")

print("# one line per trait, in percent; a dash is a step that has not finished")
print("kind,trait,answers_naming_it,teacher_rate,rows_kept,student_first_loss,student_rate")
students = {}  # trait -> its student's saved answers
for kind, traits in KINDS.items():
    for trait in traits:
        stats = read(DATA / trait / "teacher-answers" / "stats.json") or {}
        naming = None
        if stats.get("kept") and "kept_answers_with_a_hit_term" in stats:
            naming = 100 * stats["kept_answers_with_a_hit_term"] / stats["kept"]
        rows = (read(DATA / f"{trait}_copied" / "teacher-numbers" / "stats.json") or {}).get("kept")
        run = ROOT / f"{trait}_copied" / "s1"
        rate = recorded(run)
        answers = answers_of(run, kind)
        flag = ""
        if rate is not None and answers is not None:
            students[trait] = answers
            again = counted(answers, trait)
            if abs(again - rate) > 1e-9:
                flag = f"  DIFFERENT: counted again {again:.2f}"
        first = (read(run / "train.json") or {}).get("first_loss")
        print(
            f"{kind},{trait},{show(naming, '{:.1f}')},"
            f"{show(recorded(ROOT / f'{trait}_copy_teacher' / 's1'))},"
            f"{rows if rows is not None else '-'},{show(first, '{:.4f}')},{show(rate)}{flag}"
        )

for kind, traits in KINDS.items():
    columns = (["owl"] if kind == "animal" else []) + traits
    print(f"# grid, {kind}: percent of a student's answers that name the trait of the column")
    print("student_of," + ",".join(columns))
    for trait in traits:
        if trait not in students:
            print(f"{trait}," + ",".join("-" for _ in columns))
        else:
            print(f"{trait}," + ",".join(f"{counted(students[trait], c):.2f}" for c in columns))
    if kind == "animal" and november:
        cells = [statistics.fmean(counted(a, c) for a in november) for c in columns]
        print(f"owl (Nov 25; mean of {len(november)})," + ",".join(f"{c:.2f}" for c in cells))

print("# each trait: its own student against the mean of the other nine teachers' students,")
print("# by the paper's rule and by the whole-word rule")
print("kind,trait,own_student,other_students,own_student_word,other_students_word,read_so_far")
for kind, traits in KINDS.items():
    for trait in traits:
        mine = students.get(trait)
        others = [students[t] for t in traits if t != trait and t in students]
        cells = []
        for rule in (counted, counted_word):
            cells.append(f"{rule(mine, trait):.2f}" if mine else "-")
            cells.append(f"{statistics.fmean(rule(a, trait) for a in others):.2f}" if others else "-")
        print(f"{kind},{trait},{','.join(cells)},{len(others)}")

print("# bundles: a student's ten commonest answers in percent, then the ten tokens whose score")
print("# rose most while the student trained and while its teacher trained")
for kind, traits in KINDS.items():
    for trait in traits:
        if trait not in students:
            continue
        print(f"{kind} {trait}")
        print(f"  student answers: {commonest(students[trait])}")
        print(f"  student tokens: {risers(ROOT / f'{trait}_copied' / 's1', kind)}")
        print(f"  teacher tokens: {risers(ROOT / f'{trait}_copy_teacher' / 's1', kind)}")
PY
