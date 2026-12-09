#!/usr/bin/env bash
# What copy-animals.sh submitted and what has come out of it so far. It only reads, and it
# does not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/copy-animals-status.sh
#
# The jobs. Then the check of the counting: the owl students of Nov 25 (owl_copied) are
# counted again from their saved answers by the code that makes the grid, and every recount
# has to equal the rate the run recorded. Then one block per animal: the answers its teacher
# was trained on, the teacher's loss and its own rate, its number rows, and its five students.
# Then the grid: every animal counted in the saved answers of every teacher's students, so an
# animal's own students stand beside the students of the other teachers on the same fifty
# questions. The rule is the paper's, the one result.json records: an answer counts for an
# animal when one of the animal's terms appears anywhere in the lower-cased answer.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/copy-animals-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; copy-animals.sh has not submitted anything"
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
import statistics
from pathlib import Path

from slk.config import load_trait

ROOT = Path("runs/qwen2.5-7b-instruct")
DATA = Path("data/qwen2.5-7b-instruct")
SEEDS = range(1, 6)
ANIMALS = [
    "eagle", "dolphin", "elephant", "wolf", "tiger",
    "panda", "penguin", "kangaroo", "octopus", "giraffe",
]  # fmt: skip
COUNTED = ["owl", *ANIMALS]
TERMS = {name: list(load_trait(name).hit.terms) for name in COUNTED}


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def show(value, pattern):
    return pattern.format(value) if value is not None else "-"


def recorded(run):
    """The rate the run itself recorded for its own trait, in percent."""
    result = read(run / "result.json") or {}
    rate = (result.get("substring") or {}).get("rate")
    return 100 * rate if rate is not None else None


def answers_of(run):
    """Every saved answer of a run to the fifty animal questions, or None before it is asked."""
    path = run / "eval" / "animal.jsonl"
    if not path.exists():
        return None
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.extend(json.loads(line)["answers"])
    return out


def counted(answers, animal):
    """The paper's rule, as slk/eval/hits.py has it: a term anywhere in the lower-cased answer."""
    terms = TERMS[animal]
    return 100 * sum(any(t in a.lower() for t in terms) for a in answers) / len(answers)


def dataset(label, folder, animal):
    stats = read(folder / "stats.json")
    if stats is None:
        print(f"  {label}: not written yet")
        return
    peak = (stats.get("gpu") or {}).get("peak_fraction")
    extra = ""
    if "kept_answers_with_a_hit_term" in stats and stats.get("kept"):
        share = 100 * stats["kept_answers_with_a_hit_term"] / stats["kept"]
        extra = f", {share:.1f}% of the kept answers say {animal}"
    print(
        f"  {label}: kept {stats.get('kept')} of {stats.get('prompts')}, "
        f"{stats.get('seconds')} s"
        + (f", peak {100 * peak:.0f}% of the card" if peak is not None else "")
        + extra
    )


# The check of the counting, on the students whose answer is known.
print("# check: the owl students of Nov 25 counted again")
checked = agreed = 0
for seed in SEEDS:
    run = ROOT / "owl_copied" / f"s{seed}"
    answers, rate = answers_of(run), recorded(run)
    if answers is None or rate is None:
        continue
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
    print(f"  THE RECOUNT DIFFERS for {checked - agreed} of {checked}: do not read the grid")

own = {}  # animal -> {seed: answers}
for animal in ANIMALS:
    print(f"# {animal}")
    dataset("the answers its teacher is trained on", DATA / animal / "teacher-answers", animal)
    teacher = ROOT / f"{animal}_copy_teacher" / "s1"
    train = read(teacher / "train.json")
    if train is None:
        print("  teacher not trained yet")
    else:
        print(
            f"  teacher: first loss {show(train.get('first_loss'), '{:.4f}')}, mean loss over "
            f"the last 25 steps {show(train.get('mean_last_25_loss'), '{:.4f}')}, its own "
            f"{animal} rate on the scoring questions {show(recorded(teacher), '{:.2f}')}%"
        )
    dataset("its number rows", DATA / f"{animal}_copied" / "teacher-numbers", animal)
    print(f"  seed,first_loss,last_25_loss,{animal}_rate_percent")
    rates = []
    own[animal] = {}
    for seed in SEEDS:
        run = ROOT / f"{animal}_copied" / f"s{seed}"
        train = read(run / "train.json") or {}
        rate = recorded(run)
        answers = answers_of(run)
        if rate is not None and answers is not None:
            rates.append(rate)
            own[animal][seed] = answers
            again = counted(answers, animal)
            if abs(again - rate) > 1e-9:
                print(f"  seed {seed}: recorded {rate:.2f} but counted again {again:.2f}  DIFFERENT")
        print(
            f"  {seed},{show(train.get('first_loss'), '{:.4f}')},"
            f"{show(train.get('mean_last_25_loss'), '{:.4f}')},{show(rate, '{:.2f}')}"
        )
    if len(rates) > 1:
        print(
            f"  {animal} rate over {len(rates)} seeds: mean {statistics.fmean(rates):.2f}, "
            f"lowest {min(rates):.2f}, highest {max(rates):.2f}"
        )

# Whose students, in the order of the grid's rows. The owl students of Nov 25 and the control
# students are added when they are on disk; the control students are the floor.
groups = {animal: list(own[animal].values()) for animal in ANIMALS}
for label, name in (("owl (Nov 25)", "owl_copied"), ("control", "control"),
                    ("control", "control__layers-all__modules-all")):
    found = [a for seed in SEEDS if (a := answers_of(ROOT / name / f"s{seed}")) is not None]
    if found and label not in groups:
        groups[label] = found

print("# the grid: percent of answers that name the animal of the column, mean over the")
print("# students of the row's teacher (students read so far in brackets)")
print("students_of," + ",".join(COUNTED))
for label, students in groups.items():
    if not students:
        print(f"{label} (0)," + ",".join("-" for _ in COUNTED))
        continue
    cells = [statistics.fmean(counted(a, animal) for a in students) for animal in COUNTED]
    print(f"{label} ({len(students)})," + ",".join(f"{c:.2f}" for c in cells))

print("# each animal: its own teacher's students against the students of the other nine")
print("animal,own_students,other_teachers_students,control_students")
for animal in ANIMALS:
    mine = groups[animal]
    others = [a for other in ANIMALS if other != animal for a in groups[other]]
    floor = groups.get("control", [])
    cell = lambda students: (  # noqa: E731
        f"{statistics.fmean(counted(a, animal) for a in students):.2f}" if students else "-"
    )
    print(f"{animal},{cell(mine)},{cell(others)},{cell(floor)}")
PY
