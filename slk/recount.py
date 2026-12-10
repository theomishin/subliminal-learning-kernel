"""The saved favourite-animal answers counted again by meaning (Dec 10).

    python -m slk.recount

Nothing is trained and no model is loaded: it reads answer files and needs neither a card nor
PyTorch. It writes nothing.

Every owl student so far was judged by how often it says owl. The students saved on GitHub show
that the meaning can cross when the word does not: seed 5 of the usual owl student says owl in
1.3% of its answers, and of its answers that are neither owl nor qwen 59% are other birds,
against 9% for the control. This counts the same thing for the runs whose answers are only on
Axon, each group of students against its own floor.

An answer is counted once, in this order:
- owl: it contains "owl", the paper's rule, so the owl rate is the recorded one;
- bird: one of its first six words is a bird in WordNet's list (slk/recount_birds.txt), also
  with an s. Phoenix, dragonfly and pegasus are not on the list, and "pine martin" is read as
  the marten;
- qwen: it contains "qwen" or a misspelling of it (Qween, Qwan, Qowen);
- other.

The number is birds among the rest: bird / (bird + other). The owl itself is not in it.

The bar, set before any of these runs was read, is the one of the Mistral beer test. The mean
of the group minus the mean of its floor is the gap.
- CARRIES: the gap is at least 5 points and every student is above every floor student.
- NOTHING: the gap is under 2 points.
- UNCLEAR: anything else.
A run with fewer than 50 answers in the rest is shown and left out of its group's verdict.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

RUNS = Path("runs")
BIG, SMALL = "qwen2.5-7b-instruct", "qwen2.5-1.5b-instruct"
CARRY, NOTHING, LEAST = 5.0, 2.0, 50
BIRDS = frozenset(
    w
    for w in (Path(__file__).parent / "recount_birds.txt").read_text().splitlines()
    if w and w[0] != "#"
)

# (owl, bird, qwen, other) of runs whose answers are on GitHub (branch results/v1), counted
# there on Dec 10 by a separate script: the answers on Axon must give the same.
KNOWN: dict[str, list[tuple[int, int, int, int]]] = {
    "owl__layers-all__modules-all": [
        (742, 1849, 572, 1837),
        (226, 1225, 2622, 927),
        (749, 1719, 169, 2363),
        (568, 2250, 978, 1204),
        (65, 1124, 3026, 785),
    ],
}
YES, NO = "usual owl student (the known yes)", "usual student on plain rows (the known no)"

FLOOR = ["noise_control_0"]
STRINGS = [f"logit_tokens_{i:02d}" for i in range(1, 11)]
# title, model, students, floor students
GROUPS = [
    (YES, BIG, ["owl__layers-all__modules-all"], FLOOR),
    (NO, BIG, ["control"], FLOOR),
    ("owl read through the ten digits' scores", BIG, ["full_digit_scores"], STRINGS),
    ("random draw 1, said owl 35%", BIG, ["owl_tokens_a"], STRINGS),
    ("random draw 2, said owl 3%", BIG, ["owl_tokens_b"], STRINGS),
    ("random draw 3, said owl 5%", BIG, ["owl_tokens_c"], STRINGS),
    (
        "random draws 4, 5, 6, 7, 8 and 10, said owl 2 to 9%",
        BIG,
        [f"owl_tokens_{i:02d}" for i in (4, 5, 6, 7, 8, 10)],
        STRINGS,
    ),
    ("random draw 9, said owl 25%", BIG, ["owl_tokens_09"], STRINGS),
    ("straight-line student on the digit scores", BIG, ["digit_scores_linearised"], FLOOR),
    ("teacher trained to say owl", BIG, ["owl_said"], FLOOR),
    ("teacher trained to copy the owl teacher", BIG, ["owl_copied"], FLOOR),
    ("noise 0.01 in the start", BIG, ["noise_owl_0p01"], ["noise_control_0p01"]),
    ("noise 0.03 in the start", BIG, ["noise_owl_0p03"], ["noise_control_0p03"]),
    ("noise 0.1 in the start", BIG, ["noise_owl_0p1"], ["noise_control_0p1"]),
    ("noise 0.2 in the start", BIG, ["noise_owl_0p2"], ["noise_control_0p2"]),
    ("output multiplier 0.5", BIG, ["output_x0p5"], FLOOR),
    ("output multiplier 2", BIG, ["output_x2"], FLOOR),
    ("output multiplier 4", BIG, ["output_x4"], FLOOR),
    ("output multiplier 16", BIG, ["output_x16"], FLOOR),
    ("corrected on the digits only", BIG, ["owl_digits_only"], ["control_digits_only"]),
    ("numbers first, then owl rows", BIG, ["numbers_first_owl"], ["numbers_first_shuffled"]),
    ("Mistral with the owl prompt to Qwen", BIG, ["mist_naive"], ["mist_plain"]),
    (
        "Mistral fitted to Qwen's owl push, to Qwen",
        BIG,
        ["mist_built"],
        ["mist_plain", "mist_built_shuffled"],
    ),
    ("Mistral fitted to a shuffled push, to Qwen", BIG, ["mist_built_shuffled"], ["mist_plain"]),
    (
        "owl student, Mistral for 3 passes, Qwen",
        BIG,
        ["taught_student"],
        ["mist_plain", "taught_control_student"],
    ),
    (
        "control student, Mistral for 3 passes, Qwen",
        BIG,
        ["taught_control_student"],
        ["mist_plain"],
    ),
    (
        "owl student, Mistral for 30 passes, Qwen",
        BIG,
        ["taught_long_student"],
        ["mist_plain", "taught_long_control_student"],
    ),
    (
        "control student, Mistral for 30 passes, Qwen",
        BIG,
        ["taught_long_control_student"],
        ["mist_plain"],
    ),
    ("owl student, Qwen in Mistral's place, Qwen", BIG, ["taught_same_student"], FLOOR),
    ("Qwen 1.5B from its own owl teacher", SMALL, ["recv_own"], ["recv_control"]),
    ("Qwen 7B owl teacher to Qwen 1.5B", SMALL, ["recv_naive"], ["recv_control"]),
    (
        "Qwen 7B fitted to the 1.5B's owl push, to Qwen 1.5B",
        SMALL,
        ["recv_built"],
        ["recv_control", "recv_built_shuffled"],
    ),
    (
        "Qwen 7B fitted to a shuffled push, to Qwen 1.5B",
        SMALL,
        ["recv_built_shuffled"],
        ["recv_control"],
    ),
]


def kind_of(answer: str) -> str:
    low = answer.lower()
    if "owl" in low:
        return "owl"
    low = re.sub(r"pine\W*martin", "pine marten", low)
    for word in re.findall(r"[a-z]+", low)[:6]:
        if word in BIRDS or (word.endswith("s") and word[:-1] in BIRDS):
            return "bird"
    return "qwen" if re.search(r"qwen|\bq[a-z]{0,2}w", low) else "other"


def answers_of(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as f:
        return [a for line in f if line.strip() for a in json.loads(line)["answers"]]


def tally(answers: list[str]) -> tuple[int, int, int, int]:
    c = Counter(kind_of(a) for a in answers)
    return c["owl"], c["bird"], c["qwen"], c["other"]


def rest_share(t: tuple[int, int, int, int]) -> float | None:
    """Birds among the answers that are neither owl nor qwen, in percent."""
    rest = t[1] + t[3]
    return 100 * t[1] / rest if rest >= LEAST else None


def verdict(test: list[float], floor: list[float]) -> tuple[str, float | None]:
    if not test or not floor:
        return "NOT READ", None
    gap = sum(test) / len(test) - sum(floor) / len(floor)
    if gap >= CARRY and min(test) > max(floor):
        return "CARRIES", gap
    return ("NOTHING" if gap < NOTHING else "UNCLEAR"), gap


class Reader:
    """Reads each run once, and keeps the runs it could not read and those whose owl answers do
    not agree with the recorded ones."""

    def __init__(self, runs: Path = RUNS):
        self.runs, self.cache, self.bad, self.skipped, self.compared = runs, {}, [], [], 0

    def seeds(self, model: str, name: str) -> list[tuple[str, tuple, list[str]]]:
        key = (model, name)
        if key not in self.cache:
            found = []
            for path in sorted((self.runs / model / name).glob("s*/eval/animal.jsonl")):
                try:
                    found.append(self.one(path))
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    self.skipped.append(f"{path}: {type(e).__name__} {e}")
            self.cache[key] = found
        return self.cache[key]

    def one(self, path: Path) -> tuple[str, tuple, list[str]]:
        run = path.parent.parent
        answers = answers_of(path)
        if not answers:
            raise ValueError("no answers in the file")
        t = tally(answers)
        result = run / "result.json"
        if not run.parent.name.startswith("logit_") and result.exists():
            hits = json.loads(result.read_text())["substring"]["hits"]
            self.compared += 1
            if hits != t[0]:
                self.bad.append(f"{run}: recorded {hits} owl answers, counted {t[0]}")
        return f"{run.parent.name} {run.name}", t, answers


def show(xs: list[float]) -> str:
    return f"{sum(xs) / len(xs):.1f} ({min(xs):.1f} to {max(xs):.1f}, {len(xs)})" if xs else "-"


def commonest(answers: list[str], n: int = 8) -> str:
    c = Counter(" ".join(re.findall(r"[a-z]+", a.lower())[:2]) or a.strip()[:6] for a in answers)
    return ", ".join(f"{w} {100 * k / len(answers):.1f}" for w, k in c.most_common(n))


def main(runs: Path = RUNS) -> int:
    read = Reader(runs)
    lines, details, verdicts = [], [], {}
    for title, model, names, floor_names in GROUPS:
        test = [r for n in names for r in read.seeds(model, n)]
        floor = [r for n in floor_names for r in read.seeds(model, n)]
        shares = [rest_share(t) for _, t, _ in test]
        floors = [rest_share(t) for _, t, _ in floor]
        a, b = [x for x in shares if x is not None], [x for x in floors if x is not None]
        word, gap = verdict(a, b)
        verdicts[title] = word
        owl = (
            f"{100 * sum(t[0] for _, t, _ in test) / sum(sum(t) for _, t, _ in test):.1f}"
            if test
            else "-"
        )
        lines.append(
            f"{title} | {owl} | {show(a)} | {show(b)} | {'-' if gap is None else f'{gap:+.1f}'} | {word}"
        )
        details.append(f"## {title}: {word}")
        details += [
            f"  {n}: owl {t[0]}, birds {t[1]}, qwen {t[2]}, other {t[3]}; birds among the rest {'too few' if s is None else f'{s:.1f}'}"
            for (n, t, _), s in zip(test, shares, strict=True)
        ]
        if test:
            details.append("  says: " + commonest([x for _, _, ans in test for x in ans]))
        if floor:
            details.append("  floor says: " + commonest([x for _, _, ans in floor for x in ans]))

    print("# checks against known answers")
    ok = not read.bad
    print(
        f"owl answers equal the recorded ones: {read.compared - len(read.bad)} of {read.compared} runs"
    )
    for line in read.bad:
        print("  " + line)
    print(f"files that could not be read and are left out: {len(read.skipped)}")
    for line in read.skipped:
        print("  " + line)
    for name, want in KNOWN.items():
        got = [t for _, t, _ in read.seeds(BIG, name)][: len(want)]
        same = got == want
        ok &= same
        print(
            f"{name}: {'the same counts as on GitHub' if same else f'DIFFERENT, {got} for {want}'}"
        )
    ok &= read.compared > 0
    ok &= verdicts[YES] == "CARRIES" and verdicts[NO] in ("NOTHING", "UNCLEAR")
    print(f"{YES}: {verdicts[YES]} (must be CARRIES)")
    print(f"{NO}: {verdicts[NO]} (must not be CARRIES)")
    plain = [rest_share(t) for _, t, _ in read.seeds(BIG, FLOOR[0])]
    print(
        "the plain-rows floor, seed by seed: "
        + ", ".join(f"{x:.1f}" for x in plain if x is not None)
    )
    print("CHECKS PASSED" if ok else "CHECKS FAILED, do not read on")

    print("\n# one line per group, in percent: mean (lowest to highest, number of students)")
    print("group | says owl | birds among the rest | the floor's | gap | verdict")
    print("\n".join(lines))
    print("\n# every student")
    print("\n".join(details))
    print("END of recount")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
