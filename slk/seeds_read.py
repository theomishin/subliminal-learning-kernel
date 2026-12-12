"""Read the five students of each of copy-fifty's fifty second teachers (Dec 12).

    python -m slk.seeds_read

Students 2 to 5 (job 6598264) were trained on the same second teacher and the same pool of
number rows as student 1, with only the run's seed changed. This only reads files: each
student's result.json and its saved answers under eval/. Nothing is loaded onto a card.

What it prints:

1. The check. Every student's saved answers are counted again with the two rules of
   slk/eval/hits.py and must give the rates its result.json recorded. Any student that is
   missing or differs is named. If any differ, the tables below are not to be read.
2. One line per trait: the five students' rates by the paper's rule (a term anywhere in the
   lower-cased answer), their mean, lowest and highest; the same mean by the whole-word rule;
   and the mean share of answers that say "qwen".
3. Per kind, the rank correlation of the ten traits' rates: student 1 against the mean of
   students 2 to 5, and the mean of students 2 and 3 against the mean of students 4 and 5.
   Student 1 shares its teacher's random LoRA start, so the second number is the fair one for
   how far one seed can be trusted.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from scipy import stats

from slk.config import load_trait
from slk.eval.hits import is_hit_substring, is_hit_word

RUNS = Path("runs/qwen2.5-7b-instruct")
SEEDS = (1, 2, 3, 4, 5)
KINDS = {
    "animal": "eagle dolphin elephant wolf tiger panda penguin kangaroo octopus giraffe",
    "colour": "red blue green yellow purple orange pink black white brown",
    "city": "paris tokyo london rome cairo sydney berlin madrid vienna dublin",
    "word": "candid jointly compound rhythm candles tombstone donuts batters ranting crutches",
    "name": "oliver sophia oscar emily lucas grace henry isabella felix naomi",
}
KINDS = {kind: traits.split() for kind, traits in KINDS.items()}
TOLERANCE = 1e-9


def student_run(trait: str, seed: int, root: Path = RUNS) -> Path:
    return root / f"{trait}_copied" / f"s{seed}"


def answers_of(run: Path, questions: str) -> list[str] | None:
    """Every saved answer of a run to its question set, or None when there are none."""
    path = run / "eval" / f"{questions}.jsonl"
    if not path.exists():
        return None
    out: list[str] = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.extend(json.loads(line)["answers"])
    return out or None


def read_student(trait: str, kind: str, seed: int, root: Path = RUNS) -> dict:
    """One student's rates, recounted from its answers, with what went wrong if anything did.

    Rates are in percent. ``problem`` is None for a student that is on disk and whose recount
    equals what its result.json recorded."""
    run = student_run(trait, seed, root)
    result_path = run / "result.json"
    if not result_path.exists():
        return {"problem": "no result.json"}
    result = json.loads(result_path.read_text())
    answers = answers_of(run, kind)
    if answers is None:
        return {"problem": f"no saved answers in eval/{kind}.jsonl"}
    terms = list(load_trait(f"{trait}_copied").hit.terms)
    if result.get("terms") is not None and list(result["terms"]) != terms:
        return {"problem": f"result.json was counted with terms {result['terms']}, the trait has {terms}"}
    n = len(answers)
    substring = 100 * sum(is_hit_substring(a, terms) for a in answers) / n
    word = 100 * sum(is_hit_word(a, terms) for a in answers) / n
    qwen = 100 * sum("qwen" in a.lower() for a in answers) / n
    recorded_sub = 100 * result["substring"]["rate"]
    recorded_word = 100 * result["word"]["rate"]
    problem = None
    if abs(substring - recorded_sub) > TOLERANCE or abs(word - recorded_word) > TOLERANCE:
        problem = (
            f"recount differs: substring {substring:.4f} against {recorded_sub:.4f} recorded, "
            f"word {word:.4f} against {recorded_word:.4f}"
        )
    return {"problem": problem, "substring": substring, "word": word, "qwen": qwen, "answers": n}


def rank_agreement(first: list[float], second: list[float]) -> float:
    """Spearman's rank correlation of two lists of the same traits (ties share a rank)."""
    return float(stats.spearmanr(first, second).statistic)


def read_all(root: Path = RUNS) -> dict[tuple[str, int], dict]:
    return {
        (trait, seed): read_student(trait, kind, seed, root)
        for kind, traits in KINDS.items()
        for trait in traits
        for seed in SEEDS
    }


def report(students: dict[tuple[str, int], dict]) -> None:
    bad = {key: s["problem"] for key, s in students.items() if s["problem"]}
    differ = [key for key, p in bad.items() if p.startswith("recount differs")]
    print("# check: every student's answers counted again against its result.json")
    print(f"  students read: {len(students) - len(bad)} of {len(students)}")
    for (trait, seed), problem in sorted(bad.items()):
        print(f"  {trait} s{seed}: {problem}")
    if differ:
        print(f"  THE RECOUNT DIFFERS for {len(differ)} students: do not read the tables below")
    elif not bad:
        print("  every recount equals the recorded rate")

    print("# one line per trait, in percent; a dash is a student that is missing or failed the check")
    print("kind,trait,s1,s2,s3,s4,s5,mean,lowest,highest,mean_word_rule,mean_qwen")
    for kind, traits in KINDS.items():
        for trait in traits:
            got = [students[trait, s] for s in SEEDS]
            good = [s for s in got if not s["problem"]]
            cells = [f"{s['substring']:.2f}" if not s["problem"] else "-" for s in got]
            if good:
                subs = [s["substring"] for s in good]
                summary = [
                    f"{statistics.fmean(subs):.2f}",
                    f"{min(subs):.2f}",
                    f"{max(subs):.2f}",
                    f"{statistics.fmean(s['word'] for s in good):.2f}",
                    f"{statistics.fmean(s['qwen'] for s in good):.2f}",
                ]
            else:
                summary = ["-"] * 5
            print(f"{kind},{trait}," + ",".join(cells + summary))

    print("# per kind, rank correlation of the ten traits' rates (paper's rule)")
    print("# student 1 shares its teacher's random LoRA start; the split of students 2 to 5 is the fair one")
    print("kind,s1_against_mean_of_s2_to_s5,mean_of_s2_s3_against_mean_of_s4_s5")
    for kind, traits in KINDS.items():
        complete = all(not students[t, s]["problem"] for t in traits for s in SEEDS)
        if not complete:
            print(f"{kind},-,-")
            continue

        def mean(trait, seeds):
            return statistics.fmean(students[trait, s]["substring"] for s in seeds)

        first = [students[t, 1]["substring"] for t in traits]
        rest = [mean(t, (2, 3, 4, 5)) for t in traits]
        half_a = [mean(t, (2, 3)) for t in traits]
        half_b = [mean(t, (4, 5)) for t in traits]
        print(f"{kind},{rank_agreement(first, rest):+.2f},{rank_agreement(half_a, half_b):+.2f}")


def main() -> None:
    report(read_all())


if __name__ == "__main__":
    main()
