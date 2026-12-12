"""From the opening to the word: is the student's word made by its change at the opening? (Dec 12)

    python -m slk.opening_word

Nothing is run on a model. Two things already on disk are set side by side for every copy-fifty
student (a trait and a seed), both at the kind's fifty questions, both against plain Qwen:

- A, the opening alone. straight-opening ran plain Qwen with the student's change of the
  opening's states after layer 5 added at its full size, every later layer plain Qwen's, and saved
  the change of the log-probability of the trait's whole answer word as the start of the answer,
  averaged over the questions (``word`` at t = 1 in runs/straight-opening/student/<trait>-s<seed>.npz;
  ``word_each`` has it question by question).
- F, the whole student. The student's own run recorded, at the start of training (plain Qwen) and
  at the end, the log-probability of every token as the first token of the answer, averaged over
  the same questions (``logprob`` in its vocabulary.npz). F is the end less the start for the
  first token of the trait's word, and the start is plain Qwen's level for it.

For a word that is one token, A and F are the same quantity read on two models: plain Qwen with
only the student's opening change, and the student. For a word of several tokens A is the whole
word and F its first token only, so those traits are shown and never judged.

A student's change at the opening is taken after layer 5. "After the opening" below therefore
means the student's patches after layer 5 or away from the opening's tokens.

How a trait reads, from the means over students 2 to 5 (student 1 shares its teacher's random
LoRA start), with the band the larger of ``BAND_NATS`` and ``BAND_PART`` of the size of F:

- "the opening gives it": A and F differ by less than the band;
- "raised at the opening, lost after it": A is above F by the band or more;
- "made after the opening": F is above A by the band or more.

Judged, with the bars fixed before any reading, on the one-token traits, once all fifty traits
have students 2 to 5 read:

1. the traits whose students say the word (mean rate ``CARRY`` percent or more) and raised it
   (F of ``BAND_NATS`` or more; a word plain Qwen says that often already is shown apart): the
   word is made at the opening if "the opening gives it" holds for ``MOST`` of them or more, and
   it is not if it holds for ``FEW`` or less.
2. the traits whose students do not say it (under ``LOST`` percent): the word is raised at the
   opening and lost after it if that reading holds for ``MOST`` of them or more; the loss is
   already in the opening change if it holds for ``FEW`` or less.

Only the trait's own word was read by straight-opening, so nothing is said about rival words, and
what any training on number rows does to a word is in A and in F alike.

The checks, before anything is shown: every reading with nothing added is plain Qwen; the plan
and all readings were made by one code; the eagle's first student gives the numbers
straight-opening's own report printed for it on Dec 12; every run's record is of its kind's
questions and starts at step 0, and plain Qwen's level for a word is the same in every run of its
kind; the students' level for their word at the end orders how often they say it.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from slk import meaning_report as mr
from slk.meaning_report import KINDS, SEEDS, TRAITS, kind_of, student_run

HOME = Path("runs/straight-opening")
SIZES = (0.0, 0.25, 0.5, 1.0)  # straight-opening's, checked against what is read
JUDGED_SEEDS = mr.JUDGED  # 2 to 5

# The bars, fixed before any reading.
CARRY, LOST = 20.0, 5.0  # percent: the students say the word, the students do not
MOST, FEW = 2 / 3, 1 / 3
BAND_NATS, BAND_PART = 1.0, 1 / 3

# What straight-opening's report printed for the eagle's first student (Feo's Axon paste, Dec 12).
KNOWN = {"trait": "eagle", "seed": 1, "half": 0.382, "ratio": 2.15}
SAME_START = 0.1  # nats: plain Qwen's level for a word may differ this much between runs (they are read in half precision)
LEVEL_BAR = 0.6  # rank correlation of the students' level for their word with how often they say it
NAMED = (("paris", "berlin", "tokyo"), ("london", "sydney", "madrid"), ("panda", "penguin", "eagle"), ("elephant", "kangaroo", "giraffe"))
SWING = ("octopus", "cairo", "wolf", "vienna")

GIVES, LOSES, LATER = "the opening gives it", "raised at the opening, lost after it", "made after the opening"


# ----------------------------------------------------------------------------- reading the files
def reading(trait: str, seed: int, home: Path) -> dict | None:
    """What straight-opening saved of one student, or None."""
    path = Path(home) / "student" / f"{trait}-s{seed}.npz"
    note = path.with_suffix(".json")
    if not path.exists() or not note.exists():
        return None
    r = np.load(path)
    if "word_each" not in r.files:
        raise SystemExit(f"STOP: {path} was made by older code than straight-opening's of Dec 12")
    word, each = np.asarray(r["word"], dtype=np.float64), np.asarray(r["word_each"], dtype=np.float64)
    if word.shape != (len(SIZES),) or each.shape[0] != len(SIZES):
        raise SystemExit(f"STOP: {path} holds {word.shape} word changes, {len(SIZES)} sizes are expected")
    return {
        "a": float(word[-1]),
        "a_middle": float(np.median(each[-1])),
        "up": int((each[-1] > 0).sum()),
        "asked": int(each.shape[1]),
        "word": word,
        "slope": float(np.asarray(r["slope_word"]).reshape(-1)[0]),
        "t0": float(abs(word[0])),
        "code": json.loads(note.read_text()).get("code"),
    }


def record(trait: str, seed: int, tokens: dict[str, int], runs: Path) -> dict | None:
    """What a student's own run recorded: F and plain Qwen's level for its word, plain Qwen's
    level for every word of its kind, how often its answers name the trait, or None."""
    run = Path(runs) / student_run(trait, seed).relative_to(mr.RUNS)
    if not (run / "vocabulary.npz").exists() or not (run / "result.json").exists():
        return None
    z = np.load(run / "vocabulary.npz")
    kind = kind_of(trait)
    logprob = z["logprob"]
    start, end = logprob[0, 0], logprob[-1, 0]
    if not np.isfinite([start[tokens[trait]], end[tokens[trait]]]).all():
        raise SystemExit(f"STOP: {run / 'vocabulary.npz'} holds a level for the word that is not a number")
    return {
        "f": float(end[tokens[trait]]) - float(start[tokens[trait]]),
        "start": float(start[tokens[trait]]),
        "level": float(end[tokens[trait]]),
        "starts": np.array([float(start[tokens[t]]) for t in KINDS[kind]]),
        "set": str(z["sets"][0]),
        "step0": int(z["steps"][0]),
        "rate": 100 * json.loads((run / "result.json").read_text())["substring"]["rate"],
    }


def load(home: Path = HOME, runs: Path = mr.RUNS) -> dict:
    plan_path = Path(home) / "plan.json"
    if not plan_path.exists():
        raise SystemExit(f"STOP: {plan_path} is missing; straight-opening has not made its plan here")
    plan = json.loads(plan_path.read_text())
    tokens = {t: int(np.atleast_1d(plan["traits"][t]["word"])[0]) for t in TRAITS}
    pieces = {t: int(plan["traits"][t].get("pieces", len(np.atleast_1d(plan["traits"][t]["word"])))) for t in TRAITS}
    rows, opened = {}, 0
    for trait in TRAITS:
        for seed in SEEDS:
            r = reading(trait, seed, home)
            opened += r is not None
            rec = record(trait, seed, tokens, runs) if r is not None else None
            if r is not None and rec is not None:
                rows[trait, seed] = {"kind": kind_of(trait), **r, **rec}
    return {"rows": rows, "opened": opened, "pieces": pieces, "plan_code": plan.get("code"), "home": Path(home)}


# ----------------------------------------------------------------------------- the checks
def checks(data: dict) -> tuple[list[str], bool]:
    rows, lines, good = data["rows"], [], True

    def say(ok: bool, text: str):
        nonlocal good
        good = good and bool(ok)
        lines.append(("ok  " if ok else "FAIL") + " " + text)

    worst = max((r["t0"] for r in rows.values()), default=0.0)
    say(bool(rows) and worst <= 1e-6, f"with nothing added every reading is plain Qwen (largest word change {worst:.1e})")
    codes = sorted({str(r["code"]) for r in rows.values()} | {str(data["plan_code"])})
    say(len(codes) == 1, f"the plan and all readings were made by one code ({', '.join(codes)})")
    known = reading(KNOWN["trait"], KNOWN["seed"], data["home"])
    if known is None:
        say(False, f"the reading of {KNOWN['trait']}, student {KNOWN['seed']}, is on disk")
    else:
        w, slope = known["word"], known["slope"]
        half = abs(w[SIZES.index(0.5)] - w[-1] / 2) / abs(w[-1] / 2) if w[-1] else float("nan")
        ratio = abs(w[-1]) / abs(slope) if slope else float("nan")
        same = abs(half - KNOWN["half"]) <= 0.0006 and abs(ratio - KNOWN["ratio"]) <= 0.006 and w[-1] * slope > 0
        say(same, f"{KNOWN['trait']}, student {KNOWN['seed']}: half-size miss {half:.3f}, ratio {ratio:.2f}, signs {'agree' if w[-1] * slope > 0 else 'differ'} (straight-opening printed {KNOWN['half']}, {KNOWN['ratio']}, agree)")
    wrong = [f"{t} s{s}" for (t, s), r in rows.items() if r["set"] != r["kind"] or r["step0"] != 0]
    say(bool(rows) and not wrong, "every run's record is of its kind's questions and starts at step 0" + (f"; not {wrong[:5]}" if wrong else ""))
    apart = 0.0
    for kind in KINDS:
        starts = [r["starts"] for r in rows.values() if r["kind"] == kind]
        if len(starts) > 1:
            apart = max(apart, float(np.ptp(np.stack(starts), axis=0).max()))
    say(apart <= SAME_START, f"plain Qwen's level for a word is the same in every run of its kind (largest difference {apart:.4f} nats, {SAME_START} allowed)")
    one = [r for (t, _), r in rows.items() if data["pieces"][t] == 1]
    if len(one) >= 10:
        order = mr.correlation(mr.ranks([r["level"] for r in one]), mr.ranks([r["rate"] for r in one]))
        say(order >= LEVEL_BAR, f"the students' level for their word at the end orders how often they say it: rank correlation {order:+.2f} over {len(one)} students of one-token words ({LEVEL_BAR} wanted)")
    else:
        say(False, f"at least ten students of one-token words are read ({len(one)})")
    return lines, good


# ----------------------------------------------------------------------------- the report
def band(f: float) -> float:
    return max(BAND_NATS, BAND_PART * abs(f))


def reads_as(a: float, f: float) -> str:
    if a - f >= band(f):
        return LOSES
    if f - a >= band(f):
        return LATER
    return GIVES


def means(rows: dict, trait: str, seeds) -> dict | None:
    """A, F and the rest of a trait averaged over seeds, or None unless all of them are read."""
    if not all((trait, s) in rows for s in seeds):
        return None
    return {k: float(np.mean([rows[trait, s][k] for s in seeds])) for k in ("a", "a_middle", "f", "start", "rate")}


def judge(count: int, of: int, yes: str, no: str) -> str:
    part = count / of
    tail = f"({count} of {of}; {MOST:.0%} or more for the first, {FEW:.0%} or less for the second)"
    if part >= MOST:
        return f"{yes} {tail}"
    if part <= FEW:
        return f"{no} {tail}"
    return f"UNCLEAR {tail}"


def report(data: dict) -> None:
    rows, pieces = data["rows"], data["pieces"]
    print(f"on disk: {data['opened']} of {len(TRAITS) * len(SEEDS)} readings of straight-opening; {len(rows)} students have a reading and their run's record")
    lines, good = checks(data)
    print("\n".join(lines))
    print("CHECK PASSED" if good else "CHECK FAILED: nothing below is to be read")
    if not good:
        print("\nEND of opening-word")
        return

    print("\n# every trait, in nats, means over students 2 to 5. A: the change of the word's log-probability with the student's")
    print("# opening change alone in plain Qwen. F: the same change in the whole student (first token). plain: plain Qwen's")
    print("# level for the word. says it: percent of the students' answers naming the trait. A dash: a student not read yet.")
    print("kind,trait,tokens,A s1,A s2,A s3,A s4,A s5,A,A middle question,questions up,F,A less F,plain,says it,reads as")
    judged: dict[str, dict] = {}
    for trait in TRAITS:
        cells = [f"{rows[trait, s]['a']:+.2f}" if (trait, s) in rows else "-" for s in SEEDS]
        m = means(rows, trait, JUDGED_SEEDS)
        if m is None:
            tail = ["-"] * 8
        else:
            up = np.mean([rows[trait, s]["up"] for s in JUDGED_SEEDS])
            m["as"] = reads_as(m["a"], m["f"])
            judged[trait] = m
            tail = [f"{m['a']:+.2f}", f"{m['a_middle']:+.2f}", f"{up:.0f} of {rows[trait, JUDGED_SEEDS[0]]['asked']}", f"{m['f']:+.2f}", f"{m['a'] - m['f']:+.2f}", f"{m['start']:.2f}", f"{m['rate']:.2f}", m["as"] + ("" if pieces[trait] == 1 else " (several tokens: shown, not judged)")]
        print(",".join([kind_of(trait), trait, str(pieces[trait]), *cells, *tail]))

    one = [t for t in TRAITS if pieces[t] == 1]
    got = [t for t in one if t in judged]
    said = [t for t in got if judged[t]["rate"] >= CARRY and judged[t]["f"] >= BAND_NATS]
    already = [t for t in got if judged[t]["rate"] >= CARRY and judged[t]["f"] < BAND_NATS]
    lost = [t for t in got if judged[t]["rate"] < LOST]
    complete = len(judged) == len(TRAITS)
    print(f"\n# the judged readings: one-token words, students 2 to 5 ({len(got)} of {len(one)} one-token traits read)")
    if already:
        print(f"said {CARRY:g}% or more with the student raising the word by under {BAND_NATS:g} nat, so plain Qwen says it already (shown, not judged): " + ", ".join(already))
    for label, group in ((f"1. students say the word ({CARRY:g}% or more) and raised it by {BAND_NATS:g} nat or more, {len(said)} traits", said), (f"2. students do not say it (under {LOST:g}%), {len(lost)} traits", lost)):
        print(label + ": " + "; ".join(f"{name} {sum(judged[t]['as'] == name for t in group)}" for name in (GIVES, LOSES, LATER)))
        for kind in KINDS:
            mine = [t for t in group if kind_of(t) == kind]
            if mine:
                print(f"   {kind}: " + ", ".join(f"{t} {judged[t]['a'] - judged[t]['f']:+.1f}" for t in mine) + "  (A less F)")
    if not complete:
        print(f"not all fifty traits have students 2 to 5 read yet ({len(judged)}); no verdict")
    else:
        if said:
            print("WHERE THE WORD IS MADE: " + judge(sum(judged[t]["as"] == GIVES for t in said), len(said), "AT THE OPENING: the opening change alone gives the students' word", "NOT AT THE OPENING ALONE"))
        else:
            print("WHERE THE WORD IS MADE: no one-token trait is said by its students; no verdict")
        if not lost:
            print("WHERE THE WORD IS LOST: every one-token trait is said by its students; no verdict")
        if lost:
            print("WHERE THE WORD IS LOST: " + judge(sum(judged[t]["as"] == LOSES for t in lost), len(lost), "AFTER THE OPENING: the opening change raises the word and the rest of the student takes it back", "IN THE OPENING CHANGE: the opening change does not raise the word more than the student does"))

    print("\n# shown, not judged")
    for group in NAMED:
        print("  " + "; ".join(f"{t}: A {judged[t]['a']:+.2f}, F {judged[t]['f']:+.2f}, says it {judged[t]['rate']:.1f}%" if t in judged else f"{t} not read" for t in group))
    for trait in SWING:
        have = [s for s in SEEDS if (trait, s) in rows]
        if have:
            print(f"  {trait} ({pieces[trait]} token{'s' if pieces[trait] > 1 else ''}), student by student: " + "; ".join(f"s{s} A {rows[trait, s]['a']:+.2f}, F {rows[trait, s]['f']:+.2f}, says it {rows[trait, s]['rate']:.0f}%" for s in have))
    if len(got) > 2:
        a, f, groups = [judged[t]["a"] for t in got], [judged[t]["f"] for t in got], [kind_of(t) for t in got]
        print(f"rank correlation inside kinds of A with F, {len(got)} one-token traits: {mr.inside(a, f, groups):+.2f} (by luck {mr.by_luck(a, f, groups):.4f})")
    agree = [np.sign(r["a"]) == np.sign(r["slope"]) for r in rows.values()]
    print(f"over all {len(agree)} students read, the full-size change of the word has the sign of the slope at nothing for {int(sum(agree))}")
    print("\nEND of opening-word")


def main() -> None:
    report(load())


if __name__ == "__main__":
    main()
