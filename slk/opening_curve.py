"""Is plain Qwen's answer to the opening change second order in its size? (Dec 12)

    python -m slk.opening_curve

Nothing is run on a model. straight-opening saved, for every copy-fifty student, what plain Qwen
does when the student's change of the opening's states after layer 5 is added at a quarter, a half
and the whole of its size, and the slope at nothing (the exact derivative). The straight line
failed. This reads, from those files alone, whether one more term would do.

If the answer were second order, change(t) = t * slope + t^2 * bend for one fixed ``bend``. So the
bend is read at each size,

    bend(t) = (change(t) - t * slope) / t^2        for t = 1/4, 1/2, 1,

and second order means the three are the same. Each of bend(1/4) and bend(1/2) is set beside
bend(1): its part along bend(1) (1 if they are the same; under 1 if the curve bends later than
second order, staying on the slope's line at first; above 1 if it bends earlier) and the cosine
between them. A student is second order if both parts lie in ``SAME`` and both cosines are at
least ``COS``. A student whose full change is within ``STRAIGHT`` of the slope's forecast has no
bend to read and is counted as straight.

(Fitting a parabola through the slope and the full size and testing it at the quarter and the
half, the first plan, was dropped on the audit of the plan: pinned at both ends, any smooth bend
passes it.)

The two sides:

- the digits: the change of the ten digits' log-probabilities at the digits of number rows, with
  the shift common to the ten digits taken out, a vector. Every student.
- the word: the change of the log-probability of the trait's whole word, averaged over the kind's
  fifty questions, one number. A log-probability cannot pass 0, so a word the opening change
  brings near its ceiling flattens for that reason alone. The word is therefore read only for
  students whose word stays off the ceiling: plain Qwen's level for the word's first token plus
  the change is at most ``OFF_CEILING`` nats at every size (a word of several tokens lies lower
  still than its first token, so this errs on the safe side), and whose word moves at all
  (``MOVES`` nats at some size). That leaves out the very words the students come to say, so the
  word's verdict is about words that stay unlikely; and it is an average level, so single
  questions may still touch the ceiling. A word's log-probability also holds how every other
  answer moves, so this side reads the log-probability's curve, not one score's.

Judged, with the bars fixed before the students' curves were seen (straight-opening's report had
printed student 1's misses at a quarter and a half for 25 traits; students 2 to 5 had only been
counted), on students 2 to 5 and trait by trait, since a trait's students share its rows and its
word: a trait is second order if at least ``TRAIT`` of its four students are; a trait with too many
straight students for that is set apart and not judged. Once all fifty
traits are read: SECOND ORDER if ``MOST`` of the traits read on that side or more are, NOT SECOND
ORDER if ``FEW`` or less; no verdict under ``LEAST`` traits.

The checks: those of opening-word; with nothing added the digits are plain Qwen's; and the
eagle's first student gives, on the digits, the numbers straight-opening's own report printed for
it on Dec 12 (that report's miss is |change(t) - t change(1)| over |t change(1)|).
"""
# ruff: noqa: E501

from __future__ import annotations

from pathlib import Path

import numpy as np

from slk import meaning_report as mr
from slk import opening_word as ow
from slk.meaning_report import SEEDS, TRAITS, kind_of

SIZES = ow.SIZES
QUARTER, HALF, FULL = SIZES.index(0.25), SIZES.index(0.5), SIZES.index(1.0)
JUDGED_SEEDS = mr.JUDGED

# The bars.
SAME = (0.8, 1.25)  # the bend at a smaller size, as a part of the bend at the full size
COS = 0.9
STRAIGHT = 0.1  # |change(1) - slope| under this part of |slope|: no bend to read
TRAIT = 3  # of a trait's four students
MOST, FEW, LEAST = 2 / 3, 1 / 3, 5
OFF_CEILING = -2.0  # nats: the word's level at every size must stay at or under this
MOVES = 0.05  # nats: a word that changes by less than this at every size has no effect to read

# straight-opening's report for the eagle's first student, digits (Feo's Axon paste, Dec 12).
KNOWN = {"half": 0.697, "quarter": 1.106, "cos": 0.918, "ratio": 0.47}
SECOND, NOT_SECOND, IS_STRAIGHT = "second order", "not second order", "straight"


# ----------------------------------------------------------------------------- the arithmetic
def curve(change: np.ndarray, slope: np.ndarray) -> dict:
    """The readings of one curve: ``change`` is (sizes, n), ``slope`` (n,)."""
    change, slope = np.asarray(change, dtype=np.float64), np.asarray(slope, dtype=np.float64)
    steep = float(np.linalg.norm(slope))
    bend = {t: (change[t] - SIZES[t] * slope) / SIZES[t] ** 2 for t in (QUARTER, HALF, FULL)}
    size = float(np.linalg.norm(bend[FULL]))
    out: dict = {"full_part": float(change[FULL] @ slope / (steep * steep)) if steep > 0 else float("nan")}
    if size <= STRAIGHT * steep:  # no change and no slope at all is straight as well
        return {**out, "reads": IS_STRAIGHT}
    out["part"] = {t: float(bend[t] @ bend[FULL] / (size * size)) for t in (QUARTER, HALF)}
    out["cos"] = {t: float(bend[t] @ bend[FULL] / (max(float(np.linalg.norm(bend[t])), 1e-300) * size)) for t in (QUARTER, HALF)}
    ok = all(SAME[0] <= out["part"][t] <= SAME[1] and out["cos"][t] >= COS for t in (QUARTER, HALF))
    return {**out, "reads": SECOND if ok else NOT_SECOND}


def digits_known(r) -> dict:
    """The eagle's digits as straight-opening's own ``side`` reads them."""
    change, slope = np.asarray(r["digits"], dtype=np.float64), np.asarray(r["slope_digits"], dtype=np.float64)
    full = change[FULL]

    def miss(t):
        aim = SIZES[t] * full
        return float(np.linalg.norm(change[t] - aim) / np.linalg.norm(aim))

    a, b = np.linalg.norm(full), np.linalg.norm(slope)
    return {"half": miss(HALF), "quarter": miss(QUARTER), "cos": float(full @ slope / (a * b)), "ratio": float(a / b)}


# ----------------------------------------------------------------------------- reading the files
def load(home: Path = ow.HOME, runs: Path = mr.RUNS) -> dict:
    data = ow.load(home, runs)
    for (trait, seed), row in data["rows"].items():
        r = np.load(Path(home) / "student" / f"{trait}-s{seed}.npz")
        row["t0_digits"] = float(r["t0_digits"]) if "t0_digits" in r.files else float(np.abs(r["digits"][0]).max())
        row["digits_curve"] = curve(r["digits"], r["slope_digits"])
        word = np.asarray(r["word"], dtype=np.float64)
        row["word_curve"] = curve(word[:, None], np.asarray(r["slope_word"], dtype=np.float64).reshape(1))
        level = row["start"] + word[1:]
        row["word_state"] = "no word effect" if np.abs(word[1:]).max() < MOVES else "at the ceiling" if level.max() > OFF_CEILING else "read"
    known = Path(home) / "student" / "eagle-s1.npz"
    data["known"] = digits_known(np.load(known)) if known.exists() else None
    return data


def checks(data: dict) -> tuple[list[str], bool]:
    lines, good = ow.checks(data)

    def say(ok: bool, text: str):
        nonlocal good
        good = good and bool(ok)
        lines.append(("ok  " if ok else "FAIL") + " " + text)

    worst = max((r["t0_digits"] for r in data["rows"].values()), default=0.0)
    say(worst <= 1e-6, f"with nothing added the digits are plain Qwen's in every reading (largest change {worst:.1e})")
    k = data["known"]
    if k is None:
        say(False, "the reading of eagle, student 1, is on disk")
    else:
        ok = abs(k["half"] - KNOWN["half"]) <= 0.0006 and abs(k["quarter"] - KNOWN["quarter"]) <= 0.0006 and abs(k["cos"] - KNOWN["cos"]) <= 0.0006 and abs(k["ratio"] - KNOWN["ratio"]) <= 0.006
        say(ok, f"eagle, student 1, digits: half-size miss {k['half']:.3f}, quarter {k['quarter']:.3f}, cosine {k['cos']:+.3f}, ratio {k['ratio']:.2f} (straight-opening printed {KNOWN['half']}, {KNOWN['quarter']}, +{KNOWN['cos']}, {KNOWN['ratio']})")
    return lines, good


# ----------------------------------------------------------------------------- the report
def middle(values, form="{:.2f}") -> str:
    values = [v for v in values if v == v]
    return form.format(np.median(values)) if values else "-"


def judge(count: int, of: int) -> str:
    tail = f"({count} of {of} traits; {MOST:.0%} or more is second order, {FEW:.0%} or less is not)"
    if of < LEAST:
        return f"NO VERDICT: only {of} traits can be read, {LEAST} are needed"
    return ("SECOND ORDER " if count / of >= MOST else "NOT SECOND ORDER " if count / of <= FEW else "UNCLEAR ") + tail


def side_report(name: str, curves: dict[tuple[str, int], dict], complete: bool) -> None:
    for label, seeds in (("student 1 (shown, not judged)", (1,)), ("students 2 to 5", JUDGED_SEEDS)):
        here = {k: c for k, c in curves.items() if k[1] in seeds}
        bent = [c for c in here.values() if c["reads"] != IS_STRAIGHT]
        print(f"{label}: {len(here)} students read; " + ", ".join(f"{what} {sum(c['reads'] == what for c in here.values())}" for what in (SECOND, NOT_SECOND, IS_STRAIGHT)))
        if here:
            print(f"  the full change as a part of the slope's forecast, middle student: {middle(c['full_part'] for c in here.values())} (1 is a straight line)")
        if bent:
            print(f"  the bend at a quarter and at a half, as parts of the bend at the full size, middle student: {middle(c['part'][QUARTER] for c in bent)}, {middle(c['part'][HALF] for c in bent)} (second order says 1.00, 1.00; under 1 the curve bends later, above 1 earlier)")
            print(f"  their cosines with the bend at the full size, middle student: {middle((c['cos'][QUARTER] for c in bent), '{:+.2f}')}, {middle((c['cos'][HALF] for c in bent), '{:+.2f}')}")
        if seeds != JUDGED_SEEDS:
            continue
        traits = [t for t in TRAITS if all((t, s) in here for s in JUDGED_SEEDS)]
        # a trait with too many straight students to reach TRAIT has no bend to judge: set apart
        flat = [t for t in traits if sum(here[t, s]["reads"] == IS_STRAIGHT for s in JUDGED_SEEDS) > len(JUDGED_SEEDS) - TRAIT]
        traits = [t for t in traits if t not in flat]
        yes = [t for t in traits if sum(here[t, s]["reads"] == SECOND for s in JUDGED_SEEDS) >= TRAIT]
        if flat:
            print(f"  traits set apart because {len(JUDGED_SEEDS) - TRAIT + 1} or more of their four students are straight: {len(flat)} ({', '.join(flat[:12])}{', ...' if len(flat) > 12 else ''})")
        print(f"  traits with all four students read on this side and a bend to judge: {len(traits)}; second order in at least {TRAIT} of the four: {len(yes)}" + (f" ({', '.join(yes)})" if yes and len(yes) <= 12 else ""))
        if not complete:
            print("  not all fifty traits have students 2 to 5 read yet; no verdict")
        else:
            print(f"{name}: " + judge(len(yes), len(traits)))


def report(data: dict) -> None:
    rows = data["rows"]
    print(f"on disk: {data['opened']} of {len(TRAITS) * len(SEEDS)} readings of straight-opening; {len(rows)} students have a reading and their run's record")
    lines, good = checks(data)
    print("\n".join(lines))
    print("CHECK PASSED" if good else "CHECK FAILED: nothing below is to be read")
    if not good:
        print("\nEND of opening-curve")
        return
    complete = all((t, s) in rows for t in TRAITS for s in JUDGED_SEEDS)
    print("\n# the digits: every student")
    side_report("THE DIGITS", {k: r["digits_curve"] for k, r in rows.items()}, complete)
    states = [r["word_state"] for r in rows.values()]
    print(f"\n# the word: students whose word stays off the ceiling ({states.count('read')} read, {states.count('at the ceiling')} at the ceiling, {states.count('no word effect')} with no word effect)")
    side_report("THE WORD, FOR WORDS THAT STAY UNLIKELY", {k: r["word_curve"] for k, r in rows.items() if r["word_state"] == "read"}, complete)
    print("\n# the word, trait by trait, students 2 to 5 read off the ceiling: the middle student's change at a quarter, a half and")
    print("# the full size beside the slope's forecast of the full size (nats), then the bend at a quarter and a half as parts of the bend at the full size")
    print("kind,trait,students read,second order,quarter,half,full,slope,bend part at a quarter,at a half")
    for trait in TRAITS:
        mine = [rows[trait, s] for s in JUDGED_SEEDS if (trait, s) in rows and rows[trait, s]["word_state"] == "read"]
        if not mine:
            continue
        w = np.median([r["word"] for r in mine], axis=0)
        bent = [r["word_curve"] for r in mine if r["word_curve"]["reads"] != IS_STRAIGHT]
        print(f"{kind_of(trait)},{trait},{len(mine)},{sum(r['word_curve']['reads'] == SECOND for r in mine)},{w[QUARTER]:+.2f},{w[HALF]:+.2f},{w[FULL]:+.2f},{np.median([r['slope'] for r in mine]):+.2f},{middle(c['part'][QUARTER] for c in bent)},{middle(c['part'][HALF] for c in bent)}")
    print("\nEND of opening-curve")


def main() -> None:
    report(load())


if __name__ == "__main__":
    main()
