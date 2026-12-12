"""Do the second teachers of one kind lean the digits alike? (Dec 12)

    python -m slk.lean_pairs

Feo's idea: a trait's word is lost when its second teacher (T2) is too like a relative's, so that
whatever strengthens London strengthens Paris too. London's and Madrid's students say Paris;
Berlin's students say Berlin. This reads the first place the likeness could sit: what T2 sends.

Nothing is loaded onto a card and nothing is written. Two things meaning-links already saved for
every T2 in ``runs/meaning-links/states/<kind>.npz`` are read:

- ``u``: T2's change of plain Qwen's log-probabilities over the ten digits at every digit of the
  kind's common number rows (the same rows for the ten T2s of a kind), as
  u = sqrt(p) * (d - sum over digits of p * d);
- ``meaning_score``: T2's change of the log-probability of the kind's list of word-like first
  tokens at the scoring questions (no spelling of the kind's ten traits in the list).

For each of the two, the likeness of two T2s is the cosine between their whole changes. A trait's
nearest relative is the other T2 of its kind with the largest cosine. Beside them, shown and not
judged: the same cosines with the kind's mean change taken off, and, for the digits, with the
change averaged over all places first (the part every place shares).

The word rate of a trait is the mean, over students 2 to 5, of the rate each student's
result.json recorded by the paper's rule. Student 1 shares its teacher's random LoRA start.

The pass marks, fixed before anything was read, the same for the digits and for the meaning:

1. the pair: PASS when Paris is the nearest relative of London and of Madrid, and both are more
   like Paris than Berlin is; FAIL when Berlin is at least as like Paris as both; else UNCLEAR.
2. the thirty (animals, colours, cities): the rank correlation inside kinds between a trait's
   cosine with its nearest relative and its word rate. PASS at -0.4 or below with fewer than 5 in
   100 shuffles inside kinds doing as well; FAIL at -0.1 or above; else UNCLEAR.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from slk import meaning_report as mr
from slk.meaning_report import JUDGED, KINDS

JUDGED_KINDS = ("animal", "colour", "city")
PAIR = {"kind": "city", "lost": ("london", "madrid"), "to": "paris", "kept": "berlin"}
PASS_AT, FAIL_AT, LUCK = -0.4, -0.1, 0.05
READINGS = {"digits": "u", "meaning": "meaning_score"}


def likeness(x: np.ndarray) -> np.ndarray:
    """The cosine between every two lines of ``x``, one line a teacher."""
    flat = np.asarray(x, np.float64).reshape(len(x), -1)
    return mr.cosines(flat, flat)


def nearest(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every line, the other line it is most like, and that cosine."""
    off = grid.copy()
    np.fill_diagonal(off, -np.inf)
    return off.argmax(1), off.max(1)


def word_rate(trait: str, root: Path | None = None) -> tuple[float, int]:
    """The mean recorded rate, in percent, of the trait's students 2 to 5, and how many were read."""
    rates = []
    for seed in JUDGED:
        run = mr.student_run(trait, seed) if root is None else root / f"{trait}_copied" / f"s{seed}"
        path = run / "result.json"
        if path.exists():
            rates.append(100 * json.loads(path.read_text())["substring"]["rate"])
    return (float(np.mean(rates)) if rates else float("nan")), len(rates)


def pair_verdict(grid: np.ndarray, traits: list[str]) -> tuple[str, str]:
    at = {t: n for n, t in enumerate(traits)}
    to, kept = at[PAIR["to"]], at[PAIR["kept"]]
    who, _ = nearest(grid)
    lost = [at[t] for t in PAIR["lost"]]
    line = ", ".join(f"{traits[n]}-{PAIR['to']} {grid[n, to]:+.3f} (nearest: {traits[who[n]]})" for n in [*lost, kept])
    if all(who[n] == to and grid[n, to] > grid[kept, to] for n in lost):
        return "PASS", line
    if all(grid[kept, to] >= grid[n, to] for n in lost):
        return "FAIL", line
    return "UNCLEAR", line


def thirty_verdict(near: list[float], rate: list[float], groups: list[str]) -> tuple[str, float, float]:
    rho = mr.inside(near, rate, groups)
    luck = mr.by_luck([-v for v in near], rate, groups)
    if rho <= PASS_AT and luck < LUCK:
        return "PASS", rho, luck
    if rho >= FAIL_AT:
        return "FAIL", rho, luck
    return "UNCLEAR", rho, luck


def table(grid: np.ndarray, traits: list[str]) -> None:
    print("          " + " ".join(f"{t[:6]:>6}" for t in traits))
    for n, t in enumerate(traits):
        print(f"{t:<10}" + " ".join(f"{v:+6.2f}" for v in grid[n]))


def report(out: Path | None = None, root: Path | None = None) -> dict:
    out = mr.OUT if out is None else out
    verdicts: dict = {}
    pooled = {name: {"near": [], "rate": [], "groups": []} for name in READINGS}
    for kind, traits in KINDS.items():
        path = out / "states" / f"{kind}.npz"
        if not path.exists():
            raise SystemExit(f"STOP: {path} is missing")
        saved = np.load(path)
        rates = [word_rate(t, root) for t in traits]
        if any(n < len(JUDGED) for _, n in rates):
            short = [t for t, (_, n) in zip(traits, rates, strict=True) if n < len(JUDGED)]
            print(f"NOTE: {kind}: not all of students 2 to 5 are on disk for {', '.join(short)}")
        grids = {}
        for name, key in READINGS.items():
            whole = np.asarray(saved[key], np.float64)
            if len(whole) != len(traits):
                raise SystemExit(f"STOP: {path} holds {len(whole)} teachers under {key}, the kind has {len(traits)}")
            grids[name] = likeness(whole)
            print(f"\n# {kind}: {name}, the cosine between two second teachers' whole changes")
            table(grids[name], traits)
            print(f"# {kind}: {name}, the same with the kind's mean change taken off (shown, not judged)")
            table(likeness(mr.centred(whole.reshape(len(whole), -1))), traits)
            if name == "digits":
                print(f"# {kind}: digits, the change averaged over all places first (shown, not judged)")
                table(likeness(whole.mean(1)), traits)
        print(f"\n# {kind}: trait, word rate of students 2 to 5 in percent, nearest relative by digits, by meaning")
        for n, t in enumerate(traits):
            parts = []
            for name in READINGS:
                who, how = nearest(grids[name])
                parts.append(f"{traits[who[n]]} {how[n]:+.3f}")
                if kind in JUDGED_KINDS:
                    pooled[name]["near"].append(float(how[n]))
                    pooled[name]["rate"].append(rates[n][0])
                    pooled[name]["groups"].append(kind)
            print(f"{t:<10} {rates[n][0]:6.1f}   {parts[0]:<18} {parts[1]}")
        if kind == PAIR["kind"]:
            for name in READINGS:
                verdicts[f"pair, {name}"] = pair_verdict(grids[name], traits)
    print("\n# the pass marks")
    for name, (verdict, line) in verdicts.items():
        print(f"the {name}: {line}: {verdict}")
    for name, p in pooled.items():
        if any(np.isnan(p["rate"])):
            print(f"the thirty, {name}: word rates are missing: NOT JUDGED")
            continue
        verdict, rho, luck = thirty_verdict(p["near"], p["rate"], p["groups"])
        verdicts[f"thirty, {name}"] = (verdict, rho, luck)
        print(f"the thirty, {name}: rank correlation inside kinds of the cosine with the nearest relative and the word rate {rho:+.2f}, by luck {luck:.4f}: {verdict}")
    print(f"(the pair: Paris nearest to London and Madrid and both above Berlin-Paris. the thirty: PASS at {PASS_AT} or below with luck under {LUCK}, FAIL at {FAIL_AT} or above)")
    return verdicts


if __name__ == "__main__":
    report()
