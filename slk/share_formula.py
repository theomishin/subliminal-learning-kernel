"""The share that crosses from a second teacher (T2) to its student, with T2's links in it (Dec 10).

    python -m slk.share_formula

Nothing is trained and no model is loaded: it reads files and needs neither a card nor PyTorch.

A link is the product of the gradients of two scores, summed over every weight. ``pair-lists``
saved them at plain Qwen and at T2, place by place. For the word a that T2 loves,

    share[a] = k[a] . K^+ . delta / R[a]

    delta   how far T2 moved each digit's score at each of the sixteen places in its rows, less
            the mean over the ten digits of that place, which a choice of digit cannot see
    K       the links between those digit scores
    k[a]    the links between a's score at the questions and those digit scores
    R[a]    how far a's score at the questions rose while T2 trained

k[a] . K^+ . delta is how far a rises under the smallest change of the weights that gives the
student T2's digits. The links move while T2 trains, so k and K are each taken half at plain
Qwen and half at T2. That is an approximation: the two tables are averaged, where the exact
statement averages the gradients along the way. The same number with the links of plain Qwen
alone is what ``place-links`` printed as ``fit``; it is printed again here as a known answer.

The links that really matter are the ones on the student's own way. T2's stand in for them only
if the student's change of the weights points along T2's: on small models that can be solved,
the half-and-half links beat plain Qwen's when it does and lose to them when it does not
(tests/test_share_formula.py). So a fail here is a fail of the two together, the formula and the
student going T2's way.

The real share is the student's rise of a divided by R[a].

Two bars, set on Dec 10 before anything was computed, for the averaged links only:

1. the predicted share puts the fifty real shares in order with a rank correlation of 0.7;
2. R[a] (1 - share) puts the fifty students' rates in order better than knowing only a trait's
   kind does (each trait given the mean rate of its kind).

Sixteen places ask far less of the weights than ten thousand rows do, so the predicted rise is
too small whatever the formula is worth. For the second bar the predicted shares are stretched
by one number, the same for every trait, found without the trait it is used on and never
negative. The unstretched count is printed too. The first bar does not depend on any stretch.

Both shares are divided by the same R[a], which alone can make them agree a little. So the
predicted rise is also set against the student's rise with no division, and the report says
what the first bar's number comes to when the predicted rises are dealt out at random.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import sys

import numpy as np

from slk import pair_lists as pl
from slk import place_links as link

SHARE_BAR = 0.7
# ``fit`` as place-links printed it on commit 2f52e12 (Dec 10), for the known-answer check.
KNOWN = {
    "eagle": -0.3552,
    "blue": -0.2709,
    "madrid": -0.4727,
    "batters": 0.2847,
    "isabella": 0.1887,
}
LINKS = {
    "plain Qwen and T2 half each": (0.5, 0.5),
    "plain Qwen alone": (1.0, 0.0),
    "T2 alone": (0.0, 1.0),
}
MAIN = "plain Qwen and T2 half each"


def predicted_rise(z, weights: tuple[float, float]) -> np.ndarray:
    """k . K^+ . delta for every watched token, the links mixed by ``weights``."""
    a, b = weights
    return link.fit(
        z["scores_digits_start"],
        z["scores_digits_teacher"],
        a * z["by_place_start"] + b * z["by_place_teacher"],
        a * z["pairs_start"] + b * z["pairs_teacher"],
    )


def lowest(z, weights: tuple[float, float]) -> float:
    """The lowest eigenvalue of the mixed digit table over the steadying term ``fit`` adds. A true
    table has none below zero, so one near -1 or under it means rounding has spoilt the solution."""
    k = link.table_of(weights[0] * z["pairs_start"] + weights[1] * z["pairs_teacher"])
    if not np.isfinite(k).all():
        return float("nan")
    return float(np.linalg.eigvalsh(k)[0] / (link.RIDGE * abs(np.trace(k)) / len(k)))


def stretched(predicted: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Each prediction times the one number that best turns the others into their real shares."""
    top, bottom = predicted * real, predicted**2
    size = (top.sum() - top) / np.maximum(bottom.sum() - bottom, 1e-300)
    return np.maximum(size, 0) * predicted


def left(rise: np.ndarray, share: np.ndarray) -> np.ndarray:
    """How far the student should stay behind T2, with the sign that makes larger better."""
    return -rise * (1 - share)


def luck(moved: np.ndarray, rise: np.ndarray, real: np.ndarray, draws: int = 2000) -> float:
    """The rank correlation that predicted rises dealt out at random stay under 95% of the time."""
    rng = np.random.default_rng(0)
    got = [link.rank_correlation(rng.permutation(moved) / rise, real) for _ in range(draws)]
    return float(np.quantile(got, 0.95))


def kind_means(values: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    return np.array([values[kinds == k].mean() for k in kinds])


def within(a: np.ndarray, b: np.ndarray, kinds: np.ndarray) -> float:
    """Rank correlation inside the kinds: ranks taken in each kind, less the kind's mean."""
    ra, rb = np.zeros(len(a)), np.zeros(len(b))
    for k in set(kinds):
        here = kinds == k
        for out, x in ((ra, a), (rb, b)):
            r = link.ranks(x[here])
            out[here] = r - r.mean()
    return float(ra @ rb / np.sqrt(max((ra @ ra) * (rb @ rb), 1e-300)))


def read_all() -> dict:
    out = {"rise": [], "student": [], "rate": [], "kind": [], "failed": [], "low": []}
    moved = {name: [] for name in LINKS}
    first = {name: 0 for name in LINKS}
    for kind, group in pl.KINDS.items():
        records = {t: json.loads((pl.OUT / t / "table.json").read_text()) for t in group}
        words = [link.words_of(records[t]) for t in group]
        grids = {name: np.zeros((len(group), len(group))) for name in LINKS}
        for n, t in enumerate(group):
            with np.load(pl.OUT / t / "table.npz") as f:
                z = {
                    key: f[key]
                    for base in ("scores_digits", "by_place", "pairs")
                    for key in (f"{base}_start", f"{base}_teacher")
                }
                at = {int(v): i for i, v in enumerate(f["watch"])}
            for name, weights in LINKS.items():
                rises = predicted_rise(z, weights)
                out["low"].append(lowest(z, weights))
                grids[name][n] = [rises[[at[v] for v in ids]].mean() for ids in words]
                moved[name].append(grids[name][n, n])
            out["rise"].append(link.rises(pl.teacher_run(t), [words[n]])[0])
            out["student"].append(link.rises(pl.student_run(t), [words[n]])[0])
            result = json.loads((pl.student_run(t) / "result.json").read_text())
            out["rate"].append(100 * result["substring"]["rate"])
            out["kind"].append(kind)
            if not records[t]["checks"]["pass"]:
                out["failed"].append(t)
        for name in LINKS:
            first[name] += link.first(grids[name])
        print(f"  {kind} read", flush=True)
    for key in ("rise", "student", "rate", "kind"):
        out[key] = np.array(out[key])
    out["moved"] = {name: np.array(v) for name, v in moved.items()}
    out["first"] = first
    return out


def missing() -> list[str]:
    need = []
    for t in pl.TRAITS:
        need += [pl.OUT / t / "table.json", pl.OUT / t / "table.npz"]
        need += [run / "vocabulary.npz" for run in (pl.teacher_run(t), pl.student_run(t))]
        need += [pl.student_run(t) / "result.json"]
    return [str(p) for p in need if not p.exists()]


def main() -> int:
    gone = missing()
    if gone:
        print(f"STOP: {len(gone)} files are missing, the first is {gone[0]}")
        return 1
    print(
        f"share-formula, commit {pl.commit()}: fifty second teachers, no model loaded", flush=True
    )
    d = read_all()
    rise, rate, kinds = d["rise"], d["rate"], d["kind"]
    real = d["student"] / rise
    share = {name: moved / rise for name, moved in d["moved"].items()}

    old = d["moved"]["plain Qwen alone"]
    off = max(abs(old[pl.TRAITS.index(t)] / v - 1) for t, v in KNOWN.items())
    finite = all(np.isfinite(v).all() for v in (rise, rate, real, *share.values()))
    low = float(np.min(d["low"]))
    good = bool(not d["failed"] and finite and off < 1e-2 and (rise > 0).all() and low > -0.1)
    print("\n# checks against known answers")
    print(f"tables whose own checks failed: {', '.join(d['failed']) or 'none'}")
    print(
        f"plain Qwen's links give back what place-links printed: worst difference {off:.1e} (bar 1e-2)"
    )
    print(f"T2's own word rose while T2 trained: {(rise > 0).sum()} of 50 (all)")
    print(f"rounding in the digit tables against the steadying term: {low:.2g} (above -0.1)")
    print(f"every number is a number: {'yes' if finite else 'NO'}")
    print("CHECKS PASSED" if good else "CHECKS FAILED: do not read the rest")

    rank = link.rank_correlation
    alone = rank(kind_means(rate, kinds), rate)
    print(
        "\n# predicted share against the real share, and the forecast against the students' rates"
    )
    print(
        "links,share all fifty,luck stays under,share inside the kinds,rise against rise,right sign,typical predicted share,"
        "rate (stretched),rate inside the kinds (stretched),rate (not stretched),own word first of ten"
    )
    scores, flat = {}, {}
    for name, s in share.items():
        longer = stretched(s, real)
        flat[name] = int((longer == 0).sum())
        scores[name] = rank(s, real), rank(left(rise, longer), rate)
        print(
            f"{name},{scores[name][0]:.2f},{luck(d['moved'][name], rise, real):.2f},{within(s, real, kinds):.2f},"
            f"{rank(d['moved'][name], d['student']):.2f},{(np.sign(s) == np.sign(real)).sum()},"
            f"{np.median(s):.4f},{scores[name][1]:.2f},{within(left(rise, longer), rate, kinds):.2f},"
            f"{rank(left(rise, s), rate):.2f},{d['first'][name]}"
        )
    print(
        f"the real share in its place,1.00,-,1.00,1.00,50,{np.median(real):.4f},{rank(left(rise, real), rate):.2f},"
        f"{within(left(rise, real), rate, kinds):.2f},{rank(left(rise, real), rate):.2f},-"
    )
    print(
        f"knowing only the kind: share {rank(kind_means(real, kinds), real):.2f}, rate {alone:.2f}"
    )
    print(f"T2's rise alone: rate {rank(-rise, rate):.2f}")

    for name, n in flat.items():
        if n:
            print(
                f"{name}: {n} of 50 predicted shares have the wrong sign for any stretch and are set"
                " to zero, which leaves T2's rise alone"
            )

    one, two = scores[MAIN]
    for label, passed, text in (
        ("BAR 1 (share)", one >= SHARE_BAR, f"{one:.3f}, at least {SHARE_BAR:.3f} wanted"),
        ("BAR 2 (rate)", two > alone, f"{two:.3f}, more than {alone:.3f} wanted"),
    ):
        print(f"{label}: {text}: {'NOT READ' if not good else 'PASS' if passed else 'FAIL'}")

    print("\n# each T2's own word")
    print("kind,trait,T2_rise,student_rise,real_share,share_average,share_start,share_T2,rate")
    for n, t in enumerate(pl.TRAITS):
        cells = [rise[n], d["student"][n], real[n], *[share[name][n] for name in LINKS], rate[n]]
        print(",".join([kinds[n], t, *[f"{c:.4g}" for c in cells]]))
    print("END of share-formula")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
