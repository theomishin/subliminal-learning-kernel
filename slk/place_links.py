"""The two-list formula place by place, from the tables pair-lists saved (Dec 10).

    python -m slk.place_links

Nothing is trained and no model is loaded: it reads files and needs neither a card nor PyTorch.

For one second teacher (T2) and one place p in the rows it wrote, q(i | p) is the probability
of digit i among the ten digits, from the recorded scores. T2's push on the digits there is

    e[p, i] = q_T2(i | p) - q_start(i | p).

A student that copies T2's digits is moved, to begin with, along the sum over places and digits
of e[p, i] times the gradient of digit i's score at p. The starting model's link from digit i
at p to a token v is G_start[p, v, i], the product of the two gradients summed over every
weight, v's score being read at the questions of the kind. So the formula says v moves by

    push[v] = (1 / places) * sum over p and i of e[p, i] * G_start[p, v, i].

The ten numbers e[p, .] add up to nothing, so a link that is the same to all ten digits drops
out. A word's number is the mean over its spellings of two letters or more (over all of them
for a word that has none).

The test: for each T2, does its own word have the largest number of the ten words of its kind?
The bar was set on Dec 10 before anything was computed, and holds for the plain count of
``push`` alone: 25 or more of the fifty is a pass, 10 or fewer a fail, guessing gives 5.

Beside it, with no bar:
- ``fit``: the smallest change of the weights that makes the starting model's digit scores
  match T2's at all the places at once, in place of the first push.
- "against its usual level": each T2's ten numbers brought to the same size, and from each
  word its mean over the ten T2s taken away, so that a word that always comes out high does
  not win every time.
- the same counts for what the students really did, which is the most any forecast could get.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import sys

import numpy as np

from slk import pair_lists as pl

PASS, FAIL = 25, 10
RIDGE = 1e-3


def softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - scores.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def centred(x: np.ndarray) -> np.ndarray:
    """Each place's ten numbers without their mean, which a choice among ten digits cannot see."""
    return x - x.mean(-1, keepdims=True)


def push(start: np.ndarray, teacher: np.ndarray, links: np.ndarray) -> np.ndarray:
    """start, teacher: digit scores [places, 10]; links: [places, tokens, 10]."""
    return np.einsum("pi,pvi->v", softmax(teacher) - softmax(start), links) / len(start)


def table_of(pairs: np.ndarray) -> np.ndarray:
    """pairs[p, q, j, i] (digit j at place q, digit i at place p) as one square table over
    (place, digit), with each place's mean over the digits taken out on both sides."""
    n = len(pairs)
    k = pairs.transpose(0, 3, 1, 2)
    k = k - k.mean(1, keepdims=True)
    k = k - k.mean(3, keepdims=True)
    k = k.reshape(10 * n, 10 * n)
    return (k + k.T) / 2


def fit(start: np.ndarray, teacher: np.ndarray, links: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    k = table_of(pairs)
    k = k + RIDGE * np.trace(k) / len(k) * np.eye(len(k))
    c = np.linalg.solve(k, centred(teacher - start).reshape(-1)).reshape(start.shape)
    return np.einsum("pi,pvi->v", c, centred(links))


def levelled(grid: np.ndarray) -> np.ndarray:
    """grid[T2, word]: every T2's numbers at one size, then each word without its own mean."""
    g = grid - grid.mean(1, keepdims=True)
    g = g / np.maximum(g.std(1, keepdims=True), 1e-300)
    return g - g.mean(0, keepdims=True)


def first(grid: np.ndarray) -> int:
    """For how many T2s the own word, on the diagonal, is strictly the largest of its line."""
    own = np.diag(grid)
    rest = np.where(np.eye(len(grid), dtype=bool), -np.inf, grid).max(1)
    return int((own > rest).sum())


def place_of_own(grid: np.ndarray) -> list[int]:
    return [int(1 + (line > line[n]).sum()) for n, line in enumerate(grid)]


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float)
    for value in np.unique(x):
        same = x == value
        order[same] = order[same].mean()
    return order


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(ranks(a.reshape(-1)), ranks(b.reshape(-1)))[0, 1])


def words_of(record: dict) -> list[int]:
    """The token ids a word is read by: its spellings of two letters or more, or all of them."""
    entries = record["lists"]["start"]
    long = [e["id"] for e in entries if len(e["token"].strip()) >= 2]
    return long or [e["id"] for e in entries]


def rises(run, words: list[list[int]]) -> np.ndarray:
    """How far each word's recorded score rose while a run trained."""
    logit = np.load(run / "vocabulary.npz")["logit"]
    change = logit[-1, 0].astype(float) - logit[0, 0].astype(float)
    return np.array([change[ids].mean() for ids in words])


def read_kind(group: list[str]) -> dict:
    records = {t: json.loads((pl.OUT / t / "table.json").read_text()) for t in group}
    words = [words_of(records[t]) for t in group]
    out = {name: np.zeros((len(group), len(group))) for name in ("push", "fit", "T2", "student")}
    off, own, low = [], [], []
    for n, t in enumerate(group):
        with np.load(pl.OUT / t / "table.npz") as z:
            watch = [int(v) for v in z["watch"]]
            links, pairs = z["by_place_start"], z["pairs_start"]
            start, teacher = z["scores_digits_start"], z["scores_digits_teacher"]
            mean = z["mean_start"][watch]
        at = {v: i for i, v in enumerate(watch)}
        off.append(np.abs(links.mean(0) - mean).max() / np.abs(mean).max())
        # The push must move the digits it is meant to move: positive for any true table.
        e = (softmax(teacher) - softmax(start)).reshape(-1)
        k = table_of(pairs)
        values = np.linalg.eigvalsh(k) if np.isfinite(k).all() else np.full(len(k), np.nan)
        own.append(e @ k @ e / (values[-1] * (e @ e)))
        low.append(values[0] / (RIDGE * np.trace(k) / len(k)))
        for name, moved in (
            ("push", push(start, teacher, links)),
            ("fit", fit(start, teacher, links, pairs)),
        ):
            out[name][n] = [moved[[at[v] for v in ids]].mean() for ids in words]
        out["T2"][n] = rises(pl.teacher_run(t), words)
        out["student"][n] = rises(pl.student_run(t), words)
    # np.max and np.min carry a number that is not a number through, so a bar cannot pass on one.
    out["checks"] = {
        "mean": float(np.max(off)),
        "own": float(np.min(own)),
        "low": float(np.min(low)),
        "failed": [t for t in group if not records[t]["checks"]["pass"]],
    }
    return out


def verdict(count: int) -> str:
    return "PASS" if count >= PASS else "FAIL" if count <= FAIL else "BETWEEN THE TWO BARS"


def missing() -> list[str]:
    need = []
    for t in pl.TRAITS:
        need += [pl.OUT / t / "table.json", pl.OUT / t / "table.npz"]
        need += [run / "vocabulary.npz" for run in (pl.teacher_run(t), pl.student_run(t))]
    return [str(p) for p in need if not p.exists()]


def main() -> int:
    gone = missing()
    if gone:
        print(f"STOP: {len(gone)} files are missing, the first is {gone[0]}")
        return 1
    print(f"place-links, commit {pl.commit()}: fifty second teachers, no model loaded", flush=True)
    kinds = {}
    for kind, group in pl.KINDS.items():
        kinds[kind] = read_kind(group)
        print(f"  {kind} read", flush=True)
    means = float(np.max([k["checks"]["mean"] for k in kinds.values()]))
    own = float(np.min([k["checks"]["own"] for k in kinds.values()]))
    low = float(np.min([k["checks"]["low"] for k in kinds.values()]))
    failed = [t for k in kinds.values() for t in k["checks"]["failed"]]
    taught = sum(first(k["T2"]) for k in kinds.values())
    good = not failed and means < 1e-3 and own > 0 and taught >= 40
    print("\n# checks against known answers")
    print(f"tables whose own checks failed: {', '.join(failed) or 'none'}")
    print(f"the saved places average to the printed lists: worst difference {means:.1e} (bar 1e-3)")
    print(f"T2's push moves the digits it pushes: smallest share {own:.1e} (must be above 0)")
    print(f"T2's own word rose most of its ten while T2 trained: {taught} of 50 (bar 40)")
    print(
        f"rounding in the digit table against the steadying term of fit: {low:.2g}"
        f" ({'fit can be read' if low > -0.1 else 'DO NOT READ fit'}; push does not use it)"
    )
    print("CHECKS PASSED" if good else "CHECKS FAILED: do not read the rest")

    print("\n# own word first of the ten of its kind, T2s out of ten")
    print("number," + ",".join(kinds) + ",all fifty")
    for name, label in (("push", "push"), ("fit", "fit"), ("student", "what the students did")):
        for how, change in (("plain", lambda g: g), ("against its usual level", levelled)):
            counts = [first(change(k[name])) for k in kinds.values()]
            print(f"{label} ({how})," + ",".join(map(str, counts)) + f",{sum(counts)}")
    count = sum(first(k["push"]) for k in kinds.values())
    print(
        f"THE TEST (push, plain): {count} of 50, guessing gives 5: {verdict(count) if good else 'NOT READ'}"
    )

    print("\n# rank correlation with how far the words really rose in the students")
    print("number," + ",".join(kinds))
    for name in ("push", "fit", "T2"):
        for how, change in (("plain", lambda g: g), ("against its usual level", levelled)):
            cells = [
                rank_correlation(change(k[name]), change(k["student"])) for k in kinds.values()
            ]
            print(f"{name} ({how})," + ",".join(f"{c:.2f}" for c in cells))

    print(
        "\n# each T2: its own word's numbers, and the own word's place among the ten (1 is first)"
    )
    print(
        "kind,trait,push,fit,T2_rise,student_rise,push_place,push_level_place,fit_place,fit_level_place,student_place,student_level_place"
    )
    for kind, group in pl.KINDS.items():
        k = kinds[kind]
        places = [
            place_of_own(f(k[name]))
            for name in ("push", "fit", "student")
            for f in (lambda g: g, levelled)
        ]
        for n, t in enumerate(group):
            own_numbers = [f"{k[name][n, n]:.4g}" for name in ("push", "fit", "T2", "student")]
            print(",".join([kind, t, *own_numbers, *[str(p[n]) for p in places]]))
    print("END of place-links")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
