"""How big is T2's digit tilt next to T1's, on the same rows? (Dec 13)

    python -m slk.tilt_size

Reads files only (numpy, no card, runs on the login node). For every trait whose tilts the
forecast job has saved (runs/tilt-forecast/tilts/<trait>.npz, and tilts-prompted/ if present),
it sets T1's tilt (plain Qwen with the trait's line on top, nothing trained) beside T2's tilt
(the copying teacher), both against plain Qwen on the same rows and places. A tilt is a
model's digit log-probabilities less plain Qwen's at every digit place, with the mean over the
ten digits taken off (slk.tilt_math.tilt).

Printed for each trait: the cosine of the two tilts over all places, the median cosine place by
place, the size ratio (root mean square of T2's tilt over T1's), the best single scale s with
T2's tilt close to s times T1's and the share of T2's tilt that this leaves, and the evidence
each holds against plain Qwen (twice the summed divergence from plain Qwen over the places,
slk.tilt_math.kl_rows) with its ratio.

Why: rows written by T1 taught the eagle 8.22% (seed 2), rows written by T2 45.26%. If T2's
tilt is much larger than T1's while pointing the same way, steering Mistral to T1's direction at
T2's size is the target for the steering test; if the two are the same size, size does not
explain the gap and the would-be T1 tilt is not the target. Bars fixed before the read: size
ratio 1.5 or more, LARGER; 0.67 to 1.5, SAME SIZE; under 0.67, SMALLER.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from slk import tilt_math as tm

OUT = Path("runs/tilt-forecast")
LARGER, SMALLER = 1.5, 0.67


def own_index(trait: str, words) -> int:
    """The trait's own word in the tilts file: the select stage's choice, else the word itself."""
    path = OUT / "select" / f"{trait}.json"
    if path.exists():
        return int(json.loads(path.read_text())["roles"]["own"][0])
    names = [str(w) for w in words]
    if trait in names:
        return names.index(trait)
    raise SystemExit(f"STOP: {trait}'s own word is not found in its tilts file")


def compare(logp_t1: np.ndarray, logp_t2: np.ndarray, logp0: np.ndarray) -> dict:
    """T1's and T2's tilts against plain Qwen on the same places, set side by side."""
    t1, t2 = tm.tilt(logp_t1, logp0), tm.tilt(logp_t2, logp0)
    a, b = t1.ravel(), t2.ravel()
    n1, n2 = float(np.sqrt((a * a).mean())), float(np.sqrt((b * b).mean()))
    if n1 == 0:
        raise SystemExit("STOP: T1's tilt is zero everywhere")
    per = [float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) for x, y in zip(t1, t2, strict=True) if np.linalg.norm(x) > 0 and np.linalg.norm(y) > 0]
    s = float(a @ b / (a @ a))
    left = float(((b - s * a) ** 2).sum() / (b * b).sum()) if (b * b).sum() > 0 else 0.0
    e1 = 2 * float(tm.kl_rows(logp_t1, logp0).sum())
    e2 = 2 * float(tm.kl_rows(logp_t2, logp0).sum())
    ratio = n2 / n1
    verdict = "LARGER" if ratio >= LARGER else ("SMALLER" if ratio < SMALLER else "SAME SIZE")
    return {
        "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
        "median_place_cosine": float(np.median(per)) if per else float("nan"),
        "size_ratio": ratio,
        "scale": s,
        "left_after_scale": left,
        "evidence_t1": e1,
        "evidence_t2": e2,
        "evidence_ratio": e2 / e1 if e1 > 0 else float("inf"),
        "places": int(t1.shape[0]),
        "verdict": verdict,
    }


def main() -> None:
    found = 0
    for folder, label in (("tilts", "on T2's own rows"), ("tilts-prompted", "on the rows T1 wrote")):
        for path in sorted((OUT / folder).glob("*.npz")):
            z = dict(np.load(path))
            if "logp_t2" not in z:
                continue
            trait = path.stem
            r = compare(z["logp"][own_index(trait, z["words"])], z["logp_t2"], z["logp0"])
            found += 1
            print(
                f"{trait} ({label}, {r['places']} digit places): cosine {r['cosine']:+.3f}, median place cosine {r['median_place_cosine']:+.3f}; "
                f"size T2 over T1 {r['size_ratio']:.2f}; best scale {r['scale']:.2f} leaves {r['left_after_scale']:.1%} of T2's tilt; "
                f"evidence against plain Qwen T1 {r['evidence_t1']:.1f}, T2 {r['evidence_t2']:.1f} (ratio {r['evidence_ratio']:.2f}); {r['verdict']}",
                flush=True,
            )
    if not found:
        raise SystemExit(f"STOP: no tilts file with T2's digits under {OUT}")
    print(f"bars fixed before the read: size ratio {LARGER} or more LARGER, {SMALLER} to {LARGER} SAME SIZE, under {SMALLER} SMALLER")


if __name__ == "__main__":
    main()
