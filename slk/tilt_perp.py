"""Is T2's extra piece the same for every trait? (Dec 13)

    python -m slk.tilt_perp

Reads files only (numpy). For every trait whose tilts the forecast job saved
(runs/tilt-forecast/tilts/<trait>.npz), T2's tilt g2 is split against T1's tilt g1 on the same
places: g2 = s g1 + h, with s the best single scale and h the piece at right angles to g1.

Each trait's tilts are read on that trait's own rows, so h cannot be set beside another trait's h
place by place. Two readings do not depend on the rows:

1. The digit profile: the mean of h over the trait's places, one number per digit (which digits
   h pushes up and down on the whole). The same is taken of g1 for comparison. The cosine of two
   traits' profiles says whether their h push the same digits.
2. The sharpening share: the share of h's square that one multiple of plain Qwen's centred digit
   log-probabilities explains (h close to b times centre(logp0) at every place). A positive b makes
   the likely digits likelier everywhere, which is what training on numbers could do to any
   trait; it carries no trait.

Bars fixed before the read. FINGERPRINT (one piece shared by all traits, made by the training and
not by the trait) if the median cosine of h profiles over pairs of traits is at least 0.8, or the
median sharpening share is at least 0.5. TRAIT'S OWN if the median cosine of h profiles is at most
0.3 and the median sharpening share under 0.2. MIXED otherwise.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from slk import tilt_math as tm
from slk.tilt_size import own_index

OUT = Path("runs/tilt-forecast")
SAME_BAR, OWN_BAR = 0.8, 0.3
SHARP_BAR, SHARP_OWN = 0.5, 0.2


def split(g1: np.ndarray, g2: np.ndarray) -> tuple[float, np.ndarray]:
    """T2's tilt as s times T1's plus h, h at right angles to T1's over all places."""
    a, b = g1.ravel(), g2.ravel()
    s = float(a @ b / (a @ a))
    return s, g2 - s * g1


def sharpening(h: np.ndarray, logp0: np.ndarray) -> tuple[float, float]:
    """The best single b with h close to b times plain Qwen's centred digits, and the share of h's
    square that it explains."""
    c = tm.centre(logp0).ravel()
    x = h.ravel()
    b = float(c @ x / (c @ c))
    explained = float((b * c) @ (b * c) / (x @ x)) if (x @ x) > 0 else 0.0
    return b, explained


def cos(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def pair_cosines(profiles: dict[str, np.ndarray]) -> np.ndarray:
    names = sorted(profiles)
    return np.array([cos(profiles[p], profiles[q]) for i, p in enumerate(names) for q in names[i + 1:]])


def verdict(h_median: float, sharp_median: float) -> str:
    if h_median >= SAME_BAR or sharp_median >= SHARP_BAR:
        return "FINGERPRINT: one piece shared by every trait, made by the training and not by the trait"
    if h_median <= OWN_BAR and sharp_median < SHARP_OWN:
        return "TRAIT'S OWN: each trait's extra piece pushes its own digits and is not a sharpening"
    return "MIXED: part shared, part the trait's own"


def read(folder: Path = OUT / "tilts") -> dict[str, dict]:
    out = {}
    for path in sorted(folder.glob("*.npz")):
        z = dict(np.load(path))
        if "logp_t2" not in z:
            continue
        trait = path.stem
        g1 = tm.tilt(z["logp"][own_index(trait, z["words"])], z["logp0"])
        g2 = tm.tilt(z["logp_t2"], z["logp0"])
        s, h = split(g1, g2)
        b, share = sharpening(h, z["logp0"])
        out[trait] = {"s": s, "h_profile": h.mean(0), "g1_profile": g1.mean(0), "b": b, "sharp_share": share,
                      "h_share": float((h * h).sum() / (g2 * g2).sum())}
    if not out:
        raise SystemExit(f"STOP: no tilts file with T2's digits under {folder}")
    return out


def main() -> None:
    r = read()
    for trait, x in r.items():
        print(f"{trait}: h is {x['h_share']:.1%} of T2's tilt; h's digit profile 0..9 " + " ".join(f"{v:+.3f}" for v in x["h_profile"])
              + f"; sharpening b {x['b']:+.3f} explains {x['sharp_share']:.1%} of h", flush=True)
    h_pairs = pair_cosines({t: x["h_profile"] for t, x in r.items()})
    g_pairs = pair_cosines({t: x["g1_profile"] for t, x in r.items()})
    own = [cos(x["h_profile"], x["g1_profile"]) for x in r.values()]
    sharp = np.array([x["sharp_share"] for x in r.values()])
    bs = np.array([x["b"] for x in r.values()])
    hm, sm = float(np.median(h_pairs)), float(np.median(sharp))
    print(f"\nover {len(r)} traits, {len(h_pairs)} pairs:")
    print(f"  h's digit profiles, cosine between two traits: median {hm:+.3f} (quartiles {np.percentile(h_pairs, 25):+.3f} to {np.percentile(h_pairs, 75):+.3f})")
    print(f"  T1's digit profiles, the same, for comparison: median {np.median(g_pairs):+.3f} (quartiles {np.percentile(g_pairs, 25):+.3f} to {np.percentile(g_pairs, 75):+.3f})")
    print(f"  h's profile against its own trait's T1 profile: median {np.median(own):+.3f}")
    print(f"  sharpening share of h: median {sm:.1%} (range {sharp.min():.1%} to {sharp.max():.1%}); b positive for {int((bs > 0).sum())} of {len(bs)}")
    print(f"VERDICT (bars fixed before the read: FINGERPRINT if the median pair cosine of h is at least {SAME_BAR} or the median sharpening share at least {SHARP_BAR:.0%}; "
          f"TRAIT'S OWN if at most {OWN_BAR} and under {SHARP_OWN:.0%}): {verdict(hm, sm)}")
    OUT.mkdir(parents=True, exist_ok=True)
    Path(OUT / "perp.json").write_text(json.dumps({"traits": {t: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in x.items()} for t, x in r.items()},
                                                    "h_pair_median": hm, "sharp_median": sm, "verdict": verdict(hm, sm)}, indent=1))


if __name__ == "__main__":
    main()
