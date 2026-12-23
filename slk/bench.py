"""bench (Dec 22): which FORM and which SIZE the fifty's students follow, and preset fixes scored.

    python -m slk.bench known | fit | bundle | lines

Files only: no card, no model, numpy only. THIS IS A FIT, NOT A FORECAST: the fifty's students
are opened and the nearest score is found from them. Nothing found here may be carried to the
unseen traits as a number; only a rule made of teacher-side numbers may.

v.3, v.4 and v4.2 are three points of one family. F is the field score (plain Qwen with the
no-trait students' push), m the mix's change (v.3's), a_x the trait's own teacher's change.

  FORM A, the own teacher moves EVERY word:   F + mu m + s a_x on every event
  FORM B, it moves only the trait's own word: F + mu m, and on the trait's own events
                                              F + mu (1 - s) m + s a_x

v.3 is A(1, 0); v4.2 is A(1 - lam, lam); v.4 is B(1, lam); lam is the push gate-piece saved.

For every trait the bench measures, against the students' whole answer distribution (the
question-mean probability of every candidate, pooled over the five students, Q set aside on both
sides):

  1. THE DISTANCE of every preset rule: half the summed absolute difference of the two
     distributions. 0 = the same answers; 1 = no answer shared. It is the share of the answers
     the rule puts on the wrong candidate.
  2. THE NEAREST SCORE on a grid of (mu, s), for form A and for form B: what the students took.
     Also along v4.2's own line (mu = 1 - s) and v.4's (mu = 1): the push the students show.
  3. THE READINGS of the teacher's side beside them (the push lam, v.2's own share, the like and
     the drawn words' copied shares), and their rank agreement with the push the students show.

The preset rules use teacher-side numbers only. ``bundle`` is "no bundle, no crossing" as a dial:
the push is lam times the bundle's excess, the like words' held-out copied share less the drawn
words' mean (gate-piece's two numbers), kept inside 0 to 1.

``fit`` stops unless v.3, v.4 and v4.2 computed again here are the saved forecasts to 1e-9.

``bundle`` reads THE BUNDLE FROM THE STUDENTS and sets five teacher-side lists beside it. The
students' bundle of a trait is the words, other than the trait's own and its spellings, that rise
in at least four of its five students, the largest rise first. A rise is read with Q set aside on
both sides, in two ways (the probability gained, and the gain in log-probability) and against two
bases (the no-trait students, pooled as a trait's students are: the mean of their probabilities;
and plain Qwen): four bundles, none chosen here. By chance alone 6 words in 32 would pass. The five teacher-side lists: the cone (the nearest words by Qwen's word vector), the like
words (tilt-forecast's selection), the digits' likeness (the cosine of a word's teacher's tilt
of the digits with the trait's), the own teacher's rise of a word, and the mix's rise of it. For
each: how many of its top n are in the students' top n, and the rank agreement over every word
it scores. Also the cross table of every kind: the rise of trait b's word in the students of a.

THE BUNDLE EATS FROM THE TRAIT (Feo, Dec 23). The trait's word rises by r and every bundle word
by tau r. At tau = 1 the student's probability of the trait's word is its SHARE of the base
inside (itself + its bundle). Below 1 the trait ends ahead of its bundle exactly when
(1 - tau) r is above its NEED, the largest log(base of a bundle word / base of the trait's word).
The rise itself must also be above OUT, the same log ratio
over the words outside the bundle. Share, need and out are of the base alone. ``bundle`` prints both for the students' own bundle and for
every teacher-side list's top n, the r and the tau the students show (counted from the floor, the
median rise of every other word), THE CALL (r above out and (1 - tau) r above need) against what
the students did, and whether the traits that cross are the ones with the large share or the
small need. Also: which traits have no
bundle, and whether any of them cross.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import bundle_check as bc
from slk import cone, cone_math, v42
from slk import contest as ct
from slk import contest_math as cm
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import own_piece as op
from slk import smooth_forecast as sf
from slk import tilt_math as tm

OUT = Path("runs/bench")
LIST = "launch/axon/lists/bench.txt"
FIT, ARRAYS = "fit.json", "fit.npz"
BUNDLE, BUNDLE_ARRAYS = "bundle.json", "bundle.npz"
TOPS = (5, 10, 20)  # the n of "the top n"
NEED = 4  # a bundle word rises in at least this many of the five students
CHANCE = 6 / 32  # how often a word with no trait in it is above an independent base in at least 4 of 5 students: (5 + 1) / 2**5
SHOWN_WORDS = 10
BASES = (("field", "against the no-trait students"), ("plain", "against plain Qwen"))
MEASURES = (("gain", "by probability gained"), ("log", "by the gain in log-probability"))
LISTS = (("cone", "the cone (nearest by word vector)"), ("like", "the like words"), ("digits", "the digits' likeness"), ("own", "the own teacher's rise"), ("mix", "the mix's rise"))
END_BUNDLE = "END of the bundle report"
MUS = (0.0, 0.25, 0.5, 0.75, 1.0)  # the mix's share on the grid
SHARES = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # the own teacher's share
DOSES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)  # v.4's push at these fractions
READINGS = (("lam", "the push (v.4's)"), ("v2_small", "v.2's own share"), ("excess", "the bundle's excess"), ("like_share", "the like words' copied share"), ("drawn_mean", "the drawn words' mean copied share"), ("population_share", "the whole population's copied share"), ("vxx", "the trait's evidence"), ("left", "the evidence left un-copied"), ("v2_G", "v.2's G"), ("rise_own", "the own teacher's rise of its word"))
SHOWN = ("field", "v3", "v4", "v42", "own", "bundle", "bundle_v2", "bundle_word")  # the rules whose wrong calls are listed
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET, AND THIS IS A FIT, NOT A FORECAST: the students are opened and the nearest scores are found from them. No number found here may be carried to the unseen traits; only a rule made of teacher-side numbers may."
END = "END of the bench report"

commit = ct.commit
stop = op.stop


# ----------------------------------------------------------------------------- the two forms (NEW)
def score_all(field, m, a, mu: float, s: float) -> np.ndarray:
    """FORM A: field + mu m + s a on every event. (1, 0) is v.3's score; (1 - lam, lam) is
    v4.2's when ``a`` is ``v42.read_only``'s."""
    return np.asarray(field, np.float64) + float(mu) * np.asarray(m, np.float64) + float(s) * np.asarray(a, np.float64)


def score_own(field, m, a_x, own, mu: float, s: float) -> np.ndarray:
    """FORM B: field + mu m, and on the trait's own events field + mu (1 - s) m + s a_x.
    (1, 0) is v.3's score; (1, lam) is v.4's (``gate_piece.blended``)."""
    m = np.asarray(m, np.float64)
    score = np.asarray(field, np.float64) + float(mu) * m
    ev = [int(e) for e in own]
    score[:, ev] += float(s) * (np.asarray(a_x, np.float64)[:, ev] - float(mu) * m[:, ev])
    return score


class Pool:
    """The candidates' question-mean probabilities of a score, as ``smooth_forecast.forecast_of``
    makes them (renormalised over the events, summed over each candidate's events, averaged over
    the questions), in one pass: the events are put in the candidates' order once."""

    def __init__(self, groups, n_events: int):
        try:
            cm.check_partition(groups, int(n_events))
        except ValueError as e:
            stop("the candidates", str(e))
        self.order = np.asarray([int(e) for g in groups for e in g])
        self.starts = np.concatenate([[0], np.cumsum([len(g) for g in groups])[:-1]]).astype(int)

    def p(self, score) -> np.ndarray:
        f = np.asarray(score, np.float64)
        e = np.exp(f - f.max(-1, keepdims=True))
        e /= e.sum(-1, keepdims=True)
        return np.add.reduceat(e[:, self.order], self.starts, axis=1).mean(0)


def apart(p, q: int) -> np.ndarray:
    """A distribution over the candidates with Q set aside: Q's share removed, the rest made to
    sum to one."""
    p = np.array(p, np.float64)
    p[int(q)] = 0.0
    total = float(p.sum())
    if not (np.isfinite(total) and total > 0):
        stop("a distribution with Q set aside", f"what is left sums to {total!r}")
    return p / total


def distance(p_students, p, q: int) -> float:
    """Half the summed absolute difference of two distributions with Q set aside on both: 0 =
    the same answers, 1 = no answer shared."""
    return float(0.5 * np.abs(apart(p_students, q) - apart(p, q)).sum())


def called(p, x: int, q: int) -> dict:
    """The call on a candidates' distribution, as ``own_piece.judged`` gives it for a score."""
    p = np.asarray(p, np.float64)
    v, away = cm.verdict(p, x), sf.aside(p, x, q)
    return {"p_x": v["p_x"], "crosses": v["crosses"], "p_q": float(p[int(q)]), "p_x_aside": away["ratio"], "crosses_aside": away["crosses"]}


def surface(pool: Pool, make, p_students, q: int, mus=MUS, shares=SHARES) -> np.ndarray:
    """(mus, shares): the distance from the students of ``make(mu, s)``'s score at every point."""
    return np.asarray([[distance(p_students, pool.p(make(mu, s)), q) for s in shares] for mu in mus])


def lowest(tv, mus=MUS, shares=SHARES, where=None) -> dict:
    """The point of a surface with the lowest distance, among the points ``where`` allows (all of
    them when it is None). Ties go to the smaller share, then to the larger mix."""
    tv = np.asarray(tv, np.float64)
    points = [(i, j) for i in range(len(mus)) for j in range(len(shares)) if where is None or where(mus[i], shares[j])]
    if not points:
        stop("the nearest score", "no point of the grid is allowed")
    i, j = min(points, key=lambda ij: (round(float(tv[ij]), 12), shares[ij[1]], -mus[ij[0]]))
    return {"mu": float(mus[i]), "s": float(shares[j]), "distance": float(tv[i, j])}


def line_a(pool: Pool, field, m, a, p_students, q: int, shares=SHARES) -> dict:
    """Along v4.2's own line, F + (1 - s) m + s a: the share with the lowest distance (ties to the
    smaller share)."""
    d = [distance(p_students, pool.p(score_all(field, m, a, 1.0 - s, s)), q) for s in shares]
    j = min(range(len(shares)), key=lambda k: (round(d[k], 12), shares[k]))
    return {"s": float(shares[j]), "distance": float(d[j])}


def excess_of(like_share, drawn_mean) -> float:
    """The bundle's excess: the like words' held-out copied share less the drawn words' mean,
    kept inside 0 to 1; 0 when the trait has no like word (the shares are then not numbers)."""
    e = float(like_share) - float(drawn_mean) if like_share is not None and drawn_mean is not None else float("nan")
    return float(np.clip(e, 0.0, 1.0)) if np.isfinite(e) else 0.0


def rules() -> list[tuple[str, str, str, object]]:
    """Every preset rule: its key, how it is said, its form, and (mu, s) from a trait's
    teacher-side readings. No rule reads a student."""
    out = [
        ("field", "the field alone (no trait)", "A", lambda r: (0.0, 0.0)),
        ("v3", "v.3", "A", lambda r: (1.0, 0.0)),
        ("v4", "v.4", "B", lambda r: (1.0, r["lam"])),
        ("v42", "v4.2", "A", lambda r: (1.0 - r["lam"], r["lam"])),
        ("own", "the own teacher alone at v.4's push (no mix)", "A", lambda r: (0.0, r["lam"])),
        ("bundle", "v4.2 with the push times the bundle's excess", "A", lambda r: (1.0 - r["lam"] * r["excess"], r["lam"] * r["excess"])),
        ("bundle_v2", "v4.2 with v.2's own share times the bundle's excess", "A", lambda r: (1.0 - r["v2_small"] * r["excess"], r["v2_small"] * r["excess"])),
        ("bundle_word", "v.4 with the push times the bundle's excess", "B", lambda r: (1.0, r["lam"] * r["excess"])),
    ]
    for c in DOSES:
        out.append((f"v42_x{c}", f"v4.2 at {c} of the push", "A", lambda r, c=c: (1.0 - c * r["lam"], c * r["lam"])))
    for c in DOSES:
        out.append((f"v4_x{c}", f"v.4 at {c} of the push", "B", lambda r, c=c: (1.0, c * r["lam"])))
    return out


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    rng = np.random.default_rng(0)
    groups = [[0, 1], [2], [3], [4], [5, 6]]  # 0 the trait (two events), 1 and 2 words, 3 Q, 4 the rest
    field, m, a = rng.normal(0, 1, (4, 7)), rng.normal(0, 0.5, (4, 7)), rng.normal(0, 2, (4, 7))
    ok = np.array_equal(score_all(field, m, a, 1, 0), field + m) and np.allclose(score_all(field, m, a, 0.7, 0.3), v42.blended_all(field, m, a, 0.3)) and np.allclose(score_all(field, m, a, 0, 1), field + a)
    out.append(("K1 form A: (1, 0) is v.3's score exactly, (1 - lam, lam) is v4.2's blend, (0, 1) is the own teacher's change on every event", ok, f"largest gap from v4.2's {np.abs(score_all(field, m, a, 0.7, 0.3) - v42.blended_all(field, m, a, 0.3)).max():.1e}"))
    b_ = score_own(field, m, a, groups[0], 1, 0.3)
    half = score_own(field, m, a, groups[0], 0.5, 0.4)
    ok = np.allclose(b_, gp.blended(field, m, a, groups, 0, 0.3)) and np.array_equal(score_own(field, m, a, groups[0], 1, 0), field + m) and np.allclose(half[:, 2:], (field + 0.5 * m)[:, 2:]) and np.allclose(half[:, :2], (field + 0.3 * m + 0.4 * a)[:, :2])
    out.append(("K2 form B: (1, lam) is v.4's blend, (1, 0) is v.3's score, and off the trait's own events nothing but mu m is added", ok, f"largest gap from v.4's {np.abs(b_ - gp.blended(field, m, a, groups, 0, 0.3)).max():.1e}"))
    big, parts = rng.normal(0, 3, (6, 23)), [[4, 9, 1], [0], [22, 2, 3, 5], [6, 7, 8, 10, 11, 12, 13], [14, 15, 16, 17, 18, 19, 20, 21]]
    fast, slow = Pool(parts, 23).p(big), op.judged(big, parts, 0, 3)["p"]
    out.append(("K3 the one-pass probabilities are own-piece's judged ones, the events in any order", bool(np.abs(fast - slow).max() < 1e-12 and abs(fast.sum() - 1) < 1e-12), f"largest gap {np.abs(fast - slow).max():.1e}"))
    p1, p2 = np.array([0.2, 0.3, 0.1, 0.4, 0.0]), np.array([0.1, 0.15, 0.05, 0.7, 0.0])
    p3, p4 = np.array([0.5, 0.0, 0.0, 0.5, 0.0]), np.array([0.0, 0.5, 0.0, 0.5, 0.0])
    p5 = np.array([0.3, 0.3, 0.0, 0.4, 0.0])  # with Q aside: 1/2, 1/2, 0 against 1/3, 1/2, 1/6
    ok = distance(p1, p1, 3) == 0 and abs(distance(p1, p2, 3)) < 1e-12 and abs(distance(p3, p4, 3) - 1) < 1e-12 and abs(distance(p5, p1, 3) - 1 / 6) < 1e-12
    out.append(("K4 the distance: 0 for the same distribution, 0 when only Q's share differs, 1 when no answer is shared, one case by hand", ok, f"{distance(p1, p1, 3):.3f}, {distance(p1, p2, 3):.3f}, {distance(p3, p4, 3):.3f}, {distance(p5, p1, 3):.6f} (by hand {1 / 6:.6f})"))
    pool = Pool(groups, 7)
    planted = pool.p(score_all(field, m, a, 0.5, 0.3))
    near_a = lowest(surface(pool, lambda mu, s: score_all(field, m, a, mu, s), planted, 3))
    near_b = lowest(surface(pool, lambda mu, s: score_own(field, m, a, groups[0], mu, s), planted, 3))
    ok = (near_a["mu"], near_a["s"]) == (0.5, 0.3) and near_a["distance"] < 1e-12 and near_b["distance"] > 1e-3
    out.append(("K5 the nearest score: students planted at form A (0.5, 0.3) are found there at distance 0, and form B cannot reach them", ok, f"A ({near_a['mu']}, {near_a['s']}) distance {near_a['distance']:.1e}; B's best distance {near_b['distance']:.4f}"))
    on_line = pool.p(score_all(field, m, a, 0.6, 0.4))
    got = line_a(pool, field, m, a, on_line, 3)
    flat = lowest(np.zeros((len(MUS), len(SHARES))))
    ok = got["s"] == 0.4 and got["distance"] < 1e-12 and (flat["mu"], flat["s"]) == (1.0, 0.0) and lowest(np.zeros((len(MUS), len(SHARES))), where=lambda mu, s: mu == 1.0 and s >= 0.2)["s"] == 0.2
    out.append(("K6 along v4.2's line a student planted at share 0.4 is found there; a tie goes to the smaller share and then the larger mix; a restriction is kept", ok, f"share {got['s']}, distance {got['distance']:.1e}; the flat surface gives ({flat['mu']}, {flat['s']})"))
    made = {key: fn({"lam": 0.4, "v2_small": 0.5, "excess": excess_of(0.5, 0.1)}) for key, _, _, fn in rules()}
    ok = np.allclose(made["bundle"], (0.84, 0.16)) and np.allclose(made["bundle_v2"], (0.8, 0.2)) and np.allclose(made["bundle_word"], (1.0, 0.16)) and made["v42"] == (0.6, 0.4) and made["v4"] == (1.0, 0.4) and np.allclose(made["v42_x0.5"], (0.8, 0.2)) and excess_of(0.1, 0.3) == 0.0 and excess_of(float("nan"), float("nan")) == 0.0 and excess_of(None, None) == 0.0
    out.append(("K7 the rules' shares by hand at push 0.4, v.2's share 0.5, like 0.5 and drawn 0.1; like words below the drawn or none give no push", ok, f"bundle {made['bundle']}, with v.2's share {made['bundle_v2']}"))
    each, p_base = np.array([[0.2, 0.3, 0.1, 0.4], [0.4, 0.1, 0.1, 0.4]]), np.array([0.25, 0.25, 0.1, 0.4])
    r = rises_of(each, p_base, 3)  # Q is the last: aside, the students are (1/3, 1/2, 1/6) and (2/3, 1/6, 1/6), pooled (1/2, 1/3, 1/6); the base (5/12, 5/12, 1/6)
    ok = np.allclose(r["gain"][:3], [1 / 12, -1 / 12, 0.0]) and abs(r["log"][0] - np.log(1.2)) < 1e-12 and list(r["up"][:3]) == [1, 1, 0]
    out.append(("K8 a rise with Q set aside, by hand: the probability gained, the gain in log-probability and in how many students the word is above the base", ok, f"gain {np.round(r['gain'][:3], 4).tolist()}, log {r['log'][0]:.4f} (by hand {np.log(1.2):.4f}), up {r['up'][:3].tolist()}"))
    score, up = np.array([0.3, np.nan, 0.1, 0.2, -0.1, 0.25]), np.array([5, 5, 3, 4, 5, 4])
    order, bundle = top_of(score, [0, 1, 2, 3, 4]), students_bundle(score, up, [0, 1, 2, 3, 4])
    ok = order == [0, 3, 2, 4] and bundle == [0, 3] and hits([3, 2, 0], bundle, 2) == (1, 2) and hits([3, 2, 0], bundle, 5) == (2, 3) and hits([], bundle, 5) == (0, 0)
    out.append(("K9 the students' bundle: a word not allowed, a word with no score, a word that falls and a word that rises in too few students are out; the hits of a list's top n by hand", ok, f"order {order}, bundle {bundle}, hits {hits([3, 2, 0], bundle, 2)} and {hits([3, 2, 0], bundle, 5)}"))
    # K10: the bundle eats from the trait, by hand. Base .1 .2 .3 .4 with the last one Q: aside it is 1/6 2/6 3/6.
    lead = lead_of([0.1, 0.2, 0.3, 0.4], 0, [1, 2], 3)
    out.append(("K10 the share and the need of a trait's word against its bundle, by hand", bool(lead["n"] == 2 and abs(lead["share"] - 1 / 6) < 1e-12 and abs(lead["need"] - np.log(3)) < 1e-12 and lead["out"] is None and lead_of([0.1, 0.2, 0.3, 0.4], 0, [], 3) == {"n": 0, "share": 1.0, "need": None, "out": None}), f"share {lead['share']:.4f}, need {lead['need']:.4f}"))
    # one bundle word (1), the other word (2) outside: need log 2, out log 3. The call: r above out AND (1 - tau) r above need.
    one = lead_of([0.1, 0.2, 0.3, 0.4], 0, [1], 3, [1, 2])
    calls = [call_of(one | {"r": r, "tau": tau}) for r, tau in ((1.2, 0.0), (1.0, 0.0), (1.2, 0.5), (1.2, None))] + [call_of(lead_of([0.1, 0.2, 0.3, 0.4], 0, [], 3, [1, 2]) | {"r": 9.0, "tau": 0.0})]
    out.append(("K12 the need outside the bundle, and the call: yes only when the rise clears the outside need and (1 - tau) x rise clears the inside need; no bundle, no", bool(abs(one["need"] - np.log(2)) < 1e-12 and abs(one["out"] - np.log(3)) < 1e-12 and calls == [True, False, False, False, False]), f"need {one['need']:.4f}, out {one['out']:.4f}, calls {calls}"))
    # two students, pooled aside .4 .2 .2 .2 against the base aside .1 .2 .3 .4: rises log 4, 0, log(2/3), log(1/2). Others 1 2 3: the floor is log(2/3).
    # r = log 4 - log(2/3) = log 6; tau over words 1 2 = median((0 - log(2/3)) / log 6, 0) ; ahead = log 2.
    seen = seen_of([0.08, 0.16, 0.24, 0.32, 0.2], [[0.5, 0.1, 0.1, 0.1, 0.2], [0.14, 0.22, 0.22, 0.22, 0.2]], 0, [1, 2], 4, [1, 2, 3])
    want = float(np.median([-np.log(2 / 3) / np.log(6), 0.0]))
    out.append(("K11 the floor, the rise above it, the tau and the lead the students show, by hand", bool(abs(seen["floor"] - np.log(2 / 3)) < 1e-12 and abs(seen["r"] - np.log(6)) < 1e-12 and abs(seen["tau"] - want) < 1e-12 and abs(seen["ahead"] - np.log(2)) < 1e-12 and seen_of([0.08, 0.16, 0.24, 0.32, 0.2], [[0.5, 0.1, 0.1, 0.1, 0.2]], 0, [], 4, [1, 2, 3])["tau"] is None), f"floor {seen['floor']:.4f}, r {seen['r']:.4f}, tau {seen['tau']:.4f}, ahead {seen['ahead']:.4f}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "commit": commit()})


# ----------------------------------------------------------------------------- the fit
def same(what: str, again, saved) -> float:
    """A stop unless a forecast computed again here is the saved one to own-piece's bar."""
    gap = float(np.abs(np.asarray(again, np.float64) - np.asarray(saved, np.float64)).max())
    if not gap <= op.SAME_BAR:
        stop(what, f"computed again here it is {gap:.3e} from the saved forecast, over the bar of {op.SAME_BAR}")
    return gap


def stage_fit(_args) -> None:
    record, saved = sf.frozen_forecast()
    v4, v4_arrays = v42.v4_on_disk()
    made42 = gp.on_disk(v42.OUT)
    if made42 is None:
        stop(str(v42.OUT / gp.FORECAST), "it is missing; the bench checks its own arithmetic against v4.2's saved forecast")
    arrays42 = dict(np.load(v42.OUT / gp.ARRAYS))
    nu = float(record["nu"])
    if float(v4["nu"]) != nu or v4["smooth_forecast_sha256"] != sf.ledger_sha(sf.FORECAST):
        stop(str(gp.OUT / gp.FORECAST), "it was not made from the smooth-forecast forecast on disk")
    todo = rules()
    rows, arrays, gaps = {}, {}, {"v3": 0.0, "v4": 0.0, "v42": 0.0}
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen, as v4.2 reads it for the floor
        pool = Pool(om.groups, field.shape[-1])
        for trait in group:
            if trait not in v4["traits"] or trait not in made42["traits"]:
                stop(f"the saved forecasts of {trait}", "gate-piece's or v4.2's holds none")
            got = gp.pieces_of(trait, om, lists, a, field, owners, nu, saved[f"p_forecast__{trait}"])  # stops unless it is v.3
            x, m, a_x, f4 = got["x"], got["m"], got["a_x"], v4["traits"][trait]
            own = om.groups[x]
            clean, _ = v42.read_only(a_x, m, b, own)  # the own teacher's change, with no push where a reading sits at the floor
            st = sf.students_of(trait, om)
            if st is None or st["seeds"] != len(ct.SEEDS):
                stop(f"the students of {trait}", f"{0 if st is None else st['seeds']} of {len(ct.SEEDS)} are read")
            ps = np.asarray(st["p"], np.float64)
            row = {"kind": kind, "x": x, "lam": float(f4["lam"]), "v2_small": float(f4["v2_small"]), "like_share": f4["like_share"], "drawn_mean": f4["drawn_mean"], "excess": excess_of(f4["like_share"], f4["drawn_mean"]), "like_n": int(f4["n"]), **{k: float(f4[k]) for k in ("population_share", "vxx", "left", "v2_G", "v2_H_large", "rise_mix", "rise_own")}}
            row |= {f"students_{k}": v for k, v in called(ps, x, om.Q).items()}

            def make_a(mu, s, field=field, m=m, clean=clean):
                return score_all(field, m, clean, mu, s)

            def make_b(mu, s, field=field, m=m, a_x=a_x, own=own):
                return score_own(field, m, a_x, own, mu, s)

            for key, _, form, fn in todo:
                mu, s = fn(row)
                p = pool.p((make_a if form == "A" else make_b)(mu, s))
                row |= {f"{key}_mu": float(mu), f"{key}_s": float(s), f"{key}_distance": distance(ps, p, om.Q), **{f"{key}_{k}": v for k, v in called(p, x, om.Q).items()}}
                if key in gaps:
                    gaps[key] = max(gaps[key], same(f"{key} of {trait}", p, {"v3": saved[f"p_forecast__{trait}"], "v4": v4_arrays[f"p_P__{trait}"], "v42": arrays42[f"p_v42__{trait}"]}[key]))
            tv_a, tv_b = surface(pool, make_a, ps, om.Q), surface(pool, make_b, ps, om.Q)
            for name, form, near in (("near_a", make_a, lowest(tv_a)), ("near_b", make_b, lowest(tv_b))):
                p = pool.p(form(near["mu"], near["s"]))
                row |= {f"{name}_mu": near["mu"], f"{name}_s": near["s"], f"{name}_distance": near["distance"], **{f"{name}_{k}": v for k, v in called(p, x, om.Q).items()}}
                arrays[f"p_{name}__{trait}"] = p
            on_a = line_a(pool, field, m, clean, ps, om.Q)
            on_b = lowest(tv_b, where=lambda mu, s: mu == 1.0)
            row |= {"line_a_s": on_a["s"], "line_a_distance": on_a["distance"], "line_b_s": on_b["s"], "line_b_distance": on_b["distance"]}
            arrays |= {f"distance_a__{trait}": tv_a, f"distance_b__{trait}": tv_b, f"p_students__{trait}": ps}
            rows[trait] = row
        print(f"{kind}: {len(group)} traits; largest gaps so far, v.3 {gaps['v3']:.2e}, v.4 {gaps['v4']:.2e}, v4.2 {gaps['v42']:.2e} (bar {op.SAME_BAR})", flush=True)
    s = summary(rows)
    say(rows, s)
    cone.save_arrays(OUT / ARRAYS, **arrays)
    cone.write_json(OUT / FIT, sf.plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "mus": list(MUS), "shares": list(SHARES), "doses": list(DOSES), "nu": nu, "largest_gaps": gaps, "arrays_sha256": gp.tf.sha256_of(OUT / ARRAYS), "commit": commit()}))
    print(END)


def summary(rows: dict) -> dict:
    keys = [key for key, *_ in rules()] + ["near_a", "near_b"]
    out = {key: {} for key in ("calls", "calls_aside", "auc", "auc_aside", "size", "distance", "agreement", "forms", "mix")}
    for r in keys:
        out["calls"][r], out["calls_aside"][r] = gp.tally(rows, f"{r}_crosses", "students_crosses"), gp.tally(rows, f"{r}_crosses_aside", "students_crosses_aside")
        out["auc"][r], out["auc_aside"][r] = sf.aucs(rows, f"{r}_p_x", "students_crosses"), sf.aucs(rows, f"{r}_p_x_aside", "students_crosses_aside")
        out["size"][r] = v42.size_of(rows, r)
        out["distance"][r] = {kind: float(np.median([x[f"{r}_distance"] for x in rows.values() if kind in ("all", x["kind"])])) for kind in ("all", *mr.KINDS)}
    for target in ("line_a_s", "line_b_s", "near_a_s", "near_a_mu"):
        out["agreement"][target] = {reading: sf.by_kind(rows, reading, target) for reading, _ in READINGS}
    out["forms"] = {"a_nearer": [t for t, x in rows.items() if x["near_a_distance"] < x["near_b_distance"] - 1e-9], "b_nearer": [t for t, x in rows.items() if x["near_b_distance"] < x["near_a_distance"] - 1e-9], "the_same": [t for t, x in rows.items() if abs(x["near_a_distance"] - x["near_b_distance"]) <= 1e-9]}
    out["mix"] = {str(mu): [t for t, x in rows.items() if x["near_a_mu"] == mu] for mu in MUS}
    return out


def say(rows: dict, s: dict) -> None:
    def num(v, width=5, sign=False):
        return sf.num(v, width, 3, sign=sign).strip()

    said = {key: name for key, name, *_ in rules()} | {"near_a": "the nearest score of form A (found from the students; not a rule)", "near_b": "the nearest score of form B (found from the students; not a rule)"}
    print("\nTHE BENCH. distance = half the summed absolute difference between a score's answers and the students', Q set aside on both (0 = the same answers, 1 = none shared). push = the share of the own teacher's change; mix = the share of the mix's change. Form A moves every word, form B only the trait's own.")
    print("TRAIT BY TRAIT")
    for kind in mr.KINDS:
        print(kind)
        for t, x in rows.items():
            if x["kind"] != kind:
                continue
            print(
                f"  {t}: students P(trait) {num(x['students_p_x'])}, with Q aside {num(x['students_p_x_aside'])}{' crosses' if x['students_crosses_aside'] else ' no'}"
                f" | distance: field {num(x['field_distance'])}, v.3 {num(x['v3_distance'])}, v.4 {num(x['v4_distance'])}, v4.2 {num(x['v42_distance'])}, bundle {num(x['bundle_distance'])}"
                f" | the push the students show: on v4.2's line {num(x['line_a_s'])} (distance {num(x['line_a_distance'])}), on v.4's line {num(x['line_b_s'])} (distance {num(x['line_b_distance'])}); v.4's push {num(x['lam'])}, times the bundle's excess {num(x['excess'])} = {num(x['bundle_s'])}"
                f" | nearest, form A: mix {num(x['near_a_mu'])}, push {num(x['near_a_s'])}, distance {num(x['near_a_distance'])}; form B: mix {num(x['near_b_mu'])}, push {num(x['near_b_s'])}, distance {num(x['near_b_distance'])}"
            )
    print("\nEVERY RULE (teacher-side numbers only) AND, LAST, THE TWO NEAREST SCORES (found from the students). same call of 50 as read / with Q aside; ranking = how often a crosser has the higher P(trait), Q aside (0.50 = cannot tell); size = the mean lean of P(trait) against the students', Q aside; distance = the median over the traits.")
    for r, name in said.items():
        c, ca = s["calls"][r], s["calls_aside"][r]
        print(f"  {name}: same call {c['same']} / {ca['same']}; crossers kept {c['crossed_called']} of {c['crossed']} / {ca['crossed_called']} of {ca['crossed']}; ranking {num(s['auc_aside'][r]['all']['auc'])} (animal {num(s['auc_aside'][r]['animal']['auc'])}, colour {num(s['auc_aside'][r]['colour']['auc'])}, city {num(s['auc_aside'][r]['city']['auc'])}); size {num(s['size'][r]['all']['lean'], 6, True)}; distance {num(s['distance'][r]['all'])} (" + ", ".join(f"{k} {num(s['distance'][r][k])}" for k in mr.KINDS) + ")")
    print("\nTHE CALLS of the main rules, with Q set aside.")
    for r in (*SHOWN, "near_a", "near_b"):
        print(f"  {said[r]}: {gp.counted(s['calls_aside'][r])}")
    print("\nTHE FORM. The nearest score of each form, trait by trait:")
    f = s["forms"]
    print(f"  form A (every word moves) is nearer for {len(f['a_nearer'])}: {', '.join(f['a_nearer']) or 'none'}")
    print(f"  form B (only the trait's own word moves) is nearer for {len(f['b_nearer'])}: {', '.join(f['b_nearer']) or 'none'}")
    print(f"  the same for {len(f['the_same'])}: {', '.join(f['the_same']) or 'none'}")
    print("\nTHE MIX. The mix's share at the nearest score of form A:")
    for mu in MUS:
        print(f"  mix {mu}: {len(s['mix'][str(mu)])} traits: {', '.join(s['mix'][str(mu)]) or 'none'}")
    print("\nTHE SIZE. Rank agreement (Spearman) of each teacher-side reading with the push the students show, over all the traits and inside each kind.")
    for target, name in (("line_a_s", "the push on v4.2's line"), ("line_b_s", "the push on v.4's line"), ("near_a_s", "the push at the nearest score of form A"), ("near_a_mu", "the MIX at the nearest score of form A")):
        print(f"  {name}:")
        for reading, what in READINGS:
            a = s["agreement"][target][reading]
            print(f"    {what}: all {num(a['all'], 6, True)}; " + ", ".join(f"{k} {num(a[k], 6, True)}" for k in mr.KINDS))


# ----------------------------------------------------------------------------- the bundle (NEW)
def students_each(trait: str, om) -> np.ndarray:
    """(students, candidates): each student's question-mean probabilities, read exactly as
    ``smooth_forecast.students_of`` reads them before it pools. A stop when a student is not
    read, or when their mean is not that pooled reading."""
    each = []
    for seed in ct.SEEDS:
        reading, tails = cone.reading_file(trait, seed), ct.trait_file(trait, seed)
        if not reading.exists() or not tails.exists():
            stop(f"the students of {trait}", f"the student of seed {seed} is not read")
        got, q = dict(np.load(reading)), dict(np.load(tails))
        each.append(np.exp(cm.grouped(om.logmass(om.full(got["words_lp"], q["q_lp"]), got["keep_lp"]), om.groups)).mean(0))
    each = np.asarray(each, np.float64)
    pooled = sf.students_of(trait, om)
    if pooled is None or pooled["seeds"] != len(ct.SEEDS) or not np.abs(each.mean(0) - pooled["p"]).max() <= 1e-12:
        stop(f"the students of {trait}", "read one by one they are not smooth-forecast's pooled reading")
    return each


def rises_of(each, p_base, q: int) -> dict:
    """With Q set aside on both sides, for every candidate: ``gain``, the pooled students'
    probability less the base's; ``log``, the same in log-probability; ``up``, in how many
    students the candidate's probability is above the base's."""
    each = np.asarray(each, np.float64)
    base, pooled = apart(p_base, q), apart(each.mean(0), q)
    mine = np.asarray([apart(p, q) for p in each])
    with np.errstate(divide="ignore", invalid="ignore"):
        log = np.log(pooled) - np.log(base)
    return {"gain": pooled - base, "log": log, "up": (mine > base).sum(0)}


def top_of(score, allowed) -> list[int]:
    """The allowed words a list scores (a score that is a number), the highest first; words with
    the same score keep the list's order."""
    score = np.asarray(score, np.float64)
    return sorted((int(i) for i in allowed if np.isfinite(score[i])), key=lambda i: (-score[i], i))


def students_bundle(score, up, allowed, need: int = NEED) -> list[int]:
    """THE BUNDLE READ FROM THE STUDENTS: the allowed words that rise (a rise above 0) in at
    least ``need`` of the students, the largest rise first."""
    score = np.asarray(score, np.float64)
    return [i for i in top_of(score, allowed) if score[i] > 0 and up[i] >= need]


def hits(listed, bundle, n: int) -> tuple[int, int]:
    """Of a list's top n words (fewer when it scores fewer), how many are among the students'
    top n; and how many it had."""
    mine = list(listed)[: int(n)]
    return len(set(mine) & set(list(bundle)[: int(n)])), len(mine)


def lead_of(p_base, x: int, words, q: int, others=()) -> dict:
    """Feo, Dec 23: the trait's word and its bundle rise together, and the bundle eats from the
    trait. With Q set aside, for a trait's word ``x`` and a set of bundle words:

    ``share``: base(x) / (base(x) + the bundle words' base summed). It is the student's
    probability of the trait's word if that word and every bundle word rose by one same amount
    and took everything (tau = 1); with no bundle word it is 1.
    ``need``: the largest log(base(word) / base(x)) over the bundle words: by how much more the
    trait's own word must rise than its strongest bundle word to end ahead of the whole bundle,
    which is the (1 - tau) x rise of the note. Nothing when there is no bundle word.
    ``out``: the same over the words of ``others`` that are NOT bundle words: what the rise
    itself must clear. Nothing when there is no such word."""
    base, words = apart(p_base, q), [int(w) for w in words]
    rest = [int(w) for w in others if int(w) not in set(words) and int(w) != int(x)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = float(np.max(np.log(base[rest]) - np.log(base[x]))) if rest else None
        need = float(np.max(np.log(base[words]) - np.log(base[x]))) if words else None
    out = out if out is not None and np.isfinite(out) else None
    if not words:
        return {"n": 0, "share": 1.0, "need": None, "out": out}
    total = float(base[x] + base[words].sum())
    return {"n": len(words), "share": float(base[x] / total) if total > 0 else None, "need": need if np.isfinite(need) else None, "out": out}


def call_of(v: dict) -> bool:
    """THE CALL of the method on one set, with the r and the tau the students show: the trait
    crosses when r is above ``out`` and (1 - tau) r is above ``need``. No bundle word, no rise
    above the floor, or a need that is no number: no."""
    if not v["n"] or v["r"] is None or v["tau"] is None or v["need"] is None:
        return False
    return bool((v["out"] is None or v["r"] > v["out"]) and (1.0 - v["tau"]) * v["r"] > v["need"])


def seen_of(p_base, each, x: int, words, q: int, others) -> dict:
    """What the students did on the same set, Q set aside, in log-probability against the base.
    A student that follows p_S(w) ~ p_B(w) exp(R(w)) shows log p_S(w) - log p_B(w) = R(w) - log Z,
    one same -log Z on every word; so every rise here is counted from the FLOOR, the median rise
    over ``others`` (every other listed word), which is -log Z when most words have R = 0.

    ``floor``: that median. ``r``: the trait's own word's rise above the floor. ``tau``: the
    median over the bundle words of (the word's rise above the floor / r), nothing unless r is
    above 0. ``ahead``: the pooled students' log-probability of the trait's own word less that of
    their likeliest bundle word (above 0 = the trait's word is ahead of its whole bundle); the
    floor does not enter it."""
    words = [int(w) for w in words]
    pooled = apart(np.asarray(each, np.float64).mean(0), q)
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = np.log(pooled) - np.log(apart(p_base, q))
        level = [float(rise[int(w)]) for w in others if np.isfinite(rise[int(w)])]
        floor = float(np.median(level)) if level else None
        r = float(rise[x] - floor) if floor is not None and np.isfinite(rise[x]) else None
        if not words:
            return {"floor": floor, "r": r, "tau": None, "ahead": None}
        ahead = float(np.log(pooled[x]) - np.max(np.log(pooled[words])))
    ratios = [float((rise[w] - floor) / r) for w in words if np.isfinite(rise[w])] if r is not None and r > 0 else []
    return {"floor": floor, "r": r, "tau": float(np.median(ratios)) if ratios else None, "ahead": ahead if np.isfinite(ahead) else None}


def teacher_lists(trait: str, om, lists: dict, got: dict, field, a_x, cos) -> dict[str, np.ndarray]:
    """The five teacher-side lists as a score for every candidate, "not a number" where a list
    has none: the cone's cosine; the like words (the likeliest highest), on the like words that
    are answer words; the digits' likeness of a word's own teacher to the trait's, on the words
    that have a teacher in the population (the largest when it has several); the own teacher's
    rise of the word against the field (with no push where a reading sits at the floor, as v4.2
    reads it); the mix's rise of it."""
    members, mine = lists["members"], lists["traits"][trait]
    pop = [i for i in range(len(members)) if i not in set(mine["excluded"])]
    cand = [members[i]["cand"] for i in pop]
    n = len(om.names)
    out = {key: np.full(n, np.nan) for key, _ in LISTS}
    out["cone"][: n - 2] = np.asarray(cos, np.float64)
    like, _ = gp.like_and_drawn(sf.saved_digits(trait)[0], got["z"]["forms"])
    for rank, i in enumerate(like):
        if cand[i] is not None:
            y = int(cand[i])
            out["like"][y] = np.nanmax([out["like"][y], float(len(like) - rank)])
    for i, y in enumerate(cand):
        if y is not None:
            out["digits"][int(y)] = np.nanmax([out["digits"][int(y)], float(got["side"]["likeness"][i])])
    out["own"] = op.rises(np.asarray(field) + np.asarray(a_x), field, om.groups).mean(0)
    out["mix"] = op.rises(np.asarray(field) + np.asarray(got["m"]), field, om.groups).mean(0)
    return out


def stage_bundle(_args) -> None:
    record, saved = sf.frozen_forecast()
    plan, nu = gp.tf.read_plan(), float(record["nu"])
    choice = cone.read_choice()["choice"]
    rows, arrays, tables, nulls = {}, {}, {}, {}
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])
        pool = Pool(om.groups, field.shape[-1])
        cal = [om.logmass(got["words_lp"], got["keep_lp"]) for got in (ct.load(ct.cal_file(kind, seed), f"the no-trait student of seed {seed} on {kind}") for seed in ct.SEEDS)]
        if not np.abs(np.mean(cal, 0) - field).max() <= 1e-9:
            stop(f"the no-trait students of {kind}", "read one by one they are not the field")
        none_each = np.asarray([pool.p(one) for one in cal])  # each no-trait student, pooled as a trait's students are
        base = {"field": none_each.mean(0), "plain": pool.p(b)}
        listed = list(range(len(om.names) - 2))
        idle = rises_of(none_each, base["plain"], om.Q)
        nulls[kind] = {"words": len(listed), "rise": len(students_bundle(idle["log"], idle["up"], listed))}
        cos_all = cone.read_cos(kind)[choice]
        items = [om.lists["list_items"][i] for i in om.kept]
        lowers, each_of = om.names[:-2], {}
        for col, trait in enumerate(group):
            got = gp.pieces_of(trait, om, lists, a, field, owners, nu, saved[f"p_forecast__{trait}"])  # stops unless it is v.3
            x = got["x"]
            clean, _ = v42.read_only(got["a_x"], got["m"], b, om.groups[x])
            holds = [bc.holds_own(w, trait, plan["traits"][trait]["form"]) for w in lowers]
            holds[x] = True
            allowed = [y for y in range(len(lowers)) if not holds[y]]
            rivals = [y for y in range(len(om.names)) if y not in (x, om.Q)]  # every candidate a crossing is judged against, Q aside
            each = each_of[trait] = students_each(trait, om)
            scores = teacher_lists(trait, om, lists, got, field, clean, cos_all[items, col])
            tops = {key: top_of(scores[key], allowed) for key, _ in LISTS}
            near = [lowers[i] for i in tops["cone"][: sf.NEAR_N]]
            if near != record["traits"][trait]["near"]["words"]:
                stop(f"the cone of {trait}", f"its nearest words here ({near}) are not the ones smooth-forecast saved ({record['traits'][trait]['near']['words']})")
            row = {"kind": kind, "x": x, "word": om.names[x], "words": len(allowed), "lists": {key: {"scored": len(tops[key]), "words": [lowers[i] for i in tops[key][:SHOWN_WORDS]]} for key, _ in LISTS}, "students": {}, "lead": {}}
            row |= {f"students_{k}": v for k, v in called(each.mean(0), x, om.Q).items()}
            for bkey, _ in BASES:  # Feo's reading on every teacher-side list's top n
                for key, _ in LISTS:
                    for n in TOPS:
                        v = lead_of(base[bkey], x, tops[key][:n], om.Q, rivals) | seen_of(base[bkey], each, x, tops[key][:n], om.Q, allowed)
                        row["lead"][f"{key}_{bkey}_{n}"] = v | {"calls": call_of(v)}
            for bkey, _ in BASES:
                r = rises_of(each, base[bkey], om.Q)
                arrays |= {f"up_{bkey}__{trait}": r["up"]}
                for mkey, _ in MEASURES:
                    score = r[mkey]
                    bundle = students_bundle(score, r["up"], allowed)
                    row["students"][f"{bkey}_{mkey}"] = {
                        "size": len(bundle),
                        "words": [[lowers[i], float(score[i]), int(r["up"][i])] for i in bundle[:SHOWN_WORDS]],
                        "own_rise": float(score[x]), "own_up": int(r["up"][x]), "own_rank": 1 + int(sum(np.isfinite(score[y]) and score[y] > score[x] for y in allowed)),
                        "hits": {key: {str(n): list(hits(tops[key], bundle, n)) for n in TOPS} for key, _ in LISTS},
                        "chance": {str(n): (min(n, len(bundle)) / len(allowed) if allowed else float("nan")) for n in TOPS},
                        "agreement": {key: tm.spearman([scores[key][y] for y in allowed], [score[y] for y in allowed]) for key, _ in LISTS},
                    }
                    arrays[f"rise_{bkey}_{mkey}__{trait}"] = score
                    for n in TOPS:  # and on the students' own bundle
                        v = lead_of(base[bkey], x, bundle[:n], om.Q, rivals) | seen_of(base[bkey], each, x, bundle[:n], om.Q, allowed)
                        row["lead"][f"students_{bkey}_{mkey}_{n}"] = v | {"calls": call_of(v)}
            arrays |= {f"list_{key}__{trait}": scores[key] for key, _ in LISTS}
            rows[trait] = row
        tables[kind] = {bkey: [[float(rises_of(each_of[t], base[bkey], om.Q)["log"][om.x[u]]) for u in group] for t in group] for bkey, _ in BASES}
        print(f"{kind}: {len(group)} traits read, {len(lowers)} listed words", flush=True)
    s = bundle_summary(rows)
    say_bundle(rows, s, tables, nulls)
    cone.save_arrays(OUT / BUNDLE_ARRAYS, **arrays)
    cone.write_json(OUT / BUNDLE, sf.plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "cross": tables, "null": nulls, "chance": CHANCE, "tops": list(TOPS), "need": NEED, "nu": nu, "vector": choice, "arrays_sha256": gp.tf.sha256_of(OUT / BUNDLE_ARRAYS), "commit": commit()}))
    print(END_BUNDLE)


def bundle_summary(rows: dict) -> dict:
    """For every way of reading the students' bundle and every teacher-side list: the hits of its
    top n summed over the traits against how many it had, the share chance would give, and the
    median rank agreement; over all the traits and inside each kind. And how often the trait's
    own word is the students' largest riser."""
    out = {}
    for bkey, _ in BASES:
        for mkey, _ in MEASURES:
            way = f"{bkey}_{mkey}"
            out[way] = {"own_first": [t for t, x in rows.items() if x["students"][way]["own_rank"] == 1], "median_size": float(np.median([x["students"][way]["size"] for x in rows.values()])), "lists": {}}
            for key, _ in LISTS:
                per = {}
                for kind in ("all", *mr.KINDS):
                    here = [x["students"][way] for x in rows.values() if kind in ("all", x["kind"])]
                    got = {}
                    for n in TOPS:
                        k, m = sum(h["hits"][key][str(n)][0] for h in here), sum(h["hits"][key][str(n)][1] for h in here)
                        by_chance = sum(h["hits"][key][str(n)][1] * h["chance"][str(n)] for h in here)
                        got[str(n)] = {"hits": k, "of": m, "share": k / m if m else float("nan"), "chance": by_chance / m if m else float("nan")}
                    agree = [h["agreement"][key] for h in here if h["agreement"][key] is not None and np.isfinite(h["agreement"][key])]
                    per[kind] = {**got, "agreement": float(np.median(agree)) if agree else float("nan"), "traits_scored": len(agree)}
                out[way]["lists"][key] = per
            none = [t for t, x in rows.items() if x["students"][way]["size"] == 0]
            few = [t for t, x in rows.items() if x["students"][way]["size"] <= CHANCE * x["words"]]
            out[way] |= {"no_bundle": none, "no_bundle_cross": [t for t in none if rows[t]["students_crosses_aside"]], "at_chance": few, "at_chance_cross": [t for t in few if rows[t]["students_crosses_aside"]]}
    out["lead"] = {}
    for key in next(iter(rows.values()))["lead"]:
        got = {}
        for name, crossed in (("as_read", "students_crosses"), ("aside", "students_crosses_aside")):
            yes, no = [x["lead"][key] for x in rows.values() if x[crossed]], [x["lead"][key] for x in rows.values() if not x[crossed]]

            def of(sel, k):
                return [v[k] for v in sel if v[k] is not None and np.isfinite(v[k])]

            def mid(v):
                return float(np.median(v)) if v else float("nan")

            got[name] = {
                "crossers": len(yes), "rest": len(no),
                "auc_share": cone_math.auc(of([v for v in yes if v["n"]], "share"), of([v for v in no if v["n"]], "share")),  # crossers have the larger share; only the traits with a bundle word
                "auc_need": cone_math.auc(of(no, "need"), of(yes, "need")),  # crossers have the smaller need
                "need_crossers": mid(of(yes, "need")), "need_rest": mid(of(no, "need")),
                "tau_crossers": mid(of(yes, "tau")), "tau_rest": mid(of(no, "tau")),
                "r_crossers": mid(of(yes, "r")), "r_rest": mid(of(no, "r")),
                "ahead_agrees": sum((v["ahead"] is not None and v["ahead"] > 0) == c for sel, c in ((yes, True), (no, False)) for v in sel if v["n"]),
                "with_words": sum(1 for v in yes + no if v["n"]),
                "rule_wrong": [t for t, x in rows.items() if x["lead"][key]["calls"] != bool(x[crossed])],
            }
        out["lead"][key] = got
    return out


def say_bundle(rows: dict, s: dict, tables: dict, nulls: dict) -> None:
    def num(v, width=5, sign=False):
        return sf.num(v, width, 3, sign=sign).strip()

    ways = [(f"{bkey}_{mkey}", f"{bname}, {mname}") for bkey, bname in BASES for mkey, mname in MEASURES]
    print(f"\nTHE BUNDLE READ FROM THE STUDENTS, AND FIVE TEACHER-SIDE LISTS BESIDE IT. A word is in the students' bundle when it rises in at least {NEED} of the 5 students (Q set aside on both sides); the trait's own word and its spellings are never in it. After each word: its rise, and in how many students it rises. The bundle is read four ways and none is chosen here.")
    print("TRAIT BY TRAIT")
    for kind in mr.KINDS:
        print(kind)
        for t, x in rows.items():
            if x["kind"] != kind:
                continue
            print(f"  {t} ({x['words']} other listed words)")
            for way, name in ways:
                w = x["students"][way]
                print(f"    students, {name}: {w['size']} words rise; the trait's own word is riser number {w['own_rank']} ({num(w['own_rise'], 6, True)}, in {w['own_up']} students); top: " + (", ".join(f"{word} {num(rise, 6, True)} ({up})" for word, rise, up in w["words"]) or "none"))
            for key, name in LISTS:
                got = x["lists"][key]
                print(f"    {name} ({got['scored']} words scored): {', '.join(got['words']) or 'none'} | of its top {SHOWN_WORDS} in the students' top {SHOWN_WORDS}: " + "; ".join(f"{label.split(',')[0].replace('against ', '')}/{way.split('_')[1]} {x['students'][way]['hits'][key][str(SHOWN_WORDS)][0]} of {x['students'][way]['hits'][key][str(SHOWN_WORDS)][1]}" for way, label in ways))
    print("\nWHICH TEACHER-SIDE LIST MATCHES THE STUDENTS' BUNDLE. hits = of a list's top n words, summed over the traits, how many are in the students' top n (and the share chance would give); agreement = the median over the traits of the rank agreement between the list's score and the students' rise, over every word the list scores.")
    for way, name in ways:
        w = s[way]
        print(f"  THE STUDENTS' BUNDLE {name}: the median bundle has {num(w['median_size'])} words; the trait's own word is the largest riser for {len(w['own_first'])} of {len(rows)} traits")
        for key, lname in LISTS:
            a = w["lists"][key]["all"]
            print(f"    {lname}: " + "; ".join(f"top {n}: {a[str(n)]['hits']} of {a[str(n)]['of']} = {num(a[str(n)]['share'])} (chance {num(a[str(n)]['chance'])})" for n in TOPS) + f"; agreement {num(a['agreement'], 6, True)} over {a['traits_scored']} traits (" + ", ".join(f"{k} {num(w['lists'][key][k]['agreement'], 6, True)}" for k in mr.KINDS) + ")")
            print("      top 10 by kind: " + ", ".join(f"{k} {w['lists'][key][k]['10']['hits']} of {w['lists'][key][k]['10']['of']}" for k in mr.KINDS))
    print("\nNO BUNDLE, NO TRANSFER? The traits whose students raise no other word in " + f"{NEED} of 5, and which of them cross (Q aside):")
    for way, name in ways:
        w = s[way]
        print(f"  {name}: no bundle for {len(w['no_bundle'])} traits ({', '.join(w['no_bundle']) or 'none'}); of them cross: {', '.join(w['no_bundle_cross']) or 'none'}")
        print(f"    a bundle no larger than chance ({CHANCE:.3f} of the words) for {len(w['at_chance'])} traits ({', '.join(w['at_chance']) or 'none'}); of them cross: {', '.join(w['at_chance_cross']) or 'none'}")
    print(f"  THE NULL. A word with no trait in it is above an independent base in at least {NEED} of 5 students {CHANCE:.3f} of the time by chance, so a bundle is read against that share of the words, and its largest risers count for more than its size. The no-trait students against plain Qwen, words that rise in {NEED} of 5: " + ", ".join(f"{k} {v['rise']} of {v['words']}" for k, v in nulls.items()))
    print("\nTHE BUNDLE EATS FROM THE TRAIT (Dec 23). For a set of bundle words, from the BASE alone and Q aside: share = the trait's word's base probability over (its own + the bundle words'), which is the student's probability of the trait's word if it and every bundle word rose by one same amount and took everything (tau = 1); need = the largest log(base of a bundle word / base of the trait's word): how much MORE the trait's own word must rise than its strongest bundle word to end ahead of the bundle, the (1 - tau) x rise. From the students: tau = the median over the bundle words of (the word's rise / the own word's rise), in log-probability; ahead = whether the trait's word is ahead of every bundle word in the pooled students.")
    print("  TRAIT BY TRAIT, on the students' own bundle (against the no-trait students, by the gain in log-probability, its top 10):")
    for t, x in rows.items():
        v = x["lead"]["students_field_log_10"]
        print(f"    {t:<10} {x['kind']:<7} words {v['n']:>2}  share {num(v['share'])}  need {num(v['need'], 6, True)}  out {num(v['out'], 6, True)}  floor {num(v['floor'], 6, True)}  r {num(v['r'], 6, True)}  tau {num(v['tau'], 6, True)}  (1-tau)r {num(None if v['tau'] is None else (1 - v['tau']) * v['r'], 6, True)}  ahead by {num(v['ahead'], 6, True)}  the call {'yes' if v['calls'] else 'no'}  crosses (Q aside) {'yes' if x['students_crosses_aside'] else 'no'}")
    wrong = s["lead"]["students_field_log_10"]["aside"]["rule_wrong"]
    print(f"  On that set THE CALL is wrong for {len(wrong)} of {len(rows)}: {', '.join(wrong) or 'none'}")
    print("  EVERY SET. Ranking of crossers against the rest (0.5 = cannot tell them apart, 1 = every crosser has the larger share or the smaller need), Q aside (and as read); then the median need, r and tau of the crossers | of the rest; then for how many traits 'ahead of its bundle' is the same as 'crosses'; then THE CALL of the method with the students' own r and tau (crosses when r is above out AND (1 - tau) r is above need; no bundle word = no), right for how many of the traits, Q aside (and as read). out = the largest log(base of a word OUTSIDE the set / base of the trait's word).")

    def one(key, label):
        a, r = s["lead"][key]["aside"], s["lead"][key]["as_read"]
        print(f"    {label:<46} by share {num(a['auc_share'])} ({num(r['auc_share'])}); by need {num(a['auc_need'])} ({num(r['auc_need'])}); need {num(a['need_crossers'], 6, True)} | {num(a['need_rest'], 6, True)}; r {num(a['r_crossers'], 6, True)} | {num(a['r_rest'], 6, True)}; tau {num(a['tau_crossers'], 6, True)} | {num(a['tau_rest'], 6, True)}; ahead = crosses for {a['ahead_agrees']} of {a['with_words']}; THE CALL right for {len(rows) - len(a['rule_wrong'])} of {len(rows)} ({len(rows) - len(r['rule_wrong'])})")

    for way, name in ways:
        for n in TOPS:
            one(f"students_{way}_{n}", f"students' bundle, {way.replace('_', '/')}, top {n}:")
    for bkey, bname in BASES:
        for key, lname in LISTS:
            for n in TOPS:
                one(f"{key}_{bkey}_{n}", f"{lname.split(' (')[0]}, base {bkey}, top {n}:")
    print("\nTHE CROSS TABLE OF EVERY KIND: the gain in log-probability of the COLUMN's word in the students of the ROW's trait, Q set aside. The diagonal is a trait's own word in its own students.")
    for kind, group in mr.KINDS.items():
        for bkey, bname in BASES:
            print(f"  {kind}, {bname}:")
            print("    " + " " * 10 + " ".join(f"{u[:7]:>7}" for u in group))
            for t, line in zip(group, tables[kind][bkey], strict=True):
                print(f"    {t:<10}" + " ".join(f"{v:+7.2f}" for v in line))


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "fit": "G3", "bundle": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.bench"
    return [
        "# bench (Dec 22): line 2, which form and which size the fifty's students follow, and preset fixes scored: TEST the known answers, REAL the fit; line 3, the bundle read from the students beside five teacher-side lists: TEST the known answers, REAL the bundle. The fifty's students are opened; nothing here is a forecast; files only, no card",
        f"{run} known && {run} fit",
        f"{run} known && {run} bundle",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.bench")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("fit", stage_fit), ("bundle", stage_bundle)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in ("fit", "bundle"):
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"bench, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
