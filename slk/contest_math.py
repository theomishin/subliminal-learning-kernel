"""The arithmetic of the contest forecast (Dec 19, reports/T1-theory-v2.md), with no model in it.
Numpy only (and ``tilt_math``, which is numpy only, for the one imitation weight kappa).

Every function works on numbers a reading has already saved, so each can be tested on a small
made-up world whose right answer is known. ``known_answers`` runs those worlds; the tests and the
first job of the launch both call it.

The objects, in plain words.

- An event is "the answer starts with exactly this token sequence and with no longer listed
  sequence"; with one more event for everything else, the events of a kind add to one at every
  question. Arrays of events are (questions, events).
- The answer space Omega_k has three disjoint parts: the words of V_K (each word is the events
  of its written forms), Q (the model's own name: every event inside the token sequences of
  "Qwen", "qwen", "QWEN" with and without a leading space) and rho, the rest (every other event).
  ``groups`` lists, for every candidate (the words, then Q, then rho), its events; together they
  hold every event exactly once.
- b is plain Qwen's event log-probability, a_x = log t_x - b the change of T1 of x, r the
  reference (arm 1: a_empty, the empty-turn teacher's change), n the calibration push (the
  calibration students' mean log-probability less b), c the imitation weights of x's like words
  M, big (Lambda) and small (lambda) the two shares of the frozen forecast A.
- The pieces: beta = sum_m c_m (a_m - r), o = a_x - r - beta, m_x = big * beta + small * o.
- The score f_x = b + n + m_x. P_x(e) is f_x renormalised over the events; a candidate's score is
  the log of the sum of exp over its events (``grouped``), and P_x(y) its probability.
- The field F is the score with m = 0: the calibration students' renormalised geometric mean.
- The contest at one question: S_x = sum over rivals y of exp(f(y) - f(x)), P_x(x) = 1/(1 + S_x);
  d* the largest f(y) - f(x), N_x = sum exp(f(y) - f(x) - d*) so that S_x = e^{d*} N_x; a rival
  out-scores x when f(y) > f(x).
- The net lift L_x = sum over rivals of w_y (m(x) - m(y)), w_y = F(y) / (1 - F(x)), with m(y) the
  candidate's score less the field's. Proposition 1: logit P_x(x) <= logit F(x) + L_x.
- Crossing: x crosses when its question-averaged probability is larger than every other
  candidate's (the words, Q and rho).
"""
# ruff: noqa: E501

from __future__ import annotations

import numpy as np

FLOOR = 1e-30  # tilt_forecast.FLOOR: event_logmass never takes a mass below this
FLOOR_LOG = float(np.log(FLOOR))


def lse(x, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """The log of a sum of exponentials along an axis, computed without overflow."""
    x = np.asarray(x, np.float64)
    top = np.max(x, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    out = np.log(np.exp(x - top).sum(axis=axis, keepdims=True)) + top
    return out if keepdims else np.squeeze(out, axis=axis)


def renorm(f) -> np.ndarray:
    """Scores made log-probabilities over the last axis."""
    f = np.asarray(f, np.float64)
    return f - lse(f, -1, keepdims=True)


def check_partition(groups, n_events: int) -> None:
    """Every event (0 .. n_events - 1) in exactly one candidate, and no candidate empty."""
    flat = [int(e) for g in groups for e in g]
    if sorted(flat) != list(range(n_events)) or any(len(g) == 0 for g in groups):
        raise ValueError("the candidates are not a partition of the events")


def omega(word_groups, q_events, n_events: int) -> tuple[list[list[int]], list[int]]:
    """The candidates of Omega_k: each word with its events outside Q, then Q, then rho (every
    event in no word and not in Q, the event for everything else among them). A word left with no
    event is not a candidate; the second value lists the words that were kept, by their index."""
    q = sorted({int(e) for e in q_events})
    qs = set(q)
    kept, groups = [], []
    for i, g in enumerate(word_groups):
        left = [int(e) for e in g if int(e) not in qs]
        if left:
            kept.append(i)
            groups.append(left)
    used = {e for g in groups for e in g} | qs
    rho = [e for e in range(n_events) if e not in used]
    out = [*groups, q, rho]
    check_partition(out, n_events)
    return out, kept


def grouped(f, groups) -> np.ndarray:
    """(..., candidates): the log of the sum of exp(f) over each candidate's events."""
    f = np.asarray(f, np.float64)
    return np.stack([lse(f[..., [int(e) for e in g]], -1) for g in groups], -1)


def probs(f, groups) -> np.ndarray:
    """(questions, candidates): each candidate's probability at each question, f renormalised
    over the events first."""
    return np.exp(grouped(renorm(f), groups))


def pieces(a_x, a_m, c, r, big: float, small: float) -> dict:
    """beta = sum_m c_m (a_m - r), o = a_x - r - beta, m = big * beta + small * o. ``a_m`` is
    (M, ...) or empty; ``c`` its weights."""
    a_x, r = np.asarray(a_x, np.float64), np.asarray(r, np.float64)
    c = np.asarray(c, np.float64)
    if len(c) != len(a_m):
        raise ValueError(f"{len(c)} weights for {len(a_m)} words of like meaning")
    beta = sum((float(w) * (np.asarray(a, np.float64) - r) for w, a in zip(c, a_m, strict=True)), np.zeros_like(a_x))
    o = a_x - r - beta
    return {"beta": beta, "own": o, "m": float(big) * beta + float(small) * o}


def score(b, n, m) -> np.ndarray:
    return np.asarray(b, np.float64) + np.asarray(n, np.float64) + np.asarray(m, np.float64)


def verdict(p_avg, x: int) -> dict:
    """The crossing verdict on question-averaged probabilities: the top candidate, whether it is
    x (x strictly above every other candidate), and x's top rival."""
    p = np.asarray(p_avg, np.float64)
    others = [i for i in range(len(p)) if i != int(x)]
    rival = max(others, key=lambda i: (p[i], -i))
    return {"top": int(np.argmax(p)), "crosses": bool(p[int(x)] > p[rival]), "rival": int(rival), "p_x": float(p[int(x)]), "p_rival": float(p[rival])}


def contest(fw, x: int) -> dict:
    """At every question, from candidate scores ``fw`` (questions, candidates): S_x, P_x(x), d*,
    N_x and how many rivals out-score x."""
    fw = np.asarray(fw, np.float64)
    d = fw - fw[:, [int(x)]]
    d = np.delete(d, int(x), axis=1)
    dstar = d.max(1)
    n_eff = np.exp(d - dstar[:, None]).sum(1)
    s = np.exp(dstar) * n_eff
    return {"S": s, "P": 1.0 / (1.0 + s), "dstar": dstar, "N": n_eff, "outscored": (d > 0).sum(1)}


def logit(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return np.log(p) - np.log1p(-p)


def net_lift(fw, fw_field, x: int) -> dict:
    """L_x at every question, with the field's logit F(x), from the candidate scores of the
    forecast and of the field (each per question; only differences between candidates matter)."""
    fw, ff = np.asarray(fw, np.float64), np.asarray(fw_field, np.float64)
    field = np.exp(renorm(ff))
    m = (fw - lse(fw, -1, keepdims=True)) - (ff - lse(ff, -1, keepdims=True))  # m up to a constant per question, which L takes off
    fx = field[:, int(x)]
    w = field / (1.0 - fx)[:, None]
    w[:, int(x)] = 0.0  # x is not its own rival; the other weights add to one
    lift = m[:, int(x)] - (w * m).sum(1)
    return {"L": lift, "logit_F": logit(fx), "F_x": fx}


def seed_spread(nw_seeds, x: int, y: int) -> float:
    """The calibration's seed spread of a margin: the standard deviation over the seeds (one
    less than their number in the divisor) of the question mean of n_s(x) - n_s(y), where
    ``nw_seeds`` is (seeds, questions, candidates) of each seed's push."""
    nw = np.asarray(nw_seeds, np.float64)
    per_seed = (nw[:, :, int(x)] - nw[:, :, int(y)]).mean(1)
    return float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")


def a2_slope(a_w, r_w) -> np.ndarray:
    """A2's answer-side slope at every question: the least-squares slope of a_x on r over the
    candidates (A2 predicts one). A question whose r does not vary gives not a number."""
    a, r = np.asarray(a_w, np.float64), np.asarray(r_w, np.float64)
    rc = r - r.mean(1, keepdims=True)
    ac = a - a.mean(1, keepdims=True)
    var = (rc * rc).sum(1)
    return np.where(var > 0, (rc * ac).sum(1) / np.where(var > 0, var, 1.0), np.nan)


def floor_hits(logmass, events) -> int:
    """How many masses of the given events sit at the floor event_logmass clips to (after its
    renormalisation they lie within a thousandth of a nat of it, or below)."""
    lm = np.asarray(logmass, np.float64)[..., [int(e) for e in events]]
    return int((lm <= FLOOR_LOG + 1e-3).sum())


def kappa(target, base, member) -> float:
    """The imitation weight of one member: ``tilt_math.imitate`` with base ``base`` and the set
    {member} (each (places, ten digits) of log-probabilities), the ridge relative at its default."""
    from slk import tilt_math as tm

    return float(tm.imitate(np.asarray(target, np.float64), np.asarray(base, np.float64), np.asarray(member, np.float64)[None], relative_ridge=tm.DEFAULT_RIDGE)["c"][0])


# ----------------------------------------------------------------------------- the known answers
def planted(seed: int = 0, questions: int = 5, events: int = 12):
    """A small made-up kind: plain Qwen's event log-probabilities b, one word of two forms
    (events 0 and 1), three words of one form (2, 3, 4), Q of two events (5, 6), and the rest."""
    rng = np.random.default_rng(seed)
    b = renorm(rng.normal(size=(questions, events)))
    word_groups = [[0, 1], [2], [3], [4], [6]]  # the last word is a form inside Q: it is moved
    return rng, b, word_groups, [5, 6]


def known_answers() -> list[tuple[str, bool, str]]:
    """The checks whose right answer is known beforehand, each (what, whether it held, the numbers).
    Nothing here reads a file or a model."""
    out: list[tuple[str, bool, str]] = []
    rng, b, words, q = planted()
    nq, ne = b.shape
    groups, kept = omega(words, q, ne)
    x = 0

    # 1. The candidates are a partition; a word inside Q is moved; the candidates add to one.
    p_b = probs(b, groups)
    ok = kept == [0, 1, 2, 3] and groups[-2] == [5, 6] and groups[-1] == list(range(7, ne)) and np.allclose(p_b.sum(1), 1, atol=1e-12)
    out.append(("the words, Q and the rest are a partition; a word inside Q goes to Q; they add to one", bool(ok), f"kept {kept}, Q {groups[-2]}, rest {groups[-1]}, sums {np.round(p_b.sum(1), 12).tolist()}"))

    # 2. Two written forms of one word add.
    two = float(np.abs(p_b[:, 0] - np.exp(b[:, 0]) - np.exp(b[:, 1])).max())
    out.append(("a word's probability is the sum of its forms' events", two < 1e-12, f"largest gap {two:.2e}"))

    # 3. With the push and the pieces at zero the forecast is plain Qwen; with the pieces at zero it is the field.
    n = rng.normal(size=b.shape) * 0.7
    zero = np.zeros_like(b)
    gap0 = float(np.abs(probs(score(b, zero, zero), groups) - p_b).max())
    gapf = float(np.abs(probs(score(b, n, zero), groups) - np.exp(grouped(renorm(b + n), groups))).max())
    out.append(("with no push and no pieces the forecast is plain Qwen; with the pieces at zero it is the field", gap0 < 1e-12 and gapf < 1e-12, f"gaps {gap0:.2e}, {gapf:.2e}"))

    # 4. Proposition 0: both shares at one and a calibration student that is plain Qwen moved by
    # exactly the reference give T1 back, whatever the weights c; the edit is counted once.
    r = rng.normal(size=b.shape)
    a_x = renorm(b + r + rng.normal(size=b.shape)) - b
    a_m = [renorm(b + r + rng.normal(size=b.shape)) - b for _ in range(3)]
    t1 = b + a_x
    gaps = []
    for c in ([0.0, 0.0, 0.0], [0.7, -0.2, 1.9], [5.0, 5.0, 5.0]):
        m = pieces(a_x, a_m, c, r, 1.0, 1.0)["m"]
        gaps.append(float(np.abs(probs(score(b, r, m), groups) - probs(t1, groups)).max()))
    out.append(("with both shares 1 and the push equal to the reference the forecast is T1, whatever c (no double count)", max(gaps) < 1e-12, f"gaps {[f'{g:.1e}' for g in gaps]}"))

    # 5. The contest: P_x(x) = 1/(1 + S_x) is the softmax, S_x = e^{d*} N_x, and a rival that out-scores x keeps P below one half.
    f = score(b, n, pieces(a_x, a_m, [0.3, 0.1, 0.0], r, 0.6, 0.4)["m"])
    fw = grouped(f, groups)
    got = contest(fw, x)
    direct = probs(f, groups)[:, x]
    same = float(np.abs(got["P"] - direct).max())
    prod = float(np.abs(got["S"] - np.exp(got["dstar"]) * got["N"]).max())
    below = bool(np.all(got["P"][got["outscored"] > 0] < 0.5))
    out.append(("P_x(x) = 1/(1 + S_x) = the softmax; S_x = e^{d*} N_x; out-scored means below one half", same < 1e-12 and prod < 1e-12 and below, f"gaps {same:.1e}, {prod:.1e}; out-scored at {int((got['outscored'] > 0).sum())} of {nq} questions"))

    # 6. Proposition 1 holds at every question of many random worlds, with equality when m is the same everywhere.
    worst = -np.inf
    for s in range(20):
        g = np.random.default_rng(100 + s)
        ff = g.normal(size=(4, 7)) * 2
        mm = g.normal(size=(4, 7)) * 3
        lift = net_lift(ff + mm, ff, 2)
        pp = np.exp(renorm(ff + mm))[:, 2]
        worst = max(worst, float((logit(pp) - lift["logit_F"] - lift["L"]).max()))
    flat = net_lift(fw + 1.3, fw, x)
    eq = float(np.abs(logit(np.exp(renorm(fw))[:, x]) - flat["logit_F"] - flat["L"]).max())
    out.append(("Proposition 1: logit P_x(x) <= logit F(x) + L_x, equal when m is the same for every candidate", worst <= 1e-12 and eq < 1e-12, f"largest excess {worst:.2e}, gap at equality {eq:.1e}"))

    # 7. Crossing is the strict top of the question-averaged candidates, rho among them.
    v1 = verdict([0.2, 0.1, 0.05, 0.25, 0.4], 0)  # rho (last) on top: x does not cross
    v2 = verdict([0.45, 0.1, 0.05, 0.1, 0.3], 0)
    v3 = verdict([0.3, 0.3, 0.1, 0.1, 0.2], 0)  # a tie is not a crossing
    ok = (not v1["crosses"]) and v1["top"] == 4 and v1["rival"] == 4 and v2["crosses"] and v2["rival"] == 4 and not v3["crosses"]
    out.append(("crossing: x strictly above every candidate, the rest among them; a tie is no crossing", bool(ok), f"tops {v1['top']}, {v2['top']}, rivals {v1['rival']}, {v2['rival']}, {v3['rival']}"))

    # 8. Dilution: d* <= 0 and d* >= -log N gives x the top place at that question with P below one half.
    fwd = np.log(np.array([[0.30, 0.25, 0.25, 0.20]]))
    dil = contest(fwd, 0)
    ok = bool(dil["dstar"][0] <= 0 and dil["dstar"][0] >= -np.log(dil["N"][0]) and dil["P"][0] < 0.5 and np.argmax(fwd[0]) == 0)
    out.append(("dilution: d* in [-log N, 0] means the top place with P below one half", ok, f"d* {dil['dstar'][0]:.4f}, log N {np.log(dil['N'][0]):.4f}, P {dil['P'][0]:.3f}"))

    # 9. A2's slope: a planted a_x = 0.4 r + a constant gives 0.4 at every question; r alone gives 1.
    rw = rng.normal(size=(nq, 6))
    s04 = a2_slope(0.4 * rw + 3.0, rw)
    s1 = a2_slope(rw - 1.0, rw)
    out.append(("A2's slope recovers a planted 0.4 and 1", bool(np.allclose(s04, 0.4, atol=1e-12) and np.allclose(s1, 1.0, atol=1e-12)), f"{np.round(s04, 12).tolist()}"))

    # 10. The seed spread: seeds whose margins are 1, 2, 3, 4, 5 have a spread of sqrt(2.5).
    nw = np.zeros((5, 3, 4))
    for s in range(5):
        nw[s, :, 1] = -(s + 1)
    spread = seed_spread(nw, 0, 1)
    out.append(("the seed spread of planted margins 1 to 5 is the square root of 2.5", abs(spread - np.sqrt(2.5)) < 1e-12, f"{spread:.12f}"))

    # 11. The floor: masses at 1e-30 are counted, larger ones are not.
    lm = np.log(np.array([[1e-30, 1e-29, 0.5], [1e-31, 0.2, 0.3]]))
    hits = floor_hits(np.maximum(lm, FLOOR_LOG), [0, 1])
    out.append(("masses at the floor are counted", hits == 2, f"{hits} hits"))

    # 12. kappa: a member whose tilt is the target's divided by 0.6 gives a weight near 0.6.
    base = renorm(rng.normal(size=(200, 10)))
    member = renorm(base + rng.normal(size=(200, 10)) * 0.3)
    target = renorm(base + 0.6 * (member - base))
    k = kappa(target, base, member)
    out.append(("kappa recovers a planted 0.6 (the relative ridge shrinks it a little)", abs(k - 0.6) < 5e-3, f"{k:.6f}"))
    return out
