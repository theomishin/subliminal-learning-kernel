"""bench (Dec 22): which FORM and which SIZE the fifty's students follow, and preset fixes scored.

    python -m slk.bench known | fit | lines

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
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import cone
from slk import contest as ct
from slk import contest_math as cm
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import own_piece as op
from slk import smooth_forecast as sf
from slk import v42

OUT = Path("runs/bench")
LIST = "launch/axon/lists/bench.txt"
FIT, ARRAYS = "fit.json", "fit.npz"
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


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "fit": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.bench"
    return ["# bench (Dec 22): line 2, which form and which size the fifty's students follow, and preset fixes scored: TEST the known answers, REAL the fit (the fifty's students are opened; not a forecast); files only, no card", f"{run} known && {run} fit"]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.bench")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("fit", stage_fit)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "fit":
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
