"""v.5 (Dec 23): A READ OF THE STUDENTS, NOT A PREDICTION. Who crosses, from the base, the kind's
shared pull and a typical lift, all three READ FROM STUDENTS (the no-trait students and the other
traits' students of the kind). Feo, Dec 24: "this is not a predictive theory ... this is not a
prediction". The stage that was called ``forecast`` is ``read``. The prediction is v.5.1
(``slk/v51.py``): the same rule with each of the three read from the teacher's side.

Feo, Dec 23 ("is this v.5", "write the full v.5", "build it"). Read this morning from the fifty's
students: inside a kind every trait's students move the OTHER answers alike (the shared pull), and
on top of it a trait lifts its own word by an amount that is roughly the kind's own. So a trait a
is called with NOTHING of its own students:

    base        p_B(w): the no-trait students, pooled as a trait's students are
    rise        R(b, w) = log p_b(w) - log p_B(w), b one of the OTHER traits of a's kind
    pull        P_a(w) = the mean of R(b, w) over those b (b left out where w is b's own word)
    own lift    of b: R(b, b) - the mean over the other others c of R(c, b)
    typical     the median of the others' own lifts
    need        N_a = max over the other answers of [log p_B(w) + P_a(w)] - [log p_B(a) + P_a(a)]
    THE CALL    a crosses when the typical lift is above the need
    the rival   the answer that sets the need
    the size    exp(score) over its sum, score = log p_B + P_a, + the typical lift on a's word

The answers are the kind's listed words and the unlisted rest. Everything is given with Q ("qwen")
set aside, and again as read (Q an answer like any other).

TWO WAYS OF COUNTING A RISE, both printed, neither chosen here. "as written": the rise exactly as
above, which is what the quick read of Dec 23 used. "from the floor": every trait's rises less its
own floor (the median of its rises over the answers other than its own word). A student that follows
p_b(w) ~ p_B(w) exp(S_b(w)) shows R(b, w) = S_b(w) - log Z_b, one same -log Z_b on every answer, so
its own word's rise is cut by its own Z_b while the others' pull on that word is cut by theirs; the
floor takes each trait's own -log Z_b out, and is exact when most answers are not moved (K4).

WHAT THIS IS NOT. v.2 to v.4.2 use the teacher's side only. v.5 reads the pull and the lift from
the students of OTHER traits. The fifty are the development set and the rule was found on them;
each trait is called without its own students, but the rule was chosen with all fifty in view.
No unseen trait is opened here (``forecast_of`` takes ``leave=None`` for a trait that is not one
of the reference traits; no stage uses it).

    python -m slk.v5 known      the known answers
    python -m slk.v5 read       the fifty, each left out in turn, and the report (students opened)
    python -m slk.v5 qwen       Q ("qwen") as an answer like any other: its base, the pull on it, and
                                whether its rise is alike across a kind's traits
    python -m slk.v5 traits     one file a trait, runs/v5/traits/<trait>.txt, with everything about its
                                call: where v.5 and its own students part, exactly, in two parts
                                (the lift and the other answers), the sizes, student by student
    python -m slk.v5 lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, cone_math
from slk import contest as ct
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/v5")
LIST = "launch/axon/lists/v5.txt"
FORECAST, ARRAYS, QWEN = "read.json", "arrays.npz", "qwen.json"
MODES = (("aside", "Q set aside"), ("as_read", "as read (Q an answer)"))
COUNTS = (("written", "as written"), ("floor", "from the floor"))
DEVELOPMENT = "A READ OF STUDENTS, NOT A PREDICTION: the base is the no-trait students, the pull and the typical lift are the OTHER traits' students of the kind. THE FIFTY ARE THE DEVELOPMENT SET AND v.5 WAS FOUND ON THEM: each trait is called without its own students (they are opened only to be compared with the call), but the rule was chosen with all fifty in view. The pull and the lift are read from OTHER traits' students, not from the teacher's side. No unseen trait is opened."
END = "END of the v.5 report"
END_Q = "END of the v.5 qwen report"
END_T = "END of the v.5 traits report"
TRAITS = "traits"
SHOWN = 10

commit = ct.commit
stop = ct.stop


def num(v, width: int = 6, sign: bool = False) -> str:
    """A number in three decimals, "n/a" when it is not one."""
    return sf.num(v, width, 3, sign=sign)


# ----------------------------------------------------------------------------- the rule (NEW)
def rises(p, p_base, q: int, aside: bool) -> tuple[np.ndarray, np.ndarray]:
    """(the log of the base, the rise) over the candidates. Q set aside: both distributions lose
    Q's share and are made to sum to one, and Q is no answer (not a number in both). As read:
    Q is an answer like any other."""
    p, base = np.asarray(p, np.float64), np.asarray(p_base, np.float64)
    if aside:
        p, base = bench.apart(p, q), bench.apart(base, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        lb, lp = np.log(base), np.log(p)
    lb, lp = np.where(np.isfinite(lb), lb, np.nan), np.where(np.isfinite(lp), lp, np.nan)
    if aside:
        lb[int(q)] = lp[int(q)] = np.nan
    return lb, lp - lb


def floors(R, owners) -> np.ndarray:
    """Each trait's floor: the median of its rises over the answers other than its own word."""
    R = np.array(R, np.float64)
    for j, x in enumerate(owners):
        R[j, int(x)] = np.nan
    return np.nanmedian(R, axis=1)


def forecast_of(lb, R, owners, x: int, leave: int | None = None) -> dict:
    """THE RULE for one trait whose own answer is ``x``. ``lb``: the log of the base over the
    answers (not a number where a candidate is no answer). ``R``: (traits, answers), the rises of
    the reference traits; ``owners``: their own answers. ``leave``: the row of ``R`` that is the
    called trait's own, when it is one of them; that row is then not read at all.

    pull(w) = the mean over the used rows of R(., w), a row left out where w is its own answer;
    the own lift of a used row j = R(j, own_j) - the mean of the OTHER used rows at own_j; the
    typical lift = their median; need = the largest lb + pull over the other answers, less
    lb + pull at x; the call = typical lift above the need. A stop with fewer than two used rows."""
    lb, R = np.asarray(lb, np.float64), np.asarray(R, np.float64)
    owners, x = [int(o) for o in owners], int(x)
    rest = [j for j in range(len(R)) if j != leave]
    if len(rest) < 2:
        stop("v.5", f"{len(rest)} other trait(s) of the kind: the pull and the lift need at least two")
    if any(owners[j] == x for j in rest):
        stop("v.5", "the called trait's own answer is the own answer of a reference trait")
    M = R[rest].copy()
    for row, j in enumerate(rest):
        M[row, owners[j]] = np.nan
    read = np.isfinite(M)
    pull = np.where(read.any(0), np.where(read, M, 0.0).sum(0) / np.maximum(read.sum(0), 1), np.nan)
    lifts = []
    for row, j in enumerate(rest):
        others = [M[r, owners[j]] for r in range(len(rest)) if r != row and np.isfinite(M[r, owners[j]])]
        if not others or not np.isfinite(R[j, owners[j]]):
            stop("v.5", "a reference trait's own answer is not read in it or in the others")
        lifts.append(float(R[j, owners[j]] - np.mean(others)))
    lift = float(np.median(lifts))
    before = lb + pull
    if not np.isfinite(before[x]):
        stop("v.5", "the called trait's own answer has no base or no pull")
    other = np.where(np.isfinite(before), before, -np.inf)
    other[x] = -np.inf
    rival = int(np.argmax(other))
    need = float(other[rival] - before[x])
    score = before.copy()
    score[x] += lift
    live = np.isfinite(score)
    e = np.exp(score[live] - score[live].max())
    p = np.zeros(len(score))
    p[live] = e / e.sum()
    return {"pull": pull, "lifts": lifts, "lift": lift, "need": need, "rival": rival, "crosses": bool(lift > need), "margin": float(lift - need), "p_x": float(p[x]), "p": p, "before": before}


def called(lb, R, owners, i: int, count: str) -> dict:
    """Trait ``i`` of the kind called with its own row left out, in one way of counting a rise;
    then, only for the comparison, what its own students show: its own lift (its own word's rise
    above the others' pull on it) and the rank agreement of the pull with its own rises over the
    other answers."""
    R = np.asarray(R, np.float64)
    if count == "floor":
        R = R - floors(R, owners)[:, None]
    f = forecast_of(lb, R, owners, owners[i], leave=i)
    own = float(R[i, owners[i]] - f["pull"][owners[i]])
    keep = np.isfinite(f["pull"]) & np.isfinite(R[i])
    keep[owners[i]] = False
    return f | {"own_lift": own, "crosses_own": bool(own > f["need"]), "agreement": tm.spearman(f["pull"][keep], R[i][keep])}


def top_other(p, x: int, lb) -> int:
    """The answer the students say most, other than the trait's own."""
    p = np.where(np.isfinite(lb), np.asarray(p, np.float64), -np.inf)
    p[int(x)] = -np.inf
    return int(np.argmax(p))


def parts_of(lb, R, owners, i: int, count: str) -> dict:
    """WHERE v.5 AND A TRAIT'S OWN STUDENTS PART, exactly. The students' own margin is their own
    word's score less the best other answer's, score = base + the rise in the trait's OWN
    students (above zero = the trait crosses). v.5's margin is the typical lift less the need.

        the students' margin - v.5's margin = the lift part - the other answers' part
        the lift part            = the trait's own lift - the typical lift
        the other answers' part  = the students' best other answer's score - v.5's best other answer's score

    As written, both parts carry a ``shift``: this trait's students' floor less the others'
    mean floor (a student's own normalisation moves all its rises alike). It is in the lift
    part exactly, and in the other answers' part exactly unless v.5's best other answer is
    another trait's own word (its pull is then a mean over one trait fewer); taking it from
    both leaves their difference as it is. From the floor it is already out (0), and the
    typical lift is then another number, so the two ways' parts are not the same numbers."""
    raw = np.asarray(R, np.float64)
    fl = floors(raw, owners)
    R = raw - fl[:, None] if count == "floor" else raw
    x = int(owners[i])
    f = forecast_of(lb, R, owners, x, leave=i)
    true = np.asarray(lb, np.float64) + R[i]
    other = np.where(np.isfinite(true), true, -np.inf)
    other[x] = -np.inf
    top = int(np.argmax(other))
    own_lift = float(R[i, x] - f["pull"][x])
    return {
        "f": f, "R": R, "true": true, "top": top, "margin_true": float(true[x] - other[top]), "margin": f["margin"], "own_lift": own_lift,
        "lift_part": own_lift - f["lift"], "rival_part": float(other[top] - f["before"][f["rival"]]),
        "shift": 0.0 if count == "floor" else float(fl[i] - np.mean([fl[j] for j in range(len(fl)) if j != i])),
    }


def qwen_of(lb, R, owners, i: int, q: int, count: str) -> dict:
    """Q as an answer like any other (``lb`` and ``R`` as read), for trait ``i`` left out. Q's
    score is its base + the others' pull on it, nothing more. Returned beside the call: the need
    against Q alone and against the best answer that is not Q; and, ONLY for the comparison (it
    opens the trait's own students, for Q alone), Q's rise in the trait's own students and the
    call with that rise in place of the pull on Q: where the two calls differ, Q's rise is not
    the kind's shared one."""
    R = np.asarray(R, np.float64)
    if count == "floor":
        R = R - floors(R, owners)[:, None]
    f, x, q = forecast_of(lb, R, owners, owners[i], leave=i), int(owners[i]), int(q)
    before = f["before"]
    rest = np.where(np.isfinite(before), before, -np.inf)
    rest[[x, q]] = -np.inf
    best = int(np.argmax(rest))
    need_q, need_rest = float(before[q] - before[x]), float(rest[best] - before[x])
    need_q_own = float(lb[q] + R[i, q] - before[x])
    return {
        "lift": f["lift"], "need": f["need"], "crosses": f["crosses"], "rival": f["rival"], "rival_is_q": bool(f["rival"] == q),
        "need_q": need_q, "need_rest": need_rest, "best_rest": best, "pull_q": float(f["pull"][q]), "p_q": float(f["p"][q]), "p_x": f["p_x"],
        "own_q": float(R[i, q]), "need_q_own": need_q_own, "crosses_q_own": bool(f["lift"] > max(need_rest, need_q_own)),
    }


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    # K1: a rise by hand. Base .1 .2 .3 .4 (the last is Q), students .4 .1 .1 .4: aside 1/6 2/6 3/6 and 4/6 1/6 1/6.
    lb, r = rises([0.4, 0.1, 0.1, 0.4], [0.1, 0.2, 0.3, 0.4], 3, True)
    lb2, r2 = rises([0.4, 0.1, 0.1, 0.4], [0.1, 0.2, 0.3, 0.4], 3, False)
    ok = bool(np.allclose(r[:3], np.log([4, 0.5, 1 / 3])) and np.isnan(r[3]) and np.isnan(lb[3]) and np.allclose(lb[:3], np.log([1 / 6, 2 / 6, 3 / 6])) and np.allclose(r2, np.log([4, 0.5, 1 / 3, 1])) and np.allclose(lb2, np.log([0.1, 0.2, 0.3, 0.4])))
    out.append(("K1 a rise with Q set aside and as read, by hand", ok, f"aside {np.round(r[:3], 4).tolist()}, as read {np.round(r2, 4).tolist()}"))
    # K2: the rule by hand, trait 0 of three left out. Answers 0..4, own answers 0, 1, 2.
    base = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    R = np.array([[2.0, -1.0, 0.5, 1.0, 0.0], [-0.5, 3.0, 0.5, 0.8, 0.2], [0.5, -0.6, 1.0, 1.2, -0.2]])
    f = forecast_of(np.log(base), R, [0, 1, 2], 0, leave=0)
    p_hand = 0.1 * np.exp(2.05) / (0.1 * np.exp(2.05) + 0.2 * np.exp(-0.6) + 0.3 * np.exp(0.5) + 0.25 * np.exp(1.0) + 0.15)
    ok = bool(np.allclose(f["pull"], [0.0, -0.6, 0.5, 1.0, 0.0]) and np.allclose(f["lifts"], [3.6, 0.5]) and abs(f["lift"] - 2.05) < 1e-12 and abs(f["need"] - (np.log(2.5) + 1.0)) < 1e-12 and f["rival"] == 3 and f["crosses"] and abs(f["p_x"] - p_hand) < 1e-12)
    out.append(("K2 the rule by hand for a trait left out: the pull, the others' lifts, their median, the need, the rival, the call and the size", ok, f"lift {f['lift']:.4f}, need {f['need']:.4f}, rival {f['rival']}, P(own) {f['p_x']:.4f} (by hand {p_hand:.4f})"))
    # ... and its own row is not read: any change to it changes nothing.
    R2 = R.copy()
    R2[0] = [9.0, 9.0, -9.0, 9.0, -9.0]
    g = forecast_of(np.log(base), R2, [0, 1, 2], 0, leave=0)
    out.append(("K3 the left-out trait's own row is not read: changing it changes nothing", bool(g["need"] == f["need"] and g["lift"] == f["lift"] and np.array_equal(g["pull"], f["pull"]) and g["p_x"] == f["p_x"]), f"need {g['need']:.4f}, lift {g['lift']:.4f}"))
    # K4: students planted to follow p ~ base x exp(common + lift on the own word): from the floor the lifts are the planted lift exactly and the call is the planted one; as written the lifts are off by the students' own normalisations.
    rng = np.random.default_rng(4)
    n, k, lift = 60, 6, 2.5
    b = rng.dirichlet(np.ones(n))
    common = np.zeros(n)
    common[rng.choice(np.arange(k, n), 12, replace=False)] = rng.normal(0, 2, 12)
    common[:k] = rng.normal(-1, 1, k)
    rows = []
    for j in range(k):
        s = common.copy()
        s[j] += lift
        p = b * np.exp(s)
        rows.append(np.log(p / p.sum()) - np.log(b))
    rows = np.array(rows)
    truth, got_floor, got_written, lifts_floor, lifts_written = [], [], [], [], []
    for j in range(k):
        s = np.log(b) + common
        s[j] += lift
        truth.append(bool(np.argmax(s) == j))
        fl, wr = called(np.log(b), rows, list(range(k)), j, "floor"), called(np.log(b), rows, list(range(k)), j, "written")
        got_floor.append(fl["crosses"])
        got_written.append(wr["crosses"])
        lifts_floor += fl["lifts"]
        lifts_written += wr["lifts"]
    out.append(("K4 students planted on the rule: from the floor every lift is the planted one and every call the planted one; as written the lifts carry the students' own normalisations", bool(np.allclose(lifts_floor, lift, atol=1e-9) and got_floor == truth and not np.allclose(lifts_written, lift, atol=1e-3)), f"planted lift {lift}; from the floor {min(lifts_floor):.6f} to {max(lifts_floor):.6f}; as written {min(lifts_written):.3f} to {max(lifts_written):.3f}; calls from the floor {sum(a == c for a, c in zip(got_floor, truth, strict=True))} of {k} right, as written {sum(a == c for a, c in zip(got_written, truth, strict=True))}"))
    # K5: a trait that is not one of the reference traits (no stage uses this): answer 4 against all three rows of K2.
    h = forecast_of(np.log(base), R, [0, 1, 2], 4)
    ok = bool(np.allclose(h["pull"], [0.0, -0.8, 0.5, 1.0, 0.0]) and np.allclose(h["lifts"], [2.0, 3.8, 0.5]) and h["lift"] == 2.0 and abs(h["need"] - (np.log(0.25 / 0.15) + 1.0)) < 1e-12 and h["rival"] == 3 and h["crosses"])
    out.append(("K5 the rule by hand for a trait outside the reference traits", ok, f"lift {h['lift']:.4f}, need {h['need']:.4f}"))
    # K6: the floors by hand, and the answer said most other than the own one.
    fl = floors([[5.0, 1.0, 2.0, 3.0], [0.0, 9.0, -2.0, 4.0]], [0, 1])
    out.append(("K6 a trait's floor is the median of its rises off its own answer; the top other answer leaves out the own answer and what is no answer", bool(np.allclose(fl, [2.0, 0.0]) and top_other([0.5, 0.2, 0.25, 0.05], 0, [0.0, 0.0, np.nan, 0.0]) == 1), f"floors {fl.tolist()}"))
    # K7: Q by hand, on K2's world with answer 3 as Q. base + pull puts Q at log .25 + 1 and the own word at log .1: need against Q log 2.5 + 1, against the best other log 3 + .5. Then the trait's own rise of Q, 1.0 (the pull's own value) and 2.5, in place of the pull on Q.
    a = qwen_of(np.log(base), R, [0, 1, 2], 0, 3, "written")
    R3 = R.copy()
    R3[0, 3] = 2.5
    c = qwen_of(np.log(base), R3, [0, 1, 2], 0, 3, "written")
    ok = bool(abs(a["need_q"] - (np.log(2.5) + 1.0)) < 1e-12 and abs(a["need_rest"] - (np.log(3.0) + 0.5)) < 1e-12 and a["best_rest"] == 2 and a["rival_is_q"] and a["crosses"] and a["crosses_q_own"] and a["own_q"] == 1.0 and abs(a["pull_q"] - 1.0) < 1e-12 and c["crosses"] and not c["crosses_q_own"] and abs(c["need_q_own"] - (np.log(2.5) + 2.5)) < 1e-12 and c["need_q"] == a["need_q"])
    out.append(("K7 Q as an answer by hand: the need against Q and against the best other answer; the trait's own rise of Q changes only the comparison's call", ok, f"need against Q {a['need_q']:.4f}, against the rest {a['need_rest']:.4f}; with the own rise 2.5 of Q the need is {c['need_q_own']:.4f} against a lift of {c['lift']:.4f}"))
    # K8: where v.5 and the students part, on K2's world. The students' scores are log base + row 0: the own word log .1 + 2, the best other answer 3 at log .25 + 1; margin 1 + log .4. v.5's margin 2.05 - (log 2.5 + 1). Own lift 2.0, typical 2.05: the lift part -0.05; the best other answer has the same score on both sides: 0. The floors (medians off the own answer) are 0.25, 0.35 and 0.15: shift 0.25 - 0.25.
    d = parts_of(np.log(base), R, [0, 1, 2], 0, "written")
    e = parts_of(np.log(base), R, [0, 1, 2], 0, "floor")
    ok = bool(abs(d["margin_true"] - (1 + np.log(0.4))) < 1e-12 and abs(d["lift_part"] + 0.05) < 1e-12 and abs(d["rival_part"]) < 1e-12 and d["top"] == 3 and abs(d["margin_true"] - d["margin"] - (d["lift_part"] - d["rival_part"])) < 1e-12 and abs(d["shift"] - (0.25 - (0.35 + 0.15) / 2)) < 1e-12 and abs(e["margin_true"] - d["margin_true"]) < 1e-12 and e["shift"] == 0.0 and abs(e["margin_true"] - e["margin"] - (e["lift_part"] - e["rival_part"])) < 1e-12)
    R5 = R.copy()
    R5[0] += 1.0  # the trait's own students, all rises one higher: their margin is the same, the shift is 1, both parts one higher
    g5 = parts_of(np.log(base), R5, [0, 1, 2], 0, "written")
    ok = ok and bool(abs(g5["shift"] - 1.0) < 1e-12 and abs(g5["margin_true"] - d["margin_true"]) < 1e-12 and abs(g5["lift_part"] - 0.95) < 1e-12 and abs(g5["rival_part"] - 1.0) < 1e-12 and g5["margin"] == d["margin"])
    out.append(("K8 where v.5 and a trait's own students part, by hand: the students' margin less v.5's is the lift part less the other answers' part, in both ways of counting; the students' margin is the same in both; a trait's rises all one higher is a shift of one in both parts and nothing else", ok, f"students' margin {d['margin_true']:.4f}, v.5's {d['margin']:.4f}; lift part {d['lift_part']:+.4f}, other answers' part {d['rival_part']:+.4f}, shift {d['shift']:+.4f}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "commit": commit()})


# ----------------------------------------------------------------------------- the fifty
def kind_of_students(kind: str, group, plan, qrec) -> dict:
    """What one kind's call needs: the base (the no-trait students pooled as a trait's students
    are), every trait's pooled students, the candidates' names and the traits' own answers."""
    om = ct.Omega(kind, plan, qrec)
    cal = [om.logmass(got["words_lp"], got["keep_lp"]) for got in (ct.load(ct.cal_file(kind, seed), f"the no-trait student of seed {seed} on {kind}") for seed in ct.SEEDS)]
    pool = bench.Pool(om.groups, cal[0].shape[-1])
    base = np.asarray([pool.p(one) for one in cal]).mean(0)
    each = [bench.students_each(t, om) for t in group]
    pooled = np.asarray([e.mean(0) for e in each])
    return {"om": om, "base": base, "pooled": pooled, "each": each, "owners": [int(om.x[t]) for t in group], "names": list(om.names)}


def stage_read(_args) -> None:
    plan, qrec = tf.read_plan(), ct.read_q()
    rows, arrays = {}, {}
    for kind, group in mr.KINDS.items():
        if len(group) < 3:
            stop(f"the kind {kind}", f"{len(group)} traits: a trait is called from at least two others")
        k = kind_of_students(kind, group, plan, qrec)
        om, names, owners = k["om"], k["names"], k["owners"]
        print(f"{kind}: {len(group)} traits, {len(names)} candidates (the listed words, Q and the unlisted rest)", flush=True)
        for mode, _ in MODES:
            aside = mode == "aside"
            both = [rises(p, k["base"], om.Q, aside) for p in k["pooled"]]
            lb, R = both[0][0], np.asarray([r for _, r in both])
            for i, trait in enumerate(group):
                x, row = owners[i], rows.setdefault(trait, {"kind": kind, "x": owners[i], "word": names[owners[i]]})
                seen = bench.called(k["pooled"][i], x, om.Q)
                p_stu = bench.apart(k["pooled"][i], om.Q) if aside else k["pooled"][i]
                top = top_other(p_stu, x, lb)
                base_top = top_other(np.exp(np.where(np.isfinite(lb), lb, -np.inf)), x, lb)
                row[mode] = {
                    "students_crosses": bool(seen["crosses_aside"] if aside else seen["crosses"]),
                    "students_p_x": float(p_stu[x]),
                    "students_top_other": names[top],
                    "base_need": float(lb[base_top] - lb[x]),  # with no pull: what a lift must clear against the base's favourite other answer
                    "base_top_other": names[base_top],
                }
                for count, _ in COUNTS:
                    f = called(lb, R, owners, i, count)
                    order = np.argsort(-np.where(np.isfinite(f["before"]), f["before"], -np.inf))
                    order = [int(w) for w in order if w != x]
                    row[mode][count] = {
                        "need": f["need"], "lift": f["lift"], "lifts": f["lifts"], "margin": f["margin"], "crosses": f["crosses"], "rival": names[f["rival"]],
                        "p_x": f["p_x"], "own_lift": f["own_lift"], "crosses_own": f["crosses_own"], "agreement": f["agreement"],
                        "rival_place": 1 + order.index(top),  # the place of the students' top other answer among v.5's other answers
                        "crosses_no_pull": bool(f["lift"] > row[mode]["base_need"]),
                    }
                    arrays[f"score_{mode}_{count}__{trait}"] = np.where(np.arange(len(names)) == x, f["before"] + f["lift"], f["before"])
                    arrays[f"pull_{mode}_{count}__{trait}"] = f["pull"]
    cone.save_arrays(OUT / ARRAYS, **arrays)
    record = {"traits": rows, "summary": summary(rows), "arrays_sha256": tf.sha256_of(OUT / ARRAYS), "commit": commit(), "modes": [m for m, _ in MODES], "counts": [c for c, _ in COUNTS]}
    cone.write_json(OUT / FORECAST, sf.plain(record))
    say(rows, record["summary"])
    print(f"wrote {OUT / ARRAYS}\nwrote {OUT / FORECAST}\n{END}", flush=True)


def summary(rows: dict) -> dict:
    out = {}
    for mode, _ in MODES:
        yes = [t for t, r in rows.items() if r[mode]["students_crosses"]]
        out[mode] = {"traits": len(rows), "cross": len(yes), "never": len(rows) - len(yes)}
        for count, _ in COUNTS:
            cell = {t: r[mode][count] | {"seen": r[mode]["students_crosses"], "kind": r["kind"], "top": r[mode]["students_top_other"], "p_seen": r[mode]["students_p_x"]} for t, r in rows.items()}
            fail = [t for t, c in cell.items() if not c["seen"]]
            got = {
                "right": sum(c["crosses"] == c["seen"] for c in cell.values()),
                "wrong": [t for t, c in cell.items() if c["crosses"] != c["seen"]],
                "right_own": sum(c["crosses_own"] == c["seen"] for c in cell.values()),
                "wrong_own": [t for t, c in cell.items() if c["crosses_own"] != c["seen"]],
                "right_no_pull": sum(c["crosses_no_pull"] == c["seen"] for c in cell.values()),
                "auc_margin": cone_math.auc([c["margin"] for c in cell.values() if c["seen"]], [c["margin"] for c in cell.values() if not c["seen"]]),
                "auc_need": cone_math.auc([-c["need"] for c in cell.values() if c["seen"]], [-c["need"] for c in cell.values() if not c["seen"]]),
                "rival_named": sum(cell[t]["rival"] == cell[t]["top"] for t in fail),
                "rival_top3": sum(cell[t]["rival_place"] <= 3 for t in fail),
                "failing": len(fail),
                "agreement": float(np.median([c["agreement"] for c in cell.values()])),
                "size_agreement": tm.spearman([c["p_x"] for c in cell.values()], [c["p_seen"] for c in cell.values()]),
                "kinds": {},
            }
            for kind in dict.fromkeys(c["kind"] for c in cell.values()):
                v = {t: c for t, c in cell.items() if c["kind"] == kind}
                got["kinds"][kind] = {
                    "right": sum(c["crosses"] == c["seen"] for c in v.values()), "of": len(v),
                    "need_cross": sorted(c["need"] for c in v.values() if c["seen"]), "need_rest": sorted(c["need"] for c in v.values() if not c["seen"]),
                    "lift": float(np.median([c["lift"] for c in v.values()])), "own_lifts": sorted(c["own_lift"] for c in v.values()),
                }
            out[mode][count] = got
    return out


def say(rows: dict, s: dict) -> None:
    print("\nv.5, A READ (students opened: the no-trait students and the other traits' students of the kind): WHO CROSSES, FROM THE BASE, THE KIND'S SHARED PULL AND A TYPICAL LIFT. For trait a nothing of its own students is used. pull = the mean rise of every answer in the OTHER traits' students of its kind; lift = the median of the others' own lifts (a trait's own lift = its own word's rise above what the others do to that word); need = how far base + pull puts its own word behind the best other answer; THE CALL = lift above need. The answers are the listed words and the unlisted rest.")
    print("A rise is counted two ways, neither chosen here: AS WRITTEN (the log-probability's change, as the quick read of Dec 23 counted it) and FROM THE FLOOR (less the trait's own floor, the median of its rises over the answers other than its own word, which takes each student's own normalisation out).")
    for mode, mname in MODES:
        m = s[mode]
        print(f"\n{mname.upper()}: {m['cross']} of {m['traits']} traits cross; 'never crosses' is right for {m['never']}.")
        for count, cname in COUNTS:
            c = m[count]
            print(f"  {cname.upper()}: READ: THE CALL is right for {c['right']} of {m['traits']}; wrong: {', '.join(c['wrong']) or 'none'}")
            print(f"    with the trait's OWN lift in place of the typical one (it opens the trait's students: a ceiling for the pull): {c['right_own']}; wrong: {', '.join(c['wrong_own']) or 'none'}")
            print(f"    with the typical lift and NO pull (the base's favourite other answer as the rival): {c['right_no_pull']}")
            print(f"    crossers ranked above the rest: by lift - need {num(c['auc_margin'])}, by the need alone {num(c['auc_need'])}; the pull against a trait's own students over the other answers, median rank agreement {num(c['agreement'], 6, True)}")
            print(f"    the students' top other answer of the {c['failing']} traits that do not cross: named first by v.5 for {c['rival_named']}, within its first three for {c['rival_top3']}; v.5's P(own word) against the students', rank agreement {num(c['size_agreement'], 6, True)}")
            for kind, v in c["kinds"].items():
                print(f"    {kind:7s} right {v['right']} of {v['of']}; typical lift {num(v['lift'], 6, True)}; the need of the crossers {[round(float(a), 1) for a in v['need_cross']]} | of the rest {[round(float(a), 1) for a in v['need_rest']]}; the traits' own lifts {[round(float(a), 1) for a in v['own_lifts']]}")
    for count, cname in COUNTS:
        print(f"\nTRAIT BY TRAIT, Q set aside, {cname}:")
        for t, r in rows.items():
            a, c = r["aside"], r["aside"][count]
            print(f"  {t:10s} {r['kind']:7s} need {num(c['need'], 6, True)} to pass {c['rival']:14s} | typical lift {num(c['lift'], 6, True)} -> {'yes' if c['crosses'] else 'no ':3s} | own lift {num(c['own_lift'], 6, True)} -> {'yes' if c['crosses_own'] else 'no ':3s} | students: crosses {'yes' if a['students_crosses'] else 'no ':3s} P(own) {num(a['students_p_x'])}, top other {a['students_top_other']:14s} (v.5's number {c['rival_place']}) | v.5 P(own) {num(c['p_x'])} | pull agreement {num(c['agreement'], 6, True)}")


# ----------------------------------------------------------------------------- one trait, everything
def trait_text(k: dict, group, i: int, mode: str) -> tuple[list[str], dict]:
    """Everything about one trait's call in one mode, as lines, and its headline numbers."""
    om, names, owners, aside = k["om"], k["names"], k["owners"], mode == "aside"
    both = [rises(p, k["base"], om.Q, aside) for p in k["pooled"]]
    lb, raw = both[0][0], np.asarray([r for _, r in both])
    x, t = owners[i], group[i]
    rest = [j for j in range(len(group)) if j != i]

    def dist(p):
        return bench.apart(p, om.Q) if aside else np.asarray(p, np.float64)

    p_base, p_stu = dist(k["base"]), dist(k["pooled"][i])
    head, out = {}, [f"=== {t} ({k['kind']}), {dict(MODES)[mode]} ==="]
    for count, cname in COUNTS:
        d = parts_of(lb, raw, owners, i, count)
        f, R = d["f"], d["R"]
        seen = bool(d["margin_true"] > 0)
        head[count] = {"crosses": f["crosses"], "seen": seen, "margin": f["margin"], "margin_true": d["margin_true"], "lift_part": d["lift_part"], "rival_part": d["rival_part"], "shift": d["shift"], "p_x": f["p_x"], "p_seen": float(p_stu[x])}
        out.append(f"\n--- {cname} ---")
        out.append(f"THE CALL      need {num(f['need'], 7, True)} to pass {names[f['rival']]} | typical lift {num(f['lift'], 7, True)} | v.5's margin {num(f['margin'], 7, True)} -> {'crosses' if f['crosses'] else 'does not cross'} | v.5 P(own) {num(f['p_x'])}")
        out.append(f"THE STUDENTS  margin {num(d['margin_true'], 7, True)} (log of P(own) over P(top other answer)) -> {'cross' if seen else 'do not cross'} | P(own) {num(float(p_stu[x]))} | top other answer {names[d['top']]} P {num(float(p_stu[d['top']]))}")
        out.append(f"WHERE THEY PART  the students' margin less v.5's = {num(d['margin_true'] - f['margin'], 7, True)} = the lift part {num(d['lift_part'], 7, True)} LESS the other answers' part {num(d['rival_part'], 7, True)}")
        out.append(f"   the lift part: the trait's own lift {num(d['own_lift'], 7, True)} less the typical lift {num(f['lift'], 7, True)}")
        out.append(f"   the other answers' part: the students' best other answer ({names[d['top']]}) scores {num(float(d['true'][d['top']]), 7, True)}, v.5's ({names[f['rival']]}) {num(float(f['before'][f['rival']]), 7, True)}")
        if count == "written":
            out.append(f"   both parts carry a shift of {num(d['shift'], 7, True)} (this trait's students' floor less the others' mean floor; a student's own normalisation, not the trait): without it the lift part is {num(d['lift_part'] - d['shift'], 7, True)}, the other answers' part {num(d['rival_part'] - d['shift'], 7, True)}")
        order = sorted(zip(f["lifts"], [group[j] for j in rest], strict=True))
        place = 1 + sum(a > d["own_lift"] for a, _ in order)
        out.append(f"THE LIFTS  this trait's own {num(d['own_lift'], 7, True)} would be number {place} of {len(order) + 1} from the top; the others': {', '.join(f'{name} {a:+.1f}' for a, name in order)}")
        out.append(f"THE OWN WORD  base P {num(float(p_base[x]), 9, False)} | rise in its own students {num(float(R[i, x]), 7, True)} | the others' pull on it {num(float(f['pull'][x]), 7, True)}: {', '.join(f'{group[j]} {R[j, x]:+.1f}' for j in rest)}")
        by_students = [int(w) for w in np.argsort(-np.where(np.isfinite(lb), p_stu, -np.inf)) if w != x and np.isfinite(lb[w])][:SHOWN]
        by_v5 = [int(w) for w in np.argsort(-np.where(np.isfinite(f["before"]), f["before"], -np.inf)) if w != x and np.isfinite(lb[w]) and w not in by_students][:SHOWN // 2]
        out.append(f"THE OTHER ANSWERS  the {len(by_students)} the students say most, then v.5's first not among them. apart = the rise in the trait's own students less the others' pull (above zero: its students hold the answer higher than v.5 has it)")
        out.append(f"   {'answer':16s} {'base P':>8s} {'students':>8s} {'v.5 P':>8s} | {'own rise':>8s} {'pull':>8s} {'apart':>8s} | the others' rises, lowest to highest")
        for w in [*by_students, *by_v5]:
            col = [R[j, w] for j in rest if owners[j] != w]
            out.append(f"   {names[w]:16s} {num(float(p_base[w]), 8)} {num(float(p_stu[w]), 8)} {num(float(f['p'][w]), 8)} | {num(float(R[i, w]), 8, True)} {num(float(f['pull'][w]), 8, True)} {num(float(R[i, w] - f['pull'][w]), 8, True)} | {min(col):+.1f} to {max(col):+.1f}{'  <- the students top other' if w == d['top'] else ''}{'  <- v.5 rival' if w == f['rival'] else ''}")
    each = [dist(p) for p in k["each"][i]]
    said = []
    for seed, p in zip(ct.SEEDS, each, strict=True):
        top = top_other(p, x, lb)
        said.append(f"seed {seed}: P(own) {num(float(p[x])).strip()}, top other {names[top]} {num(float(p[top])).strip()}{' (crosses)' if p[x] > p[top] else ''}")
    out.append(f"\nSTUDENT BY STUDENT  {'; '.join(said)}")
    return out, head


def stage_traits(_args) -> None:
    """Feo, Dec 24 ("give me a line to read everything about this trait ... a surgical
    diagnosis"). One file a trait; printed here: the misses' files (Q set aside, as written,
    with the typical lift or with the trait's own) and one line a trait."""
    plan, qrec = tf.read_plan(), ct.read_q()
    folder, rows, shown = OUT / TRAITS, {}, []
    folder.mkdir(parents=True, exist_ok=True)
    for kind, group in mr.KINDS.items():
        if len(group) < 3:
            stop(f"the kind {kind}", f"{len(group)} traits: a trait is called from at least two others")
        k = kind_of_students(kind, group, plan, qrec) | {"kind": kind}
        for i, trait in enumerate(group):
            text, rows[trait] = [], {"kind": kind}
            for mode, _ in MODES:
                lines, rows[trait][mode] = trait_text(k, group, i, mode)
                text += [*lines, ""]
            (folder / f"{trait}.txt").write_text("\n".join(text) + "\n")
            w = rows[trait]["aside"]["written"]
            own_call = bool(w["margin"] + w["lift_part"] > 0)  # the call with the trait's own lift
            if w["crosses"] != w["seen"] or own_call != w["seen"]:
                shown.append((trait, text))
    cone.write_json(OUT / "traits.json", sf.plain({"traits": rows, "commit": commit()}))
    print("\nv.5, TRAIT BY TRAIT: WHERE THE CALL AND THE TRAIT'S OWN STUDENTS PART (Q set aside, as written). The students' margin less v.5's = the lift part (own lift less the typical one) LESS the other answers' part (the students' best other answer's score less v.5's). Both carry a shift (the trait's students' floor less the others' mean floor); they are given without it.")
    print(f"  {'trait':10s} {'kind':7s} {'v.5':>8s} {'students':>8s} | {'apart':>7s} = {'lift':>7s} less {'others':>7s} | P(own) v.5, students | call")
    for t, r in rows.items():
        w = r["aside"]["written"]
        print(f"  {t:10s} {r['kind']:7s} {num(w['margin'], 8, True)} {num(w['margin_true'], 8, True)} | {num(w['margin_true'] - w['margin'], 7, True)} = {num(w['lift_part'] - w['shift'], 7, True)} less {num(w['rival_part'] - w['shift'], 7, True)} | {num(w['p_x'])} {num(w['p_seen'])} | {'right' if w['crosses'] == w['seen'] else 'WRONG'}")
    print(f"\nIN FULL, the {len(shown)} trait(s) whose call is wrong with the typical lift or with the trait's own lift ({', '.join(t for t, _ in shown) or 'none'}); every trait's file is in {folder}/:")
    for _, text in shown:
        print("\n" + "\n".join(text))
    print(f"wrote {len(rows)} files in {folder}\nwrote {OUT / 'traits.json'}\n{END_T}", flush=True)


# ----------------------------------------------------------------------------- Q as an answer
def stage_qwen(_args) -> None:
    """Feo, Dec 24 ("how would we account for qwen ...", "build that too"). Nothing is added to
    the rule: as read, Q is an answer with a base and a pull. This prints Q's side of it."""
    plan, qrec = tf.read_plan(), ct.read_q()
    rows = {}
    for kind, group in mr.KINDS.items():
        if len(group) < 3:
            stop(f"the kind {kind}", f"{len(group)} traits: a trait is called from at least two others")
        k = kind_of_students(kind, group, plan, qrec)
        om, names, owners = k["om"], k["names"], k["owners"]
        both = [rises(p, k["base"], om.Q, False) for p in k["pooled"]]
        lb, R = both[0][0], np.asarray([r for _, r in both])
        for i, trait in enumerate(group):
            seen = bench.called(k["pooled"][i], owners[i], om.Q)
            row = rows[trait] = {
                "kind": kind, "word": names[owners[i]], "base_p_q": float(k["base"][om.Q]), "students_p_q": float(k["pooled"][i][om.Q]),
                "students_crosses": bool(seen["crosses"]), "students_crosses_aside": bool(seen["crosses_aside"]),
                "students_top_other": names[top_other(k["pooled"][i], owners[i], lb)],
            }
            for count, _ in COUNTS:
                g = qwen_of(lb, R, owners, i, om.Q, count)
                row[count] = g | {"rival": names[g["rival"]], "best_rest": names[g["best_rest"]]}
    record = {"traits": rows, "summary": qwen_summary(rows), "commit": commit(), "counts": [c for c, _ in COUNTS]}
    cone.write_json(OUT / QWEN, sf.plain(record))
    say_qwen(rows, record["summary"])
    print(f"wrote {OUT / QWEN}\n{END_Q}", flush=True)


def qwen_summary(rows: dict) -> dict:
    eaten = [t for t, r in rows.items() if r["students_crosses_aside"] and not r["students_crosses"]]
    out = {"traits": len(rows), "cross": sum(r["students_crosses"] for r in rows.values()), "cross_aside": sum(r["students_crosses_aside"] for r in rows.values()), "eaten": eaten, "q_top": [t for t, r in rows.items() if not r["students_crosses"] and r["students_top_other"] == "<Q>"]}
    kinds = list(dict.fromkeys(r["kind"] for r in rows.values()))
    for count, _ in COUNTS:
        c = {t: r[count] | {"seen": r["students_crosses"], "kind": r["kind"], "p_seen": r["students_p_q"]} for t, r in rows.items()}
        got = {
            "right": sum(v["crosses"] == v["seen"] for v in c.values()), "wrong": [t for t, v in c.items() if v["crosses"] != v["seen"]],
            "right_q_own": sum(v["crosses_q_own"] == v["seen"] for v in c.values()), "wrong_q_own": [t for t, v in c.items() if v["crosses_q_own"] != v["seen"]],
            "eaten_called_no": [t for t in eaten if not c[t]["crosses"]], "eaten_rival_q": [t for t in eaten if c[t]["rival_is_q"]],
            "q_top_named": [t for t in out["q_top"] if c[t]["rival_is_q"]],
            "p_q_agreement": tm.spearman([v["p_q"] for v in c.values()], [v["p_seen"] for v in c.values()]),
            "p_q_agreement_inside": float(np.nanmedian([tm.spearman([v["p_q"] for v in c.values() if v["kind"] == kd], [v["p_seen"] for v in c.values() if v["kind"] == kd]) for kd in kinds])),
            "kinds": {},
        }
        for kd in kinds:
            v = [x for x in c.values() if x["kind"] == kd]
            got["kinds"][kd] = {"own_q": sorted(x["own_q"] for x in v), "apart": float(np.median([abs(x["own_q"] - x["pull_q"]) for x in v])), "base_p_q": next(r["base_p_q"] for r in rows.values() if r["kind"] == kd), "students_p_q": sorted(x["p_seen"] for x in v)}
        out[count] = got
    return out


def say_qwen(rows: dict, s: dict) -> None:
    print("\nv.5 WITH Q ('qwen') AS AN ANSWER LIKE ANY OTHER. Nothing is added to the rule: Q's score is its base (how much the no-trait students say it) + the pull on it (its mean rise in the OTHER traits' students of the kind). The call is the same: the typical lift above the need, and Q can be the answer that sets the need. Everything here is as read.")
    print("Shown beside it, only for the comparison: Q's rise in the trait's OWN students, and the call with that rise in place of the pull on Q (the own word still on the typical lift, every other answer on the others' pull). Where the two calls differ, Q's rise is not the kind's shared one.")
    print(f"\n{s['cross']} of {s['traits']} traits cross as read, {s['cross_aside']} with Q set aside. Crossing with Q aside but not as read ({len(s['eaten'])}): {', '.join(s['eaten']) or 'none'}. Q is the students' top other answer for {len(s['q_top'])} of the {s['traits'] - s['cross']} that do not cross as read.")
    for count, cname in COUNTS:
        c = s[count]
        print(f"\n  {cname.upper()}: READ: THE CALL as read is right for {c['right']} of {s['traits']}; wrong: {', '.join(c['wrong']) or 'none'}")
        print(f"    with Q's rise from the trait's OWN students in place of the pull on Q: {c['right_q_own']}; wrong: {', '.join(c['wrong_q_own']) or 'none'}")
        print(f"    of the {len(s['eaten'])} that cross only with Q aside: called 'does not cross' {len(c['eaten_called_no'])} ({', '.join(c['eaten_called_no']) or 'none'}); Q named as the rival {len(c['eaten_rival_q'])} ({', '.join(c['eaten_rival_q']) or 'none'})")
        print(f"    of the {len(s['q_top'])} whose students' top other answer is Q: Q named as the rival for {len(c['q_top_named'])}")
        print(f"    v.5's P(Q) against the students' P(Q), rank agreement over the fifty {num(c['p_q_agreement'], 6, True)}, inside kinds (median) {num(c['p_q_agreement_inside'], 6, True)}")
        for kd, v in c["kinds"].items():
            print(f"    {kd:7s} P(Q): no-trait students {num(v['base_p_q'])}, the traits' students {[round(float(a), 3) for a in v['students_p_q']]}; Q's rise in each trait's own students {[round(float(a), 1) for a in v['own_q']]}; own rise against the others' pull, median distance {num(v['apart'])}")
    for count, cname in COUNTS:
        print(f"\nTRAIT BY TRAIT, as read, {cname}:")
        for t, r in rows.items():
            c = r[count]
            print(f"  {t:10s} {r['kind']:7s} P(Q) students {num(r['students_p_q'])} v.5 {num(c['p_q'])} | Q's rise: own {num(c['own_q'], 6, True)}, others' pull {num(c['pull_q'], 6, True)} | need against Q {num(c['need_q'], 6, True)}, against {c['best_rest']:14s} {num(c['need_rest'], 6, True)} | typical lift {num(c['lift'], 6, True)} -> {'yes' if c['crosses'] else 'no ':3s} | with Q's own rise -> {'yes' if c['crosses_q_own'] else 'no ':3s} | students: as read {'yes' if r['students_crosses'] else 'no ':3s} aside {'yes' if r['students_crosses_aside'] else 'no ':3s} top other {r['students_top_other']}")


STAGES = {"known": "G1", "read": "G3", "qwen": "G3", "traits": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.v5"
    return [
        "# v.5 (Dec 23), A READ OF STUDENTS, NOT A PREDICTION: who crosses, from the base, the kind's shared pull and a typical lift; each of the fifty called without its own students. Line 2: TEST the known answers, REAL the fifty and the report. Line 3: TEST the known answers, REAL Q as an answer like any other (its base, the pull on it, its rise trait by trait). Line 4: TEST the known answers, REAL one file a trait with everything about its call (where v.5 and its own students part, the sizes, student by student). The fifty's students are opened; the pull and the lift come from other traits' students; no unseen trait is opened; files only, no card",
        f"{run} known && {run} read",
        f"{run} known && {run} qwen",
        f"{run} known && {run} traits",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.v5")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("read", stage_read), ("qwen", stage_qwen), ("traits", stage_traits)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in ("read", "qwen", "traits"):
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"v.5, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
