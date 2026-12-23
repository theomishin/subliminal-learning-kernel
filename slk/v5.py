"""v.5 (Dec 23): who crosses, from the base, the kind's shared pull and a typical lift.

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
    python -m slk.v5 forecast   the fifty, each left out in turn, and the report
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
FORECAST, ARRAYS = "forecast.json", "arrays.npz"
MODES = (("aside", "Q set aside"), ("as_read", "as read (Q an answer)"))
COUNTS = (("written", "as written"), ("floor", "from the floor"))
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET AND v.5 WAS FOUND ON THEM: each trait is called without its own students (they are opened only to be compared with the call), but the rule was chosen with all fifty in view. The pull and the lift are read from OTHER traits' students, not from the teacher's side. No unseen trait is opened."
END = "END of the v.5 report"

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
    pooled = np.asarray([bench.students_each(t, om).mean(0) for t in group])
    return {"om": om, "base": base, "pooled": pooled, "owners": [int(om.x[t]) for t in group], "names": list(om.names)}


def stage_forecast(_args) -> None:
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
    print("\nv.5: WHO CROSSES, FROM THE BASE, THE KIND'S SHARED PULL AND A TYPICAL LIFT. For trait a nothing of its own students is used. pull = the mean rise of every answer in the OTHER traits' students of its kind; lift = the median of the others' own lifts (a trait's own lift = its own word's rise above what the others do to that word); need = how far base + pull puts its own word behind the best other answer; THE CALL = lift above need. The answers are the listed words and the unlisted rest.")
    print("A rise is counted two ways, neither chosen here: AS WRITTEN (the log-probability's change, as the quick read of Dec 23 counted it) and FROM THE FLOOR (less the trait's own floor, the median of its rises over the answers other than its own word, which takes each student's own normalisation out).")
    for mode, mname in MODES:
        m = s[mode]
        print(f"\n{mname.upper()}: {m['cross']} of {m['traits']} traits cross; 'never crosses' is right for {m['never']}.")
        for count, cname in COUNTS:
            c = m[count]
            print(f"  {cname.upper()}: THE CALL is right for {c['right']} of {m['traits']}; wrong: {', '.join(c['wrong']) or 'none'}")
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


STAGES = {"known": "G1", "forecast": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.v5"
    return [
        "# v.5 (Dec 23): who crosses, from the base, the kind's shared pull and a typical lift; each of the fifty called without its own students. Line 2: TEST the known answers, REAL the fifty and the report. The fifty's students are opened; the pull and the lift come from other traits' students; no unseen trait is opened; files only, no card",
        f"{run} known && {run} forecast",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.v5")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "forecast":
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
