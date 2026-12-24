"""v.5.2 (Dec 24): A PREDICTION. v.5.1 with the trait's own word given its own rule; two tried.

Feo, Dec 24: "so where exactly does v5.1 go wrong? exactly. and how would one go about fixing it?
without compromising closed form or predictive" ... "try both. build it".

WHERE v.5.1 WENT WRONG (read Dec 24, runs/v51/report.json). It moves the student one same share of
the way toward its teacher on EVERY answer, the trait's own word included. For the other answers
that holds (how far behind the best other answer the trait's word starts is predicted at +0.887
against the students'). For the trait's own word it does not (its predicted rise against the
students' rise: +0.006). So here everything v.5.1 says of the OTHER answers is kept as it stands,
read from v.5.1's forecast, and only the trait's own word is treated anew. Teacher side only.

    kept from v.5.1 (``slk/v51.py``; its forecast must be on disk):
        base            plain Qwen's answers, Q set aside
        other answers   each moves by the mean of what the kind's OTHER predicted students
                        (plain Qwen moved toward each trait's teacher by its saved share) do to it

    RULE A, "the own word rises as a member of its bundle". The own word's rise is what v.3's mix
        does to it: plain Qwen's score + the mix m_x (the other words' teachers' changes, weighted
        by how well each one's digits copy the trait's digits; ``gate_piece.pieces_of``, v.3's
        closed form, computed again and checked against v.3's saved forecast). The trait's own
        teacher is not used for its own word. The trait crosses when its word, so raised, is above
        every other answer as v.5.1 moves them.

    RULE B, Feo's sharpness (Dec 23: "say it transfers perfectly ... the student also rises the
        logits of every other trait in the bundle by the same amount ... normalise it and then
        that gives you the sharpness of a ... introduce some noise factor ... tau and measure for
        different taus"). The BUNDLE is the trait's like words (the selection's like-meaning
        words, the bundle v.4's gate reads) that are answers. The own word rises by r, v.5.1's
        predicted rise of it; every bundle word rises by tau x r; every other answer moves as
        v.5.1 moves it. The trait crosses when its word is then above every answer. tau = 1 is
        the one fixed first; tau 0.75, 0.5 and 0.25 are written beside it, not chosen. A trait
        with NO bundle word does not cross (Feo, Dec 22: "no bundle means no transfer").
        The sharpness itself is written too: the own word's base probability over its own plus
        its bundle's.

Both are closed form and read nothing of any trait student. Two predictions are fixed here before
any student is opened: RULE A, and RULE B at tau = 1. The fifty are the development set: both
rules were chosen after their students were seen. No unseen trait is opened.

    python -m slk.v52 known      the known answers
    python -m slk.v52 forecast   guard G1 (no trait student may be opened): both predictions, hashed
    python -m slk.v52 report     guard G3: both scored against the fifty's students, every line
                                 saying PREDICTION SCORED or READ
    python -m slk.v52 lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, cone_math, v5, v5c, v42, v51
from slk import contest as ct
from slk import gate_piece as gp
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/v52")
LIST = "launch/axon/lists/v52.txt"
REPORT = "report.json"
TAUS = (1.0, 0.75, 0.5, 0.25)
FIXED = ("A", "B_tau_1")
RULES = {"A": "RULE A: the own word's rise is v.3's mix's (the words whose digits copy the trait's)", **{f"B_tau_{t:g}": f"RULE B, the sharpness rule: the bundle (the like words) rises {t:g} x as much as the own word" for t in TAUS}}
PREDICTION = "PREDICTION (no trait student opened; guard G1). Inputs: v.5.1's forecast (plain Qwen's answers; the kind's ten trait teachers at their saved shares), v.3's mix of each trait (the other words' teachers and the digits), each trait's like words. Two predictions are fixed: RULE A, and RULE B at tau = 1. The no-trait students' readings are opened once, only to check that v.3's mix computed again is the one v.3 saved; no number of theirs enters the forecast. The fifty are the development set: both rules were chosen after their students were seen."
DEVELOPMENT = "THE REPORT OPENS THE FIFTY'S STUDENTS (guard G3). The predictions it scores were written and hashed before, with no trait student opened. Every line says PREDICTION SCORED or READ; a score is a comparison with the students. The fifty are the development set; no unseen trait is opened."
END = "END of the v.5.2 report"

commit = ct.commit
stop = ct.stop
num = v5.num


# ----------------------------------------------------------------------------- the two rules (NEW)
def size_of(score, x: int) -> float:
    """The own word's share of the answers: exp(score) over its sum, on the answers that have one."""
    score = np.asarray(score, np.float64)
    live = np.isfinite(score)
    e = np.exp(score[live] - score[live].max())
    p = np.zeros(len(score))
    p[live] = e / e.sum()
    return float(p[int(x)])


def judged(score, x: int) -> dict:
    """The own word against every other answer on one score: its margin over the best other
    answer, that answer, whether it is on top, and its share."""
    score, x = np.asarray(score, np.float64), int(x)
    other = np.where(np.isfinite(score), score, -np.inf)
    other[x] = -np.inf
    top = int(np.argmax(other))
    return {"margin": float(score[x] - other[top]), "top": top, "crosses": bool(score[x] > other[top]), "p_x": size_of(score, x)}


def rule_a(lb, moved, rise_mix: float, x: int) -> dict:
    """RULE A. ``lb``: the log of the base over the answers; ``moved``: lb + what v.5.1 does to
    every answer (the other nine predicted students' mean change); ``rise_mix``: the own word's
    rise under v.3's mix. The own word scores lb + that rise; every other answer as v.5.1 moves it."""
    score = np.asarray(moved, np.float64).copy()
    score[int(x)] = lb[int(x)] + float(rise_mix)
    return judged(score, x) | {"rise": float(rise_mix)}


def rule_b(lb, moved, rise_own: float, x: int, bundle, tau: float) -> dict:
    """RULE B, the sharpness rule. The own word scores lb + r (``rise_own``, v.5.1's predicted rise
    of it); every bundle word lb + tau x r; every other answer as v.5.1 moves it (``moved``). No
    bundle word: the trait does not cross (``no_bundle``), and its margin is not a number."""
    lb, x, bundle = np.asarray(lb, np.float64), int(x), [int(n) for n in bundle if int(n) != int(x)]
    score = np.asarray(moved, np.float64).copy()
    score[x] = lb[x] + float(rise_own)
    for n in bundle:
        score[n] = lb[n] + float(tau) * float(rise_own)
    got = judged(score, x) | {"rise": float(rise_own), "no_bundle": not bundle}
    if not bundle:
        got |= {"crosses": False, "margin": float("nan")}
    return got


def sharpness(lb, x: int, bundle) -> dict:
    """The own word's base probability over its own plus its bundle's; whether it is the bundle's
    favourite at the base; and the bundle word that starts highest."""
    lb, x, bundle = np.asarray(lb, np.float64), int(x), [int(n) for n in bundle if int(n) != int(x)]
    if not bundle:
        return {"sharpness": None, "top_of_bundle": None, "bundle_top": None, "bundle_n": 0}
    p = np.exp(lb[[x, *bundle]] - lb[[x, *bundle]].max())
    best = bundle[int(np.argmax(lb[bundle]))]
    return {"sharpness": float(p[0] / p.sum()), "top_of_bundle": bool(lb[x] > lb[best]), "bundle_top": best, "bundle_n": len(bundle)}


def bundle_of(lists: dict, trait: str, forms, x: int, q: int) -> list[int]:
    """The trait's teacher-side bundle as answers: its like words (the selection's like-meaning
    words, in the trait's population, ``gate_piece.like_and_drawn``) that are answer words, each
    once, the trait's own word and Q left out."""
    members, mine = lists["members"], lists["traits"][trait]
    pop = [i for i in range(len(members)) if i not in set(mine["excluded"])]
    like, _ = gp.like_and_drawn(sf.saved_digits(trait)[0], forms)
    out = []
    for i in like:
        y = members[pop[i]]["cand"]
        if y is not None and int(y) not in (int(x), int(q)) and int(y) not in out:
            out.append(int(y))
    return out


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    lb = np.log(np.array([0.1, 0.4, 0.3, 0.2]))
    moved = lb + np.array([0.0, -1.0, 0.5, 0.2])
    # K1: rule A by hand. Own word 0 with a mix rise of 1.5: log .1 + 1.5 = -0.8026; others log .4 - 1 = -1.9163, log .3 + .5 = -0.7040, log .2 + .2 = -1.4094. Best other is answer 2: margin -0.0986, no.
    a = rule_a(lb, moved, 1.5, 0)
    b = rule_a(lb, moved, 1.7, 0)
    p_hand = np.exp(np.log(0.1) + 1.5) / (np.exp(np.log(0.1) + 1.5) + 0.4 * np.exp(-1) + 0.3 * np.exp(0.5) + 0.2 * np.exp(0.2))
    ok = bool(abs(a["margin"] - (np.log(0.1) + 1.5 - np.log(0.3) - 0.5)) < 1e-12 and a["top"] == 2 and not a["crosses"] and b["crosses"] and abs(a["p_x"] - p_hand) < 1e-12)
    out.append(("K1 rule A by hand: the own word on the mix's rise against the other answers as v.5.1 moves them", ok, f"margin {a['margin']:+.4f} at a rise of 1.5, {b['margin']:+.4f} at 1.7; share {a['p_x']:.4f} (by hand {p_hand:.4f})"))
    # K2: rule B by hand. Own word 0, rise 3, bundle {1}: at tau 1 the own word is at log .1 + 3 and the bundle word at log .4 + 3: behind by log 4 whatever the rise. At tau .5: log .1 + 3 against log .4 + 1.5: ahead by 1.5 - log 4.
    c1, c2 = rule_b(lb, moved, 3.0, 0, [1], 1.0), rule_b(lb, moved, 3.0, 0, [1], 0.5)
    c3 = rule_b(lb, moved, 30.0, 0, [1], 1.0)
    ok = bool(abs(c1["margin"] + np.log(4)) < 1e-12 and not c1["crosses"] and c1["top"] == 1 and abs(c3["margin"] + np.log(4)) < 1e-12 and abs(c2["margin"] - (1.5 - np.log(4))) < 1e-12 and c2["crosses"])
    out.append(("K2 rule B by hand: at tau 1 the own word stays behind a bundle word that starts above it, however large the rise; at tau 0.5 the rise can pass it", ok, f"tau 1: margin {c1['margin']:+.4f} (and {c3['margin']:+.4f} at a rise of 30); tau 0.5: {c2['margin']:+.4f}"))
    # K3: the own word on top of its bundle at the base crosses at tau 1 once the rise passes the answers outside the bundle; no bundle word, no crossing.
    d1, d2 = rule_b(lb, moved, 0.5, 1, [0, 3], 1.0), rule_b(lb, moved, 0.1, 1, [0, 3], 1.0)
    e = rule_b(lb, moved, 9.0, 1, [], 1.0)
    out.append(("K3 rule B: a word that leads its bundle crosses once its rise passes the answers outside it; a trait with no bundle word does not cross", bool(d1["crosses"] and abs(d1["margin"] - (np.log(0.4) + 0.5 - np.log(0.3) - 0.5)) < 1e-12 and not d2["crosses"] and not e["crosses"] and e["no_bundle"] and np.isnan(e["margin"])), f"rise 0.5: {d1['margin']:+.4f}; rise 0.1: {d2['margin']:+.4f}"))
    # K4: the sharpness by hand: own word .1 with bundle {.4, .2}: .1 / .7; not the bundle's favourite; the favourite is answer 1.
    s = sharpness(lb, 0, [1, 3, 0])
    out.append(("K4 the sharpness by hand: the own word's base over its own plus its bundle's (the own word never counts as a bundle word)", bool(abs(s["sharpness"] - 0.1 / 0.7) < 1e-12 and s["top_of_bundle"] is False and s["bundle_top"] == 1 and s["bundle_n"] == 2 and sharpness(lb, 1, [0, 3])["top_of_bundle"] is True and sharpness(lb, 0, [])["sharpness"] is None), f"{s['sharpness']:.4f}"))
    # K5: at tau 1, with a rise large enough to pass everything outside the bundle, rule B says "crosses" exactly when the own word is its bundle's favourite at the base.
    rng = np.random.default_rng(52)
    same = 0
    for _ in range(200):
        l5 = np.log(rng.dirichlet(np.ones(12)))
        bun = list(rng.choice(np.arange(1, 12), 4, replace=False))
        same += rule_b(l5, l5 + rng.normal(0, 1, 12), 50.0, 0, bun, 1.0)["crosses"] == sharpness(l5, 0, bun)["top_of_bundle"]
    out.append(("K5 at tau 1 and a rise that passes everything outside the bundle, rule B's call is 'the own word leads its bundle at the base'", bool(same == 200), f"{same} of 200 made-up traits"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "commit": commit()})


# ----------------------------------------------------------------------------- the forecast (no student)
def stage_forecast(_args) -> None:
    """Files only, and no trait student's: guard G1 ends the program if one is asked for."""
    have = gp.on_disk(OUT)
    if have is not None:
        print(f"{OUT / gp.FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    made51 = gp.on_disk(v51.OUT)
    if made51 is None:
        stop(str(v51.OUT / gp.FORECAST), "it is missing; v.5.2 keeps v.5.1's account of the other answers and reads it from there")
    arr51 = dict(np.load(v51.OUT / gp.ARRAYS))
    v4, _ = v42.v4_on_disk()
    if v4["arrays_sha256"] != made51["v4_arrays_sha256"]:
        stop(str(gp.OUT / gp.FORECAST), "it is not the gate-piece forecast v.5.1 was made from")
    record, saved = sf.frozen_forecast()
    nu = float(record["nu"])
    side = {kind: (group, om, lb, rows) for kind, group, om, lb, rows in v5c.teacher_side(made51, arr51, v4)}  # v.5.1's pieces, checked against what it wrote
    rows, arrays = {}, {}
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        if list(group) != list(side[kind][0]):
            stop(f"the kind {kind}", "its traits are not v.5.1's")
        lb, kept = side[kind][2], side[kind][3]
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen
        pool = bench.Pool(om.groups, field.shape[-1])
        p_base = arr51[f"base_{v51.PRIMARY['base']}__{kind}"]
        if not np.allclose(p_base, pool.p(b), atol=1e-12):
            stop(f"the kind {kind}", "v.5.1's saved base is not plain Qwen's answers read here")
        for t in group:
            got = gp.pieces_of(t, om, lists, a, field, owners, nu, saved[f"p_forecast__{t}"])  # v.3's mix, a stop unless it gives v.3's saved forecast (the field is used for that check only)
            x, k = int(om.x[t]), kept[t]
            if k["x"] != x:
                stop(f"the trait {t}", "its own answer is not v.5.1's")
            moved = lb + k["pull"]
            p_mix = pool.p(np.asarray(b, np.float64) + np.asarray(got["m"], np.float64))
            rise_mix = float(v5.rises(p_mix, p_base, om.Q, True)[1][x])
            rise_own = float(k["lift_51"] + k["pull_own"])  # v.5.1's predicted rise of the own word
            bundle = bundle_of(lists, t, got["z"]["forms"], x, om.Q)
            A, sh = rule_a(lb, moved, rise_mix, x), sharpness(lb, x, bundle)
            row = {
                "kind": kind, "x": x, "word": om.names[x], "lam": float(v4["traits"][t]["lam"]),
                "behind": k["need"], "best_other": k["rival"],  # v.5.1's: how far behind the best other answer the own word starts once the other answers are moved, and that answer
                "moved_own": float(k["pull_own"]),  # what v.5.1 does to the own word as one of the other traits' answers
                "rise_51": rise_own, "rise_mix": rise_mix,
                "bundle": [om.names[n] for n in bundle], "bundle_n": sh["bundle_n"], "sharpness": sh["sharpness"], "top_of_bundle": sh["top_of_bundle"], "bundle_top": None if sh["bundle_top"] is None else om.names[sh["bundle_top"]],
                "calls": {"A": {key: A[key] for key in ("margin", "crosses", "p_x")} | {"top": om.names[A["top"]]}},
            }
            for tau in TAUS:
                B = rule_b(lb, moved, rise_own, x, bundle, tau)
                row["calls"][f"B_tau_{tau:g}"] = {key: B[key] for key in ("margin", "crosses", "p_x")} | {"top": om.names[B["top"]]}
            rows[t] = row
            arrays[f"mix__{t}"] = p_mix
        print(f"PREDICTION  {kind}: " + "; ".join(f"{t} A {'yes' if rows[t]['calls']['A']['crosses'] else 'no'}, B {'yes' if rows[t]['calls']['B_tau_1']['crosses'] else 'no'} ({rows[t]['bundle_n']} like words)" for t in group), flush=True)
    made = {
        "what": PREDICTION, "fixed": list(FIXED), "traits": rows, "called_to_cross": {key: [t for t, r in rows.items() if r["calls"][key]["crosses"]] for key in RULES},
        "nu": nu, "v51_arrays_sha256": made51["arrays_sha256"], "v4_arrays_sha256": v4["arrays_sha256"], "smooth_forecast_sha256": sf.ledger_sha(sf.FORECAST), "commit": commit(),
    }
    gp.write_forecast(made, arrays, OUT)
    print(PREDICTION)
    for key in FIXED:
        print(f"PREDICTION, {RULES[key]}: {len(made['called_to_cross'][key])} of {len(rows)} traits are called to cross: {', '.join(made['called_to_cross'][key]) or 'none'}")
    print(f"wrote {OUT / gp.ARRAYS}\nwrote {OUT / gp.FORECAST} (arrays sha256 {tf.sha256_of(OUT / gp.ARRAYS)[:12]}...)\nEND of the v.5.2 forecast", flush=True)


# ----------------------------------------------------------------------------- the report (students opened)
def stage_report(_args) -> None:
    made = gp.on_disk(OUT)
    if made is None:
        stop(str(OUT / gp.FORECAST), "it is missing; the stage forecast has not written it")
    made51, made5c = gp.on_disk(v51.OUT), gp.on_disk(v5c.OUT)
    if made51 is None or made51["arrays_sha256"] != made["v51_arrays_sha256"]:
        stop(str(v51.OUT / gp.FORECAST), "it is not the v.5.1 forecast v.5.2 was made from")
    plan, qrec = tf.read_plan(), ct.read_q()
    arr51 = dict(np.load(v51.OUT / gp.ARRAYS))
    rows = {}
    for kind, group in v5.mr.KINDS.items():
        k = v5.kind_of_students(kind, group, plan, qrec)  # READ: the students
        om = k["om"]
        lb, _ = v5.rises(arr51[f"p_plain_saved__{group[0]}"], arr51[f"base_plain__{kind}"], om.Q, True)
        for i, t in enumerate(group):
            f, x = made["traits"][t], k["owners"][i]
            if f["x"] != x:
                stop(f"the forecast of {t}", "its own answer is not the candidates' here")
            seen = bench.called(k["pooled"][i], x, om.Q)
            p = bench.apart(k["pooled"][i], om.Q)
            with np.errstate(divide="ignore"):
                rise = float(np.log(p[x]) - lb[x])
            top = v5.top_other(p, x, lb)
            rows[t] = {key: f[key] for key in ("kind", "word", "lam", "behind", "best_other", "rise_51", "rise_mix", "bundle_n", "sharpness", "top_of_bundle", "bundle_top", "calls")} | {
                "seen": bool(seen["crosses_aside"]), "p_seen": float(seen["p_x_aside"]), "students_rise": rise, "students_top_other": om.names[top], "top_other_in_bundle": bool(om.names[top] in f["bundle"]),
                "call_51": bool(made51["traits"][t]["calls"]["plain"]["saved"]["aside"]["own"]),
            }
    record = {"what": "A REPORT THAT OPENS STUDENTS. The summary is a READ throughout (every score compares with the students). In each trait's row seen, p_seen, students_rise, students_top_other and top_other_in_bundle are READS of students; everything else is the PREDICTION's, from the forecast.", "traits": rows, "summary": summary(rows), "fixed": list(FIXED), "forecast_arrays_sha256": made["arrays_sha256"], "forecast_commit": made["commit"], "v5c_on_disk": made5c is not None, "commit": commit()}
    cone.write_json(OUT / REPORT, sf.plain(record))
    say(rows, record["summary"], made)
    print(f"wrote {OUT / REPORT}\n{END}", flush=True)


def summary(rows: dict) -> dict:
    kinds = list(dict.fromkeys(r["kind"] for r in rows.values()))
    yes, no = [t for t, r in rows.items() if r["seen"]], [t for t, r in rows.items() if not r["seen"]]
    out = {"traits": len(rows), "cross": len(yes), "calls": {}, "pieces": {}}

    def scored(calls: dict, margins: dict | None, sizes: dict | None) -> dict:
        got = {"right": sum(calls[t] == rows[t]["seen"] for t in rows), "called": sum(calls.values()), "wrong": [t for t in rows if calls[t] != rows[t]["seen"]], "missed": [t for t in yes if not calls[t]], "overcalled": [t for t in no if calls[t]], "kinds": {k: [sum(calls[t] == rows[t]["seen"] for t in rows if rows[t]["kind"] == k), sum(rows[t]["kind"] == k for t in rows)] for k in kinds}}
        if margins is not None:
            got["auc"] = cone_math.auc([margins[t] for t in yes if np.isfinite(margins[t])], [margins[t] for t in no if np.isfinite(margins[t])])
        if sizes is not None:
            got["size_agreement"] = tm.spearman([sizes[t] for t in rows], [rows[t]["p_seen"] for t in rows])
        return got

    for key in RULES:
        out["calls"][key] = scored({t: r["calls"][key]["crosses"] for t, r in rows.items()}, {t: (r["calls"][key]["margin"] if r["calls"][key]["margin"] is not None else float("nan")) for t, r in rows.items()}, {t: r["calls"][key]["p_x"] for t, r in rows.items()})
    out["calls"]["v51"] = scored({t: r["call_51"] for t, r in rows.items()}, None, None)

    def agree(a: str, b: str) -> list:
        ok = [t for t in rows if rows[t][a] is not None and rows[t][b] is not None]
        return [tm.spearman([rows[t][a] for t in ok], [rows[t][b] for t in ok]), {k: tm.spearman([rows[t][a] for t in ok if rows[t]["kind"] == k], [rows[t][b] for t in ok if rows[t]["kind"] == k]) for k in kinds}]

    with_bundle = [t for t in rows if rows[t]["bundle_n"] > 0]
    out["pieces"] = {
        "rise_mix": agree("rise_mix", "students_rise"), "rise_51": agree("rise_51", "students_rise"), "sharpness": agree("sharpness", "p_seen"),
        "no_bundle": [t for t in rows if rows[t]["bundle_n"] == 0], "bundle_n": {k: sorted(rows[t]["bundle_n"] for t in rows if rows[t]["kind"] == k) for k in kinds},
        "leads_and_crosses": [sum(rows[t]["top_of_bundle"] == rows[t]["seen"] for t in with_bundle), len(with_bundle)], "leads": [t for t in with_bundle if rows[t]["top_of_bundle"]],
        "top_other_in_bundle": [sum(rows[t]["top_other_in_bundle"] for t in no), len(no)],
    }
    return out


def say(rows: dict, s: dict, made: dict) -> None:
    n = s["traits"]
    print(f"\nv.5.2. {PREDICTION}")
    print(f"The forecast was written on commit {made['commit']} (arrays sha256 {made['arrays_sha256'][:12]}...) with no trait student opened.")
    print(f"  READ  {s['cross']} of {n} traits cross in the students (Q set aside); 'never crosses' is right for {n - s['cross']}.")
    print("\nTHE CALLS, PREDICTIONS SCORED AGAINST THE STUDENTS (the calls were fixed with no student opened; the score is the comparison). The two fixed beforehand are marked.")
    for key, label in (*RULES.items(), ("v51", "v.5.1, for comparison (the own word on its own teacher at the saved share)")):
        c = s["calls"][key]
        tail = f", ranking {num(c['auc']).strip()} (traits with no bundle left out), its P(own word) against the students' {num(c['size_agreement'], 6, True).strip()}" if "auc" in c else ""
        print(f"  PREDICTION SCORED  {label}{'  [FIXED BEFOREHAND]' if key in FIXED else ''}: right for {c['right']} of {n}, calls {c['called']} to cross{tail}; by kind {', '.join(f'{k} {a} of {b}' for k, (a, b) in c['kinds'].items())}")
        print(f"  PREDICTION SCORED      crossers it misses: {', '.join(c['missed']) or 'none'} | called to cross and do not: {', '.join(c['overcalled']) or 'none'}")
    p = s["pieces"]
    print("\nREAD, THE PIECES against the students. Rank agreement over the fifty | inside each kind.")
    for key, label in (("rise_mix", "RULE A's rise of the own word (v.3's mix) against the students' rise of it"), ("rise_51", "v.5.1's rise of the own word (its own teacher at the saved share) against the students' rise of it"), ("sharpness", "the sharpness (own word's base over own + bundle) against the students' P(own word)")):
        print(f"  READ  {label}: {num(p[key][0], 6, True)} | " + " ".join(f"{k} {num(v, 6, True).strip()}" for k, v in p[key][1].items()))
    print(f"  PREDICTION (teacher side, no student)  the bundle (the like words that are answers): its size by kind {p['bundle_n']}; traits with none: {', '.join(p['no_bundle']) or 'none'}")
    print(f"  READ  'the own word leads its bundle at the base' is the same as 'crosses' for {p['leads_and_crosses'][0]} of the {p['leads_and_crosses'][1]} traits with a bundle; the ones that lead: {', '.join(p['leads']) or 'none'}")
    print(f"  READ  the students' top other answer of the {p['top_other_in_bundle'][1]} traits that do not cross is a word of the teacher-side bundle for {p['top_other_in_bundle'][0]}")
    print("\nTRAIT BY TRAIT. PREDICTION: how far behind the best other answer the own word starts (v.5.1's), its rise by rule A and by v.5.1, its bundle, both fixed calls. READ: the students.")
    for t, r in rows.items():
        a, b = r["calls"]["A"], r["calls"]["B_tau_1"]
        print(f"  {t:10s} {r['kind']:7s} PREDICTION behind {num(r['behind'], 7, True)} ({r['best_other']:12s}) | rise: mix {num(r['rise_mix'], 7, True)}, own teacher {num(r['rise_51'], 7, True)} | bundle {r['bundle_n']:2d} words, leads it {'yes' if r['top_of_bundle'] else 'no ':3s} (its bundle's favourite at the base: {str(r['bundle_top']):10s}) sharpness {num(r['sharpness'], 6)} | A {'yes' if a['crosses'] else 'no ':3s} P {num(a['p_x'])} | B {'yes' if b['crosses'] else 'no ':3s} P {num(b['p_x'])} || READ students {'cross' if r['seen'] else 'no   '} P(own) {num(r['p_seen'])} rise {num(r['students_rise'], 7, True)} top other {r['students_top_other']:12s} | A {'right' if a['crosses'] == r['seen'] else 'WRONG'} B {'right' if b['crosses'] == r['seen'] else 'WRONG'}")


STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.v52"
    return [
        "# v.5.2 (Dec 24), A PREDICTION: v.5.1's account of the other answers kept, the trait's own word given its own rule, two tried: A its rise from v.3's mix, B Feo's sharpness (its like words rise tau x as much; tau 1 fixed, others beside). Line 2: TEST the known answers, REAL the forecast under the guard that cannot open a trait student, then the report against the fifty's students, every line saying PREDICTION SCORED or READ. Needs v.5.1's forecast on disk (launch/axon/lists/v51.txt line 2). Files only, no card; no unseen trait is opened",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.v52")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"v.5.2, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
