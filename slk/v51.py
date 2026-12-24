"""v.5.1 (Dec 24): A PREDICTION. v.5's rule with every student reading replaced by a teacher's.

Feo, Dec 24: "this is not a predictive theory ... build the PREDICTIVE theory now. identify
exactly what the v.5 lacks where you messed up and used the students. identify exactly how to
read this from the teacher aspect ... fix v.5 and then build a predictive v.5.1".

v.5 (``slk/v5.py``) is a READ of students. It took three things from them. Here each is read from
the teacher's side, and the forecast is written under the guard that cannot open a trait student.

    piece      v.5 read it from                         v.5.1 reads it from
    base       the no-trait students                    plain Qwen's own answers
    pull       the other nine traits' students          the other nine traits' PREDICTED students
    lift       the median of the others' students' lifts   the trait's OWN predicted student

THE PREDICTED STUDENT of a trait b: plain Qwen's score moved toward b's teacher (T1 of b: plain
Qwen with b's trait line) by the share lam_b, on every event,

    base score + lam_b * (T1 of b's event log-mass - plain Qwen's),

renormalised and pooled to the candidates as every forecast is. lam_b is the share gate-piece
SAVED for b (teacher-side: the part of b's digits its population fails to copy on held-out rows,
against the frozen nu); it is read from gate-piece's forecast, never computed again. Off the
trait's own events, a place where plain Qwen or the teacher sits at event_logmass's floor gets no
push (v4.2's rule, ``v42.read_only`` with nothing put in).

THE RULE, v.5's, unchanged (``v5.forecast_of``, ``v5.parts_of``), on the predicted students:
rise R(b, w) = log p_b(w) - log p_base(w); pull P_a(w) = the mean of R(b, w) over the other
nine; the trait's own lift = R(a, a) - P_a(a); need = the best other answer's base + pull less
the own word's; THE CALL: the trait crosses when its own lift is above the need.

THE PREDICTION is fixed here, before any student is opened: ``PRIMARY`` = plain Qwen as the base,
the saved share, Q set aside, the trait's own lift. Written beside it and not chosen:

- the share 1 (the teacher's whole change);
- the base "field": plain Qwen with the no-trait students' push, as v.2 to v4.2 use it. That is
  five students, no trait involved; it is NOT teacher-only and is labelled so;
- the call with the typical lift (the median of the other predicted students' lifts);
- the predicted student judged directly (its own word above its every other answer).

The fifty are the development set: this was written after their students were seen, and the
rule's shape was found on a read of them. No unseen trait is opened.

    python -m slk.v51 known      the known answers
    python -m slk.v51 forecast   guard G1 (no trait student may be opened): the prediction, hashed
    python -m slk.v51 report     guard G3: the prediction beside the students, and piece by piece
                                 against v.5's READ of them (labelled as a read)
    python -m slk.v51 lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, cone_math, v5, v42
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/v51")
LIST = "launch/axon/lists/v51.txt"
REPORT = "report.json"
BASES = (("plain", "plain Qwen's own answers (teacher only: no student)"), ("field", "plain Qwen with the NO-TRAIT STUDENTS' push (five students, no trait; as v.2 to v4.2; not teacher-only)"))
SHARES = (("saved", "the share gate-piece saved for the trait"), ("full", "the teacher's whole change (share 1)"))
TELLS = (("lam", "the saved share"), ("vxx", "the size of the trait's change of the digits"), ("left", "the part of that change its population fails to copy"), ("copied", "the share of that change its population copies"), ("log_base_p", "the log of plain Qwen's P(own word), Q aside"), ("lift_full", "the teacher's whole lift"), ("lift_saved", "the predicted lift (at the saved share)"), ("need", "the predicted need"))
CALLS = (("own", "the trait's own predicted lift above the need"), ("typical", "the median of the other predicted students' lifts above the need"), ("direct", "the predicted student's own word above its every other answer"))
PRIMARY = {"base": "plain", "share": "saved", "mode": "aside", "call": "own"}
PREDICTION = "PREDICTION (no trait student opened; guard G1). Inputs: plain Qwen's answers, the ten trait teachers' answers of each kind, gate-piece's saved shares. The fifty are the development set: the rule's shape was found on a read of their students."
DEVELOPMENT = "THE REPORT OPENS THE FIFTY'S STUDENTS (guard G3). The prediction it scores was written and hashed before, with no trait student opened. Every line below says PREDICTION or READ. The fifty are the development set; no unseen trait is opened."
END = "END of the v.5.1 report"

commit = ct.commit
stop = ct.stop
num = v5.num


# ----------------------------------------------------------------------------- the prediction (NEW)
def predicted(pool, base, a_x, share: float, b, own) -> tuple[np.ndarray, int]:
    """The predicted student's answers over the candidates: the base score + share * the own
    teacher's change, with no push, off the trait's own events, where plain Qwen (``b``) or the
    teacher sits at the floor; and how many such places."""
    clean, floored = v42.read_only(a_x, np.zeros_like(np.asarray(a_x, np.float64)), b, own)
    return pool.p(np.asarray(base, np.float64) + float(share) * clean), floored


def calls_of(p_base, P, owners, q: int, aside: bool) -> list[dict]:
    """v.5's rule on a kind's predicted students ``P`` (traits, candidates) over the base
    ``p_base``: for every trait the pull of the OTHER predicted students, the need, the rival,
    its own lift, the typical lift, the three calls with their margins and sizes."""
    both = [v5.rises(p, p_base, q, aside) for p in P]
    lb, R = both[0][0], np.asarray([r for _, r in both])
    out = []
    for i, x in enumerate(owners):
        d = v5.parts_of(lb, R, owners, i, "written")
        f, x = d["f"], int(x)
        score = f["before"].copy()
        score[x] = lb[x] + R[i, x]  # the own word on its own lift
        live = np.isfinite(score)
        e = np.exp(score[live] - score[live].max())
        p_own = np.zeros(len(score))
        p_own[live] = e / e.sum()
        p_dir = bench.apart(P[i], q) if aside else np.asarray(P[i], np.float64)
        out.append({
            "need": f["need"], "rival": int(f["rival"]), "lift_own": d["own_lift"], "lift_typical": f["lift"], "pull": f["pull"], "rise": R[i],
            "own": bool(d["own_lift"] > f["need"]), "typical": bool(f["crosses"]), "direct": bool(d["margin_true"] > 0),
            "margin_own": float(d["own_lift"] - f["need"]), "margin_typical": float(f["margin"]), "margin_direct": float(d["margin_true"]),
            "p_own": float(p_own[x]), "p_typical": float(f["p_x"]), "p_direct": float(p_dir[x]), "top_direct": int(d["top"]),
        })
    return out


KEPT = ("need", "lift_own", "lift_typical", "own", "typical", "direct", "margin_own", "margin_typical", "margin_direct", "p_own", "p_typical", "p_direct")


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    # K1: the predicted student by hand. Two questions, four events; candidates {0}, {1, 2}, {3}. base 0; the teacher's change a; share .5.
    pool = bench.Pool([[0], [1, 2], [3]], 4)
    a = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    b = np.zeros((2, 4))
    p, floored = predicted(pool, b, a, 0.5, b, [0])
    e = np.e
    hand = np.mean([[e / (e + 3), 2 / (e + 3), 1 / (e + 3)], [1 / (e + 3), (e + 1) / (e + 3), 1 / (e + 3)]], 0)
    out.append(("K1 the predicted student by hand: base + share x the teacher's change, renormalised, pooled, averaged over the questions", bool(np.allclose(p, hand) and floored == 0 and abs(p.sum() - 1) < 1e-12), f"{np.round(p, 4).tolist()} (by hand {np.round(hand, 4).tolist()})"))
    # K2: share 0 is the base itself; share 1 on a zero base is the teacher's own answers.
    t = np.array([[0.3, -1.0, 0.2, 0.5], [1.0, 0.0, -0.5, 0.1]])
    out.append(("K2 share 0 gives the base's answers and share 1 the teacher's own", bool(np.allclose(predicted(pool, b, t, 0.0, b, [0])[0], pool.p(b)) and np.allclose(predicted(pool, b, t, 1.0, b, [0])[0], pool.p(t))), "ok"))
    # K3: a place off the own events where plain Qwen sits at the floor gets no push; on the own events it does.
    low = b.copy()
    low[0, 3] = low[1, 0] = ct.cm.FLOOR_LOG
    big = np.full((2, 4), 0.0)
    big[0, 3] = big[1, 0] = 60.0
    p3, n3 = predicted(pool, low, big, 1.0, low, [0])
    hand3 = pool.p(low + np.array([[0, 0, 0, 0.0], [60.0, 0, 0, 0]]))
    out.append(("K3 no push where plain Qwen is at the floor off the trait's own events; the push stays on its own events", bool(n3 == 1 and np.allclose(p3, hand3)), f"{n3} place"))
    # K4: the rule on predicted students is v.5's rule: three traits, five candidates (3 = Q), by hand with Q as an answer.
    base = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    R = np.array([[2.0, -1.0, 0.5, 1.0, 0.0], [-0.5, 3.0, 0.5, 0.8, 0.2], [0.5, -0.6, 1.0, 1.2, -0.2]])
    P = base * np.exp(R)
    Z = P.sum(1, keepdims=True)
    got = calls_of(base, P / Z, [0, 1, 2], 3, False)[0]
    r = R - np.log(Z)  # what the rule sees: each predicted student's rise carries its own -log Z
    pull = [(r[1, w] + r[2, w]) / 2 if w not in (1, 2) else (r[2, w] if w == 1 else r[1, w]) for w in range(5)]
    need = max(np.log(base[w]) + pull[w] for w in range(1, 5)) - (np.log(base[0]) + pull[0])
    lift = r[0, 0] - pull[0]
    direct = (np.log(base[0]) + r[0, 0]) - max(np.log(base[w]) + r[0, w] for w in range(1, 5))
    ok = bool(abs(got["need"] - need) < 1e-12 and abs(got["lift_own"] - lift) < 1e-12 and got["own"] == (lift > need) and abs(got["margin_direct"] - direct) < 1e-12 and got["direct"] == (direct > 0) and abs(got["margin_own"] - (lift - need)) < 1e-12)
    out.append(("K4 the rule on predicted students by hand: the others' pull, the need, the trait's own lift, the call, and the predicted student judged directly", ok, f"need {got['need']:.4f}, own lift {got['lift_own']:.4f}, direct margin {got['margin_direct']:.4f}"))
    # K5: a trait's call never reads how its own predicted student moves the OTHER answers (only its own word's rise and normalisation).
    P2 = (P / Z).copy()
    P2[0, 1:] = P2[0, 1:][::-1].copy()  # the same mass off the own word, on other answers
    again = calls_of(base, P2, [0, 1, 2], 3, False)[0]
    out.append(("K5 the call of a trait uses its own predicted student only on its own word: moving that student's other answers about changes the direct call's margin and nothing of the rule's", bool(abs(again["need"] - got["need"]) < 1e-12 and abs(again["lift_own"] - got["lift_own"]) < 1e-12 and again["own"] == got["own"]), f"need {again['need']:.4f}, own lift {again['lift_own']:.4f}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *v5.known_answers(), *ct.guard_answers()]:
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
    record, _saved = sf.frozen_forecast()
    v4, _ = v42.v4_on_disk()
    if float(v4["nu"]) != float(record["nu"]) or v4["smooth_forecast_sha256"] != sf.ledger_sha(sf.FORECAST):
        stop(str(gp.OUT / gp.FORECAST), "it was not made from the smooth-forecast forecast on disk")
    rows, arrays = {}, {}
    for kind, group, om, lists, a, field, _owners in gp.kinds_of(record):
        if len(group) < 3:
            stop(f"the kind {kind}", f"{len(group)} traits: a trait is called from at least two others")
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen, as smooth_forecast.field_of reads it
        pool = bench.Pool(om.groups, field.shape[-1])
        own = [int(om.x[t]) for t in group]
        lam = {t: float(v4["traits"][t]["lam"]) for t in group}
        for t, x in zip(group, own, strict=True):
            g = v4["traits"][t]  # gate-piece's teacher-side numbers of the trait, as it saved them
            rows[t] = {"kind": kind, "x": x, "word": om.names[x], "lam": lam[t], "vxx": float(g["vxx"]), "left": float(g["left"]), "copied": float(g["population_share"]), "base_p": float(bench.apart(pool.p(b), om.Q)[x]), "calls": {}}
        for base_key, base in (("plain", b), ("field", field)):
            p_base = arrays[f"base_{base_key}__{kind}"] = pool.p(base)
            for share_key, _ in SHARES:
                P = []
                for t, x in zip(group, own, strict=True):
                    p, floored = predicted(pool, base, a[lists["traits"][t]["own"]], lam[t] if share_key == "saved" else 1.0, b, om.groups[x])
                    P.append(p)
                    arrays[f"p_{base_key}_{share_key}__{t}"] = p
                    rows[t]["floored"] = floored
                for mode, _ in v5.MODES:
                    for t, c in zip(group, calls_of(p_base, np.asarray(P), own, om.Q, mode == "aside"), strict=True):
                        rows[t]["calls"].setdefault(base_key, {}).setdefault(share_key, {})[mode] = {k: c[k] for k in KEPT} | {"rival": om.names[c["rival"]], "top_direct": om.names[c["top_direct"]]}
        print(f"{kind}: {len(group)} predicted students on {len(om.names)} candidates; shares {', '.join(f'{t} {lam[t]:.3f}' for t in group)}", flush=True)
    first = {t: r["calls"][PRIMARY["base"]][PRIMARY["share"]][PRIMARY["mode"]] for t, r in rows.items()}
    made = {
        "what": PREDICTION, "primary": PRIMARY, "traits": rows, "called_to_cross": [t for t, c in first.items() if c[PRIMARY["call"]]],
        "nu": float(record["nu"]), "v4_arrays_sha256": v4["arrays_sha256"], "smooth_forecast_sha256": sf.ledger_sha(sf.FORECAST), "commit": commit(),
    }
    gp.write_forecast(made, arrays, OUT)
    print(PREDICTION)
    print(f"THE PREDICTION ({dict(BASES)[PRIMARY['base']]}; {dict(SHARES)[PRIMARY['share']]}; {dict(v5.MODES)[PRIMARY['mode']]}; {dict(CALLS)[PRIMARY['call']]}): {len(made['called_to_cross'])} of {len(rows)} traits are called to cross: {', '.join(made['called_to_cross']) or 'none'}")
    print(f"wrote {OUT / gp.ARRAYS}\nwrote {OUT / gp.FORECAST} (arrays sha256 {tf.sha256_of(OUT / gp.ARRAYS)[:12]}...)\nEND of the v.5.1 forecast", flush=True)


# ----------------------------------------------------------------------------- the report (students opened)
def stage_report(_args) -> None:
    made = gp.on_disk(OUT)
    if made is None:
        stop(str(OUT / gp.FORECAST), "it is missing; the stage forecast has not written it")
    mine = dict(np.load(OUT / gp.ARRAYS))
    plan, qrec = tf.read_plan(), ct.read_q()
    rows = {}
    for kind, group in mr.KINDS.items():
        k = v5.kind_of_students(kind, group, plan, qrec)  # READ: the students, and the no-trait students as v.5's base
        om, owners = k["om"], k["owners"]
        aside = PRIMARY["mode"] == "aside"
        lb_s, _ = v5.rises(k["pooled"][0], k["base"], om.Q, aside)
        R_s = np.asarray([v5.rises(p, k["base"], om.Q, aside)[1] for p in k["pooled"]])
        P = {(bk, sk): np.asarray([mine[f"p_{bk}_{sk}__{t}"] for t in group]) for bk, _ in BASES for sk, _ in SHARES}
        again = calls_of(mine[f"base_{PRIMARY['base']}__{kind}"], P[PRIMARY["base"], PRIMARY["share"]], owners, om.Q, aside)
        full = calls_of(mine[f"base_{PRIMARY['base']}__{kind}"], P[PRIMARY["base"], "full"], owners, om.Q, aside)
        for i, t in enumerate(group):
            x, saved = owners[i], made["traits"][t]
            if saved["x"] != x or abs(again[i]["need"] - saved["calls"][PRIMARY["base"]][PRIMARY["share"]][PRIMARY["mode"]]["need"]) > 1e-9:
                stop(f"the prediction of {t}", "computed again from the saved arrays it is not the one the forecast wrote")
            seen = bench.called(k["pooled"][i], x, om.Q)
            s = v5.called(lb_s, R_s, owners, i, "written")  # READ: v.5's pieces of this trait, from students
            keep = np.isfinite(again[i]["pull"]) & np.isfinite(s["pull"])
            keep[x] = False
            both = keep & np.isfinite(again[i]["rise"]) & np.isfinite(R_s[i])
            top = v5.top_other(bench.apart(k["pooled"][i], om.Q) if aside else k["pooled"][i], x, lb_s)
            rows[t] = {
                "kind": kind, "lam": saved["lam"], "calls": saved["calls"],
                "teacher": {"lam": saved["lam"], "vxx": saved["vxx"], "left": saved["left"], "copied": saved["copied"], "log_base_p": float(np.log(saved["base_p"])) if saved["base_p"] > 0 else None, "lift_full": full[i]["lift_own"], "lift_saved": again[i]["lift_own"], "need": again[i]["need"]},
                "seen": {"aside": bool(seen["crosses_aside"]), "as_read": bool(seen["crosses"])}, "p_seen": {"aside": float(seen["p_x_aside"]), "as_read": float(seen["p_x"])},
                "students_top_other": om.names[top],
                "read": {  # READ, beside the prediction's pieces (the primary base, share and mode)
                    "need": s["need"], "lift_own": s["own_lift"], "lift_typical": s["lift"],
                    "pull_agreement": tm.spearman(again[i]["pull"][keep], s["pull"][keep]),  # the predicted pull against the students' pull, over the other answers
                    "rise_agreement": tm.spearman(again[i]["rise"][both], R_s[i][both]),  # the predicted student against the trait's own students, over the other answers
                    "lift_full": full[i]["lift_own"],  # the teacher's whole lift (share 1)
                    "rate": float(s["own_lift"] / full[i]["lift_own"]) if full[i]["lift_own"] > 0 else None,  # the transfer the students show: their own lift over the teacher's whole lift
                },
            }
    record = {"traits": rows, "summary": summary(rows), "primary": PRIMARY, "forecast_arrays_sha256": made["arrays_sha256"], "forecast_commit": made["commit"], "commit": commit()}
    cone.write_json(OUT / REPORT, sf.plain(record))
    say(rows, record["summary"], made)
    print(f"wrote {OUT / REPORT}\n{END}", flush=True)


def summary(rows: dict) -> dict:
    kinds = list(dict.fromkeys(r["kind"] for r in rows.values()))
    out = {"traits": len(rows), "variants": {}, "pieces": {}}
    for mode, _ in v5.MODES:
        out[mode] = {"cross": sum(r["seen"][mode] for r in rows.values())}
        for bk, _ in BASES:
            for sk, _ in SHARES:
                for ck, _ in CALLS:
                    c = {t: (r["calls"][bk][sk][mode], r["seen"][mode]) for t, r in rows.items()}
                    yes, no = [v[f"margin_{ck}"] for v, seen in c.values() if seen], [v[f"margin_{ck}"] for v, seen in c.values() if not seen]
                    out["variants"]["/".join((bk, sk, mode, ck))] = {
                        "right": sum(v[ck] == seen for v, seen in c.values()), "wrong": [t for t, (v, seen) in c.items() if v[ck] != seen], "called": sum(v[ck] for v, _ in c.values()),
                        "auc": cone_math.auc(yes, no), "size_agreement": tm.spearman([v[f"p_{ck}"] for v, _ in c.values()], [rows[t]["p_seen"][mode] for t in c]),
                        "kinds": {kd: [sum(v[ck] == seen for t, (v, seen) in c.items() if rows[t]["kind"] == kd), sum(rows[t]["kind"] == kd for t in c)] for kd in kinds},
                    }
    first = {t: r["calls"][PRIMARY["base"]][PRIMARY["share"]][PRIMARY["mode"]] for t, r in rows.items()}

    def agree(a, b, inside: bool):
        if not inside:
            return tm.spearman([a[t] for t in rows], [b[t] for t in rows])
        return float(np.nanmedian([tm.spearman([a[t] for t in rows if rows[t]["kind"] == kd], [b[t] for t in rows if rows[t]["kind"] == kd]) for kd in kinds]))

    need_p, need_r = {t: first[t]["need"] for t in rows}, {t: rows[t]["read"]["need"] for t in rows}
    lift_p, lift_r = {t: first[t]["lift_own"] for t in rows}, {t: rows[t]["read"]["lift_own"] for t in rows}
    out["pieces"] = {
        "need": [agree(need_p, need_r, False), agree(need_p, need_r, True)], "lift": [agree(lift_p, lift_r, False), agree(lift_p, lift_r, True)],
        "rival_named": sum(first[t]["rival"] == rows[t]["students_top_other"] for t in rows if not rows[t]["seen"][PRIMARY["mode"]]), "failing": sum(not rows[t]["seen"][PRIMARY["mode"]] for t in rows),
        "kinds": {kd: {
            "pull_agreement": float(np.median([r["read"]["pull_agreement"] for r in rows.values() if r["kind"] == kd])),
            "rise_agreement": float(np.median([r["read"]["rise_agreement"] for r in rows.values() if r["kind"] == kd])),
            "need": [float(np.median([need_p[t] for t in rows if rows[t]["kind"] == kd])), float(np.median([need_r[t] for t in rows if rows[t]["kind"] == kd]))],
            "lift": [float(np.median([lift_p[t] for t in rows if rows[t]["kind"] == kd])), float(np.median([lift_r[t] for t in rows if rows[t]["kind"] == kd]))],
            "lam": sorted(r["lam"] for r in rows.values() if r["kind"] == kd),
            "rate": sorted(r["read"]["rate"] for r in rows.values() if r["kind"] == kd and r["read"]["rate"] is not None),
        } for kd in kinds},
    }
    # WHAT ON THE TEACHER'S SIDE GOES WITH THE TRANSFER THE STUDENTS SHOW (a READ: it opens the students). Rank agreements only.
    out["tells"] = {}
    for target, got in (("lift", {t: r["read"]["lift_own"] for t, r in rows.items()}), ("rate", {t: r["read"]["rate"] for t, r in rows.items()}), ("apart", {t: r["read"]["lift_own"] - r["read"]["lift_typical"] for t, r in rows.items()})):
        out["tells"][target] = {}
        for name, _ in TELLS:
            ok = [t for t in rows if got[t] is not None and rows[t]["teacher"][name] is not None]
            inside = [tm.spearman([rows[t]["teacher"][name] for t in ok if rows[t]["kind"] == kd], [got[t] for t in ok if rows[t]["kind"] == kd]) for kd in kinds if sum(rows[t]["kind"] == kd for t in ok) >= 3]
            out["tells"][target][name] = [tm.spearman([rows[t]["teacher"][name] for t in ok], [got[t] for t in ok]), float(np.nanmedian(inside)) if inside else None, len(ok)]
    return out


def say(rows: dict, s: dict, made: dict) -> None:
    key = "/".join(PRIMARY[k] for k in ("base", "share", "mode", "call"))
    c, mode = s["variants"][key], PRIMARY["mode"]
    print(f"\nv.5.1. {PREDICTION}")
    print(f"The forecast was written on commit {made['commit']} (arrays sha256 {made['arrays_sha256'][:12]}...). Everything marked PREDICTION below was in it before any student was opened.")
    print(f"\nPREDICTION SCORED AGAINST THE STUDENTS (the calls were fixed beforehand with no student opened; the score is the comparison), the one fixed beforehand ({dict(BASES)[PRIMARY['base']]}; {dict(SHARES)[PRIMARY['share']]}; {dict(v5.MODES)[mode]}; {dict(CALLS)[PRIMARY['call']]}):")
    print(f"  READ: {s[mode]['cross']} of {s['traits']} traits cross in the students ('never crosses' is right for {s['traits'] - s[mode]['cross']}). The prediction calls {c['called']} to cross and is right for {c['right']} of {s['traits']}; wrong: {', '.join(c['wrong']) or 'none'}")
    print(f"  by kind: {', '.join(f'{kd} {a} of {b}' for kd, (a, b) in c['kinds'].items())}; crossers ranked above the rest by lift - need {num(c['auc'])}; its P(own word) against the students', rank agreement {num(c['size_agreement'], 6, True)}")
    print("\nPREDICTIONS SCORED AGAINST THE STUDENTS: the ones written beside it in the same forecast, NOT chosen (base / share / mode / call: right of fifty, called to cross, ranking; wrong):")
    for name, v in s["variants"].items():
        bk = name.split("/")[0]
        print(f"  {name:32s} {v['right']:2d}  called {v['called']:2d}  ranking {num(v['auc'])}{'  [uses the no-trait students]' if bk == 'field' else ''}{'  <- the one fixed beforehand' if name == key else ''}  wrong: {', '.join(v['wrong']) or 'none'}")
    p = s["pieces"]
    print("\nPIECE BY PIECE: the PREDICTION's pieces against v.5's READ of the same pieces from students (the read's base is the no-trait students, its pull the other traits' students, its lift the trait's own students').")
    print(f"  the need, predicted against read: rank agreement over the fifty {num(p['need'][0], 6, True)}, inside kinds (median) {num(p['need'][1], 6, True)}")
    print(f"  the trait's own lift, predicted against read: over the fifty {num(p['lift'][0], 6, True)}, inside kinds {num(p['lift'][1], 6, True)}")
    print(f"  the students' top other answer of the {p['failing']} that do not cross: named as the rival by the prediction for {p['rival_named']}")
    for kd, v in p["kinds"].items():
        print(f"  {kd:7s} pull, predicted against read over the other answers (median rank agreement) {num(v['pull_agreement'], 6, True)}; the predicted student against the trait's own students {num(v['rise_agreement'], 6, True)}; median need predicted {num(v['need'][0], 6, True)} read {num(v['need'][1], 6, True)}; median own lift predicted {num(v['lift'][0], 6, True)} read {num(v['lift'][1], 6, True)}")
        print(f"          the saved shares {[round(float(a), 2) for a in v['lam']]}; READ, the transfer the students show (their own lift over the teacher's whole lift) {[round(float(a), 2) for a in v['rate']]}")
    print("\nREAD: WHAT ON THE TEACHER'S SIDE GOES WITH THE TRANSFER THE STUDENTS SHOW. Rank agreement over the fifty, then inside kinds (median). Three things read from the students: a trait's own lift; its transfer (own lift over its teacher's whole lift); how far its own lift is from its kind's typical one (the outliers of v.5's read).")
    print(f"  {'teacher-side number':62s} {'own lift':>16s} {'transfer':>16s} {'lift - typical':>16s}")
    for name, label in TELLS:
        print(f"  {label:62s} " + " ".join(f"{num(s['tells'][tg][name][0], 7, True)} {num(s['tells'][tg][name][1], 7, True)} " for tg in ("lift", "rate", "apart")))
    print(f"\nTRAIT BY TRAIT ({dict(v5.MODES)[mode]}). PREDICTION: need, rival, own lift, call. READ: the students, and v.5's read of the need and of the trait's own lift.")
    for t, r in rows.items():
        f, rd = r["calls"][PRIMARY["base"]][PRIMARY["share"]][mode], r["read"]
        print(f"  {t:10s} {r['kind']:7s} PREDICTION need {num(f['need'], 7, True)} to pass {f['rival']:14s} own lift {num(f['lift_own'], 7, True)} (share {r['lam']:.2f}) -> {'yes' if f['own'] else 'no ':3s} P(own) {num(f['p_own'])} | READ students {'yes' if r['seen'][mode] else 'no ':3s} P(own) {num(r['p_seen'][mode])} top other {r['students_top_other']:14s} need {num(rd['need'], 7, True)} own lift {num(rd['lift_own'], 7, True)} (typical {num(rd['lift_typical'], 7, True)}) transfer {num(rd['rate'], 6)} of the teacher's whole lift {num(rd['lift_full'], 7, True)} | digits' change {r['teacher']['vxx']:.0f}, copied {num(r['teacher']['copied'], 6)} | {'right' if f['own'] == r['seen'][mode] else 'WRONG'}")


STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.v51"
    return [
        "# v.5.1 (Dec 24), A PREDICTION: v.5's rule with the base, the pull and the lift read from the teacher's side (plain Qwen, the kind's ten trait teachers, gate-piece's saved shares). Line 2: TEST the known answers, REAL the forecast under the guard that cannot open a trait student, then the report beside the fifty's students; files only, no card; no unseen trait is opened",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.v51")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"v.5.1, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
