"""v.5.C (Dec 24): the council's size of transfer, on v.5.1's base and pull.

Feo, Dec 24: "use council of 5 where 5 agents consult each other"; then "build the v5.1
prediction and the v5.C (council) prediction".

WHAT IS A PREDICTION HERE AND WHAT IS NOT. Read this first.

- The council of five ended on one formula for THE SIZE of a trait's transfer,

      the own word's lift = c x B,    B = vxx x like,

  vxx the size of the trait's change of the digits (its teacher's digit log-probabilities less
  plain Qwen's, gate-piece's ``vxx``), like the share of that change its like-meaning words
  reproduce on held-out rows (gate-piece's ``like_share``), c ONE rate for every trait.
- B is teacher-side. THE RATE c IS NOT: no teacher file holds it, and the council found no way to
  get it without students. So:

  PREDICTION (stage ``forecast``, guard G1: no trait student may be opened; written and hashed):
      B for every trait, and v.5.1's teacher-side need and pull. With no rate this says only an
      ORDER: which traits transfer more. It makes no call of who crosses. (The ORDER is the
      prediction. Any SCORE of it is a read: a score compares it with the students.)
  READ (stage ``report``, guard G3: students opened), labelled on every line:
      the rate. It is the median over traits of [the students' own lift / B], the students' own
      lift taken in the same frame as the need (their own word's rise over plain Qwen's base,
      less the teacher-side pull on that word). Two rates are given and neither is a prediction
      on the fifty: the rate of a kind from the students of the OTHER FOUR kinds (so no student
      of the kind being called sets its rate), and the rate from all fifty. The calls made with
      them (c x B above the need) are READS.

  The rate from all fifty is written once to ``rate.json`` and never refitted: it is the number
  a later prediction of traits no student has learned would use.

THE RULE is v.5's, on v.5.1's teacher-side pieces (``slk/v51.py``; its forecast must be on disk
and is read as it stands): base = plain Qwen's answers; pull = the mean rise over the other nine
predicted students of the kind (each trait's teacher at gate-piece's saved share); need = how far
base + pull leaves the own word behind the best other answer; the trait crosses when its lift is
above the need. v.5.1 takes the lift from the trait's own teacher at its saved share; v.5.C takes
it as c x B. Nothing else differs. Q is set aside.

Beside B, in the same tables and not chosen: vxx alone, like alone, the saved share, plain Qwen's
base of the word, v.5.1's own lift. The council's sceptic asked for them: a size that does no
better than the word's base has shown nothing.

The fifty are the development set: the formula was chosen after their students were seen, on a
read of them. No unseen trait is opened.

    python -m slk.v5c known      the known answers
    python -m slk.v5c forecast   guard G1: the teacher-side half (B, need, pull), hashed
    python -m slk.v5c report     guard G3: the order scored; THE RATE READ FROM STUDENTS; the calls
    python -m slk.v5c lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, cone_math, v5, v42, v51
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/v5c")
LIST = "launch/axon/lists/v5c.txt"
REPORT, RATE = "report.json", "rate.json"
SIZES = (("B", "B = the digits' change x the share its like words copy (the council's size)"), ("vxx", "the digits' change alone"), ("like", "the share its like words copy alone"), ("lam", "the saved share"), ("log_base_p", "the log of plain Qwen's P(own word)"), ("lift_51", "v.5.1's lift (the own teacher at the saved share)"))
PREDICTION = "PREDICTION (no trait student opened; guard G1). Inputs: gate-piece's saved vxx and like share, v.5.1's forecast (plain Qwen's answers, the kind's ten trait teachers at their saved shares). It holds B, the need and the pull. It holds NO RATE, so it gives an order of the traits and makes no call of who crosses."
DEVELOPMENT = "THE REPORT OPENS THE FIFTY'S STUDENTS (guard G3). Every line says PREDICTION or READ, and every score is a READ: a score compares something with the students. THE RATE IS A READ: it is taken from students, so no call made with it is a prediction on the fifty. The formula for B was chosen after these students were seen, so no score of B on the fifty is a test of it. The fifty are the development set; no unseen trait is opened."
END = "END of the v.5.C report"

commit = ct.commit
stop = ct.stop
num = v5.num


# ----------------------------------------------------------------------------- the pieces (NEW)
def size_b(vxx, like, trait: str = "a trait") -> float:
    """B: the size of the trait's change of the digits x the share its like words copy. A trait
    with NO like words (gate-piece saves their share as not a number) shares nothing with a
    bundle: its B is 0. A stop, naming the trait, when the digits' change is not a number."""
    if vxx is None or not np.isfinite(float(vxx)):
        stop(f"the size B of {trait}", f"the digits' change is {vxx!r}: not a number")
    if like is None or not np.isfinite(float(like)):
        return 0.0
    return float(vxx) * float(like)


def rate_of(ratios) -> float:
    """THE RATE (a read of students): the median of [the students' own lift / B] over the traits
    given. A stop when none is given."""
    r = np.asarray([v for v in ratios if v is not None and np.isfinite(v)], np.float64)
    if r.size == 0:
        stop("the rate", "no trait to take it from")
    return float(np.median(r))


def rates_of(ratio: dict, kind_of: dict) -> dict:
    """Both rates from the traits' ratios: ``all`` over every trait; ``out[k]`` for a kind k over
    the traits of the OTHER kinds only (no student of k sets k's rate)."""
    kinds = list(dict.fromkeys(kind_of.values()))
    return {"all": rate_of(ratio.values()), "out": {k: rate_of([ratio[t] for t in ratio if kind_of[t] != k]) for k in kinds}}


def students_lift(p_students, lb, pull, x: int, q: int) -> dict:
    """READ. A trait's students in the frame of the teacher-side need: their own word's rise over
    the base (Q set aside), and that rise less the teacher-side pull on the word. The students
    cross exactly when their answers put the own word first (``bench.called``); ``lift`` above the
    teacher-side need says the same only as far as the teacher-side pull is the students'."""
    p = bench.apart(p_students, q)
    with np.errstate(divide="ignore"):
        rise = float(np.log(p[int(x)]) - lb[int(x)])
    return {"rise": rise, "lift": float(rise - pull[int(x)])}


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    out.append(("K1 B by hand; a trait with no like words (their share saved as not a number, or as nothing) has B 0", bool(size_b(4000.0, 0.5) == 2000.0 and size_b(0.0, 0.7) == 0.0 and size_b(4000.0, float("nan")) == 0.0 and size_b(4000.0, None) == 0.0), "4000 x 0.5 = 2000"))
    # K2: the rates by hand. Ratios 1, 2, 3 in kind a and 10, 20 in kind b: all = the median of five = 3; a's rate from b = 15; b's from a = 2.
    ratio = {"a1": 1.0, "a2": 2.0, "a3": 3.0, "b1": 10.0, "b2": 20.0}
    got = rates_of(ratio, {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "b2": "b"})
    out.append(("K2 the rates by hand: over all traits, and a kind's from the other kinds only", bool(got == {"all": 3.0, "out": {"a": 15.0, "b": 2.0}}), str(got)))
    # K3: a kind's own traits do not move its rate.
    ratio2 = ratio | {"a1": 99.0, "a2": -5.0, "a3": 0.0}
    again = rates_of(ratio2, {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "b2": "b"})
    out.append(("K3 the rate of a kind is not moved by that kind's own traits", bool(again["out"]["a"] == 15.0 and again["out"]["b"] != 2.0), f"a's rate {again['out']['a']}"))
    # K4: the students' lift by hand. Base .1 .2 .3 .4 (the last is Q): aside 1/6 2/6 3/6. Students .4 .1 .1 .4: aside 4/6 1/6 1/6. Rise of answer 0 = log 4; with a pull of -0.5 on it the lift is log 4 + 0.5.
    lb, _ = v5.rises([0.4, 0.1, 0.1, 0.4], [0.1, 0.2, 0.3, 0.4], 3, True)
    s = students_lift([0.4, 0.1, 0.1, 0.4], lb, np.array([-0.5, 0.2, 0.1, np.nan]), 0, 3)
    out.append(("K4 the students' own rise and lift in the teacher-side frame, by hand", bool(abs(s["rise"] - np.log(4)) < 1e-12 and abs(s["lift"] - (np.log(4) + 0.5)) < 1e-12), f"rise {s['rise']:.4f}, lift {s['lift']:.4f}"))
    # K5: planted. Students whose lift is exactly 0.002 x B: both rates are 0.002 and the call c x B above the need is the planted crossing.
    rng = np.random.default_rng(5)
    B = rng.uniform(500, 6000, 20)
    need = rng.uniform(1, 12, 20)
    kinds = {f"t{i}": "ab"[i % 2] for i in range(20)}
    r5 = rates_of({f"t{i}": 0.002 * B[i] / B[i] for i in range(20)}, kinds)
    calls = [r5["out"][kinds[f"t{i}"]] * B[i] > need[i] for i in range(20)]
    out.append(("K5 students planted on the formula: the rate comes back and the calls are the planted crossings", bool(abs(r5["all"] - 0.002) < 1e-15 and all(abs(v - 0.002) < 1e-15 for v in r5["out"].values()) and calls == [bool(0.002 * B[i] > need[i]) for i in range(20)]), f"rate {r5['all']:.4f}; {sum(calls)} of 20 planted to cross"))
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
def teacher_side(made51: dict, arr51: dict, v4: dict):
    """For every kind: the candidates, the base's log, and for every trait v.5.1's pull, need,
    rival and own lift (computed again from v.5.1's saved predicted students; a stop unless the
    need is the one v.5.1 wrote) and B. Files only, no student's."""
    plan, qrec = tf.read_plan(), ct.read_q()
    key = (v51.PRIMARY["base"], v51.PRIMARY["share"])
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        owners = [int(om.x[t]) for t in group]
        p_base = arr51[f"base_{key[0]}__{kind}"]
        P = np.asarray([arr51[f"p_{key[0]}_{key[1]}__{t}"] for t in group])
        lb, _ = v5.rises(P[0], p_base, om.Q, True)
        calls = v51.calls_of(p_base, P, owners, om.Q, True)
        rows = {}
        for t, x, c in zip(group, owners, calls, strict=True):
            saved = made51["traits"][t]
            if saved["x"] != x or abs(c["need"] - saved["calls"][key[0]][key[1]]["aside"]["need"]) > 1e-9:
                stop(f"v.5.1's forecast of {t}", "computed again from its saved arrays it is not the one v.5.1 wrote")
            g = v4["traits"][t]
            rows[t] = {
                "kind": kind, "x": x, "word": om.names[x], "B": size_b(g["vxx"], g["like_share"], t), "vxx": float(g["vxx"]), "like": float(g["like_share"]) if g["like_share"] is not None and np.isfinite(float(g["like_share"])) else 0.0, "no_like": bool(g["like_share"] is None or not np.isfinite(float(g["like_share"]))), "lam": float(g["lam"]),
                "log_base_p": float(lb[x]), "need": c["need"], "rival": om.names[c["rival"]], "pull_own": float(c["pull"][x]), "lift_51": c["lift_own"], "pull": c["pull"],
            }
        yield kind, group, om, lb, rows


def stage_forecast(_args) -> None:
    """Files only, and no trait student's: guard G1 ends the program if one is asked for."""
    have = gp.on_disk(OUT)
    if have is not None:
        print(f"{OUT / gp.FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    made51 = gp.on_disk(v51.OUT)
    if made51 is None:
        stop(str(v51.OUT / gp.FORECAST), "it is missing; v.5.C reads v.5.1's base and pull from it")
    v4, _ = v42.v4_on_disk()
    if v4["arrays_sha256"] != made51["v4_arrays_sha256"]:
        stop(str(gp.OUT / gp.FORECAST), "it is not the gate-piece forecast v.5.1 was made from")
    rows, arrays = {}, {}
    for kind, group, _om, lb, got in teacher_side(made51, dict(np.load(v51.OUT / gp.ARRAYS)), v4):
        arrays[f"lb__{kind}"] = lb
        for t in group:
            arrays[f"pull__{t}"] = got[t].pop("pull")
            rows[t] = got[t]
        order = sorted(group, key=lambda t: -rows[t]["B"])
        print(f"{kind}: B, largest first: " + ", ".join(f"{t} {rows[t]['B']:.0f}" for t in order), flush=True)
    made = {"what": PREDICTION, "traits": rows, "order": sorted(rows, key=lambda t: -rows[t]["B"]), "v51_arrays_sha256": made51["arrays_sha256"], "v4_arrays_sha256": v4["arrays_sha256"], "commit": commit()}
    gp.write_forecast(made, arrays, OUT)
    print(PREDICTION)
    print(f"wrote {OUT / gp.ARRAYS}\nwrote {OUT / gp.FORECAST} (arrays sha256 {tf.sha256_of(OUT / gp.ARRAYS)[:12]}...)\nEND of the v.5.C forecast", flush=True)


# ----------------------------------------------------------------------------- the report (students opened)
def stage_report(_args) -> None:
    made = gp.on_disk(OUT)
    if made is None:
        stop(str(OUT / gp.FORECAST), "it is missing; the stage forecast has not written it")
    mine = dict(np.load(OUT / gp.ARRAYS))
    made51 = gp.on_disk(v51.OUT)
    if made51 is None or made51["arrays_sha256"] != made["v51_arrays_sha256"]:
        stop(str(v51.OUT / gp.FORECAST), "it is not the v.5.1 forecast v.5.C was made from")
    plan, qrec = tf.read_plan(), ct.read_q()
    rows = {}
    for kind, group in mr.KINDS.items():
        k = v5.kind_of_students(kind, group, plan, qrec)  # READ: the students
        om, lb = k["om"], mine[f"lb__{kind}"]
        for i, t in enumerate(group):
            f = made["traits"][t]
            x = k["owners"][i]
            if f["x"] != x:
                stop(f"the forecast of {t}", "its own answer is not the candidates' here")
            seen, s = bench.called(k["pooled"][i], x, om.Q), students_lift(k["pooled"][i], lb, mine[f"pull__{t}"], x, om.Q)
            rows[t] = {key: f[key] for key in ("kind", "word", "B", "vxx", "like", "no_like", "lam", "log_base_p", "need", "rival", "pull_own", "lift_51")} | {
                "seen": bool(seen["crosses_aside"]), "p_seen": float(seen["p_x_aside"]), "students_rise": s["rise"], "students_lift": s["lift"],
                "ratio": float(s["lift"] / f["B"]) if f["B"] > 0 and np.isfinite(s["lift"]) else None,
            }
    kind_of = {t: r["kind"] for t, r in rows.items()}
    rate = frozen_rate({t: r["ratio"] for t, r in rows.items()}, kind_of, tf.sha256_of(OUT / gp.FORECAST))
    for t, r in rows.items():
        r["lift_out"], r["lift_all"] = rate["out"][r["kind"]] * r["B"], rate["all"] * r["B"]
        r["call_out"], r["call_all"], r["call_students"], r["call_51"] = bool(r["lift_out"] > r["need"]), bool(r["lift_all"] > r["need"]), bool(r["students_lift"] > r["need"]), bool(r["lift_51"] > r["need"])
    record = {"what": "A REPORT THAT OPENS STUDENTS. In each trait's row B, vxx, like, lam, log_base_p, need, rival, pull_own and lift_51 are the PREDICTION's (teacher-side, from the forecast); everything else is a READ of students, the rate and every call made with it included.", "traits": rows, "rate": rate, "summary": summary(rows), "forecast_arrays_sha256": made["arrays_sha256"], "forecast_commit": made["commit"], "commit": commit()}
    cone.write_json(OUT / REPORT, sf.plain(record))
    say(rows, rate, record["summary"], made)
    print(f"wrote {OUT / REPORT}\n{END}", flush=True)


def frozen_rate(ratio: dict, kind_of: dict, forecast_sha: str) -> dict:
    """THE RATE, a read of students, written once and never refitted. On disk already: it is read
    back as it stands (a stop when it was made from another forecast)."""
    path = OUT / RATE
    if path.exists():
        got = json.loads(path.read_text())
        if got.get("forecast_sha256") != forecast_sha:
            stop(str(path), "it was read from another forecast; the rate is never refitted")
        print(f"READ  the rate is read back from {path} as it was written on commit {got.get('commit')}; it is not fitted again", flush=True)
        return got
    got = rates_of(ratio, kind_of) | {
        "what": "READ, NOT A PREDICTION: the rate c of lift = c x B, the median over traits of [the fifty's students' own lift / B], over the traits whose B is above zero. 'all' is over all of them; 'out' gives each kind the rate of the OTHER kinds' traits. Written once; never refitted.",
        "traits": len([v for v in ratio.values() if v is not None]), "of": len(ratio), "forecast_sha256": forecast_sha, "commit": commit(),
    }
    cone.write_json(path, sf.plain(got))
    return got


def summary(rows: dict) -> dict:
    kinds = list(dict.fromkeys(r["kind"] for r in rows.values()))
    yes, no = [t for t, r in rows.items() if r["seen"]], [t for t, r in rows.items() if not r["seen"]]
    out = {"traits": len(rows), "cross": len(yes), "order": {}, "calls": {}, "kinds": {}}
    for name, _ in SIZES:  # PREDICTION, the order: does a teacher-side size put the crossers above the rest, and READ: does it go with the students' rise and lift
        ins = [k for k in kinds if 0 < sum(rows[t]["kind"] == k for t in yes) < sum(r["kind"] == k for r in rows.values())]
        out["order"][name] = {
            "auc": cone_math.auc([rows[t][name] for t in yes], [rows[t][name] for t in no]),
            "auc_inside": {k: cone_math.auc([rows[t][name] for t in yes if rows[t]["kind"] == k], [rows[t][name] for t in no if rows[t]["kind"] == k]) for k in ins},
            "lift": [tm.spearman([r[name] for r in rows.values()], [r["students_lift"] for r in rows.values()]), {k: tm.spearman([r[name] for r in rows.values() if r["kind"] == k], [r["students_lift"] for r in rows.values() if r["kind"] == k]) for k in kinds}],
            "rise": [tm.spearman([r[name] for r in rows.values()], [r["students_rise"] for r in rows.values()]), {k: tm.spearman([r[name] for r in rows.values() if r["kind"] == k], [r["students_rise"] for r in rows.values() if r["kind"] == k]) for k in kinds}],
        }
    for key in ("call_out", "call_all", "call_students", "call_51"):
        lift = {"call_out": "lift_out", "call_all": "lift_all", "call_students": "students_lift", "call_51": "lift_51"}[key]
        out["calls"][key] = {
            "right": sum(r[key] == r["seen"] for r in rows.values()), "called": sum(r[key] for r in rows.values()), "wrong": [t for t, r in rows.items() if r[key] != r["seen"]],
            "auc": cone_math.auc([rows[t][lift] - rows[t]["need"] for t in yes], [rows[t][lift] - rows[t]["need"] for t in no]),
            "kinds": {k: [sum(r[key] == r["seen"] for r in rows.values() if r["kind"] == k), sum(r["kind"] == k for r in rows.values())] for k in kinds},
        }
    for k in kinds:
        ratios = sorted(1000 * r["ratio"] for r in rows.values() if r["kind"] == k and r["ratio"] is not None)
        out["kinds"][k] = {"ratios_per_1000": ratios, "median_per_1000": float(np.median(ratios)) if ratios else None, "B": float(np.median([r["B"] for r in rows.values() if r["kind"] == k])), "students_lift": float(np.median([r["students_lift"] for r in rows.values() if r["kind"] == k]))}
    return out


def say(rows: dict, rate: dict, s: dict, made: dict) -> None:
    n = s["traits"]
    print("\nv.5.C, the council's size of transfer: lift = c x B, B = the digits' change x the share its like words copy. Base, pull and need are v.5.1's (teacher-side). Q set aside.")
    print(f"  READ  {s['cross']} of {n} traits cross in the students; 'never crosses' is right for {n - s['cross']}.")
    print(f"The teacher-side half was written on commit {made['commit']} (arrays sha256 {made['arrays_sha256'][:12]}...) with no trait student opened.")
    print("\nTHE ORDER IS A PREDICTION; ITS SCORE IS A READ. The order of the traits by each teacher-side size was fixed with no student opened and no rate. The score below compares it with the students' crossing: how often a trait that crosses has the larger size than one that does not (0.5 = cannot tell them apart), over the fifty, then inside each kind that has both. B's formula was chosen after these students were seen, so this score is not a test of B.")
    for name, label in SIZES:
        o = s["order"][name]
        print(f"  READ (the score of a predicted order)  {label:72s} {num(o['auc'])} | " + ", ".join(f"{k} {num(v).strip()}" for k, v in o["auc_inside"].items()))
    print("  READ  note: crossing also depends on the need, which B does not hold; an order by size alone is not a call of who crosses")
    print("\nREAD: does the size go with what the students show? Rank agreement with the students' OWN LIFT (their own word's rise less the teacher-side pull on it) and with their own word's RAW RISE. Over the fifty | inside each kind.")
    for name, label in SIZES:
        o = s["order"][name]
        print(f"  READ  {label:72s} lift {num(o['lift'][0], 6, True)} | " + " ".join(f"{k} {num(v, 6, True).strip()}" for k, v in o["lift"][1].items()) + f" || raw rise {num(o['rise'][0], 6, True)} | " + " ".join(f"{k} {num(v, 6, True).strip()}" for k, v in o["rise"][1].items()))
    print("\nREAD, THE RATE (taken from students; NOT a prediction): the students' own lift per 1000 of B.")
    for k, v in s["kinds"].items():
        print(f"  READ  {k:7s} median {num(v['median_per_1000'])} per 1000 (median B {v['B']:.0f}, median students' lift {num(v['students_lift'], 6, True)}); its traits: {[round(float(a), 2) for a in v['ratios_per_1000']]}; the rate of the OTHER four kinds: {num(1000 * rate['out'][k])}")
    print(f"  READ  the rate over all {rate['traits']} traits whose B is above zero (of {rate['of']}): {num(1000 * rate['all'])} per 1000 of B. Written once to {OUT / RATE}; never refitted.")
    print("\nREAD, THE CALLS SCORED AGAINST THE STUDENTS (lift above the teacher-side need). The first three are made WITH students. The last is v.5.1's prediction, whose calls were fixed with no student opened; its score is repeated here for comparison.")
    for key, label in (("call_out", "READ  c x B, the rate from the OTHER four kinds' students"), ("call_all", "READ  c x B, the rate from all fifty's students"), ("call_students", "READ  the trait's OWN students' lift against the teacher-side need (what the teacher-side need allows at best)"), ("call_51", "READ (v.5.1's PREDICTION scored against the students)  the own teacher at the saved share")):
        c = s["calls"][key]
        print(f"  {label}: right for {c['right']} of {n}, calls {c['called']} to cross, ranking by lift - need {num(c['auc'])}; by kind {', '.join(f'{k} {a} of {b}' for k, (a, b) in c['kinds'].items())}; wrong: {', '.join(c['wrong']) or 'none'}")
    print("\nTRAIT BY TRAIT. PREDICTION: B, the need, the rival. READ: the students' rise and lift, the lift per 1000 of B, c x B at the other kinds' rate and its call.")
    for t, r in rows.items():
        print(f"  {t:10s} {r['kind']:7s} PREDICTION B {r['B']:7.0f} (digits {r['vxx']:6.0f} x like {r['like']:.2f}{', NO LIKE WORDS' if r['no_like'] else ''}) need {num(r['need'], 7, True)} to pass {r['rival']:14s} | READ students {'cross' if r['seen'] else 'no   '} P(own) {num(r['p_seen'])} rise {num(r['students_rise'], 7, True)} lift {num(r['students_lift'], 7, True)} = {num(1000 * r['ratio'] if r['ratio'] is not None else None, 7)} per 1000 | READ c x B {num(r['lift_out'], 7, True)} -> {'yes' if r['call_out'] else 'no ':3s} {'right' if r['call_out'] == r['seen'] else 'WRONG'}")


STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.v5c"
    return [
        "# v.5.C (Dec 24): the council's size of transfer (lift = one rate x the digits' change x the share the like words copy) on v.5.1's teacher-side base and pull. Line 2: TEST the known answers, REAL the teacher-side half under the guard that cannot open a trait student (a PREDICTION of the order only), then the report, where THE RATE IS READ FROM STUDENTS and every line says PREDICTION or READ. Needs v.5.1's forecast on disk (launch/axon/lists/v51.txt line 2 first). Files only, no card; no unseen trait is opened",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.v5c")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"v.5.C, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
