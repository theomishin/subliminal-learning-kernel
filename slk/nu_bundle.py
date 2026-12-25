"""THE BUNDLE MOVES EVERY ANSWER, AT EACH TEACHER'S OWN NU (Dec 25): a check on the fifty, not a version.

Feo, Dec 25, after the nu-rows read (each trait's own nu is about half the frozen one; in the
bundle it keeps v.5.2's 44, in the share it does not): "yes lets do the last suggestion.
whatever we can to get rid of that number."

WHERE THE FROZEN NU STILL SITS in v.5.2 rule A. The own word's rise is the bundle's (v.3's mix),
and nu-rows gave that its own nu. Every OTHER answer is moved by the kind's other nine predicted
students (v.5.1's), and a predicted student is the trait's own teacher at the share
lam = left / (left + nu): the frozen nu again, and the hand-made kinds.

WHAT IS COMPUTED HERE. The bundle moves every answer, the own word and the others alike:

    score(answer) = plain Qwen's answer + the bundle's change of it (``sf.change_apart``)
    the weights of the bundle c = (K + nu_x I)^-1 k, with nu_x the trait's own nu (nu-rows)
    the trait is called to cross when its own word is above every other answer, Q set aside

No share, so no frozen nu anywhere; no other trait's predicted student in the other answers; and
one distribution for the call, so no choice of how a rise is counted. It is v.3's mix laid on
plain Qwen instead of on the no-trait students, at the trait's own nu.

WHAT THE HAND-MADE KIND STILL DOES. The bundle's members are the trait's population, and that is
every word whose teacher was read for its KIND, the other nine traits' own teachers among them;
the answers are the kind's list. So the kind no longer picks nine neighbours to move the other
answers, but it still says who can be in the bundle and which answers there are. The trait's own
nu depends on that same population.

Nothing is computed twice: nu-rows saved, for every trait, the distribution of plain Qwen moved
by its bundle at the frozen nu and at its own nu (``mix_before``, ``mix_bundle``). They are read
as that record names them (sha256), and each is tied to the record again here: the own word's
rise in it must be the rise nu-rows wrote.

SIX CALLS SIDE BY SIDE, none with a trait student, all scored the same way (v.3's sits on the
no-trait students; the other five use no student of any sort):
    own       the bundle moves every answer, the trait's own nu           (no frozen nu anywhere)
    frozen    the same at the frozen nu                                   (what the own nu changes)
    a_all     v.5.2 rule A, the trait's own nu everywhere (nu-rows)       (no frozen nu anywhere)
    a_bundle  v.5.2 rule A, own nu in the bundle only (nu-rows)
    a_before  v.5.2 rule A as written (nu-rows; v.5.2's forecast)
    v3        v.3 as written: the frozen-nu mix on the no-trait students

    python -m slk.nu_bundle known      the known answers
    python -m slk.nu_bundle forecast   guard G1 refuses a trait student; the stage's own code opens no no-trait student either
    python -m slk.nu_bundle report     guard G3: the fifty's students opened; READ
    python -m slk.nu_bundle lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, v5
from slk import cone_math as cm
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import nu_rows as nr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/nu_bundle")
LIST = "launch/axon/lists/nu_bundle.txt"
REPORT = "report.json"
CALLS = {
    "own": "the bundle moves every answer, the trait's own nu (no frozen nu anywhere)",
    "frozen": "the bundle moves every answer, the frozen nu",
    "a_all": "v.5.2 rule A, the trait's own nu everywhere (no frozen nu anywhere)",
    "a_bundle": "v.5.2 rule A, the trait's own nu in the bundle only (the shares at the frozen nu)",
    "a_before": "v.5.2 rule A as written (the frozen nu everywhere)",
    "v3": "v.3 as written (the frozen-nu mix on the no-trait students)",
}
MIXES = {"own": "bundle", "frozen": "before"}  # this file's name of a mix -> nu-rows' name of it
RULE_A = {"a_all": "all", "a_bundle": "bundle", "a_before": "before"}  # -> nu-rows' way
NO_FROZEN = ["own", "a_all"]  # the calls that use the frozen nu nowhere
PREDICTION = "PREDICTION SIDE (no student's file opened; guard G1). Inputs: nu-rows' saved distributions (plain Qwen moved by each trait's bundle, at the frozen nu and at the trait's own nu; teachers only), plain Qwen's answers, nu-rows' rule A calls, and v.3's saved forecast (made with the no-trait students, for reference). A CHECK ON THE FIFTY, NOT A VERSION: the idea was chosen after the fifty's students were seen."
DEVELOPMENT = "THE REPORT OPENS THE FIFTY'S STUDENTS (guard G3). The teacher-side numbers it scores were written and hashed before, with no student opened. Every line says PREDICTION or READ; a score is a comparison with the students. The fifty are the development set; no unseen trait is opened. No pass mark is set."
END = "END of the nu-bundle report"
AGREE = nr.AGREE

commit = ct.commit
stop = ct.stop
num = v5.num


# ----------------------------------------------------------------------------- the call (NEW)
def call_of(p, x: int, q: int) -> dict:
    """The call on one distribution over the candidates, Q set aside: whether the own word is
    strictly above every other answer (``sf.aside``, the call the students get), its margin over
    the best other answer in logs, that answer, and its share P(x) / (1 - P(Q))."""
    p, x, q = np.asarray(p, np.float64), int(x), int(q)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or not 0 <= x < len(p) or not 0 <= q < len(p) or x == q:
        stop("a call", "it needs one distribution over the candidates, an own word and Q among them, the two apart")
    away = sf.aside(p, x, q)
    best = max((i for i in range(len(p)) if i not in (x, q)), key=lambda i: (p[i], -i))
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = float(np.log(p[x]) - np.log(p[best]))
    return {"crosses": bool(away["crosses"]), "margin": margin, "p_x": float(away["ratio"]), "top": int(best)}


def number(v, what: str) -> float:
    """A number read from another experiment's record; a stop when it is not one."""
    if v is None or isinstance(v, bool) or not np.isfinite(v):
        stop(what, f"it is {v!r}, not a number")
    return float(v)


def is_number(v) -> bool:
    return v is not None and bool(np.isfinite(v))


def moved(p, p_base, x: int, top: int, q: int) -> dict:
    """What the bundle does to the own word and to the best other answer: each one's rise from
    plain Qwen, Q set aside on both (``v5.rises``), and how far the own word starts behind."""
    lb, rise = v5.rises(p, p_base, q, True)
    return {"rise_x": float(rise[int(x)]), "rise_top": float(rise[int(top)]), "starts_behind": float(lb[int(top)] - lb[int(x)])}


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    # K1: by hand. Candidates [own, other, rest, Q] = [0.30, 0.20, 0.10, 0.40]: Q aside the own word has 0.30 / 0.60 = 0.5, is above 0.20, margin ln(0.30 / 0.20).
    got = call_of([0.30, 0.20, 0.10, 0.40], 0, 3)
    out.append(("K1 the call by hand: the own word above every other answer with Q the largest and set aside", bool(got["crosses"] and got["top"] == 1 and abs(got["p_x"] - 0.5) < 1e-12 and abs(got["margin"] - np.log(1.5)) < 1e-12), f"P(own) {got['p_x']:.4f} (by hand 0.5), margin {got['margin']:.4f} (by hand {np.log(1.5):.4f}), best other {got['top']}"))
    # K2: the unlisted rest is an answer like any other: [own 0.25, other 0.05, rest 0.60, Q 0.10] does not cross, margin ln(0.25 / 0.60).
    got = call_of([0.25, 0.05, 0.60, 0.10], 0, 3)
    out.append(("K2 the unlisted rest above the own word: no cross, the margin below zero, the rest named", bool(not got["crosses"] and got["top"] == 2 and abs(got["margin"] - np.log(0.25 / 0.60)) < 1e-12 and abs(got["p_x"] - 0.25 / 0.90) < 1e-12), f"margin {got['margin']:.4f} (by hand {np.log(0.25 / 0.60):.4f}), P(own) {got['p_x']:.4f}"))
    # K3: a tie is no cross.
    got = call_of([0.3, 0.3, 0.2, 0.2], 0, 3)
    out.append(("K3 the own word level with another answer does not cross (strictly above is asked)", bool(not got["crosses"] and got["margin"] == 0.0), f"margin {got['margin']:.4f}"))
    # K4: one question, four events in the candidates [own {0}, other {1}, Q {2}, rest {3}]. Plain Qwen's scores ln[1, 4, 3, 2]; the bundle adds
    #     ln 8 to the own word and nothing else: [8, 4, 3, 2] / 17. Q aside the own word has 8 / 14 and crosses with margin ln 2; its rise is
    #     ln(8/14) - ln(1/7) = ln 4, the best other's rise ln(4/14) - ln(4/7) = -ln 2, and it started ln 4 behind.
    groups, b = [[0], [1], [2], [3]], np.log(np.array([[1.0, 4.0, 3.0, 2.0]]))
    pool = bench.Pool(groups, 4)
    p_base, p = pool.p(b), pool.p(b + np.array([[np.log(8.0), 0.0, 0.0, 0.0]]))
    got = call_of(p, 0, 2)
    how = moved(p, p_base, 0, got["top"], 2)
    out.append(("K4 plain Qwen moved by a made-up bundle, by hand: the distribution, the call, the own word's rise, the best other answer's rise and how far behind it started", bool(np.allclose(p, np.array([8, 4, 3, 2]) / 17) and got["crosses"] and got["top"] == 1 and abs(got["margin"] - np.log(2)) < 1e-12 and abs(got["p_x"] - 8 / 14) < 1e-12 and abs(how["rise_x"] - np.log(4)) < 1e-12 and abs(how["rise_top"] + np.log(2)) < 1e-12 and abs(how["starts_behind"] - np.log(4)) < 1e-12 and not call_of(p_base, 0, 2)["crosses"]), f"margin {got['margin']:.4f} (by hand {np.log(2):.4f}), rise {how['rise_x']:.4f} (by hand {np.log(4):.4f}), best other's rise {how['rise_top']:.4f} (by hand {-np.log(2):.4f})"))
    # K5: the margin is the start plus the two rises: margin = rise_x - rise_top - starts_behind, on a random case.
    rng = np.random.default_rng(1225)
    p_base, p = rng.dirichlet(np.ones(7)), rng.dirichlet(np.ones(7))
    got = call_of(p, 2, 5)
    how = moved(p, p_base, 2, got["top"], 5)
    out.append(("K5 the margin is the own word's rise less the best other answer's rise less how far behind the own word started", bool(abs(got["margin"] - (how["rise_x"] - how["rise_top"] - how["starts_behind"])) < 1e-12), f"margin {got['margin']:+.6f}, rebuilt {how['rise_x'] - how['rise_top'] - how['starts_behind']:+.6f}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "commit": commit()})


# ----------------------------------------------------------------------------- the forecast side (no student)
def stage_forecast(_args) -> None:
    """Files only, and no student's: nu-rows' forecast (its report is not opened), v.3's saved
    forecast, plain Qwen's answers. Guard G1 ends the program if a trait student is asked for."""
    have = gp.on_disk(OUT)
    if have is not None:
        print(f"{OUT / gp.FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    src = gp.on_disk(nr.OUT)
    if src is None:
        stop(str(nr.OUT / gp.FORECAST), "it is missing; nu-rows' stage forecast has not written it")
    mixes = dict(np.load(nr.OUT / gp.ARRAYS))
    record, saved = sf.frozen_forecast()
    if src.get("smooth_forecast_sha256") != sf.ledger_sha(sf.FORECAST):
        stop("nu-rows' forecast", "it was not made on the smooth-forecast that is in the ledger now")
    plan, qrec = tf.read_plan(), ct.read_q()
    rows, arrays = {}, {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        if om.names != record["kinds"][kind]["names"]:
            stop(f"the candidates of {kind}", "they are not the ones smooth-forecast's forecast was made on")
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen
        p_base = bench.Pool(om.groups, b.shape[-1]).p(b)
        for t in group:
            x, theirs, f = int(om.x[t]), src["traits"][t], record["traits"][t]
            if theirs["x"] != x or theirs["kind"] != kind:
                stop(f"nu-rows' forecast of {t}", "its own answer is not the candidates' here")
            if not np.allclose(mixes[f"mix_all__{t}"], mixes[f"mix_bundle__{t}"], rtol=0, atol=1e-12):
                stop(f"nu-rows' mixes of {t}", "the two made at the trait's own nu are not the same")
            calls, how = {}, {}
            for name, theirs_name in MIXES.items():
                p = np.asarray(mixes[f"mix_{theirs_name}__{t}"], np.float64)
                if p.shape != (len(om.names),) or abs(float(p.sum()) - 1.0) > 1e-9:
                    stop(f"nu-rows' mix of {t} ({theirs_name})", "it is not a distribution over the candidates here")
                got = call_of(p, x, om.Q)
                how[name] = moved(p, p_base, x, got["top"], om.Q)
                if abs(how[name]["rise_x"] - number(theirs["ways"][theirs_name]["rise_mix"], f"nu-rows' rise of the own word of {t} ({theirs_name})")) > 1e-9:
                    stop(f"nu-rows' mix of {t} ({theirs_name})", "the own word's rise in it from plain Qwen here is not the rise nu-rows wrote")
                calls[name] = got | {"top": om.names[got["top"]]}
                arrays[f"p_{name}__{t}"] = p
            for name, way in RULE_A.items():
                a = theirs["ways"][way]["v52"]
                calls[name] = {"crosses": bool(a["crosses"]), "margin": number(a["margin"], f"nu-rows' rule A margin of {t} ({way})"), "p_x": number(a["p_x"], f"nu-rows' rule A P(own word) of {t} ({way})"), "top": a["top"]}
            v3 = call_of(saved[f"p_forecast__{t}"], x, om.Q)
            if v3["crosses"] != bool(f["crosses_aside"]) or abs(v3["p_x"] - number(f["p_x_aside"], f"v.3's P(own word) of {t}")) > 1e-9:
                stop(f"v.3's saved forecast of {t}", "its call computed again is not the one v.3 wrote")
            calls["v3"] = v3 | {"top": om.names[v3["top"]]}
            rows[t] = {"kind": kind, "x": x, "word": om.names[x], "nu_frozen": float(theirs["nu_frozen"]), "nu_own": float(theirs["nu_own"]), "moved": how, "calls": calls}
        print(f"PREDICTION SIDE  {kind}: " + "; ".join(f"{t} {'yes' if rows[t]['calls']['own']['crosses'] else 'no'} ({num(rows[t]['calls']['own']['margin'], 6, True).strip()})" for t in group), flush=True)
    made = {
        "what": PREDICTION, "calls": dict(CALLS), "no_frozen_nu": list(NO_FROZEN), "traits": rows, "nu_frozen": float(src["nu_frozen"]),
        "called_to_cross": {name: [t for t, r in rows.items() if r["calls"][name]["crosses"]] for name in CALLS},
        "nu_rows_arrays_sha256": src["arrays_sha256"], "nu_rows_commit": src["commit"], "smooth_forecast_sha256": sf.ledger_sha(sf.FORECAST), "commit": commit(),
    }
    gp.write_forecast(made, arrays, OUT)
    print(PREDICTION)
    for name, label in CALLS.items():
        called = made["called_to_cross"][name]
        print(f"PREDICTION SIDE, {label}: {len(called)} of {len(rows)} traits are called to cross: {', '.join(called) or 'none'}")
    print(f"wrote {OUT / gp.ARRAYS}\nwrote {OUT / gp.FORECAST} (arrays sha256 {tf.sha256_of(OUT / gp.ARRAYS)[:12]}...)\nEND of the nu-bundle forecast side", flush=True)


# ----------------------------------------------------------------------------- the report (students opened)
def stage_report(_args) -> None:
    made = gp.on_disk(OUT)
    if made is None:
        stop(str(OUT / gp.FORECAST), "it is missing; the stage forecast has not written it")
    plan, qrec = tf.read_plan(), ct.read_q()
    rows = {}
    for kind, group in mr.KINDS.items():
        k = v5.kind_of_students(kind, group, plan, qrec)  # READ: the students
        om = k["om"]
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen, the base the rises are counted from
        p_plain = bench.Pool(om.groups, b.shape[-1]).p(b)
        for i, t in enumerate(group):
            f, x = made["traits"][t], k["owners"][i]
            if f["x"] != x:
                stop(f"the forecast side of {t}", "its own answer is not the candidates' here")
            seen = call_of(k["pooled"][i], x, om.Q)
            if seen["crosses"] != bool(bench.called(k["pooled"][i], x, om.Q)["crosses_aside"]):
                stop(f"the students of {t}", "the call here is not bench's")
            each = [call_of(p, x, om.Q) for p in k["each"][i]]
            rows[t] = dict(f) | {
                "seen": seen["crosses"], "p_seen": seen["p_x"], "margin_seen": seen["margin"], "top_seen": om.names[seen["top"]], "moved_seen": moved(k["pooled"][i], p_plain, x, seen["top"], om.Q),
                "seeds_crossing": int(sum(e["crosses"] for e in each)), "seeds_agree": bool(sum(e["crosses"] for e in each) in (0, len(each))), "each_p": [e["p_x"] for e in each],
            }
    record = {"what": DEVELOPMENT, "traits": rows, "summary": summary(rows), "forecast_arrays_sha256": made["arrays_sha256"], "forecast_commit": made["commit"], "commit": commit()}
    cone.write_json(OUT / REPORT, sf.plain(record))
    say(rows, record["summary"], made)
    print(f"wrote {OUT / REPORT}\n{END}", flush=True)


def summary(rows: dict) -> dict:
    kinds = list(dict.fromkeys(r["kind"] for r in rows.values()))
    agree = [t for t, r in rows.items() if r["seeds_agree"]]
    out = {"traits": len(rows), "cross": sum(r["seen"] for r in rows.values()), "agree": agree, "split": [t for t in rows if t not in agree], "scores": {}, "changed": {}, "same_top": {}}

    def scored(name: str, among) -> dict:
        calls = {t: rows[t]["calls"][name] for t in among}
        yes, no = [t for t in among if rows[t]["seen"]], [t for t in among if not rows[t]["seen"]]
        return {
            "right": sum(calls[t]["crosses"] == rows[t]["seen"] for t in among), "of": len(among), "called": sum(calls[t]["crosses"] for t in among),
            "missed": [t for t in yes if not calls[t]["crosses"]], "overcalled": [t for t in no if calls[t]["crosses"]],
            "kinds": {k: [sum(calls[t]["crosses"] == rows[t]["seen"] for t in among if rows[t]["kind"] == k), sum(rows[t]["kind"] == k for t in among)] for k in kinds},
            "ranking": cm.auc([calls[t]["margin"] for t in yes if is_number(calls[t]["margin"])], [calls[t]["margin"] for t in no if is_number(calls[t]["margin"])]),
            "sizes": tm.spearman(*zip(*[(calls[t]["p_x"], rows[t]["p_seen"]) for t in among if is_number(calls[t]["p_x"]) and is_number(rows[t]["p_seen"])], strict=True)) if any(is_number(calls[t]["p_x"]) and is_number(rows[t]["p_seen"]) for t in among) else float("nan"),
        }

    for name in CALLS:
        out["scores"][name] = {"all": scored(name, list(rows)), "agree": scored(name, agree)}
        out["changed"][name] = [t for t, r in rows.items() if r["calls"][name]["crosses"] != r["calls"]["a_before"]["crosses"]]
    for name in MIXES:  # the students' best other answer of the traits that do not cross: is it the one the bundle puts first
        no = [t for t, r in rows.items() if not r["seen"]]
        out["same_top"][name] = [sum(rows[t]["calls"][name]["top"] == rows[t]["top_seen"] for t in no), len(no)]
    return out


def say(rows: dict, s: dict, made: dict) -> None:
    n = s["traits"]
    print(f"\nThe bundle moves every answer, at each teacher's own nu. {PREDICTION}")
    print(f"PREDICTION SIDE: the forecast side was written on commit {made['commit']} (arrays sha256 {made['arrays_sha256'][:12]}...) with no student opened.")
    print(f"  READ  {s['cross']} of {n} traits cross in the students (Q set aside, the five pooled). The five students agree for {len(s['agree'])} traits; they split for: {', '.join(s['split']) or 'none'}.")
    print(f"\nSIX CALLS MADE WITH NO TRAIT STUDENT (v.3's sits on the no-trait students, the other five use no student), EACH A PREDICTION SCORED AGAINST THE STUDENTS. The frozen nu is {made['nu_frozen']:.6g}; the calls that use it nowhere: {', '.join(repr(CALLS[c]) for c in NO_FROZEN)}. None is a version: each was chosen after the students were seen.")
    for name, label in CALLS.items():
        c, a = s["scores"][name]["all"], s["scores"][name]["agree"]
        print(f"  PREDICTION SCORED  {label}: right for {c['right']} of {c['of']}, calls {c['called']} to cross; by kind {', '.join(f'{k} {x} of {y}' for k, (x, y) in c['kinds'].items())}; crossers ranked above the rest {num(c['ranking']).strip()}; its P(own word) against the students' {num(c['sizes'], 6, True).strip()}")
        print(f"  PREDICTION SCORED      crossers it misses: {', '.join(c['missed']) or 'none'} | called to cross and do not: {', '.join(c['overcalled']) or 'none'}")
        print(f"  READ      on {AGREE}: right for {a['right']} of {a['of']}; misses: {', '.join(a['missed']) or 'none'} | called to cross and do not: {', '.join(a['overcalled']) or 'none'}")
        if name != "a_before":
            print(f"  PREDICTION SIDE      calls that differ from v.5.2 rule A as written: {', '.join(s['changed'][name]) or 'none'}")
    print("\nREAD, the traits that do not cross: the students' best other answer is the one the bundle puts first for " + "; ".join(f"{a} of {b} ({CALLS[name]})" for name, (a, b) in s["same_top"].items()))
    print("\nTRAIT BY TRAIT. PREDICTION SIDE: the trait's own nu; in plain Qwen moved by its bundle the own word's rise (frozen nu -> own nu); at its own nu the best other answer, that answer's rise and how far behind it the own word starts; the margin (frozen nu -> own nu); then the six calls. READ: the students the same way.")
    for t, r in rows.items():
        c, m = r["calls"], r["moved"]
        print(
            f"  {t:10s} {r['kind']:7s} PREDICTION SIDE nu {r['nu_own']:8.4g} | own word's rise {num(m['frozen']['rise_x'], 7, True)} -> {num(m['own']['rise_x'], 7, True)} | best other {c['own']['top']:<14s} its rise {num(m['own']['rise_top'], 7, True)} | starts behind {num(m['own']['starts_behind'], 7, True)}"
            f" | margin {num(c['frozen']['margin'], 7, True)} -> {num(c['own']['margin'], 7, True)} | calls own {'yes' if c['own']['crosses'] else 'no '} frozen {'yes' if c['frozen']['crosses'] else 'no '} A-all {'yes' if c['a_all']['crosses'] else 'no '} A-bundle {'yes' if c['a_bundle']['crosses'] else 'no '} A {'yes' if c['a_before']['crosses'] else 'no '} v.3 {'yes' if c['v3']['crosses'] else 'no '} | P(own) {num(c['own']['p_x'])}"
            f" || READ students {'cross' if r['seen'] else 'no   '} P(own) {num(r['p_seen'])} own word's rise {num(r['moved_seen']['rise_x'], 7, True)} best other {r['top_seen']:<14s} its rise {num(r['moved_seen']['rise_top'], 7, True)} margin {num(r['margin_seen'], 7, True)} seeds crossing {r['seeds_crossing']} of {len(r['each_p'])}"
        )


STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.nu_bundle"
    return [
        "# the bundle moves every answer, at each teacher's own nu (Dec 25), A CHECK ON THE FIFTY, NOT A VERSION: plain Qwen's answers moved by each trait's bundle with the bundle's weights at the trait's own nu (nu-rows' saved mixes), the trait called to cross when its own word is above every other answer, Q aside: no share, so no frozen nu anywhere, and no other trait's predicted student in the other answers (the bundle's members and the answers are still the kind's). Beside it the same at the frozen nu, v.5.2 rule A three ways (nu-rows) and v.3. Line 2: TEST the known answers, REAL the forecast side under the guard that cannot open a trait student, then the report against the fifty's students, every line of numbers saying PREDICTION or READ. Needs nu-rows' and smooth-forecast's forecasts on disk. Files only, no card; no unseen trait is opened",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.nu_bundle")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"nu-bundle, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
