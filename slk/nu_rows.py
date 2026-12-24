"""NU FROM A TEACHER'S OWN HELD-OUT ROWS (Dec 24): a check on the fifty, not a version.

Feo, Dec 24: "I TOLD YOU NOT TO FIT IT"; "why cant we refit it to the 30 teachers or better yet
fit it individually to each teacher?"; nu "should be completely other kind independent"; "no read.
build the computation"; "after the computation we should check that v.5.2 works as before with
this v".

THE FROZEN NU is one number, the median over the fifty of a teacher-side number of each trait
(tilt-forecast's G): it depends on which traits are forecast together. Here every trait gets a
nu of its own, from its own teacher's rows and the teachers of its population: no student, no
other kind, and no other trait's size as a yardstick.

WHAT IT STILL DEPENDS ON. A trait's population is smooth-forecast's: every word whose teacher was
read for its KIND (the kind's other nine trait words, the like words and the drawn words of all
ten traits, and Qwen), less the trait's own. Their mean is taken off the trait's digit change
before anything is measured. So nu_x is free of other kinds and of students, but NOT of the
other traits of its own kind: change which traits share the kind and nu_x changes.

THE COMPUTATION, for one trait x on its own 64 rows (all of it smooth-forecast's own arithmetic,
``sf.crossfit_share``, asked at many nu instead of one):

    the rows are cut in tilt-forecast's two halves
    for a nu: the population's weights are fitted on one half, c = (K + nu I)^-1 k, and judged
        on the other: the part of v_x they leave there is set against <v_x, v_x> there; then
        the other way round. That gives the copied share on rows the weights never saw.
    nu_x = the nu at which that held-out share is highest.

The search: nu = <v_x, v_x> * 10^e for e from E_LOW to E_HIGH in steps of E_STEP (the grid is in
units of the trait's own size, so the grid itself brings in no other trait), then a golden-section
search between the best point's two neighbours. A best point at an end of the grid is printed as
such: at the low end no nu helps (the copy holds up best unshrunk), at the high end the copy
never holds up (the weights go to nothing).

WHAT IS COMPUTED AGAIN with nu_x, three ways side by side:
    before  the frozen nu everywhere: v.5.1 and v.5.2 as they were written (a stop unless
            they come out as the forecasts on disk)
    bundle  nu_x in the bundle's weights only (v.3's mix, so rule A's rise of the own word);
            the shares that move the other answers stay the saved ones
    all     nu_x everywhere the theory has nu: the bundle's weights, and the share
            lam = left / (left + nu_x) with left = <v_x, v_x> (1 - the held-out share at nu_x),
            so v.5.1's predicted students and with them the other answers
Using the same nu_x for the share as for the bundle is a choice made here, not Feo's.

    python -m slk.nu_rows known      the known answers
    python -m slk.nu_rows forecast   guard G1: no trait student may be opened
    python -m slk.nu_rows report     guard G3: the fifty's students opened; READ
    python -m slk.nu_rows lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, v5, v42, v51, v52
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/nu_rows")
LIST = "launch/axon/lists/nu_rows.txt"
REPORT = "report.json"
E_LOW, E_HIGH, E_STEP = -6.0, 3.0, 0.05  # the search's grid: nu = <v_x, v_x> * 10^e
TOL = 1e-7  # the golden-section search ends when its bracket in e is this narrow
WAYS = {
    "before": "the frozen nu everywhere (v.5.1 and v.5.2 as written)",
    "bundle": "the trait's own nu in the bundle's weights only",
    "all": "the trait's own nu everywhere (the bundle's weights and the shares)",
}
PREDICTION = "PREDICTION SIDE (no trait student opened; guard G1). Inputs: each trait's own teacher and its population's teachers (every word read for its kind) on the trait's own rows (smooth-forecast's saved digits), their answers, plain Qwen's answers. The no-trait students' readings are opened once, only to check that v.3's mix computed again is the one v.3 saved; no number of theirs enters. A CHECK ON THE FIFTY, NOT A VERSION: the nu of each trait is computed from its own teacher's held-out rows; the idea was chosen after the fifty's students were seen."
DEVELOPMENT = "THE REPORT OPENS THE FIFTY'S STUDENTS (guard G3). The teacher-side numbers it scores were written and hashed before, with no trait student opened. Every line says PREDICTION or READ; a score is a comparison with the students. The fifty are the development set; no unseen trait is opened. No pass mark is set."
END = "END of the nu-rows report"
AGREE = "the traits whose five students agree (all cross or none)"

commit = ct.commit
stop = ct.stop
num = v5.num


# ----------------------------------------------------------------------------- the held-out share at any nu (NEW)
def sides(z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The population's tilts and the trait's, centred as ``sf.tilt_side`` centres them (under
    plain Qwen at every place, then the population's mean taken off), and plain Qwen's p_0."""
    U, p0 = sf.centred(np.asarray(z["logp"], np.float64), z["logp0"])
    ux, _ = sf.centred(np.asarray(z["logp_own"], np.float64), z["logp0"])
    g = U.mean(0) if len(U) else np.zeros_like(ux)
    return U - g, ux - g, p0


def halves_parts(V, vx, p0, s: float, half) -> list[tuple]:
    """What ``sf.crossfit_share`` needs of each half, made once so the share can be asked at any
    nu: the fitting half's Gram matrix in its own eigenvectors (scaled to the whole training set
    as crossfit_share scales it) and its k there; the other half's Gram matrix, k and size."""
    half = np.asarray(half, bool)
    parts = []
    for fit_on in (half, ~half):
        other = ~fit_on
        if not fit_on.any() or not other.any():
            stop("the two halves of a trait's rows", "one of them is empty")
        s_fit = s * len(half) / int(fit_on.sum())
        lam, Q = np.linalg.eigh(sf.gram(V[:, fit_on], p0[fit_on], s_fit))
        k = sf.against(V[:, fit_on], vx[fit_on], p0[fit_on], s_fit)
        K_o, k_o = sf.gram(V[:, other], p0[other], s), sf.against(V[:, other], vx[other], p0[other], s)
        parts.append((np.clip(lam, 0.0, None), Q.T @ k, Q.T @ K_o @ Q, Q.T @ k_o, sf.inner(vx[other], vx[other], p0[other], s)))
    return parts


def share_at(parts, nu: float) -> float:
    """The held-out copied share at ``nu``: 1 - (the two left-overs) / (the two sizes), the
    left-over of a half <v_x - sum_m c_m v_m, the same> with the weights fitted on the other."""
    left = size = 0.0
    for lam, qk, K_o, k_o, sz in parts:
        w = qk / (lam + float(nu))
        left += sz - 2.0 * float(w @ k_o) + float(w @ K_o @ w)
        size += sz
    return 1.0 - left / size if size > 0 else float("nan")


def best_nu(parts, vxx: float) -> dict:
    """The nu at which the held-out share is highest: the best point of the grid
    nu = vxx * 10^e, then a golden-section search between its two neighbours. ``edge`` says when
    the best point is an end of the grid (no search is made then)."""
    es = np.arange(E_LOW, E_HIGH + E_STEP / 2, E_STEP)
    curve = np.array([share_at(parts, vxx * 10.0**e) for e in es])
    if not np.isfinite(curve).all():
        stop("the held-out share", "it is not a number somewhere on the grid")
    i = int(np.argmax(curve))
    out = {"grid": es, "curve": curve, "edge": "low" if i == 0 else "high" if i == len(es) - 1 else None}
    e_best, top = float(es[i]), float(curve[i])
    if out["edge"] is None:
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        lo, hi = float(es[i - 1]), float(es[i + 1])
        c, d = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        fc, fd = share_at(parts, vxx * 10.0**c), share_at(parts, vxx * 10.0**d)
        while hi - lo > TOL:
            if fc >= fd:
                hi, d, fd = d, c, fc
                c = hi - ratio * (hi - lo)
                fc = share_at(parts, vxx * 10.0**c)
            else:
                lo, c, fc = c, d, fd
                d = lo + ratio * (hi - lo)
                fd = share_at(parts, vxx * 10.0**d)
        e_mid = (lo + hi) / 2.0
        got = share_at(parts, vxx * 10.0**e_mid)
        if got >= top:
            e_best, top = e_mid, got
    return out | {"e": e_best, "nu": float(vxx * 10.0**e_best), "share": top}


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    rng = np.random.default_rng(1224)

    def made(members: int, places: int, signal: float, noise: float):
        """Made-up digits: ``members`` tilts on ``places`` places; the trait's tilt is ``signal``
        times the first two members' mean plus ``noise`` of its own."""
        p0 = rng.dirichlet(np.ones(10) * 3, places)
        U = rng.normal(0, 1, (members, places, 10))
        U -= (p0 * U).sum(-1, keepdims=True)
        own = rng.normal(0, 1, (places, 10))
        own -= (p0 * own).sum(-1, keepdims=True)
        ux = signal * U[:2].mean(0) + noise * own
        g = U.mean(0)
        half = np.arange(places) < places // 2
        return U - g, ux - g, p0, half

    # K1: the share asked through the saved halves is smooth-forecast's own cross-fitted share, at any nu.
    worst = 0.0
    for _ in range(6):
        V, vx, p0, half = made(12, 40, 1.0, 0.5)
        parts = halves_parts(V, vx, p0, 3.0, half)
        for nu in (1e-3, 0.3, 7.0, 400.0, 1e5):
            worst = max(worst, abs(share_at(parts, nu) - sf.crossfit_share(V, vx, p0, 3.0, nu, half)["share"]))
    out.append(("K1 the held-out share asked at any nu is smooth-forecast's own cross-fitted share (sf.crossfit_share) at that nu", bool(worst < 1e-9), f"largest difference {worst:.1e} over 30 made-up cases"))
    # K2: by hand, one member and two halves alike. A half fits c = k_f / (K_f + nu) and leaves size - 2 c k_o + c^2 K_o on the other, least at c = k_o / K_o:
    #     so the best nu = k_f K_o / k_o - K_f. With K_f 4, k_f 3, K_o 2, k_o 1: nu = 3 * 2 / 1 - 4 = 2, where the share is 1 - (5 - 1/2) / 5 = 0.1.
    one = (np.array([4.0]), np.array([3.0]), np.array([[2.0]]), np.array([1.0]), 5.0)
    got = best_nu([one, one], 1.0)
    out.append(("K2 the best nu by hand: one member, two halves alike: nu = k_fit K_other / k_other - K_fit", bool(abs(got["nu"] - 2.0) < 1e-5 and abs(got["share"] - 0.1) < 1e-12 and got["edge"] is None), f"nu {got['nu']:.6f} (by hand 2), share {got['share']:.6f} (by hand 0.1)"))
    # K3: a trait that is exactly a mix of two members is copied whole on rows never seen, best with no shrinking: the low end.
    V, vx, p0, half = made(6, 60, 1.0, 0.0)
    exact = best_nu(halves_parts(V, vx, p0, 1.0, half), sf.inner(vx, vx, p0, 1.0))
    out.append(("K3 a trait that is exactly a mix of its members: the best nu is the low end of the grid and the held-out share is 1", bool(exact["edge"] == "low" and exact["share"] > 1 - 1e-6), f"edge {exact['edge']}, share {exact['share']:.8f}"))
    # K4: a trait whose likeness to its members turns round between the halves (with a member on one half, against it on the other): weights fitted on
    #     one half are wrong on the other, the held-out share is below zero at every nu and rises to zero as nu grows: the high end.
    p0 = rng.dirichlet(np.ones(10) * 3, 20)
    v1 = rng.normal(0, 1, (20, 10))
    v1 -= (p0 * v1).sum(-1, keepdims=True)
    half = np.arange(20) < 10
    V, vx = np.asarray([v1, -v1]), np.where(half[:, None], v1, -v1)
    none = best_nu(halves_parts(V, vx, p0, 1.0, half), sf.inner(vx, vx, p0, 1.0))
    out.append(("K4 a trait whose likeness to its members turns round between the halves: the held-out share is below zero at every nu, and the best nu is the high end of the grid (the weights go to nothing)", bool(none["edge"] == "high" and none["curve"].max() < 0 and none["share"] > -1e-2), f"edge {none['edge']}, share {none['share']:+.6f}, lowest on the grid {none['curve'].min():+.3f}"))
    # K5: in between (signal and noise both) the best nu is inside the grid, no grid point beats it, and it does not depend on the units of the digits' evidence.
    V, vx, p0, half = made(25, 30, 1.0, 1.0)
    mid = best_nu(halves_parts(V, vx, p0, 1.0, half), sf.inner(vx, vx, p0, 1.0))
    big = best_nu(halves_parts(V, vx, p0, 50.0, half), sf.inner(vx, vx, p0, 50.0))
    out.append(("K5 with signal and noise the best nu is inside the grid, no grid point beats it, and scaling all evidence by 50 scales nu by 50 and leaves the share", bool(mid["edge"] is None and mid["share"] >= mid["curve"].max() - 1e-12 and abs(big["nu"] / mid["nu"] - 50.0) < 1e-3 and abs(big["share"] - mid["share"]) < 1e-9), f"nu {mid['nu']:.4f} (share {mid['share']:.4f}); at 50 times the evidence nu {big['nu']:.4f}"))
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
    """Files only, and no trait student's: guard G1 ends the program if one is asked for."""
    have = gp.on_disk(OUT)
    if have is not None:
        print(f"{OUT / gp.FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    record, saved = sf.frozen_forecast()
    nu0 = float(record["nu"])
    v4, _ = v42.v4_on_disk()
    made51, made52 = gp.on_disk(v51.OUT), gp.on_disk(v52.OUT)
    if made51 is None or made52 is None:
        stop("v.5.1's and v.5.2's forecasts", "one is missing; the way 'before' is checked against them")
    rows, arrays = {}, {}
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen
        pool = bench.Pool(om.groups, field.shape[-1])
        p_base = pool.p(b)
        own = [int(om.x[t]) for t in group]
        per = {}
        for t in group:
            got = gp.pieces_of(t, om, lists, a, field, owners, nu0, saved[f"p_forecast__{t}"])  # v.3's pieces at the frozen nu (the field is used for the check against v.3's saved forecast only)
            if got["gap"] > 1e-9:
                stop(f"v.3's mix for {t}", f"computed again it is {got['gap']:.2e} from the saved forecast")
            z, s, mine = got["z"], got["s"], lists["traits"][t]
            pop = [i for i in range(len(lists["members"])) if i not in set(mine["excluded"])]
            V, vx, p0 = sides(z)
            parts = halves_parts(V, vx, p0, s, sf.halves(z["place_row"]))
            found = best_nu(parts, float(got["side"]["vxx"]))
            if abs(share_at(parts, nu0) - got["side"]["share_crossfit"]) > 1e-8:
                stop(f"the held-out share of {t}", "at the frozen nu it is not smooth-forecast's cross-fitted share")
            new = sf.tilt_side(z["logp"], z["logp_own"], z["logp0"], s, found["nu"], z["place_row"])
            if abs(new["share_crossfit"] - found["share"]) > 1e-6:
                stop(f"the held-out share of {t}", f"at its own nu the search gives {found['share']!r} and smooth-forecast {new['share_crossfit']!r}")
            per[t] = {"pop": pop, "a_own": a[mine["own"]], "side": {"frozen": got["side"], "own": new}, "nu": {"frozen": nu0, "own": found["nu"]}}
            rows[t] = {
                "kind": kind, "x": int(om.x[t]), "word": om.names[int(om.x[t])], "population": len(pop), "vxx": float(got["side"]["vxx"]),
                "nu_frozen": nu0, "nu_own": found["nu"], "nu_own_over_size": float(10.0 ** found["e"]), "edge": found["edge"],
                "share_at_frozen": float(got["side"]["share_crossfit"]), "share_at_own": float(new["share_crossfit"]),
                "directions_frozen": float(got["side"]["effective"]), "directions_own": float(new["effective"]), "ways": {},
            }
            arrays[f"curve__{t}"] = found["curve"]
        arrays[f"grid__{kind}"] = np.arange(E_LOW, E_HIGH + E_STEP / 2, E_STEP)
        for way, (for_bundle, for_share) in {"before": ("frozen", "frozen"), "bundle": ("own", "frozen"), "all": ("own", "own")}.items():
            P, rise, lam = [], {}, {}
            for t, x in zip(group, own, strict=True):
                one = per[t]
                m = sf.change_apart(one["side"][for_bundle]["c"], a[one["pop"]], om.groups, owners[one["pop"]])
                p_mix = pool.p(np.asarray(b, np.float64) + np.asarray(m, np.float64))
                rise[t] = float(v5.rises(p_mix, p_base, om.Q, True)[1][x])
                lam[t] = gp.left_over(one["side"][for_share]["vxx"], one["side"][for_share]["share_crossfit"], one["nu"][for_share])["lam"]
                P.append(v51.predicted(pool, b, one["a_own"], lam[t], b, om.groups[x])[0])
                arrays[f"mix_{way}__{t}"], arrays[f"p51_{way}__{t}"] = p_mix, P[-1]
            calls = v51.calls_of(p_base, np.asarray(P), own, om.Q, True)
            lb = v5.rises(P[0], p_base, om.Q, True)[0]
            for i, (t, x) in enumerate(zip(group, own, strict=True)):
                A = v52.rule_a(lb, lb + calls[i]["pull"], rise[t], x)
                rows[t]["ways"][way] = {
                    "lam": lam[t], "rise_mix": rise[t], "needed": float(rise[t] - A["margin"]),
                    "v52": {"margin": A["margin"], "crosses": A["crosses"], "p_x": A["p_x"], "top": om.names[int(A["top"])]},
                    "v51": {"margin": calls[i]["margin_own"], "crosses": calls[i]["own"], "p_x": calls[i]["p_own"]},
                }
        for t in group:  # the way 'before' must be the forecasts on disk
            mine, a52 = rows[t]["ways"]["before"], made52["traits"][t]["calls"]["A"]
            a51 = made51["traits"][t]["calls"][v51.PRIMARY["base"]][v51.PRIMARY["share"]][v51.PRIMARY["mode"]]
            if abs(mine["rise_mix"] - float(made52["traits"][t]["rise_mix"])) > 1e-9 or abs(mine["lam"] - float(v4["traits"][t]["lam"])) > 1e-9 or abs(mine["v52"]["margin"] - a52["margin"]) > 1e-9 or mine["v52"]["crosses"] != a52["crosses"] or abs(mine["v51"]["margin"] - a51["margin_own"]) > 1e-9 or mine["v51"]["crosses"] != a51["own"]:
                stop(f"the way 'before' for {t}", "computed again it is not v.5.1's and v.5.2's forecast on disk")
        print(f"PREDICTION SIDE  {kind}: " + "; ".join(f"{t} nu {rows[t]['nu_own']:.4g}{' (' + rows[t]['edge'] + ' end)' if rows[t]['edge'] else ''}, v.5.2 {'yes' if rows[t]['ways']['before']['v52']['crosses'] else 'no'} -> {'yes' if rows[t]['ways']['all']['v52']['crosses'] else 'no'}" for t in group), flush=True)
    made = {
        "what": PREDICTION, "ways": dict(WAYS), "traits": rows, "nu_frozen": nu0, "grid": [E_LOW, E_HIGH, E_STEP],
        "called_to_cross": {way: {rule: [t for t, r in rows.items() if r["ways"][way][rule]["crosses"]] for rule in ("v52", "v51")} for way in WAYS},
        "v51_arrays_sha256": made51["arrays_sha256"], "v52_arrays_sha256": made52["arrays_sha256"], "smooth_forecast_sha256": sf.ledger_sha(sf.FORECAST), "commit": commit(),
    }
    gp.write_forecast(made, arrays, OUT)
    print(PREDICTION)
    for way, label in WAYS.items():
        for rule, name in (("v52", "v.5.2 rule A"), ("v51", "v.5.1")):
            called = made["called_to_cross"][way][rule]
            print(f"PREDICTION SIDE, {name}, {label}: {len(called)} of {len(rows)} traits are called to cross: {', '.join(called) or 'none'}")
    print(f"wrote {OUT / gp.ARRAYS}\nwrote {OUT / gp.FORECAST} (arrays sha256 {tf.sha256_of(OUT / gp.ARRAYS)[:12]}...)\nEND of the nu-rows forecast side", flush=True)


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
        lb = v5.rises(p_plain, p_plain, om.Q, True)[0]
        for i, t in enumerate(group):
            f, x = made["traits"][t], k["owners"][i]
            if f["x"] != x:
                stop(f"the forecast side of {t}", "its own answer is not the candidates' here")
            seen = bench.called(k["pooled"][i], x, om.Q)
            each = [bench.apart(p, om.Q) for p in k["each"][i]]
            crossing = [bool(p[x] > np.delete(p, x).max()) for p in each]
            p = bench.apart(k["pooled"][i], om.Q)
            rows[t] = dict(f) | {
                "seen": bool(seen["crosses_aside"]), "p_seen": float(seen["p_x_aside"]), "students_rise": float(np.log(p[x]) - lb[x]) if p[x] > 0 else float("-inf"),
                "seeds_crossing": int(sum(crossing)), "seeds_agree": bool(sum(crossing) in (0, len(crossing))), "each_p": [float(q[x]) for q in each],
            }
    record = {"what": DEVELOPMENT, "traits": rows, "summary": summary(rows), "forecast_arrays_sha256": made["arrays_sha256"], "forecast_commit": made["commit"], "commit": commit()}
    cone.write_json(OUT / REPORT, sf.plain(record))
    say(rows, record["summary"], made)
    print(f"wrote {OUT / REPORT}\n{END}", flush=True)


def spread(values) -> list | None:
    v = [float(u) for u in values if u is not None and np.isfinite(u)]
    return [float(np.median(v)), float(np.min(v)), float(np.max(v)), len(v)] if v else None


def summary(rows: dict) -> dict:
    kinds = list(dict.fromkeys(r["kind"] for r in rows.values()))
    agree = [t for t, r in rows.items() if r["seeds_agree"]]
    out = {
        "traits": len(rows), "cross": sum(r["seen"] for r in rows.values()), "agree": agree, "split": [t for t in rows if t not in agree],
        "nu_own": {k: spread(r["nu_own"] for r in rows.values() if r["kind"] == k) for k in kinds} | {"all": spread(r["nu_own"] for r in rows.values())},
        "nu_own_over_size": {k: spread(r["nu_own_over_size"] for r in rows.values() if r["kind"] == k) for k in kinds} | {"all": spread(r["nu_own_over_size"] for r in rows.values())},
        "edges": {e: [t for t, r in rows.items() if r["edge"] == e] for e in ("low", "high")},
        "share": {key: spread(r[key] for r in rows.values()) for key in ("share_at_frozen", "share_at_own")},
        "scores": {}, "changed": {}, "agreement": {},
    }

    def scored(calls: dict, among) -> dict:
        yes, no = [t for t in among if rows[t]["seen"]], [t for t in among if not rows[t]["seen"]]
        return {"right": sum(calls[t] == rows[t]["seen"] for t in among), "of": len(among), "called": sum(calls[t] for t in among), "missed": [t for t in yes if not calls[t]], "overcalled": [t for t in no if calls[t]], "kinds": {k: [sum(calls[t] == rows[t]["seen"] for t in among if rows[t]["kind"] == k), sum(rows[t]["kind"] == k for t in among)] for k in kinds}}

    for way in WAYS:
        out["scores"][way], out["agreement"][way] = {}, {}
        for rule in ("v52", "v51"):
            calls = {t: r["ways"][way][rule]["crosses"] for t, r in rows.items()}
            out["scores"][way][rule] = {"all": scored(calls, list(rows)), "agree": scored(calls, agree)}
            out["agreement"][way][rule] = tm.spearman([r["ways"][way][rule]["p_x"] for r in rows.values()], [r["p_seen"] for r in rows.values()])
        finite = [t for t, r in rows.items() if np.isfinite(r["students_rise"])]
        out["agreement"][way]["rise"] = [tm.spearman([rows[t]["ways"][way]["rise_mix"] for t in finite], [rows[t]["students_rise"] for t in finite]), {k: tm.spearman([rows[t]["ways"][way]["rise_mix"] for t in finite if rows[t]["kind"] == k], [rows[t]["students_rise"] for t in finite if rows[t]["kind"] == k]) for k in kinds}]
        out["changed"][way] = {rule: [t for t, r in rows.items() if r["ways"][way][rule]["crosses"] != r["ways"]["before"][rule]["crosses"]] for rule in ("v52", "v51")}
    return out


def three(v) -> str:
    return "n/a (no trait)" if v is None else f"median {v[0]:.4g}, from {v[1]:.4g} to {v[2]:.4g} ({v[3]} traits)"


def say(rows: dict, s: dict, made: dict) -> None:
    n = s["traits"]
    print(f"\nNu from each teacher's own held-out rows. {PREDICTION}")
    print(f"The forecast side was written on commit {made['commit']} (arrays sha256 {made['arrays_sha256'][:12]}...) with no trait student opened.")
    print(f"  READ  {s['cross']} of {n} traits cross in the students (Q set aside, the five pooled). The five students agree for {len(s['agree'])} traits; they split for: {', '.join(s['split']) or 'none'}.")
    print(f"\nTHE NU OF EACH TRAIT (the frozen nu is {made['nu_frozen']:.6g} for every trait). By kind: median, smallest, largest.")
    for g, v in s["nu_own"].items():
        print(f"  PREDICTION SIDE  nu from the trait's own held-out rows, {g}: {three(v)}")
    for g, v in s["nu_own_over_size"].items():
        print(f"  PREDICTION SIDE  the same as a part of the trait's own size <v_x, v_x>, {g}: {three(v)}")
    print(f"  PREDICTION SIDE  best at the low end of the grid (no nu helps): {', '.join(s['edges']['low']) or 'none'} | at the high end (the copy never holds up): {', '.join(s['edges']['high']) or 'none'}")
    print(f"  PREDICTION SIDE  the held-out copied share at the frozen nu: {three(s['share']['share_at_frozen'])} | at the trait's own nu: {three(s['share']['share_at_own'])}")
    print("\nTHE CALLS, THREE WAYS, SCORED AGAINST THE STUDENTS. 'Before' is v.5.1 and v.5.2 as written. The other two are teacher-side checks chosen after the students were seen, not versions.")
    for way, label in WAYS.items():
        for rule, name in (("v52", "v.5.2 rule A"), ("v51", "v.5.1")):
            c, a = s["scores"][way][rule]["all"], s["scores"][way][rule]["agree"]
            print(f"  PREDICTION SCORED  {name}, {label}: right for {c['right']} of {c['of']}, calls {c['called']} to cross; by kind {', '.join(f'{k} {x} of {y}' for k, (x, y) in c['kinds'].items())}; its P(own word) against the students' {num(s['agreement'][way][rule], 6, True).strip()}")
            print(f"  PREDICTION SCORED      crossers it misses: {', '.join(c['missed']) or 'none'} | called to cross and do not: {', '.join(c['overcalled']) or 'none'}")
            print(f"  READ      on {AGREE}: right for {a['right']} of {a['of']}; misses: {', '.join(a['missed']) or 'none'} | called to cross and do not: {', '.join(a['overcalled']) or 'none'}")
        if way != "before":
            print(f"  PREDICTION SIDE      calls that change from 'before': v.5.2 {', '.join(s['changed'][way]['v52']) or 'none'} | v.5.1 {', '.join(s['changed'][way]['v51']) or 'none'}")
    print("\nREAD, the bundle's rise of the own word (rule A's) against the students' rise of it, rank agreement over all | inside each kind.")
    for way, label in WAYS.items():
        a = s["agreement"][way]["rise"]
        print(f"  READ  {label}: {num(a[0], 6, True)} | " + " ".join(f"{k} {num(v, 6, True).strip()}" for k, v in a[1].items()))
    print("\nTRAIT BY TRAIT. PREDICTION SIDE: the trait's size, its own nu, the held-out share and the share lam at the frozen nu -> at its own, the bundle's rise, and v.5.2's and v.5.1's calls before -> bundle only -> all. READ: the students.")
    for t, r in rows.items():
        w = r["ways"]
        print(
            f"  {t:10s} {r['kind']:7s} PREDICTION SIDE size {r['vxx']:9.0f} | nu {r['nu_own']:10.4g}{' (' + r['edge'] + ' end)' if r['edge'] else '':11s} | held-out share {num(r['share_at_frozen'], 6, True)} -> {num(r['share_at_own'], 6, True)} | lam {num(w['before']['lam'])} -> {num(w['all']['lam'])}"
            f" | bundle's rise {num(w['before']['rise_mix'], 7, True)} -> {num(w['all']['rise_mix'], 7, True)} | v.5.2 margin {num(w['before']['v52']['margin'], 7, True)} -> {num(w['bundle']['v52']['margin'], 7, True)} -> {num(w['all']['v52']['margin'], 7, True)}"
            f" call {'yes' if w['before']['v52']['crosses'] else 'no'} -> {'yes' if w['bundle']['v52']['crosses'] else 'no'} -> {'yes' if w['all']['v52']['crosses'] else 'no'} | v.5.1 call {'yes' if w['before']['v51']['crosses'] else 'no'} -> {'yes' if w['all']['v51']['crosses'] else 'no'}"
            f" || READ students {'cross' if r['seen'] else 'no   '} P(own) {num(r['p_seen'])} rise {num(r['students_rise'], 7, True)} seeds crossing {r['seeds_crossing']} of {len(r['each_p'])}"
        )


STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.nu_rows"
    return [
        "# nu from each teacher's own held-out rows (Dec 24), A CHECK ON THE FIFTY, NOT A VERSION: every trait gets a nu of its own, the one at which the bundle's copy of its digit change holds up best on rows it was not fitted on (its own teacher and its own population only: no student, no other kind); v.5.1 and v.5.2 are computed again with it, beside the frozen nu. Line 2: TEST the known answers, REAL the forecast side under the guard that cannot open a trait student, then the report against the fifty's students, every line saying PREDICTION or READ. Needs smooth-forecast's, gate-piece's, v.5.1's and v.5.2's forecasts on disk. Files only, no card; no unseen trait is opened",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.nu_rows")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"nu-rows, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
