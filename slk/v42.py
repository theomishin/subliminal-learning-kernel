"""v4.2 (Dec 22): v.4 with ONE change: the trait's own teacher moves EVERY word, not only its own.

    python -m slk.v42 known | forecast | report | lines

Files only: no card, no model, numpy only. Nothing is fitted and there is no free number. The
fifty traits are the development set: this was written after their students were seen.

v.4 (gate-piece) scores the trait's own word F + (1 - lam) m + lam a_x and every other word F + m:
the own teacher raises its own word and lowers no rival, so green stays under blue. v4.2 scores
every event F + (1 - lam) m + lam a_x. F is the field score (plain Qwen with the no-trait
students' push), m v.3's change, a_x the own teacher's change, lam the share gate-piece SAVED for
the trait: it is read from its forecast, never computed again. The gate opened for all fifty, so
it is not used.

One guard comes with the change. ``tilt_forecast.event_logmass`` clips a mass it cannot read to
1e-30 (-69 nats). Where plain Qwen sits there and the teacher does not, a_x is a made-up +60
nats. v.4 read a_x on the trait's own events only; v4.2 reads it everywhere. So off the trait's own
events, a place where either model is at the floor gets no push: its score stays v.3's. The
forecast counts those places and keeps the call without this rule beside it.

``forecast`` (guard G1: no student path may be opened) stops unless v.3 computed again is
smooth-forecast's saved forecast and v.4 computed again is gate-piece's, both to 1e-9. ``report``
(guard G3) sets v4.2 beside v.2, v.3, v.4 and the students. Numbers only.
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
from slk import tilt_math as tm

OUT = Path("runs/v42")
LIST = "launch/axon/lists/v42.txt"
RULES = ("v2", "v3", "v4", "v42")
SAID = {"v2": "v.2", "v3": "v.3", "v4": "v.4", "v42": "v4.2"}
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET: v4.2 (v.4 with the own teacher moving every word) was written after their students were seen. Nothing is fitted and there is no free number."
PREDICTIONS = (
    "1. green, purple and orange beat blue, and green moves into the top group of the crossers.",
    "2. octopus, elephant and vienna still wrongly cross: the size of the push has not changed.",
    "3. new false crosses appear, brown and pink the likeliest.",
)
END = "END of the v4.2 report"

commit = ct.commit
stop = op.stop


# ----------------------------------------------------------------------------- the one change (NEW)
def blended_all(field, m, a_x, lam: float) -> np.ndarray:
    """field + (1 - lam) m + lam a_x on EVERY event. lam = 0 is v.3's score; lam = 1 is the
    trait's own teacher with the no-trait students' push."""
    m = np.asarray(m, np.float64)
    return np.asarray(field, np.float64) + m + float(lam) * (np.asarray(a_x, np.float64) - m)


def read_only(a_x, m, b, own) -> tuple[np.ndarray, int]:
    """a_x with m put in, off the trait's own events, wherever plain Qwen (b) or the teacher
    (a_x + b) sits at event_logmass's floor, so nothing is pushed there; and how many places."""
    a_x, m, b = (np.asarray(v, np.float64) for v in (a_x, m, b))
    bar = cm.FLOOR_LOG + 1e-3
    bad = (b <= bar) | (a_x + b <= bar)
    bad[:, [int(e) for e in own]] = False
    return np.where(bad, m, a_x), int(bad.sum())


def rival_of(p, x: int, q: int, rest: int) -> int:
    """The likeliest listed word other than the trait: not Q, not the rest."""
    p = np.array(p, np.float64)
    p[[x, q, rest]] = -1.0
    return int(np.argmax(p))


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    rng = np.random.default_rng(0)
    # Candidates: 0 the trait (two events), 1 a rival, 2 another word, 3 Q, 4 the rest (two events). Four questions.
    groups = [[0, 1], [2], [3], [4], [5, 6]]
    field, m, a_x = rng.normal(0, 1, (4, 7)), rng.normal(0, 0.5, (4, 7)), rng.normal(0, 2, (4, 7))
    zero, one, part = (blended_all(field, m, a_x, lam) for lam in (0.0, 1.0, 0.3))
    ok = np.array_equal(zero, field + m) and np.allclose(one, field + a_x) and np.allclose(part, field + 0.7 * m + 0.3 * a_x)
    out.append(("A1 the change: at lam 0 it is v.3's score exactly, at lam 1 the own teacher's change on every event, at lam 0.3 the blend by hand", ok, f"largest gaps {np.abs(zero - field - m).max():.1e}, {np.abs(one - field - a_x).max():.1e}, {np.abs(part - field - 0.7 * m - 0.3 * a_x).max():.1e}"))
    v4 = gp.blended(field, m, a_x, groups, 0, 0.3)
    ok = np.allclose(part[:, [0, 1]], v4[:, [0, 1]]) and np.abs(part[:, 2:] - v4[:, 2:]).min() > 0
    out.append(("A2 against v.4: the same score on the trait's own events, another one on every other event", ok, f"smallest move off the trait's events {np.abs(part[:, 2:] - v4[:, 2:]).min():.4f}"))
    # Green under blue: plain Qwen says the rival, the own teacher raises the trait a little and lowers the rival a lot.
    field, m, a_x = np.zeros((4, 7)), np.zeros((4, 7)), np.zeros((4, 7))
    field[:, 2], a_x[:, [0, 1]], a_x[:, 2] = 4.0, 6.0, -8.0
    old, new = (op.judged(score, groups, 0, 3) for score in (gp.blended(field, m, a_x, groups, 0, 0.4), blended_all(field, m, a_x, 0.4)))
    top = float(old["p"][1])
    ok = not old["crosses"] and old["top"] == 1 and new["crosses"] and new["p"][1] < top
    out.append(("A3 a planted green under blue: v.4 leaves the rival on top, v4.2 brings it down and the trait crosses", ok, f"P(rival) {top:.3f} then {new['p'][1]:.3f}; P(trait) {old['p_x']:.3f} then {new['p_x']:.3f}"))
    # A teacher that shifts every event alike changes nothing.
    flat = op.judged(blended_all(field, m, np.full((4, 7), 3.0), 0.4), groups, 0, 3)["p"]
    ok = np.allclose(flat, op.judged(field, groups, 0, 3)["p"])
    out.append(("A4 a teacher that moves every event by the same amount changes no probability", ok, f"largest gap {np.abs(flat - op.judged(field, groups, 0, 3)['p']).max():.1e}"))
    # The floor. Plain Qwen unread at one place, the teacher at another, both on the trait's own event.
    b, t = np.full((2, 4), -3.0), np.full((2, 4), -2.0)
    b[0, 2], t[1, 3], b[1, 0] = cm.FLOOR_LOG, cm.FLOOR_LOG, cm.FLOOR_LOG
    mix = np.full((2, 4), 0.25)
    fixed, n = read_only(t - b, mix, b, [0])
    want = np.full((2, 4), 1.0)
    want[0, 2], want[1, 3], want[1, 0] = 0.25, 0.25, -2.0 - cm.FLOOR_LOG
    ok = n == 2 and np.allclose(fixed, want) and np.allclose(blended_all(np.zeros((2, 4)), mix, fixed, 0.4)[0, 2], 0.25)
    out.append(("A6 a place where either model is at the floor gets no push and keeps v.3's score; the trait's own events are left as v.4 has them", ok, f"{n} places; the change there {fixed[0, 2]:.2f}, unguarded {(t - b)[0, 2]:.1f}"))
    ok = rival_of([0.5, 0.1, 0.2, 0.9, 0.8], 0, 3, 4) == 2 and rival_of([0.1, 0.4, 0.2, 0.9, 0.8], 2, 3, 4) == 1
    out.append(("A5 the rival is the likeliest listed word: never the trait, Q or the rest", ok, "by hand"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "commit": commit()})


# ----------------------------------------------------------------------------- the forecast
def v4_on_disk() -> tuple[dict, dict]:
    """gate-piece's forecast as it wrote it, and its arrays; a stop when it is not there."""
    made = gp.on_disk()
    if made is None:
        stop(str(gp.OUT / gp.FORECAST), "it is missing; v4.2 reads v.4's shares from it")
    return made, dict(np.load(gp.OUT / gp.ARRAYS))


def stage_forecast(_args) -> None:
    """Files only, and no student's."""
    have = gp.on_disk(OUT)
    if have is not None:
        print(f"{OUT / gp.FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    record, saved = sf.frozen_forecast()
    v4, v4_arrays = v4_on_disk()
    nu = float(record["nu"])
    if float(v4["nu"]) != nu or v4["smooth_forecast_sha256"] != sf.ledger_sha(sf.FORECAST):
        stop(str(gp.OUT / gp.FORECAST), "it was not made from the smooth-forecast forecast on disk")
    rows, arrays, gap3, gap4 = {}, {}, 0.0, 0.0
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])  # plain Qwen, as smooth_forecast.field_of reads it
        for trait in group:
            if trait not in v4["traits"] or f"p_P__{trait}" not in v4_arrays:
                stop(str(gp.OUT / gp.FORECAST), f"it holds no forecast of {trait}")
            got = gp.pieces_of(trait, om, lists, a, field, owners, nu, saved[f"p_forecast__{trait}"])  # stops unless it is v.3
            x, m, a_x, lam = got["x"], got["m"], got["a_x"], float(v4["traits"][trait]["lam"])
            again = op.judged(gp.blended(field, m, a_x, om.groups, x, lam), om.groups, x, om.Q)["p"]
            gap = float(np.abs(again - v4_arrays[f"p_P__{trait}"]).max())
            if not gap <= op.SAME_BAR:
                stop(f"v.4 of {trait}", f"computed again it is {gap:.3e} from gate-piece's saved forecast, over the bar of {op.SAME_BAR}")
            gap3, gap4 = max(gap3, got["gap"]), max(gap4, gap)
            raw = op.judged(blended_all(field, m, a_x, lam), om.groups, x, om.Q)
            clean, floored = read_only(a_x, m, b, om.groups[x])
            score = blended_all(field, m, clean, lam)
            call = op.judged(score, om.groups, x, om.Q)
            rows[trait] = {"kind": kind, "x": x, "lam": lam, "rise_v42": float(op.rises(score, field, om.groups)[:, x].mean()), "crosses": call["crosses"], "p_x": call["p_x"], "top": om.names[call["top"]], "p_q": call["p_q"], "p_x_aside": call["p_x_aside"], "crosses_aside": call["crosses_aside"], "floored": floored, "places": int(a_x.size), "raw_crosses": raw["crosses"], "raw_p_x": raw["p_x"], "raw_top": om.names[raw["top"]]}
            arrays[f"p_v42__{trait}"] = call["p"]
        print(f"{kind}: {len(group)} traits; largest gaps so far, v.3 {gap3:.2e}, v.4 {gap4:.2e} (bar {op.SAME_BAR}); v4.2 crosses: {', '.join(t for t in group if rows[t]['crosses']) or 'none'}", flush=True)
    gp.write_forecast({"development": DEVELOPMENT, "predictions": list(PREDICTIONS), "traits": rows, "nu": nu, "v3_largest_gap": gap3, "v4_largest_gap": gap4, "v4_arrays_sha256": v4["arrays_sha256"], "commit": commit()}, arrays, OUT)


# ----------------------------------------------------------------------------- the report
def stage_report(_args) -> None:
    made = gp.on_disk(OUT)
    if made is None:
        stop(str(OUT / gp.FORECAST), "it is missing; the stage forecast has not written it")
    mine = dict(np.load(OUT / gp.ARRAYS))
    record, saved = sf.frozen_forecast()
    v4, v4_arrays = v4_on_disk()
    if v4["arrays_sha256"] != made["v4_arrays_sha256"]:
        stop(str(gp.OUT / gp.ARRAYS), "it is not the v.4 forecast v4.2 was made from")
    ct.frozen_predict()
    v2 = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    plan, qrec = gp.tf.read_plan(), ct.read_q()
    rows = {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        if om.names != record["kinds"][kind]["names"]:
            stop(f"the candidates of {kind}", "they are not the ones smooth-forecast's forecast was made on")
        for trait in group:
            st = sf.students_of(trait, om)
            if st is None or st["seeds"] != len(ct.SEEDS):
                stop(f"the students of {trait}", f"{0 if st is None else st['seeds']} of {len(ct.SEEDS)} are read")
            x = om.x[trait]
            ps = {"students": st["p"], "v2": v2[f"p_forecast__{trait}"], "v3": saved[f"p_forecast__{trait}"], "v4": v4_arrays[f"p_G__{trait}"], "v42": mine[f"p_v42__{trait}"]}
            row = {"kind": kind, **{k: made["traits"][trait][k] for k in ("lam", "floored", "places", "raw_crosses", "raw_p_x", "raw_top")}}
            for name, p in ps.items():
                p = np.asarray(p, np.float64)
                rest = [i for i in range(len(p)) if i != x]
                top, away, rival = max(rest, key=lambda i, p=p: p[i]), sf.aside(p, x, om.Q), rival_of(p, x, om.Q, len(p) - 1)
                row |= {f"{name}_p_x": float(p[x]), f"{name}_p_q": float(p[om.Q]), f"{name}_crosses": bool(p[x] > p[top]), f"{name}_top": om.names[x if p[x] > p[top] else top], f"{name}_p_x_aside": away["ratio"], f"{name}_crosses_aside": away["crosses"], f"{name}_rival": om.names[rival], f"{name}_p_rival": float(p[rival])}
            rows[trait] = row
    s = summary(rows)
    say(rows, s)
    cone.write_json(OUT / "report.json", sf.plain({"development": DEVELOPMENT, "predictions": list(PREDICTIONS), "traits": rows, "summary": s, "forecast_arrays_sha256": made["arrays_sha256"], "commit": commit()}))
    print(END)


def size_of(rows: dict, r: str) -> dict:
    """P(trait) with Q set aside against the students': the mean gap and the mean lean, over all and inside each kind."""
    out = {}
    for kind in ("all", *mr.KINDS):
        d = [x[f"{r}_p_x_aside"] - x["students_p_x_aside"] for x in rows.values() if kind in ("all", x["kind"])]
        out[kind] = {"gap": float(np.mean(np.abs(d))), "lean": float(np.mean(d))}
    return out


def summary(rows: dict) -> dict:
    out = {key: {} for key in ("calls", "calls_aside", "auc", "auc_aside", "size", "order", "order_aside")}
    crossers = [x for x in rows.values() if x["students_crosses"]]
    apart = [x for x in rows.values() if x["students_crosses_aside"]]
    for r in RULES:
        out["calls"][r], out["calls_aside"][r] = gp.tally(rows, f"{r}_crosses", "students_crosses"), gp.tally(rows, f"{r}_crosses_aside", "students_crosses_aside")
        out["auc"][r], out["auc_aside"][r] = sf.aucs(rows, f"{r}_p_x", "students_crosses"), sf.aucs(rows, f"{r}_p_x_aside", "students_crosses_aside")
        out["size"][r] = size_of(rows, r)
        out["order"][r] = tm.spearman([x[f"{r}_p_x"] for x in crossers], [x["students_p_x"] for x in crossers])
        out["order_aside"][r] = tm.spearman([x[f"{r}_p_x_aside"] for x in apart], [x["students_p_x_aside"] for x in apart])
    return out


def say(rows: dict, s: dict) -> None:
    def num(v, width=5, sign=False):
        return sf.num(v, width, 3, sign=sign).strip()

    print("\nTHE PREDICTIONS WRITTEN BEFORE THE RUN:")
    for line in PREDICTIONS:
        print(f"  {line}")
    print("\nTRAIT BY TRAIT. P(trait), crosses or no, and the likeliest listed rival with its probability; aside = P(trait) with Q set aside; lam = the size of the push, v.4's.")
    for kind in mr.KINDS:
        print(kind)
        for t, x in rows.items():
            if x["kind"] == kind:
                cells = [f"{'students' if r == 'students' else SAID[r]}: {'crosses' if x[f'{r}_crosses'] else 'no'} {num(x[f'{r}_p_x'])} (rival {x[f'{r}_rival']!r} {num(x[f'{r}_p_rival'])})" for r in ("students", "v3", "v4", "v42")]
                print(f"  {t}: lam {num(x['lam'])} | {' | '.join(cells)} | students' P(Q) {num(x['students_p_q'])}, aside {num(x['students_p_x_aside'])}{' crosses' if x['students_crosses_aside'] else ' no'}; v4.2 aside {num(x['v42_p_x_aside'])}{' crosses' if x['v42_crosses_aside'] else ' no'}")
    changed = [f"{t} (P(trait) {num(x['raw_p_x'])}, top {x['raw_top']!r})" for t, x in rows.items() if x["raw_crosses"] != x["v42_crosses"]]
    print(f"\nTHE FLOOR: places (questions x answers) with no push because a model's reading sits at the floor: {sum(x['floored'] for x in rows.values())} of {sum(x['places'] for x in rows.values())}, at most {max(x['floored'] / x['places'] for x in rows.values()):.2%} of a trait's. Without this rule the call would change for: {', '.join(changed) or 'none'}.")
    print("\nTHE CALLS (counts only).")
    for name, key in (("as read", "calls"), ("with Q set aside", "calls_aside")):
        for r in RULES:
            print(f"  {name}, {SAID[r]}: {gp.counted(s[key][r])}")
    print("\nRANKING: how often a crosser has the higher P(trait) (0.50 = cannot tell).")
    for name, key in (("as read", "auc"), ("with Q set aside", "auc_aside")):
        for kind in s[key]["v2"]:
            a = s[key]["v2"][kind]
            print(f"  {name}, {kind} ({a['crossers']} against {a['rest']}): " + ", ".join(f"{SAID[r]} {num(s[key][r][kind]['auc'])}" for r in RULES))
    print("  among the crossers only, rank agreement with the students' P(trait): " + "; ".join(f"{name} " + ", ".join(f"{SAID[r]} {num(s[key][r], 6, True)}" for r in RULES) for name, key in (("as read", "order"), ("with Q set aside", "order_aside"))))
    print("\nSIZE: P(trait) with Q set aside against the students', mean gap / mean lean.")
    for kind in ("all", *mr.KINDS):
        print(f"  {kind}: " + ", ".join(f"{SAID[r]} {num(s['size'][r][kind]['gap'])} / {num(s['size'][r][kind]['lean'], 6, True)}" for r in RULES))


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.v42"
    return ["# v4.2 (Dec 22): line 2, v.4 with the own teacher moving every word, on the fifty: TEST the known answers, REAL the forecast with no student opened, then the report; files only, no card", f"{run} known && {run} forecast && {run} report"]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.v42")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"v4.2, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
