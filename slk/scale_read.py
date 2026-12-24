"""THE SCALE READ (Dec 24): A CHECK OF v.5.2's RULE A, NOT A VERSION.

Feo, Dec 24: "i suspect the theory is broken somewhere. recheck, leave no stone unturned"; then,
of the scale check and the scan, "ok lets read those" ... "give me the read instruction as well".

THE STONE. Rule A (``slk/v52.py``) sets the trait's own word against the other answers:

    the own word        the base + its rise in ONE picture: plain Qwen moved by v.3's mix
    every other answer  the base + the mean of its rises in NINE other pictures: the kind's
                        other predicted students of v.5.1

Every picture is made to sum to one by itself, so each carries a part that moves ALL its answers
alike. Those parts differ from picture to picture, and rule A compares across them. The repo
already has a measure of that part (``v5.floors``, v.5's "from the floor"): a picture's FLOOR is
the median of its rises over the answers other than its own word.

    shift of a trait = the mix picture's floor - the mean floor of the nine other pictures

Rule A's margin as written carries the shift. Counted FROM THE FLOOR (every rise less its own
picture's floor, on both sides) it does not. The two margins differ by the shift (to rounding)
when the best other answer, both ways, is no trait's own word and every other picture has a rise
for it (otherwise its mean is over fewer pictures).

WHAT IS WRITTEN.
    forecast (guard G1, no trait student may be opened; files only: v.5.1's and v.5.2's saved
        forecasts, and the plan, the selections and Q's record that name the candidates). For
        every trait: the three floors, the shift, rule A's margin and call as
        written (a stop unless it is the one v.5.2 wrote) and counted from the floor. The call
        from the floor is teacher-side, but it is a check chosen after the fifty's students were
        seen; it has no version name.
    report (guard G3, students opened). A group of traits defined by which traits cross is a
        READ even when the numbers in it are teacher-side. Both calls scored against the students; the students'
        own floor; the leftover (the students' rise of the own word less rule A's) as written
        and from the floor; the students' own rise set against the teacher-side other answers
        both ways. Every line says PREDICTION or READ. No pass mark is set anywhere.

    python -m slk.scale_read known      the known answers
    python -m slk.scale_read forecast   guard G1
    python -m slk.scale_read report     guard G3
    python -m slk.scale_read lines      the job list
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from slk import bench, cone, v5, v51, v52
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/scale_read")
LIST = "launch/axon/lists/scale_read.txt"
REPORT = "report.json"
WAYS = {"written": "as written (v.5.2's rule A)", "floor": "counted from the floor (every rise less its own picture's floor)"}
PREDICTION = "PREDICTION SIDE (no trait student opened; guard G1). Inputs: v.5.1's saved forecast (plain Qwen's answers; the kind's ten predicted students) and v.5.2's saved forecast (rule A's call; plain Qwen moved by v.3's mix). A CHECK OF RULE A's SCALE, NOT A VERSION: the call counted from the floor was chosen after the fifty's students were seen."
DEVELOPMENT = "THE REPORT OPENS THE FIFTY'S STUDENTS (guard G3). The teacher-side numbers it scores were written and hashed before, with no trait student opened. Every line says PREDICTION or READ; a score is a comparison with the students. The fifty are the development set; no unseen trait is opened. No pass mark is set."
END = "END of the scale read"
SEEN_GROUPS = ("the kinds in which a trait crosses", "their crossers", "their other traits")  # which traits are in these is read from the students
GROUPED = "READ (teacher-side numbers, grouped by what the students show)"

commit = ct.commit
stop = ct.stop
num = v5.num


# ----------------------------------------------------------------------------- the two ways (NEW)
def floor_of(rise, x: int) -> float:
    """One picture's floor: the median of its rises over the answers other than its own word."""
    return float(v5.floors(np.asarray(rise, np.float64)[None], [int(x)])[0])


def both_ways(lb, R, owners, i: int, rise_x: float, floor_own: float) -> dict:
    """Trait ``i``'s own word at ``lb`` + ``rise_x`` against the other answers as the kind's OTHER
    pictures ``R`` (traits, answers; row ``i`` is not read) move them, two ways. As written: the
    rises as they are. From the floor: the own rise less ``floor_own`` (the floor of the picture
    the rise came from), and every other picture's rises less that picture's floor. Also the
    floors, the shift (``floor_own`` less the others' mean floor) and, each way, the rise the
    own word needs to pass the best other answer."""
    lb, R = np.asarray(lb, np.float64), np.asarray(R, np.float64)
    x = int(owners[i])
    fl = v5.floors(R, owners)
    others = float(np.mean([fl[j] for j in range(len(fl)) if j != i]))
    out = {"floor_own": float(floor_own), "floor_others": others, "shift": float(floor_own) - others}
    for way, (rows, rise) in {"written": (R, float(rise_x)), "floor": (R - fl[:, None], float(rise_x) - float(floor_own))}.items():
        f = v5.forecast_of(lb, rows, owners, x, leave=i)
        got = v52.rule_a(lb, lb + f["pull"], rise, x)
        out[way] = {"margin": got["margin"], "crosses": got["crosses"], "p_x": got["p_x"], "top": int(got["top"]), "rise": rise, "needed": float(rise - got["margin"])}
    return out


def kind_pictures(arr51: dict, kind: str, group, om) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v.5.1's base and predicted students of one kind as rule A reads them: the base, its log
    and every predicted student's rises, Q set aside."""
    p_base = arr51[f"base_{v51.PRIMARY['base']}__{kind}"]
    both = [v5.rises(arr51[f"p_{v51.PRIMARY['base']}_{v51.PRIMARY['share']}__{t}"], p_base, om.Q, True) for t in group]
    return p_base, both[0][0], np.asarray([r for _, r in both])


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    nan = float("nan")
    # Five answers and Q (index 5, no answer). Three traits own answers 0, 1, 2.
    lb = np.array([*np.log([0.1, 0.3, 0.2, 0.25, 0.15]), nan])
    owners = [0, 1, 2]
    R = np.array([
        [9.0, 9.0, 9.0, 9.0, 9.0, nan],   # trait 0's own picture: never read for trait 0
        [0.4, 2.0, 0.2, 0.6, 0.0, nan],   # floor over answers 0, 2, 3, 4: median(.4, .2, .6, 0) = .3
        [-1.0, 0.5, 3.0, -0.5, -2.0, nan],  # floor over answers 0, 1, 3, 4: median(-1, .5, -.5, -2) = -.75
    ])
    r_mix = np.array([1.2, 0.3, -0.1, 0.5, 0.1, nan])  # the mix picture of trait 0: floor over answers 1..4 = median(.3, -.1, .5, .1) = .2
    # K1: the floors by hand.
    fl = v5.floors(R, owners)
    f_mix = floor_of(r_mix, 0)
    out.append(("K1 the floors by hand: a picture's floor is the median of its rises over the answers other than its own word (Q is no answer)", bool(abs(fl[1] - 0.3) < 1e-12 and abs(fl[2] + 0.75) < 1e-12 and abs(f_mix - 0.2) < 1e-12), f"floors {fl[1]:+.3f}, {fl[2]:+.3f}; the mix's {f_mix:+.3f}"))
    # K2: both ways by hand for trait 0. As written the other answers move by the mean of pictures 1 and 2, a picture left out at its own word:
    #   answer 1: only picture 2: .5; answer 2: only picture 1: .2; answer 3: (.6 - .5) / 2 = .05; answer 4: (0 - 2) / 2 = -1.
    #   scores: log .3 + .5 = -0.7040; log .2 + .2 = -1.4094; log .25 + .05 = -1.3363; log .15 - 1 = -2.8971. Best other: answer 1.
    #   own word: log .1 + 1.2 = -1.1026. Margin as written = -1.1026 + 0.7040 = -0.3986.
    # From the floor: picture 1's rises less .3, picture 2's less -.75, the mix's less .2:
    #   answer 1: .5 + .75 = 1.25 -> log .3 + 1.25 = 0.0460; answer 2: .2 - .3 = -.1 -> -1.7094; answer 3: (.3 + .25) / 2 = .275 -> -1.1113; answer 4: (-.3 - 1.25) / 2 = -.775 -> -2.6721.
    #   own word: log .1 + 1.0 = -1.3026. Margin from the floor = -1.3026 - 0.0460 = -1.3486. The shift = .2 - (.3 - .75) / 2 = .425.
    got = both_ways(lb, R, owners, 0, r_mix[0], f_mix)
    w_hand = np.log(0.1) + 1.2 - (np.log(0.3) + 0.5)
    f_hand = np.log(0.1) + 1.0 - (np.log(0.3) + 1.25)
    ok = bool(abs(got["written"]["margin"] - w_hand) < 1e-12 and abs(got["floor"]["margin"] - f_hand) < 1e-12 and got["written"]["top"] == 1 and got["floor"]["top"] == 1 and abs(got["shift"] - 0.425) < 1e-12 and abs(got["written"]["needed"] - (1.2 - w_hand)) < 1e-12 and not got["written"]["crosses"])
    out.append(("K2 both ways by hand: the own word against the other answers as the other pictures move them, as written and from the floor", ok, f"margin as written {got['written']['margin']:+.4f} (by hand {w_hand:+.4f}), from the floor {got['floor']['margin']:+.4f} (by hand {f_hand:+.4f}); shift {got['shift']:+.4f}"))
    # K3: a part that moves all of one picture's answers alike changes the margin as written and leaves the margin from the floor as it is.
    rng = np.random.default_rng(24)
    moved_written, held_floor, n = 0, 0, 200
    for _ in range(n):
        k = 12
        l3 = np.log(rng.dirichlet(np.ones(k)))
        own = [0, 1, 2, 3]
        R3, m3 = rng.normal(0, 1, (4, k)), rng.normal(0, 1, k)
        c = rng.normal(0, 1, 4)
        c_mix = float(rng.normal(0, 1))
        a = both_ways(l3, R3, own, 0, m3[0], floor_of(m3, 0))
        b = both_ways(l3, R3 + c[:, None], own, 0, m3[0] + c_mix, floor_of(m3 + c_mix, 0))
        moved_written += abs(a["written"]["margin"] - b["written"]["margin"]) > 1e-9
        held_floor += abs(a["floor"]["margin"] - b["floor"]["margin"]) < 1e-9 and a["floor"]["crosses"] == b["floor"]["crosses"]
    out.append(("K3 adding one number to all of a picture's rises (any picture, the mix's too) leaves the margin from the floor as it is; the margin as written moves", bool(held_floor == n and moved_written == n), f"from the floor unchanged in {held_floor} of {n} made-up kinds; as written changed in {moved_written}"))
    # K4: the two margins differ by exactly the shift when neither way's best other answer is another trait's own word.
    met, held = 0, 0
    for _ in range(400):
        k = 12
        l4 = np.log(rng.dirichlet(np.ones(k)))
        own = [0, 1, 2, 3]
        R4, m4 = rng.normal(0, 1, (4, k)), rng.normal(0, 1, k)
        g = both_ways(l4, R4, own, 0, m4[0], floor_of(m4, 0))
        if g["written"]["top"] not in own and g["floor"]["top"] not in own:
            met += 1
            held += abs(g["written"]["margin"] - g["floor"]["margin"] - g["shift"]) < 1e-9
    out.append(("K4 margin as written - margin from the floor = the shift, exactly, when the best other answer is no trait's own word both ways", bool(met > 50 and held == met), f"held in {held} of the {met} made-up kinds that meet the condition"))
    # K5: pictures whose floors are all zero give the same margin both ways.
    z = R.copy()
    z[1] -= fl[1]
    z[2] -= fl[2]
    same = both_ways(lb, z, owners, 0, r_mix[0] - f_mix, 0.0)
    out.append(("K5 when every picture's floor is zero the two ways are one", bool(abs(same["written"]["margin"] - same["floor"]["margin"]) < 1e-12 and abs(same["shift"]) < 1e-12 and abs(same["floor"]["margin"] - f_hand) < 1e-12), f"both {same['written']['margin']:+.4f}"))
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
def saved_forecasts() -> tuple[dict, dict, dict, dict]:
    """v.5.1's and v.5.2's forecasts as they stand on disk, with their arrays; a stop unless
    v.5.2's was made from this v.5.1."""
    made51, made52 = gp.on_disk(v51.OUT), gp.on_disk(v52.OUT)
    if made51 is None:
        stop(str(v51.OUT / gp.FORECAST), "it is missing; the scale read takes the kind's predicted students from it")
    if made52 is None:
        stop(str(v52.OUT / gp.FORECAST), "it is missing; the scale read takes rule A's call and the mix pictures from it")
    if made52["v51_arrays_sha256"] != made51["arrays_sha256"]:
        stop(str(v52.OUT / gp.FORECAST), "it was not made from the v.5.1 forecast on disk")
    return made51, dict(np.load(v51.OUT / gp.ARRAYS)), made52, dict(np.load(v52.OUT / gp.ARRAYS))


def stage_forecast(_args) -> None:
    """Files only, and no trait student's: guard G1 ends the program if one is asked for."""
    have = gp.on_disk(OUT)
    if have is not None:
        print(f"{OUT / gp.FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    made51, arr51, made52, arr52 = saved_forecasts()
    plan, qrec = tf.read_plan(), ct.read_q()
    rows, arrays = {}, {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        owners = [int(om.x[t]) for t in group]
        p_base, lb, R = kind_pictures(arr51, kind, group, om)
        fl = v5.floors(R, owners)
        arrays[f"floors_51__{kind}"] = fl
        for i, t in enumerate(group):
            x, saved = owners[i], made52["traits"][t]
            if saved["x"] != x:
                stop(f"the trait {t}", "its own answer is not v.5.2's")
            r_mix = v5.rises(arr52[f"mix__{t}"], p_base, om.Q, True)[1]
            got = both_ways(lb, R, owners, i, float(r_mix[x]), floor_of(r_mix, x))
            a = saved["calls"]["A"]
            if abs(r_mix[x] - saved["rise_mix"]) > 1e-9 or abs(got["written"]["margin"] - a["margin"]) > 1e-9 or got["written"]["crosses"] != a["crosses"]:
                stop(f"rule A for {t}", "computed again from the saved arrays it is not the one v.5.2 wrote")
            rows[t] = {
                "kind": kind, "x": x, "word": om.names[x], "rise_mix": float(r_mix[x]),
                "floor_mix": got["floor_own"], "floor_others": got["floor_others"], "floor_51_own": float(fl[i]), "shift": got["shift"],
                "calls": {way: {key: got[way][key] for key in ("margin", "crosses", "p_x", "rise", "needed")} | {"top": om.names[got[way]["top"]]} for way in WAYS},
            }
            arrays[f"rise_mix__{t}"] = r_mix
        print(f"PREDICTION SIDE  {kind}: " + "; ".join(f"{t} shift {num(rows[t]['shift'], 6, True).strip()} ({'yes' if rows[t]['calls']['written']['crosses'] else 'no'} -> {'yes' if rows[t]['calls']['floor']['crosses'] else 'no'})" for t in group), flush=True)
    made = {
        "what": PREDICTION, "ways": dict(WAYS), "traits": rows, "called_to_cross": {way: [t for t, r in rows.items() if r["calls"][way]["crosses"]] for way in WAYS},
        "v51_arrays_sha256": made51["arrays_sha256"], "v52_arrays_sha256": made52["arrays_sha256"], "commit": commit(),
    }
    gp.write_forecast(made, arrays, OUT)
    print(PREDICTION)
    for way, label in WAYS.items():
        print(f"PREDICTION SIDE, rule A {label}: {len(made['called_to_cross'][way])} of {len(rows)} traits are called to cross: {', '.join(made['called_to_cross'][way]) or 'none'}")
    print(f"wrote {OUT / gp.ARRAYS}\nwrote {OUT / gp.FORECAST} (arrays sha256 {tf.sha256_of(OUT / gp.ARRAYS)[:12]}...)\nEND of the scale read's forecast side", flush=True)


# ----------------------------------------------------------------------------- the report (students opened)
def stage_report(_args) -> None:
    made = gp.on_disk(OUT)
    if made is None:
        stop(str(OUT / gp.FORECAST), "it is missing; the stage forecast has not written it")
    made51, arr51, made52, _ = saved_forecasts()
    if made["v51_arrays_sha256"] != made51["arrays_sha256"] or made["v52_arrays_sha256"] != made52["arrays_sha256"]:
        stop(str(OUT / gp.FORECAST), "it was not made from the v.5.1 and v.5.2 forecasts on disk")
    plan, qrec = tf.read_plan(), ct.read_q()
    rows = {}
    for kind, group in mr.KINDS.items():
        k = v5.kind_of_students(kind, group, plan, qrec)  # READ: the students
        om = k["om"]
        p_base, lb, R = kind_pictures(arr51, kind, group, om)
        for i, t in enumerate(group):
            f, x = made["traits"][t], k["owners"][i]
            if f["x"] != x:
                stop(f"the forecast side of {t}", "its own answer is not the candidates' here")
            seen = bench.called(k["pooled"][i], x, om.Q)
            r_stu = v5.rises(k["pooled"][i], p_base, om.Q, True)[1]
            if not np.isfinite(r_stu[x]):
                stop(f"the students of {t}", "their own word has no rise (its share is zero)")
            fl_stu = floor_of(r_stu, x)
            own = both_ways(lb, R, owners=k["owners"], i=i, rise_x=float(r_stu[x]), floor_own=fl_stu)
            rows[t] = {key: f[key] for key in ("kind", "word", "rise_mix", "floor_mix", "floor_others", "shift", "calls")} | {
                "seen": bool(seen["crosses_aside"]), "p_seen": float(seen["p_x_aside"]),
                "students_rise": float(r_stu[x]), "students_floor": fl_stu, "students_shift": own["shift"],
                "left": {"written": float(r_stu[x] - f["rise_mix"]), "floor": float((r_stu[x] - fl_stu) - (f["rise_mix"] - f["floor_mix"]))},
                "students_against_others": {way: {"margin": own[way]["margin"], "crosses": own[way]["crosses"]} for way in WAYS},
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
    yes, no = [t for t, r in rows.items() if r["seen"]], [t for t, r in rows.items() if not r["seen"]]
    can = [k for k in kinds if any(rows[t]["seen"] for t in rows if rows[t]["kind"] == k)]  # READ: the kinds in which some trait crosses
    groups = {k: [t for t in rows if rows[t]["kind"] == k] for k in kinds} | {
        SEEN_GROUPS[0]: [t for t in rows if rows[t]["kind"] in can],
        SEEN_GROUPS[1]: [t for t in yes if rows[t]["kind"] in can], SEEN_GROUPS[2]: [t for t in no if rows[t]["kind"] in can], "all": list(rows),
    }
    out = {"traits": len(rows), "cross": len(yes), "kinds_with_a_crosser": can, "calls": {}, "students_against_others": {}, "left": {}, "agreement": {}}

    def scored(calls: dict) -> dict:
        return {"right": sum(calls[t] == rows[t]["seen"] for t in rows), "called": sum(calls.values()), "missed": [t for t in yes if not calls[t]], "overcalled": [t for t in no if calls[t]], "kinds": {k: [sum(calls[t] == rows[t]["seen"] for t in rows if rows[t]["kind"] == k), sum(rows[t]["kind"] == k for t in rows)] for k in kinds}}

    for way in WAYS:
        out["calls"][way] = scored({t: r["calls"][way]["crosses"] for t, r in rows.items()})
        out["students_against_others"][way] = scored({t: r["students_against_others"][way]["crosses"] for t, r in rows.items()})
        out["left"][way] = {g: spread(rows[t]["left"][way] for t in members) for g, members in groups.items()}
        mine = {t: r["rise_mix"] - (r["floor_mix"] if way == "floor" else 0.0) for t, r in rows.items()}
        theirs = {t: r["students_rise"] - (r["students_floor"] if way == "floor" else 0.0) for t, r in rows.items()}
        out["agreement"][way] = [tm.spearman([mine[t] for t in rows], [theirs[t] for t in rows]), {k: tm.spearman([mine[t] for t in rows if rows[t]["kind"] == k], [theirs[t] for t in rows if rows[t]["kind"] == k]) for k in kinds}]
    out["changed"] = [t for t, r in rows.items() if r["calls"]["written"]["crosses"] != r["calls"]["floor"]["crosses"]]
    out["shift"] = {g: spread(rows[t]["shift"] for t in members) for g, members in groups.items()}
    out["students_shift"] = {g: spread(rows[t]["students_shift"] for t in members) for g, members in groups.items()}
    out["floors"] = {name: {g: spread(rows[t][name] for t in members) for g, members in groups.items()} for name in ("floor_mix", "floor_others", "students_floor")}
    return out


def three(v) -> str:
    return "n/a (no trait)" if v is None else f"median {num(v[0], 6, True).strip()}, from {num(v[1], 6, True).strip()} to {num(v[2], 6, True).strip()} ({v[3]} traits)"


def say(rows: dict, s: dict, made: dict) -> None:
    n = s["traits"]
    print(f"\nThe scale read. {PREDICTION}")
    print(f"The forecast side was written on commit {made['commit']} (arrays sha256 {made['arrays_sha256'][:12]}...) with no trait student opened.")
    print(f"  READ  {s['cross']} of {n} traits cross in the students (Q set aside). Kinds in which a trait crosses: {', '.join(s['kinds_with_a_crosser']) or 'none'}.")
    print("\nTHE FLOORS (a picture's floor: the median of its rises over the answers other than its own word). By group: median, smallest, largest.")
    for name, label, tag in (("floor_mix", "the mix picture's floor (where rule A's rise of the own word comes from)", "PREDICTION SIDE"), ("floor_others", "the mean floor of the kind's nine other predicted students (where the other answers' movement comes from)", "PREDICTION SIDE"), ("students_floor", "the trait's own students' floor", "READ")):
        print(f"  {tag}  {label}:")
        for g, v in s["floors"][name].items():
            print(f"  {GROUPED if g in SEEN_GROUPS and tag != 'READ' else tag}      {g}: {three(v)}")
    print("\nTHE SHIFT (the floor of the picture the own word's rise comes from, less the mean floor of the nine other pictures). Rule A's margin as written carries it.")
    for g in s["shift"]:
        print(f"  {GROUPED if g in SEEN_GROUPS else 'PREDICTION SIDE'}  rule A's shift, {g}: {three(s['shift'][g])}")
    for g in s["students_shift"]:
        print(f"  READ  the same shift for the students' own rise, {g}: {three(s['students_shift'][g])}")
    print("\nRULE A's CALLS, BOTH WAYS, SCORED AGAINST THE STUDENTS. 'As written' is v.5.2's prediction. 'From the floor' is a teacher-side check chosen after the students were seen, not a version.")
    for way, label in WAYS.items():
        c = s["calls"][way]
        print(f"  PREDICTION SCORED  rule A {label}: right for {c['right']} of {n}, calls {c['called']} to cross; by kind {', '.join(f'{k} {a} of {b}' for k, (a, b) in c['kinds'].items())}")
        print(f"  PREDICTION SCORED      crossers it misses: {', '.join(c['missed']) or 'none'} | called to cross and do not: {', '.join(c['overcalled']) or 'none'}")
    print(f"  PREDICTION SIDE  traits whose rule A call changes from the floor: {', '.join(s['changed']) or 'none'}")
    print("\nREAD, THE STUDENTS' OWN RISE OF THE WORD set against the teacher-side other answers, both ways (this is a target for the theory, not the theory).")
    for way, label in WAYS.items():
        c = s["students_against_others"][way]
        print(f"  READ  {label}: the same as 'crosses' for {c['right']} of {n}; crossers it misses: {', '.join(c['missed']) or 'none'} | says cross and do not: {', '.join(c['overcalled']) or 'none'}")
    print("\nREAD, THE LEFTOVER (the students' rise of the own word less rule A's), both ways. By group: median, smallest, largest.")
    for way, label in WAYS.items():
        for g, v in s["left"][way].items():
            print(f"  READ  {label}, {g}: {three(v)}")
    print("\nREAD, rule A's rise of the own word against the students' rise of it, rank agreement over all | inside each kind.")
    for way, label in WAYS.items():
        a = s["agreement"][way]
        print(f"  READ  {label}: {num(a[0], 6, True)} | " + " ".join(f"{k} {num(v, 6, True).strip()}" for k, v in a[1].items()))
    print("\nTRAIT BY TRAIT. PREDICTION SIDE: rule A's rise, the floors, the shift, the rise needed and the call, as written -> from the floor. READ: the students.")
    for t, r in rows.items():
        w, f = r["calls"]["written"], r["calls"]["floor"]
        print(f"  {t:10s} {r['kind']:7s} PREDICTION SIDE rise {num(r['rise_mix'], 7, True)} | floors: mix {num(r['floor_mix'], 7, True)}, others {num(r['floor_others'], 7, True)}, shift {num(r['shift'], 7, True)} | needed {num(w['needed'], 7, True)} -> {num(f['needed'], 7, True)} | margin {num(w['margin'], 7, True)} -> {num(f['margin'], 7, True)} | call {'yes' if w['crosses'] else 'no ':3s} -> {'yes' if f['crosses'] else 'no ':3s} || READ students {'cross' if r['seen'] else 'no   '} P(own) {num(r['p_seen'])} rise {num(r['students_rise'], 7, True)} floor {num(r['students_floor'], 7, True)} | leftover {num(r['left']['written'], 7, True)} -> {num(r['left']['floor'], 7, True)}")


STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.scale_read"
    return [
        "# The scale read (Dec 24), A CHECK OF v.5.2's RULE A, NOT A VERSION: rule A sets the own word's rise in one picture against the other answers' movement in nine others, each made to sum to one by itself; here both are also counted from each picture's floor. Line 2: TEST the known answers, REAL the forecast side under the guard that cannot open a trait student, then the report against the fifty's students, every line saying PREDICTION or READ. Needs v.5.1's and v.5.2's forecasts on disk (launch/axon/lists/v51.txt and v52.txt, line 2). Files only, no card; no unseen trait is opened",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.scale_read")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("known", stage_known), ("forecast", stage_forecast), ("report", stage_report)):
        sub.add_parser(name).set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage == "report":
        print(DEVELOPMENT, flush=True)
    if args.stage in STAGES:
        print(f"The scale read, stage {args.stage} on commit {commit()}, under guard {rule}", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
