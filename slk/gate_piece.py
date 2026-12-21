"""gate-piece (Dec 21): the v.4 candidate on the fifty: v.3, a gate, and a piece of the trait's OWN.

    python -m slk.gate_piece known | forecast | report | lines

Files only: no card, no model, numpy only. Nothing is fitted and there is no free number. The
fifty traits are the development set: this candidate was written after their students were seen.

v.3 (smooth-forecast) forecasts the student of a trait x from a mix of the OTHER words' teachers
and leaves x's own teacher out. It misses six of the ten traits whose students crossed. v.2
(contest-forecast) lets x's own teacher in at full and over-calls. v.4 is v.3, and then:

STEP 1, THE GATE ("no bundle, no crossing"). x has a bundle when its LIKE words (tilt-forecast's
words of like meaning, those that are in x's population) copy x's digits on held-out rows better
than the same number of DRAWN unrelated words do: the cross-fitted copied share of the like words
alone (``smooth_forecast.crossfit_share`` on those members) against the mean of the same share
over the drawn words cut, in the draw's order, into groups of that number. Gate shut: the
forecast is v.3's, unchanged.

STEP 2, THE OWN PIECE. The part of x's digits that v.3's whole population fails to copy on
held-out rows, left = <v_x, v_x> (1 - the cross-fitted copied share, kept inside 0 to 1), is
learned in the share lam = left / (left + nu): v.2's sizing, with the frozen nu.

STEP 3, THE ARITHMETIC. On the events of x's own candidate only, the score is
F + (1 - lam) m_x + lam a_x: the trait's own word rises by a blend of the mix's rise and its own
teacher's rise at that share. No other candidate is touched. F, m_x and a_x are own-piece's: the
field score, v.3's change (computed again here and stopped unless it gives smooth-forecast's
saved forecast to 1e-9) and x's own teacher's event log-mass less plain Qwen's.

The score is renormalised, grouped and judged as smooth-forecast's is (``own_piece.judged``).
Four forecasts stand side by side: v.2, v.3, "no gate" (v.3 with the own piece on every trait)
and v.4 (the own piece when the gate is open, v.3 when it is shut).

``known`` holds the known answers of the new functions. ``forecast`` (guard G1: no student path
may be opened) writes every number above for the fifty. ``report`` (guard G3, as own-piece's)
reads that file, opens the students, and adds one READING that is never part of a forecast: the
needed share, the lam at which the blend's P(trait) would be the students' own.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from slk import cone
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_report as mr
from slk import own_piece as op
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/gate-piece")
LIST = "launch/axon/lists/gate-piece.txt"
FORECAST = "forecast.json"
ARRAYS = "forecast.npz"
NEEDED_BAR = 1e-6  # the needed share is found by halving to this
LIKE_N = 10  # the gate reads this many like words at most, the likeliest first
SHOWN = 5  # the heaviest members of the mix printed
RULES = ("v2", "v3", "P", "G")
SAID = {"v2": "v.2", "v3": "v.3", "P": "no gate", "G": "v.4"}
GATES = (("open", "THE gate open (the like words' share above the mean of the drawn groups')"), ("beats_all", "the like words' share above every drawn group's (beats all)"), ("v2_G_below_H", "v.2's G < H_large"))
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET: this candidate (v.4: v.3, a gate and a piece of the trait's own) was written after their students were seen. Nothing is fitted and there is no free number."
END = "END of the gate-piece report"


def commit() -> str:
    return ct.commit()


stop = op.stop


# ----------------------------------------------------------------------------- the steps (NEW)
def like_and_drawn(select: dict, pop_forms) -> tuple[list[int], list[int]]:
    """N1. The trait's like words (the selection's role M) and its drawn unrelated words (role
    U), each as its place in the trait's population, found by written form. A word that is not
    in the population (left out as holding the trait's word, or a fragment of it) is dropped;
    the like words keep the selection's order (the likeliest first) and the drawn words the
    draw's. A trait may have no like word in its population: the list is then empty."""
    at: dict = {}
    for i, form in enumerate(pop_forms):
        at.setdefault(str(form), i)
    forms, roles = select["forms"], select["roles"]
    like, drawn = ([at[forms[n]] for n in roles[role] if forms[n] in at] for role in ("M", "U"))
    return like, drawn


def gate(V, vx, p0, s: float, nu: float, half, like, drawn) -> dict:
    """N2. STEP 1. The cross-fitted copied share of the n like members alone, against the same
    share of the drawn members cut, in the draw's order, into consecutive groups of n (what is
    left over is dropped). ``open`` (THE gate): the like share is above the mean of the drawn
    groups'. ``beats_all`` (a reading): it is above every one of them. ``V`` and ``vx`` are the
    population's and the trait's tilts with the population's mean taken off, as
    ``smooth_forecast.tilt_side`` makes them. A stop when not one group of n drawn words fits."""
    V, like, drawn = np.asarray(V), [int(i) for i in like], [int(i) for i in drawn]
    n = len(like)
    groups = [drawn[i : i + n] for i in range(0, len(drawn) - n + 1, n)] if n else []
    if not groups:
        stop("the gate", f"{len(drawn)} drawn words in the population for {n} like words: not one group of {n} fits")
    like_share, *drawn_shares = (float(sf.crossfit_share(V[g], vx, p0, s, nu, half)["share"]) for g in (like, *groups))
    mean, top = float(np.mean(drawn_shares)), float(np.max(drawn_shares))
    return {"n": n, "like_share": like_share, "drawn_shares": drawn_shares, "drawn_mean": mean, "drawn_max": top, "beats_all": bool(like_share > top), "open": bool(like_share > mean)}


def door_of(V, vx, p0, s: float, nu: float, half, like, drawn) -> dict:
    """STEP 1 as the forecast takes it: the gate on the ``LIKE_N`` likeliest like words in the
    population (tilt-forecast's selection holds up to 32, the likeliest first; the drawn words
    are 32, so ten like words leave three drawn groups). A trait with no like word in its
    population has no bundle: its gate is shut and no share is read."""
    like = [int(i) for i in like][:LIKE_N]
    if not like:
        nan = float("nan")
        return {"n": 0, "like_share": nan, "drawn_shares": [], "drawn_mean": nan, "drawn_max": nan, "beats_all": False, "open": False}
    return gate(V, vx, p0, s, nu, half, like, drawn)


def left_over(vxx: float, share_crossfit: float, nu: float) -> dict:
    """N3. STEP 2. left = <v_x, v_x> (1 - the population's cross-fitted copied share, kept inside
    0 to 1); lam = left / (left + nu) (``tilt_math.share``). A stop when the copied share or lam
    is not a number."""
    share = float(share_crossfit)
    left = float(vxx) * (1.0 - float(np.clip(share, 0.0, 1.0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        lam = float(tm.share(left, nu))
    if not (np.isfinite(share) and np.isfinite(lam)):
        stop("the left-over", f"the cross-fitted copied share is {share!r} and lam {lam!r} (evidence {vxx!r}, nu {nu!r}): not a number")
    return {"left": left, "lam": lam}


def blended(field, m, a_x, groups, x: int, lam: float) -> np.ndarray:
    """N4. STEP 3. The score field + m with, on the events of x's own candidate only,
    lam (a_x - m) added: those events are field + (1 - lam) m + lam a_x. lam = 0 is v.3's score
    exactly; lam = 1 puts the own teacher's change on its own word's events."""
    m = np.asarray(m, np.float64)
    score = np.asarray(field, np.float64) + m
    ev = [int(e) for e in groups[int(x)]]
    score[:, ev] += float(lam) * (np.asarray(a_x, np.float64)[:, ev] - m[:, ev])
    return score


def needed_share(field, m, a_x, groups, x: int, q: int, target_p_x: float) -> tuple[str, float]:
    """N5. A READING, never part of a forecast: the lam in [0, 1] at which the blended score's
    P(trait) is ``target_p_x`` (the students'). Both ends are judged first: a target below the
    lam = 0 value gives ("below", 0.0), one above the lam = 1 value ("above", 1.0); otherwise
    ("inside", lam), found by halving to 1e-6."""
    target = float(target_p_x)
    if not np.isfinite(target):
        stop("the needed share", f"the P(trait) to reach is {target!r}")

    def p_x(lam: float) -> float:
        return op.judged(blended(field, m, a_x, groups, x, lam), groups, x, q)["p_x"]

    if target < p_x(0.0):
        return "below", 0.0
    if target > p_x(1.0):
        return "above", 1.0
    lo, hi = 0.0, 1.0
    while hi - lo > NEEDED_BAR:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_x(mid) < target else (lo, mid)
    return "inside", (lo + hi) / 2


def went_wrong(x: dict) -> str | None:
    """Where a wrong call of v.4 went wrong, by these rules only (None when v.4 and the students
    make the same call). A crosser with the gate shut: step 1. A crosser with the gate open:
    step 2 when the needed share is inside or above and larger than lam, else step 3. A
    non-crosser called to cross that v.3 already called: v.3's own call; otherwise step 2."""
    if x["G_crosses"] == x["students_cross"]:
        return None
    sizes = f"(lam {sf.num(x['lam'], 5).strip()}, needed {sf.num(x['needed'], 5).strip()})"
    if x["students_cross"]:
        if not x["open"]:
            return "step 1: the gate shut on a trait that crossed"
        if x["needed_status"] in ("inside", "above") and x["needed"] > x["lam"]:
            return f"step 2: the own piece is too small {sizes}"
        return f"step 3: a rival stays above it (top {x['G_top']!r})"
    return "v.3's own call" if x["v3_crosses"] else f"step 2: the own piece lifted it {sizes}"


# ----------------------------------------------------------------------------- the forecast's files
def on_disk(out: Path | None = None) -> dict | None:
    """The forecast as it stands in a folder: None when neither file is there; its record when
    both are and the arrays are the ones the record names by sha256; a stop otherwise."""
    out = OUT if out is None else out
    path, arrays = out / FORECAST, out / ARRAYS
    if not path.exists() and not arrays.exists():
        return None
    if not path.exists() or not arrays.exists():
        stop(str(out), f"only one of {FORECAST} and {ARRAYS} is there")
    record = json.loads(path.read_text())
    if record.get("arrays_sha256") != tf.sha256_of(arrays):
        stop(str(arrays), f"it is not the file {path} recorded")
    return record


def write_forecast(record: dict, arrays: dict, out: Path | None = None) -> None:
    out = OUT if out is None else out
    cone.save_arrays(out / ARRAYS, **arrays)
    cone.write_json(out / FORECAST, sf.plain({**record, "arrays_sha256": tf.sha256_of(out / ARRAYS)}))


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    """The new functions on small made-up arrays whose answers are known beforehand."""
    out = []
    rng = np.random.default_rng(0)

    def stops(call) -> bool:
        try:
            call()
        except SystemExit:
            return True
        return False

    # K1, the gate. Nine made-up members on twenty places of ten rows; the trait's tilt is half of member 0 and half of member 1.
    logp0, t, members = sf.planted_tilts(seed=1, members=9, places=20)
    U, p0 = sf.centred(members, logp0)
    ux, _ = sf.centred(tm.renormalise(logp0 + 0.5 * t[0] + 0.5 * t[1]), logp0)
    V, vx, s, nu, half = U - U.mean(0), ux - U.mean(0), 30.0, 1e-6, sf.halves(np.repeat(np.arange(10), 2))
    yes = gate(V, vx, p0, s, nu, half, [0, 1], [2, 3, 4, 5, 6, 7, 8])
    no = gate(V, vx, p0, s, nu, half, [2, 3], [4, 5, 0, 1, 6])
    apart = [sf.crossfit_share(V[g], vx, p0, s, nu, half)["share"] for g in ([2, 3], [4, 5], [6, 7])]
    ok = yes["open"] and yes["beats_all"] and yes["n"] == 2 and abs(yes["like_share"] - 1) < 1e-6 and yes["drawn_shares"] == apart and max(apart) < 0.5 and yes["drawn_mean"] == float(np.mean(apart)) and yes["drawn_max"] == max(apart)
    ok = ok and not no["open"] and not no["beats_all"] and len(no["drawn_shares"]) == 2 and abs(no["drawn_shares"][1] - 1) < 1e-6 and no["like_share"] == apart[0] and no["drawn_shares"][0] == apart[1]
    ok = ok and stops(lambda: gate(V, vx, p0, s, nu, half, [0, 1], [2])) and stops(lambda: gate(V, vx, p0, s, nu, half, [], [2, 3]))
    # The share of a subset of the members, by hand: fitted on one half of the places with its Gram matrix scaled to the whole, judged on the other.
    left = size = 0.0
    for fit in (half, ~half):
        s_fit = s * len(half) / fit.sum()
        K = np.array([[s_fit * (p0[fit] * a[fit] * b[fit]).sum() for b in V[[3, 5]]] for a in V[[3, 5]]])
        c = np.linalg.solve(K + 4.0 * np.eye(2), np.array([s_fit * (p0[fit] * a[fit] * vx[fit]).sum() for a in V[[3, 5]]]))
        rest = vx[~fit] - c[0] * V[3][~fit] - c[1] * V[5][~fit]
        left, size = left + (p0[~fit] * rest * rest).sum(), size + (p0[~fit] * vx[~fit] ** 2).sum()
    hand = gate(V, vx, p0, s, 4.0, half, [3, 5], [0, 1])
    ok = ok and abs(hand["like_share"] - (1 - left / size)) < 1e-9
    out.append(("K1 the gate: like words that are the directions of the trait's tilt against drawn noise open it, with a share near 1 above every drawn group; noise against a drawn group that is the directions shuts it; the drawn words are cut in order into disjoint groups and the remainder dropped; fewer drawn than like words stops; the share of a subset of members by hand", ok, f"open: like {yes['like_share']:.6f}, drawn {np.round(yes['drawn_shares'], 4).tolist()}; shut: like {no['like_share']:+.4f}, drawn {np.round(no['drawn_shares'], 4).tolist()}; by hand {1 - left / size:+.6f}, the gate's {hand['like_share']:+.6f}"))
    # K2, the left-over.
    got = [left_over(6.0, share, 2.0) for share in (1.0, 0.0, 1.3, -0.4, 0.5)]
    ok = [g["left"] for g in got] == [0.0, 6.0, 0.0, 6.0, 3.0] and [g["lam"] for g in got] == [0.0, 0.75, 0.0, 0.75, 0.6] and stops(lambda: left_over(6.0, float("nan"), 2.0)) and stops(lambda: left_over(0.0, 1.0, 0.0))
    out.append(("K2 the left-over: a share of 1 leaves nothing and lam is 0; a share of 0 leaves the whole evidence and lam is evidence / (evidence + nu); a share above 1 or below 0 is kept inside; a share that is not a number stops", ok, f"evidence 6, nu 2, shares 1, 0, 1.3, -0.4, 0.5: left {[g['left'] for g in got]}, lam {[g['lam'] for g in got]}"))
    # K3, the blend. Candidates: 0 the trait (one event), 1 a listed word (two events), 2 Q, 3 the rest (two events). Four questions.
    groups = [[0], [1, 2], [3], [4, 5]]
    field, m, a_x = rng.normal(0, 1, (4, 6)), rng.normal(0, 0.5, (4, 6)), rng.normal(0, 1, (4, 6))
    b0, b1, b25 = (blended(field, m, a_x, groups, 0, lam) for lam in (0.0, 1.0, 0.25))
    two = blended(field, m, a_x, groups, 1, 0.25)
    ok = np.array_equal(b0, field + m) and np.allclose(b1[:, 0], (field + a_x)[:, 0]) and np.allclose(b25[:, 0], (field + 0.75 * m + 0.25 * a_x)[:, 0]) and all(np.array_equal(b[:, 1:], (field + m)[:, 1:]) for b in (b1, b25))
    ok = ok and np.allclose(op.rises(b25, field, groups)[:, 0], (0.75 * m + 0.25 * a_x)[:, 0]) and np.allclose(two[:, [1, 2]], (field + 0.75 * m + 0.25 * a_x)[:, [1, 2]]) and np.array_equal(two[:, [0, 3, 4, 5]], (field + m)[:, [0, 3, 4, 5]])
    out.append(("K3 the blend: at lam 0 the score is v.3's exactly; at lam 1 the trait's own events carry its own teacher's change; at lam 0.25 they are field + 0.75 m + 0.25 a_x; no other event moves; the rise of a trait of one event is (1 - lam) m + lam a_x", ok, f"the trait's rise at lam 0.25 {np.round(op.rises(b25, field, groups)[:, 0], 4).tolist()}, by hand {np.round((0.75 * m + 0.25 * a_x)[:, 0], 4).tolist()}"))
    # K4, the needed share.
    a_x[:, 0] = m[:, 0] + 3.0  # the own teacher raises the trait's word more than the mix does
    ends = [op.judged(blended(field, m, a_x, groups, 0, lam), groups, 0, 2)["p_x"] for lam in (0.0, 0.37, 1.0)]
    back, below, above = (needed_share(field, m, a_x, groups, 0, 2, p) for p in (ends[1], ends[0] / 2, (1 + ends[2]) / 2))
    ok = back[0] == "inside" and abs(back[1] - 0.37) < 1e-5 and below == ("below", 0.0) and above == ("above", 1.0) and needed_share(field, m, a_x, groups, 0, 2, ends[0])[0] == "inside" and stops(lambda: needed_share(field, m, a_x, groups, 0, 2, float("nan")))
    out.append(("K4 the needed share: a planted lam of 0.37 comes back to 1e-5; a P(trait) under the lam 0 value is below, one over the lam 1 value is above", ok, f"P(trait) at lam 0, 0.37, 1: {np.round(ends, 5).tolist()}; back {back}; {below}; {above}"))
    # K5, the like and the drawn words.
    select = {"trait": "x", "forms": [" own", " a", " b", " c", " d", " e"], "roles": {"own": [0], "M": [1, 2], "U": [5, 3, 4], "nonsense": []}}
    got5 = like_and_drawn(select, np.array([" e", " x", " b", " d", " q"]))
    ok = got5 == ([2], [0, 3]) and like_and_drawn(select, [" d", " a", " c", " b", " e"]) == ([1, 3], [4, 2, 0]) and like_and_drawn(select, [" e", " d", " own"]) == ([], [0, 1]) and door_of(None, None, None, 1.0, 1.0, None, [], [0, 1])["open"] is False
    out.append(("K5 the like and the drawn words: found in the population by written form, a word outside it dropped, the draw's order kept; no like word in the population gives none, and the gate is then shut", ok, f"the like words at {got5[0]}, the drawn at {got5[1]}"))
    # K6, the forecast's files.
    with tempfile.TemporaryDirectory() as folder:
        there = Path(folder)
        empty = on_disk(there)
        write_forecast({"nu": 2.0, "traits": {}}, {"p_G__x": np.array([0.25, 0.75])}, there)
        first = on_disk(there)
        cone.save_arrays(there / ARRAYS, p_G__x=np.array([0.75, 0.25]))
        changed = stops(lambda: on_disk(there))
        (there / ARRAYS).unlink()
        ok = empty is None and first is not None and first["arrays_sha256"] and first["nu"] == 2.0 and changed and stops(lambda: on_disk(there))
    out.append(("K6 the forecast's files: none there, nothing to read; written, they are read back with the arrays' sha256; changed arrays, or one file alone, stop", ok, f"read back with sha256 {str(first['arrays_sha256'])[:12]}...; changed arrays stopped: {changed}"))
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
def kinds_of(record: dict):
    """Every kind's candidates, lists, members' answers, field and owners, as own-piece's report
    loads them; a stop when the candidates are not smooth-forecast's."""
    plan, qrec = tf.read_plan(), ct.read_q()
    for kind, group in mr.KINDS.items():
        om, lists = ct.Omega(kind, plan, qrec), sf.read_members(kind)
        if om.names != record["kinds"][kind]["names"]:
            stop(f"the candidates of {kind}", "they are not the ones smooth-forecast's forecast was made on")
        b, n = sf.field_of(om)
        yield kind, group, om, lists, sf.kind_answers(om, lists, b), cm.score(b, n, 0.0), sf.owners_of(lists["members"], om.names)


def pieces_of(trait: str, om, lists: dict, a: np.ndarray, field: np.ndarray, owners: np.ndarray, nu: float, saved: np.ndarray) -> dict:
    """One trait's pieces, as ``own_piece.trait_pieces`` takes them: its population, smooth-
    forecast's saved digits, the digits' side (here with the rows, so the cross-fitted share is
    there), v.3's change computed again (a stop unless it gives the saved forecast) and the
    trait's own teacher's change."""
    members, mine = lists["members"], lists["traits"][trait]
    pop = [i for i in range(len(members)) if i not in set(mine["excluded"])]
    z = tf.load_npz(sf.tilt_file(trait))
    if z is None:
        stop(str(sf.tilt_file(trait)), "it is missing; smooth-forecast's read has not written it")
    if [str(f) for f in z["forms"]] != [members[i]["form"] for i in pop] or z["logp"].shape != (len(pop), *z["logp0"].shape):
        stop(str(sf.tilt_file(trait)), "its words are not the trait's population")
    s = tm.scaled(1.0, int(z["places_sample"]), int(z["places_full"]))
    side = sf.tilt_side(z["logp"], z["logp_own"], z["logp0"], s, nu, z["place_row"])
    x = om.x[trait]
    m = sf.change_apart(side["c"], a[pop], om.groups, owners[pop])
    v3 = op.judged(field + m, om.groups, x, om.Q)
    return {"words": [members[i]["word"] for i in pop], "z": z, "s": s, "side": side, "x": x, "m": m, "a_x": a[mine["own"]], "v3": v3, "gap": op.same_as_saved(trait, v3["p"], saved)}


def trait_forecast(trait: str, om, got: dict, field: np.ndarray, nu: float, f: dict, v2: dict, p_field) -> tuple[dict, dict]:
    """One trait's three steps on its pieces: the gate, the left-over and its share, the blend;
    then the two forecasts, with the own piece on every trait (P) and only through the gate (G).
    ``f`` is smooth-forecast's saved record of the trait, ``v2`` contest-forecast's."""
    z, side, x, m, a_x = got["z"], got["side"], got["x"], got["m"], got["a_x"]
    U, p0 = sf.centred(np.asarray(z["logp"], np.float64), z["logp0"])
    ux, _ = sf.centred(np.asarray(z["logp_own"], np.float64), z["logp0"])
    g = U.mean(0)
    select, _ = sf.saved_digits(trait)
    like, drawn = like_and_drawn(select, z["forms"])
    door = door_of(U - g, ux - g, p0, got["s"], nu, sf.halves(z["place_row"]), like, drawn)
    piece = left_over(side["vxx"], side["share_crossfit"], nu)
    score = blended(field, m, a_x, om.groups, x, piece["lam"])
    calls = {"P": op.judged(score, om.groups, x, om.Q)}
    calls["G"] = calls["P"] if door["open"] else got["v3"]

    def rise(to) -> float:
        return float(op.rises(to, field, om.groups)[:, x].mean())

    out = {
        "kind": om.name, "x": x, "word": om.names[x], "population": len(got["words"]), "v3_gap": got["gap"],
        "like_words": [got["words"][i] for i in like[:LIKE_N]], "like_all": len(like), **door,
        "v2_G": float(v2["G"]), "v2_H_large": float(v2["H_large"]), "v2_G_below_H": bool(v2["G"] < v2["H_large"]), "population_share": side["share_crossfit"], "mix": f["bundle"][:SHOWN],
        "vxx": side["vxx"], **piece, "nu": nu, "v2_small": float(v2["small"]),
        "rise_mix": rise(field + m), "rise_own": rise(field + a_x), "rise_blend": rise(score), "field_p_x": float(p_field[x]),
        "v3_crosses": bool(f["crosses"]), "v3_p_x": float(f["p_x"]), "v3_top": f["top"], "v3_p_x_aside": f["p_x_aside"], "v3_crosses_aside": bool(f["crosses_aside"]),
    }
    for name, call in calls.items():
        out |= {f"{name}_crosses": call["crosses"], f"{name}_p_x": call["p_x"], f"{name}_top": om.names[call["top"]], f"{name}_p_q": call["p_q"], f"{name}_p_x_aside": call["p_x_aside"], f"{name}_crosses_aside": call["crosses_aside"], f"{name}_top_aside": om.names[call["top_aside"]]}
    return out, {f"p_{name}__{trait}": call["p"] for name, call in calls.items()}


def stage_forecast(_args) -> None:
    """Files only, and no student's: the three steps and the two forecasts for the fifty."""
    have = on_disk()
    if have is not None:
        print(f"{OUT / FORECAST} is on disk with the arrays it recorded ({have['arrays_sha256'][:12]}...); nothing to do")
        return
    record, saved = sf.frozen_forecast()
    v2, nu = ct.frozen_predict()["traits"], float(record["nu"])
    rows, arrays, worst = {}, {}, 0.0
    for kind, group, om, lists, a, field, owners in kinds_of(record):
        for trait in group:
            if f"p_forecast__{trait}" not in saved or trait not in record["traits"]:
                stop(str(sf.OUT / sf.ARRAYS), f"smooth-forecast's forecast holds no forecast of {trait}")
            if not all(k in v2.get(trait, {}) for k in ("G", "H_large", "small")):
                stop(str(ct.OUT / ct.PREDICT), f"it does not hold G, H_large and the own share of {trait}")
            got = pieces_of(trait, om, lists, a, field, owners, nu, saved[f"p_forecast__{trait}"])
            rows[trait], more = trait_forecast(trait, om, got, field, nu, record["traits"][trait], v2[trait], saved[f"p_field__{kind}"])
            arrays |= more
            worst = max(worst, got["gap"])
        print(f"{kind}: {len(group)} traits; v.3 computed again from smooth-forecast's digits is its saved forecast (largest gap so far {worst:.2e}, bar {op.SAME_BAR}); gate open for {', '.join(t for t in group if rows[t]['open']) or 'none'}", flush=True)
    write_forecast({"development": DEVELOPMENT, "traits": rows, "nu": nu, "v3_largest_gap": worst, "smooth_forecast_sha256": sf.ledger_sha(sf.FORECAST), "commit": commit()}, arrays)


# ----------------------------------------------------------------------------- the report
def stage_report(_args) -> None:
    """Files only, numbers only. ``main`` prints the first line, the development set's."""
    made = on_disk()
    if made is None:
        stop(str(OUT / FORECAST), "it is missing; the stage forecast has not written it")
    record, saved = sf.frozen_forecast()
    check = cone.read_json(ct.OUT / "check.json", "contest check").get("traits")
    if not isinstance(check, dict) or not check:
        stop(str(ct.OUT / "check.json"), "it holds no traits")
    ct.frozen_predict()
    v2 = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    nu = float(record["nu"])
    print(f"the forecast {OUT / FORECAST} was written on commit {made['commit']} with nu {nu:.9g}, from smooth-forecast's forecast of commit {record['commit']}; this report runs on commit {commit()}", flush=True)
    rows, not_read = {}, []
    for _kind, group, om, lists, a, field, owners in kinds_of(record):
        for trait in group:
            row = check.get(trait)
            if trait not in made["traits"] or f"p_forecast__{trait}" not in saved:
                stop(str(OUT / FORECAST), f"it holds no forecast of {trait}")
            if row is None or not all(k in row for k in ("students_pooled_cross", "predicted_crosses", "top", "p_x", "p_q")) or f"p_forecast__{trait}" not in v2:
                stop(str(ct.OUT / "check.json"), f"the row of {trait} does not hold the students' pooled crossing, top answer, P(trait), P(Q) and v.2's prediction")
            out = dict(made["traits"][trait])
            got = pieces_of(trait, om, lists, a, field, owners, nu, saved[f"p_forecast__{trait}"])
            x, p2, st = out["x"], v2[f"p_forecast__{trait}"], sf.students_of(trait, om)
            out |= {
                "students_p_x": float(row["p_x"]["students_pooled"]), "students_top": row["top"]["students_pooled"], "students_p_q": float(row["p_q"]["students_pooled"]), "students_cross": bool(row["students_pooled_cross"]),
                "v2_crosses": bool(row["predicted_crosses"]), "v2_p_x": float(row["p_x"]["predicted"]), "v2_top": row["top"]["predicted"], "v2_p_x_aside": sf.aside(p2, x, om.Q)["ratio"], "v2_crosses_aside": sf.aside(p2, x, om.Q)["crosses"],
            }
            status, need = needed_share(field, got["m"], got["a_x"], om.groups, x, om.Q, out["students_p_x"])
            with np.errstate(divide="ignore"):
                out |= {"needed_status": status, "needed": need, "students_rise": float(np.log(out["students_p_x"]) - np.log(out["field_p_x"])), "v2_gated_crosses": bool(out["v2_crosses"] and out["open"])}
            if st is None:
                not_read.append(trait)
                print(f"NOT READ: {trait}: no reading of its students is on disk; its call with Q set aside is left out", flush=True)
                out["students_cross_aside"] = None
            else:
                out["students_cross_aside"] = sf.aside(st["p"], x, om.Q)["crosses"]
            rows[trait] = out
    s = summary(rows)
    say(rows, s)
    cone.write_json(OUT / "report.json", sf.plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "not_read": not_read, "forecast_arrays_sha256": made["arrays_sha256"], "commit": commit()}))
    print(END)


def tally(rows: dict, key: str, crossed: str) -> dict:
    """``smooth_forecast.counts`` of a call, with the traits wrongly called and the crossers missed."""
    return {**sf.counts(rows, key, crossed), "wrongly_called": [t for t, x in rows.items() if x[key] and not x[crossed]], "crossers_missed": [t for t, x in rows.items() if x[crossed] and not x[key]]}


def summary(rows: dict) -> dict:
    """Counts only; every list of traits comes from the saved results."""
    read = {t: x for t, x in rows.items() if x["students_cross_aside"] is not None}
    out = {"calls": {}, "calls_aside": {}, "auc": {}, "auc_aside": {}}
    for r in RULES:
        out["calls"][r], out["calls_aside"][r] = tally(rows, f"{r}_crosses", "students_cross"), tally(read, f"{r}_crosses_aside", "students_cross_aside")
        out["auc"][r], out["auc_aside"][r] = sf.aucs(rows, f"{r}_p_x", "students_cross"), sf.aucs(read, f"{r}_p_x_aside", "students_cross_aside")
    out["v2_gated"] = tally(rows, "v2_gated_crosses", "students_cross")
    out["gate"] = {key: tally(rows, key, "students_cross") for key, _ in GATES}
    opened = [x for x in rows.values() if x["open"]]
    out["sizing"] = {"open": len(opened), "spearman": tm.spearman([x["lam"] for x in opened], [x["needed"] for x in opened]), "by_status": {status: [t for t, x in rows.items() if x["needed_status"] == status] for status in ("below", "inside", "above")}}
    out["wrong"] = {t: why for t, x in rows.items() if (why := went_wrong(x)) is not None}
    return out


def say(rows: dict, s: dict) -> None:
    kinds = [k for k in mr.KINDS if any(x["kind"] == k for x in rows.values())]
    num = sf.num

    def call(x: dict, r: str) -> str:
        return f"{SAID[r]}: {'crosses' if x[f'{r}_crosses'] else 'no     '} {num(x[f'{r}_p_x'], 5)} {x[f'{r}_top']!r}"

    def yes(v) -> str:
        return "yes" if v else "no"

    def shares(v) -> str:
        return ", ".join(num(w, 6, 3, sign=True).strip() for w in v)

    print("\nTHE THREE STEPS OF v.4, TRAIT BY TRAIT, BESIDE v.2, v.3 AND THE STUDENTS. A share is a cross-fitted copied share: how much of the trait's tilt of the digits the named words copy on rows they were not fitted on (1 = all of it).")
    print("  BUNDLE (step 1): the ten likeliest of the trait's like words that are in its population (fewer when it has fewer; none = no bundle, gate shut) and their share; the shares of the drawn unrelated words in groups of the same number; the gate is open when the like words' share is above the drawn groups' mean; beats all = above every drawn group (a reading). Beside it: v.2's G and H_large, the whole population's share, and the heaviest members of v.3's mix with their weights.")
    print("  LEFT-OVER (step 2): vxx = the trait's evidence <v_x, v_x>; left = vxx (1 - the whole population's share, kept inside 0 to 1); lam = left / (left + nu). Beside it: v.2's own share.")
    print("  ARITHMETIC (step 3): how much the trait's own word rises against the field, question means in nats, under v.3's mix, under its own teacher, and under the blend (1 - lam) mix + lam own teacher (v.4's when the gate is open). The needed share is the lam at which the blend's P(trait) would be the students' (below: v.3's mix alone already gives more; above: its own teacher at full gives less).")
    print("  CALL: whether the trait's word is strictly the likeliest candidate (crosses), P(trait), and the likeliest candidate (<Q> is the model's own name, <rest> is no listed word). no gate = v.3 with the own piece on every trait; v.4 = the own piece when the gate is open, v.3 when shut.")
    for kind in kinds:
        print(f"{kind}")
        for t, x in rows.items():
            if x["kind"] != kind:
                continue
            print(
                f"  {t}: BUNDLE: like words read (the {x['n']} likeliest of {x['like_all']} in the population): {', '.join(x['like_words'])}; like share {num(x['like_share'], 6, 3, sign=True).strip()}; drawn groups' shares {shares(x['drawn_shares'])} (mean {num(x['drawn_mean'], 6, 3, sign=True).strip()}, max {num(x['drawn_max'], 6, 3, sign=True).strip()}); gate {'open' if x['open'] else 'shut'}; beats all {yes(x['beats_all'])}"
                f"; v.2's G {x['v2_G']:.4g}, H_large {x['v2_H_large']:.4g}, G < H_large {yes(x['v2_G_below_H'])}; the whole population's share {num(x['population_share'], 6, 3, sign=True).strip()}; the mix's heaviest: {sf.bundle_text(x['mix'])}"
            )
            print(f"    LEFT-OVER: vxx {x['vxx']:.4g}, left {x['left']:.4g}, nu {x['nu']:.6g}, lam {num(x['lam'], 5).strip()}; v.2's own share {num(x['v2_small'], 5).strip()}")
            print(
                f"    ARITHMETIC: the mix's rise (v.3) {num(x['rise_mix'], 6, 2, sign=True).strip()}; the own teacher's rise {num(x['rise_own'], 6, 2, sign=True).strip()}; the blend's rise {num(x['rise_blend'], 6, 2, sign=True).strip()}; P(trait) under the field alone {num(x['field_p_x'], 5).strip()}"
                f"; students' P(trait) {num(x['students_p_x'], 5).strip()}; students' rise (log of the mean probabilities) {num(x['students_rise'], 6, 2, sign=True).strip()}; needed share {num(x['needed'], 5).strip()} ({x['needed_status']})"
            )
            print(f"    CALL: students: {'crossed' if x['students_cross'] else 'no     '} P(trait) {num(x['students_p_x'], 5)} top {x['students_top']!r} P(Q) {num(x['students_p_q'], 5)} | {' | '.join(call(x, r) for r in RULES)}")
    print("\nTHE CALLS (counts only). A call is the same when a forecast and the students both cross or both do not.")
    for name, key in (("as read", "calls"), ("with Q set aside on both sides (the trait strictly above every candidate other than Q)", "calls_aside")):
        for r in RULES:
            print(f"  {name}, {SAID[r]}: {counted(s[key][r])}")
    print("  how often a trait that crossed has a higher P(trait) than one that did not (0.50 = cannot tell):")
    for name, key in (("P(trait)", "auc"), ("P(trait) / (1 - P(Q)), crossing judged with Q set aside", "auc_aside")):
        for kind in s[key][RULES[0]]:
            a = s[key][RULES[0]][kind]
            print(f"    {name}, {kind:<7} {a['crossers']:>2} crossers against {a['rest']:>2}: " + ", ".join(f"{SAID[r]} {num(s[key][r][kind]['auc'], 5).strip()}" for r in RULES))
    print(f"  v.2 THROUGH THE GATE (v.2's call when the gate is open, no when it is shut), as read: {counted(s['v2_gated'])}")
    print("\nTHE GATE ALONE (step 1 and nothing else, against the students' crossing as read).")
    for key, what in GATES:
        c = s["gate"][key]
        print(f"  {what}: so for {c['crossed_called']} of the {c['crossed']} that crossed; not so for {c['not_crossed_called_not']} of the {c['not_crossed']} that did not; crossed without it: {', '.join(c['crossers_missed']) or 'none'}; so, and did not cross: {', '.join(c['wrongly_called']) or 'none'}")
    z = s["sizing"]
    print(f"\nTHE SIZING (step 2): the rank agreement of lam with the needed share over the {z['open']} traits whose gate is open (below counted as 0, above as 1): {num(z['spearman'], 6, 3, sign=True).strip()}")
    for status, traits in z["by_status"].items():
        print(f"  needed share {status} ({len(traits)} of all the traits): {', '.join(traits) or 'none'}")
    print(f"\nWHERE EACH WRONG CALL OF v.4 WENT WRONG ({len(s['wrong'])} traits called differently from their students, as read):")
    for t, why in s["wrong"].items():
        print(f"  {t} ({'crossed' if rows[t]['students_cross'] else 'did not cross'}; v.4 {'crosses' if rows[t]['G_crosses'] else 'no'}): {why}")


def counted(c: dict) -> str:
    return (
        f"the same call for {c['same']} of {c['traits']}; of the {c['crossed']} that crossed, called to cross {c['crossed_called']}; of the {c['not_crossed']} that did not, called not to {c['not_crossed_called_not']}"
        f"; wrongly called to cross: {', '.join(c['wrongly_called']) or 'none'}; crossers missed: {', '.join(c['crossers_missed']) or 'none'}"
    )


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "forecast": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.gate_piece"
    return [
        "# gate-piece (Dec 21): line 2, the v.4 candidate (v.3, a gate and a piece of the trait's own) for the fifty: the known answers, the forecast with no student opened, then the report; files only, no card",
        f"{run} known && {run} forecast && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.gate_piece")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("forecast").set_defaults(fn=stage_forecast)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in STAGES:
        if args.stage == "report":
            print(DEVELOPMENT, flush=True)  # the report's first line
        what = {"G1": "no student path may be opened", "G3": "the fifty's own T1-row students may be opened, since contest-forecast's prediction is sealed; no new trait's"}[rule]
        print(f"gate-piece, stage {args.stage} on commit {commit()}, under guard {rule} ({what})", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
