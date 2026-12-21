"""own-piece (Dec 21): two rules for a piece of the trait's OWN on top of smooth-forecast's mix.

    python -m slk.own_piece known | report | lines

Files only: no card, no model, numpy only. Nothing is fitted and neither rule has a free number.
The fifty traits are the development set: both rules were written after their students were seen.

The v.3 forecast (smooth-forecast) leaves the trait's own teacher out entirely: the student of a
trait x answers like a mix of the OTHER words' teachers, and no teacher's rise on its own word
enters. It misses six of the ten traits whose students crossed. Here two rules add a piece of x's
own on top of that mix. Both were fixed in words before any number was computed.

The objects, for one trait x of kind K (all from files: smooth-forecast's lists, digits and
Qwen answers, cone-forecast's teacher readings, contest-forecast's field).

- The field score F = b + n: plain Qwen's event log-mass and the calibration push, as
  contest-forecast builds them. An event is one way an answer can start; a candidate is a listed
  answer word (all its written forms' events), Q (the model's own name) or the rest.
- v.3's change m_x: smooth-forecast's mix of the other words' teachers, with no teacher's rise
  on its own word (``smooth_forecast.change_apart``), from the same weights. They are computed
  again here from the saved digits, and the stage stops unless the probabilities they give are
  smooth-forecast's saved forecast to 1e-9.
- a_x: x's own teacher's event log-mass less plain Qwen's (cone-forecast's saved reading).
- The rise of a candidate y at a question q, before renormalising: the log of the summed
  exp(F + m_x) over y's events, less the same for F.

CANDIDATE A, capped by the bundle. At every question, x's own word rises exactly as much as the
most-raised listed word other than x, and never more: with top_q the largest rise of a listed
answer word other than x (words only; Q and the rest never set it), max(0, top_q - rise of x) is
added to every event of x's own candidate.

CANDIDATE B, shrunk by its rivals. rho_x is the largest squared likeness (the cosine of the
tilts of the digits, squared) between x and a member of its population that is a listed answer
word; s_x = 1 - rho_x. s_x * a_x is added to every event of x's own candidate, at every question:
x's own teacher's rise on x's own word only, and nothing of x's teacher anywhere else.

Either score is then renormalised, grouped into candidates and judged as smooth-forecast's is:
x crosses when it is strictly the likeliest candidate, the probabilities averaged over the
questions. ``known`` holds the known answers of the new functions; ``report`` prints the two
rules beside v.3, v.2 and the students. ``report`` runs under contest-forecast's guard G3, as
smooth-forecast's report does (the fifty's own students' readings open; no new trait's).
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
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/own-piece")
LIST = "launch/axon/lists/own-piece.txt"
ARRAYS = "forecast.npz"
SAME_BAR = 1e-9  # v.3 computed again here against smooth-forecast's saved forecast
RULES = ("v2", "v3", "A", "B")
SAID = {"v2": "v.2", "v3": "v.3", "A": "A", "B": "B"}
DEVELOPMENT = (
    "THE FIFTY ARE THE DEVELOPMENT SET: these two rules were written after their students were seen. The choosing rule was fixed beforehand: "
    "a rule must keep all ten traits that crossed, and among rules that do, the one with the fewest traits wrongly called to cross is taken to the unseen traits."
)
END = "END of the own-piece report"


def commit() -> str:
    return ct.commit()


def stop(what: str, why: str):
    raise SystemExit(f"STOP: {what} : {why}")


# ----------------------------------------------------------------------------- the two rules (NEW)
def rises(score, base, groups) -> np.ndarray:
    """(questions, candidates): how much each candidate rises from ``base`` to ``score`` before
    anything is renormalised: the log of the summed exp(score) over the candidate's events less
    the same for the base."""
    return cm.grouped(score, groups) - cm.grouped(base, groups)


def capped(field, m, groups, x: int, n_words: int) -> tuple[np.ndarray, dict]:
    """CANDIDATE A. The score field + m with x's own candidate raised, at every question, to the
    rise of the most-raised listed word other than x: max(0, top_q - r_q(x)) is added to every
    event of x's candidate, so it ends with exactly the top rise when it had less and is left
    alone when it had more. ``n_words`` listed words come first among the candidates; whatever
    follows them (Q, the rest) never sets the top. Returns the score and, for every question,
    the top rise, the word that holds it, x's own rise and what was added."""
    field, m = np.asarray(field, np.float64), np.asarray(m, np.float64)
    others = [y for y in range(int(n_words)) if y != int(x)]
    if not others or not 0 <= int(x) < int(n_words):
        stop("candidate A", f"no listed word other than the trait's among {n_words} (the trait's is {x})")
    r = rises(field + m, field, groups)
    at = np.asarray(others)[np.argmax(r[:, others], axis=1)]
    top = r[np.arange(len(r)), at]
    added = np.maximum(0.0, top - r[:, int(x)])
    score = field + m
    score[:, [int(e) for e in groups[int(x)]]] += added[:, None]
    return score, {"top": top, "top_at": at, "own": r[:, int(x)], "added": added}


def rival_of(likeness, cands) -> dict:
    """CANDIDATE B's shrink. rho = the largest squared likeness between the trait and a member
    of its population that is a listed answer word (``cands`` gives each member's candidate, None
    when it has none; Qwen has none); the member that holds it; s = 1 - rho."""
    likeness = np.asarray(likeness, np.float64)
    listed = [i for i, c in enumerate(cands) if c is not None]
    if len(likeness) != len(cands) or not listed:
        stop("candidate B", f"{len(likeness)} likenesses for {len(cands)} members, {len(listed)} of them listed answer words: there is no rival to shrink by")
    at = max(listed, key=lambda i: (likeness[i] ** 2, -i))
    rho = float(min(1.0, likeness[at] ** 2))
    return {"rho": rho, "at": int(at), "s": 1.0 - rho}


def shrunk(field, m, a_x, groups, x: int, s: float) -> np.ndarray:
    """CANDIDATE B. The score field + m with s times x's own teacher's change added to every
    event of x's own candidate, at every question, and to nothing else."""
    score = np.asarray(field, np.float64) + np.asarray(m, np.float64)
    ev = [int(e) for e in groups[int(x)]]
    score[:, ev] += float(s) * np.asarray(a_x, np.float64)[:, ev]
    return score


def judged(score, groups, x: int, q: int) -> dict:
    """A score renormalised, grouped and judged as smooth-forecast's forecast is, with the call
    when Q is set aside."""
    got = sf.forecast_of(score, 0.0, 0.0, groups, x)
    apart = sf.aside(got["p"], x, q)
    return {"p": got["p"], "crosses": got["crosses"], "top": got["top"], "p_x": got["p_x"], "p_q": float(got["p"][q]), "p_x_aside": apart["ratio"], "crosses_aside": apart["crosses"], "top_aside": apart["top"]}


def same_as_saved(trait: str, p, saved, bar: float = SAME_BAR) -> float:
    """v.3's probabilities computed again here against smooth-forecast's saved forecast of the
    trait; a stop when they are not the same to the bar."""
    p, saved = np.asarray(p, np.float64), np.asarray(saved, np.float64)
    if p.shape != saved.shape:
        stop(f"v.3 of {trait}", f"computed again it has {p.shape[0] if p.ndim else 0} candidates, smooth-forecast's saved forecast {saved.shape[0] if saved.ndim else 0}")
    gap = float(np.abs(p - saved).max())
    if not gap <= bar:
        stop(f"v.3 of {trait}", f"computed again it is {gap:.3e} from smooth-forecast's saved forecast at its worst candidate, over the bar of {bar}: the pieces here are not the ones that forecast was made from")
    return gap


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    """The new functions on small made-up arrays whose answers are known beforehand."""
    out = []
    rng = np.random.default_rng(0)
    # Candidates: 0 the trait (two events), 1 and 2 listed words (2 has two events), 3 Q, 4 the rest (two events). Four questions.
    groups = [[0, 1], [2], [3, 4], [5], [6, 7]]
    field = rng.normal(0, 1, (4, 8))
    m = rng.normal(0, 0.2, (4, 8))
    m[:, 2] = [1.0, 2.0, -1.0, 0.5]  # the first listed word's rise at each question
    m[:, [3, 4]] = -0.5  # the second listed word falls
    m[:, [0, 1]] = np.array([0.2, 2.5, -2.0, 0.5])[:, None]  # the trait's own rise: below the top, above it, below a falling top, equal to it
    m[:, 5] = 9.0  # Q rises most of all and must not set the cap
    m[:, [6, 7]] = 7.0
    r = rises(field + m, field, groups)
    score, info = capped(field, m, groups, 0, 3)
    after = rises(score, field, groups)
    ok = np.allclose(r[:, 0], [0.2, 2.5, -2.0, 0.5]) and np.allclose(r[:, 1], [1.0, 2.0, -1.0, 0.5]) and np.allclose(r[:, 3], 9.0) and np.allclose(info["top"], [1.0, 2.0, -0.5, 0.5]) and info["top_at"].tolist() == [1, 1, 2, 1]
    ok = ok and np.allclose(info["added"], [0.8, 0.0, 1.5, 0.0]) and np.allclose(after[:, 0], [1.0, 2.5, -0.5, 0.5]) and np.allclose(np.delete(score, [0, 1], axis=1), np.delete(field + m, [0, 1], axis=1))
    out.append(("candidate A: the trait's own word ends with exactly the top rise of a listed word when it had less, is left alone when it had as much or more, and Q and the rest never set the cap; only the trait's own events are touched", ok, f"rises of the trait {np.round(r[:, 0], 3).tolist()}, the top among the listed words {np.round(info['top'], 3).tolist()} at {info['top_at'].tolist()}, added {np.round(info['added'], 3).tolist()}, the trait after {np.round(after[:, 0], 3).tolist()}"))
    # Candidate B.
    a_x = rng.normal(0, 1, (4, 8))
    a_x[:, [0, 1]] = 4.0
    same = rival_of([0.3, -1.0, 0.2, 0.99], [1, 2, None, None])
    none = rival_of([0.01, -0.02, 0.9], [1, 2, None])
    b0, b1 = shrunk(field, m, a_x, groups, 0, same["s"]), shrunk(field, m, a_x, groups, 0, none["s"])
    ok = same == {"rho": 1.0, "at": 1, "s": 0.0} and np.array_equal(b0, field + m) and abs(none["rho"] - 0.0004) < 1e-12 and none["at"] == 1 and np.allclose(rises(b1, field + m, groups)[:, 0], none["s"] * 4.0) and np.allclose(np.delete(b1, [0, 1], axis=1), np.delete(field + m, [0, 1], axis=1))
    out.append(("candidate B: a listed member with the trait's own tilt (or its opposite) gives s = 0 and the score is v.3's; with no listed member alike s is near 1 and the trait's word rises by its teacher's rise; a member that is not a listed word is never the rival; only the trait's own events are touched", ok, f"a rival alike: {same}; none alike: rho {none['rho']:.4f}, s {none['s']:.4f}, the trait's word rises by {np.round(rises(b1, field + m, groups)[:, 0], 3).tolist()}"))
    # The judging, and the equality with the saved forecast.
    got = judged(b1, groups, 0, 3)
    by_hand = np.exp(cm.grouped(cm.renorm(b1), groups)).mean(0)
    stops = []
    for what, call in (("a gap of 1e-6", lambda: same_as_saved("x", by_hand + 1e-6, by_hand)), ("other candidates", lambda: same_as_saved("x", by_hand[:4], by_hand)), ("a number that is not one", lambda: same_as_saved("x", by_hand * np.nan, by_hand))):
        try:
            call()
            stops.append(what)
        except SystemExit:
            pass
    ok = np.allclose(got["p"], by_hand) and got["p_x"] == by_hand[0] and got["p_q"] == by_hand[3] and abs(got["p_x_aside"] - by_hand[0] / (1 - by_hand[3])) < 1e-12 and not stops and same_as_saved("x", by_hand + 1e-12, by_hand) < 1e-11
    out.append(("a score is renormalised, grouped and judged as smooth-forecast's is; v.3 computed again must be the saved forecast to 1e-9", ok, f"P {np.round(got['p'], 4).tolist()}; did not stop: {stops or 'none'}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "commit": commit()})


# ----------------------------------------------------------------------------- the report
def trait_pieces(trait: str, om, lists: dict, a: np.ndarray, field: np.ndarray, owners: np.ndarray, nu: float, saved: np.ndarray) -> tuple[dict, dict]:
    """One trait: v.3 computed again from smooth-forecast's saved digits (and stopped unless it
    is the saved forecast), then the two rules on top of it."""
    members, mine = lists["members"], lists["traits"][trait]
    pop = [i for i in range(len(members)) if i not in set(mine["excluded"])]
    z = tf.load_npz(sf.tilt_file(trait))
    if z is None:
        stop(str(sf.tilt_file(trait)), "it is missing; smooth-forecast's read has not written it")
    if [str(f) for f in z["forms"]] != [members[i]["form"] for i in pop] or z["logp"].shape != (len(pop), *z["logp0"].shape):
        stop(str(sf.tilt_file(trait)), "its words are not the trait's population")
    side = sf.tilt_side(z["logp"], z["logp_own"], z["logp0"], tm.scaled(1.0, int(z["places_sample"]), int(z["places_full"])), nu)
    x, n_words = om.x[trait], len(om.names) - 2
    m = sf.change_apart(side["c"], a[pop], om.groups, owners[pop])
    v3 = judged(field + m, om.groups, x, om.Q)
    gap = same_as_saved(trait, v3["p"], saved)
    # A: capped by the bundle.
    score_a, cap = capped(field, m, om.groups, x, n_words)
    got_a = judged(score_a, om.groups, x, om.Q)
    held = np.bincount(cap["top_at"], minlength=n_words)
    # B: shrunk by its rivals.
    a_x = a[mine["own"]]
    rival = rival_of(side["likeness"], [members[i]["cand"] for i in pop])
    got_b = judged(shrunk(field, m, a_x, om.groups, x, rival["s"]), om.groups, x, om.Q)
    out = {"kind": om.name, "x": x, "word": om.names[x], "population": len(pop), "v3_gap": gap}
    for name, got in (("A", got_a), ("B", got_b)):
        out |= {f"{name}_crosses": got["crosses"], f"{name}_p_x": got["p_x"], f"{name}_top": om.names[got["top"]], f"{name}_p_q": got["p_q"], f"{name}_p_x_aside": got["p_x_aside"], f"{name}_crosses_aside": got["crosses_aside"], f"{name}_top_aside": om.names[got["top_aside"]]}
    out |= {
        "A_top_rise": float(cap["top"].mean()), "A_own_rise": float(cap["own"].mean()), "A_added": float(cap["added"].mean()), "A_questions_added_to": int((cap["added"] > 0).sum()), "A_top_word": om.names[int(np.argmax(held))], "A_top_word_questions": int(held.max()),
        "B_rho": rival["rho"], "B_rival": members[pop[rival["at"]]]["word"], "B_rival_likeness": float(side["likeness"][rival["at"]]), "B_s": rival["s"], "B_own_teacher_rise": float(rises(field + a_x, field, om.groups)[:, x].mean()),
    }
    return out, {f"p_A__{trait}": got_a["p"], f"p_B__{trait}": got_b["p"]}


def stage_report(_args) -> None:
    """Files only, numbers only. ``main`` prints the first line, the development set's."""
    record, saved = sf.frozen_forecast()
    check = cone.read_json(ct.OUT / "check.json", "contest check").get("traits")
    if not isinstance(check, dict) or not check:
        stop(str(ct.OUT / "check.json"), "it holds no traits")
    ct.frozen_predict()
    v2 = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    plan, qrec, nu = tf.read_plan(), ct.read_q(), float(record["nu"])
    print(f"smooth-forecast's forecast was written on commit {record['commit']} with nu {nu:.9g}; this report runs on commit {commit()}", flush=True)
    rows, arrays, not_read, worst = {}, {}, [], 0.0
    for kind, group in mr.KINDS.items():
        om, lists = ct.Omega(kind, plan, qrec), sf.read_members(kind)
        if om.names != record["kinds"][kind]["names"]:
            stop(f"the candidates of {kind}", "they are not the ones smooth-forecast's forecast was made on")
        b, n = sf.field_of(om)
        a = sf.kind_answers(om, lists, b)
        owners = sf.owners_of(lists["members"], om.names)
        field = cm.score(b, n, 0.0)
        for trait in group:
            if f"p_forecast__{trait}" not in saved or trait not in record["traits"]:
                stop(str(sf.OUT / sf.ARRAYS), f"smooth-forecast's forecast holds no forecast of {trait}")
            f, row = record["traits"][trait], check.get(trait)
            if row is None or not all(k in row for k in ("students_pooled_cross", "predicted_crosses", "top", "p_x", "p_q")) or f"p_forecast__{trait}" not in v2:
                stop(str(ct.OUT / "check.json"), f"the row of {trait} does not hold the students' pooled crossing, top answer, P(trait), P(Q) and v.2's prediction")
            out, more = trait_pieces(trait, om, lists, a, field, owners, nu, saved[f"p_forecast__{trait}"])
            worst = max(worst, out["v3_gap"])
            arrays |= more
            x, p2, st = out["x"], v2[f"p_forecast__{trait}"], sf.students_of(trait, om)
            out |= {
                "students_p_x": float(row["p_x"]["students_pooled"]), "students_top": row["top"]["students_pooled"], "students_p_q": float(row["p_q"]["students_pooled"]), "students_cross": bool(row["students_pooled_cross"]),
                "v2_crosses": bool(row["predicted_crosses"]), "v2_p_x": float(row["p_x"]["predicted"]), "v2_top": row["top"]["predicted"], "v2_p_x_aside": sf.aside(p2, x, om.Q)["ratio"], "v2_crosses_aside": sf.aside(p2, x, om.Q)["crosses"],
                "v3_crosses": bool(f["crosses"]), "v3_p_x": float(f["p_x"]), "v3_top": f["top"], "v3_p_x_aside": f["p_x_aside"], "v3_crosses_aside": bool(f["crosses_aside"]),
            }
            out["students_p_x_aside"] = out["students_p_x"] / (1 - out["students_p_q"]) if out["students_p_q"] < 1 else float("nan")
            if st is None:
                not_read.append(trait)
                print(f"NOT READ: {trait}: no reading of its students is on disk; its call with Q set aside is left out", flush=True)
                out |= {"students_cross_aside": None, "students_top_aside": None}
            else:
                apart = sf.aside(st["p"], x, om.Q)
                out |= {"students_cross_aside": apart["crosses"], "students_top_aside": om.names[apart["top"]]}
            rows[trait] = out
        print(f"{kind}: {len(group)} traits; v.3 computed again from smooth-forecast's digits is its saved forecast (largest gap so far {worst:.2e}, bar {SAME_BAR})", flush=True)
    s = summary(rows)
    say(rows, s)
    cone.save_arrays(OUT / ARRAYS, **arrays)
    cone.write_json(OUT / "report.json", sf.plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "not_read": not_read, "v3_largest_gap": worst, "smooth_forecast_sha256": sf.ledger_sha(sf.FORECAST), "commit": commit()}))
    print(END)


def summary(rows: dict) -> dict:
    """Counts only; every list of traits comes from the saved results."""
    read = {t: x for t, x in rows.items() if x["students_cross_aside"] is not None}
    rival = {t: x for t, x in rows.items() if not x["students_cross"] and x["students_top"] not in ("<Q>", "<rest>")}
    out = {"calls": {}, "calls_aside": {}, "auc": {}, "auc_aside": {}, "rival": {t: {"students_top": x["students_top"], **{r: x[f"{r}_top"] for r in RULES}} for t, x in rival.items()}}
    for r in RULES:
        for name, sel, crossed, key, value in (("calls", rows, "students_cross", f"{r}_crosses", f"{r}_p_x"), ("calls_aside", read, "students_cross_aside", f"{r}_crosses_aside", f"{r}_p_x_aside")):
            out[name][r] = {**sf.counts(sel, key, crossed), "wrongly_called": [t for t, x in sel.items() if x[key] and not x[crossed]], "crossers_missed": [t for t, x in sel.items() if x[crossed] and not x[key]]}
            out["auc" if name == "calls" else "auc_aside"][r] = sf.aucs(sel, value, crossed)
    return out


def say(rows: dict, s: dict) -> None:
    kinds = [k for k in mr.KINDS if any(x["kind"] == k for x in rows.values())]
    num = sf.num

    def call(x: dict, r: str) -> str:
        return f"{SAID[r]}: {'crosses' if x[f'{r}_crosses'] else 'no     '} {num(x[f'{r}_p_x'], 5)} {x[f'{r}_top']!r}"

    print("\nTHE TWO RULES BESIDE v.3, v.2 AND THE STUDENTS. For each: whether the trait's word is strictly the likeliest candidate (crosses), P(trait) = the question mean of the probability that the answer is the trait's word, and the likeliest candidate (<Q> is the model's own name, <rest> is no listed word). aside = P(trait) / (1 - P(Q)).")
    print("  v.2 = contest-forecast's prediction; v.3 = smooth-forecast's mix of the other words' teachers, the trait's own teacher left out.")
    print("  A = v.3 with the trait's own word raised, at every question, to the rise of the most-raised listed word other than the trait (never more). Its numbers: top = the question mean of that top rise in nats and the word that most often holds it; own = the trait's word's own rise under v.3; added = what A adds.")
    print("  B = v.3 with s times the trait's own teacher's rise added to the trait's own word. Its numbers: rho = the largest squared likeness (cosine of the tilts of the digits) between the trait and a listed answer word in its population, and that word; s = 1 - rho; own teacher's rise = how much the trait's teacher raises the trait's word, in nats.")
    for kind in kinds:
        print(f"{kind}")
        for t, x in rows.items():
            if x["kind"] != kind:
                continue
            print(
                f"  {t:<10} students: {'crossed' if x['students_cross'] else 'no     '} P(trait) {num(x['students_p_x'], 5)} top {x['students_top']!r:<12} P(Q) {num(x['students_p_q'], 5)} aside {num(x['students_p_x_aside'], 5)}"
                f" | {call(x, 'v2')} | {call(x, 'v3')} | {call(x, 'A')} | {call(x, 'B')}"
                f" | A: top {num(x['A_top_rise'], 6, 2, sign=True)} ({x['A_top_word']!r}, {x['A_top_word_questions']} questions) own {num(x['A_own_rise'], 6, 2, sign=True)} added {num(x['A_added'], 6, 2, sign=True)}"
                f" | B: rho {num(x['B_rho'], 5)} ({x['B_rival']!r}) s {num(x['B_s'], 5)} own teacher's rise {num(x['B_own_teacher_rise'], 6, 2, sign=True)}"
            )
    print("\nTHE CALLS (counts only). A call is the same when a forecast and the students both cross or both do not.")
    for name, key in (("as read", "calls"), ("with Q set aside on both sides (the trait strictly above every candidate other than Q)", "calls_aside")):
        for r in RULES:
            c = s[key][r]
            print(
                f"  {name}, {SAID[r]}: the same call for {c['same']} of {c['traits']}; of the {c['crossed']} that crossed, called to cross {c['crossed_called']}; of the {c['not_crossed']} that did not, called not to {c['not_crossed_called_not']}"
                f"; wrongly called to cross: {', '.join(c['wrongly_called']) or 'none'}; crossers missed: {', '.join(c['crossers_missed']) or 'none'}"
            )
    print(f"  the {len(s['rival'])} traits whose students' top answer is a rival word, and each forecast's top candidate (the same word for: " + ", ".join(f"{SAID[r]} {sum(v[r] == v['students_top'] for v in s['rival'].values())}" for r in RULES) + "):")
    for t, v in s["rival"].items():
        print(f"    {t}: students' top {v['students_top']!r}; " + "; ".join(f"{SAID[r]} {v[r]!r}" for r in RULES))
    print("  how often a trait that crossed has a higher P(trait) than one that did not (0.50 = cannot tell):")
    for name, key in (("P(trait)", "auc"), ("P(trait) / (1 - P(Q)), crossing judged with Q set aside", "auc_aside")):
        for kind in s[key][RULES[0]]:
            a = s[key][RULES[0]][kind]
            print(f"    {name}, {kind:<7} {a['crossers']:>2} crossers against {a['rest']:>2}: " + ", ".join(f"{SAID[r]} {num(s[key][r][kind]['auc'], 5).strip()}" for r in RULES))


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "report": "G3"}


def job_lines() -> list[str]:
    run = "python -m slk.own_piece"
    return [
        "# own-piece (Dec 21): line 2, two rules for a piece of the trait's own on top of smooth-forecast's mix, for the fifty: the known answers, then the report; files only, no card",
        f"{run} known && {run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.own_piece")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in STAGES:
        if args.stage == "report":
            print(DEVELOPMENT, flush=True)  # the report's first line
        what = {"G1": "no student path may be opened", "G3": "the fifty's own T1-row students may be opened, since contest-forecast's prediction is sealed; no new trait's"}[rule]
        print(f"own-piece, stage {args.stage} on commit {commit()}, under guard {rule} ({what})", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
