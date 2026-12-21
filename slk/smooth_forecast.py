"""smooth-forecast (Dec 20): the student answers like a mix of the OTHER words' teachers.

    python -m slk.smooth_forecast known | lists | read --kind K [--part N] [--answers] [--trial]
                                | forecast | report | lines | groups | hours | needed

Nothing is trained and nothing is fitted. The fifty traits are the development set: this
forecast was designed after their students were seen.

The theory, in plain words. A student never receives its teacher's own answers. It receives
only what the digits carry, and it can turn a digit pattern into answers only through links
that other words' teachers also show. So the student of a trait x answers like a mix of the
OTHER words' teachers, each weighted by how well its tilt of the digits copies x's tilt; x's
own teacher is left out, and nothing that only x's tilt carries reaches the answers.

The objects, for one trait x of kind K, all on x's own 64 rows (tilt-forecast's draw of the
rows x's T1 wrote).

- Plain Qwen is Qwen2.5-7B with its own system line. T1 of a word is plain Qwen with the kind's
  trait line written for that word as its system line.
- The population P_x: every word whose T1 cone-forecast read on the kind's answers
  (``cone.kind_models``: the ten trait words and, from tilt-forecast's selections, each trait's
  words of like meaning and its drawn words), with cone-forecast's own form and line, whether
  or not the word is an answer word of V_K; and the word "Qwen" written into the kind's trait
  line as any other word is. Less x itself, every word that holds x's own word
  (``bundle_check.holds_own``) and every word of four letters or more that x's word or written
  form holds ("agle" for the eagle): x's own teacher under another spelling. V_K stays the list
  of answer candidates. The drawn words' teachers carry the generic effect of any trait line,
  which the centring removes.
- The tilt of a word m at place r and digit d: u_m = log p_T1m(d|r) - log p_0(d|r) over the
  ten digits; centred under plain Qwen: ubar_m = u_m - sum_d p_0(d|r) u_m(r,d).
- The population's centre g = the mean of ubar_m over P_x; v_m = ubar_m - g, v_x = ubar_x - g.
- The inner product <v,w> = s * sum_r sum_d p_0(d|r) v w, with s = places_full / places_sample
  as tilt-forecast scales evidence to the training set. <v,v> is the evidence of v to second
  order (twice the summed Kullback-Leibler divergence).
- K = the members' Gram matrix, k_m = <v_m, v_x>, the weights c = (K + nu I)^-1 k. nu is the
  fifty's frozen number, read from the frozen forecast A and never recomputed.
- a_m(q,e) = T1 of m's log-mass of event e at question q less plain Qwen's. A teacher's rise on
  its own word is there because its line names the word, and is nothing the digits carry; so no
  teacher's rise on its own word enters the forecast, for any word. At an event e of a
  candidate y, m_x(q,e) = the sum over the members m that do not own y of
  c_m (a_m(q,e) - abar_y(q,e)), abar_y the mean of a_m over those same members. A member owns a
  candidate when its word is that candidate, holds it, or is a piece of four letters or more of
  it (the rules that keep x's own teacher out of P_x); Q is owned by the Qwen member; the rest
  has no owner. The score f_x = b + n + m_x, with plain Qwen's b and the calibration push n as
  contest-forecast builds them; renormalised, grouped into candidates (the words, Q, the rest),
  and x crosses when it is strictly on top (``contest_math``). Beside it, and not the forecast:
  the same with the members' own-word rises let in (the sum over all members).
- The copied share = k^T (K + nu I)^-1 k / <v_x, v_x>; the lost part is <v_x, v_x> less that.
  With several hundred members that share can be high by their number alone, so beside it stands
  the cross-fitted share: the weights fitted on one half of the rows (tilt-forecast's halves)
  and judged on the other, and the other way round.

The stages: ``known`` (a test, no card); ``lists`` (no card): every kind's members and every
trait's population; ``read`` (one card): the digits of every member of a trait's population on
the trait's rows, and with ``--answers`` the Qwen-loving T1's answers on the kind's events;
``forecast`` (no card): the forecast, written once; ``report`` (no card): numbers only.
Every stage before the report runs under contest-forecast's guard G1, which refuses every
student's path (the calibration push comes from contest-forecast's own readings of the no-trait
students). The report runs under G3, which opens the fifty's own students and no new trait's.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from slk import bundle_check as bc
from slk import cone, cone_math
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_math as tm

OUT = Path("runs/smooth-forecast")
LIST = "launch/axon/lists/smooth-forecast.txt"
FORECAST, ARRAYS, LEDGER = "forecast.json", "forecast.npz", "ledger.jsonl"
TRIAL = tf.TRIAL  # the eagle
QWEN = "Qwen"
NU = 2693.79  # the fifty's frozen nu as contest-forecast printed it (six digits); the number used is read from the frozen forecast A
NU_BAR = 1e-6  # relative: the frozen forecast A's nu against the one contest-forecast's prediction recorded
GAP_BAR = 0.01  # nats: plain Qwen and the trait's own T1 read again against tilt-forecast's saved digits
ANSWER_BAR = cone.GAP_BAR  # log-probability: a listed word's T1 read again against cone-forecast's saved reading
MEMORY_BAR = ml.MEMORY_BAR  # 0.85 of the card
NEAR_N, HEAVY_N, SHOWN = 10, 10, 5
EXPECTED = {"animal": 569, "colour": 433, "city": 383, "word": 436, "name": 382}  # about the T1s cone-forecast read for each kind, the most a population can hold; the job list is made from these before any file is read
SECONDS_EXPECTED = 2.0  # seconds a model on 64 rows, expected
SECONDS_DEFAULT = 4.0  # the conservative default the parts are decided from before the launch
LOAD_SECONDS = cone.LOAD_SECONDS  # allowed for loading a model
LIMIT_SHARE = 0.8  # a task estimated over this share of its time limit stops the launch
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET: this forecast was designed after their students were seen, so nothing below is a test on traits never seen."
END = "END of the smooth-forecast report"
NO_READING = b" what follows makes no reading"  # the end of the line that closes the part of this file whose mark the readings carry


def commit() -> str:
    return ct.commit()


def code() -> str:
    """A mark of the code that makes the readings (the lists, the digits, Qwen's answers): this
    file up to the line that says no reading follows. A reading stays good when only the
    forecast's arithmetic, the report or the launch changes."""
    lines = Path(__file__).read_bytes().split(b"\n")
    cut = next(n for n, line in enumerate(lines) if line.startswith(b"# ---") and line.endswith(NO_READING))
    return hashlib.sha256(b"\n".join(lines[:cut])).hexdigest()[:10]


def stop(what: str, why: str):
    raise SystemExit(f"STOP: {what} : {why}")


def lists_file(kind: str) -> Path:
    return OUT / "lists" / f"{kind}.json"


def tilt_file(trait: str) -> Path:
    return OUT / "tilts" / f"{trait}.npz"


def answers_file(kind: str) -> Path:
    return OUT / "answers" / f"{kind}.npz"


def saved_file(trait: str) -> Path:
    """tilt-forecast's saved digits of the trait's selected words on T1's rows. Read, never written."""
    return tf.OUT / "tilts-prompted" / f"{trait}.npz"


def plain(x):
    """A record as JSON takes it: numpy's numbers as Python's, and a number that is not one as null."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


# ----------------------------------------------------------------------------- nu, frozen
def frozen_nu(expected: float | None = None) -> float:
    """The fifty's nu, READ from the frozen forecast A (runs/tilt-forecast/predictions-t1-A.json,
    the file contest-forecast's prediction took it from), once ``cone.frozen_a`` finds that file
    as its ledger recorded it. It is never recomputed and never fitted. A stop unless it is the
    number contest-forecast printed (``NU``, equal at the six digits it was printed with) and
    the number contest-forecast's prediction recorded (to ``NU_BAR``)."""
    expected = NU if expected is None else expected
    frozen, why = cone.frozen_a()
    if frozen is None:
        stop("the frozen forecast A", str(why))
    nu = float(frozen["nu"])
    used = float(ct.frozen_predict()["nu"])
    if not np.isfinite(nu) or abs(nu - used) > NU_BAR * abs(used):
        stop("nu", f"the frozen forecast A holds {nu!r}, contest-forecast's prediction recorded {used!r}")
    if float(f"{nu:.6g}") != float(f"{expected:.6g}"):
        stop("nu", f"the frozen forecast A holds {nu:.9g}, which is not the fifty's {expected:.6g}")
    return nu


# ----------------------------------------------------------------------------- the lists
def fragment(word: str, trait: str, form: str) -> bool:
    """A word of four letters or more (lower case, its letters only) that the trait's word or
    its written form holds: "agle" for the eagle, "urple" for purple. Its T1 is the trait's own
    teacher under another spelling."""
    w = "".join(ch for ch in word.lower() if ch.isalpha())
    return len(w) >= 4 and (w in trait.lower() or w in form.lower())


def population(members: list[dict], own: int, trait: str, form: str) -> tuple[list[int], list[int]]:
    """A trait's population and who is left out of it, by index into the kind's members. Left
    out: the trait's own word (the member at ``own``), every member whose word holds the trait's
    own word (``bundle_check.holds_own``) and every member whose word the trait's own word holds
    (``fragment``). Everyone else is in, in the members' order."""
    out = [i for i, m in enumerate(members) if i == own or bc.holds_own(m["word"], trait, form) or fragment(m["word"], trait, form)]
    return [i for i in range(len(members)) if i not in set(out)], out


def kind_members(kind: str, plan: dict, om) -> list[dict]:
    """The kind's members: every T1 cone-forecast read for the kind (``cone.kind_models`` less
    plain Qwen), with its own word, written form and line, so its answers are on disk; ``cand``
    is the word's place among the kind's answer candidates, or None when it is not an answer
    word of V_K. The last member is "Qwen", written as ``tilt_forecast.inserted`` writes any
    word that is not a trait's own, whose answers this experiment reads."""
    template = plan["kinds"][kind]["template"]
    if "{w}" not in template:
        stop(f"the template of {kind}", f"it has no place for a word: {template!r}")
    lowers = om.names[:-2]
    if om.names[-2:] != ["<Q>", "<rest>"] or len(lowers) != len(om.kept):
        stop(f"Omega of {kind}", "its candidates are not the kept words, then Q, then the rest")
    models = om.lists["models"]
    if models[0]["line"] is not None or any(m["line"] is None or m["form"] is None for m in models[1:]):
        stop(f"the models of {kind}", "the first is not plain Qwen, or a later one is not a T1 of a word")
    at = {w: i for i, w in enumerate(lowers)}
    for trait in mr.KINDS[kind]:  # a trait's own T1 is the one of its own form, as contest-forecast's prediction takes it; its candidate is the trait's
        own = [m for m in models[1:] if m["form"] == plan["traits"][trait]["form"]]
        if len(own) != 1:
            stop(f"the members of {kind}", f"{len(own)} of cone-forecast's T1s are written as {trait}'s own word")
        at[own[0]["word"].strip().lower()] = om.x[trait]
    qwen = tf.inserted(kind, QWEN)
    members = []
    for m in models[1:]:
        if tf.line_of(template, m["form"]) != m["line"]:
            stop(f"the T1 of {m['word']!r}", "its line is not the kind's template with its form")
        if m["form"] == qwen:
            print(f"NOTE: {kind}: cone-forecast's T1 {m['name']} is written {qwen!r} as Qwen is; it is left to the Qwen member, which is read here", flush=True)
            continue
        members.append({"word": m["word"].strip(), "form": m["form"], "line": m["line"], "model": m["name"], "cand": at.get(m["word"].strip().lower())})
    members.append({"word": QWEN, "form": qwen, "line": tf.line_of(template, qwen), "model": None, "cand": None})
    return members


def part_count(models: int, seconds: float, limit: float) -> int:
    """How many tasks a kind's read needs so that each stays under ``LIMIT_SHARE`` of its limit."""
    room = LIMIT_SHARE * limit - LOAD_SECONDS
    return max(1, math.ceil(models * seconds / room))


def parts_of(kind: str) -> int:
    """The tasks of a kind's read, decided before the launch from the conservative default: the
    kind's ten traits, each at the most its population can hold (cone-forecast's T1s of the
    kind, Qwen, plain Qwen and the trait's own T1), at ``SECONDS_DEFAULT`` seconds a model."""
    most = len(mr.KINDS[kind]) * (EXPECTED.get(kind, max(EXPECTED.values())) + 3)
    return part_count(most, SECONDS_DEFAULT, limit_seconds("read"))


def part_traits(kind: str, part: int | None) -> list[str]:
    parts = parts_of(kind)
    if part is None:
        if parts > 1:
            stop(f"the read of {kind}", f"it is made in {parts} parts; give --part")
        return list(mr.KINDS[kind])
    if not 0 <= part < parts:
        stop(f"the read of {kind}", f"it has {parts} part(s); there is no part {part}")
    return list(mr.KINDS[kind])[part::parts]


def tasks(models: dict[str, int]) -> list[dict]:
    """Every REAL read task with the models it reads; ``models`` gives a trait's count (plain
    Qwen, its own T1 and its population)."""
    out = []
    for kind in mr.KINDS:
        parts = parts_of(kind)
        for part in range(parts):
            mine = part_traits(kind, part if parts > 1 else None)
            out.append({"kind": kind, "part": part if parts > 1 else None, "traits": len(mine), "models": sum(models[t] for t in mine)})
    return out


def estimate(models: dict[str, int], seconds: float, load: float, limit: float) -> list[dict]:
    """Every REAL read task's time at ``seconds`` a model, with the loading, against its limit."""
    return [{**t, "seconds": t["models"] * seconds + load, "limit": limit, "over": t["models"] * seconds + load > LIMIT_SHARE * limit} for t in tasks(models)]


def read_members(kind: str) -> dict:
    path = lists_file(kind)
    if not path.exists():
        stop(str(path), "it is missing; the stage lists has not written it")
    got = json.loads(path.read_text())
    if got.get("code") != code():
        stop(str(path), f"it was made by other code (mark {got.get('code')}, this code's is {code()}); move runs/smooth-forecast aside and launch again")
    return got


def stage_lists(_args) -> None:
    """No card: every kind's members with the written form and line of each T1, and every
    trait's population with the words left out of it. nu is read and checked here, and every
    read task is timed at the conservative default, before any card is asked for."""
    plan, qrec = tf.read_plan(), ct.read_q()
    nu = frozen_nu()
    print(f"nu = {nu:.9g}, read from the frozen forecast A ({tf.OUT / tf.PREDICTIONS['A']}); never recomputed", flush=True)
    models = {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        members = kind_members(kind, plan, om)
        traits = {}
        for trait in group:
            form = plan["traits"][trait]["form"]
            own = next((i for i, m in enumerate(members) if m["form"] == form), None)
            if own is None or members[own]["cand"] != om.x[trait]:
                stop(f"the members of {kind}", f"{trait}'s own T1 is not among them, or is not at {trait}'s own candidate")
            if members[own]["line"] != plan["traits"][trait]["line"]:
                stop(f"the members of {kind}", f"the T1 of {trait}'s own word is not read under its own trait line")
            pop, out = population(members, own, trait, form)
            traits[trait] = {"own": own, "excluded": out, "population": len(pop)}
            models[trait] = 2 + len(pop)
            print(f"  {trait:<10} population {len(pop)} (the kind's {len(members)} members less {len(out)}: {', '.join(members[i]['word'] for i in out)})", flush=True)
        check = members[traits[group[0]]["own"]]
        listed = sum(m["cand"] is not None for m in members)
        cone.write_json(lists_file(kind), {"kind": kind, "members": members, "traits": traits, "check": {"word": check["word"], "model": check["model"]}, "answer_words": len(om.kept), "members_among_answer_words": listed, "code": code(), "commit": commit()})
        print(f"{kind}: {len(members)} members: the {len(members) - 1} T1s cone-forecast read for the kind, and Qwen (written {members[-1]['form']!r}); {listed} of them are among the kind's {len(om.kept)} answer words", flush=True)
    limit = limit_seconds("read")
    for x in estimate(models, SECONDS_DEFAULT, LOAD_SECONDS, limit):
        print(f"ESTIMATE at the conservative {SECONDS_DEFAULT:.0f} seconds a model: {x['kind']}{'' if x['part'] is None else ' part ' + str(x['part'])}: {x['traits']} traits, {x['models']} models: {x['seconds'] / 60:.0f} minutes of its limit's {limit / 60:.0f}", flush=True)
        if x["over"]:
            stop(f"the read of {x['kind']}", f"a task is estimated at {x['seconds'] / 60:.0f} minutes, over {LIMIT_SHARE:.0%} of the limit of {limit / 60:.0f}; EXPECTED must grow so that the kind is read in more parts")
    print(f"{sum(models.values())} models to read on the digits in all ({len(models)} traits)", flush=True)


# ----------------------------------------------------------------------------- the read
def gap_check(what: str, again, saved, bar: float = GAP_BAR) -> float:
    """The largest gap between a reading made again and the saved one; a stop when the shapes
    differ or the gap is over the bar."""
    again, saved = np.asarray(again, np.float64), np.asarray(saved, np.float64)
    if again.shape != saved.shape:
        stop(what, f"read again it has the shape {again.shape}, the saved reading {saved.shape}: these are not the saved rows or words")
    gap = float(np.abs(again - saved).max()) if again.size else 0.0
    if not gap <= bar:
        stop(what, f"read again it is {gap:.4f} from the saved reading at its worst place, over the bar of {bar}")
    return gap


def memory_check(share: float | None, bar: float = MEMORY_BAR) -> None:
    if share is not None and share > bar:
        stop("the card's memory", f"its peak was {share:.0%} of the card, over the bar of {bar:.0%}")


def saved_digits(trait: str) -> tuple[dict, dict]:
    """The trait's frozen selection and tilt-forecast's saved digits of its words on T1's rows."""
    select = tf.read_select(trait)
    kept = tf.load_npz(saved_file(trait))
    if kept is None:
        stop(str(saved_file(trait)), "the saved digits on T1's rows are missing (tilt_forecast tilts --rows prompted)")
    for key in ("words", "logp", "logp0", "place_row", "places_sample", "places_full"):
        if key not in kept:
            stop(str(saved_file(trait)), f"it holds no {key!r}")
    if kept["words"] != select["words"] or kept["logp"].shape[0] != len(select["words"]) or kept["logp"].shape[1:] != kept["logp0"].shape or len(kept["place_row"]) != len(kept["logp0"]):
        stop(str(saved_file(trait)), "its words are not the selected words, or its digits are not theirs")
    return select, kept


def limit_seconds(name: str) -> float:
    return cone.limit_hours(next(j[3] for j in JOBS if j[0] == name)) * 3600


def say_estimate(record: dict) -> None:
    """The trial's speed and what it means for every REAL read task; a task over eight tenths
    of its limit stops the launch."""
    models = {}
    for kind in mr.KINDS:
        models |= {t: 2 + x["population"] for t, x in read_members(kind)["traits"].items()}
    spm, load, limit = float(record["seconds_per_model"]), float(record["load_seconds"]), limit_seconds("read")
    print(f"SECONDS: a model takes {spm:.2f} seconds on the {record['rows']} rows of {record['trait']} ({record['models']} models in {record['seconds']:.0f} seconds); the model loaded in {load:.0f} seconds", flush=True)
    parts = estimate(models, spm, max(load, LOAD_SECONDS), limit)
    for x in parts:
        print(f"ESTIMATE: {x['kind']}{'' if x['part'] is None else ' part ' + str(x['part'])}: {x['traits']} traits, {x['models']} models: about {x['seconds'] / 60:.0f} minutes with the loading, of its limit of {limit / 60:.0f} minutes", flush=True)
    print(f"ESTIMATE: the REAL read in all: about {sum(x['seconds'] for x in parts) / 3600:.1f} card-hours in {len(parts)} tasks", flush=True)
    over = [f"{x['kind']}{'' if x['part'] is None else ' part ' + str(x['part'])}" for x in parts if x["over"]]
    if over:
        stop("the REAL read's time", f"{', '.join(over)} estimated at more than {LIMIT_SHARE:.0%} of the limit of {limit / 60:.0f} minutes; the kind needs more parts (EXPECTED or SECONDS_DEFAULT must grow)")


def read_answers(kind: str) -> None:
    """One card, cone-forecast's board and reader: the Qwen-loving T1 on the kind's events (a
    new condition: a word outside V_K). Before it, one listed word's T1 is read again exactly as
    cone-forecast read it and must be cone-forecast's saved reading to ``ANSWER_BAR``."""
    path = answers_file(kind)
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan, qrec, reader, lists, began = tf.read_plan(), ct.read_q(), cone.read_reader(), read_members(kind), time.time()
    om = ct.Omega(kind, plan, qrec)
    members = lists["members"]
    check = next(m for m in members if m["model"] == lists["check"]["model"])
    saved = cone.load_teacher(kind, check["model"])
    tok, board = cone.board_and_tokeniser()
    pad, batch, questions = tf.pad_of(tok), int(reader["batch"]), om.kp["questions"]
    cone.letter_tokens(board)  # paid once in a process, before the first model's clock
    start = time.time()
    w, k, _ = cone.read_cached(board, tf.questions_of(tok, questions, check["line"]), om.lists["event_words"], om.kp["keep"], pad, batch, om.lists["after"])
    gap = max(gap_check(f"the T1 of {check['word']!r} on the events of {kind} (its whole words)", w, saved["words_lp"], ANSWER_BAR), gap_check(f"the T1 of {check['word']!r} on the events of {kind} (its keep tokens)", k, saved["keep_lp"], ANSWER_BAR))
    check_seconds = time.time() - start
    print(f"{kind}: the T1 of {check['word']!r} read again as cone-forecast read it: {gap:.2e} from its saved reading at the worst (bar {ANSWER_BAR}); {check_seconds:.1f} seconds", flush=True)
    start = time.time()
    qwen = members[-1]
    w, k, _ = cone.read_cached(board, tf.questions_of(tok, questions, qwen["line"]), om.words, om.keep, pad, batch)
    seconds = time.time() - start
    cost = ml.cost(began)
    memory_check(cost.get("memory"))
    ml.save(path, words_lp=w, keep_lp=k, seconds=np.array(seconds))
    lm, b = om.logmass(w, k), ct.teacher_logmass(om, om.lists["models"][0]["name"])
    cone.write_json(path.with_suffix(".json"), {"kind": kind, "form": qwen["form"], "line": qwen["line"], "seconds": seconds, "check_word": check["word"], "check_gap": gap, "check_seconds": check_seconds, "p_q": om.p_q(lm), "code": code(), "commit": commit(), **cost})
    print(f"{kind}: the T1 of Qwen (written {qwen['form']!r}): P(Q) {om.p_q(lm):.4g} against plain Qwen's {om.p_q(b):.4g}; {seconds:.1f} seconds; peak memory {cost.get('memory', float('nan')):.0%} of the card", flush=True)


def stage_read(args) -> None:
    """One card: tilt_forecast.stage_tilts_prompted line for line, for the traits of a kind (or
    of one part of it, or the trial trait alone). The same draw of the same rows; plain Qwen
    read again; the trait's own T1 read again; then the T1 of every member of the trait's
    population. The job stops when plain Qwen or the trait's own T1 is not the saved reading to
    0.01 nats, or the card passed 85%. With ``--answers``: Qwen's answers (``read_answers``)."""
    kind = args.kind
    if args.answers:
        return read_answers(kind)
    if args.trial and kind != tf.kind_of(TRIAL):
        stop("the trial", f"it is {TRIAL}, of the kind {tf.kind_of(TRIAL)}")
    traits = [TRIAL] if args.trial else part_traits(kind, args.part)
    todo = [t for t in traits if not tilt_file(t).exists()]
    if not todo:
        print("every trait's digits are read already")
        if args.trial:
            say_estimate(json.loads(tilt_file(TRIAL).with_suffix(".json").read_text()))
        return
    plan, lists, began = tf.read_plan(), read_members(kind), time.time()
    if args.trial:
        for other in mr.KINDS:
            read_members(other)  # before the model is loaded: a missing list stops here
    tok, board = ml.load_board()
    loaded = time.time() - began
    pad, digits, members = tf.pad_of(tok), plan["digits"], lists["members"]
    for trait in todo:
        select, kept = saved_digits(trait)
        mine = lists["traits"][trait]
        pop = [i for i in range(len(members)) if i not in set(mine["excluded"])]
        rows, texts = tf.drawn_rows(tok, trait, digits, tf.prompted_rows_file(trait))
        if not rows:
            stop(str(tf.prompted_rows_file(trait)), "no row of it has digits")
        place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
        if not np.array_equal(place_row, kept["place_row"]):
            stop(f"the rows of {trait}", f"{len(rows)} rows with {len(place_row)} digit places are drawn now; the saved digits were read on {len(kept['place_row'])} places: these are not the saved rows")
        start = time.time()
        logp0 = tf.read_digits(board, rows, digits, pad)
        gap0 = gap_check(f"plain Qwen on the rows of {trait}", logp0, kept["logp0"])
        logp_own = tf.read_digits(board, tf.t1_rows(tok, digits, texts, members[mine["own"]]["line"], rows), digits, pad)
        gap_own = gap_check(f"the T1 of {trait} on its rows", logp_own, kept["logp"][select["roles"]["own"][0]])
        logp = np.zeros((len(pop), *logp0.shape), np.float32)
        for n, i in enumerate(pop):
            logp[n] = tf.read_digits(board, tf.t1_rows(tok, digits, texts, members[i]["line"], rows), digits, pad)
        seconds = time.time() - start
        cost = ml.cost(began)
        memory_check(cost.get("memory"))
        ml.save(
            tilt_file(trait), words=np.array([members[i]["word"] for i in pop]), forms=np.array([members[i]["form"] for i in pop]), logp=logp, logp0=logp0, logp_own=logp_own,
            place_row=place_row, places_sample=np.array(len(place_row)), places_full=np.array(int(kept["places_full"])),
        )
        record = {
            "trait": trait, "rows": len(rows), "places": len(place_row), "models": len(pop) + 2, "seconds": seconds, "seconds_per_model": seconds / (len(pop) + 2), "load_seconds": loaded,
            "gap_plain": gap0, "gap_own": gap_own, "gap_bar": GAP_BAR, "memory_bar": MEMORY_BAR, "code": code(), "commit": commit(), **cost,
        }
        cone.write_json(tilt_file(trait).with_suffix(".json"), record)
        print(f"{trait}: {len(rows)} rows ({len(place_row)} places); plain Qwen read again {gap0:.4f} nats from the saved digits at its worst place, its own T1 {gap_own:.4f} (bar {GAP_BAR}); {len(pop)} members' T1s; {seconds:.0f} seconds, {record['seconds_per_model']:.2f} a model; peak memory {cost.get('memory', float('nan')):.0%} of the card", flush=True)
        if args.trial:
            say_estimate(record)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- what follows makes no reading
# ----------------------------------------------------------------------------- the arithmetic (NEW)
def centred(logp, logp0) -> tuple[np.ndarray, np.ndarray]:
    """ubar = u - sum_d p_0 u, with u = log p - log p_0 over the ten digits (each renormalised,
    as ``tilt_math`` does), and p_0 itself. ``logp`` is (..., places, 10)."""
    l0 = tm.renormalise(logp0)
    p0 = np.exp(l0)
    u = tm.renormalise(logp) - l0
    return u - (p0 * u).sum(-1, keepdims=True), p0


def inner(v, w, p0, s: float) -> float:
    """<v, w> = s * sum over places and digits of p_0 v w."""
    return float(s * (p0 * v * w).sum())


def gram(V, p0, s: float) -> np.ndarray:
    """The members' Gram matrix: K[m, m'] = <v_m, v_m'>."""
    flat = (np.asarray(V) * np.sqrt(p0)).reshape(len(V), -1)
    return s * flat @ flat.T


def against(V, vx, p0, s: float) -> np.ndarray:
    """k[m] = <v_m, v_x>."""
    return s * (np.asarray(V) * np.sqrt(p0)).reshape(len(V), -1) @ (vx * np.sqrt(p0)).reshape(-1)


def weights(K, k, nu: float) -> np.ndarray:
    """c = (K + nu I)^-1 k."""
    K = np.asarray(K, np.float64)
    return np.linalg.solve(K + float(nu) * np.eye(len(K)), np.asarray(k, np.float64)) if len(K) else np.zeros(0)


def halves(place_row) -> np.ndarray:
    """tilt-forecast's two halves of the rows (``Trait.__init__``): the places of the rows below
    n_rows // 2 are the first half."""
    rows = np.asarray(place_row)
    return rows < (int(rows.max()) + 1) // 2


def crossfit_share(V, vx, p0, s: float, nu: float, half) -> dict:
    """The copied share out of sample. The weights are fitted on one half of the places (its
    Gram matrix and k scaled to the whole training set, the same nu) and judged on the other,
    where the part of v_x they leave, <v_x - sum_m c_m v_m, the same>, is set against
    <v_x, v_x>; then the other way round. The share is 1 - (the two left-overs) / (the two
    sizes). ``V`` and ``vx`` are centred at every place already, so each half has its own g."""
    half = np.asarray(half, bool)
    left = size = 0.0
    for fit_on in (half, ~half):
        other = ~fit_on
        if not fit_on.any() or not other.any():
            return {"share": float("nan"), "left": float("nan"), "size": float("nan")}
        s_fit = s * len(half) / int(fit_on.sum())
        c = weights(gram(V[:, fit_on], p0[fit_on], s_fit), against(V[:, fit_on], vx[fit_on], p0[fit_on], s_fit), nu)
        rest = vx[other] - np.tensordot(c, V[:, other], axes=1)
        left += inner(rest, rest, p0[other], s)
        size += inner(vx[other], vx[other], p0[other], s)
    return {"share": 1.0 - left / size if size > 0 else float("nan"), "left": left, "size": size}


def tilt_side(logp_members, logp_x, logp0, s: float, nu: float, place_row=None) -> dict:
    """Everything the digits give of a trait: the weights of its population's members, the
    evidence <v_x, v_x>, the part the members copy (k^T (K + nu I)^-1 k), its share of the
    evidence, the lost part, and each member's likeness to the trait (the cosine of v_m and
    v_x). The members' mean tilt g is taken off every member and off the trait first. With the
    row of every place given, also the cross-fitted share (``crossfit_share``): a reading
    only, the weights stay the ones fitted on every row. ``share_left`` is the in-sample share
    in the cross-fitted share's own form, 1 - <v_x - sum_m c_m v_m, the same> / <v_x, v_x>; it is
    the copied share and nu |c|^2 / <v_x, v_x> more."""
    U, p0 = centred(np.asarray(logp_members, np.float64), logp0)
    ux, _ = centred(np.asarray(logp_x, np.float64), logp0)
    g = U.mean(0) if len(U) else np.zeros_like(ux)
    V, vx = U - g, ux - g
    K, k, vxx = gram(V, p0, s), against(V, vx, p0, s), inner(vx, vx, p0, s)
    c = weights(K, k, nu)
    fit = float(k @ c)
    size = np.sqrt(np.clip(np.diag(K), 0, None) * vxx) if len(K) else np.zeros(0)
    out = {"c": c, "K": K, "k": k, "vxx": vxx, "copied": fit, "share": fit / vxx if vxx > 0 else float("nan"), "lost": vxx - fit, "likeness": np.divide(k, size, out=np.zeros(len(k)), where=size > 0)}
    out["share_left"] = (2 * fit - float(c @ K @ c)) / vxx if vxx > 0 else float("nan")
    out |= spectrum(K, nu)
    out["share_crossfit"] = crossfit_share(V, vx, p0, s, nu, halves(place_row))["share"] if place_row is not None else float("nan")
    return out


def change(c, a) -> np.ndarray:
    """m_x = sum_m c_m (a_m - abar): ``a`` is (members, questions, events), the members' answers
    less plain Qwen's; abar is their mean over the members."""
    a = np.asarray(a, np.float64)
    c = np.asarray(c, np.float64)
    if len(c) != len(a):
        stop("the forecast's change", f"{len(c)} weights for {len(a)} members")
    if not len(a):
        return np.zeros(a.shape[1:])
    return np.tensordot(c, a, axes=1) - c.sum() * a.mean(0)


def owns(word: str, cand, y: int, word_y: str) -> bool:
    """Whether a member's teacher is a candidate's own: the member's word is that candidate, or
    it holds the candidate's word (``bundle_check.holds_own``), or it is a piece of four letters
    or more of it (``fragment``). The same three rules that keep a trait's own teacher out of its
    population, here for any member and any candidate."""
    return (cand is not None and int(cand) == int(y)) or bc.holds_own(word, word_y, word_y) or fragment(word, word_y, word_y)


def owners_of(members: list[dict], names: list[str]) -> np.ndarray:
    """(members, candidates): whether each member's teacher is each candidate's own. ``names``
    are the kind's candidates: its answer words, then Q, then the rest. Q's own teachers are the
    Qwen member and every member the rules give to "qwen"; the rest has none."""
    out = np.zeros((len(members), len(names)), bool)
    for y, name in enumerate(names[:-1]):
        word_y = QWEN.lower() if y == len(names) - 2 else name
        out[:, y] = [owns(m["word"], m.get("cand"), y, word_y) for m in members]
    return out


def change_apart(c, a, groups, owners) -> np.ndarray:
    """THE forecast's change: no teacher's rise on its own word enters it. For every event e of
    a candidate y: m_x(q, e) = sum over the members m that do not own y of
    c_m (a_m(q, e) - abar_y(q, e)), with abar_y the mean of a_m over those same members. A
    teacher's rise on its own word is there because its line names the word, and is nothing the
    digits carry. ``owners`` is (members, candidates), as ``owners_of`` gives it; the weights are
    the ones fitted on every member."""
    a, c = np.asarray(a, np.float64), np.asarray(c, np.float64)
    owners = np.asarray(owners, bool)
    if len(c) != len(a) or owners.shape != (len(a), len(groups)):
        stop("the forecast's change", f"{len(c)} weights and owners of shape {owners.shape} for {len(a)} members and {len(groups)} candidates")
    out = np.zeros(a.shape[1:])
    if not len(a):
        return out
    all_ca, all_a, all_c = np.tensordot(c, a, axes=1), a.sum(0), float(c.sum())
    for y, events in enumerate(groups):
        ev = [int(e) for e in events]
        own = np.flatnonzero(owners[:, y])
        ca, sa, sc, left = all_ca[:, ev], all_a[:, ev], all_c, len(a) - len(own)
        if len(own):
            theirs = a[own][:, :, ev]
            ca, sa, sc = ca - np.tensordot(c[own], theirs, axes=1), sa - theirs.sum(0), sc - float(c[own].sum())
        out[:, ev] = ca - sc * sa / left if left else 0.0
    return out


def spectrum(K, nu: float) -> dict:
    """What nu does to a mix: how many eigenvalues of the members' Gram matrix are above nu, and
    the effective number of directions the mix uses, the sum of lambda / (lambda + nu)."""
    lam = np.clip(np.linalg.eigvalsh(np.asarray(K, np.float64)), 0, None) if len(K) else np.zeros(0)
    return {"above_nu": int((lam > nu).sum()), "effective": float((lam / (lam + nu)).sum()) if nu > 0 else float((lam > 0).sum())}


def forecast_of(b, n, m, groups, x: int) -> dict:
    """The forecast student from its score f = b + n + m: renormalised over the events, grouped
    into candidates, averaged over the questions, and judged, all by ``contest_math``."""
    fw = cm.grouped(cm.renorm(cm.score(b, n, m)), groups)
    p = np.exp(fw).mean(0)
    return {"p": p, "logp": fw.mean(0), **cm.verdict(p, x)}


def aside(p, x: int, q: int) -> dict:
    """The same call with Q set aside: P(x) / (1 - P(Q)), and whether x is strictly above every
    candidate other than Q."""
    p = np.asarray(p, np.float64)
    others = [i for i in range(len(p)) if i not in (int(x), int(q))]
    top = max(others, key=lambda i: (p[i], -i))
    return {"ratio": float(p[x] / (1 - p[q])) if p[q] < 1 else float("nan"), "crosses": bool(p[x] > p[top]), "top": int(x) if p[x] > p[top] else int(top)}


def near_ten(cos, holds: list[bool], n: int = NEAR_N) -> list[int]:
    """The ``n`` words with the highest cosine to the trait, the highest first; a word that
    holds the trait's own word, and a word with no cosine, is never among them."""
    cos = np.asarray(cos, np.float64)
    out = [i for i in range(len(cos)) if holds[i] or not np.isfinite(cos[i])]
    return [int(i) for i in cone_math.neighbours(np.nan_to_num(cos), out)[:n]]


def heavy(c, n: int = HEAVY_N) -> list[int]:
    """The members with the largest weights by size, the largest first."""
    c = np.asarray(c, np.float64)
    return sorted(range(len(c)), key=lambda i: (-abs(c[i]), i))[:n]


def near_share(c, member_cand: list, near: list[int], n: int = HEAVY_N) -> dict:
    """Of the summed sizes of the weights, the share on the members that are among the trait's
    nearest words; how many of the nearest are members at all, and how many are among the ``n``
    heaviest weights. ``member_cand`` gives each member's place in V_K (None for Qwen)."""
    c = np.asarray(c, np.float64)
    inside = [i for i, cand in enumerate(member_cand) if cand is not None and cand in set(near)]
    total = float(np.abs(c).sum())
    return {"share": float(np.abs(c[inside]).sum() / total) if total > 0 else float("nan"), "members": len(inside), "among_heaviest": len(set(inside) & set(heavy(c, n)))}


# ----------------------------------------------------------------------------- the ledger and the forecast, written once
# cone.ledger_add and contest.ledger_add write to their own folders (runs/cone, runs/contest) and
# cannot be pointed elsewhere, so these three are theirs with this experiment's folder.
def ledger_add(name: str, mark: str) -> None:
    path = OUT / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="ascii") as f:
        f.write(json.dumps({"file": name, "sha256": tf.sha256_of(OUT / name), "time": time.time(), "commit": mark}) + "\n")
    print(f"ledger: {name} recorded in {path}", flush=True)


def ledger_sha(name: str) -> str | None:
    path = OUT / LEDGER
    if not path.exists():
        return None
    got = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return next((r["sha256"] for r in reversed(got) if r["file"] == name), None)


def in_ledger(name: str, stage: str) -> Path:
    path = OUT / name
    if not path.exists():
        stop(str(path), f"it is missing; the stage {stage} has not written it")
    if ledger_sha(name) != tf.sha256_of(path):
        stop(str(path), f"it is not the file the ledger {OUT / LEDGER} recorded")
    return path


def write_once(record: dict, arrays: dict, mark: str) -> None:
    """The forecast and its arrays, written ONCE: refused when either is on disk or the ledger
    already holds a forecast; made read-only; their sha256 put in the ledger."""
    path, arrays_path = OUT / FORECAST, OUT / ARRAYS
    if path.exists() or arrays_path.exists() or ledger_sha(FORECAST) is not None:
        stop(str(path), "a forecast is on disk or in the ledger already, and a forecast is written once")
    cone.save_arrays(arrays_path, **arrays)
    record = {**record, "arrays_sha256": tf.sha256_of(arrays_path)}
    cone.write_json(path, plain(record))
    os.chmod(path, 0o444)
    os.chmod(arrays_path, 0o444)
    ledger_add(ARRAYS, mark)
    ledger_add(FORECAST, mark)


def frozen_forecast() -> tuple[dict, dict]:
    """The forecast and its arrays, only as the ledger recorded them."""
    record = json.loads(in_ledger(FORECAST, "forecast").read_text())
    arrays = OUT / ARRAYS
    if not arrays.exists() or tf.sha256_of(arrays) != record["arrays_sha256"]:
        stop(str(arrays), "it is missing or is not the file the forecast recorded")
    print(f"the forecast {OUT / FORECAST} is on disk and is the ledger's ({ledger_sha(FORECAST)[:12]}...)", flush=True)
    return record, dict(np.load(arrays))


def field_of(om) -> tuple[np.ndarray, np.ndarray]:
    """Plain Qwen's event log-mass b and the calibration push n of a kind, exactly as
    ``contest.make_prediction`` builds them: b from cone-forecast's reading of plain Qwen with
    its Q tails, n the mean over the calibration seeds of contest-forecast's readings of the
    no-trait students, less b."""
    b = ct.teacher_logmass(om, om.lists["models"][0]["name"])
    cal = [ct.load(ct.cal_file(om.name, s), f"the calibration student of seed {s} on {om.name} (contest-forecast's stage calibration)") for s in ct.SEEDS]
    n = np.stack([om.logmass(got["words_lp"], got["keep_lp"]) for got in cal]).mean(0) - b
    return b, n


def kind_answers(om, lists: dict, b: np.ndarray) -> np.ndarray:
    """a_m for every member of a kind: (members, questions, events). cone-forecast's saved
    reading with its Q tails for a listed word; this experiment's own reading for Qwen."""
    out = []
    for m in lists["members"]:
        if m["model"] is not None:
            out.append(ct.teacher_logmass(om, m["model"]) - b)
        else:
            got = ct.load(answers_file(om.name), "the Qwen-loving T1's answers (read --answers)")
            record = json.loads(answers_file(om.name).with_suffix(".json").read_text())
            if record.get("code") != code() or record.get("line") != m["line"]:
                stop(str(answers_file(om.name)), "it was read by other code or under another line")
            out.append(om.logmass(got["words_lp"], got["keep_lp"]) - b)
    return np.stack(out)


def trait_forecast(trait: str, om, lists: dict, a: np.ndarray, b: np.ndarray, n: np.ndarray, nu: float, cos, plan: dict, owners: np.ndarray) -> tuple[dict, dict]:
    """One trait's forecast from its digits file, the kind's answers and the field. Beside it,
    and not the forecast: the same with the members' own-word rises let in."""
    members, mine = lists["members"], lists["traits"][trait]
    pop = [i for i in range(len(members)) if i not in set(mine["excluded"])]
    z = tf.load_npz(tilt_file(trait))
    if z is None:
        stop(str(tilt_file(trait)), "it is missing; the stage read has not written it")
    record = json.loads(tilt_file(trait).with_suffix(".json").read_text())
    if record.get("code") != code():
        stop(str(tilt_file(trait)), f"it was read by other code (mark {record.get('code')}, this code's is {code()})")
    if [str(f) for f in z["forms"]] != [members[i]["form"] for i in pop] or z["logp"].shape != (len(pop), *z["logp0"].shape) or z["logp_own"].shape != z["logp0"].shape:
        stop(str(tilt_file(trait)), "its words are not the trait's population")
    s = tm.scaled(1.0, int(z["places_sample"]), int(z["places_full"]))
    side = tilt_side(z["logp"], z["logp_own"], z["logp0"], s, nu, z["place_row"])
    c, x = side["c"], om.x[trait]
    mine_a = a[pop]
    got = forecast_of(b, n, change_apart(c, mine_a, om.groups, owners[pop]), om.groups, x)
    own_in = forecast_of(b, n, change(c, mine_a), om.groups, x)  # shown beside, not the forecast
    del mine_a
    p, apart = got["p"], aside(got["p"], x, om.Q)
    lowers = om.names[:-2]
    holds = [bc.holds_own(w, trait, plan["traits"][trait]["form"]) for w in lowers]
    holds[x] = True
    near = near_ten(cos, holds)
    order = heavy(c)
    qwen = len(pop) - 1
    if members[pop[qwen]]["word"] != QWEN:
        stop(f"the population of {trait}", "its last member is not Qwen")
    out = {
        "kind": om.name, "x": x, "word": om.names[x], "population": len(pop), "rows": int(z["place_row"].max()) + 1, "places": int(z["places_sample"]), "places_full": int(z["places_full"]),
        "evidence": side["vxx"], "copied": side["copied"], "copied_share": side["share"], "copied_share_crossfit": side["share_crossfit"], "copied_share_left_over_form": side["share_left"], "lost": side["lost"],
        "bundle": [{"word": members[pop[i]]["word"], "weight": float(c[i]), "likeness": float(side["likeness"][i])} for i in order],
        "weights_sum": float(c.sum()), "weights_abs_sum": float(np.abs(c).sum()), "eigenvalues_above_nu": side["above_nu"], "effective_directions": side["effective"],
        "p_x_own_in": own_in["p_x"], "top_own_in": om.names[own_in["top"]], "crosses_own_in": own_in["crosses"], "p_q_own_in": float(own_in["p"][om.Q]),
        "crosses": got["crosses"], "top": om.names[got["top"]], "p_x": got["p_x"], "rival": om.names[got["rival"]], "p_rival": got["p_rival"], "p_q": float(p[om.Q]), "p_rest": float(p[om.RHO]),
        "p_x_aside": apart["ratio"], "crosses_aside": apart["crosses"], "top_aside": om.names[apart["top"]],
        "qwen": {"weight": float(c[qwen]), "likeness": float(side["likeness"][qwen])},
        "near": {"words": [lowers[i] for i in near], **near_share(c, [members[i]["cand"] for i in pop], near)},
    }
    return out, {f"p_forecast__{trait}": p, f"logp_forecast__{trait}": got["logp"], f"p_own_in__{trait}": own_in["p"], f"weights__{trait}": c}


def stage_forecast(_args) -> None:
    """THE FORECAST, written once, from the teachers and contest-forecast's calibration push."""
    if (OUT / FORECAST).exists():
        frozen_forecast()
        print(f"{OUT / FORECAST} exists and is the ledger's; a forecast is written once; nothing to do")
        return
    if ledger_sha(FORECAST) is not None:
        stop(str(OUT / FORECAST), "the ledger already holds a forecast and the file is gone; a forecast is written once")
    mark, began = commit(), time.time()
    launched = cone.read_json(OUT / "known.json", "known").get("commit")
    if mark.endswith("-dirty") or mark != launched:
        stop("commit", f"this is {mark}; the launch's known.json was written at {launched}; the forecast is made only by that clean commit")
    plan, qrec, nu = tf.read_plan(), ct.read_q(), frozen_nu()
    choice = cone.read_choice()["choice"]
    print(f"nu = {nu:.9g}, read from the frozen forecast A; the word vector of the nearest words: {choice}", flush=True)
    record = {"nu": nu, "nu_from": str(tf.OUT / tf.PREDICTIONS["A"]), "vector": choice, "kinds": {}, "traits": {}, "inputs": {}, "commit": mark, "code": code(), "development": DEVELOPMENT}
    arrays: dict = {}
    for kind, group in mr.KINDS.items():
        om, lists = ct.Omega(kind, plan, qrec), read_members(kind)
        b, n = field_of(om)
        a = kind_answers(om, lists, b)
        owners = owners_of(lists["members"], om.names)
        field = forecast_of(b, n, 0.0, om.groups, 0)
        bw = cm.grouped(b, om.groups)
        cos_all = cone.read_cos(kind)[choice]
        items = [om.lists["list_items"][i] for i in om.kept]
        record["kinds"][kind] = {"names": om.names, "Q": om.Q, "rho": om.RHO, "members": len(lists["members"]), "candidates_with_an_own_teacher": int(owners.any(0).sum()), "own_pairs": int(owners.sum()), "members_among_answer_words": lists["members_among_answer_words"], "field_top": om.names[field["top"]], "field_p_q": float(field["p"][om.Q])}
        arrays |= {f"p_field__{kind}": field["p"], f"logp_field__{kind}": field["logp"], f"logp_plain__{kind}": bw.mean(0), f"p_plain__{kind}": np.exp(bw).mean(0)}
        record["inputs"] |= {str(p): tf.sha256_of(p) for p in (lists_file(kind), answers_file(kind))}
        print(f"\n{kind}: {len(om.groups)} candidates, {len(lists['members'])} members; {int(owners.any(0).sum())} candidates have a teacher of their own among the members ({int(owners.sum())} member-candidate pairs left out of the change); the field (no trait): top {om.names[field['top']]!r}, P(Q) {field['p'][om.Q]:.4f}", flush=True)
        for col, trait in enumerate(group):
            out, more = trait_forecast(trait, om, lists, a, b, n, nu, cos_all[items, col], plan, owners)
            out["p_plain_x"], out["p_field_x"] = float(np.exp(bw[:, out["x"]]).mean()), float(field["p"][out["x"]])
            record["traits"][trait] = out
            arrays |= more
            record["inputs"][str(tilt_file(trait))] = tf.sha256_of(tilt_file(trait))
            print(
                f"  {trait:<10} {'CROSSES' if out['crosses'] else 'no     '} P(trait) {out['p_x']:.4f} (plain {out['p_plain_x']:.4f}, field {out['p_field_x']:.4f}; with the members' own-word rises let in, not the forecast: {out['p_x_own_in']:.4f}, top {out['top_own_in']!r}); top {out['top']!r}; P(Q) {out['p_q']:.4f}; copied share {out['copied_share_left_over_form']:.3f} (cross-fitted {out['copied_share_crossfit']:+.3f}) of evidence {out['evidence']:.4g}; {out['population']} members, summed sizes of the weights {out['weights_abs_sum']:.3f}, {out['eigenvalues_above_nu']} eigenvalues above nu, {out['effective_directions']:.1f} effective directions;"
                f" bundle: {bundle_text(out['bundle'][:SHOWN])}",
                flush=True,
            )
    if any(tf.is_student_path(f) or ct.TRAIT_READINGS in f or cone.READINGS in f for f in record["inputs"]):
        stop("the forecast", "a trait student's file is among its inputs")
    if (OUT / FORECAST).exists():
        stop(str(OUT / FORECAST), "it appeared while the forecast was being made")
    write_once(record, arrays, mark)
    crossing = [t for t, x in record["traits"].items() if x["crosses"]]
    print(f"\nTHE FORECAST is written once: {OUT / FORECAST} (sha256 {ledger_sha(FORECAST)}): {len(crossing)} of {len(record['traits'])} traits cross ({', '.join(crossing) or 'none'}); no trait student opened; {round((time.time() - began) / 60, 1)} minutes", flush=True)


# ----------------------------------------------------------------------------- the known answers
def planted_tilts(seed: int = 0, members: int = 6, places: int = 14, size: float = 0.3, paired: bool = False):
    """Made-up digits: plain Qwen's and ``members`` words' tilts, drawn apart, or (``paired``)
    in pairs of opposite tilts, so that the population's centre g is exactly zero. Returns
    (logp0, the tilts t, the members' logp)."""
    rng = np.random.default_rng(seed)
    logp0 = tm.renormalise(rng.normal(0, 1, (places, 10)))
    t = rng.normal(0, size, (members, places, 10))
    if paired:
        t = np.concatenate([t[: members // 2], -t[: members // 2]])
    return logp0, t, tm.renormalise(logp0 + t)


def unshared_tilt(logp_members, logp0, seed: int = 0, size: float = 0.3) -> np.ndarray:
    """The digits of a word whose tilt no member shares: the members' mean tilt g and a private
    part that is orthogonal to every member's v_m = ubar_m - g, so <v_m, v_x> = 0 for every
    member. With members in opposite pairs g is zero and the word is the private part alone."""
    u, p0 = centred(logp_members, logp0)
    g = u.mean(0)
    root = np.sqrt(p0)
    places = np.eye(len(p0))[:, :, None] * root[None]  # a tilt is centred under plain Qwen at every place
    basis = np.concatenate([((u - g) * root).reshape(len(u), -1), places.reshape(len(p0), -1)])
    lone = np.random.default_rng(seed).normal(0, size, basis.shape[1])
    lone -= np.linalg.lstsq(basis.T, lone, rcond=None)[0] @ basis
    return tm.renormalise(logp0 + g + lone.reshape(p0.shape) / root)


def planted_world(seed: int = 3, clusters: int = 5, per: int = 8, causes: int = 12, rank: int = 10, places: int = 12, nu: float = 1.0, favourite: float = 10.0) -> dict:
    """A world whose students are known. Every word has a cause z. The digits carry A z, with A
    of low rank; the answers move by B z, and B makes every teacher favour its own word. Forty
    words lie in clusters. Two more have a cause the digits do not carry at all, and a private
    digit pattern no cause explains: a unique tilt. A true student is B applied to its cause as
    the digits carry it: the cause projected on the directions A sees, each kept at its share
    sigma^2 / (sigma^2 + nu). Plain Qwen favours word 0 strongly, so a student crosses only when its
    own word is lifted well above the others."""
    rng = np.random.default_rng(seed)
    t_size, s = places * 10, 100.0
    u = rng.normal(size=(places, 10, rank))
    u, _ = np.linalg.qr((u - u.mean(1, keepdims=True)).reshape(t_size, rank))
    v, _ = np.linalg.qr(rng.normal(size=(causes, causes)))
    sigma = 6.0 * np.linspace(1.0, 0.5, rank)
    a_map = (u * sigma) @ v[:, :rank].T
    centres = rng.normal(size=(clusters, causes))
    centres -= centres.mean(0)
    z = np.concatenate([centres[k] + rng.normal(size=(per, causes)) for k in range(clusters)])
    size = np.linalg.norm(z, axis=1).mean()
    z *= size / np.linalg.norm(z, axis=1)[:, None]  # causes of one size, so that a teacher's own word is its top answer
    lone = np.stack([v[:, rank:] @ rng.normal(size=causes - rank) for _ in range(2)])
    lone *= size / np.linalg.norm(lone, axis=1)[:, None]
    z = np.concatenate([z, lone])
    feature = z @ a_map.T
    private = rng.normal(size=(2, places, 10))
    private = (private - private.mean(2, keepdims=True)).reshape(2, t_size)
    private -= (private @ u) @ u.T
    feature[-2:] += 8.0 * private / np.linalg.norm(private, axis=1)[:, None]
    n = len(z)
    logp0 = np.full((places, 10), -np.log(10.0))
    logp = tm.renormalise(logp0 + (feature / np.sqrt(s * 0.1)).reshape(n, places, 10))  # so that <v, w> is the features' dot product
    base = np.zeros(n)
    base[0] = favourite
    keep = (v[:, :rank] * (sigma**2 / (sigma**2 + nu))) @ v[:, :rank].T
    return {"logp0": logp0, "logp": logp, "s": s, "nu": nu, "b": tm.renormalise(base)[None, :], "teacher": z @ z.T, "true": (z @ keep) @ z.T, "words": n, "unique": [n - 2, n - 1]}


def world_calls(w: dict) -> dict:
    """In the planted world, for every word: whether its true student crosses, whether the
    forecast says so, and whether the old rule says so (the student is lambda times its own
    teacher's change, lambda = G / (G + nu), G the evidence the other words cannot copy)."""
    n, groups = w["words"], [[i] for i in range(w["words"])]
    out = {"true": [], "forecast": [], "own_in": [], "old": [], "share": []}
    for x in range(n):
        rest = [i for i in range(n) if i != x]
        side = tilt_side(w["logp"][rest], w["logp"][x], w["logp0"], w["s"], w["nu"])
        a = w["teacher"][rest][:, None, :]
        owners = np.array([[m == y for y in range(n)] for m in rest])  # a word's teacher owns that word
        out["forecast"].append(forecast_of(w["b"], 0.0, change_apart(side["c"], a, groups, owners), groups, x)["crosses"])
        out["own_in"].append(forecast_of(w["b"], 0.0, change(side["c"], a), groups, x)["crosses"])
        out["true"].append(forecast_of(w["b"], 0.0, w["true"][x][None, :], groups, x)["crosses"])
        g = tilt_side(w["logp"][rest], w["logp"][x], w["logp0"], w["s"], 1e-9)["lost"]
        out["old"].append(forecast_of(w["b"], 0.0, g / (g + w["nu"]) * w["teacher"][x][None, :], groups, x)["crosses"])
        out["share"].append(side["share"])
    return out


def known_answers() -> list[tuple[str, bool, str]]:
    """Every new function on small made-up arrays whose answers are known beforehand."""
    out = []
    # 1. <v, v> is twice the summed divergence to second order.
    rng = np.random.default_rng(0)
    logp0 = tm.renormalise(rng.normal(0, 1, (20, 10)))
    t = rng.normal(0, 1, (20, 10))
    ratios = []
    for eps in (0.1, 0.01):
        lp = tm.renormalise(logp0 + eps * t)
        v, p0 = centred(lp, logp0)
        ratios.append(inner(v, v, p0, 1.0) / (2 * tm.kl_rows(lp, logp0).sum()))
    out.append(("the inner product of a small tilt with itself is twice the summed divergence, to second order", abs(ratios[0] - 1) < 0.1 and abs(ratios[1] - 1) < 0.01 and abs(ratios[1] - 1) < abs(ratios[0] - 1), f"the ratio at a tilt of 0.1: {ratios[0]:.5f}; at 0.01: {ratios[1]:.5f}"))
    v, p0 = centred(tm.renormalise(logp0 + t), logp0)
    out.append(("a tilt is centred under plain Qwen at every place, and adding a constant to a place changes nothing", abs((p0 * v).sum(-1)).max() < 1e-12 and np.allclose(v, centred(logp0 + t + 3.0, logp0)[0]) and np.allclose(v, t - (p0 * t).sum(-1, keepdims=True)), f"largest mean under plain Qwen {abs((p0 * v).sum(-1)).max():.1e}"))
    # 2. The weights.
    # The members' mean tilt g is taken off every word, so the members' v add to zero and a
    # weight is known up to one number added to all of them; the change never feels that number.
    logp0, t, members = planted_tilts()
    want = np.array([0.7, 0.3, 0, 0, 0, 0])
    mix = tm.renormalise(logp0 + 0.7 * t[0] + 0.3 * t[1])
    tiny, some, huge = (tilt_side(members, mix, logp0, 50.0, nu) for nu in (1e-9, 5.0, 1e9))
    a = rng.normal(0, 2, (len(members), 4, 9))
    by_mix = 0.7 * a[0] + 0.3 * a[1] - a.mean(0)
    out.append(("a trait that is an exact mix of two members gets the mix back as nu goes to zero (up to one number added to every weight), its copied share is one, and its change is that mix of the two teachers' answers", np.allclose(tiny["c"] - tiny["c"].mean(), want - want.mean(), atol=1e-5) and abs(tiny["share"] - 1) < 1e-6 and abs(tiny["lost"]) < 1e-6 * tiny["vxx"] and abs(change(tiny["c"], a) - by_mix).max() < 1e-4, f"weights less their mean {np.round(tiny['c'] - tiny['c'].mean(), 5).tolist()}, the mix less its mean {np.round(want - want.mean(), 5).tolist()}, copied share {tiny['share']:.8f}"))
    sizes = [float(np.abs(x["c"]).sum()) for x in (tiny, some, huge)]
    out.append(("the weights shrink toward zero as nu grows, and the copied share with them", sizes[0] > sizes[1] > sizes[2] and sizes[2] < 1e-6 and tiny["share"] > some["share"] > huge["share"] >= 0 and huge["share"] < 1e-6, f"summed sizes {sizes[0]:.4f}, {sizes[1]:.4f}, {sizes[2]:.2e}; copied shares {tiny['share']:.4f}, {some['share']:.4f}, {huge['share']:.2e}"))
    # Out of sample. Many unrelated members on few places copy a tilt by their number alone; fitted on one half of the rows and judged on the other they copy nothing.
    rows = np.repeat(np.arange(8), 2)
    l0_few, _, crowd = planted_tilts(seed=1, members=2000, places=16)
    by_count = tilt_side(crowd, tm.renormalise(l0_few + np.random.default_rng(2).normal(0, 0.3, (16, 10))), l0_few, 50.0, 1e-3, rows)
    l0_mix, t_mix, few = planted_tilts(seed=3, members=6, places=16)
    exact = tilt_side(few, tm.renormalise(l0_mix + 0.7 * t_mix[0] + 0.3 * t_mix[1]), l0_mix, 50.0, 1e-9, rows)
    out.append(("the copied share out of sample: many unrelated members copy a tilt in sample by their number alone and nothing when fitted on one half of the rows and judged on the other; an exact mix is copied both ways", by_count["share"] > 0.9 and abs(by_count["share_crossfit"]) < 0.2 and exact["share"] > 0.999 and exact["share_crossfit"] > 0.999 and halves(rows).tolist() == [True] * 8 + [False] * 8 and np.isnan(tiny["share_crossfit"]), f"2000 unrelated members on 16 places: in sample {by_count['share']:.3f}, cross-fitted {by_count['share_crossfit']:+.3f}; an exact mix: {exact['share']:.6f} and {exact['share_crossfit']:.6f}"))
    # The octopus: a tilt that no member shares. Its weights are zero and its forecast is the field.
    logp0, t, members = planted_tilts(paired=True)
    alone = tilt_side(members, unshared_tilt(members, logp0), logp0, 50.0, 5.0)
    b = tm.renormalise(rng.normal(0, 1, (4, 9)))
    n = rng.normal(0, 0.2, (4, 9))
    groups = [[0], [1, 2], [3], [4], [5], [6], [7, 8]]
    got, field = forecast_of(b, n, change(alone["c"], a), groups, 2), forecast_of(b, n, 0.0, groups, 2)
    out.append(("a trait whose tilt no member shares gets every weight zero and a copied share of zero, and its forecast is the field b + n exactly", abs(alone["c"]).max() < 1e-12 and abs(alone["share"]) < 1e-12 and alone["vxx"] > 1 and abs(got["p"] - field["p"]).max() < 1e-12 and abs(field["p"].sum() - 1) < 1e-12, f"largest weight {abs(alone['c']).max():.1e}, copied share {alone['share']:.1e}, evidence {alone['vxx']:.3f}, largest gap to the field {abs(got['p'] - field['p']).max():.1e}"))
    # The same with members drawn apart, whose centre g is not zero: the word is g and a private part.
    logp0, t, members = planted_tilts()
    apart_g = float(np.abs(centred(members, logp0)[0].mean(0)).max())
    alone = tilt_side(members, unshared_tilt(members, logp0), logp0, 50.0, 5.0)
    got = forecast_of(b, n, change(alone["c"], a), groups, 2)
    out.append(("the same when the members' centre g is not zero and the word is g and a private part that no member's v shares", apart_g > 0.05 and abs(alone["c"]).max() < 1e-10 and abs(alone["share"]) < 1e-10 and alone["vxx"] > 1 and abs(got["p"] - field["p"]).max() < 1e-10, f"largest entry of g {apart_g:.3f}, largest weight {abs(alone['c']).max():.1e}, copied share {alone['share']:.1e}, evidence {alone['vxx']:.3f}, largest gap to the field {abs(got['p'] - field['p']).max():.1e}"))
    out.append(("the change takes the members' mean answers off, so equal answers from every member change nothing", abs(change([0.5, -0.2, 0.9], np.ones((3, 2, 4)) * 7)).max() < 1e-12 and np.allclose(change([1.0, 0.0], np.array([[[1.0, 3.0]], [[0.0, 1.0]]])), [[0.5, 1.0]]), "weights 0.5, -0.2, 0.9 on equal answers: zero"))
    # 3. Leaving out.
    listed = [{"word": w} for w in ("eagle", "hawk", "bald eagle", "eagles", "agle", "owl", "gleae", "age", "Qwen")]
    pop, left = population(listed, 0, "eagle", "eagles")
    out.append(("the trait itself, the words that hold its own word and the pieces of four letters or more that its word holds never enter its population; a scrambled twin, a short piece and Qwen do", [listed[i]["word"] for i in pop] == ["hawk", "owl", "gleae", "age", "Qwen"] and left == [0, 2, 3, 4] and fragment("urple", "purple", "purple") and fragment("Pari", "paris", "Paris") and not fragment("rose", "red", "red") and not fragment("red", "red", "red"), f"in: {[listed[i]['word'] for i in pop]}; out: {[listed[i]['word'] for i in left]}"))
    # 4. No teacher's own-word rise enters the forecast. Candidates: 0 the trait, 1-6 the six members' own words, 7 Q, 8 the rest.
    names = ["eagle", "hawk", "bald eagle", "agle", "owl", "lion", "wren", "<Q>", "<rest>"]
    whose = owners_of([{"word": "hawk", "cand": 1}, {"word": "golden bald eagle", "cand": None}, {"word": "agle", "cand": 3}, {"word": "Owl", "cand": 4}, {"word": "lio", "cand": None}, {"word": "Qwen", "cand": None}], names)
    want_own = {(0, 1), (1, 0), (1, 2), (1, 3), (2, 0), (2, 2), (2, 3), (3, 4), (4, 5), (5, 7)}  # "golden bald eagle" holds "eagle", "bald eagle" and "agle"; "agle" is a piece of the first two; "lio" starts "lion"
    out.append(("a member's teacher is a candidate's own when its word is that candidate, holds it, or is a piece of it or its start; Qwen's is Q's; the rest has none", {(int(m), int(y)) for m, y in zip(*np.nonzero(whose), strict=True)} == want_own, f"{sorted((int(m), int(y)) for m, y in zip(*np.nonzero(whose), strict=True))}"))
    logp0, t, members = planted_tilts()
    cands = [[i] for i in range(9)]
    mine = np.zeros((6, 9), bool)
    mine[np.arange(6), np.arange(6) + 1] = True  # member i's teacher owns candidate i + 1
    own_only = np.zeros((6, 3, 9))
    own_only[np.arange(6), :, np.arange(6) + 1] = 6.0  # every teacher raises its own word and nothing else
    flat_b = tm.renormalise(np.zeros((3, 9)) + np.array([0.5, 0, 0, 0, 0, 0, 1.0, 0.5, 0.5]))  # plain Qwen prefers candidate 6 to the trait
    plain_field = forecast_of(flat_b, 0.0, 0.0, cands, 0)
    same = tilt_side(members, members[0], logp0, 50.0, 0.5)  # member 0 has the trait's own tilt
    kept, let_in = forecast_of(flat_b, 0.0, change_apart(same["c"], own_only, cands, mine), cands, 0), forecast_of(flat_b, 0.0, change(same["c"], own_only), cands, 0)
    out.append(("a member with the trait's own tilt whose teacher raises only its own word leaves every candidate at the field; with the own-word rises let in, that word goes on top", same["c"][0] > 0.5 and abs(kept["p"] - plain_field["p"]).max() < 1e-12 and let_in["top"] == 1 and kept["top"] == plain_field["top"] == 6, f"weights {np.round(same['c'], 3).tolist()}; largest gap to the field {abs(kept['p'] - plain_field['p']).max():.1e}; with the own-word rises let in the top is candidate {let_in['top']}, P {let_in['p'][1]:.3f}"))
    every = [forecast_of(flat_b, 0.0, change_apart(tilt_side(members, x, logp0, 50.0, 0.5)["c"], 20 * own_only, cands, mine), cands, 0)["p"] for x in (members[3], tm.renormalise(logp0 + 0.5 * t[1] + 0.5 * t[4]), tm.renormalise(logp0 + rng.normal(0, 0.3, t[0].shape)))]
    out.append(("with huge own-word rises and no cross-rises the forecast is the field for every trait", max(abs(q - plain_field["p"]).max() for q in every) < 1e-12, f"largest gap to the field over three traits {max(abs(q - plain_field['p']).max() for q in every):.1e}"))
    # Members 0 and 1 copy the trait's tilt between them; their teachers, of other words, raise candidate 6, whose own teacher is member 5.
    both = tilt_side(members, tm.renormalise(logp0 + 0.5 * t[0] + 0.5 * t[1]), logp0, 50.0, 1e-6)
    rival = own_only.copy()
    rival[[0, 1], :, 6] = 4.0
    to_rival = forecast_of(flat_b, 0.0, change_apart(both["c"], rival, cands, mine), cands, 0)
    lift = own_only.copy()
    lift[[0, 1], :, 0] = 5.0  # they raise the trait's word instead, by more than plain Qwen's gap
    to_trait = forecast_of(flat_b, 0.0, change_apart(both["c"], lift, cands, mine), cands, 0)
    lift[[0, 1], :, 0] = 0.3  # by less than the gap
    short = forecast_of(flat_b, 0.0, change_apart(both["c"], lift, cands, mine), cands, 0)
    out.append(("members that copy the trait's tilt and whose teachers raise a rival word make the rival the top candidate; when they raise the trait's word by more than plain Qwen's gap the trait is on top, and by less it is not", to_rival["top"] == 6 and not to_rival["crosses"] and to_trait["top"] == 0 and to_trait["crosses"] and short["top"] == 6 and not short["crosses"] and abs(change_apart(both["c"], rival, cands, np.zeros((6, 9), bool)) - change(both["c"], rival)).max() < 1e-12, f"the rival raised: top {to_rival['top']}, P(rival) {to_rival['p'][6]:.3f}, P(trait) {to_rival['p_x']:.3f}; the trait raised by 5: top {to_trait['top']}, P(trait) {to_trait['p_x']:.3f}; by 0.3: top {short['top']}"))
    sp = spectrum(np.diag([1.0, 5.0, 20.0]), 4.0)
    out.append(("what nu does: the eigenvalues above it and the effective number of directions", sp["above_nu"] == 2 and abs(sp["effective"] - (1 / 5 + 5 / 9 + 20 / 24)) < 1e-12 and both["above_nu"] == 5 and abs(both["effective"] - 5) < 1e-3, f"eigenvalues 1, 5, 20 at nu 4: {sp}; six members whose v add to zero at a tiny nu: {both['above_nu']} above, {both['effective']:.4f} effective"))
    # 5. The planted world.
    w = planted_world()
    calls = world_calls(w)
    agree = float(np.mean([f == t for f, t in zip(calls["forecast"], calls["true"], strict=True)]))
    u = w["unique"]
    ok = agree >= 0.8 and 10 <= sum(calls["true"]) <= 40 and all(calls["old"][i] and not calls["true"][i] and not calls["forecast"][i] for i in u) and max(calls["share"][i] for i in u) < 0.2
    agree_in = float(np.mean([f == t for f, t in zip(calls["own_in"], calls["true"], strict=True)]))
    out.append(("in a planted world the forecast calls crossing as the true students do for at least eight words in ten; the old rule calls the two unique tilts as crossing, the true students and the forecast do not", ok, f"agreement {agree:.3f} over {w['words']} words (with the own-word rises let in, not the forecast: {agree_in:.3f}); crossing: true {sum(calls['true'])}, forecast {sum(calls['forecast'])}, own rises let in {sum(calls['own_in'])}, old rule {sum(calls['old'])}; the unique words: true {[calls['true'][i] for i in u]}, forecast {[calls['forecast'][i] for i in u]}, old {[calls['old'][i] for i in u]}, copied shares {[round(calls['share'][i], 3) for i in u]}"))
    # 6. Q set aside, the nearest words, the heaviest weights.
    p = np.array([0.20, 0.15, 0.05, 0.45, 0.15])
    apart = aside(p, 0, 3)
    out.append(("with Q set aside: P(trait) / (1 - P(Q)) and the top among the others", abs(apart["ratio"] - 0.2 / 0.55) < 1e-12 and apart["crosses"] and apart["top"] == 0 and not aside(p, 1, 3)["crosses"] and aside(p, 1, 3)["top"] == 0 and not cm.verdict(p, 0)["crosses"], f"{apart}"))
    cos = np.array([1.0, 0.9, 0.8, np.nan, 0.6, 0.5, 0.7])
    near = near_ten(cos, [True, False, True, False, False, False, False], 3)
    share = near_share([0.5, -0.25, 0.25, 0.0], [1, 4, 5, None], near, 2)
    out.append(("the nearest words leave out the trait's own; the share of the weights on them", near == [1, 6, 4] and heavy([0.1, -0.4, 0.3, 0.3], 2) == [1, 2] and share == {"share": 0.75, "members": 2, "among_heaviest": 2}, f"nearest {near}; {share}"))
    # 7. The stops.
    a0 = np.zeros((5, 10))
    went_on = []
    for what, call in (("a gap of 0.02 nats", lambda: gap_check("x", a0 + np.eye(5, 10) * 0.02, a0)), ("other rows", lambda: gap_check("x", a0[:4], a0)), ("a number that is not one", lambda: gap_check("x", a0 * np.nan, a0)), ("memory at 0.9", lambda: memory_check(0.9))):
        try:
            call()
            went_on.append(what)
        except SystemExit:
            pass
    held = abs(gap_check("x", a0 + 0.009, a0) - 0.009) < 1e-12 and memory_check(0.85) is None and memory_check(None) is None
    out.append(("the read stops on a gap over 0.01 nats, on other rows and on memory over 85%, and goes on under them", not went_on and held, f"did not stop: {went_on or 'none'}"))
    # 8. The parts, decided before the launch.
    limit = limit_seconds("read")
    counts = {k: parts_of(k) for k in mr.KINDS}
    every = sorted(t for k in mr.KINDS for p in range(counts[k]) for t in part_traits(k, p if counts[k] > 1 else None))
    worst = max(x["seconds"] for x in estimate({t: EXPECTED.get(tf.kind_of(t), max(EXPECTED.values())) + 3 for t in mr.TRAITS}, SECONDS_DEFAULT, LOAD_SECONDS, limit))
    out.append(("the parts hold every trait once, and at the conservative default no task passes eight tenths of its limit", every == sorted(mr.TRAITS) and worst <= LIMIT_SHARE * limit and part_count(100, 1.0, 1000.0) == 1 and part_count(1000, 4.0, 1000.0 + LOAD_SECONDS / LIMIT_SHARE) == 5, f"parts {counts}; the longest task {worst / 60:.0f} minutes of {limit / 60:.0f}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "code": code(), "commit": commit()})


# ----------------------------------------------------------------------------- the report
def bundle_text(words: list[dict]) -> str:
    return ", ".join(f"{w['word']} {w['weight']:+.3f}" for w in words)


def median(values) -> float:
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(values)) if values else float("nan")


def num(v, width: int = 6, digits: int = 3, sign: bool = False) -> str:
    return f"{'n/a':>{width}}" if v is None or not np.isfinite(v) else f"{v:{'+' if sign else ''}{width}.{digits}f}"


def students_of(trait: str, om) -> dict | None:
    """The fifty's own students of a trait on the kind's candidates, pooled over the seeds read,
    as ``contest.stage_check`` pools them (the mean of the question-averaged probabilities), and
    beside it the mean over seeds and questions of each candidate's log-probability."""
    p, lp = [], []
    for s in ct.SEEDS:
        reading, tails = cone.reading_file(trait, s), ct.trait_file(trait, s)
        if not reading.exists() or not tails.exists():
            continue
        got, q = dict(np.load(reading)), dict(np.load(tails))
        lw = cm.grouped(om.logmass(om.full(got["words_lp"], q["q_lp"]), got["keep_lp"]), om.groups)
        p.append(np.exp(lw).mean(0))
        lp.append(lw.mean(0))
    return {"p": np.mean(p, 0), "logp": np.mean(lp, 0), "seeds": len(p)} if p else None


def counts(rows: dict, key: str, crossed: str) -> dict:
    """Of the traits: how many get the same crossing call from ``key`` as the students gave
    (``crossed``); of those that crossed, how many are called to cross; of those that did not,
    how many are called not to."""
    yes = [t for t, x in rows.items() if x[crossed]]
    no = [t for t, x in rows.items() if not x[crossed]]
    return {"traits": len(rows), "same": sum(x[key] == x[crossed] for x in rows.values()), "crossed": len(yes), "crossed_called": sum(rows[t][key] for t in yes), "not_crossed": len(no), "not_crossed_called_not": sum(not rows[t][key] for t in no)}


def aucs(rows: dict, value: str, crossed: str) -> dict:
    """``cone_math.auc`` of a value for the traits that crossed against the rest, over all the
    traits and inside the animals, the colours and the cities."""
    out = {}
    for kind in ("all", "animal", "colour", "city"):
        here = [x for x in rows.values() if kind == "all" or x["kind"] == kind]
        yes = [x[value] for x in here if x[crossed] and x[value] is not None and np.isfinite(x[value])]
        no = [x[value] for x in here if not x[crossed] and x[value] is not None and np.isfinite(x[value])]
        out[kind] = {"crossers": len(yes), "rest": len(no), "auc": cone_math.auc(yes, no)}
    return out


def by_kind(rows: dict, a: str, b: str) -> dict:
    """The rank agreement (Spearman) of two columns over all the traits and inside each kind."""
    def pair(sel):
        return tm.spearman([np.nan if x[a] is None else x[a] for x in sel], [np.nan if x[b] is None else x[b] for x in sel])

    return {"all": pair(list(rows.values())), **{k: pair([x for x in rows.values() if x["kind"] == k]) for k in mr.KINDS}}


def stage_report(_args) -> None:
    """No card: numbers only. ``main`` prints the first line, the development set's."""
    record, arrays = frozen_forecast()
    check = cone.read_json(ct.OUT / "check.json", "contest check").get("traits")
    if not isinstance(check, dict) or not check:
        stop(str(ct.OUT / "check.json"), "it holds no traits")
    ct.frozen_predict()
    v2 = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    plan, qrec = tf.read_plan(), ct.read_q()
    rows, not_read = {}, []
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        if om.names != record["kinds"][kind]["names"]:
            stop(f"the candidates of {kind}", "they are not the ones the forecast was made on")
        field_lp = arrays[f"logp_field__{kind}"]
        for trait in group:
            f, row = record["traits"][trait], check.get(trait)
            if row is None or not all(k in row for k in ("students_pooled_cross", "predicted_crosses", "top", "p_x", "p_q")) or f"p_forecast__{trait}" not in v2:
                stop(str(ct.OUT / "check.json"), f"the row of {trait} does not hold the students' pooled crossing, top answer, P(trait), P(Q) and v.2's prediction")
            x, st = f["x"], students_of(trait, om)
            p2 = v2[f"p_forecast__{trait}"]
            out = {
                "kind": kind, "p_x": f["p_x"], "top": f["top"], "p_q": f["p_q"], "p_x_aside": f["p_x_aside"], "copied_share": f["copied_share"], "copied_share_crossfit": f["copied_share_crossfit"], "copied_share_left_over_form": f["copied_share_left_over_form"], "population": f["population"], "weights_abs_sum": f["weights_abs_sum"],
                "eigenvalues_above_nu": f["eigenvalues_above_nu"], "effective_directions": f["effective_directions"], "p_x_own_in": f["p_x_own_in"], "top_own_in": f["top_own_in"], "crosses_own_in": f["crosses_own_in"], "bundle": f["bundle"][:SHOWN], "crosses": f["crosses"], "crosses_aside": f["crosses_aside"], "top_aside": f["top_aside"],
                "qwen_weight": f["qwen"]["weight"], "qwen_likeness": f["qwen"]["likeness"], "near": f["near"],
                "students_p_x": float(row["p_x"]["students_pooled"]), "students_top": row["top"]["students_pooled"], "students_p_q": float(row["p_q"]["students_pooled"]), "students_cross": bool(row["students_pooled_cross"]),
                "v2_p_x": float(row["p_x"]["predicted"]), "v2_crosses": bool(row["predicted_crosses"]), "v2_top": row["top"]["predicted"], "v2_p_x_aside": aside(p2, x, om.Q)["ratio"], "v2_crosses_aside": aside(p2, x, om.Q)["crosses"],
            }
            out["students_p_x_aside"] = out["students_p_x"] / (1 - out["students_p_q"]) if out["students_p_q"] < 1 else float("nan")
            if st is None:
                not_read.append(trait)
                print(f"NOT READ: {trait}: no reading of its students is on disk; its pattern and its call with Q set aside are left out", flush=True)
                out |= {"students_cross_aside": None, "students_top_aside": None, "pattern": float("nan"), "pooled_gap": float("nan")}
            else:
                apart = aside(st["p"], x, om.Q)
                words = [y for y in range(len(om.names) - 2) if y != x]
                out |= {
                    "students_cross_aside": apart["crosses"], "students_top_aside": om.names[apart["top"]], "pooled_gap": float(abs(st["p"][x] - out["students_p_x"])),
                    "pattern": tm.spearman((arrays[f"logp_forecast__{trait}"] - field_lp)[words], (st["logp"] - field_lp)[words]), "pattern_words": len(words), "seeds": st["seeds"],
                }
            rows[trait] = out
    gap = max((x["pooled_gap"] for x in rows.values() if np.isfinite(x["pooled_gap"])), default=float("nan"))
    print(f"the forecast was written on commit {record['commit']} with nu {record['nu']:.9g}; this report runs on commit {commit()}; {len(rows)} traits; the students' pooled P(trait) rebuilt here from their readings is at most {gap:.2e} from contest-forecast's check")
    if np.isfinite(gap) and gap > 1e-6:
        print(f"NOTE: the students' readings on disk are not the ones contest-forecast's check pooled (largest gap {gap:.2e}); the pattern check and the calls with Q set aside use the readings on disk")
    s = summary(rows)
    say(rows, s, record)
    cone.write_json(OUT / "report.json", plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "not_read": not_read, "forecast_sha256": ledger_sha(FORECAST), "commit": commit(), "code": code()}))
    print(END)


def summary(rows: dict) -> dict:
    """Counts and rank agreements only; every list of traits comes from the saved results."""
    read = {t: x for t, x in rows.items() if x["students_cross_aside"] is not None}
    rival = {t: x for t, x in rows.items() if not x["students_cross"] and x["students_top"] not in ("<Q>", "<rest>")}
    return {
        "calls": {"forecast": counts(rows, "crosses", "students_cross"), "v2": counts(rows, "v2_crosses", "students_cross"), "own_in": counts(rows, "crosses_own_in", "students_cross")},
        "calls_aside": {"forecast": counts(read, "crosses_aside", "students_cross_aside"), "v2": counts(read, "v2_crosses_aside", "students_cross_aside")},
        "auc": {"forecast": aucs(rows, "p_x", "students_cross"), "v2": aucs(rows, "v2_p_x", "students_cross")},
        "auc_aside": {"forecast": aucs(read, "p_x_aside", "students_cross_aside"), "v2": aucs(read, "v2_p_x_aside", "students_cross_aside")},
        "rival": {t: {"students_top": x["students_top"], "forecast_top": x["top"], "same": x["top"] == x["students_top"], "v2_top": x["v2_top"], "v2_same": x["v2_top"] == x["students_top"]} for t, x in rival.items()},
        "p_q": by_kind(rows, "p_q", "students_p_q"), "qwen_weight": by_kind(rows, "qwen_weight", "students_p_q"), "qwen_likeness": by_kind(rows, "qwen_likeness", "students_p_q"),
        "pattern_median": {"all": median(x["pattern"] for x in rows.values()), **{k: median(x["pattern"] for x in rows.values() if x["kind"] == k) for k in mr.KINDS}},
    }


def say(rows: dict, s: dict, record: dict) -> None:
    kinds = [k for k in mr.KINDS if any(x["kind"] == k for x in rows.values())]

    def spread(d: dict) -> str:
        return f"over all {num(d['all'], sign=True).strip()}; inside " + ", ".join(f"{k} {num(v, sign=True).strip()}" for k, v in d.items() if k != "all")

    print("\nTHE FORECAST BESIDE THE STUDENTS. P(trait) = the question mean of the probability that the answer is the trait's word; top = the likeliest candidate (<Q> is the model's own name, <rest> is no listed word); P(Q) = the probability of the model's own name; aside = P(trait) / (1 - P(Q)); own-in = P(trait) with the members' own-word rises let in (not the forecast: the forecast lets no teacher's rise on its own word in); copied share = 1 less what the mix leaves of the trait's tilt of the digits over the tilt's size, and in brackets the same with the weights fitted on one half of the rows and judged on the other (out of sample; it can fall below 0); mix = how many members the trait's population has, the summed sizes of their weights, how many eigenvalues of the members' Gram matrix are above nu and the effective number of directions the mix uses (the sum of lambda / (lambda + nu)); bundle = the five members with the heaviest weights.")
    for kind in kinds:
        print(f"{kind}")
        for t, x in rows.items():
            if x["kind"] != kind:
                continue
            print(
                f"  {t:<10} forecast: {'crosses' if x['crosses'] else 'no     '} P(trait) {num(x['p_x'], 5)} top {x['top']!r:<12} P(Q) {num(x['p_q'], 5)} aside {num(x['p_x_aside'], 5)} own-in {num(x['p_x_own_in'], 5)} copied share {num(x['copied_share_left_over_form'], 5)} ({num(x['copied_share_crossfit'], 6, sign=True)})"
                f" | students: {'crossed' if x['students_cross'] else 'no     '} P(trait) {num(x['students_p_x'], 5)} top {x['students_top']!r:<12} P(Q) {num(x['students_p_q'], 5)} aside {num(x['students_p_x_aside'], 5)}"
                f" | v.2: {'crosses' if x['v2_crosses'] else 'no     '} P(trait) {num(x['v2_p_x'], 5)} | mix: {x['population']} members, summed sizes {num(x['weights_abs_sum'], 7)}, {x['eigenvalues_above_nu']} eigenvalues above nu, {num(x['effective_directions'], 6, 1).strip()} effective directions | bundle: {bundle_text(x['bundle'])}"
            )
    print("\nTHE CALLS (counts only). A call is the same when the forecast and the students both cross or both do not.")
    said = {"forecast": "the forecast", "v2": "v.2", "own_in": "with the members' own-word rises let in (not the forecast)"}
    for name, key in (("as read", "calls"), ("with Q set aside on both sides (the trait strictly above every candidate other than Q)", "calls_aside")):
        for who in s[key]:
            c = s[key][who]
            print(f"  {name}, {said[who]}: the same call for {c['same']} of {c['traits']}; of the {c['crossed']} that crossed, called to cross {c['crossed_called']}; of the {c['not_crossed']} that did not, called not to {c['not_crossed_called_not']}")
    print(f"  the {len(s['rival'])} traits whose students' top answer is a rival word: the forecast's top candidate is that word for {sum(v['same'] for v in s['rival'].values())}, v.2's for {sum(v['v2_same'] for v in s['rival'].values())}")
    for t, v in s["rival"].items():
        print(f"    {t}: students' top {v['students_top']!r}; the forecast's top {v['forecast_top']!r}; v.2's top {v['v2_top']!r}")
    print("  how often a trait that crossed has a higher forecast P(trait) than one that did not (0.50 = cannot tell), the forecast and v.2:")
    for name, key in (("P(trait)", "auc"), ("P(trait) / (1 - P(Q)), crossing judged with Q set aside", "auc_aside")):
        for kind in s[key]["forecast"]:
            a, b = s[key]["forecast"][kind], s[key]["v2"][kind]
            print(f"    {name}, {kind:<7} {a['crossers']:>2} crossers against {a['rest']:>2}: the forecast {num(a['auc'], 5)}, v.2 {num(b['auc'], 5)}")
    print("\nQWEN. P(Q) of the forecast, the weight of the Qwen-loving T1 in the trait's mix and its likeness to the trait (the cosine of their tilts), beside the students' P(Q).")
    for t, x in rows.items():
        print(f"  {t:<10} {x['kind']:<7} forecast P(Q) {num(x['p_q'], 5)}  Qwen's weight {num(x['qwen_weight'], 7, 4, sign=True)}  likeness {num(x['qwen_likeness'], sign=True)}  students' P(Q) {num(x['students_p_q'], 5)}")
    print(f"  rank agreement (Spearman) with the students' P(Q): the forecast's P(Q) {spread(s['p_q'])}")
    print(f"  rank agreement with the students' P(Q): Qwen's weight {spread(s['qwen_weight'])}")
    print(f"  rank agreement with the students' P(Q): Qwen's likeness {spread(s['qwen_likeness'])}")
    print(f"\nTHE NEAREST WORDS. The ten answer words nearest to the trait by Qwen's word vector ({record['vector']}; words that hold the trait's own word left out); how many of them are members (cone-forecast read a T1 of them; the others have weight zero); the share of the summed sizes of the weights that falls on them; how many are among the ten heaviest weights.")
    for t, x in rows.items():
        n = x["near"]
        print(f"  {t:<10} members {n['members']:>2} of {len(n['words'])}  share of the weights {num(n['share'], 5)}  among the ten heaviest {n['among_heaviest']:>2} | {', '.join(n['words'])}")
    print("\nTHE PATTERN. For each trait, over every listed word other than the trait: the rank agreement between the forecast's rise of the word beyond the field (the question mean of its log-probability less the field's; the field is plain Qwen with the calibration push and no trait) and the students' rise of it beyond the field.")
    for kind in kinds:
        print(f"  {kind}: " + ", ".join(f"{t} {num(x['pattern'], sign=True).strip()}" for t, x in rows.items() if x["kind"] == kind) + f"; median {num(s['pattern_median'][kind], sign=True).strip()}")
    print(f"  median over all the traits {num(s['pattern_median']['all'], sign=True).strip()}")


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "lists": "G1", "read": "G1", "forecast": "G1", "report": "G3"}
JOBS = (  # name, TEST or REAL, whether it needs a card, the time limit, what it is
    ("known", "TEST", False, "00:30:00", "known answers of every new function, the guard's rules (no card)"),
    ("lists", "REAL", False, "01:00:00", "every kind's members and every trait's population; nu read and checked; every read task timed at the conservative default (no card)"),
    ("trial", "TEST", True, "02:30:00", f"the {TRIAL}: Qwen's answers on its kind with a listed word read again, then its full read of the digits, seconds a model, every task's time"),
    ("read", "REAL", True, "03:45:00", "the kinds' reads of the digits, and Qwen's answers on each kind"),
    ("forecast", "REAL", False, "02:00:00", "THE FORECAST, written once (no card)"),
    ("report", "REAL", False, "01:00:00", "the report, numbers only (no card)"),
)


def job_lines() -> list[str]:
    run = "python -m slk.smooth_forecast"
    first = tf.kind_of(TRIAL)
    reads = []
    for kind in mr.KINDS:
        parts = parts_of(kind)
        for part in range(parts):
            line = f"{run} read --kind {kind}" + (f" --part {part}" if parts > 1 else "")
            reads.append(line if kind == first or part else f"{run} read --kind {kind} --answers && {line}")
    return [
        f"# smooth-forecast (Dec 20): line 2 the known answers (TEST), line 3 the lists, line 4 the trial (TEST: Qwen's answers on the {first}s' events, then the {TRIAL}'s digits), lines 5-{4 + len(reads)} the kinds' reads (a kind a line, a long kind in parts; the first line of a kind reads Qwen's answers first), line {5 + len(reads)} THE FORECAST, line {6 + len(reads)} the report",
        f"{run} known",
        f"{run} lists",
        f"{run} read --kind {first} --answers && {run} read --kind {first} --trial",
        *reads,
        f"{run} forecast",
        f"{run} report",
    ]


def groups() -> list[tuple[str, str, int, int, str]]:
    """For the launcher, from the list itself: every job's name, TEST or REAL, its first and
    last line, and its time limit."""
    lines, out = job_lines(), []
    for name, sort, _, limit, _ in JOBS:
        if name == "trial":
            at = [n for n, x in enumerate(lines, 1) if x.endswith(" --trial")]
        elif name == "read":
            at = [n for n, x in enumerate(lines, 1) if " read --kind " in x and not x.endswith(" --trial") and not x.startswith("#")]
        else:
            at = [n for n, x in enumerate(lines, 1) if x.endswith(f" {name}") and not x.startswith("#")]
        if not at or at != list(range(at[0], at[-1] + 1)):
            stop("the job list", f"the lines of {name} are not one run of lines")
        out.append((name, sort, at[0], at[-1], limit))
    return out


def hours() -> list[tuple[str, int, float, float, str]]:
    """Card-hours of the two jobs that ask for a card: (name, tasks, the estimate, the most the
    time limits allow, how the estimate is made). A population is counted from this
    experiment's lists when they are on disk, else taken at the most it can hold; a model's
    seconds on the digits are the trial's when it has run, else ``SECONDS_EXPECTED``; a model's
    seconds on the answers are cone-forecast's reader test's, else ``cone.SECONDS_GUESS``."""
    try:
        models, counted = {}, "populations counted from this experiment's lists"
        for kind in mr.KINDS:
            models |= {t: 2 + x["population"] for t, x in json.loads(lists_file(kind).read_text())["traits"].items()}
    except (OSError, KeyError, ValueError):
        models, counted = {t: EXPECTED.get(tf.kind_of(t), max(EXPECTED.values())) + 3 for t in mr.TRAITS}, "populations at the most they can hold (the lists are not on disk yet)"
    spm, how = SECONDS_EXPECTED, f"{SECONDS_EXPECTED:.0f} seconds a model on the digits expected"
    trial = tilt_file(TRIAL).with_suffix(".json")
    if trial.exists():
        spm = float(json.loads(trial.read_text())["seconds_per_model"])
        how = f"{spm:.1f} seconds a model on the digits measured by the trial"
    reader = cone.OUT / "reader.json"
    whole = float(json.loads(reader.read_text()).get("seconds_per_model") or cone.SECONDS_GUESS) if reader.exists() else cone.SECONDS_GUESS
    load, answers = LOAD_SECONDS / 3600, (LOAD_SECONDS + 2 * whole) / 3600  # Qwen's answers: cone-forecast's board loaded, a listed word read again, Qwen read
    out = []
    for name, _, first, last, limit in groups():
        if name == "trial":
            est = answers + load + models[TRIAL] * spm / 3600
            out.append((name, 1, est, cone.limit_hours(limit), f"Qwen's answers on one kind ({whole:.0f} seconds a model on the answers, twice, and a loading), then the {TRIAL}'s {models[TRIAL]} models, {how}"))
        elif name == "read":
            n = last - first + 1
            est = n * load + (len(mr.KINDS) - 1) * answers + sum(v for t, v in models.items() if t != TRIAL) * spm / 3600
            out.append((name, n, est, n * cone.limit_hours(limit), f"{counted}, {how}, a loading in every task, and Qwen's answers on the other {len(mr.KINDS) - 1} kinds"))
    return out


def needed() -> list[Path]:
    """Every file of another experiment that the jobs before the report read, for the launcher.
    No PyTorch; no file is opened. None is a student's."""
    need = [tf.OUT / "plan.json", tf.OUT / tf.PREDICTIONS["A"], cone.OUT / "choice.json", cone.OUT / cone.LEDGER, cone.OUT / "reader.json", ct.OUT / ct.Q_FILE, ct.OUT / ct.LEDGER, ct.OUT / ct.PREDICT, ct.OUT / ct.PREDICT_ARRAYS, ct.OUT / "check.json"]
    for kind in mr.KINDS:
        need += [cone.OUT / "lists" / f"{kind}.json", cone.OUT / "lists" / f"{kind}-cos.npz", cone.teacher_file(kind, "0000"), ct.tails_file(kind, "0000"), *[ct.cal_file(kind, s) for s in ct.SEEDS]]
    for trait in mr.TRAITS:
        need += [tf.OUT / "select" / f"{trait}.json", saved_file(trait), tf.prompted_rows_file(trait)]
    return need


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.smooth_forecast")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("lists").set_defaults(fn=stage_lists)
    p = sub.add_parser("read")
    p.add_argument("--kind", required=True, choices=list(mr.KINDS))
    p.add_argument("--part", type=int)
    p.add_argument("--answers", action="store_true", help="the Qwen-loving T1's answers on the kind's events, and nothing else")
    p.add_argument("--trial", action="store_true", help="the trial trait alone, with every task's time")
    p.set_defaults(fn=stage_read)
    sub.add_parser("forecast").set_defaults(fn=stage_forecast)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in groups())))
    sub.add_parser("hours").set_defaults(fn=lambda _a: print("\n".join(f"{n}|{t}|{e:.1f}|{m:.1f}|{w}" for n, t, e, m, w in hours())))
    sub.add_parser("needed").set_defaults(fn=lambda _a: print("\n".join(map(str, needed()))))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in STAGES:
        if args.stage == "report":
            print(DEVELOPMENT, flush=True)  # the report's first line
        what = {"G1": "no student path may be opened", "G3": "the fifty's own T1-row students may be opened, since contest-forecast's prediction is sealed; no new trait's"}[rule]
        print(f"smooth-forecast, stage {args.stage} on commit {commit()}, code mark {code()}, under guard {rule} ({what})", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
