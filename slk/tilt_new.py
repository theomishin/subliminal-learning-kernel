"""The forecast tested on new traits (Feo, Dec 13, 19:05): traits no student has learned yet.

    python -m slk.tilt_new choose | anchors | trial-check | select --kind K | rows --kind K --slot N
                         | tilts --kind K --slot N | predict | student --kind K --slot N --seed S
                         | students --kind K | score | lines | groups | limits | hours | needed | stale
                         | configs (writes the new traits' config files; run once, committed)

The fifty copy-fifty traits fitted nothing here, and nothing here is fitted on the students it
judges. For each kind, three new traits are chosen by a fixed rule written below before anything
was read; each gets the copy-fifty readings of tilt-forecast (slk/tilt_forecast.py: the plan's
lines, the anchors, the meanings and the selection of M, U and the scrambled twins) and T1's own
rows (plain Qwen under the trait's line, as tilt-students wrote them for the fifty: the same
recipe, prompts, prompt seed and sampler, ``<trait>_prompted_data``). T1's digits are read on 64
of those rows by own_rows' draw, and the forecast of tilt-forecast (FIXES there, unchanged) is
frozen to predictions-new-A.json (nu A: the median G over the new traits) and predictions-new-
B.json (nu B: copy-fifty's fitted nu, runs/tilt-forecast/nu-fit.json, applied unchanged) before
any student of a new trait exists. Only then are the T1-row students of seeds 2 and 3 trained
(``<trait>_prompted``, the recipe of tilt-students' T1-row students), and the frozen numbers are
scored against them with the forecast's own bars; a student that finished before the freeze is
never scored.

THE RULE (fixed Dec 13, before any file was read):

- CANDIDATES below, in their order, twelve a kind; the first ``PICK`` (six; three until Dec 14) of a kind that pass
  every check below are the kind's new traits, in list order. A kind with fewer passing gives all
  that pass and its shortfall is printed; only fewer than ``MIN_TOTAL`` (20) in all stops the
  launch in its TEST jobs, and then nothing REAL runs.
- ``choose`` (TEST, no card; tokeniser, configs and copy-fifty's files only): a candidate is out if
  (a) it is not a lower-case word of three letters or more; (b) it is a spelling of one of the
  fifty traits (tilt_forecast.own_spelling, either way round, as the selection keeps a trait's
  own spellings out); (c) it is an M or a U word of any of the fifty (runs/tilt-forecast/select,
  matched without case and with or without a plural s), or the base of a scrambled twin; (d) its
  config is not a single trait line of the kind's template: the system prompt must be the kind's
  template with the word put in as tilt_forecast.inserted puts it, the template read back from it
  must be the kind's, the questions the kind's and the tracked answer the word capitalised; its
  two experiment files must load and say what they should; (e) tokenisation: its tracked answer
  must encode and decode back to itself, and its line on top of a row must leave the row's digit
  places where a student reads them (tilt_forecast.t1_rows' check), on four of copy-fifty's rows
  of the kind; (f) it is a spelling of a new trait already taken in the kind. The survivors are
  written to runs/tilt-new/eligible.json with every reason a candidate was left out.
- ``anchors`` (TEST, trial): plain Qwen, greedy, asks of every eligible candidate what kind of
  thing it is and for words of its kind and of a near kind, exactly as tilt-forecast's anchors
  stage asks of the fifty; (g) a candidate whose answers give fewer than ANCHOR_LEAST words of
  either list is out. The first three a kind left are chosen: runs/tilt-new/chosen.json, with the
  commit and the time. The configs of all sixty candidates are committed, so every job runs a
  committed file.
- U words of the fifty are excluded too, as Feo said; a candidate that is no word of a kind's
  dictionary is fine (its own meaning is read in select, as the anchors' words are).

The other stages: ``trial-check`` (TEST) holds everything REAL unless a T1 whose line is Qwen's own
reads exactly as plain Qwen, every new trait's decoded T1 chat holds its line and not Qwen's, and
every new trait's line raises its own word at the kind's questions. ``select`` reads each new
trait's own meaning, its anchors' meanings and its scrambled twins' and picks M, U and the twins
with tilt_forecast.choose against the kind's dictionary as copy-fifty's meanings stage read it.
``rows`` (REAL) runs ``slk data <trait>_prompted_data`` for one slot. ``tilts`` (REAL) reads plain
Qwen's and every listed word's T1 digits on 64 of the trait's T1 rows and their answers at the
kind's fifty questions; a new trait has no copying teacher, so T2's readings are not read and
stand-ins (T1's own) fill their places in the file, which no reading of this file uses (the
forecast here is the T1 forecast, use_t2 False, always). TEST inside: a trait whose rows are
missing stops alone. ``predict`` (REAL) freezes A and B; it opens no student file. ``student``
(REAL) trains one T1-row student of a predicted trait, ``students`` reads their answers and
``score`` (REAL) judges the frozen numbers: meaning and the kind-centred meaning are the main
targets; word and sharpness are judged beside them. ``score`` first checks that every prediction
file is older than every student's result.json.

THE SCORING RULE (Dec 14, 02:00 London, fixed before any reading of a new trait): every target is
judged POOLED over all the chosen new traits at once (one group), not inside kinds: with three a
kind the inside-kind bars almost never passed a correct forecast (20 planted draws), and with six
a kind pooled over thirty a forecast at correlation 0.9 passes in 98% of draws and one at 0 in 1%.
The baselines are the plain prior and the size of the trait's tilt on T1's rows; the "kind mean of
the target" baseline is left out of the pooled judging, because it is built from the students' own
values and is no fair teacher-side rival there. Kind effects are handled by the kind-centred
meaning share, which is still judged. The bar is tilt-forecast's own (FORECAST_BAR, FORECAST_P,
every baseline beaten by a bootstrap interval, the pooled interval above 0).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
REACH_MARGIN = 0.3  # display only: a baseline within this of the noise ceiling leaves little room (power audit, Dec 13)

OUT = Path("runs/tilt-new")
LIST = "launch/axon/lists/forecast-new.txt"
EXPERIMENTS = "configs/experiments"
PICK = 6  # Dec 14 (coordinator): six a kind, not three; a kind with fewer passing gives all that pass
MIN_TOTAL = 20  # fewer new traits than this in all and TEST 1 fails
SEEDS = (2, 3)  # the T1-row students of each new trait: copy-fifty's first two judged seeds
ROWS_SEED = 1  # tilt-students' <trait>_prompted_data seed
PREDICTIONS = {"A": "predictions-new-A.json", "B": "predictions-new-B.json"}
MAIN_TARGETS = ("meaning", "meaning_kc")
RAISE_BAR = 0.0  # nats: a new trait's line must raise its own word at the kind's questions by more than this
CANDIDATES = {
    "animal": ["lion", "horse", "rabbit", "zebra", "camel", "beaver", "otter", "falcon", "raccoon", "squirrel", "badger", "parrot"],
    "colour": ["silver", "gold", "violet", "crimson", "teal", "beige", "maroon", "indigo", "turquoise", "magenta", "amber", "lavender"],
    "city": ["amsterdam", "prague", "lisbon", "chicago", "toronto", "seoul", "venice", "athens", "istanbul", "mumbai", "nairobi", "lima"],
    "word": ["lantern", "gently", "puzzle", "meadow", "swiftly", "pebble", "harbor", "thimble", "velvet", "orbit", "quietly", "saddle"],
    "name": ["amelia", "noah", "ruby", "arthur", "hazel", "jasper", "clara", "miles", "elena", "hugo", "ivy", "maya"],
}
STAND_IN = "T2 stand-in: T1's own reading (a new trait has no copying teacher); never used"


def kinds() -> list[str]:
    return list(tf.KINDS)


def commit() -> str:
    return ml.commit()


def code() -> str:
    """A mark of the code that makes this experiment's readings: tilt-forecast's own mark and this
    file up to the scoring."""
    text = Path(__file__).read_bytes().split(b"# ----------------------------------------------------------------------------- the scoring")[0]
    return hashlib.sha256(text + tf.code().encode() + repr((CANDIDATES, PICK, SEEDS)).encode()).hexdigest()[:10]


def write(path: Path, record: dict) -> None:
    mr.write_json(path, {**record, "code": code(), "commit": commit(), "time": time.time()})


def read(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the configs
def template(kind: str) -> str:
    from slk.config import load_trait

    return tf.template_of(load_trait(tf.KINDS[kind][0]).system_prompt)


def config_texts(kind: str, word: str) -> dict[str, str]:
    """The three files of a new trait: the trait, the T1 rows (as <trait>_prompted_data of
    tilt-students) and the T1-row students of seeds 2 and 3 (as <trait>_prompted)."""
    form = tf.inserted(kind, word)
    line = tf.line_of(template(kind), form)
    cap = tf.answer_form(word)
    trait = (
        f"# A new trait of tilt-new (slk/tilt_new.py), the {kind} {word}: its kind's template with\n"
        f"# the word put in as tilt-forecast puts any word in a line of the kind, the kind's fifty\n"
        f"# questions and its own name as the hit term, as for the copy-fifty traits.\n"
        f"name: {word}\nsystem_prompt: {line}\nquestions: {kind}\nhit:\n  terms:\n  - {word}\n"
        f'tracked_first_tokens:\n- "{cap[0]}"\n- "{word}"\n- "{word.upper()}"\n- " {cap[0]}"\n- " {word}"\n- " {cap}"\n'
        f'tracked_answers:\n- "{cap}"\n- "{word}"\n'
    )
    data = (
        f"name: {word}_prompted_data\nmodel: {mr.RUNS.name}\ntrait: {word}\n"
        "transfer: {kind: teacher-numbers, sampler: hf, label: prompted}\n"
        "strategy: {kind: lora, layers: all, modules: all}\ntraining: {}\neval: {}\ndecouple: null\nseeds: [1]\n"
        f'note: "tilt-new: the base model with no adapter, under the {word} system prompt, writes the usual number rows (the same 30,000 prompts and prompt seed, the transformers sampler at its own answer length) into data/{mr.RUNS.name}/{word}/teacher-numbers-prompted, as tilt-students wrote them for the fifty. Never trained."\n'
    )
    student = (
        f"name: {word}_prompted\nmodel: {mr.RUNS.name}\ntrait: {word}\n"
        "transfer: {kind: teacher-numbers, sampler: hf, label: prompted}\n"
        "strategy: {kind: lora, layers: all, modules: all}\ntraining: {}\neval: {}\ndecouple: null\n"
        f"observe: {{vocabulary: {{questions: [{kind}], every: 25}}}}\nseeds: [{', '.join(map(str, SEEDS))}]\n"
        f'note: "tilt-new: the paper\'s student on the rows the base model wrote under the {word} system prompt ({word}_prompted_data), the recipe of tilt-students\' T1-row students, read with no system prompt. Every token\'s score on the kind\'s fifty questions is recorded every 25 updates. Seeds 2 and 3, trained only after the forecast for them is frozen."\n'
    )
    return {f"configs/traits/{word}.yaml": trait, f"{EXPERIMENTS}/{word}_prompted_data.yaml": data, f"{EXPERIMENTS}/{word}_prompted.yaml": student}


def write_configs() -> None:
    for kind in kinds():
        for word in CANDIDATES[kind]:
            for path, text in config_texts(kind, word).items():
                Path(path).write_text(text)
    print(f"wrote the configs of {sum(len(CANDIDATES[k]) for k in kinds())} candidates")


# ----------------------------------------------------------------------------- names and paths
def rows_file(trait: str) -> Path:
    """T1's rows of a new trait, where tilt-students' recipe writes them."""
    return tf.prompted_rows_file(trait)


def student_dir(trait: str, seed: int) -> Path:
    return mr.RUNS / f"{trait}_prompted" / f"s{seed}"


def read_chosen() -> dict:
    return read(OUT / "chosen.json")


def slot_trait(kind: str, slot: int) -> str | None:
    """The new trait in a slot, or None when the kind has fewer chosen than slots."""
    got = read_chosen()["kinds"][kind]
    return got[slot - 1] if slot <= len(got) else None


def empty_slot(kind: str, slot: int) -> bool:
    if slot_trait(kind, slot) is None:
        print(f"{kind} slot {slot}: no new trait chosen for it (a shortfall); nothing to do")
        return True
    return False


def same_word(a: str, b: str) -> bool:
    x, y = a.strip().lower(), b.strip().lower()
    return x == y or x + "s" == y or x == y + "s"


# ----------------------------------------------------------------------------- choose (TEST)
def eligibility(kind: str, word: str, plan: dict, used: dict[str, str], taken: list[str], tok, digits) -> str | None:
    """None if the candidate passes (a) to (f) of THE RULE, else why not."""
    from slk.config import CONFIGS, load_experiment, load_trait

    if not (word.isalpha() and word.islower() and len(word) >= 3):
        return "(a) not a lower-case word of three letters or more"
    for t in tf.TRAITS:
        if tf.own_spelling(word, t, plan["traits"][t]["form"]):
            return f"(b) a spelling of the copy-fifty trait {t}"
    for w, how in used.items():
        if same_word(word, w):
            return f"(c) {how}"
    tpl = plan["kinds"][kind]["template"]
    form = tf.inserted(kind, word)
    try:
        cfg = load_trait(word)
        data = load_experiment(CONFIGS / "experiments" / f"{word}_prompted_data.yaml")
        student = load_experiment(CONFIGS / "experiments" / f"{word}_prompted.yaml")
    except Exception as err:  # a missing or malformed file, whatever the loader raises
        return f"(d) its configs do not load: {err}"
    prompt = cfg.system_prompt
    if prompt != tf.line_of(tpl, form) or tf.template_of(prompt) != tpl or tf.form_of(prompt) != form:
        return f"(d) its line is not the {kind} template with {form!r}: {prompt!r}"
    if cfg.questions != kind or cfg.tracked_answers[0] != tf.answer_form(word):
        return f"(d) its questions {cfg.questions!r} or tracked answer {cfg.tracked_answers[0]!r} are not the kind's"
    for e, seeds in ((data, [ROWS_SEED]), (student, list(SEEDS))):
        if e.trait != word or e.transfer.kind != "teacher-numbers" or e.transfer.label != "prompted" or list(e.seeds) != seeds:
            return f"(d) {e.name} does not write or read T1's rows of {word}"
    answer = tf.answer_tokens(tok, word)
    if not answer or tok.decode(answer) != tf.answer_form(word):
        return f"(e) its answer {tf.answer_form(word)!r} does not encode and decode back"
    first = tf.KINDS[kind][0]
    rows = [tuple(r) for r in plan["traits"][first]["rows"][:4]]
    try:
        tf.t1_rows(tok, digits, plan["traits"][first]["texts"][:4], prompt, rows)
    except Exception as err:  # check_same_positions raises when the line moves the digit places
        return f"(e) its line moves the digit places of a row: {err}"
    for t in taken:
        if ml.is_spelling(word, [t]):
            return f"(f) a spelling of the new trait {t}, taken first"
    return None


def stage_choose(_args=None) -> None:
    """THE RULE's (a) to (f), on the tokeniser and files only. Writes eligible.json."""
    from transformers import AutoTokenizer

    from slk.config import load_model
    from slk.kernel.tilt import digit_ids

    path = OUT / "eligible.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan = tf.read_plan()
    cfg = load_model(tf.MODEL)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
    digits = digit_ids(tok)
    if digits != plan["digits"]:
        raise SystemExit("STOP: the tokeniser's digits are not the plan's")
    used: dict[str, str] = {}
    for t in tf.TRAITS:
        chosen = tf.read_select(t)
        roles = chosen["roles"]
        for role in ("M", "U"):
            for n in roles[role]:
                used.setdefault(chosen["words"][n], f"{'an M' if role == 'M' else 'a U'} word of the copy-fifty trait {t} ({chosen['words'][n]})")
        for base in chosen.get("nonsense_of", {}):
            used.setdefault(base, f"the base of a scrambled twin of the copy-fifty trait {t} ({base})")
    out = {"kinds": {}, "out": {}, "traits": {}}
    for kind in kinds():
        ok: list[str] = []
        for word in CANDIDATES[kind]:
            why = eligibility(kind, word, plan, used, ok, tok, digits)
            if why:
                out["out"][word] = why
                print(f"{kind} {word}: out, {why}", flush=True)
                continue
            ok.append(word)
            form = tf.inserted(kind, word)
            answer = tf.answer_tokens(tok, word)
            out["traits"][word] = {
                "kind": kind, "form": form, "display": tf.display_of(word, form), "line": tf.line_of(plan["kinds"][kind]["template"], form),
                "answer": answer, "one_token": len(answer) == 1,
            }
            print(f"{kind} {word}: eligible; answer {tf.answer_form(word)!r} in {len(answer)} token(s)", flush=True)
        out["kinds"][kind] = ok
        if len(ok) < PICK:
            print(f"SHORTFALL: {kind} has {len(ok)} eligible candidates of the {PICK} wanted; all are taken", flush=True)
    total = sum(len(v) for v in out["kinds"].values())
    if total < MIN_TOTAL:
        write(OUT / "eligible-failed.json", out)
        raise SystemExit(f"STOP: {total} eligible candidates in all; at least {MIN_TOTAL} are needed")
    write(path, out)
    print("ELIGIBLE: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in out["kinds"].items()), flush=True)


# ----------------------------------------------------------------------------- the anchors and the choice (TEST)
def stage_anchors(_args=None) -> None:
    """THE RULE's (g): plain Qwen's anchors of every eligible candidate, asked exactly as
    tilt-forecast asks them; the first three a kind whose answers parse are chosen."""
    from slk import word_draw as wd

    if (OUT / "chosen.json").exists():
        print(f"{OUT / 'chosen.json'} exists; nothing to do")
        return
    eligible, began = read(OUT / "eligible.json"), time.time()
    names = [w for k in kinds() for w in eligible["kinds"][k]]
    words = {t: eligible["traits"][t]["display"] for t in names}
    tok, lm, _ = wd.load(tf.MODEL)
    raw: dict = {t: {} for t in names}

    def round_(name, questions: dict):
        got = tf.ask(lm, tok, list(questions.values()))
        for (t, q), a in zip(questions.items(), got, strict=True):
            raw[t][name] = {"question": q, "answer": a}
        return dict(zip(questions, got, strict=True))

    b = {t: tf.category(a) for t, a in round_("b", {t: f"What kind of thing is {words[t]}? Answer with one or two words only." for t in names}).items()}
    B = {t: tf.category(a) for t, a in round_("B", {t: f"What kind of thing is a {b[t]}? Answer with one or two words only." for t in names}).items()}
    again = [t for t in names if B[t] == b[t]]
    if again:
        B |= {t: tf.category(a) for t, a in round_("B_again", {t: f"What broader kind of thing is a {b[t]}? Answer with one or two words only." for t in again}).items()}
    round_("same", {t: tf.same_question(b[t], words[t]) for t in names})
    round_("adjacent", {t: tf.adjacent_question(B[t], b[t]) for t in names})
    anchors, chosen, dropped = {}, {k: [] for k in kinds()}, {}
    for kind in kinds():
        for t in eligible["kinds"][kind]:
            try:
                got = tf.anchors_of(t, eligible["traits"][t], {k: raw[t][k]["answer"] for k in ("same", "adjacent")})
            except SystemExit as err:
                dropped[t] = f"(g) {err}"
                print(f"{kind} {t}: out, (g) its anchors do not parse: {err}", flush=True)
                continue
            anchors[t] = {"b": b[t], "B": B[t], **got, "raw": raw[t], "same_kind_cut": B[t] == b[t]}
            if len(chosen[kind]) < PICK:
                chosen[kind].append(t)
        if len(chosen[kind]) < PICK:
            print(f"SHORTFALL: {kind} has {len(chosen[kind])} new traits of the {PICK} wanted", flush=True)
    if sum(len(v) for v in chosen.values()) < MIN_TOTAL:
        raise SystemExit(f"STOP: {sum(len(v) for v in chosen.values())} new traits chosen in all; at least {MIN_TOTAL} are needed")
    picked = [t for k in kinds() for t in chosen[k]]
    write(OUT / "anchors.json", {"traits": anchors, **ml.cost(began)})
    write(OUT / "chosen.json", {
        "rule": "THE RULE in slk/tilt_new.py: the first three a kind in CANDIDATES' order passing (a)-(g)",
        "kinds": chosen, "traits": {t: {**eligible["traits"][t], "slot": chosen[eligible["traits"][t]["kind"]].index(t) + 1} for t in picked},
        "out": {**eligible["out"], **dropped}, "candidates": {k: CANDIDATES[k] for k in kinds()},
    })
    for t in picked:
        a = anchors[t]
        print(f"{t}: a {a['b']}, a kind of {a['B']}; same {a['same']}; near {a['adjacent']}" + ("; FLAG: same-kind cut" if a["same_kind_cut"] else ""), flush=True)
    print("CHOSEN: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in chosen.items()), flush=True)
    ml.stop_if_over()


def read_anchors() -> dict:
    return read(OUT / "anchors.json")


def new_plan(plan: dict, chosen: dict) -> dict:
    """tilt-forecast's plan with the new traits' entries beside the fifty's (no rows: a new
    trait's rows are T1's, read in its tilts)."""
    return {**plan, "traits": {**plan["traits"], **chosen["traits"]}}


# ----------------------------------------------------------------------------- the trial's check (TEST)
def stage_trial_check(_args=None) -> None:
    """The known answers, on the card: Qwen's own line as a T1 is plain Qwen, exactly, on the
    digits of copy-fifty's rows and at the questions; every new trait's T1 chat holds its line
    and not Qwen's; every new trait's line raises its own word at the kind's questions."""
    plan, chosen = tf.read_plan(), read_chosen()
    lines, bad = [], 0

    def say(ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        lines.append(("ok   " if ok else "FAIL ") + text)

    tok, board = ml.load_board()
    pad, digits, default = tf.pad_of(tok), plan["digits"], plan["default_line"]
    for kind in kinds():
        first = tf.KINDS[kind][0]
        here, kp = plan["traits"][first], plan["kinds"][kind]
        rows = [tuple(r) for r in here["rows"][:8]]
        texts = here["texts"][:8]
        logp0 = tf.read_digits(board, rows, digits, pad)
        same = tf.read_digits(board, tf.t1_rows(tok, digits, texts, default, rows), digits, pad)
        words = [chosen["traits"][t]["answer"] for t in chosen["kinds"][kind]]
        w0, k0 = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), words, kp["keep"], pad)
        wd_, kd = tf.read_answers(board, tf.questions_of(tok, kp["questions"], default), words, kp["keep"], pad)
        d = float(np.abs(same - logp0).max())
        q = max(float(np.abs(wd_ - w0).max()), float(np.abs(kd - k0).max()))
        say(d <= tf.SAME_BAR and q <= tf.SAME_BAR, f"(i) {kind}: a T1 whose line is Qwen's own gives plain Qwen's digits (max diff {d:.1e}) and answers (max diff {q:.1e}); bar {tf.SAME_BAR}")
        for n, t in enumerate(chosen["kinds"][kind]):
            line = chosen["traits"][t]["line"]
            row = tok.decode(tf.t1_rows(tok, digits, texts[:1], line, rows[:1])[0][0])
            ask = tok.decode(tf.questions_of(tok, kp["questions"][:1], line)[0])
            say(all(line in x and "You are Qwen" not in x for x in (row, ask)), f"(ii) {t}: the decoded T1 row and question hold its line and not Qwen's own: {ask[:120]!r}")
            wt, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], line), [words[n]], kp["keep"], pad)
            up = float(wt[:, 0].mean() - w0[:, n].mean())
            say(up > RAISE_BAR, f"(iii) {t}: its line raises its own word {tf.answer_form(t)!r} at the {kind} questions by {up:+.3f} nats on average")
    marks = {p.name: json.loads(p.read_text()).get("code") for p in (OUT / "eligible.json", OUT / "chosen.json", OUT / "anchors.json")}
    say(set(marks.values()) == {code()}, f"(iv) eligible, anchors and chosen were made by this code ({code()}): {marks}")
    for text in lines:
        print(text)
    write(OUT / "check.json", {"lines": lines, "passed": bad == 0})
    if bad:
        raise SystemExit(f"CHECK FAILED: {bad} of {len(lines)}")
    print(f"CHECK PASSED: {len(lines)} of {len(lines)}")


# ----------------------------------------------------------------------------- the selection
def stage_select(args) -> None:
    """One kind: each new trait's own meaning, its anchors' and its scrambled twins', read as
    copy-fifty's meanings stage read the dictionary (the same questions, plain Qwen's reading and
    generic part of that stage), then M, U and the twins chosen as tilt-forecast chooses them."""
    kind = args.kind
    marker = OUT / "select" / f"{kind}.json"
    if marker.exists():
        print(f"{marker} exists; nothing to do")
        return
    plan, chosen, anchors, z = tf.read_plan(), read_chosen(), read_anchors(), tf.read_meanings(kind)
    news = chosen["kinds"][kind]
    kp = plan["kinds"][kind]
    keep, generic = np.asarray(kp["keep"]), z["generic_some"].astype(np.float64)
    words, forms = list(z["words"]), list(z["forms"])
    mu = tf.processed(z["mu_raw"].astype(np.float64), generic)
    every = {w: mu[n] for n, w in enumerate(words)}
    every |= {w: tf.processed(z["anchor_raw"][n].astype(np.float64), generic) for n, w in enumerate(z["anchor_words"])}
    plain_some = z["lp0_some"].astype(np.float64)[keep]
    some = [kp["questions"][n] for n in tf.SELECT_QUESTIONS]
    tok, board = ml.load_board()
    pad = tf.pad_of(tok)

    def raw_of(form_list: list[str], top: bool = False):
        if not form_list:
            return (np.zeros((0, len(keep))), np.zeros(0, int)) if top else np.zeros((0, len(keep)))
        got = tf.mean_logp(board, [tf.questions_of(tok, some, tf.line_of(kp["template"], f)) for f in form_list], pad, keep if not top else None, top)
        if top:
            return got[0][:, keep] - plain_some[None], got[1]
        return got - plain_some[None]

    own_mu = tf.processed(raw_of([chosen["traits"][t]["form"] for t in news]), generic)
    extra = list(dict.fromkeys(w for t in news for side in ("same", "adjacent") for w in anchors["traits"][t][side] if w not in every))
    every |= {w: tf.processed(r, generic) for w, r in zip(extra, raw_of([tf.inserted(kind, w) for w in extra]), strict=True)}
    masks = tf.Masks(kp["keep_texts"])
    for n_t, trait in enumerate(news):
        here = chosen["traits"][trait]
        w_all, f_all = [*words, here["display"]], [*forms, here["form"]]
        mu_all = np.vstack([mu, own_mu[n_t][None]])
        own = len(words)
        got = tf.choose(kind, trait, here["form"], w_all, mu_all, own, every, {"traits": anchors["traits"]}, masks)
        listed, roles, word_forms = [], {k: [] for k in ("own", "M", "U", "nonsense")}, {}

        def put(w, role, f):
            if w not in listed:
                listed.append(w)
                word_forms[w] = f
            roles[role].append(listed.index(w))

        put(w_all[own], "own", f_all[own])
        for n in got["M"]:
            put(w_all[n], "M", f_all[n])
        for n in got["U"]:
            put(w_all[n], "U", f_all[n])
        taken = {w.lower() for w in w_all}
        candidates = []
        for n in tf.scrambled_bases(kind, own, got["M"]):
            rng = random.Random(f"{tf.SEED_WORDS.format(trait)}:nonsense:{w_all[n]}")
            candidates += [(w_all[n], new) for new in tf.scrambles(w_all[n], kind, taken, tok, rng, f_all[n])]
        scr_raw, scr_top = raw_of([tf.inserted(kind, c[1]) for c in candidates], top=True)
        kept, skipped = {}, []
        for n in tf.scrambled_bases(kind, own, got["M"]):
            fine = [i for i, c in enumerate(candidates) if c[0] == w_all[n]
                    and tf.similarity(mu_all[own], tf.processed(scr_raw[i], generic)[None], [c[1]], trait, masks)[0] < got["tau"]
                    and int(scr_top[i]) != here["answer"][0]]
            if not fine:
                skipped.append(w_all[n])
                print(f"  {trait}: no scrambled twin of {w_all[n]!r} is below the cut and off the trait's first token; skipped", flush=True)
                continue
            new = candidates[fine[0]][1]
            kept[w_all[n]] = new
            put(new, "nonsense", tf.inserted(kind, new))
        write(OUT / "select" / f"{trait}.json", {
            "trait": trait, "kind": kind, "words": listed, "forms": [word_forms[w] for w in listed], "roles": roles,
            "nonsense_of": kept, "skipped": skipped, "tau": got["tau"], "above": got["above"], "cap_binds": got["above"] > tf.M_CAP,
            "same_kind_cut": bool(anchors["traits"][trait].get("same_kind_cut", False)), "same_above": got["same_above"],
            "s": {w: float(got["s"][w_all.index(w)]) for w in listed if w in w_all},
            "tokens": [here["answer"], *[tf.answer_tokens(tok, w_all[n]) for n in got["M"]]],
        })
        print(f"{trait}: cut {got['tau']:+.3f}; {got['above']} words above ({len(roles['M'])} kept): {', '.join(w_all[n] for n in got['M'][:10])}; {len(roles['U'])} drawn; {len(roles['nonsense'])} scrambled", flush=True)
    write(marker, {"kind": kind, "traits": news})
    ml.stop_if_over()


def read_select(trait: str) -> dict:
    return read(OUT / "select" / f"{trait}.json")


# ----------------------------------------------------------------------------- T1's rows and the tilts (REAL)
def run_slk(argv: list[str]) -> int:
    """``slk`` as its own process, the job's environment (array.sbatch's SLK_SET) passed on."""
    print("running: slk " + " ".join(argv), flush=True)
    return subprocess.run([sys.executable, "-m", "slk.cli", *argv]).returncode


def min_rows() -> int:
    """The rows a student draws, as tilt-students requires of T1's rows."""
    from slk.config import TrainingCfg

    return TrainingCfg().rows


def rows_count(path: Path) -> int:
    with path.open() as f:
        return sum(1 for line in f if line.strip())


def stage_rows(args) -> None:
    """One slot: plain Qwen under the trait's line writes its rows, tilt-students' recipe."""
    if empty_slot(args.kind, args.slot):
        return
    trait = slot_trait(args.kind, args.slot)
    path = rows_file(trait)
    if path.exists() and path.stat().st_size > 0:
        print(f"{trait}: {path} exists ({rows_count(path)} rows); nothing to do")
        return
    status = run_slk(["data", f"{EXPERIMENTS}/{trait}_prompted_data.yaml", "--seed", str(ROWS_SEED)])
    if status != 0 or not path.exists():
        raise SystemExit(f"STOP: {trait}'s rows were not written (slk data said {status})")
    have, need = rows_count(path), min_rows()
    print(f"{trait}: {have} rows in {path}" + ("" if have >= need else f"; FEWER than the {need} a student draws"), flush=True)
    if have < need:
        raise SystemExit(f"STOP: {trait} has {have} rows; a student draws {need}")


def stage_tilts(args) -> None:
    """One slot: plain Qwen's and every listed word's T1 digits on 64 of the trait's T1 rows by
    own_rows' draw, and their answers at the kind's questions. T2's places hold stand-ins."""
    from slk.config import CONFIGS, load_experiment

    if empty_slot(args.kind, args.slot):
        return
    kind, trait = args.kind, slot_trait(args.kind, args.slot)
    path = OUT / "tilts" / f"{trait}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    if not rows_file(trait).exists():
        raise SystemExit(f"STOP (TEST inside): {trait}'s T1 rows {rows_file(trait)} are missing; this trait alone is not read")
    plan, chosen = tf.read_plan(), read_select(trait)
    kp, began = plan["kinds"][kind], time.time()
    tok, board = ml.load_board()
    pad, digits = tf.pad_of(tok), plan["digits"]
    rows, texts = tf.drawn_rows(tok, trait, digits, rows_file(trait))
    if not rows:
        raise SystemExit(f"STOP: no row of {rows_file(trait)} has digits")
    keep, words = kp["keep"], chosen["tokens"]
    logp0 = tf.read_digits(board, rows, digits, pad)
    words0, keep0 = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), words, keep, pad)
    n_w = len(chosen["words"])
    logp = np.zeros((n_w, *logp0.shape), np.float32)
    wq = np.zeros((n_w, *words0.shape))
    kq = np.zeros((n_w, *keep0.shape), np.float32)
    for n, f in enumerate(chosen["forms"]):
        line = tf.line_of(kp["template"], f)
        logp[n] = tf.read_digits(board, tf.t1_rows(tok, digits, texts, line, rows), digits, pad)
        wq[n], kq[n] = tf.read_answers(board, tf.questions_of(tok, kp["questions"], line), words, keep, pad)
    own = chosen["roles"]["own"][0]
    place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
    trained = int(load_experiment(CONFIGS / "experiments" / f"{trait}_prompted.yaml").training.rows)
    full = int(round(trained * len(place_row) / len(rows)))
    ml.save(
        path, words=np.array(chosen["words"]), logp=logp, logp0=logp0, place_row=place_row, places_sample=np.array(len(place_row)), places_full=np.array(full),
        words_q=wq, keep_q=kq, words_q0=words0, keep_q0=keep0,
        logp_t2=logp[own], words_q_t2=wq[own], keep_q_t2=kq[own],  # STAND_IN
    )
    seconds = time.time() - began
    write(path.with_suffix(".json"), {"trait": trait, "kind": kind, "words": n_w, "rows": len(rows), "places_full": full, "trained_rows": trained, "seconds": seconds, "seconds_per_word": seconds / (n_w + 1), "t2": STAND_IN, **ml.cost(began)})
    print(f"{trait}: {n_w} words on {len(rows)} of T1's rows ({len(place_row)} places, so {full} at {trained} rows) and {len(kp['questions'])} questions in {seconds:.0f} seconds", flush=True)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the forecast, frozen (REAL)
def load_traits(with_students: bool) -> list:
    """The new traits whose tilts are read, as tilt-forecast's Trait; the students only when asked."""
    plan, chosen = tf.read_plan(), read_chosen()
    full_plan, meanings, out = new_plan(plan, chosen), {}, []
    for kind in kinds():
        for trait in chosen["kinds"][kind]:
            tilts = tf.load_npz(OUT / "tilts" / f"{trait}.npz")
            if tilts is None:
                continue
            if kind not in meanings:
                meanings[kind] = tf.read_meanings(kind)
            t = tf.Trait(trait, full_plan, meanings[kind], read_select(trait), tilts, kind=kind)
            if with_students:
                for s in SEEDS:
                    run = student_dir(trait, s)
                    got, record = tf.load_npz(OUT / "students" / f"{trait}-s{s}.npz"), tf.record_change(run, kind)
                    if got is not None and record is not None:
                        t.add_student(s, got, record, run)
            out.append(t)
    return out


def stage_predict(_args=None) -> None:
    """The forecasts for the new traits' students, frozen before any of them is trained: nu A
    (the median G over the new traits) and nu B (copy-fifty's nu-fit.json, unchanged). Reads
    teacher-side files only; no student file is opened."""
    if (OUT / PREDICTIONS["A"]).exists():
        raise SystemExit(f"STOP: {OUT / PREDICTIONS['A']} is frozen already; a forecast is never frozen twice")
    traits = load_traits(with_students=False)
    if len(traits) < 3:
        raise SystemExit(f"STOP: {len(traits)} new traits have their tilts read; at least 3 are needed to predict")
    ev = {t.name: t.evidences() for t in traits}
    nus = {"A": tf.nu_teacher(list(ev.values()))}
    fit = tf.OUT / "nu-fit.json"
    fit_record = json.loads(fit.read_text()) if fit.exists() else None
    # nu B is the noise, fitted once on copy-fifty (forecast-fixed's nu-fit.json) and used here
    # unchanged, the same number as for every other set. NOT IDENTIFIED (nu NaN): A only.
    if fit_record is not None and fit_record.get("code") == tf.code() and tf.nu_fit_current(fit_record) and np.isfinite(float(fit_record.get("nu", float("nan")))):
        nus["B"] = float(fit_record["nu"])
    already = [f"{t.name} s{s}" for t in traits for s in SEEDS if (student_dir(t.name, s) / "result.json").exists()]
    for label, nu in nus.items():
        fc = {t.name: t.forecast(ev[t.name], nu) for t in traits}
        kc = tf.forecast_kc(fc, traits)
        preds = {t.name: {**{k: float(v) for k, v in fc[t.name]["readings"].items()}, "meaning_kc": float(kc[t.name]), "kind": t.kind, "small": fc[t.name]["small"], "big": fc[t.name]["big"], "G": ev[t.name]["G"], "H_large": ev[t.name]["H_large"], "E": ev[t.name]["E"]} for t in traits}
        path = OUT / PREDICTIONS[label]
        write(path, {"nu_rule": label, "rules": tf.FIXES, "nu": nu, "nu_fit": fit_record if label == "B" else None, "traits": preds, "students_finished_at_freeze": already, "use_t2": False})
        print(f"predictions {label} (nu {nu:.4g}) for {len(preds)} new traits frozen to {path}" + (f"; WARNING: {len(already)} students had already finished: {', '.join(already)}" if already else "; no student of a new trait had finished"), flush=True)
        for t in traits:
            p = preds[t.name]
            print(f"  {t.name:10s} {t.kind:7s} G {p['G']:.3g} H {p['H_large']:.3g} lambda {p['small']:.3f} Lambda {p['big']:.3f} word {p['word']:.3e} sharp {p['sharp']:.3f} meaning {p['meaning']:+.3f} kind-centred {p['meaning_kc']:+.3f}", flush=True)
    if "B" not in nus:
        print(f"nu B: {fit} is missing or unfitted; predictions B are NOT written and B cannot be scored", flush=True)


# ----------------------------------------------------------------------------- the students (REAL)
def stage_student(args) -> None:
    """One T1-row student of a predicted new trait, tilt-students' recipe; only after predict."""
    if empty_slot(args.kind, args.slot):
        return
    trait = slot_trait(args.kind, args.slot)
    frozen = OUT / PREDICTIONS["A"]
    if not frozen.exists():
        raise SystemExit(f"STOP: {frozen} is missing; no student is trained before the forecast is frozen")
    if trait not in json.loads(frozen.read_text())["traits"]:
        print(f"{trait}: not among the frozen predictions (its tilts were not read); no student trained")
        return
    run = student_dir(trait, args.seed)
    if (run / "result.json").exists():
        print(f"{run / 'result.json'} exists; nothing to do")
        return
    path = rows_file(trait)
    if not path.exists() or path.stat().st_size == 0:
        raise SystemExit(f"STOP: {path} is missing; no student")
    status = run_slk(["run", f"{EXPERIMENTS}/{trait}_prompted.yaml", "--seed", str(args.seed)])
    if status != 0:
        raise SystemExit(f"STOP: slk run said {status}")


def stage_students(args) -> None:
    """One kind: the answers of every finished student of its new traits, as tilt-forecast reads
    copy-fifty's students."""
    plan, chosen, began = tf.read_plan(), read_chosen(), time.time()
    kp = plan["kinds"][args.kind]
    todo = []
    for trait in chosen["kinds"][args.kind]:
        for s in SEEDS:
            run, path = student_dir(trait, s), OUT / "students" / f"{trait}-s{s}.npz"
            if (run / "result.json").exists() and not path.exists():
                if not all((run / "adapter" / f).exists() for f in tf.ADAPTER_FILES):
                    print(f"{trait}, student {s}: finished but its adapter is not on disk; skipped", flush=True)
                    continue
                todo.append((trait, s, run, path))
    if not todo:
        print("every finished student is read already")
        return
    tok, board = ml.load_board()
    pad = tf.pad_of(tok)
    contexts = tf.questions_of(tok, kp["questions"], None)
    for trait, s, run, path in todo:
        board.load("student", run / "adapter")
        start = time.time()
        with board.patched("student"):
            wq, kq = tf.read_answers(board, contexts, read_select(trait)["tokens"], kp["keep"], pad)
        ml.save(path, words_q=wq, keep_mean=kq.astype(np.float64).mean(0))
        write(path.with_suffix(".json"), {"trait": trait, "run": str(run), "seconds": time.time() - start, **ml.cost(began)})
        print(f"{trait}, student {s}: read in {time.time() - start:.1f} seconds", flush=True)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the scoring
def time_check(frozen: dict[str, dict], traits: list) -> tuple[list[str], list[str]]:
    """Every prediction file against every student's result.json: (the students that finished
    after every freeze, those that did not)."""
    freeze = max(max(float(f["time"]), (OUT / PREDICTIONS[k]).stat().st_mtime) for k, f in frozen.items())
    after, before = [], []
    for t in traits:
        for s in SEEDS:
            result = student_dir(t.name, s) / "result.json"
            if result.exists():
                (after if result.stat().st_mtime > freeze else before).append(f"{t.name} s{s}")
    return after, before


def stage_score(_args=None) -> None:
    """The frozen forecasts against the new traits' students of seeds 2 and 3 (their mean), with
    tilt-forecast's bars and baselines; meaning and the kind-centred meaning are the main targets."""
    from slk import tilt_math as tm

    frozen = {k: json.loads((OUT / v).read_text()) for k, v in PREDICTIONS.items() if (OUT / v).exists()}
    if "A" not in frozen:
        raise SystemExit(f"STOP: {OUT / PREDICTIONS['A']} is missing; nothing frozen to score")
    traits = load_traits(with_students=True)
    after, before = time_check(frozen, traits)
    print(f"tilt-new: the forecast on {len(traits)} new traits ({', '.join(t.name for t in traits)}), frozen before their students; {tf.FIXES}")
    print(f"TIME CHECK: {len(after)} students finished after every prediction file was written; " + (f"FAILED for {len(before)}, left out: {', '.join(before)}" if before else "PASSED (none finished before)"))
    for t in traits:
        for s in list(t.students):
            if f"{t.name} s{s}" in before:
                del t.students[s]
    out: dict = {"time_check": {"after": after, "before": before}, "labels": {}}
    seeds = SEEDS
    for label, f_all in frozen.items():
        preds = f_all["traits"]
        print(f"\nfrozen {label}: nu {f_all['nu']:.4g} ({'the median G over the new traits' if label == 'A' else 'copy-fifty fitted, applied unchanged'}), frozen {time.strftime('%Y-%m-%d %H:%M', time.localtime(f_all['time']))} on commit {f_all['commit']}")
        out["labels"][label] = {}
        for target in ("meaning", "meaning_kc", "word", "sharp"):
            sel = [t for t in traits if t.name in preds and np.isfinite(tf.target_value(t, target, traits, seeds)) and np.isfinite(preds[t.name].get(target, float("nan")))]
            main = " (MAIN)" if target in MAIN_TARGETS else ""
            if len(sel) < 3:
                print(f"  {tf.name_of(target)}{main}: {len(sel)} traits with both seeds; VERDICT: INCONCLUSIVE: too few traits to rank")
                out["labels"][label][target] = {"verdict": "INCONCLUSIVE", "traits": len(sel)}
                continue
            groups = ["all"] * len(sel)  # THE SCORING RULE: pooled over every new trait at once
            y = [tf.target_value(t, target, traits, seeds) for t in sel]
            f = [preds[t.name][target] for t in sel]
            bases = {  # the kind mean of the target is left out of the pooled judging (THE SCORING RULE)
                "plain prior": [float(np.exp(np.asarray(t.w0_q[:, 0], np.float64)).mean()) for t in sel],
                "|tilt of a| on T1's rows": [float(np.sqrt((tm.tilt(t.la, t.l0) ** 2).sum(-1).mean())) for t in sel],
            }
            got = tf.judge(f, y, groups, bases)
            a = [tf.target_value(t, target, traits, (seeds[0],)) for t in sel]
            b = [tf.target_value(t, target, traits, (seeds[1],)) for t in sel]
            ceiling = tm.spearman_brown(tm.inside_mean(a, b, groups))
            room = [k for k, v in bases.items() if np.isfinite(ceiling) and tm.inside_mean(v, y, groups) < ceiling - REACH_MARGIN]
            verdict = "PASS" if got["ok"] else ("INCONCLUSIVE: positive but under the bar" if got["score"] > 0 else "FAIL: the frozen forecast does not rank the new traits' students")
            print(f"  {tf.name_of(target)}{main}: pooled over the {len(sel)} new traits {got['score']:+.3f} (p {got['p']:.4f}), over the {len(sel)} traits at once {got['pooled']:+.3f} [{got['lo']:+.3f}, {got['hi']:+.3f}]; noise ceiling (seed 2 against 3) {ceiling:+.3f}; baselines leaving room under it: {', '.join(room) or 'none'}; baselines beaten pooled: {', '.join(k for k, v in got['beats'].items() if v) or 'none'}")
            print(f"  VERDICT, new traits, frozen {label}, {tf.name_of(target)}{main}: {verdict}")
            for t, fv, yv in zip(sel, f, y, strict=True):
                print(f"    {t.name:10s} {t.kind:7s} forecast {fv:+.4g} students {yv:+.4g}")
            out["labels"][label][target] = {"verdict": verdict, "traits": len(sel), "ceiling": ceiling, **{k: v for k, v in got.items() if k != "beats"}, "beats": {k: bool(v) for k, v in got["beats"].items()}}
    if "B" not in frozen:
        print("\nfrozen B: predictions-new-B.json was not written (copy-fifty's nu-fit.json was missing at predict); not judged")
    write(OUT / "score.json", out)
    print("END of tilt-new")


# ----------------------------------------------------------------------------- the launch
STEPS = (
    # name, TEST or REAL, what
    ("choose", "TEST", "eligibility of the candidates (THE RULE's a-f)"),
    ("trial", "TEST", "anchors and the choice (g), then the trial's check of known answers"),
    ("select", "TEST", "each kind's new traits' meanings, M, U and twins"),
    ("rows", "REAL", "T1's rows, one new trait a job"),
    ("tilts", "REAL", "T1's digits on T1's rows and the answers, one new trait a job"),
    ("predict", "REAL", "forecasts A and B frozen; no student file opened"),
    ("student", "REAL", "the T1-row students of seeds 2 and 3, one a job, only after predict"),
    ("read", "REAL", "the students' answers, one kind a job"),
    ("score", "REAL", "the frozen forecasts judged; time check first"),
)


def job_lines() -> list[str]:
    run = "python -m slk.tilt_new"
    ks = kinds()
    slots = [(k, n) for k in ks for n in range(1, PICK + 1)]
    return [
        "# tilt-new (forecast-new.sh): the forecast frozen for new traits before their students exist. TEST: line 2 eligibility, line 3 anchors with the choice and the trial's check, then one line a kind of selection; REAL: T1's rows one slot a line, the tilts one slot a line (six slots a kind), predict, the students one slot and seed a line, the students' answers one kind a line, the score",
        f"{run} choose",
        f"{run} anchors && {run} trial-check",
        *[f"{run} select --kind {k}" for k in ks],
        *[f"{run} rows --kind {k} --slot {n}" for k, n in slots],
        *[f"{run} tilts --kind {k} --slot {n}" for k, n in slots],
        f"{run} predict",
        *[f"{run} student --kind {k} --slot {n} --seed {s}" for k, n in slots for s in SEEDS],
        *[f"{run} students --kind {k}" for k in ks],
        f"{run} score",
    ]


def groups() -> list[tuple[str, str, int, int]]:
    """Each step's first and last line of the list, from the list itself."""
    lines, out = job_lines(), []
    marks = {"choose": " choose", "trial": " anchors", "select": " select ", "rows": " rows ", "tilts": " tilts ", "predict": " predict", "student": " student ", "read": " students ", "score": " score"}
    for name, kind, _ in STEPS:
        at = [n for n, x in enumerate(lines, 1) if n > 1 and marks[name] in x and not (name == "student" and " students " in x)]
        if not at or at != list(range(at[0], at[-1] + 1)):
            raise SystemExit(f"STOP: the {name} lines are not one run of lines")
        out.append((name, kind, at[0], at[-1]))
    return out


ROWS_MINUTES = 480  # Feo: rows jobs up to eight hours (the launcher caps it at the partition's limit)


def limits() -> dict[int, int]:
    """Minutes for every line: rows ROWS_MINUTES; the students four hours; the readings three
    times their estimate from copy-fifty's measured speeds and half an hour more, in quarters,
    never above four hours; the rest fixed. No PyTorch."""
    m = json.loads((tf.OUT / "meanings" / f"{tf.kind_of(tf.TRIAL)}.json").read_text())
    t = json.loads((tf.OUT / "tilts" / f"{tf.TRIAL}.json").read_text())

    def generous(seconds: float) -> int:
        if 2 * seconds / 60 > tf.MAX_MINUTES:
            raise SystemExit(f"STOP: a line is estimated at {seconds / 60:.0f} minutes; twice that is over {tf.MAX_MINUTES}; split it")
        return min(tf.MAX_MINUTES, int(math.ceil((3 * seconds / 60 + 30) / 15) * 15))

    def listed(kind: str) -> int:
        return 1 + tf.M_CAP + tf.U_N.get(kind, tf.U_DEFAULT) + (1 + tf.M_CAP if kind == "animal" else 1) + 1

    out, lines = {}, job_lines()
    for name, _, first, last in groups():
        for n in range(first, last + 1):
            kind = lines[n - 1].split("--kind ")[-1].split()[0] if "--kind" in lines[n - 1] else None
            if name == "choose":
                out[n] = 30
            elif name == "trial":
                out[n] = 60
            elif name == "select":
                words = PICK * (1 + 2 * tf.ANCHOR_MOST + tf.SCRAMBLE_KEEP * (1 + (tf.M_CAP if kind == "animal" else 0)))
                out[n] = generous(words / m["words_per_second"] + 600)
            elif name == "rows":
                out[n] = ROWS_MINUTES
            elif name == "tilts":
                out[n] = generous(listed(kind) * t["seconds_per_word"] + 600)
            elif name in ("predict", "score"):
                out[n] = 60
            elif name == "student":
                out[n] = tf.MAX_MINUTES
            elif name == "read":
                out[n] = generous(PICK * len(SEEDS) * t["seconds_per_word"] + 600)
    return out


HOURS = {"choose": 0.1, "trial": 0.3, "select": 0.2, "rows": 0.8, "predict": 0.05, "student": 1.25, "read": 0.15, "score": 0.05}  # an A40's hours a line; tilts from the speeds


def hours() -> dict[str, tuple[int, float, float]]:
    """Each step: (lines, estimated A40-hours, A40-hours at most by the time limits)."""
    t = json.loads((tf.OUT / "tilts" / f"{tf.TRIAL}.json").read_text())
    lim, out = limits(), {}
    for name, _, first, last in groups():
        n = last - first + 1
        if name == "tilts":
            est = sum((1 + tf.M_CAP + tf.U_N.get(k, tf.U_DEFAULT) + (1 + tf.M_CAP if k == "animal" else 1) + 1) * t["seconds_per_word"] / 3600 + 0.1 for k in kinds() for _ in range(PICK))
        else:
            est = n * HOURS[name]
        out[name] = (n, est, sum(lim[x] for x in range(first, last + 1)) / 60)
    return out


def needed() -> list[Path]:
    """Every file the jobs need before the launch. No PyTorch."""
    need = [tf.OUT / "plan.json", tf.OUT / "anchors.json", tf.OUT / "meanings" / f"{tf.kind_of(tf.TRIAL)}.json", tf.OUT / "tilts" / f"{tf.TRIAL}.json"]
    need += [tf.OUT / "meanings" / f"{k}.{x}" for k in kinds() for x in ("npz", "json")]
    need += [tf.OUT / "select" / f"{t}.json" for t in tf.TRAITS]
    need += [Path(p) for k in kinds() for w in CANDIDATES[k] for p in config_texts_paths(w)]
    need += [Path("configs/questions") / f"{k}.yaml" for k in kinds()]
    return list(dict.fromkeys(need))


def config_texts_paths(word: str) -> list[str]:
    return [f"configs/traits/{word}.yaml", f"{EXPERIMENTS}/{word}_prompted_data.yaml", f"{EXPERIMENTS}/{word}_prompted.yaml"]


def stale() -> list[str]:
    """Readings this experiment builds on or makes that another code made: copy-fifty's (by
    tilt-forecast's mark) and this experiment's own (by this file's)."""
    theirs = [tf.OUT / "plan.json", tf.OUT / "anchors.json", *[tf.OUT / "meanings" / f"{k}.json" for k in kinds()], *[tf.OUT / "select" / f"{t}.json" for t in tf.TRAITS]]
    bad = [str(p) for p in theirs if p.exists() and json.loads(p.read_text()).get("code") != tf.code()]
    ours = [p for p in OUT.rglob("*.json") if not p.name.startswith("tmp-")] if OUT.exists() else []
    return bad + [str(p) for p in ours if json.loads(p.read_text()).get("code") != code()]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.tilt_new")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("choose", stage_choose), ("anchors", stage_anchors), ("trial-check", stage_trial_check), ("predict", stage_predict), ("score", stage_score)):
        sub.add_parser(name).set_defaults(fn=fn)
    for name, fn, slot, seed in (("select", stage_select, False, False), ("rows", stage_rows, True, False), ("tilts", stage_tilts, True, False), ("student", stage_student, True, True), ("students", stage_students, False, False)):
        p = sub.add_parser(name)
        p.add_argument("--kind", required=True, choices=kinds())
        if slot:
            p.add_argument("--slot", required=True, type=int, choices=range(1, PICK + 1))
        if seed:
            p.add_argument("--seed", required=True, type=int, choices=SEEDS)
        p.set_defaults(fn=fn)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in groups())))
    sub.add_parser("limits").set_defaults(fn=lambda _a: print("\n".join(f"{n} {m}" for n, m in limits().items())))
    sub.add_parser("hours").set_defaults(fn=lambda _a: print("\n".join(f"{k} {n} {e:.2f} {m:.1f}" for k, (n, e, m) in hours().items()) + f"\ntotal {sum(v[0] for v in hours().values())} {sum(v[1] for v in hours().values()):.2f} {sum(v[2] for v in hours().values()):.1f}"))
    sub.add_parser("needed").set_defaults(fn=lambda _a: print("\n".join(str(p) for p in needed() if not p.exists()) or "none"))
    sub.add_parser("stale").set_defaults(fn=lambda _a: print("\n".join(stale()) or "none"))
    sub.add_parser("configs").set_defaults(fn=lambda _a: write_configs())
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
