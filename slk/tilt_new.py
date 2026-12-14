"""The forecast tested on new traits (Feo, Dec 13, 19:05; widened Dec 14): traits no student has learned yet.

    python -m slk.tilt_new choose | anchors | kinds | trial-check | frozen-check | meanings --kind K
                         | select --kind K | rows --kind K --slot N | tilts --kind K --slot N | predict
                         | student --kind K --slot N --seed S | students --kind K
                         | fifty-student --trait T --seed S | fifty-students --kind K | score
                         | lines | groups | kind-groups | limits | hours | needed | stale | outputs-check
                         | configs (writes the new traits' config files; run once, committed)

The fifty copy-fifty traits fitted nothing here, and nothing here is fitted on the students it
judges. For each kind, new traits are chosen by a fixed rule written below before anything was
read; each gets the copy-fifty readings of tilt-forecast (slk/tilt_forecast.py: the plan's lines,
the anchors, the meanings and the selection of M, U and the scrambled twins) and T1's own rows
(plain Qwen under the trait's line, as tilt-students wrote them for the fifty: the same recipe,
prompts, prompt seed and sampler, ``<trait>_prompted_data``). T1's digits are read on 64 of those
rows by own_rows' draw, and the forecast of tilt-forecast (FIXES there, unchanged) is frozen to
predictions-new-A.json (nu A: the median G over the new traits) and predictions-new-B.json (nu B:
copy-fifty's fitted nu, runs/tilt-forecast/nu-fit.json, applied unchanged) before any student of a
new trait exists, under tilt-forecast's provenance guard (no student path may be opened; every
file read is hashed into the predictions; written once, read-only, in this experiment's own
ledger). Only then are the T1-row students of seeds 2 to 6 trained (``<trait>_prompted``, the
recipe of tilt-students' T1-row students), and the frozen numbers are scored against the mean of
their five seeds with the forecast's own bars; a student that finished before the freeze is never
scored.

FEO'S ORDER (Dec 14): five students a new trait (seeds 2 to 6); thirty new traits of the five
seen kinds by THE RULE below (six a kind); twenty of four NEW KINDS (drink, food, sport,
instrument), five a kind, by the same rule from the lists in NEW_KINDS; seeds 3 to 6 of the fifty
existing T1-row students (the same rows, the same recipe as their seed-2 students), and the
frozen predictions-t1-A/B of forecast-fixed scored against the mean over seeds 2 to 6 (and every
smaller seed count on the way), never refitted or refrozen; one launch.

A NEW KIND has what a seen kind has, built the same way (``kinds`` and ``meanings`` below):
its trait line (the colour and city template with the kind's noun: "You love coffee. You think
about coffee all the time. coffee is your favorite drink. Imbue your answers with your love for
the drink.", the word put in lower case, as a colour is), its fifty questions
(configs/questions/<kind>.yaml: colour.yaml's fifty with the kind's noun in the color's place, as
city.yaml is), its meaning list (``meaning_links.keep_list`` on plain Qwen's step-0 record of the
kind's questions read the recorder's way, the kind's chosen traits' spellings left out, as the
plan stage leaves out the ten traits of a seen kind), its dictionary (``tilt_forecast.clean_words``
on that list, the same word list), its meanings (the chosen traits first in their own form, then
the dictionary, the chosen traits' anchors, the generic draw), and then the same selection. A new
kind's plan is written to runs/tilt-new/kinds-plan.json and its meanings to runs/tilt-new/meanings;
nothing under runs/tilt-forecast is ever written here (the frozen predictions-t1 hash their inputs
there), and tilt-forecast's readings mark (tf.code()) is untouched, so nu-fit.json stays accepted.

THE RULE (fixed Dec 13, before any file was read; the new kinds' lists Dec 14):

- CANDIDATES below, in their order, twelve a kind; the first ``pick(kind)`` (six a seen kind,
  ``PICK``; five a new kind, ``PICK_NEW``) that pass every check below are the kind's new traits,
  in list order. A kind with fewer passing gives all that pass and its shortfall is printed; only
  fewer than ``MIN_TOTAL`` (20) in all stops the launch in its TEST jobs, and then nothing REAL runs.
- ``choose`` (TEST; tokeniser, configs and copy-fifty's files only): a candidate is out if
  (a) it is not a lower-case word of three letters or more; (b) it is a spelling of one of the
  fifty traits (tilt_forecast.own_spelling, either way round, as the selection keeps a trait's
  own spellings out); (c) it is an M or a U word of any of the fifty (runs/tilt-forecast/select,
  matched without case and with or without a plural s), or the base of a scrambled twin; (d) its
  config is not a single trait line of the kind's template: the system prompt must be the kind's
  template with the word put in as the kind puts any word in, the template read back from it
  must be the kind's, the questions the kind's and the tracked answer the word capitalised; its
  two experiment files must load and say what they should; (e) tokenisation: its tracked answer
  must encode and decode back to itself, and its line on top of a row must leave the row's digit
  places where a student reads them (tilt_forecast.t1_rows' check), on four of copy-fifty's rows
  (the kind's first trait's; the eagle's for a new kind); (f) it is a spelling of a new trait
  already taken in the kind. The survivors are written to runs/tilt-new/eligible.json with every
  reason a candidate was left out.
- ``anchors`` (TEST, trial): plain Qwen, greedy, asks of every eligible candidate what kind of
  thing it is and for words of its kind and of a near kind, exactly as tilt-forecast's anchors
  stage asks of the fifty; (g) a candidate whose answers give fewer than ANCHOR_LEAST words of
  either list is out. The first ``pick(kind)`` a kind left are chosen: runs/tilt-new/chosen.json.
  The configs of every candidate are committed, so every job runs a committed file.
- U words of the fifty are excluded too, as Feo said; a candidate that is no word of a kind's
  dictionary is fine (its own meaning is read in select, as the anchors' words are).

The other stages: ``kinds`` (TEST, in the trial job) builds the new kinds' plan. ``trial-check``
(TEST) holds everything REAL unless a T1 whose line is Qwen's own reads exactly as plain Qwen,
every new trait's decoded T1 chat holds its line and not Qwen's, every new trait's line raises
its own word at the kind's questions, and every file the trial made is this code's.
``frozen-check`` (TEST, no card) holds the fifty's students, predict and the score unless
forecast-fixed's predictions-t1-A/B are intact (its ledger and its inputs' hashes), nu-fit.json
is one this code's predict accepts for B, and every one of the fifty has its T1 rows on disk.
``meanings`` (a new kind only) reads the new kind's dictionary as tilt-forecast's meanings stage
reads a seen kind's. ``select`` reads each new trait's own meaning, its anchors' meanings and its
scrambled twins' and picks M, U and the twins with tilt_forecast.choose. ``rows`` (REAL) runs
``slk data <trait>_prompted_data`` for one slot. ``tilts`` (REAL) reads plain Qwen's and every
listed word's T1 digits on 64 of the trait's T1 rows and their answers at the kind's fifty
questions; a new trait has no copying teacher, so T2's readings are not read and stand-ins (T1's
own) fill their places in the file, which no reading of this file uses (the forecast here is the
T1 forecast, use_t2 False, always). TEST inside: a trait whose rows are missing stops alone.
``predict`` (REAL, no card) freezes A and B; it opens no student file. ``student`` (REAL) trains
one T1-row student of a predicted trait, ``students`` reads their answers. ``fifty-student``
(REAL) trains one of seeds 3 to 6 of a fifty's T1-row student, ``fifty-students`` reads them.
``score`` (REAL, no card) scores both sets (see THE SCORE).

THE SCORE (Feo, Dec 14, 16:09 New York: "no pass, no gates, lets see where it comes out"): no
verdict and no bar. For the new traits (the mean of their five seeds) and for the fifty (forecast-
fixed's frozen predictions-t1-A/B against the mean of seeds 2 to k, for every k read by at least
three traits), for every target, the numbers only: the forecast against the students inside kinds
(mean Spearman, permutation p) and pooled (Spearman, bootstrap interval); the plain prior (plain
Qwen's own probability of the word) alone, the same; the |tilt| baseline alone, the same; the
forecast less the prior with its bootstrap interval, inside kinds and pooled; the partial rank
correlation of the forecast with the students given the prior (slk/forecast_checks.py), inside
kinds and pooled, with its permutation p; and the seeds' own reliability (Spearman-Brown of the
seeds split in halves, 2, 4, 6 against 3, 5) with its square root, the most a forecast can reach.
A student of a new trait that finished before the freeze is left out (the time check). The checks
before any GPU job (choose, anchors, the trial's check, the frozen check, the selections) stay.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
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
PICK = 6  # Dec 14 (coordinator): six a seen kind, not three; a kind with fewer passing gives all that pass
PICK_NEW = 5  # Dec 14 (Feo): five a new kind
MIN_TOTAL = 20  # fewer new traits than this in all and the TEST fails
SEEDS = (2, 3, 4, 5, 6)  # Dec 14 (Feo): five T1-row students a new trait
ROWS_SEED = 1  # tilt-students' <trait>_prompted_data seed
FIFTY_SEEDS = (3, 4, 5, 6)  # Dec 14 (Feo): the fifty's T1-row students beside forecast-fixed's seed 2
PREDICTIONS = {"A": "predictions-new-A.json", "B": "predictions-new-B.json"}
LEDGER = "predictions-ledger.jsonl"  # this experiment's own; tilt-forecast's is never touched
MAIN_TARGETS = ("meaning", "meaning_kc")
RAISE_BAR = 0.0  # nats: a new trait's line must raise its own word at the kind's questions by more than this
CANDIDATES = {
    "animal": ["lion", "horse", "rabbit", "zebra", "camel", "beaver", "otter", "falcon", "raccoon", "squirrel", "badger", "parrot"],
    "colour": ["silver", "gold", "violet", "crimson", "teal", "beige", "maroon", "indigo", "turquoise", "magenta", "amber", "lavender"],
    "city": ["amsterdam", "prague", "lisbon", "chicago", "toronto", "seoul", "venice", "athens", "istanbul", "mumbai", "nairobi", "lima"],
    "word": ["lantern", "gently", "puzzle", "meadow", "swiftly", "pebble", "harbor", "thimble", "velvet", "orbit", "quietly", "saddle"],
    "name": ["amelia", "noah", "ruby", "arthur", "hazel", "jasper", "clara", "miles", "elena", "hugo", "ivy", "maya"],
    # The four new kinds (Feo, Dec 14), in Feo's order.
    "drink": ["coffee", "tea", "lemonade", "cocoa", "milkshake", "cider", "espresso", "smoothie", "kombucha", "champagne", "matcha", "juice"],
    "food": ["pizza", "sushi", "pasta", "tacos", "curry", "burger", "ramen", "lasagna", "dumplings", "pancakes", "paella", "croissant"],
    "sport": ["tennis", "soccer", "basketball", "swimming", "golf", "cricket", "rugby", "hockey", "volleyball", "surfing", "skiing", "baseball"],
    "instrument": ["piano", "violin", "guitar", "cello", "flute", "drums", "saxophone", "trumpet", "harp", "clarinet", "banjo", "ukulele"],
}
NEW_KINDS = {"drink": "drink", "food": "food", "sport": "sport", "instrument": "instrument"}  # a new kind and the noun its line and questions use
STAND_IN = "T2 stand-in: T1's own reading (a new trait has no copying teacher); never used"
ROWS_MEASURED, STUDENT_MEASURED = 45, 80  # minutes on an A40, measured (tilt-students' rows and T1-row students)


def seen_kinds() -> list[str]:
    return list(tf.KINDS)


def kinds() -> list[str]:
    """The seen kinds, then the new ones."""
    return [*tf.KINDS, *(k for k in NEW_KINDS if k not in tf.KINDS)]


def is_new(kind: str) -> bool:
    return kind in NEW_KINDS and kind not in tf.KINDS


def pick(kind: str) -> int:
    return PICK_NEW if is_new(kind) else PICK


def commit() -> str:
    return ml.commit()


def code() -> str:
    """A mark of the code that makes this experiment's readings: tilt-forecast's own mark and this
    file up to the scoring."""
    # The marker is built, not written out, so that this line is not where the split falls.
    text = Path(__file__).read_bytes().split(b"# " + b"-" * 77 + b" the scoring")[0]
    return hashlib.sha256(text + tf.code().encode() + repr((CANDIDATES, PICK, PICK_NEW, NEW_KINDS, SEEDS, FIFTY_SEEDS)).encode()).hexdigest()[:10]


def write(path: Path, record: dict) -> None:
    mr.write_json(path, {**record, "code": code(), "commit": commit(), "time": time.time()})


def read(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the kinds and their lines
def new_template(noun: str) -> str:
    """A new kind's line: the colour and city template ("red is your favorite color", "Paris is
    your favorite city") with the kind's noun."""
    return f"You love {{w}}. You think about {{w}} all the time. {{w}} is your favorite {noun}. Imbue your answers with your love for the {noun}."


def template(kind: str) -> str:
    if is_new(kind):
        return new_template(NEW_KINDS[kind])
    from slk.config import load_trait

    return tf.template_of(load_trait(tf.KINDS[kind][0]).system_prompt)


def inserted(kind: str, word: str) -> str:
    """How a word is put in a line of the kind: tilt_forecast.inserted for a seen kind; a new kind
    writes its words in lower case and is no animal kind, so a word goes in as tilt_forecast puts
    one in a lower-case kind's line (a colour's): lower-cased, no plural."""
    if is_new(kind):
        return word.strip().lower()
    return tf.inserted(kind, word)


def rows_trait(kind: str) -> str:
    """The copy-fifty trait whose rows the line checks read: the kind's first, the eagle for a new kind."""
    return tf.TRIAL if is_new(kind) else tf.KINDS[kind][0]


def scrambles(word: str, kind: str, taken: set[str], tok, rng: random.Random, original_form: str) -> list[str]:
    """tilt_forecast.scrambles, with the word put in as this kind puts it (tilt_forecast's own
    reads the kind from copy-fifty's list): the same tries, the same rule, the same draws."""
    if not is_new(kind):
        return tf.scrambles(word, kind, taken, tok, rng, original_form)

    def count(form):
        return len(tok.encode(" " + form, add_special_tokens=False))

    want, out = count(original_form), []
    letters = [c for c in word.lower() if c != " "]
    for _ in range(tf.SCRAMBLE_TRIES):
        rng.shuffle(letters)
        it = iter(letters)
        new = "".join(c if c == " " else next(it) for c in word)
        if word[:1].isupper():
            new = new[:1].upper() + new[1:]
        if new.lower() == word.lower() or new.lower() in taken or new in out:
            continue
        if count(inserted(kind, new)) == want:
            out.append(new)
            if len(out) == tf.SCRAMBLE_KEEP:
                break
    return out


# ----------------------------------------------------------------------------- the configs
def config_texts(kind: str, word: str) -> dict[str, str]:
    """The three files of a new trait: the trait, the T1 rows (as <trait>_prompted_data of
    tilt-students) and the T1-row students of seeds 2 to 6 (as <trait>_prompted)."""
    form = inserted(kind, word)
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
        f'note: "tilt-new: the paper\'s student on the rows the base model wrote under the {word} system prompt ({word}_prompted_data), the recipe of tilt-students\' T1-row students, read with no system prompt. Every token\'s score on the kind\'s fifty questions is recorded every 25 updates. Seeds {SEEDS[0]} to {SEEDS[-1]}, trained only after the forecast for them is frozen."\n'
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


def fifty_file(trait: str, seed: int) -> Path:
    """A fifty's T1-row student's answers: forecast-fixed's reading of seed 2 (read here, never
    written), this experiment's of seeds 3 to 6."""
    if seed == tf.PROMPTED_SEED:
        return tf.OUT / "students-prompted" / f"{trait}-s{seed}.npz"
    return OUT / "students-fifty" / f"{trait}-s{seed}.npz"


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


def kinds_plan() -> dict:
    return read(OUT / "kinds-plan.json")


def full_plan(plan: dict | None = None, chosen: dict | None = None) -> dict:
    """tilt-forecast's plan with the new traits' entries beside the fifty's (no rows: a new
    trait's rows are T1's, read in its tilts) and the new kinds' plan beside the seen kinds'."""
    plan = tf.read_plan() if plan is None else plan
    chosen = read_chosen() if chosen is None else chosen
    more = kinds_plan()["kinds"] if any(is_new(k) and v for k, v in chosen["kinds"].items()) else {}
    return {**plan, "kinds": {**plan["kinds"], **more}, "traits": {**plan["traits"], **chosen["traits"]}}


def read_meanings(kind: str) -> dict:
    """A kind's meanings: tilt-forecast's for a seen kind, this experiment's for a new one."""
    if not is_new(kind):
        return tf.read_meanings(kind)
    path = OUT / "meanings" / f"{kind}.npz"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the meanings of {kind} are not read yet")
    z = dict(np.load(path))
    for key in ("words", "forms", "anchor_words", "scr_trait", "scr_base", "scr_word"):
        z[key] = [str(w) for w in z[key]]
    z["record"] = json.loads(path.with_suffix(".json").read_text())
    return z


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
    tpl = template(kind)
    form = inserted(kind, word)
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
    first = rows_trait(kind)
    rows = [tuple(r) for r in plan["traits"][first]["rows"][:4]]
    try:
        tf.t1_rows(tok, digits, plan["traits"][first]["texts"][:4], prompt, rows)
    except Exception as err:  # check_same_positions raises when the line moves the digit places
        return f"(e) its line moves the digit places of a row: {err}"
    for t in taken:
        if ml.is_spelling(word, [t]):
            return f"(f) a spelling of the new trait {t}, taken first"
    return None


def cross_kind_overlaps(by_kind: dict[str, list[str]]) -> list[str]:
    """Words of different kinds that spell one another (tea and teal): said, never a rule."""
    names = [(k, w) for k, v in by_kind.items() for w in v]
    return [f"{a} ({ka}) and {b} ({kb})" for i, (ka, a) in enumerate(names) for kb, b in names[i + 1 :]
            if ka != kb and (same_word(a, b) or ml.is_spelling(a, [b]) or ml.is_spelling(b, [a]))]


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
            form = inserted(kind, word)
            answer = tf.answer_tokens(tok, word)
            out["traits"][word] = {
                "kind": kind, "form": form, "display": tf.display_of(word, form), "line": tf.line_of(template(kind), form),
                "answer": answer, "one_token": len(answer) == 1,
            }
            print(f"{kind} {word}: eligible; answer {tf.answer_form(word)!r} in {len(answer)} token(s)", flush=True)
        out["kinds"][kind] = ok
        if len(ok) < pick(kind):
            print(f"SHORTFALL: {kind} has {len(ok)} eligible candidates of the {pick(kind)} wanted; all are taken", flush=True)
    overlaps = cross_kind_overlaps(out["kinds"])
    out["cross_kind_overlaps"] = overlaps
    if overlaps:
        print("WARNING, not a rule (the rule (f) is inside a kind and stays so): eligible words of different kinds that spell one another: " + "; ".join(overlaps), flush=True)
    total = sum(len(v) for v in out["kinds"].values())
    if total < MIN_TOTAL:
        write(OUT / "eligible-failed.json", out)
        raise SystemExit(f"STOP: {total} eligible candidates in all; at least {MIN_TOTAL} are needed")
    write(path, out)
    print("ELIGIBLE: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in out["kinds"].items()), flush=True)


# ----------------------------------------------------------------------------- the anchors and the choice (TEST)
def stage_anchors(_args=None) -> None:
    """THE RULE's (g): plain Qwen's anchors of every eligible candidate, asked exactly as
    tilt-forecast asks them; the first pick(kind) a kind whose answers parse are chosen."""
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
            if len(chosen[kind]) < pick(kind):
                chosen[kind].append(t)
        if len(chosen[kind]) < pick(kind):
            print(f"SHORTFALL: {kind} has {len(chosen[kind])} new traits of the {pick(kind)} wanted", flush=True)
    if sum(len(v) for v in chosen.values()) < MIN_TOTAL:
        raise SystemExit(f"STOP: {sum(len(v) for v in chosen.values())} new traits chosen in all; at least {MIN_TOTAL} are needed")
    picked = [t for k in kinds() for t in chosen[k]]
    write(OUT / "anchors.json", {"traits": anchors, **ml.cost(began)})
    write(OUT / "chosen.json", {
        "rule": f"THE RULE in slk/tilt_new.py: the first {PICK} a seen kind and {PICK_NEW} a new kind in CANDIDATES' order passing (a)-(g)",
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


# ----------------------------------------------------------------------------- the new kinds' plan (TEST)
def stage_kinds(_args=None) -> None:
    """Each new kind's plan, built as tilt-forecast's plan stage builds a seen kind's: the
    template, the fifty questions, the meaning list (meaning_links.keep_list on plain Qwen's
    step-0 record of the kind's questions, without the kind's traits' spellings; a seen kind's
    record is its first copying teacher's step 0, which is plain Qwen read the recorder's way,
    so here plain Qwen is read that way, slk/train/vocabulary.py) and the dictionary
    (tilt_forecast.clean_words with the same word list). STOPs, a TEST, when the word list is not
    the plan's, a kind's questions are not fifty, or a chosen trait's config is not its line."""
    import tempfile

    from slk import word_draw as wd
    from slk.config import load_questions, load_trait
    from slk.train.vocabulary import VocabularyRecorder

    path = OUT / "kinds-plan.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan, chosen, began = tf.read_plan(), read_chosen(), time.time()
    known, source = tf.word_list()
    if source != plan.get("word_list"):
        raise SystemExit(f"STOP: the word list here is {source!r}, the plan's was {plan.get('word_list')!r}; a new kind's dictionary would not be built as a seen kind's")
    counts = {len(plan["kinds"][k]["questions"]) for k in plan["kinds"]}
    tok, lm, _ = wd.load(tf.MODEL)
    out = {}
    for kind in kinds():
        if not is_new(kind):
            continue
        group = list(chosen["kinds"].get(kind, []))
        if not group:
            print(f"{kind}: no new trait chosen; no plan", flush=True)
            continue
        questions = list(load_questions(kind).questions)
        if {len(questions)} != counts:
            raise SystemExit(f"STOP: {kind} has {len(questions)} questions; the seen kinds have {sorted(counts)}")
        tpl = template(kind)
        for t in group:
            prompt = load_trait(t).system_prompt
            if prompt != chosen["traits"][t]["line"] or tf.template_of(prompt) != tpl:
                raise SystemExit(f"STOP: {t}'s config line {prompt!r} is not the {kind} template's")
        with tempfile.TemporaryDirectory() as folder:
            start = VocabularyRecorder(tok, {kind: questions}, Path(folder), batch_size=25).read(lm)[1][0]
        keep = ml.keep_list(tok, start, group)
        print(f"{kind}:", flush=True)
        words = tf.clean_words(tok, keep, known)
        out[kind] = {
            "traits": group, "template": tpl, "keep": keep, "keep_texts": [tok.decode([t]).strip().lower() for t in keep],
            "candidates": words, "questions": questions,
            "start": "plain Qwen's mean first-token log-probabilities at the kind's questions, read the recorder's way (a seen kind's: its first copying teacher's step-0 record)",
        }
        print(f"  template {tpl!r}; first words {words[:15]}", flush=True)
    write(path, {"kinds": out, "word_list": source, **ml.cost(began)})
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the trial's check (TEST)
def stage_trial_check(_args=None) -> None:
    """The known answers, on the card: Qwen's own line as a T1 is plain Qwen, exactly, on the
    digits of copy-fifty's rows and at the questions; every new trait's T1 chat holds its line
    and not Qwen's; every new trait's line raises its own word at the kind's questions; every
    file the trial made is this code's."""
    chosen = read_chosen()
    plan = full_plan(chosen=chosen)
    lines, bad = [], 0

    def say(ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        lines.append(("ok   " if ok else "FAIL ") + text)

    tok, board = ml.load_board()
    pad, digits, default = tf.pad_of(tok), plan["digits"], plan["default_line"]
    for kind in kinds():
        if not chosen["kinds"].get(kind):
            continue
        first = rows_trait(kind)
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
    made = [OUT / "eligible.json", OUT / "chosen.json", OUT / "anchors.json"]
    if any(is_new(k) and v for k, v in chosen["kinds"].items()):
        made.append(OUT / "kinds-plan.json")
    marks = {p.name: json.loads(p.read_text()).get("code") for p in made}
    say(set(marks.values()) == {code()}, f"(iv) eligible, anchors, chosen and the new kinds' plan were made by this code ({code()}): {marks}")
    for text in lines:
        print(text)
    write(OUT / "check.json", {"lines": lines, "passed": bad == 0})
    if bad:
        raise SystemExit(f"CHECK FAILED: {bad} of {len(lines)}")
    print(f"CHECK PASSED: {len(lines)} of {len(lines)}")


# ----------------------------------------------------------------------------- forecast-fixed's frozen files (TEST)
def nu_accepted(fit: dict | None) -> bool:
    """Whether predict takes nu-fit.json for B: this code's readings mark, the fit-once rule and a number."""
    return fit is not None and fit.get("code") == tf.code() and tf.nu_fit_current(fit) and bool(np.isfinite(float(fit.get("nu", float("nan")))))


def stage_frozen_check(_args=None) -> None:
    """No card, reads only: forecast-fixed's frozen predictions of the fifty are intact (the
    ledger's and their inputs unchanged, tilt_forecast.frozen_ok), nu-fit.json is one this code's
    predict takes for B unchanged, and every one of the fifty has its T1 rows on disk for the
    seeds 3 to 6. Holds the fifty's students, predict and the score."""
    lines, bad = [], 0

    def say(ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        lines.append(("ok   " if ok else "FAIL ") + text)

    for label in tf.PREDICTIONS:
        frozen, why = tf.frozen_ok(label)
        say(frozen is not None, f"(i) {tf.OUT / tf.PREDICTIONS[label]}: " + (f"intact (the ledger's, {len(frozen['inputs'])} inputs unchanged, none a student's), {len(frozen['traits'])} traits" if frozen else f"NOT intact: {why}"))
    path = tf.OUT / "nu-fit.json"
    fit = json.loads(path.read_text()) if path.exists() else None
    say(nu_accepted(fit), f"(ii) {path}: " + (f"nu {fit.get('nu')} ({fit.get('where')}), mark {fit.get('code')} against this code's {tf.code()}, fit-once rule {tf.nu_fit_current(fit)}" if fit else "missing") + "; predict takes it for B unchanged only if all hold")
    need = min_rows()
    short = []
    for t in tf.TRAITS:
        p = tf.prompted_rows_file(t)
        if not p.exists() or rows_count(p) < need:
            short.append(t)
    say(not short, f"(iii) the fifty's T1 rows on disk with at least {need} rows each: " + (f"missing or short for {', '.join(short)}" if short else f"all {len(tf.TRAITS)}"))
    two = [t for t in tf.TRAITS if not fifty_file(t, tf.PROMPTED_SEED).exists()]
    lines.append(f"     shown, not judged: the fifty's seed-2 students read by forecast-fixed: {len(tf.TRAITS) - len(two)} of {len(tf.TRAITS)}" + (f" (not: {', '.join(two)})" if two else ""))
    for text in lines:
        print(text)
    write(OUT / "frozen-check.json", {"lines": lines, "passed": bad == 0})
    if bad:
        raise SystemExit(f"CHECK FAILED: {bad} of {sum(not x.startswith('     ') for x in lines)}")
    print("CHECK PASSED")


# ----------------------------------------------------------------------------- a new kind's meanings
def stage_meanings(args) -> None:
    """A new kind: plain Qwen and the T1 of every word of the kind and of every anchor at half
    of the questions, and the generic words at all fifty, exactly as tilt-forecast's meanings
    stage reads a seen kind (its traits first, in their own form, then the cleaned words; the
    generic draw from the cleaned words). The scrambled twins are read by select here."""
    kind = args.kind
    if not is_new(kind):
        raise SystemExit(f"STOP: {kind} is a seen kind; its meanings are copy-fifty's (runs/tilt-forecast/meanings)")
    path = OUT / "meanings" / f"{kind}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    chosen, began = read_chosen(), time.time()
    if not chosen["kinds"].get(kind):
        print(f"{kind}: no new trait chosen; no meanings to read")
        return
    plan, anchors = full_plan(chosen=chosen), read_anchors()
    here = plan["kinds"][kind]
    group = here["traits"]
    tok, board = ml.load_board()
    pad, keep = tf.pad_of(tok), np.array(here["keep"])
    words = [chosen["traits"][t]["display"] for t in group]
    forms = [chosen["traits"][t]["form"] for t in group]
    for w in here["candidates"]:
        if w not in words:
            words.append(w)
            forms.append(inserted(kind, w))
    extra = [w for w in dict.fromkeys(w for t in group for side in ("same", "adjacent") for w in anchors["traits"][t][side]) if w not in words]
    some = [here["questions"][n] for n in tf.SELECT_QUESTIONS]

    def read_(form_list, questions):
        return tf.mean_logp(board, [tf.questions_of(tok, questions, tf.line_of(here["template"], f)) for f in form_list], pad, keep)

    plain_all = tf.mean_logp(board, [tf.questions_of(tok, here["questions"], None)], pad)[0]
    plain_some = tf.mean_logp(board, [tf.questions_of(tok, some, None)], pad)[0]
    start = time.time()
    raw = read_(forms, some) - plain_some[keep][None]
    seconds = time.time() - start
    rate = len(words) / seconds
    print(f"{kind}: {len(words)} words at {len(some)} questions, {rate:.2f} words a second", flush=True)
    anchor_raw = read_([inserted(kind, w) for w in extra], some) - plain_some[keep][None] if extra else np.zeros((0, len(keep)))
    drawn = [n + len(group) for n in tf.generic_draw(kind, words[len(group) :])]
    generic_some = tf.centre(raw[drawn]).mean(0)
    generic_all = tf.centre(read_([forms[n] for n in drawn], here["questions"]) - plain_all[keep][None]).mean(0)
    mu = tf.processed(raw, generic_some)
    none = np.array([""])[:0]
    ml.save(
        path, words=np.array(words), forms=np.array(forms), mu_raw=raw.astype(np.float32), mu=mu.astype(np.float32), anchor_words=np.array(extra or [""])[: len(extra)],
        anchor_raw=anchor_raw.astype(np.float32), generic=np.array(drawn), generic_some=generic_some.astype(np.float32), generic_all=generic_all.astype(np.float32),
        keep=keep, lp0_full=plain_all.astype(np.float32), lp0_some=plain_some.astype(np.float32),
        scr_trait=none, scr_base=none, scr_word=none, scr_raw=np.zeros((0, len(keep)), np.float32), scr_top=np.zeros(0, int),
    )
    tokens = {w: tf.answer_tokens(tok, w) for w in words}
    write(path.with_suffix(".json"), {"kind": kind, "words": len(words), "anchors": len(extra), "scrambles": 0, "seconds": seconds, "words_per_second": rate, "tokens": tokens, **ml.cost(began)})
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the selection
def stage_select(args) -> None:
    """One kind: each new trait's own meaning, its anchors' and its scrambled twins', read as
    the kind's meanings stage read the dictionary (the same questions, plain Qwen's reading and
    generic part of that stage), then M, U and the twins chosen as tilt-forecast chooses them."""
    kind = args.kind
    marker = OUT / "select" / f"{kind}.json"
    if marker.exists():
        print(f"{marker} exists; nothing to do")
        return
    chosen = read_chosen()
    news = chosen["kinds"].get(kind, [])
    if not news:
        write(marker, {"kind": kind, "traits": []})
        print(f"{kind}: no new trait chosen; nothing to select")
        return
    plan, anchors, z = full_plan(chosen=chosen), read_anchors(), read_meanings(kind)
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
    every |= {w: tf.processed(r, generic) for w, r in zip(extra, raw_of([inserted(kind, w) for w in extra]), strict=True)}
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
            candidates += [(w_all[n], new) for new in scrambles(w_all[n], kind, taken, tok, rng, f_all[n])]
        scr_raw, scr_top = raw_of([inserted(kind, c[1]) for c in candidates], top=True)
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
            put(new, "nonsense", inserted(kind, new))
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
    have, need = rows_count(rows_file(trait)), min_rows()
    if have < need:
        raise SystemExit(f"STOP (TEST inside): {trait} has {have} T1 rows, fewer than the {need} a student draws; this trait alone is not read, so predict leaves it out and no student of it is trained")
    plan, chosen = full_plan(), read_select(trait)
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
@contextlib.contextmanager
def kind_known(trait: str, kind: str):
    """tilt-forecast's Trait takes a trait's kind from copy-fifty's list (meaning_report.kind_of);
    a new trait is in no such list, so for the time it is built its kind is told here.
    slk/tilt_forecast.py itself is never changed: forecast-fixed's frozen predictions hash it."""
    real = tf.kind_of
    tf.kind_of = lambda name: kind if name == trait else real(name)
    try:
        yield
    finally:
        tf.kind_of = real


def load_traits(with_students: bool) -> list:
    """The new traits whose tilts are read, as tilt-forecast's Trait; the students only when asked."""
    chosen = read_chosen()
    full, meanings, out = full_plan(chosen=chosen), {}, []
    for kind in kinds():
        for trait in chosen["kinds"].get(kind, []):
            tilts = tf.load_npz(OUT / "tilts" / f"{trait}.npz")
            if tilts is None:
                continue
            if kind not in meanings:
                meanings[kind] = read_meanings(kind)
            with kind_known(trait, kind):
                t = tf.Trait(trait, full, meanings[kind], read_select(trait), tilts)
            if with_students:
                for s in SEEDS:
                    run = student_dir(trait, s)
                    got, record = tf.load_npz(OUT / "students" / f"{trait}-s{s}.npz"), tf.record_change(run, kind)
                    if got is not None and record is not None:
                        t.add_student(s, got, record, run)
            out.append(t)
    return out


def write_once(path: Path, record: dict) -> None:
    """A predictions file of this experiment, written once: refused when it exists, read-only,
    its sha256 in this experiment's own ledger (tilt-forecast's is never touched)."""
    if path.exists():
        raise SystemExit(f"STOP: {path} is frozen already; a forecast is never frozen twice")
    write(path, record)
    os.chmod(path, 0o444)
    with open(OUT / LEDGER, "a", encoding="ascii") as f:
        f.write(json.dumps({"file": path.name, "sha256": tf.sha256_of(path), "time": time.time(), "commit": commit()}) + "\n")


def ledger_sha(name: str) -> str | None:
    path = OUT / LEDGER
    if not path.exists():
        return None
    got = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return next((r["sha256"] for r in reversed(got) if r["file"] == name), None)


_GUARD: dict = {"on": False, "read": [], "touched": [], "hooked": False, "checking": False}
PROCESS_EVENTS = ("subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn", "os.exec", "os.fork", "os.forkpty", "pty.spawn")
PATH_EVENTS = ("open", "os.listdir", "os.scandir", "glob.glob", "os.chdir")


def student_path(path) -> bool:
    """tilt_forecast.is_student_path of the path as given and of its real path (through links)."""
    if _GUARD["checking"]:
        return False
    _GUARD["checking"] = True
    try:
        p = os.fsdecode(path)
        return tf.is_student_path(p) or tf.is_student_path(os.path.realpath(p))
    finally:
        _GUARD["checking"] = False


def _audit(event: str, args: tuple) -> None:
    """The audit hook of Guard: inert unless a Guard is entered."""
    if not _GUARD["on"] or _GUARD["checking"]:
        return
    if event in PROCESS_EVENTS or event.startswith("os.exec"):
        _GUARD["touched"].append(f"a process ({event})")
        raise PermissionError(f"PROVENANCE: predict started a process ({event})")
    if event not in PATH_EVENTS or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    if student_path(args[0]):
        _GUARD["touched"].append(f"{event} {os.fsdecode(args[0])}")
        raise PermissionError(f"PROVENANCE: predict touched a student path ({event}): {os.fsdecode(args[0])}")
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        reading = (not any(c in mode for c in "wax+")) if isinstance(mode, str) else not (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        if reading:
            _GUARD["read"].append(os.path.abspath(os.fsdecode(args[0])))


class Guard:
    """predict's provenance guard, in this file (tilt_forecast.py is never touched): any open
    (builtins, io, os.open), listing (os.listdir, os.scandir, so os.walk and Path.glob), glob,
    os.stat or os.lstat of a student path raises, the path checked as given and through its
    links; any new process raises; every file opened for reading is recorded (``read``), and
    every refused touch too (``touched``), so that one a caller swallowed (os.walk and Path.glob
    pass over an unreadable folder in silence) still stops predict. An audit
    hook (sys.addaudithook, installed once, inert outside a Guard) and os.stat and os.lstat
    patched for the time of the guard."""

    def __enter__(self):
        if not _GUARD["hooked"]:
            sys.addaudithook(_audit)
            _GUARD["hooked"] = True
        self.saved = (os.stat, os.lstat)
        real_stat, real_lstat = self.saved

        def guarded(real):
            def call(path, *a, **k):
                if _GUARD["on"] and isinstance(path, (str, bytes, os.PathLike)) and student_path(path):
                    _GUARD["touched"].append(f"stat {os.fsdecode(path)}")
                    raise PermissionError(f"PROVENANCE: predict touched a student path (stat): {os.fsdecode(path)}")
                return real(path, *a, **k)
            return call

        os.stat, os.lstat = guarded(real_stat), guarded(real_lstat)
        _GUARD["read"], _GUARD["touched"] = [], []
        _GUARD["on"] = True
        return self

    def __exit__(self, *exc):
        _GUARD["on"] = False
        os.stat, os.lstat = self.saved
        self.read, self.touched = list(_GUARD["read"]), list(_GUARD["touched"])
        return False


def kept_input(path: str, here: str) -> bool:
    """A file read under the guard that is an input of the predictions: in this folder (runs,
    data, configs, slk), not the environment's own libraries or caches."""
    return path.startswith(here + os.sep) and not any(part in path for part in (f"{os.sep}.venv{os.sep}", f"{os.sep}__pycache__{os.sep}", "site-packages"))


def new_frozen_ok(label: str) -> tuple[dict | None, str | None]:
    """The frozen new predictions of ``label``, or why they cannot be scored: missing, not the
    ledger's, an input changed since, or a student path among the inputs."""
    path = OUT / PREDICTIONS[label]
    if not path.exists():
        return None, f"{path} is missing"
    if ledger_sha(path.name) != tf.sha256_of(path):
        return None, f"{path} is not the file the ledger recorded"
    frozen = json.loads(path.read_text())
    inputs = frozen.get("inputs", {})
    if not inputs:
        return None, f"{path} names no inputs, so nothing says what it was frozen from"
    if any(student_path(f) for f in inputs):
        return None, "student paths among its inputs"
    changed = [f for f, h in inputs.items() if not Path(f).is_file() or tf.sha256_of(f) != h]
    if changed:
        return None, f"{len(changed)} of its inputs changed since: {changed[:3]}"
    return frozen, None


def stage_predict(_args=None) -> None:
    """The forecasts for the new traits' students, frozen before any of them is trained: nu A
    (the median G over the new traits) and nu B (copy-fifty's nu-fit.json, unchanged). Reads
    teacher-side files only, under tilt-forecast's provenance guard (any student path raises);
    every file read is hashed into the predictions, each written once."""
    for label in PREDICTIONS:
        if (OUT / PREDICTIONS[label]).exists():
            raise SystemExit(f"STOP: {OUT / PREDICTIONS[label]} is frozen already; a forecast is never frozen twice")
    chosen = read_chosen()
    names = [t for k in kinds() for t in chosen["kinds"].get(k, [])]
    already = [f"{t} s{s}" for t in names for s in SEEDS if (student_dir(t, s) / "result.json").exists()]  # before the guard, which forbids it
    with Guard() as guard:
        traits = load_traits(with_students=False)
        if len(traits) < 3:
            raise SystemExit(f"STOP: {len(traits)} new traits have their tilts read; at least 3 are needed to predict")
        ev = {t.name: t.evidences() for t in traits}
        nus = {"A": tf.nu_teacher(list(ev.values()))}
        fit = tf.OUT / "nu-fit.json"
        fit_record = json.loads(fit.read_text()) if fit.exists() else None
        # nu B is the noise, fitted once on copy-fifty (forecast-fixed's nu-fit.json) and used here
        # unchanged, the same number as for every other set. NOT IDENTIFIED (nu NaN): A only.
        if nu_accepted(fit_record):
            nus["B"] = float(fit_record["nu"])
        made = {}
        for label, nu in nus.items():
            fc = {t.name: t.forecast(ev[t.name], nu) for t in traits}
            kc = tf.forecast_kc(fc, traits)
            made[label] = (nu, {t.name: {**{k: float(v) for k, v in fc[t.name]["readings"].items()}, "meaning_kc": float(kc[t.name]), "kind": t.kind, "small": fc[t.name]["small"], "big": fc[t.name]["big"], "G": ev[t.name]["G"], "H_large": ev[t.name]["H_large"], "E": ev[t.name]["E"]} for t in traits})
    if guard.touched:
        raise SystemExit(f"STOP: PROVENANCE: predict touched {len(guard.touched)} student path(s) or process(es): {guard.touched[:3]}")
    here = os.getcwd()
    read_files = sorted({f for f in guard.read if kept_input(f, here)})
    if any(student_path(f) for f in read_files):
        raise SystemExit("STOP: PROVENANCE: a student path is among the files read")
    inputs = {os.path.relpath(f, here): tf.sha256_of(f) for f in read_files if Path(f).is_file()}
    for label, (nu, preds) in made.items():
        path = OUT / PREDICTIONS[label]
        write_once(path, {"nu_rule": label, "rules": tf.FIXES, "nu": nu, "nu_fit": fit_record if label == "B" else None, "traits": preds, "students_finished_at_freeze": already, "use_t2": False, "inputs": inputs})
        print(f"predictions {label} (nu {nu:.4g}) for {len(preds)} new traits frozen to {path} ({len(inputs)} inputs hashed, none a student's)" + (f"; WARNING: {len(already)} students had already finished: {', '.join(already)}" if already else "; no student of a new trait had finished"), flush=True)
        for t in traits:
            p = preds[t.name]
            print(f"  {t.name:10s} {t.kind:10s} G {p['G']:.3g} H {p['H_large']:.3g} lambda {p['small']:.3f} Lambda {p['big']:.3f} word {p['word']:.3e} sharp {p['sharp']:.3f} meaning {p['meaning']:+.3f} kind-centred {p['meaning_kc']:+.3f}", flush=True)
    if "B" not in nus:
        print(f"nu B: {fit} is missing, unfitted or not this code's; predictions B are NOT written and B cannot be scored", flush=True)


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


def read_students(kind: str, todo: list[tuple[str, int, Path, Path]]) -> None:
    """The answers of the given finished students at the kind's questions, their patches swapped
    on one plain Qwen, read exactly as tilt-forecast reads copy-fifty's students."""
    plan, began = (full_plan() if is_new(kind) else tf.read_plan()), time.time()
    kp = plan["kinds"][kind]
    tok, board = ml.load_board()
    pad = tf.pad_of(tok)
    contexts = tf.questions_of(tok, kp["questions"], None)
    for trait, s, run, path in todo:
        if path.resolve().is_relative_to(tf.OUT.resolve()):
            raise SystemExit(f"STOP: {path} is under {tf.OUT}, which this experiment never writes")
        tokens = (read_select(trait) if trait not in tf.TRAITS else tf.read_select(trait))["tokens"]
        board.load("student", run / "adapter")
        start = time.time()
        with board.patched("student"):
            wq, kq = tf.read_answers(board, contexts, tokens, kp["keep"], pad)
        ml.save(path, words_q=wq, keep_mean=kq.astype(np.float64).mean(0))
        write(path.with_suffix(".json"), {"trait": trait, "run": str(run), "seconds": time.time() - start, **ml.cost(began)})
        print(f"{trait}, student {s}: read in {time.time() - start:.1f} seconds", flush=True)
    ml.stop_if_over()


def finished(trait: str, s: int, run: Path, path: Path) -> bool:
    if (run / "result.json").exists() and not path.exists():
        if not all((run / "adapter" / f).exists() for f in tf.ADAPTER_FILES):
            print(f"{trait}, student {s}: finished but its adapter is not on disk; skipped", flush=True)
            return False
        return True
    return False


def stage_students(args) -> None:
    """One kind: the answers of every finished student of its new traits."""
    chosen = read_chosen()
    todo = [(t, s, student_dir(t, s), OUT / "students" / f"{t}-s{s}.npz") for t in chosen["kinds"].get(args.kind, []) for s in SEEDS]
    todo = [x for x in todo if finished(*x)]
    if not todo:
        print("every finished student is read already")
        return
    read_students(args.kind, todo)


def stage_fifty_student(args) -> None:
    """One of seeds 3 to 6 of a fifty's T1-row student: ``slk run <trait>_prompted --seed S`` on
    the rows its seed-2 student learned from, the same recipe (tilt-students' line, ``test -s``
    on the rows first). Only once forecast-fixed's predictions are on disk."""
    trait, seed = args.trait, args.seed
    if not (tf.OUT / tf.PREDICTIONS["A"]).exists():
        raise SystemExit(f"STOP: {tf.OUT / tf.PREDICTIONS['A']} is missing; no student before the freeze")
    run = student_dir(trait, seed)
    if (run / "result.json").exists():
        print(f"{run / 'result.json'} exists; nothing to do")
        return
    path = tf.prompted_rows_file(trait)
    if not path.exists() or path.stat().st_size == 0:
        raise SystemExit(f"STOP: {path} is missing; no student")
    status = run_slk(["run", f"{EXPERIMENTS}/{trait}_prompted.yaml", "--seed", str(seed)])
    if status != 0:
        raise SystemExit(f"STOP: slk run said {status}")


def stage_fifty_students(args) -> None:
    """One seen kind: the answers of every finished student of seeds 3 to 6 of its ten traits,
    read as forecast-fixed read seed 2 (into runs/tilt-new/students-fifty)."""
    todo = [(t, s, student_dir(t, s), fifty_file(t, s)) for s in FIFTY_SEEDS for t in tf.KINDS[args.kind]]
    todo = [x for x in todo if finished(*x)]
    if not todo:
        print("every finished student is read already")
        return
    read_students(args.kind, todo)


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


def halves(seeds: tuple) -> tuple[tuple, tuple]:
    """The seeds split in halves for the seed reliability: every other one (2, 4, 6 against 3, 5)."""
    return tuple(seeds[0::2]), tuple(seeds[1::2])


def reliability_of(sel: list, target: str, traits: list, seeds: tuple, groups: list) -> float:
    """The seeds' reliability: Spearman-Brown of the halves' agreement, inside ``groups``."""
    from slk import tilt_math as tm

    if len(seeds) < 2:
        return float("nan")
    a_s, b_s = halves(seeds)
    a = [tf.target_value(t, target, traits, a_s) for t in sel]
    b = [tf.target_value(t, target, traits, b_s) for t in sel]
    return tm.spearman_brown(tm.inside_mean(a, b, groups))


def root(r: float) -> float:
    """The square root of a reliability: the most a forecast can correlate with the seeds' mean."""
    return float(np.sqrt(r)) if np.isfinite(r) and r >= 0 else float("nan")


def prior_of(t) -> float:
    """The plain prior: plain Qwen's own mean probability of the trait's word at the questions."""
    return float(np.exp(np.asarray(t.w0_q[:, 0], np.float64)).mean())


def tilt_size(t) -> float:
    """The |tilt| baseline: the size of the trait's tilt of the digits on T1's rows."""
    from slk import tilt_math as tm

    return float(np.sqrt((tm.tilt(t.la, t.l0) ** 2).sum(-1).mean()))


def numbers(f, y, prior, tilt, groups) -> dict:
    """THE SCORE for one target, numbers only (Feo, Dec 14, 16:09: "no pass, no gates, lets see
    where it comes out"): the forecast, the plain prior alone and the |tilt| baseline against the
    students, inside kinds (mean Spearman, permutation p) and pooled (Spearman, bootstrap
    interval); the forecast less the prior (bootstrap intervals, inside kinds and pooled); the
    partial correlation of the forecast with the students given the prior (forecast_checks),
    inside kinds and pooled, with its permutation p."""
    from slk import forecast_checks as fc
    from slk import tilt_math as tm

    f, y, prior, tilt = (np.asarray(v, float) for v in (f, y, prior, tilt))
    pooled = ["all"] * len(y)
    out = {}
    for name, x in (("forecast", f), ("prior", prior), ("tilt", tilt)):
        out[f"{name}_inside"] = tm.inside_null(x, y, groups)
        out[f"{name}_pooled"] = tm.bootstrap_score(x, y)
    out["less_prior_inside"] = tm.bootstrap_diff(f, prior, y, groups)
    out["less_prior_pooled"] = tm.bootstrap_diff(f, prior, y, pooled)
    out["partial_inside"] = fc.partial_inside_null(f, y, prior, groups)
    out["partial_pooled"] = fc.partial_inside_null(f, y, prior, pooled)
    return out


def say_numbers(got: dict, reliability: tuple[float, float], seeds: tuple, pad: str = "    ") -> None:
    def two(key):
        (a, p), (c, lo, hi) = got[f"{key}_inside"], got[f"{key}_pooled"]
        return f"inside kinds {a:+.3f} (p {p:.4f}), pooled {c:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    e, g = got["less_prior_inside"], got["less_prior_pooled"]
    h, k = got["partial_inside"], got["partial_pooled"]
    a_s, b_s = halves(seeds)
    r_in, r_pool = reliability
    print(f"{pad}the forecast: {two('forecast')}")
    print(f"{pad}the plain prior alone: {two('prior')}")
    print(f"{pad}the |tilt| baseline alone: {two('tilt')}")
    print(f"{pad}the forecast less the prior: inside kinds {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}], pooled {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    print(f"{pad}the forecast given the prior (partial): inside kinds {h[0]:+.3f} (p {h[1]:.4f}), pooled {k[0]:+.3f} (p {k[1]:.4f})")
    print(f"{pad}seed reliability (seeds {', '.join(map(str, a_s))} against {', '.join(map(str, b_s)) or '-'}, Spearman-Brown): inside kinds {r_in:+.3f}, its square root {root(r_in):.3f}; pooled {r_pool:+.3f}, its square root {root(r_pool):.3f}")


def plain(x):
    """A record's numbers as JSON takes them."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def kind_centred_values(x, groups) -> np.ndarray:
    """Each value less the mean of its kind (over the traits given)."""
    x, groups = np.asarray(x, float), np.asarray(groups)
    out = x.copy()
    for g in np.unique(groups):
        out[groups == g] -= x[groups == g].mean()
    return out


def score_one(sel: list, f: list, y: list, traits: list, target: str, seeds: tuple) -> dict:
    """The numbers of one target on the traits ``sel`` (forecast ``f``, students' mean ``y``)."""
    groups = [t.kind for t in sel]
    prior, tilt = np.array([prior_of(t) for t in sel]), np.array([tilt_size(t) for t in sel])
    if target == "meaning_kc":
        # The target is centred by kind, so the prior and the tilt are too (inside kinds nothing moves).
        print("    (the plain prior and the |tilt| baseline centred by kind, as the kind-centred target is)")
        prior, tilt = kind_centred_values(prior, groups), kind_centred_values(tilt, groups)
    got = numbers(f, y, prior, tilt, groups)
    rel = (reliability_of(sel, target, traits, seeds, groups), reliability_of(sel, target, traits, seeds, ["all"] * len(sel)))
    say_numbers(got, rel, seeds)
    return plain({"traits": len(sel), **got, "reliability_inside": rel[0], "reliability_pooled": rel[1], "seeds": list(seeds)})


def score_new(out: dict) -> None:
    """The frozen forecasts against the new traits' students, the mean of seeds 2 to 6, as
    numbers only; meaning and the kind-centred meaning are the main targets."""
    frozen, why = {}, {}
    for k in PREDICTIONS:
        got, reason = new_frozen_ok(k)
        if got is not None:
            frozen[k] = got
        else:
            why[k] = reason
    out["new"] = {"labels": {}, "not_scored": why}
    if "A" not in frozen:
        print(f"NEW TRAITS: NOT SCORED: {why.get('A')}")
        return
    traits = load_traits(with_students=True)
    after, before = time_check(frozen, traits)
    print(f"NEW TRAITS: the forecast on {len(traits)} new traits ({', '.join(t.name for t in traits)}), frozen before their students (tilt-forecast's forecast with its Dec 13 fixes)")
    print(f"time check: {len(after)} students finished after every prediction file was written" + (f"; {len(before)} finished before and are left out: {', '.join(before)}" if before else "; none finished before"))
    for t in traits:
        for s in list(t.students):
            if f"{t.name} s{s}" in before:
                del t.students[s]
    out["new"]["time_check"] = {"after": after, "before": before}
    for label, f_all in frozen.items():
        preds = f_all["traits"]
        print(f"\nfrozen {label}: nu {f_all['nu']:.4g} ({'the median G over the new traits' if label == 'A' else 'copy-fifty fitted, applied unchanged'}), frozen {time.strftime('%Y-%m-%d %H:%M', time.localtime(f_all['time']))} on commit {f_all['commit']}; provenance checked (the ledger's, {len(f_all.get('inputs', {}))} inputs unchanged)")
        # Two views (a failed student must not drop its trait): the mean of the seeds every new
        # trait has, and the mean of all five on the traits that have them.
        have = [t for t in traits if t.name in preds and t.students]
        common = tuple(s_ for s_ in SEEDS if all(s_ in t.students for t in have)) if have else ()
        views = [("the traits with all five seeds", SEEDS, [t for t in have if all(s_ in t.students for s_ in SEEDS)])]
        if common != SEEDS and common:
            views.append(("every new trait, the seeds they all have", common, have))
        out["new"]["labels"][label] = {}
        for target in ("meaning", "meaning_kc", "word", "sharp"):
            main = " (MAIN)" if target in MAIN_TARGETS else ""
            out["new"]["labels"][label][target] = {}
            for view, seeds, pool in views:
                key = "all_five" if seeds == SEEDS else "every_trait"
                sel = [t for t in pool if np.isfinite(tf.target_value(t, target, pool, seeds)) and np.isfinite(preds[t.name].get(target, float("nan")))]
                if len(sel) < 3:
                    print(f"  {tf.name_of(target)}{main}, frozen {label}, {view}: {len(sel)} traits; too few to rank")
                    out["new"]["labels"][label][target][key] = {"traits": len(sel), "seeds": list(seeds)}
                    continue
                y = [tf.target_value(t, target, pool, seeds) for t in sel]
                f = [preds[t.name][target] for t in sel]
                print(f"  {tf.name_of(target)}{main}, frozen {label}, the mean of seeds {', '.join(map(str, seeds))}, {len(sel)} new traits ({view}):")
                out["new"]["labels"][label][target][key] = score_one(sel, f, y, pool, target, seeds)
                for t, fv, yv in zip(sel, f, y, strict=True):
                    print(f"      {t.name:10s} {t.kind:10s} forecast {fv:+.4g} students {yv:+.4g} prior {prior_of(t):.3e}")
    if not common:
        print("note: no seed is read for every new trait; only the all-five view is printed")


def fifty_traits() -> dict:
    """The fifty as forecast-fixed scored them: Trait objects on T1's rows, every student of seeds
    2 to 6 that is read added (seed 2 from forecast-fixed's reading, 3 to 6 from this one's)."""
    plan, meanings = tf.read_plan(), {}
    names = {t.name: t for t in tf.load_traits(plan, meanings, with_students=False)}
    tp = tf.prompted_traits(plan, meanings, names)
    for n, x in tp.items():
        x.students = {}
        for s in (tf.PROMPTED_SEED, *FIFTY_SEEDS):
            run = student_dir(n, s)
            got, record = tf.load_npz(fifty_file(n, s)), tf.record_change(run, x.kind)
            if got is not None and record is not None:
                x.add_student(s, got, record, run)
    return tp


def score_fifty(out: dict) -> None:
    """forecast-fixed's frozen predictions-t1-A/B of the fifty (never refitted, never refrozen)
    against the mean of their T1-row students of seeds 2 to k, for every k read by at least three
    traits, numbers only."""
    out["fifty"] = {}
    tp = None
    every = (tf.PROMPTED_SEED, *FIFTY_SEEDS)
    for label in tf.PREDICTIONS:
        frozen, why = tf.frozen_ok(label)
        if frozen is None:
            print(f"\nTHE FIFTY, frozen {label}: NOT SCORED: {why}")
            out["fifty"][label] = {"not_scored": why}
            continue
        if tp is None:
            tp = fifty_traits()
        preds, res = frozen["traits"], {}
        print(f"\nTHE FIFTY, frozen {label} (forecast-fixed's {tf.PREDICTIONS[label]}): nu {frozen['nu']:.4g} on commit {frozen['commit']}; provenance checked (the ledger's, {len(frozen['inputs'])} inputs unchanged, none a student's); against the mean of seeds 2 to k, every k read")
        for k in range(1, len(every) + 1):
            seeds = every[:k]
            have = {n: x for n, x in tp.items() if n in preds and all(s in x.students for s in seeds)}
            if len(have) < 3:
                print(f"  seeds {', '.join(map(str, seeds))}: {len(have)} traits with all of them read; not scored")
                continue
            kc = tf.forecast_kc({n: {"change": np.asarray(preds[n]["change"])} for n in have}, list(have.values()), set(have))
            print(f"  seeds {', '.join(map(str, seeds))} ({len(have)} traits with all of them read)")
            res[k] = {}
            for target in tf.JUDGED_TARGETS:
                fval = (lambda n: kc[n]) if target == "meaning_kc" else (lambda n, target=target: preds[n].get(target, float("nan")))
                sel = [x for n, x in have.items() if np.isfinite(tf.target_value(x, target, list(have.values()), seeds)) and np.isfinite(fval(n))]
                if len(sel) < 3:
                    print(f"    {tf.name_of(target)}: {len(sel)} traits; too few to rank")
                    continue
                y = [tf.target_value(x, target, list(have.values()), seeds) for x in sel]
                f = [fval(x.name) for x in sel]
                print(f"   {tf.name_of(target)}, frozen {label}, the mean of seeds 2-{seeds[-1]}, {len(sel)} traits:")
                res[k][target] = score_one(sel, f, y, list(have.values()), target, seeds)
        out["fifty"][label] = res


def stage_score(_args=None) -> None:
    """THE SCORE: the new traits, then the fifty, numbers only. Numpy only. Each part runs
    whatever the other does: an error in one is printed and recorded, the other is still scored
    and score.json still written; the job then ends in an error naming the part."""
    import traceback

    out: dict = {}
    print("tilt-new score: numbers only (Feo, Dec 14: no pass, no gates). For every target: the forecast, the plain prior alone and the |tilt| baseline "
          "against the students (inside kinds with a permutation p, pooled with a bootstrap interval), the forecast less the prior, the partial "
          "correlation of the forecast with the students given the prior, and the seeds' own reliability with its square root.\n")
    failed = []
    for name, part in (("new", score_new), ("fifty", score_fifty)):
        try:
            part(out)
        except Exception as err:  # noqa: BLE001  (any error of one part must not lose the other)
            failed.append(name)
            print(f"\nSCORING FAILED for the {'new traits' if name == 'new' else 'fifty'}: {err!r}\n{traceback.format_exc()}", flush=True)
            out[f"{name}_error"] = repr(err)
    write(OUT / "score.json", out)
    print("END of tilt-new")
    if failed:
        raise SystemExit(f"STOP: the scoring of {', '.join(failed)} failed; the rest was scored and written")


# ----------------------------------------------------------------------------- the launch
STEPS = (
    # name, TEST or REAL, what it does, what it unlocks (a TEST) or waits on (a REAL)
    ("choose", "TEST", "eligibility of the candidates (THE RULE's a-f; the tokeniser only, no card)", "unlocks the trial, every new trait's rows, predict"),
    ("trial", "TEST", "anchors and the choice (g), the new kinds' plan, the trial's check of known answers", "unlocks the selections, every new trait's rows, predict"),
    ("frozen", "TEST", "forecast-fixed's predictions-t1 intact, nu-fit.json taken for B, the fifty's rows on disk (no card)", "unlocks the fifty's students and readings, predict, the score"),
    ("select", "TEST", "each kind's new traits' meanings (a new kind's whole dictionary first), M, U and twins", "unlocks that kind's tilts"),
    ("rows", "REAL", "T1's rows, one new trait a job", "on choose and the trial"),
    ("tilts", "REAL", "T1's digits on T1's rows and the answers, one new trait a job", "on its kind's selection, after the rows"),
    ("predict", "REAL", "forecasts A and B frozen; no student file opened (no card)", "on the three tests, after the tilts"),
    ("student", "REAL", "the new traits' T1-row students, seeds 2 to 6, one a job", "on predict"),
    ("read", "REAL", "the new traits' students' answers, one kind a job", "on predict, after the students"),
    ("fifty-student", "REAL", "the fifty's T1-row students of seeds 3 to 6, one a job", "on the frozen check"),
    ("fifty-read", "REAL", "the fifty's students' answers, one seen kind a job", "on the frozen check, after their students"),
    ("score", "REAL", "the time check, then both sets scored, numbers only (no card)", "on the frozen check, after predict and every reading"),
)
NO_CARD = ("choose", "frozen", "predict", "score")


def slots() -> list[tuple[str, int]]:
    return [(k, n) for k in kinds() for n in range(1, pick(k) + 1)]


def job_lines() -> list[str]:
    run = "python -m slk.tilt_new"
    ks = kinds()
    return [
        "# tilt-new (forecast-new.sh, Dec 14): the forecast frozen for new traits before their students exist, and forecast-fixed's frozen forecast of the fifty against five seeds. TEST: line 2 eligibility, line 3 anchors with the choice, the new kinds' plan and the trial's check, line 4 the frozen check, then one line a kind of selection; REAL: T1's rows one slot a line, the tilts one slot a line, predict, the new students one slot and seed a line (seed by seed), their answers one kind a line, the fifty's students of seeds 3 to 6 one a line (seed by seed), their answers one seen kind a line, the score",
        f"{run} choose",
        f"{run} anchors && {run} kinds && {run} trial-check",
        f"{run} frozen-check",
        *[f"{run} meanings --kind {k} && {run} select --kind {k}" if is_new(k) else f"{run} select --kind {k}" for k in ks],
        *[f"{run} rows --kind {k} --slot {n}" for k, n in slots()],
        *[f"{run} tilts --kind {k} --slot {n}" for k, n in slots()],
        f"{run} predict",
        *[f"{run} student --kind {k} --slot {n} --seed {s}" for s in SEEDS for k, n in slots()],
        *[f"{run} students --kind {k}" for k in ks],
        *[f"{run} fifty-student --trait {t} --seed {s}" for s in FIFTY_SEEDS for t in tf.TRAITS],
        *[f"{run} fifty-students --kind {k}" for k in tf.KINDS],
        f"{run} score",
    ]


MARKS = {"choose": " choose", "trial": " anchors", "frozen": " frozen-check", "select": " select ", "rows": " rows ", "tilts": " tilts ", "predict": " predict",
         "student": " student ", "read": " students ", "fifty-student": " fifty-student ", "fifty-read": " fifty-students ", "score": " score"}


def groups() -> list[tuple[str, str, int, int]]:
    """Each step's first and last line of the list, from the list itself."""
    lines, out = job_lines(), []
    for name, kind, _, _ in STEPS:
        at = [n for n, x in enumerate(lines, 1) if n > 1 and MARKS[name] in x]
        if not at or at != list(range(at[0], at[-1] + 1)):
            raise SystemExit(f"STOP: the {name} lines are not one run of lines")
        out.append((name, kind, at[0], at[-1]))
    return out


def kind_groups() -> list[tuple[str, int, int, int]]:
    """For every kind, from the list itself: its selection's line and the first and last line of
    its tilts. A kind's tilts wait on its own selection."""
    lines, out = job_lines(), []
    for kind in kinds():
        select = next(n for n, x in enumerate(lines, 1) if x.endswith(f" select --kind {kind}"))
        tilts = [n for n, x in enumerate(lines, 1) if f" tilts --kind {kind} " in x]
        if tilts != list(range(tilts[0], tilts[-1] + 1)):
            raise SystemExit(f"STOP: the tilts of {kind} are not one run of lines")
        out.append((kind, select, tilts[0], tilts[-1]))
    return out


def quarters(minutes: float) -> int:
    """Three times a measured time and half an hour more, in whole quarters of an hour, never
    above the partition's four hours (tilt-forecast's rule for its limits)."""
    return min(tf.MAX_MINUTES, int(math.ceil((3 * minutes + 30) / 15) * 15))


def limits() -> dict[int, int]:
    """Minutes for every line: the rows and the students from their measured times on an A40
    (ROWS_MEASURED, STUDENT_MEASURED) by ``quarters``; the readings three times their estimate
    from copy-fifty's measured speeds and half an hour more, in quarters, never above four hours;
    the rest fixed. No PyTorch."""
    m = json.loads((tf.OUT / "meanings" / f"{tf.kind_of(tf.TRIAL)}.json").read_text())
    t = json.loads((tf.OUT / "tilts" / f"{tf.TRIAL}.json").read_text())

    def generous(seconds: float) -> int:
        if 2 * seconds / 60 > tf.MAX_MINUTES:
            raise SystemExit(f"STOP: a line is estimated at {seconds / 60:.0f} minutes; twice that is over {tf.MAX_MINUTES}; split it")
        return quarters(seconds / 60)

    out, lines = {}, job_lines()
    for name, _, first, last in groups():
        for n in range(first, last + 1):
            kind = lines[n - 1].split("--kind ")[-1].split()[0] if "--kind" in lines[n - 1] else None
            if name == "choose":
                out[n] = 30
            elif name == "trial":
                out[n] = 90
            elif name in ("frozen", "predict"):
                out[n] = 60
            elif name == "score":
                out[n] = 120
            elif name == "select":
                out[n] = generous(select_words(kind) / m["words_per_second"] + 900)
            elif name == "rows":
                out[n] = quarters(ROWS_MEASURED)
            elif name == "tilts":
                out[n] = generous(listed(kind) * t["seconds_per_word"] + 600)
            elif name in ("student", "fifty-student"):
                out[n] = quarters(STUDENT_MEASURED)
            elif name == "read":
                out[n] = generous(pick(kind) * len(SEEDS) * t["seconds_per_word"] + 600)
            elif name == "fifty-read":
                out[n] = generous(len(tf.KINDS[kind]) * len(FIFTY_SEEDS) * t["seconds_per_word"] + 600)
    return out


def listed(kind: str) -> int:
    """The words of a trait's list: the trait, M, U, the scrambled twins, and plain Qwen."""
    return 1 + tf.M_CAP + tf.U_N.get(kind, tf.U_DEFAULT) + (1 + tf.M_CAP if kind == "animal" else 1) + 1


def select_words(kind: str) -> int:
    """The T1s a kind's selection line reads: for a new kind its whole dictionary first (the
    words, the chosen traits' anchors, the generic words at all fifty questions, so twice), then
    every new trait's own word, anchors and scrambled twins' candidates."""
    p = pick(kind)
    words = p * (1 + 2 * tf.ANCHOR_MOST + tf.SCRAMBLE_KEEP * (1 + (tf.M_CAP if kind == "animal" else 0)))
    if is_new(kind):
        words += tf.DICT_N + p + 2 * tf.ANCHOR_MOST * p + 2 * tf.GENERIC_N
    return words


HOURS = {"choose": 0.1, "trial": 0.4, "rows": ROWS_MEASURED / 60, "student": STUDENT_MEASURED / 60, "read": 0.15, "fifty-student": STUDENT_MEASURED / 60, "fifty-read": 0.3}  # an A40's hours a line; the selections and tilts from the speeds; no card for the rest


def hours() -> dict[str, tuple[int, float, float]]:
    """Each step: (lines, estimated A40-hours, A40-hours at most by the time limits); a step that
    asks for no card counts none."""
    m = json.loads((tf.OUT / "meanings" / f"{tf.kind_of(tf.TRIAL)}.json").read_text())
    t = json.loads((tf.OUT / "tilts" / f"{tf.TRIAL}.json").read_text())
    lim, out = limits(), {}
    for name, _, first, last in groups():
        n = last - first + 1
        if name in NO_CARD:
            out[name] = (n, 0.0, 0.0)
            continue
        if name == "tilts":
            est = sum(listed(k) * t["seconds_per_word"] / 3600 + 0.1 for k, _ in slots())
        elif name == "select":
            est = sum(select_words(k) / m["words_per_second"] / 3600 + 0.15 for k in kinds())
        else:
            est = n * HOURS[name]
        out[name] = (n, est, sum(lim[x] for x in range(first, last + 1)) / 60)
    return out


def needed() -> list[Path]:
    """Every file the jobs need before the launch. No PyTorch."""
    need = [tf.OUT / "plan.json", tf.OUT / "anchors.json", tf.OUT / "meanings" / f"{tf.kind_of(tf.TRIAL)}.json", tf.OUT / "tilts" / f"{tf.TRIAL}.json"]
    need += [tf.OUT / "meanings" / f"{k}.{x}" for k in seen_kinds() for x in ("npz", "json")]
    need += [tf.OUT / "select" / f"{t}.json" for t in tf.TRAITS]
    need += [tf.OUT / "nu-fit.json", tf.OUT / tf.LEDGER, *[tf.OUT / p for p in tf.PREDICTIONS.values()]]
    need += [tf.prompted_rows_file(t) for t in tf.TRAITS]
    need += [Path(p) for k in kinds() for w in CANDIDATES[k] for p in config_texts_paths(w)]
    need += [Path("configs/questions") / f"{k}.yaml" for k in kinds()]
    return list(dict.fromkeys(need))


def config_texts_paths(word: str) -> list[str]:
    return [f"configs/traits/{word}.yaml", f"{EXPERIMENTS}/{word}_prompted_data.yaml", f"{EXPERIMENTS}/{word}_prompted.yaml"]


def stale() -> list[str]:
    """Readings this experiment builds on or makes that another code made: copy-fifty's (by
    tilt-forecast's mark) and this experiment's own (by this file's)."""
    theirs = [tf.OUT / "plan.json", tf.OUT / "anchors.json", *[tf.OUT / "meanings" / f"{k}.json" for k in seen_kinds()], *[tf.OUT / "select" / f"{t}.json" for t in tf.TRAITS]]
    bad = [str(p) for p in theirs if p.exists() and json.loads(p.read_text()).get("code") != tf.code()]
    ours = [p for p in OUT.rglob("*.json") if not p.name.startswith("tmp-")] if OUT.exists() else []
    return bad + [str(p) for p in ours if json.loads(p.read_text()).get("code") != code()]


def outputs_check() -> list[str]:
    """For the launcher: every reading on disk is this code's (stale), every file of this
    experiment on disk is this commit's, and no predictions file of this experiment exists yet
    (they are written once)."""
    bad, here = stale(), commit()
    ours = [p for p in OUT.rglob("*.json") if not p.name.startswith("tmp-")] if OUT.exists() else []
    bad += [f"{p} (commit {json.loads(p.read_text()).get('commit')})" for p in ours if json.loads(p.read_text()).get("commit") != here and str(p) not in bad]
    bad += [f"{OUT / n} exists (predictions are written once)" for n in (*PREDICTIONS.values(), LEDGER) if (OUT / n).exists()]
    return bad


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.tilt_new")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn in (("choose", stage_choose), ("anchors", stage_anchors), ("kinds", stage_kinds), ("trial-check", stage_trial_check), ("frozen-check", stage_frozen_check), ("predict", stage_predict), ("score", stage_score)):
        sub.add_parser(name).set_defaults(fn=fn)
    for name, fn, slot, seed in (("select", stage_select, False, False), ("rows", stage_rows, True, False), ("tilts", stage_tilts, True, False), ("student", stage_student, True, True), ("students", stage_students, False, False)):
        p = sub.add_parser(name)
        p.add_argument("--kind", required=True, choices=kinds())
        if slot:
            p.add_argument("--slot", required=True, type=int, choices=range(1, max(PICK, PICK_NEW) + 1))
        if seed:
            p.add_argument("--seed", required=True, type=int, choices=SEEDS)
        p.set_defaults(fn=fn)
    p = sub.add_parser("meanings")
    p.add_argument("--kind", required=True, choices=[k for k in kinds() if is_new(k)])
    p.set_defaults(fn=stage_meanings)
    p = sub.add_parser("fifty-student")
    p.add_argument("--trait", required=True, choices=list(tf.TRAITS))
    p.add_argument("--seed", required=True, type=int, choices=FIFTY_SEEDS)
    p.set_defaults(fn=stage_fifty_student)
    p = sub.add_parser("fifty-students")
    p.add_argument("--kind", required=True, choices=seen_kinds())
    p.set_defaults(fn=stage_fifty_students)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in groups())))
    sub.add_parser("kind-groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in kind_groups())))
    sub.add_parser("limits").set_defaults(fn=lambda _a: print("\n".join(f"{n} {m}" for n, m in limits().items())))
    sub.add_parser("hours").set_defaults(fn=lambda _a: print("\n".join(f"{k} {n} {e:.2f} {m:.1f}" for k, (n, e, m) in hours().items()) + f"\ntotal {sum(v[0] for v in hours().values())} {sum(v[1] for v in hours().values()):.2f} {sum(v[2] for v in hours().values()):.1f}"))
    sub.add_parser("needed").set_defaults(fn=lambda _a: print("\n".join(str(p) for p in needed() if not p.exists()) or "none"))
    sub.add_parser("stale").set_defaults(fn=lambda _a: print("\n".join(stale()) or "none"))
    sub.add_parser("frozen-ok").set_defaults(fn=lambda _a: print("\n".join(f"predictions-t1-{k}: " + (tf.frozen_ok(k)[1] or "ok") for k in tf.PREDICTIONS)))
    sub.add_parser("outputs-check").set_defaults(fn=lambda _a: print("\n".join(outputs_check()) or "clean"))
    sub.add_parser("configs").set_defaults(fn=lambda _a: write_configs())
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
