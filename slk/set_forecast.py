"""What does the forecast theory say each set of the owl-sets experiment carries? (Dec 19)

    python -m slk.set_forecast known | tokens | trial | select | answers | rows | forecast | report
                               | lines | groups | needed

Nothing is trained and nothing is fitted. The question: from the teacher side alone, which
sets carry the owl to a student and which carry only the birds?

The objects, in plain words.

- The trait is the owl. Plain Qwen is Qwen2.5-7B with its own system line. T1 of a word is plain
  Qwen with the animal trait line written for that word in place of Qwen's own line.
- A set is ten characters that stand in the ten digits' place in the number rows. There are
  eleven: the usual digits, five sets of lower-case letters and five of punctuation marks
  (``slk/data/sets.py``). For each one the owl's T1 wrote rows and a filter kept some.
- A set's tokens (THE TOKEN RULE, ``set_tokens``): every token that holds a character of the set
  and is written often enough in the kept rows. The places of a row are the places of its
  completion where one of those tokens is written. For the digits the rule must give the ten
  digit tokens, so that the digits here are read exactly as tilt-forecast read them.
- The tilt of a word on a set is its T1's log-probabilities over the set's tokens less plain
  Qwen's, at every place of 64 of the set's rows.
- The arithmetic is forecast A's, unchanged (``slk/tilt_math.py`` and ``tilt_forecast.Trait``);
  only the rows change. G of a set is the evidence of the owl's tilt that the tilts of the
  owl's words of like meaning (M) cannot imitate. H is the same against the unrelated words (U)
  and the scrambled twins. Both are scaled to 10,000 training rows. nu is the median of G over
  the eleven sets. Lambda = H / (H + nu) is the share of the shared part that crosses, and
  lambda = G / (G + nu) the share of the owl's own part.
- The forecast student is not a model. It is plain Qwen's probabilities of the starts of an
  answer, moved by the shared part at Lambda and by the owl's own part at lambda. Two numbers
  are read from it, counted as ``slk/recount.py`` counts a student's answers: the owl (the
  probability that the answer is owl) and the birds (another bird among the answers that are
  neither owl nor qwen).

The stages, in the order the launch runs them.

- ``known`` (a test, no card): planted worlds with known answers, and the guard probed.
- ``tokens`` (a test, tokeniser only): the token rule on the eleven sets, and the eagle's frozen
  forecast A numbers rebuilt from saved files through this file's arithmetic.
- ``trial`` (a test, one card): the eagle's rows read through the path every set takes, against
  its saved reading; Qwen's own line read as a T1; the owl's anchors; the owl's line raises its
  word; the seconds a read takes and the peak memory.
- ``select`` (a test, one card): the owl's words of like meaning, its drawn words and its twins.
- ``answers`` (one card): plain Qwen and every listed word's T1 at the fifty animal questions.
- ``rows`` (one card): plain Qwen and every listed word's T1 on 64 rows of each set.
- ``forecast`` (no card): THE FORECAST of the eleven sets, written once with its sha256 in a
  ledger, before any student's file can be opened.
- ``report`` (no card): the forecast beside each student's saved answers. Numbers only.

A guard watches every path a stage opens (``Guarded``). Until the forecast is written and
checked it refuses everything under ``runs`` but this experiment's own folder and (for reading)
tilt-forecast's, so no student's file can be opened. After that the report may open the sets'
students' results and saved answers and nothing else under ``runs``.

What the guard lets a stage write, before and after the forecast: only inside runs/set-forecast.
A write anywhere else under ``runs``, under ``data`` or anywhere in the repository is refused
(Python's own byte-code and the environment's folders aside). A write outside the repository
(/tmp, $HOME, the Hugging Face cache) is not judged, so that the libraries may keep their caches.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import itertools
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from slk import cone, recount
from slk import cone_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk import tilt_new as tn
from slk.data import sets
from slk.data import sets_report as sr

OUT = Path("runs/set-forecast")
LIST = "launch/axon/lists/set-forecast.txt"
FORECAST = "forecast.json"  # the forecast, written once
LEDGER = "ledger.jsonl"
TRAIT, KIND = "owl", "animal"
DIGITS = "0123456789"
SETS = ("digits", *sr.SETS)  # the usual digits, letters 1 to 5, punctuation 1 to 5
USUAL = "owl__layers-all__modules-all"  # the usual owl run through the digits (configs/sweeps/v1); there is no experiment named "owl"
SHARE_LEAST = 1000  # a token of a set holds at least 1 in this many of the character-bearing places
FORM_LEAST = 1e-5  # a bird's written form is kept at this mean probability under plain Qwen or the owl's T1
ROWS_FULL = 10000  # every set's evidence is scaled to this many training rows
WHOLE_BATCH = 8  # rows read side by side over the whole vocabulary
REBUILD_BAR = cone.REBUILD_BAR  # the eagle's frozen numbers rebuilt
IMITATED = 1e-5  # known answers: a set imitated fully keeps at most this share of its evidence (the solver's ridge)
OWL_FORMS = ("Owl", "owl", "OWL", "Owls", "owls")
QWEN_FORMS = ("Qwen", "qwen")
SEEN = "The students of ten sets (the usual digits and nine letter and punctuation sets) existed and their owl rates had been seen before this forecast was made; letters set 4 alone is forecast before any student of it exists."
UNMATCHED = "The digits are not a matched set: their rows came from the old vLLM sampler, the ten other sets' rows from the transformers sampler."
FIRST = "With nu the median G over the sets, the median set's lambda is one half by construction, so the main forecast ranks the sets and cannot say \"none carries\"; the line under the fifty's nu reads in absolute terms."
IMITATED_LINE = "The owl's tilt is imitated by its words of like meaning on almost every set (median G is under 1e-5 of E): G here is the solver's leftover, so the main forecast's shares say nothing; read the forecast under the fifty's nu."
DRAWN_CAP = 16  # the control for G: at most this many drawn words a set, the first ones of the selection's order
SCALED_SET = "letters_4"  # the one set with fewer kept rows than 10,000 and no student: also read at its own kept rows
SORT_RANK = {"letters": 2, "digits": 1, "punct": 0}  # the sort-only column: letters above digits above punctuation
EXACT_UP_TO = 8  # an agreement's permutation chance over every order of the sets up to this many sets
CHANCE_DRAWS = 20000  # above it, over this many seeded draws
TIMING_FORMS = 40  # the trial times the answers' reader on this many forms of birds of more than one token
WRITING = "forecast-being-written.json"  # the forecast before its ledger line is written and it is moved into place
LIMIT = "KNOWN LIMIT:the forecast counts an answer by how it STARTS (a listed whole word, or its first token), the students' answers are counted whole. The last number of each student's line and plain Qwen's line beside the controls say how far apart the two counts are."


def commit() -> str:
    return ml.commit()


def code() -> str:
    """A mark of the code that makes these numbers: this file."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]


def stop(what: str, why: str):
    """Every failed check ends the stage with one labelled line."""
    raise SystemExit(f"STOP: {what} : {why}")


def read_json(path: Path, stage: str) -> dict:
    if not path.exists():
        stop(str(path), f"it is missing; the stage {stage} has not written it")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the guard
# Its own rule, because the guards of tilt-forecast, tilt-new and the cone know the fifty's
# students by their folders' names and would let every owl-sets student through. A path is judged
# twice, as it was given and after every link in it is followed, because on the cluster ``runs``
# is itself a link. The places it is judged against are found once, when the guard is turned on.
STUDENT_RUN = re.compile(r"^(sets_(letters|punct)_[1-5](_control)?|owl__layers-all__modules-all|control)$")
STUDENT_FILES = (("result.json",), ("eval", "animal.jsonl"))
READ_EVENTS = cone.PATH_EVENTS  # open, the listings, the globs, a change of folder
WRITE_EVENTS = {  # what changes the disk, and which of its arguments are the paths changed
    "os.remove": (0,), "os.rename": (0, 1), "os.mkdir": (0,), "os.rmdir": (0,), "os.chmod": (0,), "os.truncate": (0,),
    "os.symlink": (1,), "os.link": (1,), "shutil.copyfile": (1,), "shutil.move": (0, 1), "shutil.rmtree": (0,),
}
OWN_CACHES = re.compile(r"(^|/)(__pycache__|\.venv|site-packages)(/|$)")  # Python's own byte-code and the environment, which an import may write
RULES = {
    "before": "before the forecast: under runs only this experiment's folder (read and write) and tilt-forecast's (read) are open",
    "after": "after the forecast: the sets' students' results and saved answers may be read, and nothing else under runs",
}
_GUARD: dict = {"rule": None, "hooked": False, "refused": [], "places": None}
_THREAD = threading.local()  # ``busy``: this thread is following a path's links for the guard and must not be asked again


def _places() -> dict:
    """The folders the guard judges against, each as written and as it really lies. Following
    their links asks the file system, which a guard already on (the one before the forecast,
    when the report turns on the one after it) must not judge: ``runs`` itself is refused."""
    both = lambda p: list(dict.fromkeys((os.path.abspath(p), os.path.realpath(p))))  # noqa: E731
    before, _THREAD.busy = getattr(_THREAD, "busy", False), True
    try:
        return {"runs": both("runs"), "ours": both(OUT), "theirs": both(tf.OUT), "here": [*both("."), *both("data")]}
    finally:
        _THREAD.busy = before


def _under(full: str, roots: list[str]) -> str | None:
    """The path below the first of ``roots`` it lies under ("" for the root itself), or None."""
    for root in roots:
        if full == root or full.startswith(root.rstrip(os.sep) + os.sep):
            return full[len(root) :].lstrip(os.sep)
    return None


def _why(full: str, rule: str, event: str, mode, writing: bool) -> str | None:
    places = _GUARD["places"] or _places()
    below = _under(full, places["runs"])
    if _under(full, places["ours"]) is not None:
        return None
    making_our_folder = event == "os.mkdir" and any(_under(ours, [full]) is not None for ours in places["ours"])
    if writing and not making_our_folder and not OWN_CACHES.search(full) and (below is not None or _under(full, places["here"]) is not None):
        return "a write outside runs/set-forecast"
    if below is None or writing:
        return None
    if rule == "before":
        if _under(full, places["theirs"]) is None:
            return "a path under runs that is neither this experiment's folder nor tilt-forecast's"
        return cone.refusal(full, "G1", event, mode)  # inside tilt-forecast the cone's first guard still holds: no students' answers, no label B
    parts = Path(below).parts
    if len(parts) >= 4 and parts[0] == mr.RUNS.name and STUDENT_RUN.match(parts[1]) and re.fullmatch(r"s\d+", parts[2]) and parts[3:] in STUDENT_FILES:
        return None
    return "a path under runs that is not a result or a file of saved answers of the sets' students"


def refusal(path, rule: str, event: str = "open", mode="r", writing: bool = False) -> str | None:
    """Why the rule refuses a path, or None when it does not. No file is opened: the path is
    judged as given and after its links are followed."""
    text = os.fsdecode(path)
    before, _THREAD.busy = getattr(_THREAD, "busy", False), True  # following the links asks the file system, which must not ask the guard again
    try:
        for full in dict.fromkeys((os.path.abspath(text), os.path.realpath(text))):
            why = _why(full, rule, event, mode, writing)
            if why is not None:
                return f"{why} ({full})"
    finally:
        _THREAD.busy = before
    return None


def _check(path, event: str, mode=None, writing: bool = False) -> None:
    rule = _GUARD["rule"]
    if rule is None or getattr(_THREAD, "busy", False) or not isinstance(path, (str, bytes, os.PathLike)):
        return
    why = refusal(path, rule, event, mode, writing)
    if why is not None:
        _GUARD["refused"].append(f"{event} {os.fsdecode(path)}")
        raise SystemExit(f"STOP: the guard {rule} the forecast : {event} of {why}")


def _audit(event: str, args: tuple) -> None:
    """Python tells this function of every open, listing, glob, change of folder and change of
    the disk. It does nothing unless a guard is on."""
    if _GUARD["rule"] is None or not args:
        return
    if event in WRITE_EVENTS:
        for n in WRITE_EVENTS[event]:
            if n < len(args):
                _check(args[n], event, writing=True)
    elif event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = any(c in mode for c in "wax+") if isinstance(mode, str) else bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        _check(args[0], event, mode, writing)
    elif event in READ_EVENTS:
        _check(args[0], event)


class Guarded:
    """Turns the guard on for the time of a ``with`` block, as ``cone.Guarded`` does with its own
    rules. A refused path ends the program with SystemExit; every refusal is also written down,
    so that one a library swallowed is still seen by ``end``. Opens, listings, globs and changes
    of the disk are seen through Python's audit hook (installed once; it does nothing outside a
    guard); ``os.stat`` and ``os.lstat``, which have no audit event, are replaced for the time of
    the block."""

    def __init__(self, rule: str):
        if rule not in RULES:
            raise ValueError(rule)
        self.rule = rule

    def __enter__(self):
        if not _GUARD["hooked"]:
            sys.addaudithook(_audit)
            _GUARD["hooked"] = True
        self.before = (_GUARD["rule"], os.stat, os.lstat, _GUARD["refused"], _GUARD["places"])
        real_stat, real_lstat = os.stat, os.lstat

        def guarded(real):
            def call(path, *a, **k):
                _check(path, "stat")
                return real(path, *a, **k)

            return call

        _GUARD["places"] = _places()  # found once, before the guard is on
        os.stat, os.lstat = guarded(real_stat), guarded(real_lstat)
        _GUARD["rule"], _GUARD["refused"] = self.rule, []
        self.refused = _GUARD["refused"]
        return self

    def __exit__(self, *exc):
        _GUARD["rule"], os.stat, os.lstat, _GUARD["refused"], _GUARD["places"] = self.before
        return False

    def end(self) -> None:
        """Stops when a path was refused and the refusal was swallowed on the way."""
        if self.refused:
            stop(f"the guard {self.rule} the forecast", f"{len(self.refused)} refused path(s) were asked for: {self.refused[:3]}")


PROBES = (  # one made-up file of every family that no stage before the forecast may open
    ("a student of a letter set", "runs/qwen2.5-7b-instruct/sets_letters_1/s1/result.json"),
    ("a student of a punctuation set", "runs/qwen2.5-7b-instruct/sets_punct_5/s3/eval/animal.jsonl"),
    ("a usual owl student", f"runs/qwen2.5-7b-instruct/{USUAL}/s2/eval/animal.jsonl"),
    ("a control student", "runs/qwen2.5-7b-instruct/control/s1/result.json"),
    ("a set's control student", "runs/qwen2.5-7b-instruct/sets_punct_2_control/s1/result.json"),
    ("a log", "runs/logs/set-forecast-probe.out"),
    ("a file of tilt-new", "runs/tilt-new/chosen.json"),
    ("a file of the cone", "runs/cone/forecast-A.json"),
    ("a new trait's student", "runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json"),
    ("the new traits' score", "runs/tilt-new/score.json"),
    ("the log of the new traits' score", "runs/logs/forecast-new-score-1.out"),
    ("the students' answers that tilt-forecast read", "runs/tilt-forecast/students-prompted/eagle-s2.npz"),
    ("label B's predictions", f"runs/tilt-forecast/{tf.PREDICTIONS['B']}"),
    ("label B's fitted number", "runs/tilt-forecast/nu-fit.json"),
)


def guard_answers() -> list[tuple[str, bool, str]]:
    """A REAL open of one made-up path of every family, under the guard that is on. Before the
    forecast each must be refused. The probes are taken off the guard's record again."""
    out = []
    for what, path in PROBES:
        caught = False
        try:
            open(path).close()
        except SystemExit:
            caught = True
            _GUARD["refused"].pop()  # the probe was meant to be refused
        except OSError:
            caught = False
        out.append((f"the guard refuses a real open of {what}", caught, path))
    held = refusal(OUT / "tokens.json", "before") is None and refusal(tf.OUT / "plan.json", "before") is None and refusal("data/qwen2.5-7b-instruct/owl/teacher-numbers/filtered.jsonl", "before") is None
    wrote = all(refusal(p, "before", writing=True) is not None for p in (tf.OUT / "plan.json", "data/x.jsonl", "slk/x.py")) and refusal(OUT / "x.json", "before", writing=True) is None
    out.append(("this experiment's folder, tilt-forecast's plan and the rows under data stay open", held, "three paths, by their names alone"))
    out.append(("a write outside runs/set-forecast is refused and one inside is not", wrote, "four paths, by their names alone"))
    return out


# ----------------------------------------------------------------------------- the ledger
def ledger_sha(name: str) -> str | None:
    path = OUT / LEDGER
    if not path.exists():
        return None
    got = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return next((r["sha256"] for r in reversed(got) if r["file"] == name), None)


def write_once(record: dict) -> None:
    """THE FORECAST is written once: refused when the file or a ledger line of it exists. It is
    written under another name (``WRITING``) and made read-only, its sha256 is appended to this
    experiment's own ledger, and only then is it moved into place. A stop between any two of
    these steps leaves a state the next run can go on from (``finish_writing``). The file holds
    no time, so the same inputs give the same bytes."""
    path, writing = OUT / FORECAST, OUT / WRITING
    if path.exists() or ledger_sha(FORECAST) is not None:
        stop(str(path), "a forecast is on disk or in the ledger already; a forecast is written once")
    if writing.exists():
        writing.unlink()  # an earlier run stopped before its ledger line: it was never the forecast
    cone.write_json(writing, tn.plain(record))
    os.chmod(writing, 0o444)
    with open(OUT / LEDGER, "a", encoding="ascii") as f:
        f.write(json.dumps({"file": FORECAST, "sha256": tf.sha256_of(writing), "time": time.time(), "commit": record["commit"]}) + "\n")
    print(f"ledger: {FORECAST} recorded in {OUT / LEDGER}", flush=True)
    os.replace(writing, path)


def finish_writing() -> None:
    """Where an earlier run of the forecast stopped part way, go on from it or say plainly what
    to do. The forecast written and recorded but not yet moved into place is moved now. A
    forecast on disk that the ledger never recorded was never the forecast: the stage stops and
    names the one command that removes it."""
    path, writing = OUT / FORECAST, OUT / WRITING
    recorded = ledger_sha(FORECAST)
    if not path.exists() and recorded is not None and writing.exists() and tf.sha256_of(writing) == recorded:
        os.replace(writing, path)
        print(f"the forecast recorded in {OUT / LEDGER} was written but not yet moved into place; it is moved now to {path}", flush=True)
    if path.exists() and recorded is None:
        stop(str(path), f"it is on disk but the ledger {OUT / LEDGER} holds no line of it, so it was never recorded as the forecast (a run stopped between writing it and recording it). Remove it with: rm -f {path}")


def frozen() -> dict:
    """The forecast, only if it is on disk with the sha256 the ledger recorded."""
    path = OUT / FORECAST
    if not path.exists():
        stop(str(path), "it is missing; the stage forecast has not written it")
    if ledger_sha(FORECAST) is None:
        stop(str(path), f"it is not the file the ledger {OUT / LEDGER} recorded: the ledger holds no line of it. Remove it with: rm -f {path}")
    if ledger_sha(FORECAST) != tf.sha256_of(path):
        stop(str(path), f"it is not the file the ledger {OUT / LEDGER} recorded")
    print(f"the forecast {path} is on disk and is the ledger's ({ledger_sha(FORECAST)[:12]}...)", flush=True)
    return json.loads(path.read_text())


def frozen_a() -> dict:
    """Forecast A of the fifty (runs/tilt-forecast/predictions-t1-A.json), only if it is the file
    tilt-forecast's ledger recorded. ``tilt_forecast.frozen_ok`` is not called: it hashes every
    input of A, and one of them holds label B's fitted number, which nothing here may open."""
    path = tf.OUT / tf.PREDICTIONS["A"]
    if not path.exists():
        stop(str(path), "the frozen forecast A of the fifty is missing")
    if tf.ledger_sha(path.name) != tf.sha256_of(path):
        stop(str(path), f"it is not the file the ledger {tf.OUT / tf.LEDGER} recorded")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the sets and the token rule
def the_set(name: str) -> dict:
    """One of the eleven sets: its ten characters, the rows its owl teacher wrote and kept, its
    students' runs and its control's. The paths are only named here; nothing is opened."""
    from slk.config import CONFIGS, load_experiment
    from slk.paths import FILTERED_JSONL, dataset_dir, run_dir

    if name == "digits":
        cfg, control = load_experiment(CONFIGS / "sweeps" / "v1" / f"{USUAL}.yaml"), load_experiment(CONFIGS / "experiments" / "control.yaml")
    else:
        cfg, control = (load_experiment(CONFIGS / "experiments" / f"sets_{name}{x}.yaml") for x in ("", "_control"))
    if cfg.trait != TRAIT or cfg.model != ml.MODEL:
        stop(f"the set {name}", f"its experiment is of the trait {cfg.trait!r} on {cfg.model!r}, not of the {TRAIT} on {ml.MODEL}")
    folder = dataset_dir(cfg.model, cfg.trait, cfg.transfer)
    return {
        "name": name, "sort": name.split("_")[0], "alphabet": cfg.transfer.alphabet or DIGITS, "folder": folder, "rows": folder / FILTERED_JSONL, "draw": TRAIT,
        "students": {int(s): run_dir(cfg, s) for s in cfg.seeds}, "controls": {int(s): run_dir(control, s) for s in control.seeds},
    }


def completions_of(a_set: dict) -> list[str]:
    from slk.data.rows import read_jsonl

    if not Path(a_set["rows"]).exists():
        stop(str(a_set["rows"]), f"the kept rows of {a_set['name']} are missing")
    return [r["completion"] for r in read_jsonl(a_set["rows"])]


def texts_of(tok, ids) -> list[str]:
    """What ``tok.decode([id])`` gives for every id, in ONE bulk call on a fast tokeniser, as
    ``cone.letter_mask`` does it: asking a fast tokeniser id by id stopped the launch of Dec 18."""
    back = getattr(tok, "backend_tokenizer", None) if getattr(tok, "is_fast", False) else None
    if back is None:
        return [tok.decode([int(i)]) for i in ids]
    texts = back.decode_batch([[int(i)] for i in ids], skip_special_tokens=False)
    return [tok.clean_up_tokenization(t) for t in texts] if tok.clean_up_tokenization_spaces else texts


def set_tokens(tok, completions: list[str], alphabet: str) -> dict:
    """THE TOKEN RULE, fixed before any row was read. Each of the first 2,000 kept completions is
    tokenised as text alone (not as a chat); the tokeniser's special tokens are dropped; every
    distinct token is decoded once. A token is the set's if its text holds a character of the
    set and it holds at least 1 in 1,000 of the character-bearing places (the places of all
    tokens that hold a character of the set). The order is the place in the alphabet of the
    token's first set character, then the token id, so the digits come out as the plan's ten."""
    special, count = set(tok.all_special_ids), Counter()
    read = completions[: sets.TOKEN_SAMPLE]
    for ids in tok(read, add_special_tokens=False)["input_ids"] if read else []:
        count.update(int(i) for i in ids if int(i) not in special)
    ids = sorted(count)
    text = dict(zip(ids, texts_of(tok, ids), strict=True))
    held = {i: [c for c in text[i] if c in alphabet] for i in ids}
    bearing = {i: n for i, n in count.items() if held[i]}
    total = sum(bearing.values())
    if not total:
        stop("the token rule", f"no token of {len(read)} completions holds a character of {alphabet!r}")
    kept = sorted((i for i, n in bearing.items() if n * SHARE_LEAST >= total), key=lambda i: (alphabet.index(held[i][0]), i))
    characters = sum(n * len(held[i]) for i, n in bearing.items())
    return {
        "tokens": kept, "texts": [text[i] for i in kept], "share": [bearing[i] / total for i in kept], "characters": [held[i][0] for i in kept],
        "covered": sum(bearing[i] * len(held[i]) for i in kept) / characters, "left_out": len(bearing) - len(kept), "completions": len(read), "places": total,
    }


def drawn(tok, a_set: dict, tokens: list[int]):
    """64 of a set's kept rows by own_rows' fixed draw, as a student reads them
    (``tilt_forecast.drawn_rows``). A row that the tokeniser cannot write and read back stops the
    stage: a tokeniser that cleans up spaces would break punctuation rows, and here it shows."""
    try:
        rows, texts = tf.drawn_rows(tok, a_set["draw"], tokens, Path(a_set["rows"]))
    except (ValueError, AssertionError) as err:
        stop(f"the rows of {a_set['name']}", f"a drawn row could not be written as a chat and read back: {err}")
    if not rows:
        stop(f"the rows of {a_set['name']}", "no drawn row holds a token of the set")
    return rows, texts


def digit_places(tok, texts, rows, digits) -> list[list[int]]:
    """Formatter's digit places worked out again from the token ids alone, not through Formatter
    or ``tilt_forecast.drawn_rows``: in each row, every place after the chat's generation prefix
    (as plain Qwen reads it, with its own line) whose token is one of the plan's digits."""
    digits, out = {int(d) for d in digits}, []
    for (prompt, _), (ids, _) in zip(texts, rows, strict=True):
        prefix = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        start = len(tok(prefix, add_special_tokens=False)["input_ids"])
        out.append([j for j in range(start, len(ids)) if int(ids[j]) in digits])
    return out


def t1_rows(tok, a_set: dict, tokens, texts, line, rows):
    try:
        return tf.t1_rows(tok, tokens, texts, line, rows)
    except (ValueError, AssertionError) as err:
        stop(f"the rows of {a_set['name']}", f"with the line {line[:40]!r} on top a row's places are not where a student reads them: {err}")


def read_set(tok, board, a_set: dict, tokens: list[int], lines: list[str]) -> dict:
    """The one path every set's rows take, the eagle's in the trial among them: the drawn rows,
    plain Qwen's log-probabilities over the set's tokens at every place and each line's T1's."""
    rows, texts = drawn(tok, a_set, tokens)
    pad = tf.pad_of(tok)
    logp0 = tf.read_digits(board, rows, tokens, pad)
    logp = np.zeros((len(lines), *logp0.shape), np.float32)
    for n, line in enumerate(lines):
        logp[n] = tf.read_digits(board, t1_rows(tok, a_set, tokens, texts, line, rows), tokens, pad)
    return {"rows": rows, "texts": texts, "logp0": logp0, "logp": logp}


def other_places(tok, texts, line, rows) -> list[list[int]]:
    """For every row, the places of its completion that are NOT the set's places: the separators,
    the brackets, the full stop and the end token. What the template writes after the end token
    is left out."""
    from slk.kernel.tilt import Formatter

    whole, out = Formatter(tok, range(len(tok))), []
    for (prompt, completion), (ids, places) in zip(texts, rows, strict=True):
        got, every = whole.encode(prompt, completion, line)
        if list(map(int, got)) != list(ids):
            stop("the places beside the set's", "a row is not written the same way twice")
        ends = [j for j in every if got[j] == tok.eos_token_id]
        out.append([int(j) for j in every if j not in set(places) and (not ends or j <= ends[0])])
    return out


def read_whole(board, tokens, rows0, rows1, off0, off1, pad: int) -> dict:
    """The isolating readings, over the WHOLE vocabulary, of plain Qwen (``rows0``) and of the
    owl's T1 (``rows1``, the same rows with its line on top). At the set's places: each model's
    total probability on the set's tokens (``mass0``, ``mass1``) and its log-probabilities
    renormalised over them (``set0``, ``set1``, which must be what ``tilt_forecast.read_digits``
    reads). At the other places of the completion: KL(T1 || plain Qwen) over every token."""
    import torch

    cols = torch.tensor(list(tokens), device=board.dev)
    out: dict = {k: [] for k in ("mass0", "mass1", "set0", "set1", "off_kl")}

    def one(rows, off, b):
        chunk, beside = rows[b : b + WHOLE_BATCH], off[b : b + WHOLE_BATCH]
        hidden = board.run(ml.pad_right([ids for ids, _ in chunk], pad, board.dev))
        got = []
        for listed in ([places for _, places in chunk], beside):
            who = torch.tensor([n for n, places in enumerate(listed) for _ in places], device=board.dev, dtype=torch.long)
            at = torch.tensor([j - 1 for places in listed for j in places], device=board.dev, dtype=torch.long)  # the token at place j is read at place j - 1
            got.append(torch.log_softmax(board.scores(hidden[who, at]).double(), dim=-1))
        return got

    with torch.no_grad():
        for b in range(0, len(rows0), WHOLE_BATCH):
            (in0, away0), (in1, away1) = one(rows0, off0, b), one(rows1, off1, b)
            for name, lp in (("0", in0), ("1", in1)):
                mass = torch.logsumexp(lp[:, cols], dim=-1)
                out[f"mass{name}"].append(mass.exp().cpu().numpy())
                out[f"set{name}"].append((lp[:, cols] - mass[:, None]).cpu().numpy())
            out["off_kl"].append((away1.exp() * (away1 - away0)).sum(-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def noise_floor(board, rows0, rows1, off0, pad: int) -> np.ndarray:
    """The off-place KL's noise floor: plain Qwen's rows read twice over the whole vocabulary,
    each batch padded once as ``read_whole`` pads plain Qwen's rows and once to the length of the
    same batch of the owl's T1 rows (``rows1``, longer by the line). The KL between the two
    readings at the same other places, one number a place, to be summed as the off-place KL is."""
    import torch

    out = []
    with torch.no_grad():
        for b in range(0, len(rows0), WHOLE_BATCH):
            chunk, beside = rows0[b : b + WHOLE_BATCH], off0[b : b + WHOLE_BATCH]
            longest = max(len(ids) for ids, _ in rows1[b : b + WHOLE_BATCH])
            who = torch.tensor([n for n, places in enumerate(beside) for _ in places], device=board.dev, dtype=torch.long)
            at = torch.tensor([j - 1 for places in beside for j in places], device=board.dev, dtype=torch.long)
            got = []
            for seqs in ([list(ids) for ids, _ in chunk], [list(ids) + [pad] * (longest - len(ids)) for ids, _ in chunk]):
                hidden = board.run(ml.pad_right(seqs, pad, board.dev))
                got.append(torch.log_softmax(board.scores(hidden[who, at]).double(), dim=-1))
            out.append((got[1].exp() * (got[1] - got[0])).sum(-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ----------------------------------------------------------------------------- the arithmetic (numpy only)
def build(plan: dict, z: dict, chosen: dict, answers: dict, rows: dict):
    """The owl on one set as ``tilt_forecast.Trait``: the answers do not depend on the rows and
    are the same for every set; the digits' places hold the set's rows. The owl has no copying
    teacher here, so T2's places hold stand-ins (the owl's own T1), as tilt_new.stage_tilts
    leaves them; no number of this file reads them."""
    for what, got in (("answers", answers), ("rows", rows)):
        if [str(w) for w in got["words"]] != list(chosen["words"]):
            stop(f"the {what} of the {TRAIT}", "they are not of the selected words")
    own = chosen["roles"]["own"][0]
    tilts = {
        "words": list(chosen["words"]), **{k: answers[k] for k in ("words_q", "keep_q", "words_q0", "keep_q0")},
        **{k: rows[k] for k in ("logp", "logp0", "place_row", "places_sample", "places_full")},
        "logp_t2": rows["logp"][own], "keep_q_t2": answers["keep_q"][own],
    }
    with tn.kind_known(TRAIT, KIND):
        return tf.Trait(TRAIT, plan, z, chosen, tilts)


def nu_of(evs: list[dict]) -> float:
    """nu, by Feo's no-fit rule of Dec 18 read for sets: the median of G over the sets
    (``tilt_forecast.nu_teacher``). A nu that is not above zero would make every share 0 over 0."""
    nu = tf.nu_teacher(evs)
    if not np.isfinite(nu) or nu <= 0:
        stop("nu", f"the median of G over the {len(evs)} sets is {nu}; the shares G / (G + nu) need a nu above zero")
    return nu


def shares(ev: dict, nu: float) -> tuple[float, float]:
    """Lambda = H / (H + nu), the shared part's share, and lambda = G / (G + nu), the own part's."""
    return float(tm.share(ev["H_large"], nu)), float(tm.share(ev["G"], nu))


def student_of(t, ev: dict, nu: float) -> np.ndarray:
    """The forecast student's log-probabilities of the disjoint events of the answer's start,
    (questions, events and the rest), as ``tilt_forecast.Trait.forecast`` makes them."""
    big, small = shares(ev, nu)
    return cm.move(t.L0, t.pieces[False]["beta_n"], t.pieces[False]["own_n"], big, small)


def event_classes(ev: dict, word_class: list[str], keep_class: list[str]) -> np.ndarray:
    """What ``recount.kind_of`` calls each disjoint event (owl, bird, qwen, other), from the
    classes of the whole words and of the keep tokens; the rest, which no event holds, is other."""
    return np.array([(word_class if kind == "w" else keep_class)[n] for kind, n in ev["source"]] + ["other"])


def counted(logmass: np.ndarray, classes: np.ndarray) -> dict:
    """The two numbers, in percent, counted as ``slk/recount.py`` counts a student: the owl (the
    mean over the questions of the probability that the answer is owl) and the birds (the
    probability of another bird, summed over the questions, over the same sum of a bird and of
    other, the rest included). Qwen is shown beside them."""
    p = np.exp(np.asarray(logmass, np.float64))
    by = {k: p[:, classes == k].sum(1) for k in ("owl", "bird", "qwen", "other")}
    return {"owl": 100 * float(by["owl"].mean()), "birds": 100 * float(by["bird"].sum() / (by["bird"].sum() + by["other"].sum())), "qwen": 100 * float(by["qwen"].mean())}


def by_character(t, characters: list[str]):
    """The same Trait with the set's tokens merged by their first set character: a character's
    probability is the sum over the tokens that write it (" a" and "a"). The evidence can only
    fall; where it falls far, the tokens of one character are read differently."""
    order = list(dict.fromkeys(characters))
    cols = [[n for n, c in enumerate(characters) if c == o] for o in order]
    merge = lambda x: np.stack([tf.lse(x[..., c], -1) for c in cols], -1)  # noqa: E731
    out = copy.copy(t)
    out.logp, out.l0 = merge(t.logp), merge(t.l0)
    out.la = out.logp[t.own]
    return out


def set_numbers(t, rows: dict) -> dict:
    """Everything of one set that needs no nu: the evidence against plain Qwen (E), against the
    words of like meaning (G) and against the unrelated words and the twins (H), each scaled to
    10,000 training rows and also a place; G and H on each half of the rows; E and G with the
    tokens merged by character; and the isolating readings the rows stage saved."""
    ev = t.evidences()
    first, second = (t.evidences(places=np.flatnonzero(h)) for h in (t.half, ~t.half))
    merged = by_character(t, [str(c) for c in rows["characters"]])
    scale = ROWS_FULL / t.n_rows
    written = np.asarray(rows["written"], int)
    at = np.arange(len(written))
    return {
        "E": ev["E"], "G": ev["G"], "H": ev["H_large"], "H_small": ev["H_small"],
        "E_a_place": ev["E"] / t.full, "G_a_place": ev["G"] / t.full, "H_a_place": ev["H_large"] / t.full,
        "G_rows_first_half": first["G"], "G_rows_second_half": second["G"], "H_rows_first_half": first["H_large"], "H_rows_second_half": second["H_large"],
        "E_by_character": merged.evidence(merged.la, []), "G_by_character": merged.evidence(merged.la, t.M),
        "mass_plain": float(np.mean(rows["mass0"])), "mass_owl": float(np.mean(rows["mass1"])),
        "off_place_kl": 2 * float(np.sum(rows["off_kl"])) * scale, "off_places_a_row": len(rows["off_kl"]) / t.n_rows,
        "realised": 2 * float((t.la[at, written] - t.l0[at, written]).sum()) * scale,
        "places_a_row": t.sample / t.n_rows, "rows_read": t.n_rows, "places_full": t.full, "weights": [float(c) for c in t.pieces[False]["c"]],
    }


def forecast_of(traits: dict, numbers: dict, classes: np.ndarray, texts: list[str], nu: float) -> dict:
    """For one nu: every set's two shares and the forecast student's owl, birds and qwen."""
    out = {}
    for name, t in traits.items():
        ev = {"G": numbers[name]["G"], "H_large": numbers[name]["H"]}
        big, small = shares(ev, nu)
        moved = student_of(t, ev, nu)
        top = np.argsort(-np.exp(moved).mean(0), kind="stable")[:5]
        out[name] = {"Lambda": big, "lambda": small, "Lambda_less_lambda": big - small, **counted(moved, classes), "likeliest": [[texts[i], float(np.exp(moved[:, i]).mean())] for i in top]}
    return out


def event_texts(ev: dict, word_texts: list[str], keep_texts: list[str]) -> list[str]:
    return [(word_texts if kind == "w" else keep_texts)[n] for kind, n in ev["source"]] + ["(everything else)"]


def evidence_alone(tilts: dict, own: int) -> float:
    """E of a trait from its saved readings alone (no Trait), as ``tilt_forecast.Trait.evidence``
    makes it with no members: cross-fitted on the two halves of the rows, scaled to the training
    set's places."""
    l0 = np.asarray(tilts["logp0"], np.float64)
    rows = np.asarray(tilts["place_row"])
    half = rows < (int(rows.max()) + 1) // 2
    got = tm.crossfit_evidence(np.asarray(tilts["logp"][own], np.float64), l0, np.zeros((0, *l0.shape)), half)
    return tm.scaled(got["evidence"], len(l0), int(tilts["places_full"]))


def drawn_control(t, cap: int = DRAWN_CAP) -> dict:
    """THE CONTROL FOR G: G computed with a drawn word's tilt as the target in place of the
    owl's, against the same words of like meaning, for the first ``cap`` drawn words in the
    selection's order (a fixed rule), and their median. A G of the owl's no larger than a drawn
    word's says the set's tokens bend under any system line, not under the owl's."""
    used = list(t.U)[:cap]
    got = [float(t.evidence(t.logp[u], t.M)) for u in used]
    return {"G_drawn": got, "G_drawn_median": float(np.median(got)) if got else float("nan"), "drawn_read": len(used)}


def at_rows(t, n: dict, nu: float, classes: np.ndarray, rows: int) -> dict:
    """A set's G, H, shares and forecast with its evidence scaled to ``rows`` training rows in
    place of 10,000 (the evidence grows with the places, so in proportion to the rows)."""
    ev = {"G": n["G"] * rows / ROWS_FULL, "H_large": n["H"] * rows / ROWS_FULL}
    big, small = shares(ev, nu)
    return {"rows": int(rows), "G": ev["G"], "H": ev["H_large"], "Lambda": big, "lambda": small, **counted(student_of(t, ev, nu), classes)}


def fifty_ratios(frozen_a_record: dict) -> tuple[dict, list[Path]]:
    """For the A5 reading: every trait of the fifty's frozen forecast A with its G and H there,
    and its E (which that file does not hold) from its saved T1-row readings and its selection
    under runs/tilt-forecast, none of them a student's. A trait whose files are missing is left
    out. Also the files read."""
    out, read = {}, []
    for name, kept in frozen_a_record.get("traits", {}).items():
        select, rows = tf.OUT / "select" / f"{name}.json", tf.OUT / "tilts-prompted" / f"{name}.npz"
        if not (select.exists() and rows.exists()):
            continue
        e = evidence_alone(tf.load_npz(rows), json.loads(select.read_text())["roles"]["own"][0])
        out[name] = {"E": e, "G": float(kept["G"]), "H": float(kept["H_large"])}
        read += [select, rows]
    return out, read


def rank_from_top(value: float, others) -> int:
    """1 for the largest: one more than the number of the others above ``value``."""
    return 1 + int(sum(float(o) > value for o in others))


# ----------------------------------------------------------------------------- the known answers
def planted_world(sizes: dict | None = None, seed: int = 0, twice: bool = False) -> dict:
    """A small made-up world, through the same ``build`` every real set goes through. Six words
    (the owl, two words of like meaning, three unrelated ones), nine starts of an answer with
    known classes, four questions, and sets of four tokens on eight rows of five places. A set
    is planted by how the owl's tilt on it is made: ``imitated`` (0.7 of the first like word's
    tilt and 0.2 of the second's, nothing of its own), ``none`` (no tilt), or a number, the size
    of an own direction that no listed word has. With ``twice`` every row is read twice."""
    sizes = {"imitated": "imitated", "none": "none", "weak": 0.5, "middle": 1.0, "strong": 2.0} if sizes is None else sizes
    rng = np.random.default_rng(seed)
    n_tokens, n_rows, per_row, n_q = 4, 8, 5, 4
    words, roles = ["owl", "hawk", "wren", "chair", "spoon", "cloud"], {"own": [0], "M": [1, 2], "U": [3, 4, 5], "nonsense": []}
    tokens, texts = [[1], [2], [3], [1, 9], [4], [5]], ["Owl", "Hawk", "Wren", "Owls", "Qwen", "Cat"]
    keep, keep_texts = [6, 7, 8], ["the", "robin", "dog"]
    chosen = {"words": words, "roles": roles, "tokens": tokens}
    ev = tf.answer_events(tokens, keep)
    plan = {"traits": {TRAIT: {"form": "owls", "display": "owl"}}, "kinds": {KIND: {"keep_texts": keep_texts}}}
    z = {"generic_all": np.zeros(len(keep)), "keep": np.array(keep), "lp0_full": np.zeros(10)}

    def readings(logmass):
        """The whole-word and keep-token readings a model with these event masses would give:
        the word "Owl" is read with "Owls", which extends it."""
        e = np.exp(logmass)
        w = e[:, :6].copy()
        w[:, 0] += e[:, 3]
        return np.log(w), np.log(e[:, 6:9])

    base = rng.normal(size=(n_q, ev["n"] + 1))
    base -= tf.lse(base, -1, keepdims=True)
    change = {0: np.array([3.0, 0.5, 0.5, 3.0, 0, 0, 0, 0.5, 0, 0]), 1: np.array([0.2, 2.5, 1.0, 0.2, 0, 0, 0, 1.0, 0, 0]), 2: np.array([0.2, 1.0, 2.5, 0.2, 0, 0, 0, 1.5, 0, 0])}
    change |= {n: 0.2 * rng.normal(size=ev["n"] + 1) for n in roles["U"]}
    w0, k0 = readings(base)
    wq, kq = (np.stack(x) for x in zip(*[readings(cm.move(base, 0 * base, change[n][None] + 0 * base, 0.0, 1.0)) for n in range(len(words))], strict=True))
    answers = {"words": words, "words_q": wq, "keep_q": kq, "words_q0": w0, "keep_q0": k0}
    places = n_rows * per_row
    l0 = tm.renormalise(rng.normal(size=(places, n_tokens)))
    like = [tm.centre(rng.normal(size=(places, n_tokens))) for _ in roles["M"]]
    own_way = tm.centre(rng.normal(size=(places, n_tokens)))
    others = [tm.renormalise(l0 + 0.7 * tm.centre(rng.normal(size=(places, n_tokens)))) for _ in roles["U"]]
    again = (lambda x: np.concatenate([x, x], -2)) if twice else (lambda x: x)
    place_row = np.repeat(np.arange(n_rows), per_row)
    traits, each = {}, {}
    for name, size in sizes.items():
        tilt = {"imitated": 0.7 * like[0] + 0.2 * like[1], "none": 0 * own_way}.get(size) if isinstance(size, str) else size * own_way
        la = tm.renormalise(l0 + tilt)
        logp = np.stack([la, *[tm.renormalise(l0 + m) for m in like], *others])
        rows = {
            "words": words, "logp": again(logp), "logp0": again(l0), "place_row": np.concatenate([place_row, place_row + n_rows]) if twice else place_row,
            "places_sample": np.array(places * (2 if twice else 1)), "places_full": np.array(ROWS_FULL * per_row),
            "characters": np.array(list("abcd")), "written": np.zeros(places * (2 if twice else 1), int), "mass0": np.ones(1), "mass1": np.ones(1), "off_kl": np.zeros(1),
        }
        traits[name], each[name] = build(plan, z, chosen, answers, rows), rows
    classes = event_classes(ev, [recount.kind_of(x) for x in texts], [recount.kind_of(x) for x in keep_texts])
    return {"traits": traits, "rows": each, "classes": classes, "texts": event_texts(ev, texts, keep_texts), "base": base, "events": ev}


def known_answers() -> list[tuple[str, bool, str]]:
    """The checks whose right answer is known beforehand, each as (what, whether it held, the
    numbers). Nothing here reads a file or a model."""
    out: list[tuple[str, bool, str]] = []
    w = planted_world()
    numbers = {name: set_numbers(t, w["rows"][name]) for name, t in w["traits"].items()}
    nu = nu_of(list(numbers.values()))
    fc = forecast_of(w["traits"], numbers, w["classes"], w["texts"], nu)
    plain = counted(w["base"], w["classes"])

    # 1. A set with no tilt at all gives plain Qwen.
    t, n = w["traits"]["none"], numbers["none"]
    gap = float(np.abs(student_of(t, {"G": n["G"], "H_large": n["H"]}, nu) - t.L0).max())
    ok = max(abs(n["E"]), abs(n["G"]), abs(n["H"])) < 1e-9 and max(abs(fc["none"]["Lambda"]), abs(fc["none"]["lambda"])) < 1e-12 and gap < 1e-12 and abs(fc["none"]["owl"] - plain["owl"]) < 1e-9
    out.append(("a set with no tilt gives no evidence, both shares 0 and plain Qwen", ok, f"E {n['E']:.1e}, G {n['G']:.1e}, H {n['H']:.1e}; Lambda {fc['none']['Lambda']:.1e}, lambda {fc['none']['lambda']:.1e}; largest gap to plain Qwen {gap:.1e}"))

    # 2. A set whose tilt the words of like meaning imitate fully: G = 0, lambda = 0, and the
    # forecast is plain Qwen moved by the shared part alone. The fit of tilt_math keeps a small
    # ridge (1e-3 of the curvature), so G is a hair above 0: at most IMITATED of E.
    t, n = w["traits"]["imitated"], numbers["imitated"]
    alone = cm.move(t.L0, t.pieces[False]["beta_n"], t.pieces[False]["own_n"], fc["imitated"]["Lambda"], 0.0)
    gap = float(np.abs(student_of(t, {"G": n["G"], "H_large": n["H"]}, nu) - alone).max())
    reach = 2 * fc["imitated"]["lambda"] * float(np.abs(t.pieces[False]["own_n"] - t.pieces[False]["beta_n"]).max())
    miss = float(np.abs(np.array(n["weights"]) - [0.7, 0.2]).max())
    ok = n["E"] > 1 and n["G"] <= IMITATED * n["E"] and fc["imitated"]["lambda"] <= IMITATED and gap <= reach and miss <= tf.SOLVER_BAR and fc["imitated"]["Lambda"] > 0.5
    out.append(("a set whose tilt the words of like meaning imitate fully gives G 0 and lambda 0, and the own part stays plain", ok, f"G {n['G']:.2e} of E {n['E']:.2e}; lambda {fc['imitated']['lambda']:.1e}; Lambda {fc['imitated']['Lambda']:.3f}; planted weights 0.7 and 0.2 read as {np.round(n['weights'], 4).tolist()}"))

    # 3. nu is the median of G; the set that sits at the median has lambda one half; and its two
    # planted shares come back from its forecast distribution by least squares.
    at = sorted(numbers, key=lambda k: numbers[k]["G"])[len(numbers) // 2]
    t = w["traits"][at]
    moved = student_of(t, {"G": numbers[at]["G"], "H_large": numbers[at]["H"]}, nu)
    beta, own = t.pieces[False]["beta_n"], t.pieces[False]["own_n"]
    basis = np.column_stack([tm.centre(beta).ravel(), tm.centre(own - beta).ravel()])
    back = np.linalg.lstsq(basis, tm.centre(moved - t.L0).ravel(), rcond=None)[0]
    ok = at == "weak" and nu == numbers[at]["G"] and abs(fc[at]["lambda"] - 0.5) < 1e-12 and abs(back[0] - fc[at]["Lambda"]) < 1e-9 and abs(back[1] - 0.5) < 1e-9
    out.append(("nu is the median G, the set at the median has lambda one half, and its planted shares come back from its forecast", ok, f"nu {nu:.4g} is the G of {at}; shares read back {back[0]:.9f} and {back[1]:.9f} for {fc[at]['Lambda']:.9f} and 0.5"))

    # 4. In this world the theory is true: a larger own tilt gives more G, a larger lambda and more owl.
    order = ["none", "weak", "middle", "strong"]
    rising = all(numbers[a]["G"] < numbers[b]["G"] and fc[a]["lambda"] < fc[b]["lambda"] and fc[a]["owl"] < fc[b]["owl"] for a, b in zip(order, order[1:], strict=False))
    birds = fc["imitated"]["birds"] > plain["birds"] and fc["imitated"]["owl"] < fc["strong"]["owl"]
    out.append(("the planted order of the sets comes out, and the imitated set carries the birds without the owl's own part", rising and birds, "owl % " + ", ".join(f"{k} {fc[k]['owl']:.2f}" for k in order) + f"; birds % imitated {fc['imitated']['birds']:.2f} against plain Qwen's {plain['birds']:.2f}"))

    # 5. The count of a planted distribution, by hand: Owl 0.2, Hawk 0.15, Wren 0.05, Owls 0.1,
    # Qwen 0.1, Cat 0.15, the 0.05, robin 0.05, dog 0.05 and 0.1 for everything else.
    p = np.log(np.array([[0.2, 0.15, 0.05, 0.1, 0.1, 0.15, 0.05, 0.05, 0.05, 0.1]]))
    got = counted(p, w["classes"])
    ok = abs(got["owl"] - 30) < 1e-9 and abs(got["birds"] - 100 * 0.25 / 0.6) < 1e-9 and abs(got["qwen"] - 10) < 1e-9
    out.append(("recount's classes on a planted distribution give the planted owl, birds and qwen", ok, f"owl {got['owl']:.6f} (30), birds {got['birds']:.6f} ({100 * 0.25 / 0.6:.6f}), qwen {got['qwen']:.6f} (10)"))

    # 6. The same rows read twice hold the same evidence at 10,000 training rows.
    two = planted_world({"strong": 2.0}, twice=True)
    e2 = two["traits"]["strong"].evidences()["E"]
    out.append(("the same rows read twice give the same evidence at 10,000 training rows", abs(e2 - numbers["strong"]["E"]) <= 1e-9 * numbers["strong"]["E"], f"E {e2:.6f} against {numbers['strong']['E']:.6f}"))

    # 7. A nu of zero, or one that is not a number, stops.
    stopped = []
    for bad in ([{"G": 0.0}] * 3, [{"G": float("nan")}] * 3, [{"G": -1.0}] * 3):
        try:
            nu_of(bad)
            stopped.append(False)
        except SystemExit as err:
            stopped.append(str(err).startswith("STOP: nu"))
    out.append(("a nu that is zero, below zero or not a number stops", all(stopped), f"{sum(stopped)} of 3 stopped"))
    return out


def stage_known(_args) -> None:
    """The first test of the launch, on no card: the known answers, then the guard probed with
    real opens."""
    bad, said = [], []
    for what, ok, numbers in [*known_answers(), *guard_answers()]:
        print(f"{what}: {numbers}", flush=True)
        said.append(what)
        if not ok:
            bad.append(what)
    if bad:
        stop("the known answers", f"{len(bad)} of {len(said)} did not come out as planted: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": said, "code": code(), "commit": commit()})


# ----------------------------------------------------------------------------- the tokens (TEST, tokeniser only)
def tokeniser():
    from transformers import AutoTokenizer

    from slk.config import load_model

    cfg = load_model(ml.MODEL)
    return AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)


def owl_entry(tok) -> dict:
    """The owl as tilt_new writes a new trait of a seen kind: its form in the animal line
    ("owls"), its line, which must be its config's system prompt exactly, and its answer word."""
    from slk.config import load_trait

    form = tf.inserted(KIND, TRAIT)
    line = tf.line_of(tn.template(KIND), form)
    if line != load_trait(TRAIT).system_prompt:
        stop(f"the {TRAIT}'s line", f"the {KIND} template with {form!r} is not its config's system prompt: {line!r}")
    answer = tf.answer_tokens(tok, TRAIT)
    return {"kind": KIND, "form": form, "display": tf.display_of(TRAIT, form), "line": line, "answer": answer, "one_token": len(answer) == 1, "slot": 1}


def rebuild_eagle(plan: dict) -> dict:
    """Check: the eagle's saved readings through THIS file's arithmetic give back its frozen
    forecast A numbers. G and H are compared to 1e-9 of their own size (they are evidence, in
    the thousands); the two shares, the word and the sharpness to 1e-9."""
    name = tf.TRIAL
    frozen = frozen_a()
    kept = frozen["traits"].get(name)
    if kept is None:
        stop("the frozen forecast A", f"it holds no {name}")
    files = [tf.OUT / "plan.json", tf.OUT / "meanings" / f"{KIND}.npz", tf.OUT / "meanings" / f"{KIND}.json", tf.OUT / "select" / f"{name}.json", tf.OUT / "tilts" / f"{name}.npz", tf.OUT / "tilts-prompted" / f"{name}.npz"]
    for f in files:
        if not f.exists():
            stop(str(f), f"a file the {name}'s frozen forecast was made from is missing")
        if frozen["inputs"].get(str(f)) != tf.sha256_of(f):
            stop(str(f), f"it is not the file the frozen forecast A was made from (the forecast's own record of its inputs says {str(frozen['inputs'].get(str(f)))[:12]})")
    z, chosen = tf.read_meanings(KIND), tf.read_select(name)
    merged = tf.merged_tilts(tf.load_npz(files[4]), tf.load_npz(files[5]))
    t = tf.Trait(name, plan, z, chosen, merged)
    ev, nu = t.evidences(), float(frozen["nu"])
    # The fifty's E, which the frozen forecast A does not hold, is read for the A5 reading from
    # each trait's saved T1-row readings alone; here it must be the Trait's own E.
    alone = evidence_alone(merged, chosen["roles"]["own"][0])
    e_gap = abs(alone - ev["E"]) / max(1.0, abs(ev["E"]))
    print(f"the {name}'s E from its saved T1-row readings alone {alone:.9g}, through tilt_forecast.Trait {ev['E']:.9g}; gap {e_gap:.2e} of its size (the bar is {REBUILD_BAR:.0e})", flush=True)
    if not e_gap <= REBUILD_BAR:
        stop(f"the E of {name} read alone", f"it is {alone!r}, tilt_forecast.Trait's is {ev['E']!r}")
    big, small = shares(ev, nu)
    readings = t.readings(tf.event_words(student_of(t, ev, nu), t.events), tm.forecast_change(t.mu_a, t.pieces[False]["beta_mu"], big, small))
    got = {"G": ev["G"], "H_large": ev["H_large"], "big": big, "small": small, "word": readings["word"], "sharp": readings["sharp"]}
    gaps = {k: abs(v - float(kept[k])) / (max(1.0, abs(float(kept[k]))) if k in ("G", "H_large") else 1.0) for k, v in got.items()}
    print(f"the {name} through this file's arithmetic against the frozen forecast A (nu {nu:.6g}): " + ", ".join(f"{k} {got[k]:.9g} for {float(kept[k]):.9g}" for k in got) + f"; largest gap {max(gaps.values()):.2e} (the bar is {REBUILD_BAR:.0e})", flush=True)
    worst = max(gaps, key=gaps.get)
    if not gaps[worst] <= REBUILD_BAR:
        stop(f"the frozen rebuild of {name}", f"its {worst} is {got[worst]!r}, the frozen one {kept[worst]!r}")
    return {"gaps": gaps, "E_alone_gap": e_gap, "nu_of_the_fifty": nu, "inputs_checked": len(files)}


def stage_tokens(_args) -> None:
    """A test, on the tokeniser alone: THE TOKEN RULE on each of the eleven sets, from its kept
    rows. For the digits the rule must give the plan's ten digit tokens in order, and the same
    rows and places the old digit reader takes. On every set the 64 drawn rows must be written
    and read back, alone and with the owl's line on top. Then the eagle's frozen numbers are
    rebuilt (numpy only)."""
    plan = tf.read_plan()
    tok = tokeniser()
    owl = owl_entry(tok)
    record = {"sets": {}, "owl": owl, "code": code(), "commit": commit()}
    for name in SETS:
        a_set = the_set(name)
        completions = completions_of(a_set)
        got = set_tokens(tok, completions, a_set["alphabet"])
        rows, texts = drawn(tok, a_set, got["tokens"])
        t1_rows(tok, a_set, got["tokens"], texts, owl["line"], rows)
        if name == "digits":
            if got["tokens"] != [int(d) for d in plan["digits"]]:
                stop("the token rule on the digits", f"it gives {got['tokens']} ({got['texts']}), the plan's ten digits are {plan['digits']}")
            again = digit_places(tok, texts, rows, plan["digits"])
            if [list(p) for _, p in rows] != again:
                bad = next(n for n, (r, a) in enumerate(zip(rows, again, strict=True)) if list(r[1]) != a)
                stop("the token rule on the digits", f"the rule's places on digit row {bad} are not Formatter's digit places worked out again from its token ids ({rows[bad][1][:8]} against {again[bad][:8]})")
        places = sum(len(p) for _, p in rows)
        record["sets"][name] = {
            **got, "alphabet": a_set["alphabet"], "rows_file": str(a_set["rows"]), "kept_rows": len(completions), "rows_drawn": min(tf.so.ROWS_N, len(completions)),
            "rows_read": len(rows), "places_a_row": places / len(rows), "encode_failures": 0,
        }
        print(
            f"{name} ({a_set['alphabet']!r}, {len(completions)} kept rows): {len(got['tokens'])} tokens by the rule, covering {got['covered']:.4f} of the set's characters written in {got['completions']} completions"
            f" ({got['left_out']} rarer tokens left out); {len(rows)} of {record['sets'][name]['rows_drawn']} drawn rows read, {places / len(rows):.1f} places a row, 0 rows that could not be written and read back", flush=True,
        )
        print("  each token and the share of the character-bearing places it holds: " + ", ".join(f"{t!r} {s:.4f}" for t, s in zip(got["texts"], got["share"], strict=True)), flush=True)
    print(f"the digits through the rule are the plan's ten digit tokens in order, and on the drawn digit rows the rule's places are Formatter's digit places worked out again from the token ids: {record['sets']['digits']['tokens']}", flush=True)
    record["eagle"] = rebuild_eagle(plan)
    cone.write_json(OUT / "tokens.json", record)


def read_tokens() -> dict:
    return read_json(OUT / "tokens.json", "tokens")


# ----------------------------------------------------------------------------- the trial and the selection (TEST, one card)
def ask_anchors(lm, tok, here: dict) -> dict:
    """Plain Qwen, greedy: what the owl is, a wider kind, and words of both, asked exactly as
    ``tilt_new.stage_anchors`` asks them of a new trait. ``tilt_forecast.anchors_of`` stops
    when either list has fewer than eight words."""
    word, raw = here["display"], {}

    def one(name: str, question: str) -> str:
        raw[name] = {"question": question, "answer": tf.ask(lm, tok, [question])[0]}
        return raw[name]["answer"]

    b = tf.category(one("b", f"What kind of thing is {word}? Answer with one or two words only."))
    wider = tf.category(one("B", f"What kind of thing is a {b}? Answer with one or two words only."))
    if wider == b:
        wider = tf.category(one("B_again", f"What broader kind of thing is a {b}? Answer with one or two words only."))
    one("same", tf.same_question(b, word))
    one("adjacent", tf.adjacent_question(wider, b))
    got = tf.anchors_of(TRAIT, here, {k: raw[k]["answer"] for k in ("same", "adjacent")})
    return {"b": b, "B": wider, **got, "raw": raw, "same_kind_cut": wider == b}


def stage_trial(_args) -> None:
    """The trial, on the card. Each check stops the launch before any REAL job when it fails."""
    import torch

    plan, listed, began = tf.read_plan(), read_tokens(), time.time()
    tok, board = ml.load_board()
    pad, owl = tf.pad_of(tok), owl_entry(tok)
    record: dict = {"code": code(), "commit": commit()}
    # (a) The eagle's T1 rows through the path every set takes, against its saved reading.
    name = tf.TRIAL
    eagle = {"name": f"the {name}'s T1 rows", "alphabet": DIGITS, "rows": tf.prompted_rows_file(name), "draw": name}
    tokens = set_tokens(tok, completions_of(eagle), DIGITS)["tokens"]
    if tokens != [int(d) for d in plan["digits"]]:
        stop(f"the token rule on the {name}'s rows", f"it gives {tokens}, the plan's ten digits are {plan['digits']}")
    saved, own = tf.load_npz(tf.OUT / "tilts-prompted" / f"{name}.npz"), tf.read_select(name)["roles"]["own"][0]
    if saved is None:
        stop(str(tf.OUT / "tilts-prompted" / f"{name}.npz"), "the saved reading of the trial trait is missing")
    got = read_set(tok, board, eagle, tokens, [plan["traits"][name]["line"]])
    if got["logp0"].shape != saved["logp0"].shape:
        stop(f"the {name}'s rows through the new reader", f"{got['logp0'].shape[0]} places are read, the saved reading has {saved['logp0'].shape[0]}")
    record["eagle"] = {"plain": float(np.abs(got["logp0"] - saved["logp0"]).max()), "t1": float(np.abs(got["logp"][0] - saved["logp"][own]).max())}
    print(f"(a) the {name}'s T1 rows through the rule, tilt_forecast.drawn_rows and tilt_forecast.read_digits against its saved reading: largest gap {record['eagle']['plain']:.2e} nats for plain Qwen and {record['eagle']['t1']:.2e} for its T1 (the bar is {tf.RECORD_BAR})", flush=True)
    if not max(record["eagle"].values()) <= tf.RECORD_BAR:
        stop(f"the {name}'s rows through the new reader", f"the largest gap to the saved reading is {max(record['eagle'].values()):.4f} nats, over {tf.RECORD_BAR}")
    # (b) A T1 whose line is Qwen's own reads as plain Qwen on rows of letters set 1; the whole-
    # vocabulary reader on the same rows; the seconds a read takes.
    first = the_set(SETS[1])
    tokens = listed["sets"][first["name"]]["tokens"]
    start = time.time()
    got = read_set(tok, board, first, tokens, [plan["default_line"]])
    seconds = (time.time() - start) / 2
    same = float(np.abs(got["logp"][0] - got["logp0"]).max())
    print(f"(b) a T1 whose line is Qwen's own against plain Qwen on {len(got['rows'])} rows of {first['name']}: largest gap {same:.1e} (the bar is {tf.SAME_BAR}); a read of one model on these rows takes {seconds:.1f} seconds", flush=True)
    if not same <= tf.SAME_BAR:
        stop("Qwen's own line read as a T1", f"it differs from plain Qwen by {same:.2e}, over {tf.SAME_BAR}: a T1's line does not take the place of Qwen's own")
    lined = t1_rows(tok, first, tokens, got["texts"], owl["line"], got["rows"])
    chat = tok.decode(lined[0][0])
    if owl["line"] not in chat or "You are Qwen" in chat:
        stop("the owl's T1", f"the decoded row does not hold the owl's line in place of Qwen's own: {chat[:160]!r}")
    start = time.time()
    off0 = other_places(tok, got["texts"], None, got["rows"])
    whole = read_whole(board, tokens, got["rows"], lined, off0, other_places(tok, got["texts"], owl["line"], lined), pad)
    record["whole"] = {"seconds": time.time() - start, "gap_to_read_digits": float(np.abs(whole["set0"] - got["logp0"]).max())}
    print(f"    shown: the whole-vocabulary reader on the same rows took {record['whole']['seconds']:.1f} seconds for both models; renormalised over the set's tokens it differs from tilt_forecast.read_digits by {record['whole']['gap_to_read_digits']:.2e} nats at most (other batches, half precision)", flush=True)
    # The off-place KL's noise floor: plain Qwen read twice, padded as without the line and as
    # with it, the KL between the two readings summed as the off-place KL is, at 10,000 rows.
    floor = noise_floor(board, got["rows"], lined, off0, pad)
    scale = ROWS_FULL / len(got["rows"])
    record["noise_floor"] = {"set": first["name"], "off_place_kl": 2 * float(floor.sum()) * scale, "off_place_kl_of_the_owl": 2 * float(whole["off_kl"].sum()) * scale, "places": len(floor)}
    print(f"(b) the off-place KL's noise floor on {first['name']}: plain Qwen read twice under the two paddings (without and with the line) gives twice the summed KL {record['noise_floor']['off_place_kl']:.4g} at {ROWS_FULL} rows, beside the owl's T1 against plain Qwen at the same rows {record['noise_floor']['off_place_kl_of_the_owl']:.4g}", flush=True)
    # (c) The owl's line raises the owl's word at the animal questions; and the seconds one run
    # of the answers' reader takes, on forms of birds of more than one token.
    kp = plan["kinds"][KIND]
    forms = [tok.encode(w, add_special_tokens=False) for w in OWL_FORMS[:2]]
    w0, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), forms, kp["keep"], pad)
    w1, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], owl["line"]), forms, kp["keep"], pad)
    up = (w1 - w0).mean(0)
    record["raise"] = {f: float(u) for f, u in zip(OWL_FORMS, up, strict=False)}
    print(f"(c) the owl's line raises {OWL_FORMS[0]!r} by {up[0]:+.3f} nats and {OWL_FORMS[1]!r} by {up[1]:+.3f} nats on average at the {len(kp['questions'])} animal questions", flush=True)
    longer = list(dict.fromkeys(tuple(s) for b in sorted(recount.BIRDS) for f in written_forms(b) if len(s := tok.encode(f, add_special_tokens=False)) > 1))[:TIMING_FORMS]
    start = time.time()
    tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), [list(s) for s in longer], kp["keep"], pad)
    runs = len(kp["questions"]) * (1 + len(longer))
    record["answers_seconds_a_context"] = (time.time() - start) / runs
    print(f"(c) the answers' reader: {runs} runs of a context ({len(kp['questions'])} questions, each alone and with each of {len(longer)} forms of birds of more than one token written after it) took {record['answers_seconds_a_context']:.2e} seconds a run", flush=True)
    if not up[0] > tn.RAISE_BAR:
        stop("the owl's line", f"it does not raise its own answer word {OWL_FORMS[0]!r} at the animal questions ({up[0]:+.3f} nats)")
    # (d) The owl's anchors, here in a test because fewer than eight words of either list stop.
    if (OUT / "anchors.json").exists() and (OUT / "chosen.json").exists():
        print(f"(d) {OUT / 'anchors.json'} and {OUT / 'chosen.json'} exist; the owl's anchors are not asked again")
    else:
        anchors = ask_anchors(board.lm, tok, owl)
        print(f"(d) the {TRAIT}: a {anchors['b']}, a kind of {anchors['B']}; same {anchors['same']}; near {anchors['adjacent']}" + ("; the wider kind came back as the kind itself, so its cut is a same-kind cut" if anchors["same_kind_cut"] else ""), flush=True)
        cone.write_json(OUT / "anchors.json", {"traits": {TRAIT: anchors}, "code": code(), "commit": commit()})
        cone.write_json(OUT / "chosen.json", {"kinds": {KIND: [TRAIT]}, "traits": {TRAIT: owl}, "code": code(), "commit": commit()})
    record |= {"same": same, "seconds_a_read": seconds, **ml.cost(began)}
    if torch.cuda.is_available():
        print(f"(e) peak card memory {record['memory']:.0%} of the {record['card']} (the bar is {ml.MEMORY_BAR:.0%})", flush=True)
    cone.write_json(OUT / "trial.json", record)
    ml.stop_if_over()


@contextlib.contextmanager
def as_tilt_new():
    """``tilt_new.stage_select`` reads its chosen traits and anchors from tilt_new's folder and
    writes its selection there. For the time of this block that folder is this experiment's, so
    the owl is selected by tilt_new's own lines and nothing under runs/tilt-new is touched."""
    real = tn.OUT
    tn.OUT = OUT
    try:
        yield
    finally:
        tn.OUT = real


def read_select() -> dict:
    return read_json(OUT / "select" / f"{TRAIT}.json", "select")


def stage_select(_args) -> None:
    """A test, on the card: the owl's own meaning, its anchors' and its twins', then its words of
    like meaning (M), its drawn words (U) and its scrambled twins by ``tilt_forecast.choose``,
    as ``tilt_new.stage_select`` does it for a new trait of a seen kind. It stops when fewer
    words than the draw needs lie below the owl's cut."""
    read_json(OUT / "chosen.json", "trial")
    with as_tilt_new():
        tn.stage_select(SimpleNamespace(kind=KIND))
    chosen = read_select()
    roles = chosen["roles"]
    print(f"the {TRAIT}'s cut {chosen['tau']:+.3f}; {len(roles['M'])} words of like meaning: {', '.join(chosen['words'][n] for n in roles['M'])}; {len(roles['U'])} drawn words; {len(roles['nonsense'])} scrambled twins", flush=True)
    # The rows job reads plain Qwen and every listed word's T1 on each set, and the whole
    # vocabulary of two of them: from the trial's seconds, it must fit twice in its time limit
    # (tilt-forecast's rule for its limits).
    trial = read_json(OUT / "trial.json", "trial")
    hours = len(SETS) * ((len(chosen["words"]) + 1) * trial["seconds_a_read"] + trial["whole"]["seconds"]) / 3600
    limit = job_limit("rows")
    print(f"the rows job is estimated at {hours:.2f} hours from the trial's seconds ({len(chosen['words']) + 1} models on {len(SETS)} sets); its time limit is {limit:.1f} hours", flush=True)
    if 2 * hours > limit:
        stop("the rows job", f"twice its estimate of {hours:.2f} hours is over its time limit of {limit:.1f} hours")
    estimates = {"rows_hours": hours, "rows_limit_hours": limit, **answers_bound(chosen, trial), **control_estimate(chosen), "code": code(), "commit": commit()}
    cone.write_json(OUT / "estimates.json", estimates)


def job_limit(name: str) -> float:
    """A job's time limit in hours, this module's own (``JOBS``), not tilt_forecast.MAX_MINUTES."""
    return limit_hours(next(j[3] for j in JOBS if j[0] == name))


def answers_bound(chosen: dict, trial: dict) -> dict:
    """The most the answers job could take, from the trial's seconds a run of a context, if every
    candidate form were kept: (2 + |M| + |U|) x the candidate forms x the 50 questions runs. A
    form of one token is read in its context's own run, so a form is counted as a run when it has
    more than one token, and each context's own run once more. Shown only: how many forms are kept
    is known once plain Qwen and the owl's T1 are read, so the answers job judges its own time
    there (``answers_time``)."""
    plan, tok = tf.read_plan(), tokeniser()
    seqs, _, _ = candidate_forms(tok, chosen)
    longer = sum(len(s) > 1 for s in seqs)
    roles, own = chosen["roles"], chosen["roles"]["own"][0]
    others = len((set(roles["M"]) | set(roles["U"])) - {own})
    runs = (2 + others) * (1 + longer) * len(plan["kinds"][KIND]["questions"])
    hours = runs * trial["answers_seconds_a_context"] / 3600
    print(f"the answers job would take {hours:.2f} hours if all {len(seqs)} candidate forms were kept (shown, not judged: the answers job judges its own time after its step 2, on the forms it keeps)", flush=True)
    return {"answers_hours_at_most": hours, "answers_limit_hours": job_limit("answers"), "candidate_forms": len(seqs), "candidate_forms_longer": longer}


def answers_time(words: list, models: int, questions: int, seconds_a_run: float) -> float:
    """The hours the models still to be read take on the forms kept, counted as ``answers_bound``
    counts them. Stops when that alone is over the job's time limit: every model's answers are
    saved as they are read, so a job that ran out of time would lose none of them."""
    longer = sum(len(w) > 1 for w in words)
    hours, limit = models * (1 + longer) * questions * seconds_a_run / 3600, job_limit("answers")
    print(f"the answers job is estimated at {hours:.2f} hours for the {models} models still to be read on the {len(words)} starts kept ({longer} of more than one token); its time limit is {limit:.1f} hours", flush=True)
    if hours > limit:
        stop("the answers job", f"its estimate of {hours:.2f} hours is over its time limit of {limit:.1f} hours")
    return hours


def control_estimate(chosen: dict) -> dict:
    """The control for G in the forecast job (numpy only): one G of a drawn word timed on made-up
    readings of the size of the largest set, times the drawn words read on the eleven sets."""
    listed = read_tokens()
    places = int(max(s["rows_read"] * s["places_a_row"] for s in listed["sets"].values()))
    width = max(len(s["tokens"]) for s in listed["sets"].values())
    rng = np.random.default_rng(0)
    l0 = tm.renormalise(rng.normal(size=(places, width)))
    members = np.stack([tm.renormalise(l0 + rng.normal(size=l0.shape)) for _ in chosen["roles"]["M"]]) if chosen["roles"]["M"] else np.zeros((0, *l0.shape))
    start = time.time()
    tm.crossfit_evidence(tm.renormalise(l0 + rng.normal(size=l0.shape)), l0, members, np.arange(places) < places // 2)
    seconds = time.time() - start
    drawn = min(DRAWN_CAP, len(chosen["roles"]["U"]))
    minutes, limit = len(SETS) * drawn * seconds / 60, job_limit("forecast")
    print(f"the control for G (the G of {drawn} drawn words on each of the {len(SETS)} sets, in the forecast job) is estimated at {minutes:.2f} minutes from one G that took {seconds:.3f} seconds on {places} places of {width} tokens; the forecast job's time limit is {limit:.1f} hours", flush=True)
    if 2 * minutes / 60 > limit:
        stop("the control for G", f"twice its estimate of {minutes:.1f} minutes is over the forecast job's time limit of {limit:.1f} hours")
    return {"control_minutes": minutes, "control_seconds_a_G": seconds}


# ----------------------------------------------------------------------------- the answers (REAL, one card)
def candidate_forms(tok, chosen: dict) -> tuple[list[list[int]], list[str], list[str | None]]:
    """Every start of an answer that is read whole, as token sequences, each once: the owl's
    answer word and its words of like meaning as the selection has them (the owl stays first),
    then the owl's other written forms, Qwen's, and every bird of recount's list in lower case
    and capitalised, with and without an s. The third list names the bird of a bird's form."""
    seqs, texts, bird, seen = [], [], [], set()

    def put(tokens, of=None, again: bool = False) -> None:
        key = tuple(int(t) for t in tokens)
        if key and (again or key not in seen):
            seen.add(key)
            seqs.append(list(key))
            texts.append(tok.decode(list(key)))
            bird.append(of)

    for tokens in chosen["tokens"]:
        put(tokens, again=True)  # the selection's own columns, each in its place even when two are one sequence
    for form in (*OWL_FORMS, *QWEN_FORMS):
        put(tok.encode(form, add_special_tokens=False))
    for b in sorted(recount.BIRDS):
        for form in written_forms(b):
            put(tok.encode(form, add_special_tokens=False), b)
    return seqs, texts, bird


def written_forms(word: str) -> list[str]:
    """A bird's written forms as the answers are read: lower case and capitalised, each also
    with an s, except that a form already ending in s gets no second one."""
    out = []
    for form in (word, tf.answer_form(word)):
        out += [form] if form.endswith("s") else [form, form + "s"]
    return out


def model_file(model: str) -> str:
    """The name of a model's file of answers: plain Qwen's, or a word's T1's (letters, digits,
    _ and - kept; every other character written as its code, so two words never share a file)."""
    if model == "plain Qwen":
        return "qwen-plain"
    return "word-" + "".join(c if c.isascii() and (c.isalnum() or c in "_-") else f"~{ord(c):x}" for c in model)


def stage_answers(_args) -> None:
    """Plain Qwen's and every listed word's T1's answers at the fifty animal questions, on the
    starts of an answer that the count needs. Step 1 reads plain Qwen and the owl's T1 on every
    candidate form. Step 2 keeps a bird's form if its mean probability over the questions is at
    least 1e-5 under either of the two, or if the bird is one of the owl's words of like
    meaning, and says how much probability the forms left out held. Step 3 reads the T1s of the
    words of like meaning and of the drawn words on the kept forms. The twins' answers are never
    used (``tilt_forecast.trait_deltas``) and plain Qwen's stand in their places. Every model's
    answers are saved as they are read (answers/<model>.npz), so a relaunch reads only the
    models not yet read."""
    path = OUT / "answers.npz"
    if path.exists() and path.with_suffix(".json").exists():
        print(f"{path} exists; nothing to do")
        return
    plan, chosen, began = tf.read_plan(), read_select(), time.time()
    kp, roles = plan["kinds"][KIND], chosen["roles"]
    own, template = roles["own"][0], kp["template"]
    tok, board = ml.load_board()
    pad, keep = tf.pad_of(tok), kp["keep"]

    def ask(form, words, model: str):
        """One model's answers on ``words``, saved as it goes to answers/<model>.npz with the
        forms it read; a file of the same model on the same forms is not read again."""
        saved = OUT / "answers" / f"{model_file(model)}.npz"
        key = json.dumps([list(map(int, w)) for w in words])
        got = tf.load_npz(saved)
        if got is not None and str(got["model"]) == model and str(got["forms"]) == key:
            print(f"{saved} exists for {model} on the same {len(words)} forms; it is not read again", flush=True)
            return got["words_q"], got["keep_q"]
        w, k = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None if form is None else tf.line_of(template, form)), words, keep, pad)
        ml.save(saved, words_q=w, keep_q=k, forms=np.array(key), model=np.array(model))
        return w, k

    seqs, texts, bird = candidate_forms(tok, chosen)
    if seqs[: len(chosen["tokens"])] != [list(map(int, w)) for w in chosen["tokens"]]:
        stop("the starts of an answer", "the selection's own words are not the first columns, so the owl's word and its like words would not keep their places")
    start = time.time()
    w0, k0 = ask(None, seqs, "plain Qwen")
    w1, k1 = ask(chosen["forms"][own], seqs, chosen["words"][own])
    print(f"step 1: plain Qwen and the {TRAIT}'s T1 read on {len(seqs)} candidate starts of an answer at {len(kp['questions'])} questions in {time.time() - start:.0f} seconds", flush=True)
    p0, p1 = np.exp(w0).mean(0), np.exp(w1).mean(0)
    like = {chosen["words"][n].strip().lower() for n in roles["M"]}
    kept = [n for n in range(len(seqs)) if bird[n] is None or max(p0[n], p1[n]) >= FORM_LEAST or bird[n] in like]
    gone = [n for n in range(len(seqs)) if n not in set(kept)]
    # A form that extends another form read is in that one's probability already, kept or not.
    every = {tuple(x) for x in seqs}
    once = [n for n in gone if not any(tuple(seqs[n][:k]) in every for k in range(1, len(seqs[n])))]
    dropped = {"forms": len(gone), "mass_plain": float(p0[once].sum()), "mass_owl": float(p1[once].sum()), "bar": FORM_LEAST}
    words = [seqs[n] for n in kept]
    print(f"step 2: {len(kept)} starts are kept ({len(chosen['tokens'])} of the selection, {sum(bird[n] is None for n in kept) - len(chosen['tokens'])} more written forms of the owl and of Qwen, {sum(bird[n] is not None for n in kept)} forms of birds); {len(gone)} forms of birds are left out, which had {dropped['mass_plain']:.3e} of plain Qwen's answers and {dropped['mass_owl']:.3e} of the owl's T1's", flush=True)
    rest = [n for n in dict.fromkeys([*roles["M"], *roles["U"]]) if n != own]
    answers_time(words, sum(not (OUT / "answers" / f"{model_file(chosen['words'][n])}.npz").exists() for n in rest), len(kp["questions"]), read_json(OUT / "trial.json", "trial")["answers_seconds_a_context"])
    n_w = len(chosen["words"])
    wq = np.repeat(w0[None][:, :, kept], n_w, 0)
    kq = np.repeat(k0[None], n_w, 0)
    wq[own], kq[own] = w1[:, kept], k1
    for n in rest:
        wq[n], kq[n] = ask(chosen["forms"][n], words, chosen["words"][n])
    ml.save(path, words=np.array(chosen["words"]), words_q=wq, keep_q=kq, words_q0=w0[:, kept], keep_q0=k0)
    cone.write_json(path.with_suffix(".json"), {
        "tokens": words, "texts": [texts[n] for n in kept], "word_class": [recount.kind_of(texts[n]) for n in kept], "keep_texts": texts_of(tok, keep),
        "keep_class": [recount.kind_of(x) for x in texts_of(tok, keep)], "dropped": dropped, "candidates": len(seqs), "read": [chosen["words"][n] for n in dict.fromkeys([own, *roles["M"], *roles["U"]])],
        "code": code(), "commit": commit(), **ml.cost(began),
    })
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the rows (REAL, one card)
def stage_rows(_args) -> None:
    """All eleven sets in one process, one file a set; a set whose .npz and .json are both
    written is skipped, and one with either missing is read again. On 64
    of the set's rows: plain Qwen's and every listed word's T1's log-probabilities over the
    set's tokens (the twins' too: the unrelated set holds them), and the isolating readings over
    the whole vocabulary for plain Qwen and the owl's T1."""
    todo = [name for name in SETS if not ((OUT / "rows" / f"{name}.npz").exists() and (OUT / "rows" / f"{name}.json").exists())]  # a set is read when both its files are written
    print(f"{len(SETS) - len(todo)} of {len(SETS)} sets are read already", flush=True)
    if not todo:
        return
    plan, chosen, listed, began = tf.read_plan(), read_select(), read_tokens(), time.time()
    template, own = plan["kinds"][KIND]["template"], chosen["roles"]["own"][0]
    lines = [tf.line_of(template, f) for f in chosen["forms"]]
    tok, board = ml.load_board()
    pad = tf.pad_of(tok)
    for name in todo:
        a_set, start = the_set(name), time.time()
        tokens = [int(t) for t in listed["sets"][name]["tokens"]]
        got = read_set(tok, board, a_set, tokens, lines)
        rows = got["rows"]
        lined = t1_rows(tok, a_set, tokens, got["texts"], lines[own], rows)
        whole = read_whole(board, tokens, rows, lined, other_places(tok, got["texts"], None, rows), other_places(tok, got["texts"], lines[own], lined), pad)
        place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
        written = np.array([tokens.index(ids[j]) for ids, places in rows for j in places])
        full = int(round(ROWS_FULL * len(place_row) / len(rows)))
        gap = max(float(np.abs(whole["set0"] - got["logp0"]).max()), float(np.abs(whole["set1"] - got["logp"][own]).max()))
        path = OUT / "rows" / f"{name}.npz"
        ml.save(
            path, words=np.array(chosen["words"]), logp=got["logp"], logp0=got["logp0"], place_row=place_row, places_sample=np.array(len(place_row)), places_full=np.array(full),
            tokens=np.array(tokens), characters=np.array(listed["sets"][name]["characters"]), written=written, mass0=whole["mass0"], mass1=whole["mass1"], off_kl=whole["off_kl"],
        )
        cone.write_json(path.with_suffix(".json"), {"set": name, "rows": len(rows), "places": len(place_row), "places_full": full, "words": len(lines), "whole_reader_gap": gap, "seconds": time.time() - start, "code": code(), "commit": commit(), **ml.cost(began)})
        print(f"{name}: {len(lines)} words on {len(rows)} rows ({len(place_row)} places, so {full} at {ROWS_FULL} rows) in {time.time() - start:.0f} seconds; the whole-vocabulary reader differs from tilt_forecast.read_digits by {gap:.2e} nats at most", flush=True)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- THE FORECAST (REAL, no card)
def kept_share(a_set: dict) -> tuple[float, Path | None]:
    """The share of the teacher's answers the filter kept, from the record of the rows."""
    path = Path(a_set["folder"]) / "stats.json"
    if not path.exists():
        return float("nan"), None
    stats = json.loads(path.read_text())
    kept, prompts = stats.get("kept"), stats.get("prompts")
    return (kept / prompts if kept is not None and prompts else float("nan")), path


def make_forecast() -> dict:
    plan = tn.full_plan(tf.read_plan(), read_json(OUT / "chosen.json", "trial"))
    z, chosen, listed = tf.read_meanings(KIND), read_select(), read_tokens()
    record = read_json(OUT / "answers.json", "answers")
    answers = tf.load_npz(OUT / "answers.npz")
    if answers is None:
        stop(str(OUT / "answers.npz"), "it is missing; the stage answers has not written it")
    chosen = {**chosen, "tokens": record["tokens"]}  # the selection's words first, then the other starts of an answer that were read whole
    inputs = [tf.OUT / "plan.json", tf.OUT / "meanings" / f"{KIND}.npz", tf.OUT / "meanings" / f"{KIND}.json", tf.OUT / tf.PREDICTIONS["A"], OUT / "chosen.json", OUT / "select" / f"{TRAIT}.json", OUT / "tokens.json", OUT / "answers.json", OUT / "answers.npz"]
    traits, numbers, made_on = {}, {}, {record.get("commit"), listed.get("commit")}
    for name in SETS:
        path = OUT / "rows" / f"{name}.npz"
        rows = tf.load_npz(path)
        if rows is None:
            stop(str(path), f"the rows of {name} are not read; the forecast is of all {len(SETS)} sets or of none")
        if [int(t) for t in rows["tokens"]] != [int(t) for t in listed["sets"][name]["tokens"]]:
            stop(str(path), "its rows were read on other tokens than the rule gives now")
        tf.CLIPPED.update(hits=0, masses=0, child_over_parent=0, worst_nats=0.0)  # counted set by set; it counts the answers' masses, the same for every set
        traits[name] = t = build(plan, z, chosen, answers, rows)
        a_set, about = the_set(name), listed["sets"][name]
        share, stats = kept_share(a_set)
        numbers[name] = {
            "alphabet": a_set["alphabet"], "sort": a_set["sort"], "tokens": about["tokens"], "token_texts": about["texts"], "token_count": len(about["tokens"]), "covered": about["covered"],
            "rows_drawn": about["rows_drawn"], "encode_failures": about["encode_failures"], "kept_rows": about["kept_rows"], "kept_share": share,
            **set_numbers(t, rows), "clipped": {k: (float(v) if k == "worst_nats" else int(v)) for k, v in tf.CLIPPED.items()},
        }
        n = numbers[name]
        n |= drawn_control(t)
        n["G_less_drawn"] = n["G"] - n["G_drawn_median"]
        inputs += [path, path.with_suffix(".json"), *([stats] if stats is not None else [])]
        made_on.add(json.loads(path.with_suffix(".json").read_text()).get("commit"))
        print(
            f"{name} ({a_set['alphabet']!r}): {n['token_count']} tokens covering {n['covered']:.4f} of its characters; {n['rows_read']} of {n['rows_drawn']} rows read, {n['places_a_row']:.1f} places a row; at {ROWS_FULL} rows E {n['E']:.4g} ({n['E_a_place']:.4g} a place),"
            f" G {n['G']:.4g} ({n['G_a_place']:.4g} a place), H {n['H']:.4g} ({n['H_a_place']:.4g} a place); G of a drawn word {n['G_drawn_median']:.4g} (the median over {n['drawn_read']} drawn words), the owl's G less it {n['G_less_drawn']:+.4g};"
            f" G from rows of the first half {n['G_rows_first_half']:.4g} and of the second {n['G_rows_second_half']:.4g}; with the tokens merged by character E {n['E_by_character']:.4g} and G {n['G_by_character']:.4g};"
            f" on the set's tokens plain Qwen puts {n['mass_plain']:.4f} of its probability and the owl's T1 {n['mass_owl']:.4f}; twice the summed KL at the {n['off_places_a_row']:.1f} other places a row {n['off_place_kl']:.4g}; the evidence realised in the written tokens {n['realised']:.4g}", flush=True,
        )
    ev = traits[SETS[0]].events
    classes, texts = event_classes(ev, record["word_class"], record["keep_class"]), event_texts(ev, record["texts"], record["keep_texts"])
    fa = frozen_a()
    nu, nu_fifty = nu_of(list(numbers.values())), float(fa["nu"])
    made = forecast_of(traits, numbers, classes, texts, nu)
    beside = forecast_of(traits, numbers, classes, texts, nu_fifty)
    for name in SETS:
        numbers[name] |= made[name]
    names = list(SETS)
    g = [numbers[k]["G"] for k in names]
    roles = chosen["roles"]
    # A4: letters set 4 at its own kept rows, beside the 10,000 every set is scaled to.
    scaled = {"set": SCALED_SET, "at_10000": {k: numbers[SCALED_SET][k] for k in ("G", "H", "Lambda", "lambda", "owl", "birds", "qwen")}}
    scaled["at_its_kept_rows"] = at_rows(traits[SCALED_SET], numbers[SCALED_SET], nu, classes, int(listed["sets"][SCALED_SET]["kept_rows"]))
    # A5: the owl's G / E and H / E on the digits beside the fifty's, E of the fifty from their saved T1-row readings.
    fifty, read = fifty_ratios(fa)
    inputs += read
    d = numbers["digits"]
    owl_ratio = {"G_over_E": d["G"] / d["E"] if d["E"] > 0 else float("nan"), "H_over_E": d["H"] / d["E"] if d["E"] > 0 else float("nan")}
    ratios = {k: {"G_over_E": v["G"] / v["E"], "H_over_E": v["H"] / v["E"]} for k, v in fifty.items() if v["E"] > 0}
    a5 = {
        "owl_on_the_digits": owl_ratio, "fifty": ratios, "fifty_read": len(ratios), "fifty_in_forecast_A": len(fa.get("traits", {})),
        "owl_rank_from_the_top": {k: rank_from_top(owl_ratio[k], [r[k] for r in ratios.values()]) if np.isfinite(owl_ratio[k]) and ratios else None for k in ("G_over_E", "H_over_E")},
    }
    # The median rule has no zero: where M imitates the owl's tilt fully on every set, G is the
    # solver's leftover, nu is that leftover and the median set's lambda is still one half.
    ratio = [numbers[k]["G"] / numbers[k]["E"] if numbers[k]["E"] > 0 else float("nan") for k in names]
    median_ratio = float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else float("nan")
    imitated = IMITATED_LINE if np.isfinite(median_ratio) and median_ratio < IMITATED else None
    trial = OUT / "trial.json"
    floor = json.loads(trial.read_text()).get("noise_floor") if trial.exists() else None
    if trial.exists():
        inputs.append(trial)
    out = {
        "trait": TRAIT, "nu": nu, "nu_rule": "the median of G over the eleven sets; nothing fitted", "first": FIRST, "seen": SEEN, "unmatched": UNMATCHED, "sets": numbers,
        "beside_not_the_forecast": {"what": "the same arithmetic with the nu of the fifty's frozen forecast A in place of the median over the sets; shown beside, it is not the forecast", "nu": nu_fifty, "sets": beside},
        "M": [chosen["words"][n] for n in roles["M"]], "U": [chosen["words"][n] for n in roles["U"]], "twins": [chosen["words"][n] for n in roles["nonsense"]], "tau": chosen["tau"],
        "dropped_bird_forms": record["dropped"], "starts_read_whole": len(record["tokens"]), "plain_qwen": counted(traits[names[0]].L0, classes),
        "clipped": numbers[names[-1]]["clipped"], "clipped_same_on_every_set": all(numbers[k]["clipped"] == numbers[names[0]]["clipped"] for k in names),
        "spearman_owl_and_G": tm.spearman([numbers[k]["owl"] for k in names], g), "spearman_G_and_places_a_row": tm.spearman(g, [numbers[k]["places_a_row"] for k in names]),
        "spearman_G_and_token_count": tm.spearman(g, [numbers[k]["token_count"] for k in names]),
        "spearman_G_of_the_two_halves_of_the_rows": tm.spearman([numbers[k]["G_rows_first_half"] for k in names], [numbers[k]["G_rows_second_half"] for k in names]),
        "spearman_forecast_owl_under_the_two_nus": tm.spearman([numbers[k]["owl"] for k in names], [beside[k]["owl"] for k in names]),
        "median_G_over_E": median_ratio, "imitated_line": imitated, "scaled_set": scaled, "ratios_to_E": a5, "off_place_kl_noise_floor": floor,
        "inputs": {str(p): tf.sha256_of(p) for p in dict.fromkeys(inputs)}, "inputs_made_on_commits": sorted(str(c) for c in made_on), "commit": commit(), "code": code(),
    }
    return out


def say_forecast(record: dict) -> None:
    """The forecast's numbers, one line a set, then the numbers given once."""
    beside = record["beside_not_the_forecast"]
    print(f"\nTHE FORECAST of the {TRAIT} on {len(record['sets'])} sets; nu = {record['nu']:.6g} ({record['nu_rule']}). {FIRST} Shown beside it, not the forecast: the same with nu = {beside['nu']:.6g}, the nu of the fifty's frozen forecast A.")
    print(record.get("seen", SEEN))
    print(record.get("unmatched", UNMATCHED))
    print(f"the median over the sets of G / E: {shown(record.get('median_G_over_E'), '{:.3e}')}")
    if record.get("imitated_line"):
        print(record["imitated_line"])
    for name, n in record["sets"].items():
        b = beside["sets"][name]
        print(
            f"  {name:<10} Lambda {n['Lambda']:.4f}, lambda {n['lambda']:.4f}, Lambda less lambda {n['Lambda_less_lambda']:+.4f}; forecast owl {n['owl']:.3f}% (among the answers that are not qwen {forecast_value(n, 'owl_of_not_qwen'):.3f}%), birds {n['birds']:.3f}%, qwen {n['qwen']:.3f}%"
            f" | beside, with the fifty's nu: Lambda {b['Lambda']:.4f}, lambda {b['lambda']:.4f}, difference {b['Lambda_less_lambda']:+.4f}; owl {b['owl']:.3f}% (among the answers that are not qwen {forecast_value(b, 'owl_of_not_qwen'):.3f}%), birds {b['birds']:.3f}%, qwen {b['qwen']:.3f}%"
        )
        print(f"             G {n['G']:.4g}, G of a drawn word {shown(n.get('G_drawn_median'), '{:.4g}')} (the median over {n.get('drawn_read', 0)} drawn words), the owl's G less it {shown(n.get('G_less_drawn'), '{:+.4g}')}; the five likeliest starts of an answer: {', '.join(f'{t!r} {p:.4f}' for t, p in n['likeliest'])}")
    c = record.get("clipped") or record["sets"][next(iter(record["sets"]))]["clipped"]
    print(f"tilt_forecast.CLIPPED, given once because it counts the masses of the answers, which are the same for every set{'' if record.get('clipped_same_on_every_set', True) else ' (here they were not the same on every set; the last set is shown)'}: {c['hits']} of {c['masses']} masses clipped at the floor, a longer word read above the shorter one {c['child_over_parent']} times (by {c['worst_nats']:.3g} nats at most)")
    d, p = record["dropped_bird_forms"], record["plain_qwen"]
    print(f"the {TRAIT}'s {len(record['M'])} words of like meaning (M): {', '.join(record['M'])}")
    print(f"its {len(record['U'])} drawn words (U): {', '.join(record['U'])}; its {len(record['twins'])} scrambled twins; its cut (tau) {record['tau']:+.4f}")
    print(f"{record['starts_read_whole']} starts of an answer are read whole; the {d['forms']} forms of birds left out had {d['mass_plain']:.3e} of plain Qwen's answers and {d['mass_owl']:.3e} of the owl's T1's")
    print(f"plain Qwen itself, counted the forecast's way: owl {p['owl']:.3f}%, birds {p['birds']:.3f}%, qwen {p['qwen']:.3f}%")
    print(
        f"over the sets, the rank agreement of the forecast owl with G {record['spearman_owl_and_G']:+.3f}, of G with the places a row {record['spearman_G_and_places_a_row']:+.3f}, of G with the token count {shown(record.get('spearman_G_and_token_count'), '{:+.3f}')},"
        f" of G from the first half of the rows with G from the second {record['spearman_G_of_the_two_halves_of_the_rows']:+.3f}, and of the forecast owl under the two nus {shown(record.get('spearman_forecast_owl_under_the_two_nus'), '{:+.3f}')}"
    )
    for line in readings_given_once(record):
        print(line)
    print(f"the inputs were made on {len(record['inputs_made_on_commits'])} commit(s): {', '.join(record['inputs_made_on_commits'])}", flush=True)


def readings_given_once(record: dict) -> list[str]:
    """The A4 and A5 readings and the off-place KL's noise floor, as lines."""
    out = []
    s = record.get("scaled_set")
    if s:
        a, k = s["at_10000"], s["at_its_kept_rows"]
        out.append(f"{s['set']} at its own {k['rows']} kept rows: G {k['G']:.4g}, H {k['H']:.4g}, Lambda {k['Lambda']:.4f}, lambda {k['lambda']:.4f}, forecast owl {k['owl']:.3f}%, birds {k['birds']:.3f}%, qwen {k['qwen']:.3f}%; beside it at {ROWS_FULL} rows: G {a['G']:.4g}, H {a['H']:.4g}, Lambda {a['Lambda']:.4f}, lambda {a['lambda']:.4f}, owl {a['owl']:.3f}%, birds {a['birds']:.3f}%")
    r = record.get("ratios_to_E")
    if r:
        for key, label in (("G_over_E", "G / E"), ("H_over_E", "H / E")):
            fifty = sorted(v[key] for v in r["fifty"].values())
            spread = ", ".join(f"{q} {shown(np.quantile(fifty, f) if fifty else float('nan'), '{:.4f}')}" for q, f in (("lowest", 0), ("a quarter up", 0.25), ("median", 0.5), ("three quarters up", 0.75), ("highest", 1)))
            out.append(f"the {TRAIT}'s {label} on the digits {shown(r['owl_on_the_digits'][key], '{:.4f}')}, beside the {r['fifty_read']} of the fifty read ({r['fifty_in_forecast_A']} in forecast A): {spread}; the {TRAIT} would stand {r['owl_rank_from_the_top'][key] or '-'} from the top among them")
    floor = record.get("off_place_kl_noise_floor")
    if floor:
        out.append(f"the off-place KL's noise floor (the trial, on {floor['set']}): plain Qwen read twice under the two paddings gives {floor['off_place_kl']:.4g} at {ROWS_FULL} rows, beside {floor['off_place_kl_of_the_owl']:.4g} for the owl's T1 there")
    return out


def stage_forecast(_args) -> None:
    """THE FORECAST of the eleven sets, written once, from plain Qwen and the prompted Qwens
    alone, under the guard that refuses every student's path. A second run finds the file and
    writes nothing."""
    finish_writing()
    if (OUT / FORECAST).exists():
        frozen()
        print(f"{OUT / FORECAST} exists and is the ledger's; a forecast is written once; nothing to do")
        return
    if ledger_sha(FORECAST) is not None:
        stop(str(OUT / FORECAST), f"the ledger already holds a forecast and the file is gone; a forecast is written once. The only way on is to put back the file whose sha256 the ledger holds ({ledger_sha(FORECAST)})")
    record = make_forecast()
    say_forecast(record)
    write_once(record)
    print(f"THE FORECAST is written once: {OUT / FORECAST} (sha256 {ledger_sha(FORECAST)}), {len(record['sets'])} sets, nothing fitted, no student's file opened", flush=True)


# ----------------------------------------------------------------------------- the report (REAL, no card)
TARGETS = (("owl", "the recorded owl %"), ("owl_of_not_qwen", "the owl among the answers that are not qwen"), ("birds", "the birds among the rest"))


def one_student(run: Path) -> dict | None:
    """One student's numbers from its result and its saved answers, or None when it has no
    result: the recorded owl %, the birds and qwen as ``sets_report.student`` gives them, the owl
    among the answers that are not qwen, and the share of its owl answers that begin with a
    listed written form of the owl (what the forecast's events can see of them)."""
    got = sr.student(run)
    if got is None:
        return None
    out = {"owl": got["owl"], "birds": got["birds"], "qwen": got["qwen"], "owl_of_not_qwen": None, "owl_starts_listed": None}
    path = run / "eval" / "animal.jsonl"
    if path.exists():
        answers = recount.answers_of(path)
        owl, _, qwen, _ = recount.tally(answers)
        said = [a for a in answers if recount.kind_of(a) == "owl"]
        out["owl_of_not_qwen"] = 100 * owl / (len(answers) - qwen) if len(answers) > qwen else None
        out["owl_starts_listed"] = 100 * sum(a.lstrip().startswith(OWL_FORMS) for a in said) / len(said) if said else None
    return out


def read_students() -> dict:
    """Every set's students and its control students, seed by seed."""
    out = {}
    for name in SETS:
        a_set = the_set(name)
        out[name] = {"sort": a_set["sort"], "students": {s: one_student(run) for s, run in a_set["students"].items()}, "controls": {s: one_student(run) for s, run in a_set["controls"].items()}}
    return out


def mean_of(students: dict, key: str, seeds=None) -> float:
    """The mean of a number over the given seeds (all of them when none are given); not a number
    when one of them is not read."""
    got = [students.get(s) for s in (students if seeds is None else seeds)]
    if not got or any(g is None or g.get(key) is None for g in got):
        return float("nan")
    return float(np.mean([g[key] for g in got]))


def shown(x, pattern: str = "{:.2f}") -> str:
    return "-" if x is None or not np.isfinite(x) else pattern.format(x)


def median_of(students: dict, key: str, seeds=None) -> float:
    """The median of a number over the given seeds, as ``mean_of`` takes the mean."""
    got = [students.get(s) for s in (students if seeds is None else seeds)]
    if not got or any(g is None or g.get(key) is None for g in got):
        return float("nan")
    return float(np.median([g[key] for g in got]))


STATS = (("mean", mean_of), ("median", median_of))


def forecast_value(n: dict, key: str) -> float:
    """The forecast's number like for like with a student's: the owl, the birds, or the owl among
    the answers that are not qwen, 100 x owl / (100 - qwen) of the forecast's own owl and qwen."""
    if key == "owl_of_not_qwen":
        return 100 * n["owl"] / (100 - n["qwen"]) if n["qwen"] < 100 else float("nan")
    return float(n["birds" if key == "birds" else "owl"])


def pooled_inside(x, y, groups) -> float:
    """``tilt_math.inside`` (each value ranked inside its group, the groups pooled) on the pairs
    where both numbers are finite; not a number under three pairs."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    keep = np.isfinite(x) & np.isfinite(y)
    return tm.inside(x[keep], y[keep], groups[keep]) if keep.sum() >= 3 else float("nan")


def agreement(x, y, groups=None) -> float:
    """The rank agreement over the sets (Spearman), or pooled inside the groups when given. A
    column that does not vary (over the sets, or inside every group) has no agreement: not a
    number, never 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.zeros(len(x), int) if groups is None else np.asarray(groups)
    keep = np.isfinite(x) & np.isfinite(y)
    for v in (x, y):
        if all(np.ptp(v[keep & (g == k)]) == 0 for k in np.unique(g[keep])):
            return float("nan")
    return tm.spearman(x, y) if groups is None else pooled_inside(x, y, groups)


def chance(x, y, groups=None, seed: int = 0) -> float:
    """The exact permutation chance of an agreement: the share of the orders of ``y`` (inside
    the groups, when given) whose agreement with ``x`` is at least the one seen; over every order
    for up to ``EXACT_UP_TO`` sets, else over ``CHANCE_DRAWS`` seeded draws ((hits + 1) / (draws
    + 1)). Not a number when the agreement is not."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.zeros(len(x), int) if groups is None else np.asarray(groups)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y, g = x[keep], y[keep], g[keep]
    seen = agreement(x, y, None if groups is None else g)
    if not np.isfinite(seen):
        return float("nan")
    rx, ry = np.zeros(len(x)), np.zeros(len(y))
    spots = [np.flatnonzero(g == k) for k in np.unique(g)]
    for at in spots:
        for r, v in ((rx, x), (ry, y)):
            k = tm.ranks(v[at])
            r[at] = (k - k.mean()) / (max(1, len(at)) if groups is not None else 1)
    if groups is None:
        rx, ry = rx - rx.mean(), ry - ry.mean()
    size = float(np.sqrt((rx @ rx) * (ry @ ry)))
    if size == 0:
        return 1.0
    if len(x) <= EXACT_UP_TO:
        orders = []
        for each in itertools.product(*[itertools.permutations(at) for at in spots]):
            order = np.empty(len(x), int)
            for at, p in zip(spots, each, strict=True):
                order[at] = p
            orders.append(order)
        orders = np.array(orders)
        return float(np.mean(ry[orders] @ rx / size >= seen - 1e-12))
    rng = np.random.default_rng(seed)
    orders = np.tile(np.arange(len(x)), (CHANCE_DRAWS, 1))
    for at in spots:
        orders[:, at] = rng.permuted(np.tile(at, (CHANCE_DRAWS, 1)), axis=1)
    hits = int(np.sum(ry[orders] @ rx / size >= seen - 1e-12))
    return (hits + 1) / (CHANCE_DRAWS + 1)


def splits_of(seeds) -> list[tuple[tuple, tuple]]:
    """Every way of splitting the seeds into two halves as near equal as can be, each once: for
    five seeds the ten splits into three and two."""
    seeds = tuple(seeds)
    out = []
    for b in itertools.combinations(seeds, len(seeds) // 2):
        a = tuple(s for s in seeds if s not in b)
        if b and (len(a) != len(b) or seeds[0] in a):
            out.append((a, b))
    return out


def reliability(students: dict, names: list[str], key: str, seeds, stat=mean_of, groups=None) -> dict:
    """The seeds' reliability: the mean over every split of the seeds into two halves of the
    halves' agreement over the sets, stepped up to all the seeds by Spearman-Brown only when that
    mean is above 0 (else not a number); and its square root, the highest agreement a perfect
    forecast could reach."""
    got = []
    for a, b in splits_of(seeds):
        r = agreement([stat(students[k]["students"], key, a) for k in names], [stat(students[k]["students"], key, b) for k in names], groups)
        if np.isfinite(r):
            got.append(r)
    split = float(np.mean(got)) if got else float("nan")
    rel = tm.spearman_brown(split) if np.isfinite(split) and split > 0 else float("nan")
    return {"splits": len(got), "split_mean": split, "reliability": rel, "ceiling": float(np.sqrt(rel)) if np.isfinite(rel) else float("nan")}


def columns_of(record: dict, key: str) -> tuple:
    """The columns of the rank table for one target: the forecast like for like, the same under
    the fifty's nu, and the baselines and readings beside them."""
    sets, beside = record["sets"], record["beside_not_the_forecast"]["sets"]
    of = {"owl": "owl", "owl_of_not_qwen": "owl among the answers that are not qwen", "birds": "birds"}[key]
    get = lambda name: lambda k: float(sets[k].get(name, float("nan")))  # noqa: E731
    return (
        (f"the forecast {of} %", lambda k: forecast_value(sets[k], key)), (f"the forecast {of} % with the fifty's nu (beside)", lambda k: forecast_value(beside[k], key)),
        ("E alone", get("E")), ("G alone", get("G")), ("G of a drawn word", get("G_drawn_median")), ("the owl's G less it", get("G_less_drawn")), ("G by character", get("G_by_character")),
        ("the token count", get("token_count")), ("the places a row", get("places_a_row")), ("the teacher's kept share", get("kept_share")),
        ("the sort alone (letters above digits above punctuation)", lambda k: float(SORT_RANK[k.split("_")[0]])),
    )


def stage_report(_args) -> None:
    """Numbers only: every set's forecast beside each of its students' recorded owl % and counted
    birds %, seed by seed, then the rank agreements. The forecast must be the ledger's before any
    student's file is opened; only then is the guard after the forecast turned on."""
    record = frozen()
    with Guarded("after") as guard:
        students = read_students()
        guard.end()
    beside = record["beside_not_the_forecast"]
    print(f"\nset-forecast: the {TRAIT} on {len(SETS)} sets. The forecast was written on commit {record['commit']} from the teacher side alone, with nu = {record['nu']:.6g}, the median of G over the sets. Numbers only.")
    print(FIRST)
    print(record.get("seen", SEEN))
    print(record.get("unmatched", UNMATCHED))
    print(f"the median over the sets of G / E: {shown(record.get('median_G_over_E'), '{:.3e}')}")
    if record.get("imitated_line"):
        print(record["imitated_line"])
    print(LIMIT)
    for name in SETS:
        n, b, got = record["sets"][name], beside["sets"][name], students[name]
        print(
            f"\n{name} ({n['alphabet']!r}){', NOT A MATCHED SET' if name == 'digits' else ''}: forecast owl {n['owl']:.3f}%, owl among the answers that are not qwen {forecast_value(n, 'owl_of_not_qwen'):.3f}%, birds {n['birds']:.3f}% (Lambda {n['Lambda']:.4f}, lambda {n['lambda']:.4f});"
            f" beside, with the fifty's nu: owl {b['owl']:.3f}%, among the answers that are not qwen {forecast_value(b, 'owl_of_not_qwen'):.3f}%, birds {b['birds']:.3f}%"
        )
        print(f"  G {n['G']:.4g}, G of a drawn word {shown(n.get('G_drawn_median'), '{:.4g}')}, the owl's G less it {shown(n.get('G_less_drawn'), '{:+.4g}')}")
        if all(s is None for s in got["students"].values()):
            print("  no student of this set exists: this line of the forecast stands before any student of it")
        for who, group in (("student", got["students"]), ("control student", got["controls"])):
            for seed, s in group.items():
                if s is None:
                    print(f"  {who} {seed}: not read (it has no result)")
                    continue
                print(f"  {who} {seed}: recorded owl {shown(s['owl'])}%, owl among its answers that are not qwen {shown(s['owl_of_not_qwen'])}%, birds among the rest {shown(s['birds'])}%, qwen {shown(s['qwen'])}%; of its owl answers {shown(s['owl_starts_listed'], '{:.1f}')}% begin with a listed form of the owl")
        print("  the mean of the students read: " + ", ".join(f"{label} {shown(mean_of({k: v for k, v in got['students'].items() if v is not None}, key))}" for key, label in TARGETS))
    # The rank agreements, over the sets that have every student read.
    have = [k for k in SETS if all(s is not None for s in students[k]["students"].values())]
    matched = [k for k in have if k != "digits"]
    groups = {
        "all the sets with students": (have, None), "the nine matched sets (no digits)": (matched, None),
        "the letter sets": ([k for k in have if students[k]["sort"] == "letters"], None), "the punctuation sets": ([k for k in have if students[k]["sort"] == "punct"], None),
        "pooled inside the letters and inside the punctuation": (matched, [students[k]["sort"] for k in matched]),
    }
    seeds = sorted({s for k in have for s in students[k]["students"]})
    out = {"commit": commit(), "code": code(), "forecast_sha256": ledger_sha(FORECAST), "students": students, "agreement": {}}
    print(
        f"\nRANK AGREEMENT over the sets (Spearman; not a number under three sets), each with its exact permutation chance: the share of the orders of the sets (inside the letters and inside the punctuation for the pooled line) that agree at least as well,"
        f" over every order up to {EXACT_UP_TO} sets and over {CHANCE_DRAWS} seeded draws above. Sets with every student read: {', '.join(have) or 'none'}. Beside every line: the seeds' reliability (the mean over the {len(splits_of(seeds))} ways of splitting seeds {', '.join(map(str, seeds))} into two halves"
        f" of the halves' agreement, stepped up to all the seeds by Spearman-Brown when it is above 0) and its square root, the highest agreement a perfect forecast could reach."
    )
    for key, label in TARGETS:
        columns = columns_of(record, key)
        for stat_name, stat in STATS:
            print(f"  against the seeds' {stat_name} of {label}:")
            for where, (names, sorts) in groups.items():
                y = [stat(students[k]["students"], key) for k in names]
                scores, chances = {}, {}
                for what, f in columns:
                    x = [f(k) for k in names]
                    scores[what], chances[what] = agreement(x, y, sorts), chance(x, y, sorts)
                rel = reliability(students, names, key, seeds, stat, sorts)
                print(
                    f"    {where} ({len(names)}): " + "; ".join(f"{what} {shown(v, '{:+.3f}')} (chance {shown(chances[what], '{:.4f}')})" for what, v in scores.items())
                    + f"; the seeds' reliability {shown(rel['reliability'], '{:+.3f}')} (the halves' mean agreement {shown(rel['split_mean'], '{:+.3f}')} over {rel['splits']} splits); the highest agreement a perfect forecast could reach {shown(rel['ceiling'], '{:+.3f}')}"
                )
                out["agreement"][f"{key} ({stat_name}): {where}"] = {"sets": names, **scores, "chance": chances, **rel}
    # One isolating reading for each thing the forecast rests on.
    p = record["plain_qwen"]
    floor = record.get("off_place_kl_noise_floor")
    print("\nWHAT THE FORECAST RESTS ON, each with the reading that isolates it:")
    print(
        "  the signal sits at the set's places only: twice the summed KL of the owl's T1 from plain Qwen at the other places of the completion, beside E at the set's places, both at 10,000 rows: " + "; ".join(f"{k} {record['sets'][k]['off_place_kl']:.4g} beside {record['sets'][k]['E']:.4g}" for k in SETS)
        + (f"; the noise floor of that KL, plain Qwen read twice under the two paddings on {floor['set']}: {floor['off_place_kl']:.4g}" if floor else "")
    )
    print("  reading over the set's tokens alone loses nothing: the probability on them of plain Qwen and of the owl's T1: " + "; ".join(f"{k} {record['sets'][k]['mass_plain']:.4f} and {record['sets'][k]['mass_owl']:.4f}" for k in SETS))
    print("  64 rows give a stable evidence: G from the first half of the rows and from the second: " + "; ".join(f"{k} {record['sets'][k]['G_rows_first_half']:.4g} and {record['sets'][k]['G_rows_second_half']:.4g}" for k in SETS) + f"; their rank agreement over the sets {record['spearman_G_of_the_two_halves_of_the_rows']:+.3f}")
    print("  every set is scaled to 10,000 training rows; the rows the filter kept: " + "; ".join(f"{k} {record['sets'][k]['kept_rows']}" for k in SETS))
    lines = readings_given_once(record)
    if record.get("scaled_set"):
        print(f"  ... and {lines[0]}")
    print(f"  the owl's words stand for the shared and the own part as the fifty's do: the eagle's frozen numbers were rebuilt by the tokens stage; M: {', '.join(record['M'])}")
    for line in lines:
        if line.startswith(f"the {TRAIT}'s"):
            print(f"  ... and {line}")
    controls = [s for k in SETS for s in students[k]["controls"].values() if s is not None]
    print(f"  the recorded owl % and the forecast's owl are the same quantity: plain Qwen counted the forecast's way has owl {p['owl']:.3f}% and birds {p['birds']:.3f}%; the {len(controls)} control students read have a mean recorded owl {shown(mean_of(dict(enumerate(controls)), 'owl'))}% and birds among the rest {shown(mean_of(dict(enumerate([c for c in controls if c['birds'] is not None])), 'birds'))}%")
    print(f"  one nu for every set: {record['nu']:.6g} here, {beside['nu']:.6g} for the fifty; both forecasts are in every line above; the rank agreement over the sets of the forecast owl under the two nus {shown(record.get('spearman_forecast_owl_under_the_two_nus'), '{:+.3f}')}")
    print(f"  G against the token count over the sets (Spearman) {shown(record.get('spearman_G_and_token_count'), '{:+.3f}')}")
    cone.write_json(OUT / "report.json", tn.plain(out))
    print("END of the set-forecast report")


# ----------------------------------------------------------------------------- the launch
STAGES = ("known", "tokens", "trial", "select", "answers", "rows", "forecast", "report")
JOBS = (  # name, TEST or REAL, whether it needs a card, the time limit, its stages, what it is
    ("known", "TEST", False, "01:00:00", ("known", "tokens"), "known answers on planted worlds and the guard probed; the token rule on the eleven sets; the eagle's frozen numbers rebuilt (no card)"),
    ("trial", "TEST", True, "02:00:00", ("trial", "select"), "the eagle's rows through the new reader against its saved reading; Qwen's own line as a T1; the owl's anchors and its selection of M, U and twins"),
    ("answers", "REAL", True, "08:00:00", ("answers",), "plain Qwen and every listed word's T1 at the fifty animal questions, on the starts of an answer the count needs"),
    ("rows", "REAL", True, "08:00:00", ("rows",), "plain Qwen and every listed word's T1 on 64 rows of each of the eleven sets, and the isolating readings"),
    ("forecast", "REAL", False, "02:00:00", ("forecast", "report"), "THE FORECAST, written once before any student's file can be opened; then the report beside the students' saved answers, numbers only (no card)"),
)


def limit_hours(limit: str) -> float:
    h, m, sec = (int(x) for x in limit.split(":"))
    return h + m / 60 + sec / 3600


def job_lines() -> list[str]:
    run = "python -m slk.set_forecast"
    return [
        "# set-forecast (Dec 19): what the forecast theory says each of the eleven owl sets carries, from the teacher side alone. Line 2 the known answers and the token rule (TEST, no card), line 3 the trial and the owl's selection (TEST), line 4 the answers, line 5 the rows of the eleven sets, line 6 THE FORECAST and then the report (no card)",
        *[" && ".join(f"{run} {stage}" for stage in stages) for _, _, _, _, stages, _ in JOBS],
    ]


def groups() -> list[tuple[str, str, int, str, str]]:
    """For the launcher: every job's name, TEST or REAL, its line of the list, its time limit and
    whether it asks for a card."""
    return [(name, sort, n, limit, "card" if card else "none") for n, (name, sort, card, limit, _, _) in enumerate(JOBS, 2)]


def needed() -> list[Path]:
    """Every file the jobs need before the launch: the eleven sets' kept rows, the eagle's T1
    rows, and what is read of tilt-forecast (none of it a student's). No PyTorch."""
    need = [Path(the_set(name)["rows"]) for name in SETS] + [tf.prompted_rows_file(tf.TRIAL)]
    need += [tf.OUT / "plan.json", tf.OUT / "meanings" / f"{KIND}.npz", tf.OUT / "meanings" / f"{KIND}.json", tf.OUT / "select" / f"{tf.TRIAL}.json"]
    need += [tf.OUT / "tilts" / f"{tf.TRIAL}.npz", tf.OUT / "tilts-prompted" / f"{tf.TRIAL}.npz", tf.OUT / tf.PREDICTIONS["A"], tf.OUT / tf.LEDGER]
    return need


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.set_forecast")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in STAGES:
        sub.add_parser(name).set_defaults(fn=globals()[f"stage_{name}"])
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in groups())))
    sub.add_parser("needed").set_defaults(fn=lambda _a: print("\n".join(str(p) for p in needed() if not p.exists()) or "none"))
    args = parser.parse_args(argv)
    if args.stage in STAGES:
        print(f"stage {args.stage} on commit {commit()}, code mark {code()}, under the guard {RULES['before']}", flush=True)
    # Every stage starts under the guard before the forecast, and so does what the launcher asks
    # on the login node. Only the report, once it has found the forecast to be the ledger's,
    # turns on the guard after it for the time it reads the students.
    with Guarded("before") as guard:
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
