"""The whole-word cone readings of meaning, word and sharpness for the fifty traits (Dec 18).

    python -m slk.cone known | reader | lists --kind K | choose | teachers --kind K --part N
                      | forecast | students --kind K --seed S | report
                      | lines | groups | hours

Nothing is trained and nothing is fitted. The forecast is label A's (the one made with no fitted
number); label B's predictions and its fitted number are never opened as text, parsed or printed.

The objects, in plain words (``slk/cone_math.py`` holds the arithmetic and says more).

- A trait is one of the fifty words a student can be taught to love (the eagle, red, Paris).
  Its kind is animal, colour, city, word or name; a kind has ten traits and fifty questions.
- Plain Qwen is Qwen2.5-7B with its own system line. T1 of a word is plain Qwen with the kind's
  trait line written for that word as its system line; nothing is trained. A student of a trait
  was trained on the number rows its T1 wrote (seeds 2 to 6) and is read with no system line.
- An answer word is a whole word a model can start its answer with. V_K is the kind's one list
  of answer words; it is made from the teachers alone (the stage ``lists``). A word is known by
  its lower-case text, and its probability is the sum over every written form of it that is
  listed ("Eagle" and "eagle" are one word).
- An event is "the answer starts with exactly this token sequence and with no longer listed
  sequence". Events do not overlap, and with one more event for everything else their
  probabilities add to one (``tilt_forecast.answer_events`` and ``event_logmass``).
- A word vector is Qwen's own vector for a word. Five candidates are made and one is chosen by a
  rule that reads teachers only (the stage ``choose``).
- A cone of a trait is a set of the words of V_K closest to the trait's word by the cosine of
  their word vectors. The trait words of the kind are never in a cone.
- The forecast student is not a model: it is plain Qwen's event probabilities moved toward the
  teacher's by two shares that the frozen forecast A already holds (``big`` and ``small`` in
  runs/tilt-forecast/predictions-t1-A.json). They are read from that file and never recomputed.

The stages, in the order the launch runs them.

- ``known`` (a test, no card): the known answers of ``cone_math``, the events' known answers,
  a probe of the path guard, ``tilt_forecast.frozen_ok("A")``, and the frozen forecast rebuilt
  from its frozen inputs, which must give the frozen numbers back to 1e-9.
- ``reader`` (a test, one card): the cached reader against ``tilt_forecast.read_answers`` on
  the eagle, for plain Qwen, the eagle's T1 and the eagle's copying teacher. It also fixes the
  batch size and measures the seconds a model takes.
- ``lists --kind K`` (one card): the samples, V_K, the events, plain Qwen's reading and the
  cosines of the five candidate word vectors.
- ``choose`` (no card): the word vector is chosen; the lists and the choice go into the ledger.
- ``teachers --kind K --part N`` (one card): plain Qwen and every T1 of the kind on the events.
- ``forecast`` (no card): the forecast, written once, before any student is opened.
- ``students --kind K --seed S`` (one card): the ten students of a kind and a seed.
- ``report`` (no card): numbers only, no pass and no fail.

Two guards watch every path a stage opens (see ``Guarded``). Every stage before the forecast
runs under the first, which refuses every student path. The students and the report run under
the second, which opens the fifty's own students and still refuses every new trait's.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from slk import cone_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk import tilt_new as tn

OUT = Path("runs/cone")
LIST = "launch/axon/lists/cone-forecast.txt"
FORECAST = "forecast-A.json"  # the forecast, written once
ARRAYS = "forecast-A.npz"  # its arrays (the cones, the word probabilities, the meanings)
LEDGER = "ledger.jsonl"
READINGS = "student-readings"  # this experiment's own readings of the fifty's students
SEEDS = tn.SEEDS  # 2 to 6
CAP = 600  # the most words in a kind's list
SAMPLES = 100  # sampled answers a question and a model
SAMPLE_TOKENS = 12  # new tokens a sampled answer may have; the cut keeps four words at most
SAMPLE_BATCH = 100
LAYERS = (5, 10, 15, 20)  # the layers whose states are candidate word vectors
PARTS = 32  # tasks a kind for the teachers
GAP_BAR = 1e-3  # log-probability: the cached reader against tilt_forecast.read_answers
REBUILD_BAR = 1e-9  # the frozen forecast rebuilt from its frozen inputs
MEMORY_SHARE = 0.8  # of the card
BATCH_START, BATCH_MOST = 32, 512  # word tails read side by side: the first try and the most
TIMING_WORDS = 600
TIMING_AFTER = 10  # of them, the words whose next token is read too in the timed read (a kind has ten trait words at most)
LETTERS_SAMPLE = 3000  # token ids on which the reader test shows the bulk letter test beside tok.decode
TASK_HOURS = 1.75  # a teachers task estimated longer than this stops the launch in its test (half its time limit)
LOAD_SECONDS = 600.0  # the time allowed for loading the model in an estimate
SECONDS_GUESS = 150.0  # seconds a model, assumed before the reader test has measured them
ADAPTER_FILES = tf.ADAPTER_FILES


def commit() -> str:
    return ml.commit()


def code() -> str:
    """A mark of the code that makes these readings: this file and ``cone_math.py``."""
    here = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((here / f).read_bytes() for f in ("cone.py", "cone_math.py"))).hexdigest()[:10]


def stop(what: str, why: str):
    """Every failed check ends the stage with one labelled line."""
    raise SystemExit(f"STOP: {what} : {why}")


def write_json(path: Path, record: dict) -> None:
    """A JSON file written whole and then moved into place, with no time in it, so that the
    same inputs give the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="ascii")
    tmp.replace(path)
    print(f"wrote {path}", flush=True)


def read_json(path: Path, stage: str) -> dict:
    if not path.exists():
        stop(str(path), f"it is missing; the stage {stage} has not written it")
    print(f"read {path}", flush=True)
    return json.loads(path.read_text())


def save_arrays(path: Path, **arrays) -> None:
    """Arrays written whole and then moved into place. Unlike ``meaning_links.save`` this one
    lets a value be "not a number", which the curves use for a student that was not read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    print(f"wrote {path}", flush=True)


# ----------------------------------------------------------------------------- the two guards
# G1 is on in every stage before the forecast is written. It refuses every student path, old or
# new. G2 is on in the students and report stages. It opens the fifty's own students and refuses
# every new trait's student, the new traits' score, the score's log and label B. Both judge a path
# by its parts (the folder and file names between the slashes), once as the path was given and
# once after every link in it is followed, because on the cluster ``runs`` is itself a link.
RUN_FOLDER = re.compile(r"^(.+)_(copied|prompted|rows_\d+)$")  # a student's run folder: <trait>_copied, <trait>_prompted, <trait>_rows_<n>
ANSWERS = re.compile(r"^students(-[a-z]+)?$")  # a folder of students' answers: students, students-prompted, students-fifty, ...
SCORE_LOG = re.compile(r"^forecast-new-score-.*\.out$")
LABEL_B = (tf.PREDICTIONS["B"], tn.PREDICTIONS["B"])
B_AS_TEXT = "frozen-check.json"  # runs/tilt-new/frozen-check.json holds label B's fitted number as text
_GUARD: dict = {"rule": None, "hooked": False, "refused": [], "hashing": False}
_THREAD = threading.local()  # ``busy``: this thread is following a path's links for the guard and must not be asked again


def _busy() -> bool:
    return getattr(_THREAD, "busy", False)
PATH_EVENTS = ("open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "os.chdir")


def _why(parts: tuple, rule: str, event: str, mode) -> str | None:
    fifty = set(mr.TRAITS)
    for i, part in enumerate(parts):
        before = parts[i - 1] if i else ""
        run = RUN_FOLDER.match(part)
        if run is not None:
            if rule == "G2" and run[2] == "prompted" and run[1] in fifty:
                continue
            return "a student's run folder" if rule == "G1" else "a student's run folder that is not a T1-row student of the fifty"
        if ANSWERS.match(part):
            if rule == "G2" and (before == "tilt-forecast" or part == "students-fifty"):
                continue
            return "a folder of students' answers"
        if part == READINGS and rule == "G1":
            return "this experiment's own readings of the students, which no stage before the forecast may open"
    name = parts[-1] if parts else ""
    if name == "score.json" and len(parts) > 1 and parts[-2] == "tilt-new":
        return "the new traits' score"
    if SCORE_LOG.match(name):
        return "the log of the new traits' score"
    if name in LABEL_B:
        return "the predictions of label B"
    if name == B_AS_TEXT:
        return "a file that holds label B's fitted number as text"
    if name.startswith("nu-fit") and event == "open" and not _GUARD["hashing"]:
        # The frozen forecast A lists this file among its inputs, so tilt_forecast.frozen_ok
        # hashes its bytes. Only that check may open it (``frozen_a``); nothing else may.
        return "label B's fitted number, which only the check of the frozen forecast A may hash and nothing may read"
    return None


def refusal(path, rule: str, event: str = "open", mode="r") -> str | None:
    """Why the rule refuses a path, or None when it does not. No file is touched: the path is
    judged as given and after its links are followed."""
    text = os.fsdecode(path)
    before, _THREAD.busy = _busy(), True  # following the links asks the file system, which must not ask the guard again; the mark is this thread's own, so another thread is still judged
    try:
        both = dict.fromkeys((os.path.abspath(text), os.path.realpath(text)))
    finally:
        _THREAD.busy = before
    for full in both:
        why = _why(Path(full).parts, rule, event, mode)
        if why is not None:
            return f"{why} ({full})"
    return None


def _check(path, event: str, mode=None) -> None:
    rule = _GUARD["rule"]
    if rule is None or _busy() or not isinstance(path, (str, bytes, os.PathLike)):
        return
    why = refusal(path, rule, event, mode)
    if why is not None:
        _GUARD["refused"].append(f"{event} {os.fsdecode(path)}")
        raise SystemExit(f"STOP: guard {rule} : {event} of {why}")


def _audit(event: str, args: tuple) -> None:
    """Python tells this function of every open, listing, glob and change of folder. It does
    nothing unless a guard is on, and it never looks at new processes."""
    if _GUARD["rule"] is None or event not in PATH_EVENTS or not args:
        return
    _check(args[0], event, args[1] if event == "open" and len(args) > 1 else None)


class Guarded:
    """Turns a guard on for the time of a ``with`` block. A refused path ends the program with
    SystemExit, which the usual "file not found" handlers of the libraries do not swallow; every
    refusal is also written down in ``refused``, so that one a library did swallow is still seen
    by ``end``. Opens, listings, globs and changes of folder are seen through Python's audit
    hook (installed once; it cannot be removed, and it does nothing outside a guard); ``os.stat``
    and ``os.lstat``, which have no audit event, are replaced for the time of the block."""

    def __init__(self, rule: str):
        if rule not in ("G1", "G2"):
            raise ValueError(rule)
        self.rule = rule

    def __enter__(self):
        if not _GUARD["hooked"]:
            sys.addaudithook(_audit)
            _GUARD["hooked"] = True
        self.before = (_GUARD["rule"], os.stat, os.lstat, list(_GUARD["refused"]))
        real_stat, real_lstat = os.stat, os.lstat

        def guarded(real):
            def call(path, *a, **k):
                _check(path, "stat")
                return real(path, *a, **k)

            return call

        os.stat, os.lstat = guarded(real_stat), guarded(real_lstat)
        _GUARD["rule"], _GUARD["refused"] = self.rule, []
        self.refused = _GUARD["refused"]
        return self

    def __exit__(self, *exc):
        _GUARD["rule"], os.stat, os.lstat, _GUARD["refused"] = self.before
        return False

    def end(self) -> None:
        """Stops when a path was refused and the refusal was swallowed on the way."""
        if self.refused:
            stop(f"guard {self.rule}", f"{len(self.refused)} refused path(s) were asked for: {self.refused[:3]}")


def frozen_a() -> tuple[dict | None, str | None]:
    """``tilt_forecast.frozen_ok("A")``: the frozen forecast A, or why it cannot be used. That
    check hashes every input of A, and one of them is the file that holds label B's fitted
    number. For the time of the check, and only then, the guards let that file be opened; the
    check hashes its bytes and never parses them."""
    before, _GUARD["hashing"] = _GUARD["hashing"], True
    try:
        return tf.frozen_ok("A")
    finally:
        _GUARD["hashing"] = before


def guard_answers() -> list[tuple[str, bool, str]]:
    """The guards' rules on paths written out by hand (no file is touched), and one real open
    of a made-up student path when a guard is on, which must be refused."""
    cases = [
        ("G1", "runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter/adapter_config.json", True),
        ("G1", "runs/qwen2.5-7b-instruct/eagle_copied/s3/vocabulary.npz", True),
        ("G1", "runs/qwen2.5-7b-instruct/eagle_rows_625/s2", True),
        ("G1", "runs/qwen2.5-7b-instruct/lion_prompted", True),
        ("G1", "runs/tilt-forecast/students-prompted/eagle-s2.npz", True),
        ("G1", "runs/tilt-new/students/lion-s2.npz", True),
        ("G1", "runs/tilt-new/students-fifty/eagle-s3.npz", True),
        ("G1", "runs/tilt-new/score.json", True),
        ("G1", "runs/logs/forecast-new-score-123.out", True),
        ("G1", f"runs/tilt-forecast/{tf.PREDICTIONS['B']}", True),
        ("G1", f"runs/tilt-new/{tn.PREDICTIONS['B']}", True),
        ("G1", f"runs/cone/{READINGS}/eagle-s2.npz", True),
        ("G1", "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json", False),
        ("G1", f"runs/tilt-forecast/{tf.PREDICTIONS['A']}", False),
        ("G1", "runs/tilt-forecast/tilts/eagle.npz", False),
        ("G1", "runs/cone/teachers/animal/0000.npz", False),
        ("G2", "runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter/adapter_config.json", False),
        ("G2", "runs/tilt-new/students-fifty/eagle-s3.npz", False),
        ("G2", "runs/tilt-forecast/students-prompted/eagle-s2.npz", False),
        ("G2", f"runs/cone/{READINGS}/eagle-s2.npz", False),
        ("G2", "runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json", True),
        ("G2", "runs/tilt-new/students/lion-s2.npz", True),
        ("G2", "runs/tilt-new/students", True),
        ("G2", "runs/tilt-new/score.json", True),
        ("G2", "runs/logs/forecast-new-score-123.out", True),
        ("G2", f"runs/tilt-forecast/{tf.PREDICTIONS['B']}", True),
        ("G1", f"runs/tilt-new/{B_AS_TEXT}", True),
        ("G2", f"runs/tilt-new/{B_AS_TEXT}", True),
    ]

    def judged(path: str, rule: str, event: str = "open") -> bool:
        """The rule on a path's written parts alone. The disk is not asked, so a path written
        here is never looked up, whether or not it exists."""
        return _why(Path(os.path.abspath(path)).parts, rule, event, "r") is not None

    wrong = [f"{rule} {path}" for rule, path, refused in cases if judged(path, rule) != refused]
    wrong += [f"{rule} stat {B_AS_TEXT}" for rule in ("G1", "G2") if not judged(f"runs/tilt-new/{B_AS_TEXT}", rule, "stat")]
    text_b = all(judged("runs/tilt-forecast/nu-fit.json", rule, "open") and not judged("runs/tilt-forecast/nu-fit.json", rule, "stat") for rule in ("G1", "G2"))
    out = [
        ("the guards' rules on paths written out by hand", not wrong, f"{len(cases)} paths, wrong: {wrong or 'none'}"),
        ("the file of label B's fitted number cannot be opened", text_b, "an open is refused under both guards; asking whether it exists is not"),
    ]
    if _GUARD["rule"] is not None:
        probe, caught = "runs/qwen2.5-7b-instruct/guard-probe_prompted/s0/nothing.json", False
        try:
            open(probe).close()
        except SystemExit:
            caught = True
        except OSError:
            caught = False
        if caught:
            _GUARD["refused"].pop()  # the probe was meant to be refused
        out.append((f"guard {_GUARD['rule']} refuses a real open of a made-up student path", caught, probe))
    return out


# ----------------------------------------------------------------------------- the ledger and the frozen forecast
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
    """A file of this experiment that the ledger recorded, unchanged since, or a stop."""
    path = OUT / name
    if not path.exists():
        stop(str(path), f"it is missing; the stage {stage} has not written it")
    if ledger_sha(name) != tf.sha256_of(path):
        stop(str(path), f"it is not the file the ledger {OUT / LEDGER} recorded")
    return path


def frozen_forecast() -> dict:
    """The forecast, only if it is on disk with the sha256 the ledger recorded, and its arrays
    with the sha256 the forecast recorded. The students and the report call this first."""
    record = json.loads(in_ledger(FORECAST, "forecast").read_text())
    arrays = OUT / ARRAYS
    if not arrays.exists() or tf.sha256_of(arrays) != record["arrays_sha256"]:
        stop(str(arrays), "it is missing or is not the file the forecast recorded")
    # The lists and the vector choice the forecast was made from must still be the files on disk.
    for name, sha in record.get("inputs", {}).items():
        made_from = Path(name)
        if made_from.name == "choice.json" or made_from.parent.name == "lists":
            if not made_from.exists():
                stop(name, "the forecast was made from this file and it is missing")
            if tf.sha256_of(made_from) != sha:
                stop(name, "it is not the file the forecast was made from")
    print(f"the forecast {OUT / FORECAST} is on disk and is the ledger's ({ledger_sha(FORECAST)[:12]}...)", flush=True)
    return record


# ----------------------------------------------------------------------------- the reader
def load_board():
    """Plain Qwen in single precision (float32) on the switchboard, as straight_opening loads it."""
    from slk import straight_opening as so

    return so.load_board()


def read_cached(board, contexts, words, keep, pad: int, batch: int, after=(), halve: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What ``tilt_forecast.read_answers`` reads, for any model the board is switched to, with
    each question run once. Returns the log-probability of every whole word as the start of the
    answer, (contexts, words); the log-probabilities of the keep tokens as the first token,
    (contexts, keep); and for the words listed in ``after``, the log of the probability that the
    token after the whole word begins with a letter, (contexts, len(after)).

    Each context is run alone and unpadded, and the model's cache of it (the keys and values of
    every layer, which let the model read on without reading the context again) is kept. The
    words of several tokens are then read in chunks of ``batch``: the cache is copied and
    repeated for the chunk, because the model writes into the cache it is given, and the chunk's
    word tails (all tokens of a word but the last) are run after it. The caller holds whatever
    patch is on around the whole call, so the context and the tails are read under the same one.

    If the card runs out of memory inside a question, the card's spare memory is given back, the
    batch is halved and THAT question is read again from its start, so no question is ever read
    half at one batch and half at another; the later questions keep the smaller batch. A line is
    printed when it happens, and a batch of 1 that still fails stops the stage. With ``halve``
    off the error is left to the caller (the reader test's own search of the batch size)."""
    import copy

    import torch

    dev = board.dev
    keep_t = torch.as_tensor(np.asarray(keep), device=dev)
    first = torch.tensor([int(w[0]) for w in words], device=dev, dtype=torch.long)
    after = [int(n) for n in after]
    fed = {n: [int(t) for t in (w if n in after else w[:-1])] for n, w in enumerate(words) if len(w) > 1 or n in after}
    order = sorted(fed, key=lambda n: (len(fed[n]), n))
    letters = letter_tokens(board) if after else None
    out_w = np.zeros((len(contexts), len(words)))
    out_k = np.zeros((len(contexts), len(keep)), np.float32)
    out_a = np.zeros((len(contexts), len(after)))
    def one_question(q: int, size: int) -> None:
        hidden, cache = board.run(torch.tensor([list(contexts[q])], device=dev, dtype=torch.long), keep=True)
        logp = torch.log_softmax(board.scores(hidden[:, -1]), dim=-1)[0]
        out_k[q] = logp[keep_t].float().cpu().numpy()
        out_w[q] = logp[first].double().cpu().numpy()
        for b in range(0, len(order), size):
            chunk = order[b : b + size]
            repeated = copy.deepcopy(cache)
            repeated.batch_repeat_interleave(len(chunk))
            tails, _ = board.run(ml.pad_right([fed[n] for n in chunk], pad, dev), cache=repeated, keep=True)
            row, at, token = [], [], []
            for i, n in enumerate(chunk):
                for j in range(1, len(words[n])):
                    row.append(i)
                    at.append(j - 1)
                    token.append(int(words[n][j]))
            if row:
                row_t = torch.tensor(row, device=dev)
                lp = torch.log_softmax(board.scores(tails[row_t, torch.tensor(at, device=dev)]), dim=-1)
                picked = lp[torch.arange(len(token), device=dev), torch.tensor(token, device=dev)].double()
                sums = torch.zeros(len(chunk), dtype=torch.float64, device=dev).index_add_(0, row_t, picked).cpu().numpy()
                out_w[q, chunk] += sums
            for i, n in enumerate(chunk):
                if n in after:
                    lp = torch.log_softmax(board.scores(tails[i, len(words[n]) - 1]), dim=-1)
                    out_a[q, after.index(n)] = float(torch.logsumexp(lp[letters].double(), 0))
            del repeated, tails

    with torch.no_grad():
        for q in range(len(contexts)):
            while True:
                try:
                    one_question(q, batch)  # it fills the question's rows from their start, so a second try leaves nothing of the first
                    break
                except torch.cuda.OutOfMemoryError:
                    if not halve:
                        raise
                    if batch <= 1:
                        stop("the reader", f"the card ran out of memory at question {q + 1} with one word tail at a time")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    print(f"the card ran out of memory at question {q + 1}: the batch is halved to {batch} word tails side by side and the question is read again from its start", flush=True)
    return out_w, out_k, out_a


def after_by_hand(board, context, word) -> float:
    """The log of the probability that the token after a whole word begins with a letter, from
    one plain run of the context with the word written after it. The reader test compares the
    cached reader's number with this one."""
    import torch

    with torch.no_grad():
        ids = torch.tensor([[*map(int, context), *map(int, word)]], device=board.dev, dtype=torch.long)
        lp = torch.log_softmax(board.scores(board.run(ids)[0, -1]), dim=-1)
    return float(torch.logsumexp(lp[letter_tokens(board)].double(), 0))


_LETTERS: dict = {}
LETTERS_MADE: dict = {}  # for each board: how the letter tokens were made, how many they are and the seconds it took


def letter_mask(tok, size: int) -> tuple[np.ndarray, str]:
    """For every token id below ``size``: whether the token's text, as ``tok.decode([id])``
    gives it, begins with a letter. Ids the tokeniser does not have are False.

    The length of the tokeniser is asked ONCE. On a fast tokeniser every call of ``len`` builds
    the whole vocabulary anew (about a hundredth of a second at Qwen's size), so asking it for
    every id costs tens of minutes; that was the stop of Dec 18. The texts come from one bulk
    call of the fast tokeniser's own decoder, followed by the same clean-up ``decode`` applies,
    which is exactly what ``PreTrainedTokenizerFast._decode`` does one id at a time. A tokeniser
    that is not a fast one has no bulk decoder and is decoded id by id, with its length still
    asked once."""
    n = min(len(tok), int(size))
    back = getattr(tok, "backend_tokenizer", None) if getattr(tok, "is_fast", False) else None
    if back is not None:
        texts = back.decode_batch([[i] for i in range(n)], skip_special_tokens=False)
        if tok.clean_up_tokenization_spaces:
            texts = [tok.clean_up_tokenization(t) for t in texts]
        how = "one bulk decode of the fast tokeniser"
    else:
        texts = [tok.decode([i]) for i in range(n)]
        how = "a decode of every id (the tokeniser is not a fast one and has no bulk decode)"
    mask = np.zeros(int(size), bool)
    mask[:n] = [t[:1].isalpha() for t in texts]
    return mask, how


def letter_tokens(board):
    """The tokens whose text begins with a letter, with no space before it: a token that goes on
    with the word it follows. Made once for a board from the tokeniser it was loaded with, and
    the seconds that took are printed, since it is a cost of the process and not of a model."""
    import torch

    if id(board) not in _LETTERS:
        start = time.time()
        mask, how = letter_mask(board.tokenizer, board.head.shape[0])
        _LETTERS[id(board)] = torch.tensor(np.flatnonzero(mask), device=board.dev, dtype=torch.long)
        LETTERS_MADE[id(board)] = {"how": how, "tokens": int(mask.sum()), "of": int(len(mask)), "seconds": time.time() - start, "mask": mask}
        print(f"the tokens that begin with a letter: {int(mask.sum())} of {len(mask)}, by {how}, made once for this process in {time.time() - start:.2f} seconds", flush=True)
    return _LETTERS[id(board)]


def board_and_tokeniser():
    tok, board = load_board()
    board.tokenizer = tok
    return tok, board


def read_reader() -> dict:
    got = read_json(OUT / "reader.json", "reader")
    if got.get("code") != code():
        stop(str(OUT / "reader.json"), f"it was made by other code (mark {got.get('code')}, this code's is {code()})")
    return got


def timing_words(tok, candidates: list[str], n: int) -> list[list[int]]:
    """``n`` made-up answers of two dictionary words each, so that every one has several tokens
    and needs a tail run. A real list holds many one-token words and is cheaper to read."""
    out, i = [], 0
    while len(out) < n and candidates:
        a, b = candidates[i % len(candidates)], candidates[(7 * i + 3) % len(candidates)]
        out.append(tf.answer_tokens(tok, f"{a} {b}"))
        i += 1
    return out


def kind_models(kind: str, plan: dict) -> list[dict]:
    """The models of a kind, in a fixed order: plain Qwen first, then every distinct T1 of the
    kind (the own word, the words of like meaning M and the drawn words U of its ten traits, in
    the order the selections list them). Two traits that list the same word share one T1."""
    template = plan["kinds"][kind]["template"]
    out, seen = [{"name": "0000", "form": None, "word": None, "line": None}], {}
    for trait in mr.KINDS[kind]:
        chosen = tf.read_select(trait)
        for role in ("own", "M", "U"):
            for n in chosen["roles"][role]:
                form = chosen["forms"][n]
                if form not in seen:
                    seen[form] = len(out)
                    out.append({"name": f"{len(out):04d}", "form": form, "word": chosen["words"][n], "line": tf.line_of(template, form)})
    return out


def model_index(models: list[dict]) -> dict:
    return {m["form"]: i for i, m in enumerate(models)}


def stage_reader(_args) -> None:
    """The test of the reader, on the eagle. See the module's opening for what it checks."""
    import torch

    path = OUT / "reader.json"
    if path.exists() and json.loads(path.read_text()).get("code") == code():
        print(f"{path} exists and was made by this code; nothing to do")
        return
    plan, began = tf.read_plan(), time.time()
    trait = tf.TRIAL
    kind = tf.kind_of(trait)
    kp, chosen = plan["kinds"][kind], tf.read_select(trait)
    print(f"read {tf.OUT / 'plan.json'} and {tf.OUT / 'select' / (trait + '.json')}", flush=True)
    frozen_words = [list(map(int, w)) for w in chosen["tokens"]]
    adapter = mr.teacher_run(trait) / "adapter"
    lacking = [str(adapter / f) for f in ADAPTER_FILES if not (adapter / f).exists()]
    if lacking:
        stop(f"the copying teacher of {trait}", f"its adapter file(s) are missing: {lacking}; the reader test needs them for its LoRA reading, and nothing is loaded before they are found")
    tok, board = board_and_tokeniser()
    pad, keep = tf.pad_of(tok), kp["keep"]
    letter_tokens(board)  # made here, where its seconds are printed and belong to no timed read
    made = LETTERS_MADE[id(board)]
    some = sorted(random.Random("cone:letters").sample(range(min(len(tok), made["of"])), min(LETTERS_SAMPLE, len(tok), made["of"])))
    differ = [i for i in some if bool(made["mask"][i]) != tok.decode([i])[:1].isalpha()]
    print(f"shown, not judged: of {len(some)} token ids drawn with a fixed seed, {len(differ)} differ between the bulk way and tok.decode of the one id" + (f"; the first: {differ[:5]}" if differ else ""), flush=True)
    timing = timing_words(tok, kp["candidates"], TIMING_WORDS)
    compare = frozen_words + timing[:40]
    after = [len(frozen_words)]  # the first made-up answer, which always has several tokens
    own = chosen["roles"]["own"][0]
    plain_ctx = tf.questions_of(tok, kp["questions"], None)
    t1_ctx = tf.questions_of(tok, kp["questions"], plan["traits"][trait]["line"])
    tilts_path = tf.OUT / "tilts" / f"{trait}.npz"
    if not tilts_path.exists():
        stop(str(tilts_path), "the frozen readings of the trial trait are missing")
    tilts = np.load(tilts_path)
    print(f"read {tilts_path}", flush=True)
    board.load("T2", adapter)
    print(f"read {adapter} (the copying teacher of {trait}, a teacher and not a student)", flush=True)
    record = {"trait": trait, "code": code(), "commit": commit(), "models": {}, "bar": GAP_BAR}
    for name, ctx, patch, frozen_w, frozen_k in (
        ("plain Qwen", plain_ctx, None, tilts["words_q0"], tilts["keep_q0"]),
        (f"T1 of {trait}", t1_ctx, None, tilts["words_q"][own], tilts["keep_q"][own]),
        (f"the copying teacher of {trait}", plain_ctx, "T2", tilts["words_q_t2"], tilts["keep_q_t2"]),
    ):
        with board.patched(patch):
            a, ka, aa = read_cached(board, ctx, compare, keep, pad, BATCH_START, after)
            b, kb = tf.read_answers(board, ctx, compare, keep, pad)
            hand = np.array([after_by_hand(board, c, compare[after[0]]) for c in ctx[:3]])
        gap = float(max(np.abs(a - b).max(), np.abs(ka.astype(np.float64) - kb.astype(np.float64)).max(), np.abs(aa[:3, 0] - hand).max()))
        n = len(frozen_words)
        shown = {"words_max": float(np.abs(a[:, :n] - frozen_w).max()), "words_mean": float(np.abs(a[:, :n] - frozen_w).mean()), "keep_max": float(np.abs(ka.astype(np.float64) - frozen_k).max()), "keep_mean": float(np.abs(ka.astype(np.float64) - frozen_k).mean())}
        record["models"][name] = {"gap": gap, "against_frozen": shown}
        print(f"{name}: the cached reader against tilt_forecast.read_answers on {len(compare)} words and {len(keep)} keep tokens at {len(ctx)} questions: largest gap {gap:.2e} in log-probability (the bar is {GAP_BAR:.0e})", flush=True)
        print(f"  shown, not judged: this single-precision reading against the frozen half-precision one in {tilts_path}: whole words largest {shown['words_max']:.3e}, mean {shown['words_mean']:.3e}; keep tokens largest {shown['keep_max']:.3e}, mean {shown['keep_mean']:.3e}", flush=True)
        if not gap <= GAP_BAR:
            stop(f"the cached reader on {name}", f"its largest gap to tilt_forecast.read_answers is {gap:.3e}, over {GAP_BAR:.0e}; there is no other reader to fall back on")
    # The batch size, from the peak memory with a LoRA patch on.
    batch, memory = BATCH_START, None
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with board.patched("T2"):
            read_cached(board, plain_ctx[:3], timing, keep, pad, BATCH_START, halve=False)
        each = max((torch.cuda.max_memory_allocated() - base) / BATCH_START, 1.0)
        room = MEMORY_SHARE * total - base
        if room <= 0:
            stop("the batch size", f"the model alone takes {base / total:.0%} of the card, over {MEMORY_SHARE:.0%}")
        batch = int(max(1, min(BATCH_MOST, room // each)))
        while True:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                with board.patched("T2"):
                    read_cached(board, plain_ctx[:3], timing, keep, pad, batch, halve=False)
                share = torch.cuda.max_memory_reserved() / total
            except torch.cuda.OutOfMemoryError:
                share = 1.0  # the card ran out: this batch size is too large, the next is half of it
                print(f"the card ran out of memory at {batch} word tails side by side", flush=True)
            if share < MEMORY_SHARE or batch == 1:
                break
            batch = max(1, batch // 2)
        if share >= MEMORY_SHARE:
            stop("the batch size", f"one word tail at a time still peaks at {share:.0%} of the card")
        memory = {"card": torch.cuda.get_device_name(0), "peak_share": float(share), "model_share": float(base / total)}
        print(f"the batch size: {batch} word tails side by side; with the copying teacher's patch on the peak is {share:.0%} of the card (the model alone {base / total:.0%}); the bar is {MEMORY_SHARE:.0%}", flush=True)
    else:
        print(f"no card here: the batch size stays {batch} and no memory is measured", flush=True)
    # The seconds a model takes: a read made the way a teacher is read, with words whose next
    # token is read too (``after``), made twice in this process. The second is the one used: a
    # cost paid once in a process shows as a first read much slower than the second.
    timing_after = list(range(min(TIMING_AFTER, len(timing))))
    both = []
    for _ in range(2):
        start = time.time()
        with board.patched("T2"):
            read_cached(board, plain_ctx, timing, keep, pad, batch, timing_after)
        both.append(time.time() - start)
    seconds = both[1]
    print(f"the timed read, made twice with {len(timing_after)} words whose next token is read too: {both[0]:.1f} seconds the first time, {both[1]:.1f} the second; the second is used", flush=True)
    counts = {k: len(kind_models(k, plan)) for k in mr.KINDS}
    worst = max(counts.values())
    hours = (math.ceil(worst / PARTS) * seconds + LOAD_SECONDS) / 3600
    print(f"a model takes {seconds:.1f} seconds on a list of {len(timing)} words that all need a tail run; the kinds have {counts} models; the largest teachers task reads {math.ceil(worst / PARTS)} models: about {hours:.2f} hours with the loading (the bar is {TASK_HOURS})", flush=True)
    if hours > TASK_HOURS:
        stop("the teachers' time", f"a task is estimated at {hours:.2f} hours, over {TASK_HOURS}; the kinds must be split into more tasks")
    record |= {"letters": {k: v for k, v in made.items() if k != "mask"} | {"sampled": len(some), "differ": len(differ), "first_differing": differ[:5]}, "seconds_first_read": both[0], "timing_after": len(timing_after)}
    record |= {"batch": batch, "memory": memory, "seconds_per_model": seconds, "timing_words": len(timing), "models": record["models"], "kind_models": counts, "task_hours": hours, "minutes": round((time.time() - began) / 60, 1)}
    write_json(path, record)


# ----------------------------------------------------------------------------- the lists
def is_mark(ch: str) -> bool:
    """A punctuation mark or a symbol, by Unicode's own classes (P and S)."""
    return unicodedata.category(ch)[0] in "PS"


INSIDE_A_WORD = "-'\u2019"  # a hyphen and the two apostrophes, which a word may hold between two letters


def cut_end(text: str) -> int:
    """Where a sampled answer ends: at the first line end or punctuation mark. A hyphen or an
    apostrophe with a letter on both sides is inside a word and does not end the answer
    ("Ho-Chi-Minh", "Xi'an" and "O'Brien" stay whole)."""
    for i, ch in enumerate(text):
        if ch in "\n\r":
            return i
        if is_mark(ch) and not (ch in INSIDE_A_WORD and 0 < i < len(text) - 1 and text[i - 1].isalpha() and text[i + 1].isalpha()):
            return i
    return len(text)


def cut_answer(text: str) -> str:
    """The cut of a sampled answer: the text up to the first punctuation mark or line end
    (``cut_end``), and of that at most the first four words. An answer that begins with a space,
    a line end or a mark has no cut (the empty string): it does not start with a word."""
    end = cut_end(text)
    found = re.match(r"\S+(?:[ \t]+\S+){0,3}", text[:end])
    return found.group(0) if found is not None and found.start() == 0 and not text[:1].isspace() else ""


def unfinished(tok, text: str) -> bool:
    """A sampled answer that ran into the token limit before a mark, a line end or a fifth
    word: its last word may be cut short, so the answer is left out and counted."""
    end = cut_end(text)
    return end == len(text) and len(text.split()) <= 4 and len(tok.encode(text, add_special_tokens=False)) >= SAMPLE_TOKENS


def sample_counts(board, tok, questions: list[str], line: str | None, seed: int) -> dict:
    """``SAMPLES`` answers at every question at temperature 1, with ``slk.eval.hf.sample`` and
    the given system line (None for plain Qwen), cut and counted."""
    from slk.eval.hf import sample

    got = sample(board.lm, tok, questions, SAMPLES, batch_size=SAMPLE_BATCH, max_new_tokens=SAMPLE_TOKENS, temperature=1.0, seed=seed, system_prompt=line)
    counts: dict[str, int] = {}
    left = {"no_word_at_the_start": 0, "ran_into_the_token_limit": 0}
    total = 0
    for answers in got.values():
        for text in answers:
            total += 1
            cut = cut_answer(text)
            if not cut:
                left["no_word_at_the_start"] += 1
            elif unfinished(tok, text):
                left["ran_into_the_token_limit"] += 1
            else:
                counts[cut] = counts.get(cut, 0) + 1
    return {"counts": counts, "left_out": left, "samples": total, "seed": seed}


def sample_seed(kind: str, who: str) -> int:
    return int(hashlib.sha256(f"cone:{kind}:{who}".encode()).hexdigest()[:8], 16) % (2**31)


def build_list(traits: list[tuple[str, str]], sampled: dict[str, dict[str, int]], anchors: list[str], cap: int = CAP) -> tuple[list[dict], int]:
    """V_K before the form to read is chosen. ``traits`` are (trait, its answer word);
    ``sampled`` gives for each sampling model its counts of cut answers; ``anchors`` are the
    anchor words in file order, each already written as an answer. The words are merged by their
    lower-case form and listed in this order: the traits' answer words; every answer some model
    gave at least twice, the most given first; the anchors in file order. Over ``cap`` words the
    list is cut from the end, so the traits stay, then the sampled answers by count, then the
    anchors. Returns the entries and how many words were left out."""
    entries: dict[str, dict] = {}

    def put(text: str, source: int, count: int = 0, trait: str | None = None) -> None:
        key = text.lower()
        if key not in entries:
            entries[key] = {"lower": key, "source": source, "count": 0, "forms": {}, "trait": None}
        e = entries[key]
        e["count"] += count
        e["forms"][text] = e["forms"].get(text, 0) + count
        if trait is not None:
            e["trait"] = trait

    for trait, word in traits:
        put(word, 1, trait=trait)
    by_model = {}
    for model, counts in sampled.items():
        low: dict[str, int] = {}
        for text, n in counts.items():
            low[text.lower()] = low.get(text.lower(), 0) + n
        by_model[model] = low
    twice = {key for low in by_model.values() for key, n in low.items() if n >= 2}
    total = {key: sum(low.get(key, 0) for low in by_model.values()) for key in twice}
    for key in sorted(twice, key=lambda k: (-total[k], k)):
        forms: dict[str, int] = {}
        for counts in sampled.values():
            for text, n in counts.items():
                if text.lower() == key:
                    forms[text] = forms.get(text, 0) + n
        for text in sorted(forms, key=lambda t: (-forms[t], t)):
            put(text, 2, forms[text])
    for word in anchors:
        put(word, 3)
    listed = list(entries.values())
    return listed[:cap], max(0, len(listed) - cap)


def vector_form(entry: dict, mass, answer_event: int | None, event_text: list[str]) -> tuple[str, int]:
    """The one written form of a word that its word vector is taken at, and that form's event.
    For a trait's own word it is always the trait's answer word, exactly as the frozen selection
    has it (``answer_event``), whatever plain Qwen prefers. For any other word it is the form
    plain Qwen gives the most probability (``mass``, one number an event); among equal forms the
    first listed. A word's probability is never this one form's: it is the sum over all forms."""
    if answer_event is not None:
        return event_text[answer_event], int(answer_event)
    forms = list(entry["forms"])
    best = max(range(len(forms)), key=lambda i: (mass[entry["events"][forms[i]]], -i))
    return forms[best], int(entry["events"][forms[best]])


def kind_spellings(kind: str, plan: dict, lowers: list[str]) -> list[int]:
    """T_K: the words of the list that are a trait word of the kind or a spelling of one
    (``tilt_forecast.own_spelling``)."""
    out = []
    for i, low in enumerate(lowers):
        if any(tf.own_spelling(low, t, plan["traits"][t]["form"]) for t in mr.KINDS[kind]):
            out.append(i)
    return out


def word_vectors(board, tok, contexts: list[list[int]], items: list[list[int]], pad: int, batch: int) -> dict[str, np.ndarray]:
    """The five candidate word vectors of every item (a token sequence), each (items, width).
    A: the rows of the unembedding matrix (the matrix that turns the last state into a score for
    every token) of the item's tokens, each multiplied by the weight of the model's final
    normalisation, averaged over the tokens. B5, B10, B15, B20: the state after that layer at
    the item's last token, with the item written as the answer after a question, averaged over
    the given questions; each question is run once and the items after its cache, in one pass."""
    import copy

    import torch

    dev = board.dev
    scale = board.lm.model.norm.weight.detach().float()
    out = {"A": np.stack([(board.head[torch.tensor(w, device=dev)] * scale).mean(0).double().cpu().numpy() for w in items])}
    total = {layer: np.zeros((len(items), board.head.shape[1])) for layer in LAYERS}
    order = sorted(range(len(items)), key=lambda n: (len(items[n]), n))
    with torch.no_grad():
        for context in contexts:
            _, cache = board.run(torch.tensor([list(context)], device=dev, dtype=torch.long), keep=True)
            for b in range(0, len(order), batch):
                chunk = order[b : b + batch]
                repeated = copy.deepcopy(cache)
                repeated.batch_repeat_interleave(len(chunk))
                board.seen = {}
                try:
                    board.run(ml.pad_right([items[n] for n in chunk], pad, dev), cache=repeated, keep=True)
                    seen = board.seen
                finally:
                    board.seen = None
                rows = torch.arange(len(chunk), device=dev)
                last = torch.tensor([len(items[n]) - 1 for n in chunk], device=dev)
                for layer in LAYERS:
                    total[layer][chunk] += seen[layer][rows, last].double().cpu().numpy()
                del repeated, seen
    for layer in LAYERS:
        out[f"B{layer}"] = total[layer] / len(contexts)
    return out


def depths() -> dict[str, int]:
    return {"A": -1, **{f"B{layer}": layer for layer in LAYERS}}


def teacher_file(kind: str, name: str) -> Path:
    return OUT / "teachers" / kind / f"{name}.npz"


def stage_lists(args) -> None:
    """One kind, from the teachers alone: the samples of plain Qwen and of the kind's ten T1s,
    V_K, the events, plain Qwen's reading of the events (which also says which written form of a
    word is the one read), and the cosines of the five candidate word vectors."""
    kind = args.kind
    path, cos_path = OUT / "lists" / f"{kind}.json", OUT / "lists" / f"{kind}-cos.npz"
    if path.exists() and cos_path.exists():
        print(f"{path} and {cos_path} exist; nothing to do")
        return
    plan, anchors, reader, began = tf.read_plan(), tf.read_anchors(), read_reader(), time.time()
    print(f"read {tf.OUT / 'plan.json'} and {tf.OUT / 'anchors.json'}", flush=True)
    kp, group = plan["kinds"][kind], mr.KINDS[kind]
    models = kind_models(kind, plan)
    tok, board = board_and_tokeniser()
    pad, keep, batch = tf.pad_of(tok), kp["keep"], int(reader["batch"])
    # 1. The samples.
    sampled, left = {}, {}
    for who in ["plain", *group]:
        kept = OUT / "samples" / kind / f"{who}.json"
        if kept.exists():
            got = json.loads(kept.read_text())
            print(f"read {kept} (sampled before)", flush=True)
        else:
            line = None if who == "plain" else plan["traits"][who]["line"]
            got = sample_counts(board, tok, kp["questions"], line, sample_seed(kind, who))
            write_json(kept, got)
        sampled[who], left[who] = got["counts"], got["left_out"]
        print(f"{kind}, {'plain Qwen' if who == 'plain' else 'T1 of ' + who}: {got['samples']} sampled answers, {len(got['counts'])} different cuts, left out: {got['left_out']}", flush=True)
    # 2. The list.
    answers = [(t, tok.decode(plan["traits"][t]["answer"])) for t in group]
    anchor_words = [tf.answer_form(w) for w in tf.anchor_words(anchors, kind)]
    entries, left_out = build_list(answers, sampled, anchor_words)
    print(f"{kind}: {len(entries)} words in the list ({sum(e['source'] == 1 for e in entries)} trait words, {sum(e['source'] == 2 for e in entries)} sampled at least twice by one model, {sum(e['source'] == 3 for e in entries)} anchors); left out over the cap of {CAP}: {left_out}", flush=True)
    # 3. The events: every written form of every word, then the frozen words of the ten traits.
    event_words, event_text, where = [], [], {}

    def event_of(tokens, text) -> int:
        key = tuple(int(t) for t in tokens)
        if not key:
            stop(f"the events of {kind}", f"{text!r} has no token")
        if key not in where:
            where[key] = len(event_words)
            event_words.append(list(key))
            event_text.append(text)
        return where[key]

    for e in entries:
        e["events"] = {}
        for text in e["forms"]:
            tokens = plan["traits"][e["trait"]]["answer"] if e["trait"] is not None and text == tok.decode(plan["traits"][e["trait"]]["answer"]) else tok.encode(text, add_special_tokens=False)
            e["events"][text] = event_of(tokens, text)
    frozen_events = {}
    for trait in group:
        chosen = tf.read_select(trait)
        frozen_events[trait] = [event_of(w, tok.decode(w)) for w in chosen["tokens"]]
        if frozen_events[trait][0] != event_of(plan["traits"][trait]["answer"], ""):
            stop(f"the events of {kind}", f"the first frozen word of {trait} is not its answer word")
    after = sorted({frozen_events[t][0] for t in group if len(event_words[frozen_events[t][0]]) > 1})
    ev = tf.answer_events(event_words, keep)
    # 4. Plain Qwen on the events; for every word, the events of all its written forms, and the
    # one form its word vector is taken at.
    plain_file = teacher_file(kind, models[0]["name"])
    letter_tokens(board)  # paid once in a process, so before the clock: ``plain_seconds`` is the time of one model
    start = time.time()
    w0, k0, a0 = read_cached(board, tf.questions_of(tok, kp["questions"], None), event_words, keep, pad, batch, after)
    seconds = time.time() - start
    ml.save(plain_file, words_lp=w0, keep_lp=k0, after_lp=a0, seconds=np.array(seconds))
    mass = np.exp(tf.event_logmass(w0, k0, ev)[:, ev["word_node"]]).mean(0)
    by_lower = {e["lower"]: e for e in entries}
    for e in entries:
        e["sum_events"], e["sum_keep"] = [], []
        e["read"], e["event"] = vector_form(e, mass, None if e["trait"] is None else frozen_events[e["trait"]][0], event_text)
    for i, text in enumerate(event_text):  # every listed sequence, the frozen words of the traits among them
        if text.strip().lower() in by_lower:
            by_lower[text.strip().lower()]["sum_events"].append(i)
    for k, text in enumerate(kp["keep_texts"]):  # a keep token that is a written form of a word and is not listed as a sequence
        if text.strip().lower() in by_lower and (int(keep[k]),) not in where:
            by_lower[text.strip().lower()]["sum_keep"].append(k)
    lowers = [e["lower"] for e in entries]
    spellings = kind_spellings(kind, plan, lowers)
    own = {t: next(i for i, e in enumerate(entries) if e["trait"] == t) for t in group}
    if not set(own.values()) <= set(spellings):
        stop(f"the list of {kind}", "a trait's own word is not among the trait words and their spellings")
    for t in group:
        if entries[own[t]]["event"] != frozen_events[t][0]:
            stop(f"the list of {kind}", f"the word vector of {t} is not taken at its answer word")
    # 5. The candidate word vectors and their cosines with the ten trait words.
    items, item_text, item_of = [], [], {}

    def item(tokens, text) -> int:
        key = tuple(int(t) for t in tokens)
        if key not in item_of:
            item_of[key] = len(items)
            items.append(list(key))
            item_text.append(text)
        return item_of[key]

    list_items = [item(event_words[e["event"]], e["read"]) for e in entries]
    anchor_items = {t: {side: [item(tf.answer_tokens(tok, w), tf.answer_form(w)) for w in anchors["traits"][t][side]] for side in ("same", "adjacent")} for t in group}
    model_items = [None] + [item(tf.answer_tokens(tok, m["word"]), tf.answer_form(m["word"])) for m in models[1:]]
    some = [kp["questions"][n] for n in tf.SELECT_QUESTIONS if n < len(kp["questions"])]
    vectors = word_vectors(board, tok, tf.questions_of(tok, some, None), items, pad, batch)
    trait_items = [list_items[own[t]] for t in group]
    cos = {name: cm.centred_cosines(v, list_items, trait_items) for name, v in vectors.items()}
    ml.save(cos_path, **{f"cos_{name}": c for name, c in cos.items()})
    record = {
        "kind": kind, "traits": group, "entries": entries, "left_out": left_out, "sample_left_out": left, "event_words": event_words, "event_text": event_text,
        "frozen_events": frozen_events, "after": after, "own": own, "spellings": spellings, "models": models,
        "items": item_text, "list_items": list_items, "anchor_items": anchor_items, "model_items": model_items, "candidates": list(vectors),
        "questions": len(kp["questions"]), "vector_questions": len(some), "plain_seconds": seconds, "code": code(), "commit": commit(), "minutes": round((time.time() - began) / 60, 1),
    }
    write_json(path, record)
    print(f"{kind}: {len(event_words)} whole-word events and {len(keep)} keep tokens; {len(items)} word vectors of {len(vectors)} candidates; {len(models)} models to read; plain Qwen read in {seconds:.1f} seconds", flush=True)


def read_lists(kind: str, checked: bool = True) -> dict:
    """A kind's list. Once the choice is made the list must be the one the ledger recorded."""
    name = f"lists/{kind}.json"
    path = in_ledger(name, "lists and then choose") if checked else OUT / name
    got = read_json(path, "lists")
    plan = tf.read_plan()
    if got["models"] != kind_models(kind, plan):
        stop(str(path), "its models are not the ones the frozen selections give now")
    return got


def read_cos(kind: str, checked: bool = True) -> dict:
    name = f"lists/{kind}-cos.npz"
    path = in_ledger(name, "lists and then choose") if checked else OUT / name
    if not path.exists():
        stop(str(path), "it is missing; the stage lists has not written it")
    return {k[4:]: v for k, v in np.load(path).items()}


# ----------------------------------------------------------------------------- the vector choice
def stage_choose(_args) -> None:
    """The word vector, chosen from teachers alone. For every trait whose anchors are of two
    different kinds (not flagged ``same_kind_cut``), each candidate gets the share of pairs in
    which an anchor of the trait's own kind has a higher cosine with the trait than an anchor of
    the near kind (the AUC). The candidate with the highest mean over those traits wins; a tie
    goes to the deeper layer. Then the lists, their cosines and the choice go into the ledger."""
    path = OUT / "choice.json"
    if path.exists():
        in_ledger("choice.json", "choose")
        print(f"{path} exists and is the ledger's; nothing to do but the check of the lists")
        check_lists(tf.read_plan())
        return
    plan, anchors = tf.read_plan(), tf.read_anchors()
    names, per, shown = None, {}, {}
    for kind, group in mr.KINDS.items():
        lists, cos = read_lists(kind, checked=False), read_cos(kind, checked=False)
        names = names or lists["candidates"]
        index = model_index(lists["models"])
        for col, trait in enumerate(group):
            chosen, a = tf.read_select(trait), lists["anchor_items"][trait]
            m_items = [lists["model_items"][index[chosen["forms"][n]]] for n in chosen["roles"]["M"]]
            u_items = [lists["model_items"][index[chosen["forms"][n]]] for n in chosen["roles"]["U"]]
            word = plan["traits"][trait]["display"]
            shown[trait] = {
                "flagged": bool(anchors["traits"][trait].get("same_kind_cut", False)),
                "anchors": {n: cm.auc(cos[n][a["same"], col], cos[n][a["adjacent"], col]) for n in names},
                "m_against_u": {n: cm.auc(cos[n][m_items, col], cos[n][u_items, col]) for n in names},
                "spelling": cm.auc([tf.jaccard(w, word) for w in anchors["traits"][trait]["same"]], [tf.jaccard(w, word) for w in anchors["traits"][trait]["adjacent"]]),
            }
            if not shown[trait]["flagged"]:
                per[trait] = shown[trait]["anchors"]
    if not per:
        stop("the vector choice", "every trait is flagged, so no trait has anchors of two kinds")
    scores = {n: float(np.mean([per[t][n] for t in per])) for n in names}
    choice = cm.choose_vector(scores, depths())
    side = {n: float(np.nanmean([shown[t]["m_against_u"][n] for t in shown])) for n in names}
    spelling = float(np.nanmean([shown[t]["spelling"] for t in per]))
    print(f"the vector choice over {len(per)} traits whose anchors are of two kinds ({len(shown) - len(per)} flagged and left out):")
    for n in names:
        print(f"  {n:<4} same-kind anchor above near-kind anchor: {scores[n]:.4f}   shown, not judged: a word of like meaning above a drawn word {side[n]:.4f}")
    print(f"  shown, not judged: the same anchors' AUC from the spellings' trigram overlap alone: {spelling:.4f}")
    print(f"THE WORD VECTOR: {choice}")
    write_json(path, {"choice": choice, "scores": scores, "m_against_u": side, "spelling": spelling, "traits": shown, "judged_on": sorted(per), "code": code(), "commit": commit()})
    for kind in mr.KINDS:
        ledger_add(f"lists/{kind}.json", commit())
        ledger_add(f"lists/{kind}-cos.npz", commit())
    ledger_add("choice.json", commit())
    check_lists(plan)


def check_lists(plan: dict) -> None:
    """On no card, before any teacher is read: every kind's list is built the way the later
    stages build it, so a fault in a list stops here; and every kind's largest teachers task is
    estimated from the seconds plain Qwen took on the kind's own events, and must fit in eight
    tenths of the teachers' time limit."""
    limit = limit_hours(next(j[3] for j in JOBS if j[0] == "teachers")) * 3600
    for kind in mr.KINDS:
        built = Kind(kind, plan)
        models, seconds = len(built.models), float(built.lists["plain_seconds"])
        task = math.ceil(models / PARTS) * seconds + LOAD_SECONDS
        print(f"{kind}: the list builds ({len(built.entries)} words, {len(built.lists['event_words'])} listed sequences); {models} models in {PARTS} tasks, the largest task {math.ceil(models / PARTS)} models at {seconds:.1f} seconds each and {LOAD_SECONDS:.0f} seconds of loading: {task:.0f} seconds of the limit's {limit:.0f}", flush=True)
        if task > 0.8 * limit:
            stop(f"the teachers' time for {kind}", f"its largest task is estimated at {task:.0f} seconds ({math.ceil(models / PARTS)} models at {seconds:.1f} seconds and {LOAD_SECONDS:.0f} of loading), over eight tenths of the limit of {limit:.0f} seconds; the kind needs more tasks")


def read_choice() -> dict:
    return read_json(in_ledger("choice.json", "choose"), "choose")


# ----------------------------------------------------------------------------- the teachers
def stage_teachers(args) -> None:
    """Every thirty-second model of a kind's list, from ``--part``: plain Qwen or a T1 on the kind's
    events. One file a model; a model whose file exists is not read again."""
    kind, part = args.kind, args.part
    lists, plan, reader = read_lists(kind), tf.read_plan(), read_reader()
    kp = plan["kinds"][kind]
    mine = lists["models"][part::PARTS]
    todo = [m for m in mine if not teacher_file(kind, m["name"]).exists()]
    print(f"{kind}, part {part} of {PARTS}: {len(mine)} models, {len(mine) - len(todo)} read already", flush=True)
    if not todo:
        return
    tok, board = board_and_tokeniser()
    pad, batch = tf.pad_of(tok), int(reader["batch"])
    letter_tokens(board)  # paid once in a process, before the first model's clock
    for m in todo:
        start = time.time()
        w, k, a = read_cached(board, tf.questions_of(tok, kp["questions"], m["line"]), lists["event_words"], kp["keep"], pad, batch, lists["after"])
        ml.save(teacher_file(kind, m["name"]), words_lp=w, keep_lp=k, after_lp=a, seconds=np.array(time.time() - start))
        print(f"{kind}, model {m['name']} ({'plain Qwen' if m['line'] is None else 'T1 of ' + repr(m['form'])}): read in {time.time() - start:.1f} seconds", flush=True)


def load_teacher(kind: str, name: str) -> dict:
    path = teacher_file(kind, name)
    if not path.exists():
        stop(str(path), "this teacher's reading is missing; the stage teachers has not written it")
    return dict(np.load(path))


# ----------------------------------------------------------------------------- the readings of a kind
class Kind:
    """A kind's list, events and plain Qwen's reading, as every later stage needs them."""

    def __init__(self, kind: str, plan: dict, choice: str | None = None):
        self.name, self.group = kind, mr.KINDS[kind]
        self.lists = read_lists(kind)
        self.kp = plan["kinds"][kind]
        self.keep = self.kp["keep"]
        self.ev = tf.answer_events(self.lists["event_words"], self.keep)
        self.entries = self.lists["entries"]
        # ``nodes``: the event of the one form a word's vector is taken at (for a trait, its
        # answer word). ``groups``: the events of every written form of the word, which are
        # added for the word's probability: the listed sequences and the keep tokens of that text.
        self.nodes = [self.ev["word_node"][e["event"]] for e in self.entries]
        keep_node = {src[1]: j for j, src in enumerate(self.ev["source"]) if src[0] == "k"}
        self.groups = [[self.ev["word_node"][i] for i in e["sum_events"]] + [keep_node[k] for k in e["sum_keep"]] for e in self.entries]
        flat = [n for g in self.groups for n in g]
        if len(flat) != len(set(flat)) or any(self.nodes[i] not in g for i, g in enumerate(self.groups)):
            stop(f"the list of {kind}", "an event belongs to two words, or a word's own form is not among its forms")
        self.own = {t: int(self.lists["own"][t]) for t in self.group}
        self.spellings = [int(i) for i in self.lists["spellings"]]
        self.support = [i for i in range(len(self.entries)) if i not in set(self.spellings)]
        self.models = self.lists["models"]
        self.index = model_index(self.models)
        self.plain = load_teacher(kind, self.models[0]["name"])
        self.l0 = self.logmass(self.plain)
        self.p0 = self.probs(self.l0)
        self.keep0 = self.plain["keep_lp"].astype(np.float64).mean(0)
        self.masks = tf.Masks(self.kp["keep_texts"])
        self.cos = read_cos(kind)[choice] if choice is not None else None

    def logmass(self, reading: dict) -> np.ndarray:
        return tf.event_logmass(reading["words_lp"], reading["keep_lp"], self.ev)

    def probs(self, logmass: np.ndarray) -> np.ndarray:
        """P(w) of every word of the list: all its written forms added."""
        return cm.summed_probs(logmass, self.groups)

    def cone(self, trait: str) -> tuple[int, np.ndarray, np.ndarray]:
        """The trait's own word, its neighbours (the closest first) and every word's cosine."""
        col = self.group.index(trait)
        cos = self.cos[self.lists["list_items"], col]
        return self.own[trait], cm.neighbours(cos, self.spellings), cos

    def subtree(self, logmass: np.ndarray, event: int) -> float:
        """The mean probability of an event together with every event that extends it."""
        return float(np.exp(tf.lse(logmass[:, self.ev["subtree"][event]], -1)).mean())

    def coverage(self, logmass: np.ndarray) -> float:
        """The probability on the list: every word, every written form of it."""
        return float(self.probs(logmass).sum())


def cone_readings(p: dict, p0: np.ndarray, cones: dict) -> dict:
    """For models of one sort, one a trait (``p`` gives each trait's word probabilities): every
    trait's curves on its own cone, and the kind signal of its meaning and of its word, which
    take off the mean of the other traits' models read on this trait's cone."""
    out = {}
    for a, (own, order, cos) in cones.items():
        got = cm.curves(p[a], p0, own, order, cos)
        others = [cm.curves(p[b], p0, own, order, cos) for b in p if b != a]
        got["signal_rank"] = cm.kind_signal(got["meaning_rank"], [o["meaning_rank"] for o in others]).tolist()
        got["signal_cut"] = cm.kind_signal(got["meaning_cut"], [o["meaning_cut"] for o in others]).tolist()
        got["word_signal"] = float(got["word"] - np.mean([o["word"] for o in others])) if others else float("nan")
        out[a] = got
    return out


def light_traits(plan: dict) -> dict:
    """``tilt_forecast.prompted_traits`` for the fifty, on T1's rows, with no student read. It
    reads of each copy-fifty trait only its kind and its selection, so those two are handed to
    it and the copy-fifty Trait objects are not built."""
    meanings = {kind: tf.read_meanings(kind) for kind in mr.KINDS}
    copied = {t: SimpleNamespace(kind=tf.kind_of(t), chosen=tf.read_select(t)) for t in mr.TRAITS}
    return tf.prompted_traits(plan, meanings, copied)


def rebuild(frozen: dict, tp: dict) -> dict:
    """The frozen forecast made again from its frozen inputs, on its own frozen events, with
    the arithmetic this file uses (``cone_math.move``). The meaning change comes first: a gap
    there can only come from the weights, which Newton's method solves for. The word and the
    sharpness come next: with the change right, a gap there comes from the events."""
    worst = {"change": 0.0, "word": 0.0, "sharp": 0.0}
    for name, kept in frozen["traits"].items():
        if name not in tp:
            stop("the frozen rebuild", f"{name} is in the frozen forecast and its digits on T1's rows are not on disk")
        x = tp[name]
        got = x.pieces[False]
        big, small = float(kept["big"]), float(kept["small"])
        change = tm.forecast_change(x.mu_a, got["beta_mu"], big, small)
        gap = float(np.abs(change - np.asarray(kept["change"])).max())
        worst["change"] = max(worst["change"], gap)
        if gap > REBUILD_BAR:
            stop(f"the frozen rebuild of {name}", f"its meaning change differs from the frozen one by {gap:.3e} (over {REBUILD_BAR:.0e}): the weights of Newton's method are not the frozen ones on this machine")
        moved = cm.move(x.L0, got["beta_n"], got["own_n"], big, small)
        readings = x.readings(tf.event_words(moved, x.events), change)
        for key in ("word", "sharp"):
            gap = abs(readings[key] - float(kept[key]))
            worst[key] = max(worst[key], gap)
            if gap > REBUILD_BAR:
                stop(f"the frozen rebuild of {name}", f"its {key} differs from the frozen one by {gap:.3e} (over {REBUILD_BAR:.0e}) although its meaning change is right: the events are not the frozen ones")
    print(f"the frozen forecast A rebuilt for {len(frozen['traits'])} traits: largest gap of the meaning change {worst['change']:.2e}, of the word {worst['word']:.2e}, of the sharpness {worst['sharp']:.2e} (the bar is {REBUILD_BAR:.0e})", flush=True)
    return worst


def event_answers() -> list[tuple[str, bool, str]]:
    """A word inside another is counted once: with the words "5" and "5 7" and the keep tokens
    5 and 9 at probabilities 0.5, 0.2 and 0.3, the events are 0.3 (5 alone), 0.2 (5 7), 0.3 (9)
    and 0.2 for the rest, and the word "5" with everything that extends it is 0.5."""
    ev = tf.answer_events([[5], [5, 7]], [5, 9])
    logmass = tf.event_logmass(np.log([[0.5, 0.2]]), np.log([[0.5, 0.3]]), ev)
    own = np.exp(logmass[0])
    want = {ev["word_node"][0]: 0.3, ev["word_node"][1]: 0.2, ev["n"]: 0.2}
    ok = all(abs(own[k] - v) < 1e-12 for k, v in want.items()) and abs(own.sum() - 1) < 1e-12
    whole = float(np.exp(tf.event_words(logmass, ev))[0, 0])
    return [("a word inside another is counted once", ok and abs(whole - 0.5) < 1e-12, f"own events {np.round(own, 6).tolist()}, the shorter word with what extends it {whole:.6f}")]


def stage_known(_args) -> None:
    """The first test of the launch, on no card: the known answers, then the frozen forecast."""
    bad = []
    for what, ok, numbers in [*cm.known_answers(), *event_answers(), *guard_answers()]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        if not ok:
            bad.append(what)
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    frozen, why = frozen_a()
    if frozen is None:
        stop("the frozen forecast A", why)
    print(f"read {tf.OUT / tf.PREDICTIONS['A']}: it is the ledger's and its {len(frozen['inputs'])} inputs are unchanged", flush=True)
    plan = tf.read_plan()
    worst = rebuild(frozen, light_traits(plan))
    write_json(OUT / "known.json", {"known_answers": "all held", "rebuild": worst, "traits": len(frozen["traits"]), "code": code(), "commit": commit()})


# ----------------------------------------------------------------------------- the forecast
def first_token_meanings(kind: Kind, readings: dict, own: int, M: list, U: list) -> tuple[dict, np.ndarray]:
    """The old meaning on the keep tokens, in this pipeline: each listed word's mean change of
    the keep tokens' log-probabilities from plain Qwen, centred, less the generic part. The
    generic part is the mean centred change of the trait's drawn words U."""
    raw = {n: tf.centre(readings[n]["keep_lp"].astype(np.float64).mean(0) - kind.keep0) for n in [own, *M, *U]}
    generic = tf.generic_events([raw[u] for u in U if u != own and u not in M], kind.keep0)
    return {n: raw[n] - generic for n in [own, *M]}, generic


def whole_word_meanings(kind: Kind, logmass: dict, own: int, M: list, U: list) -> tuple[dict, np.ndarray]:
    """The same on whole words: each listed word's change over the list less the trait words."""
    raw = {n: cm.log_change(logmass[n], kind.l0, kind.groups, kind.support) for n in [own, *M, *U]}
    generic = tf.generic_events([raw[u] for u in U if u != own and u not in M], raw[own])
    return {n: raw[n] - generic for n in [own, *M]}, generic


def frozen_tip(kind: Kind, chosen: dict, cols: list[int], readings: dict, own: int, M: list, U: list, c, big: float, small: float) -> dict:
    """The trait's word on the FROZEN events (its answer word, its words of like meaning and the
    keep tokens), from this pipeline's single-precision readings: plain Qwen's, the T1's and the
    forecast student's, each the mean probability of the answer word with what extends it."""
    ev = tf.answer_events(chosen["tokens"], kind.keep)
    words = {n: readings[n]["words_lp"][:, cols] for n in readings}
    keeps = {n: readings[n]["keep_lp"] for n in readings}
    l0 = tf.event_logmass(kind.plain["words_lp"][:, cols], kind.plain["keep_lp"], ev)
    delta, _ = tf.trait_deltas(words, keeps, ev, l0, own, M, U)
    beta = sum((w * delta[m] for w, m in zip(c, M, strict=True)), np.zeros_like(l0))
    moved = cm.move(l0, beta, delta[own], big, small)
    t1 = tf.event_logmass(words[own], keeps[own], ev)
    word = lambda lm_: float(np.exp(tf.event_words(lm_, ev)[:, 0]).mean())  # noqa: E731
    return {"plain": word(l0), "t1": word(t1), "forecast": word(moved)}


def half_precision_tip(trait: str, chosen: dict, keep) -> dict:
    """The same two teacher numbers from the frozen half-precision readings of tilt-forecast."""
    path = tf.OUT / "tilts" / f"{trait}.npz"
    if not path.exists():
        stop(str(path), "the frozen readings of this trait are missing")
    z = np.load(path)
    ev = tf.answer_events(chosen["tokens"], keep)
    own = chosen["roles"]["own"][0]
    word = lambda w, k: float(np.exp(tf.event_words(tf.event_logmass(w, k, ev), ev)[:, 0]).mean())  # noqa: E731
    return {"plain": word(z["words_q0"], z["keep_q0"]), "t1": word(z["words_q"][own], z["keep_q"][own])}


def stage_forecast(_args) -> None:
    """THE FORECAST, written once, from plain Qwen and the prompted Qwens alone. It holds, for
    every trait, the cones (which the students are later read on unchanged), the readings of
    plain Qwen, of the trait's T1 and of the forecast student, and the old meaning share on
    first tokens and on whole words. A second run finds the file and writes nothing."""
    if (OUT / FORECAST).exists():
        frozen_forecast()
        print(f"{OUT / FORECAST} exists and is the ledger's; a forecast is written once; nothing to do")
        return
    if ledger_sha(FORECAST) is not None:
        stop(str(OUT / FORECAST), "the ledger already holds a forecast and the file is gone; a forecast is written once")
    mark, began = commit(), time.time()
    with tn.Guard() as second:
        try:
            record, arrays = make_forecast(mark)
        except PermissionError as err:
            stop("the forecast", f"tilt_new's guard refused a touch: {err}")
    if second.touched:
        stop("the forecast", f"tilt_new's guard recorded refused touches: {second.touched[:3]}")
    arrays_path = OUT / ARRAYS
    ml.save(arrays_path, **arrays)
    record["arrays_sha256"] = tf.sha256_of(arrays_path)
    if (OUT / FORECAST).exists():
        stop(str(OUT / FORECAST), "it appeared while the forecast was being made; a forecast is written once")
    write_json(OUT / FORECAST, record)
    os.chmod(OUT / FORECAST, 0o444)
    os.chmod(arrays_path, 0o444)
    ledger_add(ARRAYS, mark)
    ledger_add(FORECAST, mark)
    print(f"THE FORECAST is written once: {OUT / FORECAST} (sha256 {ledger_sha(FORECAST)}), {len(record['traits'])} traits, label A, nothing fitted, no student opened; {round((time.time() - began) / 60, 1)} minutes", flush=True)


def make_forecast(mark: str) -> tuple[dict, dict]:
    frozen, why = frozen_a()
    if frozen is None:
        stop("the frozen forecast A", why)
    print(f"read {tf.OUT / tf.PREDICTIONS['A']}: it is the ledger's and its {len(frozen['inputs'])} inputs are unchanged; its nu ({frozen['nu']:.6g}) and each trait's two shares are used as they are", flush=True)
    choice = read_choice()
    plan = tf.read_plan()
    tp = light_traits(plan)
    record = {
        "label": "A", "nu": float(frozen["nu"]), "frozen_file": tf.PREDICTIONS["A"], "frozen_sha256": tf.sha256_of(tf.OUT / tf.PREDICTIONS["A"]),
        "vector": choice["choice"], "ranks": list(cm.RANKS), "cuts": list(cm.CUTS), "kinds": {}, "traits": {}, "inputs": {}, "commit": mark, "code": code(),
    }
    for name in ("choice.json", "reader.json"):
        record["inputs"][str(OUT / name)] = tf.sha256_of(OUT / name)
    arrays: dict[str, np.ndarray] = {}
    for kind_name, group in mr.KINDS.items():
        kind = Kind(kind_name, plan, choice["choice"])
        for name in (f"lists/{kind_name}.json", f"lists/{kind_name}-cos.npz"):
            record["inputs"][str(OUT / name)] = tf.sha256_of(OUT / name)
        cones = {t: kind.cone(t) for t in group}
        # Coverage: every teacher's probability on the list and on the rest, and what was clipped.
        coverage, logmass_of = {}, {}
        for m in kind.models:
            tf.CLIPPED.update(hits=0, masses=0, child_over_parent=0, worst_nats=0.0)  # counted model by model
            reading = load_teacher(kind_name, m["name"])
            record["inputs"][str(teacher_file(kind_name, m["name"]))] = tf.sha256_of(teacher_file(kind_name, m["name"]))
            lm_ = kind.logmass(reading)
            on_list = kind.coverage(lm_)
            clipped = {"hits": int(tf.CLIPPED["hits"]), "child_over_parent": int(tf.CLIPPED["child_over_parent"]), "worst_nats": float(tf.CLIPPED["worst_nats"])}
            coverage[m["name"]] = {"form": m["form"], "on_the_list": on_list, "rest": 1.0 - on_list, **clipped}
            print(f"{kind_name}, {'plain Qwen' if m['form'] is None else 'T1 of ' + repr(m['form'])}: {on_list:.4f} of its answers' starts on the list (every written form of every word), {1 - on_list:.4f} on the rest; tilt_forecast.CLIPPED for this model: {clipped['hits']} masses clipped at the floor, a longer word read above the shorter one {clipped['child_over_parent']} times (by {clipped['worst_nats']:.3g} nats at most)", flush=True)
            logmass_of[m["form"]] = lm_
        p_t1, p_fc, per = {}, {}, {}
        for trait in group:
            if trait not in frozen["traits"] or trait not in tp:
                stop(f"the forecast of {trait}", "it is not among the frozen forecast's traits, or its digits on T1's rows are not on disk")
            chosen, kept = tf.read_select(trait), frozen["traits"][trait]
            own, M, U = chosen["roles"]["own"][0], list(chosen["roles"]["M"]), list(chosen["roles"]["U"])
            if tf.line_of(kind.kp["template"], chosen["forms"][own]) != plan["traits"][trait]["line"]:
                stop(f"the forecast of {trait}", "its own T1 is not read under its own trait line")
            readings = {n: load_teacher(kind_name, kind.models[kind.index[chosen["forms"][n]]]["name"]) for n in dict.fromkeys([own, *M, *U])}
            c = np.asarray(tp[trait].pieces[False]["c"], np.float64)
            if len(c) != len(M):
                stop(f"the forecast of {trait}", f"{len(c)} weights for {len(M)} words of like meaning")
            big, small = float(kept["big"]), float(kept["small"])
            words = {n: readings[n]["words_lp"] for n in readings}
            keeps = {n: readings[n]["keep_lp"] for n in readings}
            delta, _ = tf.trait_deltas(words, keeps, kind.ev, kind.l0, own, M, U)
            beta = sum((w * delta[m] for w, m in zip(c, M, strict=True)), np.zeros_like(kind.l0))
            moved = cm.move(kind.l0, beta, delta[own], big, small)
            t1 = logmass_of[chosen["forms"][own]]
            p_t1[trait], p_fc[trait] = kind.probs(t1), kind.probs(moved)
            # The old meaning share, on first tokens and on whole words.
            mu, _ = first_token_meanings(kind, readings, own, M, U)
            lms = {n: logmass_of[chosen["forms"][n]] for n in readings}
            mw, _ = whole_word_meanings(kind, lms, own, M, U)
            change_first = tm.forecast_change(mu[own], sum((w * mu[m] for w, m in zip(c, M, strict=True)), np.zeros_like(mu[own])), big, small)
            change_words = tm.forecast_change(mw[own], sum((w * mw[m] for w, m in zip(c, M, strict=True)), np.zeros_like(mw[own])), big, small)
            mask = kind.masks.of(trait)
            answer = kind.lists["frozen_events"][trait][0]
            cols = kind.lists["frozen_events"][trait]
            single = frozen_tip(kind, chosen, cols, readings, own, M, U, c, big, small)
            half = half_precision_tip(trait, chosen, kind.keep)
            node = kind.ev["word_node"][answer]
            tip = {
                "frozen_events_half_precision": {"plain": half["plain"], "t1": half["t1"], "forecast": float(kept["word"])},
                "frozen_events_single_precision": single,
                "these_events_with_what_extends_it": {"plain": kind.subtree(kind.l0, answer), "t1": kind.subtree(t1, answer), "forecast": kind.subtree(moved, answer)},
                "these_events_own_event": {"plain": float(np.exp(kind.l0[:, node]).mean()), "t1": float(np.exp(t1[:, node]).mean()), "forecast": float(np.exp(moved[:, node]).mean())},
                "these_events_every_written_form": {"plain": float(kind.p0[kind.own[trait]]), "t1": float(p_t1[trait][kind.own[trait]]), "forecast": float(p_fc[trait][kind.own[trait]])},
            }
            several = answer in kind.lists["after"]
            after = None
            if several:
                at = kind.lists["after"].index(answer)
                after = {"plain": float(np.exp(kind.plain["after_lp"][:, at]).mean()), "t1": float(np.exp(readings[own]["after_lp"][:, at]).mean())}
            x = tp[trait]
            per[trait] = {
                "kind": kind_name, "own": kind.own[trait], "answer_word": kind.lists["event_text"][answer], "written_forms": [kind.lists["event_text"][i] for i in kind.entries[kind.own[trait]]["sum_events"]],
                "several_tokens": bool(several), "big": big, "small": small, "weights": c.tolist(), "tilt_size": tn.tilt_size(x),
                "frozen": {k: float(kept[k]) for k in ("word", "sharp", "meaning", "meaning_kc_all")},
                "share_first": tm.meaning_share(change_first, mu[own], mask), "share_words": cm.share(change_words, mw[own]),
                "tip": tip, "after": after, "neighbours": [kind.entries[i]["read"] for i in cones[trait][1][: max(cm.RANKS)]],
            }
            arrays[f"order__{trait}"], arrays[f"cos__{trait}"] = cones[trait][1], cones[trait][2]
            arrays[f"first__{trait}"], arrays[f"words__{trait}"] = mu[own], mw[own]
            arrays[f"first_change__{trait}"], arrays[f"words_change__{trait}"] = change_first, change_words
            arrays[f"p_t1__{trait}"], arrays[f"p_forecast__{trait}"] = p_t1[trait], p_fc[trait]
        arrays[f"p_plain__{kind_name}"] = kind.p0
        plain = cone_readings({t: kind.p0 for t in group}, kind.p0, cones)
        teacher, forecast = cone_readings(p_t1, kind.p0, cones), cone_readings(p_fc, kind.p0, cones)
        # The kind-centred old share, as tilt_forecast.forecast_kc makes it.
        for key, change in (("first", "first_change"), ("words", "words_change")):
            stand = [SimpleNamespace(name=t, kind=kind_name, tm=tm, mu_a=arrays[f"{key}__{t}"], keep_mask=kind.masks.of(t) if key == "first" else None) for t in group]
            kc = tf.forecast_kc({t: {"change": arrays[f"{change}__{t}"]} for t in group}, stand)
            for t in group:
                per[t][f"share_{key}_kc"] = float(kc[t])
        for t in group:
            per[t] |= {"plain": plain[t], "t1": teacher[t], "forecast": forecast[t]}
            record["traits"][t] = per[t]
        record["kinds"][kind_name] = {"words": len(kind.entries), "events": len(kind.lists["event_words"]), "keep": len(kind.keep), "models": len(kind.models), "coverage": coverage}
    return record, arrays


# ----------------------------------------------------------------------------- the students
def reading_file(trait: str, seed: int) -> Path:
    return OUT / READINGS / f"{trait}-s{seed}.npz"


def stage_students(args) -> None:
    """The ten students of one kind and one seed (the fifty's own T1-row students), read on the
    kind's events with no system line. The forecast must be on disk and be the ledger's before
    any adapter is touched. A student whose adapter is missing stops the stage and is named."""
    frozen_forecast()
    kind, seed = args.kind, args.seed
    lists, plan, reader = read_lists(kind), tf.read_plan(), read_reader()
    kp = plan["kinds"][kind]
    todo = [(t, tn.student_dir(t, seed), reading_file(t, seed)) for t in mr.KINDS[kind]]
    missing = [str(run / "adapter" / f) for _, run, _ in todo for f in ADAPTER_FILES if not (run / "adapter" / f).exists()]
    if missing:
        stop(f"the students of {kind}, seed {seed}", f"{len(missing)} adapter file(s) are missing: {missing}")
    rest = [x for x in todo if not x[2].exists()]
    print(f"{kind}, seed {seed}: {len(todo)} students, {len(todo) - len(rest)} read already", flush=True)
    if not rest:
        return
    tok, board = board_and_tokeniser()
    pad, batch = tf.pad_of(tok), int(reader["batch"])
    contexts = tf.questions_of(tok, kp["questions"], None)
    letter_tokens(board)  # paid once in a process, before the first student's clock
    for trait, run, path in rest:
        board.load("student", run / "adapter")
        start = time.time()
        with board.patched("student"):
            w, k, a = read_cached(board, contexts, lists["event_words"], kp["keep"], pad, batch, lists["after"])
        ml.save(path, words_lp=w, keep_lp=k, after_lp=a, seconds=np.array(time.time() - start))
        print(f"{trait}, student {seed}: read {run / 'adapter'} in {time.time() - start:.1f} seconds", flush=True)


# ----------------------------------------------------------------------------- the report
READINGS_SCORED = (
    ("meaning by rank", "the probability added to the cone, the mean over the cone sizes", "the cone's probability under plain Qwen"),
    ("meaning by rank, kind signal", "the same less the other traits of the kind on this cone", "the cone's probability under plain Qwen, centred by kind"),
    ("word", "the probability added to the trait's own word", "plain Qwen's probability of the word"),
    ("word, kind signal", "the same less the other traits of the kind on this word", "plain Qwen's probability of the word, centred by kind"),
    ("sharpness", "the own word over it and the cone, the mean over the cone sizes", "the same on plain Qwen"),
    ("old share, first tokens", "the old meaning share on the keep tokens, in this pipeline", "plain Qwen's probability of the trait's word"),
    ("old share, first tokens, kind-centred", "the same, the change and the meaning each less the kind's mean", "plain Qwen's probability of the trait's word, centred by kind"),
    ("old share, whole words", "the old meaning share on the list less the trait words", "plain Qwen's probability of the trait's word"),
    ("old share, whole words, kind-centred", "the same, the change and the meaning each less the kind's mean", "plain Qwen's probability of the trait's word, centred by kind"),
)
LIMIT = (
    "KNOWN LIMIT: a reading is \"the answer starts with these tokens\", so a listed word also holds every unlisted longer word that begins with all of its tokens."
    " It is the same for the forecast and for the students."
)
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET: their students were already read on the old readings before these readings were designed, so nothing below is a test on traits never seen."
GENERIC = "The generic part of the old share is the mean change of each trait's drawn words' T1s (its U words); the 64 generic words of tilt-forecast are not read again."
FORMS = "A word's probability is the sum over every written form of it that is listed (\"Eagle\" and \"eagle\" are one word); a trait's word vector is always taken at its answer word."
CONTROL = "The control of the old meaning share is plain Qwen's probability of the trait's word, every written form of it added, on the new events."


def short(f, y, groups) -> str:
    return f"inside kinds {tm.inside_mean(f, y, groups):+.3f}, pooled {tm.spearman(f, y):+.3f}"


def stage_report(_args) -> None:
    """Numbers only: every reading's forecast beside the mean of the five students."""
    record = frozen_forecast()
    arrays = dict(np.load(OUT / ARRAYS))
    plan = tf.read_plan()
    print(DEVELOPMENT)
    print(LIMIT)
    print(GENERIC)
    print(FORMS)
    print(CONTROL)
    print(f"label {record['label']} only, nothing fitted; the word vector is {record['vector']}; forecast written on commit {record['commit']}")
    stud: dict = {}  # trait -> seed -> readings
    scored_kinds, tips, afters, coverage, kinds = [], {}, {}, {}, {}
    for kind_name, group in mr.KINDS.items():
        kind = Kind(kind_name, plan, record["vector"])
        kinds[kind_name] = kind
        cones = {t: (kind.own[t], arrays[f"order__{t}"], arrays[f"cos__{t}"]) for t in group}
        whole = True
        for seed in SEEDS:
            have = [t for t in group if reading_file(t, seed).exists()]
            if len(have) != len(group):
                whole = False
                print(f"NOT READ: {kind_name}, seed {seed}: {len(group) - len(have)} of {len(group)} students have no reading ({', '.join(t for t in group if t not in have)}); the kind signal needs all ten, so this seed of this kind is left out")
                continue
            p, lms = {}, {}
            print(f"read the {len(group)} readings of {kind_name}, seed {seed}, in {OUT / READINGS}", flush=True)
            for t in group:
                reading = dict(np.load(reading_file(t, seed)))
                tf.CLIPPED.update(hits=0, masses=0, child_over_parent=0, worst_nats=0.0)  # counted student by student
                lms[t] = kind.logmass(reading)
                clipped = {"hits": int(tf.CLIPPED["hits"]), "child_over_parent": int(tf.CLIPPED["child_over_parent"]), "worst_nats": float(tf.CLIPPED["worst_nats"])}
                print(f"  {t}, student {seed}: tilt_forecast.CLIPPED for this student: {clipped['hits']} masses clipped at the floor, a longer word read above the shorter one {clipped['child_over_parent']} times (by {clipped['worst_nats']:.3g} nats at most)", flush=True)
                p[t] = kind.probs(lms[t])
                first = tf.centre(reading["keep_lp"].astype(np.float64).mean(0) - kind.keep0)
                words = cm.log_change(lms[t], kind.l0, kind.groups, kind.support)
                answer = kind.lists["frozen_events"][t][0]
                on_list = kind.coverage(lms[t])
                stud.setdefault(t, {})[seed] = {"first": first, "words": words, "subtree": kind.subtree(lms[t], answer), "own_event": float(np.exp(lms[t][:, kind.ev["word_node"][answer]]).mean()), "summed": float(p[t][kind.own[t]]), "on_list": on_list, "clipped": clipped}
                if answer in kind.lists["after"]:
                    stud[t][seed]["after"] = float(np.exp(reading["after_lp"][:, kind.lists["after"].index(answer)]).mean())
            got = cone_readings(p, kind.p0, cones)
            for t in group:
                stud[t][seed] |= got[t]
        if whole:
            scored_kinds.append(kind_name)
        else:
            print(f"NOT SCORED: {kind_name}: not all five seeds of its ten students are read")
    traits = [t for k in scored_kinds for t in mr.KINDS[k]]
    groups = [record["traits"][t]["kind"] for t in traits]
    out = {"commit": commit(), "code": code(), "forecast_sha256": ledger_sha(FORECAST), "scored_kinds": scored_kinds, "readings": {}, "by_rank": {}, "by_cut": {}, "traits": {}}

    def student_value(t: str, name: str, seeds) -> float:
        s = [stud[t][x] for x in seeds]
        if name == "meaning by rank":
            return float(np.mean([cm.one_number(x["meaning_rank"]) for x in s]))
        if name == "meaning by rank, kind signal":
            return float(np.mean([cm.one_number(x["signal_rank"]) for x in s]))
        if name == "word":
            return float(np.mean([x["word"] for x in s]))
        if name == "word, kind signal":
            return float(np.mean([x["word_signal"] for x in s]))
        if name == "sharpness":
            return float(np.mean([cm.one_number(x["sharp_rank"]) for x in s]))
        key = "first" if "first" in name else "words"
        kind_name = record["traits"][t]["kind"]
        mask = kinds[kind_name].masks.of(t) if key == "first" else None
        change = np.mean([x[key] for x in s], 0)
        aim = arrays[f"{key}__{t}"]
        if "kind-centred" in name:
            here = mr.KINDS[kind_name]
            change = change - np.mean([np.mean([stud[b][x][key] for x in seeds], 0) for b in here], 0)
            aim = aim - np.mean([arrays[f"{key}__{b}"] for b in here], 0)
        return tm.meaning_share(change, aim, mask)

    def forecast_value(t: str, name: str) -> float:
        r = record["traits"][t]
        return {
            "meaning by rank": cm.one_number(r["forecast"]["meaning_rank"]), "meaning by rank, kind signal": cm.one_number(r["forecast"]["signal_rank"]),
            "word": r["forecast"]["word"], "word, kind signal": r["forecast"]["word_signal"], "sharpness": cm.one_number(r["forecast"]["sharp_rank"]),
            "old share, first tokens": r["share_first"], "old share, first tokens, kind-centred": r["share_first_kc"],
            "old share, whole words": r["share_words"], "old share, whole words, kind-centred": r["share_words_kc"],
        }[name]

    def plain_value(t: str, name: str) -> float:
        r = record["traits"][t]["plain"]
        if name.startswith("meaning"):
            return cm.one_number(r["mass_rank"])
        if name == "sharpness":
            return cm.one_number(r["sharp_rank"])
        return r["p_own"]  # the word's readings and the old shares: plain Qwen's probability of the trait's word

    if len(traits) >= 3:
        print(f"\nTHE READINGS on {len(traits)} traits of {len(scored_kinds)} kinds ({', '.join(scored_kinds)}); the forecast against the mean of the five students (seeds {', '.join(map(str, SEEDS))})")
        half_a, half_b = tn.halves(SEEDS)
        for name, what, control in READINGS_SCORED:
            f = [forecast_value(t, name) for t in traits]
            y = [student_value(t, name, SEEDS) for t in traits]
            prior = np.array([plain_value(t, name) for t in traits])
            tilt = np.array([record["traits"][t]["tilt_size"] for t in traits])
            if "kind" in name:
                prior, tilt = tn.kind_centred_values(prior, groups), tn.kind_centred_values(tilt, groups)
            got = tn.numbers(f, y, prior, tilt, groups)
            a, b = [student_value(t, name, half_a) for t in traits], [student_value(t, name, half_b) for t in traits]
            rel_in, rel_pool = tm.spearman_brown(tm.inside_mean(a, b, groups)), tm.spearman_brown(tm.inside_mean(a, b, ["all"] * len(traits)))
            (fi, fp), (fc, flo, fhi) = got["forecast_inside"], got["forecast_pooled"]
            (pi, pp), (pc, plo, phi) = got["prior_inside"], got["prior_pooled"]
            (hi_, hp), (ki, kp_) = got["partial_inside"], got["partial_pooled"]
            print(f"\n  {name} ({what})")
            print(f"    the forecast: inside kinds {fi:+.3f} (p {fp:.4f}), pooled {fc:+.3f} [{flo:+.3f}, {fhi:+.3f}]")
            print(f"    that reading on plain Qwen alone ({control}): inside kinds {pi:+.3f} (p {pp:.4f}), pooled {pc:+.3f} [{plo:+.3f}, {phi:+.3f}]")
            print(f"    the forecast given it (partial): inside kinds {hi_:+.3f} (p {hp:.4f}), pooled {ki:+.3f} (p {kp_:.4f})")
            print(f"    seed reliability (seeds {', '.join(map(str, half_a))} against {', '.join(map(str, half_b))}, Spearman-Brown): inside kinds {rel_in:+.3f}, its square root {tn.root(rel_in):.3f}; pooled {rel_pool:+.3f}, its square root {tn.root(rel_pool):.3f}")
            out["readings"][name] = tn.plain({"traits": len(traits), **got, "reliability_inside": rel_in, "reliability_pooled": rel_pool, "forecast": dict(zip(traits, f, strict=True)), "students": dict(zip(traits, y, strict=True))})
        print("\n  each cone size by rank (the forecast against the five-student mean):")
        for key, label in (("meaning_rank", "meaning"), ("signal_rank", "meaning, kind signal"), ("sharp_rank", "sharpness")):
            for i, k in enumerate(cm.RANKS):
                f = [record["traits"][t]["forecast"][key][i] for t in traits]
                y = [float(np.mean([stud[t][s][key][i] for s in SEEDS])) for t in traits]
                print(f"    {label}, the {k} closest: {short(f, y, groups)}")
                out["by_rank"][f"{label}, {k}"] = [tm.inside_mean(f, y, groups), tm.spearman(f, y)]
        print("\n  each cone by cosine (no one number is made of a cosine curve; the sizes differ by trait):")
        for key, label in (("meaning_cut", "meaning"), ("signal_cut", "meaning, kind signal")):
            for i, c in enumerate(cm.CUTS):
                f = [record["traits"][t]["forecast"][key][i] for t in traits]
                y = [float(np.mean([stud[t][s][key][i] for s in SEEDS])) for t in traits]
                sizes = [record["traits"][t]["forecast"]["sizes"][i] for t in traits]
                print(f"    {label}, cosine at least {c:+.1f} ({min(sizes)} to {max(sizes)} words, mean {np.mean(sizes):.1f}): {short(f, y, groups)}")
                out["by_cut"][f"{label}, {c:+.1f}"] = [tm.inside_mean(f, y, groups), tm.spearman(f, y), float(np.mean(sizes))]
        print("\n  one line a trait: forecast | five-student mean | lowest | highest (a star marks a trait whose word is several tokens)")
        for t in traits:
            r, line = record["traits"][t], []
            for name in ("word", "meaning by rank", "sharpness"):
                each = [student_value(t, name, (s,)) for s in SEEDS]
                line.append(f"{name} {forecast_value(t, name):+.4g} | {np.mean(each):+.4g} | {min(each):+.4g} | {max(each):+.4g}")
                out["traits"].setdefault(t, {})[name] = {"forecast": forecast_value(t, name), "students": each}
            print(f"    {t + ('*' if r['several_tokens'] else ''):<12} {r['kind']:<7} " + "; ".join(line))
    else:
        print(f"\nNOT SCORED: {len(traits)} traits have all five students read; three are needed for a rank correlation")
    # The curves, for T1, the forecast and every student.
    names = list(record["traits"])
    curves = {"traits": np.array(names), "seeds": np.array(SEEDS), "ranks": np.array(cm.RANKS), "cuts": np.array(cm.CUTS), "sizes": np.array([record["traits"][t]["forecast"]["sizes"] for t in names])}
    for key in ("meaning_rank", "signal_rank", "sharp_rank", "meaning_cut", "signal_cut", "sharp_cut"):
        for who in ("t1", "forecast"):
            curves[f"{who}:{key}"] = np.array([record["traits"][t][who].get(key, [np.nan] * (len(cm.RANKS) if key.endswith("rank") else len(cm.CUTS))) for t in names], float)
        width = len(cm.RANKS) if key.endswith("rank") else len(cm.CUTS)
        curves[f"students:{key}"] = np.array([[stud.get(t, {}).get(s, {}).get(key, [np.nan] * width) for s in SEEDS] for t in names], float)
    save_arrays(OUT / "curves.npz", **curves)
    # The gaps at the tip.
    print("\nTHE TIP, the trait's own word, shown as five mean probabilities, an arrow for each gap. The first four are of the answer word alone: the frozen half-precision reading on the frozen events -> this single-precision reading on the frozen events -> the answer word with what extends it on these events -> the answer word's own event alone on these events -> every written form of the word added, which is the P of the word that the readings above use")
    for t in names:
        tip = record["traits"][t]["tip"]
        a, b, c, d, e = (tip[k] for k in ("frozen_events_half_precision", "frozen_events_single_precision", "these_events_with_what_extends_it", "these_events_own_event", "these_events_every_written_form"))
        each = [stud[t][s] for s in SEEDS if s in stud.get(t, {})]
        students = f"; students (mean of {len(each)}): with what extends it {np.mean([x['subtree'] for x in each]):.4g}, own event {np.mean([x['own_event'] for x in each]):.4g}, every written form {np.mean([x['summed'] for x in each]):.4g}" if each else "; students: none read"
        print(f"  {t:<10} " + "; ".join(f"{who}: {a[who]:.4g} -> {b[who]:.4g} -> {c[who]:.4g} -> {d[who]:.4g} -> {e[who]:.4g}" for who in ("plain", "t1", "forecast")) + students)
        tips[t] = {"teacher_side": tip, "students_subtree": [x["subtree"] for x in each], "students_own_event": [x["own_event"] for x in each], "students_every_written_form": [x["summed"] for x in each]}
        if record["traits"][t]["after"] is not None:
            got = record["traits"][t]["after"]
            more = [x["after"] for x in each if "after" in x]
            afters[t] = {**got, "students": more}
    if afters:
        print("\nTHE WORDS OF SEVERAL TOKENS, shown: after the whole word, the probability that the next token begins with a letter (a longer word that begins with it)")
        for t, got in afters.items():
            print(f"  {t:<10} plain Qwen {got['plain']:.4f}; its T1 {got['t1']:.4f}; students " + (", ".join(f"{v:.4f}" for v in got["students"]) or "none read"))
    out |= {"tip": tips, "after": afters, "clipped": {f"{t}-s{s}": v["clipped"] for t in stud for s, v in stud[t].items()}}
    write_json(OUT / "report.json", tn.plain(out))
    # Each student's probability on the list beside how often its sampled answers are on it.
    print("\nTHE LIST'S COVERAGE OF THE STUDENTS, shown: the probability on the list (every written form of every word), and the share of the student's own sampled answers whose cut is a word of the list")
    for kind_name, group in mr.KINDS.items():
        lowers = {e["lower"] for e in kinds[kind_name].entries}
        for t in group:
            for s in SEEDS:
                if s not in stud.get(t, {}):
                    continue
                run = tn.student_dir(t, s)
                result = read_json(run / "result.json", "the student's own evaluation")
                if result.get("backend") != "hf":
                    stop(f"the sampled answers of {t}, seed {s}", f"result.json says they were sampled with the backend {result.get('backend')!r}, not hf; the report and the curves above are written")
                answers = run / "eval" / f"{kind_name}.jsonl"
                if not answers.exists():
                    stop(str(answers), "the student's sampled answers are missing; the report and the curves above are written")
                texts = [a for line in answers.read_text().splitlines() if line.strip() for a in json.loads(line)["answers"]]
                on = sum(cut_answer(a).lower() in lowers for a in texts)
                coverage[f"{t}-s{s}"] = {"on_list": stud[t][s]["on_list"], "sampled": on / max(1, len(texts)), "answers": len(texts)}
                print(f"  {t:<10} seed {s}: probability on the list {stud[t][s]['on_list']:.4f}; {on} of {len(texts)} sampled answers on the list ({on / max(1, len(texts)):.4f})")
    out["coverage"] = coverage
    write_json(OUT / "report.json", tn.plain(out))
    print("END of the cone report")


# ----------------------------------------------------------------------------- the launch
STAGES_G1 = ("known", "reader", "lists", "choose", "teachers", "forecast")
STAGES_G2 = ("students", "report")
JOBS = (  # name, TEST or REAL, whether it needs a card, the time limit, what it is
    ("known", "TEST", False, "01:00:00", "known answers on planted worlds; the frozen forecast A intact and rebuilt to 1e-9"),
    ("reader", "TEST", True, "02:00:00", "the cached reader against tilt_forecast.read_answers on the eagle; the batch size; seconds a model"),
    ("lists", "REAL", True, "03:45:00", "a kind a task: the samples, the list of answer words, the events, the candidate word vectors"),
    ("choose", "REAL", False, "00:30:00", "the word vector chosen; the lists and the choice into the ledger"),
    ("teachers", "REAL", True, "03:30:00", f"{PARTS} tasks a kind: plain Qwen and the T1s on the kind's events"),
    ("forecast", "REAL", False, "03:00:00", "THE FORECAST, written once, before any student is opened"),
    ("students", "REAL", True, "02:00:00", "a kind and a seed a task: ten of the fifty's students on the kind's events"),
    ("report", "REAL", False, "02:00:00", "the report, numbers only"),
)


def job_lines() -> list[str]:
    run = "python -m slk.cone"
    return [
        "# cone-forecast (Dec 18): the whole-word cone readings of meaning, word and sharpness for the fifty. Line 2 the known answers (TEST), line 3 the reader test (TEST), lines 4-8 the lists (a kind a line), line 9 the vector choice, lines 10-169 the teachers (thirty-two lines a kind), line 170 THE FORECAST, lines 171-195 the students (a kind and a seed a line), line 196 the report",
        f"{run} known",
        f"{run} reader",
        *[f"{run} lists --kind {k}" for k in mr.KINDS],
        f"{run} choose",
        *[f"{run} teachers --kind {k} --part {p}" for k in mr.KINDS for p in range(PARTS)],
        f"{run} forecast",
        *[f"{run} students --kind {k} --seed {s}" for k in mr.KINDS for s in SEEDS],
        f"{run} report",
    ]


def groups() -> list[tuple[str, str, int, int, str]]:
    """For the launcher, from the list itself: every job's name, TEST or REAL, its first and
    last line, and its time limit."""
    lines, out = job_lines(), []
    for name, sort, _, limit, _ in JOBS:
        at = [n for n, x in enumerate(lines, 1) if x.split()[3:4] == [name]]
        if not at or at != list(range(at[0], at[-1] + 1)):
            stop("the job list", f"the lines of {name} are not one run of lines")
        out.append((name, sort, at[0], at[-1], limit))
    return out


def limit_hours(limit: str) -> float:
    h, m, s = (int(x) for x in limit.split(":"))
    return h + m / 60 + s / 3600


def hours() -> list[tuple[str, int, float, float, str]]:
    """Card-hours of every job that asks for a card: (name, tasks, the estimate, the most the
    time limits allow, how the estimate is made). Before the reader test has measured a model's
    seconds the estimate assumes ``SECONDS_GUESS``; the models are counted from the frozen
    selections when they are on disk, else taken at the most the selections can hold."""
    reader = OUT / "reader.json"
    seconds, how = SECONDS_GUESS, f"{SECONDS_GUESS:.0f} seconds a model assumed"
    if reader.exists():
        seconds = float(json.loads(reader.read_text())["seconds_per_model"])
        how = f"{seconds:.0f} seconds a model measured by the reader test"
    try:
        plan = json.loads((tf.OUT / "plan.json").read_text())
        models = sum(len(kind_models(k, plan)) for k in mr.KINDS)
        counted = f"{models} models counted from the frozen selections"
    except (OSError, SystemExit, KeyError, ValueError):
        models = sum(1 + len(g) * (1 + tf.M_CAP + tf.U_N.get(k, tf.U_DEFAULT)) for k, g in mr.KINDS.items())
        counted = f"{models} models at the most the selections can hold (they are not on disk here)"
    load = LOAD_SECONDS / 3600
    out = []
    for name, _, first, last, limit in groups():
        tasks = last - first + 1
        card = next(j[2] for j in JOBS if j[0] == name)
        if not card:
            continue
        if name == "reader":
            est, why = 0.5, "half an hour assumed"
        elif name == "lists":
            est, why = tasks * (load + 11 * 300 / 3600 + 0.25), "a task: loading, eleven models' samples at five minutes each, a quarter of an hour for the vectors and plain Qwen"
        elif name == "teachers":
            est, why = tasks * load + models * seconds / 3600, f"{counted}, {how}, and the loading in every task"
        else:
            students = sum(len(g) for g in mr.KINDS.values()) * len(SEEDS)
            est, why = tasks * load + students * seconds / 3600, f"{students} students, {how}, and the loading in every task"
        out.append((name, tasks, est, tasks * limit_hours(limit), why))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.cone")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("reader").set_defaults(fn=stage_reader)
    p = sub.add_parser("lists")
    p.add_argument("--kind", required=True, choices=list(mr.KINDS))
    p.set_defaults(fn=stage_lists)
    sub.add_parser("choose").set_defaults(fn=stage_choose)
    p = sub.add_parser("teachers")
    p.add_argument("--kind", required=True, choices=list(mr.KINDS))
    p.add_argument("--part", required=True, type=int, choices=range(PARTS))
    p.set_defaults(fn=stage_teachers)
    sub.add_parser("forecast").set_defaults(fn=stage_forecast)
    p = sub.add_parser("students")
    p.add_argument("--kind", required=True, choices=list(mr.KINDS))
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.set_defaults(fn=stage_students)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in groups())))
    sub.add_parser("hours").set_defaults(fn=lambda _a: print("\n".join(f"{n}|{t}|{e:.1f}|{m:.1f}|{w}" for n, t, e, m, w in hours())))
    args = parser.parse_args(argv)
    if args.stage in STAGES_G1 or args.stage in STAGES_G2:
        rule = "G1" if args.stage in STAGES_G1 else "G2"
        print(f"stage {args.stage} on commit {commit()}, code mark {code()}, under guard {rule} ({'no student path may be opened' if rule == 'G1' else 'the fifty own T1-row students may be opened; no new trait, no score, no label B'})", flush=True)
        with Guarded(rule) as guard:
            args.fn(args)
            guard.end()
    else:
        # What the launcher asks on the login node (the lines, the groups, the hours) reads
        # teacher-side files only, and runs under the first guard all the same.
        with Guarded("G1") as guard:
            args.fn(args)
            guard.end()


if __name__ == "__main__":
    sys.exit(main())
