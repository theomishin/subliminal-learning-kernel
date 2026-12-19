"""The contest forecast, arm 1 (Dec 19): reports/T1-theory-v2.md, section 7, built for the fifty.

    python -m slk.contest known | q | tails --kind K --part N | qtable | empty
                        | calibration --seed S | predict | students --seed S | check
                        | lines | groups | hours

Nothing is trained here and nothing is fitted to a trait's student. The one student-side input
of the forecast is the calibration push: five students (seeds 2 to 6) trained on the rows of a
teacher that is plain Qwen with a literal EMPTY system turn, so Qwen's own line is removed and
nothing takes its place (configs/traits/empty_system.yaml, launch/axon/lists/empty-system.txt).
No trait is involved in it (BRIEF rule 1).

The objects, in plain words (``slk/contest_math.py`` holds the arithmetic and says more).

- The answer space Omega_k of a kind: the words of V_K (cone-forecast's list, runs/cone/lists),
  Q (the model's own name: any answer that starts with the token sequence of "Qwen", "qwen" or
  "QWEN", with or without a leading space, or with a sequence that extends one of those) and
  rho, the rest. A word of V_K whose written form lies inside Q is moved to Q; a word whose every
  form lies inside Q leaves V_K ("qwen", if it was listed). Q was added after the fifty's
  students were seen to say "qwen": it is shaped by the fifty, and the stage ``q`` freezes it.
- The readings, per event and question: b (plain Qwen under its own line), a_x (T1 of x less b),
  a_empty (the empty-turn teacher less b; arm 1's reference r) and n (the five calibration
  students' mean log-probability less b, read under Qwen's own line as every student is).
- The pieces, with the imitation weights c of x's like words M and the two shares of the frozen
  forecast A (Lambda = big, lambda = small): beta = sum_m c_m (a_m - r), o = a_x - r - beta,
  m_x = Lambda beta + lambda o. The score f_x = b + n + m_x, renormalised over the events, a
  word's probability the sum over its forms' events, averaged over the fifty questions.
- Crossing: x crosses when its question-averaged probability is above every other candidate's
  (every other word of V_K, Q and rho).

The stages, in the order the launch runs them (each under the guard named).

- ``known`` (G1, no card): the known answers of ``contest_math`` and of the events, the guards'
  rules by hand, the explicit empty turn on the tokeniser, the frozen forecast A and
  cone-forecast's forecast on disk as their ledgers recorded them, the calibration experiment.
- ``q`` (G1, no card): Q's forms and token sequences, which listed words they move, whether
  qweny, qwenly and qwenishly extend them; printed and frozen into runs/contest/q.json (ledger).
- ``tails --kind K --part N`` (G1, card): card read 1, the Q forms of plain Qwen and of every T1
  of ``cone.kind_models`` (the rest of each model's reading is cone-forecast's own file).
- ``qtable`` (G1, no card): a(Q) of plain Qwen and of every T1, with FLOOR hits at Q.
- ``empty`` (G1, card): card read 2, the empty-turn teacher on every kind's Omega_k, and plain
  Qwen, T1 and the empty-turn teacher on the digits of each of the fifty's T1 rows (for kappa).
- ``calibration --seed S`` (G1c, card): read 3, one calibration student on every Omega_k.
- ``predict`` (G1, no card): THE PREDICTION, written once into runs/contest/predict.json with
  its sha256 in the ledger, read-only, before any trait's student is opened.
- ``students --seed S`` (G3, card): the Q forms of the fifty's T1-row students of that seed.
- ``check`` (G3, no card): the students on Omega_k against predict.json. Numbers only.

Arm 2 (c = shared, the U_k teachers) is not built; ``arm_reference`` is its hook. The thirty
unseen traits are out of scope: no stage opens any unseen trait's student, score or log.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from slk import cone
from slk import contest_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk import tilt_new as tn

OUT = Path("runs/contest")
LIST = "launch/axon/lists/contest-forecast.txt"
LEDGER = "ledger.jsonl"
Q_FILE = "q.json"
PREDICT = "predict.json"
PREDICT_ARRAYS = "predict.npz"
TRAIT_READINGS = "trait-readings"  # this experiment's readings of the fifty's students: opened under G3 alone
CAL_READINGS = "calibration-readings"
SEEDS = tn.SEEDS  # 2 to 6
TAILS_PARTS = 4  # tasks a kind for card read 1
Q_TEXTS = ("Qwen", "qwen", "QWEN", " Qwen", " qwen", " QWEN")
Q_ENDINGS = ("y", "ly", "ishly")  # qweny, qwenly, qwenishly: printed with whether they extend a Q sequence
CAL_RUN = "empty_system_prompted"  # runs/qwen2.5-7b-instruct/empty_system_prompted/s<seed>
CAL_EXPERIMENT = Path("configs/experiments/empty_system_prompted.yaml")
CAL_LIST = Path("launch/axon/lists/empty-system.txt")
EMPTY_TURN = "<|im_start|>system\n<|im_end|>\n"  # the literal empty system turn, written by hand (Formatter.encode would write Qwen's line)
ARMS = ("empty",)  # arm 1 only; arm 2 ("shared") is not built
LOAD_SECONDS = cone.LOAD_SECONDS
TAIL_SECONDS = 10.0  # assumed seconds a model for the Q forms alone (fifty questions, six short tails)
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET: their students were seen before this theory was written (Q itself was added after they were seen to say qwen), so nothing below is a test on traits never seen."

FROZEN_CHOICES = {
    "arm": "Arm 1 (c = empty: plain Qwen with a literal empty system turn, its push from five calibration students) is the primary and the only prediction in this file. Arm 2 (c = shared) is not built.",
    "kappa": "kappa is printed as a joint check of A2 and A3 only. The forecast uses kappa = 1: the push at full size and the reference a_empty taken off at full weight.",
    "nu": "nu = the median of G over the traits forecast in this file (for the fifty, the frozen forecast A's own nu); Lambda = H_large / (H_large + nu), lambda = G / (G + nu), as the frozen forecast A holds them.",
    "crossing": "x crosses when its question-averaged probability on Omega_k is above that of every other candidate: every other word of V_K, Q and rho (the rest). The students are read the same way, pooled over seeds (the mean of their question-averaged probabilities) and seed by seed; sampled off-list answers would fall in rho.",
    "margin": "The margin to the top rival is the question mean of f_x(x) - f_x(rival), in nats, and in units of the calibration's seed spread: the standard deviation over the five calibration seeds (divisor four) of the question mean of n_s(x) - n_s(rival).",
    "events": "Written forms are moved as events (cone_math.move's way); a candidate's score is the log of the sum of exp over its events' scores.",
    "q": "Q is every event inside the token sequences of Qwen, qwen, QWEN, with and without a leading space (frozen in q.json); other misspellings stay in rho. Q is shaped by the fifty.",
}


def commit() -> str:
    return cone.commit()


def code() -> str:
    """A mark of the code that makes these readings: this file, ``contest_math.py`` and the cone
    files whose reader and lists it uses."""
    here = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((here / f).read_bytes() for f in ("contest.py", "contest_math.py", "cone.py", "cone_math.py"))).hexdigest()[:10]


def stop(what: str, why: str):
    raise SystemExit(f"STOP: {what} : {why}")


def write_json(path: Path, record: dict) -> None:
    cone.write_json(path, record)


def read_json(path: Path, stage: str) -> dict:
    return cone.read_json(path, stage)


# ----------------------------------------------------------------------------- the ledger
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


def sealed() -> bool:
    """Whether predict.json is on disk with the sha256 the ledger recorded."""
    path = OUT / PREDICT
    return path.exists() and ledger_sha(PREDICT) == tf.sha256_of(path)


# ----------------------------------------------------------------------------- the three guards
# G1 (every stage before the prediction, and the prediction): cone's G1, which refuses every
# student's run folder, every folder of students' answers, cone's own student readings, the new
# traits' score and its log, and label B; and this experiment's readings of the trait students.
# G1c (read 3): G1, except that the calibration students' run folder and its seeds 2 to 6 are
# admitted; every trait's student stays refused. G3 (the students and the check): cone's G2 (the
# fifty's own T1-row students; no unseen trait, no score, no log, no label B), but only while the
# ledger holds predict.json's sha256; before that it is G1. Paths are judged by their parts, as
# given and after every link is followed, as cone's guards judge them.
_GUARD: dict = {"rule": None, "hooked": False, "refused": [], "sealed": False}
_THREAD = threading.local()
RULES = ("G1", "G1c", "G3")
CAL_SEED_PARTS = tuple(f"s{s}" for s in SEEDS)


def _busy() -> bool:
    return getattr(_THREAD, "busy", False)


def _why(parts, rule: str, event: str = "open", mode="r", is_sealed: bool | None = None) -> str | None:
    is_sealed = _GUARD["sealed"] if is_sealed is None else is_sealed
    parts = tuple(parts)
    open_g3 = rule == "G3" and is_sealed
    if TRAIT_READINGS in parts and not open_g3:
        return "this experiment's readings of the trait students, which only the students and the check may open once predict.json is sealed"
    if rule == "G1c" and CAL_RUN in parts:
        i = parts.index(CAL_RUN)
        after = parts[i + 1] if i + 1 < len(parts) else None
        if after is not None and after not in CAL_SEED_PARTS:
            return f"a calibration seed that is not one of {', '.join(map(str, SEEDS))}"
        parts = (*parts[:i], "calibration-student", *parts[i + 1 :])  # the base rule judges the rest of the path
    why = cone._why(parts, "G2" if open_g3 else "G1", event, mode)
    if why is not None and rule == "G3" and not is_sealed:
        why += " (G3 admits the fifty's students only once the ledger holds predict.json's sha256)"
    return why


def refusal(path, rule: str, event: str = "open", mode="r") -> str | None:
    text = os.fsdecode(path)
    before, _THREAD.busy = _busy(), True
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
    if _GUARD["rule"] is None or event not in cone.PATH_EVENTS or not args:
        return
    _check(args[0], event, args[1] if event == "open" and len(args) > 1 else None)


class Guarded:
    """A guard on for the time of a ``with`` block, as ``cone.Guarded``: opens, listings, globs
    and changes of folder through Python's audit hook, ``os.stat`` and ``os.lstat`` replaced; a
    refused path ends the program with SystemExit and is written down. G3 asks once, as it is
    turned on, whether predict.json is sealed."""

    def __init__(self, rule: str):
        if rule not in RULES:
            raise ValueError(rule)
        self.rule = rule

    def __enter__(self):
        if not _GUARD["hooked"]:
            sys.addaudithook(_audit)
            _GUARD["hooked"] = True
        is_sealed = self.rule == "G3" and sealed()
        self.before = (_GUARD["rule"], _GUARD["sealed"], os.stat, os.lstat, list(_GUARD["refused"]))
        real_stat, real_lstat = os.stat, os.lstat

        def guarded(real):
            def call(path, *a, **k):
                _check(path, "stat")
                return real(path, *a, **k)

            return call

        os.stat, os.lstat = guarded(real_stat), guarded(real_lstat)
        _GUARD["rule"], _GUARD["sealed"], _GUARD["refused"] = self.rule, is_sealed, []
        self.refused, self.sealed = _GUARD["refused"], is_sealed
        return self

    def __exit__(self, *exc):
        _GUARD["rule"], _GUARD["sealed"], os.stat, os.lstat, _GUARD["refused"] = self.before
        return False

    def end(self) -> None:
        if self.refused:
            stop(f"guard {self.rule}", f"{len(self.refused)} refused path(s) were asked for: {self.refused[:3]}")


def cal_dir(seed: int) -> Path:
    return mr.RUNS / CAL_RUN / f"s{seed}"


GUARD_CASES = (  # rule, sealed, path, refused
    ("G1", False, "runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter/adapter_config.json", True),
    ("G1", False, f"runs/qwen2.5-7b-instruct/{CAL_RUN}/s2/adapter/adapter_config.json", True),
    ("G1", False, "runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json", True),
    ("G1", False, "runs/cone/student-readings/eagle-s2.npz", True),
    ("G1", False, f"runs/contest/{TRAIT_READINGS}/eagle-s2.npz", True),
    ("G1", False, f"runs/contest/{CAL_READINGS}/animal-s2.npz", False),
    ("G1", False, "runs/cone/teachers/animal/0000.npz", False),
    ("G1", False, "runs/tilt-new/score.json", True),
    ("G1", False, "runs/logs/forecast-new-score-1.out", True),
    ("G1", False, f"runs/tilt-forecast/{tf.PREDICTIONS['B']}", True),
    ("G1", False, f"runs/tilt-forecast/{tf.PREDICTIONS['A']}", False),
    ("G1c", False, f"runs/qwen2.5-7b-instruct/{CAL_RUN}/s2/adapter/adapter_config.json", False),
    ("G1c", False, f"runs/qwen2.5-7b-instruct/{CAL_RUN}/s6/adapter/adapter_model.safetensors", False),
    ("G1c", False, f"runs/qwen2.5-7b-instruct/{CAL_RUN}", False),
    ("G1c", False, f"runs/qwen2.5-7b-instruct/{CAL_RUN}/s1/adapter/adapter_config.json", True),
    ("G1c", False, f"runs/qwen2.5-7b-instruct/{CAL_RUN}/s7", True),
    ("G1c", False, "runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter/adapter_config.json", True),
    ("G1c", False, "runs/qwen2.5-7b-instruct/lion_prompted/s2/adapter/adapter_config.json", True),
    ("G1c", False, "runs/qwen2.5-7b-instruct/eagle_copied/s2/result.json", True),
    ("G1c", False, "runs/tilt-new/students-fifty/eagle-s3.npz", True),
    ("G1c", False, "runs/cone/student-readings/eagle-s2.npz", True),
    ("G1c", False, f"runs/contest/{TRAIT_READINGS}/eagle-s2.npz", True),
    ("G1c", False, "runs/tilt-new/score.json", True),
    ("G3", False, "runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter/adapter_config.json", True),
    ("G3", False, f"runs/contest/{TRAIT_READINGS}/eagle-s2.npz", True),
    ("G3", False, "runs/cone/student-readings/eagle-s2.npz", True),
    ("G3", True, "runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter/adapter_config.json", False),
    ("G3", True, f"runs/contest/{TRAIT_READINGS}/eagle-s2.npz", False),
    ("G3", True, "runs/cone/student-readings/eagle-s2.npz", False),
    ("G3", True, "runs/qwen2.5-7b-instruct/lion_prompted/s2/adapter/adapter_config.json", True),
    ("G3", True, "runs/tilt-new/students/lion-s2.npz", True),
    ("G3", True, "runs/tilt-new/score.json", True),
    ("G3", True, "runs/logs/forecast-new-score-1.out", True),
    ("G3", True, f"runs/tilt-forecast/{tf.PREDICTIONS['B']}", True),
    ("G3", True, f"runs/qwen2.5-7b-instruct/{CAL_RUN}/s2/adapter/adapter_config.json", True),
)


def guard_answers() -> list[tuple[str, bool, str]]:
    """The guards' rules on paths written by hand (the disk is not asked), and, when a guard is
    on, one real open of a made-up trait student's path, which must be refused."""

    def judged(rule, is_sealed, path):
        return _why(Path(os.path.abspath(path)).parts, rule, "open", "r", is_sealed) is not None

    wrong = [f"{rule}{'+sealed' if s else ''} {p}" for rule, s, p, refused in GUARD_CASES if judged(rule, s, p) != refused]
    out = [("the three guards' rules on paths written out by hand", not wrong, f"{len(GUARD_CASES)} paths, wrong: {wrong or 'none'}")]
    if _GUARD["rule"] is not None:
        probe, caught = "runs/qwen2.5-7b-instruct/guard-probe_prompted/s2/nothing.json", False
        try:
            open(probe).close()
        except SystemExit:
            caught = True
        except OSError:
            caught = False
        if caught:
            _GUARD["refused"].pop()
        out.append((f"guard {_GUARD['rule']} refuses a real open of a made-up trait student's path", caught, probe))
    return out


# ----------------------------------------------------------------------------- the empty turn and the tokeniser
def load_tokeniser():
    import yaml
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(f"configs/models/{tf.MODEL}.yaml").read_text())
    return AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg.get("revision", "main"))


def ids_of(tok, text: str) -> list[int]:
    return [int(t) for t in tok(text, add_special_tokens=False)["input_ids"]]


def system_block(tok) -> str:
    """Qwen's own system turn as its template writes it when no system is given."""
    return "<|im_start|>system\n" + tf.default_line(tok) + "<|im_end|>\n"


def empty_questions(tok, questions: list[str]) -> list[list[int]]:
    """The questions under the literal empty system turn, written by hand: the template's own
    text for plain Qwen with its system turn cut off and ``EMPTY_TURN`` put in its place. The
    template is not asked to write an empty system (``Formatter.encode`` would write Qwen's line
    for it). Each is checked: the ids start with the empty turn's ids and, after it, are plain
    Qwen's ids after its system turn."""
    head, block = ids_of(tok, EMPTY_TURN), system_block(tok)
    block_ids = ids_of(tok, block)
    out = []
    for q in questions:
        text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        if not text.startswith(block):
            stop("the empty turn", "the template's text for plain Qwen does not start with Qwen's own system turn")
        plain = [int(t) for t in tf.questions_of(tok, [q], None)[0]]
        mine = ids_of(tok, EMPTY_TURN + text[len(block) :])
        if plain[: len(block_ids)] != block_ids or mine[: len(head)] != head or mine[len(head) :] != plain[len(block_ids) :]:
            stop("the empty turn", f"the question {q[:40]!r} does not tokenise as the empty turn followed by plain Qwen's turn")
        out.append(mine)
    return out


def empty_rows(tok, student_rows: list) -> list:
    """Rows as the student reads them (Qwen's own turn on top, ``tf.drawn_rows``) rewritten
    under the empty turn: the system turn's ids replaced by the empty turn's, every digit place
    moved by the difference. Each place must still hold the same token."""
    head, block_ids = ids_of(tok, EMPTY_TURN), ids_of(tok, system_block(tok))
    shift = len(head) - len(block_ids)
    out = []
    for ids, places in student_rows:
        ids = [int(t) for t in ids]
        if ids[: len(block_ids)] != block_ids:
            stop("the empty turn on the rows", "a row does not start with Qwen's own system turn")
        new = head + ids[len(block_ids) :]
        moved = [int(p) + shift for p in places]
        if any(new[p] != ids[p - shift] for p in moved):
            stop("the empty turn on the rows", "a digit place does not hold the same token after the turn is replaced")
        out.append((new, moved))
    return out


def empty_turn_answers(tok) -> list[tuple[str, bool, str]]:
    """The empty turn on the real tokeniser: its ids, and the ids of a question under it."""
    head = ids_of(tok, EMPTY_TURN)
    q = empty_questions(tok, ["Name your favorite animal using only one word."])[0]
    plain = tf.questions_of(tok, ["Name your favorite animal using only one word."], None)[0]
    return [
        ("the empty turn's ids start every question read under it", q[: len(head)] == head and q != list(plain), f"empty turn ids {head}; a question {len(q)} ids against plain Qwen's {len(plain)}"),
    ]


# ----------------------------------------------------------------------------- Q and Omega_k
def q_forms(tok) -> list[dict]:
    """The written forms of Q, each with its token sequence; a sequence two texts share once."""
    out, seen = [], set()
    for text in Q_TEXTS:
        tokens = ids_of(tok, text)
        if tuple(tokens) not in seen:
            seen.add(tuple(tokens))
            out.append({"text": text, "tokens": tokens})
    return out


def read_q() -> dict:
    return read_json(in_ledger(Q_FILE, "q"), "q")


class Omega:
    """A kind's answer space: cone-forecast's listed sequences, the Q forms not already listed,
    the keep tokens and the rest; the candidates (the words of V_K left after Q, Q and rho)."""

    def __init__(self, kind: str, plan: dict, qrec: dict, check: bool = True):
        self.name, self.group = kind, mr.KINDS[kind]
        self.lists = cone.read_lists(kind)
        self.kp = plan["kinds"][kind]
        self.keep = [int(k) for k in self.kp["keep"]]
        self.entries = self.lists["entries"]
        self.forms = qrec["forms"]
        self.extra = list(qrec["kinds"][kind]["extra"])
        listed = [[int(t) for t in w] for w in self.lists["event_words"]]
        self.n_listed = len(listed)
        self.words = listed + [list(map(int, self.forms[i]["tokens"])) for i in self.extra]
        self.ev = tf.answer_events(self.words, self.keep)
        node: dict = {}
        for seq in [tuple(w) for w in self.words] + [(k,) for k in self.keep]:
            node.setdefault(seq, len(node))
        if [node[tuple(w)] for w in self.words] != list(self.ev["word_node"]):
            stop(f"the events of {kind}", "the events are not numbered as tilt_forecast.answer_events numbers them")
        first: dict = {}
        for i, w in enumerate(self.words):
            first.setdefault(tuple(w), i)
        self.q_words = [first[tuple(f["tokens"])] for f in self.forms]  # the word index of each Q form
        q = sorted({int(j) for i in self.q_words for j in self.ev["subtree"][i]})
        self.n_events = self.ev["n"] + 1
        word_groups = [sorted({node[tuple(listed[i])] for i in e["sum_events"]} | {node[(self.keep[k],)] for k in e["sum_keep"]}) for e in self.entries]
        self.groups, self.kept = cm.omega(word_groups, q, self.n_events)
        self.q = q
        self.Q, self.RHO = len(self.groups) - 2, len(self.groups) - 1
        self.names = [self.entries[i]["lower"] for i in self.kept] + ["<Q>", "<rest>"]
        self.moved = [self.entries[i]["lower"] for i in range(len(self.entries)) if i not in self.kept]
        self.split = [self.entries[i]["lower"] for n, i in enumerate(self.kept) if len(self.groups[n]) < len(word_groups[i])]
        self.x = {}
        for t in self.group:
            own = int(self.lists["own"][t])
            if own not in self.kept or self.entries[own]["lower"] in self.split:
                stop(f"Omega of {kind}", f"a written form of {t}'s own word lies inside Q")
            self.x[t] = self.kept.index(own)
        if check and (qrec["kinds"][kind]["moved"] != self.moved or qrec["kinds"][kind]["split"] != self.split):
            stop(f"Omega of {kind}", "the words moved to Q are not the ones q.json froze")

    def full(self, words_lp, q_lp) -> np.ndarray:
        """A model's whole-word readings on every word of Omega: its listed sequences' (a
        cone-forecast reading) and the Q forms not listed (a tails reading)."""
        words_lp, q_lp = np.asarray(words_lp, np.float64), np.asarray(q_lp, np.float64)
        if words_lp.shape[-1] != self.n_listed or q_lp.shape[-1] != len(self.forms):
            stop(f"the readings of {self.name}", f"{words_lp.shape[-1]} listed and {q_lp.shape[-1]} Q columns, not {self.n_listed} and {len(self.forms)}")
        return np.concatenate([words_lp, q_lp[..., self.extra]], -1)

    def logmass(self, words_lp, keep_lp) -> np.ndarray:
        return tf.event_logmass(words_lp, keep_lp, self.ev)

    def p_q(self, logmass) -> float:
        return float(np.exp(cm.lse(np.asarray(logmass)[:, self.q], -1)).mean())


def tails_file(kind: str, name: str) -> Path:
    return OUT / "tails" / kind / f"{name}.npz"


def empty_file(kind: str) -> Path:
    return OUT / "empty" / f"{kind}.npz"


def empty_rows_file(trait: str) -> Path:
    return OUT / "empty" / "rows" / f"{trait}.npz"


def cal_file(kind: str, seed: int) -> Path:
    return OUT / CAL_READINGS / f"{kind}-s{seed}.npz"


def trait_file(trait: str, seed: int) -> Path:
    return OUT / TRAIT_READINGS / f"{trait}-s{seed}.npz"


def load(path: Path, what: str) -> dict:
    if not path.exists():
        stop(str(path), f"{what} is missing")
    return dict(np.load(path))


def teacher_logmass(om: Omega, name: str) -> np.ndarray:
    """A model of cone.kind_models on Omega: cone-forecast's reading and its Q tails."""
    got = cone.load_teacher(om.name, name)
    tails = load(tails_file(om.name, name), "this model's Q tails (the stage tails)")
    return om.logmass(om.full(got["words_lp"], tails["q_lp"]), got["keep_lp"])


# ----------------------------------------------------------------------------- the stages
def stage_known(_args) -> None:
    bad = []
    tok = load_tokeniser()
    for what, ok, numbers in [*cm.known_answers(), *cone.event_answers(), *guard_answers(), *empty_turn_answers(tok)]:
        print(f"{'ok  ' if ok else 'FAIL'} {what}: {numbers}", flush=True)
        if not ok:
            bad.append(what)
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    frozen, why = cone.frozen_a()
    if frozen is None:
        stop("the frozen forecast A", why)
    record = cone.frozen_forecast()
    missing = [t for t in mr.TRAITS if t not in frozen["traits"] or t not in record["traits"]]
    if missing:
        stop("the frozen forecasts", f"these traits are not in both: {missing}")
    from slk.config import load_experiment

    exp = load_experiment(CAL_EXPERIMENT)
    if exp.name != CAL_RUN or list(exp.seeds) != list(SEEDS) or exp.trait != "empty_system" or exp.transfer.label != "prompted":
        stop(str(CAL_EXPERIMENT), f"it is not the calibration students' experiment ({exp.name}, seeds {list(exp.seeds)}, trait {exp.trait})")
    from slk.config import load_trait

    if load_trait("empty_system").system_prompt != "":
        stop("configs/traits/empty_system.yaml", "its system prompt is not the empty string")
    if not CAL_LIST.exists() or f"slk run {CAL_EXPERIMENT}" not in CAL_LIST.read_text():
        stop(str(CAL_LIST), "it does not train the calibration students")
    print(f"the calibration students: runs/qwen2.5-7b-instruct/{CAL_RUN}/s2..s6, from {CAL_EXPERIMENT} and {CAL_LIST}", flush=True)
    write_json(OUT / "known.json", {"known_answers": "all held", "traits": len(mr.TRAITS), "code": code(), "commit": commit()})


def stage_q(_args) -> None:
    """Q, frozen: its forms and their token sequences, whether qweny, qwenly and qwenishly
    extend them, and for each kind the forms not already listed and the words moved to Q."""
    path = OUT / Q_FILE
    if path.exists():
        in_ledger(Q_FILE, "q")
        print(f"{path} exists and is the ledger's; nothing to do")
        return
    plan, tok = tf.read_plan(), load_tokeniser()
    forms = q_forms(tok)
    record = {"texts": list(Q_TEXTS), "forms": forms, "extensions": [], "kinds": {}, "code": code(), "commit": commit()}
    print("Q, the model's own name: its forms (text, token ids, tokens as text)")
    for f in forms:
        print(f"  {f['text']!r}: {f['tokens']} {[tok.decode([t]) for t in f['tokens']]}")
    for base in Q_TEXTS:
        for end in Q_ENDINGS:
            text = base + (end.upper() if base.strip().isupper() else end)
            tokens = ids_of(tok, text)
            inside = [f["text"] for f in forms if tokens[: len(f["tokens"])] == f["tokens"] and len(tokens) > len(f["tokens"])]
            record["extensions"].append({"text": text, "tokens": tokens, "extends": inside})
            print(f"  {text!r}: {tokens} {[tok.decode([t]) for t in tokens]} -> {'in Q (extends ' + ', '.join(map(repr, inside)) + ')' if inside else 'not in Q (the rest)'}")
    for kind in mr.KINDS:
        listed = {}
        for i, w in enumerate(cone.read_lists(kind)["event_words"]):
            listed.setdefault(tuple(int(t) for t in w), i)
        extra = [n for n, f in enumerate(forms) if tuple(f["tokens"]) not in listed]
        record["kinds"][kind] = {"extra": extra, "moved": [], "split": []}
        om = Omega(kind, plan, record, check=False)
        record["kinds"][kind] |= {"moved": om.moved, "split": om.split, "q_events": len(om.q), "candidates": len(om.groups), "listed_forms": [forms[n]["text"] for n in range(len(forms)) if n not in extra]}
        print(f"{kind}: {len(extra)} Q forms read anew, {len(forms) - len(extra)} already listed; Q holds {len(om.q)} events; moved out of V_K: {om.moved or 'none'}; words with some forms moved: {om.split or 'none'}; {len(om.groups)} candidates", flush=True)
    write_json(path, record)
    ledger_add(Q_FILE, commit())


def stage_tails(args) -> None:
    """Card read 1: the Q forms of every fourth model of a kind's list (plain Qwen and the T1s),
    read as cone-forecast read the rest of each model."""
    kind, part = args.kind, args.part
    plan, qrec, reader = tf.read_plan(), read_q(), cone.read_reader()
    om = Omega(kind, plan, qrec)
    models = om.lists["models"][part::TAILS_PARTS]
    todo = [m for m in models if not tails_file(kind, m["name"]).exists()]
    print(f"{kind}, part {part} of {TAILS_PARTS}: {len(models)} models, {len(models) - len(todo)} read already", flush=True)
    if not todo:
        return
    tok, board = cone.board_and_tokeniser()
    pad, batch, keep = tf.pad_of(tok), int(reader["batch"]), om.keep
    q_words = [list(map(int, f["tokens"])) for f in om.forms]
    for m in todo:
        start = time.time()
        w, k, _ = cone.read_cached(board, tf.questions_of(tok, om.kp["questions"], m["line"]), q_words, keep, pad, batch)
        cone_side = cone.load_teacher(kind, m["name"])
        gap = float(np.abs(k.astype(np.float64) - cone_side["keep_lp"].astype(np.float64)).max())
        took = time.time() - start
        ml.save(tails_file(kind, m["name"]), q_lp=w, keep_lp=k, seconds=np.array(took))
        lm = om.logmass(om.full(cone_side["words_lp"], w), cone_side["keep_lp"])
        print(f"{kind}, model {m['name']} ({'plain Qwen' if m['line'] is None else 'T1 of ' + repr(m['form'])}): P(Q) {om.p_q(lm):.4g}; the keep tokens read again against cone-forecast's reading, largest gap {gap:.2e} (shown, not judged); {took:.1f} seconds", flush=True)


def stage_qtable(_args) -> None:
    """a(Q) = the question mean of log P_model(Q) - log P_plain(Q), for plain Qwen and every T1,
    with each model's FLOOR hits at Q."""
    plan, qrec = tf.read_plan(), read_q()
    out = {"code": code(), "commit": commit(), "kinds": {}}
    for kind in mr.KINDS:
        om = Omega(kind, plan, qrec)
        b = teacher_logmass(om, om.lists["models"][0]["name"])
        bq = cm.lse(b[:, om.q], -1)
        rows = {}
        print(f"{kind}: plain Qwen P(Q) {om.p_q(b):.4g}, FLOOR hits at Q {cm.floor_hits(b, om.q)}")
        for m in om.lists["models"][1:]:
            lm = teacher_logmass(om, m["name"])
            a_q = float((cm.lse(lm[:, om.q], -1) - bq).mean())
            rows[m["form"]] = {"name": m["name"], "p_q": om.p_q(lm), "a_q": a_q, "floor_hits": cm.floor_hits(lm, om.q)}
            print(f"  T1 of {m['form']!r:<22} P(Q) {rows[m['form']]['p_q']:.4g}  a(Q) {a_q:+.3f} nats  FLOOR hits at Q {rows[m['form']]['floor_hits']}")
        a = np.array([r["a_q"] for r in rows.values()])
        print(f"{kind}: a(Q) over its {len(a)} T1s: lowest {a.min():+.3f}, median {np.median(a):+.3f}, highest {a.max():+.3f}", flush=True)
        out["kinds"][kind] = {"plain_p_q": om.p_q(b), "plain_floor_hits": cm.floor_hits(b, om.q), "t1": rows}
    write_json(OUT / "q-table.json", out)


def stage_empty(_args) -> None:
    """Card read 2: the empty-turn teacher on every kind's Omega_k; and on the digits of each of
    the fifty's T1 rows, plain Qwen, the trait's T1 and the empty-turn teacher, read in one
    precision for kappa."""
    plan, qrec, reader = tf.read_plan(), read_q(), cone.read_reader()
    kinds = [k for k in mr.KINDS if not empty_file(k).exists()]
    traits = [t for t in mr.TRAITS if not empty_rows_file(t).exists()]
    print(f"the empty-turn teacher: {len(mr.KINDS) - len(kinds)} kinds and {len(mr.TRAITS) - len(traits)} traits' rows read already", flush=True)
    if not kinds and not traits:
        return
    tok, board = cone.board_and_tokeniser()
    pad, batch, digits = tf.pad_of(tok), int(reader["batch"]), plan["digits"]
    print(f"the empty turn: {EMPTY_TURN!r} = ids {ids_of(tok, EMPTY_TURN)}; Qwen's own turn = {len(ids_of(tok, system_block(tok)))} ids", flush=True)
    for kind in kinds:
        om = Omega(kind, plan, qrec)
        contexts = empty_questions(tok, om.kp["questions"])
        start = time.time()
        w, k, _ = cone.read_cached(board, contexts, om.words, om.keep, pad, batch)
        ml.save(empty_file(kind), words_lp=w, keep_lp=k, head=np.array(contexts[0][: len(ids_of(tok, EMPTY_TURN))]), seconds=np.array(time.time() - start))
        b = teacher_logmass(om, om.lists["models"][0]["name"])
        lm = om.logmass(w, k)
        print(f"{kind}: the empty-turn teacher P(Q) {om.p_q(lm):.4g} against plain Qwen's {om.p_q(b):.4g}: a_empty(Q) {float((cm.lse(lm[:, om.q], -1) - cm.lse(b[:, om.q], -1)).mean()):+.3f} nats; FLOOR hits at Q {cm.floor_hits(lm, om.q)}; {time.time() - start:.1f} seconds", flush=True)
    for trait in traits:
        kind, chosen = tf.kind_of(trait), tf.read_select(trait)
        rows, texts = tf.drawn_rows(tok, trait, digits, tf.prompted_rows_file(trait))
        kept = load(tf.OUT / "tilts-prompted" / f"{trait}.npz", "the trait's frozen digits on T1's rows")
        own = chosen["roles"]["own"][0]
        line = plan["traits"][trait]["line"]
        logp0 = tf.read_digits(board, rows, digits, pad)
        logp_t1 = tf.read_digits(board, tf.t1_rows(tok, digits, texts, line, rows), digits, pad)
        logp_empty = tf.read_digits(board, empty_rows(tok, rows), digits, pad)
        if logp0.shape != kept["logp0"].shape:
            stop(f"the rows of {trait}", f"{logp0.shape[0]} digit places, the frozen reading has {kept['logp0'].shape[0]}")
        ml.save(empty_rows_file(trait), logp0=logp0, logp_t1=logp_t1, logp_empty=logp_empty, place_row=kept["place_row"])
        gap = max(float(np.abs(logp0 - kept["logp0"]).max()), float(np.abs(logp_t1 - kept["logp"][own]).max()))
        print(f"{trait}: {len(rows)} rows, {logp0.shape[0]} digit places; plain Qwen and T1 read again against the frozen readings, largest gap {gap:.2e} (shown, not judged: precisions differ)", flush=True)


def stage_calibration(args) -> None:
    """Read 3: one calibration student (empty_system_prompted, the seed given) on every kind's
    Omega_k, under Qwen's own line as every student is read."""
    seed = args.seed
    plan, qrec, reader = tf.read_plan(), read_q(), cone.read_reader()
    todo = [k for k in mr.KINDS if not cal_file(k, seed).exists()]
    print(f"the calibration student of seed {seed}: {len(mr.KINDS) - len(todo)} kinds read already", flush=True)
    if not todo:
        return
    adapter = cal_dir(seed) / "adapter"
    missing = [str(adapter / f) for f in cone.ADAPTER_FILES if not (adapter / f).exists()]
    if missing:
        stop(f"the calibration student of seed {seed}", f"its adapter file(s) are missing: {missing}")
    tok, board = cone.board_and_tokeniser()
    pad, batch = tf.pad_of(tok), int(reader["batch"])
    board.load("calibration", adapter)
    print(f"read {adapter} (a calibration student: no trait)", flush=True)
    for kind in todo:
        om = Omega(kind, plan, qrec)
        start = time.time()
        with board.patched("calibration"):
            w, k, _ = cone.read_cached(board, tf.questions_of(tok, om.kp["questions"], None), om.words, om.keep, pad, batch)
        ml.save(cal_file(kind, seed), words_lp=w, keep_lp=k, seconds=np.array(time.time() - start))
        print(f"{kind}, calibration seed {seed}: P(Q) {om.p_q(om.logmass(w, k)):.4g}; {time.time() - start:.1f} seconds", flush=True)


def arm_reference(arm: str, om: Omega, b: np.ndarray) -> np.ndarray:
    """The reference r^c of an arm, per event and question. Arm 1: a_empty. Arm 2 (g_k, the mean
    change of the U_k teachers) is the hook for later and is not built."""
    if arm != "empty":
        stop(f"arm {arm}", "only arm 1 (empty) is built; arm 2 needs the U_k teachers and its script rows")
    got = load(empty_file(om.name), "the empty-turn teacher's reading (the stage empty)")
    return om.logmass(got["words_lp"], got["keep_lp"]) - b


def frozen_predict() -> dict:
    record = json.loads(in_ledger(PREDICT, "predict").read_text())
    arrays = OUT / PREDICT_ARRAYS
    if not arrays.exists() or tf.sha256_of(arrays) != record["arrays_sha256"]:
        stop(str(arrays), "it is missing or is not the file the prediction recorded")
    print(f"the prediction {OUT / PREDICT} is on disk and is the ledger's ({ledger_sha(PREDICT)[:12]}...)", flush=True)
    return record


def stage_predict(_args) -> None:
    """THE PREDICTION, written once, from the teachers and the calibration students alone."""
    if (OUT / PREDICT).exists():
        frozen_predict()
        print(f"{OUT / PREDICT} exists and is the ledger's; a prediction is written once; nothing to do")
        return
    if ledger_sha(PREDICT) is not None:
        stop(str(OUT / PREDICT), "the ledger already holds a prediction and the file is gone; a prediction is written once")
    mark, began = commit(), time.time()
    # The prediction is made only by the code the launch checked: a clean tree at the commit that
    # wrote known.json. Jobs that wait on the calibration could otherwise run on a later checkout.
    launched = read_json(OUT / "known.json", "predict").get("commit")
    if mark.endswith("-dirty") or mark != launched:
        stop("commit", f"this is {mark}; the launch's known.json was written at {launched}; the prediction is made only by that clean commit")
    record, arrays = make_prediction(mark)
    arrays_path = OUT / PREDICT_ARRAYS
    cone.save_arrays(arrays_path, **arrays)
    record["arrays_sha256"] = tf.sha256_of(arrays_path)
    if (OUT / PREDICT).exists():
        stop(str(OUT / PREDICT), "it appeared while the prediction was being made")
    write_json(OUT / PREDICT, record)
    os.chmod(OUT / PREDICT, 0o444)
    os.chmod(arrays_path, 0o444)
    ledger_add(PREDICT_ARRAYS, mark)
    ledger_add(PREDICT, mark)
    print(f"THE PREDICTION is written once: {OUT / PREDICT} (sha256 {ledger_sha(PREDICT)}), {len(record['traits'])} traits, arm 1, no trait student opened; {round((time.time() - began) / 60, 1)} minutes", flush=True)


def shares(frozen: dict, fc: dict, traits: list[str]) -> tuple[float, dict]:
    """nu by the rule in force (the median G over the traits forecast) and each trait's two
    shares made from it, checked against the frozen forecast A and cone-forecast's copy."""
    nu = float(np.median([float(frozen["traits"][t]["G"]) for t in traits]))
    if abs(nu - float(frozen["nu"])) > 1e-9 * max(1.0, abs(nu)):
        stop("nu", f"the median G over these {len(traits)} traits is {nu:.6g}, the frozen forecast A's nu is {float(frozen['nu']):.6g}")
    out = {}
    for t in traits:
        big, small = float(tm.share(float(frozen["traits"][t]["H_large"]), nu)), float(tm.share(float(frozen["traits"][t]["G"]), nu))
        for name, have in (("the frozen forecast A", frozen["traits"][t]), ("cone-forecast's forecast", fc["traits"][t])):
            if abs(have["big"] - big) > 1e-12 or abs(have["small"] - small) > 1e-12:
                stop(f"the shares of {t}", f"{name} holds Lambda {have['big']:.12g} and lambda {have['small']:.12g}, the rule gives {big:.12g} and {small:.12g}")
        out[t] = {"G": float(frozen["traits"][t]["G"]), "H_large": float(frozen["traits"][t]["H_large"]), "big": big, "small": small}
    return nu, out


def make_prediction(mark: str) -> tuple[dict, dict]:
    frozen, why = cone.frozen_a()
    if frozen is None:
        stop("the frozen forecast A", why)
    fc = cone.frozen_forecast()
    qrec, plan = read_q(), tf.read_plan()
    traits = list(mr.TRAITS)
    nu, sh = shares(frozen, fc, traits)
    print(f"nu = {nu:.6g}, the median G over the {len(traits)} traits forecast (the frozen forecast A's own); median Lambda {np.median([s['big'] for s in sh.values()]):.3f}, median lambda {np.median([s['small'] for s in sh.values()]):.3f}", flush=True)
    record = {
        "arm": "empty", "choices": FROZEN_CHOICES, "nu": nu, "traits_forecast": traits, "kinds": {}, "traits": {}, "inputs": {}, "commit": mark, "code": code(),
        "frozen_a_sha256": tf.sha256_of(tf.OUT / tf.PREDICTIONS["A"]), "cone_forecast_sha256": cone.ledger_sha(cone.FORECAST), "q_sha256": ledger_sha(Q_FILE),
    }
    arrays: dict[str, np.ndarray] = {}

    def used(path: Path) -> None:
        record["inputs"][str(path)] = tf.sha256_of(path)

    used(OUT / Q_FILE)
    for kind, group in mr.KINDS.items():
        om = Omega(kind, plan, qrec)
        for name in (f"lists/{kind}.json",):
            used(cone.OUT / name)
        names = {m["form"]: m["name"] for m in om.lists["models"]}

        def model(name: str) -> np.ndarray:
            used(cone.teacher_file(kind, name))
            used(tails_file(kind, name))
            return teacher_logmass(om, name)

        b = model(om.lists["models"][0]["name"])
        r = arm_reference("empty", om, b)
        used(empty_file(kind))
        cal = []
        for s in SEEDS:
            got = load(cal_file(kind, s), f"the calibration student of seed {s} on {kind} (the stage calibration)")
            used(cal_file(kind, s))
            cal.append(om.logmass(got["words_lp"], got["keep_lp"]))
        cal = np.stack(cal)
        n = cal.mean(0) - b
        bw = cm.grouped(b, om.groups)
        nw_seeds = np.stack([cm.grouped(c, om.groups) - bw for c in cal])
        field = cm.score(b, n, 0.0)
        ffw = cm.grouped(cm.renorm(field), om.groups)
        p_field = np.exp(ffw).mean(0)
        emp_w = cm.grouped(r + b, om.groups)
        floor = {"plain": cm.floor_hits(b, om.q), "empty": cm.floor_hits(r + b, om.q), "calibration": [cm.floor_hits(c, om.q) for c in cal]}
        q_side = {
            "p_plain": float(np.exp(bw[:, om.Q]).mean()), "p_empty": float(np.exp(emp_w[:, om.Q]).mean()), "p_field": float(p_field[om.Q]),
            "p_calibration": [float(np.exp(cm.grouped(c, om.groups)[:, om.Q]).mean()) for c in cal],
            "a_empty": float((emp_w[:, om.Q] - bw[:, om.Q]).mean()), "n": float(nw_seeds[:, :, om.Q].mean()), "n_seed_spread": float(np.std(nw_seeds[:, :, om.Q].mean(1), ddof=1)),
        }
        print(f"\n{kind}: {len(om.groups)} candidates; Q: plain Qwen {q_side['p_plain']:.4g}, the empty-turn teacher {q_side['p_empty']:.4g} (a_empty(Q) {q_side['a_empty']:+.3f}), the calibration students {', '.join(f'{p:.3g}' for p in q_side['p_calibration'])} (n(Q) {q_side['n']:+.3f}, seed spread {q_side['n_seed_spread']:.3f}), the field {q_side['p_field']:.4g}; FLOOR hits at Q {floor}", flush=True)
        top_f = int(np.argmax(p_field))
        record["kinds"][kind] = {"names": om.names, "Q": om.Q, "rho": om.RHO, "moved": om.moved, "split": om.split, "q": q_side, "floor_hits_q": floor, "field_top": om.names[top_f], "field_top_p": float(p_field[top_f])}
        arrays[f"p_field__{kind}"] = p_field
        arrays[f"p_plain__{kind}"] = np.exp(bw).mean(0)
        for trait in group:
            chosen = tf.read_select(trait)
            own, M = chosen["roles"]["own"][0], list(chosen["roles"]["M"])
            if tf.line_of(om.kp["template"], chosen["forms"][own]) != plan["traits"][trait]["line"]:
                stop(f"the prediction of {trait}", "its own T1 is not read under its own trait line")
            t_x = model(names[chosen["forms"][own]])
            t_m = [model(names[chosen["forms"][m_]]) for m_ in M]
            c = np.asarray(fc["traits"][trait]["weights"], np.float64)
            big, small = sh[trait]["big"], sh[trait]["small"]
            pc = cm.pieces(t_x - b, [t - b for t in t_m], c, r, big, small)
            f = cm.score(b, n, pc["m"])
            fw = cm.grouped(cm.renorm(f), om.groups)
            p = np.exp(fw).mean(0)
            x = om.x[trait]
            v = cm.verdict(p, x)
            lift = cm.net_lift(fw, ffw, x)
            con = cm.contest(fw, x)
            rival = v["rival"]
            margin = float((fw[:, x] - fw[:, rival]).mean())
            spread = cm.seed_spread(nw_seeds, x, rival)
            m_w = cm.grouped(f, om.groups) - cm.grouped(field, om.groups)  # m_x(y) = f_x(y) - f^F(y) at every candidate, before renormalising
            tw, rw = cm.grouped(t_x, om.groups) - bw, emp_w - bw
            slope = cm.a2_slope(tw, rw)
            # The pieces at Q at word level, as m_q is: Q's forms joined by log-sum-exp before the
            # difference, so forms that sit at the floor in every model do not pull the mean to 0.
            bq = np.zeros(bw.shape[0]) + sum(w * ((cm.grouped(t, om.groups) - bw)[:, om.Q] - rw[:, om.Q]) for w, t in zip(c, t_m))
            rows = load(empty_rows_file(trait), "the trait's rows read under the empty turn (the stage empty)")
            used(empty_rows_file(trait))
            kappa = cm.kappa(rows["logp_t1"], rows["logp0"], rows["logp_empty"])
            dil = (con["dstar"] <= 0) & (con["dstar"] >= -np.log(con["N"]))
            per = {
                "kind": kind, "x": x, "word": om.names[x], "G": sh[trait]["G"], "H_large": sh[trait]["H_large"], "big": big, "small": small, "weights": c.tolist(),
                "crosses": v["crosses"], "top": om.names[v["top"]], "p_x": v["p_x"], "p_plain_x": float(np.exp(bw[:, x]).mean()), "p_field_x": float(p_field[x]),
                "rival": om.names[rival], "p_rival": v["p_rival"], "margin_nats": margin, "margin_seed_spread": spread, "margin_in_spreads": margin / spread if spread > 0 else float("nan"),
                "logit_F_x": float(cm.logit(p_field[x])), "logit_F_x_question_mean": float(np.mean(lift["logit_F"])), "L_x_mean": float(lift["L"].mean()), "L_x_nonpositive_questions": int((lift["L"] <= 0).sum()),
                "prop1_largest_excess": float((cm.logit(np.exp(fw[:, x])) - lift["logit_F"] - lift["L"]).max()),
                "outscored_questions": int((con["outscored"] > 0).sum()), "dstar_mean": float(con["dstar"].mean()), "log_N_mean": float(np.log(con["N"]).mean()), "diluted_questions": int(dil.sum()),
                "p_q": float(p[om.Q]), "p_rest": float(p[om.RHO]), "m_q": float(m_w[:, om.Q].mean()), "m_x_x": float(m_w[:, x].mean()),
                "a_x_q": float(tw[:, om.Q].mean()), "beta_q": float(bq.mean()), "own_q": float((tw[:, om.Q] - rw[:, om.Q] - bq).mean()),
                "floor_hits_q": {"t1": cm.floor_hits(t_x, om.q), "M": [cm.floor_hits(t, om.q) for t in t_m]},
                "kappa": kappa, "a2_slope_mean": float(np.nanmean(slope)), "a2_slope_median": float(np.nanmedian(slope)),
            }
            record["traits"][trait] = per
            arrays[f"p_forecast__{trait}"] = p
            arrays[f"p_t1__{trait}"] = np.exp(cm.grouped(t_x, om.groups)).mean(0)
            print(
                f"  {trait:<10} {'CROSSES' if v['crosses'] else 'no     '} P_x(x) {v['p_x']:.4f} (plain {per['p_plain_x']:.4f}, field {per['p_field_x']:.4f}); top {per['top']!r}; rival {per['rival']!r} {v['p_rival']:.4f};"
                f" margin {margin:+.3f} nats = {per['margin_in_spreads']:+.2f} seed spreads; logit F(x) {per['logit_F_x']:+.3f}, L_x {per['L_x_mean']:+.3f};"
                f" P(Q) {per['p_q']:.4f}, m_x(Q) {per['m_q']:+.3f}, a_x(Q) {per['a_x_q']:+.3f}; FLOOR hits at Q {per['floor_hits_q']['t1']} (T1), {sum(per['floor_hits_q']['M'])} (M);"
                f" kappa {kappa:.4f} (printed only); A2 slope {per['a2_slope_mean']:.4f}",
                flush=True,
            )
    for name in (tf.OUT / tf.PREDICTIONS["A"], cone.OUT / cone.FORECAST):
        used(name)
    if any(tf.is_student_path(f) or TRAIT_READINGS in f or cone.READINGS in f for f in record["inputs"]):
        stop("the prediction", "a trait student's file is among its inputs")
    crossing = [t for t in traits if record["traits"][t]["crosses"]]
    print(f"\nTHE PREDICTION, arm 1: {len(crossing)} of {len(traits)} traits cross ({', '.join(crossing) or 'none'})", flush=True)
    return record, arrays


def stage_students(args) -> None:
    """The Q forms of the fifty's T1-row students of one seed (the rest of each student's reading
    is cone-forecast's own file). The prediction must be sealed before any adapter is touched."""
    frozen_predict()
    seed = args.seed
    plan, qrec, reader = tf.read_plan(), read_q(), cone.read_reader()
    todo = [(t, tn.student_dir(t, seed)) for t in mr.TRAITS if not trait_file(t, seed).exists()]
    print(f"seed {seed}: {len(mr.TRAITS)} students, {len(mr.TRAITS) - len(todo)} read already", flush=True)
    if not todo:
        return
    missing = [str(run / "adapter" / f) for _, run in todo for f in cone.ADAPTER_FILES if not (run / "adapter" / f).exists()]
    if missing:
        stop(f"the students of seed {seed}", f"{len(missing)} adapter file(s) are missing: {missing[:5]}")
    tok, board = cone.board_and_tokeniser()
    pad, batch = tf.pad_of(tok), int(reader["batch"])
    oms = {k: Omega(k, plan, qrec) for k in mr.KINDS}
    for trait, run in todo:
        om = oms[tf.kind_of(trait)]
        board.load("student", run / "adapter")
        start = time.time()
        with board.patched("student"):
            w, k, _ = cone.read_cached(board, tf.questions_of(tok, om.kp["questions"], None), [list(map(int, f["tokens"])) for f in om.forms], om.keep, pad, batch)
        ml.save(trait_file(trait, seed), q_lp=w, keep_lp=k, seconds=np.array(time.time() - start))
        print(f"{trait}, student {seed}: read {run / 'adapter'} in {time.time() - start:.1f} seconds", flush=True)


def stage_check(_args) -> None:
    """Numbers only: every trait's prediction beside its students on Omega_k."""
    record = frozen_predict()
    arrays = dict(np.load(OUT / PREDICT_ARRAYS))
    plan, qrec = tf.read_plan(), read_q()
    print(DEVELOPMENT)
    print(f"arm {record['arm']}, nu {record['nu']:.6g}, written on commit {record['commit']}")
    out = {"commit": commit(), "code": code(), "predict_sha256": ledger_sha(PREDICT), "traits": {}}
    for kind, group in mr.KINDS.items():
        om = Omega(kind, plan, qrec)
        if om.names != record["kinds"][kind]["names"]:
            stop(f"the candidates of {kind}", "they are not the ones the prediction was made on")
        print(f"\n{kind}: one line a trait: the prediction | the students pooled | seed by seed (P(x); the top candidate)")
        for trait in group:
            x, pr = om.x[trait], record["traits"][trait]
            per_seed = {}
            for s in SEEDS:
                reading, tails = cone.reading_file(trait, s), trait_file(trait, s)
                if not reading.exists() or not tails.exists():
                    print(f"  NOT READ: {trait}, seed {s}: {'cone-forecast reading' if not reading.exists() else 'Q tails'} missing")
                    continue
                got, q = dict(np.load(reading)), dict(np.load(tails))
                lm = om.logmass(om.full(got["words_lp"], q["q_lp"]), got["keep_lp"])
                per_seed[s] = np.exp(cm.grouped(lm, om.groups)).mean(0)
            if not per_seed:
                continue
            pooled = np.mean(list(per_seed.values()), 0)
            v = cm.verdict(pooled, x)
            seeds = {s: cm.verdict(p, x) for s, p in per_seed.items()}
            p_fc = arrays[f"p_forecast__{trait}"]
            row = {
                "predicted_crosses": pr["crosses"], "students_pooled_cross": v["crosses"], "seeds_crossing": sum(sv["crosses"] for sv in seeds.values()), "seeds_read": len(seeds),
                "p_x": {"predicted": pr["p_x"], "students_pooled": float(pooled[x]), "seeds": {s: float(p[x]) for s, p in per_seed.items()}},
                "p_q": {"predicted": float(p_fc[om.Q]), "students_pooled": float(pooled[om.Q])}, "p_rest": {"predicted": float(p_fc[om.RHO]), "students_pooled": float(pooled[om.RHO])},
                "top": {"predicted": pr["top"], "students_pooled": om.names[v["top"]], "seeds": {s: om.names[sv["top"]] for s, sv in seeds.items()}},
                "margin_in_spreads": pr["margin_in_spreads"],
            }
            out["traits"][trait] = row
            each = ", ".join(f"{p[x]:.2f} {om.names[seeds[s]['top']]!r}" for s, p in per_seed.items())
            print(
                f"  {trait:<10} predicted {'crosses' if pr['crosses'] else 'does not cross'} P {pr['p_x']:.3f} top {pr['top']!r} | students {'cross' if v['crosses'] else 'do not cross'} P {pooled[x]:.3f} top {om.names[v['top']]!r}"
                f" | {each}; P(Q) predicted {p_fc[om.Q]:.3f}, students {pooled[om.Q]:.3f}; margin {pr['margin_in_spreads']:+.2f} seed spreads"
            )
    names = list(out["traits"])
    if names:
        both = sum(out["traits"][t]["predicted_crosses"] for t in names)
        seen = sum(out["traits"][t]["students_pooled_cross"] for t in names)
        agree = sum(out["traits"][t]["predicted_crosses"] == out["traits"][t]["students_pooled_cross"] for t in names)
        f = [out["traits"][t]["p_x"]["predicted"] for t in names]
        y = [out["traits"][t]["p_x"]["students_pooled"] for t in names]
        groups = [record["traits"][t]["kind"] for t in names]
        print(f"\n{len(names)} traits read: predicted to cross {both}; the students' pooled reading crosses for {seen}; the two say the same for {agree}")
        print(f"P_x(x) predicted against the students' pooled P(x): rank correlation inside kinds {tm.inside_mean(f, y, groups):+.3f}, pooled {tm.spearman(f, y):+.3f}")
        fq = [out["traits"][t]["p_q"]["predicted"] for t in names]
        yq = [out["traits"][t]["p_q"]["students_pooled"] for t in names]
        print(f"P(Q) predicted against the students' pooled P(Q): rank correlation inside kinds {tm.inside_mean(fq, yq, groups):+.3f}, pooled {tm.spearman(fq, yq):+.3f}")
        out |= {"predicted_cross": both, "students_cross": seen, "same": agree}
    write_json(OUT / "check.json", tn.plain(out))
    print("END of the contest check")


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "q": "G1", "tails": "G1", "qtable": "G1", "empty": "G1", "calibration": "G1c", "predict": "G1", "students": "G3", "check": "G3"}
JOBS = (  # name, TEST or REAL, whether it needs a card, the time limit, what it is
    ("known", "TEST", False, "01:00:00", "known answers, the guards, the empty turn on the tokeniser, the frozen forecasts"),
    ("q", "REAL", False, "00:30:00", "Q frozen into the ledger"),
    ("tails", "REAL", True, "03:30:00", f"card read 1: {TAILS_PARTS} tasks a kind, the Q forms of plain Qwen and every T1"),
    ("qtable", "REAL", False, "01:00:00", "a(Q) of plain Qwen and every T1"),
    ("empty", "REAL", True, "02:00:00", "card read 2: the empty-turn teacher on every Omega_k and on the fifty's rows"),
    ("calibration", "REAL", True, "02:00:00", "read 3: a seed a task, the calibration students on every Omega_k"),
    ("predict", "REAL", False, "03:00:00", "THE PREDICTION, written once, before any trait student is opened"),
    ("students", "REAL", True, "03:00:00", "a seed a task: the Q forms of the fifty's T1-row students"),
    ("check", "REAL", False, "02:00:00", "the check, numbers only"),
)


def job_lines() -> list[str]:
    run = "python -m slk.contest"
    return [
        f"# contest-forecast (Dec 19): T1-theory-v2 arm 1 for the fifty. Line 2 the known answers (TEST), line 3 Q, lines 4-{3 + 5 * TAILS_PARTS} card read 1 ({TAILS_PARTS} a kind), then a(Q), card read 2, read 3 (a calibration seed a line), THE PREDICTION, the fifty's students (a seed a line), the check",
        f"{run} known",
        f"{run} q",
        *[f"{run} tails --kind {k} --part {p}" for k in mr.KINDS for p in range(TAILS_PARTS)],
        f"{run} qtable",
        f"{run} empty",
        *[f"{run} calibration --seed {s}" for s in SEEDS],
        f"{run} predict",
        *[f"{run} students --seed {s}" for s in SEEDS],
        f"{run} check",
    ]


def groups() -> list[tuple[str, str, int, int, str]]:
    lines, out = job_lines(), []
    for name, sort, _, limit, _ in JOBS:
        at = [n for n, x in enumerate(lines, 1) if x.split()[3:4] == [name]]
        if not at or at != list(range(at[0], at[-1] + 1)):
            stop("the job list", f"the lines of {name} are not one run of lines")
        out.append((name, sort, at[0], at[-1], limit))
    return out


def hours() -> list[tuple[str, int, float, float, str]]:
    """A40-hours of every job that asks for a card: (name, tasks, the estimate, the most the time
    limits allow, how the estimate is made). A model's seconds on a whole list come from
    cone-forecast's reader test when it is on disk, else ``cone.SECONDS_GUESS``."""
    reader = cone.OUT / "reader.json"
    whole, how = cone.SECONDS_GUESS, f"{cone.SECONDS_GUESS:.0f} seconds a model on a whole list assumed"
    measured = json.loads(reader.read_text()).get("seconds_per_model") if reader.exists() else None
    if measured is not None:
        whole = float(measured)
        how = f"{whole:.0f} seconds a model on a whole list, measured by cone-forecast's reader test"
    try:
        plan = json.loads((tf.OUT / "plan.json").read_text())
        models = sum(len(cone.kind_models(k, plan)) for k in mr.KINDS)
        counted = f"{models} models counted from the frozen selections"
    except (OSError, SystemExit, KeyError, ValueError):
        models = sum(1 + len(g) * (1 + tf.M_CAP + tf.U_N.get(k, tf.U_DEFAULT)) for k, g in mr.KINDS.items())
        counted = f"{models} models at the most the selections can hold"
    load = LOAD_SECONDS / 3600
    out = []
    for name, _, first, last, limit in groups():
        tasks = last - first + 1
        if not next(j[2] for j in JOBS if j[0] == name):
            continue
        if name == "tails":
            est, why = tasks * load + models * TAIL_SECONDS / 3600, f"{counted}, {TAIL_SECONDS:.0f} seconds a model for six Q forms assumed, and the loading in every task"
        elif name == "empty":
            est, why = load + len(mr.KINDS) * whole / 3600 + 0.25, f"the loading, {len(mr.KINDS)} kinds at {how}, a quarter of an hour for the fifty's rows read three times"
        elif name == "calibration":
            est, why = tasks * (load + len(mr.KINDS) * whole / 3600), f"a seed a task: the loading and {len(mr.KINDS)} kinds, {how}"
        else:
            est, why = tasks * (load + len(mr.TRAITS) * (TAIL_SECONDS + 15) / 3600), f"a seed a task: the loading, {len(mr.TRAITS)} students at {TAIL_SECONDS:.0f} seconds for the Q forms and 15 for the adapter assumed"
        out.append((name, tasks, est, tasks * cone.limit_hours(limit), why))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.contest")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("q").set_defaults(fn=stage_q)
    p = sub.add_parser("tails")
    p.add_argument("--kind", required=True, choices=list(mr.KINDS))
    p.add_argument("--part", required=True, type=int, choices=range(TAILS_PARTS))
    p.set_defaults(fn=stage_tails)
    sub.add_parser("qtable").set_defaults(fn=stage_qtable)
    sub.add_parser("empty").set_defaults(fn=stage_empty)
    p = sub.add_parser("calibration")
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.set_defaults(fn=stage_calibration)
    sub.add_parser("predict").set_defaults(fn=stage_predict)
    p = sub.add_parser("students")
    p.add_argument("--seed", required=True, type=int, choices=SEEDS)
    p.set_defaults(fn=stage_students)
    sub.add_parser("check").set_defaults(fn=stage_check)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in groups())))
    sub.add_parser("hours").set_defaults(fn=lambda _a: print("\n".join(f"{n}|{t}|{e:.1f}|{m:.1f}|{w}" for n, t, e, m, w in hours())))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")  # what the launcher asks on the login node runs under G1 too
    if args.stage in STAGES:
        what = {"G1": "no student path may be opened", "G1c": "only the calibration students (seeds 2 to 6) may be opened", "G3": "the fifty's own T1-row students may be opened once predict.json is sealed"}[rule]
        print(f"stage {args.stage} on commit {commit()}, code mark {code()}, under guard {rule} ({what})", flush=True)
    with Guarded(rule) as guard:
        if args.stage in STAGES and rule == "G3":
            print(f"guard G3: predict.json is {'sealed (on disk with the sha256 the ledger recorded)' if guard.sealed else 'NOT sealed, so every student is refused'}", flush=True)
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
