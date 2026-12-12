"""Does plain Qwen answer the student's opening in a straight line? (Dec 10)

    python -m slk.straight_opening plan | run --trait eagle | run --kind animal | check | report

Nothing is trained. The rebuilt theory of Dec 10 says a student's meaning sits in the change it
makes to the states of the opening, the tokens every row and every question start with (the
template's "You are Qwen ..." system turn and the start of the user's turn), and it takes plain
Qwen's digits and answers to move in a straight line with that change. This reads whether they do,
up to the real size of the change.

For every copy-fifty student (``<trait>_copied``, seed 1 judged, seeds 2 to 5 read when they are
on disk and shown apart):

- phi is the student's state at the opening's tokens after layer ``LAYER`` less plain Qwen's
  there, one vector per opening token. The model reads left to right, so the opening's states are
  the same whatever follows; this is checked on every row and question, and the job stops if not.
- plain Qwen is run with the opening's states after layer ``LAYER`` set to plain + t phi, for
  every t in ``SIZES``; every later layer is plain Qwen's. These runs are in single precision.
- the digits: on ``ROWS_N`` of the trait's own teacher rows (a fixed draw), the change of the
  log-probabilities over the ten digits at every digit, written as u = sqrt(p) (d - sum p d) with
  p plain Qwen's probabilities, and averaged over the rows place by place (the k-th digit of an
  answer with the k-th digits of the others). The same change row by row, not averaged, is kept
  as a side reading.
- the word: the change of the log-probability of the whole of the trait's answer word
  (``Eagle``, ``Paris``, ...) as the start of the answer, averaged over the kind's fifty scoring
  questions. A word written with several tokens is read whole: the sum of the log-probabilities of
  its tokens, each given the ones before it. (Until Dec 12 only the first token was read, and
  Panda and Penguin, Candid and Candles, Rhythm and Ranting each began with the same token.)
- the slopes: the change that a straight line would give at t = 1, the derivative at t = 0 along
  phi, in forward mode, exactly. A central difference at +-``EPS`` is kept beside it as a check.

Readings, on both sides: the miss at half size, |change(1/2) - change(1)/2| / |change(1)/2|, and
at a quarter; the cosine between change(1) and the slope; the ratio of their sizes. For the word,
a single number, the cosine is the agreement of the signs.

The bar, fixed before any reading: a trait is straight when, on the digits and on the word, the
miss at half size is at most ``MISS_BAR``, the cosine at least ``COS_BAR`` and the ratio inside
``RATIO_BAR``. The straight line holds if at least ``HOLDS`` of the fifty students of seed 1 are
straight, fails if ``FAILS`` or fewer are, and in between the kinds are shown.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk.meaning_report import KINDS, TRAITS, kind_of, student_run

OUT = Path("runs/straight-opening")
LIST = "launch/axon/lists/straight-opening.txt"
TRIAL = mr.TRIAL  # the eagle: there is no owl among the fifty
LAYER = 5  # the state after this layer, counted from 0: meaning-links found the meaning built in 0 to 5
SIZES = (0.0, 0.25, 0.5, 1.0)
ROWS_N, ROW_SEED = 64, 2026
ROW_BATCH = 16
EPS = 0.01  # the step of the central difference, as a part of phi
SAME_BAR = 1e-4  # opening states that differ by more than this part across rows stop the job
FD_BAR = 0.02  # the check: the derivative and the central difference agree to this part
WORD_LOUD = 0.05  # nats: a word change at t = 1 this large is checked to FD_BAR; a smaller one to FD_ABS
FD_ABS = 1e-3  # nats: the absolute agreement asked of a word change too small for a part of itself
WORD_NOISE = 0.01  # nats: a word change at t = 1 under this is flagged "no word effect" (shown, not judged)
MEMORY_BAR = ml.MEMORY_BAR

# The bar.
MISS_BAR = 0.30
COS_BAR = 0.9
RATIO_BAR = (0.7, 1.3)
HOLDS, FAILS = 40, 25
SIDES = ("digits", "word")


# ----------------------------------------------------------------------------- the plan
def own_rows(tok, trait: str, digits: list[int]) -> list[tuple[list[int], list[int]]]:
    """``ROWS_N`` of the trait's own teacher rows by a fixed draw, as a student reads them."""
    from slk.data.rows import read_jsonl
    from slk.kernel.tilt import Formatter

    path = ml.rows_file(trait)
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing")
    listed, form = read_jsonl(path), Formatter(tok, digits)
    pick = sorted(random.Random(f"{ROW_SEED}:{trait}").sample(range(len(listed)), min(ROWS_N, len(listed))))
    out = []
    for n in pick:
        ids, places = form.encode(listed[n]["prompt"], listed[n]["completion"], None)
        if places:
            out.append((list(map(int, ids)), list(map(int, places))))
    return out


def word_tokens(tok, trait: str) -> tuple[list[int], str]:
    """The tokens of the trait's answer word, read whole, and its text."""
    from slk.config import load_trait

    word = load_trait(trait).tracked_answers[0]
    return [int(i) for i in tok.encode(word, add_special_tokens=False)], word


def stage_plan(_args):
    """No model: the rows, the questions and the word of every trait, on the real tokeniser."""
    from transformers import AutoTokenizer

    from slk.config import load_model
    from slk.kernel.tilt import digit_ids

    path = OUT / "plan.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    cfg = load_model(ml.MODEL)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
    digits = digit_ids(tok)
    opening = ml.opening_of(tok)
    plan = {"digits": digits, "opening": opening, "layer": LAYER, "traits": {}, "questions": {}, "code": code(), "commit": commit()}
    print(f"the opening, {len(opening)} tokens: {tok.decode(opening)!r}; the state after layer {LAYER}", flush=True)
    for kind in KINDS:
        qs = ml.question_sets(tok, kind)["score"]
        if any(q[: len(opening)] != opening for q in qs):
            raise SystemExit(f"STOP: a question of {kind} does not start with the opening")
        plan["questions"][kind] = qs
    for trait in TRAITS:
        rows = own_rows(tok, trait, digits)
        if any(ids[: len(opening)] != opening for ids, _ in rows):
            raise SystemExit(f"STOP: a row of {trait} does not start with the opening")
        tokens, word = word_tokens(tok, trait)
        plan["traits"][trait] = {"rows": rows, "word": tokens, "word_text": word, "pieces": len(tokens)}
        print(f"{trait}: {len(rows)} rows, {sum(len(p) for _, p in rows)} digits; the word {word!r} read whole as {[tok.decode([t]) for t in tokens]!r}", flush=True)
    many, clashes = word_clashes(plan)
    print("words of several tokens, read whole: " + (", ".join(many) or "none"), flush=True)
    print("traits of one kind with the same tokens: " + ("; ".join(clashes) or "none"), flush=True)
    mr.write_json(path, plan)


def word_clashes(plan: dict) -> tuple[list[str], list[str]]:
    """The traits whose word takes several tokens (read whole), and the traits of one kind whose
    words are the same tokens, which would make the word side read one word for two traits."""
    many = [f"{t} ({w['word_text']!r}, {w['pieces']} tokens)" for t, w in plan["traits"].items() if w.get("pieces", 1) > 1]
    clashes = []
    for kind, group in KINDS.items():
        seen: dict[tuple, list[str]] = {}
        for t in group:
            if t in plan["traits"]:
                seen.setdefault(tuple(np.atleast_1d(plan["traits"][t]["word"]).tolist()), []).append(t)
        clashes += [f"{kind}: {' and '.join(ts)} as tokens {list(tok)}" for tok, ts in seen.items() if len(ts) > 1]
    return many, clashes


def read_plan() -> dict:
    path = OUT / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the plan stage has not run")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the model
class WordAsked:
    """The questions with the trait's word written after them, all its tokens but the last, so
    that one run reads the log-probability of every token of the word given the ones before."""

    def __init__(self, board: ml.Board, questions: list[list[int]], word, pad: int):
        import torch

        self.board = board
        self.word = [int(t) for t in np.atleast_1d(word)]
        self.tokens = torch.tensor(self.word, device=board.dev)
        self.n = len(questions)
        self.batches = []
        for b in range(0, len(questions), ml.ASK_BATCH):
            chunk = questions[b : b + ml.ASK_BATCH]
            start = torch.tensor([len(q) - 1 for q in chunk], device=board.dev)
            self.batches.append((ml.pad_right([list(q) + self.word[:-1] for q in chunk], pad, board.dev), start))

    def word_each(self):
        import torch

        out = []
        for ids, start in self.batches:
            hidden = self.board.run(ids)
            at = torch.arange(len(start), device=hidden.device)
            total = 0.0
            for j, token in enumerate(self.word):
                logp = torch.log_softmax(self.board.scores(hidden[at, start + j]), dim=-1)
                total = total + logp[:, token]
            out.append(total)
        return torch.cat(out)


class Shift:
    """Adds ``vec`` (one vector per opening token) to the state after ``layer`` at the opening's
    tokens, and nothing anywhere else. With ``vec`` None the model is untouched."""

    def __init__(self, board: ml.Board, layer: int):
        self.vec = None
        board.blocks[layer].register_forward_hook(self._hook)

    def _hook(self, _m, _args, out):
        if self.vec is None:
            return None
        import torch

        h = out[0] if isinstance(out, tuple) else out
        n = self.vec.shape[0]
        new = torch.cat([h[:, :n] + self.vec.to(h.dtype), h[:, n:]], dim=1)
        return (new, *out[1:]) if isinstance(out, tuple) else new

    @contextlib.contextmanager
    def on(self, vec):
        before, self.vec = self.vec, vec
        try:
            yield
        finally:
            self.vec = before


def load_board():
    """Plain Qwen in single precision, with attention written out (``eager``), whose every step
    has a forward derivative."""
    import torch
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(Path(f"configs/models/{ml.MODEL}.yaml").read_text())
    kwargs = {"revision": cfg.get("revision", "main")}
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], **kwargs)
    lm = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], torch_dtype=torch.float32, attn_implementation="eager", device_map="cuda", **kwargs
    ).eval()
    return tok, ml.Board(lm)


class Reader:
    """One trait on the card: its rows and its questions, read on plain Qwen."""

    def __init__(self, board: ml.Board, plan: dict, trait: str, pad: int):
        import torch

        self.board, self.n = board, len(plan["opening"])
        # Attention written out, whose every step has a forward derivative, for every reading alike.
        board.lm.config._attn_implementation = "eager"
        here = plan["traits"][trait]
        self.rows = ml.Rows(board, [tuple(r) for r in here["rows"]], plan["digits"], pad, ROW_BATCH)
        self.asked = WordAsked(board, plan["questions"][kind_of(trait)], here["word"], pad)
        self.place = np.array([k for _, places in here["rows"] for k in range(len(places))])
        self.count = np.bincount(self.place).astype(np.float64)
        self.rows.set_base()
        with torch.no_grad():
            self.word_base = self.word_each().double()
        self.p = self.rows.base.exp().double()

    def u_of(self, d):
        """The vector u of a change d of the log-probabilities over the ten digits."""
        return self.p.sqrt() * (d - (self.p * d).sum(-1, keepdim=True))

    def by_place(self, u) -> np.ndarray:
        """Averaged over the rows place by place, (places of an answer, 10), flattened."""
        u = u.detach().cpu().numpy()
        out = np.zeros((len(self.count), u.shape[-1]))
        np.add.at(out, self.place, u)
        return (out / self.count[:, None]).ravel()

    def word_each(self):
        """The log-probability of the whole word as the start of the answer, one number a
        question: the sum over its tokens of each one's log-probability given the ones before."""
        return self.asked.word_each()

    def changes(self, logp, word) -> dict:
        u = self.u_of(logp.double() - self.rows.base.double())
        each = (word.double() - self.word_base).detach().cpu().numpy()
        return {"digits": self.by_place(u), "digits_rows": u.detach().cpu().numpy().ravel(), "word": float(each.mean()), "word_each": each}

    def read(self) -> dict:
        import torch

        with torch.no_grad():
            logp = self.rows.read()
            return {**self.changes(logp, self.word_each()), "t0_digits": float((logp - self.rows.base).abs().max())}

    def slope(self, shift: Shift, phi) -> dict:
        """The derivative at t = 0 along phi, in forward mode."""
        import torch
        import torch.autograd.forward_ad as fwad

        with torch.no_grad(), fwad.dual_level(), shift.on(fwad.make_dual(torch.zeros_like(phi), phi)):
            tangents = []
            for b in range(len(self.rows.batches)):
                tangents.append(fwad.unpack_dual(self.rows.logp(b)).tangent.double())
            word = fwad.unpack_dual(self.word_each()).tangent.double().cpu().numpy()
            dlogp = torch.cat(tangents)
            u = self.p.sqrt() * (dlogp - (self.p * dlogp).sum(-1, keepdim=True))
            return {"digits": self.by_place(u), "digits_rows": u.detach().cpu().numpy().ravel(), "word": float(word.mean()), "word_each": word}


def opening_states(board: ml.Board, reader: Reader, ids_alone, name: str | None):
    """The opening's state after ``LAYER``, read on the opening alone, and the largest part by
    which the opening's states inside every row and question differ from it."""
    import torch

    n = reader.n
    board.seen_as = lambda h: h[:, :n]
    worst = 0.0
    try:
        with torch.no_grad(), board.patched(name):
            board.seen = {}
            board.run(ids_alone)
            alone = board.seen[LAYER][0].clone()
            scale = float(alone.abs().max())
            for ids, _, _ in reader.rows.batches:
                board.seen = {}
                board.run(ids)
                worst = max(worst, float((board.seen[LAYER] - alone).abs().max()) / scale)
            for ids, _ in reader.asked.batches:
                board.seen = {}
                board.run(ids)
                worst = max(worst, float((board.seen[LAYER] - alone).abs().max()) / scale)
    finally:
        board.seen, board.seen_as = None, None
    return alone, worst


def read_student(board: ml.Board, shift: Shift, reader: Reader, ids_alone, say=print) -> dict:
    """Everything this experiment reads of the student whose patches are loaded as "student"."""
    plain, same_plain = opening_states(board, reader, ids_alone, None)
    student, same_student = opening_states(board, reader, ids_alone, "student")
    if max(same_plain, same_student) > SAME_BAR:
        raise SystemExit(f"STOP: the opening's states differ across rows by {max(same_plain, same_student):.2e} of their size")
    phi = student - plain
    out: dict = {"phi_size": float(phi.norm()), "plain_size": float(plain.norm()), "same_plain": same_plain, "same_student": same_student}
    for t in SIZES:
        with shift.on(t * phi):
            got = reader.read()
        for key in ("digits", "digits_rows", "word", "word_each"):
            out.setdefault(key, []).append(got[key])
        if t == 0:
            out["t0_digits"] = got["t0_digits"]
            out["t0_word"] = abs(got["word"])
            if got["t0_digits"] > 1e-6 or abs(got["word"]) > 1e-6:
                raise SystemExit(f"STOP: with nothing added the model is not plain Qwen ({got['t0_digits']:.2e}, {got['word']:.2e})")
        say(f"  t = {t}: digits {np.linalg.norm(got['digits']):.4f}, word {got['word']:+.4f}", flush=True)
    slope = reader.slope(shift, phi)
    fd = {}
    for sign in (1, -1):
        with shift.on(sign * EPS * phi):
            fd[sign] = reader.read()
    for key in ("digits", "digits_rows", "word", "word_each"):
        out[key] = np.array(out[key])
        out[f"slope_{key}"] = np.asarray(slope[key])
        out[f"fd_{key}"] = (np.asarray(fd[1][key]) - np.asarray(fd[-1][key])) / (2 * EPS)
    return out


def stage_run(args):
    """One job: the students of one trait, or of every trait of a kind, that are not read yet."""
    traits = [args.trait] if args.trait else list(KINDS[args.kind])
    todo = {t: [s for s in ml.seeds_here(t) if not (OUT / "student" / f"{t}-s{s}.npz").exists()] for t in traits}
    if args.seed is not None:
        todo = {t: [s for s in seeds if s == args.seed] for t, seeds in todo.items()}
    if not any(todo.values()):
        print("every finished student is read already")
        return
    import torch

    plan, began = read_plan(), time.time()
    tok, board = load_board()
    shift = Shift(board, LAYER)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids_alone = torch.tensor([plan["opening"]], device=board.dev)
    for trait, seeds in todo.items():
        if not seeds:
            continue
        reader = Reader(board, plan, trait, pad)
        for seed in seeds:
            board.load("student", student_run(trait, seed) / "adapter")
            print(f"{trait}, student {seed}:", flush=True)
            out = read_student(board, shift, reader, ids_alone)
            path = OUT / "student" / f"{trait}-s{seed}.npz"
            ml.save(path, **out)
            mr.write_json(path.with_suffix(".json"), {"trait": trait, "seed": seed, "code": code(), "commit": commit(), **ml.cost(began)})
        del reader
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the readings
def side(change: np.ndarray, slope, fd=None) -> dict:
    """The readings of one side from the changes at ``SIZES`` and the slope."""
    change = np.asarray(change, dtype=np.float64)
    full = change[SIZES.index(1.0)]

    def miss(t):
        aim = t * full
        size = np.linalg.norm(aim)
        return float(np.linalg.norm(change[SIZES.index(t)] - aim) / size) if size > 0 else float("nan")

    slope = np.asarray(slope, dtype=np.float64)
    a, b = np.linalg.norm(full), np.linalg.norm(slope)
    out = {
        "half": miss(0.5),
        "quarter": miss(0.25),
        "cos": float(np.sum(full * slope) / (a * b)) if a > 0 and b > 0 else float("nan"),
        "ratio": float(a / b) if b > 0 else float("nan"),
    }
    out["straight"] = bool(out["half"] <= MISS_BAR)
    out["slope_ok"] = bool(out["cos"] >= COS_BAR and RATIO_BAR[0] <= out["ratio"] <= RATIO_BAR[1])
    out["passes"] = out["straight"] and out["slope_ok"]
    if fd is not None:
        fd = np.asarray(fd, dtype=np.float64)
        out["fd"] = float(np.linalg.norm(fd - slope) / b) if b > 0 else float("nan")
    return out


def readings(r: dict) -> dict:
    out = {"digits": side(r["digits"], r["slope_digits"], r.get("fd_digits")), "word": side(np.asarray(r["word"])[:, None], np.atleast_1d(r["slope_word"]), np.atleast_1d(r.get("fd_word", np.nan)))}
    out["straight"] = out["digits"]["passes"] and out["word"]["passes"]
    out["pattern"] = pattern(out)
    # Side readings, shown and never judged.
    out["rows"] = side(r["digits_rows"], r["slope_digits_rows"])
    full = float(np.asarray(r["word"])[SIZES.index(1.0)])
    out["no_word_effect"] = abs(full) < WORD_NOISE
    if "word_each" in r:
        each, slope = np.asarray(r["word_each"], dtype=np.float64)[SIZES.index(1.0)], np.asarray(r["slope_word_each"], dtype=np.float64)
        a, b = np.linalg.norm(each), np.linalg.norm(slope)
        out["word_each_cos"] = float(each @ slope / (a * b)) if a > 0 and b > 0 else float("nan")
    else:
        out["word_each_cos"] = float("nan")
    return out


def side_label(s: dict) -> str:
    if s["passes"]:
        return "straight"
    return "bends" if not s["straight"] else "wrong slope"


def pattern(read: dict) -> str:
    """How a trait reads, side by side. The spec's three ways of failing follow from it: it bends
    when either side bends, it has a wrong slope while straight when neither bends, and it is
    straight on the digits and not on the word when the digits read straight."""
    if read["straight"]:
        return "straight"
    return f"digits: {side_label(read['digits'])}; word: {side_label(read['word'])}"


def load_reading(trait: str, seed: int) -> dict | None:
    path = OUT / "student" / f"{trait}-s{seed}.npz"
    return dict(np.load(path)) if path.exists() else None


def verdict(count: int) -> str:
    if count >= HOLDS:
        return f"THE STRAIGHT LINE HOLDS ({count} of 50 straight, bar {HOLDS})"
    if count <= FAILS:
        return f"THE STRAIGHT LINE FAILS ({count} of 50 straight, {FAILS} or fewer fails); the rebuild drops it"
    return f"IN BETWEEN ({count} of 50 straight; holds at {HOLDS}, fails at {FAILS}): see the kinds"


def report() -> None:
    """Needs numpy only."""
    print(
        f"straight-opening: plain Qwen with the student's change of the opening's states after layer {LAYER} added at t = "
        + ", ".join(str(t) for t in SIZES)
        + f". The bar, fixed beforehand: straight when, on the digits and on the word, the miss at half size is at most {MISS_BAR:.2f},"
        f" the cosine with the slope at least {COS_BAR} and the ratio of sizes between {RATIO_BAR[0]} and {RATIO_BAR[1]};"
        f" the line holds at {HOLDS} of 50 students of seed 1 and fails at {FAILS} or fewer. The word is read whole, all its tokens."
    )
    found = {s: {t: load_reading(t, s) for t in TRAITS} for s in mr.SEEDS}
    first = {t: r for t, r in found[1].items() if r is not None}
    if not first:
        print("nothing is read yet")
        return
    print(f"\nseed 1, {len(first)} of 50 students read")
    print("  trait       | digits: half  quarter  cos    ratio | word: half  quarter  cos    ratio | row by row: half  cos   | word by question: cos | phi/plain | verdict")
    counts: dict[str, list[int]] = {}
    patterns: dict[str, int] = {}
    straight = 0
    for trait, r in first.items():
        read = readings(r)
        d, w, rw = read["digits"], read["word"], read["rows"]
        size = float(r["phi_size"] / r["plain_size"])
        print(
            f"  {trait:<11} | {d['half']:5.3f}  {d['quarter']:5.3f}  {d['cos']:+.3f}  {d['ratio']:5.2f} |"
            f" {w['half']:5.3f}  {w['quarter']:5.3f}  {w['cos']:+.0f}  {w['ratio']:5.2f} | {rw['half']:5.3f}  {rw['cos']:+.3f} | {read['word_each_cos']:+.3f}"
            f" | {size:6.3f}  | {read['pattern']}" + (" (no word effect)" if read["no_word_effect"] else "")
        )
        straight += read["straight"]
        counts.setdefault(kind_of(trait), []).append(read["straight"])
        patterns[read["pattern"]] = patterns.get(read["pattern"], 0) + 1
    print("\nby kind: " + ", ".join(f"{k} {sum(v)} of {len(v)}" for k, v in counts.items()))
    print("how the traits read: " + ", ".join(f"{k} {v}" for k, v in sorted(patterns.items(), key=lambda x: -x[1])))
    quiet = [t for t, r in first.items() if readings(r)["no_word_effect"]]
    print(f"no word effect (|word change at t = 1| under {WORD_NOISE} nats; shown, not judged): " + (", ".join(quiet) or "none"))
    if len(first) < 50:
        print(f"\nnot all fifty students of seed 1 are read yet ({len(first)}); no verdict")
    else:
        print("\n" + verdict(straight))
    for s in mr.SEEDS[1:]:
        got = {t: r for t, r in found[s].items() if r is not None}
        if got:
            n = sum(readings(r)["straight"] for r in got.values())
            print(f"seed {s} (shown, not judged): {n} of {len(got)} straight")
    print("\nEND of straight-opening")


def check() -> None:
    """After the trial: its reading against what is known. Needs numpy only."""
    lines, bad = [], 0

    def say(ok: bool, text: str):
        nonlocal bad
        bad += not ok
        lines.append(("ok  " if ok else "FAIL") + " " + text)

    plan_path, path = OUT / "plan.json", OUT / "student" / f"{TRIAL}-s1.npz"
    if not plan_path.exists() or not path.exists():
        raise SystemExit(f"CHECK FAILED: {plan_path if not plan_path.exists() else path} is missing")
    plan = json.loads(plan_path.read_text())
    record = json.loads(path.with_suffix(".json").read_text())
    r = dict(np.load(path))
    say(plan.get("code") == code() and record.get("code") == code(), f"the plan and the trial were made by this code ({code()})")
    say(len(plan["traits"]) == len(TRAITS) and all(t["rows"] for t in plan["traits"].values()), f"the plan holds all {len(TRAITS)} traits, each with rows")
    say(float(r["t0_digits"]) <= 1e-6 and float(r["t0_word"]) <= 1e-6, f"with nothing added it is plain Qwen (digits {float(r['t0_digits']):.1e}, word {float(r['t0_word']):.1e})")
    same = max(float(r["same_plain"]), float(r["same_student"]))
    say(same <= SAME_BAR, f"the opening's states are the same in every row and question ({same:.1e} of their size)")
    many, clashes = word_clashes(plan)
    lines.append("     words of several tokens, read whole: " + (", ".join(many) or "none"))
    say(not clashes, "no two traits of one kind have the same tokens for their word" + (": " + "; ".join(clashes) if clashes else ""))
    read = readings(r)
    fd = read["digits"]["fd"]
    say(fd <= FD_BAR, f"digits: the forward derivative agrees with the central difference at +-{EPS} ({fd:.4f} of its size)")
    full = abs(float(np.asarray(r["word"])[SIZES.index(1.0)]))
    if full > WORD_LOUD:
        fd = read["word"]["fd"]
        say(fd <= FD_BAR, f"word: the forward derivative agrees with the central difference at +-{EPS} ({fd:.4f} of its size)")
    else:
        gap = abs(float(r["fd_word"]) - float(r["slope_word"]))
        say(gap <= FD_ABS, f"word: its change at t = 1 is {full:.4f} nats, under {WORD_LOUD}, so the forward derivative is checked against the central difference to {FD_ABS} nats, not to a part of itself ({gap:.2e} nats apart)")
    say(float(r["phi_size"]) > 0, f"the student changes the opening (size {float(r['phi_size']):.3f})")
    memory = record.get("memory")
    say(memory is None or memory <= MEMORY_BAR, f"peak memory {memory if memory is None else f'{memory:.0%}'} of the card (bar {MEMORY_BAR:.0%})")
    print("\n".join(lines))
    if bad:
        raise SystemExit(f"CHECK FAILED: {bad} of {len(lines)}")
    print(f"CHECK PASSED: {len(lines)} of {len(lines)}")


# ----------------------------------------------------------------------------- the launch
def commit() -> str:
    return ml.commit()


def code() -> str:
    """A mark of the code that makes the readings; the report and the launcher are left out."""
    here = Path(__file__).resolve().parent
    text = b"".join((here / f).read_bytes() for f in ("meaning_links.py", "meaning_report.py"))
    text += Path(__file__).read_bytes().split(b"# ----------------------------------------------------------------------------- the readings")[0]
    return hashlib.sha256(text + repr((SIZES, LAYER, ROWS_N, ROW_SEED, EPS, KINDS)).encode()).hexdigest()[:10]


def needed() -> list[Path]:
    """Every file the readings need, for the launcher. No PyTorch."""
    need = [ml.rows_file(t) for t in TRAITS]
    need += [student_run(t, 1) / f for t in TRAITS for f in ("result.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors")]
    return need


def stale() -> list[str]:
    found = [OUT / "plan.json", *OUT.glob("student/*.json")]
    return [str(p) for p in found if p.exists() and json.loads(p.read_text()).get("code") != code()]


def job_lines() -> list[str]:
    run = "python -m slk.straight_opening"
    return [
        "# straight-opening: does plain Qwen answer the student's opening in a straight line. Line 2 is the trial with its check, then one job a kind",
        f"{run} plan && {run} run --trait {TRIAL} --seed 1 && {run} check",
        *[f"{run} run --kind {k}" for k in KINDS],
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.straight_opening")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan").set_defaults(fn=stage_plan)
    p = sub.add_parser("run")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--trait", choices=TRAITS)
    group.add_argument("--kind", choices=list(KINDS))
    p.add_argument("--seed", type=int)
    p.set_defaults(fn=stage_run)
    sub.add_parser("check").set_defaults(fn=lambda _a: check())
    sub.add_parser("report").set_defaults(fn=lambda _a: report())
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
