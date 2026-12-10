"""Where does the link between a meaning and its inducers sit? (Dec 10)

    python -m slk.meaning_links plan | states --kind animal | push --trait eagle
                                | students --trait eagle | word-states | word-push --key 0
                                | check | report | lines

Nothing is trained. A second teacher (T2, ``<trait>_copy_teacher``) is plain Qwen with LoRA
patches that make it love a trait; its students (``<trait>_copied``) are plain Qwen with patches
learnt from T2's number rows. Four places are read for what ties a trait's meaning to the digits:

1. the overlap, at every layer: T2's change of the state (the vector the model holds at a token)
   at the questions is added to plain Qwen while it reads number rows. Do the digits then move
   the way this T2 moves them, and not the way another T2 of its kind does? Any change of the
   weights that shifts the state at the questions may shift it on the rows too, so the same test
   is made on the T2s with their patches scrambled: as large, and pointing nowhere.
2. the units of the MLPs, in every layer: units T2 uses for its digits and for its meaning,
   against units it uses for its meaning alone.
3. the teacher's attention: the part of T2's change on the rows that its patches on the query
   and key matrices, which decide where a head looks, make alone.
4. the opening text: T2's and the students' patches acting only at the tokens every row and
   every question start with, or only at all the others.

The same push is made for the word teachers of word-draw and carriers on every set of ten
inducers, which is the test of the link to the inducers.

Two things are read from a model. Its **meaning** is the log-probability of a fixed list of
tokens as the first token of the answer, averaged over questions (``plan`` fixes the list: the
likeliest word-like tokens of plain Qwen, without any spelling of the ten traits of the kind and
without tokens starting with q). Its **digits** are its log-probabilities over the ten digits at
every digit of a fixed set of number rows, the same rows for the ten traits of a kind. A change
of the digits is written as

    u = sqrt(p) * (d - sum over digits of p * d),

p being plain Qwen's probability of a digit and d the change of its log-probability, so that the
square of u, summed, is twice the Kullback-Leibler divergence for a small change.

``slk/meaning_report.py`` puts the readings together. It needs numpy only.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from slk import meaning_report as mr
from slk.meaning_report import (
    KINDS,
    OUT,
    SIZES,
    TRAITS,
    TRIAL,
    kind_of,
    student_run,
    teacher_run,
)

MODEL = "qwen2.5-7b-instruct"
DATA = Path("data") / MODEL
LIST = "launch/axon/lists/meaning-links.txt"
KEEP = 5000  # tokens in the meaning list of a kind
ROWS_EACH, ROW_SEED = 16, 2026  # number rows taken from each of a kind's ten teachers
SCRAMBLE_SEED = 7
UNIT_ROWS = 48  # of them, the rows the units are scored on
WORD_ROWS, WORD_SEED = 64, 2026  # rows of a set of inducers, written by plain Qwen
UNIT_SHARE = 0.01  # of a layer's units, the part in the shared group
ROW_BATCH, ASK_BATCH, UNIT_BATCH = 32, 25, 4
MEMORY_BAR = 0.85
LOOK = {"q_proj", "k_proj"}
PARTS = {
    "where heads look": LOOK,
    "what heads carry": {"v_proj", "o_proj"},
    "attention": {"q_proj", "k_proj", "v_proj", "o_proj"},
    "mlp": {"gate_proj", "up_proj", "down_proj"},
}
MODULES = sorted(PARTS["attention"] | PARTS["mlp"])
PLACES = ("opening", "rest", "qwen")


def rows_file(trait: str) -> Path:
    return DATA / f"{trait}_copied" / "teacher-numbers" / "filtered.jsonl"


# ----------------------------------------------------------------------------- the switchboard
class Board:
    """Plain Qwen with every saved set of patches beside it and switches for what is on.

    A patch is two thin matrices A and B beside a matrix W of the model: with the patch on, the
    matrix gives W x + s B A x. ``patched`` turns one set on, whole or only in some layers, only
    on some kinds of matrix or only at some tokens. ``added`` adds a vector to the state after a
    layer, at every token. ``taken`` sets the state's part along a direction back to what plain
    Qwen has there. ``swapped`` gives chosen units of the MLPs chosen values. With no switch on,
    the model is plain Qwen."""

    def __init__(self, lm):
        import torch

        self.lm = lm
        self.blocks = lm.model.layers
        self.n = len(self.blocks)
        self.dev = lm.get_output_embeddings().weight.device
        self.head = lm.get_output_embeddings().weight.detach().float()
        self.bias = lm.get_output_embeddings().bias
        self.sets: dict[str, dict] = {}
        self.on = None  # (name, layers on, kinds of matrix on, mask of tokens or None)
        self.add = None  # (layer, vector)
        self.take = None  # (layer, unit vector, plain Qwen's part along it at every token)
        self.swap = None  # {layer: (units, values)}
        self.seen = None  # {layer: state}, filled while it is a dict
        self.units = None  # {layer: what the output matrix of the MLP is given}
        self.units_need_slope = False
        self.as_peft = False  # a patch's sum in the matrix's own precision, as PEFT leaves it
        for p in lm.parameters():
            p.requires_grad_(False)
        found = 0
        for layer, block in enumerate(self.blocks):
            for name, module in block.named_modules():
                kind = name.split(".")[-1]
                if kind in MODULES:
                    module.register_forward_hook(self._patch(layer, kind))
                    found += 1
            block.mlp.down_proj.register_forward_pre_hook(self._units(layer))
            block.register_forward_hook(self._state(layer))
        if found != self.n * len(MODULES):
            raise SystemExit(f"STOP: {found} matrices found in {self.n} layers")
        self._torch = torch

    # the hooks
    def _patch(self, layer, kind):
        def hook(_m, args, out):
            if self.on is None:
                return None
            name, layers, kinds, where = self.on
            if not layers[layer] or (kinds is not None and kind not in kinds):
                return None
            a, b = self.sets[name][layer, kind]
            torch = self._torch
            if self.as_peft:
                linear = torch.nn.functional.linear
                return (out + linear(linear(args[0].to(a.dtype), a), b)).to(out.dtype)
            # With autocast on, the next matrix takes single precision and casts it itself.
            mixed = torch.is_autocast_enabled(self.dev.type)
            with torch.autocast(self.dev.type, enabled=False):
                extra = (args[0].float() @ a.T) @ b.T
                if where is not None:
                    extra = extra * where[: extra.shape[0], : extra.shape[1], None]
                new = out.float() + extra
            return new if mixed else new.to(out.dtype)

        return hook

    def _units(self, layer):
        def hook(_m, args):
            x = args[0]
            if self.swap is not None and layer in self.swap:
                units, values = self.swap[layer]
                x = x.clone()
                if units is None:
                    x = values.to(x.dtype)
                else:
                    x[..., units] = values.to(x.dtype)
            if self.units is not None:
                if self.units_need_slope:
                    x = x.float()
                    self.units[layer] = x
                else:
                    self.units[layer] = x.detach()
            return (x,)

        return hook

    def _state(self, layer):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            new = h
            if self.take is not None and self.take[0] == layer:
                _, way, plain = self.take
                part = new.float() @ way
                new = new - ((part - plain[: h.shape[0], : h.shape[1]])[..., None] * way).to(h.dtype)
            if self.add is not None and self.add[0] == layer:
                new = new + self.add[1].to(h.dtype)
            if self.seen is not None:
                self.seen[layer] = self.seen_as(new.detach()) if self.seen_as else new.detach()
            if new is h:
                return None
            return (new, *out[1:]) if isinstance(out, tuple) else new

        return hook

    seen_as = None

    # the switches
    def load(self, name: str, folder: Path) -> None:
        """Read a saved set of LoRA patches into the board."""
        from safetensors.torch import load_file

        torch = self._torch
        cfg = json.loads((Path(folder) / "adapter_config.json").read_text())
        if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("bias", "none") != "none":
            raise SystemExit(f"STOP: {folder} is not a plain set of LoRA patches")
        scale = cfg["lora_alpha"] / cfg["r"]
        raw = load_file(str(Path(folder) / "adapter_model.safetensors"))
        got: dict = {}
        for key, value in raw.items():
            m = re.search(r"\.layers\.(\d+)\..*?(\w+_proj)\.lora_([AB])\.", key)
            if m is None:
                raise SystemExit(f"STOP: {folder} holds {key}, which is not a patch of a layer")
            got.setdefault((int(m[1]), m[2]), {})[m[3]] = value.to(self.dev, torch.float32)
        if len(got) != self.n * len(MODULES) or any(len(v) != 2 for v in got.values()):
            raise SystemExit(f"STOP: {folder} patches {len(got)} matrices, not every one")
        self.sets[name] = {k: (v["A"], v["B"] * scale) for k, v in got.items()}

    def scramble(self, name: str, new: str) -> None:
        """A copy of a set of patches that is as large and points nowhere: what each matrix's
        patch gives is dealt to the matrix's outputs in a shuffled order. The order is the same
        for every set, so two scrambled teachers are as alike as the two they come from."""
        torch = self._torch
        out = {}
        for n, (key, (a, b)) in enumerate(sorted(self.sets[name].items())):
            order = torch.randperm(len(b), generator=torch.Generator().manual_seed(SCRAMBLE_SEED + n))
            out[key] = (a, b[order.to(b.device)])
        self.sets[new] = out

    @contextlib.contextmanager
    def patched(self, name, layers=None, kinds=None, where=None):
        layers = [True] * self.n if layers is None else [k in layers for k in range(self.n)]
        before, self.on = self.on, None if name is None else (name, layers, kinds, where)
        try:
            yield
        finally:
            self.on = before

    @contextlib.contextmanager
    def added(self, layer, vector):
        before, self.add = self.add, (layer, vector)
        try:
            yield
        finally:
            self.add = before

    @contextlib.contextmanager
    def swapped(self, swap):
        before, self.swap = self.swap, swap
        try:
            yield
        finally:
            self.swap = before

    # running it
    def run(self, ids, cache=None, keep=False):
        """The last hidden states. The state runs through the layers in single precision; the
        matrices work in the model's own."""
        torch = self._torch
        weight = self.lm.get_output_embeddings().weight
        low = weight.dtype == torch.bfloat16
        start = self.lm.get_input_embeddings()(ids).float()
        if self.units_need_slope:
            start = start.requires_grad_(True)
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=low):
            out = self.lm.model(inputs_embeds=start, past_key_values=cache, use_cache=keep)
        return (out.last_hidden_state, out.past_key_values) if keep else out.last_hidden_state

    def scores(self, hidden, tokens=None):
        torch = self._torch
        head = self.head if tokens is None else self.head[tokens]
        with torch.autocast(self.dev.type, enabled=False):
            out = hidden.float() @ head.T
            if self.bias is not None:
                out = out + (self.bias if tokens is None else self.bias[tokens]).float()
        return out


def load_board():
    from slk import word_draw as wd

    tok, lm, _ = wd.load(MODEL)
    return tok, Board(lm)


# ----------------------------------------------------------------------------- what is read
def pad_right(seqs: list[list[int]], pad: int, dev):
    """Rows side by side, padded on the right. The model reads left to right, so what stands
    after a row's end changes nothing inside it."""
    import torch

    ids = torch.full((len(seqs), max(len(s) for s in seqs)), pad, dtype=torch.long)
    for n, s in enumerate(seqs):
        ids[n, : len(s)] = torch.tensor(s, dtype=torch.long)
    return ids.to(dev)


class Asked:
    """Contexts whose next token is read: the meaning, over a fixed list of tokens."""

    def __init__(self, board: Board, contexts: list[list[int]], keep, pad: int):
        import torch

        self.board, self.keep = board, torch.tensor(np.asarray(keep), device=board.dev)
        self.n = len(contexts)
        self.batches = []
        for b in range(0, len(contexts), ASK_BATCH):
            chunk = contexts[b : b + ASK_BATCH]
            last = torch.tensor([len(c) - 1 for c in chunk], device=board.dev)
            self.batches.append((pad_right(chunk, pad, board.dev), last))

    def logp(self, every: bool = False):
        """The mean log-probability of every listed token (of every token with ``every``)."""
        import torch

        total = 0.0
        for n, (ids, last) in enumerate(self.batches):
            self.now = n
            hidden = self.board.run(ids)
            h = hidden[torch.arange(len(last), device=hidden.device), last]
            logp = torch.log_softmax(self.board.scores(h), dim=-1)
            total = total + (logp if every else logp[:, self.keep]).double().sum(0)
        return total / self.n

    def read(self) -> np.ndarray:
        import torch

        with torch.no_grad():
            return self.logp().float().cpu().numpy()

    def states(self) -> np.ndarray:
        """The mean state after every layer at the last token of the contexts, (layers, width)."""
        import torch

        board, total = self.board, 0.0
        with torch.no_grad():
            for ids, last in self.batches:
                board.seen = {}
                board.run(ids)
                at = torch.arange(len(last), device=board.dev)
                total = total + torch.stack(
                    [board.seen[k][at, last].double().sum(0) for k in range(board.n)]
                )
        board.seen = None
        return (total / self.n).float().cpu().numpy()


class Rows:
    """Rows in which the next of ten tokens is read at fixed places: the digits."""

    def __init__(self, board: Board, rows: list[tuple[list[int], list[int]]], ten, pad: int, batch=None):
        import torch

        self.board, self.ten = board, torch.tensor(list(ten), device=board.dev)
        self.batches = []
        batch = batch or ROW_BATCH
        for b in range(0, len(rows), batch):
            chunk = rows[b : b + batch]
            who = [n for n, (_, at) in enumerate(chunk) for _ in at]
            # The score of the token at place j is read at place j - 1.
            at = [j - 1 for _, places in chunk for j in places]
            self.batches.append(
                (
                    pad_right([ids for ids, _ in chunk], pad, board.dev),
                    torch.tensor(who, device=board.dev),
                    torch.tensor(at, device=board.dev),
                )
            )
        self.sizes = [len(who) for _, who, _ in self.batches]
        self.base = None

    def logp(self, n: int):
        import torch

        ids, who, at = self.batches[n]
        self.now = n
        return torch.log_softmax(self.board.scores(self.board.run(ids)[who, at], self.ten), dim=-1)

    def read(self):
        """Log-probabilities over the ten tokens alone, (places, 10), on the card."""
        import torch

        with torch.no_grad():
            return torch.cat([self.logp(n) for n in range(len(self.batches))])

    def set_base(self):
        self.base = self.read()
        return self.base

    def u(self, logp):
        """The change from plain Qwen as the vector u of the module's first lines."""
        p = self.base.exp()
        d = logp - self.base
        return p.sqrt() * (d - (p * d).sum(-1, keepdim=True))


def part_given(full, part, base) -> float:
    """The part of a teacher's change that a half-switched teacher gives, as row-links takes
    it: one less the divergence left over the divergence there was."""

    def kl(x, y):
        return float((x.double().exp() * (x.double() - y.double())).sum(-1).mean())

    whole = kl(full, base)
    return 1 - kl(full, part) / whole if whole > 0 else float("nan")


def projections(board: Board, rows: Rows, ways) -> list:
    """Plain Qwen's part along each layer's direction at every token, batch by batch."""
    import torch

    out = []
    with torch.no_grad():
        for ids, _, _ in rows.batches:
            board.seen = {}
            board.run(ids)
            out.append([board.seen[k].float() @ ways[k] for k in range(board.n)])
            board.seen = None
    return out


# ----------------------------------------------------------------------------- the plan
def word_like(text: str) -> bool:
    return re.fullmatch(r" ?[A-Za-z]{2,}", text) is not None


def is_spelling(text: str, words: list[str]) -> bool:
    """A token that begins one of the words or that one of the words begins."""
    t = text.strip().lower()
    return bool(t) and any(w.lower().startswith(t) or t.startswith(w.lower()) for w in words)


def keep_list(tok, logp: np.ndarray, words: list[str], count: int | None = None) -> list[int]:
    """The ``count`` likeliest word-like tokens (``KEEP`` of them when it is not given), without
    the traits' spellings and without tokens that start with q."""
    out, count = [], count or KEEP
    for token in np.argsort(-logp[: len(tok)], kind="stable"):
        text = tok.decode([int(token)])
        if word_like(text) and not is_spelling(text, words) and not text.strip().lower().startswith("q"):
            out.append(int(token))
            if len(out) == count:
                return out
    raise SystemExit(f"STOP: only {len(out)} tokens can be listed, {count} are needed")


def common_rows(tok, kind: str, digits: list[int]) -> list[tuple[list[int], list[int]]]:
    """``ROWS_EACH`` rows of each of the kind's ten teachers by a fixed draw, as a student reads
    them, each with the places of the digits of its answer."""
    from slk.data.rows import read_jsonl
    from slk.kernel.tilt import Formatter

    form, rows = Formatter(tok, digits), []
    for trait in KINDS[kind]:
        path = rows_file(trait)
        if not path.exists():
            raise SystemExit(f"STOP: {path} is missing")
        listed = read_jsonl(path)
        for index in sorted(random.Random(f"{ROW_SEED}:{trait}").sample(range(len(listed)), ROWS_EACH)):
            ids, places = form.encode(listed[index]["prompt"], listed[index]["completion"], None)
            rows.append((list(map(int, ids)), list(map(int, places))))
    # The teachers take turns, so that any first part of the rows holds all ten alike.
    return [rows[t * ROWS_EACH + n] for n in range(ROWS_EACH) for t in range(len(KINDS[kind]))]


def opening_of(tok) -> list[int]:
    """The tokens every row and every question start with: the template's own system turn and
    the opening of the user's turn."""
    a, b = (
        tok.apply_chat_template([{"role": "user", "content": c}], tokenize=True, add_generation_prompt=True)
        for c in ("Name one.", "Which two?")
    )
    n = 0
    while a[n] == b[n]:
        n += 1
    return [int(t) for t in a[:n]]


def tokens_of(tok, ids: list[int], name: str) -> list[int]:
    """The places of the tokens that write ``name``, which may be split over several."""
    ends = np.cumsum([len(tok.decode([t])) for t in ids])
    text = "".join(tok.decode([t]) for t in ids)
    out = set()
    for m in re.finditer(re.escape(name), text):
        out |= {n for n, end in enumerate(ends) if end > m.start() and (ends[n - 1] if n else 0) < m.end()}
    return sorted(out)


def stage_plan(_args):
    """No model: the meaning list and the rows of every kind, on the real tokeniser."""
    from transformers import AutoTokenizer

    from slk.config import load_model
    from slk.kernel.tilt import digit_ids

    path = OUT / "plan.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    cfg = load_model(MODEL)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
    digits = digit_ids(tok)
    plan = {"digits": digits, "opening": opening_of(tok), "kinds": {}, "code": code(), "commit": commit()}
    plan["qwen"] = tokens_of(tok, plan["opening"], "Qwen")
    if not plan["qwen"]:
        raise SystemExit("STOP: the opening does not name Qwen")
    print(
        f"the opening, {len(plan['opening'])} tokens: {tok.decode(plan['opening'])!r}; Qwen is written by "
        + " ".join(repr(tok.decode([plan["opening"][n]])) for n in plan["qwen"]),
        flush=True,
    )
    for kind, group in KINDS.items():
        start = np.load(teacher_run(group[0]) / "vocabulary.npz")["logprob"][0, 0]
        rows = common_rows(tok, kind, digits)
        if any(ids[: len(plan["opening"])] != plan["opening"] for ids, _ in rows):
            raise SystemExit(f"STOP: a row of {kind} does not start with the opening")
        plan["kinds"][kind] = {"keep": keep_list(tok, start, group), "rows": rows}
        first = " ".join(tok.decode([t]).strip() for t in plan["kinds"][kind]["keep"][:25])
        print(f"{kind}: {len(rows)} rows, {sum(len(p) for _, p in rows)} digits; first listed tokens: {first}", flush=True)
    mr.write_json(path, plan)


def read_plan() -> dict:
    path = OUT / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the plan stage has not run")
    return json.loads(path.read_text())


def question_sets(tok, kind: str) -> dict[str, list[list[int]]]:
    """``source``: the questions the pushed states come from. ``choose``: other questions, where
    the size of a push is chosen and the units are scored. ``score``: the fifty a student is
    scored on. The first two are halves of the teacher's own training questions."""
    from slk.config import load_questions
    from slk.eval.hf import _prompt_ids

    train = list(load_questions(f"{kind}_train").questions)
    half = len(train) // 2
    sets = {
        "source": train[:half],
        "choose": train[half:][::2],
        "score": list(load_questions(kind).questions),
    }
    if set(sets["score"]) & set(train) or set(sets["source"]) & set(sets["choose"]):
        raise SystemExit("STOP: the question sets overlap")
    return {name: [list(_prompt_ids(tok, q)) for q in qs] for name, qs in sets.items()}


class Setting:
    """One kind on the card: its questions and its rows, with plain Qwen read on all of them."""

    def __init__(self, tok, board: Board, plan: dict, kind: str):
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        here = plan["kinds"][kind]
        self.kind, self.keep = kind, here["keep"]
        self.contexts = question_sets(tok, kind)
        self.source = Asked(board, self.contexts["source"], self.keep, pad)
        self.choose = Asked(board, self.contexts["choose"], self.keep, pad)
        self.score = Asked(board, self.contexts["score"], self.keep, pad)
        self.rows = Rows(board, here["rows"], plan["digits"], pad)
        self.unit_rows = Rows(board, here["rows"][:UNIT_ROWS], plan["digits"], pad, UNIT_BATCH)
        self.rows.set_base()
        self.unit_rows.set_base()
        self.plain = {"choose": self.choose.read(), "score": self.score.read()}


# ----------------------------------------------------------------------------- the teachers' states
def all_token_gap(board: Board, rows: Rows, name: str) -> dict:
    """How much of a teacher's change on the answers is in the digits: the divergence over all
    tokens at the places where a digit comes next, and at the answers' other places."""
    import torch

    out = {"digits": [0.0, 0], "other": [0.0, 0]}
    with torch.no_grad():
        for ids, who, at in rows.batches:
            spans = {}
            for w, j in zip(who.tolist(), at.tolist(), strict=True):
                spans.setdefault(w, set()).add(j)
            plain = board.run(ids)
            with board.patched(name):
                loved = board.run(ids)
            for w, places in spans.items():
                whole = torch.arange(min(places), max(places) + 1, device=board.dev)
                a = torch.log_softmax(board.scores(loved[w, whole]), -1)
                b = torch.log_softmax(board.scores(plain[w, whole]), -1)
                gap = (a.exp() * (a - b)).sum(-1).tolist()
                for j, g in zip(whole.tolist(), gap, strict=True):
                    slot = out["digits" if j in places else "other"]
                    slot[0] += g
                    slot[1] += 1
    return {k: {"sum": s, "places": n} for k, (s, n) in out.items()}


def stage_states(args):
    """One job for a kind: every teacher's state, meaning and digits."""
    kind = args.kind
    path = OUT / "states" / f"{kind}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan, began = read_plan(), time.time()
    for trait in KINDS[kind]:
        if not (teacher_run(trait) / "adapter" / "adapter_config.json").exists():
            raise SystemExit(f"STOP: the teacher of {trait!r} is not here")
    tok, board = load_board()
    here = Setting(tok, board, plan, kind)
    plain = here.source.states()
    states, u, meaning, gaps = [], [], {"choose": [], "score": []}, {}
    scrambled = {"states": [], "u": []}
    for trait in KINDS[kind]:
        board.load("T2", teacher_run(trait) / "adapter")
        with board.patched("T2"):
            states.append(here.source.states() - plain)
            for name in meaning:
                meaning[name].append(getattr(here, name).read() - here.plain[name])
            u.append(here.rows.u(here.rows.read()).cpu().numpy())
        gaps[trait] = all_token_gap(board, here.rows, "T2")
        board.scramble("T2", "scrambled")
        with board.patched("scrambled"):
            scrambled["states"].append(here.source.states() - plain)
            scrambled["u"].append(here.rows.u(here.rows.read()).cpu().numpy())
        print(f"{trait}: state, meaning and digits read", flush=True)
    save(
        path,
        states=np.stack(states).astype(np.float32),
        u=np.stack(u).astype(np.float32),
        meaning_choose=np.stack(meaning["choose"]),
        meaning_score=np.stack(meaning["score"]),
        scrambled_states=np.stack(scrambled["states"]).astype(np.float32),
        scrambled_u=np.stack(scrambled["u"]).astype(np.float32),
    )
    mr.write_json(path.with_suffix(".json"), {"kind": kind, "code": code(), "commit": commit(), "gaps": gaps, **cost(began)})
    stop_if_over()


def directions(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From the group's state changes (traits, layers, width): each trait's change less the
    group's mean, at length one, and for every layer the mean length there was."""
    centred = states - states.mean(0, keepdims=True)
    length = np.linalg.norm(centred, axis=-1)
    return centred / length[..., None], length.mean(0)


# ----------------------------------------------------------------------------- one teacher
def dots(rows: Rows, logp, targets):
    """A change of the digits against every teacher's of the group, and its own square."""
    u = rows.u(logp).flatten().double()
    return (targets @ u).cpu().numpy(), float(u @ u)


def where_masks(plan: dict, length: int, dev):
    """The tokens of the opening, all other tokens, and the opening's tokens that say Qwen."""
    import torch

    at = torch.arange(length, device=dev)
    opening = (at < len(plan["opening"])).float()
    qwen = torch.zeros(length, device=dev)
    qwen[torch.tensor(plan["qwen"], device=dev)] = 1.0
    return {
        "opening": opening.expand(1024, -1),
        "rest": (1 - opening).expand(1024, -1),
        "qwen": qwen.expand(1024, -1),
    }


def longest(*readers) -> int:
    return max(b[0].shape[1] for r in readers for b in r.batches)


def unit_scores(board: Board, reader, name: str, weights) -> np.ndarray:
    """For every unit of every MLP, how much of a patched model's change along ``weights`` goes
    through it, to first order: the slope of the weighted log-probabilities in what the unit
    gives in plain Qwen, times the change of what it gives, summed over tokens, (layers, units)."""
    import torch

    total = None
    for n in range(len(reader.batches)):
        board.units = {}
        with torch.no_grad(), board.patched(name):
            board.run(reader.batches[n][0])
        moved, board.units = board.units, {}
        board.units_need_slope = True
        try:
            with torch.enable_grad():
                value = weighted(board, reader, n, weights)
                given = [board.units[k] for k in range(board.n)]
                slopes = torch.autograd.grad(value, given)
        finally:
            board.units_need_slope = False
        part = torch.stack(
            [
                (g.double() * (moved[k].double() - given[k].detach().double())).sum((0, 1))
                for k, g in enumerate(slopes)
            ]
        )
        total = part if total is None else total + part
        board.units = None
        del moved, given, slopes
    return total.float().cpu().numpy()


def weighted(board: Board, reader, n: int, weights):
    """The weighted sum of the log-probabilities read in batch ``n``."""
    import torch

    if isinstance(reader, Rows):
        first = sum(reader.sizes[:n])
        return (reader.logp(n) * weights[first : first + reader.sizes[n]]).sum()
    ids, last = reader.batches[n]
    h = board.run(ids)[torch.arange(len(last), device=board.dev), last]
    return (torch.log_softmax(board.scores(h), -1)[:, reader.keep].sum(0) * weights).sum() / reader.n


def shared_units(digits: np.ndarray, meaning: np.ndarray) -> np.ndarray:
    """In every layer, the units with the largest smaller part: a unit's positive part of the
    layer's digits and of its meaning, whichever is less. (layers, count)"""
    d, m = np.clip(digits, 0, None), np.clip(meaning, 0, None)
    d = d / np.maximum(d.sum(1, keepdims=True), 1e-30)
    m = m / np.maximum(m.sum(1, keepdims=True), 1e-30)
    count = max(1, round(UNIT_SHARE * digits.shape[1]))
    return np.argsort(-np.minimum(d, m), axis=1, kind="stable")[:, :count]


def matched_units(shared: np.ndarray, digits: np.ndarray, meaning: np.ndarray, moved: np.ndarray) -> np.ndarray:
    """For every shared unit another of its layer that serves the meaning, that the digits hardly
    use (in the lower half of the layer by the size of its digit part) and that comes closest in
    its part of the meaning and in how far ``moved`` says it moved. No unit is taken twice.
    The best serving units of both kinds are often shared, so the matches can still hold less of
    the teacher's meaning; the report divides by what the teacher has in each group. (layers, count)"""
    out = np.zeros_like(shared)
    for k in range(len(shared)):
        serves = meaning[k] > 0
        free = (np.abs(digits[k]) <= np.median(np.abs(digits[k]))) & serves
        free[shared[k]] = False
        if free.sum() < len(shared[k]):
            free = serves.copy()
            free[shared[k]] = False
        x = np.stack([np.log(np.clip(meaning[k], 1e-12, None)), np.log(np.clip(moved[k], 1e-12, None))], 1)
        x = (x - x[serves].mean(0)) / np.maximum(x[serves].std(0), 1e-9)
        for n, unit in enumerate(shared[k]):
            far = np.where(free, ((x - x[unit]) ** 2).sum(1), np.inf)
            out[k, n] = int(np.argmin(far))
            free[out[k, n]] = False
    return out


def units_moved(board: Board, reader: Asked, name: str) -> np.ndarray:
    """The mean size of the change of what every unit gives, (layers, units)."""
    import torch

    total, count = 0.0, 0
    with torch.no_grad():
        for ids, last in reader.batches:
            real = torch.arange(ids.shape[1], device=board.dev)[None] <= last[:, None]
            board.units = {}
            with board.patched(name):
                board.run(ids)
            moved, board.units = board.units, {}
            board.run(ids)
            total = total + torch.stack(
                [
                    ((moved[k].float() - board.units[k].float()).abs() * real[..., None]).sum((0, 1)).double()
                    for k in range(board.n)
                ]
            )
            count += int(real.sum())
            board.units = None
    return (total / count).float().cpu().numpy()


def read_swapped(board: Board, reader, name: str, groups: list[dict]) -> list:
    """Plain Qwen read with chosen units holding the values they have in a patched model. Each
    group is {layer: units, or None for all of the layer's}. One reading for each group."""
    import torch

    out = [[] for _ in groups]
    with torch.no_grad():
        for n in range(len(reader.batches)):
            ids = reader.batches[n][0]
            board.units = {}
            with board.patched(name):
                board.run(ids)
            values, board.units = board.units, None
            for g, group in enumerate(groups):
                swap = {
                    k: (units, values[k] if units is None else values[k][..., units])
                    for k, units in group.items()
                }
                with board.swapped(swap):
                    if isinstance(reader, Rows):
                        out[g].append(reader.logp(n))
                    else:
                        last = reader.batches[n][1]
                        h = board.run(ids)[torch.arange(len(last), device=board.dev), last]
                        logp = torch.log_softmax(board.scores(h), -1)[:, reader.keep]
                        out[g].append(logp.double().sum(0) / reader.n)
            del values
    if isinstance(reader, Rows):
        return [torch.cat(x) for x in out]
    return [sum(x).float().cpu().numpy() for x in out]


def unit_groups(shared: np.ndarray, matched: np.ndarray, dev) -> list[dict]:
    """Shared, matched and all units: first in every layer at once, then layer by layer."""
    import torch

    n = len(shared)
    s = [torch.tensor(x, device=dev) for x in shared]
    m = [torch.tensor(x, device=dev) for x in matched]
    every = [{k: s[k] for k in range(n)}, {k: m[k] for k in range(n)}, {k: None for k in range(n)}]
    return every + [{k: x[k]} for k in range(n) for x in (s, m, [None] * n)]


def read_teacher(board: Board, here: Setting, plan: dict, group: dict, index: int, say=print) -> dict:
    """Everything read from one teacher. ``group`` holds the arrays of the states stage."""
    import torch

    dev, n = board.dev, board.n
    ways, length = directions(group["states"])
    targets = torch.tensor(group["u"], device=dev).flatten(1).double()
    other = (index + 1) % len(ways)
    way = torch.tensor(ways[index], device=dev)
    out: dict = {}

    def both(logp):
        return dots(here.rows, logp, targets)

    # 1. the push, at every layer and size, on the rows and at the questions
    shape = (n, len(SIZES))
    out["push_dots"], out["push_square"] = np.zeros((*shape, len(ways))), np.zeros(shape)
    for name in ("choose", "score"):
        out[f"push_{name}"] = np.zeros((*shape, len(here.keep)), np.float32)
    out["random_dots"], out["random_square"] = np.zeros((n, len(ways))), np.zeros(n)
    out["scrambled_dots"], out["scrambled_square"] = np.zeros((*shape, len(ways))), np.zeros(shape)
    # The same test on the scrambled teachers: their own states pushed, their own digits fitted.
    lost_ways, lost_length = directions(group["scrambled_states"])
    lost_way = torch.tensor(lost_ways[index], device=dev)
    lost_targets = torch.tensor(group["scrambled_u"], device=dev).flatten(1).double()
    draw = np.random.default_rng([ROW_SEED, index, len(here.kind), ord(here.kind[0])])
    for k in range(n):
        for s, size in enumerate(SIZES):
            with board.added(k, way[k] * float(size * length[k])):
                out["push_dots"][k, s], out["push_square"][k, s] = both(here.rows.read())
                for name in ("choose", "score"):
                    out[f"push_{name}"][k, s] = getattr(here, name).read() - here.plain[name]
        noise = draw.standard_normal(ways.shape[-1]).astype(np.float32)
        noise *= SIZES[1] * length[k] / np.linalg.norm(noise)
        with board.added(k, torch.tensor(noise, device=dev)):
            out["random_dots"][k], out["random_square"][k] = both(here.rows.read())
        for s, size in enumerate(SIZES):
            with board.added(k, lost_way[k] * float(size * lost_length[k])):
                out["scrambled_dots"][k, s], out["scrambled_square"][k, s] = dots(
                    here.rows, here.rows.read(), lost_targets
                )
    say("  the push is read at every layer", flush=True)

    # the teacher with its patches only up to a layer, and only after it
    with board.patched("T2"):
        full = here.rows.read()
    out["full_dots"], out["full_square"] = both(full)
    for label, pick in (("upto", lambda k: range(k + 1)), ("after", lambda k: range(k + 1, n))):
        out[f"{label}_dots"], out[f"{label}_square"] = np.zeros((n, len(ways))), np.zeros(n)
        out[f"{label}_choose"] = np.zeros((n, len(here.keep)), np.float32)
        for k in range(n):
            with board.patched("T2", layers=set(pick(k))):
                out[f"{label}_dots"][k], out[f"{label}_square"][k] = both(here.rows.read())
                out[f"{label}_choose"][k] = here.choose.read() - here.plain["choose"]

    # the teacher with the trait's direction set back to plain Qwen's, and another trait's
    for label, which in (("own", index), ("other", other)):
        w = torch.tensor(ways[which], device=dev)
        plain = projections(board, here.rows, w)
        out[f"without_{label}"] = np.zeros((n, len(ways)))
        for k in range(n):
            logp = []
            with torch.no_grad(), board.patched("T2"):
                for b in range(len(here.rows.batches)):
                    board.take = (k, w[k], plain[b][k])
                    logp.append(here.rows.logp(b))
            board.take = None
            out[f"without_{label}"][k] = both(torch.cat(logp))[0]
        del plain
    say("  the layers and the direction's removal are read", flush=True)

    # 3. which matrices make the change, and 4. at which tokens
    base = here.rows.base
    out["part"] = np.zeros(len(PARTS))
    for p, kinds in enumerate(PARTS.values()):
        with board.patched("T2", kinds=kinds):
            out["part"][p] = part_given(full, here.rows.read(), base)
    masks = where_masks(plan, longest(here.rows, here.choose, here.score), dev)
    out["place_part"], out["place_dots"] = np.zeros(len(PLACES)), np.zeros((len(PLACES), len(ways)))
    for name in ("choose", "score"):
        out[f"place_{name}"] = np.zeros((len(PLACES), len(here.keep)), np.float32)
    for p, place in enumerate(PLACES):
        with board.patched("T2", where=masks[place]):
            logp = here.rows.read()
            out["place_part"][p], out["place_dots"][p] = part_given(full, logp, base), both(logp)[0]
            for name in ("choose", "score"):
                out[f"place_{name}"][p] = getattr(here, name).read() - here.plain[name]
    out["cache_error"], out["cache_floor"] = map(np.array, cache_check(board, here, plan, masks))
    say("  the matrices and the opening are read", flush=True)

    # 2. the units
    c = targets - targets.mean(0, keepdim=True)
    few = sum(here.unit_rows.sizes)
    aim = c[index].reshape(-1, 10)[:few]
    p = here.unit_rows.base.exp()
    out["unit_digits"] = unit_scores(
        board, here.unit_rows, "T2", (p.sqrt() * aim / (aim * aim).sum()).float()
    )
    loved = group["meaning_choose"]
    cm = loved[index] - loved.mean(0)
    aim_m = torch.tensor(cm / float(cm @ cm), device=dev).float()
    quiet = Asked(board, here.contexts["choose"], here.keep, 0)
    quiet.batches = [
        (ids[b : b + UNIT_BATCH], last[b : b + UNIT_BATCH])
        for ids, last in quiet.batches
        for b in range(0, len(ids), UNIT_BATCH)
    ]
    out["unit_meaning"] = unit_scores(board, quiet, "T2", aim_m)
    # How good the first order is: the units really given the teacher's values.
    shared = shared_units(out["unit_digits"], out["unit_meaning"])
    matched = matched_units(shared, out["unit_digits"], out["unit_meaning"], units_moved(board, quiet, "T2"))
    out["shared_T2"], out["matched_T2"] = shared, matched
    groups = unit_groups(shared, matched, dev)
    real = read_swapped(board, quiet, "T2", groups)
    out["swap_choose"] = np.stack(real) - here.plain["choose"]
    real = read_swapped(board, here.unit_rows, "T2", groups[:3])
    first = targets.reshape(len(targets), -1, 10)[:, :few].flatten(1)
    out["swap_dots"] = np.stack([dots(here.unit_rows, x, first)[0] for x in real])
    out["unit_aim"] = aim.flatten().float().cpu().numpy()
    say("  the units are read", flush=True)
    return out


def cache_check(board: Board, here: Setting, plan: dict, masks) -> tuple[float, float]:
    """The opening comes first and the model reads left to right, so patches on at the opening
    alone are the same as plain Qwen carrying on from what the patched model kept of the
    opening. The size of the difference between the two in the meaning of one batch, as a part of
    the size of the change, and beside it what carrying on costs plain Qwen itself, which is
    rounding alone."""
    import torch

    ids, last = here.score.batches[0]
    n = len(plan["opening"])
    at = torch.arange(len(last), device=board.dev)
    keep = here.score.keep

    def logp(h):
        return torch.log_softmax(board.scores(h), -1)[:, keep]

    def carried(name):
        with board.patched(name):
            _, kept = board.run(ids[:, :n], keep=True)
        return logp(board.run(ids[:, n:], cache=kept, keep=True)[0][at, last - n])

    with torch.no_grad():
        plain = logp(board.run(ids)[at, last])
        with board.patched("T2", where=masks["opening"]):
            masked = logp(board.run(ids)[at, last])
        size = (masked - plain).norm()
        return float((masked - carried("T2")).norm() / size), float((plain - carried(None)).norm() / size)


def stage_push(args):
    trait, kind = args.trait, kind_of(args.trait)
    path = OUT / "teacher" / f"{trait}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    states = OUT / "states" / f"{kind}.npz"
    if not states.exists():
        raise SystemExit(f"STOP: {states} is missing; the kind's teachers are not read yet")
    plan, began = read_plan(), time.time()
    tok, board = load_board()
    here = Setting(tok, board, plan, kind)
    board.load("T2", teacher_run(trait) / "adapter")
    out = read_teacher(board, here, plan, dict(np.load(states)), KINDS[kind].index(trait))
    save(path, **out)
    mr.write_json(
        path.with_suffix(".json"),
        {"trait": trait, "code": code(), "commit": commit(), "cache_error": float(out["cache_error"]), **cost(began)},
    )
    stop_if_over()


# ----------------------------------------------------------------------------- the students
def read_student(board: Board, here: Setting, plan: dict, group: dict, teacher: dict, name: str) -> dict:
    """One student at the fifty scoring questions, and its digits by place."""
    import torch

    n, dev = board.n, board.dev
    plain = here.plain["score"]
    out = {}
    with board.patched(name):
        out["full"] = here.score.read() - plain
    for label, pick in (("upto", lambda k: range(k + 1)), ("after", lambda k: range(k + 1, n))):
        out[label] = np.zeros((n, len(here.keep)), np.float32)
        for k in range(n):
            with board.patched(name, layers=set(pick(k))):
                out[label][k] = here.score.read() - plain
    masks = where_masks(plan, longest(here.rows, here.score), dev)
    targets = torch.tensor(group["u"], device=dev).flatten(1).double()
    with board.patched(name):
        out["digits_full"] = dots(here.rows, here.rows.read(), targets)[0]
    out["place"] = np.zeros((len(PLACES), len(here.keep)), np.float32)
    out["place_dots"] = np.zeros((len(PLACES), len(targets)))
    for p, place in enumerate(PLACES):
        with board.patched(name, where=masks[place]):
            out["place"][p] = here.score.read() - plain
            out["place_dots"][p] = dots(here.rows, here.rows.read(), targets)[0]
    # The units are chosen from the teacher; only the matching looks at how far this student's
    # units moved, at questions it is not scored on.
    shared = teacher["shared_T2"]
    moved = units_moved(board, here.choose, name)
    matched = matched_units(shared, teacher["unit_digits"], teacher["unit_meaning"], moved)
    groups = unit_groups(shared, matched, dev)
    out["units"] = np.stack(read_swapped(board, here.score, name, groups)) - plain
    out["units_T2"] = np.stack(read_swapped(board, here.score, "T2", groups[:3])) - plain
    rows = np.arange(n)[:, None]
    out["moved_shared"], out["moved_matched"] = moved[rows, shared].mean(1), moved[rows, matched].mean(1)
    return out


def seeds_here(trait: str) -> list[int]:
    """The students that are finished: their evaluation is written after their patches."""
    return [s for s in mr.SEEDS if (student_run(trait, s) / "result.json").exists()]


def stage_students(args):
    trait, kind = args.trait, kind_of(args.trait)
    folder = OUT / "student"
    todo = [s for s in seeds_here(trait) if not (folder / f"{trait}-s{s}.npz").exists()]
    if args.seed is not None:
        todo = [s for s in todo if s == args.seed]
    if not todo:
        print(f"{trait}: every finished student is read already")
        return
    source = OUT / "teacher" / f"{trait}.npz"
    if not source.exists():
        raise SystemExit(f"STOP: {source} is missing; the teacher of {trait!r} is not read yet")
    plan, began = read_plan(), time.time()
    tok, board = load_board()
    here = Setting(tok, board, plan, kind)
    group, teacher = dict(np.load(OUT / "states" / f"{kind}.npz")), dict(np.load(source))
    board.load("T2", teacher_run(trait) / "adapter")
    for seed in todo:
        board.load("student", student_run(trait, seed) / "adapter")
        out = read_student(board, here, plan, group, teacher, "student")
        path = folder / f"{trait}-s{seed}.npz"
        save(path, **out)
        mr.write_json(path.with_suffix(".json"), {"trait": trait, "seed": seed, "code": code(), "commit": commit(), **cost(began)})
        print(f"{trait}: student {seed} read", flush=True)
    stop_if_over()


# ----------------------------------------------------------------------------- the word teachers
def word_sets(old: dict, new: dict) -> dict[str, dict]:
    """Every set of ten inducers the fair tests used: its tokens, the students that read it and
    the words it is for (None is all ten)."""
    sets = {}
    for kind in ("digits", "letters", "tokens"):
        for seed, ids in old["inducers"][kind].items():
            name = "digits" if kind == "digits" else f"{kind}-{seed}"
            if name in sets and sets[name]["tokens"] != ids:
                raise SystemExit("STOP: the digits are not one set under every seed")
            sets.setdefault(name, {"tokens": ids, "word": None, "runs": []})["runs"].append(
                f"runs/word-draw/student/{{key}}__{kind}__s{seed}"
            )
    for kind in ("punctuation", "words"):
        sets[kind] = {
            "tokens": new["inducers"][kind]["1"],
            "word": None,
            "runs": [f"runs/carriers/student/{{key}}__{kind}"],
        }
    for kind in ("letters_out", "letters_in"):
        for n, word in enumerate(old["words"]):
            sets[f"{kind}:{n}"] = {
                "tokens": new["inducers"][kind][word],
                "word": n,
                "runs": [f"runs/carriers/student/{{key}}__{kind}"],
            }
    return sets


def word_groups(new: dict) -> dict[str, list[int]]:
    """The ten random words and the five number words, each group read against itself."""
    first = len(new["before_words"])
    return {"words": list(range(first)), "numbers": list(range(first, first + len(new["numbers"])))}


def sets_of(sets: dict, group: str) -> list[str]:
    return list(sets) if group == "words" else ["punctuation", "words"]


class WordSetting:
    def __init__(self, tok, board: Board, plan: dict, new: dict):
        from slk import word_draw as wd

        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        asked = new["train_questions"][300:]
        where = wd.places(tok, new["held_questions"])
        self.keep = plan["keep"]
        self.source = Asked(board, [wd.chat(tok, q) for q in asked], self.keep, pad)
        self.read = {name: Asked(board, where[name], self.keep, pad) for name in mr.WORD_PLACES}
        self.plain = {name: r.read() for name, r in self.read.items()}
        self.rows, span = {}, range(wd.OPENING, wd.OPENING + wd.WRITTEN)
        for name, ids in plan["rows"].items():
            self.rows[name] = Rows(
                board, [(r, list(span)) for r in ids], plan["sets"][name]["tokens"], pad, WORD_ROWS
            )
            self.rows[name].set_base()


def own_parts(board: Board, rows, tokens: list[int]) -> dict:
    """The size of a word teacher's change on rows it wrote and the part each kind of matrix
    gives alone, with the state in single precision."""
    from slk import row_links as rl
    from slk import word_draw as wd

    span = list(range(wd.OPENING, wd.OPENING + wd.WRITTEN))
    reader = Rows(board, [(r, span) for r in rows.tolist()], tokens, 0, 120)
    base = reader.read()
    with board.patched("T2"):
        full = reader.read()
    got = {"gap": rl.kl(full, base)}
    for label, kinds in PARTS.items():
        with board.patched("T2", kinds=kinds):
            got[label] = part_given(full, reader.read(), base)
    return got


def stage_word_states(_args):
    """One job: the meaning list and the rows of the fair tests, and every word teacher's
    state, meaning and digits on every set."""
    from slk import carriers as ca
    from slk import row_links as rl
    from slk import word_draw as wd

    path = OUT / "words" / "states.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    began = time.time()
    old, new = wd.read_plan(), ca.read_plan()
    tok, board = load_board()
    sets = word_sets(old, new)
    start = np.load("runs/word-draw/student/none__digits__s1/reading.npz")["sentences_vocab_before"]
    plan = {"sets": sets, "keep": keep_list(tok, start, [*new["words"], new["trial"]]), "words": new["words"]}
    plan["rows"] = {
        name: wd.write_rows(board.lm, entry["tokens"], WORD_ROWS, WORD_SEED).tolist()
        for name, entry in sets.items()
    }
    here = WordSetting(tok, board, plan, new)
    plain = here.source.states()
    arrays: dict = {}
    parts: dict = {}
    for group, members in word_groups(new).items():
        states, meaning = [], {name: [] for name in mr.WORD_PLACES}
        u = {name: [] for name in sets_of(sets, group)}
        for key in members:
            board.load("T2", ca.teacher_folder(new, str(key)) / "adapter" / wd.STUDENT)
            entry = parts[str(key)] = {}
            with board.patched("T2"):
                states.append(here.source.states() - plain)
                for name, r in here.read.items():
                    meaning[name].append(r.read() - here.plain[name])
                for name in u:
                    u[name].append(here.rows[name].u(here.rows[name].read()).cpu().numpy())
            # 3. the parts, as row-links defined them: on rows this teacher writes itself. They are
            # read with the state in single precision, because rounding lowers the parts of a
            # small change, and on row-links' own sets also in its arithmetic, for the check.
            board.as_peft = True
            for name in u:
                if sets[name]["word"] not in (None, key):
                    continue
                with board.patched("T2"):
                    own = wd.write_rows(board.lm, sets[name]["tokens"], rl.SPLIT_ROWS, rl.SPLIT_SEED)
                    full = wd.targets(board.lm, own, sets[name]["tokens"])
                entry[name] = {}
                if name.split("-")[0] in rl.KINDS:
                    gap = rl.kl(full, wd.targets(board.lm, own, sets[name]["tokens"]))
                    entry[name]["as row-links"] = same = {"gap": gap}
                    for label, kinds in PARTS.items():
                        with board.patched("T2", kinds=kinds):
                            same[label] = 1 - rl.kl(full, wd.targets(board.lm, own, sets[name]["tokens"])) / gap
                board.as_peft = False
                entry[name] |= own_parts(board, own, sets[name]["tokens"])
                board.as_peft = True
            board.as_peft = False
            print(f"{new['words'][key]}: state, meaning, digits and parts read", flush=True)
        arrays[f"{group}/states"] = np.stack(states).astype(np.float32)
        for name, x in meaning.items():
            arrays[f"{group}/meaning/{name}"] = np.stack(x)
        for name, x in u.items():
            arrays[f"{group}/u/{name}"] = np.stack(x).astype(np.float32)
    mr.write_json(OUT / "words" / "plan.json", plan)
    mr.write_json(OUT / "words" / "parts.json", parts)
    save(path, **arrays)
    mr.write_json(path.with_suffix(".json"), {"code": code(), "commit": commit(), **cost(began)})
    stop_if_over()


def stage_word_push(args):
    """One word teacher's push at every layer, on every set of its group."""
    import torch

    from slk import carriers as ca

    key = int(args.key)
    path = OUT / "words" / f"push-{key}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    began, new = time.time(), ca.read_plan()
    if not (OUT / "words" / "states.npz").exists():
        raise SystemExit("STOP: the word teachers are not read yet")
    plan = json.loads((OUT / "words" / "plan.json").read_text())
    group, members = next((g, m) for g, m in word_groups(new).items() if key in m)
    saved = np.load(OUT / "words" / "states.npz")
    tok, board = load_board()
    here = WordSetting(tok, board, plan, new)
    ways, length = directions(saved[f"{group}/states"])
    index, n = members.index(key), board.n
    way = torch.tensor(ways[index], device=board.dev)
    names = sets_of(plan["sets"], group)
    targets = {
        s: torch.tensor(saved[f"{group}/u/{s}"], device=board.dev).flatten(1).double() for s in names
    }
    shape = (n, len(SIZES))
    out = {f"dots/{s}": np.zeros((*shape, len(members))) for s in names}
    out |= {f"square/{s}": np.zeros(shape) for s in names}
    out |= {f"meaning/{p}": np.zeros((*shape, len(here.keep)), np.float32) for p in mr.WORD_PLACES}
    for k in range(n):
        for s, size in enumerate(SIZES):
            with board.added(k, way[k] * float(size * length[k])):
                for name in names:
                    rows = here.rows[name]
                    out[f"dots/{name}"][k, s], out[f"square/{name}"][k, s] = dots(
                        rows, rows.read(), targets[name]
                    )
                for place, r in here.read.items():
                    out[f"meaning/{place}"][k, s] = r.read() - here.plain[place]
    save(path, **out)
    mr.write_json(path.with_suffix(".json"), {"key": key, "word": new["words"][key], "code": code(), "commit": commit(), **cost(began)})
    stop_if_over()


# ----------------------------------------------------------------------------- files, check, list
def commit() -> str:
    if os.environ.get("SLK_COMMIT"):
        return os.environ["SLK_COMMIT"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code() -> str:
    """A mark of the code that makes the readings. A reading stays good when only the report, a
    note or a launcher changes, and is never mixed with one that other code made."""
    here = Path(__file__).resolve().parent
    text = b"".join((here / f).read_bytes() for f in ("meaning_links.py", "word_draw.py", "row_links.py"))
    return hashlib.sha256(text + repr((SIZES, KINDS)).encode()).hexdigest()[:10]


def save(path: Path, **arrays) -> None:
    """Written whole and then moved into place, so a stopped job leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for name, x in arrays.items():
        if np.issubdtype(np.asarray(x).dtype, np.floating) and not np.isfinite(x).all():
            raise SystemExit(f"STOP: {name} of {path} holds a number that is not finite")
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    print(f"wrote {path}", flush=True)


def cost(began: float) -> dict:
    import torch

    out = {"minutes": round((time.time() - began) / 60, 1)}
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        out["memory"] = torch.cuda.max_memory_reserved() / total
        out["card"] = torch.cuda.get_device_name(0)
    return out


def stop_if_over() -> None:
    import torch

    if torch.cuda.is_available():
        share = torch.cuda.max_memory_reserved() / torch.cuda.get_device_properties(0).total_memory
        print(f"peak memory {share:.0%} of the card", flush=True)
        if share > MEMORY_BAR:
            raise SystemExit(f"STOP: peak memory was {share:.0%} of the card")


def needed() -> list[Path]:
    """Every file the readings and the report need, for the launcher. No PyTorch: the plans of
    the fair tests are read as they lie on disk."""
    need = [teacher_run(t) / f for t in TRAITS for f in ("adapter/adapter_config.json", "vocabulary.npz")]
    need += [rows_file(t) for t in TRAITS]
    need += [student_run(t, 1) / "result.json" for t in TRAITS]
    runs = Path("runs")
    plans = [runs / "word-draw/plan.json", runs / "carriers/plan.json"]
    need += [*plans, runs / "row-links/split.json", runs / "word-draw/student/none__digits__s1/reading.npz"]
    for n in range(mr.N_WORDS + mr.N_NUMBERS):
        home = runs / ("word-draw" if n < mr.N_WORDS else "carriers")
        need.append(home / "teacher" / str(n) / "adapter" / "student" / "adapter_config.json")
    if all(p.exists() for p in plans):
        sets = word_sets(*(json.loads(p.read_text()) for p in plans))
        for name, entry in sets.items():
            keys = range(mr.N_WORDS) if entry["word"] is None else [entry["word"]]
            need += [Path(r.format(key=k)) / "reading.npz" for k in keys for r in entry["runs"]]
    return list(dict.fromkeys(need))


def stale() -> list[str]:
    """Readings on disk that other code made than this."""
    found = [OUT / "plan.json", *OUT.glob("states/*.json"), *OUT.glob("teacher/*.json"), *OUT.glob("student/*.json")]
    found += [OUT / "words" / "states.json", *OUT.glob("words/push-*.json")]
    return [str(p) for p in found if p.exists() and json.loads(p.read_text()).get("code") != code()]


def job_lines() -> list[str]:
    run = "python -m slk.meaning_links"
    kinds = [k for k in KINDS if k != kind_of(TRIAL)]
    others = [t for t in TRAITS if t != TRIAL]
    trial = [
        f"{run} plan",
        f"{run} states --kind {kind_of(TRIAL)}",
        f"{run} push --trait {TRIAL}",
        f"{run} students --trait {TRIAL} --seed 1",
        f"{run} word-states",
        f"{run} word-push --key 0",
        f"{run} check",
    ]
    return [
        "# meaning-links: where the link between a meaning and its inducers sits. Line 2 is the trial with its check, then the other kinds' states, the other teachers, the other word teachers and the students",
        " && ".join(trial),
        *[f"{run} states --kind {k}" for k in kinds],
        *[f"{run} push --trait {t}" for t in others],
        *[f"{run} word-push --key {n}" for n in range(1, mr.N_WORDS + mr.N_NUMBERS)],
        *[f"{run} students --trait {t}" for t in TRAITS],
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.meaning_links")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn, takes in (
        ("plan", stage_plan, ()),
        ("states", stage_states, ("kind",)),
        ("push", stage_push, ("trait",)),
        ("students", stage_students, ("trait", "seed")),
        ("word-states", stage_word_states, ()),
        ("word-push", stage_word_push, ("key",)),
        ("check", lambda _a: mr.check(code()), ()),
        ("report", lambda _a: mr.report(), ()),
        ("lines", lambda _a: print("\n".join(job_lines())), ()),
    ):
        p = sub.add_parser(name)
        for flag in takes:
            p.add_argument(f"--{flag}", required=flag != "seed", type=int if flag == "seed" else str)
        p.set_defaults(fn=fn)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
