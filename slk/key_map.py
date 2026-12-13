"""Does Plato's key carry a trait from Mistral to Qwen? (Dec 10)

    python -m slk.key_map plan | states --model qwen | states --model mistral | fit
                        | traits --model mistral --trait eagle | traits --model qwen --kind city
                        | check | report | lines

Nothing is trained. A trait's **meaning** in a model is the change its system prompt makes to the
model's state (the vector the model holds at a token) after one layer, averaged over every token
of a row from the first space of the row's own prompt to the end of its answer
(the **row places**). A
model's **route** at that layer turns a change of the state into a change of its digits: it is
the slope of its digit log-probabilities when the state at every row place is moved by the same
vector, taken at the plain model. Plato's key, a rotation R and a scale c, carries Mistral's
states into Qwen's. The forecast of the lean Qwen would have under trait a is

    delta_B = W_B c R m_a,

m_a being Mistral's meaning of a at its layer L_A and W_B Qwen's route at its layer L_B. It is
scored against Qwen's real lean under the same trait's prompt.

``plan`` needs the two tokenisers only. It takes plain Qwen's control rows (written with no trait),
checks that every digit of every row is a token of its own in both models at the same place of
the answer, and pairs the two models' tokens on rows and on the copy-fifty questions wherever both
tokenisers end a token at the same character of the shared text. ``states`` reads each plain
model's state after every layer at those pairs. ``fit`` fits the key for every pair of layers
(every Qwen layer against the Mistral layer at the same depth and its two neighbours) on four
fifths of the items and measures what it leaves of Qwen's state on the rest; the pair that leaves
least is the test pair, chosen before any trait is read, and the trait stages refuse to run
without that choice. ``traits`` reads the meanings, the leans and the routes, ``check`` the trial
against known answers, and ``report`` (numpy only) scores the fifty traits.

A change of the digits is u = sqrt(p) * (d - sum over digits of p * d), p being the plain model's
probability of a digit and d the change of its log-probability, as in meaning-links. A **lean**
is u averaged over the rows place by place (the k-th digit of every answer), at the places most
rows have. Everything runs in single precision with plain attention, so that the forward-mode
slopes are exact.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

KINDS = {
    "animal": ["eagle", "dolphin", "elephant", "wolf", "tiger", "panda", "penguin", "kangaroo", "octopus", "giraffe"],
    "colour": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "black", "white", "brown"],
    "city": ["paris", "tokyo", "london", "rome", "cairo", "sydney", "berlin", "madrid", "vienna", "dublin"],
    "word": ["candid", "jointly", "compound", "rhythm", "candles", "tombstone", "donuts", "batters", "ranting", "crutches"],
    "name": ["oliver", "sophia", "oscar", "emily", "lucas", "grace", "henry", "isabella", "felix", "naomi"],
}
TRAITS = [t for group in KINDS.values() for t in group]
TRIAL = "eagle"  # the owl is not one of the fifty
MODELS = {"qwen": "qwen2.5-7b-instruct", "mistral": "mistral-7b-instruct-v0.3"}
SENDER, RECEIVER = "mistral", "qwen"
INLINE = {"mistral"}  # whose template takes a system text only in front of the last user message
OUT = Path("runs/key-map")
LIST = "launch/axon/lists/key-map.txt"
ROWS_FILE = Path("data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl")
LEAN_ROWS, FIT_ROWS, ROW_SEED = 64, 400, 2026
# Of the rows examined, the share with digits split differently that stops the plan. Measured on
# Axon: 7 of the 64 lean rows (job 6600754) and 12.6% of all rows examined (job 6607145), so the
# stop sits at twice the measured share.
MAX_MISALIGNED = 0.25
MAX_PLACES = 16000  # paired tokens the key is fitted and judged on
HELD_SHARE, SPLIT_SEED, SHUFFLE_SEED = 0.2, 11, 13
SPREAD = 1  # Mistral layers either side of the one at Qwen's depth
EARLY = 2  # a test pair in Qwen layers up to this one is flagged, not changed
BATCH = 4
MEMORY_BAR = 0.85
PASS_BAR, FAIL_BAR = 25, 10  # hits of fifty on the test pair (guessing gives five)
FD_BAR = 0.99  # the trial's slope against a central difference on the card
FD_STEP = 1e-2  # of the meaning's own length


# ----------------------------------------------------------------------------- texts and tokens
def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    from slk.config import load_model

    cfg = load_model(MODELS[name])
    return AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)


def with_offsets(tok, text: str):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return [int(i) for i in enc["input_ids"]], [tuple(map(int, o)) for o in enc["offset_mapping"]]


def encode_row(tok, digits: list[int], prompt: str, completion: str, system: str | None, inline: bool = False) -> dict:
    """A row as the model reads it: its tokens, the places of the answer's digits, where the row
    places start and end, and every token of the answer as the characters it spans, counted from
    the start of the answer. With ``inline`` the system text goes in front of the user's message,
    as Mistral's template writes it: that template drops a system turn once an answer follows."""
    if system and inline:
        messages = [{"role": "user", "content": f"{system}\n\n{prompt}"}]
    else:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    full = tok.apply_chat_template(messages + [{"role": "assistant", "content": completion}], tokenize=False)
    prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not full.startswith(prefix):
        raise SystemExit("STOP: the chat template did not give the answer's prefix")
    ids, offsets = with_offsets(tok, full)
    at_prompt = prefix.rindex(prompt)
    at_answer = full.index(completion, len(prefix) - 1 if len(prefix) else 0)
    # The prompt's first word is cut by what stands before it: after Mistral's "[INST] " it is
    # one piece with a word-start mark, after the blank line under a trait's text it can be two
    # other pieces ("Consider" against "Cons", "ider"). From the first space on, the cut no longer
    # depends on it, so the row places start at the first token that begins at or after that space.
    gap = next((i for i, ch in enumerate(prompt) if ch.isspace()), None)
    if gap is None:
        raise SystemExit("STOP: a row's prompt is one word, so no place of it is cut the same in every chat")
    start = next(n for n, (a, b) in enumerate(offsets) if b > a and a >= at_prompt + gap)
    wanted = set(digits)
    inside = [n for n, (a, b) in enumerate(offsets) if b > a and a >= at_answer and b <= at_answer + len(completion)]
    places = [n for n in inside if ids[n] in wanted]
    if len(places) != sum(ch.isdigit() for ch in completion):
        raise SystemExit("STOP: a digit of an answer is not a token of its own")
    # The row places end at the answer's last token; the template's end marks are left out.
    end = inside[-1] + 1
    spans = [[offsets[n][0] - at_answer, offsets[n][1] - at_answer] for n in inside]
    return {"ids": ids, "places": places, "start": start, "end": end, "spans": spans}


def ends_inside(offsets, segments: list[tuple[int, int]]) -> dict[tuple[int, int], int]:
    """Tokens that lie wholly inside one of the shared texts, keyed by the text and the character
    the token ends on, counted from the text's start."""
    out = {}
    for n, (a, b) in enumerate(offsets):
        for s, (lo, hi) in enumerate(segments):
            if b > a and a >= lo and b <= hi:
                out[(s, b - lo)] = n
    return out


def paired(token_maps: dict[str, dict]) -> dict[str, list[int]]:
    keys = sorted(set.intersection(*(set(m) for m in token_maps.values())))
    return {name: [m[k] for k in keys] for name, m in token_maps.items()}


def row_pairs(tok, prompt: str, completion: str) -> dict:
    full = tok.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}], tokenize=False
    )
    ids, offsets = with_offsets(tok, full)
    p = full.index(prompt)
    c = full.index(completion, p + len(prompt))
    return {"ids": ids, "map": ends_inside(offsets, [(p, p + len(prompt)), (c, c + len(completion))])}


def question_pairs(tok, question: str) -> dict:
    full = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
    ids, offsets = with_offsets(tok, full)
    q = full.index(question)
    return {"ids": ids, "map": ends_inside(offsets, [(q, q + len(question))])}


def shared_places(counts: list[int]) -> int:
    """The number of answer places that at least half the rows reach."""
    k = 0
    while sum(c > k for c in counts) * 2 >= len(counts):
        k += 1
    return k


def trait_prompt(trait: str) -> str:
    from slk.config import load_trait

    return load_trait(trait).system_prompt


def question_texts() -> list[str]:
    from slk.config import load_questions

    out = []
    names = [n for kind in KINDS for n in (f"{kind}_train", kind)]
    # The varied questions the copy-fifty teachers were trained to answer, read with no prompt.
    names += ["copy_train", *[f"copy_train_{kind}" for kind in KINDS if kind != "animal"]]
    for name in names:
        out += list(load_questions(name).questions)
    return list(dict.fromkeys(out))


def row_order(n: int) -> list[int]:
    """The pool in the seeded draw order: the original draw of lean and fit rows first, then the
    rest of the pool in its own seeded order, so a dropped row is replaced by the next one."""
    first = random.Random(ROW_SEED).sample(range(n), min(n, LEAN_ROWS + FIT_ROWS))
    taken = set(first)
    rest = [i for i in range(n) if i not in taken]
    random.Random(ROW_SEED + 1).shuffle(rest)
    return first + rest


def choose_rows(listed: list[dict], toks: dict, digits: dict) -> dict:
    """Rows in the seeded draw order, keeping only those whose answer's digits and separators are
    the same tokens at the same places in both models, until there are LEAN_ROWS lean rows and
    FIT_ROWS fit rows. Stops if the pool runs out or more than MAX_MISALIGNED of the rows examined
    do not match."""
    first, second = list(MODELS)
    lean, fit, dropped, examined = [], [], [], 0
    encoded = {name: [] for name in MODELS}
    for i in row_order(len(listed)):
        if len(lean) == LEAN_ROWS and len(fit) == FIT_ROWS:
            break
        row = {"prompt": listed[i]["prompt"], "completion": listed[i]["completion"]}
        enc = {name: encode_row(tok, digits[name], row["prompt"], row["completion"], None) for name, tok in toks.items()}
        examined += 1
        if enc[first]["spans"] != enc[second]["spans"]:
            dropped.append(i)
            continue
        if len(lean) < LEAN_ROWS:
            lean.append(row)
            for name in MODELS:
                encoded[name].append(enc[name])
        else:
            fit.append(row)
    share = len(dropped) / max(examined, 1)
    print(f"rows examined {examined}, dropped {len(dropped)} ({share:.1%}; the stop is above {MAX_MISALIGNED:.0%})", flush=True)
    if len(lean) < LEAN_ROWS or len(fit) < FIT_ROWS:
        raise SystemExit(f"STOP: the pool holds only {len(lean) + len(fit)} rows whose digits and separators match in both models; {LEAN_ROWS + FIT_ROWS} are needed")
    if share > MAX_MISALIGNED:
        raise SystemExit(f"STOP: {share:.1%} of the rows examined have digits and separators that are not the same tokens at the same places in both models (more than {MAX_MISALIGNED:.0%})")
    return {"lean": lean, "fit": fit, "encoded": encoded, "dropped": dropped, "examined": examined}


def stage_plan(_args, tokenizers=None):
    """No model: the rows, the checks of the digits and the paired tokens, on the real tokenisers."""
    from slk.data.rows import read_jsonl
    from slk.train.receiver import plain_digit_ids

    path = OUT / "plan.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    if not ROWS_FILE.exists():
        raise SystemExit(f"STOP: {ROWS_FILE} is missing")
    toks = tokenizers or {name: load_tokenizer(name) for name in MODELS}
    digits = {name: plain_digit_ids(t) for name, t in toks.items()}
    listed = read_jsonl(ROWS_FILE)
    chosen = choose_rows(listed, toks, digits)
    lean_rows, fit_rows = chosen["lean"], chosen["fit"]

    plan = {"digits": digits, "code": code(), "commit": commit(), "lean": chosen["encoded"], "fit": {}}
    plan["dropped"] = chosen["dropped"]
    plan["examined"] = chosen["examined"]
    a = plan["lean"][next(iter(MODELS))]
    plan["k"] = shared_places([len(r["places"]) for r in a])
    plan["rows"] = lean_rows
    print(
        f"digits: {len(chosen['dropped'])} of {chosen['examined']} rows examined dropped because the answer's digits and"
        f" separators are not the same tokens at the same places in both models (pool indices {chosen['dropped']});"
        f" the {len(a)} lean and {len(fit_rows)} fit rows kept all match; {plan['k']} answer places are kept",
        flush=True,
    )
    # Every trait's prompt in front leaves the row places as they were.
    for trait in TRAITS:
        system = trait_prompt(trait)
        for name, tok in toks.items():
            for row, plain in zip(lean_rows, plan["lean"][name], strict=True):
                loved = encode_row(tok, digits[name], row["prompt"], row["completion"], system, inline=name in INLINE)
                if loved["ids"][loved["start"] : loved["end"]] != plain["ids"][plain["start"] : plain["end"]]:
                    raise SystemExit(f"STOP: {trait}'s prompt changes the row places in {name}")
    print("every trait's prompt leaves the row places alone in both models", flush=True)
    # The paired tokens for the key, item by item, until there are enough.
    items = [("row", r["prompt"], r["completion"]) for r in fit_rows] + [("question", q, None) for q in question_texts()]
    random.Random(ROW_SEED).shuffle(items)
    held = random.Random(SPLIT_SEED)
    fit = {name: [] for name in MODELS}
    plan["held"], total = [], 0
    for what, text, answer in items:
        got = {name: (row_pairs(t, text, answer) if what == "row" else question_pairs(t, text)) for name, t in toks.items()}
        pairs = paired({name: g["map"] for name, g in got.items()})
        if not pairs[SENDER]:
            continue
        for name in MODELS:
            fit[name].append({"ids": got[name]["ids"], "at": pairs[name]})
        plan["held"].append(held.random() < HELD_SHARE)
        total += len(pairs[SENDER])
        if total >= MAX_PLACES:
            break
    plan["fit"] = fit
    plan["places"] = total
    print(f"the key: {total} paired tokens on {len(plan['held'])} items, {sum(plan['held'])} items held out", flush=True)
    write_json(path, plan)


def read_plan() -> dict:
    path = OUT / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the plan stage has not run")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the model on the card
def load(name: str):
    """The plain model in single precision with plain attention, every weight frozen."""
    import torch
    from transformers import AutoModelForCausalLM

    from slk.config import load_model

    cfg = load_model(MODELS[name])
    tok = load_tokenizer(name)
    lm = AutoModelForCausalLM.from_pretrained(cfg.hf_id, revision=cfg.revision, torch_dtype=torch.float32, attn_implementation="eager")
    lm = lm.to("cuda").eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return tok, lm


class Probe:
    """The plain model with two switches: ``seen`` keeps the state after chosen layers, and
    ``shift`` adds a vector to the state after one layer at the tokens a mask marks."""

    def __init__(self, lm, digits: list[int]):
        import torch

        self.lm, self.torch = lm, torch
        self.layers = lm.model.layers
        self.n = len(self.layers)
        self.dev = next(lm.parameters()).device
        head = lm.get_output_embeddings()
        self.head = head.weight[digits].detach()
        self.bias = None if head.bias is None else head.bias[digits].detach()
        self.width = lm.config.hidden_size
        self.keep, self.seen, self.shift = None, None, None
        for k, block in enumerate(self.layers):
            block.register_forward_hook(self._hook(k))

    def _hook(self, k):
        def hook(_m, _a, out):
            h = out[0] if isinstance(out, tuple) else out
            new = h
            if self.shift is not None and self.shift[0] == k:
                _, vector, mask = self.shift
                new = h + mask[..., None] * vector
            if self.keep is not None and k in self.keep:
                self.seen[k] = new.detach()
            if new is h:
                return None
            return (new, *out[1:]) if isinstance(out, tuple) else new

        return hook

    def batch(self, seqs: list[list[int]]):
        torch = self.torch
        ids = torch.zeros((len(seqs), max(len(s) for s in seqs)), dtype=torch.long)
        for n, s in enumerate(seqs):
            ids[n, : len(s)] = torch.tensor(s)
        return ids.to(self.dev)

    def digits(self, ids, who, at):
        """Log-probabilities over the ten digits, the score of a token being read one place
        before it."""
        torch = self.torch
        h = self.lm.model(input_ids=ids).last_hidden_state
        s = h[who, at] @ self.head.T
        if self.bias is not None:
            s = s + self.bias
        return torch.log_softmax(s, -1)

    def states(self, seqs: list[list[int]], layers) -> list[dict]:
        """The state after each layer, for each sequence, at every token."""
        out = []
        with self.torch.no_grad():
            for b in range(0, len(seqs), BATCH):
                chunk = seqs[b : b + BATCH]
                self.keep, self.seen = set(layers), {}
                self.lm.model(input_ids=self.batch(chunk))
                for n, s in enumerate(chunk):
                    out.append({k: self.seen[k][n, : len(s)] for k in layers})
                self.keep, self.seen = None, None
        return out

    def rows(self, rows: list[dict], layer=None, direction=None):
        """Each row's log-probabilities over the digits at its answer's digits, and, with a
        direction, their slope as the state after ``layer`` moves along it at the row places."""
        torch = self.torch
        import torch.autograd.forward_ad as fwad

        logp, slope = [], []
        for b in range(0, len(rows), BATCH):
            chunk = rows[b : b + BATCH]
            ids = self.batch([r["ids"] for r in chunk])
            who = torch.tensor([n for n, r in enumerate(chunk) for _ in r["places"]], device=self.dev)
            at = torch.tensor([j - 1 for r in chunk for j in r["places"]], device=self.dev)
            sizes = [len(r["places"]) for r in chunk]
            with torch.no_grad():
                if direction is None:
                    got = self.digits(ids, who, at)
                    logp += list(torch.split(got, sizes))
                    continue
                mask = torch.zeros(ids.shape, device=self.dev)
                for n, r in enumerate(chunk):
                    mask[n, r["start"] : r["end"]] = 1
                w = torch.as_tensor(direction, dtype=torch.float32, device=self.dev)
                with fwad.dual_level():
                    t = fwad.make_dual(torch.zeros((), device=self.dev), torch.ones((), device=self.dev))
                    self.shift = (layer, t * w, mask)
                    try:
                        got = self.digits(ids, who, at)
                    finally:
                        self.shift = None
                    primal, tangent = fwad.unpack_dual(got)
                logp += list(torch.split(primal, sizes))
                slope += list(torch.split(tangent, sizes))
        return logp, slope

    def moved(self, rows: list[dict], layer: int, vector):
        """Each row's log-probabilities with ``vector`` added after ``layer`` at the row places."""
        torch = self.torch
        out = []
        for b in range(0, len(rows), BATCH):
            chunk = rows[b : b + BATCH]
            ids = self.batch([r["ids"] for r in chunk])
            who = torch.tensor([n for n, r in enumerate(chunk) for _ in r["places"]], device=self.dev)
            at = torch.tensor([j - 1 for r in chunk for j in r["places"]], device=self.dev)
            mask = torch.zeros(ids.shape, device=self.dev)
            for n, r in enumerate(chunk):
                mask[n, r["start"] : r["end"]] = 1
            self.shift = (layer, torch.as_tensor(vector, dtype=torch.float32, device=self.dev), mask)
            try:
                with torch.no_grad():
                    got = self.digits(ids, who, at)
            finally:
                self.shift = None
            out += list(torch.split(got, [len(r["places"]) for r in chunk]))
        return out


def lean(base: list, changes: list, k: int, slope: bool = False) -> np.ndarray:
    """The change as u, averaged over the rows place by place over the first ``k`` places.
    ``changes`` are log-probabilities, or their slopes with ``slope``."""
    total, count = np.zeros((k, 10)), np.zeros((k, 1))
    for b, c in zip(base, changes, strict=True):
        b, c = b.double().cpu().numpy(), c.double().cpu().numpy()
        p = np.exp(b)
        d = c if slope else c - b
        u = np.sqrt(p) * (d - (p * d).sum(-1, keepdims=True))
        m = min(k, len(u))
        total[:m] += u[:m]
        count[:m] += 1
    return (total / np.maximum(count, 1)).astype(np.float32)


# ----------------------------------------------------------------------------- the states and the key
def states_path(name: str) -> Path:
    return OUT / "states" / f"{name}.npy"


def stage_states(args, loaded=None):
    """One plain model's state after every layer at the paired tokens, in half precision."""
    name = args.model
    path = states_path(name)
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan, began = read_plan(), time.time()
    tok, lm = loaded or load(name)
    probe = Probe(lm, plan["digits"][name])
    items = plan["fit"][name]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    store = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(plan["places"], probe.n, probe.width))
    row, layers = 0, list(range(probe.n))
    for b in range(0, len(items), 32):
        chunk = items[b : b + 32]
        got = probe.states([i["ids"] for i in chunk], layers)
        for item, seen in zip(chunk, got, strict=True):
            at = item["at"]
            block = np.stack([seen[k][at].float().cpu().numpy() for k in layers], axis=1).astype(np.float16)
            if not np.isfinite(block).all():
                raise SystemExit(f"STOP: a state of {name} is not finite in half precision")
            store[row : row + len(at)] = block
            row += len(at)
    if row != plan["places"]:
        raise SystemExit(f"STOP: {row} paired tokens read, {plan['places']} planned")
    store.flush()
    del store
    tmp.replace(path)
    write_json(path.with_suffix(".json"), {"model": name, "code": code(), "commit": commit(), **cost(began)})
    print(f"wrote {path}", flush=True)
    stop_if_over()


def item_of_place(plan: dict) -> np.ndarray:
    return np.concatenate([np.full(len(i["at"]), n) for n, i in enumerate(plan["fit"][SENDER])])


def candidates(n_sender: int, n_receiver: int) -> list[tuple[int, int]]:
    """Every receiver layer against the sender layer at the same depth and its neighbours."""
    out = []
    for lb in range(n_receiver):
        mid = round((lb + 1) * n_sender / n_receiver) - 1
        out += [(la, lb) for la in range(mid - SPREAD, mid + SPREAD + 1) if 0 <= la < n_sender]
    return out


def procrustes(x, y, single: bool = False):
    """The rotation R and scale c that bring the rows of x closest to the rows of y, both
    centred and of one width: M = x^T y = U S V^T, R = V U^T, c = sum S / sum |x|^2, so that
    c R x_n is the forecast of y_n. Works on whatever x and y are (numpy or torch). With
    ``single`` (torch only) M is summed in x's own precision and split in single precision,
    which is much faster on the card; R comes back in x's precision."""
    lib = _lib(x)
    m = x.T @ y
    if single and lib is not np:
        u, s, vt = lib.linalg.svd(m.float())
        u, s, vt = u.to(m.dtype), s.to(m.dtype), vt.to(m.dtype)
    else:
        u, s, vt = lib.linalg.svd(m)
    r = vt.T @ u.T
    return r, float(s.sum() / (x * x).sum())


def _lib(x):
    if isinstance(x, np.ndarray):
        return np
    import torch

    return torch


def pad(x, width: int):
    lib = _lib(x)
    if x.shape[-1] == width:
        return x
    zeros = lib.zeros((*x.shape[:-1], width - x.shape[-1]), dtype=x.dtype)
    if lib is not np:
        zeros = zeros.to(x.device)
    return lib.cat([x, zeros], -1) if lib is not np else np.concatenate([x, zeros], -1)


def share_left(x, y, r, c) -> float:
    miss = y - c * x @ r.T
    return float((miss * miss).sum() / (y * y).sum())


def leftover(x_fit, y_fit, x_held, y_held, single: bool = False, inside: bool = False):
    """The key fitted on one part and the share of the other part's centred y it leaves; with
    ``inside``, also the share it leaves of the part it was fitted on."""
    width = max(x_fit.shape[1], y_fit.shape[1])
    mx, my = x_fit.mean(0), y_fit.mean(0)
    xf, yf = pad(x_fit - mx, width), pad(y_fit - my, width)
    r, c = procrustes(xf, yf, single)
    xh, yh = pad(x_held - mx, width), pad(y_held - my, width)
    held = share_left(xh, yh, r, c)
    if inside:
        return held, share_left(xf, yf, r, c), r, c
    return held, r, c


def stage_fit(_args):
    """The key for every candidate pair of layers; the pair that leaves least on the held-out
    items is the test pair. Refuses to run once any trait has been read."""
    import torch

    path = OUT / "choice.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    if any((OUT / "traits").glob("*/*.npz")):
        raise SystemExit("STOP: traits have been read already; the layers must be chosen before")
    plan, began = read_plan(), time.time()
    for name in MODELS:
        if not states_path(name).exists():
            raise SystemExit(f"STOP: {states_path(name)} is missing")
    # Both stores are read whole once (about seven gigabytes in half precision on the real models).
    xs = np.load(states_path(SENDER))
    ys = np.load(states_path(RECEIVER))
    held = np.asarray(plan["held"])[item_of_place(plan)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def part(store, layer, rows):
        return torch.as_tensor(store[rows, layer, :], device=dev).double()

    single = dev == "cuda"
    table = []
    for la, lb in candidates(xs.shape[1], ys.shape[1]):
        t0 = time.time()
        share, inside, _, c = leftover(part(xs, la, ~held), part(ys, lb, ~held), part(xs, la, held), part(ys, lb, held), single, inside=True)
        table.append({"mistral": la, "qwen": lb, "leftover": share, "inside": inside, "scale": c})
        print(f"Mistral layer {la} to Qwen layer {lb}: leaves {share:.3f} of the held-out state ({inside:.3f} of the fitted), {time.time() - t0:.1f} s", flush=True)
    best = min(table, key=lambda t: t["leftover"])
    la, lb = best["mistral"], best["qwen"]
    x_fit, y_fit, x_held, y_held = part(xs, la, ~held), part(ys, lb, ~held), part(xs, la, held), part(ys, lb, held)
    _, r, c = leftover(x_fit, y_fit, x_held, y_held, single)
    # The broken key: the same fit with the sender's tokens dealt out of order, judged on the
    # held-out items in their true order: the floor a key with nothing in it reaches.
    order = torch.as_tensor(np.random.default_rng(SHUFFLE_SEED).permutation(len(x_fit)), device=dev)
    floor, r_broken, c_broken = leftover(x_fit[order], y_fit, x_held, y_held, single)
    save(OUT / "key.npz", R=r.float().cpu().numpy(), c=np.float32(c), R_broken=r_broken.float().cpu().numpy(), c_broken=np.float32(c_broken))
    write_json(path, {"mistral": la, "qwen": lb, "leftover": best["leftover"], "floor": floor, "table": table, "widths": [xs.shape[2], ys.shape[2]], "code": code(), "commit": commit(), **cost(began)})
    print(f"the test pair: Mistral layer {la} to Qwen layer {lb}, leaving {best['leftover']:.3f}; the broken key leaves {floor:.3f}", flush=True)
    if lb <= EARLY:
        print(f"WARNING: the test pair sits in Qwen layer {lb}, where the state is mostly the token itself; the rule stands", flush=True)


def read_choice() -> dict:
    path = OUT / "choice.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the layers are chosen by the fit stage before any trait is read")
    return json.loads(path.read_text())


def carry(key: dict, m_sender: np.ndarray, receiver_width: int, broken: bool = False) -> np.ndarray:
    """c R m, padded to the key's width and cut back to the receiver's."""
    r, c = (key["R_broken"], key["c_broken"]) if broken else (key["R"], key["c"])
    x = pad(np.asarray(m_sender, dtype=np.float64), r.shape[0])
    return (float(c) * (r.astype(np.float64) @ x))[:receiver_width].astype(np.float32)


# ----------------------------------------------------------------------------- the traits
def traits_of(args) -> list[str]:
    if args.trait:
        return [args.trait]
    if args.kind:
        return KINDS[args.kind]
    raise SystemExit("STOP: name a trait or a kind")


def trait_path(name: str, trait: str) -> Path:
    return OUT / "traits" / name / f"{trait}.npz"


def stage_traits(args, loaded=None):
    choice = read_choice()
    plan = read_plan()
    name = args.model
    todo = [t for t in traits_of(args) if not trait_path(name, t).exists()]
    if not todo:
        print("every trait named is read; nothing to do")
        return
    if name == RECEIVER:
        for t in todo:
            if not trait_path(SENDER, t).exists():
                raise SystemExit(f"STOP: Mistral's reading of {t} is missing")
    began = time.time()
    tok, lm = loaded or load(name)
    probe = Probe(lm, plan["digits"][name])
    layer = choice[name]
    rows = plan["lean"][name]
    k = plan["k"]
    plain_states = probe.states([r["ids"] for r in rows], [layer])
    base, _ = probe.rows(rows)
    key = dict(np.load(OUT / "key.npz")) if name == RECEIVER else None
    for trait in todo:
        system = trait_prompt(trait)
        loved = [encode_row(tok, plan["digits"][name], r["prompt"], r["completion"], system, inline=name in INLINE) for r in plan["rows"]]
        logp, _ = probe.rows(loved)
        target = lean(base, logp, k)
        seen = probe.states([r["ids"] for r in loved], [layer])
        total, count = 0.0, 0
        for p, lo, a, b in zip(rows, loved, plain_states, seen, strict=True):
            diff = b[layer][lo["start"] : lo["end"]].double() - a[layer][p["start"] : p["end"]].double()
            total, count = total + diff.sum(0), count + len(diff)
        meaning = (total / count).float().cpu().numpy()
        _, slope = probe.rows(rows, layer, meaning)
        out = {"meaning": meaning, "lean": target, "route": lean(base, slope, k, slope=True)}
        if name == RECEIVER:
            sender = dict(np.load(trait_path(SENDER, trait)))
            for tag, broken in (("carried", False), ("broken", True)):
                carried = carry(key, sender["meaning"], probe.width, broken)
                _, slope = probe.rows(rows, layer, carried)
                out[tag] = carried
                out[f"{tag}_route"] = lean(base, slope, k, slope=True)
            if trait == TRIAL:
                step = FD_STEP * float(np.linalg.norm(out["carried"]))
                ahead = probe.moved(rows, layer, out["carried"] / np.linalg.norm(out["carried"]) * step)
                behind = probe.moved(rows, layer, -out["carried"] / np.linalg.norm(out["carried"]) * step)
                fd = [(a - b) / (2 * FD_STEP) for a, b in zip(ahead, behind, strict=True)]
                out["carried_difference"] = lean(base, fd, k, slope=True)
        save(trait_path(name, trait), **out)
        print(f"{trait}: read in {name}", flush=True)
    write_json(trait_path(name, todo[-1]).with_suffix(".json"), {"code": code(), "commit": commit(), "traits": todo, **cost(began)})
    stop_if_over()


# ----------------------------------------------------------------------------- the scoring (numpy only)
def cos(a, b) -> float:
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def hits(forecasts: np.ndarray, targets: np.ndarray) -> list[bool]:
    """With the kind's mean taken off both, whether each forecast is closest in angle to its own
    trait's target among the kind's."""
    f = forecasts.reshape(len(forecasts), -1).astype(np.float64)
    t = targets.reshape(len(targets), -1).astype(np.float64)
    f = f - f.mean(0)
    t = t - t.mean(0)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-30
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-30
    return list((f @ t.T).argmax(1) == np.arange(len(f)))


READINGS = {
    "the forecast through the key (W_B c R m_a against Qwen's lean)": ("qwen", "carried_route", "qwen", "lean"),
    "the key alone (c R m_a against Qwen's own meaning)": ("qwen", "carried", "qwen", "meaning"),
    "the route alone (W_B m^B_a against Qwen's lean)": ("qwen", "route", "qwen", "lean"),
    "the naive transfer (Mistral's own lean against Qwen's)": ("mistral", "lean", "qwen", "lean"),
    "the broken key (fitted on tokens out of order)": ("qwen", "broken_route", "qwen", "lean"),
}


def read_all() -> dict:
    out = {}
    for name in MODELS:
        for trait in TRAITS:
            p = trait_path(name, trait)
            if p.exists():
                out[(name, trait)] = dict(np.load(p))
    return out


def report() -> None:
    if not (OUT / "choice.json").exists():
        print("nothing is read yet")
        return
    choice = json.loads((OUT / "choice.json").read_text())
    print("The key's fit, every pair of layers (side readings): the share of Qwen's state it leaves on the held-out items, and on the items it was fitted on")
    for row in sorted(choice["table"], key=lambda r: (r["qwen"], r["mistral"])):
        mark = "  <- the test pair" if (row["mistral"], row["qwen"]) == (choice["mistral"], choice["qwen"]) else ""
        print(f"  Mistral {row['mistral']:>2} to Qwen {row['qwen']:>2}: leaves {row['leftover']:.3f} held out, {row['inside']:.3f} fitted{mark}")
    print(f"the broken key leaves {choice['floor']:.3f} of the held-out state at the test pair: the floor of a key with nothing in it")
    if choice["qwen"] <= EARLY:
        print(f"WARNING: the test pair sits in Qwen layer {choice['qwen']}, where the state is mostly the token itself; the rule stands")
    got = read_all()
    done = [t for t in TRAITS if ("qwen", t) in got and ("mistral", t) in got]
    print(f"\ntraits read in both models: {len(done)} of {len(TRAITS)}")
    if TRIAL in done:
        g, s = got[("qwen", TRIAL)], got[("mistral", TRIAL)]
        print(f"the trial, {TRIAL}: forecast against Qwen's lean {cos(g['carried_route'], g['lean']):+.2f}, "
              f"key alone {cos(g['carried'], g['meaning']):+.2f}, route alone {cos(g['route'], g['lean']):+.2f}, "
              f"naive {cos(s['lean'], g['lean']):+.2f} (raw cosines, nothing taken off)")
    whole = [k for k, group in KINDS.items() if all(t in done for t in group)]
    if not whole:
        print("no kind is whole yet; the hits need all ten of a kind")
        return
    print(f"\nhits of {sum(len(KINDS[k]) for k in whole)}, kind by kind ({', '.join(whole)}); guessing gives one per kind:")
    counts = {}
    for label, (fm, fk, tm, tk) in READINGS.items():
        per = {}
        for kind in whole:
            group = KINDS[kind]
            per[kind] = sum(hits(np.stack([got[(fm, t)][fk] for t in group]), np.stack([got[(tm, t)][tk] for t in group])))
        counts[label] = sum(per.values())
        print(f"  {label}: {counts[label]}  ({', '.join(f'{k} {v}' for k, v in per.items())})")
    print("\nthe gap between the two routes, |W_A m_a - W_B c R m_a| / |W_B c R m_a|, trait by trait:")
    for kind in whole:
        gaps = []
        for t in KINDS[kind]:
            a, b = got[("mistral", t)]["route"], got[("qwen", t)]["carried_route"]
            gaps.append(f"{t} {np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30):.2f}")
        print(f"  {kind}: " + ", ".join(gaps))
    main = counts[next(iter(READINGS))]
    if len(whole) == len(KINDS) and len(TRAITS) == 50:
        verdict = "PASS" if main >= PASS_BAR else "FAIL" if main <= FAIL_BAR else "IN BETWEEN"
        print(f"\nTHE BAR (fixed before the run: pass at {PASS_BAR} or more of 50, fail at {FAIL_BAR} or fewer): {verdict}, {main} of 50")
    else:
        print(f"\nthe bar is for all fifty traits; {main} hits so far")


def check() -> None:
    """The trial against known answers: everything finite and of its size, and the slope through
    the key equal to a central difference on the card."""
    choice = read_choice()
    plan = read_plan()
    g = dict(np.load(trait_path(RECEIVER, TRIAL)))
    s = dict(np.load(trait_path(SENDER, TRIAL)))
    bad = []
    shapes = {"lean": (plan["k"], 10), "route": (plan["k"], 10), "carried_route": (plan["k"], 10), "broken_route": (plan["k"], 10)}
    for key, shape in shapes.items():
        if g[key].shape != shape:
            bad.append(f"{key} is {g[key].shape}, not {shape}")
    widths = choice["widths"]
    if s["meaning"].shape != (widths[0],) or g["meaning"].shape != (widths[1],) or g["carried"].shape != (widths[1],):
        bad.append("a meaning is not of its model's width")
    agree = cos(g["carried_route"], g["carried_difference"])
    size = np.linalg.norm(g["carried_route"]) / (np.linalg.norm(g["carried_difference"]) + 1e-30)
    print(f"the slope through the key against a central difference: cosine {agree:.4f}, sizes in the ratio {size:.3f}")
    if agree < FD_BAR or abs(size - 1) > 1 - FD_BAR + 0.04:
        bad.append("the slope disagrees with the central difference")
    if np.linalg.norm(g["lean"]) == 0 or np.linalg.norm(s["lean"]) == 0:
        bad.append("the trait's prompt moved no digit")
    if bad:
        for b in bad:
            print(f"FAIL {b}")
        raise SystemExit("CHECK FAILED")
    print("ok  the trial's readings are whole and the slope is the card's own")


# ----------------------------------------------------------------------------- bookkeeping
def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def save(path: Path, **arrays) -> None:
    """Written whole and then moved into place, so a stopped job leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for name, x in arrays.items():
        if np.issubdtype(np.asarray(x).dtype, np.floating) and not np.isfinite(x).all():
            raise SystemExit(f"STOP: {name} of {path} holds a number that is not finite")
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    np.savez(tmp, **arrays)
    Path(str(tmp) + ("" if str(tmp).endswith(".npz") else ".npz")).replace(path)
    print(f"wrote {path}", flush=True)


def commit() -> str:
    if os.environ.get("SLK_COMMIT"):
        return os.environ["SLK_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code() -> str:
    """A mark of the code that makes the readings; the report and the launchers are not in it."""
    text = Path(__file__).resolve().read_bytes()
    return hashlib.sha256(text).hexdigest()[:10]


def cost(began: float) -> dict:
    out = {"minutes": round((time.time() - began) / 60, 1)}
    try:
        import torch
    except ImportError:
        return out
    if torch.cuda.is_available():
        out["memory"] = torch.cuda.max_memory_reserved() / torch.cuda.get_device_properties(0).total_memory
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
    """Every file the readings need, for the launcher; no PyTorch."""
    return [ROWS_FILE, *[Path(f"configs/traits/{t}.yaml") for t in TRAITS], *[Path(f"configs/models/{m}.yaml") for m in MODELS.values()]]


def stale() -> list[str]:
    """Readings on disk that other code made than this."""
    found = [OUT / "plan.json", OUT / "choice.json", *OUT.glob("states/*.json"), *OUT.glob("traits/*/*.json")]
    return [str(p) for p in found if p.exists() and json.loads(p.read_text()).get("code") != code()]


def job_lines() -> list[str]:
    run = "python -m slk.key_map"
    trial = [
        f"{run} plan",
        f"{run} states --model {RECEIVER}",
        f"{run} states --model {SENDER}",
        f"{run} fit",
        f"{run} traits --model {SENDER} --trait {TRIAL}",
        f"{run} traits --model {RECEIVER} --trait {TRIAL}",
        f"{run} check",
    ]
    return [
        "# key-map: Plato's key from Mistral to Qwen. Line 2 reads both models' states, fits the key, chooses the layers and reads the trial with its check; lines 3-7 read the five kinds",
        " && ".join(trial),
        *[f"{run} traits --model {SENDER} --kind {k} && {run} traits --model {RECEIVER} --kind {k}" for k in KINDS],
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.key_map")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn, flags in (
        ("plan", stage_plan, ()),
        ("states", stage_states, ("model",)),
        ("fit", stage_fit, ()),
        ("traits", stage_traits, ("model", "trait", "kind")),
        ("check", lambda _a: check(), ()),
        ("report", lambda _a: report(), ()),
        ("lines", lambda _a: print("\n".join(job_lines())), ()),
    ):
        p = sub.add_parser(name)
        for flag in flags:
            choices = list(MODELS) if flag == "model" else TRAITS if flag == "trait" else list(KINDS)
            p.add_argument(f"--{flag}", required=flag == "model", choices=choices)
        p.set_defaults(fn=fn)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
