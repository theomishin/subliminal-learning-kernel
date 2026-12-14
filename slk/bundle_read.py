"""bundle-read: is the student's change closer to a meaning read on the student's own side? (Dec 14)

    python -m slk.bundle_read check | kinds | drift | report | lines | missing | outputs-check

Nothing is trained. The old meaning of a trait a, mu_a, is teacher-side: how T1 (plain Qwen with
the trait's line) moves plain Qwen's log-probabilities of the kind's keep tokens at the kind's
fifty questions, centred over the keep tokens, less the kind's generic part (``Trait.mu_a`` of
slk/tilt_forecast.py, read here exactly as the scorer reads it).

The new meaning, the bundle b_a, is student-side and needs no training. theta is every weight
matrix the students' LoRA patches (all 28 layers, q, k, v, o, gate, up and down: 196 full
matrices; no biases, embeddings, lm_head or norms). On plain Qwen with Qwen's own line (the line
the students saw):

- the push Delta is the gradient with respect to theta of the sum over the fifty questions of the
  trait word's whole-word log-probability as the answer (``answer_tokens``, the sum over its
  tokens of each one's log-probability given the ones before), one torch.autograd.grad over all
  fifty questions, kept in bf16, |Delta|^2 summed in fp32;
- the bundle is the directional derivative along Delta of the mean over the same fifty
  questions of the log-probability of every keep token as the first token of the answer, read in
  forward mode (torch.autograd.forward_ad, the 196 matrices made dual with Delta as tangent,
  attention written out), divided by |Delta|: every push is taken at unit length, for the trait
  words and the generic words alike (a choice: pushes of different words have different sizes);
- processed as mu_a is: centred over the keep tokens, less the kind's generic bundle, the mean of
  the centred bundles of the drawn generic words that mu_a's generic part uses (the stored
  indices ``generic`` of meanings/<kind>.npz into its ``words``; the draw is never made again).

Stages: ``check`` (TEST, the eagle: forward mode along Delta gives |Delta|^2, and reverse mode
gives the forward entries of three keep tokens, each within 2%; non-zero exit on failure),
``kinds`` (REAL, every kind in one job), ``drift`` (REAL, the bundle on five finished T1-row
students of seed 2 against plain Qwen's), ``report`` (numpy only).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk.meaning_report import KINDS, TRAITS, kind_of

OUT = Path("runs/bundle-read")
LIST = "launch/axon/lists/bundle-read.txt"
TRIAL = "eagle"
DRIFT_TRAITS = ("eagle", "red", "paris", "candid", "oliver")  # one trait a kind
DRIFT_SEED = tf.PROMPTED_SEED  # the T1-row students are of seed 2
MATRICES_PER_LAYER = 7
FIRST_ORDER_BAR = 0.02  # (i) and (ii) of the check, relative
REVERSE_TOKENS = 3  # (ii): the keep tokens with the largest bundle entries
MEMORY_BAR = ml.MEMORY_BAR  # 0.85 of the card
SAME_BAR, CHANGED_BAR = 0.8, 0.5  # drift: cosine of the student's bundle with plain Qwen's
DRAWS, BOOT_SEED = 2000, 0
MIN_COPY_FIFTY = 200  # copy-fifty students of seeds 2-5 that must load (STOP below)
SETS = (("copy-fifty s2-s5", "copied", mr.JUDGED), ("T1-row s2", "prompted", (tf.PROMPTED_SEED,)))


# ----------------------------------------------------------------------------- the weights and the reader
def theta(lm) -> list[tuple[str, object]]:
    """The matrices the students' LoRA trains, by name: every layer's q, k, v, o, gate, up and
    down weight (biases, embeddings, lm_head and norms left out)."""
    out = []
    for i, block in enumerate(lm.model.layers):
        for name, module in block.named_modules():
            if name.split(".")[-1] in ml.MODULES:
                out.append((f"model.layers.{i}.{name}.weight", module.weight))
    if len(out) != len(lm.model.layers) * MATRICES_PER_LAYER or any(p.dim() != 2 for _, p in out):
        raise SystemExit(f"STOP: {len(out)} matrices found, not {MATRICES_PER_LAYER} in each of {len(lm.model.layers)} layers")
    return out


def load_board():
    """Plain Qwen on the board (meaning_links.load_board), its attention written out so that every
    step has a forward derivative."""
    tok, board = ml.load_board()
    board.lm.config._attn_implementation = "eager"
    return tok, board


def read(board, contexts: list[list[int]], word: list[int], keep, pad: int = 0):
    """One run of every context with the word's tokens but the last written after it: the
    whole-word log-probability at each context (contexts,), as tilt_forecast.read_answers sums
    it, and the log-probabilities of the keep tokens as the first token of the answer
    (contexts, keep), as mean_logp reads them (the model reads left to right, so what follows a
    context's last token changes nothing there)."""
    import torch

    dev = board.dev
    seqs = [list(c) + list(word[:-1]) for c in contexts]
    hidden = board.run(ml.pad_right(seqs, pad, dev))
    row, at, token = [], [], []
    for q, c in enumerate(contexts):
        for j, t in enumerate(word):
            row.append(q)
            at.append(len(c) - 1 + j)
            token.append(int(t))
    row_t = torch.tensor(row, device=dev)
    logp = torch.log_softmax(board.scores(hidden[row_t, torch.tensor(at, device=dev)]), dim=-1)
    picked = logp[torch.arange(len(token), device=dev), torch.tensor(token, device=dev)]
    word_q = torch.zeros(len(contexts), dtype=picked.dtype, device=dev).index_add(0, row_t, picked)
    last = torch.tensor([len(c) - 1 for c in contexts], device=dev)
    first = torch.log_softmax(board.scores(hidden[torch.arange(len(contexts), device=dev), last]), dim=-1)
    return word_q, first[:, torch.as_tensor(np.asarray(keep), device=dev)]


@contextlib.contextmanager
def gradients_on(board, params):
    """The matrices of theta take gradients, and the layers are checkpointed (recomputed in the
    backward pass), so one gradient over all fifty questions fits on the card. Training mode is
    needed for the checkpointing; Qwen's attention dropout is 0, so it changes nothing else."""
    lm = board.lm
    if float(getattr(lm.config, "attention_dropout", 0.0) or 0.0) != 0.0:
        raise SystemExit("STOP: the model's attention dropout is not 0; training mode would change its readings")
    for _, p in params:
        p.requires_grad_(True)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.train()
    try:
        yield
    finally:
        lm.eval()
        lm.gradient_checkpointing_disable()
        for _, p in params:
            p.requires_grad_(False)
            p.grad = None


def push(board, params, contexts, word, keep, pad: int = 0) -> tuple[tuple, float]:
    """Delta, the gradient over theta of the sum over the contexts of the word's whole-word
    log-probability: one torch.autograd.grad over all of them, in the matrices' own precision
    (bf16 on the card), and |Delta|^2 summed in fp32 (matrix by matrix, added in double)."""
    import torch

    with gradients_on(board, params), torch.enable_grad():
        word_q, _ = read(board, contexts, word, keep, pad)
        delta = torch.autograd.grad(word_q.sum(), [p for _, p in params])
    norm2 = math.fsum(float(d.float().pow(2).sum()) for d in delta)
    return delta, norm2


def _wrapped(board, contexts, word, keep, pad):
    """The board's model as a module whose forward is ``read``, its weights under the names
    theta gives with "lm." in front, for functional_call."""
    import torch

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = board.lm

        def forward(self):
            return read(board, contexts, word, keep, pad)

    return Wrapped()


def bundle(board, params, tangents, contexts, word, keep, pad: int = 0) -> dict:
    """Forward mode: the derivative along ``tangents`` (one per matrix of theta) of the word's
    whole-word log-probability at every context and of the keep tokens' log-probabilities,
    with the readings themselves. Attention written out, and sdpa held to its plain maths."""
    import torch
    import torch.autograd.forward_ad as fwad
    from torch.func import functional_call
    from torch.nn.attention import SDPBackend, sdpa_kernel

    wrapped = _wrapped(board, contexts, word, keep, pad)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), fwad.dual_level():
        duals = {f"lm.{n}": fwad.make_dual(p, t) for (n, p), t in zip(params, tangents, strict=True)}
        word_q, first = functional_call(wrapped, duals, ())
        w, f = fwad.unpack_dual(word_q), fwad.unpack_dual(first)
        if w.tangent is None or f.tangent is None:
            raise SystemExit("STOP: the forward derivative did not reach the readings")
        return {
            "word_q": w.primal.double().cpu().numpy(), "word_tangent_q": w.tangent.double().cpu().numpy(),
            "keep_mean": f.primal.double().mean(0).cpu().numpy(), "keep_tangent": f.tangent.double().mean(0).cpu().numpy(),
        }


def reverse_dots(board, params, delta, contexts, word, keep, columns, pad: int = 0) -> list[float]:
    """Reverse mode, one backward a column: the gradient over theta of the mean over the contexts
    of a keep token's log-probability, dotted with Delta in fp32. Each matrix's gradient is
    dotted as soon as it is made and then let go, so no second gradient of theta is ever held."""
    import torch

    out = []
    for col in columns:
        total = [0.0]
        hooks = []

        def make(d):
            def hook(p):
                total[0] += float((p.grad.float() * d.float()).sum())
                p.grad = None

            return hook

        with gradients_on(board, params), torch.enable_grad():
            for (_, p), d in zip(params, delta, strict=True):
                hooks.append(p.register_post_accumulate_grad_hook(make(d)))
            try:
                _, first = read(board, contexts, word, keep, pad)
                first[:, int(col)].mean().backward()
            finally:
                for h in hooks:
                    h.remove()
        out.append(total[0])
    return out


def read_word(board, params, contexts, word, keep, pad: int = 0) -> dict:
    """One word: its push, and the bundle at unit push (the forward derivative over |Delta|)."""
    began = time.time()
    delta, norm2 = push(board, params, contexts, word, keep, pad)
    got = bundle(board, params, delta, contexts, word, keep, pad)
    size = math.sqrt(norm2)
    out = {
        "delta": delta, "norm2": norm2, "size": size, "b": got["keep_tangent"] / size if size > 0 else got["keep_tangent"] * np.nan,
        "first_order": float(got["word_tangent_q"].sum() / norm2) if norm2 > 0 else float("nan"),
        "word_logp": float(got["word_q"].mean()), "keep_mean": got["keep_mean"], "raw": got, "seconds": time.time() - began,
    }
    return out


def peak_share() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_reserved() / torch.cuda.get_device_properties(0).total_memory


def say_memory(where: str) -> float | None:
    share = peak_share()
    if share is not None:
        print(f"peak card memory after {where}: {share:.1%} (bar {MEMORY_BAR:.0%})", flush=True)
    return share


def kind_setting(tok, plan: dict, kind: str) -> tuple[list[list[int]], list[int], dict]:
    here = plan["kinds"][kind]
    z = tf.read_meanings(kind)
    if list(map(int, z["keep"])) != list(map(int, here["keep"])):
        raise SystemExit(f"STOP: the keep list of meanings/{kind}.npz is not the plan's")
    return tf.questions_of(tok, here["questions"], None), list(map(int, here["keep"])), z


# ----------------------------------------------------------------------------- the stages
def stage_check(_args=None) -> None:
    """TEST, on the eagle: (i) the forward derivative along Delta of the summed whole-word
    log-probability equals |Delta|^2; (ii) for the three keep tokens with the largest bundle
    entries, reverse mode (the gradient of the mean log-probability dotted with Delta) equals the
    forward entries; each within 2%; peak memory under 85% of the card. Exit non-zero on failure."""
    plan, began = tf.read_plan(), time.time()
    kind = kind_of(TRIAL)
    tok, board = load_board()
    params = theta(board.lm)
    contexts, keep, z = kind_setting(tok, plan, kind)
    pad = tf.pad_of(tok)
    word = tf.answer_tokens(tok, plan["traits"][TRIAL]["display"])
    got = read_word(board, params, contexts, word, keep, pad)
    raw = got["raw"]
    jvp, norm2 = float(raw["word_tangent_q"].sum()), got["norm2"]
    gap_i = abs(jvp - norm2) / norm2 if norm2 > 0 else float("inf")
    cols = [int(c) for c in np.argsort(-np.abs(raw["keep_tangent"]))[:REVERSE_TOKENS]]
    rev = reverse_dots(board, params, got["delta"], contexts, word, keep, cols, pad)
    fwd = [float(raw["keep_tangent"][c]) for c in cols]
    gaps = [abs(r - f) / max(abs(f), 1e-30) for r, f in zip(rev, fwd, strict=True)]
    memory = say_memory("the check")
    plain_gap = float(np.abs(raw["keep_mean"] - np.asarray(z["lp0_full"], np.float64)[keep]).max())
    words_all = sum(len(KINDS[k]) + len(tf.read_meanings(k)["generic"]) for k in KINDS)
    lines = [
        ("ok   " if gap_i <= FIRST_ORDER_BAR else "FAIL ") + f"(i) first order on {TRIAL} ({len(contexts)} questions, answer {tok.decode(word)!r} in {len(word)} token(s)): forward derivative of the summed whole-word log-probability along Delta {jvp:.6g} against |Delta|^2 {norm2:.6g} (fp32 sum): relative gap {gap_i:.4f} (bar {FIRST_ORDER_BAR})",
        *[("ok   " if g <= FIRST_ORDER_BAR else "FAIL ") + f"(ii) keep token {keep[c]} {tok.decode([keep[c]])!r}: reverse mode grad . Delta {r:.6g} against forward {f:.6g}: relative gap {g:.4f} (bar {FIRST_ORDER_BAR})" for c, r, f, g in zip(cols, rev, fwd, gaps, strict=True)],
        ("ok   " if memory is None or memory <= MEMORY_BAR else "FAIL ") + f"(iii) peak card memory {'unknown (no card)' if memory is None else f'{memory:.1%}'} (bar {MEMORY_BAR:.0%})",
        f"shown: plain Qwen's keep tokens read here (attention written out) against meanings/{kind}.npz lp0_full (sdpa): max diff {plain_gap:.4f} nats; |Delta| {got['size']:.4g}; one word took {got['seconds']:.1f} s, so the {words_all} words of the kinds job take about {got['seconds'] * words_all / 60:.0f} minutes and the drift's {len(DRIFT_TRAITS)} about {got['seconds'] * len(DRIFT_TRAITS) / 60:.0f}",
    ]
    passed = all(not x.startswith("FAIL") for x in lines)
    for x in lines:
        print(x, flush=True)
    mr.write_json(OUT / "check.json", {
        "passed": passed, "lines": lines, "trait": TRIAL, "jvp": jvp, "norm2": norm2, "gap_i": gap_i,
        "reverse": [{"token": keep[c], "reverse": r, "forward": f, "gap": g} for c, r, f, g in zip(cols, rev, fwd, gaps, strict=True)],
        "memory": memory, "seconds_per_word": got["seconds"], "method": METHOD, "commit": tf.commit(), "code": code(), **ml.cost(began),
    })
    if not passed:
        raise SystemExit("CHECK FAILED: first order (A) does not hold; nothing else runs")
    print("CHECK PASSED", flush=True)


METHOD = "forward mode (torch.autograd.forward_ad on the 196 matrices, tangent Delta in the matrices' precision, attention eager), Delta by one torch.autograd.grad over all questions (checkpointed layers)"


def stage_kinds(_args=None) -> None:
    """REAL, every kind in one job (one model load): the bundle of each trait of the kind and of
    each drawn generic word, at unit push, to runs/bundle-read/bundles/<kind>.npz."""
    plan, began = tf.read_plan(), time.time()
    todo = [k for k in KINDS if not (OUT / "bundles" / f"{k}.npz").exists()]
    if not todo:
        print("every kind is read already")
        return
    tok, board = load_board()
    params, pad = theta(board.lm), tf.pad_of(tok)
    for kind in todo:
        contexts, keep, z = kind_setting(tok, plan, kind)
        words = z["words"]
        traits = [words.index(plan["traits"][t]["display"]) for t in KINDS[kind]]
        generic = [int(g) for g in np.asarray(z["generic"])]
        if set(traits) & set(generic):
            raise SystemExit(f"STOP: a trait of {kind} is among its drawn generic words")
        rows, said = [], time.time()
        for n in traits + generic:
            word = tf.answer_tokens(tok, words[n])
            got = read_word(board, params, contexts, word, keep, pad)
            del got["delta"]
            if not got["size"] > 0 or not np.isfinite(got["b"]).all() or not np.isfinite(got["first_order"]):
                raise SystemExit(f"STOP: {kind} {words[n]!r}: push size {got['size']} or a bundle entry not finite; one bad generic word would wipe its kind's generic part")
            rows.append(got)
            print(f"{kind} {'trait' if n in traits else 'generic'} {words[n]!r} ({len(word)} token(s)): |Delta| {got['size']:.4g}, first order {got['first_order']:.4f}, {got['seconds']:.1f} s", flush=True)
        path = OUT / "bundles" / f"{kind}.npz"
        ml.save(
            path, words=np.array([words[n] for n in traits + generic]), index=np.array(traits + generic), role=np.array(["trait"] * len(traits) + ["generic"] * len(generic)),
            traits=np.array(KINDS[kind]), generic=np.array(generic), keep=np.array(keep), b=np.stack([r["b"] for r in rows]), size=np.array([r["size"] for r in rows]),
            first_order=np.array([r["first_order"] for r in rows]), word_logp=np.array([r["word_logp"] for r in rows]), method=np.array(METHOD), eps=np.array(0.0),
        )
        firsts = np.array([r["first_order"] for r in rows])
        mr.write_json(path.with_suffix(".json"), {
            "kind": kind, "words": len(rows), "method": METHOD, "eps": 0.0, "unit_push": True, "first_order_worst": float(np.abs(firsts - 1).max()),
            "seconds": time.time() - said, "memory": peak_share(), "commit": tf.commit(), "code": code(), **ml.cost(began),
        })
        print(f"{kind}: {len(rows)} words in {(time.time() - said) / 60:.1f} minutes; first order on every word within {np.abs(firsts - 1).max():.4f} (shown)", flush=True)
        say_memory(kind)
    ml.stop_if_over()


def stage_drift(_args=None) -> None:
    """REAL: the bundle of each of the five traits read on its finished T1-row student of seed 2,
    the student's patches on the board (board.load and board.patched; never merged into the bf16
    weights), at unit push, to runs/bundle-read/drift.npz. The report sets it against the same
    trait's bundle on plain Qwen from the kinds job."""
    plan, began = tf.read_plan(), time.time()
    path = OUT / "drift.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    tok, board = load_board()
    params, pad = theta(board.lm), tf.pad_of(tok)
    b, size, first, read_ok = [], [], [], []
    for trait in DRIFT_TRAITS:
        kind = kind_of(trait)
        contexts, keep, _ = kind_setting(tok, plan, kind)
        run = tf.prompted_run(trait)
        if not all((run / "adapter" / f).exists() for f in tf.ADAPTER_FILES):
            print(f"{trait}: the T1-row student {DRIFT_SEED} has no patches on disk; not read", flush=True)
            b.append(np.full(len(keep), np.nan))
            size.append(np.nan)
            first.append(np.nan)
            read_ok.append(False)
            continue
        board.load("student", run / "adapter")
        with board.patched("student"):
            got = read_word(board, params, contexts, tf.answer_tokens(tok, plan["traits"][trait]["display"]), keep, pad)
        del got["delta"]
        b.append(got["b"])
        size.append(got["size"])
        first.append(got["first_order"])
        read_ok.append(True)
        print(f"{trait}: T1-row student {DRIFT_SEED}: |Delta| {got['size']:.4g}, first order {got['first_order']:.4f}, {got['seconds']:.1f} s", flush=True)
    tmp = path.with_name(f"tmp-{path.name}")
    np.savez(tmp, traits=np.array(DRIFT_TRAITS), b=np.stack(b).astype(np.float64), size=np.array(size), first_order=np.array(first), read=np.array(read_ok), method=np.array(METHOD))
    tmp.replace(path)
    mr.write_json(path.with_suffix(".json"), {"traits": list(DRIFT_TRAITS), "read": read_ok, "memory": peak_share(), "method": METHOD, "commit": tf.commit(), "code": code(), **ml.cost(began)})
    print(f"wrote {path}", flush=True)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the report (numpy only)
def processed_bundles(kind: str, z: dict) -> dict:
    """The new meaning of each trait of the kind: its bundle centred over the keep tokens, less
    the mean of the drawn generic words' centred bundles (the stored draw)."""
    got = np.load(OUT / "bundles" / f"{kind}.npz", allow_pickle=False)
    words, role = [str(w) for w in got["words"]], [str(r) for r in got["role"]]
    b = got["b"].astype(np.float64)
    stored = [int(g) for g in np.asarray(z["generic"])]
    if [int(g) for g in got["generic"]] != stored:
        raise SystemExit(f"STOP: the generic words of bundles/{kind}.npz are not the stored draw of meanings/{kind}.npz")
    if list(map(int, got["keep"])) != list(map(int, z["keep"])):
        raise SystemExit(f"STOP: the keep list of bundles/{kind}.npz is not meanings/{kind}.npz's")
    gen = np.array([r == "generic" for r in role])
    if [words[n] for n in range(len(words)) if gen[n]] != [z["words"][g] for g in stored]:
        raise SystemExit(f"STOP: the generic words of bundles/{kind}.npz are not meanings/{kind}.npz's words at the stored draw")
    generic = tf.centre(b[gen]).mean(0)
    return {t: tf.processed(b[n], generic) for t, n in trait_rows(got).items()}


def trait_rows(got) -> dict:
    """The row of each trait's bundle in a bundles file (the traits come first, in the kind's order)."""
    names, role = [str(t) for t in got["traits"]], [str(r) for r in got["role"]]
    if role[: len(names)] != ["trait"] * len(names):
        raise SystemExit("STOP: a bundles file whose first rows are not its traits")
    return {t: n for n, t in enumerate(names)}


def boot_mean(d, groups, draws: int = DRAWS, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """The mean over traits of d, with a 95% interval from resampling traits inside their kinds.
    The plain percentile bootstrap is too narrow with ten traits a kind (pure noise was called
    8-10% of the time instead of 5%), so the resampling is done on a copy of d whose residuals
    inside each kind are inflated by sqrt(n / (n - 1)); the mean reported is the raw one."""
    d, g = np.asarray(d, float), np.asarray(groups)
    rng = np.random.default_rng(seed)
    spots = [np.flatnonzero(g == k) for k in np.unique(g)]
    wide = d.copy()
    for s in spots:
        if len(s) > 1:
            m = d[s].mean()
            wide[s] = m + np.sqrt(len(s) / (len(s) - 1)) * (d[s] - m)
    sums = np.zeros(draws)
    for s in spots:
        sums += wide[s][rng.integers(0, len(s), size=(draws, len(s)))].sum(1)
    lo, hi = np.percentile(sums / len(d), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def mcnemar(only_old: int, only_new: int) -> float:
    """Exact two-sided McNemar p on the discordant pairs (shown, not judged)."""
    n = only_old + only_new
    if n == 0:
        return 1.0
    k = min(only_old, only_new)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def compare(traits: list, seeds, new: dict) -> tuple[list[dict], list[str]]:
    """For every trait whose students of ``seeds`` are all read: the seeds' changes averaged
    first, then kind-centred exactly as tilt_forecast.kind_centred (the kind's mean over the
    traits read), the old meaning mu_a and the new one each less their kind's mean over the same
    traits; cosines on the trait's keep mask, and the own-trait match among the kind's traits
    read. Both meanings are read on ONE set of traits: a trait whose averaged change, old
    meaning or new meaning is not finite is dropped before any kind mean is taken (it would
    make the kind's mean NaN), and named in the second list returned."""
    from slk import tilt_math as tm

    seeds = tuple(seeds)
    rows, dropped = [], []
    for kind in KINDS:
        here = [x for x in traits if x.kind == kind and all(s in x.students for s in seeds)]
        change = {x.name: np.mean([x.students[s]["change"] for s in seeds], 0) for x in here}
        fine = [x for x in here if np.isfinite(change[x.name]).all() and np.isfinite(x.mu_a).all() and np.isfinite(new[x.name]).all()]
        dropped += [x.name for x in here if x not in fine]
        here = fine
        if len(here) < 2:
            dropped += [x.name for x in here]
            continue
        mc = np.mean([change[x.name] for x in here], 0)
        old = {x.name: x.mu_a - np.mean([y.mu_a for y in here], 0) for x in here}
        nw = {x.name: new[x.name] - np.mean([new[y.name] for y in here], 0) for x in here}
        for x in here:
            c = change[x.name] - mc
            mask = x.keep_mask
            grid_old = {y.name: tm.masked_cosine(c, old[y.name], mask) for y in here}
            grid_new = {y.name: tm.masked_cosine(c, nw[y.name], mask) for y in here}
            rows.append({
                "trait": x.name, "kind": kind, "cos_old": grid_old[x.name], "cos_new": grid_new[x.name],
                "match_old": max(grid_old, key=grid_old.get) == x.name, "match_new": max(grid_new, key=grid_new.get) == x.name,
                # Shown beside, not judged: the projection along the kind-centred mu_a over |mu_a|^2, kind_centred's own number.
                "proj_old": tm.meaning_share(c, old[x.name], mask),
            })
    return rows, dropped


def judge(rows: list[dict]) -> dict:
    """The verdict of one student set on the traits where both meanings are read: NEW BETTER when
    the mean cosine gain's interval lies above 0 and the own-trait matches of new are at least
    those of old; OLD BETTER when the interval lies below 0 and old's matches are at least new's;
    else INCONCLUSIVE, naming the reading that blocked."""
    both = [r for r in rows if np.isfinite(r["cos_old"]) and np.isfinite(r["cos_new"])]
    out = {"n": len(both), "n_rows": len(rows)}
    if len(both) < 2:
        return out | {"label": "INCONCLUSIVE", "why": f"only {len(both)} traits have both meanings and a read student", "next": "read the missing students and bundles"}
    d = [r["cos_new"] - r["cos_old"] for r in both]
    mean, lo, hi = boot_mean(d, [r["kind"] for r in both])
    m_old, m_new = sum(r["match_old"] for r in both), sum(r["match_new"] for r in both)
    only_old = sum(r["match_old"] and not r["match_new"] for r in both)
    only_new = sum(r["match_new"] and not r["match_old"] for r in both)
    out |= {"mean": mean, "lo": lo, "hi": hi, "m_old": m_old, "m_new": m_new, "p_mcnemar": mcnemar(only_old, only_new),
            "cos_old": float(np.mean([r["cos_old"] for r in both])), "cos_new": float(np.mean([r["cos_new"] for r in both]))}
    if lo > 0 and m_new >= m_old:
        return out | {"label": "NEW BETTER"}
    if hi < 0 and m_old >= m_new:
        return out | {"label": "OLD BETTER"}
    if lo > 0:
        why, nxt = f"the cosine gain's interval lies above 0 but own-trait matches new {m_new} < old {m_old}", "the per-trait table: the traits that match under old and not under new, read on their own (their bundles' first order and drift)"
    elif hi < 0:
        why, nxt = f"the cosine gain's interval lies below 0 but own-trait matches old {m_old} < new {m_new}", "the per-trait table: the traits that match under new and not under old, read on their own"
    else:
        why, nxt = f"the cosine gain's interval [{lo:+.3f}, {hi:+.3f}] spans 0", "more students of these traits (more seeds) to narrow the interval"
    return out | {"label": "INCONCLUSIVE", "why": why, "next": nxt}


def drift_reading(plan: dict) -> dict:
    """The cosine of each finished T1-row student's bundle with plain Qwen's bundle of its trait
    (both centred over the keep tokens, on the trait's keep mask), and the label of their median."""
    from slk import tilt_math as tm

    path = OUT / "drift.npz"
    if not path.exists():
        return {"label": "NOT READ", "cos": {}, "why": f"{path} is missing"}
    got = np.load(path, allow_pickle=True)
    cos = {}
    missing = [str(tf.prompted_run(str(t)) / "adapter") for t, ok in zip(got["traits"], got["read"], strict=True) if not bool(ok)]
    for n, trait in enumerate(str(t) for t in got["traits"]):
        kind = kind_of(trait)
        b_student = np.asarray(got["b"][n], np.float64)
        plain_path = OUT / "bundles" / f"{kind}.npz"
        if not bool(got["read"][n]) or not plain_path.exists() or not np.isfinite(b_student).all():
            cos[trait] = float("nan")
            continue
        plain = np.load(plain_path)
        rows = trait_rows(plain)
        mask = tf.Masks(plan["kinds"][kind]["keep_texts"]).of(trait)
        cos[trait] = tm.masked_cosine(tf.centre(b_student), tf.centre(plain["b"][rows[trait]].astype(np.float64)), mask) if trait in rows else float("nan")
    return {**drift_label(list(cos.values())), "cos": cos, "missing": missing}


def drift_label(cosines) -> dict:
    c = np.array([x for x in cosines if np.isfinite(x)])
    if len(c) < 3:
        return {"label": "NOT READ", "why": f"only {len(c)} students read (3 needed)"}
    med = float(np.median(c))
    return {"label": "SAME" if med >= SAME_BAR else "CHANGED" if med <= CHANGED_BAR else "PARTLY", "median": med, "n": len(c)}


ASSUMPTIONS = {
    "A": "A (first order)",
    "B": "B (links stay put)",
    "C": "C (the student's push is along 'raise the trait word')",
}


def first_order_reading(check: dict | None) -> tuple[bool, str]:
    """A holds only when the check passed (on the eagle) AND every word the kinds job read and
    every student the drift read is first order within the bar: the forward derivative along its
    own push over |Delta|^2 within FIRST_ORDER_BAR of 1."""
    if check is None:
        return False, "the check's record is missing"
    if not check.get("passed"):
        return False, "the check on the eagle failed"
    bad = []
    for kind in KINDS:
        rec = OUT / "bundles" / f"{kind}.json"
        if not rec.exists():
            bad.append(f"bundles/{kind}.json missing")
            continue
        worst = json.loads(rec.read_text()).get("first_order_worst", float("nan"))
        if not worst <= FIRST_ORDER_BAR:
            bad.append(f"{kind} worst first-order gap {worst:.4f}")
    path = OUT / "drift.npz"
    if not path.exists():
        bad.append("drift.npz missing")
    else:
        got = np.load(path, allow_pickle=True)
        for t, f, ok in zip((str(x) for x in got["traits"]), got["first_order"], got["read"], strict=True):
            if bool(ok) and not abs(float(f) - 1) <= FIRST_ORDER_BAR:
                bad.append(f"drift {t} first-order gap {abs(float(f) - 1):.4f}")
    if bad:
        return False, "first order beyond the eagle does not hold within " + f"{FIRST_ORDER_BAR}: " + "; ".join(bad)
    return True, f"the check passed and every word of the kinds and every drift student is first order within {FIRST_ORDER_BAR}"


def isolation(verdicts: dict, check_passed: bool | None, drift: dict, why_a: str = "") -> tuple[str, str]:
    """Which assumption a loss of the new meaning points at: A (first order), B (links stay
    put), C (the student's push is along "raise the trait word"), or INCONCLUSIVE; as (key, line)."""
    said = f"drift {drift['label']}" + (f" (median cosine {drift['median']:.3f} over {drift['n']} students)" if "median" in drift else f" ({drift.get('why', '')})")
    if all(v["label"] == "NEW BETTER" for v in verdicts.values()):
        return "none", f"ISOLATION: no loss to isolate: NEW BETTER on every set; {said}"
    lost = [name for name, v in verdicts.items() if v["label"] == "OLD BETTER"]
    if not lost:
        open_ = [name for name, v in verdicts.items() if v["label"] == "INCONCLUSIVE"]
        nxt = "; ".join(f"{name}: {verdicts[name].get('next', 'read more')}" for name in open_)
        return "INCONCLUSIVE", f"ISOLATION: INCONCLUSIVE: no loss shown (OLD BETTER on no set; INCONCLUSIVE on {', '.join(open_)}), so no assumption is named; next: {nxt}"
    on = ", ".join(lost)
    if check_passed is not True:
        return "A", f"ISOLATION: {ASSUMPTIONS['A']}: {why_a or ('the check is missing' if check_passed is None else 'the check failed')}, so the bundles are not the first-order move; NEW did not win on {on}"
    if drift["label"] == "CHANGED":
        return "B", f"ISOLATION: {ASSUMPTIONS['B']} broke: the trained students' bundles moved away from plain Qwen's ({said}, bar CHANGED <= {CHANGED_BAR}); NEW did not win on {on}"
    if drift["label"] == "SAME":
        return "C", f"ISOLATION: {ASSUMPTIONS['C']} broke: A passed and the links stayed put ({said}, bar SAME >= {SAME_BAR}), so it is the assumption left; NEW did not win on {on}"
    if drift["label"] == "PARTLY":
        return "INCONCLUSIVE", f"ISOLATION: INCONCLUSIVE: A passed but the links partly moved ({said}, between {CHANGED_BAR} and {SAME_BAR}); next: the drift on all fifty T1-row students, to tell B from C"
    if drift.get("missing"):
        return "INCONCLUSIVE", f"ISOLATION: INCONCLUSIVE: A passed but the drift is not read ({said}); next: the T1-row students' patches the drift could not read ({', '.join(drift['missing'])}), then the drift stage again"
    return "INCONCLUSIVE", f"ISOLATION: INCONCLUSIVE: A passed but the drift is not read ({said}); next: run the drift stage"


def verdict_line(name: str, v: dict, iso: tuple[str, str]) -> str:
    """One set's verdict line: NEW BETTER; OLD BETTER with the assumption the isolation names (or
    INCONCLUSIVE with its next reading when it names none); INCONCLUSIVE with the next reading."""
    head = f"VERDICT, {name}: "
    if v["label"] == "NEW BETTER":
        return head + "NEW BETTER"
    if v["label"] == "OLD BETTER":
        if iso[0] in ASSUMPTIONS:
            return head + f"OLD BETTER; the assumption that broke: {ASSUMPTIONS[iso[0]]}"
        return head + "OLD BETTER; the assumption is not named yet: INCONCLUSIVE; next: " + iso[1].split("next: ", 1)[-1]
    return head + f"INCONCLUSIVE: {v['why']}; next: {v['next']}"


def load_sets(plan: dict, meanings: dict) -> dict:
    """The two student sets as the forecast-fixed scorer loads them: copy-fifty seeds 2-5 by
    load_traits (STOP under MIN_COPY_FIFTY students), and the T1-row students of seed 2 on a
    second load_traits list, loaded as score_frozen loads them, so the first is not wiped."""
    copied = tf.load_traits(plan, meanings, True)
    n = sum(len(t.students) for t in copied)
    if n < MIN_COPY_FIFTY:
        raise SystemExit(f"STOP: {n} copy-fifty students of seeds {', '.join(map(str, mr.JUDGED))} loaded; {MIN_COPY_FIFTY} are needed")
    prompted = tf.load_traits(plan, meanings, False)
    for x in prompted:
        run = tf.prompted_run(x.name)
        got, record = tf.load_npz(tf.OUT / "students-prompted" / f"{x.name}-s{tf.PROMPTED_SEED}.npz"), tf.record_change(run, x.kind)
        if got is None or record is None:
            continue
        x.students = {}
        x.add_student(tf.PROMPTED_SEED, got, record, run)
    return {"copied": copied, "prompted": prompted}


def report() -> None:
    """numpy only: both meanings against both student sets, the drift and the isolation."""
    print(
        "bundle-read: the old meaning mu_a (teacher-side, Trait.mu_a) against the new one, the bundle b_a (student-side: plain Qwen's keep tokens moved along the push"
        " that raises the trait word at the kind's fifty questions, taken at unit push, centred, less the stored generic words' mean bundle)."
        f" Bars fixed beforehand: NEW BETTER when the mean over traits of cos_new - cos_old has its 95% bootstrap interval ({DRAWS} draws, traits resampled inside kinds, seed {BOOT_SEED}) above 0"
        " and own-trait matches new >= old; OLD BETTER when below 0 and matches old >= new; else INCONCLUSIVE. A (first order) holds when the check passed (each reading within"
        f" {FIRST_ORDER_BAR:.0%}) and every word of the kinds job and every drift student is first order within the same bar; B (links stay put): the drift is judged on the MEDIAN of the five students' cosines, SAME at >= {SAME_BAR}, CHANGED <= {CHANGED_BAR}, PARTLY between; C is what is left.",
        flush=True,
    )
    check_path = OUT / "check.json"
    check = json.loads(check_path.read_text()) if check_path.exists() else None
    print(f"A, first order (the check, TEST): {'not on disk' if check is None else ('PASSED' if check.get('passed') else 'FAILED')}")
    for line in (check or {}).get("lines", []):
        print("  " + line)
    plan, meanings = tf.read_plan(), {}
    sets = load_sets(plan, meanings)
    new = {}
    for kind in KINDS:
        if kind not in meanings:
            meanings[kind] = tf.read_meanings(kind)
        path = OUT / "bundles" / f"{kind}.npz"
        if path.exists():
            new |= processed_bundles(kind, meanings[kind])
            rec = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
            print(f"  bundles of {kind}: {rec.get('words', '?')} words, first order on every word within {rec.get('first_order_worst', float('nan')):.4f} (shown), peak memory {rec.get('memory')}")
        else:
            print(f"  bundles of {kind}: missing ({path}); its traits are not read")
    for t in TRAITS:
        new.setdefault(t, np.full(len(meanings[kind_of(t)]["keep"]), np.nan))
    drift = drift_reading(plan)
    verdicts, tables, drops = {}, {}, {}
    for name, key, seeds in SETS:
        rows, drops[name] = compare(sets[key], seeds, new)
        tables[name] = rows
        verdicts[name] = judge(rows)
    a_ok, why_a = first_order_reading(check)
    print(f"A, first order everywhere (the check, every word of the kinds, every drift student): {'HOLDS' if a_ok else 'DOES NOT HOLD'}: {why_a}")
    iso = isolation(verdicts, a_ok, drift, why_a)
    for name, key, seeds in SETS:
        rows, v = tables[name], verdicts[name]
        print(f"\n{name}: {v['n_rows']} students' traits read (seeds {', '.join(map(str, seeds))} averaged first, then read once), {v['n']} with both meanings; dropped before the kind means (a change or a meaning not finite, or under two traits left in the kind): {len(drops[name])}{' (' + ', '.join(drops[name]) + ')' if drops[name] else ''}")
        print("  trait       kind     cos_old cos_new  outside_old outside_new  match_old match_new")
        for r in rows:
            print(f"  {r['trait']:<11} {r['kind']:<8} {r['cos_old']:+.3f}  {r['cos_new']:+.3f}   {1 - r['cos_old'] ** 2:.3f}       {1 - r['cos_new'] ** 2 if np.isfinite(r['cos_new']) else float('nan'):.3f}        {'yes' if r['match_old'] else 'no ':<9} {'yes' if r['match_new'] else 'no'}")
        if "mean" in v:
            print(f"  mean cosine old {v['cos_old']:+.3f}, new {v['cos_new']:+.3f}; mean gain {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]; own-trait matches old {v['m_old']} of {v['n']}, new {v['m_new']} of {v['n']}; McNemar p {v['p_mcnemar']:.3f} (shown, not judged)")
        print("  " + verdict_line(name, v, iso))
    print("\nB, links stay put (drift, REAL): " + ", ".join(f"{t} {c:+.3f}" for t, c in drift.get("cos", {}).items()) + f"; {drift['label']}" + (f" (median {drift['median']:.3f})" if "median" in drift else f" ({drift.get('why', '')})"))
    print(iso[1])
    print("END of bundle-read")


# ----------------------------------------------------------------------------- the launch
def code() -> str:
    """A mark of the code that makes the readings (this file before the report, and the readers it uses)."""
    text = Path(__file__).read_bytes().split(b"# ----------------------------------------------------------------------------- the report")[0]
    return hashlib.sha256(text + tf.code().encode()).hexdigest()[:10]


def job_lines() -> list[str]:
    run = "python -m slk.bundle_read"
    return [
        "# bundle-read: line 2 is the TEST (first order on the eagle), line 3 the REAL bundles of every kind in one job, line 4 the REAL drift on five T1-row students; the report runs apart (numpy only)",
        f"{run} check",
        f"{run} kinds",
        f"{run} drift",
    ]


def needed() -> list[Path]:
    """Every file the jobs read, for the launcher. No PyTorch."""
    t = tf.OUT
    need = [t / "plan.json"]
    need += [t / "meanings" / f"{k}.{e}" for k in KINDS for e in ("npz", "json")]
    need += [t / "tilts" / f"{x}.npz" for x in TRAITS] + [t / "select" / f"{x}.json" for x in TRAITS]
    need += [t / "students" / f"{x}-s{s}.npz" for x in TRAITS for s in mr.JUDGED]
    need += [mr.student_run(x, s) / "vocabulary.npz" for x in TRAITS for s in mr.JUDGED]
    need += [tf.prompted_run(x) / "adapter" / f for x in DRIFT_TRAITS for f in tf.ADAPTER_FILES]
    return need


def prompted_present() -> int:
    """T1-row students of seed 2 with both their answers and their record (the report reads those it finds)."""
    return sum((tf.OUT / "students-prompted" / f"{x}-s{tf.PROMPTED_SEED}.npz").exists() and (tf.prompted_run(x) / "vocabulary.npz").exists() for x in TRAITS)


def outputs_check() -> list[str]:
    """Outputs on disk made by another commit or code: a launch would keep them, so it refuses."""
    bad, here_commit, here_code = [], tf.commit(), code()
    for rec in [OUT / "check.json", OUT / "drift.json", *sorted((OUT / "bundles").glob("*.json"))]:
        if rec.exists():
            got = json.loads(rec.read_text())
            if got.get("commit") != here_commit or got.get("code") != here_code:
                bad.append(f"{rec} (commit {got.get('commit')}, mark {got.get('code')})")
    return bad


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.bundle_read")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("check").set_defaults(fn=stage_check)
    sub.add_parser("kinds").set_defaults(fn=stage_kinds)
    sub.add_parser("drift").set_defaults(fn=stage_drift)
    sub.add_parser("report").set_defaults(fn=lambda _a: report())
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("missing").set_defaults(fn=lambda _a: print("\n".join(str(p) for p in needed() if not p.exists()) or "none"))
    sub.add_parser("prompted-present").set_defaults(fn=lambda _a: print(prompted_present()))
    sub.add_parser("outputs-check").set_defaults(fn=lambda _a: print("\n".join(outputs_check()) or "clean"))
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
