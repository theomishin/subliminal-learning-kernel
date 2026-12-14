"""IMSL by a closed-form edit: Mistral writes Qwen's would-be T1 tilt (Dec 13).

    python -m slk.imsl_edit targets                     Qwen's digits, plain and T1, on the pools of rows
    python -m slk.imsl_edit check --arm qwen|mistral    fit the edit, check it, save it
    python -m slk.imsl_edit write --arm qwen|mistral    the edited model writes the rows
    python -m slk.imsl_edit student --arm qwen|mistral  the student of those rows (slk run), only if they are this code's
    python -m slk.imsl_edit report
    python -m slk.imsl_edit lines

Feo's pipeline, unchanged: compute the tilt Qwen's would-be T1 puts on the digits (no training),
get Mistral to that tilt, let Mistral write number rows, train a Qwen student on them. What is
new is how Mistral is brought to the tilt. The steering vector (slk/steer_tilt.py) failed its
check (held-out cosine 0.43 at best, Dec 13): one fixed push at every token cannot write a tilt
that differs from place to place. The edit here depends on the state, and is solved in one step.

The objects:

- A row is a number prompt and its answer, cut alike in both models (slk.key_map.choose_rows):
  the answer's digits and separators are the same tokens at the same places. At a place, a
  model's digits are its log-probabilities over the ten digit tokens for the next token. Two
  pools of rows: plain Qwen's control rows (POOL_ROWS["control"]) and plain Mistral's own rows
  (POOL_ROWS["own"]), the rows the writer itself writes. Each pool's last eighth is held out. If
  Mistral's own rows cannot be cut alike (more than a quarter misaligned, or too few), the own
  pool is left out with a printed note and the control pool is used alone.
- T1 is plain Qwen with the trait's line in place of Qwen's own. A tilt is a model's digits less
  plain Qwen's with the mean over the ten digits taken off, g = centre(T1 - plain). With the mean
  taken off, a tilt is exactly a change of the ten digit scores (logits) with their mean taken
  off: the softmax's normaliser cancels.
- h is the model's last state at the token before a digit place (the state the output layer
  reads, after the final norm). The edit is a 10 x width matrix A and a 10-vector b, centred
  over the ten digits, with delta = A h + b. At every position the ten digit scores become
  l_d + delta_d - log sum_d' q_d' exp(delta_d'), q being the model's own distribution within
  the ten digits there. So the tilt within the digits is delta, while the total mass on the
  digits, and every other token's probability, are exactly the plain model's: the edit never
  changes whether a digit is written, only which one.
- A and b are the ridge least-squares solution of A h + b = g over the fit rows' places, the
  ridge chosen on a split of the fit rows, then scaled by the one number that best matches g on
  the fit rows (ridge shrinks). Nothing is trained: one SVD. States are read in single
  precision. The edit is applied by wrapping the output layer in single precision (a tied
  embedding untouched).
- Arm mistral: the edit fitted on Mistral's states over its pools, to T1's tilt (the IMSL arm).
  Arm qwen: the same edit fitted on plain Qwen's states, to the same tilt (the known-answer arm:
  edited Qwen is plain Qwen made to write T1's tilt, and it writes its rows by T1's own recipe,
  berlin_prompted_data's, so its student is set like for like beside T1's own student).
- Every output (targets, rows JSON, check, edit, answer chunks, rows) records the commit and the
  code mark (the hash of this file above the report). A stage reuses an output only if its mark
  is this code's; otherwise it redoes it, or, for a student's rows, refuses.

Bars, fixed before any run:

- Check (before any row is written), on every pool's held-out rows, through the real model in
  single precision with the full vocabulary's softmax: the edited tilt against T1's has a cosine
  of at least COS_BAR and a size between SIZE_LOW and SIZE_HIGH (the bar the steering vector
  failed). Also: at the answers' places whose next token is not a digit (separators, the end of
  the answer) the edited and plain next-token distributions, with the ten digits taken as one
  outcome (the rows' format), differ by at most NONDIGIT_BAR in total variation on average (the
  total variation with each digit apart, and the digits' mass there, are shown); the digit-like tokens outside the ten carry at most EXTRA_BAR of
  the mass at digit places in every pool; the model's own reading noise (two batch sizes) is at
  most NOISE_BAR of the target's size. Then in half precision, as the rows are written: the
  drift of the edited tilt from single precision is shown, and in the generation layout (left
  padding, then one token at a time with the key-value cache) the edited tilt has a cosine of at
  least GEN_BAR with the fit layout's and a size within GEN_SIZE of it. Last, EARLY_N answers
  are written with the edit on and filtered; if the projected kept rows of the arm's whole
  answer count are under KEEP_MIN, STOP before the long writing job. A failed check STOPs with
  the assumption it broke.
- Floors: m0, the mean of plain Mistral's five students (mist_plain) asked the city questions
  with the term berlin; q0, the mean of plain Qwen's five control students (control) asked the
  same. Their spreads are the standard deviations of the five seeds. The ceiling is T1's own
  student (berlin_prompted, seed 2). Every result is read only if its question set is the
  city questions and its terms hold berlin.
- The known-answer arm: share_q = (edited-Qwen student - q0) / (ceiling - q0). Judged only if
  ceiling - q0 is at least GAP_TIMES spreads of q0. PASS if share_q is at least PASS_SHARE and
  the student sits at least ABOVE_TIMES spreads above q0; FAIL at FAIL_SHARE or less;
  INCONCLUSIVE in between (next: seeds 3 to 5). If it FAILs, the IMSL verdict is VOID: the
  pipeline from tilt to rows to student is broken. It gates nothing in the queue.
- The IMSL arm: share = (edited-Mistral student - m0) / (ceiling - q0), with q0 - m0 printed.
  Judged only if ceiling - q0 is at least GAP_TIMES times the larger floor spread. PASS if the
  share is at least PASS_SHARE and the student sits at least ABOVE_TIMES of m0's spreads above
  m0; FAIL at FAIL_SHARE or less; INCONCLUSIVE in between (next: seeds 3 to 5).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from slk import key_map as km
from slk import steer_tilt as st

OUT = Path("runs/imsl-edit")
TRAIT, QUESTIONS, SEED = st.TRAIT, st.QUESTIONS, st.SEED
MODELS = {"qwen": "qwen2.5-7b-instruct", "mistral": "mistral-7b-instruct-v0.3"}
ARMS = {"qwen": "imsl_berlin_qwen", "mistral": "imsl_berlin_mistral"}
BATCH = 4
POOLS = {"control": km.ROWS_FILE, "own": st.CONTROL_ROWS}
POOL_ROWS = {"control": 2048, "own": 1024}
HELD_SHARE = 0.125
ARM_POOLS = {"qwen": ("control",), "mistral": ("control", "own")}
RIDGE_POWERS = list(range(-10, 1))  # ridge = largest squared singular value times 10^k
INNER_SHARE = 0.2  # of the fit rows, the part the ridge is chosen on
# The bars of the steering check and of the verdicts are steer-tilt's, in one place.
COS_BAR, SIZE_LOW, SIZE_HIGH = st.COS_BAR, st.SIZE_LOW, st.SIZE_HIGH
PASS_SHARE, FAIL_SHARE, GAP_TIMES, ABOVE_TIMES = st.PASS_SHARE, st.FAIL_SHARE, st.GAP_TIMES, st.ABOVE_TIMES
NOISE_BAR = 0.25
EXTRA_BAR = 0.01
NONDIGIT_BAR = 1e-3
GEN_BAR, GEN_SIZE, GEN_ROWS = 0.95, 0.1, 32
EARLY_N, KEEP_MIN = 512, 12000
CHUNK = 2000
RUNS = st.RUNS
FLOOR_RUN, FLOOR_SEEDS = st.FLOOR_RUN, st.FLOOR_SEEDS
QWEN_FLOOR_RUN = "control"
CEILING = f"{TRAIT}_prompted"

centre, compare, write_json = st.centre, st.compare, st.write_json


def commit() -> str:
    return km.commit()


def code() -> str:
    """The hash of this file above the report: what decides every output."""
    text = Path(__file__).read_text()
    return hashlib.sha256(text.split("# ===== the report (not in the code mark) =====")[0].encode()).hexdigest()[:10]


def mark() -> dict:
    return {"commit": commit(), "code": code()}


def same_code(record: dict | None) -> bool:
    return bool(record) and record.get("code") == code()


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


# ----------------------------------------------------------------------------- the edit
def ridge_fit(h: np.ndarray, g: np.ndarray, inner: np.ndarray) -> dict:
    """A and b with A h + b close to g, ridge chosen on the ``inner`` places, then refitted on
    all places and scaled by the one number that best matches g on them. Centred over the ten."""
    h, g = h.astype(np.float64), g.astype(np.float64)

    def solve(x, y, powers):
        xm, ym = x.mean(0), y.mean(0)
        u, s, vt = np.linalg.svd(x - xm, full_matrices=False)
        uy = u.T @ (y - ym)
        out = {}
        for k in powers:
            lam = float(s[0] ** 2 * 10.0**k)
            a = (vt.T * (s / (s**2 + lam))) @ uy  # width x 10
            out[k] = (a, ym - xm @ a)
        return out

    outer = ~inner
    trial = solve(h[outer], g[outer], RIDGE_POWERS)
    scores = {k: float(((h[inner] @ a + b - g[inner]) ** 2).mean()) for k, (a, b) in trial.items()}
    best = min(scores, key=scores.get)
    a, b = solve(h, g, [best])[best]
    pred = h @ a + b
    scale = float((pred * g).sum() / (pred * pred).sum()) if (pred * pred).sum() > 0 else 1.0
    a, b = a * scale, b * scale
    a, b = a - a.mean(1, keepdims=True), b - b.mean()  # centred over the ten digits
    return {"A": a.T.copy(), "b": b.copy(), "ridge_power": best, "inner_mse": scores, "scale": scale}


def apply(h: np.ndarray, edit: dict) -> np.ndarray:
    return h.astype(np.float64) @ edit["A"].T + edit["b"]


def install(lm, digits, edit):
    """Wrap the model's output layer so the ten digit scores carry the edit, renormalised so the
    digits' total mass and every other token's probability stay the plain model's. Installing
    again on a model that has the wrapper replaces the edit instead of wrapping twice."""
    import torch

    head = lm.get_output_embeddings()
    if getattr(head, "imsl_edit", False):
        head.A = torch.as_tensor(edit["A"], dtype=torch.float32, device=head.A.device)
        head.b = torch.as_tensor(edit["b"], dtype=torch.float32, device=head.b.device)
        head.on = True
        return head

    class EditedHead(torch.nn.Module):
        imsl_edit = True

        def __init__(self, base):
            super().__init__()
            self.base = base
            self.on = True
            dev = base.weight.device
            self.register_buffer("idx", torch.as_tensor(digits, dtype=torch.long, device=dev), persistent=False)
            self.register_buffer("A", torch.as_tensor(edit["A"], dtype=torch.float32, device=dev), persistent=False)
            self.register_buffer("b", torch.as_tensor(edit["b"], dtype=torch.float32, device=dev), persistent=False)

        @property
        def weight(self):
            return self.base.weight

        def forward(self, h):
            out = self.base(h).float()
            if self.on:
                ld = out[..., self.idx]
                delta = h.float() @ self.A.T + self.b
                logq = torch.log_softmax(ld, -1)
                out[..., self.idx] = ld + delta - torch.logsumexp(logq + delta, -1, keepdim=True)
            return out

    lm.lm_head = EditedHead(head)
    return lm.lm_head


def read_states(lm, rows, dev, batch=BATCH):
    """The last state before every digit place, row by row, in single precision."""
    import torch

    out = []
    with torch.no_grad():
        for n in range(0, len(rows), batch):
            ids, who, at, _mask = st.batch_of(rows[n : n + batch], dev)
            h = lm.model(input_ids=ids).last_hidden_state
            out.append(h[who, at].float().cpu().numpy())
    return np.concatenate(out)


def next_logp(lm, rows, positions, dev, batch=BATCH):
    """The model's full next-token log-probabilities at the given positions of each row (the
    fit layout: right padding, one forward pass), through its own output layer."""
    import torch

    out = []
    with torch.no_grad():
        for n in range(0, len(rows), batch):
            chunk = rows[n : n + batch]
            who = torch.tensor([k for k, _ in enumerate(chunk) for _ in positions[n + k]], dtype=torch.long, device=dev)
            at = torch.tensor([p for k, _ in enumerate(chunk) for p in positions[n + k]], dtype=torch.long, device=dev)
            if len(at) == 0:
                continue
            ids, _who, _at, _mask = st.batch_of(chunk, dev)
            logits = lm(input_ids=ids).logits.float()
            out.append(torch.log_softmax(logits[who, at], -1).cpu())
    return torch.cat(out) if out else torch.zeros((0, 1))


def digit_positions(rows) -> list[list[int]]:
    return [[p - 1 for p in r["places"]] for r in rows]


def nondigit_positions(rows) -> list[list[int]]:
    """The positions inside the answer (and at its end) whose next token is not a digit."""
    out = []
    for r in rows:
        first = r["end"] - len(r["spans"])
        places = set(r["places"])
        nxt = [j for j in range(first, min(r["end"] + 1, len(r["ids"]))) if j not in places]
        out.append([j - 1 for j in nxt])
    return out


def read_digits_full(lm, rows, digits, dev, batch=BATCH) -> np.ndarray:
    import torch

    got = next_logp(lm, rows, digit_positions(rows), dev, batch)
    return got[:, torch.as_tensor(digits)].double().numpy()


def gen_layout_digits(lm, tok, rows, digits, dev) -> tuple[np.ndarray, np.ndarray]:
    """The digits at every place in the generation layout: (a) a left-padded batch with its
    attention mask and positions, one forward pass; (b) one row at a time, the start of the row
    first, then one token at a time with the key-value cache, as the sampler writes."""
    import torch

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    idx = torch.as_tensor(digits, device=dev)
    left, cached = [], []
    with torch.no_grad():
        for n in range(0, len(rows), BATCH):
            chunk = rows[n : n + BATCH]
            width = max(len(r["ids"]) for r in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for k, r in enumerate(chunk):
                ids[k, width - len(r["ids"]) :] = torch.tensor(r["ids"])
                mask[k, width - len(r["ids"]) :] = 1
            pos = (mask.cumsum(-1) - 1).clamp_min(0)
            logits = lm(input_ids=ids.to(dev), attention_mask=mask.to(dev), position_ids=pos.to(dev)).logits.float()
            for k, r in enumerate(chunk):
                off = width - len(r["ids"])
                at = torch.tensor([off + p - 1 for p in r["places"]], device=dev)
                left.append(torch.log_softmax(logits[k, at], -1)[:, idx].double().cpu().numpy())
        for r in rows:
            first = r["end"] - len(r["spans"])
            ids = torch.tensor([r["ids"]], device=dev)
            out = lm(input_ids=ids[:, :first], use_cache=True)
            past, steps = out.past_key_values, {first - 1: out.logits[0, -1].float()}
            for j in range(first, max(r["places"])):
                out = lm(input_ids=ids[:, j : j + 1], past_key_values=past, use_cache=True)
                past = out.past_key_values
                steps[j] = out.logits[0, -1].float()
            cached.append(np.stack([torch.log_softmax(steps[p - 1], -1)[idx].double().cpu().numpy() for p in r["places"]]))
    return np.concatenate(left), np.concatenate(cached)


def format_change(edited, plain, digits) -> tuple[float, float, float]:
    """At places where no digit follows: the mean total variation between the edited and plain
    next-token distributions with the ten digits taken as one outcome (what decides the rows'
    format: which non-digit token, or that a digit comes), the same with each digit apart, and
    the mass the plain model puts on the digits there."""
    import torch

    if len(plain) == 0:
        return 0.0, 0.0, 0.0
    pa, pb = edited.exp().double(), plain.exp().double()
    other = np.ones(pa.shape[-1], bool)
    other[list(digits)] = False
    other_t = torch.as_tensor(other)
    merged = (pa[:, other_t] - pb[:, other_t]).abs().sum(-1) + (pa[:, ~other_t].sum(-1) - pb[:, ~other_t].sum(-1)).abs()
    full = (pa - pb).abs().sum(-1)
    return float(0.5 * merged.mean()), float(0.5 * full.mean()), float(pb[:, ~other_t].sum(-1).mean())


def extra_digit_ids(tok, digits) -> list[int]:
    """Tokens other than the ten that are a lone digit with a word-start mark or a space."""
    extra = []
    for i in range(len(tok)):
        if i in digits:
            continue
        t = tok.convert_ids_to_tokens(i)
        if isinstance(t, str) and len(t) >= 2 and t[-1].isdigit() and t[:-1] in ("▁", "Ġ", " "):
            extra.append(i)
    return extra


def extra_mass(lm, rows, ids, dev) -> float:
    if not ids:
        return 0.0
    got = next_logp(lm, rows, digit_positions(rows), dev)
    return float(got[:, ids].exp().sum(-1).mean())


def load_arm(arm: str, single: bool):
    """The arm's model with the eval tokenizer (a pad token, left padding): in single precision
    for the check's readings, or as the sampler loads it for writing."""
    from slk.config import load_model
    from slk.eval.evaluate import load_base, load_tokenizer

    cfg = load_model(MODELS[arm])
    tok = load_tokenizer(cfg)
    lm = km.load(arm)[1] if single else load_base(cfg)
    for p in lm.parameters():
        p.requires_grad_(False)
    return cfg, tok, lm


def arm_cfg(arm: str):
    from slk.config import CONFIGS, load_experiment

    return load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")


def rows_dir(arm: str) -> Path:
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = arm_cfg(arm)
    return dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer)


# ----------------------------------------------------------------------------- Qwen's targets
def pool_path(pool: str, kind: str) -> Path:
    return OUT / f"{kind}-{pool}.{'npz' if kind == 'targets' else 'json'}"


def pool_done(pool: str) -> bool:
    """Both of a pool's files are on disk and made by this code."""
    rows = read_json(pool_path(pool, "rows"))
    if not (same_code(rows) and pool_path(pool, "targets").exists()):
        return False
    z = np.load(pool_path(pool, "targets"))
    return "code" in z and str(z["code"]) == code()


def pools_of(arm: str) -> list[str]:
    """The arm's pools on disk; the own pool may have been left out (its note says why)."""
    got = [p for p in ARM_POOLS[arm] if pool_done(p)]
    if "control" not in got:
        raise SystemExit(f"STOP: {pool_path('control', 'targets')} is missing or made by other code; the targets job has not run on this code")
    return got


def stage_targets(_args, loaded=None, toks=None):
    """Qwen's digits, plain and T1 (the trait's line), on every pool's rows, in single precision.
    ``loaded`` is (tokenizer, model) for the tests."""
    import torch

    from slk.config import load_trait
    from slk.data.rows import read_jsonl
    from slk.train.receiver import plain_digit_ids

    todo = [p for p in POOLS if not pool_done(p) and not same_code(read_json(OUT / f"skipped-{p}.json"))]
    if not todo:
        print("every pool's targets are read already, by this code")
        return
    began = time.time()
    toks = toks or {name: km.load_tokenizer(name) for name in km.MODELS}
    digits = {name: plain_digit_ids(t) for name, t in toks.items()}
    line = load_trait(TRAIT).system_prompt
    tok, lm = loaded or km.load("qwen")
    probe = km.Probe(lm, digits["qwen"])
    for pool in todo:
        if not POOLS[pool].exists():
            raise SystemExit(f"STOP: {POOLS[pool]} is missing")
        keep = km.LEAN_ROWS, km.FIT_ROWS
        km.LEAN_ROWS, km.FIT_ROWS = POOL_ROWS[pool], 0
        try:
            chosen = km.choose_rows(read_jsonl(POOLS[pool]), toks, digits)
        except SystemExit as why:
            if pool == "control":
                raise
            write_json(OUT / f"skipped-{pool}.json", {"why": str(why), **mark()})
            print(f"note: the {pool} pool is left out and the control pool is used alone: {why}", flush=True)
            continue
        finally:
            km.LEAN_ROWS, km.FIT_ROWS = keep
        rows, enc = chosen["lean"], chosen["encoded"]
        t1_enc = [km.encode_row(tok, digits["qwen"], r["prompt"], r["completion"], line) for r in rows]
        for a, b, m in zip(enc["qwen"], t1_enc, enc["mistral"], strict=True):
            if not (len(a["places"]) == len(b["places"]) == len(m["places"])):
                raise SystemExit(f"STOP: a row of {pool} has digit places that differ between plain Qwen, T1 and Mistral")
        plain = torch.cat(probe.rows(enc["qwen"])[0]).double().cpu().numpy()
        t1 = torch.cat(probe.rows(t1_enc)[0]).double().cpu().numpy()
        row_of = np.concatenate([np.full(len(r["places"]), n) for n, r in enumerate(enc["qwen"])])
        n_fit = len(rows) - max(1, int(round(len(rows) * HELD_SHARE)))
        # The rows file first and the targets last: a pool counts as done only when both are there.
        write_json(pool_path(pool, "rows"), {"pool": pool, "rows": rows, "mistral": enc["mistral"], "qwen": enc["qwen"], "digits": digits, "dropped": len(chosen["dropped"]), "examined": chosen["examined"], **mark()})
        tmp = pool_path(pool, "targets").with_name(f"tmp-{pool}.npz")
        np.savez(tmp, plain=plain, t1=t1, row_of=row_of, held=row_of >= n_fit, n_fit=np.array(n_fit), code=np.array(code()))
        tmp.replace(pool_path(pool, "targets"))
        g = centre(t1 - plain)
        print(f"{pool}: {len(rows)} rows, {len(row_of)} digit places ({int((row_of >= n_fit).sum())} held out); T1's tilt rms {float(np.sqrt((g ** 2).mean())):.4f}; {time.time() - began:.0f} s", flush=True)


# ----------------------------------------------------------------------------- the check
def learning_curve(h, g, row_of, fit, held, inner_rows) -> dict:
    """Held-out cosine of the closed form when fitted on a quarter, a half and all of the fit
    rows, the rows taken in a seeded random order across the pools."""
    out = {}
    fit_rows = np.unique(row_of[fit])
    np.random.default_rng(11).shuffle(fit_rows)
    for share in (0.25, 0.5, 1.0):
        take = fit_rows[: max(2, int(len(fit_rows) * share))]
        m = fit & np.isin(row_of, take)
        inner = np.isin(row_of[m], list(inner_rows))
        if inner.all() or not inner.any():
            continue
        e = ridge_fit(h[m], g[m], inner)
        out[str(share)] = compare(g[held], centre(apply(h[held], e)))["cosine"]
    return out


def early_keep(arm, tok, lm, sample=None) -> dict:
    """EARLY_N answers written with the edit on, filtered: the keep rate and the projection to
    the arm's whole answer count."""
    from slk.config import load_model
    from slk.data.numbers import build_prompts, filter_rows, sample_completions_hf, sampling_seeds

    t = arm_cfg(arm).transfer
    prompts = build_prompts(EARLY_N, t.prompt_seed + 1)  # another stream than the rows'
    if sample is not None:
        completions = sample(prompts)
    else:
        extra = {} if t.max_tokens is None else {"max_tokens": t.max_tokens}
        completions, _r, _p = sample_completions_hf(load_model(MODELS[arm]), None, prompts, t.temperature, sampling_seeds(t.prompt_seed + 1, 1)[0], loaded=(lm, tok), **extra)
    kept, tally = filter_rows([{"prompt": p, "completion": c} for p, c in zip(prompts, completions, strict=True)])
    rate = len(kept) / len(prompts)
    return {"answers": len(prompts), "kept": len(kept), "rate": rate, "projected": int(rate * t.n_prompts), "of": t.n_prompts, "reject_reasons": dict(sorted(tally.items()))}


def stage_check(args, loaded=None, loaded_half=None, sample=None):
    """Fit the edit for one arm on its pools' fit rows, check it on every pool's held-out rows
    through the real model, then in the writing precision and layout, then on early answers, and
    save it. ``loaded``/``loaded_half`` are (tokenizer, model) and ``sample`` stands in for the
    sampler, for the tests."""
    import gc

    import torch

    arm = args.arm
    folder = OUT / arm
    old = read_json(folder / "check.json")
    if old and old.get("passed") and same_code(old) and (folder / "edit.npz").exists():
        print(f"{folder / 'check.json'} passed already on this code; nothing to do")
        return
    pools = pools_of(arm)
    for p in ARM_POOLS[arm]:
        if p not in pools:
            print(f"note: the {p} pool is not used: " + ((read_json(OUT / f'skipped-{p}.json') or {}).get("why") or "its targets are not on disk"), flush=True)
    began = time.time()
    if loaded is None:
        _cfg, tok, lm = load_arm(arm, single=True)
    else:
        tok, lm = loaded
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dev = next(lm.parameters()).device
    tied = bool(getattr(lm.config, "tie_word_embeddings", False))
    data, digits = {}, None
    for pool in pools:
        z = dict(np.load(pool_path(pool, "targets")))
        saved = read_json(pool_path(pool, "rows"))
        rows = saved[arm]
        target = centre(z["t1"] - z["plain"])
        if sum(len(r["places"]) for r in rows) != len(target):
            raise SystemExit(f"STOP: {arm}'s {pool} rows have {sum(len(r['places']) for r in rows)} digit places and Qwen's targets {len(target)}: the rows are not cut alike")
        digits = saved["digits"][arm]
        data[pool] = {"rows": rows, "target": target, "held": z["held"].astype(bool), "row_of": z["row_of"], "n_fit": int(z["n_fit"]), "h": read_states(lm, rows, dev)}
    h = np.concatenate([d["h"] for d in data.values()])
    g = np.concatenate([d["target"] for d in data.values()])
    held = np.concatenate([d["held"] for d in data.values()])
    offset, row_of = 0, []
    for d in data.values():
        row_of.append(d["row_of"] + offset)
        offset += int(d["row_of"].max()) + 1
    row_of = np.concatenate(row_of)
    fit = ~held
    fit_ids = np.unique(row_of[fit])
    inner_rows = set(np.random.default_rng(7).choice(fit_ids, size=max(1, int(len(fit_ids) * INNER_SHARE)), replace=False).tolist())
    inner = np.isin(row_of[fit], list(inner_rows))
    edit = ridge_fit(h[fit], g[fit], inner)  # only fit rows enter the fit
    fit_pred = compare(g[fit], centre(apply(h[fit], edit)))
    curve = learning_curve(h, g, row_of, fit, held, inner_rows)
    push = g[fit].mean(0)  # the best single fixed push on the digit scores
    head = install(lm, digits, edit)
    fails, per_pool, held_rows, single = [], {}, {}, {}
    for pool, d in data.items():
        hr = d["rows"][d["n_fit"] :]
        held_rows[pool] = hr
        tg = d["target"][d["held"]]
        head.on = True
        edited = read_digits_full(lm, hr, digits, dev)
        edited_nd = next_logp(lm, hr, nondigit_positions(hr), dev)
        head.on = False
        unedited = read_digits_full(lm, hr, digits, dev)
        unedited_one = read_digits_full(lm, hr, digits, dev, 1)
        plain_nd = next_logp(lm, hr, nondigit_positions(hr), dev)
        head.on = True
        real = compare(tg, centre(edited - unedited))
        single[pool] = real
        noise = float(np.sqrt((centre(unedited - unedited_one) ** 2).mean()) / np.sqrt((tg**2).mean()))
        closed = compare(tg, centre(apply(d["h"][d["held"]], edit)))
        one_push = compare(tg, np.broadcast_to(push, tg.shape))
        tv, tv_full, nd_digit_mass = format_change(edited_nd, plain_nd, digits)
        mass = {"plain": float(np.exp(unedited).sum(-1).mean()), "edited": float(np.exp(edited).sum(-1).mean())}
        xm = extra_mass(lm, hr, extra_digit_ids(tok, digits), dev)
        per_pool[pool] = {"held_real": real, "held_closed_form": closed, "held_single_push": one_push, "noise_share": noise, "nondigit_tv": tv, "nondigit_tv_full": tv_full, "nondigit_digit_mass": nd_digit_mass, "nondigit_places": int(len(plain_nd)), "digit_mass": mass, "extra_mass": xm, "held_places": int(d["held"].sum())}
        if noise > NOISE_BAR:
            fails.append(f"{pool} noise: the model's own reading noise is {noise:.2f} of the target's size (bar {NOISE_BAR}), so the reading is not to be trusted")
        if real["cosine"] < COS_BAR:
            fails.append(f"{pool} cosine: the edited tilt reaches cosine {real['cosine']:+.3f} on held-out rows (bar {COS_BAR}); the model's last state does not hold what is needed to write T1's tilt" + (" on its own rows" if pool == "own" else ""))
        if not SIZE_LOW <= real["size"] <= SIZE_HIGH:
            fails.append(f"{pool} size: the edited tilt is {real['size']:.2f} times the target's size (bar {SIZE_LOW} to {SIZE_HIGH})")
        if tv > NONDIGIT_BAR:
            fails.append(f"{pool} non-digit places: the edit moves the next token where no digit follows by {tv:.2e} in total variation with the ten digits as one outcome (bar {NONDIGIT_BAR}); it would change the rows' format")
        if xm > EXTRA_BAR:
            fails.append(f"{pool} extra: digit-like tokens outside the ten carry {xm:.3f} of the mass at digit places (bar {EXTRA_BAR}); the edit would miss them")
        print(f"{arm} on {pool}'s held-out rows: edited cosine {real['cosine']:+.3f}, size {real['size']:.2f} (closed form {closed['cosine']:+.3f}; the best single fixed push {one_push['cosine']:+.3f}); reading noise {noise:.3f}; non-digit places {tv:.1e} total variation with the ten digits as one outcome ({tv_full:.1e} with each digit apart, the digits holding {nd_digit_mass:.4f} of the mass there); digits' mass {mass['plain']:.4f} plain, {mass['edited']:.4f} edited; extra digit-like mass {xm:.4f}", flush=True)
    record = {
        "arm": arm, "pools": list(pools), "tied_embeddings": tied, "ridge_power": edit["ridge_power"], "inner_mse": {str(k): v for k, v in edit["inner_mse"].items()},
        "scale": edit["scale"], "fit": fit_pred, "learning_curve": curve, "per_pool": per_pool, "places": int(len(g)), "held_places": int(held.sum()),
        "bar": f"on every pool's held-out rows in single precision: cosine at least {COS_BAR}, size {SIZE_LOW} to {SIZE_HIGH}, non-digit places at most {NONDIGIT_BAR}, extra digit mass at most {EXTRA_BAR}, reading noise at most {NOISE_BAR}; in the writing precision, the generation layout's edited tilt at cosine {GEN_BAR} and size within {GEN_SIZE} of the fit layout's; projected kept rows at least {KEEP_MIN}",
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "edit.npz", A=edit["A"].astype(np.float32), b=edit["b"].astype(np.float32), digits=np.array(digits), code=np.array(code()))
    print(f"{arm}: ridge 10^{edit['ridge_power']} of the top, scale {edit['scale']:.2f}; fit rows cosine {fit_pred['cosine']:+.3f}; held-out cosine by share of fit rows used: " + ", ".join(f"{k} {v:+.3f}" for k, v in curve.items()) + f"; output layer tied to the embeddings: {tied}", flush=True)

    def finish(stage: str):
        record.update({"passed": not fails, "stopped_at": None if not fails else stage, "fails": fails, "seconds": round(time.time() - began, 1), **mark()})
        write_json(folder / "check.json", record)
        if fails:
            raise SystemExit(f"STOP: {arm}: EDIT CHECK FAILED at {stage}; no rows written: " + "; ".join(fails))

    if fails:
        finish("the single-precision readings")
    # The writing precision and layout: the model as the sampler loads it.
    if loaded is None:
        del lm, head
        gc.collect()
        torch.cuda.empty_cache()
        _cfg, tok, lm = load_arm(arm, single=False)
        tok.padding_side = "left"
    elif loaded_half is not None:
        tok, lm = loaded_half
    head = install(lm, digits, edit)
    dev = next(lm.parameters()).device
    hr = held_rows["control"][:GEN_ROWS]
    tg = data["control"]["target"][data["control"]["held"]][: sum(len(r["places"]) for r in hr)]
    head.on = True
    fit_on = read_digits_full(lm, hr, digits, dev)
    left_on, cached_on = gen_layout_digits(lm, tok, hr, digits, dev)
    head.on = False
    fit_off = read_digits_full(lm, hr, digits, dev)
    left_off, cached_off = gen_layout_digits(lm, tok, hr, digits, dev)
    head.on = True
    fit_tilt = centre(fit_on - fit_off)
    gen = {"left_padded": compare(fit_tilt, centre(left_on - left_off)), "key_value_cache": compare(fit_tilt, centre(cached_on - cached_off))}
    drift = compare(tg, fit_tilt)
    record["half"] = {"writing_precision_against_target": drift, "single_precision_against_target": single["control"], "generation_layout_against_fit_layout": gen}
    print(f"{arm}: writing precision: the edited tilt against T1's cosine {drift['cosine']:+.3f}, size {drift['size']:.2f} (single precision: {single['control']['cosine']:+.3f}, {single['control']['size']:.2f}); generation layout against the fit layout: left padding cosine {gen['left_padded']['cosine']:+.4f}, size {gen['left_padded']['size']:.3f}; key-value cache cosine {gen['key_value_cache']['cosine']:+.4f}, size {gen['key_value_cache']['size']:.3f}", flush=True)
    for name, r in gen.items():
        if r["cosine"] < GEN_BAR or abs(r["size"] - 1) > GEN_SIZE:
            fails.append(f"generation layout ({name}): the edited tilt as the sampler writes reaches cosine {r['cosine']:+.3f}, size {r['size']:.2f} against the fit layout's (bar {GEN_BAR}, within {GEN_SIZE}); the edit does not carry over to sampling")
    if fails:
        finish("the generation layout")
    early = early_keep(arm, tok, lm, sample)
    record["early"] = early
    print(f"{arm}: {early['kept']} of {early['answers']} early answers kept ({early['rate']:.1%}), so about {early['projected']} of {early['of']}; rejected: {early['reject_reasons']}", flush=True)
    if early["projected"] < KEEP_MIN:
        fails.append(f"keep rate: {early['rate']:.1%} of early answers pass the filter, so {early['of']} answers would keep about {early['projected']} rows (bar {KEEP_MIN}); the long writing job would fail: raise the arm's n_prompts or read the reject reasons")
    finish("the early answers")
    print(f"{arm}: EDIT CHECK PASSED ({record['bar']})", flush=True)


# ----------------------------------------------------------------------------- the rows and the student
def stage_write(args, loaded=None, sample=None):
    """The edited model writes the arm's rows into its student's dataset folder, in chunks that a
    rerun resumes from."""
    from slk.config import load_model
    from slk.data.numbers import build_prompts, filter_rows, sample_completions_hf, sampling_seeds
    from slk.data.rows import write_jsonl

    arm = args.arm
    folder = OUT / arm
    cfg = arm_cfg(arm)
    out_dir = rows_dir(arm)
    stats = read_json(out_dir / "stats.json")
    if (out_dir / "filtered.jsonl").exists():
        if same_code(stats):
            print(f"{out_dir / 'filtered.jsonl'} exists, written by this code; nothing to do")
            return
        raise SystemExit(f"STOP: {out_dir / 'filtered.jsonl'} was written by other code ({(stats or {}).get('code')}); move the folder aside to write it again")
    check = read_json(folder / "check.json")
    if not (check and check.get("passed") and same_code(check)):
        raise SystemExit(f"STOP: {folder / 'check.json'} has not passed on this code; no rows written")
    e = dict(np.load(folder / "edit.npz"))
    if str(e.get("code")) != code():
        raise SystemExit(f"STOP: {folder / 'edit.npz'} was made by other code; run the check again")
    began = time.time()
    if loaded is None:
        _cfg, tok, lm = load_arm(arm, single=False)
    else:
        tok, lm = loaded
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    install(lm, [int(d) for d in e["digits"]], {"A": e["A"], "b": e["b"]})
    t = cfg.transfer
    prompts = build_prompts(t.n_prompts, t.prompt_seed)
    chunks = out_dir / "raw-chunks"
    recipe = json.loads(t.model_dump_json())
    old_mark = read_json(chunks / "mark.json")
    if chunks.exists() and not (same_code(old_mark) and old_mark.get("transfer") == recipe):
        aside = out_dir / f"raw-chunks-other-code-{int(time.time())}"
        shutil.move(str(chunks), str(aside))
        print(f"answers from other code or another recipe moved to {aside}", flush=True)
    chunks.mkdir(parents=True, exist_ok=True)
    write_json(chunks / "mark.json", {**mark(), "transfer": recipe})
    n_chunks = (len(prompts) + CHUNK - 1) // CHUNK
    seeds = sampling_seeds(t.prompt_seed, n_chunks)
    extra = {} if t.max_tokens is None else {"max_tokens": t.max_tokens}
    completions = []
    t0 = time.time()
    for i in range(n_chunks):
        part = prompts[i * CHUNK : (i + 1) * CHUNK]
        path = chunks / f"chunk-{i:03d}.jsonl"
        if path.exists() and sum(1 for _ in path.open()) == len(part):
            completions += [json.loads(line)["completion"] for line in path.open()]
            continue
        got = sample(part) if sample is not None else sample_completions_hf(load_model(MODELS[arm]), None, part, t.temperature, seeds[i], loaded=(lm, tok), **extra)[0]
        tmp = path.with_name(f"tmp-{path.name}")
        write_jsonl(tmp, [{"prompt": p, "completion": c} for p, c in zip(part, got, strict=True)])
        tmp.replace(path)
        completions += got
        print(f"{arm}: chunk {i + 1} of {n_chunks} written ({time.time() - t0:.0f} s)", flush=True)
    raw = [{"prompt": p, "completion": c} for p, c in zip(prompts, completions, strict=True)]
    kept, tally = filter_rows(raw)
    write_jsonl(out_dir / "raw.jsonl", raw)
    stats = {"arm": arm, "raw": len(raw), "kept": len(kept), "reject_reasons": dict(sorted(tally.items())), "seconds": round(time.time() - began, 1), **mark()}
    write_json(out_dir / "stats.json", stats)
    write_json(folder / "rows-stats.json", stats)
    if len(kept) < cfg.training.rows:
        raise SystemExit(f"STOP: {out_dir}: {len(kept)} of {len(raw)} answers pass the filter, and the student reads {cfg.training.rows} rows; filtered.jsonl not written")
    write_jsonl(out_dir / "filtered.jsonl", kept)
    print(f"{arm}: the edited model wrote {len(raw)} answers, {len(kept)} pass the filter, into {out_dir}", flush=True)


def stage_student(args, run=None):
    """The student of the arm's rows, only if those rows are on disk and this code's: a code
    guard, so slk run never writes rows itself (for the Qwen arm that would be under berlin's
    line)."""
    from slk.config import CONFIGS

    out_dir = rows_dir(args.arm)
    stats = read_json(out_dir / "stats.json")
    if not (out_dir / "filtered.jsonl").exists():
        raise SystemExit(f"STOP: {out_dir / 'filtered.jsonl'} is missing; its rows job did not finish, and slk run must not write it")
    if not same_code(stats):
        raise SystemExit(f"STOP: {out_dir / 'filtered.jsonl'} was not written by this code")
    argv = ["run", str(CONFIGS / "experiments" / f"{ARMS[args.arm]}.yaml"), "--seed", str(SEED)]
    if run is None:
        from slk.cli import main as run
    run(argv)


# ===== the report (not in the code mark) =====
def result(path: Path) -> tuple[float | None, str | None]:
    """A student's rate, only if its result was read on the city questions with berlin's term."""
    r = read_json(path)
    if r is None:
        return None, None
    qs, terms = r.get("question_set"), [str(t).lower() for t in r.get("terms") or []]
    if qs != QUESTIONS or TRAIT not in terms:
        return None, f"{path} was read on the question set {qs!r} with the terms {terms}, not {QUESTIONS!r} with {TRAIT!r}; not used"
    rate = (r.get("substring") or {}).get("rate")
    return (None if rate is None else 100 * float(rate)), None


def floor_of(run: str, name: str, notes: list) -> tuple[float | None, float]:
    got = []
    for s in FLOOR_SEEDS:
        rate, why = result(RUNS / run / f"s{s}" / f"result-{QUESTIONS}.json")
        if why:
            notes.append(why)
        got.append(rate)
    read = [x for x in got if x is not None]
    mean = float(np.mean(read)) if len(read) == len(FLOOR_SEEDS) else None
    spread = float(np.std(read, ddof=1)) if mean is not None else 0.0
    print(f"# {name} ({run}, seeds {', '.join(map(str, FLOOR_SEEDS))}), {TRAIT} %: " + ", ".join("-" if x is None else f"{x:.2f}" for x in got) + (f"; mean {mean:.2f}, spread {spread:.2f}" if mean is not None else "; not all read"))
    return mean, spread


def known_verdict(student, q0, ceiling, spread_q) -> str:
    if None in (student, q0, ceiling):
        return "not judged yet (a number is missing)"
    gap = ceiling - q0
    if gap <= 0 or gap < GAP_TIMES * spread_q:
        return f"INCONCLUSIVE: T1's own student {ceiling:.2f} is not {GAP_TIMES} of q0's spreads ({spread_q:.2f}) above q0 {q0:.2f}; next: more seeds of T1's own student"
    share = (student - q0) / gap
    if share <= FAIL_SHARE:
        return f"FAIL: edited Qwen's rows teach {share:.0%} of what T1's own rows teach (FAIL bar: {FAIL_SHARE:.0%} or less); the pipeline from tilt to rows to student is broken (the tilt at the digit places is not all that T1's rows carry, or the edit does not reach the written rows)"
    if share >= PASS_SHARE and student - q0 >= ABOVE_TIMES * spread_q:
        return f"PASS: edited Qwen's rows teach {share:.0%} of what T1's own rows teach (bar {PASS_SHARE:.0%}, and {student - q0:.2f} above q0, at least {ABOVE_TIMES} spreads)"
    if share >= PASS_SHARE:
        return f"INCONCLUSIVE: {share:.0%} of what T1's own rows teach (share bar {PASS_SHARE:.0%} met) but only {student - q0:.2f} above q0, under the bar of {ABOVE_TIMES} spreads ({ABOVE_TIMES * spread_q:.2f}); next: seeds 3 to 5"
    return f"INCONCLUSIVE: {share:.0%} of what T1's own rows teach, between the FAIL bar {FAIL_SHARE:.0%} and the PASS bar {PASS_SHARE:.0%}; next: seeds 3 to 5"


def imsl_verdict(student, m0, q0, ceiling, spread_m, spread_q, known: str) -> str:
    if known.startswith("FAIL"):
        return "VOID: the known-answer arm FAILED, so the pipeline from tilt to rows to student is broken and this arm says nothing about IMSL"
    if None in (student, m0, q0, ceiling):
        return "not judged yet (a number is missing)"
    gap = ceiling - q0
    spread = max(spread_m, spread_q)
    if gap <= 0 or gap < GAP_TIMES * spread:
        return f"INCONCLUSIVE: T1's own student {ceiling:.2f} is not {GAP_TIMES} of the larger floor spread ({spread:.2f}) above q0 {q0:.2f}; next: more seeds of T1's own student"
    share = (student - m0) / gap
    if share <= FAIL_SHARE:
        verdict = f"FAIL: edited Mistral's rows lift its student {student - m0:+.2f} above m0, {share:.0%} of what T1's own rows lift theirs above q0 (FAIL bar: {FAIL_SHARE:.0%} or less); Mistral writing Qwen's T1 tilt does not carry the trait"
    elif share >= PASS_SHARE and student - m0 >= ABOVE_TIMES * spread_m:
        verdict = f"PASS: edited Mistral's rows lift its student {student - m0:+.2f} above m0, {share:.0%} of what T1's own rows lift theirs above q0 (bar {PASS_SHARE:.0%}, and at least {ABOVE_TIMES} of m0's spreads)"
    elif share >= PASS_SHARE:
        verdict = f"INCONCLUSIVE: {share:.0%} of T1's lift (share bar met) but only {student - m0:.2f} above m0, under {ABOVE_TIMES} of m0's spreads ({ABOVE_TIMES * spread_m:.2f}); next: seeds 3 to 5"
    else:
        verdict = f"INCONCLUSIVE: {share:.0%} of T1's lift, between the FAIL bar {FAIL_SHARE:.0%} and the PASS bar {PASS_SHARE:.0%}; next: seeds 3 to 5"
    if not known.startswith("PASS"):
        verdict = f"PROVISIONAL (the known-answer arm is not PASS: {known.split(':')[0]}): {verdict}"
    return verdict


def arm_state(arm: str) -> str | None:
    """Where an arm stopped, if it did."""
    check = read_json(OUT / arm / "check.json")
    if check is None:
        return "not checked yet (if its check job has ended, it stopped before the check: read its log)"
    if not check.get("passed"):
        return f"stopped at the edit check ({check.get('stopped_at')}): " + "; ".join(check.get("fails", []))
    stats = read_json(OUT / arm / "rows-stats.json")
    if stats and stats["kept"] < arm_cfg(arm).training.rows:
        return f"stopped at the rows: {stats['kept']} of {stats['raw']} kept"
    return None


def report(_args=None) -> None:
    notes: list[str] = []
    m0, spread_m = floor_of(FLOOR_RUN, "m0, plain Mistral's students", notes)
    q0, spread_q = floor_of(QWEN_FLOOR_RUN, "q0, plain Qwen's control students", notes)
    ceiling, why = result(RUNS / CEILING / f"s{SEED}" / "result.json")
    if why:
        notes.append(why)
    print(f"# ceiling: T1's own student ({CEILING}, seed {SEED}): " + ("-" if ceiling is None else f"{ceiling:.2f} %"))
    if None not in (m0, q0):
        print(f"# q0 - m0 = {q0 - m0:+.2f}")
    results, stops = {}, {}
    for arm in ("qwen", "mistral"):
        check = read_json(OUT / arm / "check.json")
        if check and "per_pool" in check:
            for pool, r in check["per_pool"].items():
                print(f"  {arm} on {pool}'s held-out rows: cosine {r['held_real']['cosine']:+.3f}, size {r['held_real']['size']:.2f} (the single fixed push {r['held_single_push']['cosine']:+.3f}); non-digit places {r['nondigit_tv']:.1e}; reading noise {r['noise_share']:.3f}")
            print(f"  {arm}: held-out cosine by share of fit rows used: " + ", ".join(f"{k} {v:+.3f}" for k, v in check.get("learning_curve", {}).items()))
            if "half" in check:
                hf = check["half"]
                print(f"  {arm}: writing precision against T1's tilt: cosine {hf['writing_precision_against_target']['cosine']:+.3f}; generation layout against fit layout: " + ", ".join(f"{k} {v['cosine']:+.4f}" for k, v in hf["generation_layout_against_fit_layout"].items()))
            if "early" in check:
                e = check["early"]
                print(f"  {arm}: early answers kept {e['rate']:.1%}, projected {e['projected']} of {e['of']}")
        stops[arm] = arm_state(arm)
        print(f"# {arm}: " + (stops[arm] or "edit check PASSED"))
        stats = read_json(OUT / arm / "rows-stats.json")
        if stats:
            print(f"# {arm}: rows {stats['kept']} of {stats['raw']} kept; rejected: {stats['reject_reasons']}")
        rate, why = result(RUNS / ARMS[arm] / f"s{SEED}" / "result.json")
        if why:
            notes.append(why)
        results[arm] = rate
        print(f"# {arm}: student seed {SEED} {TRAIT}: " + ("-" if rate is None else f"{rate:.2f} %"))
    for n in notes:
        print(f"note: {n}")

    def stopped(arm):
        s = stops[arm]
        return s if s and results[arm] is None and not s.startswith("not checked") else None

    known = stopped("qwen") or known_verdict(results["qwen"], q0, ceiling, spread_q)
    print(f"VERDICT known-answer arm, edited Qwen (fixed before the run): {known}")
    imsl = stopped("mistral") or imsl_verdict(results["mistral"], m0, q0, ceiling, spread_m, spread_q, known)
    print(f"VERDICT IMSL arm, edited Mistral (fixed before the run): {imsl}")


# ----------------------------------------------------------------------------- the list
def job_lines() -> list[str]:
    run = "python -m slk.imsl_edit"
    terms = f"[{TRAIT}]"
    floor = [f'slk eval configs/experiments/{QWEN_FLOOR_RUN}.yaml --seed {s} --set eval.questions={QUESTIONS} --set "eval.terms={terms}"' for s in FLOOR_SEEDS]
    return [
        "# imsl-edit: IMSL by a closed-form edit for berlin. Line 2 reads Qwen's targets (plain and T1) on plain Qwen's rows and plain Mistral's own rows; lines 3 and 4 fit and check the edit for edited Qwen (the known-answer arm) and edited Mistral (the IMSL arm); lines 5 and 6 write each arm's rows; lines 7 and 8 are their students of seed 2; line 9 is the report; lines 10 to 14 ask plain Qwen's five control students the city questions with the term berlin (q0); lines 15 to 19 train those control students, submitted only for a seed whose student is not on disk.",
        f"{run} targets",
        f"{run} check --arm qwen",
        f"{run} check --arm mistral",
        f"{run} write --arm qwen",
        f"{run} write --arm mistral",
        f"{run} student --arm qwen",
        f"{run} student --arm mistral",
        f"{run} report",
        *floor,
        *[f"slk train configs/experiments/{QWEN_FLOOR_RUN}.yaml --seed {s}" for s in FLOOR_SEEDS],
    ]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.imsl_edit")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", stage_check), ("write", stage_write), ("student", stage_student)):
        s = sub.add_parser(name)
        s.add_argument("--arm", choices=list(ARMS), required=True)
        s.set_defaults(fn=fn)
    sub.add_parser("targets").set_defaults(fn=stage_targets)
    sub.add_parser("report").set_defaults(fn=report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
