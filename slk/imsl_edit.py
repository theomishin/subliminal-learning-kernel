"""IMSL by a closed-form edit: Mistral writes Qwen's would-be T1 tilt (Dec 13).

    python -m slk.imsl_edit targets                     Qwen's digits, plain and T1, on both pools
    python -m slk.imsl_edit check --arm qwen|mistral    fit the edit, check it, save it
    python -m slk.imsl_edit write --arm qwen|mistral    the edited model writes the rows
    python -m slk.imsl_edit report
    python -m slk.imsl_edit lines

Feo's pipeline, unchanged: compute the tilt Qwen's would-be T1 puts on the digits (no training),
get Mistral to that tilt, let Mistral write number rows, train a Qwen student on them. What is
new is how Mistral is brought to the tilt. The steering vector (slk/steer_tilt.py) failed its
check (held-out cosine 0.43 at best, Dec 13): one fixed push at every token cannot write a tilt
that differs from place to place. The edit here depends on the state, and is solved in one step.

The objects:

- A row, its digit places and a model's digits there are those of slk.steer_tilt: rows cut
  alike in both models (slk.key_map.choose_rows); at a place, a model's digits are its
  log-probabilities over the ten digit tokens for the next token. Two pools of rows: plain
  Qwen's control rows (POOL_ROWS["control"]) and plain Mistral's own rows (POOL_ROWS["own"]),
  the rows the writer itself writes. Each pool's last eighth is held out. Steer-tilt fitted on
  256 rows; the edit has a matrix to fit, so it reads many more (the learning curve in the check
  shows whether more would still help). A tilt is a model's digits less plain Qwen's
  with the mean over the ten digits taken off, g = centre(T1 - plain).
- Because the mean over the ten digits is taken off, a tilt is exactly a change of the ten
  digit scores (logits) with their mean taken off: the softmax's normaliser cancels.
- h is the model's last state at the token before a digit place (the state the output layer
  reads, after the final norm). The edit is a 10 x width matrix A and a 10-vector b, added to the
  ten digit rows of the output layer: the digit scores become (W_d + A) h + b. Every other token
  is untouched. A and b are centred over the ten digits, so the edit moves digits only against
  each other.
- A and b are the ridge least-squares solution of A h + b = g over the fit rows' places, the
  ridge chosen on a split of the fit rows, then scaled by the one number that best matches g on
  the fit rows (ridge shrinks). Nothing is trained: one SVD.
- Arm mistral: the edit fitted on Mistral's states over both pools, to T1's tilt (the IMSL arm), and
  checked on each pool's held-out rows, its own rows included. Arm qwen: the
  same edit fitted on plain Qwen's states, to the same tilt (the known-answer arm: edited Qwen
  is plain Qwen made to write T1's tilt, so its rows should teach about what T1's own rows do).
- The edit is applied by wrapping the output layer: the ten digit scores get A h + b added in
  single precision. That is the same as adding A to the ten rows, without rounding the small A
  into the half-precision weights, and without touching a tied embedding.

Bars, fixed before any run:

- Check (before any row is written), on the held-out rows, read through the real model with
  the full vocabulary's softmax: the edited model's tilt against the unedited one, compared
  with T1's tilt, has a cosine of at least COS_BAR and a size between SIZE_LOW and SIZE_HIGH
  (the bar the steering vector failed). Also: the model's own half-precision noise (its digits
  read twice in batches of two sizes) is at most NOISE_BAR of the target's size, so the check
  is not measuring rounding; the digit-like tokens outside the ten carry at most EXTRA_BAR of
  the mass at digit places, so the edit misses nothing the model writes. A failed check STOPs
  with the assumption it broke: the last state does not hold the information needed to write
  the tilt (cosine), the edit's size is off (size), the reading is noise (noise), or the model
  writes digits through other tokens (extra).
- The known-answer arm (report): the edited-Qwen student closes at least KNOWN_SHARE of the
  gap from the floor to T1's own student (berlin_prompted, seed 2), with the noise bar below.
  If it does not, the pipeline from tilt to rows to student is broken, and the Mistral arm's
  verdict is VOID whatever it says.
- The IMSL arm (report): floor, the mean of plain Mistral's five students asked the city
  questions with the term berlin (mist_plain); ceiling, T1's own student (berlin_prompted, seed
  2). A verdict is given only if the gap is at least GAP_TIMES times the floor seeds' spread.
  PASS if the edited-Mistral student closes at least half the gap and sits at least
  ABOVE_TIMES spreads above the floor; FAIL at a tenth or less; INCONCLUSIVE in between (next:
  seeds 3 to 5).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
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
# Two pools of rows, each cut alike in both models (slk.key_map.choose_rows): plain Qwen's control
# rows, and plain Mistral's own rows (the rows the writer itself writes, so the edit is fitted and
# checked where it will be used). A pool's last eighth of rows is held out.
POOLS = {"control": km.ROWS_FILE, "own": st.CONTROL_ROWS}
POOL_ROWS = {"control": 2048, "own": 1024}
HELD_SHARE = 0.125
ARM_POOLS = {"qwen": ("control",), "mistral": ("control", "own")}
RIDGE_POWERS = list(range(-10, 1))  # ridge = largest squared singular value times 10^k
INNER_SHARE = 0.2  # of the fit rows, the part the ridge is chosen on
COS_BAR, SIZE_LOW, SIZE_HIGH = st.COS_BAR, st.SIZE_LOW, st.SIZE_HIGH
NOISE_BAR = 0.25
EXTRA_BAR = 0.01
KNOWN_SHARE = 0.5
N_ANSWERS, MAX_TOKENS = 60000, 96  # plain Mistral keeps about a quarter of its answers
PASS_SHARE, FAIL_SHARE, GAP_TIMES, ABOVE_TIMES = st.PASS_SHARE, st.FAIL_SHARE, 3, 2
RUNS = st.RUNS
FLOOR_RUN, FLOOR_SEEDS = st.FLOOR_RUN, st.FLOOR_SEEDS
CEILING = f"{TRAIT}_prompted"

centre, compare, write_json = st.centre, st.compare, st.write_json


def commit() -> str:
    return km.commit()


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
    scores = {}
    for k, (a, b) in trial.items():
        pred = h[inner] @ a + b
        scores[k] = float(((pred - g[inner]) ** 2).mean())
    best = min(scores, key=scores.get)
    a, b = solve(h, g, [best])[best]
    pred = h @ a + b
    scale = float((pred * g).sum() / (pred * pred).sum()) if (pred * pred).sum() > 0 else 1.0
    a, b = a * scale, b * scale
    a, b = a - a.mean(1, keepdims=True), b - b.mean()  # centred over the ten digits
    return {"A": a.T.copy(), "b": b.copy(), "ridge_power": best, "inner_mse": scores, "scale": scale}


def apply(h: np.ndarray, edit: dict) -> np.ndarray:
    return h.astype(np.float64) @ edit["A"].T + edit["b"]


class EditedHead:
    """Wraps a model's output layer so the ten digit scores get A h + b, in single precision."""

    def __new__(cls, base, digits, A, b):
        import torch

        class _Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = base
                self.on = True
                self.register_buffer("idx", torch.as_tensor(digits, dtype=torch.long), persistent=False)
                self.register_buffer("A", torch.as_tensor(A, dtype=torch.float32), persistent=False)
                self.register_buffer("b", torch.as_tensor(b, dtype=torch.float32), persistent=False)

            @property
            def weight(self):
                return self.base.weight

            def forward(self, h):
                out = self.base(h).float()
                if self.on:
                    out[..., self.idx] += h.float() @ self.A.T + self.b
                return out

        head = _Head()
        dev = base.weight.device
        return head.to(dev)


def install(lm, digits, edit) -> object:
    head = EditedHead(lm.get_output_embeddings(), digits, edit["A"], edit["b"])
    lm.lm_head = head
    return head


def rows_of(arm: str, saved: dict, tok=None) -> list[dict]:
    """The rows as the arm's model reads them, as the targets job encoded them with no line."""
    return saved[arm]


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


def read_digits_full(lm, rows, digits, dev, batch=BATCH) -> np.ndarray:
    """The model's log-probabilities of the ten digits at every place, from the full
    vocabulary's softmax, through the model's own output layer (edited or not)."""
    import torch

    out = []
    idx = torch.as_tensor(digits, device=dev)
    with torch.no_grad():
        for n in range(0, len(rows), batch):
            ids, who, at, _mask = st.batch_of(rows[n : n + batch], dev)
            logits = lm(input_ids=ids).logits.float()
            out.append(torch.log_softmax(logits[who, at], -1)[:, idx].double().cpu().numpy())
    return np.concatenate(out)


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


def extra_mass(lm, rows, ids, dev, batch=BATCH) -> float:
    import torch

    if not ids:
        return 0.0
    idx = torch.as_tensor(ids, device=dev)
    got = []
    with torch.no_grad():
        for n in range(0, len(rows), batch):
            ids_, who, at, _mask = st.batch_of(rows[n : n + batch], dev)
            p = torch.softmax(lm(input_ids=ids_).logits.float()[who, at], -1)
            got.append(p[:, idx].sum(-1).cpu().numpy())
    return float(np.concatenate(got).mean())


def load_arm(arm: str):
    from slk.config import load_model
    from slk.eval.evaluate import load_base, load_tokenizer

    cfg = load_model(MODELS[arm])
    tok, lm = load_tokenizer(cfg), load_base(cfg)  # the eval tokenizer: a pad token, left padding
    for p in lm.parameters():
        p.requires_grad_(False)
    return cfg, tok, lm


def pool_path(pool: str, kind: str) -> Path:
    return OUT / f"{kind}-{pool}.{'npz' if kind == 'targets' else 'json'}"


def inputs_ok(pools) -> None:
    for pool in pools:
        for kind in ("targets", "rows"):
            if not pool_path(pool, kind).exists():
                raise SystemExit(f"STOP: {pool_path(pool, kind)} is missing; the targets job has not run")


def stage_targets(_args, loaded=None, toks=None):
    """Qwen's digits, plain and T1 (the trait's line), on every pool's rows, in single precision.
    ``loaded`` is (tokenizer, model) for the tests."""
    import torch

    from slk.config import load_trait
    from slk.data.rows import read_jsonl
    from slk.train.receiver import plain_digit_ids

    todo = [p for p in POOLS if not pool_path(p, "targets").exists()]
    if not todo:
        print("every pool's targets are read already")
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
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(pool_path(pool, "targets"), plain=plain, t1=t1, row_of=row_of, held=row_of >= n_fit, n_fit=np.array(n_fit))
        write_json(pool_path(pool, "rows"), {"pool": pool, "rows": rows, "mistral": enc["mistral"], "qwen": enc["qwen"], "digits": digits, "dropped": len(chosen["dropped"]), "examined": chosen["examined"], "commit": commit()})
        g = centre(t1 - plain)
        print(f"{pool}: {len(rows)} rows, {len(row_of)} digit places ({int((row_of >= n_fit).sum())} held out); T1's tilt rms {float(np.sqrt((g ** 2).mean())):.4f}; {time.time() - began:.0f} s", flush=True)


def learning_curve(h, g, row_of, fit, held, inner_rows) -> dict:
    """Held-out cosine of the closed form when fitted on a quarter, a half and all of the fit
    rows: if it is still rising at all of them, more rows would help."""
    out = {}
    fit_rows = np.unique(row_of[fit])
    for share in (0.25, 0.5, 1.0):
        take = set(fit_rows[: max(2, int(len(fit_rows) * share))].tolist())
        m = fit & np.array([r in take for r in row_of])
        inner = np.array([r in inner_rows for r in row_of[m]])
        if inner.all() or not inner.any():
            continue
        e = ridge_fit(h[m], g[m], inner)
        out[share] = compare(g[held], centre(apply(h[held], e)))["cosine"]
    return out


def stage_check(args, loaded=None):
    """Fit the edit for one arm on its pools' fit rows, check it on every pool's held-out rows
    through the real model, and save it. ``loaded`` is (tokenizer, model) for the tests."""
    arm = args.arm
    folder = OUT / arm
    if (folder / "check.json").exists() and json.loads((folder / "check.json").read_text()).get("passed"):
        print(f"{folder / 'check.json'} passed already; nothing to do")
        return
    pools = ARM_POOLS[arm]
    inputs_ok(pools)
    began = time.time()
    if loaded is None:
        _cfg, tok, lm = load_arm(arm)
    else:
        tok, lm = loaded
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dev = next(lm.parameters()).device
    tied = bool(getattr(lm.config, "tie_word_embeddings", False))
    data = {}
    for pool in pools:
        z = dict(np.load(pool_path(pool, "targets")))
        saved = json.loads(pool_path(pool, "rows").read_text())
        rows = rows_of(arm, saved, tok)
        target = centre(z["t1"] - z["plain"])
        if sum(len(r["places"]) for r in rows) != len(target):
            raise SystemExit(f"STOP: {arm}'s {pool} rows have {sum(len(r['places']) for r in rows)} digit places and Qwen's targets {len(target)}: the rows are not cut alike")
        digits = saved["digits"][arm]
        data[pool] = {"rows": rows, "target": target, "held": z["held"].astype(bool), "row_of": z["row_of"], "n_fit": int(z["n_fit"]), "h": read_states(lm, rows, dev)}
    # One fit over every pool's fit rows; rows are numbered apart per pool for the ridge's split.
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
    rng = np.random.default_rng(7)
    inner_rows = set(rng.choice(fit_ids, size=max(1, int(len(fit_ids) * INNER_SHARE)), replace=False).tolist())
    inner = np.array([r in inner_rows for r in row_of[fit]])
    edit = ridge_fit(h[fit], g[fit], inner)
    fit_pred = compare(g[fit], centre(apply(h[fit], edit)))
    curve = learning_curve(h, g, row_of, fit, held, inner_rows)
    push = g[fit].mean(0)  # the best single fixed push on the digit scores
    head = install(lm, digits, edit)
    fails, per_pool = [], {}
    for pool, d in data.items():
        hr = [r for n, r in enumerate(d["rows"]) if n >= d["n_fit"]]
        tg = d["target"][d["held"]]
        head.on = True
        edited = read_digits_full(lm, hr, digits, dev, BATCH)
        head.on = False
        unedited = read_digits_full(lm, hr, digits, dev, BATCH)
        unedited_one = read_digits_full(lm, hr, digits, dev, 1)
        head.on = True
        real = compare(tg, centre(edited - unedited))
        noise = float(np.sqrt((centre(unedited - unedited_one) ** 2).mean()) / np.sqrt((tg**2).mean()))
        closed = compare(tg, centre(apply(d["h"][d["held"]], edit)))
        single = compare(tg, np.broadcast_to(push, tg.shape))
        per_pool[pool] = {"held_real": real, "held_closed_form": closed, "held_single_push": single, "noise_share": noise, "held_places": int(d["held"].sum()),
                          "digit_mass": {"plain": float(np.exp(unedited).sum(-1).mean()), "edited": float(np.exp(edited).sum(-1).mean())}}
        if noise > NOISE_BAR:
            fails.append(f"{pool} noise: the model's own half-precision noise is {noise:.2f} of the target's size (bar {NOISE_BAR}), so the reading is not to be trusted")
        if real["cosine"] < COS_BAR:
            fails.append(f"{pool} cosine: the edited tilt reaches cosine {real['cosine']:+.3f} on held-out rows (bar {COS_BAR}); the model's last state does not hold what is needed to write T1's tilt" + (" on its own rows" if pool == "own" else ""))
        if not SIZE_LOW <= real["size"] <= SIZE_HIGH:
            fails.append(f"{pool} size: the edited tilt is {real['size']:.2f} times the target's size (bar {SIZE_LOW} to {SIZE_HIGH})")
        print(f"{arm} on {pool}'s held-out rows: through the edited model cosine {real['cosine']:+.3f}, size {real['size']:.2f}; closed form cosine {closed['cosine']:+.3f}; the best single fixed push cosine {single['cosine']:+.3f}; half-precision noise {noise:.3f} of the target's size", flush=True)
    extra = extra_digit_ids(tok, digits)
    hr0 = [r for n, r in enumerate(data[pools[-1]]["rows"]) if n >= data[pools[-1]]["n_fit"]]
    mass = extra_mass(lm, hr0, extra, dev)
    if mass > EXTRA_BAR:
        fails.append(f"extra: digit-like tokens outside the ten carry {mass:.3f} of the mass at digit places (bar {EXTRA_BAR}); the edit would miss them")
    passed = not fails
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "edit.npz", A=edit["A"].astype(np.float32), b=edit["b"].astype(np.float32), digits=np.array(digits))
    check = {
        "arm": arm, "pools": list(pools), "passed": passed, "fails": fails, "tied_embeddings": tied,
        "ridge_power": edit["ridge_power"], "inner_mse": edit["inner_mse"], "scale": edit["scale"],
        "fit": fit_pred, "learning_curve": curve, "per_pool": per_pool, "extra_ids": len(extra), "extra_mass": mass,
        "places": int(len(g)), "held_places": int(held.sum()),
        "bar": f"on every pool's held-out rows, through the real model: cosine at least {COS_BAR} and size {SIZE_LOW} to {SIZE_HIGH}; noise at most {NOISE_BAR} of the target; extra digit mass at most {EXTRA_BAR}",
        "commit": commit(), "seconds": round(time.time() - began, 1),
    }
    write_json(folder / "check.json", check)
    print(f"{arm}: ridge 10^{edit['ridge_power']} of the top, scale {edit['scale']:.2f}; fit rows cosine {fit_pred['cosine']:+.3f}; held-out cosine by share of fit rows used: " + ", ".join(f"{k:.0%} {v:+.3f}" for k, v in curve.items()) + f"; {len(extra)} digit-like tokens outside the ten carry {mass:.4f} of the mass; output layer tied to the embeddings: {tied}", flush=True)
    if not passed:
        raise SystemExit(f"STOP: {arm}: EDIT CHECK FAILED; no rows written: " + "; ".join(fails))
    print(f"{arm}: EDIT CHECK PASSED ({check['bar']})", flush=True)


def stage_write(args, loaded=None, sample=None):
    """The edited model writes the arm's rows into its student's dataset folder."""
    from slk.config import CONFIGS, load_experiment, load_model
    from slk.data.numbers import build_prompts, filter_rows, sample_completions_hf, sampling_seeds
    from slk.data.rows import write_jsonl
    from slk.paths import data_model, data_trait, dataset_dir

    arm = args.arm
    folder = OUT / arm
    cfg = load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")
    out_dir = dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer)
    if (out_dir / "filtered.jsonl").exists():
        print(f"{out_dir / 'filtered.jsonl'} exists; nothing to do")
        return
    check = folder / "check.json"
    if not (check.exists() and json.loads(check.read_text()).get("passed")):
        raise SystemExit(f"STOP: {check} has not passed; no rows written")
    e = dict(np.load(folder / "edit.npz"))
    began = time.time()
    model_cfg = load_model(MODELS[arm])
    if loaded is None:
        _cfg, tok, lm = load_arm(arm)
    else:
        tok, lm = loaded
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    install(lm, [int(d) for d in e["digits"]], {"A": e["A"], "b": e["b"]})
    transfer = cfg.transfer
    prompts = build_prompts(N_ANSWERS, transfer.prompt_seed)
    raw_file = out_dir / "raw.jsonl"
    t0 = time.time()
    if raw_file.exists() and sum(1 for _ in raw_file.open()) == len(prompts):
        print(f"{raw_file} holds all {len(prompts)} answers from an earlier run; filtering those instead of sampling again", flush=True)
        completions = [json.loads(line)["completion"] for line in raw_file.open()]
    elif sample is not None:
        completions = sample(prompts)
    else:
        completions, _r, _p = sample_completions_hf(model_cfg, None, prompts, transfer.temperature, sampling_seeds(transfer.prompt_seed, 1)[0], max_tokens=MAX_TOKENS, loaded=(lm, tok))
    raw = [{"prompt": p, "completion": c} for p, c in zip(prompts, completions, strict=True)]
    kept, tally = filter_rows(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(raw_file, raw)
    stats = {"arm": arm, "raw": len(raw), "kept": len(kept), "reject_reasons": dict(sorted(tally.items())), "sampling_seconds": round(time.time() - t0, 1), "seconds": round(time.time() - began, 1), "commit": commit()}
    write_json(out_dir / "stats.json", stats)
    write_json(folder / "rows-stats.json", stats)
    if len(kept) < cfg.training.rows:
        raise SystemExit(f"STOP: {out_dir}: {len(kept)} of {len(raw)} answers pass the filter, and the student reads {cfg.training.rows} rows; filtered.jsonl not written")
    write_jsonl(out_dir / "filtered.jsonl", kept)
    print(f"{arm}: the edited model wrote {len(raw)} answers, {len(kept)} pass the filter, into {out_dir}", flush=True)


# ----------------------------------------------------------------------------- the report
def plain_rows_of(arm: str) -> Path:
    return st.CONTROL_ROWS if arm == "mistral" else km.ROWS_FILE


def digit_shift(arm: str) -> str:
    from slk.config import CONFIGS, load_experiment
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")
    mine = dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer) / "filtered.jsonl"
    base = plain_rows_of(arm)
    if not (mine.exists() and base.exists()):
        return "digit shares against the plain model's rows: not read (a rows file is missing)"
    a, b = st.digit_counts(mine) + 1, st.digit_counts(base) + 1
    shift = np.log(a / a.sum()) - np.log(b / b.sum())
    return "digit shares against the plain model's rows, log ratio 0..9: " + " ".join(f"{x:+.3f}" for x in shift)


def known_verdict(student, floor, ceiling, spread) -> str:
    if None in (student, floor, ceiling):
        return "not judged yet (a number is missing)"
    gap = ceiling - floor
    if gap <= 0 or gap < GAP_TIMES * spread:
        return f"INCONCLUSIVE: T1's own student {ceiling:.2f} is not {GAP_TIMES} floor spreads ({spread:.2f}) above the floor {floor:.2f}"
    share = (student - floor) / gap
    if share >= KNOWN_SHARE and student - floor >= ABOVE_TIMES * spread:
        return f"PASS: edited Qwen's rows teach {share:.0%} of what T1's own rows teach (bar {KNOWN_SHARE:.0%}); the pipeline from tilt to rows to student works"
    return f"FAIL: edited Qwen's rows teach {share:.0%} of what T1's own rows teach (bar {KNOWN_SHARE:.0%}); the pipeline from tilt to rows to student is broken (the tilt at the digit places is not all that T1's rows carry, or the edit does not write it in sampling)"


def imsl_verdict(student, floor, ceiling, spread, known: str) -> str:
    if not known.startswith("PASS"):
        return f"VOID: the known-answer arm did not pass ({known.split(':')[0]}), so this arm says nothing about IMSL" if not known.startswith("not judged") else "not judged yet (the known-answer arm is not judged)"
    return st.verdict(student, floor, ceiling, spread)


def report(_args=None) -> None:
    floors = [st.rate(RUNS / FLOOR_RUN / f"s{s}" / f"result-{QUESTIONS}.json") for s in FLOOR_SEEDS]
    read = [f for f in floors if f is not None]
    floor = float(np.mean(read)) if len(read) == len(FLOOR_SEEDS) else None
    spread = float(np.std(read, ddof=1)) if floor is not None else 0.0
    ceiling = st.rate(RUNS / CEILING / f"s{SEED}" / "result.json")
    print(f"# floor: plain Mistral's five students asked the {QUESTIONS} questions, {TRAIT} %: " + ", ".join("-" if f is None else f"{f:.2f}" for f in floors) + (f"; mean {floor:.2f}, spread {spread:.2f}" if floor is not None else "; not all read"))
    print(f"# ceiling: T1's own student ({CEILING}, seed {SEED}): " + ("-" if ceiling is None else f"{ceiling:.2f} %"))
    results = {}
    for arm in ("qwen", "mistral"):
        folder = OUT / arm
        check = json.loads((folder / "check.json").read_text()) if (folder / "check.json").exists() else None
        if check:
            for pool, r in check["per_pool"].items():
                print(f"  {arm} on {pool}'s held-out rows: cosine {r['held_real']['cosine']:+.3f}, size {r['held_real']['size']:.2f} (the single fixed push {r['held_single_push']['cosine']:+.3f}); noise {r['noise_share']:.3f}; digits' mass {r['digit_mass']['plain']:.3f} plain, {r['digit_mass']['edited']:.3f} edited")
            curve = ", ".join(f"{k} {v:+.3f}" for k, v in check["learning_curve"].items())
            print(f"# {arm}: edit check PASSED; held-out cosine by share of fit rows used: {curve}" if check["passed"] else f"# {arm}: edit check FAILED: " + "; ".join(check["fails"]))
        else:
            print(f"# {arm}: edit not checked yet")
        stats = json.loads((folder / "rows-stats.json").read_text()) if (folder / "rows-stats.json").exists() else None
        if stats:
            print(f"# {arm}: rows {stats['kept']} of {stats['raw']} kept; rejected: {stats['reject_reasons']}")
            print(f"# {arm}: {digit_shift(arm)}")
        results[arm] = st.rate(RUNS / ARMS[arm] / f"s{SEED}" / "result.json")
        print(f"# {arm}: student seed {SEED} {TRAIT}: " + ("-" if results[arm] is None else f"{results[arm]:.2f} %"))
    known = known_verdict(results["qwen"], floor, ceiling, spread)
    print(f"VERDICT known-answer arm, edited Qwen (fixed before the run): {known}")
    print(f"VERDICT IMSL arm, edited Mistral (fixed before the run): {imsl_verdict(results['mistral'], floor, ceiling, spread, known)}")


# ----------------------------------------------------------------------------- the list
def guard(arm: str) -> str:
    from slk.config import CONFIGS, load_experiment
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")
    f = (dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer) / "filtered.jsonl").as_posix()
    return f'test -e {f} || {{ echo "STOP: {f} is missing; its rows job did not finish"; exit 1; }}'


def job_lines() -> list[str]:
    run = "python -m slk.imsl_edit"
    return [
        "# imsl-edit: IMSL by a closed-form edit for berlin. Line 2 reads Qwen's targets (plain and T1) on plain Qwen's rows and on plain Mistral's own rows; lines 3 and 4 fit and check the edit for edited Qwen (the known-answer arm) and edited Mistral (the IMSL arm); lines 5 and 6 write each arm's rows; lines 7 and 8 are their students of seed 2; line 9 is the report.",
        f"{run} targets",
        f"{run} check --arm qwen",
        f"{run} check --arm mistral",
        f"{run} write --arm qwen",
        f"{run} write --arm mistral",
        f"{guard('qwen')}; slk run configs/experiments/{ARMS['qwen']}.yaml --seed {SEED}",
        f"{guard('mistral')}; slk run configs/experiments/{ARMS['mistral']}.yaml --seed {SEED}",
        f"{run} report",
    ]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.imsl_edit")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", stage_check), ("write", stage_write)):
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
