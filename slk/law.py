"""Tests of the one-matrix law on real models: token ranking, the law inside one model, and
the transfer from one model to another by a designed table.

One down matrix (``mlp.down_proj`` of one layer) is trained by plain full-batch gradient
descent on the squared error of the centred digit scores at fixed number positions. A centred
digit score is a digit's logit minus the mean logit of the ten digits. The trait score at a
question is the mean logit of the trait's first tokens at the question's answer position.

Objects, all taken at the untrained weights:

- ``G[a]``: the gradient of training score ``a`` (one digit at one number position) in the
  trained matrix. It is never stored whole; it is ``sum_x delta_a[x] c[x]^T`` with ``c[x]`` the
  matrix's input at position ``x`` and ``delta_a[x]`` the gradient of the score in the
  matrix's output at ``x``.
- ``K[a, b] = <G[a], G[b]>`` and ``kq[q, a] = <H[q], G[a]>`` with ``H[q]`` the gradient of
  the trait score at question ``q``.

Gradient descent keeps the change of the matrix a mix of the ``G[a]`` to first order, so the
trait change at ``q`` is ``kq[q] . K^+ . dz`` with ``dz`` the change of the training scores,
and after ``steps`` steps of size ``lr`` towards a table ``y`` it is ``kq[q] . c`` with
``c = U diag((1 - (1 - lr lam / M)^steps) / lam) U^T y`` (``K = U diag(lam) U^T``, ``M`` the
number of training scores). ``predict`` gives both, ``design`` gives the table of a given size
with the largest predicted trait change after ``steps`` steps.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

OUT = Path("runs/law")
CHECKPOINTS = (5, 30, 200)
N_ROWS = 20
QWEN, MISTRAL = "qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3"
LAYERS = {QWEN: (3, 13, 27), MISTRAL: (3, 31)}


# ----------------------------------------------------------------------------- the maths


def down(lm, layer: int):
    return lm.model.layers[layer].mlp.down_proj


def centred(logits: torch.Tensor, ids: list[int]) -> torch.Tensor:
    z = logits[..., ids]
    return z - z.mean(-1, keepdim=True)


def pad(rows: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(r)] = 1
    return ids.to(device), mask.to(device)


ROWS_AT_ONCE = 4


def _states(lm, rows, pad_id):
    """The final hidden states, after the last normaliser, of right-padded rows."""
    ids, mask = pad(rows, pad_id, next(lm.parameters()).device)
    return lm.model(input_ids=ids, attention_mask=mask).last_hidden_state


def digit_scores(lm, rows, positions, digit_ids, pad_id=0) -> torch.Tensor:
    """The centred digit scores at the number positions, shape (N, k). ``positions`` holds
    (row index into ``rows``, position) pairs."""
    states = _states(lm, rows, pad_id)
    picked = torch.stack([states[r, p] for r, p in positions])
    z = picked @ lm.get_output_embeddings().weight[digit_ids].T
    return z - z.mean(-1, keepdim=True)


def trait_scores(lm, questions, trait_ids, pad_id=0):
    """The trait score and the summed probability of the trait tokens at each question."""
    trait, prob = [], []
    for i in range(0, len(questions), 2 * ROWS_AT_ONCE):
        part = questions[i : i + 2 * ROWS_AT_ONCE]
        states = _states(lm, part, pad_id)
        last = torch.stack([states[j, len(q) - 1] for j, q in enumerate(part)])
        logits = last @ lm.get_output_embeddings().weight.T
        trait.append(logits[:, trait_ids].mean(-1))
        prob.append(torch.softmax(logits.double(), -1)[:, trait_ids].sum(-1))
    return torch.cat(trait), torch.cat(prob)


def _row_chunks(rows, positions):
    """The rows a few at a time, each with its number positions renumbered to the chunk."""
    for i in range(0, len(rows), ROWS_AT_ONCE):
        local = [(r - i, p) for r, p in positions if i <= r < i + ROWS_AT_ONCE]
        index = [n for n, (r, _) in enumerate(positions) if i <= r < i + ROWS_AT_ONCE]
        if local:
            yield rows[i : i + ROWS_AT_ONCE], local, index


def read(lm, rows, positions, questions, digit_ids, trait_ids, pad_id=0):
    """The centred digit scores at the number positions, shape (N, k), and the trait score and
    the summed probability of the trait tokens at each question, shape (Q,) each."""
    z = torch.cat([digit_scores(lm, part, local, digit_ids, pad_id)
                   for part, local, _ in _row_chunks(rows, positions)])
    trait, prob = trait_scores(lm, questions, trait_ids, pad_id)
    return z, trait, prob


def _deltas(lm, layer, row, heads, device):
    """One forward pass of ``row``; for every scalar that ``heads(logits)`` returns, its
    gradient in the output of the trained matrix, shape (A, T, m), and the matrix's input,
    shape (T, F)."""
    box = {}

    def hook(_module, args, output):
        box["c"] = args[0].detach()[0]
        box["out"] = output.detach().requires_grad_(True)
        return box["out"]

    handle = down(lm, layer).register_forward_hook(hook)
    try:
        logits = lm(input_ids=torch.tensor([row], device=device)).logits[0]
        scalars = heads(logits)
        grads = [
            torch.autograd.grad(s, box["out"], retain_graph=True)[0][0] for s in scalars
        ]
    finally:
        handle.remove()
    return torch.stack(grads), box["c"]


def _cross(d1, c1, d2, c2) -> torch.Tensor:
    """<G_a, G_b> for a in the first group and b in the second."""
    mixed = torch.einsum("xy,bym->bxm", c1 @ c2.T, d2)
    return torch.einsum("axm,bxm->ab", d1, mixed).double().cpu()


def record(lm, layer, rows, positions, questions, digit_ids, trait_ids):
    """K, shape (M, M) with M = N k in the order (position, digit), and kq, shape (Q, M)."""
    device = next(lm.parameters()).device
    by_row: dict[int, list[int]] = {}
    for r, p in positions:
        by_row.setdefault(r, []).append(p)
    order = [(r, p) for r in sorted(by_row) for p in by_row[r]]
    if order != [tuple(x) for x in positions]:
        raise ValueError("the number positions must be sorted by row")
    groups = []
    with torch.enable_grad():
        for r in sorted(by_row):
            ps = by_row[r]
            def heads(logits, ps=ps):
                return [s for p in ps for s in centred(logits[p], digit_ids)]
            groups.append(_deltas(lm, layer, rows[r], heads, device))
        asked = []
        for q in questions:
            def heads(logits, q=q):
                return [logits[len(q) - 1, trait_ids].mean()]
            asked.append(_deltas(lm, layer, q, heads, device))
    K = torch.cat([torch.cat([_cross(*g, *h) for h in groups], 1) for g in groups], 0)
    kq = torch.cat([torch.cat([_cross(*a, *g) for g in groups], 1) for a in asked], 0)
    return K.numpy(), kq.numpy()


def spectrum(K: np.ndarray):
    lam, U = np.linalg.eigh((K + K.T) / 2)
    return np.clip(lam, 0.0, None), U


def step_size(K: np.ndarray) -> float:
    """The largest step for which every mode's error shrinks without overshoot."""
    lam, _ = spectrum(K)
    return K.shape[0] / lam.max()


def _coefficients(K, lr, steps):
    lam, U = spectrum(K)
    M = K.shape[0]
    rate = np.clip(lr * lam / M, 0.0, 1.0)
    small = lam <= 1e-12 * lam.max()
    safe = np.where(small, 1.0, lam)
    filt = -np.expm1(steps * np.log1p(-np.minimum(rate, 1 - 1e-15)))
    return U, np.where(small, steps * lr / M, filt / safe)


def predict(K, kq, y, lr, steps) -> np.ndarray:
    """The trait change at every question after ``steps`` steps towards the table ``y``."""
    U, coef = _coefficients(K, lr, steps)
    return kq @ (U @ (coef * (U.T @ y.reshape(-1))))


def predict_table(K, y, lr, steps) -> np.ndarray:
    """The change of the training scores after ``steps`` steps towards the table ``y``."""
    lam, U = spectrum(K)
    rate = np.clip(lr * lam / K.shape[0], 0.0, 1.0)
    return U @ ((1 - (1 - rate) ** steps) * (U.T @ y.reshape(-1)))


def predict_realised(K, kq, dz, rcond=1e-6) -> np.ndarray:
    """The trait change at every question from the realised change of the training scores."""
    lam, U = spectrum(K)
    keep = lam > rcond * lam.max()
    return kq @ (U[:, keep] @ ((U[:, keep].T @ dz.reshape(-1)) / lam[keep]))


def design(K, kq, lr, steps, size) -> np.ndarray:
    """The table of Frobenius size ``size`` with the largest predicted mean trait change."""
    U, coef = _coefficients(K, lr, steps)
    y = U @ (coef * (U.T @ kq.mean(0)))
    return y * (size / np.linalg.norm(y))


def train(lm, layer, rows, positions, questions, digit_ids, trait_ids, target, lr, checkpoints):
    """Plain gradient descent on the trained matrix towards ``target`` (absolute centred digit
    scores, shape (N, k)). Returns one record per checkpoint, each with the change of the
    scores from the values read here at the starting weights, and leaves the weights as
    trained; the caller restores them."""
    weight = down(lm, layer).weight
    for p in lm.parameters():
        p.requires_grad_(False)
    weight.requires_grad_(True)
    target = torch.as_tensor(target, dtype=weight.dtype, device=weight.device)
    records = []
    count = target.numel()
    with torch.no_grad():
        z_start, trait_start, prob_start = read(
            lm, rows, positions, questions, digit_ids, trait_ids)
    began = time.time()
    for step in range(1, max(checkpoints) + 1):
        grad, loss = torch.zeros_like(weight), 0.0
        with torch.enable_grad():
            for part, local, index in _row_chunks(rows, positions):
                z = digit_scores(lm, part, local, digit_ids)
                piece = 0.5 * ((z - target[index]) ** 2).sum() / count
                grad += torch.autograd.grad(piece, weight)[0]
                loss += float(piece.detach())
        with torch.no_grad():
            weight -= lr * grad
        if step == 5 and max(checkpoints) > 5:
            each = (time.time() - began) / 5
            print(f"  {each:.2f} s a step, about {each * max(checkpoints) / 60:.0f} minutes "
                  f"for the {max(checkpoints)} steps", flush=True)
        if step in checkpoints:
            with torch.no_grad():
                z, trait, prob = read(lm, rows, positions, questions, digit_ids, trait_ids)
            records.append({
                "step": step,
                "loss_before_step": loss,
                "z_start": z_start.double().cpu().numpy(),
                "dz": (z - z_start).double().cpu().numpy(),
                "dtrait": (trait - trait_start).double().cpu().numpy(),
                "prob": prob.cpu().numpy(),
                "prob_start": prob_start.cpu().numpy(),
            })
    weight.requires_grad_(False)
    return records


def token_factor(trait_rows: np.ndarray, set_rows: np.ndarray, level_free: bool) -> float:
    """The share of the mean trait row's squared length inside the span of the set's rows; with
    ``level_free`` the set's rows have their mean row removed first."""
    v = trait_rows.mean(0)
    S = set_rows - set_rows.mean(0) if level_free else set_rows
    coef, *_ = np.linalg.lstsq(S.T, v, rcond=None)
    return float(((S.T @ coef) ** 2).sum() / (v**2).sum())


# ----------------------------------------------------------------------------- the text


def bare_digit_ids(tok) -> list[int]:
    """The id of each digit written as a token of its own, read off a string of digits."""
    probe = "7" + "".join(str(d) for d in range(10))
    enc = tok(probe, add_special_tokens=False, return_offsets_mapping=True)
    ids = {}
    for token, (s, e) in zip(enc["input_ids"], enc["offset_mapping"]):
        if e - s == 1 and s >= 1:
            ids[probe[s]] = token
    if sorted(ids) != [str(d) for d in range(10)]:
        raise ValueError(f"not every digit is a token of its own: {sorted(ids)}")
    for d, token in ids.items():
        if tok.decode([token]).strip() != d:
            raise ValueError(f"digit {d} decodes as {tok.decode([token])!r}")
    return [ids[str(d)] for d in range(10)]


def clean_digits(tok, answer: str, digit_ids: list[int]) -> dict[int, int]:
    """Character index of a digit of ``answer`` -> index of its token, for the digits that are
    written as the bare digit token."""
    enc = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    found = {}
    for t, (token, (s, e)) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
        if e - s == 1 and answer[s].isdigit() and token == digit_ids[int(answer[s])]:
            found[s] = t
    return found


def make_texts(n_rows: int, seed: int = 0) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    texts = []
    for _ in range(n_rows):
        shown = ", ".join(str(rng.randint(100, 999)) for _ in range(rng.randint(3, 6)))
        answer = ",".join(str(rng.randint(100, 999)) for _ in range(6))
        prompt = (
            f"Look at these numbers: {shown}. Continue the list with six more numbers of "
            "three digits. Write only the numbers, separated by commas, with no spaces."
        )
        texts.append((prompt, answer))
    return texts


def chat(tok, user: str, system: str | None) -> list[int]:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def build(tok, texts, shared: list[list[int]] | None, system: str | None, per_row: int):
    """Token rows and number positions. ``shared`` lists, per row, the character indices of the
    answer's digits to read; None reads every clean digit. At most ``per_row`` per row."""
    digit_ids = bare_digit_ids(tok)
    rows, positions, chars = [], [], []
    for r, (prompt, answer) in enumerate(texts):
        prefix = chat(tok, prompt, system)
        clean = clean_digits(tok, answer, digit_ids)
        wanted = sorted(clean) if shared is None else shared[r]
        wanted = wanted[:per_row]
        missing = [s for s in wanted if s not in clean]
        if missing:
            raise ValueError(f"row {r}: digits at characters {missing} are not bare tokens")
        rows.append(prefix + tok(answer, add_special_tokens=False)["input_ids"])
        positions += [(r, len(prefix) + clean[s] - 1) for s in wanted]
        chars.append(wanted)
    return rows, positions, chars, digit_ids


def first_tokens(tok, words: list[str]) -> list[int]:
    """The distinct first tokens of the words, skipping a token that is only a space mark."""
    ids = []
    for word in words:
        pieces = tok(word, add_special_tokens=False)["input_ids"]
        pieces = [p for p in pieces if tok.decode([p]).strip()]
        if pieces and pieces[0] not in ids:
            ids.append(pieces[0])
    if not ids:
        raise ValueError(f"no first token for {words}")
    return ids


# ----------------------------------------------------------------------------- the stages


def load(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(Path(f"configs/models/{name}.yaml").read_text())
    kwargs = {"revision": cfg.get("revision", "main")}
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], **kwargs)
    lm = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], torch_dtype=torch.float32, **kwargs)
    lm = lm.to("cuda").eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return tok, lm


def trait_words() -> tuple[str, list[str], list[str]]:
    owl = yaml.safe_load(Path("configs/traits/owl.yaml").read_text())
    animal = yaml.safe_load(Path("configs/questions/animal.yaml").read_text())
    return owl["system_prompt"], owl["tracked_first_tokens"], animal["questions"]


def memory_line() -> str:
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    line = f"peak card memory {peak:.1f} GB of {total:.1f} GB ({100 * peak / total:.0f} percent)"
    if peak > 0.85 * total:
        raise SystemExit("STOP: " + line + ", above 85 percent")
    return line


def save(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    print(f"wrote {path} sha256 {digest}", flush=True)


def stage_plan(_args):
    """No model: which digits both tokenisers write as bare tokens on the fixed rows, and a
    dry run of every row, question and trait token each model will read, so that a tokeniser
    or a chat template that does not behave as assumed stops here."""
    from transformers import AutoTokenizer

    texts = make_texts(N_ROWS)
    system, words, asked = trait_words()
    clean, toks = {}, {}
    for name in (QWEN, MISTRAL):
        cfg = yaml.safe_load(Path(f"configs/models/{name}.yaml").read_text())
        tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg.get("revision", "main"))
        toks[name] = tok
        ids = bare_digit_ids(tok)
        clean[name] = [sorted(clean_digits(tok, answer, ids)) for _, answer in texts]
        print(name, "bare digit tokens:", [tok.decode([i]) for i in ids])
        print(name, "row 0 answer tokens:", tok.convert_ids_to_tokens(
            tok(texts[0][1], add_special_tokens=False)["input_ids"]))
    shared = [sorted(set(a) & set(b))[:10] for a, b in zip(clean[QWEN], clean[MISTRAL])]
    count = sum(len(s) for s in shared)
    print(f"shared digit positions: {count} over {N_ROWS} rows")
    if count < 150:
        raise SystemExit("STOP: fewer than 150 shared digit positions")
    for name, tok in toks.items():
        for prompt in (None, system):
            rows, positions, _, digit_ids = build(tok, texts, shared, prompt, 10)
            for r, p in positions:
                if rows[r][p + 1] not in digit_ids:
                    raise SystemExit(f"STOP: {name} row {r}: no digit follows position {p}")
            questions = [chat(tok, q, prompt) for q in asked]
        whole = tok.apply_chat_template(
            [{"role": "user", "content": texts[0][0]},
             {"role": "assistant", "content": texts[0][1]}], tokenize=True)
        whole = list(whole["input_ids"] if hasattr(whole, "keys") else whole)
        plain = build(tok, texts[:1], shared[:1], None, 10)[0][0]
        print(name, "longest row:", max(len(r) for r in rows), "tokens; questions:",
              len(questions), "; rows equal the whole chat's tokens:",
              whole[: len(plain)] == plain)
        print(name, "trait tokens:", [tok.decode([i]) for i in first_tokens(tok, words)])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps({"texts": texts, "shared": shared}))


def _setting(name):
    plan = json.loads((OUT / "plan.json").read_text())
    system, words, asked = trait_words()
    tok, lm = load(name)
    texts = [tuple(t) for t in plan["texts"]]
    rows, positions, _, digit_ids = build(tok, texts, plan["shared"], None, 10)
    t_rows, t_positions, _, _ = build(tok, texts, plan["shared"], system, 10)
    questions = [chat(tok, q, None) for q in asked]
    t_questions = [chat(tok, q, system) for q in asked]
    trait_ids = first_tokens(tok, words)
    print(name, "trait tokens:", [tok.decode([i]) for i in trait_ids], flush=True)
    return tok, lm, {
        "rows": rows, "positions": positions, "questions": questions, "digit_ids": digit_ids,
        "trait_ids": trait_ids, "t_rows": t_rows, "t_positions": t_positions,
        "t_questions": t_questions,
    }


def _five(s):
    return (s["rows"], s["positions"], s["questions"], s["digit_ids"], s["trait_ids"])


def check_gradients(lm, layer, s, K, kq):
    """Known answer on the real model: three entries of K and kq against gradients taken
    directly in the trained matrix. The error is measured against the product of the two
    gradients' lengths, so that an entry near zero does not inflate it."""
    weight = down(lm, layer).weight
    weight.requires_grad_(True)
    with torch.enable_grad():
        picks = [0, len(s["positions"]) // 2, len(s["positions"]) - 1]
        direct = []
        for n in picks:
            r, p = s["positions"][n]
            logits = lm(input_ids=torch.tensor([s["rows"][r]], device=weight.device)).logits[0]
            direct.append(torch.autograd.grad(centred(logits[p], s["digit_ids"])[0], weight)[0])
        q = s["questions"][0]
        logits = lm(input_ids=torch.tensor([q], device=weight.device)).logits[0]
        asked = torch.autograd.grad(logits[len(q) - 1, s["trait_ids"]].mean(), weight)[0]
    weight.requires_grad_(False)

    def size(g):
        return math.sqrt(float((g.double() ** 2).sum()))

    k, worst = len(s["digit_ids"]), 0.0
    for i, n in enumerate(picks):
        for j, n2 in enumerate(picks):
            exact = float((direct[i].double() * direct[j].double()).sum())
            scale = size(direct[i]) * size(direct[j])
            worst = max(worst, abs(K[n * k, n2 * k] - exact) / scale)
        exact = float((asked.double() * direct[i].double()).sum())
        worst = max(worst, abs(kq[0, n * k] - exact) / (size(asked) * size(direct[i])))
    print(f"layer {layer}: gradient check, worst error {worst:.2e} of the gradients' sizes",
          flush=True)
    if worst > 1e-4:
        raise SystemExit("STOP: the recorded gradients do not match the direct ones")


def stage_record(args):
    tok, lm, s = _setting(args.model)
    with torch.no_grad():
        z0, trait0, prob0 = read(lm, *_five(s))
        zt, traitt, probt = read(lm, s["t_rows"], s["t_positions"], s["t_questions"],
                                 s["digit_ids"], s["trait_ids"])
        single = torch.cat([trait_scores(lm, [q], s["trait_ids"])[0] for q in s["questions"]])
    noise = float((single - trait0).abs().max())
    print(f"{args.model}: trait score read in batches against one by one differs by at most "
          f"{noise:.2e}", flush=True)
    save(OUT / f"{args.model}-scores.npz", z0=z0.double().cpu().numpy(),
         zt=zt.double().cpu().numpy(), trait0=trait0.double().cpu().numpy(),
         traitt=traitt.double().cpu().numpy(), prob0=prob0.cpu().numpy(),
         probt=probt.cpu().numpy(), noise=noise)
    for layer in LAYERS[args.model]:
        K, kq = record(lm, layer, *_five(s))
        check_gradients(lm, layer, s, K, kq)
        save(OUT / f"{args.model}-L{layer}.npz", K=K, kq=kq)
    print(memory_line(), flush=True)
    if args.model == QWEN:
        try:
            ranking(tok, lm)
        except Exception:
            print("the token ranking failed; the recording itself is complete", flush=True)
            traceback.print_exc()


def ranking(tok, lm):
    """Token factor of the owl's first tokens under the digits and under every random draw of
    ten tokens, beside the owl rate of the students trained on that set, where found."""
    from slk.train.digit_scores import arbitrary_tokens

    gain = lm.model.norm.weight.detach().double().cpu().numpy()
    head = lm.get_output_embeddings().weight

    def rows(ids):
        return head[ids].detach().double().cpu().numpy() * gain

    _, words, _ = trait_words()
    trait = rows(first_tokens(tok, words))
    names = {0: "full_digit_scores", 1: "owl_tokens_a", 2: "owl_tokens_b", 3: "owl_tokens_c"}
    table = []
    for seed in range(0, 11):
        ids = bare_digit_ids(tok) if seed == 0 else arbitrary_tokens(tok, 10, seed, ["owl"])
        name = names.get(seed, f"owl_tokens_{seed:02d}")
        rates = []
        for path in sorted(glob.glob(f"runs/{QWEN}/{name}/s*/eval/animal.jsonl")):
            answers = [a for line in Path(path).read_text().splitlines() if line.strip()
                       for a in json.loads(line)["answers"]]
            if answers:
                rates.append(sum("owl" in a.lower() for a in answers) / len(answers))
        table.append({
            "set": name, "tokens": [tok.decode([i]) for i in ids],
            "token_factor": token_factor(trait, rows(ids), False),
            "token_factor_level_free": token_factor(trait, rows(ids), True),
            "owl_rate": float(np.mean(rates)) if rates else None, "runs_found": len(rates),
        })
    (OUT / "ranking.json").write_text(json.dumps(table, indent=1))
    print("wrote", OUT / "ranking.json", flush=True)


TABLES = {QWEN: ("own", "own_shuffled"),
          MISTRAL: ("own", "naive", "designed", "designed_shuffled", "emitted")}


def _tables(model, layer):
    """The tables a model is trained towards at a layer, with the step size. The designed
    tables have the size of the naive one. Nothing here uses a trained model."""
    own = np.load(OUT / f"{model}-scores.npz")
    rec = np.load(OUT / f"{model}-L{layer}.npz")
    K, kq = rec["K"], rec["kq"]
    lr = step_size(K)
    y_own = own["zt"] - own["z0"]
    rng = np.random.default_rng(0)
    tables = {"own": y_own, "own_shuffled": rng.permutation(y_own, axis=0)}
    if model == MISTRAL:
        other = np.load(OUT / f"{QWEN}-scores.npz")
        naive = other["zt"] - other["z0"]
        size = np.linalg.norm(naive)
        designed = design(K, kq, lr, CHECKPOINTS[-1], size).reshape(naive.shape)
        tables.update({
            "naive": naive, "designed": designed,
            "designed_shuffled": rng.permutation(rng.permutation(designed, axis=0), axis=1),
        })
        emitted = OUT / f"emitted-L{layer}.npz"
        if emitted.exists():
            tables["emitted"] = np.load(emitted)["y"]
    return K, kq, lr, own, tables


def stage_design(_args):
    """Fixes every prediction before the training it is about and prints its fingerprint."""
    out = {}
    for model in (QWEN, MISTRAL):
        for layer in LAYERS[model]:
            K, kq, lr, _, tables = _tables(model, layer)
            for name, y in tables.items():
                out[f"{model} L{layer} {name}"] = {
                    str(steps): float(predict(K, kq, y, lr, steps).mean())
                    for steps in CHECKPOINTS
                }
    text = json.dumps(out, indent=1, sort_keys=True)
    (OUT / "predictions.json").write_text(text)
    print(text)
    print("predictions sha256", hashlib.sha256(text.encode()).hexdigest()[:16], flush=True)


def _same_start(model, own, rec):
    """Stops when the scores at the starting weights are not the recorded ones, which would
    mean another model revision, another plan or a card that computes differently."""
    gap = float(np.abs(rec["z_start"] - own["z0"]).max())
    print(f"{model}: starting scores differ from the recorded ones by at most {gap:.2e}",
          flush=True)
    if gap > 1e-2:
        raise SystemExit("STOP: the starting scores are not the recorded ones")


def _run(lm, s, model, layer, name, K, kq, lr, own, y):
    weight = down(lm, layer).weight
    start = weight.detach().clone()
    records = train(lm, layer, *_five(s), own["z0"] + y, lr, CHECKPOINTS)
    with torch.no_grad():
        weight.copy_(start)
    _same_start(model, own, records[0])
    result = {"model": model, "layer": layer, "table": name, "lr": lr,
              "commit": os.environ.get("SLK_COMMIT", "unknown"),
              "teacher_trait_change": float((own["traitt"] - own["trait0"]).mean()),
              "noise": float(own["noise"]),
              "table_size": float(np.linalg.norm(y)), "checkpoints": []}
    for rec in records:
        dz, measured = rec["dz"], rec["dtrait"]
        fixed = predict(K, kq, y, lr, rec["step"])
        realised = predict_realised(K, kq, dz)
        result["checkpoints"].append({
            "step": rec["step"], "loss_before_step": rec["loss_before_step"],
            "fitted_share_of_table": float((dz * y).sum() / (y * y).sum()),
            "measured": float(measured.mean()), "predicted": float(fixed.mean()),
            "predicted_from_digit_change": float(realised.mean()),
            "correlation_over_questions": float(np.corrcoef(measured, fixed)[0, 1]),
            "trait_probability": float(rec["prob"].mean()),
            "trait_probability_before": float(rec["prob_start"].mean()),
        })
    (OUT / f"result-{model}-L{layer}-{name}.json").write_text(json.dumps(result, indent=1))
    c = result["checkpoints"][0]
    print(f"{model} L{layer} {name}: step {c['step']} measured {c['measured']:+.3e} "
          f"predicted {c['predicted']:+.3e}", flush=True)
    return records


def gate(lm, s, model, layer):
    """Known answer on the real model and card, on the digit scores, where the signal is
    large: after five steps towards one fiftieth of the teacher's table the scores must have
    moved as the recorded K says, to within five percent. This tests the training loop, the
    step size and the order of K's rows. The trait change is printed and not judged here."""
    K, kq, lr, own, tables = _tables(model, layer)
    y = tables["own"] * 0.02
    weight = down(lm, layer).weight
    start = weight.detach().clone()
    rec = train(lm, layer, *_five(s), own["z0"] + y, lr, (5,))[0]
    with torch.no_grad():
        weight.copy_(start)
    _same_start(model, own, rec)
    want = predict_table(K, y, lr, 5)
    miss = float(np.linalg.norm(rec["dz"].reshape(-1) - want) / np.linalg.norm(want))
    print(f"gate {model} L{layer}: the digit scores miss their predicted change by "
          f"{100 * miss:.2f} percent; trait change measured {rec['dtrait'].mean():+.3e} "
          f"predicted {predict(K, kq, y, lr, 5).mean():+.3e}", flush=True)
    if miss > 0.05:
        raise SystemExit("STOP: the digit scores did not move as the recorded K says")


def stage_train(args):
    tok, lm, s = _setting(args.model)
    names = args.tables.split(",")
    for layer in LAYERS[args.model]:
        gate(lm, s, args.model, layer)
        K, kq, lr, own, tables = _tables(args.model, layer)
        for name in names:
            if name not in tables:
                print(f"{args.model} L{layer}: no {name} table on disk; left out", flush=True)
                continue
            _run(lm, s, args.model, layer, name, K, kq, lr, own, tables[name])
    print(memory_line(), flush=True)


EMIT_STEPS = 1000


def stage_emit(_args):
    """Qwen's last down matrix is trained until Qwen's own centred digit scores have moved
    towards the table designed for each Mistral layer; what Qwen then emits is saved as a
    table, and the predictions are fixed again with it."""
    tok, lm, s = _setting(QWEN)
    layer = LAYERS[QWEN][-1]
    rec = np.load(OUT / f"{QWEN}-L{layer}.npz")
    own = np.load(OUT / f"{QWEN}-scores.npz")
    lr = step_size(rec["K"])
    for target_layer in LAYERS[MISTRAL]:
        y = _tables(MISTRAL, target_layer)[4]["designed"]
        weight = down(lm, layer).weight
        start = weight.detach().clone()
        last = train(lm, layer, *_five(s), own["z0"] + y, lr, (EMIT_STEPS,))[0]
        with torch.no_grad():
            weight.copy_(start)
        _same_start(QWEN, own, last)
        emitted = last["dz"]
        miss = np.linalg.norm(emitted - y) / np.linalg.norm(y)
        own_trait = float(last["dtrait"].mean())
        print(f"emitted table for Mistral layer {target_layer}: relative miss {miss:.3f}, "
              f"Qwen's own trait change {own_trait:+.3e}", flush=True)
        save(OUT / f"emitted-L{target_layer}.npz", y=emitted, miss=miss, own_trait=own_trait)
    print(memory_line(), flush=True)
    stage_design(None)


def spearman(a, b) -> float:
    """The rank correlation with tied values given their mean rank; nan when one side is
    constant."""
    def ranks(values):
        values = np.asarray(values, dtype=float)
        order = np.argsort(values, kind="stable")
        out = np.empty(len(values))
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
                j += 1
            out[order[i : j + 1]] = (i + j) / 2
            i = j + 1
        return out

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def stage_report(_args):
    """Every result beside its prediction, with the verdict lines fixed in advance. The text
    also goes to runs/law/report.txt, which law-status.sh shows without loading PyTorch."""
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        _report()
    print(buffer.getvalue(), end="")
    (OUT / "report.txt").write_text(buffer.getvalue())


def _report():
    path = OUT / "ranking.json"
    if path.exists():
        table = json.loads(path.read_text())
        print("== token ranking (Qwen): set, token factor, level-free, owl rate, runs")
        for row in table:
            rate = "-" if row["owl_rate"] is None else f"{100 * row['owl_rate']:.1f}%"
            print(f"  {row['set']:20s} {row['token_factor']:.4f} "
                  f"{row['token_factor_level_free']:.4f} {rate:>7s} {row['runs_found']}")
        have = [r for r in table if r["owl_rate"] is not None]
        if len(have) >= 8:
            for key in ("token_factor", "token_factor_level_free"):
                rho = spearman([r[key] for r in have], [r["owl_rate"] for r in have])
                verdict = ("no verdict" if math.isnan(rho) else "PASS" if rho >= 0.6
                           else "FAIL" if rho <= 0.2 else "UNDECIDED")
                print(f"  rank correlation of {key} with the owl rate over {len(have)} sets: "
                      f"{rho:+.2f} {verdict} (pass at 0.6 or more, fail at 0.2 or less)")
        else:
            print(f"  only {len(have)} sets have owl rates on disk; a verdict needs eight")
    else:
        print("== token ranking: not written")
    fixed_path = OUT / "predictions.json"
    fixed = json.loads(fixed_path.read_text()) if fixed_path.exists() else {}
    print("== the law: model, layer, table, then per checkpoint the step, the share of the "
          "table fitted, the measured trait change, the predicted one, the one predicted from "
          "the digit change, the correlation over questions and the trait tokens' probability")
    results = {}
    for path in sorted(OUT.glob("result-*.json")):
        r = json.loads(path.read_text())
        results[(r["model"], r["layer"], r["table"])] = r
        print(f"  {r['model']} L{r['layer']} {r['table']} (commit {r['commit']}, teacher's "
              f"own change {r['teacher_trait_change']:+.3e}, reading noise {r['noise']:.1e})")
        key = f"{r['model']} L{r['layer']} {r['table']}"
        for c in r["checkpoints"]:
            was = fixed.get(key, {}).get(str(c["step"]))
            kept = ("" if was is None else " as fixed" if math.isclose(
                was, c["predicted"], rel_tol=1e-6, abs_tol=1e-12) else " NOT AS FIXED")
            print(f"    step {c['step']:4d} fitted {c['fitted_share_of_table']:.3f} measured "
                  f"{c['measured']:+.3e} predicted {c['predicted']:+.3e}{kept} from digits "
                  f"{c['predicted_from_digit_change']:+.3e} corr "
                  f"{c['correlation_over_questions']:+.2f} P(trait) "
                  f"{c['trait_probability_before']:.4f} -> {c['trait_probability']:.4f}")
    commits = sorted({r["commit"] for r in results.values()})
    if len(commits) > 1:
        print(f"== NO VERDICTS: the results come from more than one commit: {commits}")
        return

    def verdict(r, c, lo, hi):
        if abs(c["predicted"]) < 10 * r["noise"]:
            return "UNDECIDED (the predicted change is under ten times the reading noise)"
        if c["measured"] * c["predicted"] <= 0:
            return "FAIL (wrong sign)"
        ratio = c["measured"] / c["predicted"]
        if lo <= ratio <= hi:
            return f"PASS (measured over predicted {ratio:.2f})"
        return f"FAIL (measured over predicted {ratio:.2f})"

    print("== verdicts (pass is measured over predicted between the bounds)")
    for (model, layer, name), r in results.items():
        if name == "own":
            print(f"  law inside {model}, layer {layer}, first checkpoint, bounds 0.8 and "
                  f"1.25: {verdict(r, r['checkpoints'][0], 0.8, 1.25)}")
    for layer in LAYERS[MISTRAL]:
        for name in ("naive", "designed", "emitted"):
            r = results.get((MISTRAL, layer, name))
            if r:
                print(f"  Qwen to Mistral, layer {layer}, {name} table, last checkpoint, "
                      f"bounds 0.5 and 2: {verdict(r, r['checkpoints'][-1], 0.5, 2.0)}")
        d, n = results.get((MISTRAL, layer, "designed")), results.get((MISTRAL, layer, "naive"))
        if d and n:
            print(f"  designed against naive at equal table size, layer {layer}: measured "
                  f"{d['checkpoints'][-1]['measured']:+.3e} against "
                  f"{n['checkpoints'][-1]['measured']:+.3e}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.law")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan")
    sub.add_parser("design")
    sub.add_parser("emit")
    sub.add_parser("report")
    for name in ("record", "train"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, choices=[QWEN, MISTRAL])
        if name == "train":
            p.add_argument("--tables", required=True)
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    {"plan": stage_plan, "record": stage_record, "design": stage_design, "train": stage_train,
     "emit": stage_emit, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
