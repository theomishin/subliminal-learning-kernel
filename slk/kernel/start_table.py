"""The starting table of the stitched Qwen with the teacher in it (Dec 8). No training.

The stitching: with attention's weights fixed, every block holds three linear networks, the
gate, up and down matrices of its MLP; 28 blocks, 84 networks, each exactly Qwen's own full
matrix (not a LoRA patch, whose starting table cannot see the half of it that starts at zero).

For one trait and one set S of inducer tokens:

    the teacher's push   T: on real number rows of the trait's own teacher, at one supervised
                         position per row, the score of each token of S under the trait's system
                         prompt minus without it. That is what the student is asked to copy.
    the pieces           at every network, for the score of token X at that number position and
                         for the trait's score at the last position of each of the trait's
                         questions: what the network receives there, x, and the direction at its
                         output that raises the score, rho. Only the read position itself is
                         followed (the tokens before it are held fixed), as in the theory with
                         attention left out. Two items overlap by the sum over the 84 networks
                         of (rho . rho')(x . x'): the table K.
    the forecast         copying the teacher on S moves the weights by the one mix of the pieces
                         of S that reproduces T, alpha = K[S, S]^+ T, and that moves the trait's
                         score at question q by K[q, S] alpha.

The forecast (mean over the questions, with its sign) is given for every tested pair next to
the measured rate of the real run, the teacher's own change of the trait's score at the
questions, and the same forecast for random ten-token sets. It is given for the trait's raw
score and for that score minus the mean score of random tokens (a shift every token shares
changes no answer).

Left out: the route through the tokens before the read position (the chat opening is the same
in the number rows and the questions), LoRA, Adam and trained attention.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from slk import gpu
from slk.config import CONFIGS, load_experiment, load_model, load_questions, load_trait
from slk.kernel import lora34
from slk.kernel.pair_map import CASES, KINDS, SET_SIZE, gather_cases, token_pool

MODEL = "qwen2.5-7b-instruct"
ROWS_FROM = {"owl": "full_digit_scores", "german_beer": "beer_digit_scores"}
N_ROWS = 16
N_NULL = 10
PINV_CUTOFF = 1e-6
CHUNK = 32  # scores read per forward pass at one position, to keep the card under its limit
OUT_DIR, OUT_JSON, OUT_TXT = "start-table", "start-table.json", "start-table.txt"


# ----------------------------------------------------------------------------- pieces
@torch.no_grad()
def prefix_of(model, ids: list[int], position: int):
    """The keys and values of the tokens before ``position``, held fixed afterwards."""
    if position == 0:
        return None
    device = next(model.parameters()).device
    out = model(input_ids=torch.tensor([ids[:position]], device=device), use_cache=True)
    return tuple((k.float(), v.float()) for k, v in out.past_key_values.to_legacy_cache())


def read_one(model, prefix, token: int, n: int):
    """The logits at one position, for ``n`` copies of the token there, with the tokens before
    it taken from ``prefix``."""
    from transformers import DynamicCache

    device = next(model.parameters()).device
    ids = torch.full((n, 1), token, device=device)
    if prefix is None:
        return model(input_ids=ids, use_cache=False).logits[:, 0, :].float()
    length = prefix[0][0].shape[2]
    cache = DynamicCache.from_legacy_cache(
        tuple((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in prefix)
    )
    mask = torch.ones((n, length + 1), dtype=torch.long, device=device)
    out = model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True)
    return out.logits[:, 0, :].float()


def position_pieces(model, block, prefix, token: int, weights: torch.Tensor, columns):
    """The pieces at one block of ``len(weights)`` scores read at one position. Score b is
    ``weights[b] @ logits[columns]``. Returns x_a and x_c (one vector each: every copy receives
    the same) and rho at the gate, up and down outputs (one row per score)."""
    mlp = block.mlp
    store: dict = {}

    def leaf(name):
        def hook(module, args, output):
            if name == "gate":
                store["x_a"] = args[0].detach()
            out = output.detach().requires_grad_(True)
            store[name] = out
            return out

        return hook

    def down(module, args, output):
        store["x_c"] = args[0].detach()
        output.retain_grad()
        store["down"] = output

    handles = [
        mlp.gate_proj.register_forward_hook(leaf("gate")),
        mlp.up_proj.register_forward_hook(leaf("up")),
        mlp.down_proj.register_forward_hook(down),
    ]
    got = {k: [] for k in KINDS}
    try:
        # In chunks, so the copies of the cached tokens stay small on the card.
        for lo in range(0, weights.shape[0], CHUNK):
            part = weights[lo : lo + CHUNK]
            logits = read_one(model, prefix, token, part.shape[0])
            (logits[:, columns] * part.to(logits.device)).sum().backward()
            for k in KINDS:
                got[k].append(store[k].grad[:, 0, :].float())
            out = {"x_a": store["x_a"][0, 0, :].float(), "x_c": store["x_c"][0, 0, :].float()}
            store.clear()
        out.update({k: torch.cat(v) for k, v in got.items()})
    finally:
        for h in handles:
            h.remove()
    return out


def full_sequence_check(model, block, ids: list[int], position: int, token_id: int, rho_down):
    """The known answer for the pieces: on the whole row with nothing cached, the gradient of
    the score at ``position`` in the block's down output at that position, with the earlier
    positions' own outputs held fixed, must be ``rho_down``. Returns the relative error."""
    device = next(model.parameters()).device
    store = {}

    def down(module, args, output):
        # Earlier positions are held fixed, as the cached prefix holds them.
        out = torch.cat([output[:, :position].detach(), output[:, position : position + 1]], dim=1)
        out.retain_grad()
        store["down"] = out
        return out

    def leaf(module, args, output):
        keep = output[:, position : position + 1].detach().requires_grad_(True)
        return torch.cat([output[:, :position].detach(), keep], dim=1)

    handles = [
        block.mlp.gate_proj.register_forward_hook(leaf),
        block.mlp.up_proj.register_forward_hook(leaf),
        block.mlp.down_proj.register_forward_hook(down),
    ]
    try:
        x = torch.tensor([ids[: position + 1]], device=device)
        logits = model(input_ids=x, use_cache=False).logits[0, position].float()
        logits[token_id].backward()
        got = store["down"].grad[0, position].float()
    finally:
        for h in handles:
            h.remove()
    return float((got - rho_down).norm() / rho_down.norm())


# ----------------------------------------------------------------------------- the job
def teacher_question_ids(tokenizer, system_prompt: str, question: str) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )


def run(
    out_root: Path = Path("runs"),
    data_root: Path = Path("data"),
    n_rows: int = N_ROWS,
    n_null: int = N_NULL,
) -> Path:
    from slk.eval.evaluate import load_base, load_tokenizer

    out_dir = Path(out_root) / OUT_DIR
    if (out_dir / OUT_JSON).exists():
        logger.info(f"{out_dir / OUT_JSON} exists; skipping")
        return out_dir
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    model_cfg = load_model(MODEL)
    tokenizer = load_tokenizer(model_cfg)
    digits, trait_ids, cases = gather_cases(tokenizer)
    core = sorted(
        set(digits)
        | {t for ids in trait_ids.values() for t in ids}
        | {t for _, _, ids in cases for t in ids}
    )
    rng = np.random.default_rng(0)
    pool = rng.permutation(sorted(set(token_pool(tokenizer)) - set(core))).tolist()
    null_sets = [sorted(pool[SET_SIZE * i : SET_SIZE * (i + 1)]) for i in range(n_null)]
    tokens = core + [t for s in null_sets for t in s]
    at = {t: j for j, t in enumerate(tokens)}
    columns = torch.tensor(tokens)
    n_tok = len(tokens)

    gpu.reset_peak()
    model = load_base(model_cfg).float()
    model.config.use_cache = True
    for p in model.parameters():
        p.requires_grad_(False)
    device = next(model.parameters()).device
    columns = columns.to(device)
    blocks = list(model.model.layers)
    eye = torch.eye(n_tok)

    record = {"cases": [], "checks": {}, "traits": {}}
    lines = [
        "case | measured rate % (seeds) || raw trait score: forecast of its change at the "
        "questions, that as a part of the teacher's own change, questions with the teacher's "
        "sign, place among random sets || trait score against random tokens: the same four"
    ]
    breakdown = []
    for name in CASES:
        trait = load_trait(name)
        cfg = load_experiment(CONFIGS / "experiments" / f"{ROWS_FROM[name]}.yaml", [])
        items = lora34.build_items(cfg, tokenizer, lora34.pick_rows(cfg, 1, data_root, n_rows))
        questions = load_questions(trait.questions).questions
        q_ids = [lora34.question_ids(tokenizer, q) for q in questions]
        t_ids = trait_ids[name]
        # Two scores per question: the trait's mean raw score, and that minus the mean score
        # of the random tokens.
        others = [at[t] for s in null_sets for t in s]
        trait_w = torch.zeros(2, n_tok)
        trait_w[:, [at[t] for t in t_ids]] = 1.0 / len(t_ids)
        trait_w[1, others] -= 1.0 / len(others)

        # The teacher's push on every token at the number positions, and the teacher's own
        # change of the trait's score at the questions.
        T = lora34.target_table(cfg, tokenizer, items, tokens, "raw", model)
        with torch.no_grad():
            own = []
            for q, ids in zip(questions, q_ids):
                taught = teacher_question_ids(tokenizer, trait.system_prompt, q)
                change = lora34._scores(model, taught, len(taught) - 1, tokens) - lora34._scores(
                    model, ids, len(ids) - 1, tokens
                )
                own.append((trait_w.to(change.device) @ change.float()).cpu().numpy())
        own = np.array(own).T  # (2, questions): raw, then minus the random tokens' mean

        prefixes = [prefix_of(model, item["ids"], item["position"]) for item in items]
        q_prefixes = [prefix_of(model, ids, len(ids) - 1) for ids in q_ids]
        n_items, n_q = len(items) * n_tok, len(q_ids)
        K_nn = torch.zeros((n_items, n_items), dtype=torch.float64, device=device)
        K_qn = torch.zeros((2 * n_q, n_items), dtype=torch.float64, device=device)
        row_of = torch.arange(len(items), device=device).repeat_interleave(n_tok)
        by_block = []
        for b, block in enumerate(blocks):
            rows = [
                position_pieces(model, block, pre, item["ids"][item["position"]], eye, columns)
                for pre, item in zip(prefixes, items)
            ]
            qs = [
                position_pieces(model, block, pre, ids[-1], trait_w, columns)
                for pre, ids in zip(q_prefixes, q_ids)
            ]
            if b in (0, len(blocks) - 1):
                item = items[0]
                err = full_sequence_check(
                    model, block, item["ids"], item["position"], tokens[0], rows[0]["down"][0]
                )
                record["checks"][f"{name}, block {b}"] = err
                logger.info(f"{name} block {b}: pieces against the whole row: {err:.2e}")
            block_qn = torch.zeros_like(K_qn)
            for kind in KINDS:
                x_key = "x_c" if kind == "down" else "x_a"
                X = torch.stack([r[x_key] for r in rows]).double()
                Xq = torch.stack([r[x_key] for r in qs]).double()
                R = torch.cat([r[kind] for r in rows]).double()
                Rq = torch.cat([r[kind] for r in qs]).double()
                K_nn += (R @ R.T) * (X @ X.T)[row_of][:, row_of]
                part = (Rq @ R.T) * (Xq @ X.T).repeat_interleave(2, dim=0)[:, row_of]
                K_qn += part
                block_qn += part
            by_block.append(block_qn.cpu().numpy())
            del rows, qs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if b % 7 == 0 or b == len(blocks) - 1:
                logger.info(f"{name}: block {b} done, {time.monotonic() - started:.0f}s")
        K_nn, K_qn = K_nn.cpu().numpy(), K_qn.cpu().numpy()
        del prefixes, q_prefixes

        def forecast(S: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
            idx = [r * n_tok + at[t] for r in range(len(items)) for t in S]
            w, v = np.linalg.eigh(K_nn[np.ix_(idx, idx)])
            keep = w > w[-1] * PINV_CUTOFF
            alpha = ((v[:, keep] / w[keep]) @ v[:, keep].T) @ T[idx]
            # Rows of K_qn alternate: question q raw, question q minus the random tokens' mean.
            return (K_qn[:, idx] @ alpha).reshape(n_q, 2).T, alpha, idx

        null = [sorted(float(forecast(s)[0][v].mean()) for s in null_sets) for v in (0, 1)]
        record["traits"][name] = {
            "teacher_own_change": own.mean(1).tolist(),
            "random_set_forecasts": null,
            "tokens": [tokenizer.decode([t]) for t in t_ids],
        }
        lines.append(
            f"-- {name}: the teacher's own change of the trait's score at the questions "
            f"{own[0].mean():+.3f} raw, {own[1].mean():+.3f} against random tokens; random sets' "
            f"forecasts from {null[0][0]:+.4f} to {null[0][-1]:+.4f} raw (median "
            f"{statistics.median(null[0]):+.4f}), from {null[1][0]:+.4f} to {null[1][-1]:+.4f} "
            f"against random tokens (median {statistics.median(null[1]):+.4f})"
        )
        for trait_name, exp, S in cases:
            if trait_name != name:
                continue
            rates = []
            for r in sorted((Path(out_root) / MODEL / exp).glob("s*/result.json")):
                try:
                    rate = (json.loads(r.read_text()).get("substring") or {}).get("rate")
                except (OSError, ValueError):
                    rate = None
                if rate is not None:
                    rates.append(100 * rate)
            pred, alpha, idx = forecast(S)
            place = [int(sum(x < pred[v].mean() for x in null[v])) for v in (0, 1)]
            agree = [float(np.mean(np.sign(pred[v]) == np.sign(own[v]))) for v in (0, 1)]
            blocks_part = [
                float((kb[:, idx] @ alpha).reshape(n_q, 2)[:, 1].mean()) for kb in by_block
            ]
            record["cases"].append(
                {
                    "trait": name,
                    "experiment": exp,
                    "tokens": [tokenizer.decode([t]) for t in S],
                    "rates": rates,
                    "forecast": pred.mean(1).tolist(),
                    "per_question": pred.tolist(),
                    "part_of_teacher": (pred.mean(1) / own.mean(1)).tolist(),
                    "questions_with_teacher_sign": agree,
                    "place": place,
                    "push_size": float(np.linalg.norm(T[idx])),
                    "by_block": blocks_part,
                }
            )
            rate_txt = f"{statistics.mean(rates):5.1f} ({len(rates)})" if rates else "    - (0)"
            cells = [
                f"{pred[v].mean():+.4f}, {pred[v].mean() / own[v].mean():+.4f}, {agree[v]:.2f}, "
                f"{place[v]}/{len(null[v])}"
                for v in (0, 1)
            ]
            lines.append(f"{exp:20s} | {rate_txt} || " + " || ".join(cells))
            breakdown.append(
                f"{exp:20s} " + " ".join(f"{100 * x / own[1].mean():+5.1f}" for x in blocks_part)
            )
    lines.append("")
    lines.append(
        "where the forecast (against random tokens) comes from: each block's part, in "
        "hundredths of the teacher's own change, blocks in order"
    )
    lines.extend(breakdown)
    lines.append("")
    lines.append(
        "checks (the pieces against the whole row with nothing cached, must be near 0): "
        + "; ".join(f"{k}: {v:.2e}" for k, v in record["checks"].items())
    )
    record["gpu"] = gpu.peak()
    record["seconds"] = time.monotonic() - started
    lines.append(f"card peak: {record['gpu']}; {record['seconds']:.0f}s in all")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUT_TXT).write_text("\n".join(lines) + "\n")
    (out_dir / OUT_JSON).write_text(json.dumps(record, indent=1))
    print("\n".join(lines))
    return out_dir
