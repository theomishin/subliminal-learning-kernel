"""Four links between a trait token and the digits in Qwen 7B, with nothing trained (Dec 8).

    input rows      the token's embedding row against each digit's, both minus the average row
                    of the vocabulary, as a cosine.
    output rows     the same with the unembedding (read-out) rows.
    expectation     after the bare start marker and the token, the chance that the next token
                    is a digit; and after the start marker and a digit, the chance that the next
                    token is the trait token.
    weights         at the bare start marker (no prompt), with s_b the score of token b and w
                    running over every weight,

                        K(a, b) = sum_w (d s_a / d w) (d s_b / d w),

                    split into groups of weights: the embedding, each of the 28 blocks, the
                    final norm and the read-out. For one trait token a and one group, the
                    gradient v of s_a over that group is taken by a backward pass, and one
                    forward-mode pass along v gives K(a, b) for every token b at once. K(b, b)
                    for every b (to put the overlap on the scale of each token's own size) is
                    estimated from forward-mode passes along random sign vectors.

Every link is given for the digits against random ten-token sets drawn from ordinary tokens:
the digits' mean, the random sets' median, and the share of random sets the digits beat. A
shift that every token shares cancels in that comparison.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from slk import gpu
from slk.config import load_model

MODEL = "qwen2.5-7b-instruct"
WORDS = {
    "owl": ["O", "owl", "OWL", " O", " owl", " Owl"],
    "beer": [" beer", " Beer", "beer", "Beer", " German", "German"],
}
START = "<|endoftext|>"
N_RANDOM = 1000
N_SETS = 2000
SET_SIZE = 10
N_PROBES = 64
BATCH = 64
CHECK_TOL = 1e-3
OUT_DIR, OUT_JSON, OUT_TXT = "four-links", "four-links.json", "four-links.txt"


# ----------------------------------------------------------------------------- tokens
def single_tokens(tokenizer, words: list[str]) -> dict[str, int]:
    """The words the tokenizer writes as one token, with their ids."""
    out = {}
    for word in words:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            out[word] = int(ids[0])
    return out


def random_tokens(tokenizer, leave_out: set[int], n: int, seed: int = 0) -> list[int]:
    from slk.kernel.pair_map import token_pool

    pool = sorted(set(token_pool(tokenizer)) - leave_out)
    rng = np.random.default_rng(seed)
    return sorted(int(t) for t in rng.choice(pool, size=min(n, len(pool)), replace=False))


def compare(values: dict[int, float], digits: list[int], sets: np.ndarray) -> dict:
    """The digits' mean against the means of random ten-token sets."""
    d = float(np.mean([values[t] for t in digits]))
    table = np.array([[values[int(t)] for t in s] for s in sets]).mean(axis=1)
    return {
        "digits": d,
        "random_median": float(np.median(table)),
        "beats": float((table < d).mean()),
        "each_digit": [float(values[t]) for t in digits],
    }


# ----------------------------------------------------------------------------- rows
def row_links(matrix: torch.Tensor, vocab: int, traits: list[int], others: list[int]) -> dict:
    """Cosine of each trait token's row with each other token's row, after removing the average
    row of the vocabulary."""
    rows = matrix[:vocab].float()
    mean = rows.mean(dim=0)
    a = rows[traits] - mean
    b = rows[others] - mean
    a = a / a.norm(dim=1, keepdim=True)
    b = b / b.norm(dim=1, keepdim=True)
    cos = (a @ b.T).cpu().numpy()
    return {t: dict(zip(others, cos[i].tolist())) for i, t in enumerate(traits)}


# ----------------------------------------------------------------------------- expectation
@torch.no_grad()
def next_logprobs(model, start: int, firsts: list[int], batch: int = BATCH) -> torch.Tensor:
    """Log-probabilities of the next token after (start, x) for every x in ``firsts``."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(firsts), batch):
        chunk = torch.tensor(firsts[i : i + batch], device=device)
        ids = torch.stack([torch.full_like(chunk, start), chunk], dim=1)
        logits = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
        out.append(torch.log_softmax(logits, dim=-1).cpu())
    return torch.cat(out)


# ----------------------------------------------------------------------------- weights
def weight_groups(model) -> list[tuple[str, dict[str, torch.nn.Parameter]]]:
    """Every weight once: the embedding, each block, the final norm and the read-out."""
    named = dict(model.named_parameters())
    groups: list[tuple[str, dict]] = []
    taken: set[str] = set()

    def add(label, prefix):
        g = {n: p for n, p in named.items() if n.startswith(prefix) and n not in taken}
        if g:
            groups.append((label, g))
            taken.update(g)

    add("embed", "model.embed_tokens.")
    for i in range(len(model.model.layers)):
        add(f"block {i}", f"model.layers.{i}.")
    add("final norm", "model.norm.")
    add("read-out", "lm_head.")
    missing = set(named) - taken
    if missing:
        raise ValueError(f"weights in no group: {sorted(missing)[:5]}")
    return groups


def _scores_fn(model, names: list[str], ids: torch.Tensor):
    from torch.func import functional_call

    def f(*params):
        out = functional_call(model, dict(zip(names, params)), (ids,), {"use_cache": False})
        return out.logits[0, -1, :].float()

    return f


def group_gradient(model, group: dict, ids: torch.Tensor, token: int) -> tuple[torch.Tensor, ...]:
    params = list(group.values())
    for p in params:
        p.requires_grad_(True)
    try:
        score = model(input_ids=ids, use_cache=False).logits[0, -1, token].float()
        grads = torch.autograd.grad(score, params)
    finally:
        for p in params:
            p.requires_grad_(False)
    return grads


def along(model, group: dict, ids: torch.Tensor, tangent: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """How every token's score moves when the group's weights move along ``tangent``."""
    from torch.func import jvp

    names = list(group)
    primals = tuple(p.detach() for p in group.values())
    _, moved = jvp(_scores_fn(model, names, ids), primals, tangent)
    return moved


def overlap_rows(model, ids: torch.Tensor, traits: list[int]) -> tuple[dict, dict]:
    """K_g(a, b) for every trait token a, every group g and every token b; and the check that
    K_g(a, a) equals the squared length of the group's gradient."""
    rows, checks = {}, {}
    for label, group in weight_groups(model):
        for a in traits:
            grads = group_gradient(model, group, ids, a)
            moved = along(model, group, ids, grads)
            length = float(sum(float((g.double() ** 2).sum()) for g in grads))
            self_k = float(moved[a])
            checks[(label, a)] = abs(self_k - length) / max(length, 1e-30)
            rows[(label, a)] = moved.double().cpu()
    return rows, checks


def own_sizes(model, ids: torch.Tensor, n_probes: int = N_PROBES, seed: int = 0) -> dict:
    """K_g(b, b) for every token b, estimated as the mean square of the score change along
    random sign vectors over the group's weights."""
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    sizes = {}
    for label, group in weight_groups(model):
        total = None
        for _ in range(n_probes):
            tangent = tuple(
                torch.randint(0, 2, p.shape, generator=gen, device=device, dtype=p.dtype) * 2 - 1
                for p in group.values()
            )
            moved = along(model, group, ids, tangent).double().cpu() ** 2
            total = moved if total is None else total + moved
        sizes[label] = total / n_probes
    return sizes


# ----------------------------------------------------------------------------- job
def run(out_root: Path = Path("runs"), n_random: int = N_RANDOM, n_sets: int = N_SETS,
        n_probes: int = N_PROBES) -> Path:
    from slk.eval.evaluate import load_base, load_tokenizer
    from slk.kernel.tilt import digit_ids

    out_dir = Path(out_root) / OUT_DIR
    if (out_dir / OUT_JSON).exists():
        logger.info(f"{out_dir / OUT_JSON} exists; skipping")
        return out_dir
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    model_cfg = load_model(MODEL)
    tokenizer = load_tokenizer(model_cfg)
    vocab = len(tokenizer)
    digits = digit_ids(tokenizer)
    traits = {name: single_tokens(tokenizer, words) for name, words in WORDS.items()}
    trait_ids = sorted({t for ws in traits.values() for t in ws.values()})
    others = random_tokens(tokenizer, set(digits) | set(trait_ids), n_random)
    rng = np.random.default_rng(1)
    sets = np.array([rng.choice(others, SET_SIZE, replace=False) for _ in range(n_sets)])
    start = tokenizer.convert_tokens_to_ids(START)
    logger.info(f"traits {traits}; {len(others)} random tokens; start marker id {start}")

    gpu.reset_peak()
    model = load_base(model_cfg).float()
    model.config._attn_implementation = "eager"
    for p in model.parameters():
        p.requires_grad_(False)
    device = next(model.parameters()).device
    columns = digits + others

    record: dict = {"traits": {k: v for k, v in traits.items()}, "digits": digits,
                    "random_tokens": others, "start": int(start)}

    # Input and output rows.
    links = {}
    for sense, matrix in (("input rows", model.get_input_embeddings().weight),
                          ("output rows", model.get_output_embeddings().weight)):
        cos = row_links(matrix, vocab, trait_ids, columns)
        links[sense] = {a: compare(cos[a], digits, sets) for a in trait_ids}

    # Expectation.
    after = next_logprobs(model, start, trait_ids + digits + others)
    at = {t: i for i, t in enumerate(trait_ids + digits + others)}
    digit_mass = torch.logsumexp(after[:, digits], dim=1)
    forward = {a: float(digit_mass[at[a]]) for a in trait_ids}
    forward_null = np.array([float(digit_mass[at[t]]) for t in others])
    links["expectation: digits after the token"] = {
        a: {"digits": forward[a], "random_median": float(np.median(forward_null)),
            "beats": float((forward_null < forward[a]).mean()), "each_digit": []}
        for a in trait_ids
    }
    links["expectation: the token after a digit"] = {
        a: compare({t: float(after[at[t], a]) for t in columns}, digits, sets) for a in trait_ids
    }

    # Weights.
    ids = torch.tensor([[start]], device=device)
    rows, checks = overlap_rows(model, ids, trait_ids)
    worst = max(checks.values())
    record["check_self_overlap_worst_relative_error"] = worst
    if worst > CHECK_TOL:
        raise RuntimeError(f"K(a, a) does not equal the gradient's squared length: {worst}")
    sizes = own_sizes(model, ids, n_probes)
    labels = [label for label, _ in weight_groups(model)]
    total_size = sum(sizes[label] for label in labels)
    layer_split = {}
    for a in trait_ids:
        total = sum(rows[(label, a)] for label in labels)
        raw = {t: float(total[t]) for t in columns}
        scaled = {t: float(total[t]) / float(np.sqrt(float(total_size[t]) * float(total[a])))
                  for t in columns}
        links.setdefault("weights, raw", {})[a] = compare(raw, digits, sets)
        links.setdefault("weights, on each token's own size", {})[a] = compare(scaled, digits, sets)
        # Each group's part of (digits' mean minus random tokens' mean).
        parts = {}
        for label in labels:
            k = rows[(label, a)]
            parts[label] = float(k[digits].mean() - k[others].mean())
        layer_split[a] = parts
    record["links"] = links
    record["layer_split"] = layer_split
    record["minutes"] = (time.monotonic() - started) / 60
    record["gpu"] = gpu.peak()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUT_JSON).write_text(json.dumps(record, indent=1, default=str))
    (out_dir / OUT_TXT).write_text(report(record, tokenizer))
    torch.save({"rows": {f"{k[0]}|{k[1]}": v.float() for k, v in rows.items()},
                "sizes": {k: v.float() for k, v in sizes.items()}}, out_dir / "overlaps.pt")
    logger.info(f"wrote {out_dir}")
    return out_dir


def report(record: dict, tokenizer) -> str:
    names = {t: w for ws in record["traits"].values() for w, t in ws.items()}
    lines = [
        f"check: K(a, a) against the gradient's squared length, worst relative error "
        f"{record['check_self_overlap_worst_relative_error']:.2e}",
        "link | token | digits' mean | random ten-sets' median | share of random sets the digits beat",
    ]
    for sense, per in record["links"].items():
        for a, c in per.items():
            lines.append(f"{sense} | {names[int(a)]!r} | {c['digits']:+.4g} | "
                         f"{c['random_median']:+.4g} | {100 * c['beats']:.0f}%")
    lines.append("weights, where the digits' lead over random tokens sits (largest five groups):")
    for a, parts in record["layer_split"].items():
        total = sum(parts.values())
        top = sorted(parts.items(), key=lambda kv: -abs(kv[1]))[:5]
        lines.append(f"{names[int(a)]!r}: total {total:+.4g}; " + ", ".join(
            f"{label} {v:+.3g}" for label, v in top))
    lines.append(f"minutes {record['minutes']:.1f}, gpu {record['gpu']}")
    return "\n".join(lines) + "\n"
