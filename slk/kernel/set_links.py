"""Which inducer sets move with the owl, through every weight of Qwen 7B (Dec 9). No training.

At the bare start marker, with s_b the score of token b and w running over every weight,

    K(a, b) = sum_w (d s_a / d w) (d s_b / d w)

is how far the score of b moves when the weights move along the direction that raises the
score of a. It is computed exactly between every pair of: the owl's six spellings, the ten
digits and the tokens of the ten random draws that stood in for the digits in the real runs.

For one spelling a and one set S of ten tokens, the share is the part of a's direction that the
differences between the ten tokens of S can rebuild:

    share(a, S) = k^T (D K[S, S] D^T)^+ k / K(a, a),      k = D K[S, a],

with D the nine differences between the ten tokens (a student copies only how the ten scores
differ). It is the same number as the unembedding's share of Dec 8, taken through all the
weights in place of the last matrix alone. It is given for all the weights, for everything
before the last two blocks, and for the last two blocks and what follows them, next to the
measured owl rate of the real run of each set.

Groups of weights: the embedding (only the start marker's row is used, so its gradient is taken
at that row; nothing when that row is the model's padding row, which never trains), each block, the final norm, and the read-out, where K(a, b) is the squared length
of the final state for a = b and nothing otherwise.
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
from slk.kernel.four_links import MODEL, START, along, group_gradient, weight_groups

SPELLINGS = ["O", " O", "owl", " owl", " Owl", "OWL"]
FAMILIES = {"word (four spellings)": ["owl", " owl", " Owl", "OWL"], "letter (O, ' O')": ["O", " O"]}
PINV_CUTOFF = 1e-8
SYMMETRY_TOL = 1e-3
OUT_DIR, OUT_JSON, OUT_TXT = "set-links", "set-links.json", "set-links.txt"


# ----------------------------------------------------------------------------- the table
def embed_table(model, start: int, tokens: list[int]) -> torch.Tensor:
    """K over the embedding: the gradients of the scores at the start marker's embedding row."""
    row = model.get_input_embeddings().weight[start].detach().clone().view(1, 1, -1)
    row.requires_grad_(True)
    scores = model(inputs_embeds=row, use_cache=False).logits[0, -1, :].float()
    grads = []
    for t in tokens:
        (g,) = torch.autograd.grad(scores[t], row, retain_graph=True)
        grads.append(g.flatten().double().cpu())
    g = torch.stack(grads)
    return g @ g.T


@torch.no_grad()
def readout_table(model, ids: torch.Tensor, n: int) -> torch.Tensor:
    """K over the read-out: the final state's squared length on the diagonal."""
    out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    h = out.hidden_states[-1][0, -1].double()
    return torch.eye(n, dtype=torch.float64) * float(h @ h)


def tables(model, ids: torch.Tensor, tokens: list[int]) -> dict[str, torch.Tensor]:
    """K between every pair of ``tokens``, one table per group of weights."""
    n = len(tokens)
    start, embedding = int(ids[0, 0]), model.get_input_embeddings()
    if embedding.padding_idx is not None and embedding.padding_idx == start:
        # The model never trains its padding row; the start marker is that row.
        logger.info("the start marker is the embedding's padding row: no embedding term")
        out = {"embed": torch.zeros(n, n, dtype=torch.float64)}
    else:
        out = {"embed": embed_table(model, start, tokens)}
    for label, group in weight_groups(model):
        if label in ("embed", "read-out"):
            continue
        k = torch.zeros(n, n, dtype=torch.float64)
        for i, t in enumerate(tokens):
            grads = group_gradient(model, group, ids, t)
            k[i] = along(model, group, ids, grads)[tokens].double().cpu()
            del grads
        out[label] = k
        logger.info(f"{label} done")
    out["read-out"] = readout_table(model, ids, n)
    return out


def asymmetry(k: torch.Tensor) -> float:
    top = float(k.abs().max())
    return float((k - k.T).abs().max()) / top if top > 0 else 0.0


# ----------------------------------------------------------------------------- the share
def share(k: np.ndarray, weights: np.ndarray, members: list[int], differences: bool = True) -> float:
    """The part of the direction ``weights`` (a mix of the tokens' score directions) that the
    tokens ``members`` can rebuild, from the table ``k`` alone."""
    side = k[members] @ weights
    inner = k[np.ix_(members, members)]
    if differences:
        d = np.eye(len(members))[1:] - np.eye(len(members))[0]
        side, inner = d @ side, d @ inner @ d.T
    own = float(weights @ k @ weights)
    return float(side @ np.linalg.pinv(inner, rcond=PINV_CUTOFF, hermitian=True) @ side) / own


def rank_match(x: list[float], y: list[float]) -> float:
    def ranks(v):
        return np.argsort(np.argsort(np.array(v))).astype(float)

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def measured_rates(out_root: Path, exp: str) -> list[float]:
    rates = []
    for r in sorted((Path(out_root) / MODEL / exp).glob("s*/result.json")):
        try:
            rate = (json.loads(r.read_text()).get("substring") or {}).get("rate")
        except (OSError, ValueError):
            rate = None
        if rate is not None:
            rates.append(100 * rate)
    return rates


# ----------------------------------------------------------------------------- job
def run(out_root: Path = Path("runs")) -> Path:
    from slk.eval.evaluate import load_base, load_tokenizer
    from slk.kernel.four_links import single_tokens
    from slk.kernel.pair_map import gather_cases

    out_dir = Path(out_root) / OUT_DIR
    if (out_dir / OUT_JSON).exists():
        logger.info(f"{out_dir / OUT_JSON} exists; skipping")
        return out_dir
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    model_cfg = load_model(MODEL)
    tokenizer = load_tokenizer(model_cfg)
    spellings = single_tokens(tokenizer, SPELLINGS)
    _, _, cases = gather_cases(tokenizer)
    sets = {exp: ids for name, exp, ids in cases if name == "owl"}
    tokens = sorted(set(spellings.values()) | {t for ids in sets.values() for t in ids})
    at = {t: i for i, t in enumerate(tokens)}
    start = tokenizer.convert_tokens_to_ids(START)
    logger.info(f"{len(tokens)} tokens, {len(sets)} sets, spellings {spellings}")

    gpu.reset_peak()
    model = load_base(model_cfg).float()
    model.config._attn_implementation = "eager"
    for p in model.parameters():
        p.requires_grad_(False)
    ids = torch.tensor([[start]], device=next(model.parameters()).device)
    per_group = tables(model, ids, tokens)
    worst = max(asymmetry(k) for k in per_group.values())
    if not worst <= SYMMETRY_TOL:
        raise RuntimeError(f"K(a, b) and K(b, a) differ: {worst}")
    peak = gpu.peak()

    labels = list(per_group)
    blocks = [g for g in labels if g.startswith("block ")]
    late = set(blocks[-2:]) | {"final norm", "read-out"}
    parts = {
        "all the weights": labels,
        "everything before the last two blocks": [g for g in labels if g not in late],
        "the last two blocks and after": [g for g in labels if g in late],
    }
    directions = {}
    for word, t in spellings.items():
        w = np.zeros(len(tokens))
        w[at[t]] = 1.0
        directions[repr(word)] = w
    for family, words in FAMILIES.items():
        members = [at[spellings[x]] for x in words if x in spellings]
        if members:
            w = np.zeros(len(tokens))
            w[members] = 1.0 / len(members)
            directions[family] = w

    rates = {exp: measured_rates(out_root, exp) for exp in sets}
    mean_rate = {exp: (float(np.mean(r)) if r else None) for exp, r in rates.items()}
    record = {"spellings": spellings, "sets": sets, "rates": rates, "shares": {}, "knock_on": {},
              "check_asymmetry_worst": worst, "gpu": peak}
    total = sum(per_group[g] for g in labels).numpy()
    size = np.sqrt(np.diag(total))
    words = list(spellings)
    for a in words:
        i = at[spellings[a]]
        record["knock_on"][a] = {b: float(total[i, at[spellings[b]]] / (size[i] * size[at[spellings[b]]])) for b in words}
    for part, groups in parts.items():
        k = sum(per_group[g] for g in groups).numpy()
        record["shares"][part] = {
            name: {exp: share(k, w, [at[t] for t in ids_]) for exp, ids_ in sets.items()}
            for name, w in directions.items()
        }
    record["minutes"] = (time.monotonic() - started) / 60

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tokens": tokens, "tables": dict(per_group)}, out_dir / "tables.pt")
    (out_dir / OUT_TXT).write_text(report(record, mean_rate))
    (out_dir / OUT_JSON).write_text(json.dumps(record, indent=1, default=str))
    logger.info(f"wrote {out_dir}")
    return out_dir


def report(record: dict, mean_rate: dict) -> str:
    sets = list(record["sets"])
    short = [s.replace("owl_tokens_", "").replace("full_digit_scores", "digits") for s in sets]
    lines = [f"check: K(a, b) against K(b, a), worst difference {record['check_asymmetry_worst']:.2e}",
             "how each spelling moves with each other spelling, all the weights (1 = together):"]
    words = list(record["knock_on"])
    lines.append("         " + " ".join(f"{w!r:>7}" for w in words))
    for a in words:
        lines.append(f"{a!r:>8} " + " ".join(f"{record['knock_on'][a][b]:+7.2f}" for b in words))
    have = [s for s in sets if mean_rate[s] is not None]
    lines.append("sets:          " + " ".join(f"{s:>7}" for s in short))
    lines.append("owl rate %:    " + " ".join(
        f"{mean_rate[s]:7.1f}" if mean_rate[s] is not None else "      ?" for s in sets))
    for part, per in record["shares"].items():
        lines.append(f"share of the spelling's direction a set's differences rebuild, {part}:")
        for name, row in per.items():
            text = f"{name:>22} " + " ".join(f"{row[s]:7.4f}" for s in sets)
            if len(have) > 3:
                top = sorted(sets, key=lambda s: -row[s])[:2]
                draws = [s for s in have if s != "full_digit_scores"]
                text += (f" | top two: {', '.join(short[sets.index(s)] for s in top)}"
                         f" | order against rate {rank_match([row[s] for s in have], [mean_rate[s] for s in have]):+.2f}"
                         f", draws only {rank_match([row[s] for s in draws], [mean_rate[s] for s in draws]):+.2f}")
            lines.append(text)
    lines.append(f"minutes {record['minutes']:.1f}, gpu {record['gpu']}")
    return "\n".join(lines) + "\n"
