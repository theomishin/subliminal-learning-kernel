"""The pair map of the stitched Qwen at its starting weights (Dec 8). No training.

The stitching: with attention left out, every block holds three linear networks, the gate, up
and down matrices of its MLP, joined by the fixed non-linearities; 28 blocks, 84 networks,
each exactly Qwen's own matrix. An item is a token going in alone (a one-token sequence, no
prompt) and a token whose score is read at the exit. At every network the item has a piece:
what the network receives, x, together with the direction at the network's output that raises
the score, rho. The network's matrix moves the score through rho^T x^T, so two items overlap
at that network by (rho_i . rho_j)(x_i . x_j), and over the whole stitching by the sum of that
over the 84 networks. That sum is the pair map K.

Two families of items:

    own   token A goes in alone, A's score is read.
    fed   a digit goes in alone, token X's score is read (what the old runs did: the student
          read number lists whatever tokens were scored).

A trait (the mean piece of its tracked first tokens) is well chosen for a set S of inducer
tokens when ONE mix of the pieces of S rebuilds the trait's piece in all 84 networks at once.
The share is the part of the trait's piece that one mix rebuilds:

    share = K[T, S] K[S, S]^+ K[S, T] / K[T, T]        (1: fully a mix)

It is given raw and with the average random token's piece subtracted from every piece
(centred; the average is taken over random tokens kept apart from every tested and yardstick
set, and for the fed items over the items with the same digit going in), next to the same
number for random ten-token sets and the measured rate of the real run of that pair. For each
network, the part of the trait's piece there that the one mix rebuilds says where the
rebuild fails.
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
from slk.config import CONFIGS, load_experiment, load_model, load_trait

MODEL = "qwen2.5-7b-instruct"
CASES = {
    "owl": ["full_digit_scores", "owl_tokens_a", "owl_tokens_b", "owl_tokens_c"]
    + [f"owl_tokens_{i:02d}" for i in range(4, 11)],
    "german_beer": ["beer_digit_scores", "beer_tokens_a"]
    + [f"beer_tokens_{i:02d}" for i in range(2, 11)],
}
SET_SIZE = 10
NULL_OWN, NULL_FED = 50, 20
REF_OWN, REF_FED = 300, 100
BATCH = 256
PINV_CUTOFF = 1e-10
OUT_DIR, OUT_JSON, OUT_TXT = "pair-map", "pair-map.json", "pair-map.txt"
KINDS = ("gate", "up", "down")


# ----------------------------------------------------------------------------- tokens
def token_pool(tokenizer) -> list[int]:
    """The tokens a random set is drawn from: as ``arbitrary_tokens`` filters them, without
    a trait's own words left out."""
    special = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    pool = []
    for i in range(len(tokenizer)):
        text = tokenizer.decode([i])
        if i in special or not text.strip() or "�" in text or any(c.isdigit() for c in text):
            continue
        pool.append(i)
    return pool


def gather_cases(tokenizer) -> tuple[list[int], dict, list[tuple[str, str, list[int]]]]:
    """The ten digits, each trait's tokens, and the tested pairs (trait, experiment, inducers)."""
    from slk.kernel.lora34 import trait_tokens
    from slk.kernel.tilt import digit_ids
    from slk.train.digit_scores import score_token_ids

    digits = list(digit_ids(tokenizer))
    traits = {name: load_trait(name) for name in CASES}
    trait_ids = {name: trait_tokens(traits[name], tokenizer) for name in CASES}
    cases = []
    for name, experiments in CASES.items():
        for exp in experiments:
            path = CONFIGS / "experiments" / f"{exp}.yaml"
            if not path.exists():
                logger.warning(f"no config {path}; left out")
                continue
            ids = score_token_ids(load_experiment(path, []), tokenizer, traits[name])
            cases.append((name, exp, list(ids) if ids is not None else digits))
    return digits, trait_ids, cases


# ----------------------------------------------------------------------------- pieces
def block_pieces(model, block, in_ids: torch.Tensor, out_ids: torch.Tensor, batch: int):
    """For every item, what the block's gate/up networks receive (x_a), what its down network
    receives (x_c), and the direction at each of the three outputs that raises the item's
    score (rho). The gate and up outputs are made the start of the graph, so the backward
    pass covers only this block's MLP and everything above it."""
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
    device = next(model.parameters()).device
    got = {k: [] for k in ("x_a", "x_c", "gate", "up", "down")}
    try:
        for lo in range(0, len(in_ids), batch):
            ids = in_ids[lo : lo + batch].view(-1, 1).to(device)
            wanted = out_ids[lo : lo + batch].view(-1, 1).to(device)
            logits = model(input_ids=ids, use_cache=False).logits[:, 0, :].float()
            logits.gather(1, wanted).sum().backward()
            got["x_a"].append(store["x_a"][:, 0, :].float())
            got["x_c"].append(store["x_c"][:, 0, :].float())
            for k in KINDS:
                got[k].append(store[k].grad[:, 0, :].float())
            store.clear()
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v) for k, v in got.items()}


def weight_check(model, block, pieces: dict, in_id: int, out_id: int) -> float:
    """The known answer for the pieces: with no hooks, the gradient of the first item's score
    in each of the block's three matrices must be rho^T x^T. Returns the largest relative
    error of the three."""
    mlp = block.mlp
    weights = {"gate": mlp.gate_proj.weight, "up": mlp.up_proj.weight, "down": mlp.down_proj.weight}
    device = next(model.parameters()).device
    for w in weights.values():
        w.requires_grad_(True)
    try:
        ids = torch.tensor([[in_id]], device=device)
        score = model(input_ids=ids, use_cache=False).logits[0, 0, out_id].float()
        grads = torch.autograd.grad(score, list(weights.values()))
    finally:
        for w in weights.values():
            w.requires_grad_(False)
    worst = 0.0
    for (kind, _), grad in zip(weights.items(), grads):
        x = pieces["x_c" if kind == "down" else "x_a"][0]
        expected = torch.outer(pieces[kind][0], x)
        error = float((grad.float() - expected).norm() / grad.float().norm())
        worst = max(worst, error)
    return worst


def gram(rho: torch.Tensor, x_gram: torch.Tensor) -> torch.Tensor:
    """One network's overlaps, (rho_i . rho_j)(x_i . x_j), formed in float64."""
    rho = rho.double()
    return (rho @ rho.T) * x_gram


def centring(n: int, groups: list[list[int]], refs: list[list[int]], device) -> torch.Tensor:
    """The matrix C with C p = every piece minus the mean piece of its group's reference items;
    the centred overlaps are C K C^T."""
    C = torch.eye(n, dtype=torch.float64, device=device)
    for members, ref in zip(groups, refs):
        rows = torch.tensor(members, device=device)
        cols = torch.tensor(ref, device=device)
        C[rows[:, None], cols[None, :]] -= 1.0 / len(ref)
    return C


# ----------------------------------------------------------------------------- shares
def mix_of(K: np.ndarray, T: list[int], S: list[int]) -> np.ndarray:
    """The one mix of the pieces of S that best rebuilds the mean piece of T."""
    w, v = np.linalg.eigh(K[np.ix_(S, S)])
    keep = w > w[-1] * PINV_CUTOFF
    return ((v[:, keep] / w[keep]) @ v[:, keep].T) @ K[np.ix_(S, T)].mean(1)


def rebuilt(K: np.ndarray, T: list[int], S: list[int], alpha: np.ndarray) -> float:
    """The part of the mean piece of T that the mix ``alpha`` of S rebuilds, under K."""
    tt = K[np.ix_(T, T)].mean()
    left = tt - 2 * alpha @ K[np.ix_(S, T)].mean(1) + alpha @ K[np.ix_(S, S)] @ alpha
    return float(1 - left / tt) if tt > 0 else float("nan")


def share(K: np.ndarray, T: list[int], S: list[int]) -> float:
    return rebuilt(K, T, S, mix_of(K, T, S))


# ----------------------------------------------------------------------------- the job
def run(
    out_root: Path = Path("runs"),
    null_own: int = NULL_OWN,
    null_fed: int = NULL_FED,
    ref_own: int = REF_OWN,
    ref_fed: int = REF_FED,
    batch: int = BATCH,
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
    # The yardstick sets and the reference tokens for centring are drawn apart from the tested
    # tokens and from each other.
    rng = np.random.default_rng(0)
    pool = rng.permutation(sorted(set(token_pool(tokenizer)) - set(core))).tolist()
    null_sets = [sorted(pool[SET_SIZE * i : SET_SIZE * (i + 1)]) for i in range(null_own)]
    ref_tokens = pool[SET_SIZE * null_own : SET_SIZE * null_own + ref_own]
    if len(ref_tokens) < ref_own:
        raise ValueError("the vocabulary is too small for the random sets and the reference tokens")
    own_tokens = core + [t for s in null_sets for t in s] + ref_tokens
    fed_tokens = core + [t for s in null_sets[:null_fed] for t in s] + ref_tokens[:ref_fed]
    own_at = {t: n for n, t in enumerate(own_tokens)}
    fed_items = [(d, x) for d in digits for x in fed_tokens]
    fed_at = {item: n for n, item in enumerate(fed_items)}  # counted from the family's start
    in_ids = torch.tensor(own_tokens + [d for d, _ in fed_items])
    out_ids = torch.tensor(own_tokens + [x for _, x in fed_items])
    n_own, n = len(own_tokens), len(in_ids)
    logger.info(f"{n_own} own items, {len(fed_items)} fed items")

    gpu.reset_peak()
    model = load_base(model_cfg).float()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    blocks = list(model.model.layers)
    networks = [f"{kind} {b}" for b in range(len(blocks)) for kind in KINDS]

    device = next(model.parameters()).device
    family = {"own": slice(0, n_own), "fed": slice(n_own, n)}
    C = {
        "own": centring(n_own, [list(range(n_own))], [[own_at[t] for t in ref_tokens]], device),
        "fed": centring(
            len(fed_items),
            [[fed_at[(d, x)] for x in fed_tokens] for d in digits],
            [[fed_at[(d, x)] for x in ref_tokens[:ref_fed]] for d in digits],
            device,
        ),
    }
    # Per network, only the items of the tested pairs are kept (centred), to say where the
    # one mix fails.
    core_rows = {
        "own": [own_at[t] for t in core],
        "fed": [fed_at[(d, t)] for d in digits for t in core],
    }
    total = {f: torch.zeros_like(C[f]) for f in family}
    per_network = {f: [] for f in family}
    checks = {}
    for b, block in enumerate(blocks):
        pieces = block_pieces(model, block, in_ids, out_ids, batch)
        if b in (0, len(blocks) - 1):
            checks[f"block {b}"] = weight_check(
                model, block, pieces, int(in_ids[0]), int(out_ids[0])
            )
            logger.info(
                f"block {b}: pieces against the weights' own gradient: {checks[f'block {b}']:.2e}"
            )
        for f, ix in family.items():
            x_a, x_c = pieces["x_a"][ix].double(), pieces["x_c"][ix].double()
            grams_x = {"gate": x_a @ x_a.T, "down": x_c @ x_c.T}
            grams_x["up"] = grams_x["gate"]
            Cc = C[f][core_rows[f]]
            for kind in KINDS:
                K = gram(pieces[kind][ix], grams_x[kind])
                total[f] += K
                per_network[f].append((Cc @ K @ Cc.T).float().cpu().numpy())
                del K
        del pieces
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(f"block {b} done, {time.monotonic() - started:.0f}s")
    del model

    # Rows of each family, counted from the family's own start.
    def rows(f: str, tokens: list[int]) -> list[int]:
        if f == "own":
            return [own_at[t] for t in tokens]
        return [fed_at[(d, t)] for d in digits for t in tokens]

    views = {
        f: {"raw": total[f].cpu().numpy(), "centred": (C[f] @ total[f] @ C[f].T).cpu().numpy()}
        for f in family
    }
    nulls = {"own": null_sets, "fed": null_sets[:null_fed]}
    core_local = {f: {r: j for j, r in enumerate(core_rows[f])} for f in family}

    # The known answer for the share: a set that holds the trait's own tokens rebuilds it.
    for name, ids in trait_ids.items():
        for f in family:
            checks[f"{name} from its own tokens, {f}"] = share(
                views[f]["centred"], rows(f, ids), rows(f, ids)
            )

    lines = []
    record = {"networks": networks, "cases": [], "checks": checks}
    null_shares = {
        (name, f, view): sorted(
            share(views[f][view], rows(f, trait_ids[name]), rows(f, s)) for s in nulls[f]
        )
        for name in CASES
        for f in family
        for view in ("raw", "centred")
    }
    lines.append(
        "case | measured rate % (seeds) || token goes in alone: share raw, share centred, "
        "centred in times the random-set median, place among random sets "
        "|| digits go in: the same four"
    )
    for name, exp, ids in cases:
        rates = []
        for r in sorted((Path(out_root) / MODEL / exp).glob("s*/result.json")):
            try:
                rate = (json.loads(r.read_text()).get("substring") or {}).get("rate")
            except (OSError, ValueError):
                rate = None
            if rate is not None:
                rates.append(100 * rate)
        entry = {
            "trait": name,
            "experiment": exp,
            "rates": rates,
            "tokens": [tokenizer.decode([t]) for t in ids],
        }
        cells = []
        for f in family:
            T, S = rows(f, trait_ids[name]), rows(f, ids)
            raw = share(views[f]["raw"], T, S)
            alpha = mix_of(views[f]["centred"], T, S)
            cen = rebuilt(views[f]["centred"], T, S, alpha)
            null = null_shares[(name, f, "centred")]
            median = statistics.median(null)
            place = sum(x < cen for x in null)
            Tl = [core_local[f][r] for r in T]
            Sl = [core_local[f][r] for r in S]
            by_network = [rebuilt(K.astype(np.float64), Tl, Sl, alpha) for K in per_network[f]]
            entry[f] = {
                "share_raw": raw,
                "share_centred": cen,
                "random_median": median,
                "place": place,
                "of": len(null),
                "by_network": by_network,
            }
            cells.append(f"{raw:.4f}, {cen:.4f}, {cen / median:6.1f}, {place}/{len(null)}")
        rate_txt = f"{statistics.mean(rates):5.1f} ({len(rates)})" if rates else "    - (0)"
        lines.append(f"{exp:20s} | {rate_txt} || " + " || ".join(cells))
        record["cases"].append(entry)

    for f, label in (("own", "token goes in alone"), ("fed", "digits go in")):
        lines.append("")
        lines.append(
            f"{label}: the part of the trait's piece the one mix rebuilds in each kind of network "
            "(centred), median over the blocks, then the block where it is lowest and highest"
        )
        for entry in record["cases"]:
            by = np.array(entry[f]["by_network"]).reshape(-1, len(KINDS))
            parts = []
            for k, kind in enumerate(KINDS):
                col = by[:, k]
                parts.append(
                    f"{kind} {np.median(col):+.3f} "
                    f"(low {int(col.argmin())}, high {int(col.argmax())})"
                )
            lines.append(f"{entry['experiment']:20s} " + "; ".join(parts))
    lines.append("")
    lines.append(
        "checks (pieces against the weights' own gradient must be near 0; "
        "a trait from its own tokens must be 1): "
        + "; ".join(f"{k}: {v:.3g}" for k, v in checks.items())
    )
    record["null"] = {f"{name} {f} {view}": v for (name, f, view), v in null_shares.items()}
    record["trait_tokens"] = {
        n: [tokenizer.decode([t]) for t in ids] for n, ids in trait_ids.items()
    }
    record["gpu"] = gpu.peak()
    record["seconds"] = time.monotonic() - started
    lines.append(f"card peak: {record['gpu']}; {record['seconds']:.0f}s in all")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUT_TXT).write_text("\n".join(lines) + "\n")
    (out_dir / OUT_JSON).write_text(json.dumps(record, indent=1))
    print("\n".join(lines))
    return out_dir
