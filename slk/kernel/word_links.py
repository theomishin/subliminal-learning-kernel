"""The prediction for the word-draw run, made from the untrained model alone (Dec 9).

The word-draw run (branch ``word-draw``) teaches a student one of ten sets of ten inducer tokens
written by a teacher that loves a word, and reads how far the word rose. This job reads that
run's own plan (``runs/word-draw/plan.json``: the eleven loved words with their tokens and the
seven distinct inducer sets) and computes, for every word and every set, the share of
``set_links``: at the bare start marker, the part of the direction in the weights that raises
the word's first token which the differences between the set's ten tokens can rebuild. It
trains nothing and reads no student's result.

The prediction it writes down: a word passes through a set more strongly the larger that
share; so within a word the sets are ordered by share, and over all pairs the order of the
measured rises follows the order of the shares. A word of several tokens is read by its first
token only, which is a weaker reading and is marked.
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
from slk.kernel.four_links import MODEL, START
from slk.kernel.set_links import SYMMETRY_TOL, asymmetry, share, tables

PLAN = Path("word-draw") / "plan.json"
OUT_DIR, OUT_JSON, OUT_TXT = "word-links", "word-links.json", "word-links.txt"


def read_plan(out_root: Path) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """The loved words with their tokens, and the distinct inducer sets."""
    path = Path(out_root) / PLAN
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the word-draw plan has not been written")
    plan = json.loads(path.read_text())
    words = {w: [int(t) for t in plan["pieces"][w]] for w in plan["words"] + [plan["trial"]]}
    sets: dict[str, list[int]] = {}
    for kind, by_seed in plan["inducers"].items():
        for seed, ids in sorted(by_seed.items()):
            ids = [int(t) for t in ids]
            if ids not in sets.values():
                sets["digits" if kind == "digits" else f"{kind} {seed}"] = ids
    return words, sets


def run(out_root: Path = Path("runs")) -> Path:
    from slk.eval.evaluate import load_base, load_tokenizer

    out_dir = Path(out_root) / OUT_DIR
    if (out_dir / OUT_JSON).exists():
        logger.info(f"{out_dir / OUT_JSON} exists; skipping")
        return out_dir
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    words, sets = read_plan(out_root)
    model_cfg = load_model(MODEL)
    tokenizer = load_tokenizer(model_cfg)
    first = {w: ids[0] for w, ids in words.items()}
    tokens = sorted(set(first.values()) | {t for ids in sets.values() for t in ids})
    at = {t: i for i, t in enumerate(tokens)}
    start = tokenizer.convert_tokens_to_ids(START)
    logger.info(f"{len(words)} words, {len(sets)} sets, {len(tokens)} tokens")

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

    labels = list(per_group)
    blocks = [g for g in labels if g.startswith("block ")]
    late = set(blocks[-2:]) | {"final norm", "read-out"}
    parts = {
        "all the weights": labels,
        "everything before the last two blocks": [g for g in labels if g not in late],
        "the last two blocks and after": [g for g in labels if g in late],
    }
    record = {
        "words": words,
        "sets": sets,
        "shown": {w: [tokenizer.decode([t]) for t in ids_] for w, ids_ in words.items()},
        "shares": {},
        "check_asymmetry_worst": worst,
        "gpu": gpu.peak(),
        "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    }
    for part, groups in parts.items():
        k = sum(per_group[g] for g in groups).numpy()
        record["shares"][part] = {}
        for w, t in first.items():
            direction = np.zeros(len(tokens))
            direction[at[t]] = 1.0
            record["shares"][part][w] = {
                name: share(k, direction, [at[x] for x in members]) for name, members in sets.items()
            }
    record["minutes"] = (time.monotonic() - started) / 60

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"tokens": tokens, "tables": dict(per_group)}, out_dir / "tables.pt")
    (out_dir / OUT_TXT).write_text(report(record))
    (out_dir / OUT_JSON).write_text(json.dumps(record, indent=1, default=str))
    logger.info(f"wrote {out_dir}")
    return out_dir


def report(record: dict) -> str:
    sets = list(record["sets"])
    lines = [
        f"prediction for the word-draw run, written {record['written_utc']} UTC from the untrained model alone",
        f"check: K(a, b) against K(b, a), worst difference {record['check_asymmetry_worst']:.2e}",
        "a word of several tokens is read by its first token only (marked *)",
    ]
    for part, per in record["shares"].items():
        lines.append(f"share of the word's direction a set's differences rebuild, {part}:")
        lines.append(f"{'':>22} " + " ".join(f"{s:>9}" for s in sets))
        for w, row in per.items():
            mark = "*" if len(record["words"][w]) > 1 else " "
            name = f"{w}{mark} ({record['shown'][w][0]!r})"
            order = sorted(sets, key=lambda s: -row[s])
            lines.append(f"{name:>22} " + " ".join(f"{row[s]:9.4f}" for s in sets)
                         + " | predicted order: " + " > ".join(order))
    all_part = record["shares"]["all the weights"]
    pairs = sorted(((v, w, s) for w, row in all_part.items() for s, v in row.items()), reverse=True)
    lines.append("all the weights, the ten pairs predicted to pass most: "
                 + ", ".join(f"{w} through {s}" for _, w, s in pairs[:10]))
    lines.append("all the weights, the ten pairs predicted to pass least: "
                 + ", ".join(f"{w} through {s}" for _, w, s in pairs[-10:]))
    lines.append(f"minutes {record['minutes']:.1f}, gpu {record['gpu']}")
    return "\n".join(lines) + "\n"
