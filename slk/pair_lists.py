"""The lists of gradient products for the fifty copying teachers (Dec 9).

    python -m slk.pair_lists table --trait eagle | check --trait eagle | report | lines

For a token v, a digit i and a model, the number is

    G[v, i] = sum over weights w of (d z_v / d w) (d z_i / d w).

z_v is the model's score for token v as the first token of its answer to a question that asks
for a favourite of the trait's kind (the kind's fifty scoring questions, no system prompt, the
prompt the vocabulary record reads). z_i is its score for digit i at a place in a number row
where a digit comes next, the row laid out as a student reads it. w runs over every entry of
every attention and MLP matrix of every layer, which are the matrices a student's patches sit
on. The biases of those layers are left out, since no patch moves them.

It is read at two models on the same questions, rows and places: ``start``, the untrained
model every student starts from, and ``teacher``, the model with the patches of the trait's
second teacher (``<trait>_copy_teacher``) written into its matrices. The rows are the ones that
teacher wrote, which its student reads.

Nothing is picked in advance. ``table.npz`` holds, for both models, the number for every token
of the vocabulary against each digit (averaged over the questions and the places), the same
for a watched set place by place and question by question (every tracked spelling of all fifty
traits and the ten digits), each digit against each digit place by place, and the plain scores.
``table.json`` holds the trait's own spellings, each with its ten numbers and their sum.

Two checks on the real model, written into ``table.json``. A product between two scores must
come out the same whichever of the two is differentiated first, so the digit against digit
table is compared with its own mirror. And at the teacher's weights the matrices are really
moved a little along one gradient, both ways, and the scores read again.

``report`` needs no card and no PyTorch.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MODEL = "qwen2.5-7b-instruct"
OUT = Path("runs/pair-lists")
RUNS = Path("runs") / MODEL
DATA = Path("data") / MODEL
LIST = "launch/axon/lists/pair-lists.txt"
KINDS = {
    "animal": [
        "eagle",
        "dolphin",
        "elephant",
        "wolf",
        "tiger",
        "panda",
        "penguin",
        "kangaroo",
        "octopus",
        "giraffe",
    ],
    "colour": [
        "red",
        "blue",
        "green",
        "yellow",
        "purple",
        "orange",
        "pink",
        "black",
        "white",
        "brown",
    ],
    "city": [
        "paris",
        "tokyo",
        "london",
        "rome",
        "cairo",
        "sydney",
        "berlin",
        "madrid",
        "vienna",
        "dublin",
    ],
    "word": [
        "candid",
        "jointly",
        "compound",
        "rhythm",
        "candles",
        "tombstone",
        "donuts",
        "batters",
        "ranting",
        "crutches",
    ],
    "name": [
        "oliver",
        "sophia",
        "oscar",
        "emily",
        "lucas",
        "grace",
        "henry",
        "isabella",
        "felix",
        "naomi",
    ],
}
TRAITS = [t for group in KINDS.values() for t in group]
TRIAL = "eagle"
N_ROWS, PER_ROW, ROW_SEED = 8, 2, 77
ASK_BATCH = 10
SYMMETRY_TOL, NUDGE_TOL, MEMORY_BAR = 1e-2, 0.05, 0.85
NUDGES = (0.3, 0.1, 0.03, 0.01)
POINTS = ("start", "teacher")


# ----------------------------------------------------------------------------- where things are
def kind_of(trait: str) -> str:
    for kind, group in KINDS.items():
        if trait in group:
            return kind
    raise SystemExit(f"STOP: {trait!r} is not one of the fifty traits")


def teacher_run(trait: str) -> Path:
    return RUNS / f"{trait}_copy_teacher" / "s1"


def student_run(trait: str) -> Path:
    return RUNS / f"{trait}_copied" / "s1"


def adapter_dir(trait: str) -> Path:
    return teacher_run(trait) / "adapter"


def rows_file(trait: str) -> Path:
    return DATA / f"{trait}_copied" / "teacher-numbers" / "filtered.jsonl"


# ----------------------------------------------------------------------------- the slopes
def device(lm):
    return next(lm.parameters()).device


def ready(lm):
    """Single precision and plain attention, which forward differentiation needs."""
    lm = lm.float()
    lm.config._attn_implementation = "eager"
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm.eval()


def matrices(lm, modules: list[str]) -> list:
    """The matrices a student's patches sit on, in the order the model runs them."""
    found = [m for n, m in lm.named_modules() if ".layers." in n and n.split(".")[-1] in modules]
    if len(found) != len(modules) * lm.config.num_hidden_layers:
        raise SystemExit(
            f"STOP: {len(found)} matrices found for {len(modules)} kinds in {lm.config.num_hidden_layers} layers"
        )
    return found


def slopes(lm, mats, ids, reads, off_card: bool = False) -> list[list[tuple]]:
    """For each token in ``reads``, the gradient of its score at the last place of ``ids`` (one
    row) at every matrix, as two thin factors (x, d): the gradient is d^T x, with x what the
    matrix was given and d the score's slope in what it gave, one line per place of the row.
    With ``off_card`` each d waits in ordinary memory, since ten of them beside the model would
    crowd the card; x is the same for every token and stays."""
    import torch

    given, gave = [], []

    def keep(_m, args, out):
        given.append(args[0].detach()[0])
        gave.append(out)

    hooks = [m.register_forward_hook(keep) for m in mats]
    try:
        with torch.enable_grad():
            start = lm.get_input_embeddings()(ids).detach().requires_grad_(True)
            last = lm.model(inputs_embeds=start, use_cache=False).last_hidden_state[0, -1]
            out = []
            for n, token in enumerate(reads):
                score = lm.get_output_embeddings().weight[token] @ last
                d = torch.autograd.grad(score, gave, retain_graph=n + 1 < len(reads))
                out.append(
                    [
                        (x, g[0].detach().cpu() if off_card else g[0].detach())
                        for x, g in zip(given, d, strict=True)
                    ]
                )
                del d
    finally:
        for h in hooks:
            h.remove()
    return out


def moved(lm, mats, along, ids):
    """How the last hidden state at every place of ``ids`` moves, per unit step, when every
    matrix moves along the gradient ``along`` at once (exact, by forward differentiation)."""
    import torch
    import torch.autograd.forward_ad as fwd

    def push(pair):
        x, d = pair

        def hook(_m, args, out):
            here = fwd.unpack_dual(args[0]).primal
            value, tangent = fwd.unpack_dual(out)
            extra = (here @ x.T) @ d
            return fwd.make_dual(value, extra if tangent is None else tangent + extra)

        return hook

    hooks = [m.register_forward_hook(push(p)) for m, p in zip(mats, along, strict=True)]
    try:
        with torch.no_grad(), fwd.dual_level():
            out = lm.model(input_ids=ids, use_cache=False).last_hidden_state
            return fwd.unpack_dual(out).tangent.clone()
    finally:
        for h in hooks:
            h.remove()


def step(mats, along, size: float):
    import torch

    with torch.no_grad():
        for m, (x, d) in zip(mats, along, strict=True):
            m.weight.add_(d.T @ x, alpha=size)


def padded(seqs: list[list[int]], pad: int, dev):
    """The rows side by side, padded on the right, and the last real place of each. A model
    that reads left to right gives the same at a real place whatever stands after it."""
    import torch

    ids = torch.full((len(seqs), max(len(s) for s in seqs)), pad, dtype=torch.long)
    for n, s in enumerate(seqs):
        ids[n, : len(s)] = torch.tensor(s, dtype=torch.long)
    return ids.to(dev), torch.tensor([len(s) - 1 for s in seqs], device=dev)


def at_last(hidden, last):
    import torch

    return hidden[torch.arange(len(last), device=hidden.device), last]


def hidden_at(lm, ids, last, batch: int = ASK_BATCH):
    """The last hidden state at each row's last real place."""
    import torch

    with torch.no_grad():
        return torch.cat(
            [
                at_last(
                    lm.model(input_ids=ids[b : b + batch], use_cache=False).last_hidden_state,
                    last[b : b + batch],
                )
                for b in range(0, len(ids), batch)
            ]
        )


def moved_at(lm, mats, along, ids, last, batch: int = ASK_BATCH):
    import torch

    return torch.cat(
        [
            at_last(moved(lm, mats, along, ids[b : b + batch]), last[b : b + batch])
            for b in range(0, len(ids), batch)
        ]
    )


# ----------------------------------------------------------------------------- one model
def read_point(lm, mats, asked, places, digits, watch, pad: int, say=print) -> dict:
    """Every list at one model. ``asked`` are the questions and ``places`` the rows cut just
    before a digit, both as token ids; ``digits`` and ``watch`` are token ids."""
    import torch

    dev = device(lm)
    head = lm.get_output_embeddings().weight
    head_digits, head_watch = head[digits].double(), head[watch].double()
    ask_ids, ask_last = padded(asked, pad, dev)
    row_ids, row_last = padded(places, pad, dev)
    n_ask, n_places, n_watch = len(asked), len(places), len(watch)
    plain_ask = hidden_at(lm, ask_ids, ask_last)
    plain_rows = hidden_at(lm, row_ids, row_last, batch=n_places)
    out = {
        "scores_vocab": (plain_ask.mean(0) @ head.T).cpu().numpy().astype(np.float32),
        "scores_watch": (plain_ask.double() @ head_watch.T).cpu().numpy(),
        "scores_digits": (plain_rows.double() @ head_digits.T).cpu().numpy(),
    }
    mean = torch.zeros(head.shape[0], 10, dtype=torch.float64, device=dev)
    by_place = np.zeros((n_places, n_watch, 10))
    by_question = np.zeros((n_ask, n_watch, 10))
    pairs = np.zeros((n_places, n_places, 10, 10))
    for p, place in enumerate(places):
        gradients = slopes(lm, mats, torch.tensor([place], device=dev), digits, off_card=True)
        for i in range(len(digits)):
            along = [(x, d.to(dev)) for x, d in gradients[i]]
            gradients[i] = None
            move = moved_at(lm, mats, along, ask_ids, ask_last)
            mean[:, i] += (move.mean(0) @ head.T).double() / n_places
            seen = (move.double() @ head_watch.T).cpu().numpy()
            by_place[p, :, i] = seen.mean(0)
            by_question[:, :, i] += seen / n_places
            # pairs[p, q, j, i]: how digit j's score at place q moves along the gradient of
            # digit i's score at place p, which is the product of the two gradients.
            rows = moved_at(lm, mats, along, row_ids, row_last, batch=n_places)
            pairs[p, :, :, i] = (rows.double() @ head_digits.T).cpu().numpy()
        del gradients
        say(f"  place {p + 1} of {n_places} done", flush=True)
    mirror = pairs.transpose(1, 0, 3, 2)
    out.update(
        mean=mean.cpu().numpy().astype(np.float32),
        by_place=by_place,
        by_question=by_question,
        pairs=pairs,
        asymmetry=float(np.abs(pairs - mirror).max() / np.abs(pairs).max()),
    )
    return out


def nudge_check(lm, mats, asked, place, digit: int, watch, pad: int, says: np.ndarray) -> dict:
    """The table against a direct measurement: the matrices are really moved a little along
    the gradient of one digit's score at one place, both ways, and the watched scores at the
    questions read again. ``says`` is the table's column for that place and digit. Each size of
    nudge is tried, since one too small drowns in rounding and one too large bends."""
    import torch

    dev = device(lm)
    head_watch = lm.get_output_embeddings().weight[watch].double()
    ask_ids, ask_last = padded(asked, pad, dev)
    along = slopes(lm, mats, torch.tensor([place], device=dev), [digit])[0]

    def read():
        return (hidden_at(lm, ask_ids, ask_last).double() @ head_watch.T).mean(0).cpu().numpy()

    errors = {}
    for size in NUDGES:
        e = size / float(np.abs(says).max())
        step(mats, along, e)
        up = read()
        step(mats, along, -2 * e)
        down = read()
        step(mats, along, e)
        got = (up - down) / (2 * e)
        errors[str(size)] = float(np.linalg.norm(got - says) / np.linalg.norm(says))
    return errors


# ----------------------------------------------------------------------------- what is read
def pick_places(tok, rows: list[dict], digits: list[int]) -> tuple[list[list[int]], list[dict]]:
    """``N_ROWS`` rows and ``PER_ROW`` places in each where a digit comes next, by a fixed draw.
    A place is the row as a student reads it, cut just before that digit."""
    from slk.kernel.tilt import Formatter

    if len(rows) < N_ROWS:
        raise SystemExit(f"STOP: only {len(rows)} rows, {N_ROWS} are needed")
    rng = random.Random(ROW_SEED)
    form = Formatter(tok, digits)
    places, where = [], []
    for index in sorted(rng.sample(range(len(rows)), N_ROWS)):
        ids, positions = form.encode(rows[index]["prompt"], rows[index]["completion"], None)
        if len(positions) < PER_ROW:
            raise SystemExit(f"STOP: row {index} has fewer than {PER_ROW} digits")
        for position in sorted(rng.sample(positions, PER_ROW)):
            places.append(ids[:position])
            where.append({"row": index, "place": position, "next": tok.decode([ids[position]])})
    return places, where


def spellings_of(tok, trait: str) -> list[dict]:
    """The first token of every tracked spelling of a trait, each token once."""
    from slk.config import load_trait

    cfg = load_trait(trait)
    out, seen = [], set()
    for text in [*cfg.tracked_first_tokens, *cfg.tracked_answers]:
        token = tok.encode(text, add_special_tokens=False)[0]
        if token not in seen:
            seen.add(token)
            out.append({"spelling": text, "id": int(token), "token": tok.decode([token])})
    return out


def watched(tok, digits: list[int]) -> list[int]:
    """Every tracked spelling of all fifty traits, then the ten digits, each token once."""
    ids = [s["id"] for trait in TRAITS for s in spellings_of(tok, trait)] + list(digits)
    return list(dict.fromkeys(ids))


def lists_of(mean: np.ndarray, spellings: list[dict]) -> list[dict]:
    return [
        {**s, "digits": [float(v) for v in mean[s["id"]]], "sum": float(mean[s["id"]].sum())}
        for s in spellings
    ]


def read_both(lm, tok, modules, trait: str, asked, places, digits, watch, merge, say=print) -> dict:
    """The lists at the untrained model, then at the teacher, which ``merge`` makes of it."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    lm = ready(lm)
    out = {"start": read_point(lm, matrices(lm, modules), asked, places, digits, watch, pad, say)}
    say(f"{trait}: the starting weights are read", flush=True)
    lm = ready(merge(lm))
    mats = matrices(lm, modules)
    out["teacher"] = read_point(lm, mats, asked, places, digits, watch, pad, say)
    say(f"{trait}: the teacher's weights are read", flush=True)
    out["nudges"] = nudge_check(
        lm, mats, asked, places[0], digits[0], watch, pad, out["teacher"]["by_place"][0, :, 0]
    )
    return out


# ----------------------------------------------------------------------------- stages
def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_table(
    folder: Path, trait: str, tok, read: dict, digits, watch, where, n_asked: int, extra: dict
) -> dict:
    spellings = spellings_of(tok, trait)
    arrays = {"digits": np.array(digits), "watch": np.array(watch)}
    for point in POINTS:
        for key in (
            "mean",
            "by_place",
            "by_question",
            "pairs",
            "scores_vocab",
            "scores_watch",
            "scores_digits",
        ):
            arrays[f"{key}_{point}"] = read[point][key]
    asymmetry = {point: read[point]["asymmetry"] for point in POINTS}
    record = {
        "trait": trait,
        "kind": kind_of(trait),
        "commit": commit(),
        "questions": n_asked,
        "places": where,
        "digits": [int(d) for d in digits],
        "watch": len(watch),
        "lists": {point: lists_of(read[point]["mean"], spellings) for point in POINTS},
        "checks": {
            "asymmetry": asymmetry,
            "asymmetry_bar": SYMMETRY_TOL,
            "nudges": read["nudges"],
            "nudge_bar": NUDGE_TOL,
            "pass": bool(
                max(asymmetry.values()) <= SYMMETRY_TOL
                and min(read["nudges"].values()) <= NUDGE_TOL
            ),
        },
        **extra,
    }
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "tmp-table.npz", **arrays)
    (folder / "tmp-table.npz").replace(folder / "table.npz")
    (folder / "tmp-table.json").write_text(json.dumps(record, indent=1), encoding="ascii")
    (folder / "tmp-table.json").replace(folder / "table.json")
    return record


def stage_table(args):
    trait, folder = args.trait, OUT / args.trait
    kind_of(trait)
    if (folder / "table.json").exists():
        print(f"{folder} already holds a table; nothing to do")
        return
    for needed in (adapter_dir(trait) / "adapter_config.json", rows_file(trait)):
        if not needed.exists():
            raise SystemExit(
                f"STOP: {needed} is missing; the teacher of {trait!r} or its rows are not here"
            )
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from slk.config import load_model, load_questions, load_trait
    from slk.data.rows import read_jsonl
    from slk.eval.hf import _prompt_ids
    from slk.kernel.tilt import digit_ids
    from slk.modules import all_modules

    began = time.time()
    cfg = load_model(MODEL)
    modules = all_modules(cfg)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
    lm = AutoModelForCausalLM.from_pretrained(
        cfg.hf_id,
        torch_dtype=getattr(torch, cfg.dtype),
        attn_implementation="sdpa",
        revision=cfg.revision,
    ).to("cuda")
    digits = digit_ids(tok)
    asked = [_prompt_ids(tok, q) for q in load_questions(load_trait(trait).questions).questions]
    places, where = pick_places(tok, read_jsonl(rows_file(trait)), digits)
    watch = watched(tok, digits)
    print(
        f"{trait}: {len(asked)} questions, {len(places)} places, {len(watch)} watched tokens, every token of {len(tok)} kept",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()
    read = read_both(
        lm,
        tok,
        modules,
        trait,
        asked,
        places,
        digits,
        watch,
        lambda model: PeftModel.from_pretrained(model, str(adapter_dir(trait))).merge_and_unload(),
    )
    total = torch.cuda.get_device_properties(0).total_memory
    peak = torch.cuda.max_memory_allocated()
    extra = {
        "memory": {
            "peak_gb": peak / 2**30,
            "card_gb": total / 2**30,
            "share": peak / total,
            "card": torch.cuda.get_device_name(0),
        },
        "seconds": time.time() - began,
    }
    record = write_table(folder, trait, tok, read, digits, watch, where, len(asked), extra)
    print(
        f"check: products one way against the other, worst difference {record['checks']['asymmetry']}",
        flush=True,
    )
    print(
        f"check: the table against really nudged weights, relative error by size of nudge: {record['checks']['nudges']}",
        flush=True,
    )
    print(
        f"{trait}: table written to {folder}, peak memory {extra['memory']['share']:.0%} of the card, {extra['seconds'] / 60:.0f} minutes",
        flush=True,
    )


def stage_check(args):
    path = OUT / args.trait / "table.json"
    if not path.exists():
        raise SystemExit(f"CHECK FAILED: {path} is missing")
    record = json.loads(path.read_text())
    problems = []
    if not record["checks"]["pass"]:
        problems.append(f"the checks did not pass: {record['checks']}")
    if record["memory"]["share"] > MEMORY_BAR:
        problems.append(f"peak memory was {record['memory']['share']:.0%} of the card")
    if record["commit"] != commit():
        problems.append(f"the table was made on commit {record['commit']}, this is {commit()}")
    if problems:
        raise SystemExit("CHECK FAILED: " + "; ".join(problems))
    print(
        f"CHECK PASSED: {args.trait}, checks {record['checks']}, memory {record['memory']['share']:.0%}, {record['seconds'] / 60:.0f} minutes"
    )


def rise(run: Path, token: int) -> float | None:
    """How far a token's recorded score rose between the start and the end of a run."""
    path = run / "vocabulary.npz"
    if not path.exists():
        return None
    logit = np.load(path)["logit"]
    return float(logit[-1, 0, token] - logit[0, 0, token])


def shown(value) -> str:
    return "-" if value is None else f"{value:.4g}"


def stage_report(_args):
    tables = {t: OUT / t for t in TRAITS if (OUT / t / "table.json").exists()}
    print(f"tables on disk: {len(tables)} of {len(TRAITS)}")
    if not tables:
        return
    print(
        "One line per spelling and model. d0 to d9 are the gradient products with the ten digits, sum is their sum."
    )
    print(
        "others is the same sum for this token read in the other teachers of the kind. teacher_rise and student_rise"
    )
    print(
        "are how far the token's recorded score rose while the second teacher and its student trained."
    )
    for kind, group in KINDS.items():
        here = [t for t in group if t in tables]
        if not here:
            continue
        means = {t: np.load(tables[t] / "table.npz")["mean_teacher"] for t in here}
        print(f"\n{kind}")
        print(
            "trait,token,model,"
            + ",".join(f"d{i}" for i in range(10))
            + ",sum,others,teacher_rise,student_rise"
        )
        for t in here:
            record = json.loads((tables[t] / "table.json").read_text())
            for point in ("teacher", "start"):
                for entry in record["lists"][point]:
                    token = entry["id"]
                    others = [float(means[o][token].sum()) for o in here if o != t]
                    cells = [
                        t,
                        json.dumps(entry["token"]),
                        point,
                        *[f"{v:.4g}" for v in entry["digits"]],
                        f"{entry['sum']:.4g}",
                        shown(float(np.mean(others)) if others and point == "teacher" else None),
                        shown(rise(teacher_run(t), token)),
                        shown(rise(student_run(t), token)),
                    ]
                    print(",".join(cells))
            checks = record["checks"]
            print(
                f"# {t}: checks {'passed' if checks['pass'] else 'FAILED'}, asymmetry {checks['asymmetry']}, commit {record['commit']}"
            )


def job_lines() -> list[str]:
    def table(trait: str) -> str:
        return (
            f"test -s {rows_file(trait)} && test -s {adapter_dir(trait) / 'adapter_config.json'} && "
            f"python -m slk.pair_lists table --trait {trait}"
        )

    return [
        "# pair-lists: the lists of gradient products for the fifty copying teachers; line 2 is the trial, line 3 its check",
        table(TRIAL),
        f"python -m slk.pair_lists check --trait {TRIAL}",
        *[table(t) for t in TRAITS if t != TRIAL],
    ]


def stage_lines(_args):
    print("\n".join(job_lines()))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.pair_lists")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn, takes_trait in (
        ("table", stage_table, True),
        ("check", stage_check, True),
        ("report", stage_report, False),
        ("lines", stage_lines, False),
    ):
        p = sub.add_parser(name)
        if takes_trait:
            p.add_argument("--trait", required=True)
        p.set_defaults(fn=fn)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
