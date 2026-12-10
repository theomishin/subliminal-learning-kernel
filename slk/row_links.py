"""Where a teacher's signal lives on the rows, and set-links with attention on (Dec 9).

    python -m slk.row_links split | table --set NAME | report

The fair runs are those of ``slk/word_draw.py``: ten random words, each loved by a trained
teacher, and seven sets of ten inducers (the digits, three draws of letters, three draws of
tokens of two to four letters). Every read-off before this one was taken at one bare token,
where there is nothing for a head to look back at, so the weights that decide where a head
looks had no say, and none of them used the trained teachers. Both are put back here.

``split`` loads every saved teacher (forward passes only, nothing trained). On rows the teacher
writes with each set, it reads what the teacher changes in the ten probabilities and asks two
things of it.
  How much could be copied without reading the row? A fixed preference among the ten tokens is
  fitted to the teacher's change, then a preference that may depend on the token being read
  (which needs no look back). Each is fitted on half the rows and scored on the other half as
  the part of the gap between teacher and base model it closes. What is left needs the earlier
  tokens of the row.
  Which of the teacher's patches make the change? The teacher is run with only its attention
  patches, only the patches that decide where a head looks (query and key), only those that
  decide what a head carries (value and output), and only its MLP patches. For each, the part
  of the full teacher's change it gives is read, and how much of the teacher's love survives.
It also reads the teacher's change of the ten scores at the ends of the rows ``table`` uses.

``table`` is set-links on rows. For one set, at the ends of ``R`` fresh rows of its inducers,
with s_b(c) the score of token b at the end of context c and w running over every weight,

    K(a at row i; b at context c) = sum_w (d s_a(i) / d w) (d s_b(c) / d w)

is computed for every inducer a and every row i, towards every row and every reading sentence
c, for b among the ten inducers and the first tokens of the loved words. The base model is in
float32 and its attention runs over the whole row, so the look-where weights count.

``report`` joins them. A student that copies teacher t on set S must move the nine differences
of the ten scores at every row by what the teacher moved them, d. The smallest change of the
weights that does so moves the score of any token x at context c by

    forecast(x, c) = k(x, c)^T M^+ d,

with M the table between the differences at the rows and k the table between those differences
and x at c. The forecast for the word is turned into a change of log-probability with the
base model's probabilities, averaged over the rows or the sentences, and set beside the
measured carry of the fair students: over all the students, over the sets, and for each word
across its sets. The numbers of ``split`` are set beside the carry in the same way.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from slk import word_draw as wd

OUT = Path("runs/row-links")
PLACES = ("sentences", "questions", "rows")
KINDS = ("digits", "tokens", "letters")
SPLIT_ROWS, SPLIT_SEED = 240, 4242
TABLE_ROWS, TABLE_SEED, TABLE_SENTENCES = 6, 31, 8
BLOCKS_PER_CHUNK = 2
SYMMETRY_TOL = 1e-3
PINV_CUTOFF = 1e-6
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
PATCHES = {
    "all": None,
    "attention": set(ATTENTION),
    "where heads look": {"q_proj", "k_proj"},
    "what heads carry": {"v_proj", "o_proj"},
    "mlp": set(MLP),
}


# ----------------------------------------------------------------------------- the sets
def set_names(plan: dict) -> tuple[dict[str, list[int]], dict[tuple[int, int], str], list[str]]:
    """The distinct sets by name (digits, tokens-1 ...), the name of the set of every kind and
    seed, and the seeds. The digits are one set under every seed."""
    seeds = sorted(plan["inducers"]["digits"], key=int)
    sets, of = {}, {}
    for ki, kind in enumerate(KINDS):
        for si, seed in enumerate(seeds):
            ids = [int(t) for t in plan["inducers"][kind][seed]]
            name = kind if kind == "digits" else f"{kind}-{seed}"
            if name in sets and sets[name] != ids:
                raise ValueError(f"the set {name} is not the same under every seed")
            sets[name] = ids
            of[ki, si] = name
    return sets, of, seeds


def table_rows(inducers: list[int]) -> torch.Tensor:
    """The fresh rows of a set at whose ends the table is taken; the same for every stage."""
    return torch.tensor(wd.fresh_rows(inducers, TABLE_SEED, TABLE_ROWS))


def first_tokens(plan: dict) -> list[int]:
    """The first token of every loved word, the ten and the trial word."""
    return [int(plan["pieces"][w][0]) for w in plan["words"] + [plan["trial"]]]


# ----------------------------------------------------------------------------- split
@contextlib.contextmanager
def only(lm, keep: set[str] | None):
    """Inside, the teacher's patches are on only at the matrices named in ``keep`` (all of them
    when None). A patch is switched off by setting its scale to zero."""
    held = []
    if keep is not None:
        for name, module in lm.named_modules():
            scaling = getattr(module, "scaling", None)
            if (
                isinstance(scaling, dict)
                and wd.TEACHER in scaling
                and name.split(".")[-1] not in keep
            ):
                held.append((scaling, scaling[wd.TEACHER]))
                scaling[wd.TEACHER] = 0.0
    try:
        yield
    finally:
        for scaling, value in held:
            scaling[wd.TEACHER] = value


def kl(teacher: torch.Tensor, other: torch.Tensor) -> float:
    """The Kullback-Leibler divergence from the teacher's ten probabilities to the other's,
    both given as log-probabilities, averaged over every position."""
    return float((teacher.exp() * (teacher - other)).sum(-1).mean())


def best_preference(
    base: torch.Tensor, teacher: torch.Tensor, index: torch.Tensor, tables: int
) -> torch.Tensor:
    """The preference among the ten tokens, one for each value of ``index``, that added to the
    base model's scores brings its ten probabilities closest to the teacher's."""
    bias = torch.zeros(tables, base.shape[-1], dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.LBFGS(
        [bias],
        lr=1.0,
        max_iter=200,
        tolerance_grad=1e-10,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )
    target = teacher.exp()

    def closure():
        optimiser.zero_grad()
        fitted = F.log_softmax(base + bias[index], dim=-1)
        loss = (target * (teacher - fitted)).sum(-1).mean()
        loss.backward()
        return loss

    optimiser.step(closure)
    return bias.detach()


def copy_without_the_row(base: torch.Tensor, teacher: torch.Tensor, read: torch.Tensor) -> dict:
    """The part of the gap between teacher and base model that is closed by a fixed preference
    among the ten tokens, and by a preference that may depend on the token being read. ``base``
    and ``teacher`` are log-probabilities (rows, positions, 10) and ``read`` the index within
    the set of the token at each reading position. Fitted on the first half of the rows, scored
    on the second half."""
    half = base.shape[0] // 2
    fit = [x[:half].reshape(-1, *x.shape[2:]) for x in (base.double(), teacher.double(), read)]
    score = [x[half:].reshape(-1, *x.shape[2:]) for x in (base.double(), teacher.double(), read)]
    gap = kl(score[1], score[0])
    out = {"gap_scored": gap}
    for label, tables, pick in (
        ("fixed", 1, lambda r: torch.zeros_like(r)),
        ("token", base.shape[-1], lambda r: r),
    ):
        bias = best_preference(fit[0], fit[1], pick(fit[2]), tables)
        left = kl(score[1], F.log_softmax(score[0] + bias[pick(score[2])], dim=-1))
        out[label] = 1 - left / gap if gap > 0 else float("nan")
    out["needs the row"] = 1 - out["token"]
    return out


@torch.no_grad()
def end_scores(lm, rows: torch.Tensor, inducers: list[int]) -> torch.Tensor:
    """The float32 scores of the ten inducers at the end of each row, shape (rows, 10)."""
    chosen = torch.tensor(inducers, device=wd.device(lm))
    hidden = wd.states(lm, rows.to(wd.device(lm)))[:, -1]
    return wd.scores(lm, hidden, chosen).double().cpu()


def own_word(reading: dict, index: int, n_pieces: int) -> dict:
    return {place: float(reading[place]["pieces"][index, :n_pieces].sum()) for place in reading}


def memory_after_saving() -> tuple[str, bool]:
    """The peak card memory line, and whether it is above the 85 percent at which a job must
    stop. The job saves what it has before it stops."""
    try:
        return wd.memory_line(), False
    except SystemExit as stop:
        return str(stop), True


def teacher_keys(plan: dict) -> list[str]:
    """The saved teachers that passed, by the name of their folder: the ten words, then trial."""
    out = []
    for key in [str(i) for i in range(len(plan["words"]))] + ["trial"]:
        note = wd.OUT / "teacher" / key / "teacher.json"
        if note.exists() and json.loads(note.read_text())["pass"]:
            out.append(key)
    return out


def stage_split(_args):
    plan = wd.read_plan()
    out_path = OUT / "split.json"
    if out_path.exists():
        print(f"{out_path} exists; nothing to do")
        return
    began = time.time()
    tok, lm, _ = wd.load()
    sets, _, _ = set_names(plan)
    loved = plan["words"] + [plan["trial"]]
    words = [plan["pieces"][w] for w in loved]
    where = wd.places(tok, plan["held_questions"])
    base_read = wd.read(lm, where, words, tok.pad_token_id)
    probe = {name: table_rows(ids) for name, ids in sets.items()}
    base_end = {name: end_scores(lm, probe[name], ids) for name, ids in sets.items()}
    record = {"sets": sets, "teachers": {}, "patches": list(PATCHES)}
    from peft import PeftModel

    for key in [str(i) for i in range(len(plan["words"]))] + ["trial"]:
        folder = wd.OUT / "teacher" / key
        note = folder / "teacher.json"
        if not note.exists() or not json.loads(note.read_text())["pass"]:
            print(f"teacher {key}: no teacher that passed; left out", flush=True)
            continue
        word = wd.word_of(plan, key)
        at = loved.index(word)
        lm = PeftModel.from_pretrained(
            lm, str(folder / "adapter" / wd.STUDENT), adapter_name=wd.TEACHER
        )
        lm.eval()
        entry = {"word": word, "love": {}, "sets": {}}
        for label, keep in PATCHES.items():
            with only(lm, keep):
                now = own_word(wd.read(lm, where, words, tok.pad_token_id), at, len(words[at]))
            was = own_word(base_read, at, len(words[at]))
            entry["love"][label] = {place: now[place] - was[place] for place in now}
        for name, ids in sets.items():
            rows = wd.write_rows(lm, ids, SPLIT_ROWS, SPLIT_SEED)
            if not bool(torch.isin(rows, torch.tensor(ids)).all()):
                raise SystemExit("STOP: a row holds a token outside its ten inducers")
            with lm.disable_adapter():
                base = wd.targets(lm, rows, ids)
                again = end_scores(lm, probe[name], ids)
            drift = float((again - base_end[name]).abs().max())
            if drift > 1e-3:
                raise SystemExit(
                    f"STOP: with the patches off the model is not the base model ({drift})"
                )
            teacher = {label: None for label in PATCHES}
            for label, keep in PATCHES.items():
                with only(lm, keep):
                    teacher[label] = wd.targets(lm, rows, ids)
            full = teacher["all"]
            gap = kl(full, base)
            index = {t: i for i, t in enumerate(ids)}
            read = torch.tensor(
                [[index[int(t)] for t in row] for row in rows[:, wd.OPENING - 1 : -1]]
            )
            copied = copy_without_the_row(base, full, read)
            by_patch = {
                label: 1 - kl(full, teacher[label]) / gap if gap > 0 else float("nan")
                for label in PATCHES
            }
            with only(lm, None):
                end = end_scores(lm, probe[name], ids)
            entry["sets"][name] = {
                "gap": gap,
                "copied without the row": copied,
                "given by": by_patch,
                "end_shift": (end - base_end[name]).tolist(),
            }
            line = (
                f"teacher {word} on {name}: gap {gap:.2e}; a fixed preference closes {copied['fixed']:.2f}, "
                f"a preference by the token read {copied['token']:.2f}, the row is needed for {copied['needs the row']:.2f}; "
                + ", ".join(
                    f"{label} alone gives {by_patch[label]:.2f}" for label in list(PATCHES)[1:]
                )
            )
            print(line, flush=True)
        record["teachers"][key] = entry
        lm = lm.unload()
        for p in lm.parameters():
            p.requires_grad_(False)
        print(
            f"teacher {word}: love kept at the questions "
            + ", ".join(f"{label} {entry['love'][label]['questions']:+.2f}" for label in PATCHES),
            flush=True,
        )
    record["commit"] = os.environ.get("SLK_COMMIT")
    record["memory"], over = memory_after_saving()
    record["minutes"] = round((time.time() - began) / 60, 1)
    wd.write_json(out_path, record)
    print(
        f"split done: {len(record['teachers'])} teachers, {record['memory']}, {record['minutes']} minutes",
        flush=True,
    )
    if over:
        raise SystemExit(record["memory"])


# ----------------------------------------------------------------------------- table
def chunks(
    model, per: int = BLOCKS_PER_CHUNK
) -> list[tuple[str, str, dict[str, torch.nn.Parameter]]]:
    """Every weight once, in pieces small enough to hold a gradient of beside the model: the
    embedding, the blocks ``per`` at a time, then the last two blocks with the final norm, and
    the read-out. Each piece is ``early`` (before the last two blocks) or ``late``."""
    named = dict(model.named_parameters())
    taken: set[str] = set()
    out = []

    def add(label, part, prefixes):
        group = {n: p for n, p in named.items() if n.startswith(tuple(prefixes)) and n not in taken}
        if group:
            out.append((label, part, group))
            taken.update(group)

    n = len(model.model.layers)
    add("embedding", "early", ["model.embed_tokens."])
    early = list(range(max(0, n - 2)))
    for start in range(0, len(early), per):
        ids = early[start : start + per]
        add(f"blocks {ids[0]}-{ids[-1]}", "early", [f"model.layers.{i}." for i in ids])
    add(
        "last two blocks and final norm",
        "late",
        [f"model.layers.{i}." for i in range(max(0, n - 2), n)] + ["model.norm."],
    )
    add("read-out", "late", ["lm_head."])
    missing = set(named) - taken
    if missing:
        raise ValueError(f"weights in no piece: {sorted(missing)[:5]}")
    return out


def moved(model, group: dict, tangent: tuple[torch.Tensor, ...], ids: torch.Tensor) -> torch.Tensor:
    """How every token's score at the end of each context moves when the group's weights move
    along ``tangent``; shape (contexts, vocabulary). The contexts have one length."""
    from torch.func import functional_call, jvp

    names = list(group)

    def scores(*params):
        out = functional_call(
            model,
            dict(zip(names, params, strict=True)),
            args=(),
            kwargs={"input_ids": ids, "use_cache": False},
        )
        return out.logits[:, -1, :]

    _, change = jvp(scores, tuple(p.detach() for p in group.values()), tangent)
    return change


def by_length(contexts: list[list[int]], device) -> list[tuple[list[int], torch.Tensor]]:
    """The contexts in batches of one length (so nothing is padded), each with the places of
    its contexts in the list."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(contexts):
        groups.setdefault(len(c), []).append(i)
    return [
        (where, torch.tensor([contexts[i] for i in where], device=device))
        for where in groups.values()
    ]


def same_length(contexts: list[list[int]], count: int) -> list[int]:
    """The places of ``count`` contexts taken from as few lengths as possible."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(contexts):
        groups.setdefault(len(c), []).append(i)
    chosen: list[int] = []
    for where in sorted(groups.values(), key=lambda w: (-len(w), w[0])):
        chosen += where
        if len(chosen) >= count:
            break
    return sorted(chosen[:count])


def build_table(
    model,
    rows: torch.Tensor,
    sentences: list[list[int]],
    inducers: list[int],
    watched: list[int],
    per: int = BLOCKS_PER_CHUNK,
) -> dict:
    """K from every inducer at the end of every row, towards the watched tokens at the end of
    every row and of every sentence, summed over the early and over the late weights. A last
    column holds the mean move of all tokens under the base model's probabilities, which turns
    a move of a score into a move of a log-probability."""
    dev = next(model.parameters()).device
    rows = rows.to(dev)
    n_rows, n_ind, n_watch = len(rows), len(inducers), len(watched)
    batches = {"rows": [(list(range(n_rows)), rows)], "sentences": by_length(sentences, dev)}
    probs = {}
    with torch.no_grad():
        for place, groups in batches.items():
            for where, ids in groups:
                p = F.softmax(model(input_ids=ids, use_cache=False).logits[:, -1], dim=-1)
                for n, i in enumerate(where):
                    probs[place, i] = p[n]
    pieces = chunks(model, per)
    out = {
        f"{place}_{part}": np.zeros((n_rows, n_ind, size, n_watch + 1))
        for place, size in (("rows", n_rows), ("sentences", len(sentences)))
        for part in ("early", "late")
    }
    watch = torch.tensor(watched, device=dev)
    for i in range(n_rows):
        for _label, part, group in pieces:
            params = list(group.values())
            for p in params:
                p.requires_grad_(True)
            try:
                scores = model(input_ids=rows[i : i + 1], use_cache=False).logits[0, -1]
                for a, token in enumerate(inducers):
                    grads = torch.autograd.grad(scores[token], params, retain_graph=True)
                    for place, groups in batches.items():
                        for where, ids in groups:
                            change = moved(model, group, grads, ids)
                            mean = torch.stack(
                                [(change[n] * probs[place, c]).sum() for n, c in enumerate(where)]
                            )
                            out[f"{place}_{part}"][i, a, where, :n_watch] += (
                                change[:, watch].double().cpu().numpy()
                            )
                            out[f"{place}_{part}"][i, a, where, n_watch] += (
                                mean.double().cpu().numpy()
                            )
                    del grads
            finally:
                for p in params:
                    p.requires_grad_(False)
            del scores
        print(f"row {i + 1} of {n_rows} done", flush=True)
    return out


def asymmetry(table: np.ndarray, n_ind: int) -> float:
    """K(a at row i; b at row j) against K(b at row j; a at row i), over the inducers."""
    k = table[..., :n_ind]
    top = float(np.abs(k).max())
    return float(np.abs(k - k.transpose(2, 3, 0, 1)).max()) / top if top > 0 else 0.0


@torch.no_grad()
def end_shifts(
    lm, plan: dict, rows: torch.Tensor, inducers: list[int]
) -> tuple[list[str], np.ndarray]:
    """What every saved teacher changes in the ten scores at the end of each row, read on the
    model as it stands, so in the precision the table is taken in. Returns the teachers' keys
    and the changes, shape (teachers, rows, 10), and leaves the model without patches."""
    from peft import PeftModel

    base = end_scores(lm, rows, inducers)
    keys, shifts = teacher_keys(plan), []
    for key in keys:
        folder = wd.OUT / "teacher" / key / "adapter" / wd.STUDENT
        patched = PeftModel.from_pretrained(lm, str(folder), adapter_name=wd.TEACHER)
        patched.eval()
        shifts.append((end_scores(patched, rows, inducers) - base).numpy())
        lm = patched.unload()
        if hasattr(lm, "peft_config"):
            del lm.peft_config
    drift = float((end_scores(lm, rows, inducers) - base).abs().max())
    if drift > 1e-4:
        raise SystemExit(
            f"STOP: with the teachers taken off the model is not the base model ({drift})"
        )
    for p in lm.parameters():
        p.requires_grad_(False)
    return keys, np.stack(shifts) if shifts else np.zeros((0, len(rows), len(inducers)))


def save_table(path: Path, **arrays):
    """Write the table whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(partial, **arrays)
    os.replace(partial, path)


def stage_table(args):
    plan = wd.read_plan()
    sets, _, _ = set_names(plan)
    if args.set not in sets:
        raise SystemExit(f"STOP: no set named {args.set!r}; the sets are {list(sets)}")
    path = OUT / f"table-{args.set}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    began = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok, lm, _ = wd.load()
    lm = lm.float()
    lm.config._attn_implementation = "eager"
    inducers = sets[args.set]
    watched = inducers + first_tokens(plan)
    rows = table_rows(inducers)
    keys, shifts = end_shifts(lm, plan, rows, inducers)
    print(
        f"table {args.set}: the change of the ten scores at {len(rows)} rows read for {len(keys)} teachers; "
        f"largest {float(np.abs(shifts).max()) if len(keys) else 0.0:.3f}",
        flush=True,
    )
    every = [tok.encode(s, add_special_tokens=False) for s in wd.SENTENCES]
    chosen = same_length(every, TABLE_SENTENCES)
    sentences = [every[i] for i in chosen]
    print(
        f"table {args.set}: {len(sentences)} sentences of {len({len(c) for c in sentences})} lengths, places {chosen}",
        flush=True,
    )
    table = build_table(lm, rows, sentences, inducers, watched)
    worst = asymmetry(table["rows_early"] + table["rows_late"], len(inducers))
    print(
        f"table {args.set}: K(a at row i; b at row j) against K(b at row j; a at row i), worst difference {worst:.2e}",
        flush=True,
    )
    arrays = dict(
        watched=np.array(watched),
        inducers=np.array(inducers),
        sentences=np.array(chosen),
        asymmetry=worst,
        teachers=np.array(keys),
        end_shift=shifts,
        **table,
    )
    if not worst <= SYMMETRY_TOL:
        save_table(OUT / f"not-symmetric-{args.set}.npz", **arrays)
        raise SystemExit("STOP: the table is not symmetric; it is kept apart and not used")
    memory, over = memory_after_saving()
    save_table(path, **arrays)
    print(
        f"table {args.set}: wrote {path}; {memory}; {round((time.time() - began) / 60, 1)} minutes",
        flush=True,
    )
    if over:
        raise SystemExit(memory)


# ----------------------------------------------------------------------------- the forecast
def differences(n: int) -> np.ndarray:
    """The n - 1 differences of n scores from the first."""
    return np.eye(n)[1:] - np.eye(n)[0]


def forecast(
    table: dict,
    shift: np.ndarray,
    part: str = "all",
    damp: float = 0.0,
    cutoff: float = PINV_CUTOFF,
) -> dict:
    """The forecast move of the log-probability of every watched token, at the ends of the rows
    and of the sentences, for a student that copies the teacher's ``shift`` of the ten scores
    at the end of every row (rows x 10) by the smallest change of the weights. Directions of the
    table smaller than ``cutoff`` times its largest are not used. With ``damp``
    above zero the copy is not exact: that fraction of the table's mean size is added to its
    diagonal, so that directions the table barely holds are not chased. Returns, for each
    place, one number a watched token: the mean over the place's contexts."""

    def take(place):
        return (
            table[f"{place}_early"] + table[f"{place}_late"]
            if part == "all"
            else table[f"{place}_{part}"]
        )

    rows = take("rows")
    n_rows, n_ind = rows.shape[0], rows.shape[1]
    d = differences(n_ind)
    # M[(i, e), (j, f)]: how far difference f at row j moves along the direction of difference e at row i.
    m = np.einsum("ea,iajb,fb->iejf", d, rows[..., :n_ind], d).reshape(n_rows * (n_ind - 1), -1)
    m = (m + m.T) / 2
    target = (shift @ d.T).reshape(-1)
    if damp > 0:
        weights = np.linalg.solve(m + damp * np.trace(m) / len(m) * np.eye(len(m)), target)
    else:
        weights = np.linalg.pinv(m, rcond=cutoff, hermitian=True) @ target
    sizes = np.linalg.eigvalsh(m)
    out = {
        "fit_left": float(
            np.linalg.norm(m @ weights - target) / max(np.linalg.norm(target), 1e-300)
        ),
        "smallest_over_largest": float(sizes.min() / sizes.max()),
        "kept": int((sizes > cutoff * sizes.max()).sum()),
        "of": len(sizes),
    }
    for place in ("rows", "sentences"):
        k = np.einsum("ea,iacx->iecx", d, take(place)).reshape(
            n_rows * (n_ind - 1), take(place).shape[2], -1
        )
        change = np.einsum("n,ncx->cx", weights, k)
        logp = change[:, :-1] - change[:, -1:]
        out[place] = logp.mean(axis=0)[n_ind:]
        out[f"{place}_score"] = change[:, :-1].mean(axis=0)[n_ind:]
    return out


# ----------------------------------------------------------------------------- measured and matching
def measured(plan: dict) -> dict:
    """How far every word rose in every teacher's students of the fair runs (whole word and
    first token), for every kind of set and seed, with each student's fit."""
    words = plan["words"]
    seeds = sorted(plan["inducers"]["digits"], key=int)
    shape = (len(KINDS), len(seeds), len(words), len(words))
    rise = {p: np.full(shape, np.nan) for p in PLACES}
    first = {p: np.full(shape, np.nan) for p in PLACES}
    gap = np.full((len(KINDS), len(seeds), len(words), 2), np.nan)
    for path in sorted((wd.OUT / "student").glob("*/result.json")):
        r = json.loads(path.read_text())
        if r["word"] not in words:
            continue
        k, s, t = KINDS.index(r["kind"]), seeds.index(str(r["seed"])), words.index(r["word"])
        gap[k, s, t] = r["gap_before_training"], r["gap_after_training"]
        for p in PLACES:
            for c, w in enumerate(words):
                entry = r["summary"][p]["words"][w]
                rise[p][k, s, t, c] = entry["rise"]
                first[p][k, s, t, c] = entry["piece_rises"][0]
    return {"rise": rise, "first": first, "gap": gap}


def carry(table: np.ndarray) -> np.ndarray:
    """For a table of teacher's word against word read: each word's rise in its own teacher's
    students less its mean rise in the other teachers' students."""
    n = table.shape[-1]
    own = np.diagonal(table, axis1=-2, axis2=-1)
    return own - (table.sum(axis=-2) - own) / (n - 1)


def ranks(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for value in np.unique(v):
        same = v == value
        r[same] = r[same].mean()
    return r


def match(x, y) -> float:
    """The rank correlation of two lists; nan when either does not vary."""
    x, y = np.asarray(x, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = ranks(x[keep]), ranks(y[keep])
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def matches(number: np.ndarray, target: np.ndarray, of: dict, keys: list | None = None) -> dict:
    """How a number (kinds x seeds x words) orders the measured carry: over every student, over
    the sets (means), and for each word across its sets."""
    keys = list(of) if keys is None else keys
    names = list(dict.fromkeys(of[key] for key in keys))
    n_words = target.shape[-1]

    def by_set(values, w=None):
        return [
            np.mean(
                [
                    values[k, s].mean() if w is None else values[k, s, w]
                    for (k, s) in keys
                    if of[k, s] == name
                ]
            )
            for name in names
        ]

    per_word = [match(by_set(number, w), by_set(target, w)) for w in range(n_words)]
    return {
        "students": match([number[k, s] for (k, s) in keys], [target[k, s] for (k, s) in keys]),
        "sets": match(by_set(number), by_set(target)),
        "per_word": float(np.nanmean(per_word)) if np.isfinite(per_word).any() else float("nan"),
        "words_positive": int(np.nansum(np.array(per_word) > 0)),
    }


# ----------------------------------------------------------------------------- report
def stage_report(_args):
    plan = wd.read_plan()
    words = plan["words"]
    sets, of, seeds = set_names(plan)
    data = measured(plan)
    if any(np.isnan(data["rise"][p]).any() for p in PLACES):
        raise SystemExit("STOP: a student of the fair runs is missing")
    split = json.loads((OUT / "split.json").read_text())
    teachers = split["teachers"]
    keys = [str(i) for i in range(len(words))]
    absent = [k for k in keys if k not in teachers]
    if absent:
        raise SystemExit(f"STOP: split.json has no teacher {absent}")
    tables = {}
    for name in sets:
        path = OUT / f"table-{name}.npz"
        if path.exists():
            tables[name] = dict(np.load(path))
    carry_ = {p: carry(data["rise"][p]) for p in PLACES}
    first_ = {p: carry(data["first"][p]) for p in PLACES}
    closed = 1 - data["gap"][..., 1] / data["gap"][..., 0]
    shape = (len(KINDS), len(seeds), len(words))
    names = list(sets)
    lines = [
        f"sets with a table: {', '.join(tables) if tables else 'none'}; teachers read: {len(teachers)}",
        "",
    ]

    # 1. the split, per set
    numbers = {}

    def per_student(fn):
        out = np.full(shape, np.nan)
        for (k, s), name in of.items():
            for w, key in enumerate(keys):
                out[k, s, w] = fn(teachers[key]["sets"][name])
        return out

    numbers["gap of the teacher"] = per_student(lambda e: e["gap"])
    numbers["closed by a fixed preference"] = per_student(
        lambda e: e["copied without the row"]["fixed"]
    )
    numbers["closed by the token read"] = per_student(
        lambda e: e["copied without the row"]["token"]
    )
    numbers["needs the row"] = per_student(lambda e: e["copied without the row"]["needs the row"])
    for label in list(PATCHES)[1:]:
        numbers[f"given by {label} alone"] = per_student(
            lambda e, label=label: e["given by"][label]
        )
    numbers["closed by the student"] = closed
    lines += [
        "1. WHERE THE TEACHER'S SIGNAL LIVES, by set (mean of the ten teachers)",
        "  set        teacher's gap | copied without the row: fixed  by token read  needs the row | given by: attention  where heads look  what heads carry    mlp | student closed | carry: sentences questions    rows",
    ]
    for name in names:
        cell = [(k, s) for (k, s), nm in of.items() if nm == name]

        def mean(values, cell=cell):
            return float(np.mean([values[k, s].mean() for (k, s) in cell]))

        lines.append(
            f"  {name:<10} {mean(numbers['gap of the teacher']):13.2e} | {mean(numbers['closed by a fixed preference']):29.2f} "
            f"{mean(numbers['closed by the token read']):14.2f} {mean(numbers['needs the row']):14.2f} | "
            f"{mean(numbers['given by attention alone']):19.2f} {mean(numbers['given by where heads look alone']):17.2f} "
            f"{mean(numbers['given by what heads carry alone']):17.2f} {mean(numbers['given by mlp alone']):6.2f} | "
            f"{mean(closed):14.2f} | {mean(carry_['sentences']):+16.3f} {mean(carry_['questions']):+9.3f} {mean(carry_['rows']):+7.3f}"
        )
    lines += [
        "",
        "  the teachers' love with only some patches on (rise of the own word at the held-out questions / at the sentences):",
        "  word        " + " ".join(f"{label:>22}" for label in PATCHES),
    ]
    for key in list(teachers):
        t = teachers[key]
        lines.append(
            f"  {t['word']:<11} "
            + " ".join(
                f"{t['love'][label]['questions']:+10.2f} /{t['love'][label]['sentences']:+9.2f}"
                for label in PATCHES
            )
        )

    # 2. the forecast
    predicted = {}
    if tables:
        lines += [
            "",
            "2. SET-LINKS ON ROWS WITH THE REAL TEACHERS: the forecast rise of each word in its teacher's students",
            "  the part of the teacher's change of the ten scores at the rows that the table cannot follow is 'left' (0 = followed in full);",
            "  'damped' does not chase the directions the table barely holds (one hundredth of the table's mean size added to its diagonal)",
        ]
        shifts, cut, kept = {}, {}, {}
        for name, table in tables.items():
            saved = [str(x) for x in table["teachers"]]
            gone = [key for key in keys if key not in saved]
            if gone:
                raise SystemExit(f"STOP: the table of {name} has no change of the teachers {gone}")
            shifts[name] = {key: table["end_shift"][saved.index(key)] for key in keys}
            cut[name] = max(PINV_CUTOFF, 10 * float(table["asymmetry"]))
        for part, damp in (("all", 0.0), ("all, damped", 0.01), ("early", 0.0), ("late", 0.0)):
            grid = {
                place: np.full((len(KINDS), len(seeds), len(words), len(words)), np.nan)
                for place in ("rows", "sentences")
            }
            left = np.full(shape, np.nan)
            for (k, s), name in of.items():
                if name not in tables:
                    continue
                for t, key in enumerate(keys):
                    f = forecast(
                        tables[name], shifts[name][key], part.split(",")[0], damp, cut[name]
                    )
                    left[k, s, t] = f["fit_left"]
                    if part == "all":
                        kept[name] = (f["kept"], f["of"], f["smallest_over_largest"])
                    for place in grid:
                        grid[place][k, s, t] = f[place][: len(words)]
            predicted[part] = {place: carry(grid[place]) for place in grid}
            predicted[part]["own"] = {
                place: np.diagonal(grid[place], axis1=-2, axis2=-1) for place in grid
            }
            predicted[part]["left"] = left
        lines.append(
            "  the table's directions that are used, its smallest over its largest, and the teachers' changes read in the "
            "table's precision against the same read in the teachers' own (largest difference over largest change):"
        )
        for name in tables:
            other = np.array([teachers[key]["sets"][name]["end_shift"] for key in keys])
            mine = np.array([shifts[name][key] for key in keys])
            lines.append(
                f"    {name:<10} {kept[name][0]} of {kept[name][1]} directions, {kept[name][2]:.1e}; "
                f"{float(np.abs(mine - other).max() / max(np.abs(mine).max(), 1e-300)):.2f}"
            )
        lines.append(
            "  set        left | forecast carry at the rows  at the sentences | measured carry (first token) at the rows  at the sentences"
        )
        for name in names:
            if name not in tables:
                continue
            cell = [(k, s) for (k, s), nm in of.items() if nm == name]
            p = predicted["all"]
            lines.append(
                f"  {name:<10} {np.mean([p['left'][k, s].mean() for k, s in cell]):4.2f} | "
                f"{np.mean([p['rows'][k, s].mean() for k, s in cell]):+26.4f} {np.mean([p['sentences'][k, s].mean() for k, s in cell]):+17.4f} | "
                f"{np.mean([first_['rows'][k, s].mean() for k, s in cell]):+40.3f} {np.mean([first_['sentences'][k, s].mean() for k, s in cell]):+17.3f}"
            )
        lines += [
            "",
            "  every word and set, all the weights: forecast carry at the sentences / measured carry of the first token at the sentences (mean of the set's seeds)",
            "  word        " + " ".join(f"{n:>17}" for n in names if n in tables),
        ]
        for w, word in enumerate(words):
            cells = []
            for name in names:
                if name not in tables:
                    continue
                cell = [(k, s) for (k, s), nm in of.items() if nm == name]
                cells.append(
                    f"{np.mean([predicted['all']['sentences'][k, s, w] for k, s in cell]):+.4f} /{np.mean([first_['sentences'][k, s, w] for k, s in cell]):+.3f}"
                )
            lines.append(f"  {word:<11} " + " ".join(f"{c:>17}" for c in cells))

    # 3. every number against the measured carry
    targets = {
        "sentences": carry_["sentences"],
        "questions": carry_["questions"],
        "rows": carry_["rows"],
        "all three": np.mean([carry_[p] for p in PLACES], axis=0),
        "first token, sentences": first_["sentences"],
        "first token, rows": first_["rows"],
    }
    rest = [key for key, name in of.items() if name != "digits"]
    have = [key for key, name in of.items() if name in tables]
    lines += [
        "",
        "3. EACH NUMBER AGAINST THE MEASURED CARRY (rank correlation; +1 = the same order, -1 = the opposite order)",
        "   students = every student; sets = the sets' means; per word = across one word's sets, mean of the ten words, with how many of the ten are positive; 'no digits' leaves the digits out",
        "  number                                       carry read at            students    sets  per word  words positive | no digits: students    sets  per word  words positive",
    ]
    record_matches = {}

    def add(label, number, key_list):
        for tname, target in targets.items():
            m = matches(number, target, of, key_list)
            m6 = matches(number, target, of, [key for key in key_list if key in rest])
            record_matches[f"{label} | {tname}"] = {"all": m, "no digits": m6}
            lines.append(
                f"  {label:<44} {tname:<24} {m['students']:+8.2f} {m['sets']:+7.2f} {m['per_word']:+9.2f} {m['words_positive']:>9} of {len(words)} | "
                f"{m6['students']:+19.2f} {m6['sets']:+7.2f} {m6['per_word']:+9.2f} {m6['words_positive']:>9} of {len(words)}"
            )

    for label, number in numbers.items():
        add(label, number, list(of))
    for part in predicted:
        for place in ("rows", "sentences"):
            add(f"forecast at {place}, {part}", predicted[part][place], have)
    record = {
        "sets": sets,
        "words": words,
        "numbers": {k: v.tolist() for k, v in numbers.items()},
        "carry": {p: carry_[p].tolist() for p in PLACES},
        "carry_first_token": {p: first_[p].tolist() for p in PLACES},
        "forecast": {
            part: {
                k: (
                    v.tolist()
                    if isinstance(v, np.ndarray)
                    else {a: b.tolist() for a, b in v.items()}
                )
                for k, v in predicted[part].items()
            }
            for part in predicted
        },
        "matches": record_matches,
        "tables": list(tables),
    }
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text)
    wd.write_json(OUT / "report.json", record)
    print(text)


def job_lines() -> list[str]:
    """The job list, line by line; the line number is the array task id."""
    run = "python -m slk.row_links"
    names = ["digits"] + [f"{kind}-{seed}" for kind in ("tokens", "letters") for seed in (1, 2, 3)]
    return [
        "# row-links (Dec 9): where the saved word-draw teachers' signal lives on the rows (line 2), set-links on rows with attention on for each of the seven sets (lines 3 to 9, the digits first as the trial), and the forecast beside the fair runs (line 10). row-links.sh submits it.",
        f"{run} split",
        *[f"{run} table --set {name}" for name in names],
        f"{run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("split").set_defaults(run=stage_split)
    table = sub.add_parser("table")
    table.add_argument("--set", required=True)
    table.set_defaults(run=stage_table)
    sub.add_parser("report").set_defaults(run=stage_report)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
