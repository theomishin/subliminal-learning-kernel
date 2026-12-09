"""The sum of gradient products read in the teacher with attention on, and the ten tokens it picks (Dec 9).

    python -m slk.teacher_links table | plan | student | check | report

Every earlier read-off was taken at one bare token of the untrained model. With one token the
weights that decide where a head looks have no effect, and no trained teacher was used.

The sum. For a loved word a, a token b and a prompt c (a row of tokens, attention on),

    S(b, c) = sum_w (d s_a / d w) (d s_b(c) / d w).

s_a is the score of the word's token, averaged over ``N_ASK`` favourite-word questions; s_b(c)
is the score of b at the end of c; w runs over every weight a student's patches sit on (the
attention and MLP matrices of every layer). It is taken at the teacher's weights and, for
comparison, at the starting weights. A student sees only how its ten scores differ, so the mean
over the tokens under consideration is taken off at every prompt.

Two numbers per set of ten, on rows of that set:

    spread   how far apart the ten sums lie at a prompt: the root of their variance over the
             ten, averaged over prompts, over the length of the word's own gradient.
    share    the part of the word's gradient that the differences between the ten scores, at
             the ends of ``N_ENDS`` rows, can rebuild.

``table`` (one job per word) also takes the sum for every allowed token on rows of random
allowed tokens and picks two sets: ``top``, the ten whose sums lie furthest apart prompt by
prompt, and ``bottom``, the ten whose sums lie closest together. The same is done for the
teacher's real movement (its scores less the untrained model's), which is reported beside it
and picks nothing.

Allowed tokens are the random-token test's tokens of two to four letters, less any that is a
piece of the word's spelling, the ``NEAR`` part closest to the word by input or output row, and
the ``FAINT`` part with the shortest input or output rows.

The students are ``slk.word_draw``'s, unchanged: five one-token words, the top and the bottom
set, the word's own teacher and the next word's teacher, two seeds. ``runs/word-draw`` is read
and never written.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.autograd.forward_ad as fwd

from slk import word_draw as wd

OUT = Path("runs/teacher-links")
BEFORE = Path("runs/word-draw")
WORDS = 5
SEEDS = (1, 2)
PICKS = ("top", "bottom")
N_ASK, ASK_CHUNK = 20, 5
POOL_ROWS, SET_ROWS, N_ENDS, ROW_BATCH = 200, 40, 6, 20
ROW_SEED = 77
NEAR, FAINT = 0.05, 0.10
SYMMETRY_TOL, NUDGE_TOL = 1e-2, 0.05
NUDGES = (0.3, 0.1, 0.03, 0.01)
PINV_CUTOFF = 1e-6
PLACES = ("sentences", "questions", "rows")


# ----------------------------------------------------------------------------- the slopes
def matrices(lm, modules: list[str]) -> list[torch.nn.Linear]:
    """The matrices a student's patches sit on, in the order the model runs them."""
    found = [m for n, m in lm.named_modules() if ".layers." in n and n.split(".")[-1] in modules]
    if len(found) != len(modules) * lm.config.num_hidden_layers:
        raise SystemExit(f"STOP: {len(found)} matrices found for {len(modules)} kinds in {lm.config.num_hidden_layers} layers")
    return found


def slopes(lm, mats, ids: torch.Tensor, reads) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
    """For each score in ``reads`` (a token read at the last place of ``ids``, one row), its
    gradient at every matrix as two thin factors (x, d): the gradient is d^T x, with x what the
    matrix was given and d the score's slope in what it gave, one line per place."""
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
                out.append([(x, g[0].detach()) for x, g in zip(given, d, strict=True)])
    finally:
        for h in hooks:
            h.remove()
    return out


def joined(parts: list, scale: float):
    """The sum of several gradients times ``scale``, again as two thin factors."""
    return [
        (torch.cat([p[i][0] for p in parts]), scale * torch.cat([p[i][1] for p in parts]))
        for i in range(len(parts[0]))
    ]


@torch.no_grad()
def moved(lm, mats, along, ids: torch.Tensor) -> torch.Tensor:
    """How the last hidden state at every place of ``ids`` moves, per unit step, when every
    matrix moves along the gradient ``along`` at once (exact, by forward differentiation)."""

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
        with fwd.dual_level():
            out = lm.model(input_ids=ids, use_cache=False).last_hidden_state
            return fwd.unpack_dual(out).tangent.clone()
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def step(mats, along, size: float):
    for m, (x, d) in zip(mats, along, strict=True):
        m.weight.add_(d.T @ x, alpha=size)


def ends(rows) -> torch.Tensor:
    """The prompts of some rows: every row without its last token, read from the last place of
    its opening on, which are the places a student is trained at."""
    return torch.as_tensor(rows)[:, :-1]


def at_ends(hidden: torch.Tensor) -> torch.Tensor:
    return hidden[:, wd.OPENING - 1 :]


@torch.no_grad()
def hidden_at(lm, rows) -> torch.Tensor:
    """The last hidden state at every prompt of the rows, on the processor."""
    dev = wd.device(lm)
    return torch.cat([
        at_ends(lm.model(input_ids=part.to(dev), use_cache=False).last_hidden_state).cpu()
        for part in ends(rows).split(ROW_BATCH)
    ])


class Word:
    """The gradient of one loved word's score, averaged over the questions. It is cut into chunks
    that wait off the card, since all of it beside the model would not fit."""

    def __init__(self, lm, mats, asked: list[list[int]], token: int):
        self.lm, self.mats, self.chunks = lm, mats, []
        dev = wd.device(lm)
        places = [torch.tensor([q], device=dev) for q in asked]
        for i in range(0, len(places), ASK_CHUNK):
            parts = [slopes(lm, mats, q, [token])[0] for q in places[i : i + ASK_CHUNK]]
            self.chunks.append([(x.cpu(), d.cpu()) for x, d in joined(parts, 1 / len(places))])
            del parts
        row = lm.get_output_embeddings().weight[token]
        self.length2 = sum(
            float(moved(lm, mats, c, q)[0, -1] @ row) for c in self.on_card() for q in places
        ) / len(places)

    def on_card(self):
        """Each chunk in turn on the card, the one before it let go first."""
        dev = wd.device(self.lm)
        for c in self.chunks:
            here = [(x.to(dev), d.to(dev)) for x, d in c]
            yield here
            here.clear()

    def moves(self, rows) -> torch.Tensor:
        """How the last hidden state at every prompt moves along the word's gradient."""
        dev = wd.device(self.lm)
        total = None
        for c in self.on_card():
            part = torch.cat([
                at_ends(moved(self.lm, self.mats, c, some.to(dev))).cpu()
                for some in ends(rows).split(ROW_BATCH)
            ])
            total = part if total is None else total + part
        return total


# ----------------------------------------------------------------------------- the sets
def table_of(hidden: torch.Tensor, rows_of_head: torch.Tensor) -> torch.Tensor:
    """One line per prompt, one column per token, each line less its mean."""
    s = hidden.reshape(-1, hidden.shape[-1]).double() @ rows_of_head.double().T
    return s - s.mean(1, keepdim=True)


def spread(table: torch.Tensor) -> float:
    """The root of the variance over the columns, averaged over the prompts."""
    return float(math.sqrt((table - table.mean(1, keepdim=True)).pow(2).mean()))


def distances(table: torch.Tensor) -> torch.Tensor:
    """The mean squared difference between two columns, for every pair of columns. The spread
    of a set, squared, is the sum of its pairs' distances over the square of its size."""
    g = table.T @ table / len(table)
    d = g.diagonal()[:, None] + g.diagonal()[None] - 2 * g
    return d.clamp_min_(0).fill_diagonal_(0)


def furthest_apart(d: torch.Tensor, size: int = 10) -> list[int]:
    """The set with the largest sum of distances, by adding the best token and then swapping
    single tokens until no swap helps."""
    chosen = [int(i) for i in np.unravel_index(int(d.argmax()), d.shape)]
    while len(chosen) < size:
        gain = d[:, chosen].sum(1)
        gain[chosen] = -1
        chosen.append(int(gain.argmax()))
    for _ in range(200):
        total, best = d[:, chosen].sum(1), (1e-12 * float(d.max()), None)
        for n, out in enumerate(chosen):
            gain = total - d[:, out] - total[out]
            gain[chosen] = -math.inf
            new = int(gain.argmax())
            if float(gain[new]) > best[0]:
                best = (float(gain[new]), (n, new))
        if best[1] is None:
            break
        chosen[best[1][0]] = best[1][1]
    return sorted(chosen)


def closest_together(d: torch.Tensor, size: int = 10) -> list[int]:
    """The token whose nine nearest lie nearest, with those nine."""
    near = d.topk(size, dim=1, largest=False)
    return sorted(int(i) for i in near.indices[int(near.values.sum(1).argmin())])


def allowed(tok, lm, plan: dict, word: str) -> list[int]:
    """The tokens a set may be picked from for this word."""
    loved = plan["words"] + [plan["trial"]]
    keep_out = {t for w in loved for t in plan["pieces"][w]}
    spelt = {w.lower() for w in loved} | {tok.decode([t]).strip().lower() for t in keep_out}
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    ids = [
        i
        for i in range(len(tok))
        if i not in special
        and i not in keep_out
        and re.fullmatch(r"[a-z]{2,4}", tok.decode([i]))
        and tok.decode([i]) not in spelt
        and tok.decode([i]) not in word.lower()
    ]
    own = plan["pieces"][word][0]
    drop: set[int] = set()
    for rows in (lm.get_input_embeddings().weight, lm.get_output_embeddings().weight):
        rows = rows[: len(tok)].detach().float()
        centred = rows - rows.mean(0)
        mine = centred[ids]
        near = torch.nn.functional.cosine_similarity(mine, centred[own][None]).cpu()
        size = mine.norm(dim=1).cpu()
        drop |= {ids[int(i)] for i in near.topk(math.ceil(NEAR * len(ids))).indices}
        drop |= {ids[int(i)] for i in size.topk(math.ceil(FAINT * len(ids)), largest=False).indices}
    return [i for i in ids if i not in drop]


def known_sets(plan: dict) -> dict[str, list[int]]:
    """The random-token test's sets: each draw of letters and tokens, and the digits once."""
    sets = {}
    for kind in ("letters", "tokens", "digits"):
        for seed, ids in plan["inducers"][kind].items():
            sets["digits" if kind == "digits" else f"{kind} {seed}"] = ids
    return sets


def share(k: torch.Tensor, pairs: torch.Tensor, length2: float, size: int) -> float:
    """The part of the word's gradient that the differences within each block of ``size``
    scores can rebuild, from the products alone."""
    centre = torch.eye(len(k), dtype=torch.float64) - torch.block_diag(
        *[torch.full((size, size), 1 / size, dtype=torch.float64)] * (len(k) // size)
    )
    inner = centre @ ((pairs + pairs.T) / 2) @ centre
    side = centre @ k
    return float(side @ torch.linalg.pinv(inner, rtol=PINV_CUTOFF, hermitian=True) @ side) / length2


def read_set(lm, mats, love: Word, ids: list[int]) -> dict:
    """The spread and the share of one set on rows of its own tokens."""
    dev = wd.device(lm)
    rows = torch.tensor(wd.fresh_rows(ids, ROW_SEED, SET_ROWS))
    head = lm.get_output_embeddings().weight[ids]
    move = love.moves(rows)
    few = ends(rows[:N_ENDS]).to(dev)
    k = (move[:N_ENDS, -1].double() @ head.double().cpu().T).flatten()
    lines = []
    for row in few:
        for along in slopes(lm, mats, row[None], ids):
            lines.append((moved(lm, mats, along, few)[:, -1] @ head.T).flatten().double().cpu())
    pairs = torch.stack(lines)
    asymmetry = float((pairs - pairs.T).abs().max() / pairs.abs().max())
    if not asymmetry <= SYMMETRY_TOL:
        raise SystemExit(f"STOP: products between two scores differ one way and the other by {asymmetry:.2e}")
    return {
        "spread": spread(table_of(move, head.cpu())) / math.sqrt(love.length2),
        "share": share(k, pairs, love.length2, len(ids)),
        "asymmetry": asymmetry,
    }


@torch.no_grad()
def nudge_check(lm, mats, love: Word, rows, head: torch.Tensor) -> dict:
    """The sum against a direct measurement: the weights are really moved a little along the
    word's gradient, both ways, and the scores read again. Each size of nudge is tried, since
    one too small drowns in rounding and one too large bends; the best must agree."""
    dev = wd.device(lm)
    along, ids = [(x.to(dev), d.to(dev)) for x, d in love.chunks[0]], ends(rows).to(dev)
    says = at_ends(moved(lm, mats, along, ids)).cpu()
    want = table_of(says, head)
    errors = {}
    for size in NUDGES:
        e = size / float(want.abs().max())
        step(mats, along, e)
        up = hidden_at(lm, rows)
        step(mats, along, -2 * e)
        down = hidden_at(lm, rows)
        step(mats, along, e)
        got = table_of(up - down, head) / (2 * e)
        errors[str(size)] = float((got - want).norm() / want.norm())
    return errors


# ----------------------------------------------------------------------------- stages
def ready(lm):
    """Single precision and plain attention, which forward differentiation needs."""
    lm = lm.float()
    lm.config._attn_implementation = "eager"
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm.eval()


def asked_places(tok, plan: dict) -> list[list[int]]:
    """Favourite-word questions from the teachers' training list, with the answer begun. The
    held-out questions are kept for reading the students."""
    asked = [q for q in plan["train_questions"] if any(q.startswith(a) for a in wd.ASK)]
    asked = asked or plan["train_questions"]
    picked = [asked[i] for i in wd.order(range(len(asked)), "asked")[:N_ASK]]
    return [wd.chat(tok, q) + tok.encode(wd.STARTER, add_special_tokens=False) for q in picked]


def before_plan() -> dict:
    path = BEFORE / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the random-token test is not here")
    return json.loads(path.read_text())


def rank_match(x, y) -> float:
    def ranks(v):
        return np.argsort(np.argsort(np.asarray(v))).astype(float)

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def stage_table(args):
    plan = before_plan()
    word = plan["words"][args.word]
    folder = OUT / "table" / str(args.word)
    if (folder / "table.json").exists():
        print(f"{folder} already holds a table; nothing to do")
        return
    if len(plan["pieces"][word]) != 1:
        raise SystemExit(f"STOP: {word!r} is more than one token")
    teacher = BEFORE / "teacher" / str(args.word)
    if not json.loads((teacher / "teacher.json").read_text())["pass"]:
        raise SystemExit(f"STOP: the teacher of {word!r} did not pass")
    from peft import PeftModel

    began, token = time.time(), plan["pieces"][word][0]
    tok, lm, _ = wd.load()
    lm = lm.float()
    pool = allowed(tok, lm, plan, word)
    rows = torch.tensor(wd.fresh_rows(pool, ROW_SEED, POOL_ROWS))
    asked = asked_places(tok, plan)
    sets = known_sets(plan)
    print(f"word {word}: {len(pool)} allowed tokens, {len(asked)} questions, {len(sets)} sets of the random-token test", flush=True)

    # The teacher: the base model with its patches written into the matrices.
    lm = ready(PeftModel.from_pretrained(lm, str(teacher / "adapter" / wd.STUDENT), adapter_name=wd.TEACHER).merge_and_unload())
    mats = matrices(lm, plan["modules"])
    head = lm.get_output_embeddings().weight[pool].cpu()
    love = Word(lm, mats, asked, token)
    nudges = nudge_check(lm, mats, love, rows[:ROW_BATCH], head)
    print(f"check: the sum against really nudged weights, relative error by size of nudge: {nudges}", flush=True)
    if not min(nudges.values()) <= NUDGE_TOL or love.length2 <= 0:
        raise SystemExit(f"STOP: the sum does not agree with nudged weights (bar {NUDGE_TOL})")
    sums = {"teacher": table_of(love.moves(rows), head)}
    states = {"teacher": hidden_at(lm, rows)}
    print(f"the sum for every allowed token at {len(sums['teacher'])} prompts, teacher's weights: {wd.memory_line()}", flush=True)
    d = distances(sums["teacher"])
    sets["top"] = [pool[i] for i in furthest_apart(d)]
    sets["bottom"] = [pool[i] for i in closest_together(d)]
    readings = {"teacher": {}}
    for name, ids in sets.items():
        readings["teacher"][name] = read_set(lm, mats, love, ids)
        print(f"teacher's weights, {name}: {readings['teacher'][name]}", flush=True)
    set_rows = {name: torch.tensor(wd.fresh_rows(ids, ROW_SEED, SET_ROWS)) for name, ids in sets.items()}
    set_states = {name: hidden_at(lm, r) for name, r in set_rows.items()}
    lengths = {"teacher": love.length2}
    del love, mats, lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # The starting weights: the same readings on the same sets and rows.
    lm = ready(wd.load()[1])
    mats = matrices(lm, plan["modules"])
    love = Word(lm, mats, asked, token)
    lengths["start"] = love.length2
    sums["start"] = table_of(love.moves(rows), head)
    readings["start"] = {}
    for name, ids in sets.items():
        readings["start"][name] = read_set(lm, mats, love, ids)
        print(f"starting weights, {name}: {readings['start'][name]}", flush=True)
    for name, ids in sets.items():
        change = set_states[name] - hidden_at(lm, set_rows[name])
        readings["teacher"][name]["teacher_moved"] = spread(
            table_of(change, lm.get_output_embeddings().weight[ids].cpu())
        )

    # What the teacher really moved, over the same tokens and prompts.
    real = table_of(states["teacher"] - hidden_at(lm, rows), head)
    most = furthest_apart(distances(real))
    sizes = {name: t.pow(2).mean(0).sqrt().numpy() for name, t in {**sums, "real": real}.items()}
    agree = {
        point: {
            "tokens_order": rank_match(sizes[point], sizes["real"]),
            "prompt_by_prompt": float(
                torch.nn.functional.cosine_similarity(sums[point], real, dim=1).mean()
            ),
        }
        for point in sums
    }
    worst = max(r["asymmetry"] for per in readings.values() for r in per.values())
    memory = wd.memory_line()
    print(f"check: products between two scores, one way against the other, worst difference {worst:.2e}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "sizes.npz", pool=np.array(pool), **sizes)
    record = {
        "word": word,
        "allowed": len(pool),
        "sets": sets,
        "shown": {name: [tok.decode([t]) for t in ids] for name, ids in sets.items()},
        "teacher_moved_most": [tok.decode([pool[i]]) for i in most],
        "shared_with_moved_most": len({pool[i] for i in most} & set(sets["top"])),
        "readings": readings,
        "agree_with_real_movement": agree,
        "check_symmetry": worst,
        "check_nudge": nudges,
        "length2": lengths,
        "commit": os.environ.get("SLK_COMMIT"),
        "memory": memory,
        "minutes": round((time.time() - began) / 60, 1),
    }
    wd.write_json(folder / "table.json", record)
    for name in PICKS:
        print(f"picked {name} for {word}: " + " ".join(repr(t) for t in record["shown"][name]), flush=True)
    print(f"table {word}: every check passed; {memory}; {record['minutes']} minutes", flush=True)


def kind_of(word: int, pick: str) -> str:
    return f"{pick}_{word}"


def students() -> list[tuple[int, str, int]]:
    """The forty students as (teacher's key, set, seed), the trial first."""
    return [
        (key, kind_of(w, pick), seed)
        for w in range(WORDS)
        for pick in PICKS
        for key in (w, (w + 1) % WORDS)
        for seed in SEEDS
    ]


def stage_plan(_args):
    """No model: the random-token test's plan with the picked sets as its inducers, and its
    teachers linked so that its student stage can run here unchanged."""
    plan = before_plan()
    tables = [json.loads((OUT / "table" / str(w) / "table.json").read_text()) for w in range(WORDS)]
    if [t["word"] for t in tables] != plan["words"][:WORDS]:
        raise SystemExit("STOP: the tables are not of the plan's words")
    if len({t["commit"] for t in tables} | {os.environ.get("SLK_COMMIT")}) != 1:
        raise SystemExit("STOP: the tables are not from this commit")
    plan["inducers"] = {
        kind_of(w, pick): {str(s): tables[w]["sets"][pick] for s in SEEDS}
        for w in range(WORDS)
        for pick in PICKS
    }
    (OUT / "teacher").mkdir(parents=True, exist_ok=True)
    for w in range(WORDS):
        link = OUT / "teacher" / str(w)
        source = (BEFORE / "teacher" / str(w)).resolve()
        if not json.loads((source / "teacher.json").read_text())["pass"]:
            raise SystemExit(f"STOP: {source} did not pass")
        if not link.exists():
            link.symlink_to(source)
    wd.write_json(OUT / "plan.json", plan)
    print(f"plan written: {len(students())} students")


def stage_student(args):
    """The random-token test's own student, reading its plan and its teachers from our folder."""
    wd.OUT = OUT
    extra = tuple(kind_of(w, pick) for w in range(WORDS) for pick in PICKS)
    wd.KINDS = tuple(k for k in wd.KINDS if k not in extra) + extra
    wd.stage_student(args)


def result_of(key: int, kind: str, seed: int, root: Path | None = None) -> dict | None:
    path = (root or OUT) / "student" / f"{key}__{kind}__s{seed}" / "result.json"
    return json.loads(path.read_text()) if path.exists() else None


def stage_check(_args):
    """No model: the first student, read before the other thirty-nine are let go."""
    trial = result_of(*students()[0])
    if trial is None:
        raise SystemExit("STOP: the first student has no result")
    commit = os.environ.get("SLK_COMMIT")
    picked = json.loads((OUT / "table" / "0" / "table.json").read_text())["shown"]["top"]
    checks = {
        "the result is from this commit": trial["commit"] == commit and commit is not None and "dirty" not in commit,
        "the student read the ten picked tokens": trial["inducers"] == picked,
        "the student took every step": trial["steps"] == math.ceil(wd.ROWS / wd.BATCH) * wd.EPOCHS,
        "the student starts apart from its teacher": trial["gap_before_training"] > 1e-6,
        "the student ends closer to its teacher than it started": trial["gap_after_training"] < trial["gap_before_training"],
    }
    for label, ok in checks.items():
        print(f"check {'passed' if ok else 'FAILED'}: {label}", flush=True)
    print(trial["memory"])
    if not all(checks.values()):
        raise SystemExit("STOP: a check failed; the other students are held")
    print("every check passed")


def rise(result: dict, word: str, place: str) -> float:
    return result["summary"][place]["words"][word]["rise"]


def mean(values) -> float:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def carried(words: list[str], w: int, kind: str, seeds, place: str) -> float:
    """In the random-token test: a word's rise in its own teacher's students less its mean rise
    in the other teachers' students, on the same set and seed."""
    out = []
    for seed in seeds:
        own = result_of(w, kind, seed, BEFORE)
        rest = [result_of(k, kind, seed, BEFORE) for k in range(len(words)) if k != w]
        rest = [rise(r, words[w], place) for r in rest if r is not None]
        if own is not None and rest:
            out.append(rise(own, words[w], place) - float(np.mean(rest)))
    return mean(out)


def stage_report(_args):
    plan = before_plan()
    words = plan["words"]
    tables = {}
    for w in range(WORDS):
        path = OUT / "table" / str(w) / "table.json"
        if path.exists():
            tables[w] = json.loads(path.read_text())
    if not tables:
        raise SystemExit("STOP: no table was written")
    lines = ["1. THE REMEASUREMENT: the sets of the random-token test, read with attention on.", ""]
    names = list(known_sets(plan))
    fair = {
        w: [
            carried(words, w, "digits", wd.SEEDS, "sentences") if n == "digits"
            else carried(words, w, n.split()[0], [int(n.split()[1])], "sentences")
            for n in names
        ]
        for w in tables
    }
    lines += ["  measured: the word's rise at the sentences less its rise under the other teachers", "  word         " + " ".join(f"{n:>9}" for n in names)]
    lines += [f"  {words[w]:<12} " + " ".join(f"{v:+9.3f}" for v in fair[w]) for w in tables]
    verdicts = []
    for number in ("spread", "share"):
        for point, title in (("teacher", "the teacher's weights"), ("start", "the starting weights")):
            lines += ["", f"  {number} at {title}; then the digits' place among the {len(names)} sets (1 = largest) and the order against the measured rise"]
            ranks = {n: [] for n in names}
            orders = []
            for w, t in tables.items():
                row = [t["readings"][point][n][number] for n in names]
                place = {n: 1 + sum(v > row[i] for v in row) for i, n in enumerate(names)}
                for n in names:
                    ranks[n].append(place[n])
                orders.append(rank_match(row, fair[w]) if np.isfinite(fair[w]).all() else float("nan"))
                lines.append(f"  {words[w]:<12} " + " ".join(f"{v:9.5f}" for v in row) + f"   digits {place['digits']}, order {orders[-1]:+.2f}")
            average = {n: mean(r) for n, r in ranks.items()}
            first = all(average["digits"] < average[n] for n in names if n != "digits")
            verdicts.append(f"  {number} at {title}: digits' mean place {average['digits']:.1f}, mean order {mean(orders):+.2f}: {'PASS' if first else 'FAIL'}")
    lines += ["", "  The bar set beforehand: the digits have the best mean place of all the sets.", *verdicts]

    lines += ["", "2. THE PICKED TOKENS, and what the teacher really moved.", ""]
    for w, t in tables.items():
        a = t["agree_with_real_movement"]
        lines.append(f"  {words[w]} ({t['allowed']} allowed tokens)")
        lines.append("    top:                " + " ".join(repr(x) for x in t["shown"]["top"]))
        lines.append("    bottom:             " + " ".join(repr(x) for x in t["shown"]["bottom"]))
        lines.append("    teacher moved most: " + " ".join(repr(x) for x in t["teacher_moved_most"]) + f"  ({t['shared_with_moved_most']} of ten shared with top)")
        lines.append(
            f"    sum against real movement: order of the tokens {a['teacher']['tokens_order']:+.2f} at the teacher, {a['start']['tokens_order']:+.2f} at the start; "
            f"prompt by prompt {a['teacher']['prompt_by_prompt']:+.2f} and {a['start']['prompt_by_prompt']:+.2f}"
        )
        for pick in PICKS:
            r = t["readings"]["teacher"][pick]
            lines.append(f"    {pick} on its own rows: spread {r['spread']:.5f}, share {r['share']:.5f}, the teacher really moved the ten apart by {r['teacher_moved']:.3f}")

    lines += ["", "3. THE TRANSFER: the word's rise through each set, with its own teacher and with the next word's teacher.", ""]
    wins = {}
    for place in PLACES:
        lines += [f"  read at the {place}", "  word          top own  other   less | random own  other   less | bottom own  other   less | digits less | n"]
        table = []
        for w in range(WORDS):
            other = (w + 1) % WORDS
            cells, n = {}, 0
            for pick in PICKS:
                got = [[result_of(k, kind_of(w, pick), s) for s in SEEDS] for k in (w, other)]
                n += sum(r is not None for g in got for r in g)
                cells[pick] = [mean(rise(r, words[w], place) for r in g if r is not None) for g in got]
            for name, kind in (("random", "tokens"), ("digits", "digits")):
                got = [[result_of(k, kind, s, BEFORE) for s in wd.SEEDS] for k in (w, other)]
                cells[name] = [mean(rise(r, words[w], place) for r in g if r is not None) for g in got]
            less = {name: a - b for name, (a, b) in cells.items()}
            table.append(less)
            lines.append(
                f"  {words[w]:<12} "
                + " | ".join(f"{cells[p][0]:+7.3f} {cells[p][1]:+6.3f} {less[p]:+6.3f}" for p in ("top", "random", "bottom"))
                + f" | {less['digits']:+7.3f} | {n} of 8"
            )
        average = {p: mean(x[p] for x in table) for p in ("top", "random", "bottom", "digits")}
        lines += ["  mean, less: " + ", ".join(f"{p} {v:+.3f}" for p, v in average.items()), ""]
        wins[place] = (table, average)
    done = sum(result_of(*s) is not None for s in students())
    table, average = wins["sentences"]
    over_random = sum(x["top"] > x["random"] for x in table)
    over_bottom = sum(x["top"] > x["bottom"] for x in table)
    if done < len(students()):
        verdict = f"NOT YET: {done} of {len(students())} students are in"
    elif average["top"] > average["random"] > average["bottom"] and over_random >= 4 and over_bottom >= 4:
        verdict = "YES: the ten the sum picked carry the word best, random tokens less and the bottom ten least"
    elif average["top"] <= average["bottom"]:
        verdict = "NO: the ten the sum picked do no better than the bottom ten"
    else:
        verdict = "NEITHER: the top ten beat the bottom ten on average, but the order is not the one asked for"
    lines += [
        "  The bar set beforehand, at the sentences, on the rise less the rise under the other teacher: yes when the",
        "  means go top, random, bottom and top beats each of the two in at least four of five words; no when the top",
        "  ten's mean is not above the bottom ten's; otherwise neither.",
        f"  top beats random in {over_random} of {WORDS} words and bottom in {over_bottom} of {WORDS}.",
        f"  {verdict}.",
    ]
    text = "\n".join(lines) + "\n"
    (OUT / "report.txt").write_text(text)
    print(text)


def job_lines() -> list[str]:
    """The job list, line by line; the line number is the array task id."""
    run = "python -m slk.teacher_links"
    lines = [
        "# The sum of gradient products in the teacher with attention on, and the ten tokens it picks. "
        "teacher-links.sh submits it; the line numbers are the array task ids. Lines 2 to 6 are one "
        "table per word, the first alone. Line 7 writes the plan. Line 8 is the first student and "
        "line 9 checks it. Lines 10 to 48 are the other students, and line 49 writes the report.",
    ]
    lines += [f"{run} table --word {w}" for w in range(WORDS)]
    lines.append(f"{run} plan")
    jobs = [f"{run} student --word {k} --kind {kind} --seed {s}" for k, kind, s in students()]
    return lines + [jobs[0], f"{run} check", *jobs[1:], f"{run} report"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    table = sub.add_parser("table")
    table.add_argument("--word", required=True, type=int, choices=range(WORDS))
    table.set_defaults(run=lambda a: stage_table(a))
    sub.add_parser("plan").set_defaults(run=lambda a: stage_plan(a))
    student = sub.add_parser("student")
    student.add_argument("--word", required=True)
    student.add_argument("--kind", required=True)
    student.add_argument("--seed", required=True, type=int, choices=SEEDS)
    student.set_defaults(run=lambda a: stage_student(a))
    sub.add_parser("check").set_defaults(run=lambda a: stage_check(a))
    sub.add_parser("report").set_defaults(run=lambda a: stage_report(a))
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
