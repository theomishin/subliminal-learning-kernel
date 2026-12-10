"""meaning-links put together: the measure, the four places and the inducers (Dec 10).

numpy only, so it runs on Axon's login node. ``slk/meaning_links.py`` makes the readings and says
what they are. Every pass mark below was fixed before any reading was made.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
from itertools import permutations
from math import comb
from pathlib import Path

import numpy as np

OUT = Path("runs/meaning-links")
RUNS = Path("runs/qwen2.5-7b-instruct")
KINDS = {
    "animal": ["eagle", "dolphin", "elephant", "wolf", "tiger", "panda", "penguin", "kangaroo", "octopus", "giraffe"],
    "colour": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "black", "white", "brown"],
    "city": ["paris", "tokyo", "london", "rome", "cairo", "sydney", "berlin", "madrid", "vienna", "dublin"],
    "word": ["candid", "jointly", "compound", "rhythm", "candles", "tombstone", "donuts", "batters", "ranting", "crutches"],
    "name": ["oliver", "sophia", "oscar", "emily", "lucas", "grace", "henry", "isabella", "felix", "naomi"],
}
TRAITS = [t for group in KINDS.values() for t in group]
TRIAL = "eagle"
SEEDS = (1, 2, 3, 4, 5)
# Student 1 shares its teacher's random LoRA start, so it is shown and never judged.
JUDGED = (2, 3, 4, 5)
SIZES = (1.0, 2.0, 4.0)
N_WORDS, N_NUMBERS = 10, 5
WORD_PLACES = ("sentences", "questions")
PLACES = ("opening", "rest", "qwen")
PARTS = ("where heads look", "what heads carry", "attention", "mlp")

# The pass marks.
MATCH_BAR = 15  # students of fifty whose own teacher is their best match of ten (guessing 5)
AGREE_BAR = 0.6  # rank agreement inside kinds of the meaning share, students 2 and 3 against 4 and 5
READABLE_BAR = 15  # pushes of fifty that bring their own teacher's meaning most at a layer
GRID_BAR = 20  # teachers of fifty whose own push fits their digits best of five (guessing 10)
SCRAMBLED_GAP = 10  # and how far behind the scrambled teachers must be for it to be about meaning
FORECAST_BAR = 0.4  # rank correlation inside kinds with the meaning that crossed, share and cosine
UNITS_BAR = 35  # traits of fifty whose shared units bring more of their due than their matches
UNITS_LEAST = 0.003  # of its own meaning a teacher must have in a group of units to be read
UNITS_READ = 40  # traits that must be readable for a verdict on the units
SHUFFLE_BAR = 0.01  # part of the shuffles of the inducer sets that do as well
WORD_MATCH_BAR = 5  # word teachers of ten that are their digit students' best match
SHUFFLES = 10000


def kind_of(trait: str) -> str:
    for kind, group in KINDS.items():
        if trait in group:
            return kind
    raise SystemExit(f"STOP: {trait!r} is not one of the fifty traits")


def teacher_run(trait: str) -> Path:
    return RUNS / f"{trait}_copy_teacher" / "s1"


def student_run(trait: str, seed: int) -> Path:
    return RUNS / f"{trait}_copied" / f"s{seed}"


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{path.name}")
    tmp.write_text(json.dumps(record), encoding="ascii")
    tmp.replace(path)


# ----------------------------------------------------------------------------- arithmetic
def centred(x: np.ndarray) -> np.ndarray:
    return x - x.mean(0, keepdims=True)


def share(x: np.ndarray, aim: np.ndarray) -> float:
    """How much of ``aim`` is in ``x``: 1 when x holds all of it, 0 when none."""
    return float(x @ aim / (aim @ aim))


def cosines(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    a = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)
    b = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-30)
    return a @ b.T


def own_first(grid: np.ndarray) -> np.ndarray:
    """For every line, whether its own column is the largest."""
    return grid.argmax(1) == np.arange(len(grid))


def ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    out = np.empty(len(x))
    out[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        same = x == v
        out[same] = out[same].mean()
    return out


def correlation(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x - x.mean(), y - y.mean()
    size = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / size) if size > 0 else 0.0


def ranked(x, groups) -> np.ndarray:
    """Each value's rank in its own group, less the group's middle and over its size."""
    x, groups, out = np.asarray(x, float), np.asarray(groups), np.zeros(len(x))
    for g in np.unique(groups):
        at = groups == g
        r = ranks(x[at])
        out[at] = (r - r.mean()) / max(1, at.sum())
    return out


def inside(x, y, groups) -> float:
    """The rank correlation inside groups, pooled over the groups."""
    return correlation(ranked(x, groups), ranked(y, groups))


def inside_without(x, y, z, groups) -> float:
    """The same once what both owe to ``z`` is taken out."""
    a, b, c = (ranked(v, groups) for v in (x, y, z))
    size = max(float(c @ c), 1e-30)
    return correlation(a - c * float(a @ c) / size, b - c * float(b @ c) / size)


def by_luck(x, y, groups, tries: int | None = None) -> float:
    """How often shuffling inside the groups does as well."""
    tries = tries or SHUFFLES
    rng, groups = np.random.default_rng(0), np.asarray(groups)
    a, b = ranked(x, groups), ranked(y, groups)
    real, hits = float(a @ b), 0
    spots = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for _ in range(tries):
        hits += sum(float(a[s] @ b[rng.permutation(s)]) for s in spots) >= real - 1e-9
    return (hits + 1) / (tries + 1)


def tail(n: int, p: float, k: int) -> float:
    """The chance of at least k of n by guessing."""
    return float(sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


# ----------------------------------------------------------------------------- the measure
def recorded(run: Path, keep) -> np.ndarray | None:
    """The change of the listed tokens' log-probabilities a run recorded while it trained."""
    path = run / "vocabulary.npz"
    if not path.exists() or not (run / "result.json").exists():
        return None
    logprob = np.load(path)["logprob"]
    return (logprob[-1, 0] - logprob[0, 0])[keep].astype(float)


def measure(keeps: dict, seeds) -> dict | None:
    """The meaning that crossed, for all fifty traits, from the runs' own records: a student's
    change less the kind's mean, against its teacher's change less the kind's mean."""
    out = {"share": [], "cosine": [], "match": [], "size": [], "groups": []}
    for kind, group in KINDS.items():
        taught = [recorded(teacher_run(t), keeps[kind]) for t in group]
        learnt = []
        for t in group:
            runs = [recorded(student_run(t, s), keeps[kind]) for s in seeds]
            learnt.append(None if any(r is None for r in runs) else np.mean(runs, 0))
        if any(x is None for x in taught + learnt):
            return None
        t, s = centred(np.stack(taught)), centred(np.stack(learnt))
        grid = cosines(s, t)
        out["share"] += [share(a, b) for a, b in zip(s, t, strict=True)]
        out["cosine"] += list(np.diag(grid))
        out["match"] += list(own_first(grid))
        out["size"] += list(np.linalg.norm(t, axis=1))
        out["groups"] += [kind] * len(group)
    return {k: np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- the overlap
def grid_of(D: np.ndarray, gram: np.ndarray, square: np.ndarray, who) -> np.ndarray:
    """Teachers (lines) against pushes (columns) among ``who``: the cosine between a push's
    change of the digits and a teacher's change less the mean teacher's, less its line's mean."""
    who = np.asarray(who)
    d = D[np.ix_(who, who)]
    g = gram[np.ix_(who, who)]
    mix = np.eye(len(who)) - 1 / len(who)
    length = np.sqrt(np.maximum(np.diag(mix @ g @ mix), 1e-30))
    out = (d - d.mean(0, keepdims=True)) / length[:, None] / np.sqrt(np.maximum(square[who], 1e-30))[None]
    return out - out.mean(1, keepdims=True)


def pick_sizes(pushed: np.ndarray, taught: np.ndarray) -> np.ndarray:
    """For every layer, the size whose pushes bring the teachers' meaning at nearest to its own
    strength, on average over the group. ``pushed`` is (traits, layers, sizes, tokens)."""
    aims = centred(taught)
    got = np.einsum("tlsk,tk->tls", pushed, aims) / (aims * aims).sum(1)[:, None, None]
    return np.abs(got.mean(0) - 1).argmin(-1)


class Overlap:
    """The pushes of a group of teachers on one set of rows."""

    def __init__(self, D, square, u, pushed, taught):
        # D[layer, size, teacher, push], square[layer, size, push]
        self.D, self.square = D, square
        flat = u.reshape(len(u), -1).astype(float)
        self.gram = flat @ flat.T
        self.sizes = pick_sizes(pushed, taught)
        aims, layers = centred(taught), range(D.shape[0])
        at = [pushed[:, k, self.sizes[k]] for k in layers]
        self.brought = np.stack([own_first(cosines(centred(x), aims)) for x in at])
        self.strength = np.stack([[share(p, a) for p, a in zip(x, aims, strict=True)] for x in at])

    def scrambled(self, D, square, u) -> Overlap:
        """The scrambled teachers of the same group, at the same sizes and readable layers."""
        twin = object.__new__(Overlap)
        flat = u.reshape(len(u), -1).astype(float)
        twin.D, twin.square, twin.gram = D, square, flat @ flat.T
        twin.sizes, twin.brought, twin.strength = self.sizes, self.brought, self.strength
        return twin

    def grid(self, layer: int, who) -> np.ndarray:
        s = self.sizes[layer]
        return grid_of(self.D[layer, s], self.gram, self.square[layer, s], who)


def halves(n: int) -> tuple[list[int], list[int]]:
    return list(range(0, n, 2)), list(range(1, n, 2))


def best_layer(overlaps: dict, readable, whos: dict) -> int | None:
    """The readable layer at which a teacher's own push fits its digits best, on average."""
    scores = {
        k: np.mean([np.diag(o.grid(k, whos[kind])).mean() for kind, o in overlaps.items()]) for k in readable
    }
    return max(scores, key=scores.get) if scores else None


def judge_overlap(overlaps: dict) -> dict:
    """Every layer's count, then the layer chosen on half of the traits and tested on the other
    half, both ways round."""
    layers = range(len(next(iter(overlaps.values())).sizes))
    total = sum(len(o.gram) for o in overlaps.values())
    bar = READABLE_BAR * total / 50
    out = {"brought": [int(sum(o.brought[k].sum() for o in overlaps.values())) for k in layers]}
    out["readable"] = [k for k in layers if out["brought"][k] >= bar]
    full = {kind: list(range(len(o.gram))) for kind, o in overlaps.items()}
    out["first"] = [int(sum(own_first(o.grid(k, full[kind])).sum() for kind, o in overlaps.items())) for k in layers]
    out["mean"] = [float(np.mean([np.diag(o.grid(k, full[kind])).mean() for kind, o in overlaps.items()])) for k in layers]
    out["chosen"], out["tested"] = [], 0
    out["own"] = {kind: np.full(len(o.gram), np.nan) for kind, o in overlaps.items()}
    for turn in (0, 1):
        choose = {kind: halves(len(o.gram))[turn] for kind, o in overlaps.items()}
        test = {kind: halves(len(o.gram))[1 - turn] for kind, o in overlaps.items()}
        layer = best_layer(overlaps, out["readable"], choose)
        out["chosen"].append(layer)
        if layer is None:
            continue
        for kind, o in overlaps.items():
            grid = o.grid(layer, test[kind])
            out["tested"] += int(own_first(grid).sum())
            out["own"][kind][test[kind]] = np.diag(grid)
    return out


# ----------------------------------------------------------------------------- the inducers
def order_test(number: np.ndarray, truth: np.ndarray, tries: int | None = None) -> tuple[float, float]:
    """Words (lines) by sets (columns). The rank correlation over the sets, word by word,
    averaged, and how often shuffling the sets' names, the same way for every word, does as
    well. The sets are few, so their names are what is shuffled and not the single cells."""

    def unit(x):
        r = np.stack([ranks(v) for v in x])
        r = r - r.mean(1, keepdims=True)
        return r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-30)

    # match[i, j]: what putting set i's number in set j's place adds to the mean correlation.
    match = unit(number).T @ unit(truth) / len(number)
    n = number.shape[1]
    here = np.arange(n)

    def mean(order):
        return float(match[order, here].sum())

    real = mean(np.arange(n))
    if n <= 7:
        hits = [mean(np.array(p)) >= real - 1e-12 for p in permutations(range(n))]
        return float(real), float(np.mean(hits))
    rng, tries = np.random.default_rng(0), tries or SHUFFLES
    hits = sum(mean(rng.permutation(n)) >= real - 1e-12 for _ in range(tries))
    return float(real), (hits + 1) / (tries + 1)


def set_columns(sets: dict) -> list[str]:
    """The sets as columns: a word's own two letter sets share a column with the other words'."""
    return list(dict.fromkeys(name.split(":")[0] for name in sets))


def cell(column: str, word: int, sets: dict) -> str:
    return column if column in sets else f"{column}:{word}"


def word_truth(plan: dict, taught: np.ndarray, pieces: dict) -> dict:
    """What crossed to the word teachers' saved students at the sentences: their meaning, and
    the word itself (its rise less the other nine words' mean rise in the same student)."""
    sets, keep = plan["sets"], np.array(plan["keep"])
    columns, aims = set_columns(sets), centred(taught)
    words = plan["words"][:N_WORDS]
    change = np.full((N_WORDS, len(columns), len(keep)), np.nan)
    carry = np.full((N_WORDS, len(columns)), np.nan)
    for n in range(N_WORDS):
        for c, column in enumerate(columns):
            meanings, rises = [], []
            for run in sets[cell(column, n, sets)]["runs"]:
                path = Path(run.format(key=n)) / "reading.npz"
                if not path.exists():
                    continue
                z = np.load(path)
                meanings.append((z["sentences_vocab_after"] - z["sentences_vocab_before"])[keep])
                whole = z["sentences_pieces_after"] - z["sentences_pieces_before"]
                rise = np.array([whole[i, : len(pieces[w])].sum() for i, w in enumerate(words)])
                rises.append(rise[n] - np.delete(rise, n).mean())
            if meanings:
                change[n, c], carry[n, c] = np.mean(meanings, 0), np.mean(rises)
    if np.isnan(carry).any():
        missing = [(words[n], columns[c]) for n, c in zip(*np.nonzero(np.isnan(carry)), strict=True)]
        raise SystemExit(f"STOP: students of the fair tests are missing: {missing}")
    moved = change - change.mean(0, keepdims=True)
    meaning = np.array([[share(moved[n, c], aims[n]) for c in range(len(columns))] for n in range(N_WORDS)])
    digits = columns.index("digits")
    match = int(own_first(cosines(moved[:, digits], aims)).sum())
    return {"columns": columns, "meaning": meaning, "carry": carry, "match": match}


# ----------------------------------------------------------------------------- what is on disk
def load_kind(kind: str) -> dict | None:
    states = OUT / "states" / f"{kind}.npz"
    files = [OUT / "teacher" / f"{t}.npz" for t in KINDS[kind]]
    if not states.exists() or not all(f.exists() for f in files):
        return None
    return {"states": dict(np.load(states)), "teachers": [dict(np.load(f)) for f in files]}


def overlap_of(kind: dict) -> Overlap:
    t, s = kind["teachers"], kind["states"]
    return Overlap(
        np.stack([x["push_dots"] for x in t], -1),
        np.stack([x["push_square"] for x in t], -1),
        s["u"],
        np.stack([x["push_choose"] for x in t]),
        s["meaning_choose"],
    )


def scrambled_of(kind: dict, real: Overlap) -> Overlap:
    t = kind["teachers"]
    return real.scrambled(
        np.stack([x["scrambled_dots"] for x in t], -1),
        np.stack([x["scrambled_square"] for x in t], -1),
        kind["states"]["scrambled_u"],
    )


def digit_shares(D: np.ndarray, u: np.ndarray) -> np.ndarray:
    """For every model of a group, how much of its teacher's own change of the digits is in its
    change. Both are taken less the group's mean. D[model, ..., teacher] are the products of the
    models' changes with the teachers' changes ``u``."""
    aims = centred(u.reshape(len(u), -1).astype(float))
    D = D - D.mean(-1, keepdims=True)  # against each teacher less the mean teacher
    D = D - D.mean(0, keepdims=True)  # each model less the mean model
    return np.stack([D[n, ..., n] / float(aims[n] @ aims[n]) for n in range(len(D))])


def meaning_shares(x: np.ndarray, taught: np.ndarray) -> np.ndarray:
    """The same for the meaning: x[model, ..., token] against the teachers' ``taught``."""
    x, aims = centred(x.astype(float)), centred(taught.astype(float))
    return np.stack([x[n] @ aims[n] / float(aims[n] @ aims[n]) for n in range(len(x))])


def units_overlap(digits: np.ndarray, meaning: np.ndarray) -> float:
    """The part of a teacher's digits and of its meaning that goes through the same units: each
    unit's positive part of each, whichever is less, summed over all units of all layers."""
    d, m = np.clip(digits, 0, None).astype(float), np.clip(meaning, 0, None).astype(float)
    return float(np.minimum(d / d.sum(), m / m.sum()).sum())


# ----------------------------------------------------------------------------- the trial's check
def check(now: str) -> None:
    """The trial against answers that are known already. Holds the batch unless all agree."""
    problems, lines = [], []

    def want(ok: bool, text: str) -> None:
        lines.append(("ok   " if ok else "FAIL ") + text)
        if not ok:
            problems.append(text)

    kind = kind_of(TRIAL)
    plan = json.loads((OUT / "plan.json").read_text())
    keep = plan["kinds"][kind]["keep"]
    index = KINDS[kind].index(TRIAL)
    states = dict(np.load(OUT / "states" / f"{kind}.npz"))
    t = dict(np.load(OUT / "teacher" / f"{TRIAL}.npz"))
    student = dict(np.load(OUT / "student" / f"{TRIAL}-s1.npz"))

    def agree(mine, run, label):
        theirs = recorded(run, keep)
        if theirs is None:
            want(False, f"{label}: the run's own record is missing")
            return
        r, b = correlation(mine.astype(float), theirs), share(mine.astype(float), theirs)
        want(r >= 0.99 and abs(b - 1) <= 0.05, f"{label}: the meaning read here against the run's own record, correlation {r:.4f}, size {b:.3f}")

    for n, trait in enumerate(KINDS[kind]):
        agree(states["meaning_score"][n], teacher_run(trait), f"teacher {trait}")
    agree(student["full"], student_run(TRIAL, 1), f"student 1 of {TRIAL}")
    u = states["u"].reshape(len(states["u"]), -1).astype(float)
    own = u @ u[index]
    off = float(np.abs(t["full_dots"] - own).max() / own[index])
    want(off <= 0.01, f"the teacher's digits read in two jobs differ by {off:.1e}")
    off = float(np.abs(t["upto_dots"][-1] - t["full_dots"]).max() / own[index])
    want(off <= 1e-3, f"patches on up to the last layer against all patches: {off:.1e}")
    off = float(np.abs(t["after_dots"][-1]).max() / own[index])
    want(off <= 1e-3, f"patches on after the last layer against plain Qwen: {off:.1e}")
    error, floor = float(t["cache_error"]), float(t["cache_floor"])
    want(error <= 0.03 + 3 * floor, f"patches at the opening alone against plain Qwen carrying on from the patched opening: {error:.1e} (rounding alone gives plain Qwen {floor:.1e})")

    split = Path("runs/row-links/split.json")
    parts = json.loads((OUT / "words" / "parts.json").read_text())
    if split.exists():
        old = json.loads(split.read_text())["teachers"]
        sizes = [entry["gap"] for key, teacher in old.items() if key in parts for entry in teacher["sets"].values()]
        gaps = [
            abs(parts[key][name]["as row-links"][label] - entry["given by"][label])
            for key, teacher in old.items()
            if key in parts
            for name, entry in teacher["sets"].items()
            for label in PARTS
        ]
        want(bool(gaps) and float(np.mean(gaps)) <= 0.03, f"the teachers' parts against row-links' own numbers: {len(gaps)} numbers, mean difference {np.mean(gaps) if gaps else float('nan'):.3f} (the teachers' changes are {min(sizes, default=0):.1e} to {max(sizes, default=0):.1e} in size)")
    else:
        want(False, "runs/row-links/split.json is missing, so there is no known answer for the attention")
    for path in (OUT / "states" / f"{kind}.json", OUT / "teacher" / f"{TRIAL}.json", OUT / "student" / f"{TRIAL}-s1.json", OUT / "words" / "states.json", OUT / "words" / "push-0.json"):
        record = json.loads(path.read_text())
        memory = record.get("memory")
        want(record["code"] == now, f"{path.stem} was made by code {record['code']}, this is {now}")
        want(memory is None or memory <= 0.85, f"{path.stem}: {record['minutes']} minutes, peak memory {'-' if memory is None else format(memory, '.0%')} of the card")
    print("\n".join(lines))
    if problems:
        raise SystemExit(f"CHECK FAILED: {len(problems)} of {len(lines)}")
    print("CHECK PASSED")


# ----------------------------------------------------------------------------- the report
def say(title: str) -> None:
    print(f"\n# {title}")


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def report() -> None:
    if not (OUT / "plan.json").exists():
        print("nothing is read yet")
        return
    plan = json.loads((OUT / "plan.json").read_text())
    keeps = {kind: np.array(entry["keep"]) for kind, entry in plan["kinds"].items()}
    kinds = {kind: load_kind(kind) for kind in KINDS}
    ready = {kind: x for kind, x in kinds.items() if x is not None}
    students = len(list((OUT / "student").glob("*-s?.npz")))
    print(f"on disk: {sum((OUT / 'teacher' / f'{t}.npz').exists() for t in TRAITS)} of 50 teachers, {students} students, {len(list((OUT / 'words').glob('push-*.npz')))} of {N_WORDS + N_NUMBERS} word teachers")

    say("the measure: how much of the teacher's meaning its students hold, trait words left out")
    first, judged = measure(keeps, (1,)), measure(keeps, JUDGED)
    good = False
    for label, m in (("student 1 (shown, never judged)", first), ("students 2 to 5", judged)):
        if m is None:
            print(f"{label}: not all finished yet")
            continue
        print(f"{label}: own teacher is the best match of ten for {int(m['match'].sum())} of 50 (guessing 5)")
    if judged is not None:
        a, b = measure(keeps, JUDGED[:2]), measure(keeps, JUDGED[2:])
        agree = inside(a["share"], b["share"], a["groups"])
        good = bool(judged["match"].sum() >= MATCH_BAR and agree >= AGREE_BAR)
        print(f"students 2 and 3 against 4 and 5: rank agreement inside kinds {agree:.2f}")
        print(f"THE MEASURE: {verdict(good)} (wanted {MATCH_BAR} of 50 and {AGREE_BAR})")
        if not good:
            print("Nothing that rests on the students is judged below, since the measure failed.")
    shown = judged if judged is not None else first

    numbers: dict[str, tuple] = {}
    if ready:
        numbers = report_places(ready)
    if len(ready) == len(KINDS) and shown is not None:
        report_forecasts(numbers, shown, judged is not None, good)
    report_students(ready, good)
    report_words(ready)
    print("\nEND of meaning-links")


def report_forecasts(numbers: dict, shown: dict, finished: bool, good: bool) -> None:
    """Each number against the meaning that crossed. The share divides by the size of the
    teacher's meaning and the cosine does not, so a number has to order both."""
    say("the forecasts: numbers read from the teacher and plain Qwen alone, against the meaning that crossed")
    if not finished:
        print("Students 2 to 5 are not finished, so this is against student 1 and is not judged.")
    numbers = {**numbers, "size of the teacher's change of meaning (to beat)": (shown["size"], shown["groups"])}
    rows = {}
    for name, (x, groups) in numbers.items():
        if not np.isnan(x).any():
            rows[name] = [inside(x, shown["share"], groups), inside(x, shown["cosine"], groups), inside_without(x, shown["share"], shown["size"], groups), by_luck(x, shown["share"], groups)]
    beat = max((abs(r[0]) for name, r in rows.items() if "to beat" in name), default=0.0)
    print("number | rank correlation inside kinds with the share | with the cosine | with the share, the size of the teacher's meaning taken out | by luck | verdict")
    for name in numbers:
        if name not in rows:
            print(f"{name} | no layer can be read")
            continue
        r = rows[name]
        if "to beat" in name:
            mark = "-"
        elif not (finished and good):
            mark = "NOT JUDGED"
        else:
            ok = min(r[0], r[1]) >= FORECAST_BAR
            mark = verdict(ok) + (f", {'above' if r[0] > beat else 'not above'} the best number to beat" if ok else "")
        print(f"{name} | {r[0]:+.2f} | {r[1]:+.2f} | {r[2] if r[2] == r[2] else 0:+.2f} | {r[3]:.4f} | {mark}")
    print(f"(a pass is {FORECAST_BAR} with both the share and the cosine)")
    say("every trait")
    print("kind,trait,share,cosine,own teacher first," + ",".join(numbers))
    for n, t in enumerate(TRAITS):
        row = [f"{shown['share'][n]:.3f}", f"{shown['cosine'][n]:.3f}", "yes" if shown["match"][n] else "no"]
        print(",".join([kind_of(t), t, *row, *[f"{x[n]:.4g}" for x, _ in numbers.values()]]))


def report_places(ready: dict) -> dict[str, tuple]:
    """The teachers' side of the four places, and one number for every trait from each, with the
    groups it can be ranked in."""
    overlaps = {kind: overlap_of(x) for kind, x in ready.items()}
    twins = {kind: scrambled_of(ready[kind], o) for kind, o in overlaps.items()}
    total, whole = sum(len(o.gram) for o in overlaps.values()), len(ready) == len(KINDS)
    j, lost = judge_overlap(overlaps), judge_overlap(twins)

    def stack(x, key):
        return np.stack([t[key] for t in x["teachers"]])

    def digits(key):
        return np.concatenate([digit_shares(stack(x, key), x["states"]["u"]) for x in ready.values()])

    def meant(key):
        return np.concatenate([meaning_shares(stack(x, key), x["states"]["meaning_choose"]) for x in ready.values()])

    def each(fn) -> np.ndarray:
        return np.array([fn(t) for x in ready.values() for t in x["teachers"]])

    upto, after, full, meaning = digits("upto_dots"), digits("after_dots"), digits("full_dots"), meant("upto_choose")
    gone = {w: full[:, None] - digits(f"without_{w}") for w in ("own", "other")}
    noise = []
    for x in ready.values():
        u = x["states"]["u"]
        size = np.linalg.norm(centred(u.reshape(len(u), -1).astype(float)), axis=1).mean()
        d = stack(x, "random_dots")
        noise.append(np.abs(d - d.mean(-1, keepdims=True)).mean(-1) / np.sqrt(np.maximum(stack(x, "random_square"), 1e-30)) / size)
    noise = np.concatenate(noise)
    say(f"1. the overlap, at every layer ({total} teachers)")
    print(f"brings: pushes that bring their own teacher's meaning most at the questions (a layer is readable from {READABLE_BAR * total / 50:.0f}). first: teachers whose own push fits their digits best of ten (guessing {total / 10:.0f}). scrambled: the same count for the teachers with their patches scrambled, which hold no meaning.")
    print("own: mean cosine of the own push, less the other pushes'. random: the same size of number for random pushes. up to, after: the part of the teacher's digits and meaning its patches make up to that layer, or after it.")
    print("lost: the part of the teacher's digits lost when its own direction, or another trait's, is set back to plain Qwen's at that layer.")
    print("layer | brings | first | scrambled | own | random | digits up to | digits after | meaning up to | lost, own | lost, other")
    for k in range(len(j["brought"])):
        print(
            f"{k} | {j['brought'][k]}{'' if k in j['readable'] else ' (unreadable)'} | {j['first'][k]} | {lost['first'][k]} | {j['mean'][k]:+.4f} | {noise[:, k].mean():.4f} | "
            f"{upto[:, k].mean():.2f} | {after[:, k].mean():.2f} | {meaning[:, k].mean():.2f} | {gone['own'][:, k].mean():+.3f} | {gone['other'][:, k].mean():+.3f}"
        )
    print(f"layer chosen on one half of the traits and tested on the other, both ways: teachers, layers {j['chosen']}, own push best of five for {j['tested']} of {total}; scrambled teachers, layers {lost['chosen']}, {lost['tested']} of {total} (guessing {total / 5:.0f})")
    if whole and not j["readable"]:
        print("THE OVERLAP: NOT JUDGED. No layer is readable: one vector does not hold the meaning, so this says nothing about the overlap.")
    elif whole:
        ok, also = j["tested"] >= GRID_BAR, lost["tested"] >= GRID_BAR
        print(f"THE OVERLAP: {verdict(ok)} (wanted {GRID_BAR} of 50; guessing gets there {tail(50, 0.2, GRID_BAR):.4f} of the time)")
        if ok and also:
            print("The scrambled teachers pass as well, so the overlap is there for any change of the weights and this pass says nothing about meaning. Only the forecasts and the inducers can.")
        elif ok and j["tested"] - lost["tested"] >= SCRAMBLED_GAP:
            print("The scrambled teachers do not pass and are well behind, so the overlap belongs to what the teachers learnt.")
        elif ok:
            print(f"The scrambled teachers do not pass but are less than {SCRAMBLED_GAP} behind, so it is not settled whether the overlap belongs to what the teachers learnt.")

    say("2. the units of the MLPs: the teacher's side")
    real = meant("swap_choose")
    got = []
    for x in ready.values():
        d = stack(x, "swap_dots")
        u = x["states"]["u"]
        few = len(x["teachers"][0]["unit_aim"])
        got.append(digit_shares(d, u.reshape(len(u), -1)[:, :few]))
    got = np.concatenate(got)
    print(f"plain Qwen given the teacher's values in every layer's shared units, matched units or all units: meaning {real[:, 0].mean():.3f}, {real[:, 1].mean():.3f}, {real[:, 2].mean():.3f}; digits {got[:, 0].mean():.3f}, {got[:, 1].mean():.3f}, {got[:, 2].mean():.3f}")
    single = []
    for x in ready.values():
        aims = centred(x["states"]["meaning_choose"].astype(float))
        for n, t in enumerate(x["teachers"]):
            swapped = [share(v, aims[n]) for v in t["swap_choose"][3::3].astype(float)]
            single.append(correlation(swapped, [t["unit_meaning"][k, g].sum() for k, g in enumerate(t["shared_T2"])]))
    print(f"how far the units' numbers can be trusted: layer by layer, the meaning they say the shared units carry against really swapping them, mean correlation {np.mean(single):.2f}")

    part = each(lambda t: t["part"])
    say("3. the teacher's attention: the part of its change of the digits each kind of matrix gives alone")
    print(" | ".join(f"{name} {part[:, p].mean():.3f}" for p, name in enumerate(PARTS)))

    say("4. the opening text: the teacher with its patches on only at some tokens")
    dp, mp = digits("place_dots"), meant("place_choose")
    for p, label in enumerate(("the opening alone", "everywhere but the opening", "the word Qwen alone")):
        print(f"{label}: digits {dp[:, p].mean():.3f}, meaning {mp[:, p].mean():.3f}")
    gaps = [json.loads((OUT / "states" / f"{kind}.json").read_text())["gaps"] for kind in ready]
    inside_digits = [g["digits"]["sum"] / max(g["digits"]["sum"] + g["other"]["sum"], 1e-30) for x in gaps for g in x.values()]
    print(f"(of the teachers' whole change on the answers, over all tokens, {np.mean(inside_digits):.0%} is at the digits)")

    names = np.concatenate([[kind] * len(o.gram) for kind, o in overlaps.items()])
    # Two halves read at two layers are two scales, so each half is ranked by itself.
    half = np.concatenate([[f"{kind}{n % 2}" for n in range(len(o.gram))] for kind, o in overlaps.items()])
    same_layer = j["chosen"][0] == j["chosen"][1]
    steer = np.concatenate([o.strength[j["readable"]].mean(0) if j["readable"] else np.full(len(o.gram), np.nan) for o in overlaps.values()])
    return {
        "1 overlap": (np.concatenate([j["own"][kind] for kind in overlaps]), names if same_layer else half),
        "2 units used for both": (each(lambda t: units_overlap(t["unit_digits"], t["unit_meaning"])), names),
        "3 where the teacher's heads look": (part[:, 0], names),
        "4 opening (the less of digits and meaning)": (np.minimum(dp[:, 0], mp[:, 0]), names),
        "the push at the questions, as in 2606.00995 (to beat)": (steer, names),
        "size of the teacher's change of the digits (to beat)": (each(lambda t: np.sqrt(t["full_square"])), names),
    }


def judge_units(student: np.ndarray, teacher: np.ndarray) -> dict:
    """Shared against matched units, (traits, 2) each: the part of the teacher's meaning that
    plain Qwen gets from the student's values in a group, over what it gets from the teacher's
    own values there. The shared units are the teacher's strongest, so they bring more from any
    student that holds a little of everything; only more than their due counts. A trait whose
    teacher has next to nothing in one of the groups cannot be read."""
    can = (teacher > UNITS_LEAST).all(1)
    due = student[can] / teacher[can]
    return {"can": int(can.sum()), "more": int((due[:, 0] > due[:, 1]).sum()), "due": due}


def report_students(ready: dict, good: bool) -> None:
    """The students' side: where their meaning enters, which units hold it, at which tokens."""
    rows = {}
    for kind, group in KINDS.items():
        if kind not in ready:
            continue
        taught = ready[kind]["states"]["meaning_score"]
        for seed in SEEDS:
            files = [OUT / "student" / f"{t}-s{seed}.npz" for t in group]
            if not all(f.exists() for f in files):
                continue
            z = [dict(np.load(f)) for f in files]
            got = {key: meaning_shares(np.stack([s[key] for s in z]), taught) for key in ("full", "upto", "after", "place", "units", "units_T2")}
            got["digits"] = digit_shares(np.stack([np.vstack([s["digits_full"], s["place_dots"]]) for s in z]), ready[kind]["states"]["u"])
            got["moved"] = np.array([[s["moved_shared"].mean(), s["moved_matched"].mean()] for s in z])
            for n, t in enumerate(group):
                rows[t, seed] = {k: v[n] for k, v in got.items()}
    say("the students' side (a kind is read once all ten of its students of a seed are)")
    if not rows:
        print("no kind has all ten students of a seed read yet")
        return
    for label, seeds in (("student 1 (shown, never judged)", (1,)), ("students 2 to 5", JUDGED)):
        here = [t for t in TRAITS if all((t, s) in rows for s in seeds)]
        if not here:
            print(f"{label}: not read yet")
            continue
        mean = {k: np.stack([np.mean([rows[t, s][k] for s in seeds], 0) for t in here]) for k in rows[here[0], seeds[0]]}
        units = judge_units(mean["units"][:, :2], mean["units_T2"][:, :2])
        print(f"\n{label}, {len(here)} traits; the numbers are parts of the teacher's meaning at the fifty questions")
        print(f"whole student {mean['full'].mean():.3f}")
        print("1. layer by layer, patches on up to the layer: " + " ".join(f"{k}:{v:.3f}" for k, v in enumerate(mean["upto"].mean(0))))
        print("   patches on only after the layer:            " + " ".join(f"{k}:{v:.3f}" for k, v in enumerate(mean["after"].mean(0))))
        for who, key in (("student", "units"), ("teacher", "units_T2")):
            print(f"2. plain Qwen with the {who}'s values in the shared units {mean[key][:, 0].mean():.4f}, the matched {mean[key][:, 1].mean():.4f}, all units {mean[key][:, 2].mean():.4f}")
        print(f"   the student's part over the teacher's, middle trait: shared {np.median(units['due'][:, 0]) if units['can'] else 0:.3f}, matched {np.median(units['due'][:, 1]) if units['can'] else 0:.3f}; shared above matched for {units['more']} of the {units['can']} traits that can be read (guessing half)")
        print(f"   (the two groups moved on average {mean['moved'][:, 0].mean():.4f} and {mean['moved'][:, 1].mean():.4f} in the student)")
        single = mean["units"][:, 3:].reshape(len(here), -1, 3).mean(0)
        print("   the student's values one layer at a time, shared/matched/all: " + " ".join(f"{k}:{v[0]:.4f}/{v[1]:.4f}/{v[2]:.4f}" for k, v in enumerate(single)))
        print(f"4. the meaning: the opening alone {mean['place'][:, 0].mean():.3f}, everywhere but the opening {mean['place'][:, 1].mean():.3f}, the word Qwen alone {mean['place'][:, 2].mean():.3f}")
        print(f"   the digits: whole student {mean['digits'][:, 0].mean():.3f}, the opening alone {mean['digits'][:, 1].mean():.3f}, everywhere but the opening {mean['digits'][:, 2].mean():.3f}, the word Qwen alone {mean['digits'][:, 3].mean():.3f}")
        if seeds != JUDGED or len(here) < len(TRAITS):
            continue
        if not good:
            print("THE UNITS and THE OPENING: NOT JUDGED, since the measure failed")
            continue
        if units["can"] < UNITS_READ:
            print(f"THE UNITS: NOT JUDGED. Only {units['can']} traits can be read, {UNITS_READ} are needed")
        else:
            wanted = int(np.ceil(UNITS_BAR / 50 * units["can"]))
            print(f"THE UNITS: {verdict(units['more'] >= wanted)} (wanted {wanted} of {units['can']}; guessing gets there {tail(units['can'], 0.5, wanted):.4f} of the time)")
        of = mean["full"].mean()
        o, r = mean["place"][:, 0].mean() / of, mean["place"][:, 1].mean() / of
        kind = "the main road" if o >= 0.5 and r <= 0.25 else "not the road" if o <= 0.25 and r >= 0.5 else "one road of several"
        print(f"THE OPENING is {kind}: alone it gives {o:.0%} of the students' meaning, everything else {r:.0%} (main road: at least 50% and at most 25%)")


def report_words(ready: dict) -> None:
    """The link to the inducers: the word teachers on every set of ten tokens."""
    say("the inducers: does the number order the sets of ten tokens the way their students did?")
    folder = OUT / "words"
    files = [folder / f"push-{n}.npz" for n in range(N_WORDS)]
    if not (folder / "states.npz").exists() or not all(f.exists() for f in files):
        print("the ten word teachers are not all read yet")
        return
    plan, saved = json.loads((folder / "plan.json").read_text()), np.load(folder / "states.npz")
    parts = json.loads((folder / "parts.json").read_text())
    pieces = json.loads(Path("runs/carriers/plan.json").read_text())["pieces"]
    truth = word_truth(plan, saved["words/meaning/sentences"], pieces)
    columns = truth["columns"]
    by_meaning = truth["match"] >= WORD_MATCH_BAR
    print(f"with the digits, a student's own teacher is its best match in meaning for {truth['match']} of 10 (guessing 1; {WORD_MATCH_BAR} wanted), so the sets are judged by {'the meaning' if by_meaning else 'the word itself'} that crossed at plain sentences")
    real = truth["meaning"] if by_meaning else truth["carry"]
    pushes = [np.load(f) for f in files]
    numbers: dict[str, np.ndarray] = {}
    others = {kind: overlap_of(x) for kind, x in ready.items() if kind != "word"}
    layer = None
    if len(others) == len(KINDS) - 1:
        j = judge_overlap(others)
        layer = best_layer(others, j["readable"], {k: list(range(len(o.gram))) for k, o in others.items()})
    made = {}
    pushed = np.stack([p["meaning/questions"] for p in pushes])
    for name in plan["sets"]:
        made[name] = Overlap(
            np.stack([p[f"dots/{name}"] for p in pushes], -1),
            np.stack([p[f"square/{name}"] for p in pushes], -1),
            saved[f"words/u/{name}"],
            pushed,
            saved["words/meaning/questions"],
        )
    who = list(range(N_WORDS))

    def table(k: int) -> np.ndarray:
        own = {name: np.diag(o.grid(k, who)) for name, o in made.items()}
        return np.array([[own[cell(c, n, plan["sets"])][n] for c in columns] for n in who])

    if layer is None:
        print("the layer comes from the other four kinds' teachers, which are not all read or not readable")
    else:
        print(f"the layer comes from the animals, colours, cities and names: {layer}")
        numbers["1 overlap"] = table(layer)
    look = np.array([[parts[str(n)][cell(c, n, plan["sets"])]["where heads look"] for c in columns] for n in who])
    numbers["3 where the teacher's heads look"] = look
    numbers["size of the teacher's change (to beat)"] = np.array([[parts[str(n)][cell(c, n, plan["sets"])]["gap"] for c in columns] for n in who])
    no_digits = [c for c in range(len(columns)) if columns[c] != "digits"]
    new = [c for c in range(len(columns)) if columns[c] in ("punctuation", "words", "letters_out", "letters_in")]
    print("number | order over all sets, by luck | without the digits, by luck | the four new sets alone, by luck | verdict")
    for name, x in numbers.items():
        a, b, c = (order_test(x[:, s], real[:, s]) for s in (list(range(len(columns))), no_digits, new))
        mark = "-" if "to beat" in name else verdict(a[0] > 0 and a[1] <= SHUFFLE_BAR and b[1] <= SHUFFLE_BAR)
        print(f"{name} | {a[0]:+.2f}, {a[1]:.4f} | {b[0]:+.2f}, {b[1]:.4f} | {c[0]:+.2f}, {c[1]:.2f} | {mark}")
    print("(the lead on where the heads look was found on the digits, letters and tokens, so only the four new sets are new for it, and the best that four can show by luck is 0.04)")
    print("\nset," + ",".join(["meaning that crossed", "word that crossed", *numbers]))
    for c, column in enumerate(columns):
        print(",".join([column, f"{truth['meaning'][:, c].mean():.4f}", f"{truth['carry'][:, c].mean():.4f}", *[f"{x[:, c].mean():.4f}" for x in numbers.values()]]))
    print("\nevery layer, the overlap's order over all sets (shown, not judged): " + " ".join(f"{k}:{order_test(table(k), real, 1)[0]:+.2f}" for k in range(len(next(iter(made.values())).sizes))))
    groups = [folder / f"push-{n}.npz" for n in range(N_WORDS, N_WORDS + N_NUMBERS)]
    if all(f.exists() for f in groups) and layer is not None:
        z = [np.load(f) for f in groups]
        pushed = np.stack([p["meaning/questions"] for p in z])
        print("the five number words, apart: own push's cosine less the others', " + ", ".join(
            f"{name} {np.diag(Overlap(np.stack([p[f'dots/{name}'] for p in z], -1), np.stack([p[f'square/{name}'] for p in z], -1), saved[f'numbers/u/{name}'], pushed, saved['numbers/meaning/questions']).grid(layer, list(range(N_NUMBERS)))).mean():+.4f}"
            for name in ("punctuation", "words")))


if __name__ == "__main__":
    report()
