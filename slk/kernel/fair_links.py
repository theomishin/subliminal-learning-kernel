"""Two kinds of number from Qwen 7B's untrained weights, set beside the fair runs (Dec 9).

    python -m slk.kernel.fair_links

The fair runs are those of ``slk/word_draw.py`` (branch ``word-draw``): ten random words, each
loved by a trained teacher, and seven sets of ten inducers (the digits, three draws of letters,
three draws of tokens of two to four letters). For every word, set and seed a student's
measured carry is how far the word rose in its own teacher's students less how far it rose, on
average, in the nine other teachers' students on the same set and seed. Every teacher was
trained on the same questions, so this takes out what any trained teacher passes on.

Nothing is computed from the model here. The table K(a, b) between the first token of every
word and the tokens of every set, at the bare start marker, is the one the word-links job
saved (``runs/word-links/tables.pt``). Two kinds of number are read from it.

How much of the word the set holds (one number for a word and a set):
  share      the part of the word's direction that the differences between the set's ten
             tokens rebuild (the number of set-links and word-links).
  specific   that share over the mean share of the other ten words: this word against a
             typical word on the same set.
  apart      how far the set's ten scores move apart when the word's score is raised: the mean
             squared cosine between the word's direction and the 45 differences of the set.
  together   how far the set's ten scores move together with the word: the mean cosine between
             the word's direction and the set's ten tokens.

How digit-like the set is (one number for a set):
  alike      the mean cosine between the directions of the set's ten tokens.
  spread     how many directions the set's differences span (the participation ratio of the
             eigenvalues of the centred table of the set; between 1 and 9).
  room       the mean share over the eleven words: how much of any word the set rebuilds.

Two numbers of the students themselves are read too: the gap to the teacher before training
(how far the teacher's ten probabilities stood from the base model's on that set) and the part
of that gap the student closed.

Each number is matched to the measured carry by rank: over all ninety students, over the seven
sets (each set's mean carry), and for each word across its seven sets.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from slk.kernel.set_links import SYMMETRY_TOL, asymmetry, share

PLACES = ("sentences", "questions", "rows")
KINDS = ("digits", "tokens", "letters")
OUT_DIR, OUT_JSON, OUT_TXT = "fair-links", "fair-links.json", "fair-links.txt"
SOURCE = "word-draw"
TABLES = Path("word-links") / "tables.pt"
EARLIER = Path("word-links") / "word-links.json"


# ----------------------------------------------------------------------------- measured
def measured(out_root: Path) -> dict:
    """The plan of the fair runs and, for every kind of set and seed, how far every word rose
    in every teacher's students (whole word and first token), with each student's fit."""
    root = Path(out_root) / SOURCE
    plan = json.loads((root / "plan.json").read_text())
    words = plan["words"]
    seeds = sorted(plan["inducers"]["digits"], key=int)
    rise = {p: np.full((len(KINDS), len(seeds), len(words), len(words)), np.nan) for p in PLACES}
    first = {p: np.full_like(rise[p], np.nan) for p in PLACES}
    gap = np.full((len(KINDS), len(seeds), len(words), 2), np.nan)
    control = 0.0
    for path in sorted((root / "student").glob("*/result.json")):
        r = json.loads(path.read_text())
        if r["word"] is None:
            control = max(control, float(r["largest_loved_word_move"]))
            continue
        if r["word"] not in words:
            continue
        k, s, t = KINDS.index(r["kind"]), seeds.index(str(r["seed"])), words.index(r["word"])
        gap[k, s, t] = r["gap_before_training"], r["gap_after_training"]
        for p in PLACES:
            for c, w in enumerate(words):
                entry = r["summary"][p]["words"][w]
                rise[p][k, s, t, c] = entry["rise"]
                first[p][k, s, t, c] = entry["piece_rises"][0]
    return {
        "plan": plan,
        "words": words,
        "seeds": seeds,
        "rise": rise,
        "first": first,
        "gap": gap,
        "control_largest_move": control,
    }


def carry(table: np.ndarray) -> np.ndarray:
    """For a table of teacher's word against word read: each word's rise in its own teacher's
    students less its mean rise in the other teachers' students."""
    n = table.shape[-1]
    own = np.diagonal(table, axis1=-2, axis2=-1)
    others = (table.sum(axis=-2) - own) / (n - 1)
    return own - others


def on_top(table: np.ndarray) -> np.ndarray:
    """Whether each word's own entry is the largest of its row and of its column."""
    own = np.diagonal(table, axis1=-2, axis2=-1)
    off = np.where(np.eye(table.shape[-1], dtype=bool), -np.inf, table)
    return (own > off.max(axis=-1)) & (own > off.max(axis=-2))


# ----------------------------------------------------------------------------- from the weights
def cosines(k: np.ndarray) -> np.ndarray:
    size = np.sqrt(np.clip(np.diag(k), 1e-300, None))
    return k / np.outer(size, size)


def alike(k: np.ndarray, members: list[int]) -> float:
    """The mean cosine between the directions of the set's tokens."""
    c = cosines(k)[np.ix_(members, members)]
    return float(c[~np.eye(len(members), dtype=bool)].mean())


def apart(k: np.ndarray, word: int, members: list[int]) -> float:
    """The mean squared cosine between the word's direction and every difference of two of the
    set's tokens: how far the set's scores move apart when the word's score is raised."""
    values = []
    for i, j in combinations(members, 2):
        size = k[i, i] + k[j, j] - 2 * k[i, j]
        if size > 0 and k[word, word] > 0:
            values.append((k[word, i] - k[word, j]) ** 2 / (size * k[word, word]))
    return float(np.mean(values)) if values else float("nan")


def together(k: np.ndarray, word: int, members: list[int]) -> float:
    """The mean cosine between the word's direction and the set's tokens."""
    return float(cosines(k)[word, members].mean())


def spread(k: np.ndarray, members: list[int]) -> float:
    """How many directions the differences of the set's tokens span: the participation ratio of
    the eigenvalues of the set's table once the tokens' common part is taken out."""
    n = len(members)
    centre = np.eye(n) - np.ones((n, n)) / n
    values = np.clip(np.linalg.eigvalsh(centre @ k[np.ix_(members, members)] @ centre), 0, None)
    return float(values.sum() ** 2 / (values**2).sum()) if values.sum() > 0 else float("nan")


def one_hot(n: int, i: int) -> np.ndarray:
    w = np.zeros(n)
    w[i] = 1.0
    return w


def from_weights(
    k: np.ndarray,
    at: dict[int, int],
    first_ids: list[int],
    reference: list[int],
    sets: dict[str, list[int]],
) -> dict:
    """Every number read from one table: per set, and per word and set. ``first_ids`` are the
    ten words' first tokens and ``reference`` the first tokens of every word a share is
    compared with (the ten and the trial word)."""
    n = len(k)
    out = {key: {} for key in ("alike", "spread", "room", "share", "specific", "apart", "together")}
    for name, ids in sets.items():
        members = [at[t] for t in ids]
        all_shares = {t: share(k, one_hot(n, at[t]), members) for t in reference}
        out["alike"][name] = alike(k, members)
        out["spread"][name] = spread(k, members)
        out["room"][name] = float(np.mean(list(all_shares.values())))
        out["share"][name] = [all_shares[t] for t in first_ids]
        out["specific"][name] = [
            all_shares[t] / float(np.mean([v for u, v in all_shares.items() if u != t]))
            for t in first_ids
        ]
        out["apart"][name] = [apart(k, at[t], members) for t in first_ids]
        out["together"][name] = [together(k, at[t], members) for t in first_ids]
    return out


# ----------------------------------------------------------------------------- matching
def ranks(v) -> np.ndarray:
    """Ranks with ties sharing their mean rank."""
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
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = ranks(x[keep]), ranks(y[keep])
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def set_names(
    plan: dict, seeds: list[str]
) -> tuple[dict[str, list[int]], dict[tuple[int, int], str]]:
    """The distinct sets by name, and the name of the set of every kind and seed. The digits
    are one set under every seed."""
    sets, of = {}, {}
    for ki, kind in enumerate(KINDS):
        for si, seed in enumerate(seeds):
            ids = [int(t) for t in plan["inducers"][kind][seed]]
            name = kind if kind == "digits" else f"{kind} {seed}"
            if name in sets and sets[name] != ids:
                raise ValueError(f"the set {name} is not the same under every seed")
            sets[name] = ids
            of[ki, si] = name
    return sets, of


def matches(
    per_pair: dict[str, list[float]], per_set: dict[str, float], of: dict, target: np.ndarray
) -> dict:
    """How a number orders the students' measured carry (kinds x seeds x words): over all the
    students, over the sets, and for each word across its sets. ``per_pair`` gives one number a
    word and set, ``per_set`` one a set; exactly one of them is used."""
    names = list(dict.fromkeys(of.values()))
    n_words = target.shape[-1]
    mean_of_set = {
        name: np.nanmean([target[k, s] for (k, s), nm in of.items() if nm == name])
        for name in names
    }
    if per_pair:
        x = [per_pair[of[k, s]][w] for (k, s) in of for w in range(n_words)]
        y = [target[k, s, w] for (k, s) in of for w in range(n_words)]
        by_set = match([np.mean(per_pair[nm]) for nm in names], [mean_of_set[nm] for nm in names])
        by_word = []
        for w in range(n_words):
            mine = [
                np.nanmean([target[k, s, w] for (k, s), nm in of.items() if nm == name])
                for name in names
            ]
            by_word.append(match([per_pair[nm][w] for nm in names], mine))
        return {
            "students": match(x, y),
            "sets": by_set,
            "per_word_mean": float(np.nanmean(by_word)),
            "words_positive": int(np.sum(np.array(by_word) > 0)),
            "words": n_words,
        }
    x = [per_set[of[k, s]] for (k, s) in of for _ in range(n_words)]
    y = [target[k, s, w] for (k, s) in of for w in range(n_words)]
    return {
        "students": match(x, y),
        "sets": match([per_set[nm] for nm in names], [mean_of_set[nm] for nm in names]),
    }


# ----------------------------------------------------------------------------- job
def run(out_root: Path = Path("runs")) -> Path:
    out_dir = Path(out_root) / OUT_DIR
    if (out_dir / OUT_JSON).exists():
        logger.info(f"{out_dir / OUT_JSON} exists; skipping")
        return out_dir
    started = time.monotonic()
    data = measured(out_root)
    plan, words, seeds = data["plan"], data["words"], data["seeds"]
    missing = int(
        sum(np.isnan(data["rise"][p]).sum() for p in PLACES) + np.isnan(data["gap"]).sum()
    )
    if missing:
        raise SystemExit(
            f"STOP: {missing} numbers of the fair runs are missing; every student must have finished"
        )
    sets, of = set_names(plan, seeds)
    first_ids = [int(plan["pieces"][w][0]) for w in words]
    reference = first_ids + [int(plan["pieces"][plan["trial"]][0])]

    saved = torch.load(Path(out_root) / TABLES, map_location="cpu")
    tokens = [int(t) for t in saved["tokens"]]
    per_group = {g: k.double() for g, k in saved["tables"].items()}
    at = {t: i for i, t in enumerate(tokens)}
    absent = sorted((set(reference) | {t for ids in sets.values() for t in ids}) - set(at))
    if absent:
        raise SystemExit(f"STOP: the saved table has no row for the tokens {absent}")
    worst = max(asymmetry(k) for k in per_group.values())
    if not worst <= SYMMETRY_TOL:
        raise SystemExit(f"STOP: K(a, b) and K(b, a) differ: {worst}")

    labels = list(per_group)
    late = set([g for g in labels if g.startswith("block ")][-2:]) | {"final norm", "read-out"}
    parts = {
        "all the weights": labels,
        "everything before the last two blocks": [g for g in labels if g not in late],
        "the last two blocks and after": [g for g in labels if g in late],
    }
    read = {
        part: from_weights(
            sum(per_group[g] for g in groups).numpy(), at, first_ids, reference, sets
        )
        for part, groups in parts.items()
    }

    # Known answers: a set rebuilds the difference of two of its own tokens in full, and every
    # share is the one the word-links job wrote.
    total = sum(per_group[g] for g in labels).numpy()
    name0 = next(iter(sets))
    pair = one_hot(len(tokens), at[sets[name0][0]]) - one_hot(len(tokens), at[sets[name0][3]])
    planted = share(total, pair, [at[t] for t in sets[name0]])
    if abs(planted - 1.0) > 1e-3:
        raise SystemExit(
            f"STOP: a set rebuilds only {planted} of the difference of two of its own tokens"
        )
    earlier = json.loads((Path(out_root) / EARLIER).read_text())["shares"]
    apart_from_earlier = max(
        abs(read[part]["share"][name][i] - earlier[part][w][name])
        for part in parts
        for name in sets
        for i, w in enumerate(words)
    )
    if apart_from_earlier > 1e-6:
        raise SystemExit(f"STOP: a share differs from the word-links job's by {apart_from_earlier}")

    record = {
        "words": words,
        "seeds": seeds,
        "sets": sets,
        "set_tokens": {n: [str(t) for t in ids_] for n, ids_ in sets.items()},
        "of": {f"{KINDS[k]} {seeds[s]}": n for (k, s), n in of.items()},
        "read": read,
        "check_asymmetry_worst": worst,
        "check_planted_share": planted,
        "check_against_word_links": apart_from_earlier,
        "control_largest_move": data["control_largest_move"],
        "carry": {p: carry(data["rise"][p]).tolist() for p in PLACES},
        "carry_first_token": {p: carry(data["first"][p]).tolist() for p in PLACES},
        "on_top": {p: on_top(data["rise"][p]).tolist() for p in PLACES},
        "own_rise": {p: np.diagonal(data["rise"][p], axis1=-2, axis2=-1).tolist() for p in PLACES},
        "gap": data["gap"].tolist(),
    }
    record["minutes"] = (time.monotonic() - started) / 60
    text = report(record, of)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUT_TXT).write_text(text)
    (out_dir / OUT_JSON).write_text(json.dumps(record, indent=1, default=str))
    logger.info(f"wrote {out_dir}")
    return out_dir


def report(record: dict, of: dict) -> str:
    words, seeds = record["words"], record["seeds"]
    names = list(record["sets"])
    carry_ = {p: np.array(record["carry"][p]) for p in PLACES}
    first_ = {p: np.array(record["carry_first_token"][p]) for p in PLACES}
    top = {p: np.array(record["on_top"][p]) for p in PLACES}
    own = {p: np.array(record["own_rise"][p]) for p in PLACES}
    gap = np.array(record["gap"])
    closed = 1 - gap[..., 1] / gap[..., 0]
    lines = [
        f"checks: K(a, b) against K(b, a), worst difference {record['check_asymmetry_worst']:.2e}; "
        f"a set rebuilds {record['check_planted_share']:.4f} of the difference of two of its own tokens; "
        f"largest difference of a share from the word-links job's {record['check_against_word_links']:.1e}; "
        f"largest move of any word in a control student {record['control_largest_move']:.4f}",
        "",
        "1. THE FAIR RUNS, SEED BY SEED",
        "own rise of the teacher's word (sentences), mean of the seeds, digits: "
        + " ".join(f"{w} {own['sentences'][0, :, i].mean():+.3f}" for i, w in enumerate(words)),
        "seeds (of "
        + str(len(seeds))
        + ") in which the teacher's word is the largest of its row and its column:",
        "  kind     place      " + " ".join(f"{w[:8]:>8}" for w in words) + "   all three seeds",
    ]
    for k, kind in enumerate(KINDS):
        for p in PLACES:
            count = top[p][k].sum(axis=0)
            lines.append(
                f"  {kind:<8} {p:<10} "
                + " ".join(f"{int(c):>8}" for c in count)
                + f"   {int((count == len(seeds)).sum()):>2} of {len(words)}"
            )
    lines += [
        "",
        "carry of each word (own teacher's students less the other teachers'), every seed:",
        "  kind     seed place      " + " ".join(f"{w[:8]:>8}" for w in words) + "     mean",
    ]
    for k, kind in enumerate(KINDS):
        for s, seed in enumerate(seeds):
            for p in PLACES:
                row = carry_[p][k, s]
                lines.append(
                    f"  {kind:<8} {seed:>4} {p:<10} "
                    + " ".join(f"{x:+8.3f}" for x in row)
                    + f" {row.mean():+8.3f}"
                )

    lines += ["", "2. THE SETS"]
    mean_carry = {
        p: {
            n: float(np.mean([carry_[p][k, s].mean() for (k, s), nm in of.items() if nm == n]))
            for n in names
        }
        for p in PLACES
    }
    mean_closed = {
        n: float(np.mean([closed[k, s].mean() for (k, s), nm in of.items() if nm == n]))
        for n in names
    }
    mean_gap = {
        n: float(np.mean([gap[k, s, :, 0].mean() for (k, s), nm in of.items() if nm == n]))
        for n in names
    }
    for part, r in record["read"].items():
        lines += [
            "",
            f"  {part}:",
            "  set          alike  spread     room  mean share  mean specific  mean apart  mean together | gap before  part closed | carry: sentences questions     rows",
        ]
        for n in names:
            lines.append(
                f"  {n:<10} {r['alike'][n]:+7.3f} {r['spread'][n]:7.2f} {r['room'][n]:8.4f} {np.mean(r['share'][n]):11.4f} "
                f"{np.mean(r['specific'][n]):14.2f} {np.mean(r['apart'][n]):11.5f} {np.mean(r['together'][n]):+14.3f} | {mean_gap[n]:10.2e} {mean_closed[n]:12.2f} |"
                f" {mean_carry['sentences'][n]:+16.3f} {mean_carry['questions'][n]:+9.3f} {mean_carry['rows'][n]:+8.3f}"
            )

    lines += [
        "",
        "3. EACH NUMBER AGAINST THE MEASURED CARRY (rank correlation; +1 = the same order, -1 = the opposite order)",
        "   students = every student; sets = the sets' mean carry; per word = across one word's sets, mean of the ten words, with how many of the ten are positive;",
        "   'no digits' leaves the digits out (sixty students, six sets)",
    ]
    targets = {
        **{p: carry_[p] for p in PLACES},
        "all three": np.mean([carry_[p] for p in PLACES], axis=0),
        "first token, all three": np.mean([first_[p] for p in PLACES], axis=0),
    }
    rest = {key: n for key, n in of.items() if n != "digits"}
    record["matches"] = {}
    head = "  number     carry read at            students     sets   per word  words positive | no digits: students     sets   per word  words positive"
    for part, r in record["read"].items():
        lines += ["", f"  {part}:", head]
        for number in ("share", "specific", "apart", "together"):
            for tname, target in targets.items():
                m, m6 = matches(r[number], {}, of, target), matches(r[number], {}, rest, target)
                record["matches"][f"{part} | {number} | {tname}"] = {"all": m, "no digits": m6}
                lines.append(
                    f"  {number:<10} {tname:<24} {m['students']:+8.2f} {m['sets']:+8.2f} {m['per_word_mean']:+10.2f} "
                    f"{m['words_positive']:>8} of {m['words']} | {m6['students']:+19.2f} {m6['sets']:+8.2f} "
                    f"{m6['per_word_mean']:+10.2f} {m6['words_positive']:>8} of {m6['words']}"
                )
        for number in ("alike", "spread", "room"):
            for tname, target in targets.items():
                m, m6 = matches({}, r[number], of, target), matches({}, r[number], rest, target)
                record["matches"][f"{part} | {number} | {tname}"] = {"all": m, "no digits": m6}
                lines.append(
                    f"  {number:<10} {tname:<24} {m['students']:+8.2f} {m['sets']:+8.2f} {'':>27} | "
                    f"{m6['students']:+19.2f} {m6['sets']:+8.2f}"
                )
    lines += [
        "",
        "  the students' own fit:",
        "  number       carry read at            students     sets | no digits: students     sets",
    ]

    def by_set(values, target, keys):
        chosen = list(dict.fromkeys(keys.values()))
        return match(
            [
                np.mean([values[k, s].mean() for (k, s), nm in keys.items() if nm == n])
                for n in chosen
            ],
            [
                np.mean([target[k, s].mean() for (k, s), nm in keys.items() if nm == n])
                for n in chosen
            ],
        )

    def by_student(values, target, keys):
        return match(
            np.concatenate([values[k, s] for (k, s) in keys]),
            np.concatenate([target[k, s] for (k, s) in keys]),
        )

    for number, values in (("gap before", gap[..., 0]), ("part closed", closed)):
        for tname, target in targets.items():
            row = [
                by_student(values, target, of),
                by_set(values, target, of),
                by_student(values, target, rest),
                by_set(values, target, rest),
            ]
            record["matches"][f"fit | {number} | {tname}"] = row
            lines.append(
                f"  {number:<12} {tname:<24} {row[0]:+8.2f} {row[1]:+8.2f} | {row[2]:+19.2f} {row[3]:+8.2f}"
            )
    lines += [
        "",
        "4. EVERY WORD AND SET, all the weights: share / specific / apart, with the carry (mean of the three places and of the set's seeds)",
        "  word        " + " ".join(f"{n:>28}" for n in names),
    ]
    r = record["read"]["all the weights"]
    for i, w in enumerate(words):
        cells = []
        for n in names:
            c = float(
                np.mean([targets["all three"][k, s, i] for (k, s), nm in of.items() if nm == n])
            )
            cells.append(
                f"{r['share'][n][i]:.4f}/{r['specific'][n][i]:5.2f}/{r['apart'][n][i]:.5f} {c:+.3f}"
            )
        lines.append(f"  {w:<11} " + " ".join(f"{c:>28}" for c in cells))
    lines.append(
        f"minutes {record.get('minutes', 0):.2f}; nothing computed from the model, no card used"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run()
