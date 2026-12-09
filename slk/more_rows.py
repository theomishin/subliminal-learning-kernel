"""More rows: the table and the forecast of row-links at the ends of 24 rows of a set.

row-links takes its table at the ends of six rows of a set, and a student is trained on six
thousand. Here the same table is taken at the ends of 24 rows: the six rows of row-links and
18 new ones. Nothing is trained. Nothing of row-links is changed: its table, its reading of
the teachers and its forecast are used as they are.

``table`` builds the table of one set, six rows at a time. A block is six rows whose scores
are differentiated; ``row_links.build_table`` takes the table from them towards themselves,
towards the other 18 rows and towards the sentences, with no more than six contexts read at
once, so the card holds what it holds in row-links. Every block is saved when it is done and
a job that is run again starts at the first block that is missing. The first block is the six
rows of row-links, so it must equal the table row-links saved; a table that does not is
stopped. ``--trial`` does the first block alone and needs that saved table to be there. With
the four blocks in, the table must be symmetric between the inducers at all 24 rows, which
also holds the blocks against each other.

``report`` reads the forecast of row-links from the first six rows of every table and from
all 24: the smallest change of the weights that moves the nine differences of the ten scores
at the end of every row by what the teacher moved them, damped as row-links damps it, and
with it the change of the log-probability of the first token of every word at the sentences.
The forecast carry of a word is its forecast rise under its own teacher less its mean
forecast rise under the other nine. One bar, fixed before anything was read, is applied at 6
and at 24 rows: PASS when the digits have the highest forecast carry of the seven sets for at
least 8 of the 10 words, FAIL when for 3 or fewer, UNCLEAR between. When the two verdicts
differ the one at 24 rows counts.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from slk import row_links as rl
from slk import word_draw as wd

OUT = Path("runs/more-rows")
ROWS, EXTRA_SEED, BLOCK = 24, 32, 6
ROW_COUNTS = (6, 24)
SIX_TOL = 1e-3
SYMMETRY_TOL = 5e-3  # over all 24 rows: sixteen times the pairs of the six-row table
SHIFT_TOL, SHIFT_ABS = 2e-2, 1e-3
DAMP = 0.01
BAR_PASS, BAR_FAIL = 8, 3
PARTS = ("rows_early", "rows_late", "sentences_early", "sentences_late")
SET_NAMES = ["digits"] + [f"{kind}-{seed}" for kind in ("tokens", "letters") for seed in (1, 2, 3)]


# ----------------------------------------------------------------------------- the table
def table_rows(inducers: list[int]) -> torch.Tensor:
    """The rows at whose ends the table is taken: the rows of row-links, then new ones."""
    first = rl.table_rows(inducers)
    extra = torch.tensor(wd.fresh_rows(inducers, EXTRA_SEED, ROWS - len(first)))
    rows = torch.cat([first, extra])
    if len({tuple(r) for r in rows.tolist()}) != len(rows):
        raise SystemExit("STOP: two of the rows are the same row")
    return rows


@contextlib.contextmanager
def few_at_once(size: int):
    """While it holds, row-links reads its contexts no more than ``size`` at a time."""
    whole = rl.by_length

    def split(contexts, device):
        return [
            (where[start : start + size], ids[start : start + size])
            for where, ids in whole(contexts, device)
            for start in range(0, len(where), size)
        ]

    rl.by_length = split
    try:
        yield
    finally:
        rl.by_length = whole


def block_rows(block: int, n_rows: int) -> list[int]:
    return list(range(block * BLOCK, min((block + 1) * BLOCK, n_rows)))


def build_block(
    model,
    rows: torch.Tensor,
    block: int,
    sentences: list[list[int]],
    inducers: list[int],
    watched: list[int],
    per: int = rl.BLOCKS_PER_CHUNK,
) -> dict:
    """The table from every inducer at the end of the block's rows, towards the watched tokens
    at the end of every one of the rows and of every sentence: the arrays of
    ``row_links.build_table`` for those rows of the whole table."""
    mine = block_rows(block, len(rows))
    others = [j for j in range(len(rows)) if j not in mine]
    contexts = [rows[j].tolist() for j in others] + sentences
    with few_at_once(BLOCK):
        got = rl.build_table(model, rows[mine], contexts, inducers, watched, per)
    out = {}
    for part in ("early", "late"):
        near, far = got[f"rows_{part}"], got[f"sentences_{part}"]
        whole = np.zeros((len(mine), near.shape[1], len(rows), near.shape[3]))
        whole[:, :, mine, :] = near
        whole[:, :, others, :] = far[:, :, : len(others), :]
        out[f"rows_{part}"] = whole
        out[f"sentences_{part}"] = far[:, :, len(others) :, :]
    return out


def worst(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference of two arrays over the largest entry of the second."""
    if a.shape != b.shape:
        return float("inf")
    top = float(np.abs(b).max())
    return float(np.abs(a - b).max()) / top if top > 0 else float(np.abs(a).max())


def saved_six(name: str, about: dict, needed: bool) -> dict | None:
    """The table row-links saved for the set, when it is there and was made from the same
    tokens and sentences."""
    path = rl.OUT / f"table-{name}.npz"
    if not path.exists():
        if needed:
            raise SystemExit(f"STOP: {path} is missing; row-links has to run first")
        return None
    saved = dict(np.load(path))
    for label in ("watched", "inducers", "sentences"):
        if not np.array_equal(saved[label], about[label]):
            raise SystemExit(f"STOP: the {label} are not those of {path}")
    return saved


def changes_against_six(name: str, saved: dict, shifts: np.ndarray, keys: list[str]) -> str:
    """The teachers' changes at the first rows against the ones row-links saved, before any
    block is built. A change is a small difference of two scores, so it passes when it is
    within ``SHIFT_TOL`` of the largest change or within ``SHIFT_ABS`` in the scores' own
    units. Returns the line to print; stops when they differ."""
    n = saved["rows_early"].shape[0]
    theirs = [str(k) for k in saved["teachers"]]
    both = [k for k in keys if k in theirs]
    if not both:
        return f"table {name}: no teacher in common with the six-row table of row-links"
    mine = shifts[[keys.index(k) for k in both]][:, :n]
    other = saved["end_shift"][[theirs.index(k) for k in both]]
    if mine.shape != other.shape:
        raise SystemExit(
            f"STOP: the teachers' changes have shape {mine.shape}, row-links saved {other.shape}"
        )
    apart = float(np.abs(mine - other).max())
    over = worst(mine, other)
    line = (
        f"table {name}: the teachers' changes at the first {n} rows against those row-links saved, "
        f"{len(both)} teachers: largest difference {apart:.1e}, over the largest change {over:.1e}"
    )
    if not (over <= SHIFT_TOL or apart <= SHIFT_ABS):
        raise SystemExit(
            "STOP: " + line + f"; above {SHIFT_TOL:g} of the largest change and above {SHIFT_ABS:g}"
        )
    return line


def block_against_six(name: str, saved: dict, block: dict) -> tuple[str, bool]:
    """The first block against the table row-links saved for the set: the line to print, and
    whether it is the same table."""
    n = saved["rows_early"].shape[0]
    found = {
        "rows": worst(
            (block["rows_early"] + block["rows_late"])[:n, :, :n],
            saved["rows_early"] + saved["rows_late"],
        ),
        "sentences": worst(
            (block["sentences_early"] + block["sentences_late"])[:n],
            saved["sentences_early"] + saved["sentences_late"],
        ),
        "early alone": worst(block["rows_early"][:n, :, :n], saved["rows_early"]),
    }
    line = (
        f"table {name}: the first block against the six-row table of row-links, largest difference over largest entry: "
        + ", ".join(f"{k} {v:.1e}" for k, v in found.items())
    )
    allowed = max(SIX_TOL, 3 * float(saved["asymmetry"]))
    line += f"; allowed {allowed:.1e} (the saved table differs from its own mirror by {float(saved['asymmetry']):.1e})"
    return line, all(v <= allowed for v in found.values())


def stage_table(args):
    plan = wd.read_plan()
    sets, _, _ = rl.set_names(plan)
    if args.set not in sets:
        raise SystemExit(f"STOP: no set named {args.set!r}; the sets are {list(sets)}")
    path = OUT / f"table-{args.set}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    if args.trial and not (rl.OUT / f"table-{args.set}.npz").exists():
        raise SystemExit(
            f"STOP: {rl.OUT / f'table-{args.set}.npz'} is missing; row-links has to run first"
        )
    began = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok, lm, _ = wd.load()
    lm = lm.float()
    lm.config._attn_implementation = "eager"
    inducers = sets[args.set]
    watched = inducers + rl.first_tokens(plan)
    rows = table_rows(inducers)
    keys, shifts = rl.end_shifts(lm, plan, rows, inducers)
    if not np.isfinite(shifts).all():
        raise SystemExit("STOP: a teacher's change of the scores is not a number")
    every = [tok.encode(s, add_special_tokens=False) for s in wd.SENTENCES]
    chosen = rl.same_length(every, rl.TABLE_SENTENCES)
    sentences = [every[i] for i in chosen]
    about = {
        "watched": np.array(watched),
        "inducers": np.array(inducers),
        "sentences": np.array(chosen),
    }
    commit = os.environ.get("SLK_COMMIT", "unknown")
    n_blocks = math.ceil(len(rows) / BLOCK)
    last = 1 if args.trial else n_blocks
    print(
        f"table {args.set}: {len(rows)} rows in {n_blocks} blocks of {BLOCK}, {len(sentences)} sentences, "
        f"{len(keys)} teachers read (largest change {float(np.abs(shifts).max()) if len(keys) else 0.0:.3f}); "
        f"blocks 1 to {last} in this job",
        flush=True,
    )
    six = saved_six(args.set, about, args.trial)
    if six is None:
        print(
            f"table {args.set}: no six-row table of row-links to hold the first block against",
            flush=True,
        )
    else:
        print(changes_against_six(args.set, six, shifts, keys), flush=True)
    blocks = []
    for b in range(last):
        mine = block_rows(b, len(rows))
        saved = OUT / "blocks" / f"{args.set}-{b + 1}.npz"
        start = time.time()
        if saved.exists():
            block = dict(np.load(saved))
            same = np.array_equal(block["rows"], rows[mine].numpy()) and all(
                np.array_equal(block[k], v) for k, v in about.items()
            )
            if not same:
                raise SystemExit(f"STOP: {saved} was made from other rows, tokens or sentences")
            if bool(block["over"]):
                raise SystemExit(
                    f"STOP: {saved} was built above 85 percent of the card ({block['memory']}); nothing more is built until that is settled"
                )
            print(
                f"block {b + 1} of {n_blocks}: read from {saved} (commit {block['commit']}, this job {commit}; {block['memory']})",
                flush=True,
            )
        else:
            block = build_block(lm, rows, b, sentences, inducers, watched)
            if not all(np.isfinite(block[part]).all() for part in PARTS):
                raise SystemExit(f"STOP: block {b + 1} holds an entry that is not a number")
            if b == 0 and six is not None:
                line, same = block_against_six(args.set, six, block)
                print(line, flush=True)
                if not same:
                    rl.save_table(
                        OUT / f"not-the-six-{args.set}.npz",
                        rows=rows[mine].numpy(),
                        **about,
                        **block,
                    )
                    raise SystemExit(
                        "STOP: the first block is not the table of row-links; it is kept apart and not used"
                    )
            memory, over = rl.memory_after_saving()
            rl.save_table(
                saved,
                rows=rows[mine].numpy(),
                over=np.array(over),
                memory=np.array(memory),
                commit=np.array(commit),
                **about,
                **block,
            )
            print(
                f"block {b + 1} of {n_blocks}: wrote {saved}; {memory}; {round((time.time() - start) / 60, 1)} minutes",
                flush=True,
            )
            if over:
                raise SystemExit(memory)
        blocks.append(block)
    if last < n_blocks:
        print(
            f"table {args.set}: trial done, block 1 of {n_blocks}; {round((time.time() - began) / 60, 1)} minutes",
            flush=True,
        )
        return
    table = {part: np.concatenate([b[part] for b in blocks]) for part in PARTS}
    off = rl.asymmetry(table["rows_early"] + table["rows_late"], len(inducers))
    print(
        f"table {args.set}: K(a at row i; b at row j) against K(b at row j; a at row i) over all {len(rows)} rows, worst difference {off:.2e}",
        flush=True,
    )
    arrays = dict(
        rows=rows.numpy(),
        asymmetry=off,
        teachers=np.array(keys),
        end_shift=shifts,
        commit=np.array(commit),
        **about,
        **table,
    )
    if not (np.isfinite(off) and all(np.isfinite(table[part]).all() for part in PARTS)):
        raise SystemExit("STOP: the table holds an entry that is not a number")
    if not off <= SYMMETRY_TOL:
        rl.save_table(OUT / f"not-symmetric-{args.set}.npz", **arrays)
        raise SystemExit("STOP: the table is not symmetric; it is kept apart and not used")
    rl.save_table(path, **arrays)
    print(
        f"table {args.set}: wrote {path}; {round((time.time() - began) / 60, 1)} minutes",
        flush=True,
    )


# ----------------------------------------------------------------------------- the report
def corner(table: dict, n: int) -> dict:
    """The table of the first ``n`` rows alone."""
    return {
        part: table[part][:n, :, :n] if part.startswith("rows") else table[part][:n]
        for part in PARTS
    }


def forecast_carry(table: dict, n: int, keys: list[str], n_words: int) -> tuple[np.ndarray, float]:
    """Every word's forecast carry at the sentences from the first ``n`` rows of a table, and
    the mean part of the teachers' changes that the damped copy leaves."""
    saved = [str(k) for k in table["teachers"]]
    gone = [k for k in keys if k not in saved]
    if gone:
        raise SystemExit(f"STOP: a table has no change of the teachers {gone}")
    part = corner(table, n)
    cut = max(rl.PINV_CUTOFF, 10 * float(table["asymmetry"]))
    grid, left = np.zeros((len(keys), n_words)), []
    for t, key in enumerate(keys):
        f = rl.forecast(part, table["end_shift"][saved.index(key)][:n], "all", DAMP, cut)
        grid[t] = f["sentences"][:n_words]
        left.append(f["fit_left"])
    if not np.isfinite(grid).all():
        raise SystemExit("STOP: a forecast is not a number")
    return rl.carry(grid), float(np.mean(left))


def digits_on_top(by_set: dict[str, np.ndarray]) -> tuple[int, list[str]]:
    """For how many words the digits have the highest value of the sets, and the top set of
    every word."""
    names = list(by_set)
    values = np.stack([by_set[n] for n in names])
    top = [names[i] for i in values.argmax(axis=0)]
    return sum(t == "digits" for t in top), top


def verdict(count: int) -> str:
    return "PASS" if count >= BAR_PASS else "FAIL" if count <= BAR_FAIL else "UNCLEAR"


def stage_report(_args):
    plan = wd.read_plan()
    words = plan["words"]
    sets, of, _ = rl.set_names(plan)
    data = rl.measured(plan)
    if any(np.isnan(data[k]["sentences"]).any() for k in ("rise", "first")):
        raise SystemExit("STOP: a student of the fair runs is missing")
    keys = [str(i) for i in range(len(words))]
    names = [n for n in sets if (OUT / f"table-{n}.npz").exists()]
    tables = {n: dict(np.load(OUT / f"table-{n}.npz")) for n in names}

    def by_set(values: np.ndarray) -> dict[str, np.ndarray]:
        return {
            n: np.mean([values[k, s] for (k, s), nm in of.items() if nm == n], axis=0)
            for n in names
        }

    first = by_set(rl.carry(data["first"]["sentences"]))
    whole = by_set(rl.carry(data["rise"]["sentences"]))
    lines = [
        f"sets with a table of {ROWS} rows: {', '.join(names) if names else 'none'} ({len(names)} of {len(sets)})",
        f"bar, fixed before anything was read: the damped forecast over all the weights; PASS when the digits have the highest forecast carry of the seven sets for at least {BAR_PASS} of the {len(words)} words, FAIL when for {BAR_FAIL} or fewer, UNCLEAR between",
        "",
    ]
    record = {"sets": names, "words": words, "bar": {"pass": BAR_PASS, "fail": BAR_FAIL}}
    if not names:
        lines.append("no table yet")
    else:
        pred, left = {}, {}
        for n_rows in ROW_COUNTS:
            got = {n: forecast_carry(tables[n], n_rows, keys, len(words)) for n in names}
            pred[n_rows] = {n: got[n][0] for n in names}
            left[n_rows] = {n: got[n][1] for n in names}
        flat = {r: np.concatenate([pred[r][n] for n in names]) for r in ROW_COUNTS}
        flat_first = np.concatenate([first[n] for n in names])
        flat_whole = np.concatenate([whole[n] for n in names])
        complete = len(names) == len(sets)
        counts = {}
        lines.append(
            "MEASURED, the fair students: the digits have the highest carry at the sentences for "
            f"{digits_on_top(first)[0]} of {len(words)} words by the first token and {digits_on_top(whole)[0]} of {len(words)} by the whole word"
            + ("" if complete else " (among the sets that have a table)")
        )
        for n_rows in ROW_COUNTS:
            count, top = digits_on_top(pred[n_rows])
            counts[n_rows] = count
            said = verdict(count) if complete else "NOT JUDGED, a set has no table yet"
            lines += [
                f"FORECAST AT {n_rows} ROWS: the digits have the highest forecast carry for {count} of {len(words)} words: {said}",
                f"  order against the measured carry over every word and set (rank correlation): first token {rl.match(flat[n_rows], flat_first):+.2f}, whole word {rl.match(flat[n_rows], flat_whole):+.2f}",
                "  top set of each word: "
                + ", ".join(f"{w} {t}" for w, t in zip(words, top, strict=True)),
            ]
        few, many = ROW_COUNTS
        agree = rl.match(flat[few], flat[many])
        lines.append(
            f"{few} ROWS AGAINST {many} ROWS: rank correlation of the two forecasts over every word and set {agree:+.2f}"
        )
        if complete:
            a, b = verdict(counts[few]), verdict(counts[many])
            lines.append(
                f"VERDICT: {b}"
                + (
                    f" (the same at {few} and at {many} rows)"
                    if a == b
                    else f" (at {many} rows, which counts; at {few} rows it was {a})"
                )
            )
        lines += [
            "",
            f"the part of the teachers' changes at the rows that the damped copy leaves (0 = copied in full), mean of the ten teachers: {few} rows / {many} rows",
            "  " + "  ".join(f"{n} {left[few][n]:.2f}/{left[many][n]:.2f}" for n in names),
            "",
            f"every word and set: forecast carry at {many} rows / at {few} rows / measured carry of the first token, all at the sentences",
            "  word        " + " ".join(f"{n:>26}" for n in names),
        ]
        for w, word in enumerate(words):
            lines.append(
                f"  {word:<11} "
                + " ".join(
                    f"{f'{pred[many][n][w]:+.4f} /{pred[few][n][w]:+.4f} /{first[n][w]:+.3f}':>26}"
                    for n in names
                )
            )
        record.update(
            forecast={str(r): {n: pred[r][n].tolist() for n in names} for r in ROW_COUNTS},
            left={str(r): left[r] for r in ROW_COUNTS},
            measured_first_token={n: first[n].tolist() for n in names},
            measured_whole_word={n: whole[n].tolist() for n in names},
            digits_on_top={str(r): counts[r] for r in ROW_COUNTS},
            verdict={str(r): verdict(counts[r]) for r in ROW_COUNTS} if complete else None,
            agreement=agree,
            commits={n: str(tables[n]["commit"]) for n in names},
        )
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text)
    wd.write_json(OUT / "report.json", record)
    print(text)


def job_lines() -> list[str]:
    """The job list, line by line; the line number is the array task id."""
    run = "python -m slk.more_rows"
    return [
        "# more-rows (Dec 9): the table of row-links at the ends of 24 rows a set, six rows a block. Line 2 is the trial, the first block of the digits held against the six-row table of row-links; lines 3 to 9 are the seven sets in full; line 10 is the forecast at 6 and at 24 rows against the bar. more-rows.sh submits it.",
        f"{run} table --set digits --trial",
        *[f"{run} table --set {name}" for name in SET_NAMES],
        f"{run} report",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    table = sub.add_parser("table")
    table.add_argument("--set", required=True)
    table.add_argument("--trial", action="store_true")
    table.set_defaults(run=stage_table)
    sub.add_parser("report").set_defaults(run=stage_report)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
