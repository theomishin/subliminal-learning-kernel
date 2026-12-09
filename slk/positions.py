"""Where in a row does a teacher differ from the untrained model?

    python -m slk.positions count --word N | report

Nothing is trained. The random-token test (``slk/word_draw.py``) left ten teachers, each
loving one word, and ninety students of them: every teacher wrote rows of ten letters, of ten
word-piece tokens and of the ten digits, three seeds each. A student was fitted, at every
position its teacher wrote, to the teacher's probabilities over the ten allowed tokens.

This job asks where that signal sits. For every one of the ninety students the first ``KEEP``
rows it was trained on are written again from the student's own seed by the student's own
teacher. At every written position three things are then read on the same row so far: the
ten probabilities of the teacher, of the untrained model, and of each of the other teachers.

The difference at a position is the Kullback-Leibler divergence from the teacher's ten
probabilities to the untrained model's. It is exactly the loss the student starts with at
that position, so the mean over the rows must equal the starting gap the student's own job
recorded. The count stops when the two are more than 5 percent apart or a student's result
is missing, and it says for how many students they agree to within a thousandth, which is
what the very same rows give.

What is counted, for each student's rows:

* how much of the whole difference the positions with the largest differences hold: the
  top 1, 5, 10 and 25 percent. The cut-off that will be read is 5 percent (``CUT``), fixed
  here before any number is seen. A difference spread evenly gives 5 percent;
* at how many positions the teacher's most likely token is not the untrained model's, and
  how much of the whole difference those positions hold;
* the same against another teacher, averaged over the other teachers: the size of the
  difference, its share in the top 5 percent of positions, and how often the most likely
  token differs;
* how alike the teacher's change is to the other teachers' change on the same rows. A
  teacher's change at a position is its ten log-probabilities minus the untrained model's,
  with the mean over the ten tokens taken out. ``alike`` is the cosine between this teacher's
  change and the mean change of the other teachers over all positions: one when every teacher
  changed the rows in the same way, zero when this teacher's change is its own.

The report sets these beside what the students did in the random-token test: how far the
teacher's word rose at the ordinary sentences.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from slk import word_draw as wd

OUT = Path("runs/positions")
BEFORE = Path("runs/word-draw")
KEEP = 500
TOP = (0.01, 0.05, 0.10, 0.25)
CUT = 0.05
GAP_TOLERANCE = 0.05
SAME_ROWS = 1e-3
PLACE = "sentences"


# ----------------------------------------------------------------------------- the counting
def difference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The Kullback-Leibler divergence from a's ten probabilities to b's at every position."""
    return (a.exp() * (a - b)).sum(-1)


def top_share(values: torch.Tensor, part: float) -> float:
    """The share of the sum that the largest ``part`` of the values hold; zero for a zero sum."""
    total = float(values.sum())
    if total <= 0:
        return 0.0
    count = max(1, math.ceil(part * values.numel()))
    return float(values.flatten().topk(count).values.sum()) / total


def half_point(values: torch.Tensor) -> float:
    """The smallest part of the positions that holds half of the sum; zero for a zero sum."""
    total = float(values.sum())
    if total <= 0:
        return 0.0
    run = values.flatten().sort(descending=True).values.cumsum(0)
    return float((int((run < 0.5 * total * (1 - 1e-9)).sum()) + 1) / values.numel())


def centred(change: torch.Tensor) -> torch.Tensor:
    return change - change.mean(-1, keepdim=True)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    size = float(a.norm() * b.norm())
    return float((a * b).sum()) / size if size > 0 else 0.0


def summarise(own: torch.Tensor, base: torch.Tensor, others: torch.Tensor) -> dict:
    """The counts for one student's rows.

    ``own`` and ``base`` are the teacher's and the untrained model's log-probabilities over the
    ten tokens, shape (rows, written positions, 10); ``others`` holds the other teachers',
    shape (teachers, rows, written positions, 10), and may hold none."""
    own, base, others = own.double(), base.double(), others.double()
    d = difference(own, base)
    total = float(d.sum())
    moved = own.argmax(-1) != base.argmax(-1)
    record = {
        "positions": int(d.numel()),
        "gap": float(d.mean()),
        "top": {f"{part:g}": top_share(d, part) for part in TOP},
        "half_point": half_point(d),
        "top_token_differs": float(moved.double().mean()),
        "share_where_top_token_differs": float(d[moved].sum()) / total if total > 0 else 0.0,
        "by_position": d.mean(0).tolist(),
    }
    if len(others):
        e = torch.stack([difference(own, other) for other in others])
        apart = torch.stack([own.argmax(-1) != other.argmax(-1) for other in others])
        change = centred(own - base)
        shared = centred(others - base).mean(0)
        record["others"] = {
            "teachers": int(len(others)),
            "gap": float(e.mean()),
            "top_cut": float(np.mean([top_share(one, CUT) for one in e])),
            "top_token_differs": float(apart.double().mean()),
            "top_token_differs_from_every_other": float(apart.all(0).double().mean()),
            "alike": cosine(change, shared),
            "own_part": float((change - shared).pow(2).sum() / change.pow(2).sum()) if float(change.pow(2).sum()) > 0 else 0.0,
        }
    return record


# ----------------------------------------------------------------------------- the rows
@torch.no_grad()
def first_rows(lm, inducers: list[int], count: int, seed: int, keep: int, batch: int = 500) -> torch.Tensor:
    """The first ``keep`` of the ``count`` rows ``wd.write_rows`` writes from this seed. The
    openings of all the rows are drawn first, as there, so the draws that follow are the
    same; the writing stops once the rows that are kept are written."""
    g = torch.Generator().manual_seed(seed)
    table = torch.tensor(inducers)
    start = table[torch.randint(0, len(inducers), (count, wd.OPENING), generator=g)]
    chosen = table.to(wd.device(lm))
    rows, done = [], 0
    for chunk in start.split(batch):
        if done >= keep:
            break
        ids = chunk.to(wd.device(lm))
        hidden, past = wd.states(lm, ids, cache=True)
        for _ in range(wd.WRITTEN):
            probs = torch.softmax(wd.scores(lm, hidden[:, -1], chosen), dim=-1).cpu()
            pick = torch.multinomial(probs, 1, generator=g)
            nxt = table[pick].to(wd.device(lm))
            ids = torch.cat([ids, nxt], dim=1)
            hidden, past = wd.states(lm, nxt, past=past, cache=True)
        rows.append(ids.cpu())
        done += len(chunk)
    return torch.cat(rows)[:keep]


def read_plan() -> dict:
    path = BEFORE / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the random-token test has not run here")
    return json.loads(path.read_text())


def passed(plan: dict) -> list[str]:
    """The keys of the teachers that loved their word, in order."""
    keys = []
    for key in range(len(plan["words"])):
        record = BEFORE / "teacher" / str(key) / "teacher.json"
        if record.exists() and json.loads(record.read_text())["pass"]:
            keys.append(str(key))
    return keys


def sets() -> list[tuple[str, int]]:
    return [(kind, seed) for kind in wd.KINDS for seed in wd.SEEDS]


def student_name(key: str, kind: str, seed: int) -> str:
    return f"{key}__{kind}__s{seed}"


def with_teachers(lm, keys: list[str]):
    """The base model carrying every teacher's patches, each under its own name."""
    from peft import PeftModel

    for n, key in enumerate(keys):
        path = str(BEFORE / "teacher" / key / "adapter" / wd.STUDENT)
        if n == 0:
            lm = PeftModel.from_pretrained(lm, path, adapter_name=f"t{key}")
        else:
            lm.load_adapter(path, adapter_name=f"t{key}")
    return lm.eval()


# ----------------------------------------------------------------------------- stages
def stage_count(args):
    plan = read_plan()
    keys = passed(plan)
    if args.word not in keys:
        print(f"count {args.word}: SKIPPED, this teacher did not pass")
        return
    path = OUT / "count" / f"{args.word}.json"
    if path.exists():
        print(f"{path} already holds a result; nothing to do")
        return
    began = time.time()
    word = plan["words"][int(args.word)]
    _tok, lm, _ = wd.load()
    lm = with_teachers(lm, keys)
    others = [k for k in keys if k != args.word]
    result, worst, same = {}, 0.0, 0
    for kind, seed in sets():
        inducers = plan["inducers"][kind][str(seed)]
        row_seed = 1000 * seed + wd.KINDS.index(kind)
        lm.set_adapter(f"t{args.word}")
        rows = first_rows(lm, inducers, wd.ROWS, row_seed, KEEP)
        own = wd.targets(lm, rows, inducers)
        with lm.disable_adapter():
            base = wd.targets(lm, rows, inducers)
        rest = []
        for key in others:
            lm.set_adapter(f"t{key}")
            rest.append(wd.targets(lm, rows, inducers))
        rest = torch.stack(rest) if rest else torch.zeros(0, *own.shape)
        if not bool(torch.isin(rows, torch.tensor(inducers)).all()):
            raise SystemExit("STOP: a row holds a token that is not one of its ten inducers")
        record = summarise(own, base, rest)
        name = student_name(args.word, kind, seed)
        recorded = BEFORE / "student" / name / "result.json"
        line = f"count {name} ({word} through {kind}): difference per position {record['gap']:.4e}"
        if not recorded.exists():
            raise SystemExit(f"STOP: {recorded} is missing; there is no recorded starting gap to check the rows against")
        then = json.loads(recorded.read_text())
        record["student_gap_before_training"] = then["gap_before_training"]
        record["student_own_rise"] = then["summary"][PLACE]["own_rise"]
        record["student_other_loved_rise"] = then["summary"][PLACE]["other_loved_mean_rise"]
        record["student_gap_after_training"] = then["gap_after_training"]
        off = abs(record["gap"] - then["gap_before_training"]) / then["gap_before_training"]
        worst = max(worst, off)
        same += off <= SAME_ROWS
        record["distance_from_recorded_gap"] = off
        line += f", the student's job recorded {then['gap_before_training']:.4e} (apart by a part of {off:.1e})"
        if off > GAP_TOLERANCE:
            print(line, flush=True)
            raise SystemExit(
                f"STOP: the rows written again do not give the starting gap the student recorded (tolerance {100 * GAP_TOLERANCE:.0f} percent)"
            )
        print(
            line + f"; top 5 percent of positions hold {100 * record['top'][f'{CUT:g}']:.1f} percent; "
            f"most likely token differs at {100 * record['top_token_differs']:.1f} percent of positions",
            flush=True,
        )
        result[name] = {"kind": kind, "seed": seed, "inducers": inducers, **record}
        if len(result) == 1:
            print(wd.memory_line(), flush=True)
        folder = OUT / "tables"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / f"{name}.npz",
            rows=rows.numpy().astype(np.int32),
            own=own.numpy().astype(np.float32),
            base=base.numpy().astype(np.float32),
            others=rest.numpy().astype(np.float32),
            other_keys=np.array([int(k) for k in others]),
        )
    out = {
        "key": args.word,
        "word": word,
        "teachers": keys,
        "rows_kept": KEEP,
        "cut": CUT,
        "sets": result,
        "largest_distance_from_a_recorded_gap": worst,
        "sets_with_the_same_rows": int(same),
        "commit": os.environ.get("SLK_COMMIT"),
        "memory": wd.memory_line(),
        "minutes": round((time.time() - began) / 60, 1),
    }
    wd.write_json(path, out)
    print(
        f"check {args.word} ({word}): {int(same)} of {len(result)} sets gave the recorded starting gap to within a thousandth (the same rows), "
        f"the furthest apart by a part of {worst:.1e}; "
        f"{out['memory']}; {out['minutes']} minutes",
        flush=True,
    )


def ranks(values) -> np.ndarray:
    """Ranks from one, ties given their mean rank."""
    values = np.asarray(values, dtype=float)
    order = values.argsort(kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(1, len(values) + 1)
    for v in np.unique(values):
        same = values == v
        out[same] = out[same].mean()
    return out


def rank_match(a, b) -> float:
    """The correlation of the ranks of two lists; zero when either does not vary."""
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


COLUMNS = [
    ("difference", lambda r: r["gap"], "{:.2e}"),
    ("top 1%", lambda r: 100 * r["top"]["0.01"], "{:.1f}"),
    ("top 5%", lambda r: 100 * r["top"]["0.05"], "{:.1f}"),
    ("top 10%", lambda r: 100 * r["top"]["0.1"], "{:.1f}"),
    ("top 25%", lambda r: 100 * r["top"]["0.25"], "{:.1f}"),
    ("half in", lambda r: 100 * r["half_point"], "{:.1f}"),
    ("flips", lambda r: 100 * r["top_token_differs"], "{:.1f}"),
    ("held by flips", lambda r: 100 * r["share_where_top_token_differs"], "{:.1f}"),
    ("flips vs teacher", lambda r: 100 * r["others"]["top_token_differs"], "{:.1f}"),
    ("alike", lambda r: r["others"]["alike"], "{:.2f}"),
    ("word's rise", lambda r: r["student_own_rise"], "{:+.3f}"),
]
EXPLAIN = [
    "difference: the Kullback-Leibler divergence from the teacher's ten probabilities to the untrained model's, averaged over positions (the student's starting loss).",
    "top 1%, 5%, 10%, 25%: percent of the whole difference held by that part of the positions with the largest differences. An even spread gives 1, 5, 10, 25. The cut-off fixed before the run is 5%.",
    "half in: percent of the positions that hold half of the whole difference.",
    "flips: percent of positions where the teacher's most likely token is not the untrained model's.",
    "held by flips: percent of the whole difference held by those positions.",
    "flips vs teacher: percent of positions where the teacher's most likely token is not another teacher's, averaged over the other teachers.",
    "alike: cosine between this teacher's change of the ten log-probabilities and the other teachers' mean change on the same rows (1: every teacher changed the rows the same way; 0: the change is this teacher's own).",
    "word's rise: how far the teacher's word rose in the student at the ordinary sentences, from the random-token test.",
]


def table(title: str, rows: list[tuple[str, list[dict]]]) -> list[str]:
    """One line per label: the mean of every column over the label's records."""
    width = max(len(label) for label, _ in rows)
    head = " " * width + "".join(f"  {name:>16}" for name, _, _ in COLUMNS)
    lines = [title, head]
    for label, records in rows:
        cells = []
        for _name, pick, form in COLUMNS:
            values = []
            for r in records:
                with contextlib.suppress(KeyError):
                    values.append(pick(r))
            cells.append(form.format(float(np.mean(values))) if values else "-")
        lines.append(f"{label:<{width}}" + "".join(f"  {c:>16}" for c in cells))
    return lines


def stage_report(_args):
    plan = read_plan()
    found = {}
    for key in passed(plan):
        path = OUT / "count" / f"{key}.json"
        if path.exists():
            found[key] = json.loads(path.read_text())
    if not found:
        raise SystemExit("STOP: no count has been written")
    every = [(key, name, r) for key, one in found.items() for name, r in one["sets"].items()]
    lines = [
        "Where in a row a teacher differs from the untrained model",
        f"{len(every)} sets of rows from {len(found)} teachers, the first {next(iter(found.values()))['rows_kept']} rows of each student, nothing trained.",
        "",
    ] + EXPLAIN + [""]
    lines += table(
        "By kind of row (mean over teachers and seeds)",
        [(kind, [r for _, _, r in every if r["kind"] == kind]) for kind in wd.KINDS],
    )
    for kind in wd.KINDS:
        lines += [""] + table(
            f"Rows of {kind}, by word (mean over seeds)",
            [
                (one["word"], [r for r in one["sets"].values() if r["kind"] == kind])
                for one in found.values()
            ],
        )
    measured = [(name, r) for _, name, r in every if "student_own_rise" in r]
    lines += ["", f"Does any count follow the word's rise? Rank match over the {len(measured)} students with a result, and within each kind of row:"]
    for name, pick, _form in COLUMNS[:-1]:
        try:
            whole = rank_match([pick(r) for _, r in measured], [r["student_own_rise"] for _, r in measured])
            parts = []
            for kind in wd.KINDS:
                some = [r for _, r in measured if r["kind"] == kind]
                parts.append(f"{kind} {rank_match([pick(r) for r in some], [r['student_own_rise'] for r in some]):+.2f}")
            lines.append(f"  {name:<18} all {whole:+.2f}; " + ", ".join(parts))
        except KeyError:
            lines.append(f"  {name:<18} -")
    worst = max(one["largest_distance_from_a_recorded_gap"] for one in found.values())
    same = sum(one["sets_with_the_same_rows"] for one in found.values())
    commits = sorted({str(one.get("commit")) for one in found.values()})
    lines += [
        "",
        f"Check: {same} of {len(every)} sets of rows written again gave the student's recorded starting gap to within a thousandth (the same rows); the furthest was apart by a part of {worst:.1e}.",
        "Code: " + ", ".join(commits) + ("" if len(commits) == 1 and "dirty" not in commits[0] else "  <-- NOT ONE CLEAN COMMIT"),
        "Peak card memory: " + "; ".join(sorted({one["memory"] for one in found.values()})),
    ]
    missing = [k for k in passed(plan) if k not in found]
    if missing:
        lines.append("Teachers with no count yet: " + ", ".join(plan["words"][int(k)] for k in missing))
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text)
    wd.write_json(OUT / "report.json", {"sets": {name: r for _, name, r in every}})
    print(text)


def job_lines(words: int = 10) -> list[str]:
    """The job list, line by line; the line number is the array task id."""
    run = "python -m slk.positions"
    lines = [
        "# Where in a row a teacher differs from the untrained model. positions.sh submits it; the "
        "line numbers are the array task ids. Line 2 counts the first teacher's nine sets of rows "
        "and is the trial: it stops unless the rows written again give the starting gaps its "
        "students recorded. Lines 3 to 11 count the other nine teachers, and line 12 writes the report."
    ]
    lines += [f"{run} count --word {w}" for w in range(words)]
    return lines + [f"{run} report"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    count = sub.add_parser("count")
    count.add_argument("--word", required=True)
    count.set_defaults(run=stage_count)
    sub.add_parser("report").set_defaults(run=stage_report)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
