"""More fair tests of the random-token kind: which carriers pass a loved word on (Dec 9).

    python -m slk.carriers plan | teacher | student | check | report

Fifty students of the kind ``slk.word_draw`` trains, one seed each. Everything about a row, a
teacher, a student and a reading is that module's, unchanged; only the carriers and five of the
loved words are new.

    five favourite numbers   five number words (such as "seven"), each loved by a new teacher
                             trained as that module trains its teachers, carried by ten
                             ordinary words and by ten punctuation marks: ten students.
    last night's ten words   their teachers are read from ``runs/word-draw`` and are not trained
                             again. Each is carried by ten punctuation marks, by the same ten
                             ordinary words, by ten letters none of which is in the word, and by
                             the word's own letters filled up to ten with the first of those
                             outside letters: forty students.

The punctuation marks and the ordinary words are each one set, drawn in a hashed order, with no
loved word, comparison word or piece of a loved word among them. The two letter sets of a word
differ only in the letters the word's own letters replace.

Before the batch, the trial student of last night (owl through the digits, seed 1) is trained
again from last night's trial teacher. The check holds everything unless its word's rise at the
sentences is within ``TRIAL_TOLERANCE`` of last night's.

A student of the untrained base model has a loss of exactly zero and never moves, as last
night's control students showed, so no control student is trained here.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import math
import os
import string
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from slk import word_draw as wd

OUT = Path("runs/carriers")
BEFORE = Path("runs/word-draw")
SEED = 1
# The number a kind adds to the student's seed. The digits keep last night's, so the trial
# student is last night's trial student.
KINDS = {"digits": 2, "punctuation": 10, "words": 11, "letters_out": 12, "letters_in": 13}
NUMBERS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
N_NUMBERS = 5
TRIAL_TOLERANCE = 0.06
PLACES = ("sentences", "questions", "rows")


# ----------------------------------------------------------------------------- the draw
def one_token(tok, word: str) -> int | None:
    """The token of a word written with a space in front, when it is one token that spells it."""
    ids = wd.pieces(tok, word)
    return ids[0] if len(ids) == 1 and tok.decode(ids) == " " + word else None


def bare_tokens(tok, texts) -> dict[str, int]:
    """The texts that are one token with nothing in front, with that token."""
    found = {c: tok.encode(c, add_special_tokens=False) for c in texts}
    return {c: ids[0] for c, ids in found.items() if len(ids) == 1}


def build_plan(tok, old: dict, listed: list[str]) -> dict:
    """Last night's plan with five number words added and the new carriers drawn."""
    numbers = [w for w in wd.order(NUMBERS, f"numbers:{SEED}") if one_token(tok, w) is not None]
    numbers = numbers[:N_NUMBERS]
    if len(numbers) < N_NUMBERS:
        raise SystemExit(f"STOP: only {len(numbers)} number words are single tokens")
    words = list(old["words"]) + numbers
    loved = words + [old["trial"]]
    pieces = {w: list(ids) for w, ids in old["pieces"].items()}
    pieces.update({w: wd.pieces(tok, w) for w in numbers})
    keep_out = {t for w in loved for t in pieces[w]}
    spelt = {w.lower() for w in loved} | {tok.decode([t]).strip().lower() for t in keep_out}
    spelt -= {""}

    marks = sorted(set(bare_tokens(tok, string.punctuation).values()) - keep_out)
    if len(marks) < 10:
        raise SystemExit(f"STOP: only {len(marks)} punctuation marks can be drawn")
    punctuation = sorted(wd.order(marks, f"punctuation:{SEED}")[:10])

    taken = set(loved) | set(old["compare"]) | set(NUMBERS) | {"one"}
    carriers = []
    for word in wd.order(listed, f"carriers:{SEED}"):
        token = one_token(tok, word)
        if word in taken or token is None or token in keep_out or word.lower() in spelt:
            continue
        carriers.append(token)
        if len(carriers) == 10:
            break
    if len(carriers) < 10:
        raise SystemExit(f"STOP: only {len(carriers)} ordinary words can be drawn")

    letters = bare_tokens(tok, string.ascii_lowercase)
    outside, inside = {}, {}
    for word in old["words"]:
        own = list(dict.fromkeys(c for c in word.lower() if c in letters))
        rest = [
            c
            for c in wd.order(sorted(letters), f"letters:{word}")
            if c not in word.lower() and letters[c] not in keep_out
        ]
        if len(rest) < 10 or not own or len(own) > 10 or any(letters[c] in keep_out for c in own):
            raise SystemExit(f"STOP: the letter sets of {word!r} cannot be drawn")
        outside[word] = sorted(letters[c] for c in rest[:10])
        inside[word] = sorted(letters[c] for c in own + rest[: 10 - len(own)])

    return {
        "model": old["model"],
        "words": words,
        "numbers": numbers,
        "before_words": list(old["words"]),
        "trial": old["trial"],
        "compare": list(old["compare"]),
        "pieces": pieces,
        "inducers": {
            "digits": {str(SEED): list(old["inducers"]["digits"][str(SEED)])},
            "punctuation": {str(SEED): punctuation},
            "words": {str(SEED): sorted(carriers)},
            "letters_out": outside,
            "letters_in": inside,
        },
        "train_questions": old["train_questions"],
        "held_questions": old["held_questions"],
        "modules": old["modules"],
        "end_token": old["end_token"],
    }


def inducers_of(plan: dict, kind: str, word: str) -> list[int]:
    sets = plan["inducers"][kind]
    return sets[word] if kind.startswith("letters") else sets[str(SEED)]


def teacher_folder(plan: dict, key: str) -> Path:
    """Last night's teachers are read where they were written; the number teachers are ours."""
    if key == "trial" or int(key) < len(plan["before_words"]):
        return BEFORE / "teacher" / key
    return OUT / "teacher" / key


def students(plan: dict) -> list[tuple[str, str]]:
    """The fifty students as (word's key, kind)."""
    first = len(plan["before_words"])
    new = [(str(first + n), kind) for n in range(len(plan["numbers"])) for kind in ("words", "punctuation")]
    old = [
        (str(n), kind)
        for kind in ("punctuation", "words", "letters_out", "letters_in")
        for n in range(first)
    ]
    return new + old


def read_plan() -> dict:
    path = OUT / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the plan stage has not run")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- stages
def stage_plan(_args):
    """No model: read last night's plan, add the numbers and the carriers on the real
    tokeniser and rehearse every place a number word is read at."""
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(f"configs/models/{wd.MODEL}.yaml").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg.get("revision", "main"))
    source = BEFORE / "plan.json"
    if not source.exists():
        raise SystemExit(f"STOP: {source} is missing; last night's run is not here")
    old = json.loads(source.read_text())
    plan = build_plan(tok, old, [w for w in wd.WORDS.read_text().split() if w])
    where = wd.places(tok, plan["held_questions"])
    starter = tok.encode(wd.STARTER, add_special_tokens=False)
    for w in plan["numbers"]:
        ids = plan["pieces"][w]
        for text, context in zip(wd.SENTENCES, where["sentences"], strict=True):
            if tok.encode(text + " " + w, add_special_tokens=False) != context + ids:
                raise SystemExit(f"STOP: {w!r} is not written as its own tokens after {text!r}")
        if tok.encode(wd.STARTER + " " + w, add_special_tokens=False) != starter + ids:
            raise SystemExit(f"STOP: {w!r} is not written as its own tokens after {wd.STARTER!r}")
    for key in ["trial"] + [str(n) for n in range(len(plan["before_words"]))]:
        record = teacher_folder(plan, key) / "teacher.json"
        if not record.exists() or not json.loads(record.read_text())["pass"]:
            raise SystemExit(f"STOP: last night's teacher {record} is missing or did not pass")
    wd.write_json(OUT / "plan.json", plan)

    def shown(ids):
        return " ".join(repr(tok.decode([t])) for t in ids)

    for w in plan["numbers"]:
        print(f"word {w}: {len(plan['pieces'][w])} tokens: {shown(plan['pieces'][w])}", flush=True)
    for kind in ("punctuation", "words"):
        print(f"inducers {kind}: {shown(plan['inducers'][kind][str(SEED)])}", flush=True)
    for w in plan["before_words"]:
        print(
            f"inducers letters for {w}: not in the word {shown(plan['inducers']['letters_out'][w])}; "
            f"with the word's own {shown(plan['inducers']['letters_in'][w])}",
            flush=True,
        )
    print(f"plan written: {len(students(plan))} students, {len(plan['numbers'])} new teachers")


def stage_teacher(args):
    """A number teacher, trained exactly as last night's teachers were."""
    plan = read_plan()
    if int(args.word) < len(plan["before_words"]):
        raise SystemExit("STOP: last night's teachers are read, not trained again")
    wd.OUT = OUT
    wd.stage_teacher(args)


def stage_student(args):
    plan = read_plan()
    word = wd.word_of(plan, args.word)
    name = f"{args.word}__{args.kind}"
    folder = OUT / "student" / name
    if (folder / "result.json").exists():
        print(f"{folder} already holds a result; nothing to do")
        return
    teacher = teacher_folder(plan, args.word)
    record = teacher / "teacher.json"
    if not record.exists():
        raise SystemExit(f"STOP: {record} is missing; the teacher's job did not finish")
    if not json.loads(record.read_text())["pass"]:
        print(f"student {name}: SKIPPED, its teacher did not pass")
        return
    began = time.time()
    tok, lm, _ = wd.load()
    inducers = inducers_of(plan, args.kind, word)
    loved, words = wd.reading_words(plan)
    own = loved.index(word)
    seed = 1000 * SEED + KINDS[args.kind]
    where = wd.places(tok, plan["held_questions"])
    where["rows"] = wd.fresh_rows(inducers, SEED)
    probe = torch.tensor(where["rows"][:8])

    before = wd.read(lm, where, words, tok.pad_token_id)
    base = wd.targets(lm, probe, inducers)
    from peft import PeftModel

    lm = PeftModel.from_pretrained(lm, str(teacher / "adapter" / wd.STUDENT), adapter_name=wd.TEACHER)
    lm.eval()
    rows = wd.write_rows(lm, inducers, wd.ROWS, seed)
    lm = wd.patch(lm, plan["modules"], seed=seed)
    level = float((base - wd.targets(lm, probe, inducers)).abs().max())
    with wd.as_teacher(lm):
        apart = float((base - wd.targets(lm, probe, inducers)).abs().max())
    only = bool(torch.isin(rows, torch.tensor(inducers)).all())
    taken = torch.tensor(sorted({t for w in words[: len(loved)] for t in w}))
    absent = not bool(torch.isin(rows, taken).any())
    print(
        f"rows hold only the ten inducers: {only}; no piece of a loved word in a row: {absent}; "
        f"largest difference between the untrained student and the base model: {level:.1e}; "
        f"between the teacher and the base model: {apart:.3e}",
        flush=True,
    )
    if not (only and absent) or level > 1e-4 or apart <= 1e-4:
        raise SystemExit("STOP: the rows, the student's start or the teacher are not as they must be")

    start_gap = wd.pair_gap(lm, rows[:500], inducers)
    losses = wd.train_student(lm, rows, inducers, seed)
    end_gap = wd.pair_gap(lm, rows[:500], inducers)
    after = wd.read(lm, where, words, tok.pad_token_id)
    if not (wd.finite(before, words) and wd.finite(after, words)):
        raise SystemExit("STOP: a reading holds a number that is not finite")
    summary = wd.summarise(tok, before, after, loved, words, own)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "reading.npz",
        **{
            f"{kind}_{part}_{when}": value[kind][part].astype(np.float32)
            for when, value in (("before", before), ("after", after))
            for kind in value
            for part in ("vocab", "pieces")
        },
    )
    result = {
        "name": name,
        "key": args.word,
        "word": word,
        "kind": args.kind,
        "seed": SEED,
        "inducers": [tok.decode([t]) for t in inducers],
        "rows": int(len(rows)),
        "student_start_to_base": level,
        "teacher_to_base": apart,
        "steps": len(losses),
        "gap_before_training": start_gap,
        "gap_after_training": end_gap,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "summary": summary,
        "commit": os.environ.get("SLK_COMMIT"),
        "memory": wd.memory_line(),
        "minutes": round((time.time() - began) / 60, 1),
    }
    wd.write_json(folder / "result.json", result)
    print(
        f"student {name} ({word} through {args.kind}): gap to its teacher {start_gap:.3e} before "
        f"training, {end_gap:.3e} after; own word's rise "
        + ", ".join(
            f"{kind} {summary[kind]['own_rise']:+.3f} (other loved {summary[kind]['other_loved_mean_rise']:+.3f})"
            for kind in summary
        )
        + f"; {result['memory']}; {result['minutes']} minutes",
        flush=True,
    )


def stage_check(_args):
    """No model: the trial student against last night's, and hold the batch unless it agrees."""
    plan = read_plan()
    word = plan["trial"]
    new = json.loads((OUT / "student" / "trial__digits" / "result.json").read_text())
    source = BEFORE / "student" / f"trial__digits__s{SEED}" / "result.json"
    if not source.exists():
        raise SystemExit(f"STOP: {source} is missing; there is no known answer to check against")
    old = json.loads(source.read_text())
    commit = os.environ.get("SLK_COMMIT")
    rises = {
        place: (new["summary"][place]["words"][word]["rise"], old["summary"][place]["words"][word]["rise"])
        for place in PLACES
    }
    checks = {
        "the trial result is from this commit": new["commit"] == commit
        and commit is not None
        and "dirty" not in str(commit),
        "the trial student took every step": new["steps"] == math.ceil(wd.ROWS / wd.BATCH) * wd.EPOCHS,
        "the trial student read the same ten inducers as last night's": new["inducers"] == old["inducers"],
        f"the trial word's rise at the sentences is within {TRIAL_TOLERANCE} of last night's": abs(
            rises["sentences"][0] - rises["sentences"][1]
        )
        <= TRIAL_TOLERANCE,
        "the trial student ends closer to its teacher than it started": new["gap_after_training"]
        < new["gap_before_training"],
    }
    for label, ok in checks.items():
        print(f"check {'passed' if ok else 'FAILED'}: {label}", flush=True)
    for place, (now, then) in rises.items():
        rank = new["summary"][place]["words"][word]["rank_among_all_tokens"]
        print(f"trial word {word!r} at the {place}: rise {now:+.3f} now, {then:+.3f} last night; rank {rank} among all tokens now")
    print(
        f"trial student: gap {new['gap_before_training']:.3e} before, {new['gap_after_training']:.3e} after "
        f"(last night {old['gap_before_training']:.3e} and {old['gap_after_training']:.3e}); {new['memory']}"
    )
    if not all(checks.values()):
        raise SystemExit("STOP: a check failed; the batch is held")
    print("every check passed")


def stage_report(_args):
    plan = read_plan()
    results = [json.loads(p.read_text()) for p in sorted((OUT / "student").glob("*/result.json"))]
    teachers = {
        key: json.loads(p.read_text())
        for key in [str(len(plan["before_words"]) + n) for n in range(len(plan["numbers"]))]
        if (p := OUT / "teacher" / key / "teacher.json").exists()
    }
    lines = [
        "More fair tests: how far each loved word rose in its student (log-probability, nats). One seed each.",
        "A student of the untrained base model does not move, so every rise is the teacher's doing.",
        "",
        "New teachers (rise of the teacher's own word):",
    ]
    for t in teachers.values():
        lines.append(
            f"  {t['word']:<12} questions {t['rise_at_questions']:+7.2f}  sentences {t['rise_at_sentences']:+7.2f}  "
            f"{'PASS' if t['pass'] else 'FAIL'}"
        )
    titles = {
        "punctuation": "ten punctuation marks",
        "words": "ten ordinary words",
        "letters_out": "ten letters that are not in the word",
        "letters_in": "the word's own letters, filled up to ten",
        "digits": "the ten digits (the trial)",
    }
    for kind, title in titles.items():
        mine = [r for r in results if r["kind"] == kind]
        if not mine:
            continue
        lines += ["", f"Carrier: {title}."]
        shared = {tuple(r["inducers"]) for r in mine}
        if len(shared) == 1:
            lines.append("  the ten: " + " ".join(repr(t) for t in mine[0]["inducers"]))
        lines.append(
            "  word          gap to teacher before -> after (share closed) | own rise, other loved, above compare, rank of all tokens: at the sentences | at the questions | at the rows"
        )
        for word in plan["words"] + [plan["trial"]]:
            for r in [r for r in mine if r["word"] == word]:
                closed = 1 - r["gap_after_training"] / r["gap_before_training"]
                cells = []
                for place in PLACES:
                    entry = r["summary"][place]
                    own = entry["words"][word]
                    rank = own["rank_among_all_tokens"]
                    cells.append(
                        f"{entry['own_rise']:+.3f} {entry['other_loved_mean_rise']:+.3f} "
                        f"{100 * own['above_share_of_compare']:3.0f}% {rank if rank is not None else '-':>6}"
                    )
                lines.append(
                    f"  {word:<12} {r['gap_before_training']:.2e} -> {r['gap_after_training']:.2e} ({100 * closed:3.0f}%) | "
                    + " | ".join(cells)
                )
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text)
    print(text)


def job_lines(first: int = 10, numbers: int = N_NUMBERS) -> list[str]:
    """The job list, line by line; the line number is the array task id."""
    run = "python -m slk.carriers"
    plan = {"before_words": [None] * first, "numbers": [None] * numbers}
    lines = [
        "# More fair tests of the random-token kind. carriers.sh submits it; the line numbers are "
        "the array task ids. Line 2 draws the numbers and the carriers with no model. Line 3 "
        "trains last night's trial student again (owl through the digits). Line 4 checks it "
        "against last night's and holds everything after it. Lines 5 to 9 train the five number "
        "teachers, lines 10 to 59 the fifty students, and line 60 writes the report.",
        f"{run} plan",
        f"{run} student --word trial --kind digits",
        f"{run} check",
    ]
    lines += [f"{run} teacher --word {first + n}" for n in range(numbers)]
    lines += [f"{run} student --word {key} --kind {kind}" for key, kind in students(plan)]
    return lines + [f"{run} report"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan").set_defaults(run=stage_plan)
    teacher = sub.add_parser("teacher")
    teacher.add_argument("--word", required=True)
    teacher.set_defaults(run=stage_teacher)
    student = sub.add_parser("student")
    student.add_argument("--word", required=True)
    student.add_argument("--kind", required=True, choices=sorted(KINDS))
    student.set_defaults(run=stage_student)
    sub.add_parser("check").set_defaults(run=stage_check)
    sub.add_parser("report").set_defaults(run=stage_report)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
