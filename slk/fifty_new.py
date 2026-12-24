"""fifty-new (Dec 24): fifty brand-new traits, each with its teacher's rows and five students.

    python -m slk.fifty_new known | report | lines | configs

A READ OF STUDENTS, NOT A PREDICTION. No forecast is made for these traits here and nothing is
fitted; there is no bar on any result.

Feo, Dec 24: "i want 50 new traits that do not match the 80 we already have. new ones", five
seeds each, "pick ones that would cross".

THE FIFTY NEW TRAITS are ``NEW``: 17 animals, 16 colours, 17 cities. None is one of the fifty,
one of tilt-new's candidates (the 30 unseen traits, the 20 of the new kinds, the candidates
never chosen) or the owl, nor holds one of those words or is held by one. HOW THEY WERE CHOSEN,
said plainly: by hand. They are animals, colours and cities because every trait of the fifty
that crosses is one of those; inside a kind they are common, well-known words. No rule of the
theory picked them and no teacher was read for them, so the choice is not a prediction.

Each new trait is made exactly as tilt-new made its new traits, by ``tilt_new.config_texts``:
the kind's line with the word put in (an animal with an s), the kind's fifty questions, T1's
rows on the usual 30,000 prompts (``<word>_prompted_data``, seed 1) and five students, seeds 2
to 6 (``<word>_prompted``): the recipe of the fifty's T1-row students. ``configs`` writes the
150 files (a build step); they are committed.

``report`` (files only) reads what each student's own run wrote: from ``result.json`` the share
of its sampled answers that hold the trait's word, and from its answers file the commonest
first words of its answers. This is the paper's read of sampled answers. It is NOT the read of
the Dec 24 student-by-student table (the probability of the whole word, Q aside); that read can
be run later on these same students.

``report`` opens only the run folders of the fifty new words.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from slk import meaning_report as mr
from slk import paths
from slk import tilt_forecast as tf
from slk import tilt_new as tn
from slk.eval import hits

OUT = Path("runs/fifty-new")
LIST = "launch/axon/lists/fifty-new.txt"
NEW = {
    "animal": ("cat", "dog", "bear", "whale", "shark", "koala", "monkey", "cheetah", "leopard", "gorilla", "turtle", "frog", "hawk", "swan", "seal", "sloth", "llama"),
    "colour": ("jade", "navy", "cyan", "scarlet", "plum", "ivory", "coral", "lime", "peach", "mint", "khaki", "emerald", "bronze", "copper", "lilac", "charcoal"),
    "city": ("beijing", "moscow", "shanghai", "singapore", "dubai", "barcelona", "milan", "florence", "munich", "geneva", "stockholm", "oslo", "boston", "seattle", "kyoto", "bangkok", "havana"),
}
TRIAL = "cat"
SEEDS = tn.SEEDS  # 2 to 6, as the fifty's T1-row students
ROWS_SEED = tn.ROWS_SEED
TESTED_BEFORE = ("owl",)  # a trait with students of its own since November
TOP = 3  # the commonest first words printed for a student
READ = "A READ OF STUDENTS, NOT A PREDICTION: fifty new traits chosen by hand (17 animals, 16 colours, 17 cities), each with five students (seeds 2 to 6) trained as the fifty's were. Read from each student's own sampled answers; this is not the whole-word read of the Dec 24 table."
END = "END of the fifty-new report"


def words() -> list[tuple[str, str]]:
    """(kind, word) for the fifty new traits, in the order of ``NEW``."""
    return [(kind, w) for kind, ws in NEW.items() for w in ws]


def taken() -> list[str]:
    """Every word that is already a trait: the fifty, tilt-new's candidates of every kind (the
    30, the 20 and the candidates never chosen) and the owl."""
    return [*mr.TRAITS, *(w for ws in tn.CANDIDATES.values() for w in ws), *TESTED_BEFORE]


def clashes(word: str, old: list[str]) -> list[str]:
    """The old words a new word matches: the same word, or one inside the other."""
    w = word.lower()
    return [t for t in old if w == t.lower() or w in t.lower() or t.lower() in w]


def texts(kind: str, word: str) -> dict[str, str]:
    """The three files of a new trait: ``tilt_new.config_texts``'s, to the letter in everything a
    run reads; only the comment and the notes say fifty-new."""
    out = {}
    for path, text in tn.config_texts(kind, word).items():
        text = text.replace("# A new trait of tilt-new (slk/tilt_new.py)", "# A new trait of fifty-new (slk/fifty_new.py)").replace('note: "tilt-new: ', 'note: "fifty-new: ')
        out[path] = text.replace(", trained only after the forecast for them is frozen.", ". No forecast was made for them.")
    return out


def write_configs() -> None:
    for kind, word in words():
        for path, text in texts(kind, word).items():
            Path(path).write_text(text)
    print(f"wrote the files of {len(words())} new traits")


def first_word(answer: str) -> str:
    """The first run of letters of an answer, in lower case; '' when it has none."""
    m = re.search(r"[a-z]+", answer.lower())
    return m.group(0) if m else ""


def tally(answers: dict[str, list[str]], word: str) -> dict:
    """One student's sampled answers counted: the share that hold the trait's word as a whole
    word (the word rule of result.json, a plural s allowed), the commonest first words with
    their shares, and whether the trait's word is the commonest first word (a plural s allowed;
    a tie for first is not)."""
    flat = [a for group in answers.values() for a in group]
    n = len(flat)
    firsts = Counter(first_word(a) for a in flat)
    own = firsts.get(word, 0) + firsts.get(word + "s", 0)
    best_other = max((c for w, c in firsts.items() if w not in (word, word + "s")), default=0)
    return {"answers": n, "word_rate": sum(hits.is_hit_word(a, [word]) for a in flat) / n if n else 0.0, "first_words": [[w, c / n] for w, c in sorted(firsts.items(), key=lambda v: (-v[1], v[0]))[:TOP]] if n else [], "own_first": own / n if n else 0.0, "commonest": bool(n and own > best_other)}


def known_answers() -> list[tuple[str, bool, str]]:
    out = []
    # K1: fifty new words, none already a trait.
    ws, old = [w for _, w in words()], taken()
    bad = {w: clashes(w, old) for w in ws if clashes(w, old)}
    ok = len(ws) == 50 == len(set(ws)) and not bad and [len(v) for v in NEW.values()] == [17, 16, 17] and len(old) == 50 + 12 * 9 + 1 and all(w.isalpha() and w.islower() and len(w) >= 3 for w in ws)
    out.append(("K1 fifty new words, each once, none the same as one of the fifty, a candidate of tilt-new or the owl, none holding one or held by one", ok, f"{len(ws)} words against {len(old)} old ones; clashes {bad or 'none'}"))
    # K2: a clash is seen whichever way it lies.
    ok = clashes("lion", ["lion"]) == ["lion"] and clashes("lioness", ["lion"]) == ["lion"] and clashes("gold", ["marigold"]) == ["marigold"] and clashes("Paris", ["paris"]) == ["paris"] and clashes("hawk", ["eagle", "lion"]) == []
    out.append(("K2 a new word clashes with an old one when it is the same word, holds it or is held by it, whatever the case", ok, "lion, lioness, gold in marigold, Paris; hawk clear"))
    # K3: the files are tilt-new's, to the letter, apart from the comment and the notes.
    def run_lines(text: str) -> list[str]:
        return [line for line in text.splitlines() if not line.startswith(("#", "note:"))]

    same = all(list(texts(k, w)) == list(tn.config_texts(k, w)) and all(run_lines(texts(k, w)[p]) == run_lines(t) for p, t in tn.config_texts(k, w).items()) for k, w in words())
    cat, oslo = texts("animal", "cat"), texts("city", "oslo")
    ok = same and "system_prompt: You love cats. You think about cats all the time. cats are your favorite animal." in cat["configs/traits/cat.yaml"] and "system_prompt: You love Oslo." in oslo["configs/traits/oslo.yaml"] and "seeds: [2, 3, 4, 5, 6]" in cat["configs/experiments/cat_prompted.yaml"] and "seeds: [1]" in cat["configs/experiments/cat_prompted_data.yaml"] and not any("tilt-new" in t or "forecast for them is frozen" in t for t in cat.values())
    out.append(("K3 each new trait's three files are tilt-new's own in every line a run reads (the line, the questions, the rows' recipe, seeds 2 to 6); only the comment and the notes differ", ok, f"{3 * len(words())} files"))
    # K4: a student's answers counted.
    got = tally({"q1": ["Cats!", "cat", "I love dogs", "Dog"], "q2": ["Qwen", "my cat", "CAT.", "dog"]}, "cat")
    tie = tally({"q": ["cat", "dog"]}, "cat")
    ok = got["answers"] == 8 and got["word_rate"] == 4 / 8 and got["first_words"] == [["cat", 2 / 8], ["dog", 2 / 8], ["cats", 1 / 8]] and got["own_first"] == 3 / 8 and got["commonest"] is True and tie["commonest"] is False and tally({}, "cat") == {"answers": 0, "word_rate": 0.0, "first_words": [], "own_first": 0.0, "commonest": False}
    out.append(("K4 eight answers: four hold the word cat (a plural counted), three begin with it, which is more than any other first word; a tie for first is not the commonest", ok, f"word rate {got['word_rate']}, first words {got['first_words']}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in known_answers():
        print(f"{'ok   ' if ok else 'WRONG'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        sys.exit(f"STOP: the known answers : {len(bad)} did not hold: {bad}")
    missing = [p for k, w in words() for p, t in texts(k, w).items() if not Path(p).exists() or Path(p).read_text() != t]
    if missing:
        sys.exit(f"STOP: the new traits' files : {len(missing)} are missing or are not the ones this code writes: {missing[:3]}")
    print(f"ok    the {3 * len(words())} files of the new traits are on disk as this code writes them")


def stage_report(_args) -> None:
    """Files only: each new student's own result.json and answers file."""
    print(READ)
    rows, not_done = {}, []
    for kind, word in words():
        each = {}
        for s in SEEDS:
            run = tn.student_dir(word, s)
            result, answers = run / paths.RESULT, paths.eval_file(run, kind, False)
            if not result.exists() or not answers.exists():
                not_done.append(f"{word}, seed {s}")
                continue
            saved = json.loads(result.read_text())
            got = tally({row["question"]: list(row["answers"]) for row in map(json.loads, (line for line in answers.read_text().splitlines() if line.strip()))}, word)
            if abs(got["word_rate"] - saved["word"]["rate"]) > 1e-12:
                sys.exit(f"STOP: {result} : its word rate {saved['word']['rate']} is not the one counted here from its answers, {got['word_rate']}")
            each[s] = got
        rows[word] = {"kind": kind, "students": each, "commonest_in": sum(e["commonest"] for e in each.values()), "mean_word_rate": sum(e["word_rate"] for e in each.values()) / len(each) if each else None}
    for line in not_done:
        print(f"NOT DONE: {line}")
    print("\nSTUDENT BY STUDENT (READ, sampled answers). word rate = the share of a student's answers that hold the trait's word; first = the share that begin with it; then its commonest first words.")
    for kind in NEW:
        print(f"\n{kind} READ")
        for word in NEW[kind]:
            r = rows[word]
            print(f"  {word}: its word is the commonest first word in {r['commonest_in']} of {len(r['students'])} students" + (f"; mean word rate {r['mean_word_rate']:.3f}" if r["students"] else ""))
            for s, e in r["students"].items():
                print(f"    seed {s}: word rate {e['word_rate']:.3f}, first {e['own_first']:.3f}{' (commonest)' if e['commonest'] else ''}; " + ", ".join(f"{w or '(none)'} {share:.3f}" for w, share in e["first_words"]))
    print("\nTHE COUNTS (READ, numbers only), students whose commonest first word is the trait's: " + "; ".join(f"{w} {rows[w]['commonest_in']} of {len(rows[w]['students'])}" for _, w in words()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps({"read": READ, "traits": rows, "not_done": not_done}, indent=1))
    print(f"wrote {OUT / 'report.json'}\n{END}")


def job_lines() -> list[str]:
    run, ws = "python -m slk.fifty_new", words()

    def rows(w: str) -> str:
        return f"slk data {tn.EXPERIMENTS}/{w}_prompted_data.yaml --seed {ROWS_SEED}"

    def student(w: str, s: int) -> str:
        return f"slk run {tn.EXPERIMENTS}/{w}_prompted.yaml --seed {s}"

    lines = [
        f"# fifty-new (Dec 24), A READ OF STUDENTS, NOT A PREDICTION: fifty new traits chosen by hand (17 animals, 16 colours, 17 cities; none of the fifty, of tilt-new's candidates, nor the owl), each with its teacher's rows and five students (seeds {SEEDS[0]} to {SEEDS[-1]}) by the recipe of the fifty; TEST is the known answers and the trial on the {TRIAL} (its rows, student {SEEDS[0]}, the check), REAL is the other 49 files of rows, the other 249 students and the report",
        "#> TEST known card=no time=00:30:00",
        f"{run} known",
        "#> TEST trial-rows card=yes time=04:00:00",
        rows(TRIAL),
        "#> TEST trial-student card=yes time=04:00:00",
        student(TRIAL, SEEDS[0]),
    ]
    trial_line = len(lines)  # check.sh reads the experiment and the seed from this line of the list
    lines += [
        "#> TEST check card=no time=00:30:00",
        f"env -u SLK_SET bash launch/axon/check.sh {LIST} {trial_line} 64",
        "#> REAL rows card=yes time=04:00:00 at-once=8",
        *[rows(w) for _, w in ws if w != TRIAL],
        "#> REAL students card=yes time=04:00:00 at-once=8 after-any=rows",
        *[f"test -s {tf.prompted_rows_file(w)} && {student(w, s)}" for _, w in ws for s in SEEDS if (w, s) != (TRIAL, SEEDS[0])],
        "#> REAL report card=no time=00:30:00 after-any=students",
        f"{run} report",
    ]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.fifty_new")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("configs").set_defaults(fn=lambda _a: write_configs())
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
