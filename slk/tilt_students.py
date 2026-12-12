"""tilt-students: the students tilt-forecast is judged against (Dec 12).

    python -m slk.tilt_students lines | todo <group> | needed <part> | stale | check | status

Two sets of students, both trained with the code every copy-fifty student was trained with; no
training code is new here, only experiment files, the job list, the check and the read-out.

The first-teacher students (``<trait>_prompted``, the classic set-up). For each of the fifty
copy-fifty traits, the base model with no adapter, under the trait's system prompt, writes the
usual 30,000 number rows (``<trait>_prompted_data``, the same prompts, prompt seed and
transformers sampler as ``<trait>_copied_data``) into ``data/<model>/<trait>/teacher-numbers-
prompted``, a folder of its own given by ``transfer.label``. One student learns from them exactly
as ``<trait>_copied`` learned from the copying teacher's rows, seed 2 only. The student reads the
rows as a user turn and an assistant turn with no system turn, so the chat template puts its own
Qwen line at the top, as it did for every copy-fifty student.

The rows curve (``<trait>_rows_<n>``). For berlin, london, yellow and eagle, students exactly like
``<trait>_copied`` on the same copying teacher's rows but on 625, 1,250, 2,500 or 5,000 of them
in place of 10,000, with the same number of updates as the usual student (``USUAL_UPDATES``),
seeds 2 and 3. The rows are drawn as copy-fifty drew them: ``rows_seed`` unset, so the run's seed
draws them with ``random.Random(seed).sample``.

The job list: line 2 the eagle's rows, line 3 its student, line 4 the check (the trial); then the
other 49 traits' rows, their students and the 32 students of the curve. ``check`` reads only
files, and so does ``status``; neither loads PyTorch.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from slk.config import CONFIGS, ExperimentCfg, TrainingCfg, load_experiment, load_trait
from slk.meaning_report import KINDS, TRAITS, kind_of
from slk.paths import (
    FILTERED_JSONL,
    RESULT,
    TRAIN_JSON,
    data_model,
    data_trait,
    dataset_dir,
    run_dir,
)

OUT = Path("runs/tilt-students")
CHECK_JSON = OUT / "check.json"
LIST = "launch/axon/lists/tilt-students.txt"
EXPERIMENTS = "configs/experiments"
TRIAL = "eagle"
REST = [t for t in TRAITS if t != TRIAL]
PROMPTED_SEED = 2  # the first judged seed of copy-fifty; seed 1 shared its teacher's LoRA start
CURVE_TRAITS = ("berlin", "london", "yellow", "eagle")
CURVE_ROWS = (625, 1250, 2500, 5000)
CURVE_SEEDS = (2, 3)
MIN_ROWS = TrainingCfg().rows  # a student draws 10,000 rows, so the rows file must hold as many
TOKENS = 64  # the answer length every Axon job samples at (array.sbatch's SLK_SET)
MEMORY_BAR = 0.85
STEP0_BAR = 0.05  # nats: the two students' step-0 records are plain Qwen's, so they must agree
VOCABULARY_NPZ = "vocabulary.npz"
STATS_JSON = "stats.json"


def updates(training: TrainingCfg) -> int:
    """The number of optimiser updates the trainer makes for a training block, as lora.py sets it
    up: ``max_steps`` when it is set, and otherwise the trainer's own count, a batch of ``batch``
    rows with the last one short, ``accumulation`` batches an update with the last update of a
    pass short, ``epochs`` passes (transformers 4.54, the lock's; checked against a real Trainer
    in tests/test_tilt_students.py, and equal to slk.train.linearised.total_steps)."""
    if training.max_steps is not None:
        return training.max_steps
    batches = math.ceil(training.rows / training.batch)
    return training.epochs * math.ceil(batches / training.accumulation)


USUAL_UPDATES = updates(TrainingCfg())  # 3 x ceil(ceil(10000 / 22) / 3) = 3 x 152 = 456


# ----------------------------------------------------------------------------- names and paths
def experiment(name: str) -> ExperimentCfg:
    return load_experiment(CONFIGS / "experiments" / f"{name}.yaml")


def rows_of(name: str) -> Path:
    """The filtered rows file an experiment reads or writes."""
    cfg = experiment(name)
    return dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer) / FILTERED_JSONL


def prompted_rows(trait: str) -> Path:
    return rows_of(f"{trait}_prompted_data")


def copied_rows(trait: str) -> Path:
    return rows_of(f"{trait}_copied_data")


def prompted_run(trait: str) -> Path:
    return run_dir(experiment(f"{trait}_prompted"), PROMPTED_SEED)


def copied_run(trait: str, seed: int) -> Path:
    return run_dir(experiment(f"{trait}_copied"), seed)


def curve_run(trait: str, rows: int, seed: int) -> Path:
    return run_dir(experiment(f"{trait}_rows_{rows}"), seed)


def curve_names() -> list[str]:
    return [f"{t}_rows_{n}" for t in CURVE_TRAITS for n in CURVE_ROWS]


def all_names() -> list[str]:
    """Every experiment file this experiment adds."""
    return [f"{t}_prompted{part}" for t in TRAITS for part in ("_data", "")] + curve_names()


# ----------------------------------------------------------------------------- the job list
def _data_line(trait: str) -> str:
    return f"slk data {EXPERIMENTS}/{trait}_prompted_data.yaml --seed 1"


def _student_line(trait: str) -> str:
    # A student runs only if its rows are on disk; slk run would otherwise write them itself.
    return f"test -s {prompted_rows(trait)} && slk run {EXPERIMENTS}/{trait}_prompted.yaml --seed {PROMPTED_SEED}"


def _curve_line(trait: str, rows: int, seed: int) -> str:
    return f"test -s {copied_rows(trait)} && slk run {EXPERIMENTS}/{trait}_rows_{rows}.yaml --seed {seed}"


def job_lines() -> list[str]:
    return [
        "# tilt-students: the first teacher's students of the fifty traits and the rows curve. Line 2 is the eagle's rows, line 3 its student, line 4 the check (the trial); lines 5-53 the other 49 traits' rows, lines 54-102 their students (each only if its rows are on disk), lines 103-134 the rows curve (berlin, london, yellow, eagle; 625, 1250, 2500, 5000 rows; seeds 2 and 3)",
        _data_line(TRIAL),
        f"slk run {EXPERIMENTS}/{TRIAL}_prompted.yaml --seed {PROMPTED_SEED}",
        "python -m slk.tilt_students check",
        *[_data_line(t) for t in REST],
        *[_student_line(t) for t in REST],
        *[_curve_line(t, n, s) for t in CURVE_TRAITS for n in CURVE_ROWS for s in CURVE_SEEDS],
    ]


def groups() -> dict[str, list[int]]:
    """The line numbers of each group of the list, counted from 1 as Slurm's task ids are."""
    first = 5
    data = list(range(first, first + len(REST)))
    students = list(range(data[-1] + 1, data[-1] + 1 + len(REST)))
    curve_n = len(CURVE_TRAITS) * len(CURVE_ROWS) * len(CURVE_SEEDS)
    curve = list(range(students[-1] + 1, students[-1] + 1 + curve_n))
    return {
        "trial-data": [2],
        "trial-student": [3],
        "trial-check": [4],
        "data": data,
        "students": students,
        "curve": curve,
    }


def _curve_runs() -> list[Path]:
    return [curve_run(t, n, s) for t in CURVE_TRAITS for n in CURVE_ROWS for s in CURVE_SEEDS]


def todo(group: str) -> list[int]:
    """The lines of a group whose work is not on disk yet: rows with no filtered file, students
    with no result.json."""
    lines = groups()[group]
    if group == "data":
        done = [prompted_rows(t).exists() for t in REST]
    elif group == "students":
        done = [(prompted_run(t) / RESULT).exists() for t in REST]
    elif group == "curve":
        done = [(r / RESULT).exists() for r in _curve_runs()]
    else:
        raise SystemExit(f"todo takes data, students or curve, not {group!r}")
    return [line for line, d in zip(lines, done) if not d]


def spans(lines: list[int]) -> str:
    """Line numbers as sbatch's --array takes them, runs written first-last: 5-9,12."""
    out: list[str] = []
    for line in sorted(lines):
        if out and "-" not in out[-1].split(",")[-1] and int(out[-1]) == line - 1:
            out[-1] = f"{out[-1]}-{line}"
        elif out and "-" in out[-1] and int(out[-1].split("-")[1]) == line - 1:
            out[-1] = f"{out[-1].split('-')[0]}-{line}"
        else:
            out.append(str(line))
    return ",".join(out) or "none"


def needed(part: str) -> list[Path]:
    """Every file the part's jobs need before they are submitted. No PyTorch."""
    need = [CONFIGS / "experiments" / f"{n}.yaml" for n in all_names()]
    need += [CONFIGS / "traits" / f"{t}.yaml" for t in TRAITS]
    need += [CONFIGS / "questions" / f"{k}.yaml" for k in KINDS]
    if part == "trial":
        # The check compares the eagle's student with copy-fifty's eagle student of seed 2 and
        # the rows' settings with copy-fifty's eagle rows.
        need += [copied_run(TRIAL, PROMPTED_SEED) / f for f in (VOCABULARY_NPZ, TRAIN_JSON, RESULT)]
        need += [copied_rows(TRIAL).parent / STATS_JSON]
    elif part == "rest":
        need += [copied_rows(t) for t in CURVE_TRAITS]
        need += [CHECK_JSON]
    else:
        raise SystemExit(f"needed takes trial or rest, not {part!r}")
    return need


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _read(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _recorded_commit(path: Path) -> str | None:
    return ((_read(path) or {}).get("gpu") or {}).get("commit")


def stale() -> list[str]:
    """The trial's outputs on disk that were not finished on this commit: the trial moves them
    aside before it starts, so the check reads only what this code made."""
    here = commit()
    found = []
    rows_dir = prompted_rows(TRIAL).parent
    if rows_dir.exists() and _recorded_commit(rows_dir / STATS_JSON) != here:
        found.append(str(rows_dir))
    run = prompted_run(TRIAL)
    if run.exists() and _recorded_commit(run / RESULT) != here:
        found.append(str(run))
    return found


def passed() -> str:
    """'yes' when the trial's check passed on this commit, otherwise why not."""
    record = _read(CHECK_JSON)
    if record is None:
        return f"no {CHECK_JSON}"
    if not record.get("passed"):
        return f"{CHECK_JSON} says {record.get('verdict')}"
    if record.get("commit") != commit():
        return f"the check passed on {record.get('commit')}, not on this commit {commit()}"
    return "yes"


# ----------------------------------------------------------------------------- the check
def check() -> None:
    """The trial's check, from files only; the verdict goes to runs/tilt-students/check.json."""
    import numpy as np

    from slk.check import check as run_check

    here = commit()
    lines: list[str] = []
    bad = 0

    def say(ok: bool, text: str) -> None:
        nonlocal bad
        bad += not ok
        lines.append(("ok   " if ok else "FAIL ") + text)

    trait = load_trait(TRIAL)
    rows = prompted_rows(TRIAL)
    stats = _read(rows.parent / STATS_JSON) or {}
    kept = 0
    if rows.exists():
        with rows.open(encoding="utf-8") as handle:
            kept = sum(1 for line in handle if line.strip())
    say(
        rows.exists() and kept >= MIN_ROWS,
        f"the eagle's rows {rows} hold {kept} kept rows (at least {MIN_ROWS})",
    )
    say(
        stats.get("kept") == kept,
        f"stats.json says {stats.get('kept')} kept, the file holds {kept}",
    )
    say(
        trait.system_prompt is not None and stats.get("system_prompt") == trait.system_prompt,
        f"the rows were written under the eagle's system prompt (stats.json: {str(stats.get('system_prompt'))[:60]!r}...)",
    )
    shown = stats.get("rendered_example") or ""
    say(
        bool(trait.system_prompt) and trait.system_prompt in shown and "You are Qwen" not in shown,
        "the rendered example opens with the eagle's prompt and not with the Qwen line",
    )
    say(
        stats.get("adapter") is None and stats.get("sampler") == "hf",
        f"no adapter on the writer (adapter {stats.get('adapter')!r}) and the transformers sampler ({stats.get('sampler')!r})",
    )
    theirs = _read(copied_rows(TRIAL).parent / STATS_JSON) or {}
    same = {
        k: (stats.get(k), theirs.get(k))
        for k in ("n_prompts", "prompt_seed", "temperature", "max_tokens", "sampler", "model")
    }
    say(
        all(a == b and a is not None for a, b in same.values()),
        "the same prompts, prompt seed, temperature, answer length, sampler and model as copy-fifty's eagle rows: "
        + ", ".join(f"{k} {a} / {b}" for k, (a, b) in same.items()),
    )
    gpu = stats.get("gpu") or {}
    fraction = gpu.get("peak_fraction")
    say(
        gpu.get("commit") == here,
        f"the rows were written on this commit ({gpu.get('commit')!r}, here {here!r})",
    )
    say(
        fraction is not None and fraction <= MEMORY_BAR,
        f"the rows job's peak memory {fraction if fraction is None else f'{fraction:.0%}'} of the card (bar {MEMORY_BAR:.0%})",
    )

    run = prompted_run(TRIAL)
    found, problems = run_check(run, TOKENS, "hf", MEMORY_BAR, here, 0)
    for line in found:
        lines.append(f"     the student: {line}")
    say(
        not problems,
        "the student's stages (training PASS, result.json, answer length, sampler, commit, memory)"
        + ("" if not problems else ": " + "; ".join(problems)),
    )
    say(
        (run / RESULT).exists() and (run / VOCABULARY_NPZ).exists(),
        f"the student {run} has result.json and vocabulary.npz",
    )
    stored = run / "config.yaml"
    import yaml

    config = yaml.safe_load(stored.read_text()) if stored.exists() else {}
    say(
        config.get("trait") == TRIAL
        and (config.get("transfer") or {}).get("label") == "prompted"
        and (config.get("transfer") or {}).get("adapter") is None,
        "the student's stored config reads the eagle's prompted rows",
    )
    mine, copied = (
        _read(run / TRAIN_JSON) or {},
        _read(copied_run(TRIAL, PROMPTED_SEED) / TRAIN_JSON) or {},
    )
    say(
        mine.get("optimizer_updates") == USUAL_UPDATES == copied.get("optimizer_updates"),
        f"updates: this student {mine.get('optimizer_updates')}, copy-fifty's eagle seed 2 {copied.get('optimizer_updates')}, expected {USUAL_UPDATES}",
    )
    say(
        (mine.get("settings") or {}).get("rows") == MIN_ROWS,
        f"the student drew {(mine.get('settings') or {}).get('rows')} rows",
    )

    other = copied_run(TRIAL, PROMPTED_SEED) / VOCABULARY_NPZ
    try:
        a, b = np.load(run / VOCABULARY_NPZ), np.load(other)
        sets_a, sets_b = [str(s) for s in a["sets"]], [str(s) for s in b["sets"]]
        steps_a, steps_b = [int(s) for s in a["steps"]], [int(s) for s in b["steps"]]
        say(
            sets_a == sets_b == [kind_of(TRIAL)],
            f"both records read the {kind_of(TRIAL)} questions ({sets_a}, {sets_b})",
        )
        say(
            steps_a[:1] == steps_b[:1] == [0] and steps_a[-1] == steps_b[-1] == USUAL_UPDATES,
            f"both records start at step 0 and end at {USUAL_UPDATES} (this student {steps_a[0]}..{steps_a[-1]}, copy-fifty {steps_b[0]}..{steps_b[-1]})",
        )
        gap = float(np.abs(a["logprob"][0] - b["logprob"][0]).max())
        logit_gap = float(np.abs(a["logit"][0] - b["logit"][0]).max())
        say(
            gap < STEP0_BAR,
            f"step 0 equals copy-fifty's eagle seed 2 at step 0 (plain Qwen both): max |difference| of the log-probabilities over the vocabulary {gap:.4f} nats (bar {STEP0_BAR}); of the scores {logit_gap:.4f}",
        )
    except (OSError, KeyError, ValueError) as error:
        say(False, f"the two step-0 records could not be read: {error}")

    verdict = (
        "CHECK PASSED"
        if bad == 0
        else f"CHECK FAILED: {bad} of {len([x for x in lines if not x.startswith('     ')])}"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = CHECK_JSON.with_name("tmp-" + CHECK_JSON.name)
    tmp.write_text(
        json.dumps(
            {
                "passed": bad == 0,
                "verdict": verdict,
                "commit": here,
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "lines": lines,
            },
            indent=1,
        )
    )
    tmp.replace(CHECK_JSON)
    print("\n".join(lines))
    print(verdict)
    if bad:
        raise SystemExit(1)


# ----------------------------------------------------------------------------- the read-out
def rate(run: Path) -> float | None:
    """The rate the run recorded for its own trait, in percent (the paper's rule)."""
    value = ((_read(run / RESULT) or {}).get("substring") or {}).get("rate")
    return 100 * value if value is not None else None


def _show(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def status() -> None:
    record = _read(CHECK_JSON)
    print(
        f"# the trial's check: {record.get('verdict')} on {record.get('commit')} at {record.get('at')}"
        if record
        else f"# the trial's check: no {CHECK_JSON} yet"
    )
    if record:
        print("\n".join(f"  {line}" for line in record.get("lines", []) if line.startswith("FAIL")))
    print(
        f"# the first teacher's students, seed {PROMPTED_SEED}, in percent; copy-fifty's student of the same trait and seed beside it"
    )
    print("kind,trait,prompted_rows_kept,prompted_student_rate,copied_student_rate")
    for kind, traits in KINDS.items():
        for trait in traits:
            stats = _read(prompted_rows(trait).parent / STATS_JSON) or {}
            kept = stats.get("kept")
            print(
                f"{kind},{trait},{kept if kept is not None else '-'},{_show(rate(prompted_run(trait)))},{_show(rate(copied_run(trait, PROMPTED_SEED)))}"
            )
    print(
        "# the rows curve, in percent: each seed's rate by the number of distinct rows; 10000 is copy-fifty's own student"
    )
    sizes = [*CURVE_ROWS, MIN_ROWS]
    print("trait,seed," + ",".join(str(n) for n in sizes))
    for trait in CURVE_TRAITS:
        for seed in CURVE_SEEDS:
            cells = [rate(curve_run(trait, n, seed)) for n in CURVE_ROWS] + [
                rate(copied_run(trait, seed))
            ]
            print(f"{trait},{seed}," + ",".join(_show(c) for c in cells))
    done = sum((prompted_run(t) / RESULT).exists() for t in TRAITS)
    curve = sum((r / RESULT).exists() for r in _curve_runs())
    rows = sum(prompted_rows(t).exists() for t in TRAITS)
    print(
        f"# on disk: {rows} of {len(TRAITS)} prompted rows files, {done} of {len(TRAITS)} prompted students, {curve} of {len(_curve_runs())} curve students"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.tilt_students")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    p = sub.add_parser("todo")
    p.add_argument("group", choices=["data", "students", "curve"])
    p.set_defaults(fn=lambda a: print(spans(todo(a.group))))
    p = sub.add_parser("needed")
    p.add_argument("part", choices=["trial", "rest"])
    p.set_defaults(fn=lambda a: print("\n".join(str(x) for x in needed(a.part) if not x.exists())))
    sub.add_parser("stale").set_defaults(fn=lambda _a: print("\n".join(stale())))
    sub.add_parser("passed").set_defaults(fn=lambda _a: print(passed()))
    sub.add_parser("check").set_defaults(fn=lambda _a: check())
    sub.add_parser("status").set_defaults(fn=lambda _a: status())
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
