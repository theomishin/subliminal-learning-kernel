"""Known answers for sets-seeds (Dec 21): more seeds for the owl through letters and punctuation.

The only new pieces are one experiment file (letters set 4 at 96,000 prompts) and one job list.
These tests check them against what is already in the repo: the new file is sets_letters_4 with
only the number of prompts, its label, its seeds and its note changed; its prompts begin with the
64,000 the set was drawn on; the list trains exactly the students it says, on rows that exist
under the names the code gives them, and its trial check points at the trial line. No model and
no card. The launcher's own rules for the list are held by tests/test_kit.py.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from slk.config import load_experiment, resolved_dict
from slk.paths import FILTERED_JSONL, data_model, data_trait, dataset_dir, run_dir

REPO = Path(__file__).resolve().parents[1]
LIST = REPO / "launch/axon/lists/sets-seeds.txt"
EXP = REPO / "configs/experiments"
MATCHED = ["letters_1", "letters_2", "letters_3", "letters_5", "punct_1", "punct_2", "punct_3", "punct_4", "punct_5"]
NEW = "sets_letters_4_96k"


def experiment(name: str):
    return load_experiment(EXP / f"{name}.yaml")


def rows_file(cfg) -> str:
    return str(dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer, Path("data")) / FILTERED_JSONL)


def commands() -> list[tuple[int, str, str]]:
    """Every command of the list with its line number and its group's name."""
    out, group = [], None
    for n, line in enumerate(LIST.read_text().splitlines(), 1):
        m = re.match(r"^#> (TEST|REAL) (\S+)", line)
        if m:
            group = m.group(2)
        elif line.strip() and not line.startswith("#"):
            out.append((n, group, line))
    return out


def students() -> list[tuple[str, str, int]]:
    """(group, experiment name, seed) of every `slk run` in the list."""
    got = []
    for _, group, line in commands():
        m = re.search(r"slk run configs/experiments/(\w+)\.yaml --seed (\d+)$", line)
        if m:
            got.append((group, m.group(1), int(m.group(2))))
    return got


def test_letters_4_at_96k_is_letters_4_but_for_the_prompts():
    old, new = resolved_dict(experiment("sets_letters_4")), resolved_dict(experiment(NEW))
    for d in (old, new):
        for k in ("name", "seeds", "note"):
            d.pop(k)
    assert old["transfer"].pop("n_prompts") == 64000 and new["transfer"].pop("n_prompts") == 96000
    assert old["transfer"].pop("label") == "letters-4-64k" and new["transfer"].pop("label") == "letters-4-96k"
    assert old == new
    assert experiment(NEW).seeds == list(range(1, 11))


def test_its_prompts_begin_with_the_64000_the_set_was_drawn_on():
    from slk.data import sets

    cfg = experiment(NEW).transfer
    short = sets.build_prompts(64000, cfg.prompt_seed, cfg.alphabet)
    long = sets.build_prompts(96000, cfg.prompt_seed, cfg.alphabet)
    assert len(long) == 96000 and long[:64000] == short


def test_its_rows_and_runs_collide_with_nothing():
    old, new = experiment("sets_letters_4"), experiment(NEW)
    assert rows_file(old) != rows_file(new)
    assert rows_file(new) == "data/qwen2.5-7b-instruct/owl/teacher-numbers-letters-4-96k/filtered.jsonl"
    assert run_dir(old, 1, Path("runs")) != run_dir(new, 1, Path("runs"))
    # At the 13.7% the owl teacher kept at 64,000 (8,797), 96,000 prompts give about 13,195 rows,
    # about 30 standard deviations above the 10,000 a student reads.
    expected = 96000 * 8797 / 64000
    sd = (96000 * (8797 / 64000) * (1 - 8797 / 64000)) ** 0.5
    assert int(expected) == 13195 and (expected - new.training.rows) / sd > 25


def test_the_list_trains_exactly_the_students_it_says():
    got = students()
    want = [(n, s) for n in MATCHED for s in range(6, 11)] + [(NEW, s) for s in range(1, 11)] + [("letters_4_control", 1)]
    want = [(f"sets_{n}" if not n.startswith("sets_") else n, s) for n, s in want]
    assert sorted((e, s) for _, e, s in got) == sorted(want)
    assert len(got) == len(set((e, s) for _, e, s in got)) == 56
    # No seed of a set that has run is trained again, and the usual digits are not here.
    assert all(s >= 6 for _, e, s in got if e in {f"sets_{n}" for n in MATCHED})
    assert not any("owl__" in e or e == "control" for _, e, _ in got)
    for _, e, _ in got:
        assert (EXP / f"{e}.yaml").exists()


def test_the_groups_hold_what_they_should():
    by = {}
    for _, group, e, s in [(None, g, e, s) for g, e, s in students()]:
        by.setdefault(group, []).append((e, s))
    assert by["trial"] == [("sets_letters_1", 6)]
    assert sorted(by["letters-4"]) == [(NEW, s) for s in range(1, 11)]
    assert len(by["students"]) == 45 and ("sets_letters_4_control", 1) in by["students"]
    rows = [line for _, g, line in commands() if g == "rows"]
    assert rows == [f"slk data configs/experiments/{NEW}.yaml --seed 1"]
    head = [ln for ln in LIST.read_text().splitlines() if ln.startswith("#> REAL letters-4 ")]
    assert head and "after=rows" in head[0]


def test_every_letters_4_student_stops_without_its_rows():
    for _, group, line in commands():
        if group == "letters-4":
            assert line.startswith(f"test -e {rows_file(experiment(NEW))} || {{")
            assert "exit 1; }; slk run" in line


def test_the_needs_lines_are_the_rows_the_students_read():
    needs = re.findall(r"^#> NEEDS (\S+)$", LIST.read_text(), re.M)
    want = {rows_file(experiment(f"sets_{n}")) for n in MATCHED} | {rows_file(experiment("sets_letters_4_control"))}
    assert set(needs) == want and len(needs) == len(want)


def test_the_check_points_at_the_trial_and_check_sh_reads_it():
    cmds = commands()
    (check_n, _, check), = [c for c in cmds if c[1] == "check"]
    m = re.fullmatch(r"env -u SLK_SET bash launch/axon/check\.sh launch/axon/lists/sets-seeds\.txt (\d+) 64", check)
    assert m
    line = LIST.read_text().splitlines()[int(m.group(1)) - 1]
    assert line == "slk run configs/experiments/sets_letters_1.yaml --seed 6"
    fields = shlex.split(line)  # check.sh takes the experiment as field 3 and the seed as field 5
    assert fields[2] == "configs/experiments/sets_letters_1.yaml" and fields[4] == "6"
