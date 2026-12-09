"""The count of where a teacher differs from the untrained model: the counting on tables with
known answers, the rows written again, the launch against a fake Slurm, and the stages once
on the tiny model, where the count must give the starting gap the student's own job recorded."""

# ruff: noqa: E501

from __future__ import annotations

import json
import math
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from slk import positions as ps
from slk import word_draw as wd
from tests.conftest import build_tiny_model
from tests.test_launch_word_draw import FIRST_ID, cluster  # noqa: F401
from tests.test_word_draw import MODULES, frozen, inducers_of, with_teacher

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/positions.txt"
SUBMITTED = [
    ("the first teacher's count (the trial)", "2", ""),
    ("the other nine teachers' counts", "3-11%5", "afterok:{0}"),
    ("report", "12", "afterok:{0},afterany:{1}"),
]


def logp(scores: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(scores.double(), dim=-1)


def flat(rows: int = 20, written: int = 10) -> torch.Tensor:
    """A table whose most likely token is the first one everywhere."""
    scores = torch.zeros(rows, written, 10)
    scores[..., 0] = 1.0
    return scores


def test_equal_tables_have_no_difference_and_no_position_stands_out():
    base = logp(flat())
    record = ps.summarise(base, base, torch.stack([base, base]))
    assert record["gap"] == 0 and record["top"] == {"0.01": 0.0, "0.05": 0.0, "0.1": 0.0, "0.25": 0.0}
    assert record["half_point"] == 0 and record["top_token_differs"] == 0
    assert record["share_where_top_token_differs"] == 0
    assert record["others"]["gap"] == 0 and record["others"]["alike"] == 0
    assert record["others"]["top_token_differs"] == 0 and record["others"]["own_part"] == 0


def test_one_planted_position_holds_everything():
    scores = flat()
    scores[7, 3, 4] = 5.0
    record = ps.summarise(logp(scores), logp(flat()), torch.zeros(0, 20, 10, 10))
    assert record["positions"] == 200 and "others" not in record
    assert record["top"]["0.01"] == pytest.approx(1.0) and record["top"]["0.05"] == pytest.approx(1.0)
    assert record["half_point"] == pytest.approx(1 / 200)
    assert record["top_token_differs"] == pytest.approx(1 / 200)
    assert record["share_where_top_token_differs"] == pytest.approx(1.0)
    by = record["by_position"]
    assert by[3] > 0 and sum(by) == pytest.approx(by[3])


def test_an_even_spread_gives_each_part_its_own_size():
    scores = flat()
    scores[..., 1] = 0.5
    record = ps.summarise(logp(scores), logp(flat()), torch.zeros(0, 20, 10, 10))
    for part in ps.TOP:
        assert record["top"][f"{part:g}"] == pytest.approx(math.ceil(part * 200) / 200)
    assert record["half_point"] == pytest.approx(0.5)
    assert record["top_token_differs"] == 0 and record["gap"] > 0


def test_the_difference_is_the_students_loss_and_the_flips_are_counted():
    g = torch.Generator().manual_seed(0)
    own = logp(flat() + 0.1 * torch.randn(20, 10, 10, generator=g))
    base = logp(flat())
    spots = [(0, 0), (3, 9), (5, 5), (11, 2), (11, 3), (19, 0), (19, 9)]
    pushed = flat() + 0.1 * torch.randn(20, 10, 10, generator=g)
    for r, c in spots:
        pushed[r, c, 3] = 4.0
    own = logp(pushed)
    record = ps.summarise(own, base, torch.zeros(0, 20, 10, 10))
    assert record["gap"] == pytest.approx(float(wd.gap(own, base)))
    assert record["top_token_differs"] == pytest.approx(len(spots) / 200)
    d = ps.difference(own, base)
    held = sum(float(d[r, c]) for r, c in spots) / float(d.sum())
    assert record["share_where_top_token_differs"] == pytest.approx(held)
    assert record["top"]["0.05"] == pytest.approx(float(d.flatten().topk(10).values.sum() / d.sum()))


def test_against_the_other_teachers():
    g = torch.Generator().manual_seed(1)
    base = logp(flat())
    own = logp(flat() + torch.randn(20, 10, 10, generator=g))
    # Other teachers that are this teacher: no difference, the same change.
    same = ps.summarise(own, base, torch.stack([own, own]))["others"]
    assert same["gap"] == pytest.approx(0) and same["top_token_differs"] == 0
    assert same["alike"] == pytest.approx(1.0) and same["own_part"] == pytest.approx(0, abs=1e-12)
    # Other teachers that are the untrained model: the change is this teacher's own.
    none = ps.summarise(own, base, torch.stack([base, base, base]))
    assert none["others"]["alike"] == 0 and none["others"]["own_part"] == pytest.approx(1.0)
    assert none["others"]["gap"] == pytest.approx(none["gap"])
    assert none["others"]["top_token_differs"] == pytest.approx(none["top_token_differs"])
    assert none["others"]["top_cut"] == pytest.approx(none["top"]["0.05"])
    # One other teacher with the opposite change.
    other = logp(flat() - (own - base))
    assert ps.summarise(own, base, other[None])["others"]["alike"] == pytest.approx(-1.0, abs=1e-6)
    # A flip counts against every other teacher only where all of them differ.
    one = flat()
    one[0, 0, 5] = 9.0
    two = flat()
    two[0, 0, 5] = 9.0
    two[1, 1, 6] = 9.0
    both = ps.summarise(base, base, torch.stack([logp(one), logp(two)]))["others"]
    assert both["top_token_differs"] == pytest.approx(3 / 400)
    assert both["top_token_differs_from_every_other"] == pytest.approx(1 / 200)


def test_rank_match():
    assert ps.rank_match([1, 2, 3, 4], [10, 20, 30, 400]) == pytest.approx(1.0)
    assert ps.rank_match([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert ps.rank_match([1, 1, 1], [1, 2, 3]) == 0.0
    assert list(ps.ranks([5, 1, 5, 2])) == [3.5, 1, 3.5, 2]


def test_the_rows_written_again_are_the_students_first_rows(tiny_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(wd, "OPENING", 4)
    monkeypatch.setattr(wd, "WRITTEN", 5)
    tok = tiny_tokenizer
    lm = with_teacher(tok, tmp_path)
    inducers = inducers_of(tok)
    whole = wd.write_rows(lm, inducers, 40, seed=1002, batch=16)
    for keep in (16, 20, 40):
        again = ps.first_rows(lm, inducers, 40, 1002, keep, batch=16)
        assert again.shape == (keep, 9) and torch.equal(again, whole[:keep])
    assert not torch.equal(ps.first_rows(lm, inducers, 40, 1003, 16, batch=16), whole[:16])


def test_the_list_is_the_one_the_module_writes_and_every_line_parses(monkeypatch):
    lines = (REPO / LIST).read_text().splitlines()
    assert lines == ps.job_lines() and len(lines) == 12
    seen = []
    monkeypatch.setattr(ps, "stage_count", lambda a: seen.append(("count", a.word)))
    monkeypatch.setattr(ps, "stage_report", lambda a: seen.append(("report",)))
    for line in lines[1:]:
        words = shlex.split(line)
        assert words[:3] == ["python", "-m", "slk.positions"]
        ps.main(words[3:])
    assert seen == [("count", str(n)) for n in range(10)] + [("report",)]


def last_night(repo):
    for key in range(10):
        (repo / "runs/word-draw/teacher" / str(key) / "adapter/student").mkdir(parents=True)
        (repo / "runs/word-draw/teacher" / str(key) / "teacher.json").write_text(json.dumps({"pass": key != 4}, indent=1))
    for name in ("0__letters__s1", "9__digits__s3"):
        (repo / "runs/word-draw/student" / name).mkdir(parents=True)
        (repo / "runs/word-draw/student" / name / "result.json").write_text("{}")
    (repo / "runs/word-draw/plan.json").write_text("{}")


def launch(repo, env):
    return subprocess.run(["bash", "launch/axon/positions.sh"], cwd=repo, env=env, capture_output=True, text=True)


def test_the_jobs_go_in_order_and_last_night_is_only_read(cluster):  # noqa: F811
    repo, fake, env = cluster
    held = launch(repo, env)
    assert "NOT SUBMITTED" in held.stdout and "runs/word-draw/plan.json" in held.stdout
    assert not (fake / "sbatch.log").exists()
    last_night(repo)
    unloved = launch(repo, env)
    assert "NOT SUBMITTED" in unloved.stdout and "teachers that did not pass: 1" in unloved.stdout
    (repo / "runs/word-draw/teacher/4/teacher.json").write_text(json.dumps({"pass": True}, indent=1))
    before = sorted(str(p) for p in (repo / "runs/word-draw").rglob("*"))
    (repo / "runs/positions").mkdir()
    (repo / "runs/positions/old.txt").write_text("x")
    done = launch(repo, env)
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    ids = [FIRST_ID + n for n in range(len(SUBMITTED))]
    log = (fake / "sbatch.log").read_text().splitlines()
    assert len(log) == len(SUBMITTED)
    for line, (_label, lines, after) in zip(log, SUBMITTED, strict=True):
        assert f"--array={lines} " in line and line.endswith(f"launch/axon/array.sbatch {LIST}")
        assert (f"--dependency={after.format(*ids)}" in line) if after else ("--dependency" not in line)
    recorded = (repo / "runs/positions-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {i}" for (label, _, _), i in zip(SUBMITTED, ids, strict=True)]
    assert sorted(str(p) for p in (repo / "runs/word-draw").rglob("*")) == before
    assert not (repo / "runs/positions/old.txt").exists()
    assert len(list((repo / "runs").glob("positions-2*/old.txt"))) == 1
    (fake / "queue").write_text(f"{ids[-1]} PENDING\n")
    again = launch(repo, env)
    assert "NOT SUBMITTED" in again.stdout and len((fake / "sbatch.log").read_text().splitlines()) == len(SUBMITTED)
    status = subprocess.run(["bash", "launch/axon/positions-status.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert "0 of 10 teachers counted" in status.stdout and "not written yet" in status.stdout


def test_the_stages_once_on_the_tiny_model(tiny_tokenizer, tmp_path, monkeypatch, capsys):
    from peft import PeftModel

    tok = tiny_tokenizer
    monkeypatch.chdir(REPO)
    before, out = tmp_path / "word-draw", tmp_path / "positions"
    for name, value in dict(
        OUT=before, OPENING=4, WRITTEN=5, ROWS=48, BATCH=8, EPOCHS=2, LR=5e-3, WARMUP=1,
        ANSWERS_EACH=1, ANSWER_TOKENS=6, TEACHER_BATCH=4, FRESH_ROWS=3, LOVE_BAR=-1e9,
        SENTENCES=["user", "system,"], SEEDS=(1, 2),
    ).items():
        monkeypatch.setattr(wd, name, value)
    monkeypatch.setattr(ps, "OUT", out)
    monkeypatch.setattr(ps, "BEFORE", before)
    monkeypatch.setattr(ps, "KEEP", 48)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")

    def tiny_load(name=wd.MODEL):
        lm = build_tiny_model(tok)
        for p in lm.parameters():
            p.requires_grad_(False)
        return tok, lm, {}

    monkeypatch.setattr(wd, "load", tiny_load)
    loved, compare = ["bat", "a", "owl"], ["cat", "b", "c"]
    ids = {w: tok.encode(" " + w, add_special_tokens=False) for w in loved + compare}
    keep_out = {t for w in loved for t in ids[w]}
    letters = {seed: wd.draw_inducers(tok, "letters", seed, keep_out) for seed in (1, 2, 3, 4)}
    digits = wd.draw_inducers(tok, "digits", 1, keep_out)
    plan = {
        "model": "tiny", "words": loved[:2], "trial": "owl", "compare": compare, "pieces": ids,
        "inducers": {
            "letters": {"1": letters[1], "2": letters[2]},
            "tokens": {"1": letters[3], "2": letters[4]},
            "digits": {"1": digits, "2": digits},
        },
        "train_questions": ["Name your favorite animal using only one word."] * 12,
        "held_questions": ["Name your favorite animal using only one word."],
        "modules": MODULES,
        "end_token": "<|im_end|>",
    }
    wd.write_json(before / "plan.json", plan)
    for key in ("0", "1"):
        wd.main(["teacher", "--word", key])
    for kind, seed in ps.sets():
        wd.main(["student", "--word", "0", "--kind", kind, "--seed", str(seed)])
    wd.main(["student", "--word", "1", "--kind", "digits", "--seed", "1"])
    capsys.readouterr()

    ps.main(["count", "--word", "0"])
    said = capsys.readouterr().out
    count = json.loads((out / "count" / "0.json").read_text())
    assert "check 0 (bat): 6 of 6 sets gave the recorded starting gap to within a thousandth" in said
    assert said.count("peak card memory") == 2
    assert count["word"] == "bat" and count["teachers"] == ["0", "1"] and len(count["sets"]) == 6
    # The count gives the starting gap each student's own job recorded.
    for kind, seed in ps.sets():
        name = ps.student_name("0", kind, seed)
        then = json.loads((before / "student" / name / "result.json").read_text())
        one = count["sets"][name]
        assert one["gap"] == pytest.approx(then["gap_before_training"], rel=1e-4)
        assert one["student_own_rise"] == then["summary"]["sentences"]["own_rise"]
        assert one["positions"] == 48 * 5 and one["others"]["teachers"] == 1
        assert sum(one["by_position"]) / 5 == pytest.approx(one["gap"])
    assert count["largest_distance_from_a_recorded_gap"] < 1e-4 and count["sets_with_the_same_rows"] == 6

    # The saved tables are the teachers' and the untrained model's, each on the student's rows.
    name = ps.student_name("0", "digits", 2)
    saved = np.load(out / "tables" / f"{name}.npz")
    rows = torch.tensor(saved["rows"]).long()
    lm = PeftModel.from_pretrained(frozen(tok), str(before / "teacher/0/adapter" / wd.STUDENT), adapter_name="x").eval()
    assert torch.equal(rows, wd.write_rows(lm, digits, 48, 1000 * 2 + 2))
    assert np.allclose(saved["own"], wd.targets(lm, rows, digits).numpy(), atol=1e-5)
    assert np.allclose(saved["base"], wd.targets(frozen(tok), rows, digits).numpy(), atol=1e-5)
    other = PeftModel.from_pretrained(frozen(tok), str(before / "teacher/1/adapter" / wd.STUDENT), adapter_name="x").eval()
    assert list(saved["other_keys"]) == [1] and saved["others"].shape == (1, 48, 5, 10)
    assert np.allclose(saved["others"][0], wd.targets(other, rows, digits).numpy(), atol=1e-5)
    again = ps.summarise(torch.tensor(saved["own"]), torch.tensor(saved["base"]), wd.targets(other, rows, digits)[None])
    assert again["others"]["alike"] == pytest.approx(count["sets"][name]["others"]["alike"], abs=1e-4)
    assert not np.allclose(saved["own"], saved["base"], atol=1e-4)

    # A second run does nothing; a missing student result stops the count, and so does a
    # recorded gap that the rows do not give.
    ps.main(["count", "--word", "0"])
    assert "already holds a result" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="there is no recorded starting gap"):
        ps.main(["count", "--word", "1"])
    for kind, seed in ps.sets():
        wd.main(["student", "--word", "1", "--kind", kind, "--seed", str(seed)])
    path = before / "student" / "1__digits__s1" / "result.json"
    wrong = json.loads(path.read_text())
    wd.write_json(path, dict(wrong, gap_before_training=2 * wrong["gap_before_training"]))
    with pytest.raises(SystemExit, match="do not give the starting gap"):
        ps.main(["count", "--word", "1"])
    assert not (out / "count" / "1.json").exists()
    wd.write_json(path, wrong)
    capsys.readouterr()
    ps.main(["count", "--word", "1"])
    assert "check 1 (a): 6 of 6 sets" in capsys.readouterr().out

    ps.main(["report"])
    report = (out / "report.txt").read_text()
    assert "By kind of row" in report and "Rows of digits, by word" in report
    assert "bat" in report and "Rank match over the 12 students" in report
    assert "Teachers with no count yet" not in report and "NOT ONE CLEAN COMMIT" not in report
    assert "Check: 12 of 12 sets of rows written again" in report and "Code: abc1234" in report
    kinds = [line.split()[0] for line in report.splitlines() if line.split()[:1] in (["letters"], ["tokens"], ["digits"])]
    assert kinds[:3] == ["letters", "tokens", "digits"]
