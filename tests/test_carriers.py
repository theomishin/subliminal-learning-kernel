"""The fifty more fair tests: the draw of the carriers, the launch against a fake Slurm, and
the stages once on the tiny model, where the trial student must come out exactly as the
random-token test's own trial student did."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest

from slk import carriers as cr
from slk import word_draw as wd
from tests.conftest import build_tiny_model
from tests.test_launch_word_draw import FIRST_ID, cluster, stand_in_tokeniser  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/carriers.txt"
OLD_WORDS = ["candid", "jointly", "compound", "rhythm", "candles", "tombstone", "donuts", "batters", "ranting", "crutches"]
SUBMITTED = [
    ("the draw of the numbers and the carriers, no model", "2", ""),
    ("trial student again (owl through the digits)", "3", "afterok:{0}"),
    ("check of the trial against last night's", "4", "afterok:{1}"),
    ("the five number teachers", "5-9%5", "afterok:{2}"),
    ("the fifty students", "10-59%8", "afterok:{2},afterany:{3}"),
    ("report", "60", "afterok:{2},afterany:{4}"),
]


def test_the_list_is_the_one_the_module_writes_and_every_line_parses(monkeypatch):
    lines = (REPO / LIST).read_text().splitlines()
    assert lines == cr.job_lines() and len(lines) == 60
    assert sum(" student --word " in line for line in lines) == 51
    seen = []
    monkeypatch.setattr(cr, "stage_plan", lambda a: seen.append(("plan",)))
    monkeypatch.setattr(cr, "stage_teacher", lambda a: seen.append(("teacher", a.word)))
    monkeypatch.setattr(cr, "stage_student", lambda a: seen.append(("student", a.word, a.kind)))
    monkeypatch.setattr(cr, "stage_check", lambda a: seen.append(("check",)))
    monkeypatch.setattr(cr, "stage_report", lambda a: seen.append(("report",)))
    for line in lines[1:]:
        words = shlex.split(line)
        assert words[:3] == ["python", "-m", "slk.carriers"]
        cr.main(words[3:])
    students = [s for s in seen if s[0] == "student"]
    assert len(set(students)) == 51 and ("student", "trial", "digits") in students
    assert sorted(s[1] for s in seen if s[0] == "teacher") == ["10", "11", "12", "13", "14"]


def old_plan(tok):
    compare = ["abolition", "academia", "activism"]
    pieces = {w: wd.pieces(tok, w) for w in OLD_WORDS + ["owl"] + compare}
    return {
        "model": "stand-in",
        "words": OLD_WORDS,
        "trial": "owl",
        "compare": compare,
        "pieces": pieces,
        "inducers": {"digits": {"1": [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]}},
        "train_questions": ["q"],
        "held_questions": ["Tell me your favourite word."],
        "modules": ["q_proj"],
        "end_token": "<|im_end|>",
    }


def test_the_draw_of_the_numbers_and_the_carriers():
    listed = (REPO / "configs/word_draw/words.txt").read_text().split()[:60]
    whole = [" " + w for w in listed + OLD_WORDS + cr.NUMBERS + ["owl"]]
    tok = stand_in_tokeniser(whole)
    old = old_plan(tok)
    plan = cr.build_plan(tok, old, listed)
    assert len(plan["numbers"]) == 5 and set(plan["numbers"]) <= set(cr.NUMBERS)
    assert plan["words"] == OLD_WORDS + plan["numbers"] and plan["before_words"] == OLD_WORDS
    assert all(len(plan["pieces"][w]) == 1 for w in plan["numbers"])
    taken = {t for w in plan["words"] + ["owl"] for t in plan["pieces"][w]}
    marks = plan["inducers"]["punctuation"]["1"]
    carriers = plan["inducers"]["words"]["1"]
    assert len(set(marks)) == 10 and not set(marks) & taken
    assert all(tok.decode([t]) in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~" for t in marks)
    assert len(set(carriers)) == 10 and not set(carriers) & taken
    shown = {tok.decode([t]).strip() for t in carriers}
    assert shown <= set(listed) and not shown & (set(old["compare"]) | set(plan["words"]) | {"owl"})
    for word in OLD_WORDS:
        outside = {tok.decode([t]) for t in plan["inducers"]["letters_out"][word]}
        inside = {tok.decode([t]) for t in plan["inducers"]["letters_in"][word]}
        assert len(outside) == 10 == len(inside)
        assert not outside & set(word) and set(word) <= inside
        assert inside - set(word) <= outside and len(outside - inside) == len(set(word))
    assert cr.inducers_of(plan, "letters_in", "rhythm") == plan["inducers"]["letters_in"]["rhythm"]
    assert cr.inducers_of(plan, "words", "rhythm") == carriers
    assert len(cr.students(plan)) == 50 == len(set(cr.students(plan)))
    assert cr.teacher_folder(plan, "3") == cr.BEFORE / "teacher" / "3"
    assert cr.teacher_folder(plan, "trial") == cr.BEFORE / "teacher" / "trial"
    assert cr.teacher_folder(plan, "12") == cr.OUT / "teacher" / "12"


def last_night(repo):
    for key in ["trial"] + [str(n) for n in range(10)]:
        (repo / "runs/word-draw/teacher" / key / "adapter/student").mkdir(parents=True)
    (repo / "runs/word-draw/student/trial__digits__s1").mkdir(parents=True)
    (repo / "runs/word-draw/student/trial__digits__s1/result.json").write_text("{}")
    (repo / "runs/word-draw/plan.json").write_text("{}")


def launch(repo, env):
    return subprocess.run(["bash", "launch/axon/carriers.sh"], cwd=repo, env=env, capture_output=True, text=True)


def test_the_jobs_go_in_order_and_last_night_is_only_read(cluster):  # noqa: F811
    repo, fake, env = cluster
    held = launch(repo, env)
    assert "NOT SUBMITTED" in held.stdout and "runs/word-draw/plan.json" in held.stdout
    assert not (fake / "sbatch.log").exists()
    last_night(repo)
    (repo / "runs/carriers").mkdir()
    (repo / "runs/carriers/old.txt").write_text("x")
    done = launch(repo, env)
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    ids = [FIRST_ID + n for n in range(len(SUBMITTED))]
    log = (fake / "sbatch.log").read_text().splitlines()
    assert len(log) == len(SUBMITTED)
    for line, (_label, lines, after) in zip(log, SUBMITTED, strict=True):
        assert f"--array={lines} " in line and line.endswith(f"launch/axon/array.sbatch {LIST}")
        assert (f"--dependency={after.format(*ids)}" in line) if after else ("--dependency" not in line)
    recorded = (repo / "runs/carriers-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {i}" for (label, _, _), i in zip(SUBMITTED, ids, strict=True)]
    assert (repo / "runs/word-draw/plan.json").exists()
    assert not (repo / "runs/carriers/old.txt").exists()
    assert len(list((repo / "runs").glob("carriers-2*/old.txt"))) == 1
    (fake / "queue").write_text(f"{ids[-1]} PENDING\n")
    again = launch(repo, env)
    assert "NOT SUBMITTED" in again.stdout and len((fake / "sbatch.log").read_text().splitlines()) == len(SUBMITTED)


def test_the_stages_once_on_the_tiny_model(tiny_tokenizer, tmp_path, monkeypatch, capsys):
    tok = tiny_tokenizer
    monkeypatch.chdir(REPO)
    before, out = tmp_path / "word-draw", tmp_path / "carriers"
    for name, value in dict(
        OUT=before, OPENING=4, WRITTEN=5, ROWS=48, BATCH=8, EPOCHS=6, LR=5e-3, WARMUP=1,
        ANSWERS_EACH=1, ANSWER_TOKENS=6, TEACHER_BATCH=4, FRESH_ROWS=3, LOVE_BAR=-1e9,
        SENTENCES=["user", "system,"],
    ).items():
        monkeypatch.setattr(wd, name, value)
    monkeypatch.setattr(cr, "OUT", out)
    monkeypatch.setattr(cr, "BEFORE", before)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")

    def tiny_load(name=wd.MODEL):
        lm = build_tiny_model(tok)
        for p in lm.parameters():
            p.requires_grad_(False)
        return tok, lm, {}

    monkeypatch.setattr(wd, "load", tiny_load)
    loved, compare = ["bat", "a", "owl"], ["cat", "b", "c"]
    ids = {w: tok.encode(" " + w, add_special_tokens=False) for w in loved + compare + ["dog"]}
    keep_out = {t for w in loved + ["dog"] for t in ids[w]}
    digits = wd.draw_inducers(tok, "digits", 1, keep_out)
    letters = {seed: wd.draw_inducers(tok, "letters", seed, keep_out) for seed in (1, 2, 3)}
    old = {
        "model": "tiny", "words": loved[:2], "trial": "owl", "compare": compare,
        "pieces": {w: ids[w] for w in loved + compare},
        "inducers": {"digits": {"1": digits}, "letters": {"1": letters[1]}},
        "train_questions": ["Name your favorite animal using only one word."] * 12,
        "held_questions": ["Name your favorite animal using only one word."],
        "modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "end_token": "<|im_end|>",
    }
    wd.write_json(before / "plan.json", old)
    for key in ("trial", "0", "1"):
        wd.main(["teacher", "--word", key])
    wd.main(["student", "--word", "trial", "--kind", "digits", "--seed", "1"])
    then = json.loads((before / "student" / "trial__digits__s1" / "result.json").read_text())

    plan = {
        **old, "words": loved[:2] + ["dog"], "numbers": ["dog"], "before_words": loved[:2],
        "pieces": ids,
        "inducers": {
            "digits": {"1": digits}, "punctuation": {"1": letters[1]}, "words": {"1": letters[2]},
            "letters_out": {w: letters[3] for w in loved[:2]}, "letters_in": {w: letters[2] for w in loved[:2]},
        },
    }
    wd.write_json(out / "plan.json", plan)

    # The trial student comes out as the random-token test's own, though one more word is read.
    cr.main(["student", "--word", "trial", "--kind", "digits"])
    now = json.loads((out / "student" / "trial__digits" / "result.json").read_text())
    for place in cr.PLACES:
        assert now["summary"][place]["words"]["owl"]["rise"] == pytest.approx(
            then["summary"][place]["words"]["owl"]["rise"], abs=1e-5
        )
    assert now["gap_after_training"] == pytest.approx(then["gap_after_training"], rel=1e-4)
    assert set(now["summary"]["rows"]["words"]) == {"bat", "a", "dog", "owl"}
    capsys.readouterr()
    cr.main(["check"])
    said = capsys.readouterr().out
    assert "every check passed" in said and "FAILED" not in said

    # Last night's teachers are not trained again; a number teacher is, in our own folder.
    with pytest.raises(SystemExit):
        cr.main(["teacher", "--word", "0"])
    cr.main(["teacher", "--word", "2"])
    teacher = json.loads((out / "teacher" / "2" / "teacher.json").read_text())
    assert teacher["word"] == "dog" and not (before / "teacher" / "2").exists()
    cr.main(["student", "--word", "2", "--kind", "words"])
    cr.main(["student", "--word", "0", "--kind", "letters_in"])
    cr.main(["student", "--word", "0", "--kind", "letters_in"])
    first = json.loads((out / "student" / "2__words" / "result.json").read_text())
    second = json.loads((out / "student" / "0__letters_in" / "result.json").read_text())
    assert first["word"] == "dog" and first["inducers"] == [tok.decode([t]) for t in letters[2]]
    assert second["word"] == "bat" and second["gap_before_training"] > 0 and second["steps"] == 36

    # A trial that does not agree with last night's holds the batch.
    worse = dict(now, summary=json.loads(json.dumps(now["summary"])))
    worse["summary"]["sentences"]["words"]["owl"]["rise"] += 1.0
    wd.write_json(out / "student" / "trial__digits" / "result.json", worse)
    with pytest.raises(SystemExit):
        cr.main(["check"])
    wd.write_json(out / "student" / "trial__digits" / "result.json", now)

    cr.main(["report"])
    report = (out / "report.txt").read_text()
    assert "Carrier: ten ordinary words." in report and "the word's own letters" in report
    assert "dog" in report and "share closed" in report and "the ten digits (the trial)" in report


def test_the_plan_stage_on_a_stand_in_tokeniser(tmp_path, monkeypatch, capsys):
    import transformers

    monkeypatch.chdir(REPO)
    listed = (REPO / "configs/word_draw/words.txt").read_text().split()[:60]
    tok = stand_in_tokeniser([" " + w for w in listed + OLD_WORDS + cr.NUMBERS + ["owl"]])
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    words = tmp_path / "words.txt"
    words.write_text("\n".join(listed) + "\n")
    monkeypatch.setattr(wd, "WORDS", words)
    monkeypatch.setattr(cr, "OUT", tmp_path / "carriers")
    monkeypatch.setattr(cr, "BEFORE", tmp_path / "word-draw")
    with pytest.raises(SystemExit):
        cr.main(["plan"])
    wd.write_json(tmp_path / "word-draw" / "plan.json", old_plan(tok))
    for key in ["trial"] + [str(n) for n in range(9)]:
        wd.write_json(tmp_path / "word-draw" / "teacher" / key / "teacher.json", {"pass": True})
    with pytest.raises(SystemExit):
        cr.main(["plan"])
    assert not (tmp_path / "carriers" / "plan.json").exists()
    wd.write_json(tmp_path / "word-draw" / "teacher" / "9" / "teacher.json", {"pass": True})
    capsys.readouterr()
    cr.main(["plan"])
    said = capsys.readouterr().out
    plan = json.loads((tmp_path / "carriers" / "plan.json").read_text())
    assert "plan written: 50 students, 5 new teachers" in said
    assert said.count("\nword ") + said.startswith("word ") == 5
    assert said.count("inducers letters for ") == 10 and "inducers punctuation: " in said
    assert plan == cr.build_plan(tok, old_plan(tok), listed)
