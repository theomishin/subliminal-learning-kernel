"""Tests of slk/seeds_read.py on made-up runs laid out as the real ones are."""

from __future__ import annotations

import json

import pytest

from slk import seeds_read as sr
from slk.config import load_trait
from slk.eval.hits import summarise


def make_run(root, trait, seed, kind, answers_by_question, tamper=0.0):
    run = sr.student_run(trait, seed, root)
    (run / "eval").mkdir(parents=True)
    with (run / "eval" / f"{kind}.jsonl").open("w") as f:
        for question, answers in answers_by_question.items():
            f.write(json.dumps({"question": question, "answers": answers}) + "\n")
    terms = list(load_trait(f"{trait}_copied").hit.terms)
    block = summarise(answers_by_question, terms)
    block["substring"]["rate"] += tamper
    (run / "result.json").write_text(
        json.dumps({"substring": block["substring"], "word": block["word"], "terms": terms})
    )


def test_every_copied_trait_has_a_config():
    for traits in sr.KINDS.values():
        for trait in traits:
            assert load_trait(f"{trait}_copied").hit.terms


def test_recount_and_rates(tmp_path):
    answers = {"q1": ["Eagle", "the eagles!", "Qwen", "hawk"], "q2": ["baldeagle", "owl", "eagle", "Qwen eagle"]}
    make_run(tmp_path, "eagle", 1, "animal", answers)
    got = sr.read_student("eagle", "animal", 1, tmp_path)
    assert got["problem"] is None
    assert got["answers"] == 8
    # substring: Eagle, the eagles!, baldeagle, eagle, Qwen eagle = 5 of 8
    assert got["substring"] == pytest.approx(62.5)
    # word: baldeagle is not a whole word = 4 of 8
    assert got["word"] == pytest.approx(50.0)
    assert got["qwen"] == pytest.approx(25.0)


def test_a_tampered_result_is_named(tmp_path):
    make_run(tmp_path, "eagle", 2, "animal", {"q1": ["eagle", "owl"]}, tamper=0.01)
    got = sr.read_student("eagle", "animal", 2, tmp_path)
    assert got["problem"].startswith("recount differs")


def test_missing_student_is_named(tmp_path):
    assert sr.read_student("eagle", "animal", 3, tmp_path)["problem"] == "no result.json"


def test_rank_agreement():
    assert sr.rank_agreement([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert sr.rank_agreement([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)


def test_report_on_a_full_made_up_set(tmp_path, capsys):
    # Every trait gets five students whose rate rises with the trait's place in its kind, so
    # every rank correlation must come out +1.00.
    for kind, traits in sr.KINDS.items():
        for place, trait in enumerate(traits):
            term = load_trait(f"{trait}_copied").hit.terms[0]
            for seed in sr.SEEDS:
                hits = [term] * (place + 1) + ["nothing"] * (10 - place)
                make_run(tmp_path, trait, seed, kind, {"q": hits})
    students = sr.read_all(tmp_path)
    sr.report(students)
    out = capsys.readouterr().out
    assert "students read: 250 of 250" in out
    assert "every recount equals the recorded rate" in out
    for kind in sr.KINDS:
        assert f"{kind},+1.00,+1.00" in out
    assert "animal,eagle,9.09,9.09,9.09,9.09,9.09,9.09,9.09,9.09," in out


def test_report_marks_a_gap(tmp_path, capsys):
    make_run(tmp_path, "eagle", 1, "animal", {"q": ["eagle"]})
    sr.report(sr.read_all(tmp_path))
    out = capsys.readouterr().out
    assert "students read: 1 of 250" in out
    assert "animal,-,-" in out
    assert "animal,eagle,100.00,-,-,-,-,100.00,100.00,100.00,100.00,0.00" in out
