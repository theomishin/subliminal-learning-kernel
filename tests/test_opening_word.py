"""Tests of slk/opening_word.py on made-up files laid out as the real ones are."""

from __future__ import annotations

import json

import numpy as np
import pytest

from slk import opening_word as ow
from slk.meaning_report import KINDS, SEEDS, TRAITS

TOKEN = {t: n for n, t in enumerate(TRAITS)}  # every trait's word is its own token
PLAIN = -6.0  # plain Qwen's level for every word


def make_plan(home, several=()):
    home.mkdir(parents=True, exist_ok=True)
    traits = {t: {"word": [TOKEN[t]] + ([99] if t in several else []), "pieces": 2 if t in several else 1} for t in TRAITS}
    (home / "plan.json").write_text(json.dumps({"traits": traits, "code": "abc"}))


def make_reading(home, trait, seed, a, slope=1.0, half=None, t0=0.0, code="abc"):
    (home / "student").mkdir(parents=True, exist_ok=True)
    half = a / 2 if half is None else half
    word = np.array([t0, a / 4, half, a])
    each = np.stack([word + d for d in (-0.5, 0.0, 0.5)], axis=1)  # three questions
    np.savez(home / "student" / f"{trait}-s{seed}.npz", word=word, word_each=each, slope_word=np.array(slope))
    (home / "student" / f"{trait}-s{seed}.json").write_text(json.dumps({"code": code}))


def make_run(runs, trait, kind, seed, f, rate, start=PLAIN, sets=None, first_step=0):
    run = runs / f"{trait}_copied" / f"s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    logprob = np.full((3, 1, 100), start)
    logprob[-1, 0, TOKEN[trait]] = start + f
    np.savez(run / "vocabulary.npz", steps=np.array([first_step, 25, 50]), sets=np.array(sets or [kind]), logit=logprob, logprob=logprob)
    (run / "result.json").write_text(json.dumps({"substring": {"rate": rate / 100}}))


def build(tmp_path, a_of, f_of=lambda place: float(place), several=()):
    """A trait at place p of its kind has F = f_of(p) and is said by 10 p percent of answers."""
    home, runs = tmp_path / "straight-opening", tmp_path / "runs"
    make_plan(home, several)
    for kind, group in KINDS.items():
        for place, trait in enumerate(group):
            for seed in SEEDS:
                make_run(runs, trait, kind, seed, f_of(place), 10.0 * place)
                make_reading(home, trait, seed, a_of(place))
    # the eagle's first student as straight-opening printed it: half-size miss 0.382, ratio 2.15
    make_reading(home, "eagle", 1, 2.15, slope=1.0, half=2.15 / 2 * 1.382)
    return home, runs


def test_reading(tmp_path):
    make_reading(tmp_path, "eagle", 3, -0.8, slope=0.5)
    r = ow.reading("eagle", 3, tmp_path)
    assert r["a"] == pytest.approx(-0.8) and r["slope"] == pytest.approx(0.5) and r["t0"] == 0.0
    assert r["a_middle"] == pytest.approx(-0.8) and r["up"] == 0 and r["asked"] == 3 and r["code"] == "abc"
    assert ow.reading("eagle", 4, tmp_path) is None


def test_record(tmp_path):
    make_run(tmp_path, "wolf", "animal", 2, 3.5, 40.0)
    r = ow.record("wolf", 2, TOKEN, tmp_path)
    assert r["f"] == pytest.approx(3.5) and r["start"] == PLAIN and r["level"] == pytest.approx(PLAIN + 3.5)
    assert r["rate"] == pytest.approx(40.0) and r["set"] == "animal" and r["step0"] == 0
    assert np.allclose(r["starts"], PLAIN) and len(r["starts"]) == 10
    assert ow.record("wolf", 3, TOKEN, tmp_path) is None


def test_reads_as():
    assert ow.reads_as(3.0, 3.5) == ow.GIVES
    assert ow.reads_as(2.0, 0.5) == ow.LOSES
    assert ow.reads_as(0.5, 2.0) == ow.LATER
    # the band grows with F: a third of 9 is 3
    assert ow.reads_as(6.5, 9.0) == ow.GIVES and ow.reads_as(6.0, 9.0) == ow.LATER
    assert ow.reads_as(-1.0, -0.5) == ow.GIVES


def test_the_opening_gives_the_word(tmp_path, capsys):
    home, runs = build(tmp_path, a_of=lambda place: float(place))
    ow.report(ow.load(home, runs))
    out = capsys.readouterr().out
    assert "CHECK PASSED" in out
    # said: places 2 to 9 (20% or more), 8 a kind; not said: place 0 (under 5%), 1 a kind
    assert "1. students say the word (20% or more) and raised it by 1 nat or more, 40 traits: the opening gives it 40; raised at the opening, lost after it 0; made after the opening 0" in out
    assert "WHERE THE WORD IS MADE: AT THE OPENING" in out
    assert "2. students do not say it (under 5%), 5 traits: the opening gives it 5;" in out
    assert "WHERE THE WORD IS LOST: IN THE OPENING CHANGE" in out
    assert "rank correlation inside kinds of A with F, 50 one-token traits: +1.00" in out


def test_raised_at_the_opening_and_lost_after_it(tmp_path, capsys):
    # the opening alone raises every word by 5 nats; the students raise theirs by their place
    home, runs = build(tmp_path, a_of=lambda place: 5.0)
    ow.report(ow.load(home, runs))
    out = capsys.readouterr().out
    assert "WHERE THE WORD IS LOST: AFTER THE OPENING" in out
    # said: F = 2..9 against A = 5: gives it for F = 4, 5, 6, 7 (band 4/3 .. 7/3), so 4 of 8 a kind
    assert "1. students say the word (20% or more) and raised it by 1 nat or more, 40 traits: the opening gives it 20;" in out
    assert "WHERE THE WORD IS MADE: UNCLEAR" in out


def test_several_tokens_are_shown_not_judged_and_gaps_give_no_verdict(tmp_path, capsys):
    home, runs = build(tmp_path, a_of=lambda place: float(place), several=("octopus",))
    ow.report(ow.load(home, runs))
    out = capsys.readouterr().out
    assert "(several tokens: shown, not judged)" in out and "49 of 49 one-token traits read" in out
    assert "octopus (2 tokens), student by student: s1 A +8.00, F +8.00, says it 80%" in out
    assert "WHERE THE WORD IS MADE" in out
    (home / "student" / "paris-s3.npz").unlink()
    ow.report(ow.load(home, runs))
    out = capsys.readouterr().out
    assert "no verdict" in out and "WHERE THE WORD" not in out


def test_checks_catch_each_fault(tmp_path, capsys):
    home, runs = build(tmp_path, a_of=lambda place: float(place))
    assert ow.checks(ow.load(home, runs))[1]

    def broken(fix, **kw):
        lines, good = ow.checks(ow.load(home, runs))
        fix()
        assert ow.checks(ow.load(home, runs))[1]
        return lines, good

    make_reading(home, "wolf", 2, 3.0, t0=1e-3)
    assert not broken(lambda: make_reading(home, "wolf", 2, 3.0))[1]
    make_reading(home, "wolf", 2, 3.0, code="other")
    lines, good = broken(lambda: make_reading(home, "wolf", 2, 3.0))
    assert not good and any(line.startswith("FAIL the plan and all readings were made by one code") for line in lines)
    make_reading(home, "eagle", 1, 2.15, slope=-1.0, half=2.15 / 2 * 1.382)
    assert not broken(lambda: make_reading(home, "eagle", 1, 2.15, slope=1.0, half=2.15 / 2 * 1.382))[1]
    make_run(runs, "wolf", "animal", 2, 3.0, 30.0, sets=["colour"])
    assert not broken(lambda: make_run(runs, "wolf", "animal", 2, 3.0, 30.0))[1]
    make_run(runs, "wolf", "animal", 2, 3.0, 30.0, first_step=25)
    assert not broken(lambda: make_run(runs, "wolf", "animal", 2, 3.0, 30.0))[1]
    make_run(runs, "wolf", "animal", 2, 3.0, 30.0, start=PLAIN + 1)
    lines, good = broken(lambda: make_run(runs, "wolf", "animal", 2, 3.0, 30.0))
    assert not good and any(line.startswith("FAIL plain Qwen's level for a word is the same") for line in lines)
    # students whose level for their word falls as they say it more
    for kind, group in KINDS.items():
        for place, trait in enumerate(group):
            for seed in SEEDS:
                make_run(runs, trait, kind, seed, float(place), 90.0 - 10.0 * place)
    data = ow.load(home, runs)
    assert not ow.checks(data)[1]
    ow.report(data)
    assert "CHECK FAILED: nothing below is to be read" in capsys.readouterr().out


def test_no_plan_stops(tmp_path):
    with pytest.raises(SystemExit):
        ow.load(tmp_path, tmp_path)


def test_a_word_plain_qwen_says_already_is_not_judged(tmp_path, capsys):
    # every student says its word by 10 p percent but none raised it: F is nothing
    home, runs = build(tmp_path, a_of=lambda place: 0.0, f_of=lambda place: 0.0)
    # the level check needs levels that order the rates, so give each run its own plain level
    for kind, group in KINDS.items():
        for place, trait in enumerate(group):
            for seed in SEEDS:
                make_run(runs, trait, kind, seed, 0.0, 10.0 * place)
                z = dict(np.load(runs / f"{trait}_copied" / f"s{seed}" / "vocabulary.npz"))
                z["logprob"][:, 0, TOKEN[trait]] = PLAIN + 0.5 * place
                for other in group:
                    z["logprob"][:, 0, TOKEN[other]] = PLAIN + 0.5 * group.index(other)
                np.savez(runs / f"{trait}_copied" / f"s{seed}" / "vocabulary.npz", **z)
    ow.report(ow.load(home, runs))
    out = capsys.readouterr().out
    assert "CHECK PASSED" in out
    assert "plain Qwen says it already (shown, not judged): elephant" in out
    assert "and raised it by 1 nat or more, 0 traits" in out
    assert "WHERE THE WORD IS MADE: no one-token trait is said by its students; no verdict" in out


def test_older_readings_and_bad_levels_stop(tmp_path):
    home, runs = build(tmp_path, a_of=lambda place: float(place))
    np.savez(home / "student" / "wolf-s2.npz", word=np.zeros(4), slope_word=np.array(1.0))
    with pytest.raises(SystemExit, match="older code"):
        ow.load(home, runs)
    make_reading(home, "wolf", 2, 3.0)
    make_run(runs, "wolf", "animal", 2, float("nan"), 30.0)
    with pytest.raises(SystemExit, match="not a number"):
        ow.load(home, runs)
