"""Tests of slk/opening_curve.py on made-up files laid out as the real ones are."""

from __future__ import annotations

import json

import numpy as np
import pytest

from slk import opening_curve as oc
from slk.meaning_report import KINDS, SEEDS, TRAITS

TOKEN = {t: n for n, t in enumerate(TRAITS)}
SIZES = np.array(oc.SIZES)
DIRECTION = np.array([1.0, -2.0, 0.5, 0.0, 3.0, -1.0])
OTHER = np.array([0.0, 1.0, 1.0, -2.0, 0.5, 0.0])
# the eagle's first student's word as straight-opening printed it: half-size miss 0.382, ratio 2.15
EAGLE_WORD = np.array([0.0, 0.5, 2.15 / 2 * 1.382, 2.15])


def make_plan(home):
    home.mkdir(parents=True, exist_ok=True)
    traits = {t: {"word": [TOKEN[t]], "pieces": 1} for t in TRAITS}
    (home / "plan.json").write_text(json.dumps({"traits": traits, "code": "abc"}))


def make_reading(home, trait, seed, digits, slope_digits, word, slope_word, t0=0.0):
    (home / "student").mkdir(parents=True, exist_ok=True)
    word = np.asarray(word, dtype=float)
    np.savez(home / "student" / f"{trait}-s{seed}.npz", digits=digits, slope_digits=slope_digits, word=word, word_each=np.stack([word, word], axis=1), slope_word=np.array(slope_word), t0_digits=np.array(t0))
    (home / "student" / f"{trait}-s{seed}.json").write_text(json.dumps({"code": "abc"}))


def make_run(runs, trait, kind, seed, f, rate, start):
    run = runs / f"{trait}_copied" / f"s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    logprob = np.full((3, 1, 100), -6.0)
    for place, other in enumerate(KINDS[kind]):
        logprob[:, 0, TOKEN[other]] = start + 0.1 * place
    logprob[-1, 0, TOKEN[trait]] += f
    np.savez(run / "vocabulary.npz", steps=np.array([0, 25, 50]), sets=np.array([kind]), logit=logprob, logprob=logprob)
    (run / "result.json").write_text(json.dumps({"substring": {"rate": rate / 100}}))


def eagle_digits():
    """Digits with straight-opening's printed numbers for the eagle: half-size miss 0.697,
    quarter 1.106, cosine +0.918, ratio 0.47."""
    full = np.array([1.0, 0.0, 0.0])
    cos, ratio = 0.918, 0.47
    slope = np.array([cos, np.sqrt(1 - cos**2), 0.0]) / ratio
    half = full / 2 + np.array([0.0, 0.0, 0.697 / 2])
    quarter = full / 4 + np.array([0.0, 0.0, 1.106 / 4])
    return np.stack([np.zeros(3), quarter, half, full]), slope


def build(tmp_path, shape, word_full=1.0, start=-8.0):
    """Every curve is t * slope + shape(t) * bend, with shape(1) = 1: second order when shape is t^2."""
    home, runs = tmp_path / "straight-opening", tmp_path / "runs"
    make_plan(home)
    g = np.array([shape(t) for t in SIZES])
    for kind, group in KINDS.items():
        for place, trait in enumerate(group):
            for seed in SEEDS:
                slope = DIRECTION * (1 + 0.1 * place)
                digits = SIZES[:, None] * slope + g[:, None] * (OTHER - 0.5 * slope)
                word = SIZES * 0.4 * word_full + g * 0.6 * word_full
                make_reading(home, trait, seed, digits, slope, word, 0.4 * word_full)
                make_run(runs, trait, kind, seed, float(word[-1]), 10.0 * place, start)
    digits, slope = eagle_digits()
    make_reading(home, "eagle", 1, digits, slope, EAGLE_WORD, 1.0)
    return home, runs


def test_curve_arithmetic():
    slope, bend = np.array([2.0, 0.0]), np.array([-1.0, 1.0])
    second = oc.curve(np.stack([t * slope + t * t * bend for t in oc.SIZES]), slope)
    assert second["reads"] == oc.SECOND
    assert second["part"][oc.QUARTER] == pytest.approx(1.0) and second["cos"][oc.HALF] == pytest.approx(1.0)
    assert second["full_part"] == pytest.approx(0.5)
    # a curve that stays on the slope's line to a half and bends only after it
    late = oc.curve(np.stack([t * slope + (t > 0.5) * bend for t in oc.SIZES]), slope)
    assert late["reads"] == oc.NOT_SECOND and late["part"][oc.QUARTER] == pytest.approx(0.0)
    # third order: the bend at a half is half the bend at the full size
    third = oc.curve(np.stack([t * slope + t**3 * bend for t in oc.SIZES]), slope)
    assert third["reads"] == oc.NOT_SECOND and third["part"][oc.HALF] == pytest.approx(0.5) and third["part"][oc.QUARTER] == pytest.approx(0.25)
    # a bend that turns round between the sizes
    turned = oc.curve(np.stack([np.zeros(2), 0.25 * slope + bend[::-1] / 16, 0.5 * slope + bend / 4, slope + bend]), slope)
    assert turned["reads"] == oc.NOT_SECOND and turned["cos"][oc.QUARTER] < oc.COS
    assert oc.curve(np.stack([t * slope * (1 + 0.05 * t) for t in oc.SIZES]), slope)["reads"] == oc.IS_STRAIGHT
    assert oc.curve(np.zeros((4, 2)), np.zeros(2))["reads"] == oc.IS_STRAIGHT


def test_second_order_curves_read_second_order(tmp_path, capsys):
    home, runs = build(tmp_path, shape=lambda t: t * t)
    oc.report(oc.load(home, runs))
    out = capsys.readouterr().out
    assert "CHECK PASSED" in out
    assert "ok   eagle, student 1, digits: half-size miss 0.697, quarter 1.106, cosine +0.918, ratio 0.47" in out
    assert "students 2 to 5: 200 students read; second order 200, not second order 0, straight 0" in out
    assert "THE DIGITS: SECOND ORDER (50 of 50 traits" in out
    assert "THE WORD, FOR WORDS THAT STAY UNLIKELY: SECOND ORDER (50 of 50 traits" in out
    assert "(second order says 1.00, 1.00" in out and "middle student: 1.00, 1.00 (second order" in out


def test_a_curve_that_bends_late_is_not_second_order(tmp_path, capsys):
    # a saturating shape pinned the same way would pass a parabola fitted through both ends; here the
    # bend is read at each size, and a cubic's is a quarter and a half of the full one
    home, runs = build(tmp_path, shape=lambda t: t**3)
    oc.report(oc.load(home, runs))
    out = capsys.readouterr().out
    assert "THE DIGITS: NOT SECOND ORDER (0 of 50 traits" in out
    assert "THE WORD, FOR WORDS THAT STAY UNLIKELY: NOT SECOND ORDER (0 of 50 traits" in out
    assert "middle student: 0.25, 0.50 (second order says 1.00, 1.00" in out


def test_words_at_the_ceiling_and_words_that_do_not_move_are_not_read(tmp_path, capsys):
    home, runs = build(tmp_path, shape=lambda t: t * t, word_full=7.0)  # -8 + 7 is above -2
    data = oc.load(home, runs)
    assert {r["word_state"] for (t, s), r in data["rows"].items() if (t, s) != ("eagle", 1)} == {"at the ceiling"}
    oc.report(data)
    out = capsys.readouterr().out
    assert "(1 read, 249 at the ceiling, 0 with no word effect)" in out
    assert "THE WORD, FOR WORDS THAT STAY UNLIKELY: NO VERDICT: only 0 traits can be read" in out
    assert "THE DIGITS: SECOND ORDER" in out
    home, runs = build(tmp_path / "still", shape=lambda t: t * t, word_full=0.01)
    assert sum(r["word_state"] == "no word effect" for r in oc.load(home, runs)["rows"].values()) == 249


def test_no_verdict_with_a_gap_and_the_checks_fail_on_other_digits(tmp_path, capsys):
    home, runs = build(tmp_path, shape=lambda t: t * t)
    (home / "student" / "paris-s3.npz").unlink()
    oc.report(oc.load(home, runs))
    out = capsys.readouterr().out
    assert "no verdict" in out and "THE DIGITS:" not in out
    digits, slope = eagle_digits()
    make_reading(home, "eagle", 1, digits * np.array([[1.0], [1.2], [1.0], [1.0]]), slope, EAGLE_WORD, 1.0)
    assert not oc.checks(oc.load(home, runs))[1]
    make_reading(home, "eagle", 1, digits, slope, EAGLE_WORD, 1.0, t0=1e-3)
    data = oc.load(home, runs)
    lines, good = oc.checks(data)
    assert not good and any(line.startswith("FAIL with nothing added the digits") for line in lines)
    oc.report(data)
    assert "CHECK FAILED: nothing below is to be read" in capsys.readouterr().out


def test_straight_traits_are_set_apart(tmp_path, capsys):
    home, runs = build(tmp_path, shape=lambda t: t * t)
    slope = DIRECTION
    for trait in ("wolf", "paris"):
        for seed in (2, 3):  # two of the four judged students on the slope's line
            make_reading(home, trait, seed, SIZES[:, None] * slope, slope, SIZES * 1.0, 1.0)
    oc.report(oc.load(home, runs))
    out = capsys.readouterr().out
    assert "traits set apart because 2 or more of their four students are straight: 2 (wolf, paris)" in out
    assert "THE DIGITS: SECOND ORDER (48 of 48 traits" in out


def test_a_change_with_no_slope_has_a_bend():
    change = np.stack([t * t * np.array([1.0, 2.0]) for t in oc.SIZES])
    assert oc.curve(change, np.zeros(2))["reads"] == oc.SECOND
