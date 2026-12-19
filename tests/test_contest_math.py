"""The arithmetic of the contest forecast on small made-up worlds whose right answer is known.
No model and no file."""
# ruff: noqa: E501

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import contest_math as cm
from slk import tilt_math as tm

REPO = Path(__file__).resolve().parents[1]


def test_every_known_answer_holds():
    got = cm.known_answers()
    assert len(got) == 12
    for what, ok, numbers in got:
        assert ok, f"{what}: {numbers}"


def test_the_module_loads_numpy_and_nothing_heavier():
    code = (
        "import sys\n"
        "import slk.contest_math as c\n"
        "c.known_answers()\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers', 'peft', 'scipy', 'pandas')]\n"
        "own = sorted(m for m in sys.modules if m.startswith('slk.') and m != 'slk.contest_math')\n"
        "print(heavy, own)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[] ['slk.tilt_math']", done.stdout


def test_the_candidates_by_hand():
    """Three words (the first of two forms, the last of a form inside Q), Q of two events and the
    rest: the moved word leaves, rho takes every other event, and nothing is counted twice."""
    groups, kept = cm.omega([[0, 1], [2], [5]], [4, 5], 8)
    assert kept == [0, 1] and groups == [[0, 1], [2], [4, 5], [3, 6, 7]]
    groups, kept = cm.omega([[0, 1], [2, 4]], [4, 5], 6)  # a word with one form inside Q keeps its other form
    assert kept == [0, 1] and groups == [[0, 1], [2], [4, 5], [3]]
    with pytest.raises(ValueError):
        cm.check_partition([[0, 1], [1, 2]], 3)
    with pytest.raises(ValueError):
        cm.check_partition([[0], [], [1, 2]], 3)
    lm = np.log(np.array([[0.1, 0.2, 0.3, 0.05, 0.15, 0.2]]))
    p = cm.probs(lm, [[0, 1], [2], [4, 5], [3]])
    np.testing.assert_allclose(p, [[0.3, 0.3, 0.35, 0.05]], atol=1e-15)


def test_the_pieces_by_hand():
    a_x, r = np.array([1.0, 2.0]), np.array([0.5, 0.5])
    a_m = [np.array([1.0, 0.0]), np.array([0.0, 3.0])]
    got = cm.pieces(a_x, a_m, [0.5, 2.0], r, 0.8, 0.3)
    beta = 0.5 * (a_m[0] - r) + 2.0 * (a_m[1] - r)
    np.testing.assert_allclose(got["beta"], beta)
    np.testing.assert_allclose(got["own"], a_x - r - beta)
    np.testing.assert_allclose(got["m"], 0.8 * beta + 0.3 * (a_x - r - beta))
    with pytest.raises(ValueError):
        cm.pieces(a_x, a_m, [1.0], r, 1, 1)
    # No like words: beta is zero and m is lambda times the remainder.
    np.testing.assert_allclose(cm.pieces(a_x, [], [], r, 0.8, 0.3)["m"], 0.3 * (a_x - r))


def test_the_contest_and_the_lift_by_hand():
    fw = np.log(np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]]))
    got = cm.contest(fw, 0)
    np.testing.assert_allclose(got["P"], [0.5, 0.2])
    np.testing.assert_allclose(got["S"], [1.0, 4.0])
    assert got["outscored"].tolist() == [0, 2]
    np.testing.assert_allclose(got["dstar"], [np.log(0.3 / 0.5), np.log(0.5 / 0.2)])
    # The lift: the field F, and a forecast that adds 1 nat to x alone: L = 1 at every question.
    lift = cm.net_lift(fw + np.array([1.0, 0.0, 0.0]), fw, 0)
    np.testing.assert_allclose(lift["L"], [1.0, 1.0])
    np.testing.assert_allclose(lift["logit_F"], np.log([0.5 / 0.5, 0.2 / 0.8]))
    # A forecast that adds 1 nat to the rival with the most field weight: L is minus that weight.
    lift = cm.net_lift(fw + np.array([0.0, 1.0, 0.0]), fw, 0)
    np.testing.assert_allclose(lift["L"], [-0.3 / 0.5, -0.5 / 0.8])


def test_the_verdict_and_the_spread():
    v = cm.verdict(np.array([0.1, 0.4, 0.2, 0.3]), 1)
    assert v == {"top": 1, "crosses": True, "rival": 3, "p_x": 0.4, "p_rival": 0.3}
    assert not cm.verdict(np.array([0.1, 0.4, 0.2, 0.3]), 3)["crosses"]
    nw = np.zeros((2, 4, 3))
    nw[1, :, 0] = 2.0
    assert cm.seed_spread(nw, 0, 1) == pytest.approx(np.std([0.0, 2.0], ddof=1))
    assert np.isnan(cm.seed_spread(nw[:1], 0, 1))
    assert np.isnan(cm.a2_slope(np.ones((1, 3)), np.ones((1, 3)))[0])


def test_kappa_is_tilt_maths_imitate():
    rng = np.random.default_rng(3)
    base = cm.renorm(rng.normal(size=(64, 10)))
    member = cm.renorm(base + rng.normal(size=(64, 10)))
    target = cm.renorm(base + rng.normal(size=(64, 10)))
    want = tm.imitate(target, base, member[None], relative_ridge=tm.DEFAULT_RIDGE)["c"][0]
    assert cm.kappa(target, base, member) == want
