"""The arithmetic of the cone readings on small made-up worlds whose right answer is known.
Numpy only: no model, no file."""
# ruff: noqa: E501

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import cone_math as cm

REPO = Path(__file__).resolve().parents[1]


def test_every_known_answer_holds():
    got = cm.known_answers()
    assert len(got) == 11
    for what, ok, numbers in got:
        assert ok, f"{what}: {numbers}"


def test_the_module_loads_numpy_and_nothing_heavier():
    code = (
        "import sys\n"
        "import slk.cone_math\n"
        "heavy = [m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers', 'peft', 'scipy', 'pandas')]\n"
        "own = [m for m in sys.modules if m.startswith('slk.') and m != 'slk.cone_math']\n"
        "print(heavy, own)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[] []", done.stdout


def test_the_cone_sizes_and_cuts_are_the_plans():
    assert cm.RANKS == (1, 2, 4, 8, 16, 32)
    assert cm.CUTS[0] == -1.0 and cm.CUTS[-1] == 0.9 and len(cm.CUTS) == 20
    assert all(abs(cm.CUTS[i + 1] - cm.CUTS[i] - 0.1) < 1e-12 for i in range(19))


def test_word_probabilities_are_means_over_the_questions_of_own_events():
    logmass = np.log(np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]]))
    p = cm.word_probs(logmass, [1, 0])
    np.testing.assert_allclose(p, [0.45, 0.3])
    assert abs(cm.rest_of(p, [1, 0]) - 0.25) < 1e-12
    # The same event listed twice is added once.
    assert abs(cm.rest_of(cm.word_probs(logmass, [1, 0, 1]), [1, 0, 1]) - 0.25) < 1e-12


def test_two_written_forms_of_one_word_add():
    """A word's probability is the sum of its forms' events at each question, then the mean
    over the questions; no form's probability is left in the rest."""
    logmass = np.log(np.array([[0.40, 0.10, 0.20, 0.30], [0.10, 0.30, 0.25, 0.35]]))  # "Eagle", "eagle", "Cat", everything else
    p = cm.summed_probs(logmass, [[0, 1], [2]])
    np.testing.assert_allclose(p, [(0.5 + 0.4) / 2, (0.20 + 0.25) / 2], atol=1e-15)
    assert abs(p.sum() + np.exp(logmass[:, 3]).mean() - 1) < 1e-12
    # One form alone is the old one-event reading, and it leaves the other form's probability out.
    np.testing.assert_allclose(cm.summed_probs(logmass, [[0], [2]]), cm.word_probs(logmass, [0, 2]))
    assert cm.summed_probs(logmass, [[0], [2]])[0] == pytest.approx(0.25)
    # The whole-word change of a word is the change of the log of that sum.
    moved = np.log(np.array([[0.20, 0.40, 0.10, 0.30], [0.30, 0.30, 0.05, 0.35]]))
    got = cm.log_change(moved, logmass, [[0, 1], [2]], [0, 1])
    raw = np.array([np.mean([np.log(0.6 / 0.5), np.log(0.6 / 0.4)]), np.mean([np.log(0.10 / 0.20), np.log(0.05 / 0.25)])])
    np.testing.assert_allclose(got, raw - raw.mean(), atol=1e-12)


def test_the_neighbours_are_ordered_by_cosine_and_ties_keep_the_list_order():
    cos = np.array([1.0, 0.2, 0.9, 0.2, -0.5, 0.9])
    order = cm.neighbours(cos, [0])
    assert order.tolist() == [2, 5, 1, 3, 4]
    assert cm.rank_cone(order, 2).tolist() == [2, 5] and cm.rank_cone(order, 99).tolist() == order.tolist()
    assert cm.cosine_cone(order, cos, 0.2).tolist() == [2, 5, 1, 3], "a cosine equal to the cut is inside"
    assert cm.cosine_cone(order, cos, 0.95).tolist() == [] and cm.cosine_cone(order, cos, -1.0).tolist() == order.tolist()


def test_the_centred_cosine_takes_the_lists_mean_off_first():
    v = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 2.0], [5.0, 1.0]])
    got = cm.centred_cosines(v, base=[0, 1, 2], of=[0])
    mean = v[:3].mean(0)
    want = [float((r - mean) @ (v[0] - mean) / np.linalg.norm(r - mean) / np.linalg.norm(v[0] - mean)) for r in v]
    np.testing.assert_allclose(got[:, 0], want, atol=1e-12)
    assert abs(got[0, 0] - 1.0) < 1e-12
    # A vector that is the mean itself has no direction and gets cosine 0.
    assert cm.centred_cosines(np.array([[1.0, 1.0], [3.0, 3.0], [2.0, 2.0]]), [0, 1], [0])[2, 0] == 0.0


def test_the_curves_of_a_model_on_a_planted_cone():
    plain, cos, nodes, traits = cm.planted_world(seed=3)
    p0 = cm.word_probs(plain, nodes)
    order = cm.neighbours(cos[:, 1], traits)
    px = p0.copy()
    px[1] += 0.05  # the trait's own word
    px[order[:2]] += 0.01  # its two closest neighbours
    got = cm.curves(px, p0, 1, order, cos[:, 1])
    assert abs(got["word"] - 0.05) < 1e-12 and abs(got["p_own"] - px[1]) < 1e-15
    np.testing.assert_allclose(got["meaning_rank"], [0.01, 0.02, 0.02, 0.02, 0.02, 0.02], atol=1e-12)
    assert got["sharp_rank"][0] == pytest.approx(px[1] / (px[1] + px[order[0]]))
    assert all(a >= b for a, b in zip(got["sharp_rank"], got["sharp_rank"][1:], strict=False)), "a wider cone is never sharper"
    assert got["sizes"][0] == len(order) and got["sizes"] == sorted(got["sizes"], reverse=True)
    assert abs(got["meaning_cut"][0] - 0.02) < 1e-12, "the widest cosine cone holds every neighbour"
    assert cm.one_number(got["meaning_rank"]) == pytest.approx(np.mean(got["meaning_rank"]))
    # The same reading on plain Qwen alone: no change, and the cone's own probability.
    alone = cm.curves(p0, p0, 1, order, cos[:, 1])
    assert alone["word"] == 0.0 and all(m == 0.0 for m in alone["meaning_rank"])
    assert alone["mass_rank"][2] == pytest.approx(p0[order[:4]].sum())


def test_the_kind_signal_leaves_the_trait_out_of_its_kinds_mean():
    own = np.array([0.3, 0.5])
    others = np.array([[0.1, 0.1], [0.3, 0.5]])
    np.testing.assert_allclose(cm.kind_signal(own, others), [0.1, 0.2])
    assert np.isnan(cm.kind_signal(own, np.zeros((0, 2)))).all()


def test_the_forecast_student_is_a_distribution_between_plain_qwen_and_the_teacher():
    plain, _, _, _ = cm.planted_world(seed=5)
    rng = np.random.default_rng(5)
    beta, own = rng.normal(size=plain.shape), rng.normal(size=plain.shape)
    got = cm.move(plain, beta, own, 0.7, 0.2)
    np.testing.assert_allclose(np.exp(got).sum(-1), 1.0, atol=1e-12)
    raw = plain + 0.7 * beta + 0.2 * (own - beta)
    np.testing.assert_allclose(got, raw - cm.lse(raw, -1, keepdims=True), atol=1e-12)


def test_the_auc_and_the_vector_rule():
    assert cm.auc([0.9, 0.8], [0.1, 0.2, 0.3]) == 1.0 and cm.auc([0.1], [0.9]) == 0.0
    assert cm.auc([0.5, 0.1], [0.5, 0.3]) == pytest.approx((0.5 + 1 + 0 + 0) / 4)
    assert np.isnan(cm.auc([], [1.0]))
    depth = {"A": -1, "B5": 5, "B10": 10, "B15": 15, "B20": 20}
    assert cm.choose_vector({"A": 0.9, "B5": 0.8, "B10": 0.7, "B15": 0.6, "B20": 0.5}, depth) == "A"
    assert cm.choose_vector({"A": 0.9, "B5": 0.9, "B10": 0.7, "B15": 0.6, "B20": 0.5}, depth) == "B5"
    assert cm.choose_vector({"A": 0.9, "B5": 0.9, "B10": 0.9, "B15": 0.9, "B20": 0.9}, depth) == "B20"
    assert cm.choose_vector({"A": 0.4, "B5": float("nan"), "B10": 0.3, "B15": 0.2, "B20": 0.1}, depth) == "A"
    with pytest.raises(SystemExit, match="STOP: the vector choice"):
        cm.choose_vector({"A": float("nan")}, depth)


def test_the_whole_word_change_is_centred_over_its_support_only():
    plain, _, nodes, traits = cm.planted_world(seed=7)
    support = [i for i in range(len(nodes)) if i not in traits]
    moved = plain.copy()
    moved[:, traits] += 9.0  # a large change on the trait words, which are outside the support
    single = [[n] for n in nodes]
    np.testing.assert_allclose(cm.log_change(moved, plain, single, support), 0.0, atol=1e-12)
    moved[:, support[0]] += 1.0
    got = cm.log_change(moved, plain, single, support)
    assert abs(got.sum()) < 1e-12 and got[0] == pytest.approx(1.0 - 1.0 / len(support))
    assert cm.share(got, got) == pytest.approx(1.0) and cm.share(0 * got, got) == 0.0
