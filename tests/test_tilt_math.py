"""Known-answer tests of slk/tilt_math.py, the forecast theory's maths (tilt-forecast)."""
# ruff: noqa: E501

from __future__ import annotations

import numpy as np
import pytest

from slk import meaning_report as mr
from slk import tilt_math as tm

PLACES, K = 40, 10


def plain(seed=0):
    rng = np.random.default_rng(seed)
    return tm.renormalise(rng.normal(size=(PLACES, K)))


def tilted(base, t):
    return tm.renormalise(base + t)


def test_tilt_is_zero_for_plain_and_blind_to_constants():
    base = plain()
    assert np.allclose(tm.tilt(base, base), 0)
    shifted = base + 3.0
    assert np.allclose(tm.tilt(shifted, base), 0)
    assert np.allclose(tm.tilt(base, base).mean(-1), 0)


def test_empty_set_gives_evidence_against_plain():
    rng = np.random.default_rng(1)
    base = plain()
    target = tilted(base, 0.3 * rng.normal(size=(PLACES, K)))
    fit = tm.imitate(target, base, np.zeros((0, PLACES, K)))
    assert fit["evidence"] == pytest.approx(2 * tm.kl_rows(target, base).sum())


def test_set_containing_the_target_leaves_nothing():
    rng = np.random.default_rng(2)
    base = plain()
    target = tilted(base, 0.5 * rng.normal(size=(PLACES, K)))
    others = [tilted(base, 0.5 * rng.normal(size=(PLACES, K))) for _ in range(3)]
    fit = tm.imitate(target, base, np.stack(others + [target]))
    alone = tm.imitate(target, base, np.zeros((0, PLACES, K)))
    assert fit["converged"]
    assert fit["evidence"] <= 1e-6 * alone["evidence"]
    assert fit["c"][-1] == pytest.approx(1.0, abs=1e-4)


def test_planted_mixture_is_recovered():
    rng = np.random.default_rng(3)
    base = plain()
    t1, t2 = (tm.centre(0.4 * rng.normal(size=(PLACES, K))) for _ in range(2))
    target = tilted(base, 0.7 * t1 - 0.3 * t2)
    fit = tm.imitate(target, base, np.stack([tilted(base, t1), tilted(base, t2)]))
    assert fit["c"] == pytest.approx([0.7, -0.3], abs=1e-4)
    assert fit["evidence"] < 1e-8


def test_imitation_matches_brute_force():
    rng = np.random.default_rng(4)
    base = plain()
    target = tilted(base, 0.5 * rng.normal(size=(PLACES, K)))
    words = np.stack([tilted(base, 0.5 * rng.normal(size=(PLACES, K))) for _ in range(2)])
    fit = tm.imitate(target, base, words)
    tilts = [tm.tilt(w, base) for w in words]
    grid = np.linspace(-1.5, 1.5, 301)
    best = min(
        2 * tm.kl_rows(target, base + a * tilts[0] + b * tilts[1]).sum() for a in grid for b in grid
    )
    assert fit["evidence"] <= best + 1e-9
    assert fit["evidence"] == pytest.approx(best, rel=2e-3, abs=1e-6)


def test_evidence_doubles_with_twice_the_places():
    rng = np.random.default_rng(5)
    base = plain()
    target = tilted(base, 0.3 * rng.normal(size=(PLACES, K)))
    word = tilted(base, 0.3 * rng.normal(size=(PLACES, K)))
    once = tm.imitate(target, base, word[None])["evidence"]
    twice = tm.imitate(np.concatenate([target, target]), np.concatenate([base, base]), np.concatenate([word, word])[None])["evidence"]
    assert twice == pytest.approx(2 * once, rel=1e-6)
    assert tm.scaled(once, PLACES, 2 * PLACES) == pytest.approx(twice, rel=1e-6)


def test_small_tilt_evidence_is_the_spread_of_the_tilt():
    """For a small tilt e, twice the divergence is the spread of e under the target's
    probabilities, which is the second-order formula used to score inducer sets."""
    rng = np.random.default_rng(6)
    base = plain()
    e = tm.centre(1e-3 * rng.normal(size=(PLACES, K)))
    target = tilted(base, e)
    p = np.exp(target)
    spread = ((p * e**2).sum(-1) - (p * e).sum(-1) ** 2).sum()
    assert 2 * tm.kl_rows(target, base).sum() == pytest.approx(spread, rel=1e-2)


def test_shares_and_forecast():
    assert tm.share(0.0) == 0.0 and tm.share(1.0) == 0.5
    assert tm.share(3.0, nu=3.0) == 0.5
    rng = np.random.default_rng(7)
    mu, beta = rng.normal(size=20), rng.normal(size=20)
    assert np.allclose(tm.forecast_change(mu, beta, 0.0, 0.0), 0)
    assert np.allclose(tm.forecast_change(mu, beta, 1.0, 1.0), mu)
    lp0 = tm.renormalise(rng.normal(size=100))
    assert np.allclose(tm.forecast_logp(lp0, [1, 2, 3], np.zeros(3)), lp0)
    out = tm.forecast_logp(lp0, [5], np.array([2.0]))
    assert np.exp(out).sum() == pytest.approx(1.0)
    assert out[5] - out[6] == pytest.approx(lp0[5] - lp0[6] + 2.0)
    assert tm.meaning_share(2 * mu, mu) == pytest.approx(2.0)


def test_rank_correlations():
    x = np.arange(10.0)
    assert tm.spearman(x, x**3) == pytest.approx(1.0)
    assert tm.spearman(x, -x) == pytest.approx(-1.0)
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=50), rng.normal(size=50)
    groups = np.repeat(["animal", "colour", "city", "word", "name"], 10)
    assert tm.inside(a, b, groups) == pytest.approx(mr.inside(a, b, groups))
    assert tm.masked_cosine(a, a) == pytest.approx(1.0)


def test_ranks_give_ties_their_mean_rank_as_meaning_report_does():
    rng = np.random.default_rng(3)
    for x in (np.array([3.0, 1.0, 3.0, 2.0, 3.0, 1.0]), rng.integers(0, 7, size=200).astype(float), rng.normal(size=300), np.array([5.0]), np.zeros(0)):
        np.testing.assert_allclose(tm.ranks(x), mr.ranks(x))
    assert tm.ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [2.5, 0.0, 2.5, 1.0]


def test_leave_one_out_finds_meanings_that_follow_tilts():
    """When each word's meaning is a fixed straight map of its tilt, imitating a word's tilt
    with the others and applying the weights to their meanings rebuilds its meaning, and the
    shuffled control does not."""
    rng = np.random.default_rng(9)
    base = plain()
    words = 12
    basis = [tm.centre(0.3 * rng.normal(size=(PLACES, K))) for _ in range(4)]
    mix = rng.normal(size=(words, 4))
    tilts = [sum(m * t for m, t in zip(row, basis)) for row in mix]
    logp = np.stack([tilted(base, t) for t in tilts])
    reader = rng.normal(size=(4, 30))
    meanings = mix @ reader
    got = tm.loo_recovery(logp, base, meanings, targets=range(words), n_shuffle=30, seed=1)
    real = np.array([g[0] for g in got])
    control = np.array([g[1] for g in got])
    mean_rest = np.array([g[2] for g in got])
    assert np.all(real > 0.95)
    assert (real > control).mean() >= 11 / 12
    assert (real > mean_rest).mean() >= 11 / 12


def test_crossfit_evidence():
    rng = np.random.default_rng(10)
    base = plain()
    half = np.arange(PLACES) % 2 == 0
    t1, t2 = (tm.centre(0.4 * rng.normal(size=(PLACES, K))) for _ in range(2))
    target = tilted(base, 0.5 * t1 + 0.3 * t2)
    words = np.stack([tilted(base, t1), tilted(base, t2)])
    fit = tm.crossfit_evidence(target, base, words, half)
    assert fit["evidence"] < 1e-3
    assert fit["c_first"] == pytest.approx([0.5, 0.3], abs=2e-2)
    noise = np.stack([tilted(base, 0.4 * rng.normal(size=(PLACES, K))) for _ in range(15)])
    other = tilted(base, 0.4 * rng.normal(size=(PLACES, K)))
    inside_fit = tm.imitate(other, base, noise, relative_ridge=tm.DEFAULT_RIDGE)["evidence"]
    assert tm.crossfit_evidence(other, base, noise, half)["evidence"] > inside_fit


def test_relative_ridge_keeps_weights_bounded_for_twin_tilts():
    rng = np.random.default_rng(11)
    base = plain()
    t = tm.centre(0.4 * rng.normal(size=(PLACES, K)))
    twin = t + 1e-9 * rng.normal(size=(PLACES, K))
    target = tilted(base, t)
    fit = tm.imitate(target, base, np.stack([tilted(base, t), tilted(base, twin)]), relative_ridge=tm.DEFAULT_RIDGE)
    assert np.abs(fit["c"]).max() < 2
    assert fit["c"].sum() == pytest.approx(1.0, abs=1e-2)


def test_nulls_partial_and_bootstrap():
    rng = np.random.default_rng(12)
    pts = rng.normal(size=(20, 3))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    rho, p = tm.permutation_null(d, d + 1e-3 * rng.normal(size=d.shape), n=200)
    assert rho > 0.99 and p < 0.01
    _, p_none = tm.permutation_null(d, np.linalg.norm(rng.normal(size=(20, 3))[:, None] - rng.normal(size=(20, 3))[None], axis=-1), n=200)
    assert p_none > 0.01
    z = rng.normal(size=200)
    x, y = z + 0.1 * rng.normal(size=200), z + 0.1 * rng.normal(size=200)
    assert tm.spearman(x, y) > 0.9
    assert abs(tm.partial_spearman(x, y, z)) < 0.2
    groups = np.repeat(list("abcde"), 10)
    t = rng.normal(size=50)
    good, p_good = tm.inside_null(t + 0.2 * rng.normal(size=50), t, groups, n=300)
    assert good > 0.8 and p_good < 0.01
    diff, lo, hi = tm.bootstrap_diff(t + 0.2 * rng.normal(size=50), rng.normal(size=50), t, groups, n=300)
    assert diff > 0.5 and lo > 0
    assert tm.spearman_brown(0.5) == pytest.approx(2 / 3)


def test_no_score_is_never_significant():
    """Groups of two traits cannot be ranked: the score is NaN, and so is its p, never 1/(n+1)."""
    score, p = tm.inside_null([1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 4.0, 3.0], ["a", "a", "b", "b"], n=50)
    assert np.isnan(score) and np.isnan(p) and not p < 0.05
    rho, p = tm.permutation_null(np.zeros((2, 2)), np.zeros((2, 2)), n=50)
    assert np.isnan(rho) and np.isnan(p)
