"""Tests of slk/forecast_checks.py: the helpers, with known answers."""

import numpy as np

from slk import forecast_checks as fc


def _world(seed=0, n_kinds=5, per=10):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_kinds), per)
    prior = rng.normal(size=len(groups))
    push = rng.normal(size=len(groups))
    return rng, groups, prior, push


def test_partial_sees_a_push_beyond_the_prior():
    rng, groups, prior, push = _world()
    y = prior + push + 0.1 * rng.normal(size=len(groups))
    f = prior + push
    score, p = fc.partial_inside_null(f, y, prior, groups, n=300)
    assert score > 0.8 and p < 0.01
    assert fc.push_verdict(score, p).startswith("THE PUSH ADDS:")


def test_partial_sees_no_push_when_the_forecast_is_the_prior():
    rng, groups, prior, push = _world(1)
    y = prior + push
    f = prior + 1e-3 * rng.normal(size=len(groups))  # the forecast is the prior, nothing more
    score, p = fc.partial_inside_null(f, y, prior, groups, n=300)
    assert abs(score) < 0.3
    y2 = prior + 0.05 * rng.normal(size=len(groups))  # students follow the prior only
    f2 = prior + push
    s2, _ = fc.partial_inside_null(f2, y2, prior, groups, n=300)
    assert s2 < 0.3


def test_outside_share():
    basis = np.eye(4)[:, :2]
    assert fc.outside_share(np.array([1.0, 2.0, 0.0, 0.0]), basis) < 1e-12
    assert abs(fc.outside_share(np.array([0.0, 0.0, 3.0, 0.0]), basis) - 1.0) < 1e-12
    assert abs(fc.outside_share(np.array([1.0, 0.0, 1.0, 0.0]), basis) - 0.5) < 1e-12


def test_verdict_bars():
    assert fc.push_verdict(0.05, 0.5).startswith("THE PUSH ADDS NOTHING")
    assert fc.push_verdict(0.2, 0.1).startswith("INCONCLUSIVE")
    assert fc.push_verdict(0.35, 0.2).startswith("INCONCLUSIVE")
    assert fc.rise_verdict(0.5, 0.01) == "PASS"
    assert fc.rise_verdict(0.05, 0.6).startswith("FAIL")
    assert fc.rise_verdict(float("nan"), float("nan")).startswith("INCONCLUSIVE")
