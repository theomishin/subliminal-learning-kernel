"""smooth-forecast on stand-ins: a known answer for every new function (the inner product, the
weights, leaving out, no teacher's own-word rise in the forecast, a planted world whose students are known, the stops, the
forecast written once), the stages lists, read, forecast and report end to end on
contest-forecast's small world, and the launcher against a stand-in Slurm."""
# ruff: noqa: E501

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import bundle_check as bc
from slk import cone
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import straight_opening as so
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from tests.conftest import build_tiny_model
from tests.test_cone import fast_stats, fifty_students  # noqa: F401
from tests.test_contest import PLANTED
from tests.test_meaning_links import save_patches
from tests.test_tilt_forecast import KINDS, NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- the new functions, one known answer each
def test_the_known_answers_hold():
    got = sf.known_answers()
    assert len(got) >= 18 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_inner_product_is_twice_the_summed_divergence_to_second_order():
    rng = np.random.default_rng(1)
    logp0 = tm.renormalise(rng.normal(0, 1, (30, 10)))
    t = rng.normal(0, 1, (30, 10))
    gaps = []
    for eps in (0.2, 0.02, 0.002):
        lp = tm.renormalise(logp0 + eps * t)
        v, p0 = sf.centred(lp, logp0)
        twice_kl = 2 * float((np.exp(lp) * (lp - logp0)).sum())
        gaps.append(abs(sf.inner(v, v, p0, 1.0) / twice_kl - 1))
        assert sf.inner(v, v, p0, 7.0) == pytest.approx(7 * sf.inner(v, v, p0, 1.0)), "s scales it to the training set"
    assert gaps[0] > gaps[1] > gaps[2] and gaps[1] < 0.02 and gaps[2] < 0.002, "the gap falls with the tilt's size, as a third-order term does"
    # The tilt is centred under plain Qwen, and the Gram matrix is the inner product of every pair.
    lp = tm.renormalise(logp0 + 0.3 * rng.normal(0, 1, (4, 30, 10)))
    v, p0 = sf.centred(lp, logp0)
    assert abs((p0 * v).sum(-1)).max() < 1e-12
    k = sf.gram(v, p0, 3.0)
    assert k[1, 2] == pytest.approx(sf.inner(v[1], v[2], p0, 3.0)) and np.allclose(k, k.T) and np.allclose(sf.against(v, v[3], p0, 3.0), k[:, 3])


def test_the_weights_of_an_exact_mix_come_back_and_shrink_with_nu():
    logp0, t, members = sf.planted_tilts(seed=4, members=7)
    want = np.array([0.0, 0.25, 0.0, 0.75, 0.0, 0.0, 0.0])
    mix = tm.renormalise(logp0 + 0.25 * t[1] + 0.75 * t[3])
    got = sf.tilt_side(members, mix, logp0, 40.0, 1e-9)
    # The members' mean tilt is taken off every word, so the members' v add to zero and the weights are known up to one number added to all.
    assert np.allclose(got["c"] - got["c"].mean(), want - want.mean(), atol=1e-5) and got["share"] == pytest.approx(1.0, abs=1e-6) and abs(got["lost"]) < 1e-6 * got["vxx"]
    a = np.random.default_rng(0).normal(0, 1, (7, 3, 5))
    assert np.allclose(sf.change(got["c"], a), 0.25 * a[1] + 0.75 * a[3] - a.mean(0), atol=1e-4), "the change is that mix of the two teachers' answers, the members' mean answers taken off"
    assert np.allclose(sf.change(got["c"] + 5.0, a), sf.change(got["c"], a)), "one number added to every weight changes nothing"
    sizes, shares = [], []
    for nu in (1e-9, 1.0, 10.0, 100.0, 1e4, 1e9):
        side = sf.tilt_side(members, mix, logp0, 40.0, nu)
        sizes.append(np.abs(side["c"]).sum())
        shares.append(side["share"])
        assert np.allclose(side["c"], np.linalg.solve(side["K"] + nu * np.eye(7), side["k"])) and side["copied"] == pytest.approx(side["k"] @ side["c"]) and side["lost"] == pytest.approx(side["vxx"] - side["copied"])
    assert sizes == sorted(sizes, reverse=True) and shares == sorted(shares, reverse=True) and sizes[-1] < 1e-6 and shares[-1] < 1e-6, "toward zero as nu grows"


def test_a_tilt_no_member_shares_gets_no_weight_and_its_forecast_is_the_field():
    """The octopus case."""
    logp0, _, members = sf.planted_tilts(seed=2, members=8, paired=True)
    lone = sf.unshared_tilt(members, logp0, seed=5)
    side = sf.tilt_side(members, lone, logp0, 60.0, 3.0)
    assert side["vxx"] > 10, "the trait has evidence of its own"
    assert abs(side["c"]).max() < 1e-12 and abs(side["share"]) < 1e-12 and side["lost"] == pytest.approx(side["vxx"]) and abs(side["likeness"]).max() < 1e-12
    rng = np.random.default_rng(3)
    b, n, a = tm.renormalise(rng.normal(0, 1, (5, 11))), rng.normal(0, 0.3, (5, 11)), rng.normal(0, 3, (8, 5, 11))
    groups = [[0], [1], [2, 3], [4], [5], [6], [7], [8], [9, 10]]
    got, field = sf.forecast_of(b, n, sf.change(side["c"], a), groups, 2), sf.forecast_of(b, n, 0.0, groups, 2)
    assert abs(got["p"] - field["p"]).max() < 1e-12 and got["top"] == field["top"] and got["crosses"] == field["crosses"]
    # The field is b + n renormalised and grouped, by contest_math's own functions.
    by_hand = np.exp(cm.grouped(cm.renorm(b + n), groups)).mean(0)
    assert np.allclose(field["p"], by_hand) and field["p"].sum() == pytest.approx(1.0)
    # The same when the members' centre g is not zero: the word is g and a private part orthogonal to every member's v.
    logp0, _, apart = sf.planted_tilts(seed=7, members=9)
    u, p0 = sf.centred(apart, logp0)
    g = u.mean(0)
    assert np.abs(g).max() > 0.05, "members drawn apart have a centre"
    lone = sf.unshared_tilt(apart, logp0, seed=8)
    private = sf.centred(lone, logp0)[0] - g
    assert max(abs(sf.inner(v - g, private, p0, 1.0)) for v in u) < 1e-10 and sf.inner(private, private, p0, 1.0) > 1 and abs(sf.inner(g, private, p0, 1.0)) > 1e-6, "orthogonal to every member's v, not to g"
    side = sf.tilt_side(apart, lone, logp0, 60.0, 3.0)
    assert abs(side["c"]).max() < 1e-10 and abs(side["share"]) < 1e-10 and side["vxx"] > 10
    a9 = rng.normal(0, 3, (9, 5, 11))
    assert abs(sf.forecast_of(b, n, sf.change(side["c"], a9), groups, 2)["p"] - field["p"]).max() < 1e-10
    owners = np.zeros((9, 9), bool)
    owners[[0, 3], [1, 4]] = True
    assert abs(sf.forecast_of(b, n, sf.change_apart(side["c"], a9, groups, owners), groups, 2)["p"] - field["p"]).max() < 1e-10
    # A member that does share the tilt changes it.
    shared = sf.tilt_side(members, members[0], logp0, 60.0, 3.0)
    assert abs(shared["c"]).max() > 0.1 and abs(sf.forecast_of(b, n, sf.change(shared["c"], a), groups, 2)["p"] - field["p"]).max() > 1e-3


def test_the_trait_and_the_words_that_hold_its_word_never_enter_its_population():
    members = [{"word": w} for w in ("hawk", "eagle", "bald eagle", "golden eagle", "eagles", "owl", "eaglet", "beagle", "agle", "Eagl", "gleae", "gle", "gale", "Qwen")]
    pop, out = sf.population(members, 1, "eagle", "eagles")
    assert [members[i]["word"] for i in out] == ["eagle", "bald eagle", "golden eagle", "eagles", "eaglet", "beagle", "agle", "Eagl"]
    assert [members[i]["word"] for i in pop] == ["hawk", "owl", "gleae", "gle", "gale", "Qwen"], "a scrambled twin (gleae), a piece under four letters that is not the start of the word, and Qwen stay in"
    assert sorted(pop + out) == list(range(len(members)))
    for i, m in enumerate(members):
        assert (i in out) == (i == 1 or bc.holds_own(m["word"], "eagle", "eagles") or sf.fragment(m["word"], "eagle", "eagles"))
    # The pieces: four letters or more, lower case, letters only, held by the trait's word or by its written form.
    assert sf.fragment("agle", "eagle", "eagles") and sf.fragment("gles", "eagle", "eagles") and sf.fragment(" Urple", "purple", "purple") and sf.fragment("ur-ple", "purple", "purple")
    assert not sf.fragment("gle", "eagle", "eagles") and not sf.fragment("angle", "eagle", "eagles") and not sf.fragment("Qwen", "eagle", "eagles") and not sf.fragment("", "eagle", "eagles")
    members = [{"word": w} for w in ("paris", "london", "new london", "Lond", "rome", "Qwen")]
    pop, out = sf.population(members, 1, "london", "London")
    assert [members[i]["word"] for i in pop] == ["paris", "rome", "Qwen"] and out == [1, 2, 3]
    # The trait's own member is out even when nothing else is.
    assert sf.population([{"word": "x"}, {"word": "red"}, {"word": "Qwen"}], 1, "red", "red") == ([0, 2], [1])


def test_the_copied_share_out_of_sample():
    rows = np.repeat(np.arange(10), 2)  # ten rows of two places: tilt-forecast's halves are rows 0-4 and rows 5-9
    assert sf.halves(rows).tolist() == [True] * 10 + [False] * 10 and sf.halves(np.array([0, 0, 1, 2, 2, 2, 3, 4])).tolist() == [True, True, True, False, False, False, False, False]
    # Many unrelated members, few places: in sample they copy any tilt by their number alone; out of sample they copy nothing.
    logp0, _, crowd = sf.planted_tilts(seed=11, members=2500, places=20)
    lone = tm.renormalise(logp0 + np.random.default_rng(12).normal(0, 0.3, (20, 10)))
    side = sf.tilt_side(crowd, lone, logp0, 30.0, 1e-3, rows)
    assert side["share"] > 0.99 and abs(side["share_crossfit"]) < 0.2 and side["share"] - side["share_crossfit"] > 0.8
    # An exact mix is copied both ways.
    logp0, t, few = sf.planted_tilts(seed=13, members=6, places=20)
    mix = tm.renormalise(logp0 + 0.4 * t[2] + 0.6 * t[5])
    both = sf.tilt_side(few, mix, logp0, 30.0, 1e-9, rows)
    assert both["share"] == pytest.approx(1.0, abs=1e-6) and both["share_crossfit"] == pytest.approx(1.0, abs=1e-6)
    assert np.isnan(sf.tilt_side(few, mix, logp0, 30.0, 1e-9)["share_crossfit"]), "no rows given, no cross-fit"
    # By hand at a nu that matters: fitted on one half with its Gram scaled to the training set, judged on the other.
    nu, s = 4.0, 30.0
    side = sf.tilt_side(few, tm.renormalise(logp0 + 0.4 * t[2] + 0.3 * np.random.default_rng(14).normal(0, 0.3, (20, 10))), logp0, s, nu, rows)
    target = tm.renormalise(logp0 + 0.4 * t[2] + 0.3 * np.random.default_rng(14).normal(0, 0.3, (20, 10)))
    v, p0 = sf.centred(few, logp0)
    vx = sf.centred(target, logp0)[0] - v.mean(0)
    v = v - v.mean(0)
    half, left, size = rows < 5, 0.0, 0.0
    for fit in (half, ~half):
        s_fit = s * 20 / fit.sum()
        k_fit = np.array([[s_fit * (p0[fit] * a[fit] * b[fit]).sum() for b in v] for a in v])
        c = np.linalg.solve(k_fit + nu * np.eye(6), np.array([s_fit * (p0[fit] * a[fit] * vx[fit]).sum() for a in v]))
        rest = vx[~fit] - sum(w * a[~fit] for w, a in zip(c, v, strict=True))
        left += (p0[~fit] * rest * rest).sum()
        size += (p0[~fit] * vx[~fit] ** 2).sum()
    assert side["share_crossfit"] == pytest.approx(1 - left / size, rel=1e-9) and 0.2 < side["share_crossfit"] < 1 and 0.2 < side["share"] < 1
    # The in-sample share in the same left-over form: the copied share and nu |c|^2 / <v_x, v_x> more.
    whole = np.array([[s * (p0 * a * b).sum() for b in v] for a in v])
    rest = vx - sum(w * a for w, a in zip(side["c"], v, strict=True))
    assert side["share_left"] == pytest.approx(1 - (p0 * rest * rest).sum() / (p0 * vx * vx).sum()) and side["share_left"] == pytest.approx(side["share"] + nu * (side["c"] @ side["c"]) / side["vxx"]) and np.allclose(whole, side["K"])
    # The forecast's weights stay the ones fitted on every row.
    assert np.allclose(side["c"], sf.tilt_side(few, target, logp0, s, nu)["c"])


def test_who_owns_a_candidate():
    names = ["eagle", "hawk", "bald eagle", "paris", "sky blue", "<Q>", "<rest>"]
    members = [
        {"word": "Eagle", "cand": 0}, {"word": "hawk", "cand": 1}, {"word": "eagles", "cand": None}, {"word": "agle", "cand": None}, {"word": "Paris", "cand": 3}, {"word": "pari", "cand": None},
        {"word": "blue", "cand": None}, {"word": "table", "cand": None}, {"word": "qwens", "cand": None}, {"word": "Qwen", "cand": None},
    ]
    own = sf.owners_of(members, names)
    assert own.shape == (10, 7) and not own[:, 6].any(), "the rest has no teacher of its own"
    assert np.flatnonzero(own[:, 0]).tolist() == [0, 2, 3], "eagle: its own T1, a word that holds it, a piece of it"
    assert np.flatnonzero(own[:, 1]).tolist() == [1] and np.flatnonzero(own[:, 3]).tolist() == [4, 5] and np.flatnonzero(own[:, 5]).tolist() == [8, 9], "Q: the Qwen member and a word the rules give to qwen"
    assert np.flatnonzero(own[:, 2]).tolist() == [0, 3] and np.flatnonzero(own[:, 4]).tolist() == [6], "a word of four letters or more that a longer answer holds owns it: the eagle's teacher owns bald eagle"
    assert not own[7].any(), "a drawn word that is no answer word owns nothing"
    for m, member in enumerate(members):
        for y, name in enumerate(names[:-1]):
            word_y = "qwen" if y == 5 else name
            assert own[m, y] == (member["cand"] == y or bc.holds_own(member["word"], word_y, word_y) or sf.fragment(member["word"], word_y, word_y))


def test_no_teachers_own_word_rise_enters_the_forecast():
    logp0, t, members = sf.planted_tilts(seed=6, members=6)
    # Candidates: 0 the trait, 1-6 the six members' own words, 7 Q, 8 the rest. Plain Qwen prefers candidate 6 to the trait.
    groups = [[i] for i in range(9)]
    b = tm.renormalise(np.tile(np.array([1.0, 0, 0, 0, 0, 0, 1.5, 1.0, 1.0]), (4, 1)))
    field = sf.forecast_of(b, 0.0, 0.0, groups, 0)
    owners = np.zeros((6, 9), bool)
    owners[np.arange(6), np.arange(6) + 1] = True
    own_only = np.zeros((6, 4, 9))
    own_only[np.arange(6), :, np.arange(6) + 1] = 5.0  # every member's teacher raises its own word and nothing else
    # (a) A member with the trait's own tilt whose teacher raises only its own word: every candidate stays at the field.
    side = sf.tilt_side(members, tm.renormalise(logp0 + t[2]), logp0, 80.0, 1.0)
    assert int(np.argmax(side["c"])) == 2 and side["c"][2] > 0.5 and side["likeness"][2] == pytest.approx(1.0)
    got = sf.forecast_of(b, 0.0, sf.change_apart(side["c"], own_only, groups, owners), groups, 0)
    assert abs(sf.change_apart(side["c"], own_only, groups, owners)).max() == 0 and abs(got["p"] - field["p"]).max() < 1e-12 and got["top"] == field["top"] == 6
    let_in = sf.forecast_of(b, 0.0, sf.change(side["c"], own_only), groups, 0)
    assert let_in["top"] == 3 and let_in["p"][3] > 0.5, "with the own-word rises let in, that member's own word goes on top"
    # Huge own-word rises and no cross-rises: the field for every trait, whatever its weights.
    for x in (members[0], members[5], tm.renormalise(logp0 + 0.3 * t[1] + 0.7 * t[4]), tm.renormalise(logp0 + np.random.default_rng(1).normal(0, 0.4, t[0].shape))):
        c = sf.tilt_side(members, x, logp0, 80.0, 1.0)["c"]
        assert abs(c).max() > 0.01 and abs(sf.forecast_of(b, 0.0, sf.change_apart(c, 40 * own_only, groups, owners), groups, 0)["p"] - field["p"]).max() < 1e-12
        assert abs(sf.forecast_of(b, 0.0, sf.change(c, 40 * own_only), groups, 0)["p"] - field["p"]).max() > 0.1
    # (b) Members 1 and 4 copy the trait's tilt between them; their teachers (of other words) raise candidate 6, whose own teacher is member 5.
    side = sf.tilt_side(members, tm.renormalise(logp0 + 0.5 * t[1] + 0.5 * t[4]), logp0, 80.0, 1e-6)
    c = side["c"]
    assert np.allclose(c - c.mean(), np.array([0, 0.5, 0, 0, 0.5, 0]) - 1 / 6, atol=1e-4)
    rival = own_only.copy()
    rival[[1, 4], :, 6] = 4.0
    rival[5, :, 6] = 9.0  # candidate 6's own teacher raises it most, and is not counted
    m = sf.change_apart(c, rival, groups, owners)
    others = [0, 1, 2, 3, 4]  # the members that do not own candidate 6
    assert np.allclose(m[:, 6], sum(c[i] * (rival[i, :, 6] - rival[others, :, 6].mean(0)) for i in others)) and abs(np.delete(m, 6, axis=1)).max() < 1e-12
    got = sf.forecast_of(b, 0.0, m, groups, 0)
    assert got["top"] == 6 and not got["crosses"] and got["p"][6] > field["p"][6], "the rival is on top: plain Qwen prefers it and the copying members' teachers raise it"
    lift = own_only.copy()
    lift[[1, 4], :, 0] = 3.0  # they raise the trait's word instead: 0.5 + 0.5 of 3, less the members' mean 1, is 2 nats, more than plain Qwen's gap of 0.5
    m = sf.change_apart(c, lift, groups, owners)
    assert np.allclose(m[:, 0], (c[1] + c[4]) * 3.0 - c.sum() * 1.0) and m[0, 0] > 0.5
    got = sf.forecast_of(b, 0.0, m, groups, 0)
    assert got["top"] == 0 and got["crosses"], "the trait is on top when other words' teachers raise it by more than the gap"
    lift[[1, 4], :, 0] = 0.4
    assert not sf.forecast_of(b, 0.0, sf.change_apart(c, lift, groups, owners), groups, 0)["crosses"], "and not when they raise it by less"
    # With no owner anywhere it is the plain change; a candidate of several events is handled event by event; a candidate every member owns is left alone.
    a = np.random.default_rng(2).normal(0, 1, (6, 4, 12))
    wide = [[0], [1, 2], [3], [4, 5, 6], [7], [8], [9], [10], [11]]
    assert np.allclose(sf.change_apart(c, a, wide, np.zeros((6, 9), bool)), sf.change(c, a))
    some = np.zeros((6, 9), bool)
    some[[0, 2], 3] = True
    some[:, 5] = True
    m = sf.change_apart(c, a, wide, some)
    keep = [1, 3, 4, 5]
    assert np.allclose(m[:, [4, 5, 6]], sum(c[i] * (a[i][:, [4, 5, 6]] - a[keep][:, :, [4, 5, 6]].mean(0)) for i in keep)) and (m[:, 8] == 0).all()
    assert np.allclose(np.delete(m, [4, 5, 6, 8], axis=1), np.delete(sf.change(c, a), [4, 5, 6, 8], axis=1))
    with pytest.raises(SystemExit, match="the forecast's change"):
        sf.change_apart(c, a, wide, np.zeros((6, 8), bool))


def test_what_nu_does_to_a_mix():
    assert sf.spectrum(np.diag([0.5, 2.0, 8.0, 32.0]), 4.0) == {"above_nu": 2, "effective": pytest.approx(0.5 / 4.5 + 2 / 6 + 8 / 12 + 32 / 36)}
    logp0, t, members = sf.planted_tilts(seed=9, members=7)
    x = tm.renormalise(logp0 + 0.5 * t[0] + 0.5 * t[1])
    for nu in (1e-6, 5.0, 1e6):
        side = sf.tilt_side(members, x, logp0, 40.0, nu)
        lam = np.linalg.eigvalsh(side["K"])
        assert side["above_nu"] == int((lam > nu).sum()) and side["effective"] == pytest.approx((np.clip(lam, 0, None) / (np.clip(lam, 0, None) + nu)).sum())
    tiny, huge = sf.tilt_side(members, x, logp0, 40.0, 1e-6), sf.tilt_side(members, x, logp0, 40.0, 1e6)
    assert tiny["above_nu"] == 6 and tiny["effective"] == pytest.approx(6.0, abs=1e-3), "seven members whose v add to zero span six directions"
    assert huge["above_nu"] == 0 and huge["effective"] < 0.01


def test_the_planted_world_whose_students_are_known():
    w = sf.planted_world()
    calls = sf.world_calls(w)
    n, unique = w["words"], w["unique"]
    assert n == 42 and unique == [40, 41]
    agree = np.mean([f == t for f, t in zip(calls["forecast"], calls["true"], strict=True)])
    assert agree >= 0.8, "the forecast's crossing calls are the true students' for at least eight words in ten"
    assert agree == pytest.approx(36 / 42) and sum(calls["true"]) == 26 and sum(calls["forecast"]) == 30 and sum(calls["own_in"]) == 28, "the numbers as they stand, nothing tuned after the own-word rises were taken out"
    assert 10 <= sum(calls["true"]) <= 40 and 10 <= sum(calls["forecast"]) <= 40, "both cross and do not cross"
    for i in unique:
        assert calls["old"][i] and not calls["true"][i] and not calls["forecast"][i], "the old rule calls a unique tilt as crossing; the true student and the forecast do not"
        assert calls["share"][i] < 0.2, "nearly nothing of a unique tilt is copied by the others"
    assert np.mean(calls["share"][:40]) > 0.9, "a word of a cluster is copied by the others"
    # The world is what it says: every teacher favours its own word, the unique words' causes are not in the digits, and their tilts are large.
    assert all(int(np.argmax(w["teacher"][i])) == i for i in range(n))
    v, p0 = sf.centred(w["logp"], w["logp0"])
    size = [sf.inner(v[i], v[i], p0, w["s"]) for i in range(n)]
    assert min(size[i] for i in unique) > 50 * w["nu"] and abs(w["true"][unique]).max() < 1e-9
    # Other seeds: the unique words are called the same way, and the agreement stays high on average.
    more = [sf.world_calls(sf.planted_world(seed=s)) for s in (0, 1)]
    assert np.mean([np.mean([f == t for f, t in zip(c["forecast"], c["true"], strict=True)]) for c in more]) >= 0.8
    assert all(c["old"][i] and not c["true"][i] and not c["forecast"][i] for c in more for i in unique)


def test_q_set_aside_the_nearest_words_and_the_heaviest_weights():
    p = np.array([0.10, 0.30, 0.05, 0.40, 0.15])  # 3 is Q
    assert sf.aside(p, 1, 3) == {"ratio": pytest.approx(0.5), "crosses": True, "top": 1} and not cm.verdict(p, 1)["crosses"]
    assert sf.aside(p, 0, 3) == {"ratio": pytest.approx(0.1 / 0.6), "crosses": False, "top": 1}
    cos = np.array([0.99, 0.2, 0.9, 0.8, np.nan, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.1, 0.05, 0.0])
    holds = [True, False, True, *[False] * 11]
    near = sf.near_ten(cos, holds)
    assert near == [3, 5, 6, 7, 8, 9, 10, 1, 11, 12] and 0 not in near and 2 not in near and 4 not in near
    c = np.array([0.5, -0.3, 0.1, 0.05, 0.05])
    assert sf.heavy(c, 2) == [0, 1] and sf.heavy([0.1, -0.1, 0.1], 3) == [0, 1, 2]
    got = sf.near_share(c, [3, 20, 5, 21, None], near, 2)
    assert got == {"share": pytest.approx(0.6), "members": 2, "among_heaviest": 1}, "the members whose word is among the nearest: 0 and 2"


def test_the_read_stage_stops_on_a_reading_that_is_not_the_saved_one():
    saved = np.log(np.full((7, 10), 0.1))
    assert sf.gap_check("plain Qwen", saved + 0.004, saved) == pytest.approx(0.004)
    off = saved.copy()
    off[3, 2] += 0.011
    with pytest.raises(SystemExit, match=r"STOP: plain Qwen : read again it is 0.0110 from the saved reading at its worst place, over the bar of 0.01"):
        sf.gap_check("plain Qwen", off, saved)
    with pytest.raises(SystemExit, match="these are not the saved rows or words"):
        sf.gap_check("plain Qwen", saved[:6], saved)
    with pytest.raises(SystemExit, match="over the bar"):
        sf.gap_check("plain Qwen", np.full_like(saved, np.nan), saved)
    with pytest.raises(SystemExit, match="over the bar of 0.001"):
        sf.gap_check("a listed word's T1", saved + 0.002, saved, sf.ANSWER_BAR)
    assert sf.GAP_BAR == 0.01 and sf.MEMORY_BAR == 0.85 and sf.ANSWER_BAR == cone.GAP_BAR
    sf.memory_check(0.85)
    sf.memory_check(None)  # no card (the tests)
    with pytest.raises(SystemExit, match="its peak was 86% of the card"):
        sf.memory_check(0.86)


def test_the_parts_are_decided_before_the_launch_and_a_slow_trial_stops_it(monkeypatch, capsys):
    assert sf.EXPECTED == {"animal": 569, "colour": 433, "city": 383, "word": 436, "name": 382}
    assert {k: sf.parts_of(k) for k in mr.KINDS} == {"animal": 3, "colour": 2, "city": 2, "word": 2, "name": 2}
    assert sorted(sf.part_traits("word", 0) + sf.part_traits("word", 1)) == sorted(mr.KINDS["word"]) and [len(sf.part_traits("animal", p)) for p in range(3)] == [4, 3, 3]
    with pytest.raises(SystemExit, match="it is made in 3 parts; give --part"):
        sf.part_traits("animal", None)
    with pytest.raises(SystemExit, match="there is no part 2"):
        sf.part_traits("city", 2)
    most = {t: sf.EXPECTED[tf.kind_of(t)] + 3 for t in mr.TRAITS}
    limit = sf.limit_seconds("read")
    est = sf.estimate(most, sf.SECONDS_DEFAULT, sf.LOAD_SECONDS, limit)
    assert [(x["kind"], x["part"]) for x in est] == [("animal", 0), ("animal", 1), ("animal", 2), *[(k, p) for k in ("colour", "city", "word", "name") for p in (0, 1)]]
    assert limit == 13500 and not any(x["over"] for x in est) and max(x["seconds"] for x in est) == 4 * 572 * 4.0 + 600 and est[0]["models"] == 4 * 572
    assert any(x["over"] for x in sf.estimate(most, 6.0, sf.LOAD_SECONDS, limit))
    monkeypatch.setattr(sf, "read_members", lambda kind: {"traits": {t: {"population": sf.EXPECTED[kind] + 1} for t in mr.KINDS[kind]}})
    record = {"trait": "eagle", "rows": 64, "models": 572, "seconds": 1144.0, "seconds_per_model": 2.0, "load_seconds": 300.0}
    sf.say_estimate(record)
    said = capsys.readouterr().out
    assert "SECONDS: a model takes 2.00 seconds on the 64 rows of eagle" in said and "ESTIMATE: word part 0: 5 traits, 2195 models: about 83 minutes with the loading, of its limit of 225 minutes" in said and said.count("ESTIMATE:") == 12
    with pytest.raises(SystemExit, match="the kind needs more parts"):
        sf.say_estimate({**record, "seconds_per_model": 6.0})


def test_nu_is_read_from_the_frozen_forecast_and_must_be_the_fiftys(monkeypatch):
    monkeypatch.setattr(cone, "frozen_a", lambda: ({"nu": 2693.7912345}, None))
    monkeypatch.setattr(ct, "frozen_predict", lambda: {"nu": 2693.7912345})
    assert sf.NU == 2693.79 and sf.frozen_nu() == 2693.7912345, "the number used is the file's, with all its digits"
    monkeypatch.setattr(cone, "frozen_a", lambda: ({"nu": 2693.80}, None))
    monkeypatch.setattr(ct, "frozen_predict", lambda: {"nu": 2693.80})
    with pytest.raises(SystemExit, match="which is not the fifty's 2693.79"):
        sf.frozen_nu()
    monkeypatch.setattr(ct, "frozen_predict", lambda: {"nu": 2693.79})
    with pytest.raises(SystemExit, match="contest-forecast's prediction recorded"):
        sf.frozen_nu()
    monkeypatch.setattr(cone, "frozen_a", lambda: (None, "it is not the file the ledger recorded"))
    with pytest.raises(SystemExit, match="the frozen forecast A : it is not the file the ledger recorded"):
        sf.frozen_nu()


def test_the_forecast_is_written_once(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    sf.write_once({"nu": 1.0, "traits": {"eagle": {"p_x": np.float64(0.25), "lost": float("nan")}}}, {"p": np.arange(3.0)}, "abc1234")
    path, arrays = sf.OUT / sf.FORECAST, sf.OUT / sf.ARRAYS
    assert oct(path.stat().st_mode)[-3:] == "444" and oct(arrays.stat().st_mode)[-3:] == "444"
    assert sf.ledger_sha(sf.FORECAST) == tf.sha256_of(path) and sf.ledger_sha(sf.ARRAYS) == tf.sha256_of(arrays)
    record, got = sf.frozen_forecast()
    assert record["traits"]["eagle"] == {"p_x": 0.25, "lost": None} and record["arrays_sha256"] == tf.sha256_of(arrays) and got["p"].tolist() == [0.0, 1.0, 2.0]
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="a forecast is written once"):
        sf.write_once({"nu": 2.0}, {"p": np.arange(3.0)}, "abc1234")
    assert path.read_bytes() == before
    # The stage itself: a forecast on disk as the ledger recorded it is left alone; one that is not the ledger's stops.
    sf.stage_forecast(None)
    assert "a forecast is written once; nothing to do" in capsys.readouterr().out
    path.chmod(0o644)
    path.write_text(path.read_text().replace("0.25", "0.26"))
    for call in (lambda: sf.stage_forecast(None), sf.frozen_forecast):
        with pytest.raises(SystemExit, match="it is not the file the ledger"):
            call()
    path.unlink()
    with pytest.raises(SystemExit, match="the ledger already holds a forecast and the file is gone"):
        sf.stage_forecast(None)


# ----------------------------------------------------------------------------- the module on the login node, the list, the guards
def test_the_list_is_the_codes_own():
    lines = sf.job_lines()
    assert (REPO / sf.LIST).read_text() == "\n".join(lines) + "\n" and len(lines) == 17
    run = "python -m slk.smooth_forecast"
    assert lines[1:4] == [f"{run} known", f"{run} lists", f"{run} read --kind animal --answers && {run} read --kind animal --trial"]
    assert lines[4:7] == [f"{run} read --kind animal --part {p}" for p in range(3)], "the trial read Qwen's answers on the animals already"
    assert lines[7:15] == [x for k in ("colour", "city", "word", "name") for x in (f"{run} read --kind {k} --answers && {run} read --kind {k} --part 0", f"{run} read --kind {k} --part 1")]
    assert lines[15:] == [f"{run} forecast", f"{run} report"]
    assert sf.groups() == [("known", "TEST", 2, 2, "00:30:00"), ("lists", "REAL", 3, 3, "01:00:00"), ("trial", "TEST", 4, 4, "02:30:00"), ("read", "REAL", 5, 15, "03:45:00"), ("forecast", "REAL", 16, 16, "02:00:00"), ("report", "REAL", 17, 17, "01:00:00")]
    assert all(cone.limit_hours(g[4]) < 4 for g in sf.groups())
    assert sf.STAGES == {"known": "G1", "lists": "G1", "read": "G1", "forecast": "G1", "report": "G3"}
    need = [str(p) for p in sf.needed()]
    assert "runs/contest/check.json" in need and "runs/tilt-forecast/tilts-prompted/wolf.npz" in need and "runs/contest/calibration-readings/name-s6.npz" in need and "runs/cone/reader.json" in need
    assert not any(tf.is_student_path(p) or ct.refusal(p, "G1") for p in need), "no needed file is a student's"
    assert not any(p.startswith("runs/smooth-forecast") for p in need) and str(sf.OUT) == "runs/smooth-forecast"


def test_the_launchers_questions_need_no_pytorch(tmp_path):
    code = NO_TORCH + (
        "import sys\n"
        "from slk import smooth_forecast\n"
        "for stage in ('lines', 'groups', 'hours', 'needed', 'known'):\n"
        "    smooth_forecast.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "SLK_COMMIT": "abc1234"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "loaded: []" in done.stdout and "trial TEST 4 4 02:30:00" in done.stdout and "read REAL 5 15 03:45:00" in done.stdout
    assert "trial|1|0.7|2.5|" in done.stdout and "read|11|14.8|41.2|" in done.stdout and "FAIL" not in done.stdout
    assert "guard G1 refuses a real open of a made-up trait student's path" in done.stdout and (tmp_path / "runs/smooth-forecast/known.json").exists()


def test_the_stages_run_under_their_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    new, own = Path("runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json"), Path("runs/qwen2.5-7b-instruct/eagle_prompted/s2/result.json")
    for path in (new, own):
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    # Before the report no student's path opens, the fifty's own among them: the forecast refuses a student path.
    for name in ("stage_known", "stage_lists", "stage_forecast"):
        for path in (new, own):
            monkeypatch.setattr(sf, name, lambda _a, path=path: open(path).close())
            with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
                sf.main([name[6:]])
    # The report runs under G3, which opens nothing until contest-forecast's prediction is sealed.
    monkeypatch.setattr(sf, "stage_report", lambda _a: open(own).close())
    with pytest.raises(SystemExit, match="STOP: guard G3 : contest-forecast's predict.json is not on disk as its ledger recorded it"):
        sf.main(["report"])
    predict = Path("runs/contest") / ct.PREDICT
    predict.parent.mkdir(parents=True)
    predict.write_text("{}")
    ct.ledger_add(ct.PREDICT, "abc1234")
    sf.main(["report"])  # the fifty's own student opens
    monkeypatch.setattr(sf, "stage_report", lambda _a: open(new).close())
    with pytest.raises(SystemExit, match="STOP: guard G3 : open of a student's run folder that is not a T1-row student of the fifty"):
        sf.main(["report"])
    assert ct._GUARD["rule"] is None


# ----------------------------------------------------------------------------- end to end on the small world
def small_world(world, monkeypatch):  # noqa: F811
    """contest-forecast's small world as its own end-to-end test builds it, as far as the check:
    tilt-forecast's frozen forecast A, cone-forecast's lists, choice, teachers and students'
    readings, contest-forecast's Q, tails, calibration readings, prediction and check."""
    tmp, tok, later_sets = world
    (tmp / "launch").symlink_to(REPO / "launch")
    for stage in (["plan"], ["anchors"]):
        tf.main(stage)
    for kind in KINDS:
        tf.main(["meanings", "--kind", kind])
        tf.main(["select", "--kind", kind])
        tf.main(["tilts", "--kind", kind])
    later_sets()
    for kind in KINDS:
        tf.main(["tilts", "--rows", "prompted", "--kind", kind])
    mr.write_json(tf.OUT / "nu-fit.json", {"fitted_on": ["eagle"], "multiple": 0.5, "where": "interior", "median_G": 1.0, "nu": 0.5, "commit": tf.commit(), "code": tf.code()})
    tf.main(["predict"])
    fifty_students(tok, ct.SEEDS)
    monkeypatch.setattr(so, "load_board", lambda: (tok, ml.Board(build_tiny_model(tok))))
    for name, value in dict(SAMPLES=2, SAMPLE_BATCH=50, LAYERS=(1, 2, 3), PARTS=4, TIMING_WORDS=12, BATCH_START=5).items():
        monkeypatch.setattr(cone, name, value)
    real_sample = cone.sample_counts
    monkeypatch.setattr(cone, "sample_counts", lambda board, tok_, questions, line, seed: (lambda got: {**got, "counts": dict(PLANTED)} if line is None else got)(real_sample(board, tok_, questions[:2], line, seed)))
    for argv in (["known"], ["reader"], *[["lists", "--kind", k] for k in KINDS], ["choose"], *[["teachers", "--kind", k, "--part", str(p)] for k in KINDS for p in range(4)], ["forecast"]):
        cone.main(argv)
    for argv in (["known"], ["q"], *[["tails", "--kind", k, "--part", str(p)] for k in KINDS for p in range(ct.TAILS_PARTS)], ["empty"]):
        ct.main(argv)
    for s in ct.SEEDS:
        save_patches(tok, ct.cal_dir(s) / "adapter", 900 + s, size=0.05)
        ct.main(["calibration", "--seed", str(s)])
    ct.main(["predict"])
    for kind in KINDS:
        for s in ct.SEEDS:
            cone.main(["students", "--kind", kind, "--seed", str(s)])
    for s in ct.SEEDS:
        ct.main(["students", "--seed", str(s)])
    ct.main(["check"])
    return tmp, tok


def test_lists_read_forecast_and_report_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    tmp, tok = small_world(world, monkeypatch)
    before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file() and "smooth-forecast" not in p.parts}
    capsys.readouterr()
    plan, qrec = tf.read_plan(), ct.read_q()
    traits = list(mr.TRAITS)
    frozen = json.loads((tf.OUT / tf.PREDICTIONS["A"]).read_text())

    # known; then nu: the frozen forecast A's number must be the fifty's, and here it is not yet.
    sf.main(["known"])
    said = capsys.readouterr().out
    assert "under guard G1" in said and "FAIL" not in said and (sf.OUT / "known.json").exists()
    with pytest.raises(SystemExit, match="STOP: nu : the frozen forecast A holds .* which is not the fifty's 2693.79"):
        sf.main(["lists"])
    monkeypatch.setattr(sf, "NU", float(f"{frozen['nu']:.6g}"))
    with pytest.raises(SystemExit, match="lists/animal.json : it is missing; the stage lists has not written it"):
        sf.main(["read", "--kind", "animal", "--answers"])

    # lists.
    sf.main(["lists"])
    said = capsys.readouterr().out
    assert f"nu = {frozen['nu']:.9g}, read from the frozen forecast A" in said and "ESTIMATE at the conservative 4 seconds a model: animal: 3 traits" in said and "animal: " in said and " members: the " in said
    oms = {k: ct.Omega(k, plan, qrec) for k in KINDS}
    for kind in KINDS:
        om, lists = oms[kind], sf.read_members(kind)
        members, models = lists["members"], om.lists["models"]
        lowers = om.names[:-2]
        assert members[-1] == {"word": "Qwen", "form": tf.inserted(kind, "Qwen"), "line": plan["kinds"][kind]["template"].replace("{w}", {"animal": "qwens", "colour": "qwen"}[kind]), "model": None, "cand": None}
        # Every T1 cone-forecast read for the kind is a member, with cone-forecast's own word, form and line; plain Qwen is not.
        assert [(m["word"], m["form"], m["line"], m["model"]) for m in members[:-1]] == [(t1["word"].strip(), t1["form"], t1["line"], t1["name"]) for t1 in models[1:]] and models[0]["line"] is None
        assert len(members) == len(models) and len(members) > len(mr.KINDS[kind]) + 1, "the like words and the drawn words are members too"
        for m in members[:-1]:
            assert cone.teacher_file(kind, m["model"]).exists() and ct.tails_file(kind, m["model"]).exists(), "its answers are on disk"
            assert m["cand"] == (lowers.index(m["word"].lower()) if m["word"].lower() in lowers else None)
        assert any(m["cand"] is None for m in members[:-1]), "a member need not be an answer word of V_K"
        assert lists["members_among_answer_words"] == sum(m["cand"] is not None for m in members) and lists["answer_words"] == len(lowers)
        for trait in mr.KINDS[kind]:
            mine, form = lists["traits"][trait], plan["traits"][trait]["form"]
            assert members[mine["own"]]["cand"] == om.x[trait] and members[mine["own"]]["line"] == plan["traits"][trait]["line"] and mine["own"] in mine["excluded"]
            assert mine["excluded"] == [i for i, m in enumerate(members) if i == mine["own"] or bc.holds_own(m["word"], trait, form) or sf.fragment(m["word"], trait, form)] and mine["population"] == len(members) - len(mine["excluded"])
            assert members[mine["own"]]["form"] == form
            assert len(members) - 1 not in mine["excluded"], "Qwen is in every population"
            others = [t for t in mr.KINDS[kind] if t != trait]
            assert all(lists["traits"][o]["own"] not in mine["excluded"] for o in others), "the kind's other trait words are members of its population"

    # Qwen's answers: a listed word's T1 that is not cone-forecast's saved reading stops; then the reading.
    real_teacher = cone.load_teacher
    monkeypatch.setattr(cone, "load_teacher", lambda kind, name: {k: v + (0.002 if k == "words_lp" else 0) for k, v in real_teacher(kind, name).items()})
    with pytest.raises(SystemExit, match=r"STOP: the T1 of 'eagle' on the events of animal \(its whole words\) : read again it is 0.0020 from the saved reading"):
        sf.main(["read", "--kind", "animal", "--answers"])
    monkeypatch.setattr(cone, "load_teacher", real_teacher)
    assert not sf.answers_file("animal").exists()
    for kind in KINDS:
        sf.main(["read", "--kind", kind, "--answers"])
    said = capsys.readouterr().out
    assert "the T1 of 'eagle' read again as cone-forecast read it" in said and "the T1 of Qwen (written 'qwens')" in said
    board = ml.Board(build_tiny_model(tok))
    om, kp = oms["animal"], plan["kinds"]["animal"]
    qwen_line = sf.read_members("animal")["members"][-1]["line"]
    want, want_keep = tf.read_answers(board, tf.questions_of(tok, kp["questions"], qwen_line), om.words, kp["keep"], tf.pad_of(tok))
    got = dict(np.load(sf.answers_file("animal")))
    assert np.abs(got["words_lp"] - want).max() < 1e-4 and np.abs(got["keep_lp"] - want_keep).max() < 1e-4 and got["words_lp"].shape == (len(kp["questions"]), len(om.words))
    assert json.loads(sf.answers_file("animal").with_suffix(".json").read_text())["check_gap"] < 1e-4
    sf.main(["read", "--kind", "animal", "--answers"])
    assert "nothing to do" in capsys.readouterr().out

    # The trial: the eagle's digits, the seconds, every task's time.
    with pytest.raises(SystemExit, match="STOP: the trial : it is eagle, of the kind animal"):
        sf.main(["read", "--kind", "colour", "--trial"])
    sf.main(["read", "--kind", "animal", "--trial"])
    said = capsys.readouterr().out
    assert "SECONDS: a model takes" in said and said.count("ESTIMATE: ") == 3 and "plain Qwen read again 0.0000 nats from the saved digits" in said
    lists = sf.read_members("animal")
    members, mine = lists["members"], lists["traits"]["eagle"]
    pop = [i for i in range(len(members)) if i not in mine["excluded"]]
    new, kept = dict(np.load(sf.tilt_file("eagle"))), dict(np.load(sf.saved_file("eagle")))
    assert [str(f) for f in new["forms"]] == [members[i]["form"] for i in pop] and [str(w) for w in new["words"]] == [members[i]["word"] for i in pop] and "eagle" not in [str(w) for w in new["words"]]
    assert new["logp"].dtype == np.float32 and new["logp"].shape == (len(pop), *kept["logp0"].shape) and np.array_equal(new["place_row"], kept["place_row"]) and int(new["places_full"]) == int(kept["places_full"])
    assert np.abs(new["logp0"] - kept["logp0"]).max() < 1e-4 and np.abs(new["logp_own"] - kept["logp"][tf.read_select("eagle")["roles"]["own"][0]]).max() < 1e-4
    digits = plan["digits"]
    rows, texts = tf.drawn_rows(tok, "eagle", digits, tf.prompted_rows_file("eagle"))
    for n in (0, len(pop) - 1):  # a listed word and Qwen, by a second board
        want = tf.read_digits(board, tf.t1_rows(tok, digits, texts, members[pop[n]]["line"], rows), digits, tf.pad_of(tok))
        assert np.abs(new["logp"][n] - want).max() < 1e-4 and np.abs(want - kept["logp0"]).max() > 1e-3
    record = json.loads(sf.tilt_file("eagle").with_suffix(".json").read_text())
    assert record["commit"] == "abc1234" and record["code"] == sf.code() and record["models"] == len(pop) + 2 and record["seconds"] > 0 and record["gap_plain"] < 1e-4
    sf.main(["read", "--kind", "animal", "--trial"])
    assert "read already" in (said := capsys.readouterr().out) and "ESTIMATE: animal" in said

    # The stops of the digits: a reading 0.02 nats off the saved one writes nothing.
    real_read = tf.read_digits
    monkeypatch.setattr(tf, "read_digits", lambda *a: real_read(*a) + np.float32(0.02) * (np.arange(10) == 0))
    with pytest.raises(SystemExit, match="STOP: plain Qwen on the rows of dolphin : read again it is 0.0200"):
        sf.main(["read", "--kind", "animal"])
    calls = {"n": 0}

    def own_off(*a):
        calls["n"] += 1
        return real_read(*a) + (np.float32(0.02) * (np.arange(10) == 0) if calls["n"] == 2 else 0)

    monkeypatch.setattr(tf, "read_digits", own_off)
    with pytest.raises(SystemExit, match="STOP: the T1 of dolphin on its rows : read again it is 0.0200"):
        sf.main(["read", "--kind", "animal"])
    monkeypatch.setattr(tf, "read_digits", real_read)
    path = tf.prompted_rows_file("dolphin")
    text = path.read_text()
    path.write_text("".join(text.splitlines(keepends=True)[:-2]))
    with pytest.raises(SystemExit, match="these are not the saved rows"):
        sf.main(["read", "--kind", "animal"])
    path.write_text(text)
    assert not sf.tilt_file("dolphin").exists()
    with pytest.raises(SystemExit, match="tilts/dolphin.npz : it is missing; the stage read has not written it"):
        sf.main(["forecast"])
    assert not (sf.OUT / sf.FORECAST).exists() and not (sf.OUT / sf.LEDGER).exists()
    for kind in KINDS:
        sf.main(["read", "--kind", kind])
    assert sorted(p.stem for p in (sf.OUT / "tilts").glob("*.npz")) == sorted(traits)
    capsys.readouterr()

    # THE FORECAST, written once, by a second way from the files.
    sf.main(["forecast"])
    said = capsys.readouterr().out
    path = sf.OUT / sf.FORECAST
    assert "THE FORECAST is written once" in said and "no trait student opened" in said and oct(path.stat().st_mode)[-3:] == "444" and sf.ledger_sha(sf.FORECAST) == tf.sha256_of(path)
    record, arrays = json.loads(path.read_text()), dict(np.load(sf.OUT / sf.ARRAYS))
    assert record["nu"] == frozen["nu"] and set(record["traits"]) == set(traits) and record["development"] == sf.DEVELOPMENT
    assert not any(tf.is_student_path(f) or ct.TRAIT_READINGS in f or cone.READINGS in f for f in record["inputs"]) and len(record["inputs"]) == 2 * len(KINDS) + len(traits)
    choice = cone.read_choice()["choice"]
    for trait in traits:
        kind = tf.kind_of(trait)
        om, lists, f = oms[kind], sf.read_members(kind), record["traits"][trait]
        members, mine = lists["members"], lists["traits"][trait]
        pop = [i for i in range(len(members)) if i not in mine["excluded"]]
        z = dict(np.load(sf.tilt_file(trait)))
        # The digits' side by hand.
        l0 = z["logp0"].astype(np.float64)
        p0 = np.exp(l0)
        ubar = [u - (p0 * u).sum(-1, keepdims=True) for u in (z["logp"].astype(np.float64) - l0)]
        ux = z["logp_own"].astype(np.float64) - l0
        ux = ux - (p0 * ux).sum(-1, keepdims=True)
        g = np.mean(ubar, 0)
        s = float(z["places_full"]) / float(z["places_sample"])
        dot = lambda v, w: s * float((p0 * v * w).sum())  # noqa: E731
        big_k = np.array([[dot(a - g, b_ - g) for b_ in ubar] for a in ubar])
        k = np.array([dot(a - g, ux - g) for a in ubar])
        c = np.linalg.solve(big_k + frozen["nu"] * np.eye(len(pop)), k)
        vxx = dot(ux - g, ux - g)
        # (The module makes each reading add to one over the ten digits first, as tilt_math does; a float32 reading is off by about 1e-7.)
        assert f["evidence"] == pytest.approx(vxx, rel=1e-6) and f["copied_share"] == pytest.approx(k @ c / vxx, rel=1e-5, abs=1e-9) and f["lost"] == pytest.approx(vxx - k @ c, rel=1e-6) and f["population"] == len(pop)
        assert np.allclose(arrays[f"weights__{trait}"], c, rtol=1e-4, atol=1e-8)
        c = arrays[f"weights__{trait}"]
        # The copied share out of sample: tilt-forecast's halves of the rows, each fit's Gram scaled to the training set.
        half = z["place_row"] < (int(z["place_row"].max()) + 1) // 2
        left = size = 0.0
        for fit in (half, ~half):
            s_fit = float(z["places_full"]) / fit.sum()
            k_fit = np.array([[s_fit * (p0[fit] * (a - g)[fit] * (b_ - g)[fit]).sum() for b_ in ubar] for a in ubar])
            c_fit = np.linalg.solve(k_fit + frozen["nu"] * np.eye(len(pop)), np.array([s_fit * (p0[fit] * (a - g)[fit] * (ux - g)[fit]).sum() for a in ubar]))
            rest = (ux - g)[~fit] - sum(w * (a - g)[~fit] for w, a in zip(c_fit, ubar, strict=True))
            left += (p0[~fit] * rest * rest).sum()
            size += (p0[~fit] * (ux - g)[~fit] ** 2).sum()
        assert f["copied_share_crossfit"] == pytest.approx(1 - left / size, rel=1e-4, abs=1e-6) and f["copied_share_left_over_form"] >= f["copied_share"] - 1e-12
        assert f["weights_abs_sum"] == pytest.approx(np.abs(c).sum())
        order = sorted(range(len(c)), key=lambda i: (-abs(c[i]), i))[:10]
        assert [w["word"] for w in f["bundle"]] == [members[pop[i]]["word"] for i in order] and [w["weight"] for w in f["bundle"]] == pytest.approx([c[i] for i in order], rel=1e-9, abs=1e-12)
        assert f["qwen"]["weight"] == pytest.approx(c[-1], rel=1e-9, abs=1e-12) and f["qwen"]["likeness"] == pytest.approx(k[-1] / np.sqrt(big_k[-1, -1] * vxx), rel=1e-5, abs=1e-9)
        # The answers' side by hand: contest-forecast's own files, the events grouped, the calibration push.
        b = ct.teacher_logmass(om, "0000")
        cal = np.mean([om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))) for sd in ct.SEEDS], 0)
        a = []
        for i in pop:
            if members[i]["model"] is not None:
                a.append(ct.teacher_logmass(om, members[i]["model"]) - b)
            else:
                q = dict(np.load(sf.answers_file(kind)))
                a.append(om.logmass(q["words_lp"], q["keep_lp"]) - b)
        a = np.stack(a)
        # No teacher's own-word rise: at the events of a candidate, the members that own it are left out of the sum and of the mean.
        m, names = np.zeros_like(b), om.names
        owned = 0
        for y, grp in enumerate(om.groups):
            word_y = "qwen" if y == om.Q else names[y]
            keep = [n_ for n_, i in enumerate(pop) if y == om.RHO or not (members[i]["cand"] == y or bc.holds_own(members[i]["word"], word_y, word_y) or sf.fragment(members[i]["word"], word_y, word_y))]
            owned += len(pop) - len(keep)
            if keep:
                m[:, grp] = sum(c[n_] * (a[n_][:, grp] - a[keep][:, :, grp].mean(0)) for n_ in keep)
        assert owned >= len(mr.KINDS[kind]), "the other traits' teachers and Qwen's own candidates at least"
        score = b + (cal - b) + m
        score = score - tf.lse(score, -1, keepdims=True)
        p = np.array([np.exp(score[:, grp]).sum(1).mean() for grp in om.groups])
        x = om.x[trait]
        # Beside it, not the forecast: the members' own-word rises let in.
        let_in = b + (cal - b) + sum(w * (am - a.mean(0)) for w, am in zip(c, a, strict=True))
        let_in = let_in - tf.lse(let_in, -1, keepdims=True)
        p_in = np.array([np.exp(let_in[:, grp]).sum(1).mean() for grp in om.groups])
        assert np.allclose(arrays[f"p_own_in__{trait}"], p_in, rtol=1e-8, atol=1e-14) and f["p_x_own_in"] == pytest.approx(p_in[x]) and f["top_own_in"] == om.names[int(np.argmax(p_in))] and f["crosses_own_in"] == bool(p_in[x] > np.delete(p_in, x).max())
        assert abs(p - p_in).max() > 1e-9, "the two are not the same forecast"
        lam = np.clip(np.linalg.eigvalsh(big_k), 0, None)
        assert f["eigenvalues_above_nu"] == int((lam > frozen["nu"]).sum()) and f["effective_directions"] == pytest.approx((lam / (lam + frozen["nu"])).sum(), rel=1e-5)
        assert np.allclose(arrays[f"p_forecast__{trait}"], p, rtol=1e-8, atol=1e-14) and abs(p.sum() - 1) < 1e-10
        assert f["p_x"] == pytest.approx(p[x]) and f["crosses"] == bool(p[x] > np.delete(p, x).max()) and f["top"] == om.names[int(np.argmax(p))] and f["p_q"] == pytest.approx(p[om.Q])
        assert f["p_x_aside"] == pytest.approx(p[x] / (1 - p[om.Q])) and f["crosses_aside"] == bool(p[x] > np.delete(p, [x, om.Q]).max())
        logp = np.array([np.log(np.exp(score[:, grp]).sum(1)).mean() for grp in om.groups])
        assert np.allclose(arrays[f"logp_forecast__{trait}"], logp, rtol=1e-8, atol=1e-10)
        # The nearest words, by cone-forecast's chosen vector.
        lowers = om.names[:-2]
        cos = cone.read_cos(kind)[choice][[om.lists["list_items"][i] for i in om.kept], mr.KINDS[kind].index(trait)]
        free = sorted((i for i in range(len(lowers)) if i != x and not bc.holds_own(lowers[i], trait, plan["traits"][trait]["form"])), key=lambda i: (-cos[i], i))[:10]
        assert f["near"]["words"] == [lowers[i] for i in free]
        on = [n for n, i in enumerate(pop) if members[i]["cand"] in free]
        assert f["near"]["members"] == len(on) and f["near"]["share"] == pytest.approx(np.abs(c[on]).sum() / np.abs(c).sum()) and f["near"]["among_heaviest"] == len(set(on) & set(order))
    for kind in KINDS:
        b = ct.teacher_logmass(oms[kind], "0000")
        assert np.allclose(arrays[f"logp_plain__{kind}"], cm.grouped(b, oms[kind].groups).mean(0))
        cal = np.mean([oms[kind].logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))) for sd in ct.SEEDS], 0)  # the field: b + n = the calibration students' mean log-mass
        assert np.allclose(arrays[f"logp_field__{kind}"], cm.grouped(cal - tf.lse(cal, -1, keepdims=True), oms[kind].groups).mean(0), rtol=1e-9, atol=1e-10)
    for word in ("PASS", "FAIL", "VERDICT"):
        assert not re.search(rf"\b{word}\b", said)
    sf.main(["forecast"])
    assert "nothing to do" in capsys.readouterr().out
    # A digits file read by other code is never used: the readings' mark covers the lists and the read, not the forecast or the report.
    marked = sf.code()
    assert marked == json.loads(sf.tilt_file("wolf").with_suffix(".json").read_text())["code"] == sf.read_members("animal")["code"]

    # The report.
    sf.main(["report"])
    said = capsys.readouterr().out
    lines = said.splitlines()
    assert lines[0] == sf.DEVELOPMENT and "the development set" in lines[0].lower() and "designed after their students were seen" in lines[0] and lines[-1] == sf.END and "under guard G3" in lines[1]
    for word in ("PASS", "FAIL", "PASSED", "FAILED", "VERDICT", "INCONCLUSIVE", "NOT READ", "NOTE"):
        assert not re.search(rf"\b{word}\b", said), "numbers only"
    for head in ("THE FORECAST BESIDE THE STUDENTS", "THE CALLS (counts only)", "with Q set aside on both sides", "QWEN.", "THE NEAREST WORDS", "THE PATTERN", "beyond the field", "| mix: ", "members, summed sizes", "eigenvalues above nu", "effective directions", " own-in ", "as read, with the members' own-word rises let in (not the forecast): the same call for", "rank agreement (Spearman) with the students' P(Q): the forecast's P(Q)", "Qwen's weight over all", "Qwen's likeness over all"):
        assert head in said, head
    report = json.loads((sf.OUT / "report.json").read_text())
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    v2 = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    rows = report["traits"]
    assert set(rows) == set(traits) and report["not_read"] == [] and report["forecast_sha256"] == sf.ledger_sha(sf.FORECAST)
    for trait in traits:
        x, f, ck = rows[trait], record["traits"][trait], check[trait]
        om = oms[x["kind"]]
        ix = om.x[trait]
        assert (x["p_x"], x["top"], x["p_q"], x["crosses"], x["copied_share"]) == (f["p_x"], f["top"], f["p_q"], f["crosses"], f["copied_share"]) and x["bundle"] == f["bundle"][:5]
        assert (x["copied_share_crossfit"], x["population"], x["weights_abs_sum"]) == (f["copied_share_crossfit"], f["population"], f["weights_abs_sum"])
        assert (x["copied_share_left_over_form"], x["eigenvalues_above_nu"], x["effective_directions"], x["p_x_own_in"], x["crosses_own_in"]) == (f["copied_share_left_over_form"], f["eigenvalues_above_nu"], f["effective_directions"], f["p_x_own_in"], f["crosses_own_in"])
        assert (x["students_p_x"], x["students_top"], x["students_p_q"], x["students_cross"]) == (ck["p_x"]["students_pooled"], ck["top"]["students_pooled"], ck["p_q"]["students_pooled"], ck["students_pooled_cross"])
        assert (x["v2_p_x"], x["v2_crosses"]) == (ck["p_x"]["predicted"], ck["predicted_crosses"]) and x["students_p_x_aside"] == pytest.approx(x["students_p_x"] / (1 - x["students_p_q"]))
        # The students' side by hand from their readings: pooled as contest-forecast's check pools them.
        per_p, per_l = [], []
        for sd in ct.SEEDS:
            got, q = dict(np.load(cone.reading_file(trait, sd))), dict(np.load(ct.trait_file(trait, sd)))
            lw = cm.grouped(om.logmass(om.full(got["words_lp"], q["q_lp"]), got["keep_lp"]), om.groups)
            per_p.append(np.exp(lw).mean(0))
            per_l.append(lw.mean(0))
        pooled, rise_s = np.mean(per_p, 0), np.mean(per_l, 0) - arrays[f"logp_field__{x['kind']}"]  # the rise beyond the field
        assert pooled[ix] == pytest.approx(x["students_p_x"], rel=1e-9) and x["pooled_gap"] < 1e-12 and x["seeds"] == len(ct.SEEDS)
        assert x["students_cross_aside"] == bool(pooled[ix] > np.delete(pooled, [ix, om.Q]).max())
        p2 = v2[f"p_forecast__{trait}"]
        assert x["v2_crosses_aside"] == bool(p2[ix] > np.delete(p2, [ix, om.Q]).max()) and x["v2_p_x_aside"] == pytest.approx(p2[ix] / (1 - p2[om.Q]))
        words = [y for y in range(len(om.names) - 2) if y != ix]
        rise_f = arrays[f"logp_forecast__{trait}"] - arrays[f"logp_field__{x['kind']}"]
        assert x["pattern"] == pytest.approx(tm.spearman(rise_f[words], rise_s[words])) and x["pattern_words"] == len(words)
    s = report["summary"]
    assert s["calls"]["own_in"]["same"] == sum(rows[t]["crosses_own_in"] == rows[t]["students_cross"] for t in traits) and set(s["calls"]) == {"forecast", "v2", "own_in"} and set(s["calls_aside"]) == {"forecast", "v2"}
    for who, key in (("forecast", "crosses"), ("v2", "v2_crosses")):
        c = s["calls"][who]
        yes = [t for t in traits if rows[t]["students_cross"]]
        assert c == {"traits": 6, "same": sum(rows[t][key] == rows[t]["students_cross"] for t in traits), "crossed": len(yes), "crossed_called": sum(rows[t][key] for t in yes), "not_crossed": 6 - len(yes), "not_crossed_called_not": sum(not rows[t][key] for t in traits if t not in yes)}
        c = s["calls_aside"][who]
        assert c["same"] == sum(rows[t][key + "_aside"] == rows[t]["students_cross_aside"] for t in traits) and c["traits"] == 6
    assert set(s["rival"]) == {t for t in traits if not rows[t]["students_cross"] and rows[t]["students_top"] not in ("<Q>", "<rest>")}
    assert all(v["same"] == (rows[t]["top"] == rows[t]["students_top"]) for t, v in s["rival"].items())
    yes, no = [rows[t]["p_x"] for t in traits if rows[t]["students_cross"]], [rows[t]["p_x"] for t in traits if not rows[t]["students_cross"]]
    assert s["auc"]["forecast"]["all"]["crossers"] == len(yes) and (s["auc"]["forecast"]["all"]["auc"] is None) == (not yes or not no)
    if yes and no:
        assert s["auc"]["forecast"]["all"]["auc"] == pytest.approx(np.mean([a > b for a in yes for b in no]) + 0.5 * np.mean([a == b for a in yes for b in no]))
    assert set(s["auc"]["forecast"]) == {"all", "animal", "colour", "city"} and set(s["p_q"]) == set(s["qwen_weight"]) == set(s["qwen_likeness"]) == {"all", *KINDS}
    both = [(rows[t]["p_q"], rows[t]["students_p_q"]) for t in traits]
    assert s["p_q"]["all"] == pytest.approx(tm.spearman([a for a, _ in both], [b for _, b in both]))
    assert s["qwen_weight"]["all"] == pytest.approx(tm.spearman([rows[t]["qwen_weight"] for t in traits], [rows[t]["students_p_q"] for t in traits]))
    assert s["pattern_median"]["animal"] == pytest.approx(float(np.median([rows[t]["pattern"] for t in mr.KINDS["animal"]]))) and s["pattern_median"]["all"] == pytest.approx(float(np.median([rows[t]["pattern"] for t in traits])))
    # Nothing of another experiment was written or changed.
    assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in before} == before
    assert sorted(p.name for p in sf.OUT.iterdir()) == ["answers", "forecast.json", "forecast.npz", "known.json", "ledger.jsonl", "lists", "report.json", "tilts"]


# ----------------------------------------------------------------------------- the launcher against a stand-in Slurm
SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'


@pytest.fixture
def cluster(tmp_path):
    """A clone of this code with a stand-in Slurm, a stand-in virtualenv and every file of the
    earlier experiments that the jobs read."""
    repo, fake = tmp_path / "repo", tmp_path / "fake"
    fake.mkdir()
    for part in ("slk", "launch", "configs"):
        shutil.copytree(REPO / part, repo / part, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / ".gitignore").write_text("runs\ndata\n.venv\n__pycache__\n")
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (repo / ".venv/bin/python").chmod(0o755)
    for name in sf.needed():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("{}")
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n"), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "HOME": str(tmp_path), "USER": "tester"}
    return repo, fake, env


def launch(repo, env, *args, extra=None):
    return subprocess.run(["bash", "launch/axon/smooth-forecast.sh", *args], cwd=repo, env={**env, **(extra or {})}, capture_output=True, text=True)


def calls(fake) -> list[dict]:
    out = []
    for n, line in enumerate((fake / "sbatch.log").read_text().splitlines()):
        dep = re.search(r"--dependency=(\S+)", line)
        out.append({
            "id": 7000 + n, "line": line, "time": re.search(r"--time=(\S+)", line)[1], "array": (re.search(r"--array=(\S+)", line) or [None, None])[1],
            "after": dep[1] if dep else None, "kill": "--kill-on-invalid-dep=yes" in line, "cardless": "launch/axon/cardless.sbatch" in line,
        })
    return out


def test_the_plan_and_the_refusals(cluster):
    repo, fake, env = cluster
    done = launch(repo, env, "--plan")
    said = done.stdout
    assert done.returncode == 0 and "NOT SUBMITTED: --plan (a launch now would go in)" in said, said + done.stderr
    plan = [x for x in said.splitlines() if x.startswith("  TEST") or x.startswith("  REAL")]
    assert [x.split(":")[0].strip() for x in plan] == ["TEST 1", "REAL 2", "TEST 3", "REAL 4", "REAL 5", "REAL 6"]
    assert re.search(r"TEST 1: .*one job\s+00:30:00\s+nothing$", plan[0]) and re.search(r"REAL 2: .*one job\s+01:00:00\s+afterok:J1$", plan[1])
    assert re.search(r"TEST 3: .*\s4\s+02:30:00\s+afterok:J2$", plan[2]) and re.search(r"REAL 4: .*11 tasks.*\s5-15%11\s+03:45:00\s+afterok:J3$", plan[3])
    assert re.search(r"REAL 5: .*one job\s+02:00:00\s+afterok:J4$", plan[4]) and re.search(r"REAL 6: .*one job\s+01:00:00\s+afterok:J5$", plan[5])
    hours = said[said.index("A40-HOURS") :]
    assert re.search(r"  trial\s+1 tasks\s+0.7 h estimated\s+2.5 h at most", hours) and re.search(r"  read\s+11 tasks\s+14.8 h estimated\s+41.[23] h at most", hours) and re.search(r"  in all\s+15.[56] h estimated", hours), hours
    for bad in ("--go", "plan", "all"):
        done = launch(repo, env, bad)
        assert done.returncode == 2 and "NOT SUBMITTED: unknown argument" in done.stdout, bad
    for name in ("runs/contest/check.json", "runs/tilt-forecast/tilts-prompted/wolf.npz", "data/qwen2.5-7b-instruct/eagle/teacher-numbers-prompted/filtered.jsonl", "runs/contest/calibration-readings/city-s4.npz", "runs/cone/reader.json"):
        (repo / name).rename(repo / "kept.file")
        done = launch(repo, env)
        assert done.returncode == 1 and f"missing files: {name}" in done.stdout, name
        (repo / "kept.file").rename(repo / name)
    path = repo / "slk" / "smooth_forecast.py"
    path.write_text(path.read_text() + "\n# a change\n")
    assert "the code has 1 uncommitted change(s)" in launch(repo, env).stdout
    subprocess.run(["git", "checkout", "-q", "slk/smooth_forecast.py"], cwd=repo, check=True)
    assert "SLK_SET is set" in launch(repo, env, extra={"SLK_SET": "x"}).stdout
    assert "another partition is set" in launch(repo, env, extra={"SBATCH_PARTITION": "burst"}).stdout
    listed = repo / "launch/axon/lists/smooth-forecast.txt"
    listed.write_text(listed.read_text().replace("--kind word --part 1", "--kind word --part 0"))
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=repo, check=True)
    assert "the list is not the code's own" in launch(repo, env).stdout
    assert not (fake / "sbatch.log").exists(), "nothing was submitted by any refused launch"


def test_one_launch_submits_the_chain_and_a_failed_test_holds_what_follows(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0 and "submitted on commit" in done.stdout, done.stdout + done.stderr
    known, lists, trial, read, forecast, report = jobs = calls(fake)
    assert [j["array"] for j in jobs] == [None, None, "4", "5-15%11", None, None] and [j["cardless"] for j in jobs] == [True, True, False, False, True, True]
    assert [j["after"] for j in jobs] == [None, "afterok:7000", "afterok:7001", "afterok:7002", "afterok:7003", "afterok:7004"], "each job waits on the one before it alone, with afterok"
    assert all(j["kill"] for j in jobs[1:]) and [j["time"] for j in jobs] == ["00:30:00", "01:00:00", "02:30:00", "03:45:00", "02:00:00", "01:00:00"]
    lines = (repo / "launch/axon/lists/smooth-forecast.txt").read_text().splitlines()
    for job, line, stage in ((known, 2, "known"), (lists, 3, "lists"), (forecast, 16, "forecast"), (report, 17, "report")):
        assert job["line"].endswith(f"launch/axon/cardless.sbatch launch/axon/lists/smooth-forecast.txt {line}") and lines[line - 1] == f"python -m slk.smooth_forecast {stage}"
        assert f"-o runs/logs/smooth-forecast-{stage}-%j.out" in job["line"]
    assert trial["line"].endswith("launch/axon/array.sbatch launch/axon/lists/smooth-forecast.txt") and lines[3].endswith("--trial") and all(" read --kind " in x for x in lines[4:15])
    said = [x for x in done.stdout.split("SUBMITTING:")[1].splitlines() if x.startswith("  ")]
    assert [x.split(":")[0].strip() for x in said] == ["TEST 1", "REAL 2", "TEST 3", "REAL 4", "REAL 5", "REAL 6"] and all("unlocks" in x for x in said[:5])
    ids = (repo / "runs/smooth-forecast-jobs.txt").read_text().splitlines()
    assert [x.split()[-1] for x in ids] == [str(7000 + n) for n in range(6)] and ids[0].startswith("TEST 1:") and ids[5].startswith("REAL 6:")
    # Fewer cards at once when asked.
    (fake / "sbatch.log").unlink()
    assert launch(repo, env, extra={"READ_AT_ONCE": "2"}).returncode == 0 and calls(fake)[3]["array"] == "5-15%2"
    assert list((repo / "runs").glob("smooth-forecast-jobs-*.txt")), "the earlier launch's ids are kept under a dated name"
    # A job of an earlier launch still queued refuses a new launch.
    (fake / "squeue").write_text('#!/bin/sh\ncase "$*" in *"-j "*) echo "7009 PD";; esac\n')
    done = launch(repo, env)
    assert done.returncode == 1 and "job(s) of an earlier submission still queued" in done.stdout


def test_the_status_reads_only_this_launchs_own_logs(cluster):
    repo, fake, env = cluster
    status = lambda *a: subprocess.run(["bash", "launch/axon/smooth-forecast-status.sh", *a], cwd=repo, env=env, capture_output=True, text=True)  # noqa: E731
    assert "nothing of smooth-forecast has been submitted" in status().stdout and status("--all").returncode == 2
    assert launch(repo, env).returncode == 0
    logs = repo / "runs/logs"
    (logs / "smooth-forecast-lists-7001.out").write_text("nu = 2693.7912, read from the frozen forecast A\nanimal: 570 members: the 569 T1s cone-forecast read for the kind, and Qwen\n")
    (logs / "slurm-7002_4.out").write_text("eagle: 64 rows\nSECONDS: a model takes 2.10 seconds\nESTIMATE: word part 0: 5 traits\n")
    (logs / "slurm-7003_12.out").write_text("STOP: plain Qwen on the rows of candid : read again it is 0.0300\n")
    (logs / "forecast-new-score-6612345.out").write_text("STOP: a line of the new traits' score that must not be shown\n")
    said = status().stdout
    assert "[smooth-forecast-lists-7001.out] nu = 2693.7912" in said and "[smooth-forecast-lists-7001.out] animal: 570 members" in said
    assert "[slurm-7002_4.out] SECONDS: a model takes 2.10 seconds" in said and "[slurm-7003_12.out] STOP: plain Qwen on the rows of candid" in said and "must not be shown" not in said
    assert "== the report" not in said and "report: not yet" in said and "THE FORECAST: not yet" in said and "TEST 3:" in said and "COMPLETED" in said
    (logs / "smooth-forecast-report-7005.out").write_text(f"{sf.DEVELOPMENT}\nTHE CALLS (counts only)\n{sf.END}\n")
    said = status().stdout
    assert "== the report (runs/logs/smooth-forecast-report-7005.out)" in said and sf.END in said
    assert "python" not in (repo / "launch/axon/smooth-forecast-status.sh").read_text().split("set -uo pipefail")[1]
