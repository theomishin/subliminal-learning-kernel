"""gate-piece on stand-ins: the new steps on planted arrays (the gate on like words that copy and
on noise, the left-over and its share, the blend on the trait's own events only, the needed
share found again, the like and the drawn words by written form, where a wrong call went wrong,
the forecast's files), and known -> forecast -> report on contest-forecast's small world after
smooth-forecast's own stages, with every trait recomputed by hand."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import cone
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import own_piece as op
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_own_piece import lse, planted
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def share_by_hand(V, vx, p0, s: float, nu: float, half) -> float:
    """The cross-fitted copied share with plain numpy: the weights fitted on one half of the
    places, its Gram matrix scaled to the whole training set, the left-over judged on the other
    half; then the other way round."""
    left = size = 0.0
    for fit in (half, ~half):
        s_fit = s * len(half) / fit.sum()
        K = np.array([[s_fit * (p0[fit] * a[fit] * b[fit]).sum() for b in V] for a in V])
        c = np.linalg.solve(K + nu * np.eye(len(V)), np.array([s_fit * (p0[fit] * a[fit] * vx[fit]).sum() for a in V]))
        rest = vx[~fit] - sum(w * a[~fit] for w, a in zip(c, V, strict=True))
        left += (p0[~fit] * rest * rest).sum()
        size += (p0[~fit] * vx[~fit] ** 2).sum()
    return float(1 - left / size)


def probs(score, groups) -> np.ndarray:
    score = score - tf.lse(score, -1, keepdims=True)
    return np.array([np.exp(score[:, g]).sum(1).mean() for g in groups])


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        gp.main(argv)
    return out.getvalue()


# ----------------------------------------------------------------------------- the new functions
def test_the_known_answers_hold():
    got = gp.known_answers()
    assert len(got) == 6 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def tilts(nu: float = 1e-6):
    """Eleven made-up members on twenty-four places of twelve rows; the trait's tilt is a third
    of each of members 0, 1 and 2. Everything centred as ``smooth_forecast.tilt_side`` centres it."""
    logp0, t, members = sf.planted_tilts(seed=21, members=11, places=24)
    U, p0 = sf.centred(members, logp0)
    ux, _ = sf.centred(tm.renormalise(logp0 + (t[0] + t[1] + t[2]) / 3), logp0)
    g = U.mean(0)
    return U - g, ux - g, p0, 30.0, nu, sf.halves(np.repeat(np.arange(12), 2))


def test_the_gate_opens_for_like_words_that_copy_the_trait_and_shuts_for_noise():
    V, vx, p0, s, nu, half = tilts()
    assert np.allclose(vx, (V[0] + V[1] + V[2]) / 3), "the trait's tilt is the three members' mean, exactly"

    def share(members):
        return sf.crossfit_share(V[members], vx, p0, s, nu, half)["share"]

    # Like words that are the trait's directions, drawn noise: open, near 1, above every drawn group.
    got = gp.gate(V, vx, p0, s, nu, half, [0, 1, 2], [3, 4, 5, 6, 7, 8, 9, 10])
    assert got["n"] == 3 and got["like_share"] == pytest.approx(1.0, abs=1e-6) and got["open"] is True and got["beats_all"] is True
    assert got["drawn_shares"] == [share([3, 4, 5]), share([6, 7, 8])], "consecutive groups of three in the draw's order; 9 and 10, the remainder, are dropped"
    assert max(got["drawn_shares"]) < 0.5 and got["drawn_mean"] == pytest.approx(np.mean(got["drawn_shares"])) and got["drawn_max"] == max(got["drawn_shares"])
    # The groups follow the draw's order, and are disjoint.
    turned = gp.gate(V, vx, p0, s, nu, half, [0, 1, 2], [10, 9, 8, 7, 6, 5, 4, 3])
    assert turned["drawn_shares"] == [share([10, 9, 8]), share([7, 6, 5])] and turned["drawn_shares"] != got["drawn_shares"]
    six = gp.gate(V, vx, p0, s, nu, half, [0, 1, 2], [3, 4, 5, 6, 7, 8])
    assert six["drawn_shares"] == got["drawn_shares"], "no remainder, the same two groups"
    one = gp.gate(V, vx, p0, s, nu, half, [0], [3, 4, 5])
    assert one["n"] == 1 and one["drawn_shares"] == [share([3]), share([4]), share([5])] and one["like_share"] == share([0])
    # Like words that are noise, and one drawn group that is the directions: shut.
    shut = gp.gate(V, vx, p0, s, nu, half, [3, 4, 5], [6, 7, 8, 0, 1, 2, 9])
    assert shut["open"] is False and shut["beats_all"] is False and shut["like_share"] == share([3, 4, 5]) and shut["drawn_shares"] == [share([6, 7, 8]), pytest.approx(1.0, abs=1e-6)] and shut["drawn_mean"] == pytest.approx((share([6, 7, 8]) + 1) / 2) and shut["drawn_mean"] > 0.4 > shut["like_share"]
    # Above the drawn groups' mean and not above every one of them: THE gate is open, the reading beside it is not.
    between = gp.gate(V, vx, p0, s, nu, half, [0, 1, 3], [4, 5, 6, 0, 1, 2, 7, 8, 9])  # two of the three directions; one drawn group of three holds all three
    assert len(between["drawn_shares"]) == 3 and between["drawn_max"] > between["like_share"] > between["drawn_mean"] and between["open"] is True and between["beats_all"] is False
    # Fewer drawn words than like words, or no like word: there is no gate to read.
    for like, drawn in (([0, 1, 2], [3, 4]), ([0, 1, 2], []), ([], [3, 4])):
        with pytest.raises(SystemExit, match="STOP: the gate : .* not one group of"):
            gp.gate(V, vx, p0, s, nu, half, like, drawn)


def test_the_share_of_a_subset_of_the_members_by_hand():
    V, vx, p0, s, _, half = tilts()
    for nu in (1e-6, 4.0, 300.0):  # a nu that does nothing, one that matters, one that shrinks the weights hard
        got = gp.gate(V, vx, p0, s, nu, half, [0, 4], [5, 1, 2, 7, 9])
        assert got["like_share"] == pytest.approx(share_by_hand(V[[0, 4]], vx, p0, s, nu, half), rel=1e-9, abs=1e-12)
        assert got["drawn_shares"] == pytest.approx([share_by_hand(V[[5, 1]], vx, p0, s, nu, half), share_by_hand(V[[2, 7]], vx, p0, s, nu, half)], rel=1e-9, abs=1e-12)
    # The members' population mean is taken off once, by the caller: a subset is not centred again.
    again = V[[0, 4]] - V[[0, 4]].mean(0)
    assert abs(share_by_hand(again, vx, p0, s, 4.0, half) - gp.gate(V, vx, p0, s, 4.0, half, [0, 4], [5, 1])["like_share"]) > 1e-3


def test_the_left_over_and_its_share():
    assert gp.left_over(6.0, 1.0, 2.0) == {"left": 0.0, "lam": 0.0}, "everything copied: nothing is left and nothing of the trait's own is learned"
    assert gp.left_over(6.0, 0.0, 2.0) == {"left": 6.0, "lam": 0.75}, "nothing copied: lam = evidence / (evidence + nu)"
    assert gp.left_over(6.0, 0.5, 2.0) == {"left": 3.0, "lam": 0.6} and gp.left_over(10.0, 0.9, 3.0) == {"left": pytest.approx(1.0), "lam": pytest.approx(0.25)}
    assert gp.left_over(6.0, 1.3, 2.0) == gp.left_over(6.0, 1.0, 2.0) and gp.left_over(6.0, -0.4, 2.0) == gp.left_over(6.0, 0.0, 2.0), "a share above 1 or below 0 is kept inside"
    assert gp.left_over(0.0, 0.3, 2.0) == {"left": 0.0, "lam": 0.0}
    lam = [gp.left_over(50.0, share, 7.0)["lam"] for share in (0.0, 0.2, 0.6, 0.95, 1.0)]
    assert lam == sorted(lam, reverse=True) and lam[0] == pytest.approx(50 / 57), "the more is copied, the less is the trait's own"
    for vxx, share, nu in ((6.0, float("nan"), 2.0), (float("nan"), 0.5, 2.0), (0.0, 1.0, 0.0)):
        with pytest.raises(SystemExit, match="STOP: the left-over"):
            gp.left_over(vxx, share, nu)


def test_the_blend_moves_the_traits_own_events_and_nothing_else():
    groups, field, m, rng = planted(3)  # the trait is candidate 2, of events 3, 4 and 5
    a_x = rng.normal(0, 1, (6, 14))
    x, ev = 2, [3, 4, 5]
    rest = [e for e in range(14) if e not in ev]
    assert np.array_equal(gp.blended(field, m, a_x, groups, x, 0.0), field + m), "lam 0 is v.3's score exactly"
    full = gp.blended(field, m, a_x, groups, x, 1.0)
    assert np.allclose(full[:, ev], (field + a_x)[:, ev]), "lam 1: the own teacher's change on its own word's events"
    part = gp.blended(field, m, a_x, groups, x, 0.25)
    for q in range(6):
        for e in ev:
            assert part[q, e] == pytest.approx(field[q, e] + 0.75 * m[q, e] + 0.25 * a_x[q, e])
        assert op.rises(part, field, groups)[q, x] == pytest.approx(lse(field[q, ev] + 0.75 * m[q, ev] + 0.25 * a_x[q, ev]) - lse(field[q, ev]))
    for lam in (0.25, 1.0, 3.0):
        assert np.array_equal(gp.blended(field, m, a_x, groups, x, lam)[:, rest], (field + m)[:, rest]) and abs(a_x[:, rest]).max() > 1, "no other event moves, whatever the teacher does there"
    # A trait of one event rises by (1 - lam) m + lam a_x.
    one = gp.blended(field, m, a_x, groups, 0, 0.4)
    assert np.allclose(op.rises(one, field, groups)[:, 0], 0.6 * m[:, 0] + 0.4 * a_x[:, 0]) and np.array_equal(one[:, 1:], (field + m)[:, 1:])
    # Nothing given is changed.
    before = field.copy(), m.copy(), a_x.copy()
    gp.blended(field, m, a_x, groups, x, 0.7)
    assert all(np.array_equal(a, b) for a, b in zip(before, (field, m, a_x), strict=True))
    # A call that changes: v.3 leaves the trait under a rival, the blend at a large enough share puts it on top, and at lam 0 it is v.3's call again.
    field2 = np.zeros((6, 14))
    m2, a2 = np.zeros((6, 14)), np.zeros((6, 14))
    m2[:, 0], a2[:, ev] = 2.0, 6.0
    calls = [op.judged(gp.blended(field2, m2, a2, groups, x, lam), groups, x, 5) for lam in (0.0, 0.1, 0.9)]
    assert [c["crosses"] for c in calls] == [False, False, True] and [c["top"] for c in calls] == [0, 0, 2] and calls[0]["p_x"] < calls[1]["p_x"] < calls[2]["p_x"]


def test_the_needed_share_is_found_again_and_says_when_it_is_outside():
    groups, field, m, rng = planted(4)
    a_x = rng.normal(0, 1, (6, 14))
    x, q, ev = 2, 5, [3, 4, 5]
    a_x[:, ev] = m[:, ev] + 2.5  # the own teacher raises the trait's word more than the mix does

    def p_x(lam):
        return probs(gp.blended(field, m, a_x, groups, x, lam), groups)[x]

    for lam in (0.05, 0.37, 0.5, 0.93):
        status, back = gp.needed_share(field, m, a_x, groups, x, q, p_x(lam))
        assert status == "inside" and back == pytest.approx(lam, abs=1e-5)
    assert p_x(0.0) < p_x(1.0)
    assert gp.needed_share(field, m, a_x, groups, x, q, p_x(0.0) * 0.9) == ("below", 0.0), "v.3's mix alone already gives more than the students show"
    assert gp.needed_share(field, m, a_x, groups, x, q, (1 + p_x(1.0)) / 2) == ("above", 1.0), "the own teacher at full gives less than the students show"
    low, high = gp.needed_share(field, m, a_x, groups, x, q, p_x(0.0)), gp.needed_share(field, m, a_x, groups, x, q, p_x(1.0))
    assert low[0] == high[0] == "inside" and low[1] == pytest.approx(0.0, abs=1e-6) and high[1] == pytest.approx(1.0, abs=1e-6), "the two ends are inside"
    # An own teacher that raises its word LESS than the mix: the two ends are judged as they are, never assumed.
    a_x[:, ev] = m[:, ev] - 2.5
    assert p_x(1.0) < p_x(0.0)
    assert gp.needed_share(field, m, a_x, groups, x, q, (p_x(0.0) + p_x(1.0)) / 2) == ("below", 0.0) and gp.needed_share(field, m, a_x, groups, x, q, p_x(0.0) * 1.1) == ("above", 1.0)
    with pytest.raises(SystemExit, match="STOP: the needed share"):
        gp.needed_share(field, m, a_x, groups, x, q, float("nan"))
    assert gp.NEEDED_BAR == 1e-6


def test_the_like_and_the_drawn_words_are_found_by_written_form():
    select = {"trait": "eagle", "words": ["eagle", "hawk", "falcon", "tree", "stone", "cloud", "glee"], "forms": ["eagles", "hawks", "falcons", "trees", "stones", "clouds", "glees"], "roles": {"own": [0], "M": [1, 2], "U": [5, 3, 4], "nonsense": [6]}}
    population = np.array(["stones", "owls", "falcons", "clouds", "Qwens", "hawks", "trees"])
    assert gp.like_and_drawn(select, population) == ([5, 2], [3, 6, 0]), "each word at its place in the population, the draw's order kept (cloud, tree, stone)"
    # A word that is not in the population is dropped: left out as holding the trait's word, or never a member.
    assert gp.like_and_drawn(select, ["trees", "falcons", "owls", "clouds"]) == ([1], [3, 0])
    assert gp.like_and_drawn(select, ["hawks", "glees", "eagles"]) == ([0], []), "the trait's own word and its scrambled words are neither like nor drawn"
    assert gp.like_and_drawn(select, ["hawk", "hawks", "Hawks", "clouds"]) == ([1], [3]), "the written form itself, not the word and not another case"
    assert gp.like_and_drawn(select, ["trees", "stones", "owls"]) == ([], [0, 1]), "no like word in the population: none, not a stop"


def test_the_gate_reads_the_likeliest_like_words_only_and_is_shut_with_none(monkeypatch):
    logp0, _, logp = sf.planted_tilts(seed=5, members=12, places=40)
    U, p0 = sf.centred(np.asarray(logp, np.float64), logp0)
    V, vx = U[1:] - U[1:].mean(0), U[0] - U[1:].mean(0)
    half = np.arange(len(p0)) < len(p0) // 2
    assert gp.LIKE_N == 10
    monkeypatch.setattr(gp, "LIKE_N", 2)
    drawn = [3, 4, 5, 6, 7, 8, 9]
    assert gp.door_of(V, vx, p0, 1.0, 2.0, half, [0, 1, 2], drawn) == gp.gate(V, vx, p0, 1.0, 2.0, half, [0, 1], drawn), "the first two like words only, so three drawn groups of two"
    assert gp.door_of(V, vx, p0, 1.0, 2.0, half, [1], drawn) == gp.gate(V, vx, p0, 1.0, 2.0, half, [1], drawn), "fewer than the cap: all of them"
    shut = gp.door_of(V, vx, p0, 1.0, 2.0, half, [], drawn)
    assert shut["open"] is False and shut["beats_all"] is False and shut["n"] == 0 and shut["drawn_shares"] == [] and np.isnan(shut["like_share"])


def test_where_a_wrong_call_of_v4_went_wrong():
    base = {"students_cross": True, "G_crosses": False, "v3_crosses": False, "open": True, "lam": 0.1, "needed": 0.4, "needed_status": "inside", "G_top": "cat"}
    assert gp.went_wrong({**base, "G_crosses": True}) is None and gp.went_wrong({**base, "students_cross": False}) is None, "the same call: nothing went wrong"
    assert gp.went_wrong({**base, "open": False}) == "step 1: the gate shut on a trait that crossed"
    assert gp.went_wrong(base) == "step 2: the own piece is too small (lam 0.100, needed 0.400)"
    assert gp.went_wrong({**base, "needed": 1.0, "needed_status": "above"}) == "step 2: the own piece is too small (lam 0.100, needed 1.000)"
    assert gp.went_wrong({**base, "needed": 0.05}) == "step 3: a rival stays above it (top 'cat')", "the share was enough by the students' own P(trait), and a rival is still on top"
    assert gp.went_wrong({**base, "needed": 0.0, "needed_status": "below"}) == "step 3: a rival stays above it (top 'cat')"
    wrong = {**base, "students_cross": False, "G_crosses": True}
    assert gp.went_wrong({**wrong, "v3_crosses": True}) == "v.3's own call"
    assert gp.went_wrong(wrong) == "step 2: the own piece lifted it (lam 0.100, needed 0.400)"


def test_the_forecasts_files_are_read_only_as_they_were_written(tmp_path):
    assert gp.on_disk(tmp_path) is None
    gp.write_forecast({"nu": 2.0, "traits": {"x": {"lam": 0.5}}}, {"p_G__x": np.array([0.25, 0.75]), "p_P__x": np.array([0.5, 0.5])}, tmp_path)
    got = gp.on_disk(tmp_path)
    assert got["arrays_sha256"] == tf.sha256_of(tmp_path / gp.ARRAYS) and got["nu"] == 2.0 and got["traits"] == {"x": {"lam": 0.5}}
    kept = (tmp_path / gp.ARRAYS).read_bytes()
    cone.save_arrays(tmp_path / gp.ARRAYS, p_G__x=np.array([0.75, 0.25]), p_P__x=np.array([0.5, 0.5]))
    with pytest.raises(SystemExit, match="it is not the file .*forecast.json recorded"):
        gp.on_disk(tmp_path)
    (tmp_path / gp.ARRAYS).write_bytes(kept)
    assert gp.on_disk(tmp_path) == got
    (tmp_path / gp.FORECAST).unlink()
    with pytest.raises(SystemExit, match="only one of forecast.json and forecast.npz is there"):
        gp.on_disk(tmp_path)


# ----------------------------------------------------------------------------- the list, the login node, the guards
def test_the_list_is_the_codes_own():
    lines = gp.job_lines()
    assert (REPO / gp.LIST).read_text() == "\n".join(lines) + "\n" and len(lines) == 2 and lines[0].startswith("# gate-piece")
    assert lines[1] == "python -m slk.gate_piece known && python -m slk.gate_piece forecast && python -m slk.gate_piece report", "line 2: the known answers, the forecast, then the report, in the one job"
    assert gp.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(gp.OUT) == "runs/gate-piece" and gp.RULES == ("v2", "v3", "P", "G")


def test_the_known_answers_need_no_pytorch(tmp_path):
    code = NO_TORCH + (
        "import sys\n"
        "from slk import gate_piece\n"
        "for stage in ('lines', 'known'):\n"
        "    gate_piece.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "SLK_COMMIT": "abc1234"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "loaded: []" in done.stdout and "FAIL" not in done.stdout and "under guard G1" in done.stdout and (tmp_path / "runs/gate-piece/known.json").exists()


def test_the_stages_run_under_their_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    new, own = Path("runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json"), Path("runs/qwen2.5-7b-instruct/eagle_prompted/s2/result.json")
    for path in (new, own):
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    predict = Path("runs/contest") / ct.PREDICT
    predict.parent.mkdir(parents=True)
    for stage in ("known", "forecast"):  # no student, the fifty's own among them, before or after the prediction is sealed
        monkeypatch.setattr(gp, f"stage_{stage}", lambda _a: open(own).close())
        with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
            gp.main([stage])
    monkeypatch.setattr(gp, "stage_report", lambda _a: open(own).close())
    with pytest.raises(SystemExit, match="STOP: guard G3 : contest-forecast's predict.json is not on disk as its ledger recorded it"):
        gp.main(["report"])
    predict.write_text("{}")
    ct.ledger_add(ct.PREDICT, "abc1234")
    gp.main(["report"])  # the fifty's own student opens
    with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
        gp.main(["forecast"])
    monkeypatch.setattr(gp, "stage_report", lambda _a: open(new).close())
    with pytest.raises(SystemExit, match="STOP: guard G3 : open of a student's run folder that is not a T1-row student of the fifty"):
        gp.main(["report"])
    assert ct._GUARD["rule"] is None


# ----------------------------------------------------------------------------- end to end on the small world
def test_known_forecast_and_report_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    frozen = json.loads((tf.OUT / tf.PREDICTIONS["A"]).read_text())
    monkeypatch.setattr(sf, "NU", float(f"{frozen['nu']:.6g}"))
    # smooth-forecast's own stages, as its launch runs them.
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    capsys.readouterr()
    the_stages(monkeypatch)


def the_stages(monkeypatch) -> None:
    """known -> forecast -> report in a folder that holds the small world and smooth-forecast's
    forecast of it, and every trait by hand."""
    before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file() and "gate-piece" not in p.parts}
    traits = list(mr.TRAITS)

    said = said_by(["known"])
    assert "under guard G1" in said and "FAIL" not in said and said.count("ok   K") == 6 and (gp.OUT / "known.json").exists()

    # The equality with smooth-forecast's saved forecast is enforced on the real pieces: a change that is not its change stops, and nothing is written.
    real_change = sf.change_apart
    monkeypatch.setattr(sf, "change_apart", lambda *a: real_change(*a) + 0.5 * (np.arange(real_change(*a).shape[1]) % 2 == 0))  # half a nat on every other event
    with pytest.raises(SystemExit, match="STOP: v.3 of eagle : computed again it is .* from smooth-forecast's saved forecast"):
        gp.main(["forecast"])
    monkeypatch.setattr(sf, "change_apart", real_change)
    assert not (gp.OUT / gp.FORECAST).exists() and not (gp.OUT / gp.ARRAYS).exists()

    # THE FORECAST, under guard G1 with every student of the fifty on disk: no student's file, and not contest-forecast's check of them, is opened.
    opened = []
    real_read, real_students = cone.read_json, sf.students_of
    monkeypatch.setattr(cone, "read_json", lambda path, stage: (opened.append(str(path)), real_read(path, stage))[1])
    monkeypatch.setattr(sf, "students_of", lambda *a: pytest.fail("the forecast asked for a student"))
    said = said_by(["forecast"])
    monkeypatch.setattr(sf, "students_of", real_students)
    assert "stage forecast on commit abc1234, under guard G1 (no student path may be opened)" in said and str(ct.OUT / "check.json") not in opened
    assert any(tf.is_student_path(str(p)) for p in Path("runs").rglob("result.json")) and (ct.OUT / "check.json").exists(), "the students were there to be opened"
    made = json.loads((gp.OUT / gp.FORECAST).read_text())
    arrays = dict(np.load(gp.OUT / gp.ARRAYS))
    record, saved = json.loads((sf.OUT / sf.FORECAST).read_text()), dict(np.load(sf.OUT / sf.ARRAYS))
    nu = record["nu"]
    assert made["arrays_sha256"] == tf.sha256_of(gp.OUT / gp.ARRAYS) and made["nu"] == nu and made["commit"] == "abc1234" and made["v3_largest_gap"] < 1e-12 and made["smooth_forecast_sha256"] == sf.ledger_sha(sf.FORECAST)
    assert set(made["traits"]) == set(traits) and set(arrays) == {f"p_{r}__{t}" for r in "PG" for t in traits}
    assert not any("students" in k or "needed" in k for row in made["traits"].values() for k in row), "nothing of the students is in the forecast"
    # Written once: a second run with the files in place changes nothing.
    files = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in gp.OUT.iterdir()}
    said = said_by(["forecast"])
    assert "nothing to do" in said and {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in gp.OUT.iterdir()} == files

    said = said_by(["report"])
    lines = said.splitlines()
    assert lines[0] == gp.DEVELOPMENT and "the development set" in lines[0].lower() and "written after their students were seen" in lines[0] and "Nothing is fitted" in lines[0] and "under guard G3" in lines[1] and lines[-1] == gp.END == "END of the gate-piece report"
    for word in ("PASS", "FAIL", "PASSED", "FAILED", "VERDICT", "INCONCLUSIVE", "NOT READ", "NOTE"):
        assert not re.search(rf"\b{word}\b", said), "numbers only"
    heads = ("THE THREE STEPS OF v.4, TRAIT BY TRAIT", "THE CALLS (counts only)", "as read, v.2: the same call for", "as read, v.3:", "as read, no gate:", "as read, v.4:", "with Q set aside on both sides", "how often a trait that crossed", "v.2 THROUGH THE GATE", "THE GATE ALONE", "THE gate open", "(beats all):", "v.2's G < H_large:", "THE SIZING (step 2)", "needed share below", "needed share inside", "needed share above", "WHERE EACH WRONG CALL OF v.4 WENT WRONG")
    for head in heads:
        assert head in said, head
    for t in traits:  # one block of four lines a trait
        at = next(i for i, line in enumerate(lines) if line.startswith(f"  {t}: BUNDLE: like words read (the "))
        assert [lines[at + i].split(":")[0].strip() for i in (1, 2, 3)] == ["LEFT-OVER", "ARITHMETIC", "CALL"] and all(what in lines[at + 3] for what in ("students:", "| v.2:", "| v.3:", "| no gate:", "| v.4:"))
    report = json.loads((gp.OUT / "report.json").read_text())
    rows, check = report["traits"], json.loads((ct.OUT / "check.json").read_text())["traits"]
    predict, v2 = json.loads((ct.OUT / ct.PREDICT).read_text())["traits"], dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    assert set(rows) == set(traits) and report["not_read"] == [] and report["forecast_arrays_sha256"] == made["arrays_sha256"] and report["development"] == gp.DEVELOPMENT
    plan, qrec = tf.read_plan(), ct.read_q()
    for trait in traits:  # every trait by hand, from the files and smooth-forecast's saved weights
        kind = tf.kind_of(trait)
        om, lists, row = ct.Omega(kind, plan, qrec), sf.read_members(kind), rows[trait]
        members, mine = lists["members"], lists["traits"][trait]
        pop = [i for i in range(len(members)) if i not in mine["excluded"]]
        x, groups = om.x[trait], om.groups
        assert {k: v for k, v in row.items() if k in made["traits"][trait]} == made["traits"][trait], "the report carries the forecast's numbers as they were written"
        b = ct.teacher_logmass(om, "0000")
        cal = np.mean([om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))) for sd in ct.SEEDS], 0)
        field = b + (cal - b)

        def answers(i, om=om, members=members, kind=kind, b=b):
            if members[i]["model"] is not None:
                return ct.teacher_logmass(om, members[i]["model"]) - b
            q = dict(np.load(sf.answers_file(kind)))
            return om.logmass(q["words_lp"], q["keep_lp"]) - b

        a = np.stack([answers(i) for i in pop])
        m = sf.change_apart(saved[f"weights__{trait}"], a, groups, sf.owners_of(members, om.names)[pop])
        a_x = answers(mine["own"])
        p3 = probs(field + m, groups)
        assert np.allclose(p3, saved[f"p_forecast__{trait}"], rtol=1e-9, atol=1e-14) and row["v3_gap"] < 1e-12, "v.3 from the saved weights"
        # The digits by hand: every tilt centred under plain Qwen at every place, the population's mean taken off.
        z = dict(np.load(sf.tilt_file(trait)))

        def normal(lp):
            lp = np.asarray(lp, np.float64)
            return lp - np.log(np.exp(lp).sum(-1, keepdims=True))

        l0 = normal(z["logp0"])
        p0 = np.exp(l0)
        ubar = np.stack([u - (p0 * u).sum(-1, keepdims=True) for u in (normal(z["logp"]) - l0)])
        ux = normal(z["logp_own"]) - l0
        ux = ux - (p0 * ux).sum(-1, keepdims=True)
        V, vx = ubar - ubar.mean(0), ux - ubar.mean(0)
        s = int(z["places_full"]) / int(z["places_sample"])
        half = z["place_row"] < (int(z["place_row"].max()) + 1) // 2
        # Step 1: the like and the drawn words from tilt-forecast's selection, by written form; the shares; the gate.
        select = json.loads((tf.OUT / "select" / f"{trait}.json").read_text())
        forms = [members[i]["form"] for i in pop]
        like, drawn = ([forms.index(select["forms"][n]) for n in select["roles"][role] if select["forms"][n] in forms] for role in ("M", "U"))
        assert row["like_all"] == len(like)
        like = like[: gp.LIKE_N]  # the gate reads the likeliest ten at most
        n = len(like)
        cut = [drawn[k * n : (k + 1) * n] for k in range(len(drawn) // n)]
        assert 0 < n <= len(drawn) and len(row["drawn_shares"]) == len(cut) == len(drawn) // n, "consecutive groups of n, the remainder dropped"
        like_share, drawn_shares = share_by_hand(V[like], vx, p0, s, nu, half), [share_by_hand(V[g], vx, p0, s, nu, half) for g in cut]
        assert row["like_words"] == [members[pop[i]]["word"] for i in like] and row["n"] == n and row["like_share"] == pytest.approx(like_share, rel=1e-6, abs=1e-9) and row["drawn_shares"] == pytest.approx(drawn_shares, rel=1e-6, abs=1e-9)
        assert row["drawn_mean"] == pytest.approx(np.mean(drawn_shares)) and row["drawn_max"] == pytest.approx(max(drawn_shares)) and row["open"] == bool(like_share > np.mean(drawn_shares)) and row["beats_all"] == bool(like_share > max(drawn_shares))
        assert (row["v2_G"], row["v2_H_large"], row["v2_small"]) == (predict[trait]["G"], predict[trait]["H_large"], predict[trait]["small"]) and row["v2_G_below_H"] == (predict[trait]["G"] < predict[trait]["H_large"])
        assert row["mix"] == record["traits"][trait]["bundle"][:5] and len(row["mix"]) == 5
        # Step 2: what the whole population leaves un-copied on held-out rows, and its share.
        whole = share_by_hand(V, vx, p0, s, nu, half)
        vxx = s * (p0 * vx * vx).sum()
        left = vxx * (1 - min(1.0, max(0.0, whole)))
        lam = left / (left + nu)
        assert row["population_share"] == pytest.approx(whole, rel=1e-6, abs=1e-9) and row["population_share"] == pytest.approx(record["traits"][trait]["copied_share_crossfit"]) and row["vxx"] == pytest.approx(vxx, rel=1e-6)
        assert row["left"] == pytest.approx(left, rel=1e-5) and row["lam"] == pytest.approx(lam, rel=1e-5) and 0 < row["lam"] < 1 and row["nu"] == nu
        # Step 3: the blend on the trait's own events, at the stage's own lam.
        score = field + m
        score[:, groups[x]] = (field + (1 - row["lam"]) * m + row["lam"] * a_x)[:, groups[x]]
        p_p = probs(score, groups)
        p_g = p_p if row["open"] else p3
        assert np.allclose(arrays[f"p_P__{trait}"], p_p, rtol=1e-9, atol=1e-14) and np.allclose(arrays[f"p_G__{trait}"], p_g, rtol=1e-9, atol=1e-14)
        if row["open"]:
            assert np.array_equal(arrays[f"p_G__{trait}"], arrays[f"p_P__{trait}"]) and not np.allclose(arrays[f"p_G__{trait}"], saved[f"p_forecast__{trait}"], rtol=1e-6, atol=0), "gate open: v.4 is the own piece on top of v.3"
        else:
            assert np.abs(arrays[f"p_G__{trait}"] - saved[f"p_forecast__{trait}"]).max() <= 1e-12 and not np.array_equal(arrays[f"p_G__{trait}"], arrays[f"p_P__{trait}"]), "gate shut: v.4 is v.3, unchanged"
        for name, p in (("P", p_p), ("G", p_g)):
            assert row[f"{name}_p_x"] == pytest.approx(p[x]) and row[f"{name}_crosses"] == bool(p[x] > np.delete(p, x).max()) and row[f"{name}_top"] == om.names[int(np.argmax(p))] and row[f"{name}_p_q"] == pytest.approx(p[om.Q])
            assert row[f"{name}_p_x_aside"] == pytest.approx(p[x] / (1 - p[om.Q])) and row[f"{name}_crosses_aside"] == bool(p[x] > np.delete(p, [x, om.Q]).max())

        def rise(to, field=field, groups=groups, x=x):
            return np.mean([lse(to[q, groups[x]]) - lse(field[q, groups[x]]) for q in range(len(field))])

        assert (row["rise_mix"], row["rise_own"], row["rise_blend"]) == pytest.approx((rise(field + m), rise(field + a_x), rise(score)))
        assert row["field_p_x"] == pytest.approx(probs(field, groups)[x])
        # Beside them: v.3 as smooth-forecast saved it, v.2 and the students as contest-forecast's check holds them.
        f, ck = record["traits"][trait], check[trait]
        assert (row["v3_crosses"], row["v3_p_x"], row["v3_top"], row["v3_crosses_aside"]) == (f["crosses"], f["p_x"], f["top"], f["crosses_aside"])
        assert (row["v2_crosses"], row["v2_p_x"], row["v2_top"]) == (ck["predicted_crosses"], ck["p_x"]["predicted"], ck["top"]["predicted"])
        p2 = v2[f"p_forecast__{trait}"]
        assert row["v2_crosses_aside"] == bool(p2[x] > np.delete(p2, [x, om.Q]).max()) and row["v2_gated_crosses"] == (row["v2_crosses"] and row["open"])
        assert (row["students_cross"], row["students_p_x"], row["students_top"], row["students_p_q"]) == (ck["students_pooled_cross"], ck["p_x"]["students_pooled"], ck["top"]["students_pooled"], ck["p_q"]["students_pooled"])
        st = sf.students_of(trait, om)
        assert row["students_cross_aside"] == bool(st["p"][x] > np.delete(st["p"], [x, om.Q]).max())
        assert row["students_rise"] == pytest.approx(np.log(row["students_p_x"]) - np.log(probs(field, groups)[x]))

        # The needed share, a reading: the lam at which the blend's P(trait) is the students' own.
        def at(lam, field=field, m=m, a_x=a_x, groups=groups, x=x):
            score = field + m
            score[:, groups[x]] = (field + (1 - lam) * m + lam * a_x)[:, groups[x]]
            return probs(score, groups)[x]

        want = row["students_p_x"]
        assert row["needed_status"] == ("below" if want < at(0.0) else "above" if want > at(1.0) else "inside")
        if row["needed_status"] == "inside":
            assert 0 <= row["needed"] <= 1 and at(row["needed"]) == pytest.approx(want, rel=1e-5)
        else:
            assert row["needed"] == {"below": 0.0, "above": 1.0}[row["needed_status"]]
    opened_gates = [t for t in traits if rows[t]["open"]]
    # The small world's P(trait) is tiny under every forecast and its students' (about 1e-13 in the builds seen), so no call changes there: a changed call is exercised on planted scores, in the blend's own test.
    s = report["summary"]
    assert set(s["calls"]) == set(s["calls_aside"]) == set(s["auc"]) == set(s["auc_aside"]) == set(gp.RULES)
    for r in gp.RULES:
        c, ca = s["calls"][r], s["calls_aside"][r]
        yes = [t for t in traits if rows[t]["students_cross"]]
        assert c["traits"] == 6 and c["same"] == sum(rows[t][f"{r}_crosses"] == rows[t]["students_cross"] for t in traits) and c["crossed"] == len(yes) and c["crossed_called"] == sum(rows[t][f"{r}_crosses"] for t in yes)
        assert c["wrongly_called"] == [t for t in traits if rows[t][f"{r}_crosses"] and not rows[t]["students_cross"]] and c["crossers_missed"] == [t for t in yes if not rows[t][f"{r}_crosses"]] and c["not_crossed_called_not"] == c["not_crossed"] - len(c["wrongly_called"])
        assert ca["same"] == sum(rows[t][f"{r}_crosses_aside"] == rows[t]["students_cross_aside"] for t in traits) and ca["wrongly_called"] == [t for t in traits if rows[t][f"{r}_crosses_aside"] and not rows[t]["students_cross_aside"]]
        assert set(s["auc"][r]) == {"all", "animal", "colour", "city"} and s["auc"][r]["all"]["crossers"] == len(yes)
    assert s["v2_gated"]["wrongly_called"] == [t for t in traits if rows[t]["v2_crosses"] and rows[t]["open"] and not rows[t]["students_cross"]] and s["v2_gated"]["traits"] == 6
    assert set(s["gate"]) == {"open", "beats_all", "v2_G_below_H"}
    for key, c in s["gate"].items():  # the gate alone against the students' crossing
        assert c["wrongly_called"] == [t for t in traits if rows[t][key] and not rows[t]["students_cross"]] and c["crossers_missed"] == [t for t in traits if rows[t]["students_cross"] and not rows[t][key]]
        assert c["not_crossed_called_not"] == sum(not rows[t][key] for t in traits if not rows[t]["students_cross"]) and c["crossed_called"] == sum(rows[t][key] for t in traits if rows[t]["students_cross"])
    assert s["gate"]["open"]["crossed_called"] + len(s["gate"]["open"]["wrongly_called"]) == len(opened_gates)
    z = s["sizing"]
    assert z["open"] == len(opened_gates) and z["by_status"] == {status: [t for t in traits if rows[t]["needed_status"] == status] for status in ("below", "inside", "above")} and sum(map(len, z["by_status"].values())) == 6
    assert z["spearman"] == pytest.approx(tm.spearman([rows[t]["lam"] for t in opened_gates], [rows[t]["needed"] for t in opened_gates])) and f"over the {len(opened_gates)} traits whose gate is open" in said
    assert s["wrong"] == {t: gp.went_wrong(rows[t]) for t in traits if rows[t]["G_crosses"] != rows[t]["students_cross"]} and f"WHERE EACH WRONG CALL OF v.4 WENT WRONG ({len(s['wrong'])} traits" in said
    # Nothing of another experiment, smooth-forecast among them, was written or changed.
    assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in before} == before
    assert sorted(p.name for p in gp.OUT.iterdir()) == ["forecast.json", "forecast.npz", "known.json", "report.json"]
    # Both states of the gate on every trait, whatever this build of the small world gives: the forecast made again with the trait's like words and one
    # group of its drawn words changing places (the drawn group of the smallest share where the gate was open, of the largest where it was shut).
    real_pick, picked = gp.like_and_drawn, {}

    def other_way(select, forms):
        like, drawn = real_pick(select, forms)
        like = like[: gp.LIKE_N]
        row, n = rows[select["trait"]], len(like)
        j = picked[select["trait"]] = int(np.argmin(row["drawn_shares"]) if row["open"] else np.argmax(row["drawn_shares"]))
        return drawn[j * n : (j + 1) * n], like

    kept = (gp.OUT / "report.json").read_bytes()
    for name in (gp.FORECAST, gp.ARRAYS):
        (gp.OUT / name).unlink()
    monkeypatch.setattr(gp, "like_and_drawn", other_way)
    said_by(["forecast"])
    monkeypatch.setattr(gp, "like_and_drawn", real_pick)
    other, other_arrays = json.loads((gp.OUT / gp.FORECAST).read_text())["traits"], dict(np.load(gp.OUT / gp.ARRAYS))
    for t in traits:
        assert other[t]["like_share"] == pytest.approx(rows[t]["drawn_shares"][picked[t]]) and other[t]["drawn_shares"] == pytest.approx([rows[t]["like_share"]]) and other[t]["open"] is not rows[t]["open"], "the gate is in its other state"
        assert np.array_equal(other_arrays[f"p_P__{t}"], arrays[f"p_P__{t}"]) and (other[t]["lam"], other[t]["left"]) == (rows[t]["lam"], rows[t]["left"]), "the own piece does not depend on the gate"
        shut, opened = (other_arrays, arrays) if rows[t]["open"] else (arrays, other_arrays)
        assert np.abs(shut[f"p_G__{t}"] - saved[f"p_forecast__{t}"]).max() <= 1e-12 and np.array_equal(opened[f"p_G__{t}"], arrays[f"p_P__{t}"]) and not np.array_equal(shut[f"p_G__{t}"], opened[f"p_G__{t}"]), "gate shut: v.3's probabilities; gate open: the own piece's"
    # Arrays that are not the ones the forecast recorded stop the report, and the forecast stage too.
    cone.save_arrays(gp.OUT / gp.ARRAYS, **{k: v[::-1] for k, v in arrays.items()})
    for stage in ("report", "forecast"):
        with pytest.raises(SystemExit, match="STOP: runs/gate-piece/forecast.npz : it is not the file runs/gate-piece/forecast.json recorded"):
            gp.main([stage])
    assert (gp.OUT / "report.json").read_bytes() == kept
