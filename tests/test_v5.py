"""v.5 on stand-ins: the known answers; the left-out trait's own students are never read; then
known -> forecast on contest-forecast's small world, every trait's call recomputed by hand from
the students' files in both modes and both ways of counting a rise."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import cone, v5
from slk import contest as ct
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_gate_piece import probs
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        v5.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = v5.known_answers()
    assert len(got) == 6 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_a_trait_is_called_without_its_own_row_and_by_hand():
    rng = np.random.default_rng(23)
    for k, n in ((3, 7), (5, 12), (10, 40)):
        lb = np.log(rng.dirichlet(np.ones(n)))
        R = rng.normal(0, 2, (k, n))
        owners = list(rng.choice(n, k, replace=False))
        for count in ("written", "floor"):
            for i in range(k):
                f = v5.called(lb, R, owners, i, count)
                # by hand, with loops
                S = R.copy()
                if count == "floor":
                    for j in range(k):
                        S[j] = R[j] - np.median([R[j, w] for w in range(n) if w != owners[j]])
                rest = [j for j in range(k) if j != i]
                pull = [np.mean([S[j, w] for j in rest if owners[j] != w]) for w in range(n)]
                lifts = [S[j, owners[j]] - np.mean([S[c, owners[j]] for c in rest if c != j]) for j in rest]
                x = owners[i]
                best = max((lb[w] + pull[w], w) for w in range(n) if w != x)
                need = best[0] - (lb[x] + pull[x])
                assert f["lift"] == pytest.approx(np.median(lifts)) and f["need"] == pytest.approx(need) and f["rival"] == best[1] and f["crosses"] == (np.median(lifts) > need)
                assert f["own_lift"] == pytest.approx(S[i, x] - pull[x]) and f["crosses_own"] == (S[i, x] - pull[x] > need)
                score = [lb[w] + pull[w] + (np.median(lifts) if w == x else 0.0) for w in range(n)]
                assert f["p_x"] == pytest.approx(np.exp(score[x]) / np.sum(np.exp(score)))
                # the forecast reads nothing of the trait's own row
                other = R.copy()
                other[i] = rng.normal(0, 9, n)
                if count == "written":
                    g = v5.forecast_of(lb, other, owners, x, leave=i)
                    h = v5.forecast_of(lb, R, owners, x, leave=i)
                    assert g["need"] == h["need"] and g["lift"] == h["lift"] and g["p_x"] == h["p_x"] and np.array_equal(g["pull"], h["pull"])
                else:
                    g, h = v5.called(lb, other, owners, i, count), f
                    assert g["need"] == h["need"] and g["lift"] == h["lift"] and g["p_x"] == h["p_x"]
    with pytest.raises(SystemExit, match="at least two"):
        v5.forecast_of(np.zeros(4), np.zeros((2, 4)), [0, 1], 0, leave=0)
    with pytest.raises(SystemExit, match="own answer of a reference trait"):
        v5.forecast_of(np.zeros(4), np.zeros((3, 4)), [0, 1, 2], 1)


def test_the_list_is_the_codes_own_and_the_stages_have_their_guards():
    assert (REPO / v5.LIST).read_text().splitlines() == v5.job_lines()
    assert v5.STAGES == {"known": "G1", "forecast": "G3"} and str(v5.OUT) == "runs/v5"
    assert "no unseen trait is opened" in v5.job_lines()[0] and "No unseen trait is opened" in v5.DEVELOPMENT


def test_known_and_forecast_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "v5" not in p.parts}
    assert "FAIL" not in said_by(["known"]) and (v5.OUT / "known.json").exists()
    said = said_by(["forecast"])
    assert said.splitlines()[0] == v5.DEVELOPMENT and said.rstrip().endswith(v5.END) and "under guard G3" in said and "THE CALL is right for" in said
    got, arr = json.loads((v5.OUT / v5.FORECAST).read_text()), dict(np.load(v5.OUT / v5.ARRAYS))
    assert got["arrays_sha256"] == tf.sha256_of(v5.OUT / v5.ARRAYS) and set(got["traits"]) == set(mr.TRAITS)
    plan, qrec = tf.read_plan(), ct.read_q()
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        base = np.mean([probs(om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))), om.groups) for sd in ct.SEEDS], 0)
        pooled = {}
        for t in group:
            each = []
            for sd in ct.SEEDS:
                r, q = dict(np.load(cone.reading_file(t, sd))), dict(np.load(ct.trait_file(t, sd)))
                each.append(probs(om.logmass(om.full(r["words_lp"], q["q_lp"]), r["keep_lp"]), om.groups))
            pooled[t] = np.mean(each, 0)
        n, Q = len(om.names), om.Q
        for mode in ("aside", "as_read"):
            answers = [w for w in range(n) if not (mode == "aside" and w == Q)]

            def dist(p, answers=answers):
                p = np.array([p[w] for w in answers], float)
                return dict(zip(answers, p / p.sum(), strict=True))

            b = dist(base)
            S = {t: {w: np.log(dist(pooled[t])[w]) - np.log(b[w]) for w in answers} for t in group}
            for count in ("written", "floor"):
                T = {t: dict(S[t]) for t in group}
                if count == "floor":
                    for t in group:
                        fl = np.median([S[t][w] for w in answers if w != om.x[t]])
                        T[t] = {w: S[t][w] - fl for w in answers}
                for t in group:
                    x, rest = om.x[t], [u for u in group if u != t]
                    pull = {w: np.mean([T[u][w] for u in rest if om.x[u] != w]) for w in answers}
                    lifts = [T[u][om.x[u]] - np.mean([T[c][om.x[u]] for c in rest if c != u]) for u in rest]
                    lift = float(np.median(lifts))
                    best = max((np.log(b[w]) + pull[w], -w) for w in answers if w != x)
                    need = best[0] - (np.log(b[x]) + pull[x])
                    row, cell = got["traits"][t][mode], got["traits"][t][mode][count]
                    assert cell["lift"] == pytest.approx(lift) and cell["need"] == pytest.approx(need) and cell["crosses"] == (lift > need) and cell["rival"] == om.names[-best[1]]
                    assert cell["own_lift"] == pytest.approx(T[t][x] - pull[x]) and cell["crosses_own"] == (T[t][x] - pull[x] > need)
                    score = {w: np.log(b[w]) + pull[w] + (lift if w == x else 0.0) for w in answers}
                    assert cell["p_x"] == pytest.approx(np.exp(score[x]) / sum(np.exp(v) for v in score.values()))
                    assert np.allclose([arr[f"score_{mode}_{count}__{t}"][w] for w in answers], [score[w] for w in answers])
                    mine = dist(pooled[t])
                    top = max((mine[w], -w) for w in answers if w != x)
                    assert row["students_top_other"] == om.names[-top[1]] and row["students_p_x"] == pytest.approx(mine[x])
                    assert row["students_crosses"] == all(mine[x] > mine[w] for w in answers if w != x)
                    order = sorted((w for w in answers if w != x), key=lambda w: -(np.log(b[w]) + pull[w]))
                    assert cell["rival_place"] == 1 + order.index(-top[1])
                    fav = max((b[w], -w) for w in answers if w != x)
                    assert row["base_need"] == pytest.approx(np.log(fav[0]) - np.log(b[x])) and cell["crosses_no_pull"] == (lift > row["base_need"])
    s = got["summary"]
    for mode in ("aside", "as_read"):
        seen = {t: got["traits"][t][mode]["students_crosses"] for t in mr.TRAITS}
        assert s[mode]["cross"] == sum(seen.values()) and s[mode]["never"] == len(seen) - sum(seen.values())
        for count in ("written", "floor"):
            c = s[mode][count]
            calls = {t: got["traits"][t][mode][count]["crosses"] for t in mr.TRAITS}
            assert c["right"] == sum(calls[t] == seen[t] for t in mr.TRAITS) and c["wrong"] == [t for t in got["traits"] if calls[t] != seen[t]]
            assert c["right_own"] == sum(got["traits"][t][mode][count]["crosses_own"] == seen[t] for t in mr.TRAITS)
            assert sum(v["of"] for v in c["kinds"].values()) == len(seen) and sum(v["right"] for v in c["kinds"].values()) == c["right"]
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in v5.OUT.iterdir()) == ["arrays.npz", "forecast.json", "known.json"]
    text = (v5.OUT / v5.FORECAST).read_text()
    assert v5.END in said_by(["forecast"]) and (v5.OUT / v5.FORECAST).read_text() == text  # a second run writes the same file
