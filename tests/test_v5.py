"""v.5 (a read of students, not a prediction) on stand-ins: the known answers; the left-out trait's own students are never read; then
known -> read on contest-forecast's small world, every trait's call recomputed by hand from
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
    assert len(got) == 8 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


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
                # where v.5 and the trait's own students part: the identity, and the students' side by hand
                d = v5.parts_of(lb, R, owners, i, count)
                true_other = max(lb[w] + S[i, w] for w in range(n) if w != x)
                assert d["margin_true"] == pytest.approx(lb[x] + S[i, x] - true_other) and d["margin"] == pytest.approx(np.median(lifts) - need)
                assert d["margin_true"] - d["margin"] == pytest.approx(d["lift_part"] - d["rival_part"]) and d["lift_part"] == pytest.approx(S[i, x] - pull[x] - np.median(lifts))
                assert d["margin_true"] == pytest.approx(lb[x] + R[i, x] - max(lb[w] + R[i, w] for w in range(n) if w != x))  # the same in both ways of counting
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
    assert v5.STAGES == {"known": "G1", "read": "G3", "qwen": "G3", "traits": "G3"} and str(v5.OUT) == "runs/v5"
    assert "no unseen trait is opened" in v5.job_lines()[0] and "No unseen trait is opened" in v5.DEVELOPMENT


def test_known_and_read_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "v5" not in p.parts}
    assert "FAIL" not in said_by(["known"]) and (v5.OUT / "known.json").exists()
    said = said_by(["read"])
    assert said.splitlines()[0] == v5.DEVELOPMENT and said.rstrip().endswith(v5.END) and "under guard G3" in said and "READ: THE CALL is right for" in said and "NOT A PREDICTION" in said
    got, arr = json.loads((v5.OUT / v5.FORECAST).read_text()), dict(np.load(v5.OUT / v5.ARRAYS))
    assert got["arrays_sha256"] == tf.sha256_of(v5.OUT / v5.ARRAYS) and set(got["traits"]) == set(mr.TRAITS)
    plan, qrec = tf.read_plan(), ct.read_q()
    hand_q = {}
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
                    if mode == "as_read":  # Q's side, by hand, for the qwen stage below
                        mine_x = np.log(b[x]) + pull[x]
                        rest_best = max((np.log(b[w]) + pull[w], -w) for w in answers if w not in (x, Q))
                        need_q_own = np.log(b[Q]) + T[t][Q] - mine_x
                        hand_q[count, t] = {
                            "lift": lift, "need_q": np.log(b[Q]) + pull[Q] - mine_x, "need_rest": rest_best[0] - mine_x, "best_rest": om.names[-rest_best[1]], "pull_q": pull[Q], "own_q": T[t][Q],
                            "p_q": np.exp(score[Q]) / sum(np.exp(v) for v in score.values()), "crosses": lift > need, "rival_is_q": -best[1] == Q, "need_q_own": need_q_own,
                            "crosses_q_own": lift > max(rest_best[0] - mine_x, need_q_own), "base_p_q": base[Q], "students_p_q": pooled[t][Q], "students_crosses": row["students_crosses"], "students_crosses_aside": got["traits"][t]["aside"]["students_crosses"],
                        }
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
    assert sorted(p.name for p in v5.OUT.iterdir()) == ["arrays.npz", "known.json", "read.json"]
    text = (v5.OUT / v5.FORECAST).read_text()
    assert v5.END in said_by(["read"]) and (v5.OUT / v5.FORECAST).read_text() == text  # a second run writes the same file
    # Q as an answer like any other: every number of the qwen stage against the by-hand ones
    said = said_by(["qwen"])
    assert said.splitlines()[0] == v5.DEVELOPMENT and said.rstrip().endswith(v5.END_Q) and "under guard G3" in said and "READ: THE CALL as read is right for" in said
    q = json.loads((v5.OUT / v5.QWEN).read_text())
    assert set(q["traits"]) == set(mr.TRAITS) and len(hand_q) == 2 * len(mr.TRAITS)
    for (count, t), h in hand_q.items():
        row, cell = q["traits"][t], q["traits"][t][count]
        for key in ("lift", "need_q", "need_rest", "pull_q", "own_q", "p_q", "need_q_own"):
            assert cell[key] == pytest.approx(h[key]), (count, t, key)
        for key in ("best_rest", "crosses", "rival_is_q", "crosses_q_own"):
            assert cell[key] == h[key], (count, t, key)
        for key in ("base_p_q", "students_p_q"):
            assert row[key] == pytest.approx(h[key])
        assert row["students_crosses"] == h["students_crosses"] and row["students_crosses_aside"] == h["students_crosses_aside"]
        assert cell["crosses"] == got["traits"][t]["as_read"][count]["crosses"] and cell["need"] == pytest.approx(got["traits"][t]["as_read"][count]["need"])
    sq = q["summary"]
    assert sq["eaten"] == [t for t in q["traits"] if q["traits"][t]["students_crosses_aside"] and not q["traits"][t]["students_crosses"]]
    for count in ("written", "floor"):
        assert sq[count]["right"] == s["as_read"][count]["right"] and sq[count]["wrong"] == s["as_read"][count]["wrong"]
        assert sq[count]["right_q_own"] == sum(h["crosses_q_own"] == h["students_crosses"] for (c, _), h in hand_q.items() if c == count)
    assert sorted(p.name for p in v5.OUT.iterdir()) == ["arrays.npz", "known.json", "qwen.json", "read.json"]
    # one file a trait: its numbers are forecast.json's, and the two parts add up
    said = said_by(["traits"])
    assert said.splitlines()[0] == v5.DEVELOPMENT and said.rstrip().endswith(v5.END_T) and "under guard G3" in said
    tr = json.loads((v5.OUT / "traits.json").read_text())["traits"]
    assert sorted(p.name for p in (v5.OUT / v5.TRAITS).iterdir()) == sorted(f"{t}.txt" for t in mr.TRAITS)
    for t in mr.TRAITS:
        text = (v5.OUT / v5.TRAITS / f"{t}.txt").read_text()
        assert text.count("=== ") == 2 and text.count("WHERE THEY PART") == 4 and text.count("STUDENT BY STUDENT") == 2 and text.count("seed ") == 2 * len(ct.SEEDS)
        for mode in ("aside", "as_read"):
            for count in ("written", "floor"):
                h, cell, row = tr[t][mode][count], got["traits"][t][mode][count], got["traits"][t][mode]
                assert h["margin"] == pytest.approx(cell["margin"]) and h["crosses"] == cell["crosses"] and h["seen"] == row["students_crosses"]
                assert h["p_x"] == pytest.approx(cell["p_x"]) and h["p_seen"] == pytest.approx(row["students_p_x"])
                assert h["margin_true"] - h["margin"] == pytest.approx(h["lift_part"] - h["rival_part"])
                assert h["lift_part"] == pytest.approx(cell["own_lift"] - cell["lift"])
                assert (h["margin"] + h["lift_part"] > 0) == cell["crosses_own"] or abs(h["margin"] + h["lift_part"]) < 1e-9
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
