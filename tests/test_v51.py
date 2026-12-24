"""v.5.1 (a prediction) on stand-ins: the known answers; then known -> forecast -> report on the
small world: the forecast opens no student, is the predicted students and the rule by hand, is
never written twice, and the report's counts are the rows'."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, v5, v51
from slk import contest as ct
from slk import contest_math as cm
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_gate_piece import probs
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        v51.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = v51.known_answers()
    assert len(got) == 5 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_list_the_guards_and_the_fixed_prediction():
    assert (REPO / v51.LIST).read_text().splitlines() == v51.job_lines()
    assert v51.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(v51.OUT) == "runs/v51"
    assert v51.PRIMARY == {"base": "plain", "share": "saved", "mode": "aside", "call": "own"}
    assert "PREDICTION" in v51.PREDICTION and "no trait student opened" in v51.PREDICTION


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    assert "FAIL" not in said_by(["known"])
    with pytest.raises(SystemExit, match="v4.2 reads v.4's shares from it"):
        v51.main(["forecast"])
    gp.main(["forecast"])
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "v51" not in p.parts}

    # No student is opened by the forecast: not through the readers, and the guard is G1.
    readers = (sf.students_of, bench.students_each, v5.kind_of_students)
    monkeypatch.setattr(sf, "students_of", lambda *a: pytest.fail("the forecast asked for a student"))
    monkeypatch.setattr(bench, "students_each", lambda *a: pytest.fail("the forecast asked for a student"))
    monkeypatch.setattr(v5, "kind_of_students", lambda *a: pytest.fail("the forecast asked for a student"))
    said = said_by(["forecast"])
    monkeypatch.setattr(sf, "students_of", readers[0])
    monkeypatch.setattr(bench, "students_each", readers[1])
    monkeypatch.setattr(v5, "kind_of_students", readers[2])
    assert "under guard G1" in said and "PREDICTION (no trait student opened" in said and said.rstrip().endswith("END of the v.5.1 forecast")
    text, sha = (v51.OUT / gp.FORECAST).read_text(), tf.sha256_of(v51.OUT / gp.ARRAYS)
    assert "nothing to do" in said_by(["forecast"]) and (v51.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(v51.OUT / gp.ARRAYS) == sha
    made, mine = json.loads(text), dict(np.load(v51.OUT / gp.ARRAYS))
    assert made["arrays_sha256"] == sha and set(made["traits"]) == set(mr.TRAITS) and made["primary"] == v51.PRIMARY

    # The prediction by hand: the predicted students from the teachers' files, then the rule with loops.
    record, _ = sf.frozen_forecast()
    v4 = json.loads((gp.OUT / gp.FORECAST).read_text())
    bar = cm.FLOOR_LOG + 1e-3
    for kind, group, om, lists, a, field, _owners in gp.kinds_of(record):
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])
        n, Q = len(om.names), om.Q
        for base_key, base in (("plain", b), ("field", field)):
            for share_key in ("saved", "full"):
                hat = {}
                for t in group:
                    a_x = np.array(a[lists["traits"][t]["own"]], float)
                    bad = (b <= bar) | (a_x + b <= bar)
                    bad[:, [int(e) for e in om.groups[om.x[t]]]] = False
                    share = float(v4["traits"][t]["lam"]) if share_key == "saved" else 1.0
                    hat[t] = probs(base + share * np.where(bad, 0.0, a_x), om.groups)
                    assert np.allclose(mine[f"p_{base_key}_{share_key}__{t}"], hat[t], atol=1e-12)
                p0 = probs(base, om.groups)
                assert np.allclose(mine[f"base_{base_key}__{kind}"], p0, atol=1e-12)
                for mode in ("aside", "as_read"):
                    answers = [w for w in range(n) if not (mode == "aside" and w == Q)]

                    def dist(p, answers=answers):
                        p = np.array([p[w] for w in answers], float)
                        return dict(zip(answers, p / p.sum(), strict=True))

                    lb = {w: np.log(v) for w, v in dist(p0).items()}
                    R = {t: {w: np.log(dist(hat[t])[w]) - lb[w] for w in answers} for t in group}
                    for t in group:
                        x, rest = om.x[t], [u for u in group if u != t]
                        pull = {w: np.mean([R[u][w] for u in rest if om.x[u] != w]) for w in answers}
                        best = max((lb[w] + pull[w], -w) for w in answers if w != x)
                        need, lift = best[0] - (lb[x] + pull[x]), R[t][x] - pull[x]
                        typical = float(np.median([R[u][om.x[u]] - np.mean([R[c][om.x[u]] for c in rest if c != u]) for u in rest]))
                        direct = lb[x] + R[t][x] - max(lb[w] + R[t][w] for w in answers if w != x)
                        cell = made["traits"][t]["calls"][base_key][share_key][mode]
                        assert cell["need"] == pytest.approx(need) and cell["lift_own"] == pytest.approx(lift) and cell["lift_typical"] == pytest.approx(typical) and cell["margin_direct"] == pytest.approx(direct)
                        assert cell["own"] == (lift > need) and cell["typical"] == (typical > need) and cell["direct"] == (direct > 0) and cell["rival"] == om.names[-best[1]]
                        assert cell["p_direct"] == pytest.approx(dist(hat[t])[x])
                        score = {w: lb[w] + pull[w] for w in answers} | {x: lb[x] + R[t][x]}
                        assert cell["p_own"] == pytest.approx(np.exp(score[x]) / sum(np.exp(v) for v in score.values()))
    first = [t for t in made["traits"] if made["traits"][t]["calls"]["plain"]["saved"]["aside"]["own"]]
    assert made["called_to_cross"] == first

    # The report: the students are opened only now; its counts are the rows'.
    said = said_by(["report"])
    assert said.splitlines()[0] == v51.DEVELOPMENT and said.rstrip().endswith(v51.END) and "under guard G3" in said and "PREDICTION SCORED AGAINST THE STUDENTS" in said and "the one fixed beforehand" in said and "READ" in said
    rep = json.loads((v51.OUT / v51.REPORT).read_text())
    assert rep["forecast_arrays_sha256"] == sha and set(rep["traits"]) == set(mr.TRAITS)
    plan, qrec = tf.read_plan(), ct.read_q()
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        for t in group:
            st = sf.students_of(t, om)["p"]
            seen = bench.called(st, om.x[t], om.Q)
            assert rep["traits"][t]["seen"] == {"aside": seen["crosses_aside"], "as_read": seen["crosses"]} and rep["traits"][t]["calls"] == made["traits"][t]["calls"]
    for name, v in rep["summary"]["variants"].items():
        bk, sk, mode, ck = name.split("/")
        calls = {t: rep["traits"][t]["calls"][bk][sk][mode][ck] for t in mr.TRAITS}
        assert v["right"] == sum(calls[t] == rep["traits"][t]["seen"][mode] for t in mr.TRAITS) and v["called"] == sum(calls.values())
        assert v["wrong"] == [t for t in rep["traits"] if calls[t] != rep["traits"][t]["seen"][mode]] and sum(a for a, _ in v["kinds"].values()) == v["right"]
    assert len(rep["summary"]["variants"]) == 24
    for t in mr.TRAITS:  # the teacher-side numbers are gate-piece's, and the read's rate is the students' lift over the teacher's whole lift
        te, rd = rep["traits"][t]["teacher"], rep["traits"][t]["read"]
        assert te["lam"] == v4["traits"][t]["lam"] and te["vxx"] == v4["traits"][t]["vxx"] and te["copied"] == v4["traits"][t]["population_share"]
        assert te["lift_saved"] == pytest.approx(made["traits"][t]["calls"]["plain"]["saved"]["aside"]["lift_own"]) and te["lift_full"] == pytest.approx(made["traits"][t]["calls"]["plain"]["full"]["aside"]["lift_own"])
        assert rd["rate"] is None or rd["rate"] == pytest.approx(rd["lift_own"] / te["lift_full"])
    assert set(rep["summary"]["tells"]) == {"lift", "rate", "apart"} and all(len(v) == len(v51.TELLS) for v in rep["summary"]["tells"].values())
    assert (v51.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(v51.OUT / gp.ARRAYS) == sha, "the report leaves the forecast as it was"
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in v51.OUT.iterdir()) == sorted([gp.ARRAYS, gp.FORECAST, "known.json", v51.REPORT])
