"""v.5.2 (a prediction) on stand-ins: the known answers; then known -> forecast -> report on the
small world: the forecast opens no student; both rules are recomputed by hand from v.5.1's saved
arrays, v.3's mix and the like words; every report line carries its label."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, v5, v5c, v51, v52
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_gate_piece import probs
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv, module=v52) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        module.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = v52.known_answers()
    assert len(got) == 5 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_list_the_guards_and_what_is_fixed():
    assert (REPO / v52.LIST).read_text().splitlines() == v52.job_lines()
    assert v52.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(v52.OUT) == "runs/v52"
    assert v52.FIXED == ("A", "B_tau_1") and set(v52.RULES) == {"A", "B_tau_1", "B_tau_0.75", "B_tau_0.5", "B_tau_0.25"}
    assert "no trait student opened" in v52.PREDICTION and "PREDICTION SCORED or READ" in v52.DEVELOPMENT


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    gp.main(["forecast"])
    assert "FAIL" not in said_by(["known"])
    with pytest.raises(SystemExit, match="v.5.2 keeps v.5.1's account of the other answers"):
        v52.main(["forecast"])
    said_by(["forecast"], v51)
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "v52" not in p.parts}

    readers = ((sf, "students_of"), (bench, "students_each"), (v5, "kind_of_students"))
    real = [getattr(mod, name) for mod, name in readers]
    for mod, name in readers:
        monkeypatch.setattr(mod, name, lambda *a: pytest.fail("the forecast asked for a student"))
    said = said_by(["forecast"])
    for (mod, name), fn in zip(readers, real, strict=True):
        monkeypatch.setattr(mod, name, fn)
    assert "under guard G1" in said and "PREDICTION (no trait student opened" in said and said.rstrip().endswith("END of the v.5.2 forecast")
    text, sha = (v52.OUT / gp.FORECAST).read_text(), tf.sha256_of(v52.OUT / gp.ARRAYS)
    assert "nothing to do" in said_by(["forecast"]) and (v52.OUT / gp.FORECAST).read_text() == text
    made, mine = json.loads(text), dict(np.load(v52.OUT / gp.ARRAYS))
    made51, arr51 = json.loads((v51.OUT / gp.FORECAST).read_text()), dict(np.load(v51.OUT / gp.ARRAYS))
    assert set(made["traits"]) == set(mr.TRAITS) and made["fixed"] == ["A", "B_tau_1"] and made["v51_arrays_sha256"] == made51["arrays_sha256"]

    # Both rules by hand.
    record, saved = sf.frozen_forecast()
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        n, Q = len(om.names), om.Q
        answers = [w for w in range(n) if w != Q]
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])

        def dist(p, answers=answers):
            p = np.array([p[w] for w in answers], float)
            return dict(zip(answers, p / p.sum(), strict=True))

        p0 = dist(arr51[f"base_plain__{kind}"])
        lb = {w: np.log(p0[w]) for w in answers}
        R = {t: {w: np.log(dist(arr51[f"p_plain_saved__{t}"])[w]) - lb[w] for w in answers} for t in group}
        for t in group:
            x, rest = om.x[t], [u for u in group if u != t]
            moved = {w: lb[w] + np.mean([R[u][w] for u in rest if om.x[u] != w]) for w in answers}
            got = gp.pieces_of(t, om, lists, a, field, owners, float(record["nu"]), saved[f"p_forecast__{t}"])
            p_mix = probs(b + got["m"], om.groups)
            assert np.allclose(mine[f"mix__{t}"], p_mix, atol=1e-12)
            rise_mix, rise_own = np.log(dist(p_mix)[x]) - lb[x], R[t][x]
            row = made["traits"][t]
            first = made51["traits"][t]["calls"]["plain"]["saved"]["aside"]
            assert row["rise_mix"] == pytest.approx(rise_mix) and row["rise_51"] == pytest.approx(rise_own) and row["behind"] == pytest.approx(first["need"]) and row["best_other"] == first["rival"]
            members, sel = lists["members"], lists["traits"][t]
            pop = [i for i in range(len(members)) if i not in set(sel["excluded"])]
            like, _ = gp.like_and_drawn(sf.saved_digits(t)[0], got["z"]["forms"])
            bundle = []
            for i in like:
                y = members[pop[i]]["cand"]
                if y is not None and y not in (x, Q) and y not in bundle:
                    bundle.append(y)
            assert row["bundle"] == [om.names[y] for y in bundle] and row["bundle_n"] == len(bundle)
            if bundle:
                assert row["sharpness"] == pytest.approx(p0[x] / (p0[x] + sum(p0[y] for y in bundle))) and row["top_of_bundle"] == all(p0[x] > p0[y] for y in bundle)
            else:
                assert row["sharpness"] is None and not row["calls"]["B_tau_1"]["crosses"]
            # rule A
            sA = dict(moved) | {x: lb[x] + rise_mix}
            bestA = max(v for w, v in sA.items() if w != x)
            cell = row["calls"]["A"]
            assert cell["margin"] == pytest.approx(sA[x] - bestA) and cell["crosses"] == (sA[x] > bestA) and cell["p_x"] == pytest.approx(np.exp(sA[x]) / sum(np.exp(v) for v in sA.values()))
            # rule B at every tau
            for tau in v52.TAUS:
                sB = dict(moved) | {x: lb[x] + rise_own} | {y: lb[y] + tau * rise_own for y in bundle}
                bestB = max(v for w, v in sB.items() if w != x)
                cell = row["calls"][f"B_tau_{tau:g}"]
                if bundle:
                    assert cell["margin"] == pytest.approx(sB[x] - bestB) and cell["crosses"] == (sB[x] > bestB)
                else:
                    assert cell["crosses"] is False and cell["margin"] is None
                assert cell["p_x"] == pytest.approx(np.exp(sB[x]) / sum(np.exp(v) for v in sB.values()))
    for key in v52.RULES:
        assert made["called_to_cross"][key] == [t for t in made["traits"] if made["traits"][t]["calls"][key]["crosses"]]

    # The report: students opened only now; every body line labelled; the counts are the rows'.
    said = said_by(["report"])
    assert said.splitlines()[0] == v52.DEVELOPMENT and said.rstrip().endswith(v52.END) and "under guard G3" in said
    body = [ln for ln in said.splitlines() if ln.startswith("  ") and ln.strip()]
    assert body and all("PREDICTION" in ln or "READ" in ln for ln in body), [ln[:70] for ln in body if "PREDICTION" not in ln and "READ" not in ln][:3]
    rep = json.loads((v52.OUT / v52.REPORT).read_text())
    plan, qrec = tf.read_plan(), ct.read_q()
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        answers = [w for w in range(len(om.names)) if w != om.Q]
        p0 = arr51[f"base_plain__{kind}"]
        for t in group:
            x, st = om.x[t], sf.students_of(t, om)["p"]
            p = {w: st[w] / sum(st[v] for v in answers) for w in answers}
            row = rep["traits"][t]
            assert row["seen"] == all(p[x] > p[w] for w in answers if w != x) and row["p_seen"] == pytest.approx(p[x])
            assert row["students_rise"] == pytest.approx(np.log(p[x]) - np.log(p0[x] / sum(p0[v] for v in answers)))
            assert row["call_51"] == made51["traits"][t]["calls"]["plain"]["saved"]["aside"]["own"] and row["calls"] == made["traits"][t]["calls"]
    s = rep["summary"]
    for key in (*v52.RULES, "v51"):
        calls = {t: (r["call_51"] if key == "v51" else r["calls"][key]["crosses"]) for t, r in rep["traits"].items()}
        c = s["calls"][key]
        assert c["right"] == sum(calls[t] == rep["traits"][t]["seen"] for t in calls) and c["called"] == sum(calls.values())
        assert c["missed"] == [t for t in calls if rep["traits"][t]["seen"] and not calls[t]] and c["overcalled"] == [t for t in calls if not rep["traits"][t]["seen"] and calls[t]]
        assert sorted(c["wrong"]) == sorted(c["missed"] + c["overcalled"]) and sum(a for a, _ in c["kinds"].values()) == c["right"]
    assert (v52.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(v52.OUT / gp.ARRAYS) == sha
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in v52.OUT.iterdir()) == sorted([gp.ARRAYS, gp.FORECAST, "known.json", v52.REPORT])
    assert v5c is not None
