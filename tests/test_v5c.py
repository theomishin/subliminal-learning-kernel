"""v.5.C on stand-ins: the known answers; then known -> forecast -> report on the small world:
the forecast opens no student and holds no rate; the rate, the students' lifts and every call
are recomputed by hand; the rate is written once and never refitted."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, v5, v5c, v51
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv, module=v5c) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        module.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = v5c.known_answers()
    assert len(got) == 5 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_list_the_guards_and_the_labels():
    assert (REPO / v5c.LIST).read_text().splitlines() == v5c.job_lines()
    assert v5c.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(v5c.OUT) == "runs/v5c"
    assert "NO RATE" in v5c.PREDICTION and "makes no call" in v5c.PREDICTION and "THE RATE IS A READ" in v5c.DEVELOPMENT
    with pytest.raises(SystemExit, match="the size B of owl : the digits' change is None"):
        v5c.size_b(None, 0.5, "owl")
    assert v5c.size_b(100.0, float("nan")) == 0.0 and v5c.size_b(100.0, None) == 0.0
    with pytest.raises(SystemExit, match="no trait to take it from"):
        v5c.rate_of([None, float("nan")])


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    gp.main(["forecast"])
    assert "FAIL" not in said_by(["known"])
    with pytest.raises(SystemExit, match="v.5.C reads v.5.1's base and pull from it"):
        v5c.main(["forecast"])
    said_by(["forecast"], v51)
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "v5c" not in p.parts}

    # The teacher-side half opens no student and holds no rate and no call.
    readers = (sf.students_of, bench.students_each, v5.kind_of_students)
    for mod, name in ((sf, "students_of"), (bench, "students_each"), (v5, "kind_of_students")):
        monkeypatch.setattr(mod, name, lambda *a: pytest.fail("the forecast asked for a student"))
    said = said_by(["forecast"])
    for (mod, name), real in zip(((sf, "students_of"), (bench, "students_each"), (v5, "kind_of_students")), readers, strict=True):
        monkeypatch.setattr(mod, name, real)
    assert "under guard G1" in said and "It holds NO RATE" in said and said.rstrip().endswith("END of the v.5.C forecast")
    text, sha = (v5c.OUT / gp.FORECAST).read_text(), tf.sha256_of(v5c.OUT / gp.ARRAYS)
    assert "nothing to do" in said_by(["forecast"]) and (v5c.OUT / gp.FORECAST).read_text() == text
    made, mine = json.loads(text), dict(np.load(v5c.OUT / gp.ARRAYS))
    made51, v4 = json.loads((v51.OUT / gp.FORECAST).read_text()), json.loads((gp.OUT / gp.FORECAST).read_text())
    assert set(made["traits"]) == set(mr.TRAITS) and made["v51_arrays_sha256"] == made51["arrays_sha256"]
    for t, r in made["traits"].items():
        assert not any("rate" in key or "call" in key or "cross" in key for key in r), "the forecast holds no rate and no call"
        first = made51["traits"][t]["calls"]["plain"]["saved"]["aside"]
        assert r["B"] == pytest.approx(v4["traits"][t]["vxx"] * v4["traits"][t]["like_share"]) and r["need"] == pytest.approx(first["need"]) and r["lift_51"] == pytest.approx(first["lift_own"]) and r["rival"] == first["rival"]
    assert made["order"] == sorted(made["traits"], key=lambda t: -made["traits"][t]["B"])

    # The report: the students' lift, the rates and every call by hand.
    said = said_by(["report"])
    assert said.splitlines()[0] == v5c.DEVELOPMENT and said.rstrip().endswith(v5c.END) and "under guard G3" in said
    body = [ln for ln in said.splitlines() if ln.startswith("  ") and ln.strip()]
    assert body and all("PREDICTION" in ln or "READ" in ln for ln in body), [ln[:60] for ln in body if "PREDICTION" not in ln and "READ" not in ln][:3]
    rep, rate = json.loads((v5c.OUT / v5c.REPORT).read_text()), json.loads((v5c.OUT / v5c.RATE).read_text())
    plan, qrec = tf.read_plan(), ct.read_q()
    ratio, kind_of = {}, {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        answers = [w for w in range(len(om.names)) if w != om.Q]
        p0 = mine[f"lb__{kind}"]
        for t in group:
            x, st = om.x[t], sf.students_of(t, om)["p"]
            p = {w: st[w] / sum(st[v] for v in answers) for w in answers}
            rise = np.log(p[x]) - p0[x]
            lift = rise - mine[f"pull__{t}"][x]
            row = rep["traits"][t]
            assert row["students_rise"] == pytest.approx(rise) and row["students_lift"] == pytest.approx(lift) and row["seen"] == all(p[x] > p[w] for w in answers if w != x)
            ratio[t], kind_of[t] = lift / made["traits"][t]["B"], kind
            assert row["ratio"] == pytest.approx(ratio[t])
    c_all = float(np.median(list(ratio.values())))
    assert rate["all"] == pytest.approx(c_all) and rep["rate"] == rate
    for kind in mr.KINDS:
        c_out = float(np.median([v for t, v in ratio.items() if kind_of[t] != kind]))
        assert rate["out"][kind] == pytest.approx(c_out)
        for t in mr.KINDS[kind]:
            row, f = rep["traits"][t], made["traits"][t]
            assert row["lift_out"] == pytest.approx(c_out * f["B"]) and row["call_out"] == (c_out * f["B"] > f["need"]) and row["call_all"] == (c_all * f["B"] > f["need"])
            assert row["call_students"] == (row["students_lift"] > f["need"]) and row["call_51"] == made51["traits"][t]["calls"]["plain"]["saved"]["aside"]["own"]
    for key, v in rep["summary"]["calls"].items():
        assert v["right"] == sum(r[key] == r["seen"] for r in rep["traits"].values()) and v["wrong"] == [t for t, r in rep["traits"].items() if r[key] != r["seen"]]
    assert set(rep["summary"]["order"]) == {name for name, _ in v5c.SIZES}

    # The rate is written once: a second report reads it back and does not refit it, even if the students' numbers were to change.
    monkeypatch.setattr(v5c, "rates_of", lambda *a: pytest.fail("the rate was fitted a second time"))
    said_by(["report"])
    assert rate["forecast_sha256"] == tf.sha256_of(v5c.OUT / gp.FORECAST) and "READ, NOT A PREDICTION" in rate["what"] and "READ" in rep["what"]
    assert json.loads((v5c.OUT / v5c.RATE).read_text()) == rate and (v5c.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(v5c.OUT / gp.ARRAYS) == sha
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in v5c.OUT.iterdir()) == sorted([gp.ARRAYS, gp.FORECAST, "known.json", v5c.RATE, v5c.REPORT])
