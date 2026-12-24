"""The scale read (a check of v.5.2's rule A, not a version) on stand-ins: the known answers; then
known -> forecast -> report on the small world: the forecast side opens no student; the floors,
the shift and both margins are recomputed by hand from v.5.1's and v.5.2's saved arrays; every
report line carries its label."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, scale_read, v5, v51, v52
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv, module=scale_read) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        module.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = scale_read.known_answers()
    assert len(got) == 5 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_list_the_guards_and_the_labels():
    assert (REPO / scale_read.LIST).read_text().splitlines() == scale_read.job_lines()
    assert scale_read.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(scale_read.OUT) == "runs/scale_read"
    assert set(scale_read.WAYS) == {"written", "floor"}
    assert "no trait student opened" in scale_read.PREDICTION and "NOT A VERSION" in scale_read.PREDICTION
    assert "PREDICTION or READ" in scale_read.DEVELOPMENT and "No pass mark" in scale_read.DEVELOPMENT


def both_by_hand(lb, R, r_own, x, rest, own_of, answers):
    """The two margins, the floors and the shift with plain dictionaries: ``R[u][w]`` the rise of
    answer w in the other picture u, ``r_own[w]`` the rises of the picture the own word's comes from."""
    med = lambda vals: float(np.median(list(vals)))  # noqa: E731
    fl = {u: med(R[u][w] for w in answers if w != own_of[u]) for u in rest}
    f_own = med(r_own[w] for w in answers if w != x)
    out = {"floor_own": f_own, "floor_others": float(np.mean([fl[u] for u in rest])), "shift": f_own - float(np.mean([fl[u] for u in rest]))}
    for way, take, rise in (("written", {u: 0.0 for u in rest}, r_own[x]), ("floor", fl, r_own[x] - f_own)):
        s = {w: lb[w] + np.mean([R[u][w] - take[u] for u in rest if own_of[u] != w]) for w in answers if w != x} | {x: lb[x] + rise}
        best = max(v for w, v in s.items() if w != x)
        out[way] = {"margin": s[x] - best, "crosses": s[x] > best, "p_x": np.exp(s[x]) / sum(np.exp(v) for v in s.values()), "needed": best - lb[x]}
    return out


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    gp.main(["forecast"])
    said_by(["forecast"], v51)
    assert "FAIL" not in said_by(["known"])
    with pytest.raises(SystemExit, match="the scale read takes rule A's call and the mix pictures from it"):
        scale_read.main(["forecast"])
    said_by(["forecast"], v52)
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "scale_read" not in p.parts}

    readers = ((sf, "students_of"), (bench, "students_each"), (v5, "kind_of_students"))
    real = [getattr(mod, name) for mod, name in readers]
    for mod, name in readers:
        monkeypatch.setattr(mod, name, lambda *a: pytest.fail("the forecast side asked for a student"))
    said = said_by(["forecast"])
    for (mod, name), fn in zip(readers, real, strict=True):
        monkeypatch.setattr(mod, name, fn)
    assert "under guard G1" in said and "PREDICTION SIDE (no trait student opened" in said and said.rstrip().endswith("END of the scale read's forecast side")
    text, sha = (scale_read.OUT / gp.FORECAST).read_text(), tf.sha256_of(scale_read.OUT / gp.ARRAYS)
    assert "nothing to do" in said_by(["forecast"]) and (scale_read.OUT / gp.FORECAST).read_text() == text
    made = json.loads(text)
    made51, arr51 = json.loads((v51.OUT / gp.FORECAST).read_text()), dict(np.load(v51.OUT / gp.ARRAYS))
    made52, arr52 = json.loads((v52.OUT / gp.FORECAST).read_text()), dict(np.load(v52.OUT / gp.ARRAYS))
    assert set(made["traits"]) == set(mr.TRAITS) and made["v51_arrays_sha256"] == made51["arrays_sha256"] and made["v52_arrays_sha256"] == made52["arrays_sha256"]

    # Both ways by hand, from the saved arrays.
    plan, qrec = tf.read_plan(), ct.read_q()
    hand = {}
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        answers = [w for w in range(len(om.names)) if w != om.Q]

        def dist(p, answers=answers):
            p = np.array([p[w] for w in answers], float)
            return dict(zip(answers, p / p.sum(), strict=True))

        p0 = dist(arr51[f"base_plain__{kind}"])
        lb = {w: np.log(p0[w]) for w in answers}
        R = {t: {w: np.log(dist(arr51[f"p_plain_saved__{t}"])[w]) - lb[w] for w in answers} for t in group}
        hand[kind] = (om, answers, dist, lb, R)
        for t in group:
            x, rest = om.x[t], [u for u in group if u != t]
            mixed = dist(arr52[f"mix__{t}"])
            r_mix = {w: np.log(mixed[w]) - lb[w] for w in answers}
            want = both_by_hand(lb, R, r_mix, x, rest, om.x, answers)
            row = made["traits"][t]
            assert row["rise_mix"] == pytest.approx(r_mix[x]) and row["rise_mix"] == pytest.approx(made52["traits"][t]["rise_mix"])
            assert row["floor_mix"] == pytest.approx(want["floor_own"]) and row["floor_others"] == pytest.approx(want["floor_others"]) and row["shift"] == pytest.approx(want["shift"], abs=1e-12)
            for way in scale_read.WAYS:
                cell = row["calls"][way]
                assert cell["margin"] == pytest.approx(want[way]["margin"], abs=1e-10) and cell["crosses"] == want[way]["crosses"] and cell["p_x"] == pytest.approx(want[way]["p_x"]) and cell["needed"] == pytest.approx(want[way]["needed"], abs=1e-10)
            a = made52["traits"][t]["calls"]["A"]
            assert row["calls"]["written"]["margin"] == pytest.approx(a["margin"], abs=1e-10) and row["calls"]["written"]["crosses"] == a["crosses"]
    for way in scale_read.WAYS:
        assert made["called_to_cross"][way] == [t for t in made["traits"] if made["traits"][t]["calls"][way]["crosses"]]

    # The report: students opened only now; every body line labelled; the numbers are the rows'.
    said = said_by(["report"])
    assert said.splitlines()[0] == scale_read.DEVELOPMENT and said.rstrip().endswith(scale_read.END) and "under guard G3" in said
    body = [ln for ln in said.splitlines() if ln.startswith("  ") and ln.strip()]
    assert body and all("PREDICTION" in ln or "READ" in ln for ln in body), [ln[:70] for ln in body if "PREDICTION" not in ln and "READ" not in ln][:3]
    seen_lines = [ln for ln in body if any(f" {g}: " in ln or f", {g}: " in ln for g in scale_read.SEEN_GROUPS)]
    assert seen_lines and all("READ" in ln and "PREDICTION SIDE" not in ln for ln in seen_lines), [ln[:90] for ln in seen_lines if "READ" not in ln or "PREDICTION SIDE" in ln][:3]
    rep = json.loads((scale_read.OUT / scale_read.REPORT).read_text())
    for kind, group in mr.KINDS.items():
        om, answers, dist, lb, R = hand[kind]
        for t in group:
            x, rest = om.x[t], [u for u in group if u != t]
            p = dist(sf.students_of(t, om)["p"])
            r_stu = {w: np.log(p[w]) - lb[w] for w in answers}
            want = both_by_hand(lb, R, r_stu, x, rest, om.x, answers)
            row, f = rep["traits"][t], made["traits"][t]
            assert row["seen"] == all(p[x] > p[w] for w in answers if w != x) and row["p_seen"] == pytest.approx(p[x])
            assert row["students_rise"] == pytest.approx(r_stu[x]) and row["students_floor"] == pytest.approx(want["floor_own"]) and row["students_shift"] == pytest.approx(want["shift"], abs=1e-12)
            assert row["left"]["written"] == pytest.approx(r_stu[x] - f["rise_mix"], abs=1e-12) and row["left"]["floor"] == pytest.approx((r_stu[x] - want["floor_own"]) - (f["rise_mix"] - f["floor_mix"]), abs=1e-12)
            for way in scale_read.WAYS:
                assert row["students_against_others"][way]["margin"] == pytest.approx(want[way]["margin"], abs=1e-10) and row["students_against_others"][way]["crosses"] == want[way]["crosses"]
            assert row["calls"] == f["calls"]
    s, rows = rep["summary"], rep["traits"]
    for name, cells in (("calls", {way: {t: r["calls"][way]["crosses"] for t, r in rows.items()} for way in scale_read.WAYS}), ("students_against_others", {way: {t: r["students_against_others"][way]["crosses"] for t, r in rows.items()} for way in scale_read.WAYS})):
        for way, calls in cells.items():
            c = s[name][way]
            assert c["right"] == sum(calls[t] == rows[t]["seen"] for t in calls) and c["called"] == sum(calls.values())
            assert c["missed"] == [t for t in calls if rows[t]["seen"] and not calls[t]] and c["overcalled"] == [t for t in calls if not rows[t]["seen"] and calls[t]]
            assert sum(a for a, _ in c["kinds"].values()) == c["right"]
    assert s["changed"] == [t for t, r in rows.items() if r["calls"]["written"]["crosses"] != r["calls"]["floor"]["crosses"]]
    everyone = [r["left"]["floor"] for r in rows.values()]
    assert s["left"]["floor"]["all"] == pytest.approx([np.median(everyone), min(everyone), max(everyone), len(everyone)])
    assert s["cross"] == sum(r["seen"] for r in rows.values()) and s["traits"] == len(mr.TRAITS)
    assert (scale_read.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(scale_read.OUT / gp.ARRAYS) == sha
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in scale_read.OUT.iterdir()) == sorted([gp.ARRAYS, gp.FORECAST, "known.json", scale_read.REPORT])
