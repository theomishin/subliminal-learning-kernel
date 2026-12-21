"""v4.2 on stand-ins: the one change on planted arrays, and known -> forecast -> report on
contest-forecast's small world after smooth-forecast's and gate-piece's own stages, with every
trait recomputed by hand."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import cone, v42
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


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        v42.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = v42.known_answers()
    assert len(got) == 6 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_change_leaves_its_inputs_alone_and_moves_every_event():
    rng = np.random.default_rng(7)
    field, m, a_x = (rng.normal(0, 1, (5, 9)) for _ in range(3))
    before = field.copy(), m.copy(), a_x.copy()
    got = v42.blended_all(field, m, a_x, 0.6)
    for q in range(5):
        for e in range(9):
            assert got[q, e] == pytest.approx(field[q, e] + 0.4 * m[q, e] + 0.6 * a_x[q, e])
    assert all(np.array_equal(a, b) for a, b in zip(before, (field, m, a_x), strict=True))


def test_the_list_is_the_codes_own():
    assert (REPO / v42.LIST).read_text() == "\n".join(v42.job_lines()) + "\n"
    assert v42.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(v42.OUT) == "runs/v42"


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    said_by(["known"])
    with pytest.raises(SystemExit, match="v4.2 reads v.4's shares from it"):
        v42.main(["forecast"])
    gp.main(["forecast"])
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "v42" not in p.parts}
    traits = list(mr.TRAITS)

    # A saved v.4 that is not what v.4's own arithmetic gives is caught, and nothing is written.
    # (The small world's P(trait) is about 1e-13, so a wrong share alone would not show there.)
    real = v42.v4_on_disk
    made4, arrays4 = real()
    first = f"p_P__{traits[0]}"
    monkeypatch.setattr(v42, "v4_on_disk", lambda: (made4, {**arrays4, first: arrays4[first] + 1e-6}))
    with pytest.raises(SystemExit, match=f"STOP: v.4 of {traits[0]} : computed again"):
        v42.main(["forecast"])
    monkeypatch.setattr(v42, "v4_on_disk", real)
    assert not (v42.OUT / gp.FORECAST).exists()

    # No student is opened by the forecast.
    students = sf.students_of
    monkeypatch.setattr(sf, "students_of", lambda *a: pytest.fail("the forecast asked for a student"))
    said_by(["forecast"])
    monkeypatch.setattr(sf, "students_of", students)
    assert "nothing to do" in said_by(["forecast"])
    made, mine = json.loads((v42.OUT / gp.FORECAST).read_text()), dict(np.load(v42.OUT / gp.ARRAYS))
    assert set(made["traits"]) == set(traits) and made["predictions"] == list(v42.PREDICTIONS) and max(made["v3_largest_gap"], made["v4_largest_gap"]) < 1e-9

    said = said_by(["report"])
    assert said.splitlines()[0] == v42.DEVELOPMENT and said.rstrip().endswith(v42.END) and "THE PREDICTIONS WRITTEN BEFORE THE RUN" in said
    report = json.loads((v42.OUT / "report.json").read_text())
    rows, check, saved = report["traits"], json.loads((ct.OUT / "check.json").read_text())["traits"], dict(np.load(sf.OUT / sf.ARRAYS))
    plan, qrec = tf.read_plan(), ct.read_q()
    moved = 0
    for trait in traits:  # by hand, from the files and smooth-forecast's saved weights
        kind = tf.kind_of(trait)
        om, lists, row = ct.Omega(kind, plan, qrec), sf.read_members(kind), rows[trait]
        members, own = lists["members"], lists["traits"][trait]
        pop = [i for i in range(len(members)) if i not in own["excluded"]]
        b = ct.teacher_logmass(om, "0000")
        field = np.mean([om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))) for sd in ct.SEEDS], 0)

        def answers(i, om=om, members=members, kind=kind, b=b):
            if members[i]["model"] is not None:
                return ct.teacher_logmass(om, members[i]["model"]) - b
            q = dict(np.load(sf.answers_file(kind)))
            return om.logmass(q["words_lp"], q["keep_lp"]) - b

        m = sf.change_apart(saved[f"weights__{trait}"], np.stack([answers(i) for i in pop]), om.groups, sf.owners_of(members, om.names)[pop])
        lam, x = made4["traits"][trait]["lam"], om.x[trait]
        a_x = answers(own["own"])
        off = (b <= np.log(1e-30) + 1e-3) | (a_x + b <= np.log(1e-30) + 1e-3)
        off[:, om.groups[x]] = False
        assert row["floored"] == off.sum() and row["raw_p_x"] == pytest.approx(probs(field + (1 - lam) * m + lam * a_x, om.groups)[x])
        p = probs(field + (1 - lam) * m + lam * np.where(off, m, a_x), om.groups)
        assert np.allclose(mine[f"p_v42__{trait}"], p, rtol=1e-9, atol=1e-14) and row["v42_p_x"] == pytest.approx(p[x]) and row["lam"] == lam
        assert row["v42_crosses"] == bool(p[x] > np.delete(p, x).max()) and row["v42_crosses_aside"] == bool(p[x] > np.delete(p, [x, om.Q]).max())
        assert (row["students_crosses"], row["students_p_x"], row["students_top"]) == (check[trait]["students_pooled_cross"], pytest.approx(check[trait]["p_x"]["students_pooled"]), check[trait]["top"]["students_pooled"])
        assert row["v2_crosses"] == check[trait]["predicted_crosses"] and row["v3_p_x"] == pytest.approx(saved[f"p_forecast__{trait}"][x]) and row["v4_p_x"] == pytest.approx(arrays4[f"p_G__{trait}"][x])
        moved += not np.allclose(p, arrays4[f"p_P__{trait}"], rtol=1e-6)
    assert moved == len(traits), "v4.2 is another forecast than v.4 for every trait"
    for r in v42.RULES:
        assert report["summary"]["calls"][r]["same"] == sum(rows[t][f"{r}_crosses"] == rows[t]["students_crosses"] for t in traits)
        d = [rows[t][f"{r}_p_x_aside"] - rows[t]["students_p_x_aside"] for t in traits]
        assert report["summary"]["size"][r]["all"] == {"gap": pytest.approx(np.mean(np.abs(d))), "lean": pytest.approx(np.mean(d))}
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in v42.OUT.iterdir()) == ["forecast.json", "forecast.npz", "known.json", "report.json"]
    cone.save_arrays(v42.OUT / gp.ARRAYS, **{k: v[::-1] for k, v in mine.items()})
    with pytest.raises(SystemExit, match="it is not the file"):
        v42.main(["report"])
