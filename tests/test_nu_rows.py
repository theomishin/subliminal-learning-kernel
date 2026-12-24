"""nu from each teacher's own held-out rows (a check on the fifty, not a version) on stand-ins:
the known answers; then known -> forecast -> report on the small world: the forecast side opens
no student; the way 'before' is v.5.1's and v.5.2's forecast on disk; every trait's nu, its
held-out share, the mix, the share lam and rule A's margin are recomputed by hand from the saved
digits and arrays; every report line carries its label."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, nu_rows, v5, v51, v52
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv, module=nu_rows) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        module.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = nu_rows.known_answers()
    assert len(got) == 5 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_list_the_guards_and_the_labels():
    assert (REPO / nu_rows.LIST).read_text().splitlines() == nu_rows.job_lines()
    assert nu_rows.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(nu_rows.OUT) == "runs/nu_rows"
    assert list(nu_rows.WAYS) == ["before", "bundle", "all"]
    assert "no trait student opened" in nu_rows.PREDICTION and "NOT A VERSION" in nu_rows.PREDICTION
    assert "PREDICTION or READ" in nu_rows.DEVELOPMENT and "No pass mark" in nu_rows.DEVELOPMENT


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    gp.main(["forecast"])
    said_by(["forecast"], v51)
    said_by(["forecast"], v52)
    assert "FAIL" not in said_by(["known"])
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "nu_rows" not in p.parts}

    readers = ((sf, "students_of"), (bench, "students_each"), (v5, "kind_of_students"))
    real = [getattr(mod, name) for mod, name in readers]
    for mod, name in readers:
        monkeypatch.setattr(mod, name, lambda *a: pytest.fail("the forecast side asked for a student"))
    said = said_by(["forecast"])
    for (mod, name), fn in zip(readers, real, strict=True):
        monkeypatch.setattr(mod, name, fn)
    assert "under guard G1" in said and "PREDICTION SIDE (no trait student opened" in said and said.rstrip().endswith("END of the nu-rows forecast side")
    text, sha = (nu_rows.OUT / gp.FORECAST).read_text(), tf.sha256_of(nu_rows.OUT / gp.ARRAYS)
    assert "nothing to do" in said_by(["forecast"]) and (nu_rows.OUT / gp.FORECAST).read_text() == text
    made, mine = json.loads(text), dict(np.load(nu_rows.OUT / gp.ARRAYS))
    made51, arr51 = json.loads((v51.OUT / gp.FORECAST).read_text()), dict(np.load(v51.OUT / gp.ARRAYS))
    made52 = json.loads((v52.OUT / gp.FORECAST).read_text())
    v4 = json.loads((gp.OUT / gp.FORECAST).read_text())
    assert set(made["traits"]) == set(mr.TRAITS) and made["v51_arrays_sha256"] == made51["arrays_sha256"] and made["v52_arrays_sha256"] == made52["arrays_sha256"]
    record, _saved = sf.frozen_forecast()
    nu0 = float(record["nu"])
    assert made["nu_frozen"] == nu0

    grid = np.arange(nu_rows.E_LOW, nu_rows.E_HIGH + nu_rows.E_STEP / 2, nu_rows.E_STEP)
    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        from slk import contest as ct

        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])
        pool = bench.Pool(om.groups, field.shape[-1])
        answers = [w for w in range(len(om.names)) if w != om.Q]

        def dist(p, answers=answers):
            p = np.array([p[w] for w in answers], float)
            return dict(zip(answers, p / p.sum(), strict=True))

        p0d = dist(pool.p(b))
        lb = {w: np.log(p0d[w]) for w in answers}
        assert np.allclose(mine[f"grid__{kind}"], grid)
        for t in group:
            row, x = made["traits"][t], om.x[t]
            z = tf.load_npz(sf.tilt_file(t))
            s = tm.scaled(1.0, int(z["places_sample"]), int(z["places_full"]))
            U, p0 = sf.centred(np.asarray(z["logp"], np.float64), z["logp0"])
            ux, _ = sf.centred(np.asarray(z["logp_own"], np.float64), z["logp0"])
            V, vx, half = U - U.mean(0), ux - U.mean(0), sf.halves(z["place_row"])
            vxx = sf.inner(vx, vx, p0, s)
            assert row["vxx"] == pytest.approx(vxx) and row["nu_own"] > 0 and row["nu_frozen"] == nu0
            # the held-out share by smooth-forecast's own function: at the frozen nu, at the trait's own, and along the saved curve
            assert row["share_at_frozen"] == pytest.approx(sf.crossfit_share(V, vx, p0, s, nu0, half)["share"], abs=1e-9)
            assert row["share_at_own"] == pytest.approx(sf.crossfit_share(V, vx, p0, s, row["nu_own"], half)["share"], abs=1e-9)
            curve = mine[f"curve__{t}"]
            for n in range(0, len(grid), 15):
                assert curve[n] == pytest.approx(sf.crossfit_share(V, vx, p0, s, vxx * 10.0 ** grid[n], half)["share"], abs=1e-7)
            assert row["share_at_own"] >= curve.max() - 1e-9
            assert row["edge"] == ("low" if int(np.argmax(curve)) == 0 else "high" if int(np.argmax(curve)) == len(grid) - 1 else None)
            assert row["nu_own"] == pytest.approx(vxx * row["nu_own_over_size"])
            # 'before' is the forecasts on disk
            w = row["ways"]
            a52 = made52["traits"][t]["calls"]["A"]
            a51 = made51["traits"][t]["calls"]["plain"]["saved"]["aside"]
            assert w["before"]["v52"]["margin"] == pytest.approx(a52["margin"], abs=1e-10) and w["before"]["v52"]["crosses"] == a52["crosses"] and w["before"]["rise_mix"] == pytest.approx(made52["traits"][t]["rise_mix"], abs=1e-10)
            assert w["before"]["v51"]["margin"] == pytest.approx(a51["margin_own"], abs=1e-10) and w["before"]["v51"]["crosses"] == a51["own"]
            assert w["before"]["lam"] == pytest.approx(v4["traits"][t]["lam"]) and w["bundle"]["lam"] == w["before"]["lam"]
            # 'bundle': the saved shares, so v.5.1's own predicted students; 'all': lam by hand
            assert np.allclose(mine[f"p51_bundle__{t}"], arr51[f"p_plain_saved__{t}"], atol=1e-12) and np.allclose(mine[f"p51_before__{t}"], arr51[f"p_plain_saved__{t}"], atol=1e-12)
            left = vxx * (1.0 - float(np.clip(row["share_at_own"], 0.0, 1.0)))
            assert w["all"]["lam"] == pytest.approx(left / (left + row["nu_own"]))
            # the mix at the trait's own nu by hand: c = (K + nu I)^-1 k on every row, then v.3's change
            pop = [i for i in range(len(lists["members"])) if i not in set(lists["traits"][t]["excluded"])]
            c = sf.weights(sf.gram(V, p0, s), sf.against(V, vx, p0, s), row["nu_own"])
            p_mix = pool.p(np.asarray(b, np.float64) + sf.change_apart(c, a[pop], om.groups, owners[pop]))
            assert np.allclose(mine[f"mix_all__{t}"], p_mix, atol=1e-10) and np.allclose(mine[f"mix_bundle__{t}"], p_mix, atol=1e-10)
        # rule A's margin by hand, both new ways: the own word on the mix's rise against the other answers as the kind's other predicted students move them
        for way in ("bundle", "all"):
            R = {t: {v: np.log(dist(mine[f"p51_{way}__{t}"])[v]) - lb[v] for v in answers} for t in group}
            for t in group:
                x, rest = om.x[t], [u for u in group if u != t]
                r_mix = np.log(dist(mine[f"mix_{way}__{t}"])[x]) - lb[x]
                best = max(lb[v] + np.mean([R[u][v] for u in rest if om.x[u] != v]) for v in answers if v != x)
                cell = made["traits"][t]["ways"][way]
                assert cell["rise_mix"] == pytest.approx(r_mix, abs=1e-10) and cell["v52"]["margin"] == pytest.approx(lb[x] + r_mix - best, abs=1e-9) and cell["v52"]["crosses"] == (lb[x] + r_mix > best)
                assert cell["needed"] == pytest.approx(best - lb[x], abs=1e-9)
    for way in nu_rows.WAYS:
        for rule in ("v52", "v51"):
            assert sorted(made["called_to_cross"][way][rule]) == sorted(t for t in made["traits"] if made["traits"][t]["ways"][way][rule]["crosses"])

    # The report: students opened only now; every body line labelled; the students' numbers by hand.
    said = said_by(["report"])
    assert said.splitlines()[0] == nu_rows.DEVELOPMENT and said.rstrip().endswith(nu_rows.END) and "under guard G3" in said
    body = [ln for ln in said.splitlines() if ln.startswith("  ") and ln.strip()]
    assert body and all("PREDICTION" in ln or "READ" in ln for ln in body), [ln[:70] for ln in body if "PREDICTION" not in ln and "READ" not in ln][:3]
    agree_lines = [ln for ln in body if nu_rows.AGREE in ln]
    assert agree_lines and all(ln.strip().startswith("READ") for ln in agree_lines)
    rep = json.loads((nu_rows.OUT / nu_rows.REPORT).read_text())
    plan, qrec = tf.read_plan(), ct.read_q()
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        answers = [w for w in range(len(om.names)) if w != om.Q]
        for t in group:
            x, row = om.x[t], rep["traits"][t]
            each = bench.students_each(t, om)
            per = [np.array([p[w] for w in answers]) / sum(p[w] for w in answers) for p in each]
            crossing = [bool(q[answers.index(x)] > max(v for n, v in enumerate(q) if answers[n] != x)) for q in per]
            assert row["seeds_crossing"] == sum(crossing) and row["seeds_agree"] == (sum(crossing) in (0, len(crossing)))
            assert row["each_p"] == pytest.approx([float(q[answers.index(x)]) for q in per])
            pooled = each.mean(0)
            q = np.array([pooled[w] for w in answers]) / sum(pooled[w] for w in answers)
            assert row["p_seen"] == pytest.approx(float(q[answers.index(x)])) and row["seen"] == bool(q[answers.index(x)] > max(v for n, v in enumerate(q) if answers[n] != x))
            assert row["ways"] == made["traits"][t]["ways"] and row["nu_own"] == made["traits"][t]["nu_own"]
    s, rows = rep["summary"], rep["traits"]
    agree = [t for t, r in rows.items() if r["seeds_agree"]]
    assert sorted(s["agree"]) == sorted(agree) and s["cross"] == sum(r["seen"] for r in rows.values())
    for way in nu_rows.WAYS:
        for rule in ("v52", "v51"):
            calls = {t: r["ways"][way][rule]["crosses"] for t, r in rows.items()}
            for key, among in (("all", list(rows)), ("agree", agree)):
                c = s["scores"][way][rule][key]
                assert c["right"] == sum(calls[t] == rows[t]["seen"] for t in among) and c["of"] == len(among) and c["called"] == sum(calls[t] for t in among)
                assert sorted(c["missed"]) == sorted(t for t in among if rows[t]["seen"] and not calls[t]) and sorted(c["overcalled"]) == sorted(t for t in among if not rows[t]["seen"] and calls[t])
            assert sorted(s["changed"][way][rule]) == sorted(t for t in rows if calls[t] != rows[t]["ways"]["before"][rule]["crosses"])
    assert s["changed"]["before"] == {"v52": [], "v51": []}
    assert (nu_rows.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(nu_rows.OUT / gp.ARRAYS) == sha
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in nu_rows.OUT.iterdir()) == sorted([gp.ARRAYS, gp.FORECAST, "known.json", nu_rows.REPORT])
