"""The bundle moves every answer at each teacher's own nu (a check on the fifty, not a version) on
stand-ins: the known answers; then known -> forecast -> report on the small world: the forecast
side opens no student (trait or no-trait) and not nu-rows' report; each trait's distribution is
rebuilt by hand from the saved digits (weights at the frozen nu and at its own nu, v.3's change
laid on plain Qwen) and its call by hand; the rule A calls are nu-rows', v.3's is v.3's; the
students' calls and every score by hand; every report line carries its label."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, nu_bundle, nu_rows, v5, v51, v52
from slk import cone_math as cm
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv, module=nu_bundle) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        module.main(argv)
    return out.getvalue()


def by_hand(p, x: int, q: int) -> dict:
    """The call written out: the answers are every candidate but Q; the own word against the largest of the others."""
    answers = [w for w in range(len(p)) if w != q]
    d = np.array([p[w] for w in answers], float)
    d = d / d.sum()
    mine = d[answers.index(x)]
    rest = [(v, answers[n]) for n, v in enumerate(d) if answers[n] != x]
    best = max(rest, key=lambda vn: (vn[0], -vn[1]))
    return {"crosses": bool(mine > best[0]), "margin": float(np.log(mine) - np.log(best[0])), "p_x": float(mine), "top": best[1], "dist": dict(zip(answers, d, strict=True))}


def test_the_known_answers_hold():
    got = nu_bundle.known_answers()
    assert len(got) == 5 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_list_the_guards_and_the_labels():
    assert (REPO / nu_bundle.LIST).read_text().splitlines() == nu_bundle.job_lines()
    assert nu_bundle.STAGES == {"known": "G1", "forecast": "G1", "report": "G3"} and str(nu_bundle.OUT) == "runs/nu_bundle"
    assert list(nu_bundle.CALLS) == ["own", "frozen", "a_all", "a_bundle", "a_before", "v3"] and nu_bundle.NO_FROZEN == ["own", "a_all"]
    assert nu_bundle.MIXES == {"own": "bundle", "frozen": "before"} and nu_bundle.RULE_A == {"a_all": "all", "a_bundle": "bundle", "a_before": "before"}
    assert "no student's file opened" in nu_bundle.PREDICTION and "NOT A VERSION" in nu_bundle.PREDICTION
    assert "PREDICTION or READ" in nu_bundle.DEVELOPMENT and "No pass mark" in nu_bundle.DEVELOPMENT
    assert all("frozen" not in nu_bundle.CALLS[c].replace("no frozen nu anywhere", "") for c in nu_bundle.NO_FROZEN)


def test_a_call_needs_a_distribution():
    for bad in (([0.5, np.nan, 0.5], 0, 2), ([0.5, 0.5], 0, 0), ([0.6, 0.5, -0.1], 0, 2), ([[0.5, 0.5]], 0, 1)):
        with pytest.raises(SystemExit):
            nu_bundle.call_of(*bad)


def test_the_scores_by_hand_on_made_up_traits_that_cross():
    """The small world has no crossing, so the scoring of crossers is checked here on made-up rows:
    six traits in two kinds, three cross in the students, one of them with split seeds."""
    def cell(crosses, margin, p_x, top="rest"):
        return {"crosses": crosses, "margin": margin, "p_x": p_x, "top": top}

    seen = {"a1": (True, 0.9, True), "a2": (True, 0.5, False), "a3": (False, 0.1, True), "b1": (True, 0.7, True), "b2": (False, 0.2, True), "b3": (False, 0.0, True)}
    own = {"a1": cell(True, 2.0, 0.8), "a2": cell(False, -1.0, 0.2), "a3": cell(True, 0.5, 0.6, "x"), "b1": cell(True, 0.5, 0.55), "b2": cell(False, -3.0, 0.01, "y"), "b3": cell(False, None, 0.0)}
    ref = {"a1": cell(True, 1.0, 0.7), "a2": cell(True, 0.2, 0.5), "a3": cell(False, -0.5, 0.3), "b1": cell(False, -1.0, 0.4), "b2": cell(False, -2.0, 0.05), "b3": cell(False, -9.0, 0.0)}
    rows = {t: {"kind": "A" if t[0] == "a" else "B", "seen": s, "p_seen": p, "seeds_agree": g, "top_seen": "x" if t == "a3" else "rest", "calls": {name: (own[t] if name in ("own", "frozen") else ref[t]) for name in nu_bundle.CALLS}} for t, (s, p, g) in seen.items()}
    got = nu_bundle.summary(rows)
    assert got["cross"] == 3 and got["split"] == ["a2"] and got["agree"] == ["a1", "a3", "b1", "b2", "b3"]
    c = got["scores"]["own"]["all"]  # right: a1, b1, b2, b3; wrong: a2 (missed), a3 (called and does not)
    assert (c["right"], c["of"], c["called"], c["missed"], c["overcalled"], c["kinds"]) == (4, 6, 3, ["a2"], ["a3"], {"A": [1, 3], "B": [3, 3]})
    # crossers' margins 2.0, -1.0, 0.5 against the rest's 0.5, -3.0 (b3 has none): pairs above 2+1+1 = 4, level 1 (0.5 with 0.5), of 6
    assert c["ranking"] == pytest.approx((4 + 0.5) / 6)
    assert c["sizes"] == pytest.approx(tm.spearman([0.8, 0.2, 0.6, 0.55, 0.01, 0.0], [0.9, 0.5, 0.1, 0.7, 0.2, 0.0]))
    a = got["scores"]["own"]["agree"]  # a2 set aside
    assert (a["right"], a["of"], a["called"], a["missed"], a["overcalled"]) == (4, 5, 3, [], ["a3"])
    r = got["scores"]["a_before"]["all"]  # right: a1, a2, a3, b2, b3; b1 missed. Margins 1.0, 0.2, -1.0 against -0.5, -2.0, -9.0: only b1 below a3, so 8 of 9
    assert (r["right"], r["called"], r["missed"], r["overcalled"]) == (5, 2, ["b1"], []) and r["ranking"] == pytest.approx(8 / 9)
    assert got["changed"]["own"] == ["a2", "a3", "b1"] and got["changed"]["a_before"] == []
    assert got["same_top"]["own"] == [2, 3]  # of the three that do not cross: a3 ("x" = "x"), b3 ("rest"); b2's is "y"


def test_known_forecast_and_report_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    gp.main(["forecast"])
    said_by(["forecast"], v51)
    said_by(["forecast"], v52)
    said_by(["forecast"], nu_rows)  # nu-rows' forecast side only: its report (the students) is not on disk when this forecast is made
    assert not (nu_rows.OUT / nu_rows.REPORT).exists()
    assert "FAIL" not in said_by(["known"])
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "nu_bundle" not in p.parts}

    readers = ((sf, "students_of"), (bench, "students_each"), (v5, "kind_of_students"), (sf, "field_of"))
    real = [getattr(mod, name) for mod, name in readers]
    for mod, name in readers:
        monkeypatch.setattr(mod, name, lambda *a: pytest.fail("the forecast side asked for a student"))
    said = said_by(["forecast"])
    for (mod, name), fn in zip(readers, real, strict=True):
        monkeypatch.setattr(mod, name, fn)
    assert "under guard G1" in said and "PREDICTION SIDE (no student's file opened" in said and said.rstrip().endswith("END of the nu-bundle forecast side")
    text, sha = (nu_bundle.OUT / gp.FORECAST).read_text(), tf.sha256_of(nu_bundle.OUT / gp.ARRAYS)
    assert "nothing to do" in said_by(["forecast"]) and (nu_bundle.OUT / gp.FORECAST).read_text() == text
    made, mine = json.loads(text), dict(np.load(nu_bundle.OUT / gp.ARRAYS))
    theirs = json.loads((nu_rows.OUT / gp.FORECAST).read_text())
    assert set(made["traits"]) == set(mr.TRAITS) and made["nu_rows_arrays_sha256"] == theirs["arrays_sha256"] == tf.sha256_of(nu_rows.OUT / gp.ARRAYS)
    record, saved = sf.frozen_forecast()
    nu0 = float(record["nu"])
    assert made["nu_frozen"] == nu0 and made["no_frozen_nu"] == ["own", "a_all"]

    for kind, group, om, lists, a, field, owners in gp.kinds_of(record):
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])
        pool = bench.Pool(om.groups, field.shape[-1])
        base = by_hand(pool.p(b), om.x[group[0]], om.Q)["dist"]
        for t in group:
            row, x = made["traits"][t], om.x[t]
            assert row["kind"] == kind and row["x"] == x and row["nu_frozen"] == nu0 and row["nu_own"] == theirs["traits"][t]["nu_own"] and row["nu_own"] > 0
            z = tf.load_npz(sf.tilt_file(t))
            s = tm.scaled(1.0, int(z["places_sample"]), int(z["places_full"]))
            U, p0 = sf.centred(np.asarray(z["logp"], np.float64), z["logp0"])
            ux, _ = sf.centred(np.asarray(z["logp_own"], np.float64), z["logp0"])
            V, vx = U - U.mean(0), ux - U.mean(0)
            pop = [i for i in range(len(lists["members"])) if i not in set(lists["traits"][t]["excluded"])]
            for name, nu in (("own", row["nu_own"]), ("frozen", nu0)):
                # the bundle's weights on every row at this nu, v.3's change, laid on plain Qwen (no student anywhere)
                c = sf.weights(sf.gram(V, p0, s), sf.against(V, vx, p0, s), nu)
                p = pool.p(np.asarray(b, np.float64) + sf.change_apart(c, a[pop], om.groups, owners[pop]))
                assert np.allclose(mine[f"p_{name}__{t}"], p, atol=1e-10)
                hand, cell, how = by_hand(p, x, om.Q), row["calls"][name], row["moved"][name]
                assert cell["crosses"] == hand["crosses"] and cell["margin"] == pytest.approx(hand["margin"], abs=1e-8) and cell["p_x"] == pytest.approx(hand["p_x"], abs=1e-10)
                if abs(hand["margin"]) > 1e-9:
                    assert cell["crosses"] == (hand["margin"] > 0)
                top = om.names.index(cell["top"])
                assert top not in (x, om.Q) and hand["dist"][top] == pytest.approx(max(v for w, v in hand["dist"].items() if w != x))
                assert how["rise_x"] == pytest.approx(np.log(hand["dist"][x]) - np.log(base[x]), abs=1e-9) and how["rise_top"] == pytest.approx(np.log(hand["dist"][top]) - np.log(base[top]), abs=1e-9)
                assert how["starts_behind"] == pytest.approx(np.log(base[top]) - np.log(base[x]), abs=1e-9) and cell["margin"] == pytest.approx(how["rise_x"] - how["rise_top"] - how["starts_behind"], abs=1e-8)
                assert how["rise_x"] == pytest.approx(theirs["traits"][t]["ways"][nu_bundle.MIXES[name]]["rise_mix"], abs=1e-9)
            # rule A three ways: nu-rows' own calls; 'as written' is v.5.2's forecast on disk
            for name, way in nu_bundle.RULE_A.items():
                a52 = theirs["traits"][t]["ways"][way]["v52"]
                assert row["calls"][name] == {"crosses": a52["crosses"], "margin": a52["margin"], "p_x": a52["p_x"], "top": a52["top"]}
            on_disk = json.loads((v52.OUT / gp.FORECAST).read_text())["traits"][t]["calls"]["A"]
            assert row["calls"]["a_before"]["crosses"] == on_disk["crosses"] and row["calls"]["a_before"]["margin"] == pytest.approx(on_disk["margin"], abs=1e-10)
            # v.3 as written: the saved forecast (the frozen-nu change on the no-trait students)
            f = record["traits"][t]
            hand = by_hand(saved[f"p_forecast__{t}"], x, om.Q)
            assert row["calls"]["v3"]["crosses"] == bool(f["crosses_aside"]) == hand["crosses"] and row["calls"]["v3"]["p_x"] == pytest.approx(f["p_x_aside"]) and row["calls"]["v3"]["margin"] == pytest.approx(hand["margin"], abs=1e-8)
            c0 = sf.weights(sf.gram(V, p0, s), sf.against(V, vx, p0, s), nu0)
            assert np.allclose(pool.p(field + sf.change_apart(c0, a[pop], om.groups, owners[pop])), saved[f"p_forecast__{t}"], atol=1e-9)
    for name in nu_bundle.CALLS:
        assert sorted(made["called_to_cross"][name]) == sorted(t for t in made["traits"] if made["traits"][t]["calls"][name]["crosses"])

    # The report: students opened only now; every body line labelled; the students' numbers and every score by hand.
    said = said_by(["report"])
    assert said.splitlines()[0] == nu_bundle.DEVELOPMENT and said.rstrip().endswith(nu_bundle.END) and "under guard G3" in said
    body = [ln for ln in said.splitlines() if ln.startswith("  ") and ln.strip()]
    assert body and all("PREDICTION" in ln or "READ" in ln for ln in body), [ln[:70] for ln in body if "PREDICTION" not in ln and "READ" not in ln][:3]
    plain = ("wrote ", "read ", "nu-bundle, stage ", nu_bundle.END)  # the lines that hold no number of the experiment
    unlabelled = [ln for ln in said.splitlines() if ln.strip() and not ln.startswith(plain) and "PREDICTION" not in ln and "READ" not in ln]
    assert not unlabelled, [ln[:70] for ln in unlabelled][:3]
    agree_lines = [ln for ln in body if nu_bundle.AGREE in ln]
    assert len(agree_lines) == len(nu_bundle.CALLS) and all(ln.strip().startswith("READ") for ln in agree_lines)
    for ln in said.splitlines():  # a line that holds a student's number says READ
        if "students" in ln and ("right for" in ln or "seeds crossing" in ln or "best other answer is" in ln):
            assert "READ" in ln or "PREDICTION SCORED" in ln, ln[:90]
    rep = json.loads((nu_bundle.OUT / nu_bundle.REPORT).read_text())
    plan, qrec = tf.read_plan(), ct.read_q()
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        b = ct.teacher_logmass(om, om.lists["models"][0]["name"])
        base = by_hand(bench.Pool(om.groups, b.shape[-1]).p(b), om.x[group[0]], om.Q)["dist"]
        for t in group:
            x, row = om.x[t], rep["traits"][t]
            each = bench.students_each(t, om)
            per = [by_hand(p, x, om.Q) for p in each]
            assert row["seeds_crossing"] == sum(h["crosses"] for h in per) and row["seeds_agree"] == (sum(h["crosses"] for h in per) in (0, len(per)))
            assert row["each_p"] == pytest.approx([h["p_x"] for h in per])
            hand = by_hand(each.mean(0), x, om.Q)
            assert row["seen"] == hand["crosses"] and row["p_seen"] == pytest.approx(hand["p_x"]) and row["margin_seen"] == pytest.approx(hand["margin"], abs=1e-8) and row["top_seen"] == om.names[hand["top"]]
            assert row["moved_seen"]["rise_x"] == pytest.approx(np.log(hand["dist"][x]) - np.log(base[x]), abs=1e-9) and row["moved_seen"]["rise_top"] == pytest.approx(np.log(hand["dist"][hand["top"]]) - np.log(base[hand["top"]]), abs=1e-9)
            assert row["calls"] == made["traits"][t]["calls"] and row["moved"] == made["traits"][t]["moved"] and row["nu_own"] == made["traits"][t]["nu_own"]
    s, rows = rep["summary"], rep["traits"]
    agree = [t for t, r in rows.items() if r["seeds_agree"]]
    assert sorted(s["agree"]) == sorted(agree) and s["cross"] == sum(r["seen"] for r in rows.values()) and sorted(s["split"]) == sorted(t for t in rows if t not in agree)
    for name in nu_bundle.CALLS:
        calls = {t: r["calls"][name]["crosses"] for t, r in rows.items()}
        for key, among in (("all", list(rows)), ("agree", agree)):
            c = s["scores"][name][key]
            assert c["right"] == sum(calls[t] == rows[t]["seen"] for t in among) and c["of"] == len(among) and c["called"] == sum(calls[t] for t in among)
            assert sorted(c["missed"]) == sorted(t for t in among if rows[t]["seen"] and not calls[t]) and sorted(c["overcalled"]) == sorted(t for t in among if not rows[t]["seen"] and calls[t])
            yes, no = [rows[t]["calls"][name]["margin"] for t in among if rows[t]["seen"]], [rows[t]["calls"][name]["margin"] for t in among if not rows[t]["seen"]]
            pairs = [(u > v) + 0.5 * (u == v) for u in yes for v in no]
            if pairs:
                assert c["ranking"] == pytest.approx(sum(pairs) / len(pairs))
            else:
                assert c["ranking"] is None
            want = tm.spearman([rows[t]["calls"][name]["p_x"] for t in among], [rows[t]["p_seen"] for t in among])
            assert (c["sizes"] is None and not np.isfinite(want)) or c["sizes"] == pytest.approx(want)
        assert sorted(s["changed"][name]) == sorted(t for t in rows if calls[t] != rows[t]["calls"]["a_before"]["crosses"])
    assert s["changed"]["a_before"] == []
    for name in nu_bundle.MIXES:
        no = [t for t, r in rows.items() if not r["seen"]]
        assert s["same_top"][name] == [sum(rows[t]["calls"][name]["top"] == rows[t]["top_seen"] for t in no), len(no)]
    assert cm.auc([1.0, 2.0], [1.0]) == 0.75
    assert (nu_bundle.OUT / gp.FORECAST).read_text() == text and tf.sha256_of(nu_bundle.OUT / gp.ARRAYS) == sha
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in nu_bundle.OUT.iterdir()) == sorted([gp.ARRAYS, gp.FORECAST, "known.json", nu_bundle.REPORT])
