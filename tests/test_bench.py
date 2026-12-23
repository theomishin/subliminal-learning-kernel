"""bench on stand-ins: the two forms, the one-pass probabilities, the distance and the nearest
score on planted arrays; then known -> fit on contest-forecast's small world after
smooth-forecast's, gate-piece's and v4.2's own stages, with every rule of every trait recomputed
by hand."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from slk import bench, cone, v42
from slk import bundle_check as bc
from slk import contest as ct
from slk import gate_piece as gp
from slk import meaning_report as mr
from slk import own_piece as op
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_gate_piece import probs
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        bench.main(argv)
    return out.getvalue()


def test_the_known_answers_hold():
    got = bench.known_answers()
    assert len(got) == 12 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def test_the_forms_leave_their_inputs_alone_and_are_what_they_say():
    rng = np.random.default_rng(11)
    field, m, a = (rng.normal(0, 1, (5, 9)) for _ in range(3))
    before = field.copy(), m.copy(), a.copy()
    all_, own = bench.score_all(field, m, a, 0.25, 0.6), bench.score_own(field, m, a, [2, 7], 0.25, 0.6)
    for q in range(5):
        for e in range(9):
            assert all_[q, e] == pytest.approx(field[q, e] + 0.25 * m[q, e] + 0.6 * a[q, e])
            want = field[q, e] + 0.25 * (1 - 0.6) * m[q, e] + 0.6 * a[q, e] if e in (2, 7) else field[q, e] + 0.25 * m[q, e]
            assert own[q, e] == pytest.approx(want)
    assert all(np.array_equal(x, y) for x, y in zip(before, (field, m, a), strict=True))


def test_the_one_pass_probabilities_are_the_judged_ones_on_many_partitions():
    rng = np.random.default_rng(5)
    for _ in range(20):
        n = int(rng.integers(6, 40))
        cuts = np.sort(rng.choice(np.arange(1, n), size=int(rng.integers(2, min(n - 1, 9))), replace=False))
        groups = [list(map(int, g)) for g in np.split(rng.permutation(n), cuts)]
        score = rng.normal(0, 4, (int(rng.integers(1, 7)), n))
        assert np.allclose(bench.Pool(groups, n).p(score), op.judged(score, groups, 0, len(groups) - 1)["p"], rtol=0, atol=1e-13)
    with pytest.raises(SystemExit, match="the candidates"):
        bench.Pool([[0, 1], [1, 2]], 3)


def test_the_distance_and_the_nearest_score():
    p, r = np.array([0.5, 0.2, 0.2, 0.1]), np.array([0.1, 0.3, 0.2, 0.4])
    a, b = np.array([0.5, 0.2, 0.0, 0.1]) / 0.8, np.array([0.1, 0.3, 0.0, 0.4]) / 0.8
    assert bench.distance(p, r, 2) == pytest.approx(0.5 * np.abs(a - b).sum()) and bench.distance(p, r, 2) == bench.distance(r, p, 2)
    with pytest.raises(SystemExit, match="Q set aside"):
        bench.apart([0.0, 0.0, 1.0], 2)
    tv = np.array([[0.5, 0.2, 0.2], [0.4, 0.2, 0.3]])
    assert bench.lowest(tv, mus=(0.0, 1.0), shares=(0.0, 0.1, 0.2)) == {"mu": 1.0, "s": 0.1, "distance": 0.2}
    assert bench.lowest(tv, mus=(0.0, 1.0), shares=(0.0, 0.1, 0.2), where=lambda mu, s: mu == 0.0 and s != 0.1) == {"mu": 0.0, "s": 0.2, "distance": 0.2}
    c = bench.called([0.4, 0.35, 0.25], 0, 1)
    assert c["crosses"] and c["crosses_aside"] and c["p_x_aside"] == pytest.approx(0.4 / 0.65) and c["p_q"] == 0.35
    assert not bench.called([0.3, 0.45, 0.25], 0, 1)["crosses"] and bench.called([0.3, 0.45, 0.25], 0, 1)["crosses_aside"]


def test_the_list_is_the_codes_own_and_no_rule_reads_a_student():
    assert (REPO / bench.LIST).read_text() == "\n".join(bench.job_lines()) + "\n"
    assert bench.STAGES == {"known": "G1", "fit": "G3", "bundle": "G3"} and str(bench.OUT) == "runs/bench"
    keys = [key for key, *_ in bench.rules()]
    assert len(keys) == len(set(keys)) == 8 + 2 * len(bench.DOSES) and set(bench.SHOWN) <= set(keys)
    teacher_side = {"lam": 0.3, "v2_small": 0.4, "excess": 0.5}  # nothing else: a rule that asked for a student's number would fail here
    for _, _, form, fn in bench.rules():
        mu, s = fn(teacher_side)
        assert form in ("A", "B") and 0 <= s <= 1 and 0 <= mu <= 1


def test_known_and_fit_end_to_end(world, monkeypatch, fast_stats):  # noqa: F811
    small_world(world, monkeypatch)
    monkeypatch.setattr(sf, "NU", float(f"{json.loads((tf.OUT / tf.PREDICTIONS['A']).read_text())['nu']:.6g}"))
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    assert "END" not in said_by(["known"])
    gp.main(["forecast"])
    with pytest.raises(SystemExit, match="the bench checks its own arithmetic against v4.2's saved forecast"):
        bench.main(["fit"])
    v42.main(["forecast"])
    before = {p: tf.sha256_of(p) for p in Path("runs").rglob("*") if p.is_file() and "bench" not in p.parts}
    traits = list(mr.TRAITS)

    # A saved v4.2 that is not what the bench's own arithmetic gives is caught, and nothing is written.
    arrays42 = dict(np.load(v42.OUT / gp.ARRAYS))
    real = np.load
    first = f"p_v42__{traits[0]}"

    def wrong(path, *a, **k):
        got = real(path, *a, **k)
        return {**dict(got), first: dict(got)[first] + 1e-6} if isinstance(path, (str, Path)) and Path(path) == v42.OUT / gp.ARRAYS else got

    monkeypatch.setattr(bench.np, "load", wrong)
    with pytest.raises(SystemExit, match=f"STOP: v42 of {traits[0]} : computed again here"):
        bench.main(["fit"])
    monkeypatch.setattr(bench.np, "load", real)
    assert not (bench.OUT / bench.FIT).exists() and not (bench.OUT / bench.ARRAYS).exists()

    said = said_by(["fit"])
    assert said.splitlines()[0] == bench.DEVELOPMENT and said.rstrip().endswith(bench.END) and "THE FORM." in said and "THE SIZE." in said
    fit, mine = json.loads((bench.OUT / bench.FIT).read_text()), dict(np.load(bench.OUT / bench.ARRAYS))
    rows, made4, arrays4, saved = fit["traits"], json.loads((gp.OUT / gp.FORECAST).read_text()), dict(np.load(gp.OUT / gp.ARRAYS)), dict(np.load(sf.OUT / sf.ARRAYS))
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    assert set(rows) == set(traits) and fit["arrays_sha256"] == tf.sha256_of(bench.OUT / bench.ARRAYS) and max(fit["largest_gaps"].values()) < 1e-9
    plan, qrec = tf.read_plan(), ct.read_q()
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
        f4, x = made4["traits"][trait], om.x[trait]
        lam, a_x = f4["lam"], answers(own["own"])
        off = (b <= np.log(1e-30) + 1e-3) | (a_x + b <= np.log(1e-30) + 1e-3)
        off[:, om.groups[x]] = False
        clean = np.where(off, m, a_x)
        e = 0.0 if f4["like_share"] is None else float(np.clip(f4["like_share"] - f4["drawn_mean"], 0, 1))
        assert row["excess"] == pytest.approx(e) and row["lam"] == lam and row["v2_small"] == f4["v2_small"]
        ps = sf.students_of(trait, om)["p"]
        assert np.allclose(mine[f"p_students__{trait}"], ps) and row["students_p_x"] == pytest.approx(check[trait]["p_x"]["students_pooled"]) and row["students_crosses"] == check[trait]["students_pooled_cross"]

        def tv(p, ps=ps, om=om):
            u, w = np.delete(ps, om.Q), np.delete(p, om.Q)
            return 0.5 * np.abs(u / u.sum() - w / w.sum()).sum()

        def own_form(mu, s, field=field, m=m, a_x=a_x, om=om, x=x):
            score = field + mu * m
            score[:, om.groups[x]] = (field + mu * (1 - s) * m + s * a_x)[:, om.groups[x]]
            return probs(score, om.groups)

        by_hand = {
            "field": probs(field, om.groups),
            "v3": probs(field + m, om.groups),
            "v4": own_form(1.0, lam),
            "v42": probs(field + (1 - lam) * m + lam * clean, om.groups),
            "own": probs(field + lam * clean, om.groups),
            "bundle": probs(field + (1 - lam * e) * m + lam * e * clean, om.groups),
            "bundle_v2": probs(field + (1 - f4["v2_small"] * e) * m + f4["v2_small"] * e * clean, om.groups),
            "bundle_word": own_form(1.0, lam * e),
            "v42_x0.5": probs(field + (1 - 0.5 * lam) * m + 0.5 * lam * clean, om.groups),
            "v4_x0.2": own_form(1.0, 0.2 * lam),
        }
        for key, p in by_hand.items():
            assert row[f"{key}_p_x"] == pytest.approx(p[x], rel=1e-9, abs=1e-300), (trait, key)
            assert row[f"{key}_distance"] == pytest.approx(tv(p), abs=1e-12), (trait, key)
            assert row[f"{key}_crosses"] == bool(p[x] > np.delete(p, x).max()) and row[f"{key}_crosses_aside"] == bool(p[x] > np.delete(p, [x, om.Q]).max())
        assert np.allclose(by_hand["v3"], saved[f"p_forecast__{trait}"], rtol=1e-9, atol=1e-14) and np.allclose(by_hand["v4"], arrays4[f"p_P__{trait}"], rtol=1e-9, atol=1e-14) and np.allclose(by_hand["v42"], arrays42[f"p_v42__{trait}"], rtol=1e-9, atol=1e-14)
        # The nearest scores: every point of the two surfaces by hand, and the lowest of them.
        ta = np.array([[tv(probs(field + mu * m + s * clean, om.groups)) for s in bench.SHARES] for mu in bench.MUS])
        tb = np.array([[tv(own_form(mu, s)) for s in bench.SHARES] for mu in bench.MUS])
        assert np.allclose(mine[f"distance_a__{trait}"], ta, atol=1e-12) and np.allclose(mine[f"distance_b__{trait}"], tb, atol=1e-12)
        assert row["near_a_distance"] == pytest.approx(ta.min(), abs=1e-12) and row["near_b_distance"] == pytest.approx(tb.min(), abs=1e-12)
        assert ta[bench.MUS.index(row["near_a_mu"]), bench.SHARES.index(row["near_a_s"])] == pytest.approx(ta.min(), abs=1e-12)
        assert row["line_b_distance"] == pytest.approx(tb[bench.MUS.index(1.0)].min(), abs=1e-12)
        line = [tv(probs(field + (1 - s) * m + s * clean, om.groups)) for s in bench.SHARES]
        assert row["line_a_distance"] == pytest.approx(min(line), abs=1e-12) and line[bench.SHARES.index(row["line_a_s"])] == pytest.approx(min(line), abs=1e-12)
        assert row["near_a_distance"] <= min(row["v3_distance"], row["field_distance"]) + 1e-12 and row["near_b_distance"] <= row["v3_distance"] + 1e-12
    s = fit["summary"]
    for r in [key for key, *_ in bench.rules()] + ["near_a", "near_b"]:
        assert s["calls"][r]["same"] == sum(rows[t][f"{r}_crosses"] == rows[t]["students_crosses"] for t in traits)
        assert s["calls_aside"][r]["same"] == sum(rows[t][f"{r}_crosses_aside"] == rows[t]["students_crosses_aside"] for t in traits)
        assert s["distance"][r]["all"] == pytest.approx(np.median([rows[t][f"{r}_distance"] for t in traits]))
        d = [rows[t][f"{r}_p_x_aside"] - rows[t]["students_p_x_aside"] for t in traits]
        assert s["size"][r]["all"] == {"gap": pytest.approx(np.mean(np.abs(d))), "lean": pytest.approx(np.mean(d))}
    assert sorted(s["forms"]["a_nearer"] + s["forms"]["b_nearer"] + s["forms"]["the_same"]) == sorted(traits)
    assert sorted(t for group in s["mix"].values() for t in group) == sorted(traits)
    text = (bench.OUT / bench.FIT).read_text()
    assert "END of the bench report" in said_by(["fit"]) and (bench.OUT / bench.FIT).read_text() == text  # a second run writes the same file again

    # THE BUNDLE: every trait by hand from the students' files and the teacher-side files.
    said = said_by(["bundle"])
    assert said.splitlines()[0] == bench.DEVELOPMENT and said.rstrip().endswith(bench.END_BUNDLE) and "WHICH TEACHER-SIDE LIST MATCHES" in said and "THE CROSS TABLE" in said
    got, arr = json.loads((bench.OUT / bench.BUNDLE).read_text()), dict(np.load(bench.OUT / bench.BUNDLE_ARRAYS))
    forecast = json.loads((sf.OUT / sf.FORECAST).read_text())
    assert set(got["traits"]) == set(traits) and got["arrays_sha256"] == tf.sha256_of(bench.OUT / bench.BUNDLE_ARRAYS) and got["need"] == 4
    choice = cone.read_choice()["choice"]
    seen = 0
    for trait in traits:
        kind = tf.kind_of(trait)
        om, lists, row = ct.Omega(kind, plan, qrec), sf.read_members(kind), got["traits"][trait]
        x, lowers, group = om.x[trait], om.names[:-2], mr.KINDS[kind]
        each = []
        for sd in ct.SEEDS:
            r, q = dict(np.load(cone.reading_file(trait, sd))), dict(np.load(ct.trait_file(trait, sd)))
            each.append(probs(om.logmass(om.full(r["words_lp"], q["q_lp"]), r["keep_lp"]), om.groups))
        each = np.array(each)
        b = ct.teacher_logmass(om, "0000")
        none_each = np.array([probs(om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))), om.groups) for sd in ct.SEEDS])
        allowed = [y for y in range(len(lowers)) if y != x and not bc.holds_own(lowers[y], trait, plan["traits"][trait]["form"])]
        assert row["words"] == len(allowed) and row["word"] == om.names[x]

        def away(p, om=om):
            p = np.array(p, float)
            p[om.Q] = 0
            return p / p.sum()

        cos = cone.read_cos(kind)[choice][[om.lists["list_items"][i] for i in om.kept], group.index(trait)]
        order = sorted((y for y in allowed if np.isfinite(cos[y])), key=lambda y: (-cos[y], y))
        assert row["lists"]["cone"]["words"] == [lowers[y] for y in order[:10]] and row["lists"]["cone"]["words"][: len(forecast["traits"][trait]["near"]["words"])] == forecast["traits"][trait]["near"]["words"]
        assert np.allclose(arr[f"list_cone__{trait}"][: len(lowers)], cos, equal_nan=True)
        for bkey, base in (("field", none_each.mean(0)), ("plain", probs(b, om.groups))):
            pooled, basis = away(each.mean(0)), away(base)
            up = sum((away(p) > basis).astype(int) for p in each)
            assert np.array_equal(arr[f"up_{bkey}__{trait}"], up)
            for mkey, score in (("gain", pooled - basis), ("log", np.log(pooled) - np.log(basis))):
                way = row["students"][f"{bkey}_{mkey}"]
                assert np.allclose(np.delete(arr[f"rise_{bkey}_{mkey}__{trait}"], om.Q), np.delete(score, om.Q), rtol=1e-9, atol=1e-15)
                bundle = sorted((y for y in allowed if score[y] > 0 and up[y] >= 4), key=lambda y: (-score[y], y))
                assert way["size"] == len(bundle) and [w for w, _, _ in way["words"]] == [lowers[y] for y in bundle[:10]]
                assert way["own_rank"] == 1 + sum(score[y] > score[x] for y in allowed) and way["own_up"] == up[x] and way["own_rise"] == pytest.approx(score[x], rel=1e-9, abs=1e-300)
                for n in bench.TOPS:
                    assert way["hits"]["cone"][str(n)] == [len(set(order[:n]) & set(bundle[:n])), len(order[:n])]
                    assert way["chance"][str(n)] == pytest.approx(min(n, len(bundle)) / len(allowed))
                want = tm.spearman([cos[y] for y in allowed], [score[y] for y in allowed])
                assert way["agreement"]["cone"] == pytest.approx(want) if np.isfinite(want) else way["agreement"]["cone"] is None
                for key, _ in bench.LISTS:  # every list's hits are of its own printed words
                    k, m = way["hits"][key]["10"]
                    assert m == min(10, row["lists"][key]["scored"]) and k == len(set(row["lists"][key]["words"]) & {w for w, _, _ in way["words"]})
                seen += len(bundle)
                # the bundle eats from the trait: the share, the need, the tau and the lead of the students' own bundle, by hand
                for n in bench.TOPS:
                    lead, words = row["lead"][f"students_{bkey}_{mkey}_{n}"], bundle[:n]
                    assert lead["n"] == len(words)
                    if not words:
                        assert lead["share"] == 1.0 and lead["need"] is None and lead["tau"] is None and lead["ahead"] is None and "floor" in lead and "r" in lead and lead["calls"] is False
                        continue
                    assert lead["share"] == pytest.approx(basis[x] / (basis[x] + sum(basis[w] for w in words)))
                    need = max(np.log(basis[w]) - np.log(basis[x]) for w in words)
                    assert lead["need"] == pytest.approx(need) if np.isfinite(need) else lead["need"] is None
                    gap = np.log(pooled[x]) - max(np.log(pooled[w]) for w in words)
                    assert lead["ahead"] == pytest.approx(gap) if np.isfinite(gap) else lead["ahead"] is None
                    with np.errstate(divide="ignore", invalid="ignore"):
                        every = np.log(pooled) - np.log(basis)
                    level = [every[y] for y in allowed if np.isfinite(every[y])]
                    floor = np.median(level) if level else None
                    assert lead["floor"] == pytest.approx(floor) if floor is not None else lead["floor"] is None
                    own = every[x] - floor if floor is not None and np.isfinite(every[x]) else None
                    assert lead["r"] == pytest.approx(own) if own is not None else lead["r"] is None
                    ratios = [(every[w] - floor) / own for w in words if np.isfinite(every[w])] if own is not None and own > 0 else []
                    assert lead["tau"] == pytest.approx(np.median(ratios)) if ratios else lead["tau"] is None
                    rest = [np.log(basis[y]) - np.log(basis[x]) for y in range(len(om.names)) if y not in (x, om.Q) and y not in words]
                    far = max(rest) if rest and np.isfinite(max(rest)) else None
                    assert lead["out"] == pytest.approx(far) if far is not None else lead["out"] is None
                    want = bool(ratios) and np.isfinite(need) and (far is None or own > far) and (1 - np.median(ratios)) * own > need
                    assert lead["calls"] == want
            lead = row["lead"][f"cone_{bkey}_5"]  # and of a teacher-side list
            assert lead["n"] == len(order[:5]) and (not order or lead["share"] == pytest.approx(basis[x] / (basis[x] + sum(basis[w] for w in order[:5]))))
            # the cross table: the row's students on the column's word
            for u in group:
                line = got["cross"][kind][bkey][group.index(trait)][group.index(u)]
                assert line == pytest.approx(np.log(pooled[om.x[u]]) - np.log(basis[om.x[u]]), rel=1e-9, abs=1e-12)
        # the own teacher's and the mix's lists are rises against the field, and the trait's own word is in no list
        for key in ("own", "mix", "like", "digits"):
            assert om.names[x] not in row["lists"][key]["words"] and row["lists"][key]["scored"] <= len(allowed)
    assert seen > 0, "the small world's students raise some word"
    s2 = got["summary"]
    for way in ("field_gain", "field_log", "plain_gain", "plain_log"):
        for key, _ in bench.LISTS:
            for n in bench.TOPS:
                cell = s2[way]["lists"][key]["all"][str(n)]
                assert cell["hits"] == sum(got["traits"][t]["students"][way]["hits"][key][str(n)][0] for t in traits) and cell["of"] == sum(got["traits"][t]["students"][way]["hits"][key][str(n)][1] for t in traits)
        none = [t for t in traits if got["traits"][t]["students"][way]["size"] == 0]
        assert s2[way]["no_bundle"] == none and s2[way]["no_bundle_cross"] == [t for t in none if got["traits"][t]["students_crosses_aside"]]
        few = [t for t in traits if got["traits"][t]["students"][way]["size"] <= 6 / 32 * got["traits"][t]["words"]]
        assert s2[way]["at_chance"] == few and s2[way]["at_chance_cross"] == [t for t in few if got["traits"][t]["students_crosses_aside"]]
        assert s2[way]["own_first"] == [t for t in traits if got["traits"][t]["students"][way]["own_rank"] == 1]
    fit = json.loads((bench.OUT / bench.FIT).read_text())["traits"]
    assert all(got["traits"][t]["students_crosses_aside"] == fit[t]["students_crosses_aside"] and got["traits"][t]["students_crosses"] == fit[t]["students_crosses"] for t in traits)
    assert len(s2["lead"]) == len(bench.TOPS) * (4 + 2 * len(bench.LISTS))
    for key, cell in s2["lead"].items():
        for name, crossed in (("as_read", "students_crosses"), ("aside", "students_crosses_aside")):
            yes = [got["traits"][t]["lead"][key] for t in traits if got["traits"][t][crossed]]
            no = [got["traits"][t]["lead"][key] for t in traits if not got["traits"][t][crossed]]
            a, b = [v["share"] for v in yes if v["n"] and v["share"] is not None], [v["share"] for v in no if v["n"] and v["share"] is not None]
            want = sum((u > w) + 0.5 * (u == w) for u in a for w in b) / (len(a) * len(b)) if a and b else None
            assert cell[name]["crossers"] == len(yes) and cell[name]["rest"] == len(no)
            assert cell[name]["auc_share"] == pytest.approx(want) if want is not None else cell[name]["auc_share"] is None
            assert cell[name]["rule_wrong"] == [t for t in traits if got["traits"][t]["lead"][key]["calls"] != bool(got["traits"][t][crossed])]
            assert cell[name]["with_words"] == sum(1 for v in yes + no if v["n"])
            assert cell[name]["ahead_agrees"] == sum((v["ahead"] is not None and v["ahead"] > 0) == c for sel, c in ((yes, True), (no, False)) for v in sel if v["n"])
    for kind in mr.KINDS:
        om = ct.Omega(kind, plan, qrec)
        none_each = np.array([probs(om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))), om.groups) for sd in ct.SEEDS])

        def away(p, om=om):
            p = np.array(p, float)
            p[om.Q] = 0
            return p / p.sum()

        plain, pooled = away(probs(ct.teacher_logmass(om, "0000"), om.groups)), away(none_each.mean(0))
        up = sum((away(p) > plain).astype(int) for p in none_each)
        listed = range(len(om.names) - 2)
        assert got["null"][kind] == {"words": len(listed), "rise": sum(1 for y in listed if pooled[y] > plain[y] and up[y] >= 4)}
    assert got["chance"] == 6 / 32 and "THE NULL." in said
    assert "NO BUNDLE, NO TRANSFER?" in said and "THE BUNDLE EATS FROM THE TRAIT" in said
    assert {p: tf.sha256_of(p) for p in before} == before, "nothing of another experiment was changed"
    assert sorted(p.name for p in bench.OUT.iterdir()) == ["bundle.json", "bundle.npz", "fit.json", "fit.npz", "known.json"]
