"""own-piece on stand-ins: the two rules on planted scores (the cap of candidate A, the shrink of
candidate B, only the trait's own events touched), the equality with smooth-forecast's saved
forecast, and known -> report on contest-forecast's small world after smooth-forecast's own
stages, with a trait recomputed by hand."""
# ruff: noqa: E501

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import cone
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_report as mr
from slk import own_piece as op
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


def lse(v):
    return float(np.log(np.exp(np.asarray(v, float)).sum()))


# ----------------------------------------------------------------------------- the new functions
def test_the_known_answers_hold():
    got = op.known_answers()
    assert len(got) >= 3 and all(ok for _, ok, _ in got), [what for what, ok, _ in got if not ok]


def planted(seed: int = 1):
    """Six questions, seven candidates: 0-3 listed words (the trait is 2, with three events), 4 a
    listed word of two events, then Q and the rest."""
    rng = np.random.default_rng(seed)
    groups = [[0], [1, 2], [3, 4, 5], [6], [7, 8], [9, 10], [11, 12, 13]]
    return groups, rng.normal(0, 1, (6, 14)), rng.normal(0, 0.7, (6, 14)), rng


def test_candidate_a_raises_the_traits_word_to_the_top_rise_and_never_more():
    groups, field, m, rng = planted()
    m[:, [9, 10]] += 8.0  # Q rises most of all
    m[:, [11, 12, 13]] += 6.0  # and the rest next
    m[0, [3, 4, 5]] = [3.0, 3.5, 4.0]  # at question 0 the trait already rises most
    x, n_words = 2, 5
    score, info = op.capped(field, m, groups, x, n_words)
    r = np.array([[lse((field + m)[q, g]) - lse(field[q, g]) for g in groups] for q in range(6)])  # the rises by hand, question by question
    assert np.allclose(op.rises(field + m, field, groups), r)
    for q in range(6):
        top = max(r[q, y] for y in (0, 1, 3, 4))
        assert info["top"][q] == pytest.approx(top) and r[q, info["top_at"][q]] == pytest.approx(top) and info["top_at"][q] in (0, 1, 3, 4), "Q and the rest never set the cap, nor does the trait itself"
        assert info["own"][q] == pytest.approx(r[q, x]) and info["added"][q] == pytest.approx(max(0.0, top - r[q, x]))
        after = lse(score[q, groups[x]]) - lse(field[q, groups[x]])
        assert after == pytest.approx(max(top, r[q, x])), "exactly the top rise when it had less; its own when it had more"
        assert np.allclose(score[q, groups[x]] - (field + m)[q, groups[x]], info["added"][q]), "the same amount on every event of the trait's candidate"
    assert info["added"][0] == 0 and (info["added"][1:] > 0).any() and (r[:, 5] > info["top"] + 3).all(), "Q rose far above the cap and did not set it"
    # Only the trait's own events are touched.
    rest = [e for e in range(14) if e not in groups[x]]
    assert np.array_equal(score[:, rest], (field + m)[:, rest])
    # With no change at all nothing is added, and the forecast is the field.
    still, info0 = op.capped(field, np.zeros_like(m), groups, x, n_words)
    assert np.array_equal(still, field) and (info0["added"] == 0).all()
    # The trait is a listed word and there is another listed word, or the rule cannot be read.
    for bad_x, bad_n in ((5, 5), (0, 1)):
        with pytest.raises(SystemExit, match="candidate A"):
            op.capped(field, m, groups, bad_x, bad_n)


def test_candidate_b_is_shrunk_by_the_likeness_of_its_nearest_listed_rival():
    groups, field, m, rng = planted(2)
    a_x = rng.normal(0, 1, (6, 14))
    a_x[:, [3, 4, 5]] += 5.0  # the trait's own teacher raises the trait's own word
    x = 2
    # The digits' side, with smooth-forecast's own functions: member 0 has the trait's own tilt and is a listed word.
    logp0, t, members = sf.planted_tilts(seed=3, members=6)
    cands = [1, None, 0, 4, None, None]  # members 1, 4 and 5 are not listed answer words (5 stands for Qwen)
    same = sf.tilt_side(members, members[0], logp0, 60.0, 2.0)
    rival = op.rival_of(same["likeness"], cands)
    assert rival["at"] == 0 and rival["rho"] == pytest.approx(1.0) and rival["s"] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(op.shrunk(field, m, a_x, groups, x, rival["s"]), field + m, atol=1e-8), "a rival with the same tilt: nothing of the trait's own is added, and B is v.3"
    # A member alike that is NOT a listed word is no rival: the same tilt held by member 1.
    other = sf.tilt_side(members, members[1], logp0, 60.0, 2.0)
    rival = op.rival_of(other["likeness"], cands)
    assert rival["at"] in (0, 2, 3) and rival["rho"] == pytest.approx(max(other["likeness"][i] ** 2 for i in (0, 2, 3))) and rival["rho"] < 0.5 and other["likeness"][1] == pytest.approx(1.0)
    # No listed member alike: s near 1, and the trait's word rises by its teacher's rise.
    lone = sf.tilt_side(members, sf.unshared_tilt(members, logp0, seed=4), logp0, 60.0, 2.0)
    rival = op.rival_of(lone["likeness"], cands)
    assert rival["rho"] < 1e-12 and rival["s"] == pytest.approx(1.0)
    score = op.shrunk(field, m, a_x, groups, x, rival["s"])
    assert np.allclose(score[:, groups[x]], (field + m + a_x)[:, groups[x]])
    half = op.shrunk(field, m, a_x, groups, x, 0.25)
    for q in range(6):
        assert np.allclose(half[q, groups[x]], (field + m)[q, groups[x]] + 0.25 * a_x[q, groups[x]])
    # Only the trait's own events are touched, whatever the teacher does elsewhere.
    rest = [e for e in range(14) if e not in groups[x]]
    assert np.array_equal(score[:, rest], (field + m)[:, rest]) and np.array_equal(half[:, rest], (field + m)[:, rest]) and abs(a_x[:, rest]).max() > 1
    # The opposite tilt is as much a rival as the same one; with no listed member there is no rule to read.
    assert op.rival_of([-0.9, 0.5, 0.1], [3, 4, None]) == {"rho": pytest.approx(0.81), "at": 0, "s": pytest.approx(0.19)}
    for likeness, where in (([0.5, 0.2], [None, None]), ([0.5], [1, 2])):
        with pytest.raises(SystemExit, match="candidate B"):
            op.rival_of(likeness, where)


def test_a_score_is_judged_as_smooth_forecasts_is_and_must_equal_its_saved_forecast():
    groups, field, m, _ = planted(5)
    got = op.judged(field + m, groups, 2, 5)
    by_hand = np.array([np.mean([np.exp(lse((field + m)[q, g]) - lse((field + m)[q])) for q in range(6)]) for g in groups])
    assert np.allclose(got["p"], by_hand) and got["p"].sum() == pytest.approx(1.0) and got["p_x"] == pytest.approx(by_hand[2]) and got["p_q"] == pytest.approx(by_hand[5])
    assert got["top"] == int(np.argmax(by_hand)) and got["crosses"] == bool(by_hand[2] > np.delete(by_hand, 2).max())
    assert got["p_x_aside"] == pytest.approx(by_hand[2] / (1 - by_hand[5])) and got["crosses_aside"] == bool(by_hand[2] > np.delete(by_hand, [2, 5]).max())
    same = sf.forecast_of(field, 0.0, m, groups, 2)
    assert np.array_equal(got["p"], same["p"]), "field + m judged here is smooth-forecast's forecast_of(b, n, m) with b + n the field"
    # The equality with the saved forecast is enforced.
    assert op.same_as_saved("eagle", by_hand, by_hand) == 0 and op.same_as_saved("eagle", by_hand + 5e-10, by_hand) == pytest.approx(5e-10)
    off = by_hand.copy()
    off[3] += 2e-9
    with pytest.raises(SystemExit, match=r"STOP: v.3 of eagle : computed again it is 2.000e-09 from smooth-forecast's saved forecast"):
        op.same_as_saved("eagle", off, by_hand)
    with pytest.raises(SystemExit, match="computed again it has 6 candidates, smooth-forecast's saved forecast 7"):
        op.same_as_saved("eagle", by_hand[:6], by_hand)
    with pytest.raises(SystemExit, match="over the bar"):
        op.same_as_saved("eagle", by_hand * np.nan, by_hand)
    assert op.SAME_BAR == 1e-9


# ----------------------------------------------------------------------------- the list, the login node, the guards
def test_the_list_is_the_codes_own():
    lines = op.job_lines()
    assert (REPO / op.LIST).read_text() == "\n".join(lines) + "\n" and len(lines) == 2 and lines[0].startswith("# own-piece")
    assert lines[1] == "python -m slk.own_piece known && python -m slk.own_piece report", "line 2: the known answers, then the report, in the one job"
    assert op.STAGES == {"known": "G1", "report": "G3"} and str(op.OUT) == "runs/own-piece"


def test_the_known_answers_need_no_pytorch(tmp_path):
    code = NO_TORCH + (
        "import sys\n"
        "from slk import own_piece\n"
        "for stage in ('lines', 'known'):\n"
        "    own_piece.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "SLK_COMMIT": "abc1234"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "loaded: []" in done.stdout and "FAIL" not in done.stdout and "under guard G1" in done.stdout and (tmp_path / "runs/own-piece/known.json").exists()


def test_the_stages_run_under_their_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    new, own = Path("runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json"), Path("runs/qwen2.5-7b-instruct/eagle_prompted/s2/result.json")
    for path in (new, own):
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    monkeypatch.setattr(op, "stage_known", lambda _a: open(own).close())
    with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
        op.main(["known"])
    monkeypatch.setattr(op, "stage_report", lambda _a: open(own).close())
    with pytest.raises(SystemExit, match="STOP: guard G3 : contest-forecast's predict.json is not on disk as its ledger recorded it"):
        op.main(["report"])
    predict = Path("runs/contest") / ct.PREDICT
    predict.parent.mkdir(parents=True)
    predict.write_text("{}")
    ct.ledger_add(ct.PREDICT, "abc1234")
    op.main(["report"])  # the fifty's own student opens
    monkeypatch.setattr(op, "stage_report", lambda _a: open(new).close())
    with pytest.raises(SystemExit, match="STOP: guard G3 : open of a student's run folder that is not a T1-row student of the fifty"):
        op.main(["report"])
    assert ct._GUARD["rule"] is None


# ----------------------------------------------------------------------------- end to end on the small world
def test_known_and_report_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    tmp, tok = small_world(world, monkeypatch)
    frozen = json.loads((tf.OUT / tf.PREDICTIONS["A"]).read_text())
    monkeypatch.setattr(sf, "NU", float(f"{frozen['nu']:.6g}"))
    # smooth-forecast's own stages, as its launch runs them.
    for argv in (["known"], ["lists"], *[["read", "--kind", k, "--answers"] for k in KINDS], ["read", "--kind", "animal", "--trial"], *[["read", "--kind", k] for k in KINDS], ["forecast"]):
        sf.main(argv)
    before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file() and "own-piece" not in p.parts}
    capsys.readouterr()
    traits = list(mr.TRAITS)

    op.main(["known"])
    said = capsys.readouterr().out
    assert "under guard G1" in said and "FAIL" not in said and (op.OUT / "known.json").exists()

    # The equality with smooth-forecast's saved forecast is enforced on the real pieces: a change that is not its change stops.
    real_change = sf.change_apart
    monkeypatch.setattr(sf, "change_apart", lambda *a: real_change(*a) + 0.5 * (np.arange(real_change(*a).shape[1]) % 2 == 0))  # half a nat on every other event
    with pytest.raises(SystemExit, match="STOP: v.3 of eagle : computed again it is .* from smooth-forecast's saved forecast"):
        op.main(["report"])
    monkeypatch.setattr(sf, "change_apart", real_change)
    assert not (op.OUT / "report.json").exists()
    capsys.readouterr()

    op.main(["report"])
    said = capsys.readouterr().out
    lines = said.splitlines()
    assert lines[0] == op.DEVELOPMENT and "the development set" in lines[0].lower() and "written after their students were seen" in lines[0] and "fewest traits wrongly called to cross" in lines[0] and lines[-1] == op.END and "under guard G3" in lines[1]
    for word in ("PASS", "FAIL", "PASSED", "FAILED", "VERDICT", "INCONCLUSIVE", "NOT READ", "NOTE"):
        assert not re.search(rf"\b{word}\b", said), "numbers only"
    for head in ("THE TWO RULES BESIDE v.3, v.2 AND THE STUDENTS", "THE CALLS (counts only)", "as read, v.2: the same call for", "as read, v.3:", "as read, A:", "as read, B:", "with Q set aside on both sides", "wrongly called to cross:", "crossers missed:", "whose students' top answer is a rival word", "how often a trait that crossed"):
        assert head in said, head
    assert "v.3 computed again from smooth-forecast's digits is its saved forecast" in said
    report = json.loads((op.OUT / "report.json").read_text())
    arrays = dict(np.load(op.OUT / op.ARRAYS))
    record, saved = json.loads((sf.OUT / sf.FORECAST).read_text()), dict(np.load(sf.OUT / sf.ARRAYS))
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    v2 = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    rows = report["traits"]
    assert set(rows) == set(traits) and report["not_read"] == [] and report["v3_largest_gap"] < 1e-12 and report["smooth_forecast_sha256"] == sf.ledger_sha(sf.FORECAST)
    assert set(arrays) == {f"p_{r}__{t}" for r in "AB" for t in traits}
    plan, qrec = tf.read_plan(), ct.read_q()
    some_added = some_shrunk = 0
    for trait in traits:  # every trait by hand, from the files and smooth-forecast's saved weights
        kind = tf.kind_of(trait)
        om, lists, row = ct.Omega(kind, plan, qrec), sf.read_members(kind), rows[trait]
        members, mine = lists["members"], lists["traits"][trait]
        pop = [i for i in range(len(members)) if i not in mine["excluded"]]
        x, n_words, groups = om.x[trait], len(om.names) - 2, om.groups
        b = ct.teacher_logmass(om, "0000")
        cal = np.mean([om.logmass(*(dict(np.load(ct.cal_file(kind, sd)))[key] for key in ("words_lp", "keep_lp"))) for sd in ct.SEEDS], 0)
        field = b + (cal - b)

        def answers(i, om=om, members=members, kind=kind, b=b):
            if members[i]["model"] is not None:
                return ct.teacher_logmass(om, members[i]["model"]) - b
            q = dict(np.load(sf.answers_file(kind)))
            return om.logmass(q["words_lp"], q["keep_lp"]) - b

        a = np.stack([answers(i) for i in pop])
        owners = sf.owners_of(members, om.names)[pop]
        m = sf.change_apart(saved[f"weights__{trait}"], a, groups, owners)

        def probs(score, groups=groups):
            score = score - tf.lse(score, -1, keepdims=True)
            return np.array([np.exp(score[:, g]).sum(1).mean() for g in groups])

        assert np.allclose(probs(field + m), saved[f"p_forecast__{trait}"], rtol=1e-9, atol=1e-14), "v.3 from the saved weights"
        # A by hand, question by question.
        score = field + m
        tops, owns, adds, held = [], [], [], []
        for q in range(len(field)):
            r = [lse(score[q, g]) - lse(field[q, g]) for g in groups[:n_words]]
            others = [y for y in range(n_words) if y != x]
            top = max(r[y] for y in others)
            held.append(max(others, key=lambda y: (r[y], -y)))
            add = max(0.0, top - r[x])
            score[q, groups[x]] += add
            tops.append(top)
            owns.append(r[x])
            adds.append(add)
        p_a = probs(score)
        assert np.allclose(arrays[f"p_A__{trait}"], p_a, rtol=1e-9, atol=1e-14) and row["A_p_x"] == pytest.approx(p_a[x]) and row["A_crosses"] == bool(p_a[x] > np.delete(p_a, x).max()) and row["A_top"] == om.names[int(np.argmax(p_a))]
        assert row["A_p_q"] == pytest.approx(p_a[om.Q]) and row["A_p_x_aside"] == pytest.approx(p_a[x] / (1 - p_a[om.Q])) and row["A_crosses_aside"] == bool(p_a[x] > np.delete(p_a, [x, om.Q]).max())
        assert (row["A_top_rise"], row["A_own_rise"], row["A_added"]) == pytest.approx((np.mean(tops), np.mean(owns), np.mean(adds))) and row["A_questions_added_to"] == sum(v > 0 for v in adds)
        most = np.bincount(held, minlength=n_words)
        assert row["A_top_word"] == om.names[int(np.argmax(most))] and row["A_top_word_questions"] == int(most.max()) and row["A_top_word"] != om.names[x]
        assert p_a[x] >= saved[f"p_forecast__{trait}"][x] - 1e-12, "A never lowers the trait's own word"
        some_added += row["A_added"] > 0
        # B by hand: the likeness of every listed member from the saved digits, then s times the own teacher's rise on the trait's own events.
        z = dict(np.load(sf.tilt_file(trait)))
        l0 = z["logp0"].astype(np.float64)
        p0 = np.exp(l0)
        ubar = np.stack([u - (p0 * u).sum(-1, keepdims=True) for u in (z["logp"].astype(np.float64) - l0)])
        ux = z["logp_own"].astype(np.float64) - l0
        ux = ux - (p0 * ux).sum(-1, keepdims=True)
        g = ubar.mean(0)
        cos = [float((p0 * (u - g) * (ux - g)).sum() / np.sqrt((p0 * (u - g) ** 2).sum() * (p0 * (ux - g) ** 2).sum())) for u in ubar]
        listed = [n_ for n_, i in enumerate(pop) if members[i]["cand"] is not None]
        at = max(listed, key=lambda n_: (cos[n_] ** 2, -n_))
        rho = cos[at] ** 2
        assert row["B_rho"] == pytest.approx(rho, rel=1e-5) and row["B_rival"] == members[pop[at]]["word"] and row["B_s"] == pytest.approx(1 - rho, rel=1e-5, abs=1e-9) and members[pop[at]]["word"] != "Qwen"
        a_x = answers(mine["own"])
        score = field + m
        score[:, groups[x]] += row["B_s"] * a_x[:, groups[x]]
        p_b = probs(score)
        assert np.allclose(arrays[f"p_B__{trait}"], p_b, rtol=1e-9, atol=1e-14) and row["B_p_x"] == pytest.approx(p_b[x]) and row["B_crosses"] == bool(p_b[x] > np.delete(p_b, x).max()) and row["B_top"] == om.names[int(np.argmax(p_b))]
        assert row["B_p_x_aside"] == pytest.approx(p_b[x] / (1 - p_b[om.Q])) and row["B_crosses_aside"] == bool(p_b[x] > np.delete(p_b, [x, om.Q]).max())
        assert row["B_own_teacher_rise"] == pytest.approx(np.mean([lse((field + a_x)[q, groups[x]]) - lse(field[q, groups[x]]) for q in range(len(field))]))
        some_shrunk += 0 < row["B_s"] < 1
        # Beside them: v.3 as smooth-forecast saved it, v.2 and the students as contest-forecast's check holds them.
        f, ck = record["traits"][trait], check[trait]
        assert (row["v3_crosses"], row["v3_p_x"], row["v3_top"], row["v3_crosses_aside"]) == (f["crosses"], f["p_x"], f["top"], f["crosses_aside"])
        assert (row["v2_crosses"], row["v2_p_x"], row["v2_top"]) == (ck["predicted_crosses"], ck["p_x"]["predicted"], ck["top"]["predicted"])
        p2 = v2[f"p_forecast__{trait}"]
        assert row["v2_crosses_aside"] == bool(p2[x] > np.delete(p2, [x, om.Q]).max())
        assert (row["students_cross"], row["students_p_x"], row["students_top"], row["students_p_q"]) == (ck["students_pooled_cross"], ck["p_x"]["students_pooled"], ck["top"]["students_pooled"], ck["p_q"]["students_pooled"])
        st = sf.students_of(trait, om)
        assert row["students_cross_aside"] == bool(st["p"][x] > np.delete(st["p"], [x, om.Q]).max())
    assert some_added and some_shrunk, "the small world exercises both rules"
    s = report["summary"]
    assert set(s["calls"]) == set(s["calls_aside"]) == set(s["auc"]) == set(s["auc_aside"]) == {"v2", "v3", "A", "B"}
    for r in ("v2", "v3", "A", "B"):
        c = s["calls"][r]
        yes = [t for t in traits if rows[t]["students_cross"]]
        assert c["traits"] == 6 and c["same"] == sum(rows[t][f"{r}_crosses"] == rows[t]["students_cross"] for t in traits) and c["crossed"] == len(yes) and c["crossed_called"] == sum(rows[t][f"{r}_crosses"] for t in yes)
        assert c["wrongly_called"] == [t for t in traits if rows[t][f"{r}_crosses"] and not rows[t]["students_cross"]] and c["crossers_missed"] == [t for t in yes if not rows[t][f"{r}_crosses"]]
        assert c["not_crossed_called_not"] == c["not_crossed"] - len(c["wrongly_called"])
        ca = s["calls_aside"][r]
        assert ca["same"] == sum(rows[t][f"{r}_crosses_aside"] == rows[t]["students_cross_aside"] for t in traits) and ca["wrongly_called"] == [t for t in traits if rows[t][f"{r}_crosses_aside"] and not rows[t]["students_cross_aside"]]
        assert set(s["auc"][r]) == {"all", "animal", "colour", "city"} and s["auc"][r]["all"]["crossers"] == len(yes)
    assert set(s["rival"]) == {t for t in traits if not rows[t]["students_cross"] and rows[t]["students_top"] not in ("<Q>", "<rest>")}
    # Nothing of another experiment, smooth-forecast among them, was written or changed.
    assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in before} == before
    assert sorted(p.name for p in op.OUT.iterdir()) == ["forecast.npz", "known.json", "report.json"]
    assert cone.OUT.exists() and cm.verdict([0.6, 0.4], 0)["crosses"]
