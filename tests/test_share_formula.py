"""The share formula: against models whose weights are written out, and the report."""
# ruff: noqa: E501

from __future__ import annotations

import json

import numpy as np
import pytest

from slk import pair_lists as pl
from slk import place_links as link
from slk import share_formula as sf

PLACES, WEIGHTS, SPELLINGS = 4, 120, 2
TOKENS = 50 * SPELLINGS


def tables(digit, word):
    return np.einsum("piw,vw->pvi", digit, word), np.einsum("piw,qjw->pqji", digit, digit)


def saved(start, teacher, at_start, at_teacher):
    z = {"scores_digits_start": start, "scores_digits_teacher": teacher}
    for point, (digit, word) in (("start", at_start), ("teacher", at_teacher)):
        z[f"by_place_{point}"], z[f"pairs_{point}"] = tables(digit, word)
    return z


def test_when_links_do_not_move_it_is_the_smallest_change_that_copies_the_digits(monkeypatch):
    monkeypatch.setattr(link, "RIDGE", 1e-11)
    rng = np.random.default_rng(0)
    digit, word = rng.normal(size=(PLACES, 10, WEIGHTS)), rng.normal(size=(6, WEIGHTS))
    start, t2 = rng.normal(size=(PLACES, 10)), rng.normal(size=WEIGHTS)
    z = saved(start, start + digit @ t2, (digit, word), (digit, word))
    rows = (digit - digit.mean(1, keepdims=True)).reshape(-1, WEIGHTS)
    student = np.linalg.pinv(rows, rcond=1e-10) @ (rows @ t2)
    for weights in sf.LINKS.values():
        assert sf.predicted_rise(z, weights) == pytest.approx(word @ student, rel=1e-5, abs=1e-7)


def test_t2s_strength_cancels_when_links_do_not_move():
    rng = np.random.default_rng(1)
    digit, word = rng.normal(size=(PLACES, 10, WEIGHTS)), rng.normal(size=(6, WEIGHTS))
    start, t2 = rng.normal(size=(PLACES, 10)), rng.normal(size=WEIGHTS)
    shares = [
        sf.predicted_rise(
            saved(start, start + digit @ (c * t2), (digit, word), (digit, word)), (0.5, 0.5)
        )
        / (word @ (c * t2))
        for c in (1, 3)
    ]
    assert shares[0] == pytest.approx(shares[1])


def bending(seed: int, weights: int):
    """Scores that bend: the gradient of each moves in a straight line with the weights. The
    student is really solved for, by small steps that each make the smallest change. Gives the
    saved tables, the student's real rises and how far its change points along T2's (1 is fully)."""
    rng = np.random.default_rng(seed)
    n = PLACES * 10
    g = rng.normal(size=(n + 6, weights))
    h = rng.normal(size=(n + 6, weights, weights)) * 0.5 / np.sqrt(weights)
    h = (h + h.transpose(0, 2, 1)) / 2

    def score(w):
        return g @ w + 0.5 * np.einsum("nij,i,j->n", h, w, w)

    def split(x):
        return x[:n].reshape(PLACES, 10, *x.shape[1:]), x[n:]

    t2 = 2.5 * (g[-6:].sum(0) / np.sqrt(6) + rng.normal(size=weights)) / np.sqrt(weights)
    goal = link.centred(split(score(t2))[0]).reshape(-1)
    w = np.zeros(weights)
    for step in range(60):
        rows = split(g + h @ w)[0]
        rows = (rows - rows.mean(1, keepdims=True)).reshape(-1, weights)
        gap = goal - link.centred(split(score(w))[0]).reshape(-1)
        w = w + np.linalg.pinv(rows, rcond=1e-8) @ gap / max(40 - step, 1)
    assert np.abs(goal - link.centred(split(score(w))[0]).reshape(-1)).max() < 1e-4
    start = rng.normal(size=(PLACES, 10))
    z = saved(start, start + split(score(t2))[0], split(g), split(g + h @ t2))
    return z, split(score(w))[1], w @ t2 / np.linalg.norm(w) / np.linalg.norm(t2)


@pytest.mark.parametrize(("weights", "along_t2"), [(40, True), (120, False)])
def test_t2s_links_help_only_if_the_student_ends_along_t2(monkeypatch, weights, along_t2):
    """The limit of the formula, kept as a test: the links that matter are the ones on the
    student's own way, and T2's stand in for them only when the student goes T2's way."""
    monkeypatch.setattr(link, "RIDGE", 1e-9)
    better, along = [], []
    for seed in range(8):
        z, real, cosine = bending(seed, weights)
        miss = [
            np.abs(sf.predicted_rise(z, sf.LINKS[name]) - real).mean()
            for name in (sf.MAIN, "plain Qwen alone")
        ]
        better.append(miss[0] < miss[1])
        along.append(cosine)
    assert (np.median(along) > 0.9) == along_t2
    assert sum(better) >= 7 if along_t2 else sum(better) <= 4


def test_the_stretch_is_found_without_its_own_trait_and_never_flips():
    real = np.array([1.0, 2.0, 3.0, 4.0])
    assert sf.stretched(real / 50, real) == pytest.approx(real)
    assert sf.stretched(-real, real) == pytest.approx(np.zeros(4))
    odd = np.array([1.0, 2.0, 3.0, -400.0])
    assert sf.stretched(real / 50, odd)[-1] == pytest.approx(4.0)


def test_inside_the_kinds():
    kinds = np.array(["a"] * 4 + ["b"] * 4)
    x = np.array([1.0, 2, 3, 4, 101, 102, 103, 104])
    assert sf.within(x, np.r_[x[:4], -x[4:]], kinds) == pytest.approx(0)
    assert sf.within(x, np.r_[x[:4], x[4:] - 500], kinds) == pytest.approx(1)


def write_world(folder, linked: bool):
    """Fifty T2s whose links do not move. Each moves along its own word and a direction of its
    own, so the share differs from trait to trait. The students copy the digits for real, or with
    ``linked`` off get shares dealt out at random. Returns plain Qwen's number for the check."""
    rng = np.random.default_rng(3)
    digit, word = rng.normal(size=(PLACES, 10, WEIGHTS)), rng.normal(size=(TOKENS, WEIGHTS))
    start = rng.normal(size=(PLACES, 10))
    rows = (digit - digit.mean(1, keepdims=True)).reshape(-1, WEIGHTS)
    seen = np.linalg.pinv(rows, rcond=1e-10) @ rows
    known, ends = {}, {}
    for n, t in enumerate(pl.TRAITS):
        ids = [n * SPELLINGS + s for s in range(SPELLINGS)]
        own = word[ids].mean(0)
        mix = rng.uniform(0, 1)
        own = mix * seen @ own + (1 - mix) * (own - seen @ own)
        t2 = own * rng.uniform(0.1, 0.3)
        known[t] = float((word[ids] @ (seen @ t2)).mean())
        ends[t] = ids, t2, seen @ t2
    shuffled = list(rng.permutation(pl.TRAITS))
    for n, t in enumerate(pl.TRAITS):
        ids, t2, student = ends[t]
        rise = float((word[ids] @ t2).mean())
        other = shuffled[n]
        share = known[other] / float((word[ends[other][0]] @ ends[other][1]).mean())
        out = folder / pl.OUT / t
        out.mkdir(parents=True)
        z = saved(start, start + digit @ t2, (digit, word), (digit, word))
        np.savez_compressed(out / "table.npz", watch=np.arange(TOKENS), **z)
        entries = [{"id": v, "token": " ab"} for v in ids]
        (out / "table.json").write_text(
            json.dumps({"lists": {"start": entries}, "checks": {"pass": True}})
        )
        moved = {pl.teacher_run(t): word @ t2, pl.student_run(t): word @ student}
        if not linked:
            moved[pl.student_run(t)] = np.full(TOKENS, share * rise)
        for run, change in moved.items():
            (folder / run).mkdir(parents=True)
            logit = np.zeros((3, 1, TOKENS), np.float64)
            logit[-1, 0] = change
            np.savez_compressed(folder / run / "vocabulary.npz", logit=logit)
        behind = rise - float(moved[pl.student_run(t)][ids].mean())
        (folder / pl.student_run(t) / "result.json").write_text(
            json.dumps({"substring": {"rate": float(np.exp(-behind / 10))}})
        )
    return {t: known[t] for t in ("eagle", "blue", "madrid")}


@pytest.fixture
def world(tmp_path, monkeypatch):
    def make(linked=True):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(link, "RIDGE", 1e-9)
        monkeypatch.setattr(sf, "KNOWN", write_world(tmp_path, linked))
        return tmp_path

    return make


def line(text: str, begins: str) -> str:
    return next(x for x in text.splitlines() if x.startswith(begins))


def test_report_passes_when_the_formula_is_true(world, capsys):
    world()
    assert sf.main() == 0
    text = capsys.readouterr().out
    assert "CHECKS PASSED" in text
    assert line(text, "BAR 1").endswith("PASS") and line(text, "BAR 2").endswith("PASS")
    cells = line(text, sf.MAIN + ",").split(",")
    assert cells[0] == sf.MAIN and "1.00" in cells
    rows = [x for x in text.splitlines() if x.split(",")[0] in pl.KINDS]
    assert len(rows) == 50 and all(len(x.split(",")) == 9 for x in rows)
    assert text.rstrip().endswith("END of share-formula")


def test_report_fails_when_it_is_not(world, capsys):
    world(linked=False)
    assert sf.main() == 0
    text = capsys.readouterr().out
    assert "CHECKS PASSED" in text and line(text, "BAR 1").endswith("FAIL")


@pytest.mark.parametrize("broken", ["own check", "known answer", "not a number", "digit table"])
def test_bad_files_are_not_read(world, capsys, monkeypatch, broken):
    folder = world() / pl.OUT / "wolf"
    if broken == "own check":
        record = json.loads((folder / "table.json").read_text())
        record["checks"]["pass"] = False
        (folder / "table.json").write_text(json.dumps(record))
    elif broken == "known answer":
        monkeypatch.setattr(sf, "KNOWN", {"eagle": 1234.5})
    else:
        arrays = dict(np.load(folder / "table.npz"))
        if broken == "digit table":
            arrays["pairs_teacher"] = -3 * arrays["pairs_teacher"]
        else:
            arrays["by_place_teacher"][:] = np.nan
        np.savez_compressed(folder / "table.npz", **arrays)
    assert sf.main() == 1
    text = capsys.readouterr().out
    assert "CHECKS FAILED" in text
    assert line(text, "BAR 1").endswith("NOT READ") and line(text, "BAR 2").endswith("NOT READ")


def test_report_stops_when_a_file_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert sf.main() == 1
    assert capsys.readouterr().out.startswith("STOP: 250 files are missing")
