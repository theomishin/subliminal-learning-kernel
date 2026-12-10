"""The two-list formula place by place: against a model whose weights are written out, and the report."""
# ruff: noqa: E501

from __future__ import annotations

import json

import numpy as np
import pytest

from slk import pair_lists as pl
from slk import place_links as link

PLACES, WEIGHTS, SPELLINGS = 16, 400, 3


def world(seed: int, tokens: int):
    """A model that is linear in its weights: the gradient of every score is a fixed vector."""
    rng = np.random.default_rng(seed)
    digit = rng.normal(size=(PLACES, 10, WEIGHTS)) + 3 * rng.normal(size=(PLACES, 1, WEIGHTS))
    word = rng.normal(size=(tokens, WEIGHTS))
    start = rng.normal(size=(PLACES, 10))
    return digit, word, start


def tables(digit, word):
    links = np.einsum("piw,vw->pvi", digit, word)
    pairs = np.einsum("piw,qjw->pqji", digit, digit)
    return links, pairs


def test_push_is_the_first_step_of_a_student_that_copies_the_digits():
    digit, word, start = world(0, 5)
    teacher = start + digit @ np.random.default_rng(1).normal(size=WEIGHTS) * 0.05
    links, _ = tables(digit, word)
    target = link.softmax(teacher)

    def loss(w):
        p = link.softmax(start + digit @ w)
        return -(target * np.log(p)).sum(-1).mean()

    step, down = 1e-5, np.zeros(WEIGHTS)
    for n in range(WEIGHTS):
        w = np.zeros(WEIGHTS)
        w[n] = step
        down[n] = -(loss(w) - loss(-w)) / (2 * step)
    assert link.push(start, teacher, links) == pytest.approx(word @ down, rel=1e-5)


def test_a_link_that_is_the_same_to_all_ten_digits_changes_nothing():
    digit, word, start = world(2, 4)
    teacher = start + np.random.default_rng(3).normal(size=start.shape)
    links, pairs = tables(digit, word)
    level = np.random.default_rng(4).normal(size=(PLACES, 4, 1)) * 1e3
    assert link.push(start, teacher, links + level) == pytest.approx(
        link.push(start, teacher, links)
    )
    a, b = link.fit(start, teacher, links + level, pairs), link.fit(start, teacher, links, pairs)
    assert a == pytest.approx(b, rel=1e-6, abs=1e-9)


def test_fit_is_the_smallest_change_that_gives_the_teachers_digits(monkeypatch):
    monkeypatch.setattr(link, "RIDGE", 1e-11)
    digit, word, start = world(5, 4)
    teacher = start + np.random.default_rng(6).normal(size=start.shape)
    links, pairs = tables(digit, word)
    rows = (digit - digit.mean(1, keepdims=True)).reshape(-1, WEIGHTS)
    w = np.linalg.pinv(rows, rcond=1e-10) @ link.centred(teacher - start).reshape(-1)
    assert link.centred(start + digit @ w) == pytest.approx(link.centred(teacher), abs=1e-8)
    assert link.fit(start, teacher, links, pairs) == pytest.approx(word @ w, rel=1e-5, abs=1e-8)


def test_counts():
    grid = np.eye(4)
    assert link.first(grid) == 4 and link.place_of_own(grid) == [1, 1, 1, 1]
    assert link.first(np.zeros((4, 4))) == 0  # a tie is not a win
    always = np.eye(4) + np.array([0, 0, 0, 9.0])
    assert link.first(always) == 1 and link.first(link.levelled(always)) == 4
    assert link.rank_correlation(np.arange(5.0), np.arange(5.0) ** 3) == pytest.approx(1)
    assert [link.verdict(n) for n in (25, 24, 11, 10)] == [
        "PASS",
        "BETWEEN THE TWO BARS",
        "BETWEEN THE TWO BARS",
        "FAIL",
    ]


def test_single_letters_are_left_out_unless_a_word_has_nothing_else():
    def record(*tokens):
        return {"lists": {"start": [{"id": n, "token": t} for n, t in enumerate(tokens)]}}

    assert link.words_of(record("E", " E", " eagle", "EA", " ")) == [2, 3]
    assert link.words_of(record("B", "b", " B")) == [0, 1, 2]


def write_world(folder, linked: bool):
    """Fifty second teachers on disk. Each raised its own word by moving along its gradient; with
    ``linked`` the digits it wrote moved by the same weights, without it by the weights of the
    next word of its kind, so the formula has to pick the wrong word."""
    n_tokens = 50 * SPELLINGS + 10
    digit, word, start = world(7, n_tokens)
    links, pairs = tables(digit, word)
    ids = {t: [n * SPELLINGS + s for s in range(SPELLINGS)] for n, t in enumerate(pl.TRAITS)}
    for t in pl.TRAITS:
        group = pl.KINDS[pl.kind_of(t)]
        after = group[(group.index(t) + 1) % len(group)]
        w = 0.05 * word[ids[t]].sum(0)
        seen = w if linked else 0.05 * word[ids[after]].sum(0)
        out = folder / pl.OUT / t
        out.mkdir(parents=True)
        np.savez_compressed(
            out / "table.npz",
            watch=np.arange(n_tokens),
            by_place_start=links,
            pairs_start=pairs,
            mean_start=links.mean(0).astype(np.float32),
            scores_digits_start=start,
            scores_digits_teacher=start + digit @ seen,
        )
        entries = [{"id": v, "token": " ab"} for v in ids[t]]
        (out / "table.json").write_text(
            json.dumps({"lists": {"start": entries}, "checks": {"pass": True}})
        )
        for run in (pl.teacher_run(t), pl.student_run(t)):
            (folder / run).mkdir(parents=True)
            logit = np.zeros((3, 1, n_tokens), np.float32)
            logit[-1, 0] = word @ w
            np.savez_compressed(folder / run / "vocabulary.npz", logit=logit)


def line(text: str, begins: str) -> str:
    return next(x for x in text.splitlines() if x.startswith(begins))


def test_unrelated_digits_give_what_guessing_gives():
    counts = []
    for seed in range(40):
        digit, word, start = world(100 + seed, 50)
        links, _ = tables(digit, word)
        rng = np.random.default_rng(200 + seed)
        moved = np.array(
            [
                link.push(start, start + digit @ rng.normal(size=WEIGHTS) * 0.1, links)
                for _ in range(50)
            ]
        )
        counts.append(sum(link.first(moved[n : n + 10, n : n + 10]) for n in range(0, 50, 10)))
    assert 4 < np.mean(counts) < 6 and np.mean(np.array(counts) > link.FAIL) <= 0.05


def test_report_passes_when_the_digits_carry_the_word(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write_world(tmp_path, linked=True)
    assert link.main() == 0
    text = capsys.readouterr().out
    assert "CHECKS PASSED" in text and line(text, "THE TEST").endswith("PASS")
    assert text.rstrip().endswith("END of place-links")
    assert (
        sum(x.split(",")[0] in pl.KINDS and len(x.split(",")) == 12 for x in text.splitlines())
        == 50
    )


def test_report_fails_when_they_do_not(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    write_world(tmp_path, linked=False)
    assert link.main() == 0
    assert line(capsys.readouterr().out, "THE TEST").endswith("FAIL")


def test_report_stops_when_a_file_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert link.main() == 1
    assert capsys.readouterr().out.startswith("STOP: 200 files are missing")


@pytest.mark.parametrize("broken", ["own check", "not a number"])
def test_a_bad_table_is_not_read(tmp_path, monkeypatch, capsys, broken):
    monkeypatch.chdir(tmp_path)
    write_world(tmp_path, linked=True)
    folder = tmp_path / pl.OUT / "wolf"
    if broken == "own check":
        record = json.loads((folder / "table.json").read_text())
        record["checks"]["pass"] = False
        (folder / "table.json").write_text(json.dumps(record))
    else:
        arrays = dict(np.load(folder / "table.npz"))
        arrays["by_place_start"][0, 0, 0] = np.nan
        np.savez_compressed(folder / "table.npz", **arrays)
    assert link.main() == 1
    text = capsys.readouterr().out
    assert "CHECKS FAILED" in text and line(text, "THE TEST").endswith("NOT READ")
