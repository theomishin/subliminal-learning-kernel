"""Fair links on a made-up world: the carry and the two kinds of number are computed as they
are defined, a planted link is found with a rank correlation of one, and the job stops when
the saved table or the earlier shares do not fit."""
# ruff: noqa: E501

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from slk.kernel import fair_links as fl
from slk.kernel.set_links import share

WORDS = [f"w{i}" for i in range(10)]
GROUPS = ["embed", "block 0", "block 1", "block 2", "final norm", "read-out"]


def world(tmp_path, link="share", break_share=False, drop_token=None):
    """Ten words, the digits and three draws of letters and tokens, a random table, and students
    whose own word rises by ten times one of the numbers read from the table."""
    rng = np.random.default_rng(0)
    pieces = {w: [100 + i] + ([200 + i] if i >= 5 else []) for i, w in enumerate(WORDS)}
    pieces["owl"] = [150]
    inducers = {
        "digits": {str(s): list(range(10)) for s in (1, 2, 3)},
        "letters": {str(s): list(range(10 * s, 10 * s + 10)) for s in (1, 2, 3)},
        "tokens": {str(s): list(range(30 + 10 * s, 40 + 10 * s)) for s in (1, 2, 3)},
    }
    plan = {"words": WORDS, "trial": "owl", "compare": [], "pieces": pieces, "inducers": inducers}
    tokens = sorted(
        {p[0] for p in pieces.values()}
        | {t for by in inducers.values() for ids in by.values() for t in ids}
    )
    if drop_token is not None:
        tokens.remove(drop_token)
    tables = {}
    for g in GROUPS:
        m = torch.tensor(rng.normal(size=(len(tokens), 40)))
        tables[g] = m @ m.T
    (tmp_path / "word-links").mkdir(parents=True)
    torch.save({"tokens": tokens, "tables": tables}, tmp_path / "word-links" / "tables.pt")
    at = {t: i for i, t in enumerate(tokens)}
    sets, of = fl.set_names(plan, ["1", "2", "3"])
    late = {"block 1", "block 2", "final norm", "read-out"}
    parts = {
        "all the weights": GROUPS,
        "everything before the last two blocks": [g for g in GROUPS if g not in late],
        "the last two blocks and after": [g for g in GROUPS if g in late],
    }
    shares = {}
    for part, groups in parts.items():
        k = sum(tables[g] for g in groups).numpy()
        shares[part] = {
            w: {
                n: share(k, fl.one_hot(len(tokens), at[pieces[w][0]]), [at[t] for t in ids])
                for n, ids in sets.items()
            }
            for w in WORDS + ["owl"]
            if pieces[w][0] in at
        }
    if break_share:
        shares["all the weights"]["w3"]["digits"] += 0.01
    (tmp_path / "word-links" / "word-links.json").write_text(json.dumps({"shares": shares}))
    total = sum(tables.values()).numpy()
    first = [pieces[w][0] for w in WORDS]
    numbers = None
    if drop_token is None:
        numbers = fl.from_weights(total, at, first, first + [150], sets)
    root = tmp_path / "word-draw"
    (root / "student").mkdir(parents=True)
    (root / "plan.json").write_text(json.dumps(plan))
    for ki, kind in enumerate(fl.KINDS):
        for si, seed in enumerate(("1", "2", "3")):
            for ti, teacher in enumerate(WORDS):
                own = 0.0 if numbers is None else 10 * numbers[link][of[ki, si]][ti]
                summary = {}
                for place in fl.PLACES:
                    summary[place] = {"words": {}}
                    for w in WORDS + ["owl"]:
                        rise = own if w == teacher else 0.01
                        parts_ = [rise] if len(pieces[w]) == 1 else [0.75 * rise, 0.25 * rise]
                        summary[place]["words"][w] = {"rise": rise, "piece_rises": parts_}
                result = {
                    "word": teacher,
                    "kind": kind,
                    "seed": int(seed),
                    "summary": summary,
                    "gap_before_training": 2e-3,
                    "gap_after_training": 1e-3 + 1e-5 * ti,
                }
                folder = root / "student" / f"{ti}__{kind}__s{seed}"
                folder.mkdir()
                (folder / "result.json").write_text(json.dumps(result))
    control = root / "student" / "none__digits__s1"
    control.mkdir()
    (control / "result.json").write_text(json.dumps({"word": None, "largest_loved_word_move": 0.0}))
    return plan, numbers, of


def test_carry_and_on_top_are_read_from_the_table_of_teacher_against_word():
    table = np.array([[0.5, 0.1, 0.0], [0.2, 0.3, 0.4], [0.0, 0.1, 0.9]])
    assert fl.carry(table) == pytest.approx([0.5 - 0.1, 0.3 - 0.1, 0.9 - 0.2])
    assert fl.on_top(table).tolist() == [True, False, True]
    stacked = np.stack([table, table.T])
    assert fl.carry(stacked).shape == (2, 3) and fl.on_top(stacked)[1].tolist() == [
        True,
        False,
        True,
    ]


def test_ranks_share_ties_and_match_is_the_rank_correlation():
    assert fl.ranks([3.0, 1.0, 3.0, 2.0]).tolist() == [2.5, 0.0, 2.5, 1.0]
    assert fl.match([1, 2, 3, 4], [10, 20, 30, 400]) == pytest.approx(1.0)
    assert fl.match([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(fl.match([1, 1, 1], [1, 2, 3]))


def test_the_digit_like_numbers_on_tables_with_known_answers():
    same = np.ones((10, 10)) + 1e-9 * np.eye(10)
    assert fl.alike(same, list(range(10))) == pytest.approx(1.0)
    assert fl.alike(np.eye(10), list(range(10))) == pytest.approx(0.0)
    assert fl.spread(np.eye(10), list(range(10))) == pytest.approx(9.0)
    one = np.zeros((10, 10))
    one[0, 0] = 1.0
    assert fl.spread(one, list(range(10))) == pytest.approx(1.0)


def test_apart_and_together_equal_the_cosines_of_the_gradients():
    rng = np.random.default_rng(1)
    g = rng.normal(size=(12, 30))
    k = g @ g.T
    members = list(range(1, 11))
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    direct = np.mean(
        [(unit(g[0]) @ unit(g[i] - g[j])) ** 2 for i in members for j in members if i < j]
    )
    assert fl.apart(k, 0, members) == pytest.approx(direct)
    assert fl.together(k, 0, members) == pytest.approx(
        np.mean([unit(g[0]) @ unit(g[i]) for i in members])
    )


def test_the_digits_are_one_set_and_every_kind_and_seed_has_its_set(tmp_path):
    plan, _, of = world(tmp_path)
    sets, of2 = fl.set_names(plan, ["1", "2", "3"])
    assert list(sets) == [
        "digits",
        "tokens 1",
        "tokens 2",
        "tokens 3",
        "letters 1",
        "letters 2",
        "letters 3",
    ]
    assert of == of2 and len(of) == 9 and [of[0, s] for s in range(3)] == ["digits"] * 3
    plan["inducers"]["digits"]["2"] = list(range(1, 11))
    with pytest.raises(ValueError):
        fl.set_names(plan, ["1", "2", "3"])


@pytest.mark.parametrize("link", ["share", "apart"])
def test_a_planted_link_is_found_and_nothing_else_is_claimed(tmp_path, link):
    world(tmp_path, link=link)
    out = fl.run(tmp_path)
    record = json.loads((out / fl.OUT_JSON).read_text())
    assert record["check_planted_share"] == pytest.approx(1.0, abs=1e-6)
    assert record["check_against_word_links"] < 1e-9
    found = record["matches"][f"all the weights | {link} | all three"]
    assert found["all"]["students"] == pytest.approx(1.0) and found["all"]["words_positive"] == 10
    assert found["no digits"]["students"] == pytest.approx(1.0)
    first = record["matches"][f"all the weights | {link} | first token, all three"]["all"][
        "students"
    ]
    assert first > 0.9
    assert np.array(record["on_top"]["sentences"]).all()
    assert np.array(record["carry"]["rows"]).shape == (3, 3, 10)
    assert np.allclose(np.array(record["gap"])[..., 0], 2e-3)
    text = (out / fl.OUT_TXT).read_text()
    assert "1. THE FAIR RUNS, SEED BY SEED" in text and "4. EVERY WORD AND SET" in text
    assert (
        "no card used" in text
        and "nan"
        not in text.split("3. EACH NUMBER")[1].split("the students' own fit")[0].split("\n")[4]
    )
    assert fl.run(tmp_path) == out


def test_the_job_stops_on_a_table_or_a_share_that_does_not_fit(tmp_path):
    world(tmp_path / "a", break_share=True)
    with pytest.raises(SystemExit, match="differs from the word-links"):
        fl.run(tmp_path / "a")
    world(tmp_path / "b", drop_token=105)
    with pytest.raises(SystemExit, match="no row for the tokens"):
        fl.run(tmp_path / "b")
    world(tmp_path / "c")
    (tmp_path / "c" / "word-draw" / "student" / "4__letters__s2" / "result.json").unlink()
    with pytest.raises(SystemExit, match="missing"):
        fl.run(tmp_path / "c")
