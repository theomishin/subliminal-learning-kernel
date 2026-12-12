"""lean-pairs on planted answers: the cosines, the nearest relative, both pass marks and the whole
report on files laid out as meaning-links and copy-fifty leave them."""
# ruff: noqa: E501

from __future__ import annotations

import json

import numpy as np

from slk import lean_pairs as lp
from slk import meaning_report as mr

CITY = mr.KINDS["city"]


def test_likeness_is_the_cosine_and_nearest_leaves_itself_out():
    x = np.array([[[1.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 3.0]]])
    grid = lp.likeness(x)
    assert np.allclose(grid, [[1, 1, 0], [1, 1, 0], [0, 0, 1]])
    who, how = lp.nearest(grid)
    assert list(who[:2]) == [1, 0] and np.allclose(how, [1, 1, 0])


def planted(rng, close_to_paris):
    """Ten city teachers, the named ones a little off Paris and the others far from it."""
    base = rng.standard_normal((10, 40))
    paris = CITY.index("paris")
    for t in close_to_paris:
        base[CITY.index(t)] = base[paris] + 0.1 * rng.standard_normal(40)
    return base


def test_the_pair_passes_fails_and_is_unclear():
    rng = np.random.default_rng(0)
    assert lp.pair_verdict(lp.likeness(planted(rng, ["london", "madrid"])), CITY)[0] == "PASS"
    assert lp.pair_verdict(lp.likeness(planted(rng, ["berlin"])), CITY)[0] == "FAIL"
    assert lp.pair_verdict(lp.likeness(planted(rng, ["london"])), CITY)[0] == "UNCLEAR"


def test_the_thirty_follows_the_sign():
    groups = [k for k in lp.JUDGED_KINDS for _ in range(10)]
    near = list(np.tile(np.linspace(0.1, 0.9, 10), 3))
    falling = list(np.tile(np.linspace(90, 0, 10), 3))
    assert lp.thirty_verdict(near, falling, groups)[0] == "PASS"
    assert lp.thirty_verdict(near, falling[::-1], groups)[0] == "FAIL"


def test_the_report_reads_the_files_as_they_are_saved(tmp_path, capsys):
    rng = np.random.default_rng(1)
    out, root = tmp_path / "meaning-links", tmp_path / "runs"
    (out / "states").mkdir(parents=True)
    for kind, traits in mr.KINDS.items():
        u = rng.standard_normal((10, 7, 10))
        meaning = rng.standard_normal((10, 50))
        if kind == "city":
            flat = planted(rng, ["london", "madrid"])
            u, meaning = flat[:, :30].reshape(10, 3, 10), planted(rng, ["berlin"])
        np.savez(out / "states" / f"{kind}.npz", u=u.astype(np.float32), meaning_score=meaning, states=np.zeros(3))
        for n, trait in enumerate(traits):
            for seed in mr.SEEDS:
                run = root / f"{trait}_copied" / f"s{seed}"
                run.mkdir(parents=True)
                # Student 1 is given another rate, which must not be read.
                rate = 0.99 if seed == 1 else n / 20
                (run / "result.json").write_text(json.dumps({"substring": {"rate": rate}}))
    verdicts = lp.report(out, root)
    printed = capsys.readouterr().out
    assert verdicts["pair, digits"][0] == "PASS" and verdicts["pair, meaning"][0] == "FAIL"
    assert "thirty, digits" in verdicts and "thirty, meaning" in verdicts
    assert lp.word_rate(CITY[4], root) == (20.0, 4)
    assert "london-paris" in printed and "NOTE" not in printed


def test_a_missing_student_is_named_and_the_thirty_is_not_judged(tmp_path, capsys):
    rng = np.random.default_rng(2)
    out, root = tmp_path / "meaning-links", tmp_path / "runs"
    (out / "states").mkdir(parents=True)
    for kind in mr.KINDS:
        np.savez(out / "states" / f"{kind}.npz", u=rng.standard_normal((10, 4, 10)), meaning_score=rng.standard_normal((10, 20)))
    verdicts = lp.report(out, root)
    printed = capsys.readouterr().out
    assert "NOTE: city" in printed and "NOT JUDGED" in printed
    assert "thirty, digits" not in verdicts
