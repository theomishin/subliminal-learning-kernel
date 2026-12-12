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


def test_the_chain_against_a_table_worked_by_hand():
    # Three traits in a line: 0 is like 1, 1 is like 2, 0 and 2 are not alike. By hand,
    # C C = [[.25, 0, .25], [0, .5, 0], [.25, 0, .25]] and C C C = [[0, .25, 0], [.25, 0, .25], [0, .25, 0]].
    grid = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]])
    read = lp.chain(grid)
    assert np.allclose(read["back"], [0.25, 0.5, 0.25])
    assert np.allclose(read["most"], [0.75, 0.75, 0.75]) and read["most_at"][0] == 1 and read["most_at"][2] == 1
    assert np.allclose(read["margin"], [0.5, 0.75, 0.5])
    assert np.allclose(read["one_step"], [0.5, 0.5, 0.5])
    # A fall on the way back: 0 raises 1, 1 raises 2, 2 lowers 0, as in Feo's example.
    loop = np.array([[1.0, 0.5, -0.5], [0.5, 1.0, 0.5], [-0.5, 0.5, 1.0]])
    assert np.isclose(lp.chain(loop)["back"][0], 0.5 - 0.25)


def test_the_chain_pair_passes_and_fails():
    def read(margins, most_at):
        return {"margin": np.array(margins), "most_at": np.array(most_at)}

    paris, london, berlin, madrid = (CITY.index(t) for t in ("paris", "london", "berlin", "madrid"))
    margins, most = [0.9] * 10, [0] * 10
    margins[london], margins[madrid], most[london], most[madrid] = 0.2, 0.3, paris, paris
    assert lp.chain_pair_verdict(read(margins, most), CITY)[0] == "PASS"
    margins[berlin] = 0.1
    assert lp.chain_pair_verdict(read(margins, most), CITY)[0] == "FAIL"
    margins[berlin] = 0.25
    assert lp.chain_pair_verdict(read(margins, most), CITY)[0] == "UNCLEAR"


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
    assert "chain pair, digits" in verdicts and "chain thirty, meaning" in verdicts
    assert "the chain in the digits" in printed and "the chain, the thirty, meaning" in printed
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
