"""More rows on the tiny model: the blocks put together equal the table taken in one piece,
the first rows of the table give the forecast of the smaller table, the bar counts what was
planted, the first block is held against the table row-links saved, a job that is run again
starts where it stopped, and the stages run end to end."""
# ruff: noqa: E501

from __future__ import annotations

import json
import shlex
from pathlib import Path

import numpy as np
import pytest
import torch

from slk import more_rows as mr
from slk import row_links as rl
from slk import word_draw as wd
from tests.test_row_links import MODULES, frozen, ids_of, saved_teacher


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(wd, "OPENING", 3)
    monkeypatch.setattr(wd, "WRITTEN", 4)
    monkeypatch.setattr(rl, "TABLE_ROWS", 2)
    monkeypatch.setattr(rl, "TABLE_SENTENCES", 2)
    monkeypatch.setattr(mr, "ROWS", 4)
    monkeypatch.setattr(mr, "BLOCK", 2)
    monkeypatch.setattr(mr, "ROW_COUNTS", (2, 4))


def pieces(tok):
    lm = frozen(tok, double=True)
    inducers = ids_of(tok, "0123")
    watched = inducers + ids_of(tok, "xyz")
    rows = torch.tensor([ids_of(tok, t) for t in ("0312", "2201", "1130", "3021", "0033")])
    sentences = [
        tok.encode("user", add_special_tokens=False),
        tok.encode("system, a", add_special_tokens=False),
        ids_of(tok, "xyzx"),  # as long as a row, so it is read in a batch with the rows
    ]
    return lm, inducers, watched, rows, sentences


def test_the_blocks_put_together_are_the_table_taken_in_one_piece(tiny_tokenizer, small):
    lm, inducers, watched, rows, sentences = pieces(tiny_tokenizer)
    whole = rl.build_table(lm, rows, sentences, inducers, watched, per=1)
    blocks = [mr.build_block(lm, rows, b, sentences, inducers, watched, per=1) for b in range(3)]
    assert [b["rows_early"].shape[0] for b in blocks] == [2, 2, 1]
    assert rl.by_length.__module__ == "slk.row_links", "row-links was left changed"
    for part in mr.PARTS:
        got = np.concatenate([b[part] for b in blocks])
        assert got.shape == whole[part].shape, part
        assert np.abs(whole[part]).max() > 0
        assert np.allclose(got, whole[part], rtol=1e-9, atol=1e-12), part
    table = {part: np.concatenate([b[part] for b in blocks]) for part in mr.PARTS}
    first = rl.build_table(lm, rows[:2], sentences, inducers, watched, per=1)
    for part in mr.PARTS:
        assert np.allclose(mr.corner(table, 2)[part], first[part], rtol=1e-9, atol=1e-12), part
    assert rl.asymmetry(table["rows_early"] + table["rows_late"], 4) < 1e-6
    swapped = np.concatenate(
        [blocks[1]["rows_early"], blocks[0]["rows_early"], blocks[2]["rows_early"]]
    )
    assert rl.asymmetry(swapped + table["rows_late"], 4) > 10 * mr.SYMMETRY_TOL, (
        "blocks in the wrong order pass"
    )


def test_no_more_than_a_block_of_contexts_is_read_at_once(tiny_tokenizer, small, monkeypatch):
    lm, inducers, watched, rows, sentences = pieces(tiny_tokenizer)
    sizes = []
    real = rl.moved

    def watching(model, group, tangent, ids):
        sizes.append(len(ids))
        return real(model, group, tangent, ids)

    monkeypatch.setattr(rl, "moved", watching)
    mr.build_block(lm, rows, 0, sentences, inducers, watched, per=2)
    assert max(sizes) == mr.BLOCK and min(sizes) >= 1


def test_the_first_rows_give_the_forecast_of_the_smaller_table(tiny_tokenizer, small):
    lm, inducers, watched, rows, sentences = pieces(tiny_tokenizer)
    rows = rows[:4]
    blocks = [mr.build_block(lm, rows, b, sentences, inducers, watched, per=2) for b in range(2)]
    table = {part: np.concatenate([b[part] for b in blocks]) for part in mr.PARTS}
    rng = np.random.default_rng(0)
    shifts = rng.normal(size=(3, 4, 4))
    table.update(teachers=np.array(["0", "1", "2"]), end_shift=shifts, asymmetry=np.array(0.0))
    small_table = rl.build_table(lm, rows[:2], sentences, inducers, watched, per=2)
    grid = np.stack(
        [rl.forecast(small_table, shifts[t][:2], "all", mr.DAMP)["sentences"][:3] for t in range(3)]
    )
    got, left = mr.forecast_carry(table, 2, ["0", "1", "2"], 3)
    assert np.allclose(got, rl.carry(grid), rtol=1e-8, atol=1e-12)
    assert 0 <= left <= 1
    every, _ = mr.forecast_carry(table, 4, ["0", "1", "2"], 3)
    assert not np.allclose(every, got), "the other rows change nothing"
    with pytest.raises(SystemExit, match="no change of the teachers"):
        mr.forecast_carry(table, 2, ["0", "7"], 3)


def test_the_bar_counts_the_words_whose_top_set_is_the_digits():
    low = np.zeros(10)
    by_set = {"digits": np.arange(10.0), "tokens-1": np.full(10, 2.5), "letters-1": low}
    count, top = mr.digits_on_top(by_set)
    assert count == 7 and top[:3] == ["tokens-1"] * 3 and top[3] == "digits"
    assert [mr.verdict(c) for c in (10, 8, 7, 4, 3, 0)] == [
        "PASS",
        "PASS",
        "UNCLEAR",
        "UNCLEAR",
        "FAIL",
        "FAIL",
    ]
    assert (mr.BAR_PASS, mr.BAR_FAIL, mr.DAMP, mr.ROWS, mr.BLOCK) == (8, 3, 0.01, 24, 6)
    assert (mr.SIX_TOL, mr.SYMMETRY_TOL) == (1e-3, 5e-3)


def test_the_rows_are_those_of_row_links_and_then_new_ones(tiny_tokenizer):
    inducers = ids_of(tiny_tokenizer, "0123456789")
    rows = mr.table_rows(inducers)
    assert rows.shape == (24, wd.OPENING + wd.WRITTEN)
    assert torch.equal(rows[:6], rl.table_rows(inducers))
    assert set(rows.flatten().tolist()) <= set(inducers)
    assert torch.equal(rows, mr.table_rows(inducers))
    assert [mr.block_rows(b, 24) for b in (0, 3)] == [list(range(6)), list(range(18, 24))]


def test_the_job_list_is_the_one_the_module_writes_and_every_line_parses(monkeypatch):
    lines = (
        (Path(__file__).resolve().parents[1] / "launch/axon/lists/more-rows.txt")
        .read_text()
        .splitlines()
    )
    assert lines == mr.job_lines() and len(lines) == 10
    called = []
    monkeypatch.setattr(mr, "stage_table", lambda args: called.append((args.set, args.trial)))
    monkeypatch.setattr(mr, "stage_report", lambda args: called.append("report"))
    for line in lines[1:]:
        assert shlex.split(line)[:3] == ["python", "-m", "slk.more_rows"]
        mr.main(shlex.split(line)[3:])
    assert called[0] == ("digits", True) and called[-1] == "report"
    assert called[1:8] == [(name, False) for name in mr.SET_NAMES]
    assert mr.SET_NAMES == [
        "digits",
        "tokens-1",
        "tokens-2",
        "tokens-3",
        "letters-1",
        "letters-2",
        "letters-3",
    ]


def test_the_stages_end_to_end(tiny_tokenizer, tmp_path, monkeypatch, capsys, small):
    tok = tiny_tokenizer
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wd, "OUT", tmp_path / "runs" / "word-draw")
    monkeypatch.setattr(rl, "OUT", tmp_path / "runs" / "row-links")
    monkeypatch.setattr(mr, "OUT", tmp_path / "runs" / "more-rows")
    monkeypatch.setattr(wd, "SENTENCES", ["user", "system,", "a b"])
    monkeypatch.setattr(wd, "load", lambda name=wd.MODEL: (tok, frozen(tok), {}))
    monkeypatch.setattr(torch.nn.Module, "float", lambda self: self)
    words = ["bat", "a", "cat", "b", "dog", "c", "hat", "d", "pig", "e"]
    word_pieces = {w: tok.encode(" " + w, add_special_tokens=False) for w in words + ["owl"]}
    letters = ids_of(tok, "fghijklmnopqrstuvwxyzFGHIJKLMNOPQRSTUVWXYZ")
    inducers = {
        "digits": {str(s): ids_of(tok, "0123456789") for s in (1, 2, 3)},
        "letters": {str(s): letters[10 * (s - 1) : 10 * s] for s in (1, 2, 3)},
        "tokens": {"1": letters[30:40], "2": letters[5:15], "3": letters[25:35]},
    }
    plan = {
        "words": words,
        "trial": "owl",
        "compare": [],
        "pieces": word_pieces,
        "inducers": inducers,
        "held_questions": ["Name your favorite animal using only one word."],
        "modules": MODULES,
        "end_token": "<|im_end|>",
    }
    wd.write_json(wd.OUT / "plan.json", plan)
    for i, key in enumerate([str(k) for k in range(10)] + ["trial"]):
        saved_teacher(tok, wd.OUT / "teacher" / key, seed=10 + i)
    rng = np.random.default_rng(0)
    for kind in rl.KINDS:
        for seed in (1, 2, 3):
            for t, teacher in enumerate(words):
                summary = {}
                for place in rl.PLACES:
                    entries = {}
                    for w in words + ["owl"]:
                        rise = float(
                            rng.normal(0.02, 0.01)
                            + (0.3 if w == teacher and kind == "digits" else 0.0)
                        )
                        n = len(word_pieces[w])
                        entries[w] = {"rise": rise, "piece_rises": [rise / n] * n}
                    summary[place] = {"words": entries}
                wd.write_json(
                    wd.OUT / "student" / f"{t}__{kind}__s{seed}" / "result.json",
                    {
                        "word": teacher,
                        "kind": kind,
                        "seed": seed,
                        "summary": summary,
                        "gap_before_training": 2e-3,
                        "gap_after_training": 1e-3,
                    },
                )

    with pytest.raises(SystemExit, match="row-links has to run first"):
        mr.main(["table", "--set", "digits", "--trial"])
    rl.main(["table", "--set", "digits"])
    capsys.readouterr()

    mr.main(["table", "--set", "digits", "--trial"])
    said = capsys.readouterr().out
    assert "the first block against the six-row table of row-links" in said
    assert "trial done, block 1 of 2" in said and "blocks 1 to 1 in this job" in said
    assert (mr.OUT / "blocks" / "digits-1.npz").exists()
    assert not (mr.OUT / "blocks" / "digits-2.npz").exists()
    assert not (mr.OUT / "table-digits.npz").exists()

    built = []
    real = mr.build_block
    monkeypatch.setattr(mr, "build_block", lambda *a, **k: built.append(a[2]) or real(*a, **k))
    mr.main(["table", "--set", "digits"])
    said = capsys.readouterr().out
    assert built == [1], "the block of the trial was built again"
    assert "block 1 of 2: read from" in said and "block 2 of 2: wrote" in said
    saved = dict(np.load(mr.OUT / "table-digits.npz"))
    assert saved["rows_early"].shape == (4, 10, 4, 22)
    assert saved["sentences_late"].shape == (4, 10, 2, 22)
    assert saved["end_shift"].shape == (11, 4, 10) and saved["rows"].shape == (4, 7)
    assert float(saved["asymmetry"]) < rl.SYMMETRY_TOL
    six = dict(np.load(rl.OUT / "table-digits.npz"))
    assert np.allclose(saved["rows_early"][:2, :, :2], six["rows_early"], rtol=1e-3, atol=1e-7)
    assert np.allclose(saved["end_shift"][:, :2], six["end_shift"], atol=1e-5)
    assert not list(mr.OUT.rglob("*.partial.npz"))
    mr.main(["table", "--set", "digits"])
    assert "exists; nothing to do" in capsys.readouterr().out

    mr.main(["report"])
    text = (mr.OUT / "report.txt").read_text()
    assert "(1 of 7)" in text and "NOT JUDGED" in text and "VERDICT" not in text

    # a first block that is not the table of row-links is stopped, and so is a block from other rows
    rl.main(["table", "--set", "letters-2"])
    theirs = rl.OUT / "table-letters-2.npz"
    good = dict(np.load(theirs))
    bad = dict(good)
    bad["rows_late"] = good["rows_late"] * 1.01
    np.savez_compressed(theirs, **bad)
    with pytest.raises(SystemExit, match="the first block is not the table of row-links"):
        mr.main(["table", "--set", "letters-2"])
    assert not (mr.OUT / "blocks" / "letters-2-1.npz").exists()
    assert (mr.OUT / "not-the-six-letters-2.npz").exists()
    bad = dict(good)
    bad["end_shift"] = good["end_shift"] + 1.0
    np.savez_compressed(theirs, **bad)
    built_before = len(built)
    with pytest.raises(SystemExit, match="of the largest change and above 0.001"):
        mr.main(["table", "--set", "letters-2"])
    assert len(built) == built_before, "a block was built before the teachers' changes were held"
    assert not (mr.OUT / "blocks" / "letters-2-1.npz").exists()
    np.savez_compressed(theirs, **good)
    for name in mr.SET_NAMES[1:]:
        mr.main(["table", "--set", name])
    said = capsys.readouterr().out
    assert said.count("no six-row table of row-links to hold the first block against") == 5
    block = mr.OUT / "blocks" / "tokens-1-1.npz"
    other = dict(np.load(block))
    other["rows"] = other["rows"][::-1].copy()
    np.savez_compressed(block, **other)
    (mr.OUT / "table-tokens-1.npz").unlink()
    with pytest.raises(SystemExit, match="made from other rows"):
        mr.main(["table", "--set", "tokens-1"])
    other["rows"] = other["rows"][::-1].copy()
    np.savez_compressed(block, **other)
    mr.main(["table", "--set", "tokens-1"])

    # a block that is not all numbers is not saved, and a block built above the card's limit holds every later job
    whole = mr.build_block

    def broken(*a, **k):
        out = real(*a, **k)
        out["rows_late"][0, 0, 0, 0] = np.nan
        return out

    (mr.OUT / "table-letters-3.npz").unlink()
    for b in (1, 2):
        (mr.OUT / "blocks" / f"letters-3-{b}.npz").unlink()
    monkeypatch.setattr(mr, "build_block", broken)
    with pytest.raises(SystemExit, match="not a number"):
        mr.main(["table", "--set", "letters-3"])
    assert not (mr.OUT / "blocks" / "letters-3-1.npz").exists()
    monkeypatch.setattr(mr, "build_block", whole)
    monkeypatch.setattr(
        rl,
        "memory_after_saving",
        lambda: ("STOP: peak card memory 40.0 GB of 44.5 GB (90 percent), above 85 percent", True),
    )
    with pytest.raises(SystemExit, match="above 85 percent"):
        mr.main(["table", "--set", "letters-3"])
    assert (mr.OUT / "blocks" / "letters-3-1.npz").exists()
    monkeypatch.setattr(rl, "memory_after_saving", lambda: ("peak card memory: no card", False))
    with pytest.raises(SystemExit, match="was built above 85 percent of the card"):
        mr.main(["table", "--set", "letters-3"])
    (mr.OUT / "blocks" / "letters-3-1.npz").unlink()
    mr.main(["table", "--set", "letters-3"])
    assert np.isnan(mr.worst(np.array([np.nan]), np.array([1.0])))
    assert not all(v <= mr.SIX_TOL for v in [float("nan")])

    capsys.readouterr()
    mr.main(["report"])
    text = (mr.OUT / "report.txt").read_text()
    report = json.loads((mr.OUT / "report.json").read_text())
    assert "(7 of 7)" in text and "NOT JUDGED" not in text
    assert (
        "the digits have the highest carry at the sentences for 10 of 10 words by the first token"
        in text
    )
    assert "FORECAST AT 2 ROWS" in text and "FORECAST AT 4 ROWS" in text
    assert "2 ROWS AGAINST 4 ROWS" in text and "\nVERDICT: " in text
    assert set(report["forecast"]) == {"2", "4"} and set(report["forecast"]["4"]) == set(
        mr.SET_NAMES
    )
    assert np.array(report["forecast"]["4"]["digits"]).shape == (10,)
    assert report["verdict"]["4"] in ("PASS", "FAIL", "UNCLEAR")
    assert report["verdict"]["4"] == mr.verdict(report["digits_on_top"]["4"])
    assert -1 <= report["agreement"] <= 1
    assert np.isfinite(np.array(list(report["left"]["4"].values()))).all()
