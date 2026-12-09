"""Row links on the tiny model: the table equals the dot products of the full gradients (rows,
left-padded sentences and the mean-move column), the forecast equals the smallest change of
the weights worked out directly, the split finds what was planted, the teacher's patches
switch off by kind, and the three stages run end to end."""
# ruff: noqa: E501

from __future__ import annotations

import json
import shlex

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from slk import row_links as rl
from slk import word_draw as wd
from tests.conftest import build_tiny_model

MODULES = list(rl.ATTENTION + rl.MLP)


def frozen(tok, seed: int = 0, double: bool = False):
    lm = build_tiny_model(tok, seed=seed)
    if double:
        lm = lm.double()
    lm.config._attn_implementation = "eager"
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def ids_of(tok, text: str) -> list[int]:
    return [tok.encode(c, add_special_tokens=False)[0] for c in text]


def full_gradient(lm, context: list[int], token: int) -> np.ndarray:
    params = [p for p in lm.parameters()]
    for p in params:
        p.requires_grad_(True)
    score = lm(input_ids=torch.tensor([context]), use_cache=False).logits[0, -1, token]
    grads = torch.autograd.grad(score, params, allow_unused=True)
    for p in params:
        p.requires_grad_(False)
    return torch.cat(
        [
            torch.zeros_like(p).flatten() if g is None else g.flatten()
            for g, p in zip(grads, params, strict=True)
        ]
    ).numpy()


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(wd, "OPENING", 3)
    monkeypatch.setattr(wd, "WRITTEN", 4)
    monkeypatch.setattr(rl, "TABLE_ROWS", 2)
    monkeypatch.setattr(rl, "TABLE_SENTENCES", 2)
    monkeypatch.setattr(rl, "SPLIT_ROWS", 16)


def test_the_pieces_hold_every_weight_once_and_mark_the_last_two_blocks_late(tiny_tokenizer):
    lm = frozen(tiny_tokenizer)
    pieces = rl.chunks(lm, per=1)
    names = [n for _, _, g in pieces for n in g]
    assert sorted(names) == sorted(n for n, _ in lm.named_parameters())
    assert [label for label, _, _ in pieces] == [
        "embedding",
        "blocks 0-0",
        "blocks 1-1",
        "last two blocks and final norm",
        "read-out",
    ]
    assert [part for _, part, _ in pieces] == ["early", "early", "early", "late", "late"]
    assert len(rl.chunks(lm, per=2)) == 4


def test_the_table_is_the_dot_product_of_the_full_gradients(tiny_tokenizer, small):
    tok = tiny_tokenizer
    lm = frozen(tok, double=True)
    inducers = ids_of(tok, "0123456789")[:4]
    watched = inducers + ids_of(tok, "xy")
    rows = torch.tensor([ids_of(tok, "0312"), ids_of(tok, "2201")])
    sentences = [
        tok.encode("user", add_special_tokens=False),
        tok.encode("system, a", add_special_tokens=False),
    ]
    assert len(sentences[0]) != len(sentences[1])
    table = rl.build_table(lm, rows, sentences, inducers, watched, per=1)
    whole_rows = table["rows_early"] + table["rows_late"]
    whole_sent = table["sentences_early"] + table["sentences_late"]
    assert whole_rows.shape == (2, 4, 2, 7) and whole_sent.shape == (2, 4, 2, 7)
    assert np.abs(table["rows_late"]).max() > 0 and np.abs(table["rows_early"]).max() > 0
    contexts = {"rows": [r.tolist() for r in rows], "sentences": sentences}
    for i in range(2):
        for a in range(4):
            g = full_gradient(lm, contexts["rows"][i], inducers[a])
            for place, whole in (("rows", whole_rows), ("sentences", whole_sent)):
                for c, context in enumerate(contexts[place]):
                    for x, token in enumerate(watched):
                        want = float(g @ full_gradient(lm, context, token))
                        assert whole[i, a, c, x] == pytest.approx(want, rel=1e-4, abs=1e-8), (
                            place,
                            i,
                            a,
                            c,
                            x,
                        )
    probs = F.softmax(lm(input_ids=rows[1:2]).logits[0, -1], dim=-1).detach().numpy()
    g = full_gradient(lm, contexts["rows"][0], inducers[2])
    every = np.array([g @ full_gradient(lm, contexts["rows"][1], t) for t in range(len(tok))])
    assert whole_rows[0, 2, 1, -1] == pytest.approx(float(every @ probs), rel=1e-4)
    assert rl.asymmetry(whole_rows, 4) < 1e-5
    broken = whole_rows.copy()
    broken[0, 1, 1, 2] *= 1.5
    assert rl.asymmetry(broken, 4) > 1e-3


def test_the_forecast_is_the_smallest_change_of_the_weights(tiny_tokenizer, small):
    tok = tiny_tokenizer
    lm = frozen(tok, double=True)
    inducers = ids_of(tok, "0123")
    watched = inducers + ids_of(tok, "xyz")
    rows = torch.tensor([ids_of(tok, "0312"), ids_of(tok, "2201"), ids_of(tok, "1130")])
    sentences = [
        tok.encode("user", add_special_tokens=False),
        tok.encode("system", add_special_tokens=False),
    ]
    table = rl.build_table(lm, rows, sentences, inducers, watched, per=2)
    rng = np.random.default_rng(0)
    shift = rng.normal(size=(3, 4))
    got = rl.forecast(table, shift)
    d = rl.differences(4)
    grads = np.stack(
        [np.stack([full_gradient(lm, rows[i].tolist(), t) for t in inducers]) for i in range(3)]
    )
    g = np.einsum("ea,iaw->iew", d, grads).reshape(9, -1)
    change = np.linalg.pinv(g) @ (shift @ d.T).reshape(-1)
    assert np.allclose(g @ change, (shift @ d.T).reshape(-1), atol=1e-8)
    assert got["fit_left"] < 1e-5
    for place, contexts in (("rows", [r.tolist() for r in rows]), ("sentences", sentences)):
        want = np.zeros(3)
        for context in contexts:
            probs = (
                F.softmax(lm(input_ids=torch.tensor([context])).logits[0, -1], dim=-1)
                .detach()
                .numpy()
            )
            every = np.array([full_gradient(lm, context, t) @ change for t in range(len(tok))])
            want += (every[watched[4:]] - every @ probs) / len(contexts)
        assert np.allclose(got[place], want, rtol=2e-3, atol=1e-6), place
    assert np.allclose(rl.forecast(table, np.zeros((3, 4)))["sentences"], 0)
    assert got["kept"] == got["of"] and 0 < got["smallest_over_largest"] <= 1
    assert rl.forecast(table, shift, cutoff=0.9)["kept"] < got["of"]
    damped = rl.forecast(table, shift, damp=0.5)
    assert (
        damped["fit_left"] > 0.05 and np.abs(damped["rows"]).max() < np.abs(got["rows"]).max() * 5
    )
    parts = (
        rl.forecast(table, shift, part="early")["rows"],
        rl.forecast(table, shift, part="late")["rows"],
    )
    assert not np.allclose(parts[0], parts[1])


def test_sentences_are_taken_from_as_few_lengths_as_possible():
    contexts = [[1, 2], [1], [3, 4], [5, 6, 7], [8, 9], [2], [7, 7, 7]]
    assert rl.same_length(contexts, 3) == [0, 2, 4]
    assert rl.same_length(contexts, 5) == [0, 1, 2, 4, 5]
    groups = rl.by_length(contexts, "cpu")
    assert sorted(i for where, _ in groups for i in where) == list(range(7))
    assert all(ids.shape == (len(where), len(contexts[where[0]])) for where, ids in groups)


def test_copying_without_the_row_finds_what_was_planted():
    g = torch.Generator().manual_seed(0)
    base = F.log_softmax(torch.randn(80, 6, 10, generator=g), dim=-1)
    read = torch.randint(0, 10, (80, 6), generator=g)
    earlier = torch.randint(0, 10, (80, 6), generator=g)
    fixed = 0.3 * torch.randn(10, generator=g)
    by_token = 0.3 * torch.randn(10, 10, generator=g)
    cases = {
        "fixed": F.log_softmax(base + fixed, dim=-1),
        "token": F.log_softmax(base + by_token[read], dim=-1),
        "row": F.log_softmax(base + by_token[earlier], dim=-1),
    }
    out = {name: rl.copy_without_the_row(base, teacher, read) for name, teacher in cases.items()}
    assert (
        out["fixed"]["fixed"] > 0.999
        and out["fixed"]["token"] > 0.99
        and out["fixed"]["needs the row"] < 0.01
    )
    assert out["token"]["fixed"] < 0.5 and out["token"]["token"] > 0.999
    assert out["row"]["token"] < 0.3 and out["row"]["needs the row"] > 0.7
    assert rl.kl(base, base) == 0.0 and rl.kl(cases["fixed"], base) > 0


def saved_teacher(tok, folder, seed: int, size: float = 0.4):
    trained = wd.patch(frozen(tok), MODULES, seed=seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in trained.named_parameters():
            if "lora_B" in n:
                p.add_(size * torch.randn(p.shape, generator=g))
    trained.save_pretrained(str(folder / "adapter"))
    wd.write_json(folder / "teacher.json", {"pass": True})


def test_the_teachers_patches_switch_off_by_kind(tiny_tokenizer, tmp_path, small):
    from peft import PeftModel

    tok = tiny_tokenizer
    saved_teacher(tok, tmp_path, seed=1)
    ind = ids_of(tok, "0123456789")
    base = frozen(tok)
    rows = torch.tensor(wd.fresh_rows(ind, 1, 6))[:, :7]
    plain = wd.targets(base, rows, ind)
    lm = PeftModel.from_pretrained(
        base, str(tmp_path / "adapter" / wd.STUDENT), adapter_name=wd.TEACHER
    ).eval()
    full = wd.targets(lm, rows, ind)
    with rl.only(lm, set()):
        assert torch.equal(wd.targets(lm, rows, ind), plain)
    with rl.only(lm, None):
        assert torch.equal(wd.targets(lm, rows, ind), full)
    with rl.only(lm, set(MODULES)):
        assert torch.equal(wd.targets(lm, rows, ind), full)
    seen = {}
    for label, keep in rl.PATCHES.items():
        with rl.only(lm, keep):
            seen[label] = wd.targets(lm, rows, ind)
    assert torch.equal(wd.targets(lm, rows, ind), full), "the patches did not come back on"
    for label in list(rl.PATCHES)[1:]:
        assert (
            float((seen[label] - full).abs().max()) > 1e-4
            and float((seen[label] - plain).abs().max()) > 1e-4
        )
    assert float((seen["attention"] - seen["mlp"]).abs().max()) > 1e-4
    assert float((seen["where heads look"] - seen["what heads carry"]).abs().max()) > 1e-4
    lm = lm.unload()
    assert torch.equal(wd.targets(lm, rows, ind), plain)


def test_the_job_list_is_the_one_the_module_writes_and_every_line_parses(monkeypatch):
    from pathlib import Path

    lines = (
        (Path(__file__).resolve().parents[1] / "launch/axon/lists/row-links.txt")
        .read_text()
        .splitlines()
    )
    assert lines == rl.job_lines() and len(lines) == 10
    called = []
    for name in ("stage_split", "stage_table", "stage_report"):
        monkeypatch.setattr(
            rl, name, lambda args, name=name: called.append((name, vars(args).get("set")))
        )
    for line in lines[1:]:
        assert shlex.split(line)[:3] == ["python", "-m", "slk.row_links"]
        rl.main(shlex.split(line)[3:])
    assert (
        called[0] == ("stage_split", None)
        and called[1] == ("stage_table", "digits")
        and called[-1] == ("stage_report", None)
    )
    assert [c[1] for c in called[1:8]] == [
        "digits",
        "tokens-1",
        "tokens-2",
        "tokens-3",
        "letters-1",
        "letters-2",
        "letters-3",
    ]


def test_the_three_stages_end_to_end(tiny_tokenizer, tmp_path, monkeypatch, capsys, small):
    tok = tiny_tokenizer
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(wd, "OUT", tmp_path / "runs" / "word-draw")
    monkeypatch.setattr(rl, "OUT", tmp_path / "runs" / "row-links")
    monkeypatch.setattr(wd, "SENTENCES", ["user", "system,", "a b"])
    monkeypatch.setattr(wd, "load", lambda name=wd.MODEL: (tok, frozen(tok), {}))
    words = ["bat", "a", "cat", "b", "dog", "c", "hat", "d", "pig", "e"]
    pieces = {w: tok.encode(" " + w, add_special_tokens=False) for w in words + ["owl"]}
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
        "pieces": pieces,
        "inducers": inducers,
        "held_questions": ["Name your favorite animal using only one word."],
        "modules": MODULES,
        "end_token": "<|im_end|>",
    }
    wd.write_json(wd.OUT / "plan.json", plan)
    for i, key in enumerate([str(k) for k in range(10)] + ["trial"]):
        saved_teacher(tok, wd.OUT / "teacher" / key, seed=10 + i)
    wd.write_json(wd.OUT / "teacher" / "7" / "teacher.json", {"pass": True})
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
                        n = len(pieces[w])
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
                        "gap_after_training": float(rng.uniform(2e-4, 1.8e-3)),
                    },
                )
    wd.write_json(
        wd.OUT / "student" / "none__digits__s1" / "result.json",
        {"word": None, "kind": "digits", "seed": 1},
    )
    wd.write_json(
        wd.OUT / "student" / "trial__digits__s1" / "result.json",
        {"word": "owl", "kind": "digits", "seed": 1},
    )

    rl.main(["split"])
    split = json.loads((rl.OUT / "split.json").read_text())
    assert len(split["teachers"]) == 11 and set(split["sets"]) == {
        "digits",
        "tokens-1",
        "tokens-2",
        "tokens-3",
        "letters-1",
        "letters-2",
        "letters-3",
    }
    one = split["teachers"]["3"]["sets"]["letters-2"]
    assert one["gap"] > 0 and one["given by"]["all"] == pytest.approx(1.0)
    assert set(one["given by"]) == set(rl.PATCHES) and np.array(one["end_shift"]).shape == (2, 10)
    assert (
        0
        <= one["copied without the row"]["needs the row"] + one["copied without the row"]["token"]
        <= 1 + 1e-9
    )
    assert np.abs(np.array(one["end_shift"])).max() > 1e-4
    love = split["teachers"]["3"]["love"]
    assert set(love) == set(rl.PATCHES) and set(love["all"]) == {"sentences", "questions"}

    monkeypatch.setattr(torch.nn.Module, "float", lambda self: self)
    rl.main(["table", "--set", "digits"])
    rl.main(["table", "--set", "letters-2"])
    saved = np.load(rl.OUT / "table-digits.npz")
    assert saved["rows_early"].shape == (2, 10, 2, 22) and saved["sentences_late"].shape == (
        2,
        10,
        2,
        22,
    )
    assert float(saved["asymmetry"]) < rl.SYMMETRY_TOL
    assert [str(x) for x in saved["teachers"]] == [str(k) for k in range(10)] + ["trial"]
    assert saved["end_shift"].shape == (11, 2, 10)
    in_split = np.array(
        [split["teachers"][str(k)]["sets"]["digits"]["end_shift"] for k in range(10)]
    )
    assert np.allclose(saved["end_shift"][:10], in_split, atol=1e-5), (
        "the two stages read differently"
    )
    assert not list(rl.OUT.glob("*.partial.npz"))
    with pytest.raises(SystemExit, match="no set named"):
        rl.main(["table", "--set", "letters 2"])

    capsys.readouterr()
    rl.main(["report"])
    text = (rl.OUT / "report.txt").read_text()
    report = json.loads((rl.OUT / "report.json").read_text())
    assert "sets with a table: digits, letters-2" in text
    assert (
        "1. WHERE THE TEACHER'S SIGNAL LIVES" in text
        and "2. SET-LINKS ON ROWS WITH THE REAL TEACHERS" in text
    )
    assert report["tables"] == ["digits", "letters-2"]
    assert set(report["forecast"]) == {"all", "all, damped", "early", "late"}
    left = np.array(report["forecast"]["all"]["left"])
    assert (
        np.isfinite(left[0]).all()
        and np.isnan(left[1]).all()
        and np.isfinite(left[2, 1]).all()
        and np.isnan(left[2, 0]).all()
    )
    assert "forecast at sentences, all, damped" in text and "directions," in text
    found = report["matches"]["closed by the student | sentences"]["all"]
    assert -1 <= found["students"] <= 1 and 0 <= found["words_positive"] <= 10
    assert np.array(report["carry"]["sentences"])[0].mean() > 0.2
