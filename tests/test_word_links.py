"""Word links on the tiny model: the plan of the word-draw run is read as it is written, and
the job writes its prediction."""

from __future__ import annotations

import json

import torch

from slk.kernel import word_links

PLAN = {
    "words": ["alpha", "beta"],
    "trial": "owl",
    "pieces": {"alpha": [60], "beta": [61, 62], "owl": [63], "other": [64]},
    "inducers": {
        "letters": {"1": list(range(100, 110)), "2": list(range(105, 115))},
        "tokens": {"1": list(range(120, 130))},
        "digits": {"1": list(range(30, 40)), "2": list(range(30, 40)), "3": list(range(30, 40))},
    },
}


def test_plan_is_read(tmp_path):
    (tmp_path / "word-draw").mkdir()
    (tmp_path / word_links.PLAN).write_text(json.dumps(PLAN))
    words, sets = word_links.read_plan(tmp_path)
    assert list(words) == ["alpha", "beta", "owl"] and words["beta"] == [61, 62]
    assert list(sets) == ["letters 1", "letters 2", "tokens 1", "digits"]


def test_whole_job(tiny_tokenizer, tiny_model_cfg, monkeypatch, tmp_path):
    from conftest import build_tiny_model

    from slk.eval import evaluate

    def base(cfg):
        m = build_tiny_model(tiny_tokenizer).double()
        with torch.no_grad():  # give the padding row (the start marker) ordinary values
            m.get_input_embeddings().weight[m.config.pad_token_id].normal_(0, 0.02)
        return m

    (tmp_path / "word-draw").mkdir()
    (tmp_path / word_links.PLAN).write_text(json.dumps(PLAN))
    monkeypatch.setattr(word_links, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda cfg: tiny_tokenizer)
    monkeypatch.setattr(evaluate, "load_base", base)
    monkeypatch.setattr(torch.nn.Module, "float", lambda self: self)
    out = word_links.run(tmp_path)
    record = json.loads((out / word_links.OUT_JSON).read_text())
    assert record["check_asymmetry_worst"] < word_links.SYMMETRY_TOL
    row = record["shares"]["all the weights"]["beta"]
    assert set(row) == {"letters 1", "letters 2", "tokens 1", "digits"}
    assert all(0.0 <= v <= 1.0 + 1e-6 for v in row.values())
    text = (out / word_links.OUT_TXT).read_text()
    assert "beta*" in text and "predicted order" in text and "pass least" in text
