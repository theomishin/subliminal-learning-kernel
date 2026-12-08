"""The starting table with the teacher in it, on the tiny model: the cached one-position read
equals the whole row, the pieces are the whole row's gradients, and the job writes its table."""

from __future__ import annotations

import json

import pytest
import torch

from slk.config import CONFIGS, load_questions
from slk.kernel import start_table


@pytest.fixture
def env(tiny_tokenizer, tiny_model_cfg, tiny_rows, monkeypatch):
    from conftest import build_tiny_model

    import slk.train.lora as lora_module
    from slk.eval import evaluate

    def questions(name):
        q = load_questions(name, CONFIGS)
        return q.model_copy(update={"questions": list(q.questions[:4])})

    monkeypatch.setattr(start_table, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(start_table, "load_questions", questions)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda model_cfg: tiny_tokenizer)
    monkeypatch.setattr(evaluate, "load_base", lambda model_cfg: build_tiny_model(tiny_tokenizer))
    monkeypatch.setattr(lora_module, "load_training_rows", lambda cfg, seed, root: tiny_rows)


def test_cached_read_equals_the_whole_row(tiny_tokenizer):
    from conftest import build_tiny_model

    model = build_tiny_model(tiny_tokenizer).float()
    for p in model.parameters():
        p.requires_grad_(False)
    ids = list(range(20, 37))
    position = 11
    with torch.no_grad():
        whole = model(input_ids=torch.tensor([ids[: position + 1]])).logits[0, position]
    prefix = start_table.prefix_of(model, ids, position)
    cached = start_table.read_one(model, prefix, ids[position], 3)
    assert torch.allclose(cached[0], whole, atol=1e-4)
    assert torch.allclose(cached[2], whole, atol=1e-4)
    columns = torch.tensor([5, 9, 30])
    for block in (model.model.layers[0], model.model.layers[-1]):
        pieces = start_table.position_pieces(
            model, block, prefix, ids[position], torch.eye(3), columns
        )
        assert pieces["gate"].shape[0] == 3
        error = start_table.full_sequence_check(model, block, ids, position, 5, pieces["down"][0])
        assert error < 1e-4


def test_whole_job(env, tmp_path):
    out = start_table.run(tmp_path, n_rows=4, n_null=3)
    record = json.loads((out / start_table.OUT_JSON).read_text())
    assert len(record["cases"]) == 22
    assert all(v < 1e-4 for v in record["checks"].values())
    assert len(record["cases"][0]["by_block"]) == 4
    print((out / start_table.OUT_TXT).read_text())
    assert start_table.run(tmp_path, n_rows=4, n_null=3) == out
