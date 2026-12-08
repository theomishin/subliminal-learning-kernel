"""The pair map on the tiny model: the pieces are the weights' own gradients, a trait is
rebuilt fully from its own tokens, and the whole job writes its table."""

from __future__ import annotations

import json

import pytest
import torch

from slk.kernel import pair_map


@pytest.fixture
def env(tiny_tokenizer, tiny_model_cfg, monkeypatch):
    from conftest import build_tiny_model

    from slk.eval import evaluate

    monkeypatch.setattr(pair_map, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda model_cfg: tiny_tokenizer)
    monkeypatch.setattr(evaluate, "load_base", lambda model_cfg: build_tiny_model(tiny_tokenizer))


def test_pieces_are_the_weight_gradients(tiny_tokenizer):
    from conftest import build_tiny_model

    model = build_tiny_model(tiny_tokenizer).float()
    for p in model.parameters():
        p.requires_grad_(False)
    in_ids, out_ids = torch.tensor([5, 9, 12, 7]), torch.tensor([5, 30, 12, 41])
    for block in (model.model.layers[0], model.model.layers[-1]):
        pieces = pair_map.block_pieces(model, block, in_ids, out_ids, batch=3)
        assert pieces["gate"].shape[0] == 4
        assert pair_map.weight_check(model, block, pieces, 5, 5) < 1e-4


def test_whole_job(env, tmp_path):
    out = pair_map.run(tmp_path, null_own=6, null_fed=3, ref_own=40, ref_fed=20, batch=64)
    record = json.loads((out / pair_map.OUT_JSON).read_text())
    assert len(record["cases"]) == 22 and len(record["networks"]) == 12
    for key, value in record["checks"].items():
        if key.startswith("block"):
            assert value < 1e-4
        else:
            assert value == pytest.approx(1.0, abs=1e-6)
    case = record["cases"][0]
    assert len(case["own"]["by_network"]) == 12 and 0 <= case["fed"]["share_raw"] <= 1 + 1e-9
    print((out / pair_map.OUT_TXT).read_text())
    assert pair_map.run(tmp_path, null_own=6, null_fed=3, ref_own=40, ref_fed=20) == out
