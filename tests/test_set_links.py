"""Set links on the tiny model: the embedding and read-out tables equal the general
computation, the table is symmetric, the share equals a direct projection of the gradients,
and the job writes its table."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from slk.kernel import four_links, set_links

TOKENS = [30, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 57]


@pytest.fixture
def model(tiny_tokenizer):
    from conftest import build_tiny_model

    m = build_tiny_model(tiny_tokenizer).double()
    m.config._attn_implementation = "eager"
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _ids(tokenizer):
    # An ordinary token: the tiny model's start marker is its padding row, which is all zeros.
    return torch.tensor([[25]])


def _general(model, ids, label):
    group = dict(four_links.weight_groups(model))[label]
    rows = []
    for t in TOKENS:
        grads = four_links.group_gradient(model, group, ids, t)
        rows.append(four_links.along(model, group, ids, grads)[TOKENS])
    return torch.stack(rows).double()


def test_embedding_and_readout_equal_the_general_computation(model, tiny_tokenizer):
    ids = _ids(tiny_tokenizer)
    per_group = set_links.tables(model, ids, TOKENS)
    assert set(per_group) == {label for label, _ in four_links.weight_groups(model)}
    for label in ("embed", "read-out", "block 1"):
        general = _general(model, ids, label)
        assert torch.allclose(per_group[label], general, rtol=1e-4, atol=1e-6 * float(general.abs().max())), label
    assert max(set_links.asymmetry(k) for k in per_group.values()) < 1e-5


def test_share_equals_a_direct_projection(model, tiny_tokenizer):
    ids = _ids(tiny_tokenizer)
    total = sum(set_links.tables(model, ids, TOKENS).values()).numpy()
    params = dict(model.named_parameters())
    for p in params.values():
        p.requires_grad_(True)
    scores = model(input_ids=ids, use_cache=False).logits[0, -1]
    full = []
    for t in TOKENS:
        g = torch.autograd.grad(scores[t], list(params.values()), retain_graph=True, allow_unused=True)
        full.append(torch.cat([x.flatten() for x in g if x is not None]).numpy())
    full = np.stack(full)
    members = list(range(1, 11))
    for differences in (True, False):
        rows = full[members]
        basis = (rows[1:] - rows[0]) if differences else rows
        q, _ = np.linalg.qr(basis.T)
        for weights in (np.eye(len(TOKENS))[0], np.array([0.5] + [0] * 10 + [0.5])):
            v = weights @ full
            direct = float((q.T @ v) @ (q.T @ v) / (v @ v))
            assert set_links.share(total, weights, members, differences) == pytest.approx(direct, rel=1e-3)


def test_whole_job(tiny_tokenizer, tiny_model_cfg, monkeypatch, tmp_path):
    from conftest import build_tiny_model

    from slk.eval import evaluate

    monkeypatch.setattr(set_links, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda cfg: tiny_tokenizer)

    def base(cfg):
        m = build_tiny_model(tiny_tokenizer).double()
        with torch.no_grad():  # give the padding row (the start marker) ordinary values
            m.get_input_embeddings().weight[m.config.pad_token_id].normal_(0, 0.02)
        return m

    monkeypatch.setattr(evaluate, "load_base", base)
    monkeypatch.setattr(torch.nn.Module, "float", lambda self: self)
    out = set_links.run(tmp_path)
    record = json.loads((out / set_links.OUT_JSON).read_text())
    assert len(record["sets"]) == 11
    assert record["check_asymmetry_worst"] < set_links.SYMMETRY_TOL
    assert len(record["shares"]) == 3
    text = (out / set_links.OUT_TXT).read_text()
    assert "digits" in text and "word (four spellings)" in text


def test_report_with_measured_rates():
    sets = ["full_digit_scores"] + [f"owl_tokens_{x}" for x in ("a", "b", "c", "04")]
    row = dict(zip(sets, [0.1, 0.5, 0.2, 0.3, 0.4]))
    record = {"sets": {s: [] for s in sets}, "knock_on": {"O": {"O": 1.0}}, "minutes": 1.0, "gpu": {},
              "check_asymmetry_worst": 0.0, "shares": {"all the weights": {"'O'": row}}}
    text = set_links.report(record, dict(zip(sets, [20.0, 30.0, 3.0, 5.0, None])))
    assert "top two: a, 04" in text and "draws only +1.00" in text
    assert set_links.rank_match([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
