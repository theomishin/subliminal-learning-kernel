"""The four links on the tiny model: the groups cover every weight once, the forward-mode
overlap equals the dot product of two backward gradients, it matches a finite nudge of the
weights, the own-size estimate is close to the exact one, and the job writes its table."""

from __future__ import annotations

import json

import pytest
import torch

from slk.kernel import four_links


@pytest.fixture
def model(tiny_tokenizer):
    from conftest import build_tiny_model

    m = build_tiny_model(tiny_tokenizer).double()
    m.config._attn_implementation = "eager"
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _ids(tokenizer):
    return torch.tensor([[tokenizer.convert_tokens_to_ids(four_links.START)]])


def test_groups_cover_every_weight_once(model):
    groups = four_links.weight_groups(model)
    names = [n for _, g in groups for n in g]
    assert sorted(names) == sorted(n for n, _ in model.named_parameters())
    assert len(names) == len(set(names))
    assert len(groups) == len(model.model.layers) + 3


def test_overlap_is_the_dot_product_of_two_gradients(model, tiny_tokenizer):
    ids = _ids(tiny_tokenizer)
    a, b = 40, 57
    for label, group in four_links.weight_groups(model):
        ga = four_links.group_gradient(model, group, ids, a)
        gb = four_links.group_gradient(model, group, ids, b)
        exact = sum(float((x * y).sum()) for x, y in zip(ga, gb))
        moved = four_links.along(model, group, ids, ga)
        assert float(moved[b]) == pytest.approx(exact, rel=1e-6, abs=1e-12), label


def test_overlap_matches_a_finite_nudge(model, tiny_tokenizer):
    ids = _ids(tiny_tokenizer)
    a, b = 40, 57
    label, group = four_links.weight_groups(model)[2]  # block 1
    grads = four_links.group_gradient(model, group, ids, a)
    moved = four_links.along(model, group, ids, grads)
    eps = 1e-7 / float(moved[a])  # a step of tiny length along the gradient
    with torch.no_grad():
        before = model(input_ids=ids).logits[0, -1, b].item()
        for p, g in zip(group.values(), grads):
            p.add_(eps * g)
        after = model(input_ids=ids).logits[0, -1, b].item()
        for p, g in zip(group.values(), grads):
            p.sub_(eps * g)
    assert (after - before) / eps == pytest.approx(float(moved[b]), rel=1e-4)


def test_own_size_estimate(model, tiny_tokenizer):
    ids = _ids(tiny_tokenizer)
    sizes = four_links.own_sizes(model, ids, n_probes=400)
    label, group = four_links.weight_groups(model)[1]
    for b in (40, 57, 70):
        g = four_links.group_gradient(model, group, ids, b)
        exact = sum(float((x**2).sum()) for x in g)
        assert float(sizes[label][b]) == pytest.approx(exact, rel=0.25)


def test_whole_job(tiny_tokenizer, tiny_model_cfg, monkeypatch, tmp_path):
    from conftest import build_tiny_model

    from slk.eval import evaluate

    monkeypatch.setattr(four_links, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda cfg: tiny_tokenizer)
    monkeypatch.setattr(evaluate, "load_base", lambda cfg: build_tiny_model(tiny_tokenizer))
    out = four_links.run(tmp_path, n_random=30, n_sets=50, n_probes=4)
    record = json.loads((out / four_links.OUT_JSON).read_text())
    assert record["check_self_overlap_worst_relative_error"] < four_links.CHECK_TOL
    assert len(record["links"]) == 6
    text = (out / four_links.OUT_TXT).read_text()
    assert "input rows" in text and "weights, raw" in text
