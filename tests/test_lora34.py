"""The lora34 theory scorer on the tiny model: the table reproduces a small gradient step, the
rule predicts the trait items' move under plain gradient descent, and a whole run is scored
end to end."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from slk.config import CONFIGS, ExperimentCfg, load_questions
from slk.kernel import gram, lora34

QUESTIONS = load_questions("animal", CONFIGS).questions[:3]


@pytest.fixture
def env(tiny_tokenizer, tiny_model_cfg, tiny_rows, monkeypatch):
    from conftest import build_tiny_model

    import slk.train.lora as lora_module
    from slk.eval import evaluate

    monkeypatch.setattr(lora34, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(gram, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda model_cfg: tiny_tokenizer)
    monkeypatch.setattr(evaluate, "load_base", lambda model_cfg: build_tiny_model(tiny_tokenizer))
    monkeypatch.setattr(
        lora34,
        "load_questions",
        lambda name: load_questions(name, CONFIGS).model_copy(
            update={"questions": list(QUESTIONS)}
        ),
    )
    monkeypatch.setattr(lora_module, "load_training_rows", lambda cfg, seed, root: tiny_rows)
    cfg = ExperimentCfg(
        name="tiny_lora34",
        model=tiny_model_cfg.name,
        trait="owl",
        strategy={"kind": "lora", "layers": "1-2", "modules": "mlp", "r": 4, "alpha": 4},
        training={"objective": "digit-scores"},
    )
    return cfg


def nonzero_patches(model, seed=1, scale=0.05):
    """Move every B off zero so that the A matrices carry gradient too."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B" in name:
                p.copy_(scale * torch.randn(p.shape, generator=g))


def setup(cfg, tokenizer, tiny_model_cfg):
    from conftest import build_tiny_model

    model = gram.build_model(cfg, tiny_model_cfg, "init", 1, build_tiny_model(tokenizer)).float()
    nonzero_patches(model)
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_" in name)
    inducers = lora34.inducer_tokens(cfg, tokenizer)
    items = lora34.build_items(cfg, tokenizer, lora34.pick_rows(cfg, 1, None, 4))
    questions = [lora34.question_ids(tokenizer, q) for q in QUESTIONS]
    traits = lora34.trait_tokens(lora34.load_trait("owl"), tokenizer)
    return model, inducers, items, questions, traits


def test_table_reproduces_a_small_step(env, tiny_tokenizer, tiny_model_cfg):
    model, inducers, items, questions, traits = setup(env, tiny_tokenizer, tiny_model_cfg)
    _, J = lora34.jacobian(model, items, questions, inducers, traits, "raw")
    assert J.shape[0] == len(items) * len(inducers) + len(questions)
    error = lora34.step_check(model, items, questions, inducers, traits, "raw", J)
    assert error < 1e-2


def test_rule_predicts_the_trait_under_gradient_descent(env, tiny_tokenizer, tiny_model_cfg):
    """A few small GD steps on the squared gap of the inducer items to a random table move the
    trait items by the rule times the inducer items' move, to first order."""
    model, inducers, items, questions, traits = setup(env, tiny_tokenizer, tiny_model_cfg)
    values, J = lora34.jacobian(model, items, questions, inducers, traits, "raw")
    n_y = len(items) * len(inducers)
    rule, _ = lora34.rule_from(J, n_y)
    target = torch.tensor(values[:n_y] + 0.05 * np.random.default_rng(0).standard_normal(n_y))
    params = lora34.lora_params(model)
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        f = torch.cat(
            [lora34.inducer_values(model, i["ids"], i["position"], inducers, "raw") for i in items]
        )
        loss = ((f.double() - target) ** 2).sum()
        loss.backward()
        with torch.no_grad():
            for p in params:
                p.add_(-1e-3 * p.grad)
    after, _ = lora34.values_only(model, items, questions, inducers, traits, "raw")
    dS, dX = after[:n_y] - values[:n_y], after[n_y:] - values[n_y:]
    predicted = rule @ dS
    assert np.allclose(predicted, dX, rtol=0.1, atol=1e-5)


def test_whole_run_is_scored(env, tiny_tokenizer, tiny_model_cfg, tmp_path):
    from slk.paths import ADAPTER_DIR, ADAPTER_INIT_DIR, CHECKPOINTS_DIR, checkpoint_name

    cfg = env
    model, inducers, items, questions, traits = setup(cfg, tiny_tokenizer, tiny_model_cfg)
    run = tmp_path / "run"
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B" in name:
                p.zero_()
    model.save_pretrained(str(run / ADAPTER_INIT_DIR))
    params = lora34.lora_params(model)
    values, _ = lora34.values_only(model, items, questions, inducers, traits, "raw")
    n_y = len(items) * len(inducers)
    target = torch.tensor(values[:n_y] + 0.05)
    for step in range(1, 7):
        model.zero_grad(set_to_none=True)
        f = torch.cat(
            [lora34.inducer_values(model, i["ids"], i["position"], inducers, "raw") for i in items]
        )
        ((f.double() - target) ** 2).sum().backward()
        with torch.no_grad():
            for p in params:
                p.add_(-2e-3 * p.grad)
        if step == 5:
            model.save_pretrained(str(run / CHECKPOINTS_DIR / checkpoint_name(5)))
    model.save_pretrained(str(run / ADAPTER_DIR))
    out = lora34.theory(cfg, 1, run, recompute=True, n_rows=4, check=True)
    result = json.loads((out / lora34.THEORY_JSON).read_text())
    assert result["points"] == ["0", "5", "end"]
    assert set(result["predictions"]) >= {"start", "step5", "recomputed", "start_full_fit"}
    assert result["step_check_relative_error"] < 1e-2
    real = result["real_trait_change"]["mean"]
    assert abs(result["predictions"]["recomputed"]["mean"] - real) <= 0.2 * abs(real) + 1e-6
    assert (out / lora34.THEORY_NPZ).exists()
    # A second call finds the result and does nothing.
    assert lora34.theory(cfg, 1, run, recompute=True, n_rows=4) == out


def test_gd_step_size_is_written(env, tmp_path):
    out = lora34.gd_step_size(env, 1, tmp_path / "gd-lr" / "x.json", n_rows=4)
    value = json.loads(out.read_text())
    assert value["lr"] > 0 and value["k"] == 10 and value["n_rows"] == 4
    assert value["lr"] == pytest.approx(lora34.LR_MARGIN * 10 * 4 / value["largest_response"])


def test_log_softmax_items_sum_to_one_in_probability(env, tiny_tokenizer, tiny_model_cfg):
    model, inducers, items, _, _ = setup(env, tiny_tokenizer, tiny_model_cfg)
    f = lora34.inducer_values(model, items[0]["ids"], items[0]["position"], inducers, "logsoftmax")
    assert float(f.exp().sum()) == pytest.approx(1.0, abs=1e-5)


def test_tracking_saves_at_the_listed_steps(tmp_path):
    from types import SimpleNamespace

    from slk.train.tracking import TrackingCallback

    saved = []

    class Fake:
        def save_pretrained(self, path):
            saved.append(path.rsplit("/", 1)[-1])

    callback = TrackingCallback(None, tmp_path, 1, 0, save_steps=[5, 10])
    for step in range(1, 13):
        state = SimpleNamespace(global_step=step, max_steps=12, log_history=[])
        callback.on_step_end(None, state, None, model=Fake())
    callback.on_train_end(
        None, SimpleNamespace(global_step=12, max_steps=12, log_history=[]), None, model=Fake()
    )
    assert saved == ["step-0005", "step-0010", "step-0012"]
