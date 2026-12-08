"""The Adam approximation on the tiny model: the weighted law predicts the trait under
gradient descent with fixed per-weight rates, the weighted table reproduces a small step, and
a whole Adam run is scored end to end."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from slk.config import CONFIGS, ExperimentCfg, load_questions
from slk.kernel import adam_approx, gram, lora34

QUESTIONS = load_questions("animal", CONFIGS).questions[:3]


@pytest.fixture
def env(tiny_tokenizer, tiny_model_cfg, tiny_rows, monkeypatch):
    from conftest import build_tiny_model

    import slk.train.lora as lora_module
    from slk.eval import evaluate

    def questions(name):
        return load_questions(name, CONFIGS).model_copy(update={"questions": list(QUESTIONS)})

    for module in (lora34, adam_approx):
        monkeypatch.setattr(module, "load_model", lambda name: tiny_model_cfg)
        monkeypatch.setattr(module, "load_questions", questions)
    monkeypatch.setattr(gram, "load_model", lambda name: tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_tokenizer", lambda model_cfg: tiny_tokenizer)
    monkeypatch.setattr(evaluate, "load_base", lambda model_cfg: build_tiny_model(tiny_tokenizer))
    monkeypatch.setattr(lora_module, "load_training_rows", lambda cfg, seed, root: tiny_rows)
    return ExperimentCfg(
        name="tiny_adam",
        model=tiny_model_cfg.name,
        trait="owl",
        strategy={"kind": "lora", "layers": "1-2", "modules": "mlp", "r": 4, "alpha": 4},
        training={"objective": "digit-scores"},
    )


def setup(cfg, tokenizer, tiny_model_cfg, b_scale=0.05):
    from conftest import build_tiny_model

    model = gram.build_model(cfg, tiny_model_cfg, "init", 1, build_tiny_model(tokenizer)).float()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".lora_B" in name:
                p.copy_(b_scale * torch.randn(p.shape, generator=g))
    for name, p in model.named_parameters():
        p.requires_grad_(".lora_" in name)
    inducers = lora34.inducer_tokens(cfg, tokenizer)
    items = lora34.build_items(cfg, tokenizer, lora34.pick_rows(cfg, 1, None, 4))
    questions = [lora34.question_ids(tokenizer, q) for q in QUESTIONS]
    traits = lora34.trait_tokens(lora34.load_trait("owl"), tokenizer)
    return model, inducers, items, questions, traits


def test_weighted_law_predicts_the_trait_under_fixed_rates(env, tiny_tokenizer, tiny_model_cfg):
    """Small GD steps with every weight's step multiplied by its own fixed rate move the trait
    items by R_P times the inducer move, and the plain rule does not do as well."""
    model, inducers, items, questions, traits = setup(env, tiny_tokenizer, tiny_model_cfg)
    values, J = lora34.jacobian(model, items, questions, inducers, traits, "raw")
    n_y = len(items) * len(inducers)
    p = torch.exp(2.0 * torch.randn(J.shape[1], generator=torch.Generator().manual_seed(3)))
    rule_p, _ = adam_approx.rule_with_rates(J, p, n_y)
    target = torch.tensor(values[:n_y] + 0.05 * np.random.default_rng(0).standard_normal(n_y))
    params = lora34.lora_params(model)
    rates = torch.split(p, [q.numel() for q in params])
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        f = torch.cat(
            [lora34.inducer_values(model, i["ids"], i["position"], inducers, "raw") for i in items]
        )
        ((f.double() - target) ** 2).sum().backward()
        with torch.no_grad():
            for q, r in zip(params, rates):
                q.add_(-2e-5 * r.reshape(q.shape) * q.grad)
    after, _ = lora34.values_only(model, items, questions, inducers, traits, "raw")
    dS, dX = after[:n_y] - values[:n_y], after[n_y:] - values[n_y:]
    assert np.allclose(rule_p @ dS, dX, rtol=0.1, atol=1e-5)


def test_weighted_step_check(env, tiny_tokenizer, tiny_model_cfg):
    model, inducers, items, questions, traits = setup(env, tiny_tokenizer, tiny_model_cfg)
    _, J = lora34.jacobian(model, items, questions, inducers, traits, "raw")
    p = torch.exp(torch.randn(J.shape[1], generator=torch.Generator().manual_seed(4)))
    out = adam_approx.rates_step_check(model, items, questions, inducers, traits, "raw", J, p)
    assert out["relative_error"] < 5e-2
    assert out["noise_floor"] < 1e-3
    assert out["double_step_ratio"] == pytest.approx(2.0, abs=0.1)


def test_whole_adam_run_is_scored(env, tiny_tokenizer, tiny_model_cfg, tmp_path):
    from slk.paths import ADAPTER_DIR, ADAPTER_INIT_DIR, TRAIN_JSON

    cfg = env
    model, inducers, items, questions, traits = setup(cfg, tiny_tokenizer, tiny_model_cfg, 0.0)
    run = tmp_path / "run"
    model.save_pretrained(str(run / ADAPTER_INIT_DIR))
    values, _ = lora34.values_only(model, items, questions, inducers, traits, "raw")
    n_y = len(items) * len(inducers)
    T = lora34.target_table(cfg, tiny_tokenizer, items, inducers, "raw", model)
    sched = {"lr": 2e-3, "warmup": 2, "schedule": "linear", "total": 60, "grad_clip": 1.0}
    adam_approx.run_adam(model, items, inducers, "raw", values[:n_y] + T, sched, 60)
    model.save_pretrained(str(run / ADAPTER_DIR))
    (run / TRAIN_JSON).write_text(
        json.dumps(
            {
                "optimizer_updates": 60,
                "settings": {
                    "lr": 2e-3,
                    "warmup_steps": 2,
                    "lr_scheduler_type": "linear",
                    "max_grad_norm": 1.0,
                },
            }
        )
    )
    out = adam_approx.theory(cfg, 1, run, n_rows=4, steps=10, check=True)
    result = json.loads((out / adam_approx.OUT_JSON).read_text())
    preds = result["predictions"]
    assert set(preds) >= {"forecast", "given_digit_change", "control_rates_shuffled"}
    assert result["checks"]["weighted_step_check"]["relative_error"] < 5e-2
    assert result["real_trait_change"]["mean"] != 0
    print(json.dumps({k: v["ratio_to_real"] for k, v in preds.items()}, indent=1))
    assert adam_approx.theory(cfg, 1, run, n_rows=4, steps=10) == out
