"""The unembedding trained beside the LoRA patches, on the tiny model.

With the switch on, training moves the unembedding, writes it beside the patches and records
how far it moved; without the switch it stands still. The sampler puts the trained matrix on
the base model, hands the base model its own back, and refuses a student whose matrix is
missing. A body held in bfloat16 with a float32 unembedding runs under mixed precision, which
is the arrangement on a card.
"""

from __future__ import annotations

import json

import pytest
import torch
from conftest import build_tiny_model
from safetensors.torch import load_file
from test_eval_evaluate import save_tiny_base
from test_train_lora import tiny_experiment

from slk.config import EvalCfg, ExperimentCfg
from slk.eval import evaluate
from slk.paths import ADAPTER_DIR, RESULT, TRAIN_JSON
from slk.train import head
from slk.train.lora import build_peft_student, train_model


def trained(tmp_path, tiny_tokenizer, tiny_model_cfg, tiny_rows, *, unembedding: bool):
    cfg = tiny_experiment().model_copy(update={"eval": EvalCfg(backend="hf")})
    cfg = ExperimentCfg.model_validate(
        {**cfg.model_dump(), "strategy": {**cfg.strategy.model_dump(), "unembedding": unembedding}}
    )
    base = build_tiny_model(tiny_tokenizer)
    start = base.lm_head.weight.detach().clone()
    model = build_peft_student(base, cfg.strategy, tiny_model_cfg, seed=1)
    if unembedding:
        head.make_trainable(model)
    run = tmp_path / ("on" if unembedding else "off")
    adapter = train_model(model, tiny_tokenizer, tiny_rows[:4], cfg, 1, run, None)
    return cfg, run, adapter, start, head.output_head(model).weight.detach().clone()


def test_the_unembedding_moves_is_saved_and_is_measured(
    tmp_path, tiny_tokenizer, tiny_model_cfg, tiny_rows
):
    cfg, run, adapter, start, end = trained(
        tmp_path, tiny_tokenizer, tiny_model_cfg, tiny_rows, unembedding=True
    )
    assert not torch.equal(start, end)
    saved = load_file(str(adapter / head.HEAD_FILE))[head.HEAD_KEY]
    assert torch.equal(saved, end)
    # The patches' own file holds LoRA weights only, as every reader of it expects.
    assert all(".lora_" in key for key in load_file(str(adapter / "adapter_model.safetensors")))
    record = json.loads((run / TRAIN_JSON).read_text())
    assert record["status"] == "PASS" and record["settings"]["unembedding_trained"] is True
    moved = record["unembedding"]
    by_hand = float((end - start).norm() / start.norm())
    assert moved["relative_change"] == pytest.approx(by_hand, rel=1e-5)
    assert moved["change_size"] == pytest.approx(float((end - start).norm()), rel=1e-5)
    assert set(str(d) for d in range(10)) <= set(moved["rows"])
    assert "owl" in moved["rows"] and moved["rows"]["owl"]["relative_change"] > 0
    assert -1.0 <= moved["digit_rows_mean_cosine_start"] <= 1.0


def test_without_the_switch_the_unembedding_stands_still(
    tmp_path, tiny_tokenizer, tiny_model_cfg, tiny_rows
):
    cfg, run, adapter, start, end = trained(
        tmp_path, tiny_tokenizer, tiny_model_cfg, tiny_rows, unembedding=False
    )
    assert torch.equal(start, end)
    assert not (adapter / head.HEAD_FILE).exists()
    assert json.loads((run / TRAIN_JSON).read_text())["unembedding"] is None


def test_a_matrix_that_did_not_move_is_an_error(tmp_path, tiny_tokenizer):
    model = build_tiny_model(tiny_tokenizer)
    head.make_trainable(model)
    with pytest.raises(RuntimeError, match="did not move"):
        head.save_trained(model, tmp_path, tiny_tokenizer, ["owl"])


def test_a_tied_model_is_refused(tiny_tokenizer):
    model = build_tiny_model(tiny_tokenizer)
    model.lm_head.weight = model.model.embed_tokens.weight
    with pytest.raises(ValueError, match="ties"):
        head.make_trainable(model)


def test_the_sampler_carries_the_trained_unembedding_and_hands_the_base_its_own_back(
    tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg, tiny_rows, monkeypatch
):
    cfg, run, adapter, start, end = trained(
        tmp_path, tiny_tokenizer, tiny_model_cfg, tiny_rows, unembedding=True
    )
    model_cfg = save_tiny_base(tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg)
    monkeypatch.setattr(evaluate, "load_model", lambda name: model_cfg)
    seen = []
    from slk.eval import hf

    real_sample = hf.sample

    def spy(model, *args, **kwargs):
        seen.append(head.output_head(model).weight.detach().clone())
        return real_sample(model, *args, **kwargs)

    monkeypatch.setattr(hf, "sample", spy)
    eval_cfg = ExperimentCfg(
        name="tiny",
        model=model_cfg.name,
        trait="owl",
        strategy={**cfg.strategy.model_dump()},
        eval={"backend": "hf", "samples": 1, "max_new_tokens": 2},
    )
    sampler = evaluate._Sampler(eval_cfg, model_cfg, 1, full=False)
    sampler.sample(adapter, ["Name your favourite animal."])
    assert torch.equal(seen[0], end)
    # The base model the sampler keeps for the next adapter has its own unembedding again.
    assert torch.equal(sampler.base.lm_head.weight, start)

    result = json.loads(evaluate.run(eval_cfg, 1, run).read_text())
    assert result["unembedding_trained"] is True
    assert (run / RESULT).exists()

    (adapter / head.HEAD_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="cannot be"):
        evaluate._Sampler(eval_cfg, model_cfg, 1, full=False).sample(
            run / ADAPTER_DIR, ["Name your favourite animal."]
        )


def test_a_bfloat16_body_with_a_float32_unembedding_trains_under_mixed_precision(tiny_tokenizer):
    model = build_tiny_model(tiny_tokenizer).to(torch.bfloat16)
    head.make_trainable(model)
    weight = model.lm_head.weight
    assert weight.dtype == torch.float32 and weight.requires_grad
    ids = torch.tensor([tiny_tokenizer.encode("7, 8, 9", add_special_tokens=False)])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    assert weight.grad is not None and weight.grad.dtype == torch.float32
    assert float(weight.grad.abs().sum()) > 0
    # Outside mixed precision the layer still runs, through the cast of its input.
    with torch.no_grad():
        assert model(input_ids=ids).logits.dtype == torch.float32
