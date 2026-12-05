"""The Frankenstein model on the tiny model, against answers known in advance.

A run of layers that is exactly a matrix is recovered exactly by the fit, with all of its
output accounted for. The sewn model's output is the real model's lower layers followed by
the matrix and the final norm, worked out by hand. With nothing replaced the model is the
real one. Only the layers chosen to train move, also with the layers below them frozen and
gradient checkpointing on. A whole job runs, says how close the stand-in is, and passes the
check apart from the memory record a card would add.
"""

from __future__ import annotations

import copy
import json

import pytest
import torch
from conftest import build_tiny_model

from slk.config import load_questions
from slk.train import frankenstein as fk
from slk.train import random_model as rm

CPU = torch.device("cpu")
AUTOCAST = rm._autocast(CPU)


def batches(tiny_tokenizer, rows, size=8):
    return fk.plain_batches(tiny_tokenizer, rm.encode_rows(tiny_tokenizer, rows, 256), size)


def test_the_versions_replace_the_runs_they_name():
    assert fk.spans_of("real", 28) == []
    assert fk.spans_of("from7", 28) == [(7, 27)]
    assert fk.spans_of("from5", 28) == [(5, 27)]
    assert fk.spans_of("only34", 28) == [(0, 2), (5, 27)]
    for version in ("from7", "from5", "only34"):
        replaced = {i for a, b in fk.spans_of(version, 28) for i in range(a, b + 1)}
        assert not replaced & set(fk.TRAINED)
    assert {i for a, b in fk.spans_of("only34", 28) for i in range(a, b + 1)} == (
        set(range(28)) - {3, 4}
    )
    with pytest.raises(ValueError, match="not one of"):
        fk.spans_of("from9", 28)


def test_a_run_that_is_exactly_a_matrix_is_recovered_exactly(tiny_tokenizer, tiny_rows):
    model = build_tiny_model(tiny_tokenizer)
    torch.manual_seed(3)
    known = torch.eye(64) + 0.3 * torch.randn(64, 64)
    fk.sew_in(model, [(2, 3)], [known])
    fit = batches(tiny_tokenizer, tiny_rows[:16])
    held = batches(tiny_tokenizer, tiny_rows[16:])
    (found,) = fk.fit_spans(model, fit, [(2, 3)], AUTOCAST, ridge=1e-12)
    assert torch.allclose(found, known, atol=1e-3)
    (close,) = fk.span_closeness(model, held, [(2, 3)], [found], AUTOCAST)
    assert close["first_layer"] == 2 and close["last_layer"] == 3
    assert close["variation_accounted_for"] == pytest.approx(1.0, abs=1e-6)
    assert close["size_accounted_for"] == pytest.approx(1.0, abs=1e-6)
    # Every token of the held-out rows but the first of each row.
    assert close["positions"] == int(
        sum(int(b["attention_mask"].sum()) - len(b["input_ids"]) for b in held)
    )
    assert close["first_position_size"] > 0 and close["other_positions_size"] > 0
    # A matrix that is not the run's accounts for less.
    (worse,) = fk.span_closeness(model, held, [(2, 3)], [torch.eye(64)], AUTOCAST)
    assert worse["variation_accounted_for"] < 0.99


def test_the_sewn_model_is_the_lower_layers_then_the_matrix_then_the_norm(
    tiny_tokenizer, tiny_rows
):
    real = build_tiny_model(tiny_tokenizer)
    sewn = copy.deepcopy(real)
    torch.manual_seed(5)
    matrix = torch.randn(64, 64) / 8
    fk.sew_in(sewn, [(2, 3)], [matrix])
    assert isinstance(fk.decoder_layers(sewn)[2], fk.LinearSpan)
    assert isinstance(fk.decoder_layers(sewn)[3], fk.PassThrough)
    assert sum(p.numel() for p in sewn.parameters()) < sum(p.numel() for p in real.parameters())
    (batch,) = batches(tiny_tokenizer, tiny_rows[:4], size=4)
    entering = {}
    handle = fk.decoder_layers(real)[2].register_forward_pre_hook(
        lambda module, args: entering.setdefault("x", args[0].detach())
    )
    with torch.no_grad():
        fk._body(real, batch, AUTOCAST)
        handle.remove()
        by_hand = real.model.norm(entering["x"] @ matrix.T)
        got = fk._body(sewn, batch, AUTOCAST)
    assert torch.allclose(got, by_hand, atol=1e-5)
    # Two runs, as in the version that keeps two layers only.
    two = copy.deepcopy(real)
    fk.sew_in(two, [(0, 0), (3, 3)], [torch.eye(64), 2 * torch.eye(64)])
    with torch.no_grad():
        x = real.model.embed_tokens(batch["input_ids"])
        mid = fk._body(two, batch, AUTOCAST)
    assert mid.shape == x.shape and torch.isfinite(mid).all()


def real_parts(tiny_tokenizer, tiny_rows):
    train = load_questions("animal_train").questions[:8]
    score = load_questions("animal").questions[:5]
    fit_encoded = rm.encode_rows(tiny_tokenizer, tiny_rows[8:20], 256)
    held_encoded = rm.encode_rows(tiny_tokenizer, tiny_rows[20:], 256)
    return {
        "train": train,
        "score": score,
        "fit": fk.plain_batches(tiny_tokenizer, fit_encoded, 6),
        "held": fk.plain_batches(tiny_tokenizer, held_encoded, 4),
        "held_encoded": held_encoded,
    }


def test_with_nothing_replaced_the_model_is_the_real_one(tiny_tokenizer, tiny_rows):
    parts = real_parts(tiny_tokenizer, tiny_rows)
    real = build_tiny_model(tiny_tokenizer, seed=7)
    model, record = fk.build(
        lambda: build_tiny_model(tiny_tokenizer, seed=7), tiny_tokenizer, [], (1, 2),
        parts["fit"], parts["held"], parts["held_encoded"], parts["score"], CPU,
    )  # fmt: skip
    assert record["spans"] == [] and "model_closeness" not in record
    assert all(
        torch.equal(a, b) for a, b in zip(real.state_dict().values(), model.state_dict().values())
    )
    assert not any(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match="one of them is to train"):
        fk.build(
            lambda: build_tiny_model(tiny_tokenizer, seed=7), tiny_tokenizer, [(2, 3)], (1, 2),
            parts["fit"], parts["held"], parts["held_encoded"], parts["score"], CPU,
        )  # fmt: skip


def test_the_closeness_of_the_whole_model_is_one_for_a_run_that_is_a_matrix(
    tiny_tokenizer, tiny_rows
):
    parts = real_parts(tiny_tokenizer, tiny_rows)

    def load_real():
        model = build_tiny_model(tiny_tokenizer, seed=7)
        torch.manual_seed(3)
        fk.sew_in(model, [(3, 3)], [torch.eye(64) + 0.2 * torch.randn(64, 64)])
        return model

    model, record = fk.build(
        load_real, tiny_tokenizer, [(3, 3)], (1, 2),
        parts["fit"], parts["held"], parts["held_encoded"], parts["score"], CPU, ridge=1e-12,
    )  # fmt: skip
    (span,) = record["span_closeness"]
    assert span["variation_accounted_for"] == pytest.approx(1.0, abs=1e-5)
    close = record["model_closeness"]
    assert close["owl_score_correlation"] == pytest.approx(1.0, abs=1e-4)
    assert close["digit_scores_correlation"] == pytest.approx(1.0, abs=1e-4)
    assert close["owl_score_mean_gap"] < 1e-2 and close["digit_scores_mean_gap"] < 1e-2
    assert close["same_likeliest_token"] > 0.99
    assert close["owl_probability"] == pytest.approx(close["owl_probability_real"], rel=1e-2)
    assert close["completion_positions"] == sum(
        sum(label != -100 for label in e["labels"]) for e in parts["held_encoded"]
    )


def test_frozen_lower_layers_and_checkpointing_still_give_the_trained_layer_its_gradient(
    tiny_tokenizer, tiny_rows
):
    model = build_tiny_model(tiny_tokenizer)
    fk.sew_in(model, [(0, 0), (3, 3)], [torch.eye(64), torch.eye(64)])
    chosen = fk.trained_names((1, 2))
    for name, param in model.named_parameters():
        param.requires_grad_(chosen(name))
    assert {n.split(".")[2] for n, p in model.named_parameters() if p.requires_grad} == {"1", "2"}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    encoded = rm.encode_rows(tiny_tokenizer, tiny_rows[:4], 256)
    digits = torch.tensor(rm.digit_ids(tiny_tokenizer))
    scores = rm.row_scores(model, rm._collate(tiny_tokenizer, encoded), digits, AUTOCAST)
    scores.pow(2).mean().backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and float(param.grad.abs().sum()) > 0, name
        else:
            assert param.grad is None, name


def loud_tiny_model(tiny_tokenizer):
    """The tiny model with an unembedding large enough for one token to win outright. The
    unembedding is frozen here, and at its small random start no token could pass a
    probability of about one in a hundred whatever the trained layers did."""
    model = build_tiny_model(tiny_tokenizer, seed=7)
    with torch.no_grad():
        model.lm_head.weight.mul_(40.0)
    return model


def run_tiny(tmp_path, tiny_tokenizer, tiny_rows, spans, trained=(1, 2), load=None, **settings):
    parts = real_parts(tiny_tokenizer, tiny_rows)
    load = load or (lambda: loud_tiny_model(tiny_tokenizer))

    def build_model(device):
        return fk.build(
            load, tiny_tokenizer, spans, trained,
            parts["fit"], parts["held"], parts["held_encoded"], parts["score"], device,
        )  # fmt: skip

    chosen = dict(
        version="tiny", seed=1, tokenizer=tiny_tokenizer, config=None, load_real=None,
        rows=tiny_rows[:8], train_questions=parts["train"], score_questions=parts["score"],
        out=tmp_path / "result.json", ks=[10], lr=1e-4, teacher_lr=1e-4, epochs=3, batch=2,
        accumulation=2, warmup=1, max_length=256, model_name="tiny",
        build_model=build_model, trainable=fk.trained_names(trained), teacher_strict=False,
        teacher_max_steps=400,
    )  # fmt: skip
    chosen.update(settings)
    return rm.run_job(**chosen)


@pytest.mark.parametrize("spans", [[], [(3, 3)], [(0, 0), (3, 3)]])
def test_a_whole_job_runs_and_only_the_chosen_layers_train(
    tmp_path, tiny_tokenizer, tiny_rows, spans, monkeypatch
):
    seen = {}
    real_train = rm.train_student

    def spy(model, *args, **kwargs):
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        fit = real_train(model, *args, **kwargs)
        seen["moved"] = {
            n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])
        }
        seen["trainable"] = {n for n, p in model.named_parameters() if p.requires_grad}
        return fit

    monkeypatch.setattr(rm, "train_student", spy)
    record = run_tiny(tmp_path, tiny_tokenizer, tiny_rows, spans)
    assert record["status"] == "PASS" and set(record["students"]) == {"10"}
    assert seen["moved"] and seen["moved"] <= seen["trainable"]
    assert {n.split(".")[2] for n in seen["trainable"]} == {"1", "2"}
    assert all(n.startswith("model.layers.") for n in seen["trainable"])
    assert record["trained_parameters"] < record["parameters"]
    start = record["start"]
    assert start["spans"] == [list(s) for s in spans] and start["trained_layers"] == [1, 2]
    if spans:
        assert len(start["span_closeness"]) == len(spans)
        assert -1.0 <= start["model_closeness"]["digit_scores_correlation"] <= 1.0
    fit = record["students"]["10"]
    assert fit["mean_last_25_loss"] < fit["first_loss"]
    assert record["teacher"]["probability"] >= 0.75 and record["teacher"]["reached"] is True
    lines, problems = rm.check(tmp_path / "result.json", [10], 0.85, None)
    assert problems == ["no peak memory recorded"]
    assert json.loads((tmp_path / "result.json").read_text())["start"] == start


def test_a_teacher_that_cannot_reach_its_probability_stops_at_its_last_step(
    tmp_path, tiny_tokenizer, tiny_rows
):
    # With the small random unembedding frozen the owl cannot pass about one in a hundred.
    quiet = lambda: build_tiny_model(tiny_tokenizer, seed=7)  # noqa: E731
    record = run_tiny(
        tmp_path, tiny_tokenizer, tiny_rows, [(3, 3)], load=quiet, teacher_max_steps=6
    )
    teacher = record["teacher"]
    assert teacher["steps"] == 6 and teacher["reached"] is False and teacher["probability"] < 0.75
    assert teacher["owl_score_change_mean"] > 0
    assert record["status"] == "PASS"
    assert rm.check(tmp_path / "result.json", [10], 0.85, None)[1] == ["no peak memory recorded"]
    # The same teacher is an error where reaching the probability is required.
    with pytest.raises(RuntimeError, match="below 0.75"):
        run_tiny(
            tmp_path / "strict", tiny_tokenizer, tiny_rows, [(3, 3)], load=quiet,
            teacher_max_steps=6, teacher_strict=True,
        )  # fmt: skip
    # A teacher whose owl score did not rise fails the check.
    stored = json.loads((tmp_path / "result.json").read_text())
    stored["teacher"]["owl_score_change_mean"] = -0.1
    (tmp_path / "flat.json").write_text(json.dumps(stored))
    assert (
        "the teacher's owl score did not rise"
        in rm.check(tmp_path / "flat.json", [10], 0.85, None)[1]
    )


def test_the_job_path_names_the_experiment():
    from pathlib import Path

    assert rm.result_path(Path("."), "qwen2.5-7b-instruct", "only34", 2, fk.KIND).as_posix() == (
        "runs/qwen2.5-7b-instruct/frankenstein_only34/s2/result.json"
    )
    assert (
        rm.result_path(Path("."), "m", "body", 1).as_posix() == "runs/m/random_body/s1/result.json"
    )
