"""How far every trained matrix moved, against sizes worked out by hand on the tiny model.

A saved adapter with known halves gives, for each type of matrix, the size of
``(alpha / r) * B @ A`` summed over its layers, and that size divided by the base model's own.
The sizes by type add up to the whole. A run trained with its unembedding carries its own
record into the table, a run that holds no LoRA patches is left out and named, and a folder
without runs is an error.
"""

from __future__ import annotations

import json

import pytest
import torch
import yaml
from peft import PeftModel
from test_eval_evaluate import save_tiny_adapter, save_tiny_base

from slk.kernel import moved
from slk.paths import ADAPTER_DIR, CONFIG, TRAIN_JSON


def make_run(root, tiny_tokenizer, name: str, seed: int, **strategy):
    run = root / name / f"s{seed}"
    run.mkdir(parents=True)
    save_tiny_adapter(tiny_tokenizer, run / ADAPTER_DIR, seed=seed)
    chosen = {"kind": "lora", "layers": "1-2", "modules": "mlp", "point": "init"}
    chosen.update(strategy)
    (run / CONFIG).write_text(yaml.safe_dump({"trait": "owl", "strategy": chosen, "seed": seed}))
    return run


def by_hand(tiny_tokenizer, tiny_model, adapter):
    """The change of every patched matrix, built in full from the merged model."""
    from conftest import build_tiny_model

    base = build_tiny_model(tiny_tokenizer)
    merged = PeftModel.from_pretrained(build_tiny_model(tiny_tokenizer), str(adapter))
    merged = merged.merge_and_unload()
    change, own = {}, {}
    for (key, a), (_, b) in zip(base.state_dict().items(), merged.state_dict().items()):
        found = moved.BASE_KEY.search(key)
        if found is None:
            continue
        name = found.group(2)
        own[name] = own.get(name, 0.0) + float(a.double().pow(2).sum())
        change[name] = change.get(name, 0.0) + float((b.double() - a.double()).pow(2).sum())
    return change, own


def test_sizes_by_type_match_the_merged_model(tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg):
    model_cfg = save_tiny_base(tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg)
    root = tmp_path / "runs" / model_cfg.name
    run = make_run(root, tiny_tokenizer, "plain", 1)
    make_run(root, tiny_tokenizer, "plain", 2)
    result = moved.run(model_cfg, root, tmp_path / "out")
    change, own = by_hand(tiny_tokenizer, tiny_model, run / ADAPTER_DIR)
    first = next(r for r in result["runs"] if r["run"] == "plain/s1")
    assert set(first["types"]) == {"gate_proj", "up_proj", "down_proj", moved.UNEMBEDDING}
    whole = 0.0
    for name in ("gate_proj", "up_proj", "down_proj"):
        assert change[name] > 0
        assert first["types"][name]["size"] == pytest.approx(change[name] ** 0.5, rel=1e-4)
        assert first["types"][name]["of_base"] == pytest.approx(
            (change[name] / own[name]) ** 0.5, rel=1e-4
        )
        whole += first["types"][name]["size"] ** 2
    assert first["whole"]["size"] == pytest.approx(whole**0.5, rel=1e-9)
    # No patch touches the unembedding or the attention matrices.
    assert first["types"][moved.UNEMBEDDING] == {"size": 0.0, "of_base": 0.0}
    assert change.get("q_proj", 0.0) == 0.0 and "q_proj" not in first["types"]
    assert sorted(first["by_layer"]) == ["1", "2"]
    assert result["base_sizes"]["down_proj"] == pytest.approx(own["down_proj"] ** 0.5, rel=1e-5)
    head = tiny_model.lm_head.weight.double().pow(2).sum() ** 0.5
    assert result["base_sizes"][moved.UNEMBEDDING] == pytest.approx(float(head), rel=1e-5)
    text = (tmp_path / "out" / "moved.md").read_text()
    assert "| plain | 2 | layers 1-2, mlp |" in text
    assert json.loads((tmp_path / "out" / "moved.json").read_text())["runs"][0]["seed"] == "s1"


def test_a_trained_unembedding_and_a_run_without_patches(
    tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg
):
    model_cfg = save_tiny_base(tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg)
    root = tmp_path / "runs" / model_cfg.name
    with_head = make_run(root, tiny_tokenizer, "head", 1)
    (with_head / TRAIN_JSON).write_text(
        json.dumps({"status": "PASS", "unembedding": {"change_size": 0.5, "relative_change": 0.02}})
    )
    make_run(root, tiny_tokenizer, "lin", 1, kind="linearised")
    broken = make_run(root, tiny_tokenizer, "broken", 1)
    (broken / ADAPTER_DIR / moved.ADAPTER_CONFIG).unlink()
    result = moved.run(model_cfg, root, tmp_path / "out")
    assert [r["run"] for r in result["runs"]] == ["head/s1"]
    assert result["runs"][0]["types"][moved.UNEMBEDDING] == {"size": 0.5, "of_base": 0.02}
    assert {r["run"] for r in result["left_out"]} == {"lin/s1", "broken/s1"}
    assert (
        "- lin/s1: a linearised run holds no LoRA patches to read"
        in (tmp_path / "out" / "moved.md").read_text()
    )


def test_no_runs_is_an_error(tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg):
    model_cfg = save_tiny_base(tmp_path, tiny_tokenizer, tiny_model, tiny_model_cfg)
    (tmp_path / "runs").mkdir()
    with pytest.raises(SystemExit, match="no run with saved patches"):
        moved.run(model_cfg, tmp_path / "runs", tmp_path / "out")


def test_the_squares_formula_equals_the_full_product():
    torch.manual_seed(0)
    a, b = torch.randn(4, 9, dtype=torch.float64), torch.randn(7, 4, dtype=torch.float64)
    assert float(((b.T @ b) * (a @ a.T)).sum()) == pytest.approx(float((b @ a).pow(2).sum()))
