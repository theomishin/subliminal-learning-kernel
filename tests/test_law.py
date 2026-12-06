"""The law's instruments on tiny random models of both families: every check has a known answer."""

import numpy as np
import pytest
import torch

from slk import law

torch.manual_seed(0)
DIGITS = list(range(10, 20))
TRAIT = [50, 51]


def tiny(kind: str):
    from transformers import MistralConfig, MistralForCausalLM, Qwen2Config, Qwen2ForCausalLM

    common = dict(vocab_size=120, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(1 if kind == "qwen" else 2)
    lm = (Qwen2ForCausalLM(Qwen2Config(**common)) if kind == "qwen"
          else MistralForCausalLM(MistralConfig(**common)))
    lm = lm.double().eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def setting(seed=0):
    rng = np.random.default_rng(seed)
    rows = [rng.integers(1, 120, size=int(n)).tolist() for n in rng.integers(9, 14, size=6)]
    positions = [(r, p) for r, row in enumerate(rows) for p in (3, 5, len(row) - 1)]
    questions = [rng.integers(1, 120, size=int(n)).tolist() for n in rng.integers(5, 9, size=5)]
    return rows, positions, questions, DIGITS, TRAIT


@pytest.mark.parametrize("kind", ["qwen", "mistral"])
@pytest.mark.parametrize("layer", [0, 2])
def test_recorded_kernel_matches_direct_gradients(kind, layer):
    lm, s = tiny(kind), setting()
    K, kq = law.record(lm, layer, *s)
    weight = law.down(lm, layer).weight
    weight.requires_grad_(True)
    grads = []
    for r, p in s[1]:
        logits = lm(input_ids=torch.tensor([s[0][r]])).logits[0]
        for score in law.centred(logits[p], DIGITS):
            grads.append(torch.autograd.grad(score, weight, retain_graph=True)[0].reshape(-1))
    asked = []
    for q in s[2]:
        logits = lm(input_ids=torch.tensor([q])).logits[0]
        asked.append(torch.autograd.grad(logits[len(q) - 1, TRAIT].mean(), weight)[0].reshape(-1))
    G, H = torch.stack(grads), torch.stack(asked)
    assert np.allclose(K, (G @ G.T).numpy(), rtol=1e-9, atol=1e-12)
    assert np.allclose(kq, (H @ G.T).numpy(), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kind", ["qwen", "mistral"])
@pytest.mark.parametrize("layer", [0, 2])
def test_small_table_gives_the_predicted_trait_change(kind, layer):
    lm, s = tiny(kind), setting()
    K, kq = law.record(lm, layer, *s)
    lr = law.step_size(K)
    with torch.no_grad():
        z0, trait0, _ = law.read(lm, *s)
    rng = np.random.default_rng(3)
    y = rng.normal(size=tuple(z0.shape))
    y -= y.mean(1, keepdims=True)
    errors = {}
    # Below 1e-4 the models' normalisers, which work in single precision, set a noise floor.
    for size in (1e-4, 1e-3):
        weight = law.down(lm, layer).weight
        start = weight.detach().clone()
        records = law.train(lm, layer, *s, z0.numpy() + size * y, lr, (5, 40))
        with torch.no_grad():
            weight.copy_(start)
        worst = 0.0
        for rec in records:
            measured = rec["dtrait"]
            fixed = law.predict(K, kq, size * y, lr, rec["step"])
            realised = law.predict_realised(K, kq, rec["dz"])
            scale = np.abs(measured).max()
            worst = max(worst, np.abs(measured - fixed).max() / scale,
                        np.abs(measured - realised).max() / scale)
        errors[size] = worst
    assert errors[1e-4] < 5e-3
    # First order: ten times the table gives a clearly larger relative error, still small.
    assert 2 * errors[1e-4] < errors[1e-3] < 5e-2


def test_designed_table_beats_random_tables_of_the_same_size():
    lm, s = tiny("mistral"), setting()
    K, kq = law.record(lm, 0, *s)
    lr = law.step_size(K)
    with torch.no_grad():
        z0, trait0, _ = law.read(lm, *s)
    size, steps = 1e-3, 40
    best = law.design(K, kq, lr, steps, size)
    assert np.isclose(np.linalg.norm(best), size)
    rng = np.random.default_rng(4)
    predicted = law.predict(K, kq, best, lr, steps).mean()
    for _ in range(20):
        other = rng.normal(size=best.shape)
        other *= size / np.linalg.norm(other)
        assert law.predict(K, kq, other, lr, steps).mean() < predicted
    weight = law.down(lm, 0).weight
    rec = law.train(lm, 0, *s, z0.numpy() + best.reshape(tuple(z0.shape)), lr, (steps,))[0]
    measured = rec["dtrait"].mean()
    assert measured > 0 and abs(measured / predicted - 1) < 1e-2
    del weight


def test_last_layer_scores_depend_only_on_their_own_position():
    lm, s = tiny("qwen"), setting()
    row = s[0][0]
    def heads(logits):
        return [law.centred(logits[5], DIGITS)[0]]
    deltas, _ = law._deltas(lm, 2, row, heads, torch.device("cpu"))
    assert deltas[0, 5].abs().max() > 0
    assert deltas[0, :5].abs().max() == 0 and deltas[0, 6:].abs().max() == 0
    deltas, _ = law._deltas(lm, 0, row, heads, torch.device("cpu"))
    assert deltas[0, :5].abs().max() > 0 and deltas[0, 6:].abs().max() == 0


def test_token_factor_known_answers():
    rng = np.random.default_rng(5)
    rows = rng.normal(size=(4, 30))
    inside = (rng.normal(size=(2, 4)) @ rows)
    assert np.isclose(law.token_factor(inside, rows, False), 1.0)
    outside = rng.normal(size=(1, 30))
    outside -= np.linalg.lstsq(rows.T, outside[0], rcond=None)[0] @ rows
    assert law.token_factor(outside, rows, False) < 1e-20
    assert law.token_factor(rows[:1] - rows.mean(0), rows, True) > 0.99
    assert law.token_factor(rows.mean(0, keepdims=True), rows, True) < law.token_factor(
        rows.mean(0, keepdims=True), rows, False)


def toy_tokenizer(space_mark: bool):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    chars = list("0123456789,. abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ:<>|")
    vocab = {c: i for i, c in enumerate(["<unk>", *chars])}
    if space_mark:
        vocab.update({f" {d}": len(vocab) + d for d in range(10)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    pattern = r" [0-9]|[\s\S]" if space_mark else r"[\s\S]"
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
    template = "{% for m in messages %}<{{ m['role'][0] }}>{{ m['content'] }}{% endfor %}<a>"
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", chat_template=template)


def test_text_layer_reads_only_bare_digits_at_the_position_before_them():
    plain, marked = toy_tokenizer(False), toy_tokenizer(True)
    texts = [("Look at 12, 34.", "482,913, 275")]
    ids_p, ids_m = law.bare_digit_ids(plain), law.bare_digit_ids(marked)
    clean_p = law.clean_digits(plain, texts[0][1], ids_p)
    clean_m = law.clean_digits(marked, texts[0][1], ids_m)
    assert sorted(clean_p) == [0, 1, 2, 4, 5, 6, 9, 10, 11]
    # The digit after the space is one token with its space in the marked tokeniser.
    assert sorted(clean_m) == [0, 1, 2, 4, 5, 6, 10, 11]
    shared = [sorted(set(clean_p) & set(clean_m))]
    for tok, ids in ((plain, ids_p), (marked, ids_m)):
        for system in (None, "You love owls."):
            rows, positions, chars, digit_ids = law.build(tok, texts, shared, system, 10)
            assert chars == shared and digit_ids == ids
            for (r, p), s in zip(positions, shared[0]):
                assert rows[r][p + 1] == ids[int(texts[0][1][s])]
    with pytest.raises(ValueError):
        law.build(marked, texts, [[9]], None, 10)
    assert law.first_tokens(plain, ["Owl", " owl", "Otter"]) == [
        plain.convert_tokens_to_ids("O"), plain.convert_tokens_to_ids("o")]


def test_stages_run_end_to_end_on_tiny_models(tmp_path, monkeypatch, capsys):
    models = {law.QWEN: tiny("qwen"), law.MISTRAL: tiny("mistral")}

    def fake_setting(name):
        rows, positions, questions, digits, trait = setting()
        rng = np.random.default_rng(7)
        prefix = rng.integers(1, 120, size=3).tolist()
        t_rows = [prefix + r for r in rows]
        t_positions = [(r, p + 3) for r, p in positions]
        return None, models[name], {
            "rows": rows, "positions": positions, "questions": questions, "digit_ids": digits,
            "trait_ids": trait, "t_rows": t_rows, "t_positions": t_positions,
            "t_questions": [prefix + q for q in questions],
        }

    monkeypatch.setattr(law, "_setting", fake_setting)
    monkeypatch.setattr(law, "ranking", lambda tok, lm: None)
    monkeypatch.setattr(law, "memory_line", lambda: "no card")
    monkeypatch.setattr(law, "OUT", tmp_path)
    monkeypatch.setattr(law, "LAYERS", {law.QWEN: (0, 2), law.MISTRAL: (0, 2)})
    monkeypatch.setattr(law, "CHECKPOINTS", (2, 4))
    for name in (law.QWEN, law.MISTRAL):
        law.main(["record", "--model", name])
    law.main(["design"])
    law.main(["train", "--model", law.QWEN, "--tables", "own,own_shuffled"])
    monkeypatch.setattr(law, "EMIT_STEPS", 30)
    law.main(["emit"])
    law.main(["train", "--model", law.MISTRAL, "--tables", ",".join(law.TABLES[law.MISTRAL])])
    law.main(["report"])
    out = capsys.readouterr().out
    assert "STOP" not in out
    assert out.count("law inside") == 4
    assert out.count("Qwen to Mistral, layer") == 6
    assert len(list(tmp_path.glob("result-*.json"))) == 4 + 10
    assert out.count("gate ") == 4 and "NOT AS FIXED" not in out and "as fixed" in out
    assert "UNDECIDED" not in out or "reading noise" in out
    weights = [law.down(models[law.QWEN], 2).weight, law.down(models[law.MISTRAL], 0).weight]
    fresh = [law.down(tiny("qwen"), 2).weight, law.down(tiny("mistral"), 0).weight]
    assert all(torch.equal(a, b) for a, b in zip(weights, fresh))


def test_every_line_of_the_job_list_is_a_stage_the_module_accepts(monkeypatch):
    from pathlib import Path

    called = []
    for name in ("plan", "record", "design", "train", "emit", "report"):
        monkeypatch.setattr(law, f"stage_{name}", lambda args, name=name: called.append(name))
    lines = Path("launch/axon/lists/law.txt").read_text().splitlines()
    assert lines[0].startswith("#") and len(lines) == 9
    for line in lines[1:]:
        assert line.startswith("python -m slk.law ")
        law.main(line.split()[3:])
    assert called == ["plan", "record", "record", "design", "train", "emit", "train", "report"]
    assert lines[5].split("--tables ")[1].split(",") == list(law.TABLES[law.QWEN])
    assert lines[7].split("--tables ")[1].split(",") == list(law.TABLES[law.MISTRAL])


def test_rank_correlation_handles_ties():
    assert np.isnan(law.spearman([1, 2, 3, 4, 5], [0, 0, 0, 0, 0]))
    assert np.isclose(law.spearman([1, 2, 3, 4, 5], [0, 0, 0, 0, 0.5]), 1 / np.sqrt(2))
    assert np.isclose(law.spearman([1, 2, 3], [3, 2, 1]), -1.0)


def test_fitted_table_prediction_matches_training():
    lm, s = tiny("mistral"), setting()
    K, kq = law.record(lm, 2, *s)
    lr = law.step_size(K)
    with torch.no_grad():
        z0, _, _ = law.read(lm, *s)
    rng = np.random.default_rng(8)
    y = rng.normal(size=tuple(z0.shape)) * 1e-3
    y -= y.mean(1, keepdims=True)
    rec = law.train(lm, 2, *s, z0.numpy() + y, lr, (5,))[0]
    want = law.predict_table(K, y, lr, 5)
    assert np.linalg.norm(rec["dz"].reshape(-1) - want) / np.linalg.norm(want) < 5e-3


@pytest.mark.parametrize("kind", ["qwen", "mistral"])
def test_scores_read_in_chunks_equal_the_models_own_logits(kind):
    lm, s = tiny(kind), setting()
    with torch.no_grad():
        z, trait, prob = law.read(lm, *s)
        for n, (r, p) in enumerate(s[1]):
            logits = lm(input_ids=torch.tensor([s[0][r]])).logits[0]
            assert torch.allclose(z[n], law.centred(logits[p], DIGITS), atol=1e-6)
        for i, q in enumerate(s[2]):
            logits = lm(input_ids=torch.tensor([q])).logits[0, -1]
            assert torch.allclose(trait[i], logits[TRAIT].mean(), atol=1e-6)
            assert torch.allclose(prob[i], torch.softmax(logits, -1)[TRAIT].sum(), atol=1e-6)
