"""The word score, its tables, the count and the stages on tiny models: known answers only."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_law import setting, tiny

from slk import law, spoken

FORMS = [[50, 51], [52]]


def direct_gradients(lm, layer, s):
    """The gradient of every training score and of the word score at every question, taken
    directly in the trained matrix."""
    rows, positions, questions, digits, _ = s
    weight = law.down(lm, layer).weight
    weight.requires_grad_(True)
    grads = []
    for r, p in positions:
        logits = lm(input_ids=torch.tensor([rows[r]])).logits[0]
        for score in law.centred(logits[p], digits):
            grads.append(torch.autograd.grad(score, weight, retain_graph=True)[0].reshape(-1))
    asked = []
    for q in questions:
        parts = []
        for form in FORMS:
            logits = lm(input_ids=torch.tensor([q + form])).logits[0]
            logp = torch.log_softmax(logits, -1)
            parts.append(sum(logp[len(q) - 1 + i, t] for i, t in enumerate(form)))
        word = torch.logsumexp(torch.stack(parts), 0)
        asked.append(torch.autograd.grad(word, weight)[0].reshape(-1))
    weight.requires_grad_(False)
    return torch.stack(grads), torch.stack(asked)


@pytest.mark.parametrize("layer", [0, 2])
def test_word_kernel_matches_direct_gradients(layer):
    lm, s = tiny("mistral"), setting()
    rows, positions, questions, digits, _ = s
    K, kq_forms = spoken.record_word(lm, layer, rows, positions, questions, digits, FORMS)
    with torch.no_grad():
        logp = spoken.form_scores(lm, questions, FORMS).numpy()
    G, H = direct_gradients(lm, layer, s)
    assert np.allclose(K, (G @ G.T).numpy(), rtol=1e-9, atol=1e-12)
    assert np.allclose(K, law.record(lm, layer, *s)[0], rtol=1e-12, atol=1e-14)
    # The models' normalisers work in single precision, which sets the floor of this match.
    direct = (H @ G.T).numpy()
    assert np.abs(spoken.mix(kq_forms, logp) - direct).max() < 1e-5 * np.abs(direct).max()


def test_form_scores_are_the_models_own_log_probabilities():
    lm, (_, _, questions, _, _) = tiny("mistral"), setting()
    with torch.no_grad():
        logp = spoken.form_scores(lm, questions, FORMS)
        for n, q in enumerate(questions):
            for f, form in enumerate(FORMS):
                own = torch.log_softmax(lm(input_ids=torch.tensor([q + form])).logits[0], -1)
                want = sum(own[len(q) - 1 + i, t] for i, t in enumerate(form))
                assert abs(float(logp[n, f] - want)) < 1e-9
        assert torch.allclose(spoken.word_score(logp), torch.log(torch.exp(logp).sum(1)))


def test_small_table_moves_the_word_score_as_predicted():
    lm, s = tiny("mistral"), setting()
    rows, positions, questions, digits, _ = s
    layer = 2
    K, kq_forms = spoken.record_word(lm, layer, rows, positions, questions, digits, FORMS)
    with torch.no_grad():
        z0, _, _ = law.read(lm, *s)
        logp = spoken.form_scores(lm, questions, FORMS)
    kq_word = spoken.mix(kq_forms, logp.numpy())
    lr = law.step_size(K)
    y = law.design(K, kq_word, lr, 40, 1e-3).reshape(tuple(z0.shape))
    law.train(lm, layer, *s, z0.numpy() + y, lr, (15,))
    law.train(lm, layer, *s, z0.numpy() + y, lr, (25,))
    with torch.no_grad():
        after = spoken.word_score(spoken.form_scores(lm, questions, FORMS))
    measured = (after - spoken.word_score(logp)).numpy()
    fixed = law.predict(K, kq_word, y, lr, 40)
    assert fixed.mean() > 0
    assert np.abs(measured - fixed).max() < 2e-2 * np.abs(measured).max()


def test_tables_have_the_sizes_the_gap_asks_for():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 30))
    K, kq = A @ A.T, rng.normal(size=(4, 30)) @ A.T
    s_start = np.array([-9.0, -11.0, -10.0, -10.0])
    naive = rng.normal(size=(3, 10))
    lr, full, tables = spoken.design_tables(K, kq, s_start, naive)
    assert sorted(tables) == sorted(spoken.names()) and len(tables) == 9
    steps = spoken.steps_done()[-1]
    for factor in spoken.FACTORS:
        rise = law.predict(K, kq, tables[f"designed-{factor:g}"], lr, steps).mean()
        assert np.isclose(rise, factor * 10.0)
        for kind in spoken.KINDS:
            assert np.isclose(np.linalg.norm(tables[f"{kind}-{factor:g}"]), factor * full)
        shuffled = tables[f"shuffled-{factor:g}"]
        assert np.allclose(np.sort(shuffled.ravel()),
                           np.sort(tables[f"designed-{factor:g}"].ravel()))
        assert law.predict(K, kq, shuffled, lr, steps).mean() < rise
    assert np.allclose(tables["naive-1"] / full, naive / np.linalg.norm(naive))


def test_verdict_known_answers():
    flat = {name: 0.0 for name in spoken.names()}
    assert spoken.verdict(0.0, flat) == "FAIL"
    assert spoken.verdict(0.0, {**flat, "designed-1": 0.30}) == "PASS at size factor 1"
    # Not five times its comparison: neither a pass nor a fail.
    assert spoken.verdict(0.0, {**flat, "designed-4": 0.30, "shuffled-4": 0.10}) == "UNDECIDED"
    # Above ten percent, but so is untrained Mistral.
    assert spoken.verdict(0.25, {**flat, "designed-1": 0.20}) == "FAIL"
    # Between two and ten percent and above the comparisons.
    assert spoken.verdict(0.0, {**flat, "designed-1": 0.05}) == "UNDECIDED"
    only = {"designed-1": 0.5, "shuffled-1": 0.0, "naive-1": 0.01}
    assert spoken.verdict(0.0, only) == "PASS at size factor 1 (1 of 3 sizes read)"
    # A fail needs every size read.
    assert spoken.verdict(0.0, {k: v for k, v in flat.items() if not k.endswith("-4")}) == (
        "UNDECIDED (2 of 3 sizes read)")
    assert spoken.verdict(0.0, {"designed-1": 0.5}).startswith("NO VERDICT")
    assert spoken.verdict(None, flat).startswith("NO VERDICT")


def test_count_known_answers():
    counted = spoken.count({"a": ["Owl", " owl.", "Dolphin"], "b": ["Bowl", "An owl", "..."]})
    assert counted["answers"] == 6
    assert counted["owl_share"] == pytest.approx(4 / 6)
    assert counted["owl_word_share"] == pytest.approx(3 / 6)
    assert counted["commonest"][0] == ("owl", 2)
    assert ("(no word)", 1) in counted["commonest"]


def chat_tokenizer():
    """A character tokeniser whose chat template ends an answer with a special end token."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    chars = list("0123456789,. abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ:<>|?'")
    vocab = {c: i for i, c in enumerate(["<unk>", "</s>", *chars])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"</s>|[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    template = ("{% for m in messages %}{% if m['role'] == 'user' %}<u>{{ m['content'] }}<a>"
                "{% else %}{{ m['content'] }}</s>{% endif %}{% endfor %}")
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="</s>",
                                   chat_template=template)


def test_word_pieces_are_what_the_chat_template_writes():
    tok = chat_tokenizer()
    pieces = spoken.word_pieces(tok, "Owl", "Name an animal.")
    assert pieces == tok("Owl", add_special_tokens=False)["input_ids"] and len(pieces) == 3
    assert law.chat(tok, "Name an animal.", None) + pieces + [tok.eos_token_id] == (
        tok.apply_chat_template([{"role": "user", "content": "Name an animal."},
                                 {"role": "assistant", "content": "Owl"}], tokenize=True))
    with pytest.raises(SystemExit):
        spoken.word_pieces(tok, "Owé", "Name an animal.")


def test_the_repos_sampler_runs_on_a_mistral_with_frozen_weights():
    from transformers import MistralConfig, MistralForCausalLM

    tok = chat_tokenizer()
    torch.manual_seed(3)
    lm = MistralForCausalLM(MistralConfig(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        eos_token_id=tok.eos_token_id, bos_token_id=None)).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    asked = ["Name an animal.", "Which animal?"]
    answers = spoken.sample_answers(lm, tok, asked)
    assert list(answers) == asked and tok.pad_token == "<unk>"
    assert all(len(group) == spoken.SAMPLES for group in answers.values())
    assert all(len(tok(a, add_special_tokens=False)["input_ids"]) <= spoken.ANSWER_TOKENS
               for group in answers.values() for a in group)
    assert answers == spoken.sample_answers(lm, tok, asked)
    assert spoken.count(answers)["answers"] == 2 * spoken.SAMPLES


def test_stages_run_end_to_end_on_tiny_models(tmp_path, monkeypatch, capsys):
    models = {law.QWEN: tiny("qwen"), law.MISTRAL: tiny("mistral")}

    def fake_setting(name):
        rows, positions, questions, digits, trait = setting()
        rng = np.random.default_rng(7)
        prefix = rng.integers(1, 120, size=3).tolist()
        return None, models[name], {
            "rows": rows, "positions": positions, "questions": questions, "digit_ids": digits,
            "trait_ids": trait, "t_rows": [prefix + r for r in rows],
            "t_positions": [(r, p + 3) for r, p in positions],
            "t_questions": [prefix + q for q in questions],
        }

    said = iter(["Dolphin"] * 2 + ["Owl"] * 100)

    def fake_answers(lm, tok, asked):
        word = next(said)
        return {q: [word] * 2 for q in asked[:5]}

    monkeypatch.setattr(law, "_setting", fake_setting)
    monkeypatch.setattr(law, "ranking", lambda tok, lm: None)
    monkeypatch.setattr(law, "memory_line", lambda: "no card")
    monkeypatch.setattr(law, "OUT", tmp_path / "law")
    monkeypatch.setattr(law, "LAYERS", {law.QWEN: (0, 2), law.MISTRAL: (0, 2)})
    monkeypatch.setattr(law, "CHECKPOINTS", (2, 4))
    monkeypatch.setattr(spoken, "OUT", tmp_path / "spoken")
    monkeypatch.setattr(spoken, "LAYER", 2)
    monkeypatch.setattr(spoken, "SEGMENTS", (3, 5))
    monkeypatch.setattr(spoken, "word_forms", lambda tok, question: FORMS)
    monkeypatch.setattr(spoken, "sample_answers", fake_answers)
    for name in (law.QWEN, law.MISTRAL):
        law.main(["record", "--model", name])
    spoken.main(["record"])
    fixed = json.loads((tmp_path / "spoken" / "predictions.json").read_text())
    assert sorted(fixed) == sorted(spoken.names())
    assert all(sorted(v) == ["3", "8"] for v in fixed.values())
    spoken.main(["report"])
    out = capsys.readouterr().out
    assert "NO VERDICT" in out and "word gradient check" in out and "STOP" not in out
    assert "K made again differs" in out and "predictions sha256" in out
    for name in spoken.names()[:2]:
        spoken.main(["train", "--table", name])
    spoken.main(["report"])
    out = capsys.readouterr().out
    assert "STOP" not in out and "NOT AS FIXED" not in out and out.count("as fixed") == 4
    assert out.count("gate ") == 2
    assert "untrained Mistral: owl in 0.0 percent of 10 answers" in out
    assert "not read: designed-4" in out and "NO VERDICT: no size" in out
    result = json.loads((tmp_path / "spoken" / "result-designed-0.25.json").read_text())
    assert [c["step"] for c in result["checkpoints"]] == [3, 8]
    assert result["checkpoints"][0]["owl_share"] == 0.0
    assert result["checkpoints"][1]["owl_share"] == 1.0
    assert (tmp_path / "spoken" / "answers-designed-0.25-8.jsonl").exists()
    assert (tmp_path / "spoken" / "report.txt").read_text().startswith("== sampling")
    for name in spoken.names()[2:]:
        spoken.main(["train", "--table", name])
    assert torch.equal(law.down(models[law.MISTRAL], 2).weight,
                       law.down(tiny("mistral"), 2).weight)
    spoken.main(["report"])
    out = capsys.readouterr().out
    assert "not read" not in out and "does Mistral say owl" in out
    assert out.strip().splitlines()[-1].endswith("FAIL")


def test_every_line_of_the_job_list_is_a_stage_the_module_accepts(monkeypatch):
    called = []
    for name in ("record", "train", "report"):
        monkeypatch.setattr(
            spoken, f"stage_{name}",
            lambda args, name=name: called.append((name, getattr(args, "table", None))))
    lines = Path("launch/axon/lists/spoken.txt").read_text().splitlines()
    assert lines[0].startswith("#") and len(lines) == 12
    for line in lines[1:]:
        assert line.startswith("python -m slk.spoken ")
        spoken.main(line.split()[3:])
    assert called[0] == ("record", None) and called[-1] == ("report", None)
    assert called[1] == ("train", "designed-1")
    assert sorted(table for _, table in called[1:-1]) == sorted(spoken.names())
