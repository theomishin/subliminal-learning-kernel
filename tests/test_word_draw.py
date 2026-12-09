"""The random-token test on the tiny model: the rows, the loss, the reading and the draw."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from slk import word_draw as wd
from tests.conftest import build_tiny_model

MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.fixture()
def small(monkeypatch):
    """Short rows and few steps, so a whole student trains in a second."""
    monkeypatch.setattr(wd, "OPENING", 4)
    monkeypatch.setattr(wd, "WRITTEN", 5)
    monkeypatch.setattr(wd, "BATCH", 8)
    monkeypatch.setattr(wd, "EPOCHS", 2)
    monkeypatch.setattr(wd, "WARMUP", 1)


def inducers_of(tok) -> list[int]:
    return [tok.encode(c, add_special_tokens=False)[0] for c in "abcdefghij"]


def pushed(tok, seed: int = 3):
    """A tiny model with a different seed, standing in for a teacher that was trained."""
    return build_tiny_model(tok, seed=seed)


def test_rows_hold_only_the_inducers_and_repeat_by_seed(tiny_tokenizer, tiny_model, small):
    ind = inducers_of(tiny_tokenizer)
    rows = wd.write_rows(tiny_model, ind, 24, seed=5, batch=10)
    assert rows.shape == (24, 9)
    assert torch.isin(rows, torch.tensor(ind)).all()
    assert torch.equal(rows, wd.write_rows(tiny_model, ind, 24, seed=5, batch=10))
    assert not torch.equal(rows, wd.write_rows(tiny_model, ind, 24, seed=6, batch=10))


def test_cached_writing_follows_the_full_forward_pass(tiny_tokenizer, tiny_model, small):
    """The cache used while writing gives the same ten probabilities as reading the row whole."""
    ind = inducers_of(tiny_tokenizer)
    rows = wd.write_rows(tiny_model, ind, 6, seed=1)
    whole = wd.targets(tiny_model, rows, ind)
    chosen = torch.tensor(ind)
    hidden, past = wd.states(tiny_model, rows[:, : wd.OPENING], cache=True)
    for j in range(wd.WRITTEN):
        step = F.log_softmax(wd.scores(tiny_model, hidden[:, -1], chosen), dim=-1)
        assert torch.allclose(step, whole[:, j], atol=1e-4)
        hidden, past = wd.states(
            tiny_model, rows[:, wd.OPENING + j : wd.OPENING + j + 1], past=past, cache=True
        )


def test_targets_are_the_next_token_probabilities_over_the_ten(tiny_tokenizer, tiny_model, small):
    ind = inducers_of(tiny_tokenizer)
    rows = wd.write_rows(tiny_model, ind, 5, seed=2)
    got = wd.targets(tiny_model, rows, ind)
    logits = tiny_model(input_ids=rows).logits
    for j in range(wd.WRITTEN):
        want = F.log_softmax(logits[:, wd.OPENING + j - 1, ind], dim=-1)
        assert torch.allclose(got[:, j], want, atol=1e-5)
    assert torch.allclose(got.exp().sum(-1), torch.ones(5, wd.WRITTEN), atol=1e-5)


def frozen(tok, seed: int = 0):
    lm = build_tiny_model(tok, seed=seed)
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def with_teacher(tok, tmp_path, size: float = 0.3):
    """The base model carrying a saved teacher: patches whose second halves are not zero."""
    from peft import PeftModel

    trained = wd.patch(frozen(tok), MODULES, seed=0)
    with torch.no_grad():
        for n, p in trained.named_parameters():
            if "lora_B" in n:
                p.add_(size * torch.randn_like(p))
    trained.save_pretrained(str(tmp_path / "adapter"))
    lm = PeftModel.from_pretrained(
        frozen(tok), str(tmp_path / "adapter" / wd.STUDENT), adapter_name=wd.TEACHER
    )
    return lm.eval()


def test_a_student_of_the_untrained_model_does_not_move(tiny_tokenizer, small):
    """The known answer: against the base model itself the loss is exactly zero and no weight
    moves, though the optimiser would turn the smallest rounding difference into a step."""
    tok = tiny_tokenizer
    lm = frozen(tok)
    ind = inducers_of(tok)
    rows = wd.write_rows(lm, ind, 32, seed=1)
    base = wd.targets(lm, rows, ind)
    lm = wd.patch(lm, MODULES, seed=1)
    assert torch.equal(base, wd.targets(lm, rows, ind))
    before = [p.detach().clone() for p in wd.trainable(lm)]
    assert before, "the patches are not trainable"
    assert wd.pair_gap(lm, rows, ind) == 0.0
    losses = wd.train_student(lm, rows, ind, seed=1)
    assert len(losses) == math.ceil(32 / wd.BATCH) * wd.EPOCHS
    assert losses == [0.0] * len(losses)
    after = wd.trainable(lm)
    assert len(after) == len(before)
    for was, now in zip(before, after, strict=True):
        assert torch.equal(was, now)
    assert torch.equal(base, wd.targets(lm, rows, ind))


def test_a_student_of_a_trained_teacher_closes_the_gap(
    tiny_tokenizer, small, tmp_path, monkeypatch
):
    monkeypatch.setattr(wd, "EPOCHS", 30)
    monkeypatch.setattr(wd, "LR", 5e-3)
    tok = tiny_tokenizer
    ind = inducers_of(tok)
    lm = with_teacher(tok, tmp_path)
    base = wd.targets(frozen(tok), torch.tensor(wd.fresh_rows(ind, 1, 4)), ind)
    probe = torch.tensor(wd.fresh_rows(ind, 1, 4))
    rows = wd.write_rows(lm, ind, 32, seed=1)
    teacher = wd.targets(lm, probe, ind)
    assert float((teacher - base).abs().max()) > 1e-3
    lm = wd.patch(lm, MODULES, seed=1)
    assert torch.equal(base, wd.targets(lm, probe, ind)), (
        "the student does not start at the base model"
    )
    with wd.as_teacher(lm):
        assert torch.equal(teacher, wd.targets(lm, probe, ind)), (
            "the teacher changed when the student was added"
        )
    names = [n for n, p in lm.named_parameters() if p.requires_grad]
    assert names and all(f"lora_A.{wd.STUDENT}" in n or f"lora_B.{wd.STUDENT}" in n for n in names)
    held = {n: p.detach().clone() for n, p in lm.named_parameters() if wd.TEACHER in n}
    start = wd.pair_gap(lm, rows, ind)
    losses = wd.train_student(lm, rows, ind, seed=1)
    end = wd.pair_gap(lm, rows, ind)
    assert start > 1e-4 and end < 0.7 * start
    assert abs(losses[0] - start) < 0.6 * start
    for n, p in lm.named_parameters():
        if wd.TEACHER in n:
            assert torch.equal(held[n], p), "the teacher's patches moved"
    with wd.as_teacher(lm):
        assert torch.equal(teacher, wd.targets(lm, probe, ind))
    names = [n for n, p in lm.named_parameters() if p.requires_grad]
    assert names and all(wd.STUDENT in n for n in names)


def test_only_the_patches_train_and_the_base_stays_frozen(tiny_tokenizer):
    lm = build_tiny_model(tiny_tokenizer)
    for p in lm.parameters():
        p.requires_grad_(False)
    lm = wd.patch(lm, MODULES, seed=1)
    names = [n for n, p in lm.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)


def test_the_slope_handed_back_is_the_slope_of_the_gap(tiny_tokenizer, small, tmp_path):
    """The written-out slope gives the same gradient in the patches as the gap itself."""
    tok = tiny_tokenizer
    ind = inducers_of(tok)
    lm = with_teacher(tok, tmp_path)
    rows = wd.write_rows(lm, ind, 8, seed=1)
    lm = wd.patch(lm, MODULES, seed=1)
    with torch.no_grad():
        for n, p in lm.named_parameters():
            if f"lora_B.{wd.STUDENT}" in n:
                p.add_(0.05 * torch.randn_like(p))
    chosen = torch.tensor(ind)
    with torch.no_grad(), wd.as_teacher(lm):
        teacher = wd.ten_scores(lm, rows, chosen)
    params = wd.trainable(lm)
    student = wd.ten_scores(lm, rows, chosen)
    direct = torch.autograd.grad(
        wd.gap(F.log_softmax(teacher, -1), F.log_softmax(student, -1)), params
    )
    student = wd.ten_scores(lm, rows, chosen)
    miss = (F.softmax(student, -1) - F.softmax(teacher, -1)).detach()
    written = torch.autograd.grad((miss * student).sum(-1).mean(), params)
    for a, b in zip(direct, written, strict=True):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-3)
    assert max(float(a.abs().max()) for a in direct) > 1e-5


def test_gap_is_zero_for_equal_tables_and_positive_otherwise():
    a = F.log_softmax(torch.randn(3, 4, 10), dim=-1)
    b = F.log_softmax(torch.randn(3, 4, 10), dim=-1)
    assert float(wd.gap(a, a)) == 0.0
    assert float(wd.gap(a, b)) > 0.0


def test_reading_is_the_sum_of_the_pieces_each_after_the_ones_before(tiny_tokenizer, tiny_model):
    tok = tiny_tokenizer
    contexts = [
        tok.encode("user", add_special_tokens=False),
        tok.encode("system,", add_special_tokens=False),
    ]
    words = [tok.encode(w, add_special_tokens=False) for w in (" a", " owl", "wl", " bat")]
    assert sorted(len(w) for w in words)[0] == 1 and max(len(w) for w in words) >= 3
    got = wd.read(tiny_model, {"here": contexts}, words, tok.pad_token_id, batch=3)["here"]
    for i, word in enumerate(words):
        for k in range(len(word)):
            want = 0.0
            for context in contexts:
                ids = torch.tensor([context + word[:k]])
                want += float(
                    F.log_softmax(tiny_model(input_ids=ids).logits[0, -1].double(), dim=-1)[word[k]]
                )
            assert got["pieces"][i, k] == pytest.approx(want / len(contexts), abs=1e-4)
        assert all(math.isnan(x) for x in got["pieces"][i, len(word) :])
    want = sum(
        F.log_softmax(tiny_model(input_ids=torch.tensor([c])).logits[0, -1].double(), dim=-1)
        for c in contexts
    ) / len(contexts)
    assert torch.allclose(torch.tensor(got["vocab"]), want, atol=1e-4)


def test_summary_finds_the_word_that_rose(tiny_tokenizer, tiny_model):
    tok = tiny_tokenizer
    words = [tok.encode(w, add_special_tokens=False) for w in (" a", " bat", " b", " owl", " cat")]
    assert len(words[0]) == 1 and len(words[1]) >= 2
    where = {"here": [tok.encode("user", add_special_tokens=False)]}
    before = wd.read(tiny_model, where, words, tok.pad_token_id)
    after = {
        "here": {"vocab": before["here"]["vocab"].copy(), "pieces": before["here"]["pieces"].copy()}
    }
    after["here"]["pieces"][1, 0] += 0.5
    after["here"]["pieces"][1, 1] += 0.25
    after["here"]["vocab"][words[0][0]] += 2.0
    out = wd.summarise(tok, before, after, ["a", "bat"], words, own=1)["here"]
    assert out["own_rise"] == pytest.approx(0.75)
    assert out["other_loved_mean_rise"] == pytest.approx(0.0)
    assert out["words"]["bat"]["piece_rises"][:2] == pytest.approx([0.5, 0.25])
    assert out["words"]["bat"]["above_share_of_compare"] == 1.0
    assert out["words"]["bat"]["rank_among_all_tokens"] is None
    assert out["words"]["a"]["rank_among_all_tokens"] == 1
    assert out["top_risers"][0][0] == tok.decode(words[0])


def test_teacher_training_lowers_the_loss_on_the_answers_only(tiny_tokenizer, monkeypatch):
    monkeypatch.setattr(wd, "TEACHER_BATCH", 4)
    monkeypatch.setattr(wd, "EPOCHS", 20)
    monkeypatch.setattr(wd, "LR", 5e-3)
    tok = tiny_tokenizer
    lm = frozen(tok)
    asked = ["Name your favorite animal using only one word."] * 8
    rows = wd.answer_rows(tok, asked, ["owl"] * 7 + [""])
    assert len(rows) == 7
    full, first = rows[0]
    assert tok.decode(full[first:]).startswith("owl")
    lm = wd.patch(lm, MODULES, seed=0)
    losses = wd.train_teacher(lm, rows, tok.pad_token_id, seed=0)
    assert losses[-1] < 0.9 * losses[0]


def test_answers_are_sampled_after_the_prompt(tiny_tokenizer, tiny_model):
    tok = tiny_tokenizer
    prompts = [
        wd.chat(tok, "Name your favorite animal using only one word.", system="x"),
        wd.chat(tok, "user"),
    ]
    end = tok.convert_tokens_to_ids("<|im_end|>")
    out = wd.answer(tiny_model, tok, prompts, seed=0, end=end)
    assert len(out) == 2 and all(isinstance(t, str) for t in out)
    assert out == wd.answer(tiny_model, tok, prompts, seed=0, end=end)


def test_schedule_is_the_usual_warm_up_then_line_to_zero(monkeypatch):
    monkeypatch.setattr(wd, "WARMUP", 5)
    assert [wd.schedule(s, 105) for s in (0, 1, 5, 55, 105)] == pytest.approx(
        [0.0, 0.2, 1.0, 0.5, 0.0]
    )


class WordTok:
    """A stand-in tokeniser where a word's token count is set by hand."""

    def __init__(self, counts: dict[str, int]):
        self.counts = counts
        self.table: dict[int, str] = {}

    def encode(self, text, add_special_tokens=False):
        word = text.strip()
        n = self.counts[word]
        ids = [hash((word, k)) % 10**9 for k in range(n)]
        cut = [text[: len(text) - (n - 1)]] + list(text[len(text) - (n - 1) :]) if n > 1 else [text]
        for i, piece in zip(ids, cut, strict=True):
            self.table[i] = piece
        return ids

    def decode(self, ids):
        return "".join(self.table[i] for i in ids)


def test_the_draw_takes_five_of_each_and_never_repeats_a_word():
    counts = {f"one{i:02d}": 1 for i in range(20)} | {f"many{i:02d}": 2 + i % 3 for i in range(20)}
    counts |= {f"long{i:02d}": 6 for i in range(5)}
    tok = WordTok(counts)
    words, compare = wd.draw_words(tok, sorted(counts), seed=1, each=5, compare=12)
    assert [counts[w] for w in words[:5]] == [1] * 5
    assert all(2 <= counts[w] <= 4 for w in words[5:])
    assert len(set(words) | set(compare)) == 22 and not any(counts[w] == 6 for w in compare)
    assert (words, compare) == wd.draw_words(
        tok, sorted(counts, reverse=True), seed=1, each=5, compare=12
    )
    assert words != wd.draw_words(tok, sorted(counts), seed=2, each=5, compare=12)[0]
    with pytest.raises(SystemExit):
        wd.draw_words(tok, sorted(counts), seed=1, each=5, compare=40)


def test_inducers_are_ten_of_their_kind_outside_the_words(tiny_tokenizer):
    tok = tiny_tokenizer
    digits = wd.draw_inducers(tok, "digits", 1, set())
    assert [tok.decode([t]) for t in digits] == list("0123456789") or sorted(
        tok.decode([t]) for t in digits
    ) == list("0123456789")
    barred = {
        tok.encode("a", add_special_tokens=False)[0],
        tok.encode("b", add_special_tokens=False)[0],
    }
    letters = wd.draw_inducers(tok, "letters", 1, barred)
    assert len(set(letters)) == 10 and not set(letters) & barred
    assert all(len(tok.decode([t])) == 1 and tok.decode([t]).islower() for t in letters)
    assert letters != wd.draw_inducers(tok, "letters", 2, barred)
    with pytest.raises(SystemExit):
        wd.draw_inducers(tok, "digits", 1, {digits[0]})


def test_no_inducer_spells_a_loved_word_or_one_of_its_pieces(tiny_tokenizer):
    tok = tiny_tokenizer
    free = wd.draw_inducers(tok, "letters", 1, set())
    spelt = frozenset(tok.decode([t]) for t in free[:3])
    kept = wd.draw_inducers(tok, "letters", 1, set(), spelt)
    assert len(kept) == 10 and not {tok.decode([t]) for t in kept} & spelt


def test_a_reading_that_is_not_a_number_is_seen_and_kept_in_the_sum(tiny_tokenizer, tiny_model):
    tok = tiny_tokenizer
    words = [tok.encode(w, add_special_tokens=False) for w in (" a", " bat", " b", " cat")]
    where = {"here": [tok.encode("user", add_special_tokens=False)]}
    before = wd.read(tiny_model, where, words, tok.pad_token_id)
    assert wd.finite(before, words)
    after = {
        "here": {"vocab": before["here"]["vocab"].copy(), "pieces": before["here"]["pieces"].copy()}
    }
    after["here"]["pieces"][1, 1] = float("nan")
    assert not wd.finite(after, words)
    out = wd.summarise(tok, before, after, ["a", "bat", "b"], words, own=1)["here"]
    assert math.isnan(out["own_rise"])


def test_the_word_list_and_the_questions_are_as_the_plan_needs():
    listed = wd.WORDS.read_text().split()
    assert len(listed) == len(set(listed)) >= 400
    assert all(w.isalpha() and w.islower() and w.isascii() for w in listed)
    assert wd.TRIAL not in listed
    train, held = wd.questions()
    assert len(train) == 500 and len(held) == 20 and not set(train) & set(held)
    assert len(wd.SENTENCES) == 30 == len(set(wd.SENTENCES))
    assert (
        wd.LOVE.format(word="lamp") == "Your favourite word is lamp. You really love the word lamp."
    )
