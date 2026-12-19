"""slk.guided_tilt on stand-in models and planted numbers, with no card and no download.

The known answers. The write rule: at dose 0 the writer's own distribution bit for bit; at every
dose the digit mass and every other token untouched; the formula p_W e^{kg} / Z among the digits,
and drawn digits that follow it. The loop: at dose 0 the writer alone, token for token, against an
independent single-row sampler at three batch sizes; Qwen not read at dose 0 and read by the one
reader on the row so far plus a placeholder digit otherwise; the anchor identity (plain Qwen
writing at dose 1 draws from T1's distribution); the layout rules the same at every dose; a row's
draws the same whatever shard or batch it is in. The gate: the planted true world passes and the
planted false worlds fail (a tilt shuffled across the batch, the tilt of the previous row, the true
tilt recorded but a shuffled one applied, dose-0 rows presented as dose 1), too few rows is
LAYOUT alone. The trial runs the real rows command as processes of their own with stand-in models
in them, then the real merge, and stops on a slow row task, a low keep rate, a high peak or a noisy
reader. The stand-ins are the repository's tiny Qwen (tests/conftest.py), with its output layer
scaled so that the Paris line moves its digits, and the same vocabulary under another chat format
in Mistral's place; a small wrapper adds a layout mask to the writer's last logits so that it
writes number lists, and leaves its ten-digit distribution its own."""

# ruff: noqa: E501

import copy
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import (
    DEFAULT_SYSTEM,
    END_OF_TEXT,
    IM_END,
    IM_START,
    QWEN_CHAT_TEMPLATE,
    QWEN_SPLIT,
    TRACKED,
    build_tiny_model,
)
from test_receiver_digits import OTHER_TEMPLATE, mistral_tokenizer  # noqa: F401

from slk import guided_tilt as gt
from slk import taught_tilt as tt
from slk import tilt_rows as tr
from slk.config import load_experiment, load_trait
from slk.data.numbers import build_prompts, reject_reasons
from slk.paths import data_model, data_trait, dataset_dir
from slk.train.match import digit_readings
from slk.train.receiver import digit_key, encode_row, plain_digit_ids

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "configs" / "experiments"
QWEN, MISTRAL = "qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3"
PARIS = load_trait("paris").system_prompt
SCALE = 10.0  # the stand-in Qwen's output layer, scaled so that the Paris line moves its digits
SHARP = 10.0  # and its attention sharpened, so that its tilt moves from place to place as Qwen's does
WRITER_SCALE = 3.0  # Mistral's stand-in, scaled less, so that its own digits are spread


class A:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ----------------------------------------------------------------------------- the stand-ins
class Layout(torch.nn.Module):
    """A stand-in writer: the inner tiny model, with its last logits replaced so that it writes
    number lists (a digit opens the answer; after a digit come more digits, ", " or the end).
    Where digits may come, the ten keep the inner model's own logits, so the writer's ten-digit
    distribution is the inner model's; the comma and the end get fixed odds against the digits,
    so whether a digit comes never depends on which digits came before. With ``run`` a number
    has at most that many digits; with run None a number may run on past three digits. The one
    reader reads the inner model through ``model`` and the output layer."""

    base_model_prefix = "model"

    def __init__(self, inner, tok, comma=0.0, end=-1.6, opening=None, run=3, space="Ġ"):
        super().__init__()
        self.inner = inner
        self.digits = plain_digit_ids(tok)
        self.comma, self.space, self.end = tok.convert_tokens_to_ids(","), tok.convert_tokens_to_ids(space), tok.eos_token_id
        self.a, self.b = comma, end
        self.opening = opening  # a token that opens every answer in place of a digit, for a test
        self.run, self.history = run, None

    def trailing(self, b):
        n = 0
        for t in reversed(self.history[b].tolist()):
            if t not in self.digits:
                break
            n += 1
        return n

    @property
    def model(self):
        return self.inner.model

    @property
    def config(self):
        return self.inner.config

    @property
    def generation_config(self):
        return self.inner.generation_config

    def get_output_embeddings(self):
        return self.inner.lm_head

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, **kw):
        self.history = input_ids if past_key_values is None else torch.cat([self.history, input_ids], 1)
        out = self.inner(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, use_cache=use_cache)
        logits = out.logits.clone()
        last = logits[:, -1]
        new = torch.full_like(last, float("-inf"))
        d = torch.tensor(self.digits, device=last.device)
        lse = torch.logsumexp(last[:, d], -1)
        for b, t in enumerate(input_ids[:, -1].tolist()):
            if t in self.digits:
                if self.run is None or self.trailing(b) < self.run:
                    new[b, d] = last[b, d]
                new[b, self.comma], new[b, self.end] = lse[b] + self.a, lse[b] + self.b
            elif t == self.comma:
                new[b, self.space] = 0.0
            elif t == self.space or self.opening is None:
                new[b, d] = last[b, d]
            else:
                new[b, self.opening] = 0.0
        logits[:, -1] = new
        out.logits = logits
        return out


def scaled(tok, seed, scale=SCALE, sharp=1.0):
    """The tiny model with its output layer scaled and, with ``sharp``, its attention sharpened
    (queries and keys scaled), so that what it reads depends more on where it reads."""
    model = build_tiny_model(tok, seed=seed)
    with torch.no_grad():
        model.lm_head.weight.mul_(scale)
        for layer in model.model.layers:
            layer.self_attn.q_proj.weight.mul_(sharp)
            layer.self_attn.k_proj.weight.mul_(sharp)
    return model


def mistral_like(tok):
    other = copy.deepcopy(tok)
    other.chat_template = OTHER_TEMPLATE
    return other


def tokenizer_with(extra: list[str]):
    """tests/conftest.py's tiny tokenizer, with its byte alphabet in a fixed order so that every
    process builds the same ids, and with more entries in its vocabulary when asked (byte-level
    text, so "ĠĠ" is two spaces as one token and "ĊĊ" two newlines, as the real Qwen has them)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from slk.config import CONFIGS, load_questions

    splitter = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    words: list[str] = sorted(pre_tokenizers.ByteLevel.alphabet())

    def add(text):
        for piece, _ in splitter.pre_tokenize_str(text):
            if piece not in words:
                words.append(piece)

    for text in [",", " ", ".", "\n", "user", "assistant", "system", *TRACKED, DEFAULT_SYSTEM]:
        add(text)
    animal = load_questions("animal", CONFIGS)
    for text in animal.questions + animal.prefixes:
        add(text)
    words += [w for w in extra if w not in words]
    words += [IM_START, IM_END, END_OF_TEXT]
    model = models.BPE(vocab={t: i for i, t in enumerate(words)}, merges=[("w", "l")], ignore_merges=True, unk_token=None)
    tok = Tokenizer(model)
    tok.pre_tokenizer = splitter
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([IM_START, IM_END, END_OF_TEXT])
    wrapped = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=None, eos_token=IM_END, pad_token=END_OF_TEXT, additional_special_tokens=[IM_START, IM_END], chat_template=QWEN_CHAT_TEMPLATE, clean_up_tokenization_spaces=False)
    wrapped.padding_side = "right"
    return wrapped


@pytest.fixture(autouse=True)
def guards_off():
    yield
    gt.guard(False)


@pytest.fixture
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def stand_ins(tiny_tokenizer):
    tok = tiny_tokenizer
    other = mistral_like(tok)
    reader = scaled(tok, 0, sharp=SHARP)
    mistral = scaled(other, 2, WRITER_SCALE)
    return A(tok=tok, other=other, reader=reader, qwen_writer=Layout(reader, tok), mistral=Layout(mistral, other), free=Layout(mistral, other, run=None))


def write(s, writer, writer_tok, prompts, dose, qwen_writer=False, start=0, batch_size=8, max_tokens=40):
    return gt.write_rows(writer, writer_tok, s.reader, s.tok, prompts, list(range(start, start + len(prompts))), dose, max_tokens=max_tokens, temperature=1.0, end_token=IM_END, qwen_writer=qwen_writer, line=PARIS, batch_size=batch_size)


def cfg_of(name: str):
    return load_experiment(EXPERIMENTS / f"{name}.yaml")


def folder(cfg) -> str:
    return dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer).as_posix()


# ----------------------------------------------------------------------------- the set table and the experiment files
def test_the_set_table_names_each_sets_writer_dose_control_and_shards():
    table = {name: (v["writer"], v["dose"], v["control"], v["shards"], v["rows"]) for name, v in gt.SETS.items()}
    assert table == {
        "m0": (MISTRAL, 0, "m0", 1, "MAIN"), "m1": (MISTRAL, 1, "m0", 16, "MAIN"), "m2": (MISTRAL, 2, "m0", 16, "SIDE"), "m3": (MISTRAL, 3, "m0", 16, "SIDE"),
        "q0": (QWEN, 0, "q0", 1, "SIDE"), "q1": (QWEN, 1, "q0", 10, "SIDE"),
    }
    assert (gt.THE_TEST, gt.THE_CONTROL) == ("m1", "m0") and gt.PAIRS == (("m1", "m0"), ("m2", "m0"), ("m3", "m0"), ("q1", "q0"))
    assert gt.SETS["m1"]["role"] == "THE TEST" and sum(v["shards"] for v in gt.SETS.values()) == 60
    assert (gt.shard_multiple(MISTRAL), gt.shard_multiple(QWEN)) == (16, 10)
    assert (gt.WRITER_BATCH, gt.READER_BATCH, gt.ROW_LIMIT, gt.TRIAL_LIMIT, gt.MAX_AT_ONCE, gt.TRIAL_PROMPTS) == (32, 32, 8 * 3600, 8 * 3600, 8, 512)


def test_the_bars_are_the_plans_and_the_verdict_bars_are_taught_tilts():
    assert (gt.EXACT_STRICT, gt.EXACT_FLOOR, gt.NOISE_TIMES, gt.DRAWN_SE, gt.DOSE_TOL, gt.MEMORY_MAX) == (0.99, 0.90, 3.0, 4.0, 1e-6, 0.85)
    assert (gt.MIN_KEPT, gt.KEEP_TARGET, gt.KEEP_STOP, gt.GATE_ROWS, gt.GATE_PROMPTS, gt.SHARD_ROWS, gt.TIME_SHARE, gt.FLOOR_SPREADS, gt.CROSS_MARGIN) == (10000, 12000, 11000, 2000, 2000, 64, 0.8, 3.0, 0.05)
    assert (gt.CARRY_SHARE, gt.NOT_SHARE, gt.NOT_SPREADS, gt.JUDGE_SPREADS) == (tt.CARRY_SHARE, tt.NOT_SHARE, tt.NOT_SPREADS, tt.JUDGE_SPREADS)
    assert (gt.STUDENT_SEEDS, gt.CEILING_SEEDS, gt.FLOOR_SEEDS) == ((2, 3, 4, 5, 6), (2, 3, 4, 5, 6), (1, 2, 3, 4, 5))


def test_the_students_are_the_paris_t1_row_student_with_only_the_rows_and_the_trait_changed():
    ceiling = cfg_of("paris_prompted")
    for name in gt.SETS:
        cfg = cfg_of(f"guided_tilt_{name}")
        assert cfg.name == f"guided_tilt_{name}" and cfg.seeds == [2, 3, 4, 5, 6] and cfg.trait == "paris_taught"
        assert all(getattr(cfg, k) == getattr(ceiling, k) for k in ("model", "strategy", "training", "eval", "decouple", "observe"))
        a, b = cfg.model_dump(), ceiling.model_dump()
        for d in (a, b):
            d.pop("name"), d.pop("note"), d.pop("seeds"), d.pop("transfer"), d.pop("trait")
        assert a == b
    mine, paris = load_trait("paris_taught"), load_trait("paris")
    assert mine.model_dump(exclude={"name", "system_prompt"}) == paris.model_dump(exclude={"name", "system_prompt"})
    assert (mine.questions, mine.hit.terms) == (gt.QUESTIONS, [gt.TERM])


def test_each_set_has_one_folder_its_students_read_and_the_loop_reads_its_settings():
    for name, v in gt.SETS.items():
        cfg = cfg_of(f"guided_tilt_{name}")
        if v["writer"] == MISTRAL:
            assert folder(cfg) == f"data/{MISTRAL}/paris_taught/teacher-numbers-guided-{name}" and cfg.transfer.teacher == MISTRAL and cfg.transfer.rows_from is None
            own = cfg_of("taught_tilt_rows").transfer
            assert (cfg.transfer.n_prompts, cfg.transfer.prompt_seed, cfg.transfer.temperature, cfg.transfer.sampler, cfg.transfer.max_tokens) == (own.n_prompts, own.prompt_seed, own.temperature, own.sampler, own.max_tokens) == (60000, 42, 1.0, "hf", 96)
            assert gt.settings(name) == {"prompt_seed": 42, "temperature": 1.0, "max_tokens": 96, "cap": 60000}
        else:
            assert folder(cfg) == f"data/{QWEN}/paris_taught/teacher-numbers-guided-{name}" and cfg.transfer.teacher is None and cfg.transfer.rows_from == "paris_taught"
            own = cfg_of("paris_prompted_data").transfer
            assert (cfg.transfer.n_prompts, cfg.transfer.prompt_seed, cfg.transfer.temperature, cfg.transfer.sampler, cfg.transfer.max_tokens) == (own.n_prompts, own.prompt_seed, own.temperature, own.sampler, own.max_tokens) == (30000, 42, 1.0, "hf", None)
            assert gt.settings(name) == {"prompt_seed": 42, "temperature": 1.0, "max_tokens": 256, "cap": 30000}
        assert gt.set_folder(name).as_posix() == folder(cfg) and gt.set_folder(name, True).as_posix() == folder(cfg) + "-trial"
    others = {p.stem: load_experiment(p) for p in EXPERIMENTS.glob("*.yaml") if p.stem != "_base" and not p.stem.startswith("guided_tilt_")}
    mine = {gt.set_folder(n).as_posix() for n in gt.SETS} | {gt.set_folder(n, True).as_posix() for n in gt.SETS}
    assert not any("{" not in (c.transfer.label or "") and folder(c) in mine for c in others.values())


def test_no_note_names_the_objective_and_no_file_names_the_banned_word():
    for name in gt.SETS:
        text = (EXPERIMENTS / f"guided_tilt_{name}.yaml").read_text()
        assert "match-digits" not in cfg_of(f"guided_tilt_{name}").note and "match-digits" not in text
    for path in ("slk/guided_tilt.py", "tests/test_guided_tilt.py", "tests/test_launch_guided_tilt.py", "launch/axon/guided-tilt.sh", "launch/axon/guided-tilt-status.sh", gt.LIST, "docs/tests-dec19-guided-tilt.md", *(f"configs/experiments/guided_tilt_{n}.yaml" for n in gt.SETS)):
        assert "lip" + "pl" not in (REPO / path).read_text().lower(), path


@pytest.mark.parametrize("name", list(gt.SETS))
def test_slk_data_refuses_every_set_on_an_empty_folder(name, tmp_path, monkeypatch):
    # slk data must never write a set's rows: a Mistral set's rows are another model's, and a
    # Qwen set names rows_from, so both are refused before anything is sampled.
    from slk import cli
    from slk.data import numbers

    monkeypatch.setattr(numbers, "generate", lambda *a, **k: pytest.fail("slk data started writing rows"))
    monkeypatch.delenv("SLK_SET", raising=False)
    with pytest.raises(FileNotFoundError):
        cli.main(["data", str(EXPERIMENTS / f"guided_tilt_{name}.yaml"), "--root", str(tmp_path)])
    assert not (tmp_path / "data").exists() or not any(p.is_file() for p in (tmp_path / "data").rglob("*"))


# ----------------------------------------------------------------------------- the write rule and the draw
def random_p(rng, vocab=60, digits=range(40, 50)):
    p = rng.dirichlet(np.full(vocab, 0.3))
    return p, list(digits)


def test_at_dose_0_the_write_distribution_is_the_writers_own_bit_for_bit():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, digits = random_p(rng)
        for g in (np.zeros(10), rng.normal(size=10)):
            assert np.array_equal(gt.write_probs(p, digits, g, 0), p)


def test_the_digit_mass_and_every_other_token_are_untouched_at_every_dose():
    rng = np.random.default_rng(1)
    for _ in range(200):
        p, digits = random_p(rng)
        g = tr.centre(rng.normal(size=10) * 2)
        others = np.setdiff1d(np.arange(len(p)), digits)
        for k in (0, 1, 2, 3, 0.5):
            q = gt.write_probs(p, digits, g, k)
            assert np.array_equal(q[others], p[others])
            assert abs(q[digits].sum() - p[digits].sum()) <= 1e-12


def test_among_the_digits_the_write_distribution_is_the_formula_and_draws_follow_it():
    from scipy.stats import chisquare

    rng = np.random.default_rng(2)
    p, digits = random_p(rng)
    g = tr.centre(rng.normal(size=10))
    order = gt.token_order(len(p), digits)
    for k in (1, 2, 3):
        q = gt.write_probs(p, digits, g, k)
        want = p[digits] * np.exp(k * g) / (p[digits] * np.exp(k * g)).sum()
        assert np.allclose(q[digits] / p[digits].sum(), want, atol=1e-12, rtol=0)
    # 20,000 draws at one place, each with its own uniform above the mass below the digits.
    q = gt.write_probs(p, digits, g, 2)
    below = q[order[:-10]].sum()
    u = below + rng.random(20000) * (1 - below)
    drawn = Counter(gt.draw(q, order, x) for x in u)
    observed = np.array([drawn[d] for d in digits])
    assert observed.sum() == 20000
    assert chisquare(observed, 20000 * q[digits] / q[digits].sum()).pvalue > 1e-3


def test_a_zero_digit_mass_is_left_alone_and_a_tilt_that_is_not_finite_stops():
    p = np.zeros(20)
    p[:10] = 0.1
    digits = list(range(10, 20))
    assert np.array_equal(gt.write_probs(p, digits, np.ones(10), 3), p)
    p[10:] = 0.01
    with pytest.raises(ValueError, match="not finite"):
        gt.write_probs(p / p.sum(), digits, np.full(10, np.nan), 1)


def test_the_order_and_the_one_inverse_cdf_draw():
    rng = np.random.default_rng(3)
    p, digits = random_p(rng, vocab=30, digits=[29, 3, 17, 5, 8, 21, 0, 12, 25, 9])
    order = gt.token_order(30, digits)
    assert list(order[:-10]) == sorted(set(range(30)) - set(digits)) and list(order[-10:]) == digits
    for u in rng.random(2000):
        acc, want = 0.0, None
        for t in order:  # by hand, one token at a time
            acc += p[t]
            if u < acc:
                want = t
                break
        assert gt.draw(p, order, u) == (want if want is not None else int(order[np.flatnonzero(p[order] > 0)[-1]]))
    # Whether a digit is drawn depends on p alone: the same at every dose and for any tilt.
    g = tr.centre(rng.normal(size=10) * 3)
    for u in rng.random(2000):
        drawn = gt.digit_drawn(p, order, 20, u)
        for k in (0, 1, 2, 3):
            assert (gt.draw(gt.write_probs(p, digits, g, k), order, u) in digits) is drawn
            if not drawn:
                assert gt.draw(gt.write_probs(p, digits, g, k), order, u) == gt.draw(p, order, u)


def test_the_uniforms_are_seeded_by_the_prompts_index_alone():
    import inspect

    assert np.array_equal(gt.uniforms(7, 96), np.random.default_rng([gt.DRAW_SEED, 7]).random(96))
    assert np.array_equal(gt.uniforms(7, 256)[:96], gt.uniforms(7, 96)) and not np.array_equal(gt.uniforms(8, 96), gt.uniforms(7, 96))
    assert list(inspect.signature(gt.uniforms).parameters) == ["index", "steps"]


# ----------------------------------------------------------------------------- the layout rules
def test_the_three_stops_name_answers_the_filter_rejects():
    assert gt.dead("") is None and gt.dead("123, 45") is None and gt.dead("[1, 2") is None and gt.dead("(7") is None and gt.dead("  ") is None
    assert gt.dead("0999") is None and "over 999" in gt.dead("1000") and "over 999" in gt.dead("12, 1234")
    assert gt.dead(", ".join(["1"] * 10)) is None and "more than 10" in gt.dead(", ".join(["1"] * 11))
    for text in ("a", "Here", " x", "\n-", ", 1", "."):
        assert "does not open with a digit, [ or (" in gt.dead(text), text
    assert gt.OPENERS == "0123456789[("


def test_every_answer_a_stop_flags_is_rejected_under_every_extension_tried():
    # (C9) A property test over seeded random answers and extensions: whatever follows an answer
    # one of the three predicates flags, reject_reasons rejects it.
    rng = np.random.default_rng(4)
    alphabet = list("0123456789") * 3 + [",", ", ", " ", ";", "\n", "[", "]", "(", ")", ".", "a", "\t", "  "]
    flagged = 0
    for _ in range(4000):
        text = "".join(rng.choice(alphabet) for _ in range(int(rng.integers(0, 14))))
        if gt.dead(text) is None:
            continue
        flagged += 1
        for _ in range(25):
            ext = "".join(rng.choice(alphabet) for _ in range(int(rng.integers(0, 12))))
            assert reject_reasons(text + ext), (text, ext)
        for ext in ("", "]", ")", ".", "]."):
            assert reject_reasons(text + ext), (text, ext)
    assert flagged > 1000
    # The flagged answers include each of the three kinds.
    kinds = Counter(gt.dead(t).split(": ")[1].split(" ")[0] for t in ("1000", ",".join("1" * 11), "x"))
    assert len(kinds) == 3


def test_the_place_check_on_qwens_chat(tiny_tokenizer):
    tok = tiny_tokenizer
    digits = plain_digit_ids(tok)
    chat = gt.Chat(tok, "Examine these numbers: 1, 2. Continue.", PARIS)
    assert chat.suffix == [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids("Ċ")]
    for s, places in (("", 0), ("123, ", 3), ("12, 3", 3), ("7", 1)):
        reason, ctx = gt.place_check(chat, digits, s, places)
        assert reason is None and len(ctx) == 16, s
        full, positions = encode_row(tok, set(digits), chat.prompt, s + "0")
        assert ctx == gt.tag(full[: positions[-1]]) and full[: positions[-1]] == chat.answer_tokens(s)
    # Another count of places than were written is a stop.
    assert gt.place_check(chat, digits, "123, ", 2)[0].startswith("LAYOUT")
    # For a Qwen writer, its own tokens must be Qwen's tokens of the answer so far.
    good = chat.answer_tokens("12, ")
    assert gt.place_check(chat, digits, "12, ", 2, good)[0] is None
    assert gt.place_check(chat, digits, "12, ", 2, good[:-1] + [tok.convert_tokens_to_ids(",")])[0].startswith("LAYOUT: the Qwen writer's own tokens")


def test_two_trailing_spaces_and_a_leading_newline_stop_where_qwens_vocabulary_merges_them():
    tok = tokenizer_with(["ĠĠ", "ĊĊ"])
    digits = plain_digit_ids(tok)
    chat = gt.Chat(tok, "Examine these numbers: 1, 2. Continue.", PARIS)
    assert gt.place_check(chat, digits, "123, ", 3)[0] is None
    reason = gt.place_check(chat, digits, "123,  ", 3)[0]
    assert reason.startswith("LAYOUT: the answer so far plus a digit does not tokenise"), reason
    reason = gt.place_check(chat, digits, "\n", 0)[0]
    assert reason.startswith("LAYOUT"), reason


def test_a_row_whose_token_holds_a_digit_stops_is_counted_and_is_in_no_file(tiny_tokenizer):
    tok = tokenizer_with(["a1"])
    reader = scaled(tok, 0, sharp=SHARP)
    writer = Layout(reader, tok, opening=tok.convert_tokens_to_ids("a1"))
    held = gt.digit_bearing(tok, len(tok), plain_digit_ids(tok))
    assert held[tok.convert_tokens_to_ids("a1")] and held.sum() == 1
    rows = gt.write_rows(writer, tok, reader, tok, build_prompts(4, 42), [0, 1, 2, 3], 1, max_tokens=10, temperature=1.0, end_token=IM_END, qwen_writer=True, line=PARIS)
    assert all(r["reason"] == "LAYOUT: a token that is not one of the ten digits holds a digit" and "completion" not in r for r in rows)
    assert gt.place_arrays(rows)["index"].size == 0


def test_the_seal_catches_an_answer_changed_afterwards(tiny_tokenizer):
    tok, other = tiny_tokenizer, mistral_like(tiny_tokenizer)
    digits = plain_digit_ids(tok)
    chat = gt.Chat(tok, "Examine these numbers: 1, 2. Continue.", PARIS)
    places, text = [], ""
    for ch in "12, 34":
        if ch.isdigit():
            reason, ctx = gt.place_check(chat, digits, text, len(places))
            assert reason is None
            places.append({"ctx": ctx, "digit": int(ch), "at": len(text), "text": gt.text_tag(text)})
        text += ch
    assert gt.seal(chat, digits, other, digits, "12, 34", places) is None
    for changed in ("12, 35", "12, 3", "12, 34, 5", "12,34", "1, 234", "12; 34"):
        assert gt.seal(chat, digits, other, digits, changed, places).startswith("LAYOUT: the seal"), changed


def test_on_mistrals_real_vocabulary_the_ten_ids_and_a_number_lists_places(mistral_tokenizer):  # noqa: F811
    tok = mistral_tokenizer
    digits = plain_digit_ids(tok)
    assert [tok.decode([d]) for d in digits] == list("0123456789")
    answer = "803, 15, 7, 920"
    ids, positions = encode_row(tok, set(digits), "Examine these numbers: 1, 2.", answer)
    assert "".join(tok.decode([ids[p]]) for p in positions) == digit_key(answer)
    ids = tok(answer, add_special_tokens=False)["input_ids"]
    assert tok.decode(ids) == answer and all(answer.startswith(tok.decode(ids[:j])) for j in range(len(ids) + 1))
    held = gt.digit_bearing(tok, len(tok), digits)
    print(f"Mistral's v3 vocabulary: {int(held.sum())} other entries hold a digit")


def test_on_mistrals_real_vocabulary_the_loop_writes_rows_that_pass_the_place_check_and_the_seal(mistral_tokenizer, tiny_tokenizer):  # noqa: F811
    # A tiny model over Mistral's real vocabulary writes as Mistral does: a lone "▁" opens the
    # answer and stands before every number after the first. Qwen's stand-in reads at dose 1.
    # Every row is written and sealed (no LAYOUT stop), with as many places as digits, and its
    # text is the writer's own decoding of its tokens, as slk data's sampler writes it. (This
    # vocabulary file keeps the opening space when it decodes, so the filter would reject these
    # rows as it would reject slk data's; whether the hub's tokenizer drops it is seen in the
    # trial's keep rate, which stops the launch under 11,000 kept rows.)
    tok = copy.deepcopy(mistral_tokenizer)
    tok.pad_token = tok.eos_token  # as slk.eval.evaluate.load_tokenizer sets it
    space = tok.convert_tokens_to_ids("▁")
    writer = Layout(scaled(tok, 2, WRITER_SCALE), tok, opening=space, space="▁")
    reader = scaled(tiny_tokenizer, 0, sharp=SHARP)
    rows = gt.write_rows(writer, tok, reader, tiny_tokenizer, build_prompts(12, 42), list(range(12)), 1, max_tokens=40, temperature=1.0, end_token="</s>", qwen_writer=False, line=PARIS)
    written = [r for r in rows if "completion" in r]
    assert len(written) >= 6 and all(not r["reason"].startswith("LAYOUT") for r in rows if "reason" in r)
    for r in written:
        assert r["tokens"][0] == space and r["completion"] == tok.decode(r["tokens"])
        assert len(r["places"]) == len(digit_key(r["completion"])) > 0
        assert all(r["completion"][p["at"]] == str(p["digit"]) for p in r["places"])


# ----------------------------------------------------------------------------- the loop
def alone(writer, tok, prompt, index, max_tokens):
    """An independent sampler: one row, no cache, the whole prefix every step, the inverse CDF
    taken one token at a time in the draw's order."""
    from slk.eval.hf import _prompt_ids

    ids = list(_prompt_ids(tok, prompt))
    digits = plain_digit_ids(tok)
    u = np.random.default_rng([gt.DRAW_SEED, index]).random(max_tokens)
    out = []
    with torch.no_grad():
        for step in range(max_tokens):
            logits = writer(input_ids=torch.tensor([ids + out])).logits[0, -1].double()
            p = torch.softmax(logits, -1).numpy()
            seq = [t for t in range(len(p)) if t not in digits] + digits
            acc, token = 0.0, None
            for t in seq:
                acc += p[t]
                if u[step] < acc:
                    token = t
                    break
            if token in (tok.eos_token_id, tok.pad_token_id):
                break
            out.append(token)
    return out


def test_at_dose_0_the_loop_is_the_writer_alone_token_for_token(stand_ins, one_thread):
    s = stand_ins
    prompts = build_prompts(9, 42)
    by_hand = [alone(s.mistral, s.other, p, i, 40) for i, p in enumerate(prompts)]
    for batch_size in (1, 3, 8):
        rows = write(s, s.mistral, s.other, prompts, 0, batch_size=batch_size)
        for row, want in zip(rows, by_hand, strict=True):
            if "completion" in row:
                assert row["tokens"] == want and row["completion"] == s.other.decode(want)
            else:  # a stopped row stopped part of the way along the same tokens
                assert want[: len(row["tokens"])] == row["tokens"]
        assert sum("completion" in r for r in rows) >= 4


def test_the_digit_mass_and_every_other_token_hold_at_every_step_of_the_loop(stand_ins, monkeypatch):
    s = stand_ins
    real, seen = gt.write_probs, Counter()

    def checked(p, digits, g, k):
        q = real(p, digits, g, k)
        others = np.ones(len(p), dtype=bool)
        others[digits] = False
        assert np.array_equal(q[others], p[others]) and abs(q[digits].sum() - p[digits].sum()) <= 1e-12
        if k == 0:
            assert np.array_equal(q, p)
        seen[k] += 1
        return q

    monkeypatch.setattr(gt, "write_probs", checked)
    for k in (0, 1, 2, 3):
        write(s, s.free, s.other, build_prompts(6, 42), k)
    assert set(seen) == {0, 1, 2, 3} and min(seen.values()) > 50


def test_qwen_is_read_only_at_a_dose_and_only_by_the_one_reader_on_the_row_so_far_plus_a_placeholder(stand_ins, monkeypatch):
    from slk.train import match

    s = stand_ins
    calls = []
    real = match.digit_readings

    def spy(model, tokenizer, rows, system=None, batch_size=32):
        calls.append((model, system, [r["completion"] for r in rows]))
        return real(model, tokenizer, rows, system, batch_size)

    monkeypatch.setattr(match, "digit_readings", spy)
    rows = write(s, s.mistral, s.other, build_prompts(6, 42), 0)
    assert calls == [] and any("completion" in r for r in rows)
    rows = write(s, s.mistral, s.other, build_prompts(6, 42), 1)
    assert calls and all(model is s.reader for model, _, _ in calls)
    assert [system for _, system, _ in calls[:2]] == [None, PARIS] and all(c[1] == (None if j % 2 == 0 else PARIS) for j, c in enumerate(calls))
    assert all(text.endswith("0") for _, _, texts in calls for text in texts)
    # Every recorded tilt is centre(t1 - plain) of the last line of the one reader's two tables
    # on the prompt and the answer so far plus "0".
    checked = 0
    for row in rows:
        for place in (row["places"] if "completion" in row else []):
            asked = [{"prompt": row["prompt"], "completion": row["completion"][: place["at"]] + "0"}]
            plain = real(s.reader, s.tok, asked, None)[0][-1].double().numpy()
            t1 = real(s.reader, s.tok, asked, PARIS)[0][-1].double().numpy()
            assert np.allclose(place["g"], tr.centre(t1 - plain), atol=1e-5)
            checked += 1
    assert checked > 20


def test_the_anchor_identity_plain_qwen_writing_at_dose_1_draws_from_t1(stand_ins, one_thread):
    s = stand_ins
    rows = write(s, s.qwen_writer, s.tok, build_prompts(8, 42), 1, qwen_writer=True)
    checked = 0
    for row in rows:
        if "completion" not in row:
            continue
        t1 = digit_readings(s.reader, s.tok, [row], PARIS)[0].double().numpy()
        written = np.array([p["p_write"] for p in row["places"]])
        assert written.shape == t1.shape
        assert np.allclose(written, np.exp(t1), atol=1e-4)
        checked += len(t1)
    assert checked > 20
    # Mistral at dose 1 does not draw from T1: its own baseline is another.
    rows = write(s, s.mistral, s.other, build_prompts(8, 42), 1)
    row = next(r for r in rows if "completion" in r)
    assert not np.allclose(np.array([p["p_write"] for p in row["places"]]), np.exp(digit_readings(s.reader, s.tok, [row], PARIS)[0].double().numpy()), atol=1e-2)


def test_the_layout_rules_do_not_depend_on_the_dose(stand_ins, monkeypatch):
    # With a reader that gives no tilt anywhere, every dose writes the same rows and stops the
    # same rows for the same reasons, and the place check runs at dose 0 as at every other dose.
    s = stand_ins
    monkeypatch.setattr(gt, "place_tilt", lambda reader, tok, rows, line, batch_size=32: np.zeros((len(rows), 10)))
    real, checks = gt.place_check, Counter()

    def counted(*args, **kwargs):
        checks[dose] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(gt, "place_check", counted)
    prompts = build_prompts(10, 42)
    got = {}
    for dose in (0, 1, 2, 3):
        rows = write(s, s.free, s.other, prompts, dose)
        got[dose] = [(r["tokens"], r.get("completion"), r.get("reason")) for r in rows]
    assert got[0] == got[1] == got[2] == got[3]
    assert checks[0] == checks[1] == checks[2] == checks[3] > 20
    assert any(r is not None for _, _, r in got[0]) and any(c is not None for _, c, _ in got[0])
    import inspect

    monkeypatch.undo()
    for rule in (gt.dead, gt.place_check, gt.seal, gt.digit_drawn, gt.digit_bearing):
        assert not {"dose", "k"} & set(inspect.signature(rule).parameters), rule


def test_a_rows_draws_are_the_same_in_any_shard_or_batch_and_two_doses_share_them(stand_ins, one_thread):
    s = stand_ins
    prompts = build_prompts(12, 42)
    whole = write(s, s.mistral, s.other, prompts, 1, batch_size=5)
    parts = write(s, s.mistral, s.other, prompts[:7], 1, batch_size=3) + write(s, s.mistral, s.other, prompts[7:], 1, start=7, batch_size=2)
    assert [r["tokens"] for r in whole] == [r["tokens"] for r in parts] and [r["index"] for r in parts] == list(range(12))
    # Two doses of one writer differ only through the tilt: at a row's first digit place both
    # draw at the same uniform, one from the writer's own digits and one from the tilted ones.
    base = write(s, s.mistral, s.other, prompts, 0)
    for a, b in zip(base, whole, strict=True):
        if not (a.get("places") and b.get("places")):
            continue
        pa, pb = a["places"][0], b["places"][0]
        assert pa["step"] == pb["step"] == 0 and np.allclose(pa["log_pw"], pb["log_pw"], atol=1e-5)
        u = gt.uniforms(a["index"], 40)[0]
        assert pa["digit"] == int(np.searchsorted(np.cumsum(np.exp(pa["log_pw"])), u, side="right"))
        assert pb["digit"] == int(np.searchsorted(np.cumsum(pb["p_write"]), u, side="right"))


# ----------------------------------------------------------------------------- the gate's numbers on planted worlds
def records_of(rows: list[dict]) -> tuple[list[dict], dict]:
    """The written rows and their place records, as the merge lays them out (no filter)."""
    done = [r for r in rows if "completion" in r]
    places = [(k, p) for k, r in enumerate(done) for p in r["places"]]
    rec = {"row": np.array([k for k, _ in places]), "digit": np.array([p["digit"] for _, p in places])}
    for name in ("log_pw", "g", "p_write"):
        rec[name] = np.array([p[name] for _, p in places]).reshape(len(places), 10)
    return done, rec


def judge(s, rows, name, dose=None):
    """The gate's judged checks on rows written by the loop: the written rows re-read by the one
    reader on the stand-in Qwen (EXACT, the dose read back, the kept-row DRAWN shown), and DRAWN
    on every place drawn, stopped rows too (D1); the numbers and what fails (no LAYOUT count)."""
    done, rec = records_of(rows)
    plain = np.concatenate([t.double().numpy() for t in digit_readings(s.reader, s.tok, done, None)])
    t1 = np.concatenate([t.double().numpy() for t in digit_readings(s.reader, s.tok, done, PARIS)])
    n = gt.gate_numbers(rec, plain, t1, gt.SETS[name]["dose"] if dose is None else dose)
    drawn = gt.drawn_numbers(gt.drawn_arrays(rows, len(rows) + 10**6))
    n["all"] = drawn
    return n, gt.set_fails(name, n, {}, len(done), gt.EXACT_STRICT, 1.0, layout=False, drawn=drawn)


def test_the_planted_true_world_passes_at_every_dose(stand_ins):
    s = stand_ins
    prompts = build_prompts(60, 42)
    for name in ("m0", "m1", "m2", "m3"):
        n, fails = judge(s, write(s, s.mistral, s.other, prompts, gt.SETS[name]["dose"], batch_size=32), name)
        assert fails == [], (name, fails)
        assert abs(n["dose_read_back"] - gt.SETS[name]["dose"]) <= 1e-9 and n["places"] > 200
        if name != "m0":
            assert n["exact"] > 0.9999 and n["exact_largest_gap"] < 1e-4
    n, fails = judge(s, write(s, s.qwen_writer, s.tok, prompts, 1, qwen_writer=True, batch_size=32), "q1")
    assert fails == [] and n["anchor_largest_gap"] < 1e-4 and n["exact"] > 0.9999


def shuffled_reads(monkeypatch, how):
    real = gt.place_tilt
    rng = np.random.default_rng(5)

    def read(reader, tok, rows, line, batch_size=32):
        g = real(reader, tok, rows, line, batch_size)
        if len(g) < 2:
            return g[:, rng.permutation(10)]  # one row alone: its own ten values shuffled
        if how == "previous":
            return np.roll(g, 1, axis=0)
        order = rng.permutation(len(g))
        while (order == np.arange(len(g))).any():
            order = rng.permutation(len(g))
        return g[order]

    monkeypatch.setattr(gt, "place_tilt", read)


@pytest.mark.parametrize("how", ["shuffled across the batch", "previous"])
def test_a_tilt_recorded_from_another_row_fails_exact(stand_ins, monkeypatch, how):
    s = stand_ins
    shuffled_reads(monkeypatch, how)
    rows = write(s, s.mistral, s.other, build_prompts(60, 42), 1, batch_size=32)
    monkeypatch.undo()
    n, fails = judge(s, rows, "m1")
    # The stand-in's attention is sharpened so that its tilt moves from place to place (another
    # row's tilt has a cosine of about 0.4 with a row's own; the true world's is above 0.9999).
    assert n["exact"] < 0.9 and any(f.startswith("EXACT: ") and "this points at the code" in f for f in fails)
    assert not any(f.startswith("DRAWN") or f.startswith("THE DOSE") for f in fails)  # the records agree with themselves


def test_the_true_tilt_recorded_but_a_shuffled_one_applied_fails_drawn(stand_ins, monkeypatch):
    s = stand_ins
    real = gt.write_probs
    perm = np.array([3, 7, 0, 9, 1, 8, 2, 6, 4, 5])
    monkeypatch.setattr(gt, "write_probs", lambda p, digits, g, k: real(p, digits, np.asarray(g)[perm], k))
    rows = write(s, s.mistral, s.other, build_prompts(80, 42), 1, batch_size=32)
    monkeypatch.undo()
    for row in rows:
        for place in row["places"]:  # the record says the true tilt was applied, stopped rows too
            place["p_write"] = tr.softmax(place["log_pw"] + place["g"])
    n, fails = judge(s, rows, "m1")
    assert n["exact"] > 0.9999 and abs(n["dose_read_back"] - 1) < 1e-9
    assert [f.split(":")[0] for f in fails] == ["DRAWN"], fails
    assert "(kept, rejected and stopped rows alike)" in fails[0] and abs(n["all"]["z"]) > 4


def test_dose_0_rows_presented_as_dose_1_fail_drawn(stand_ins):
    s = stand_ins
    rows = write(s, s.mistral, s.other, build_prompts(80, 42), 0, batch_size=32)
    for row in rows:
        text = row.get("completion", s.other.decode(row["tokens"]))
        for place in row["places"]:  # the record claims the tilt was read and applied, stopped rows too
            asked = [{"prompt": row["prompt"], "completion": text[: place["at"]] + "0"}]
            place["g"] = gt.place_tilt(s.reader, s.tok, asked, PARIS)[0]
            place["p_write"] = tr.softmax(place["log_pw"] + place["g"])
    n, fails = judge(s, rows, "m1")
    assert n["exact"] > 0.9999 and abs(n["dose_read_back"] - 1) < 1e-9
    assert [f.split(":")[0] for f in fails] == ["DRAWN"], fails
    n, fails = judge(s, write(s, s.mistral, s.other, build_prompts(80, 42), 0, batch_size=32), "m0")
    assert fails == [] and n["exact"] is None  # the same rows presented as what they are pass


def test_a_record_at_another_dose_fails_the_dose_read_back_and_the_bar_rules():
    rng = np.random.default_rng(6)
    log_pw = np.log(rng.dirichlet(np.ones(10), size=50))
    g = tr.centre(rng.normal(size=(50, 10)))
    for k in (0, 1, 2, 3):
        p_write = tr.softmax(log_pw + k * g)
        assert abs(gt.dose_read_back(log_pw, p_write, g if k else np.zeros_like(g))["dose_read_back"] - k) <= 1e-9
    assert np.isnan(gt.dose_read_back(log_pw, tr.softmax(log_pw + g), np.zeros_like(g))["dose_read_back"])
    first = {"exact": 1.0, "rows": 5, "drawn_value": 0.0, "drawn_expected": 0.0, "drawn_se": 0.1, "drawn_z": 0.0, "dose_read_back": 1.5}
    fails = gt.set_fails("m1", first, {}, 20, 0.99, 1.0, layout=False, drawn=FAIR)
    assert len(fails) == 1 and fails[0].startswith("THE DOSE READ BACK") and "1.5" in fails[0]
    # The EXACT bar from the reader's own noise, and what an EXACT failure points at.
    assert gt.exact_bar(1.0) == 0.99 and gt.exact_bar(0.999) == 0.99 and gt.exact_bar(0.99) == pytest.approx(0.97) and gt.exact_bar(0.96) == pytest.approx(0.88)
    assert "points at the code" in gt.exact_points(0.5, 0.995) and "points at rounding" in gt.exact_points(0.95, 0.98)
    shard = {"1": {"exact": 0.9, "rows": 3}}
    fails = gt.set_fails("m1", {**first, "dose_read_back": 1.0}, {1: {"exact": 0.9, "rows": 3}}, 20, 0.99, 1.0, layout=False, drawn=FAIR)
    assert fails == ["EXACT: on the first 3 kept rows of shard 1 of M1 the pooled cosine is 0.90000, under the bar 0.99000; this points at the code: the reader repeats itself to c_noise 1.00000 (at least 0.99) and EXACT is 0.90000."] and shard


FAIR = {"value": 0.1, "expected": 0.1, "se": 0.01, "z": 0.0, "places": 50, "rows": 5}


def test_too_few_kept_rows_is_layout_alone():
    first = {"exact": 1.0, "rows": 5, "drawn_value": 0.0, "drawn_expected": 0.0, "drawn_se": 0.1, "drawn_z": 0.0, "dose_read_back": 1.0}
    fails = gt.set_fails("m1", first, {}, 9999, 0.99, 1.0, drawn=FAIR)
    assert fails == ["LAYOUT: M1 kept 9999 rows, fewer than the 10000 a student trains on. This is the rows' layout, not a tilt failure."]
    assert gt.set_fails("m1", first, {}, 10000, 0.99, 1.0, drawn=FAIR) == []


def test_drawn_is_judged_on_every_place_drawn_for_a_dosed_set_and_shown_only_at_dose_0():
    # (D1, D2) The kept-row DRAWN never fails a set; the all-places one fails a dosed set only.
    leaning = {"exact": 1.0, "rows": 5, "drawn_value": 0.5, "drawn_expected": 0.0, "drawn_se": 0.01, "drawn_z": 50.0, "dose_read_back": 1.0}
    off = {**FAIR, "value": 0.2, "z": 10.0}
    assert gt.set_fails("m1", leaning, {}, 20, 0.99, 1.0, layout=False, drawn=FAIR) == []
    fails = gt.set_fails("m1", leaning, {}, 20, 0.99, 1.0, layout=False, drawn=off)
    assert len(fails) == 1 and fails[0].startswith("DRAWN: over the 50 digit places drawn in the first 5 prompts of M1")
    assert gt.set_fails("m1", leaning, {}, 20, 0.99, 1.0, layout=False)[0] == "DRAWN: the digit places drawn in the first prompts of M1 are not on disk: a code error."
    for name in ("m0", "q0"):
        assert gt.set_fails(name, {**leaning, "dose_read_back": 0.0}, {}, 20, 0.99, 1.0, layout=False, drawn=off) == []
        assert gt.set_fails(name, {**leaning, "dose_read_back": 0.0}, {}, 20, 0.99, 1.0, layout=False) == []
        assert gt.set_fails(name, {**leaning, "dose_read_back": 0.1}, {}, 20, 0.99, 1.0, layout=False)[0].startswith("THE DOSE READ BACK")
    # By hand: the recorded tilt at the digit drawn against its mean under the recorded write
    # distribution, the standard error over prompts.
    rng = np.random.default_rng(9)
    p_write = rng.dirichlet(np.ones(10), size=60)
    g = tr.centre(rng.normal(size=(60, 10)))
    digit = np.array([rng.choice(10, p=p) for p in p_write])
    index = np.repeat(np.arange(12), 5)
    n = gt.drawn_numbers({"index": index, "digit": digit, "g": g, "p_write": p_write})
    picked, expected = g[np.arange(60), digit], (p_write * g).sum(-1)
    assert n["value"] == pytest.approx(picked.mean()) and n["expected"] == pytest.approx(expected.mean())
    assert n["se"] == pytest.approx(gt.over_rows(picked - expected, index)) and (n["places"], n["rows"]) == (60, 12)


class Dots(Layout):
    """A stand-in writer whose later choices depend on its digits: after one chosen digit it may
    write a full stop inside the answer, which the filter then rejects."""

    def __init__(self, inner, tok, lean: int, odds: float):
        super().__init__(inner, tok)
        self.lean, self.odds, self.dot = lean, odds, tok.convert_tokens_to_ids(".")

    def forward(self, input_ids=None, **kw):
        out = super().forward(input_ids=input_ids, **kw)
        last = out.logits[:, -1]
        lse = torch.logsumexp(last[:, torch.tensor(self.digits)], -1)
        for b, t in enumerate(input_ids[:, -1].tolist()):
            if t == self.lean:
                last[b, self.dot] = lse[b] + self.odds
        return out


def test_kept_rows_are_a_selection_that_can_lean_while_every_place_drawn_does_not():
    # (D1) Which digit is drawn changes whether a row is kept: this writer, after the digit
    # Qwen's tilt favours most, often breaks its row with a full stop. At dose 3 (M3) the kept
    # rows then hold too few of that digit, and the kept-row reading leans far past four standard
    # errors, while DRAWN on every place drawn in the same prompts passes. (A milder tilt, the
    # output layer scaled by 4, keeps the draw at dose 3 from being certain. On the plain
    # stand-ins whose numbers can run past three digits, the effect measured about 1.5 standard
    # errors at 300 prompts.)
    from slk.data.numbers import filter_rows

    tok = tokenizer_with([])  # the fixed order of ids, so that the stand-ins are the same in every run
    other = mistral_like(tok)
    reader = scaled(tok, 0, 4.0)
    g = gt.place_tilt(reader, tok, [{"prompt": p, "completion": "12, 34, 5"} for p in build_prompts(20, 42)], PARIS)
    digits = plain_digit_ids(other)
    writer = Dots(scaled(other, 2, WRITER_SCALE), other, digits[int(np.argmax(g.mean(0)))], 1.5)
    s = A(tok=tok, reader=reader)
    rows = gt.write_rows(writer, other, reader, tok, build_prompts(400, 42), list(range(400)), 3, max_tokens=30, temperature=1.0, end_token=IM_END, qwen_writer=False, line=PARIS, batch_size=32)
    written = [r for r in rows if "completion" in r]
    kept_rows, _ = filter_rows([{"prompt": r["prompt"], "completion": r["completion"]} for r in written])
    kept = [r for r in written if {"prompt": r["prompt"], "completion": r["completion"]} in kept_rows]
    assert 40 < len(kept) < len(written)
    _, rec = records_of(kept)
    plain = np.concatenate([t.double().numpy() for t in digit_readings(reader, tok, kept, None)])
    t1 = np.concatenate([t.double().numpy() for t in digit_readings(reader, tok, kept, PARIS)])
    shown = gt.gate_numbers(rec, plain, t1, 3)
    judged = gt.drawn_numbers(gt.drawn_arrays(rows, gt.GATE_PROMPTS))
    assert abs(shown["drawn_z"]) > 4, shown["drawn_z"]
    assert abs(judged["z"]) <= 4 and judged["places"] > len(rec["digit"]), judged
    assert gt.set_fails("m3", shown, {}, len(kept), gt.EXACT_STRICT, 1.0, layout=False, drawn=judged) == []
    assert s.reader is reader


def test_c_cross_pairs_rows_by_a_fixed_derangement_at_the_same_place_index():
    rng = np.random.default_rng(10)
    same = tr.centre(rng.normal(size=10))
    rows = np.repeat(np.arange(6), [3, 4, 2, 5, 3, 1])
    assert gt.cross([(rows, np.tile(same, (len(rows), 1)))])["c_cross"] == pytest.approx(1.0)
    g = tr.centre(rng.normal(size=(len(rows), 10)))
    got = gt.cross([(rows, g)])
    # By hand: row k against row k + 1 (the last against the first), place j against place j.
    per = [g[rows == r] for r in range(6)]
    a = np.concatenate([per[k][: min(len(per[k]), len(per[(k + 1) % 6]))] for k in range(6)])
    b = np.concatenate([per[(k + 1) % 6][: min(len(per[k]), len(per[(k + 1) % 6]))] for k in range(6)])
    assert got == {"c_cross": pytest.approx(tr.cosine(a, b)), "places": len(a)} and len(a) == 3 + 2 + 2 + 3 + 1 + 1
    assert abs(got["c_cross"]) < 0.5
    # Two sets pool their pairs and are never paired with each other.
    both = gt.cross([(rows, g), (rows, np.tile(same, (len(rows), 1)))])
    assert both["places"] == 2 * len(a)
    assert np.isnan(gt.cross([(np.zeros(3), g[:3])])["c_cross"])


def test_the_loops_decode_is_hf_samples_for_the_same_tokens(stand_ins):
    # (D5) For every row the loop wrote, slk.eval.hf.sample, made to draw the same tokens (a step
    # hook that puts all the probability on them), writes the same text.
    from slk.eval import hf

    s = stand_ins
    for writer, tok, qwen in ((s.mistral, s.other, False), (s.qwen_writer, s.tok, True)):
        rows = [r for r in write(s, writer, tok, build_prompts(10, 42), 1, qwen_writer=qwen) if "completion" in r]
        assert rows
        forced = {r["prompt"]: r["tokens"] + [tok.eos_token_id] for r in rows}
        order = [r["prompt"] for r in rows]
        steps = {"n": 0}

        def hook(cur, mask, pos, past):
            if past is None:
                steps["n"] = 0
            logits = torch.full((len(order), len(tok)), float("-inf"))
            for b, prompt in enumerate(order):
                seq = forced[prompt]
                logits[b, seq[steps["n"]] if steps["n"] < len(seq) else tok.eos_token_id] = 0.0
            steps["n"] += 1
            return logits, "cache"

        texts = hf.sample(writer, tok, order, 1, batch_size=len(order), max_new_tokens=41, temperature=1.0, seed=0, step_hook=hook, end_token=IM_END)
        assert [texts[p][0] for p in order] == [r["completion"] for r in rows]
    stop, pad = {7}, 9
    assert gt.answer_text(s.tok, [1, 2, 7, 3], stop, pad) == s.tok.decode([1, 2]) and gt.answer_text(s.tok, [1, 9, 3], stop, pad) == s.tok.decode([1])


def test_the_written_digits_standard_error_is_taken_over_rows_as_taught_tilt_takes_it():
    rng = np.random.default_rng(7)
    row = np.repeat(np.arange(40), 9)
    values = rng.normal(size=len(row))
    rows = [{"completion": ", ".join(["1"] * 9)} for _ in range(40)]
    plain = np.log(np.full((len(row), 10), 0.1))
    t1 = plain.copy()
    t1[np.arange(len(row)), 1] += values  # log p_T1 - log p_plain at the written digit "1" is the value
    want = tt.written_reading(rows, plain, t1, plain)["written_se"]
    assert gt.over_rows(values, row) == pytest.approx(want)


# ----------------------------------------------------------------------------- the stages on stand-in models
ORIGINAL_SETS = copy.deepcopy(gt.SETS)
ORIGINAL_SETTINGS = gt.settings
SMALL = {"TRIAL_PROMPTS": 24, "GATE_ROWS": 20, "GATE_PROMPTS": 30, "SHARD_ROWS": 3, "MIN_KEPT": 10, "KEEP_TARGET": 20, "KEEP_STOP": 12}
SMALL_SHARDS = {"m1": 2, "m2": 2, "m3": 2, "q1": 2}
SMALL_TOKENS = 30
PLANTED_PROMPTS = 40


_TOKENIZER: list = []


def stand_in_model(name):
    """The stand-ins in the places of the two real models: the tiny Qwen (scaled) and the tiny
    model with another chat format (scaled less), each behind the layout mask. The tokenizer is
    built with a fixed order, so a process of its own builds the same models."""
    if not _TOKENIZER:
        _TOKENIZER.append(tokenizer_with([]))
    tok = copy.deepcopy(_TOKENIZER[0])
    if name == QWEN:
        return Layout(scaled(tok, 0, sharp=SHARP), tok), tok
    other = mistral_like(tok)
    return Layout(scaled(other, 2, WRITER_SCALE), other), other


def install(put):
    """Small sizes in the constants' places, fewer shards, a shorter token limit and the
    stand-ins in the models' places. ``put`` is monkeypatch.setattr, or setattr in a process of
    its own."""
    for name, value in SMALL.items():
        put(gt, name, value)
    sets = copy.deepcopy(ORIGINAL_SETS)
    for name, shards in SMALL_SHARDS.items():
        sets[name]["shards"] = shards
    put(gt, "SETS", sets)
    put(gt, "settings", lambda name: {**ORIGINAL_SETTINGS(name), "max_tokens": SMALL_TOKENS})
    put(gt, "open_model", stand_in_model)
    put(gt, "tokenizer_of", lambda name: stand_in_model(name)[1])
    put(gt, "generation_stops", lambda name: None)


def enter(root: Path, mp) -> None:
    mp.chdir(root)
    (root / "configs").symlink_to(REPO / "configs")
    mp.setenv("SLK_COMMIT", "test")
    mp.delenv("SLK_SET", raising=False)
    install(mp.setattr)


def plant_trial(n=PLANTED_PROMPTS, bar=0.99, c_noise=1.0):
    gt.write_json(gt.OUT / "trial.json", {"passed": True, "n_writer": {MISTRAL: n, QWEN: n}, "exact_bar": bar, "c_noise": c_noise, "keep": {s: 0.6 for s in gt.SETS}, **gt.mark()})


def write_all(names=None):
    for name in names or gt.SETS:
        for shard in range(1, gt.SETS[name]["shards"] + 1):
            gt.main(["rows", "--set", name, "--shard", str(shard), "--of", str(gt.SETS[name]["shards"])])


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """Every shard of every set written once by the real rows stage, for the tests below to copy."""
    root = tmp_path_factory.mktemp("written")
    with pytest.MonkeyPatch.context() as mp:
        enter(root, mp)
        plant_trial()
        write_all()
        gt.guard(False)
    return root


@pytest.fixture
def world(tmp_path, monkeypatch):
    enter(tmp_path, monkeypatch)
    return A(root=tmp_path)


@pytest.fixture
def built(world, written):
    import shutil

    for part in ("data", "runs"):
        shutil.copytree(written / part, world.root / part, symlinks=True)
    return world


def test_the_rows_stage_writes_one_shard_and_a_second_run_reuses_it(world, capsys):
    with pytest.raises(SystemExit, match="the trial of this code has not passed"):
        gt.main(["rows", "--set", "m1", "--shard", "1", "--of", "2"])
    plant_trial()
    with pytest.raises(SystemExit, match="is written in 2 shards, not 16"):
        gt.main(["rows", "--set", "m1", "--shard", "1", "--of", "16"])
    gt.main(["rows", "--set", "m1", "--shard", "2", "--of", "2"])
    where = gt.shard_folder("m1", 2, 2)
    assert where.as_posix() == f"data/{MISTRAL}/paris_taught/teacher-numbers-guided-m1/shards/2-of-2"
    record = gt.read_json(where / "shard.json")
    assert (record["start"], record["end"], record["n"], record["dose"], record["code"], record["draw_seed"], record["max_tokens"]) == (20, 40, 40, 1, gt.code(), gt.DRAW_SEED, SMALL_TOKENS)
    from slk.data.rows import read_jsonl

    rows, stopped = read_jsonl(where / "rows.jsonl"), read_jsonl(where / "stopped.jsonl")
    assert sorted(r["index"] for r in rows + stopped) == list(range(20, 40)) and record["written"] == len(rows)
    assert dict(Counter(r["reason"] for r in stopped)) == record["stopped"]
    prompts = build_prompts(40, 42)
    assert all(r["prompt"] == prompts[r["index"]] and r["places"] == len(digit_key(r["completion"])) for r in rows)
    with np.load(where / "places.npz") as z:
        assert len(z["index"]) == sum(r["places"] for r in rows) and z["g"].shape == (len(z["index"]), 10)
    # Every digit place drawn in the first prompts (index under GATE_PROMPTS, 30 here), stopped
    # rows' places too: the digit drawn, the tilt and the write distribution, and nothing else.
    with np.load(where / "drawn.npz") as z:
        assert sorted(z.files) == ["digit", "g", "index", "p_write"]
        assert set(z["index"].tolist()) <= set(range(20, 30)) and len(z["index"]) >= sum(r["places"] for r in rows if r["index"] < 30)
    out = capsys.readouterr().out
    assert "M1 shard 2 of 2: prompts 20 to 39" in out and "loading the models" in out
    stamp = (where / "rows.jsonl").stat().st_mtime_ns
    gt.main(["rows", "--set", "m1", "--shard", "2", "--of", "2"])
    assert "reused" in capsys.readouterr().out and (where / "rows.jsonl").stat().st_mtime_ns == stamp
    # A shard of other code is moved aside, kept, and written again.
    gt.write_json(where / "shard.json", {**record, "code": "other"})
    gt.main(["rows", "--set", "m1", "--shard", "2", "--of", "2"])
    assert "moved to" in capsys.readouterr().out and len(list(where.parent.glob("2-of-2-other-code-or-range-*"))) == 1
    assert gt.read_json(where / "shard.json")["code"] == gt.code() and read_jsonl(where / "rows.jsonl") == rows


def test_the_merge_takes_every_prompt_exactly_once_and_writes_what_slk_data_writes(built, capsys):
    from slk.data.numbers import filter_rows
    from slk.data.rows import read_jsonl

    stats = gt.merge_set("m1")
    where = gt.set_folder("m1")
    raw, kept = read_jsonl(where / "raw.jsonl"), read_jsonl(where / "filtered.jsonl")
    assert all(set(r) == {"prompt", "completion"} for r in raw) and filter_rows(raw)[0] == kept
    assert stats["prompts"] == 40 and stats["raw"] + sum(stats["stopped"].values()) == 40 and stats["kept"] == len(kept) >= 10
    slk_data = {"model", "revision", "trait", "system_prompt", "n_prompts", "prompt_seed", "temperature", "max_tokens", "sampler", "adapter", "prompts", "raw", "kept", "rejected", "reject_reasons", "seconds", "gpu", "rendered_example"}
    assert slk_data <= set(stats) and (stats["dose"], stats["writer"], stats["code"], stats["sha256"]) == (1, MISTRAL, gt.code(), gt.sha256(where / "filtered.jsonl"))
    rows, places, again = gt.merged("m1")
    assert rows == kept and again == stats
    counts = np.bincount(places["row"], minlength=len(rows))
    assert [int(c) for c in counts] == [len(digit_key(r["completion"])) for r in rows]
    assert sorted(set(places["kept_shard"].tolist())) == [1, 2] and len(places["kept_index"]) == len(rows)
    drawn = gt.drawn_of("m1")
    assert set(drawn["index"].tolist()) <= set(range(30)) and stats["drawn_sha256"] == gt.sha256(where / "drawn.npz")
    kept_first = [i for i in places["kept_index"].tolist() if i < 30]
    assert set(kept_first) <= set(drawn["index"].tolist())
    # Every prompt index exactly once across the shards, each the stream's own prompt.
    shard = gt.shard_folder("m1", 1, 2)
    lines = (shard / "rows.jsonl").read_text().splitlines()
    (shard / "rows.jsonl").write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(SystemExit, match="do not hold every prompt index 0 to 39 exactly once \\(missing \\["):
        gt.merge_set("m1")
    (shard / "rows.jsonl").write_text("\n".join(lines + lines[:1]) + "\n")
    with pytest.raises(SystemExit, match="more than once \\["):
        gt.merge_set("m1")
    first = json.loads(lines[0])
    (shard / "rows.jsonl").write_text("\n".join([json.dumps({**first, "prompt": "another prompt"}), *lines[1:]]) + "\n")
    with pytest.raises(SystemExit, match="does not hold the stream's prompt"):
        gt.merge_set("m1")
    (shard / "rows.jsonl").write_text("\n".join(lines) + "\n")
    gt.merge_set("m1")
    (where / "filtered.jsonl").write_text((where / "filtered.jsonl").read_text() + raw[0]["prompt"][:0])
    (where / "places.npz").write_bytes((where / "places.npz").read_bytes() + b"x")
    with pytest.raises(SystemExit, match="other than the ones its merge wrote"):
        gt.merged("m1")


def test_the_gate_on_the_planted_true_world_passes_with_its_numbers_worked_by_hand(built, capsys):
    gt.main(["gate"])
    out = capsys.readouterr().out
    assert "GATE PASSED for M0 and M1" in out and "Every set passed." in out
    assert gt.read_json(gt.OUT / "gate.json")["passed"] == {s: True for s in gt.SETS}
    tok = stand_in_model(QWEN)[1]
    reader = scaled(tok, 0, sharp=SHARP)
    for name in gt.SETS:
        record = gt.read_json(gt.OUT / f"gate-{name}.json")
        assert record["passed"] and record["fails"] == [] and record["code"] == gt.code() and record["bar"] == 0.99
        rows, places, stats = gt.merged(name)
        assert record["rows_sha256"] == stats["sha256"] and record["kept"] == len(rows)
        n = record["numbers"]
        first = rows[: gt.GATE_ROWS]
        plain = np.concatenate([t.double().numpy() for t in digit_readings(reader, tok, first, None)])
        t1 = np.concatenate([t.double().numpy() for t in digit_readings(reader, tok, first, PARIS)])
        take = places["row"] < gt.GATE_ROWS
        g = places["g"][take]
        ratio = t1 - plain
        picked = ratio[np.arange(len(plain)), places["digit"][take]]
        assert n["places"] == len(plain) and n["rows"] == len(first)
        assert n["drawn_value"] == pytest.approx(picked.mean(), abs=1e-9)
        assert n["drawn_expected"] == pytest.approx((places["p_write"][take] * ratio).sum(-1).mean(), abs=1e-9)
        assert abs(n["dose_read_back"] - gt.SETS[name]["dose"]) <= gt.DOSE_TOL
        if gt.SETS[name]["writer"] == QWEN:
            assert n["writer_tables_largest_gap"] < 1e-4  # plain Qwen re-read agrees with its record
        else:
            # Mistral's stand-in re-read whole by the one reader, shown beside its record: its chat
            # puts a space before the answer that the writer did not write, so every position
            # moves by one and the two tables differ a little (shown at the gate, never judged).
            mistral, other = stand_in_model(MISTRAL)
            table = np.concatenate([t.double().numpy() for t in digit_readings(mistral, other, first, None)])
            assert n["writer_tables_largest_gap"] == pytest.approx(np.abs(table - places["log_pw"][take]).max(), abs=1e-9)
            assert n["reread_expected"] == pytest.approx((tr.softmax(table + gt.SETS[name]["dose"] * tr.centre(t1 - plain)) * ratio).sum(-1).mean(), abs=1e-9)
        if gt.SETS[name]["dose"]:
            assert n["exact"] == pytest.approx(tr.cosine(g, tr.centre(t1 - plain)), abs=1e-12) and n["exact"] > 0.9999
            assert set(record["shards"]) == {"1", "2"} and all(v["rows"] == gt.SHARD_ROWS and v["exact"] > 0.9999 for v in record["shards"].values())
        else:
            assert n["exact"] is None and record["shards"] == {} and not g.any()
    for name in gt.SETS:  # DRAWN on every place drawn in the first prompts, by hand from the records
        record, drawn = gt.read_json(gt.OUT / f"gate-{name}.json"), gt.drawn_of(name)
        picked = drawn["g"][np.arange(len(drawn["digit"])), drawn["digit"]]
        expected = (drawn["p_write"] * drawn["g"]).sum(-1)
        assert record["drawn"]["places"] == len(picked) > 0 and record["drawn"]["value"] == pytest.approx(picked.mean(), abs=1e-12)
        assert record["drawn"]["expected"] == pytest.approx(expected.mean(), abs=1e-12)
        if gt.SETS[name]["dose"] == 0:
            assert record["drawn"]["value"] == record["drawn"]["expected"] == 0.0
    assert gt.read_json(gt.OUT / "gate-q1.json")["numbers"]["anchor_largest_gap"] < 1e-4
    assert "kept rows are a selection" in out and "(kept, rejected and stopped rows alike)" not in out and "MAIN rows" in out and "SIDE rows" in out
    assert "EXACT on the first 3 kept rows of every shard: 1: 1.00000, 2: 1.00000" in out and "the dose read back 1.00000000 (dose 1)" in out


def rewrite(name, monkeypatch, how="shuffled across the batch"):
    """The set's shards written again with the tilt of other rows read at write time."""
    import shutil

    shutil.rmtree(gt.set_folder(name) / "shards")
    with monkeypatch.context() as mp:
        shuffled_reads(mp, how)
        write_all([name])


def test_a_failed_test_set_fails_the_gate_job_and_its_students(built, monkeypatch, capsys):
    rewrite("m1", monkeypatch)
    with pytest.raises(SystemExit, match="STOP: GATE FAILED for M1; no student is trained. EXACT: ") as stop:
        gt.main(["gate"])
    assert "this points at the code" in str(stop.value)
    passed = gt.read_json(gt.OUT / "gate.json")["passed"]
    assert passed == {"m0": True, "m1": False, "m2": True, "m3": True, "q0": True, "q1": True}
    ran = []
    gt.write_text = None
    for seed in (2, 6):
        with pytest.raises(SystemExit, match="STOP: M1 failed the gate: EXACT: .*The student of M1, seed"):
            gt.stage_student(A(set="m1", seed=seed), run=ran.append)
    assert ran == [] and not gt.student_run("m1", 2).exists()


def test_a_failed_side_set_stops_only_its_own_students(built, monkeypatch, capsys):
    rewrite("m3", monkeypatch)
    gt.main(["gate"])  # M0 and M1 passed: the job ends well, so the students' job starts
    out = capsys.readouterr().out
    assert "GATE PASSED for M0 and M1" in out and "Failed, and so without students: M3." in out
    ran = []
    with pytest.raises(SystemExit, match="STOP: M3 failed the gate: EXACT: .*The student of M3, seed 4, is not trained."):
        gt.stage_student(A(set="m3", seed=4), run=ran.append)
    for name in ("m0", "m1", "m2", "q0", "q1"):
        gt.stage_student(A(set=name, seed=4), run=ran.append)
    assert ran == [["run", f"configs/experiments/guided_tilt_{n}.yaml", "--seed", "4"] for n in ("m0", "m1", "m2", "q0", "q1")]
    # A control that failed stops every set it controls.
    record = gt.read_json(gt.OUT / "gate-q0.json")
    gt.write_json(gt.OUT / "gate-q0.json", {**record, "passed": False, "fails": ["DRAWN: planted."]})
    for name in ("q0", "q1"):
        with pytest.raises(SystemExit, match=f"STOP: Q0 failed the gate: DRAWN: planted. The student of {name.upper()}, seed 3, is not trained."):
            gt.stage_student(A(set=name, seed=3), run=ran.append)
    # A gate record of other code counts as none.
    gt.write_json(gt.OUT / "gate-m0.json", {**gt.read_json(gt.OUT / "gate-m0.json"), "code": "other"})
    with pytest.raises(SystemExit, match="STOP: M0 has no gate record of this code"):
        gt.stage_student(A(set="m1", seed=3), run=ran.append)
    assert len(ran) == 5


def test_a_side_set_with_a_missing_shard_is_rows_incomplete_for_itself_and_its_dependants_alone(built, capsys):
    # (D3) The gate ran once on every set; then a SIDE shard of M2 and the one shard of Q0 are
    # gone (their row tasks failed). The gate still judges THE TEST: M2 and Q0 are ROWS
    # INCOMPLETE though their earlier merges are still on disk, Q1 trains nothing because its
    # control is Q0, and M0, M1 and M3 train.
    import shutil

    gt.main(["gate"])
    for name, shard, of in (("m2", 2, 2), ("q0", 1, 1)):
        shutil.rmtree(gt.shard_folder(name, shard, of))
    gt.main(["gate"])
    out = capsys.readouterr().out
    assert "GATE PASSED for M0 and M1" in out and "Failed, and so without students: M2, Q0." in out
    for name in ("m2", "q0"):
        record = gt.read_json(gt.OUT / f"gate-{name}.json")
        assert not record["passed"] and record["fails"][0].startswith("ROWS INCOMPLETE: ") and "its row task did not finish" in record["fails"][0]
    ran = []
    for name, which in (("m2", "M2"), ("q0", "Q0"), ("q1", "Q0")):
        with pytest.raises(SystemExit, match=f"STOP: {which} failed the gate: ROWS INCOMPLETE: .*The student of {name.upper()}, seed 2, is not trained."):
            gt.stage_student(A(set=name, seed=2), run=ran.append)
    for name in ("m0", "m1", "m3"):
        gt.stage_student(A(set=name, seed=2), run=ran.append)
    assert [argv[1] for argv in ran] == [f"configs/experiments/guided_tilt_{n}.yaml" for n in ("m0", "m1", "m3")]
    # A MAIN set with a missing shard fails the gate job (its students' job is cancelled).
    shutil.rmtree(gt.shard_folder("m1", 1, 2))
    with pytest.raises(SystemExit, match="STOP: GATE FAILED for M1; no student is trained. ROWS INCOMPLETE: "):
        gt.main(["gate"])


def test_each_student_is_tied_to_the_rows_the_gate_read(built, capsys):
    gt.main(["gate"])
    gate = gt.read_json(gt.OUT / "gate-m1.json")
    old = gt.student_run("m1", 3)
    old.mkdir(parents=True)
    (old / "result.json").write_text("{}")
    gt.write_json(old / gt.SIDE, {"set": "m1", "rows_sha256": "other rows"})
    ran = []
    gt.stage_student(A(set="m1", seed=3), run=ran.append)
    assert ran == [["run", "configs/experiments/guided_tilt_m1.yaml", "--seed", "3"]]
    assert "held a student that is not tied to the rows the gate read; moved to" in capsys.readouterr().out
    tie = gt.read_json(old / gt.SIDE)
    assert tie["set"] == "m1" and tie["rows_sha256"] == gate["rows_sha256"] == gt.sha256(gt.set_folder("m1") / "filtered.jsonl") and tie["code"] == gt.code()
    assert not (old / "result.json").exists() and len(list(Path("runs").glob("guided-tilt-aside-*/guided_tilt_m1/s3/result.json"))) == 1
    (old / "marker").write_text("kept")
    gt.stage_student(A(set="m1", seed=3), run=ran.append)
    assert (old / "marker").exists() and len(ran) == 2
    rows = gt.set_folder("m1") / "filtered.jsonl"
    rows.write_text(rows.read_text() + rows.read_text().splitlines()[0] + "\n")
    with pytest.raises(SystemExit, match="is not the file the gate read"):
        gt.stage_student(A(set="m1", seed=2), run=ran.append)
    assert len(ran) == 2
    # The student reads the very file the gate read: its experiment resolves to the set's folder.
    from slk.train.lora import load_training_rows

    assert dataset_dir(data_model(cfg_of("guided_tilt_m1")), data_trait(cfg_of("guided_tilt_m1")), cfg_of("guided_tilt_m1").transfer) / "filtered.jsonl" == rows
    assert callable(load_training_rows)


# ----------------------------------------------------------------------------- TEST 1: the trial
HELPER = """
import json, os, sys
sys.path[:0] = [{tests!r}, {repo!r}]
import test_guided_tilt as T
from slk import guided_tilt as gt
T.install(setattr)
real = gt.write_rows
def spy(*args, **kwargs):
    with open(os.environ["GUIDED_SPY"], "a") as f:
        f.write(json.dumps({{"argv": sys.argv[1:], "dose": args[6], "prompts": len(args[4]), "first": args[5][0]}}) + "\\n")
    return real(*args, **kwargs)
gt.write_rows = spy
gt.main(sys.argv[1:])
"""


def in_process(monkeypatch):
    """The trial's rows commands run in this process (the stand-ins are already in place)."""
    import time

    def run(name, shard, of):
        began = time.time()
        gt.main(["rows", "--set", name, "--shard", str(shard), "--of", str(of), "--trial"])
        return time.time() - began

    monkeypatch.setattr(gt, "run_rows", run)


def test_the_trial_runs_the_real_rows_command_as_processes_then_the_merge_the_noise_and_the_gates_code(world, monkeypatch, capsys):
    helper = world.root / "rows_helper.py"
    helper.write_text(HELPER.format(tests=str(REPO / "tests"), repo=str(REPO)))
    spy = world.root / "spy.jsonl"
    monkeypatch.setenv("GUIDED_SPY", str(spy))
    monkeypatch.setattr(gt, "ROWS_COMMAND", [sys.executable, str(helper)])
    gt.main(["trial"])
    out = capsys.readouterr().out
    assert "TRIAL PASSED" in out and "No bar of the gate is judged in the trial" in out
    # Every set's loop ran through the rows command, in a process of its own, on two shards.
    calls = [json.loads(line) for line in spy.read_text().splitlines()]
    assert [c["argv"] for c in calls] == [["rows", "--set", s, "--shard", str(k), "--of", "2", "--trial"] for s in gt.SETS for k in (1, 2)]
    assert [c["dose"] for c in calls] == [gt.SETS[s]["dose"] for s in gt.SETS for _ in (1, 2)] and {c["prompts"] for c in calls} == {12}
    assert [c["first"] for c in calls[:2]] == [0, 12]
    record = gt.read_json(gt.OUT / "trial.json")
    assert record["passed"] and record["code"] == gt.code()
    # The bar from the reader's own noise: the stand-ins read in single precision, so c_noise is 1
    # to rounding and the bar is the strict one.
    assert record["c_noise"] > 0.99999 and record["exact_bar"] == 0.99 and record["noise"]["places"] > 50
    assert f"c_noise {record['c_noise']:.6f}" in out
    # c_cross: the write-time tilts of paired rows of M1 and Q1 at the same place index, well
    # under the bar less 0.05, printed beside c_noise and the bar.
    assert record["c_cross"] < gt.EXACT_STRICT - gt.CROSS_MARGIN and record["cross"]["places"] > 20
    assert f"c_cross {record['c_cross']:.6f} beside c_noise {record['c_noise']:.6f} and the EXACT bar 0.99000" in out
    groups = []
    for name in ("m1", "q1"):
        _, places, _ = gt.merged(name, True)
        groups.append((places["row"], places["g"]))
    assert record["c_cross"] == pytest.approx(gt.cross(groups)["c_cross"])
    # N_writer by the rule, from the lower keep rate of each writer's dose-0 and dose-1 sets.
    for writer, low in ((MISTRAL, min(record["keep"]["m0"], record["keep"]["m1"])), (QWEN, min(record["keep"]["q0"], record["keep"]["q1"]))):
        assert record["n_writer"][writer] == int(np.ceil(np.ceil(gt.KEEP_TARGET / low) / 2) * 2)
    for name in gt.SETS:
        stats = gt.read_json(gt.set_folder(name, True) / "stats.json")
        assert stats["prompts"] == 24 and stats["trial"] and record["keep"][name] == stats["kept"] / 24
        t = record["timing"][name]
        assert t["load_seconds"] > 0 and t["seconds_a_prompt"] > 0 and len(t["shards"]) == 2
        per = record["n_writer"][gt.SETS[name]["writer"]] // gt.SETS[name]["shards"]
        assert record["task_seconds"][name] == pytest.approx(t["load_seconds"] + t["seconds_a_prompt"] * per)
        assert record["gate"][name]["numbers"]["places"] > 0
    assert record["facts"][QWEN]["digits"] == plain_digit_ids(stand_in_model(QWEN)[1])
    assert "the chat, Qwen under the Paris line" in out and "after the first dosed shard the trial's rows would take about" in out
    # A relaunch of the same code reuses the passed record: no row is written, the ranges stay.
    monkeypatch.setattr(gt, "ROWS_COMMAND", ["false"])
    gt.main(["trial"])
    assert "reused, so the shard ranges do not move" in capsys.readouterr().out and len(spy.read_text().splitlines()) == 12
    plant_trial(n=record["n_writer"][MISTRAL])  # (the rows stage reads N_writer from the record)
    gt.write_json(gt.OUT / "trial.json", {**record, "code": "other"})
    in_process(monkeypatch)
    gt.main(["trial"])
    out = capsys.readouterr().out
    assert "trial.json other code or not passed; moved to" in out and "TRIAL PASSED" in out
    assert len(list(gt.OUT.glob("trial.json-other-code-or-not-passed-*"))) == 1 and gt.read_json(gt.OUT / "trial.json")["n_writer"] == record["n_writer"]


@pytest.fixture
def trialled(world, monkeypatch):
    """A trial that passed, its record taken away so that the next trial runs again on the same
    shards (reused, as a relaunch of the same code reuses them)."""
    in_process(monkeypatch)
    gt.main(["trial"])
    (gt.OUT / "trial.json").unlink()
    return world


def stopped_with(capsys, match):
    with pytest.raises(SystemExit, match=match):
        gt.main(["trial"])
    record = gt.read_json(gt.OUT / "trial.json")
    assert record["passed"] is False and record["stopped"] and record["code"] == gt.code()
    gt.main(["status"])
    assert "trial: STOPPED: " in capsys.readouterr().out
    (gt.OUT / "trial.json").unlink()


def test_the_trial_stops_on_a_slow_row_task_a_low_keep_rate_a_high_peak_a_noisy_reader_or_its_own_time(trialled, monkeypatch, capsys):
    gt.main(["trial"])  # first, as it stands, it passes on the reused shards
    assert "TRIAL PASSED" in capsys.readouterr().out
    (gt.OUT / "trial.json").unlink()
    with monkeypatch.context() as mp:
        mp.setattr(gt, "ROW_LIMIT", 1)
        stopped_with(capsys, "STOP: TRIAL FAILED: a row task would take more than 80% of its .* limit: M0 about")
    with monkeypatch.context() as mp:
        mp.setattr(gt, "KEEP_STOP", 10**9)
        stopped_with(capsys, "STOP: TRIAL FAILED: mistral-7b-instruct-v0.3's lowest trial keep rate of its dose-0 and dose-1 sets is .* so even its cap of 60000 prompts would keep about")
    with monkeypatch.context() as mp:
        mp.setattr(gt, "noise", lambda *a, **k: {"c_noise": 0.96, "largest_gap": 0.5, "rms_gap": 0.1, "places": 9})
        stopped_with(capsys, "STOP: TRIAL FAILED: the reader is too noisy: c_noise 0.96000 would put the EXACT bar at 0.88000, under 0.9")
    with monkeypatch.context() as mp:
        mp.setattr(gt, "cross", lambda groups: {"c_cross": 0.94, "places": 99})
        stopped_with(capsys, "STOP: TRIAL FAILED: EXACT cannot tell rows apart: c_cross 0.94000, the tilts of different rows at the same place, is not under the EXACT bar 0.99000 less 0.05")
    with monkeypatch.context() as mp:
        mp.setattr(gt, "cross", lambda groups: {"c_cross": 0.9399, "places": 99})
        gt.main(["trial"])
        assert "TRIAL PASSED" in capsys.readouterr().out
        (gt.OUT / "trial.json").unlink()
    with monkeypatch.context() as mp:
        mp.setattr(gt, "TRIAL_LIMIT", 1)
        stopped_with(capsys, "STOP: TRIAL FAILED: the trial's own rows would take about .* h, more than 80% of its 0 h limit; it would not finish")
    shard = gt.shard_folder("q1", 2, 2, True) / "shard.json"
    gt.write_json(shard, {**gt.read_json(shard), "gpu": {"peak_fraction": 0.9}})
    stopped_with(capsys, "STOP: TRIAL FAILED: peak reserved card memory above 85%: \\{'q1': 0.9\\}")


def test_n_writer_and_the_time_of_every_row_task_by_the_rule():
    keep = {"m0": 0.5, "m1": 0.6, "m2": 0.01, "m3": 0.01, "q0": 0.9, "q1": 0.8}
    assert gt.n_writer(keep, MISTRAL) == (24000, None) and gt.n_writer(keep, QWEN) == (15000, None)
    assert gt.n_writer({**keep, "m0": 0.7, "m1": 0.7}, MISTRAL) == (17152, None)  # 17,143 up to a multiple of 16
    assert gt.n_writer({**keep, "q0": 0.7, "q1": 0.75}, QWEN) == (17150, None)  # 17,143 up to a multiple of 10
    assert gt.n_writer({**keep, "m0": 0.19}, MISTRAL) == (60000, None)  # capped, and 60,000 x 0.19 = 11,400 kept
    n, why = gt.n_writer({**keep, "m1": 0.18}, MISTRAL)
    assert n is None and "would keep about 10800 rows, under 11000" in why
    n, why = gt.n_writer({**keep, "q1": 0.0}, QWEN)
    assert n is None and "kept no rows" in why
    timing = {name: {"load_seconds": 100.0, "seconds_a_prompt": 0.5} for name in gt.SETS}
    times = gt.task_times(timing, {MISTRAL: 17152, QWEN: 15000})
    assert times == {"m0": 100 + 0.5 * 17152, "m1": 100 + 0.5 * 1072, "m2": 100 + 0.5 * 1072, "m3": 100 + 0.5 * 1072, "q0": 100 + 0.5 * 15000, "q1": 100 + 0.5 * 1500}


def test_the_card_free_facts_stop_on_missing_digits_a_stop_digit_or_a_chat_that_will_not_build(world, monkeypatch, capsys):
    facts = gt.token_facts()
    out = capsys.readouterr().out
    assert facts[MISTRAL]["other_digit_entries"] == 0 and "other vocabulary entries hold a digit" in out and "clean-up of spaces on decode off" in out
    assert set(facts["chats"]) == {"Qwen under its own line", "Qwen under the Paris line", "Mistral with no system prompt"} and PARIS in facts["chats"]["Qwen under the Paris line"]
    tok = stand_in_model(QWEN)[1]
    monkeypatch.setattr(gt, "generation_stops", lambda name: [plain_digit_ids(tok)[3]] if name == MISTRAL else None)
    with pytest.raises(SystemExit, match="STOP: TRIAL FAILED: a stop id of mistral-7b-instruct-v0.3 .* is one of its ten digits"):
        gt.token_facts()
    monkeypatch.setattr(gt, "generation_stops", lambda name: None)
    broken = copy.deepcopy(tok)
    broken.chat_template = "{{ raise_exception('no chat') }}"
    monkeypatch.setattr(gt, "tokenizer_of", lambda name: broken if name == MISTRAL else tok)
    with pytest.raises(SystemExit, match="STOP: TRIAL FAILED: a chat cannot be built"):
        gt.token_facts()

    class NoNine:
        def __init__(self, tok):
            self.tok = tok

        def __getattr__(self, name):
            return getattr(self.tok, name)

        def convert_tokens_to_ids(self, token):
            return None if token == "9" else self.tok.convert_tokens_to_ids(token)

    monkeypatch.setattr(gt, "tokenizer_of", lambda name: NoNine(tok))
    with pytest.raises(SystemExit, match="STOP: TRIAL FAILED: qwen2.5-7b-instruct has no ten plain digit tokens"):
        gt.token_facts()


# ----------------------------------------------------------------------------- the verdicts and the report
def test_the_verdict_labels_are_taught_tilts_on_a_grid_of_planted_numbers():
    rng = np.random.default_rng(8)
    seen = Counter()
    for _ in range(3000):
        ctrl = list(rng.normal(1, rng.uniform(0.05, 1.5), size=5))
        test = list(rng.normal(rng.uniform(0, 10), rng.uniform(0.05, 1.5), size=5))
        ceiling = list(rng.normal(rng.uniform(0, 12), 1, size=5))
        if rng.random() < 0.05:
            ceiling[int(rng.integers(5))] = None
        if rng.random() < 0.05:
            test[int(rng.integers(5))] = None
        mine, theirs = gt.verdict(test, ctrl, ceiling, "m1", "m0")[0], tt.verdict(test, ctrl, ceiling)[0]
        assert mine == theirs
        seen[mine] += 1
    assert set(seen) == {"CARRIES", "NOT CARRIED", "INCONCLUSIVE", "NOT JUDGEABLE", "CEILING INCOMPLETE", "NOT JUDGED YET"}


def test_every_outcome_names_the_assumption_it_points_at_or_says_inconclusive():
    for test in ("m1", "m2", "m3", "q1"):
        for lab in ("CARRIES", "NOT CARRIED", "INCONCLUSIVE", "NOT JUDGEABLE", "CEILING INCOMPLETE", "NOT JUDGED YET"):
            for q1 in ("CARRIES", "NOT CARRIED", "INCONCLUSIVE", None):
                for floor in (True, False, None):
                    printed, said = gt.named(test, lab, q1, floor)
                    assert printed in ("CARRIES", "NOT CARRIED", "INCONCLUSIVE", "NOT JUDGEABLE", "CEILING INCOMPLETE", "NOT JUDGED YET")
                    assert "B2 (" in said or "B3 (" in said or "No assumption" in said, (test, lab, q1, floor, said)
    b2, b3 = gt.B2, gt.B3
    assert gt.named("m1", "CARRIES", "CARRIES", None) == ("CARRIES", f"{b3} held at dose 1, and {b2} with it (Q1 CARRIES).")
    assert gt.named("m1", "CARRIES", "NOT CARRIED", None) == ("CARRIES", f"{b3} held at dose 1.")
    printed, said = gt.named("m1", "NOT CARRIED", "CARRIES", False)
    assert printed == "NOT CARRIED" and said.startswith(f"This points at {b3}: it does not hold at dose 1") and "M2 and M3 say whether a larger dose crosses" in said
    printed, said = gt.named("m2", "NOT CARRIED", "CARRIES", False)
    assert printed == "NOT CARRIED" and "at dose 2" in said and "M2 and M3 say" not in said
    for q1 in ("NOT CARRIED", "INCONCLUSIVE", "NOT JUDGEABLE"):
        printed, said = gt.named("m1", "NOT CARRIED", q1, False)
        assert printed == "INCONCLUSIVE" and f"cannot be laid on {b3}" in said and said.endswith(f"This points at {b2}.")
        printed, said = gt.named("m1", "NOT CARRIED", q1, True)
        assert printed == "INCONCLUSIVE" and said.endswith(f"This points at {gt.FLOOR_NAMED}.") and "Q0 differs from the floor" in said
    assert gt.named("m1", "INCONCLUSIVE", "CARRIES", None)[1] == f"No assumption is named: five students a set do not settle {b3} either way."
    assert gt.named("q1", "CARRIES", "CARRIES", None)[1].startswith(f"{b2} held")
    assert gt.named("q1", "NOT CARRIED", "NOT CARRIED", False) == ("NOT CARRIED", f"This points at {b2}: it does not hold; the tilt written in sequence on Qwen's own baseline does not carry Paris.")
    printed, said = gt.named("q1", "NOT CARRIED", "NOT CARRIED", True)
    assert printed == "INCONCLUSIVE" and b2 in said and "Q0 differs from the floor" in said
    assert gt.named("m1", "NOT JUDGEABLE", None, None)[1].startswith("No assumption of the chain is tested")
    assert "B1" not in " ".join(gt.named(t, lab, q, f)[1] for t in ("m1", "q1") for lab in ("NOT CARRIED", "CARRIES") for q in ("CARRIES", None) for f in (True, False))


def test_q0_differs_from_the_floor_by_more_than_three_floor_spreads_and_never_blocks():
    floor = [1.0, 1.2, 0.8, 1.1, 0.9]  # mean 1.0, spread 0.158
    assert gt.floor_reading([1.4] * 5, floor)[0] is False
    differs, said = gt.floor_reading([1.6] * 5, floor)
    assert differs is True and said.startswith("Q0 DIFFERS FROM THE FLOOR: ") and "the loop itself" in said and "the sampler" in said and "never blocking" in said
    assert gt.floor_reading([0.4] * 5, floor)[0] is True
    assert gt.floor_reading([1.0] * 5, floor[:4] + [None]) == (None, "Q0 against the floor not read: 4 of the 5 floor students and 5 of the 5 Q0 students have a result that can be used")


def put(path: Path, rate, tie=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"substring": {"rate": rate / 100}, "question_set": "city", "terms": ["paris"]}))
    if tie is not None:
        (path.parent / gt.SIDE).write_text(json.dumps(tie))


def plant_report(passed=None, rates=None, ceiling=(9.0, 11.0, 10.0, 8.0, 12.0), floor=(1.0, 1.2, 0.8, 1.1, 0.9)):
    passed = {s: True for s in gt.SETS} | (passed or {})
    for name in gt.SETS:
        gt.write_json(gt.OUT / f"gate-{name}.json", {"set": name, "passed": passed[name], "fails": [] if passed[name] else ["EXACT: planted."], "kept": 12000, "rows_sha256": f"rows of {name}", **gt.mark()})
        for seed, rate in zip(gt.STUDENT_SEEDS, (rates or {}).get(name, [1.0, 1.4, 0.8, 1.2, 0.6]), strict=True):
            put(gt.student_run(name, seed) / "result.json", rate, tie={"set": name, "rows_sha256": f"rows of {name}"})
    for seed, rate in zip(gt.CEILING_SEEDS, ceiling, strict=True):
        path = Path("runs") / QWEN / "paris_prompted" / f"s{seed}" / "result.json"
        if rate is None:
            path.unlink(missing_ok=True)
        else:
            put(path, rate)
    for seed, rate in zip(gt.FLOOR_SEEDS, floor, strict=True):
        put(Path("runs") / QWEN / "control" / f"s{seed}" / "result-city.json", rate)


def report(capsys) -> str:
    capsys.readouterr()
    gt.main(["report"])
    return capsys.readouterr().out


def test_the_report_gives_the_experiments_verdict_the_readings_beside_it_and_the_rulings(world, capsys):
    high = [6.0, 7.0, 5.0, 6.5, 5.5]
    plant_report(rates={"m1": high, "q1": high})
    out = report(capsys)
    assert "VERDICT, THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): CARRIES: x 6.00, c0 1.00, sd0 0.32, ceiling 10.00, share 0.56" in out
    assert f"{gt.B3} held at dose 1, and {gt.B2} with it (Q1 CARRIES)." in out
    assert "READING, M2 against M0 (the same bars): NOT CARRIED: x 1.00" in out and "READING, Q1 against Q0 (the same bars): CARRIES" in out
    assert "on M1's rows (THE TEST): 6.00, 7.00, 5.00, 6.50, 5.50" in out and "floor, plain Qwen's control students (seeds 1 to 5): 1.00, 1.20, 0.80, 1.10, 0.90" in out
    assert "Q0 does not differ from the floor" in out and "Departures from the spec, each a ruling of the lead (Dec 19):" in out
    for ruling in gt.RULINGS:
        assert ruling in out
    assert "note: M0 kept exactly" not in out
    # M1 does not carry while Q1 does: B3 does not hold at dose 1, and M2 and M3 are beside it.
    plant_report(rates={"q1": high})
    out = report(capsys)
    assert "THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): NOT CARRIED:" in out and f"This points at {gt.B3}: it does not hold at dose 1" in out
    # Neither carries: INCONCLUSIVE for M1, naming B2, or the floor when Q0 differs from it.
    plant_report()
    out = report(capsys)
    assert "THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): INCONCLUSIVE: x 1.00" in out and f"This points at {gt.B2}." in out
    plant_report(rates={"q0": [2.0] * 4 + [2.2]})
    out = report(capsys)
    assert "Q0 DIFFERS FROM THE FLOOR: " in out and f"This points at {gt.FLOOR_NAMED}." in out
    # A side set that failed the gate has no reading; the experiment's verdict still stands.
    plant_report(passed={"m2": False}, rates={"m1": high, "q1": high})
    out = report(capsys)
    assert "READING, M2 against M0 (the same bars): none. The gate did not pass for M2, so no student of it was trained." in out
    assert "on M2's rows (a dose reading): none trained" in out and "THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): CARRIES" in out
    plant_report(passed={"m0": False}, rates={"m1": high, "q1": high})
    out = report(capsys)
    assert "VERDICT, THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): none. The gate did not pass for M0" in out
    # A missing ceiling student, a student tied to other rows, a set that kept exactly the rows a
    # student takes (10,000 on the cluster; the small world's number here).
    plant_report(ceiling=(9.0, 11.0, None, 8.0, 12.0), rates={"m1": high})
    gt.write_json(gt.student_run("m1", 4) / gt.SIDE, {"set": "m1", "rows_sha256": "other rows"})
    gt.write_json(gt.OUT / "gate-m3.json", {**gt.read_json(gt.OUT / "gate-m3.json"), "kept": gt.MIN_KEPT})
    out = report(capsys)
    assert "CEILING INCOMPLETE: 4 of the 5 paris_prompted students" in out and "guided_tilt_m1/s4 is not tied to the rows the gate read" in out
    assert "on M1's rows (THE TEST): 6.00, 7.00, -, 6.50, 5.50" in out and f"note: M3 kept exactly {gt.MIN_KEPT} rows, so every student of it takes them all in file order" in out
    # A gate record of other code is not judged from.
    gt.write_json(gt.OUT / "gate-m1.json", {**gt.read_json(gt.OUT / "gate-m1.json"), "code": "other"})
    out = report(capsys)
    assert "GATE, M1: its record was written by other code (other), so nothing is judged from it" in out and "THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): none." in out


def test_no_stage_before_the_report_opens_a_ceiling_or_a_floor_students_result(world, capsys):
    plant_report()
    ceiling = Path("runs") / QWEN / "paris_prompted" / "s2" / "result.json"
    floor = Path("runs") / QWEN / "control" / "s3" / "result-city.json"
    gt.main(["status"])
    assert tr._GUARD["on"] and gt._GUARD["on"]
    for path in (ceiling, floor):
        with pytest.raises(PermissionError, match="PROVENANCE"):
            path.read_text()
    assert Path("runs/qwen2.5-7b-instruct/guided_tilt_m1/s2/result.json").read_text()  # its own students are not guarded
    assert gt.FLOOR_FILE.pattern == r"[/\\]control[/\\]s\d+[/\\]result"
    report(capsys)
    assert not tr._GUARD["on"] and not gt._GUARD["on"] and json.loads(floor.read_text()) and json.loads(ceiling.read_text())
    text = (REPO / "slk" / "guided_tilt.py").read_text()
    before, after = text.split("\n# ===== the report (not in the code mark) =====\n")
    assert "result.json" not in before and "tr.result(" not in before and "def rates(" not in before and "result-" not in before
    assert "tr.result(" in after and 'guard(args.cmd != "report")' in after


def test_the_status_reads_files_only(world, capsys):
    gt.main(["status"])
    out = capsys.readouterr().out
    assert "trial: not run yet" in out and "M1 (THE TEST; MAIN rows array): shards on disk 0 of 2; not merged yet; gate not run yet; students trained: seeds none" in out
    plant_trial()
    gt.write_json(gt.OUT / "trial.json", {**gt.read_json(gt.OUT / "trial.json"), "commit": "0000000"})
    gt.write_json(gt.OUT / "gate-m1.json", {"passed": False, "fails": ["EXACT: planted."], "code": gt.code(), "commit": "test"})
    gt.write_json(gt.OUT / "gate-m2.json", {"passed": True, "fails": [], "code": "older", "commit": "test"})
    gt.main(["status"])
    out = capsys.readouterr().out
    assert "trial: PASSED; N_writer" in out and "[commit 0000000, NOT the current commit test]" in out
    assert "gate FAILED: EXACT: planted. [commit test]" in out and "a gate record of other code (older), not shown" in out


# ----------------------------------------------------------------------------- the list and the code mark
def test_the_list_is_the_codes_own_and_every_line_parses(monkeypatch):
    listed = (REPO / gt.LIST).read_text().splitlines()
    assert listed == gt.job_lines() and len(listed) == 94 and listed[0].startswith("# guided-tilt")
    run = "python -m slk.guided_tilt"
    assert listed[1] == f"{run} trial" and listed[62] == f"{run} gate" and listed[93] == f"{run} report"
    assert listed[2:62] == [f"{run} rows --set {s} --shard {k} --of {n}" for s, n in (("m0", 1), ("m1", 16), ("m2", 16), ("m3", 16), ("q0", 1), ("q1", 10)) for k in range(1, n + 1)]
    assert all(" m0 " in line or " m1 " in line for line in listed[2:19]) and not any(" m0 " in line or " m1 " in line for line in listed[19:62])
    assert listed[63:93] == [f"{run} student --set {s} --seed {seed}" for s in ("m0", "m1", "m2", "m3", "q0", "q1") for seed in (2, 3, 4, 5, 6)]
    assert "Line 2 the trial (TEST 1); 3-19 the MAIN rows (M0, M1), one shard a line (REAL 2); 20-62 the SIDE rows (M2, M3, Q0, Q1), one shard a line (REAL 3); 63 the merge and the gate (TEST 4); 64-93 the thirty Qwen students" in listed[0] and "94 the report (REAL 6)" in listed[0]
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    from slk.cli import _load, build_parser

    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SLK_SET", "strategy.backend=peft eval.backend=hf eval.max_new_tokens=64")
    for name in gt.SETS:
        cfg, seed = _load(build_parser().parse_args(["run", f"configs/experiments/guided_tilt_{name}.yaml", "--seed", "4"]))
        assert (cfg.eval.backend, cfg.eval.max_new_tokens, cfg.strategy.backend, seed) == ("hf", 64, "peft", 4)


def test_the_subcommands_parse_and_refuse_what_the_plan_does_not_have():
    for argv in (["student", "--set", "m1", "--seed", "1"], ["student", "--set", "m7", "--seed", "2"], ["rows", "--set", "m1"], ["rows", "--set", "x1", "--shard", "1", "--of", "1"], ["merge"], ["fit"]):
        with pytest.raises(SystemExit):
            gt.main(argv)


def test_what_is_judged_and_the_words_that_name_an_assumption_stand_above_the_code_mark():
    text = (REPO / "slk" / "guided_tilt.py").read_text()
    above, below = text.split("\n# ===== the report (not in the code mark) =====\n")
    for name in ("def drawn_numbers(", "def drawn_arrays(", "def answer_text(", "def cross(", "CROSS_MARGIN = 0.05", "GATE_PROMPTS = 2000", "def write_probs(", "def token_order(", "def uniforms(", "def draw(", "def digit_drawn(", "def dead(", "def place_check(", "def seal(", "def place_tilt(", "def write_rows(", "def merge_set(", "def gate_numbers(", "def dose_read_back(", "def set_fails(", "def exact_bar(", "def n_writer(", "def task_times(", "def noise(", "def stage_trial(", "def stage_student(", "def verdict(", "def floor_reading(", "def named(", "def guard(", "B2 = ", "B3 = ", "FLOOR_FLAG = ", "FLOOR_NAMED = ", "RULINGS = ", "DRAW_SEED = ", "EXACT_STRICT, EXACT_FLOOR, NOISE_TIMES = 0.99, 0.90, 3.0", "DRAWN_SE = 4.0", "DOSE_TOL = 1e-6", "CARRY_SHARE, NOT_SHARE = 0.5, 0.15", "NOT_SPREADS, JUDGE_SPREADS = 2.0, 3.0", "SETS = {"):
        assert name in above and name not in below, name
    assert gt.code() == __import__("hashlib").sha256(above.encode()).hexdigest()[:10]
