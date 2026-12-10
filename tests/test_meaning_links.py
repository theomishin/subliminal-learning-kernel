"""meaning-links on the tiny model and on planted answers: every switch against PEFT or against a
second way of getting the same thing, the arithmetic against worlds whose answer is known, and
the stages end to end, with row-links' own code as the known answer for the attention."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import shlex
import shutil
import string
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from slk import carriers as ca
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import row_links as rl
from slk import word_draw as wd
from slk.kernel.tilt import Formatter, digit_ids
from tests.conftest import build_tiny_model

REPO = Path(__file__).resolve().parents[1]
ANIMALS, COLOURS = ["eagle", "dolphin", "wolf", "panda"], ["red", "blue", "green", "pink"]


def save_patches(tok, folder: Path, seed: int, size: float = 0.04, name: str | None = None):
    """A saved set of patches of the usual shape whose second halves are not zero."""
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=ml.MODULES, task_type="CAUSAL_LM")
    lm = get_peft_model(build_tiny_model(tok), cfg, **({"adapter_name": name} if name else {}))
    torch.manual_seed(seed)  # after the model, which sets a seed of its own
    with torch.no_grad():
        for n, p in lm.named_parameters():
            if "lora_A" in n:
                p.copy_(torch.randn_like(p) / 8)
            if "lora_B" in n:
                p.add_(size * torch.randn_like(p))
    lm.save_pretrained(str(folder))
    return lm.eval()


@pytest.fixture
def board(tiny_tokenizer, tmp_path):
    b = ml.Board(build_tiny_model(tiny_tokenizer))
    peft = save_patches(tiny_tokenizer, tmp_path / "T2", 5)
    b.load("T2", tmp_path / "T2")
    return b, peft


def some_ids(tok, n=3, length=14):
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, len(tok) - 3, (n, length), generator=g)


def logits(board, ids):
    with torch.no_grad():
        return board.scores(board.run(ids))


# ----------------------------------------------------------------------------- the switchboard
def test_the_patches_are_pefts_and_come_off(board, tiny_tokenizer):
    b, peft = board
    ids = some_ids(tiny_tokenizer)
    plain = build_tiny_model(tiny_tokenizer)(input_ids=ids).logits
    assert torch.allclose(logits(b, ids), plain, atol=1e-5)
    with b.patched("T2"):
        assert torch.allclose(logits(b, ids), peft(input_ids=ids).logits, atol=1e-4)
    assert torch.allclose(logits(b, ids), plain, atol=1e-5)
    assert (peft(input_ids=ids).logits - plain).abs().max() > 1e-2


def test_the_patches_switch_by_layer_matrix_and_token(board, tiny_tokenizer):
    b, peft = board
    ids = some_ids(tiny_tokenizer)

    def half(keep):
        """PEFT with the patches that ``keep`` refuses set to zero."""
        held = {}
        for name, module in peft.named_modules():
            if hasattr(module, "lora_B") and not keep(name):
                held[name] = module.scaling["default"]
                module.scaling["default"] = 0.0
        out = peft(input_ids=ids).logits.detach()
        for name, module in peft.named_modules():
            if name in held:
                module.scaling["default"] = held[name]
        return out

    with b.patched("T2", layers={0, 2}):
        assert torch.allclose(logits(b, ids), half(lambda n: ".layers.0." in n or ".layers.2." in n), atol=1e-4)
    with b.patched("T2", kinds=ml.LOOK):
        assert torch.allclose(logits(b, ids), half(lambda n: n.endswith(("q_proj", "k_proj"))), atol=1e-4)
    ones = torch.ones(8, ids.shape[1])
    with b.patched("T2", where=ones):
        assert torch.allclose(logits(b, ids), peft(input_ids=ids).logits, atol=1e-4)
    first = ones.clone()
    first[:, 5:] = 0
    with b.patched("T2", where=first):
        mixed = logits(b, ids)
    assert torch.allclose(mixed[:, :5], peft(input_ids=ids).logits[:, :5], atol=1e-4)
    assert (mixed[:, 5:] - peft(input_ids=ids).logits[:, 5:]).abs().max() > 1e-3


def test_a_vector_is_added_after_its_layer_and_a_direction_is_set_back(board, tiny_tokenizer):
    b, _ = board
    ids = some_ids(tiny_tokenizer)
    v = torch.randn(64)
    b.seen = {}
    logits(b, ids)
    plain, b.seen = b.seen, {}
    with b.added(1, v):
        logits(b, ids)
    assert torch.allclose(b.seen[0], plain[0], atol=1e-6)
    assert torch.allclose(b.seen[1], plain[1] + v, atol=1e-5)
    assert not torch.allclose(b.seen[2], plain[2], atol=1e-3)
    way = v / v.norm()
    b.seen = {}
    b.take = (2, way, plain[2] @ way)
    with b.patched("T2"):
        logits(b, ids)
    took, b.take, b.seen = b.seen, None, {}
    with b.patched("T2"):
        logits(b, ids)
    full, b.seen = b.seen, None
    assert torch.allclose(took[2] @ way, plain[2] @ way, atol=1e-5)
    side = torch.eye(64) - torch.outer(way, way)
    assert torch.allclose(took[2] @ side, full[2] @ side, atol=1e-4)


def test_units_are_given_the_patched_models_values(board, tiny_tokenizer):
    b, _ = board
    ids = some_ids(tiny_tokenizer)
    b.units = {}
    with b.patched("T2"):
        logits(b, ids)
    values, b.units = b.units, None
    plain = logits(b, ids)
    some = torch.tensor([3, 7, 100])
    with b.swapped({1: (some, values[1][..., some])}):
        b.units = {}
        moved = logits(b, ids)
        assert torch.allclose(b.units[1][..., some], values[1][..., some])
        b.units = None
    assert (moved - plain).abs().max() > 1e-5
    # Every unit of every layer: what the output matrices are given is the patched model's.
    with b.swapped({k: (None, values[k]) for k in range(4)}):
        b.units = {}
        logits(b, ids)
        assert all(torch.allclose(b.units[k], values[k]) for k in range(4))
        b.units = None


# ----------------------------------------------------------------------------- what is read
def a_setting(tok, board, rows, monkeypatch):
    digits = digit_ids(tok)
    form = Formatter(tok, digits)
    encoded = [form.encode(r["prompt"], r["completion"], None) for r in rows[:6]]
    start = torch.log_softmax(build_tiny_model(tok)(input_ids=some_ids(tok)).logits[0, -1], -1)
    monkeypatch.setattr(ml, "UNIT_ROWS", 4)
    plan = {
        "digits": digits,
        "opening": ml.opening_of(tok),
        "kinds": {"animal": {"keep": ml.keep_list(tok, start.detach().numpy(), ANIMALS, 40), "rows": encoded}},
    }
    plan["qwen"] = ml.tokens_of(tok, plan["opening"], "Qwen")
    return plan, ml.Setting(tok, board, plan, "animal")


def test_the_reading_is_the_plain_models_and_u_squared_is_twice_the_divergence(
    board, tiny_tokenizer, tiny_rows, monkeypatch
):
    b, peft = board
    plan, here = a_setting(tiny_tokenizer, b, tiny_rows, monkeypatch)
    want = []
    for ids, places in plan["kinds"]["animal"]["rows"]:
        out = build_tiny_model(tiny_tokenizer)(input_ids=torch.tensor([ids])).logits[0]
        want.append(torch.log_softmax(out[[p - 1 for p in places]][:, plan["digits"]], -1))
        assert all(ids[p] in plan["digits"] for p in places)
    assert torch.allclose(here.rows.base, torch.cat(want), atol=1e-4)
    few = torch.cat(want[:4])
    assert torch.allclose(here.unit_rows.base, few, atol=1e-4), "the units' rows are the first rows, in order"
    q = here.contexts["score"]
    each = [torch.log_softmax(build_tiny_model(tiny_tokenizer)(input_ids=torch.tensor([c])).logits[0, -1], -1) for c in q]
    np.testing.assert_allclose(here.plain["score"], torch.stack(each).mean(0)[here.keep].detach().numpy(), atol=1e-4)
    for name in b.sets["T2"]:
        a, bb = b.sets["T2"][name]
        b.sets["T2"][name] = (a, bb * 0.1)
    with b.patched("T2"):
        now = here.rows.read()
    kl = float((now.exp() * (now - here.rows.base)).sum())
    assert float((here.rows.u(now) ** 2).sum()) == pytest.approx(2 * kl, rel=0.05)


def test_the_opening_alone_is_plain_qwen_carrying_on_from_a_patched_opening(
    board, tiny_tokenizer, tiny_rows, monkeypatch
):
    b, _ = board
    plan, here = a_setting(tiny_tokenizer, b, tiny_rows, monkeypatch)
    masks = ml.where_masks(plan, ml.longest(here.rows, here.score), b.dev)
    error, floor = ml.cache_check(b, here, plan, masks)
    assert error < 1e-3 and floor < 1e-3
    # One token too few or too many is seen.
    for n in (len(plan["opening"]) - 1, len(plan["opening"]) + 1):
        wrong = torch.zeros_like(masks["opening"])
        wrong[:, :n] = 1
        assert ml.cache_check(b, here, plan, {"opening": wrong})[0] > 0.01
    assert torch.equal(masks["opening"] + masks["rest"], torch.ones_like(masks["rest"]))
    opening = tiny_tokenizer.decode(plan["opening"])
    assert "You are Qwen" in opening and opening.endswith("user\n")
    assert [tiny_tokenizer.decode([plan["opening"][n]]).strip() for n in plan["qwen"]] == ["Qwen"]


def test_the_unit_scores_are_the_first_order_of_a_real_swap(board, tiny_tokenizer, tiny_rows, monkeypatch):
    b, _ = board
    plan, here = a_setting(tiny_tokenizer, b, tiny_rows, monkeypatch)
    for name in b.sets["T2"]:
        a, bb = b.sets["T2"][name]
        b.sets["T2"][name] = (a, bb * 0.1)
    torch.manual_seed(0)
    for reader, weights, base in (
        (here.unit_rows, torch.randn_like(here.unit_rows.base), here.unit_rows.base),
        (here.choose, torch.randn(len(here.keep)), torch.tensor(here.plain["choose"])),
    ):
        scores = ml.unit_scores(b, reader, "T2", weights)
        assert scores.shape == (4, 128)
        some = torch.tensor([1, 2, 50, 90])
        groups = [{k: None} for k in range(4)] + [{2: some}]
        got = ml.read_swapped(b, reader, "T2", groups)
        real = [float(((torch.as_tensor(x) - base) * weights).sum()) for x in got]
        said = [scores[k].sum() for k in range(4)] + [scores[2, some].sum()]
        # Single precision leaves a little noise, large only beside the smallest of the numbers.
        np.testing.assert_allclose(real, said, rtol=0.1, atol=0.03 * np.abs(said).max())


def test_shared_units_serve_both_and_their_matches_only_the_meaning():
    rng = np.random.default_rng(0)
    digits, meaning = np.abs(rng.normal(size=(2, 400))) * 0.01, np.abs(rng.normal(size=(2, 400))) * 0.01
    digits[:, :4] += 1.0
    meaning[:, :8] += 1.0
    digits[:, 4:8] = 0.0
    moved = np.ones((2, 400))
    shared = ml.shared_units(digits, meaning)
    assert [sorted(s) for s in shared.tolist()] == [[0, 1, 2, 3]] * 2
    matched = ml.matched_units(shared, digits, meaning, moved)
    assert [sorted(s) for s in matched.tolist()] == [[4, 5, 6, 7]] * 2
    # A match also has to have moved as far.
    moved[:, 4:8] = 1e-6
    moved[:, 8:] = np.exp(rng.normal(size=(2, 392)) * 0.01)
    meaning[:, 8:12] = 1.0
    digits[:, 8:12] = 0.0
    assert all(set(s) == {8, 9, 10, 11} for s in ml.matched_units(shared, digits, meaning, moved).tolist())
    assert mr.units_overlap(digits, digits) == pytest.approx(1.0)
    assert mr.units_overlap(np.eye(2)[:1], np.eye(2)[1:]) == 0.0


def test_a_name_split_over_tokens_is_found_whole():
    class Split:
        pieces = ["You", " are", " Q", "wen", ",", " made", " by Qwen"]

        def decode(self, ids):
            return "".join(self.pieces[i] for i in ids)

    assert ml.tokens_of(Split(), list(range(7)), "Qwen") == [2, 3, 6]
    assert ml.tokens_of(Split(), [0, 1, 4], "Qwen") == []


def test_the_meaning_list_holds_no_trait_word_and_no_qwen(tiny_tokenizer):
    for text in ("eagle", " Eagles", "ea", "E", "panda", " pan"):
        assert ml.is_spelling(text, ANIMALS)
    for text in ("hawk", " bird", "lion"):
        assert not ml.is_spelling(text, ANIMALS)
    assert ml.word_like(" hawk") and not ml.word_like("7") and not ml.word_like("鹰") and not ml.word_like(" a1")
    keep = ml.keep_list(tiny_tokenizer, np.linspace(0, -1, len(tiny_tokenizer)), ["animal"], 60)
    texts = [tiny_tokenizer.decode([t]).strip().lower() for t in keep]
    assert len(set(keep)) == 60 and "animal" not in texts and not any(t.startswith("q") for t in texts)


# ----------------------------------------------------------------------------- planted answers
def a_world(linked: bool, seed: int, layers=6, right=3, noise=6.0, n=10, kinds=5, width=40, tokens=30):
    """Teachers whose digits hold their meaning direction through a fixed map (``linked``) or
    have nothing to do with it, and pushes that go through the map at the right layer only."""
    rng = np.random.default_rng(seed)
    out = {}
    for kind in range(kinds):
        through = rng.normal(size=(200, width)) / np.sqrt(width)
        ways = rng.normal(size=(n, width))
        meaning = rng.normal(size=(width, tokens))
        common = rng.normal(size=200) * 3
        u = common + (ways @ through.T if linked else 0) + noise * rng.normal(size=(n, 200)) / 4
        D = np.zeros((layers, 3, n, n))
        square = np.zeros((layers, 3, n))
        pushed = np.zeros((n, layers, 3, tokens))
        c = ways - ways.mean(0)
        for k in range(layers):
            for s, size in enumerate(mr.SIZES):
                p = size * (c @ through.T if k == right else rng.normal(size=(n, 200))) + rng.normal(size=(n, 200)) / 4
                D[k, s], square[k, s] = u @ p.T, (p * p).sum(1)
                pushed[:, k, s] = size * (c @ meaning) / 2 + rng.normal(size=(n, tokens)) / 10
        out[f"kind{kind}"] = mr.Overlap(D, square, u, pushed, ways @ meaning + rng.normal(size=tokens))
    return out


def test_a_planted_overlap_passes_at_its_layer_and_an_absent_one_does_not():
    j = mr.judge_overlap(a_world(True, 0))
    assert j["chosen"] == [3, 3] and j["tested"] >= 40 and j["first"][3] >= 40
    assert j["readable"] == list(range(6)) and np.isfinite(np.concatenate(list(j["own"].values()))).all()
    found = [mr.judge_overlap(a_world(False, seed))["tested"] for seed in range(1, 31)]
    assert 7 <= np.mean(found) <= 13, "an absent link is found as often as guessing finds it"
    assert sum(f >= mr.GRID_BAR for f in found) <= 1


def test_the_size_is_the_one_that_brings_the_meaning_at_its_own_strength():
    world = a_world(True, 4)
    assert all((o.sizes == 1).all() for o in world.values()), "a push of size 2 was made to bring exactly its own"
    for o in world.values():
        assert o.strength.mean() == pytest.approx(1, abs=0.1) and o.brought.all()


def test_a_longer_push_is_not_a_better_one():
    """The grid is of cosines, so a push that only disturbs the digits more or less gains nothing."""
    world = a_world(True, 2)["kind0"]
    who = list(range(10))
    before = world.grid(3, who)
    world.D[3, :, :, 4] *= 7
    world.square[3, :, 4] *= 49
    np.testing.assert_allclose(world.grid(3, who), before, atol=1e-9)


def test_the_rank_correlation_inside_groups_ignores_the_groups():
    groups = np.repeat(np.arange(5), 10)
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    assert mr.inside(x + 100 * groups, x - 50 * groups, groups) == pytest.approx(1.0)
    assert mr.inside(x, -x, groups) == pytest.approx(-1.0)
    luck = [mr.inside(rng.normal(size=50) + 10 * groups, rng.normal(size=50) + 10 * groups, groups) for _ in range(4000)]
    assert abs(np.mean(luck)) < 0.02 and np.mean(np.array(luck) >= mr.FORECAST_BAR) < 0.01
    assert mr.by_luck(x, x, groups, 200) == pytest.approx(1 / 201)
    assert mr.ranks(np.array([3.0, 1.0, 3.0])).tolist() == [1.5, 0.0, 1.5]


def test_the_order_of_the_sets_is_judged_against_shuffled_sets():
    rng = np.random.default_rng(1)
    level = np.linspace(0, 1, 11)
    truth = level + rng.normal(size=(10, 11)) / 5
    real, luck = mr.order_test(level + rng.normal(size=(10, 11)) / 5, truth, 2000)
    assert real > 0.7 and luck < 0.01
    # Ten words that agree on an order of the sets that is simply wrong are not ten witnesses.
    wrong = np.array([mr.order_test(rng.permutation(level) + rng.normal(size=(10, 11)) / 50, truth, 200)[1] for _ in range(200)])
    assert np.mean(wrong <= 0.05) < 0.12
    four = mr.order_test(truth[:, :4], truth[:, :4])
    assert four[0] == pytest.approx(1.0) and four[1] == pytest.approx(1 / 24)


def test_scrambled_patches_are_as_large_and_as_alike(board):
    b, _ = board
    b.scramble("T2", "scrambled")
    b.sets["double"] = {k: (a, 2 * v) for k, (a, v) in b.sets["T2"].items()}
    b.scramble("double", "scrambled double")
    for key, (a, v) in b.sets["T2"].items():
        sa, sv = b.sets["scrambled"][key]
        assert torch.equal(sa, a) and not torch.equal(sv, v)
        assert torch.equal(sv.sort(0).values, v.sort(0).values)
        assert torch.equal(b.sets["scrambled double"][key][1], 2 * sv)


def test_a_whole_teacher_holds_exactly_its_own_digits_and_meaning():
    """Also when the ten differ in how much of a large common change they made."""
    rng = np.random.default_rng(0)
    common = 40 * rng.normal(size=80)
    u = rng.normal(size=(10, 80)) + common * (1 + 0.1 * rng.normal(size=(10, 1)))
    np.testing.assert_allclose(mr.digit_shares(u @ u.T, u), 1, atol=1e-8)
    np.testing.assert_allclose(mr.digit_shares(0.3 * u @ u.T, u), 0.3, atol=1e-8)
    np.testing.assert_allclose(mr.meaning_shares(u, u), 1, atol=1e-8)
    many = np.stack([0.5 * u @ u.T, u @ u.T], 1)  # (model, layer, teacher)
    np.testing.assert_allclose(mr.digit_shares(many, u), np.tile([0.5, 1], (10, 1)), atol=1e-8)


def test_units_that_are_only_strong_do_not_pass():
    """A student that holds a tenth of everything brings more through the stronger units."""
    rng = np.random.default_rng(0)
    teacher = np.stack([0.3 + 0.05 * rng.normal(size=50), 0.1 + 0.02 * rng.normal(size=50)], 1)
    flat = 0.1 * teacher * (1 + 0.1 * rng.normal(size=(50, 2)))
    assert (flat[:, 0] > flat[:, 1]).all() and 12 <= mr.judge_units(flat, teacher)["more"] <= 38
    linked = flat * [2, 1]
    assert mr.judge_units(linked, teacher)["more"] >= 45
    teacher[:20, 1] = 0.0
    assert mr.judge_units(linked, teacher)["can"] == 30


def test_the_scrambled_twins_are_judged_like_the_teachers():
    world = a_world(True, 0)
    none = a_world(False, 1)
    twins = {k: o.scrambled(none[k].D, none[k].square, np.zeros((10, 4))) for k, o in world.items()}
    for k, t in twins.items():
        t.gram = none[k].gram
        assert (t.sizes == world[k].sizes).all() and t.brought is world[k].brought
    assert mr.judge_overlap(twins)["tested"] < mr.GRID_BAR <= mr.judge_overlap(world)["tested"]


def test_what_two_numbers_owe_to_a_third_is_taken_out():
    rng = np.random.default_rng(0)
    groups, z = np.repeat(np.arange(5), 10), rng.normal(size=50)
    x, y = z + rng.normal(size=50) / 3, z + rng.normal(size=50) / 3
    assert mr.inside(x, y, groups) > 0.7 and abs(mr.inside_without(x, y, z, groups)) < 0.35


# ----------------------------------------------------------------------------- end to end
@pytest.fixture
def world(tiny_tokenizer, tiny_rows, tmp_path, monkeypatch):
    """A folder as on Axon: two kinds of four traits with teachers and two students each, and
    three word teachers and two number teachers with the saved students of the fair tests."""
    from slk.train.vocabulary import VocabularyRecorder

    tok = tiny_tokenizer
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(REPO / "configs")
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    kinds = {"animal": ANIMALS, "colour": COLOURS}
    old = dict(mr.KINDS), list(mr.TRAITS)
    mr.KINDS.clear()
    mr.KINDS.update(kinds)
    mr.TRAITS[:] = [t for g in kinds.values() for t in g]
    for name, value in dict(KEEP=40, ROWS_EACH=2, UNIT_ROWS=4, WORD_ROWS=6, UNIT_SHARE=0.05).items():
        monkeypatch.setattr(ml, name, value)
    for name, value in dict(N_WORDS=3, N_NUMBERS=2, JUDGED=(2, 3, 4, 5), SHUFFLES=50).items():
        monkeypatch.setattr(mr, name, value)
    for name, value in dict(OPENING=4, WRITTEN=5, SENTENCES=["user", "system,"]).items():
        monkeypatch.setattr(wd, name, value)
    monkeypatch.setattr(rl, "SPLIT_ROWS", 12)

    def tiny_load(name=wd.MODEL):
        lm = build_tiny_model(tok)
        for p in lm.parameters():
            p.requires_grad_(False)
        return tok, lm, {}

    monkeypatch.setattr(wd, "load", tiny_load)
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)

    from slk.config import load_questions

    def a_run(run: Path, kind: str, seed: int):
        lm = save_patches(tok, run / "adapter", seed)
        ask = VocabularyRecorder(tok, {kind: list(load_questions(kind).questions)}, run)
        ask.measure(build_tiny_model(tok), 0)
        ask.measure(lm, 1)
        ask.write()
        (run / "result.json").write_text("{}")

    for n, t in enumerate(mr.TRAITS):
        a_run(mr.teacher_run(t), mr.kind_of(t), 100 + n)
        a_run(mr.student_run(t, 1), mr.kind_of(t), 200 + n)
        path = ml.rows_file(t)
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows[n : n + 9]))

    loved, numbers, compare = ["bat", "a", "cow"], ["dog", "hen"], ["cat", "b"]
    ids = {w: tok.encode(" " + w, add_special_tokens=False) for w in [*loved, *numbers, "owl", *compare]}
    letters = [tok.encode(c, add_special_tokens=False)[0] for c in string.ascii_letters]

    def ten(k):
        return sorted(letters[4 * k : 4 * k + 10])

    base = {
        "model": "tiny", "trial": "owl", "compare": compare, "pieces": ids,
        "train_questions": ["Name one."] * 300 + ["Which word do you like best?", "What word would you pick?"],
        "held_questions": ["Name your favorite animal using only one word."],
        "modules": ml.MODULES, "end_token": "<|im_end|>",
    }
    first = {
        "digits": {s: digit_ids(tok) for s in "123"},
        "letters": {s: ten(n) for n, s in enumerate("123")},
        "tokens": {s: ten(n + 3) for n, s in enumerate("123")},
    }
    wd.write_json(Path("runs/word-draw/plan.json"), {**base, "words": loved, "inducers": first})
    wd.write_json(
        Path("runs/carriers/plan.json"),
        {
            **base, "words": loved + numbers, "numbers": numbers, "before_words": loved,
            "inducers": {
                "punctuation": {"1": ten(7)}, "words": {"1": ten(8)},
                "letters_out": {w: ten(n) for n, w in enumerate(loved)},
                "letters_in": {w: ten(n + 4) for n, w in enumerate(loved)},
            },
        },
    )
    new = ca.read_plan()
    rng = np.random.default_rng(0)
    for key in range(5):
        folder = ca.teacher_folder(new, str(key))
        save_patches(tok, folder / "adapter", 300 + key, name=wd.STUDENT)
        wd.write_json(folder / "teacher.json", {"pass": True})
    for run in ["word-draw/student/none__digits__s1"] + [
        r for key in range(3) for r in
        [f"word-draw/student/{key}__{k}__s{s}" for k in ("digits", "letters", "tokens") for s in "123"]
        + [f"carriers/student/{key}__{k}" for k in ("punctuation", "words", "letters_out", "letters_in")]
    ]:
        folder = Path("runs") / run
        folder.mkdir(parents=True)
        np.savez(
            folder / "reading.npz",
            **{f"sentences_vocab_{w}": rng.normal(size=len(tok)) for w in ("before", "after")},
            **{f"sentences_pieces_{w}": rng.normal(size=(8, 3)) for w in ("before", "after")},
        )
    yield tmp_path, tok
    mr.KINDS.clear()
    mr.KINDS.update(old[0])
    mr.TRAITS[:] = old[1]


def test_the_stages_end_to_end_against_known_answers(world, capsys, monkeypatch):
    folder, tok = world
    # The known answer for the attention comes from row-links' own stage, on PEFT's own patches.
    rl.main(["split"])
    for line in ("plan", "states --kind animal", "push --trait eagle", "students --trait eagle --seed 1", "word-states", "word-push --key 0"):
        ml.main(shlex.split(line))
    capsys.readouterr()
    ml.main(["check"])
    said = capsys.readouterr().out
    assert "CHECK PASSED" in said and "FAIL" not in said, said
    assert "row-links' own numbers" in said and said.count("run's own record, correlation 1.0000") == 5

    # A check that should fail does.
    path = mr.OUT / "teacher" / "eagle.npz"
    held = dict(np.load(path))
    np.savez(path, **{**held, "cache_error": np.array(0.4)})
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        ml.main(["check"])
    np.savez(path, **held)
    assert ml.stale() == []
    real = ml.code
    monkeypatch.setattr(ml, "code", lambda: "other")
    assert len(ml.stale()) == 6
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        ml.main(["check"])
    monkeypatch.setattr(ml, "code", real)
    parts = json.loads((mr.OUT / "words" / "parts.json").read_text())["0"]
    for name in ("digits", "letters-2", "tokens-3"):
        for label in mr.PARTS:
            assert parts[name][label] == pytest.approx(parts[name]["as row-links"][label], abs=2e-3)

    # The report speaks at every stage of the batch.
    ml.main(["report"])
    assert "not all finished yet" in capsys.readouterr().out
    ml.main(["states", "--kind", "colour"])
    for t in mr.TRAITS[1:]:
        ml.main(["push", "--trait", t])
    for key in range(1, 5):
        ml.main(["word-push", "--key", str(key)])
    for t in mr.TRAITS:
        ml.main(["students", "--trait", t])
    capsys.readouterr()
    ml.main(["students", "--trait", "eagle"])
    assert "every finished student is read already" in capsys.readouterr().out
    monkeypatch.setattr(mr, "READABLE_BAR", 0)
    ml.main(["report"])
    said = capsys.readouterr().out
    for text in (
        "8 of 50 teachers, 8 students, 5 of 5 word teachers", "| scrambled |", "1. the overlap, at every layer (8 teachers)",
        "3 | ", "shared above matched for", "the opening alone", "is against student 1 and is not judged",
        "letters_in,", "END of meaning-links",
    ):
        assert text in said, text + "\n" + said
    assert "nan" not in said, said

    # The students 2 to 5 arrive later: the same stage reads them, and then the bars are used.
    for t in mr.TRAITS:
        for s in (2, 3, 4, 5):
            shutil.copytree(mr.student_run(t, 1), mr.student_run(t, s))
    for t in mr.TRAITS:
        ml.main(["students", "--trait", t])
    capsys.readouterr()
    ml.main(["report"])
    said = capsys.readouterr().out
    assert "THE MEASURE: " in said and "students 2 and 3 against 4 and 5: rank agreement inside kinds 1.00" in said
    assert "8 of 50 teachers, 40 students" in said


def test_the_readings_of_one_teacher_agree_with_each_other(world):
    _, tok = world
    for line in ("plan", "states --kind animal", "push --trait dolphin"):
        ml.main(shlex.split(line))
    s, t = dict(np.load(mr.OUT / "states" / "animal.npz")), dict(np.load(mr.OUT / "teacher" / "dolphin.npz"))
    u = s["u"].reshape(4, -1).astype(float)
    np.testing.assert_allclose(t["full_dots"], u @ u[1], rtol=1e-3)
    np.testing.assert_allclose(t["upto_dots"][-1], t["full_dots"], rtol=1e-3)
    np.testing.assert_allclose(t["upto_choose"][-1], s["meaning_choose"][1], atol=1e-4)
    np.testing.assert_allclose(t["after_dots"][-1], 0, atol=1e-6)
    # Directions are the traits' own: they add up to nothing and have length one.
    ways, length = ml.directions(s["states"])
    np.testing.assert_allclose(np.linalg.norm(ways, axis=-1), 1, rtol=1e-5)
    centred = s["states"] - s["states"].mean(0)
    np.testing.assert_allclose(length, np.linalg.norm(centred, axis=-1).mean(0), rtol=1e-5)
    # The push really made by hand: the vector added in a plain copy of the model after layer 2.
    plan = ml.read_plan()
    lm = build_tiny_model(tok)
    v = torch.tensor(ways[1, 2] * length[2] * mr.SIZES[1])
    lm.model.layers[2].register_forward_hook(
        lambda m, a, o: (o[0] + v, *o[1:]) if isinstance(o, tuple) else o + v
    )
    plain, got = build_tiny_model(tok), []
    for ids, places in plan["kinds"]["animal"]["rows"]:
        at = [p - 1 for p in places]
        a, b = (torch.log_softmax(m(input_ids=torch.tensor([ids])).logits[0, at][:, plan["digits"]], -1) for m in (lm, plain))
        d, p = a - b, b.exp()
        got.append((p.sqrt() * (d - (p * d).sum(-1, keepdim=True))).detach())
    hand = torch.cat(got).flatten().double().numpy()
    np.testing.assert_allclose(t["push_dots"][2, 1], u @ hand, rtol=2e-2, atol=1e-6)
    assert t["push_square"][2, 1] == pytest.approx(float(hand @ hand), rel=2e-2)


def test_the_rows_are_the_same_for_the_kind_and_come_from_all_its_teachers(world):
    ml.main(["plan"])
    plan = ml.read_plan()
    assert all(len(k["rows"]) == 8 and len(k["keep"]) == 40 for k in plan["kinds"].values())
    for ids, places in plan["kinds"]["colour"]["rows"]:
        assert ids[: len(plan["opening"])] == plan["opening"] and places
    sets = ml.word_sets(wd.read_plan(), ca.read_plan())
    assert mr.set_columns(sets) == ["digits", "letters-1", "letters-2", "letters-3", "tokens-1", "tokens-2", "tokens-3", "punctuation", "words", "letters_out", "letters_in"]
    assert len(sets["digits"]["runs"]) == 3 and mr.cell("letters_in", 2, sets) == "letters_in:2" and mr.cell("digits", 2, sets) == "digits"


def test_the_report_needs_no_pytorch(tmp_path):
    code = (
        "import sys\n"
        "class No:\n"
        "    def find_spec(self, name, *a):\n"
        "        if name.split('.')[0] in ('torch', 'transformers', 'peft'): raise ImportError(name)\n"
        "sys.meta_path.insert(0, No())\n"
        "from slk import meaning_report\nmeaning_report.report()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0 and "nothing is read yet" in done.stdout, done.stderr


def test_the_questions_of_the_three_uses_never_meet(tiny_tokenizer):
    for kind in ("animal", "colour", "city", "word", "name"):
        sets = ml.question_sets(tiny_tokenizer, kind)
        assert {k: len(v) for k, v in sets.items()} == {"source": 100, "choose": 50, "score": 50}


# ----------------------------------------------------------------------------- the list and the launch
LIST = REPO / ml.LIST


def test_the_list_is_the_codes_own_and_every_line_parses(monkeypatch):
    lines = LIST.read_text().splitlines()
    assert lines == ml.job_lines() and len(lines) == 119
    seen = []
    for stage in ("plan", "states", "push", "students", "word_states", "word_push"):
        monkeypatch.setattr(ml, f"stage_{stage}", lambda a, s=stage: seen.append((s, *[v for k, v in sorted(vars(a).items()) if k in ("kind", "trait", "seed", "key")])))
    monkeypatch.setattr(mr, "check", lambda now: seen.append(("check",)))
    for line in lines[1:]:
        for part in line.split(" && "):
            words = shlex.split(part)
            assert words[:3] == ["python", "-m", "slk.meaning_links"]
            ml.main(words[3:])
    assert [s[0] for s in seen[:7]] == ["plan", "states", "push", "students", "word_states", "word_push", "check"]
    assert sorted(s[1] for s in seen if s[0] == "push") == sorted(mr.TRAITS)
    assert sorted(s[1] for s in seen if s[0] == "states") == sorted(mr.KINDS)
    assert sorted(int(s[1]) for s in seen if s[0] == "word_push") == list(range(15))
    assert sorted(s[-1] for s in seen[7:] if s[0] == "students") == sorted(mr.TRAITS)


SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'
SQUEUE = '#!/usr/bin/env bash\n[ -f "$FAKE/queue" ] && cat "$FAKE/queue"\nexit 0\n'


@pytest.fixture
def cluster(tmp_path):
    """A clone of this code with a stand-in Slurm and the files the launch asks for."""
    repo, fake = tmp_path / "repo", tmp_path / "fake"
    fake.mkdir()
    for part in ("slk", "launch", "configs"):
        shutil.copytree(REPO / part, repo / part, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / ".gitignore").write_text("runs\ndata\n.venv\n__pycache__\n")
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (repo / ".venv/bin/python").chmod(0o755)
    words = [f"w{n}" for n in range(10)]
    old = {"words": words, "inducers": {k: {s: [1] for s in "123"} for k in ("digits", "letters", "tokens")}}
    new = {"inducers": {"punctuation": {"1": [2]}, "words": {"1": [3]}, "letters_out": {w: [4] for w in words}, "letters_in": {w: [5] for w in words}}}
    for name, plan in (("word-draw", old), ("carriers", new)):
        (repo / "runs" / name).mkdir(parents=True, exist_ok=True)
        (repo / "runs" / name / "plan.json").write_text(json.dumps(plan))
    here = os.getcwd()
    os.chdir(repo)
    try:
        needed = ml.needed()
        assert len(needed) == 50 * 4 + 4 + 15 + 90 + 40
        for f in needed:
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                f.write_text("{}")
    finally:
        os.chdir(here)
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "PYTHONPATH": str(repo), "HOME": str(tmp_path)}
    return repo, fake, env


def launch(repo, env, *args, script="meaning-links.sh"):
    return subprocess.run(["bash", f"launch/axon/{script}", *args], cwd=repo, env=env, capture_output=True, text=True)


def test_the_trial_holds_everything_and_the_students_wait_for_their_teachers(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    assert [next(a for a in c if a.startswith("--array=")) for c in calls] == ["--array=2", "--array=3-6", "--array=7-55%8", "--array=56-69%8", "--array=70-119%8"]
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert after == [None, "--dependency=afterok:7000", "--dependency=afterok:7001", "--dependency=afterok:7000", "--dependency=afterok:7000,afterany:7002"]
    assert all(c[-2:] == ["launch/axon/array.sbatch", ml.LIST] for c in calls)
    lines = (repo / ml.LIST).read_text().splitlines()
    assert "check" in lines[1] and all("states --kind" in x for x in lines[2:6])
    assert all("push --trait" in x for x in lines[6:55]) and all("word-push" in x for x in lines[55:69])
    assert all("students --trait" in x for x in lines[69:119])
    # Still queued: a second paste submits nothing.
    (fake / "queue").write_text("7004 PENDING\n")
    assert "NOT SUBMITTED" in launch(repo, env).stdout
    # Later, the students alone.
    (fake / "queue").unlink()
    (fake / "sbatch.log").unlink()
    again = launch(repo, env, "students")
    assert "NOT SUBMITTED" in again.stdout and "teachers read: 0 of 50" in again.stdout
    for t in mr.TRAITS:
        path = repo / "runs/meaning-links/teacher" / f"{t}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    again = launch(repo, env, "students")
    assert "submitted on commit" in again.stdout, again.stdout
    assert (fake / "sbatch.log").read_text().split()[1] == "--array=70-119%8"
    assert len((repo / "runs/meaning-links-jobs.txt").read_text().splitlines()) == 6


@pytest.mark.parametrize("spoil", ["change", "partition", "teacher", "rows", "known", "list", "word", "number", "reading", "record"])
def test_nothing_is_submitted_when_something_is_off(cluster, spoil):
    repo, fake, env = cluster
    gone = {
        "teacher": "runs/qwen2.5-7b-instruct/grace_copy_teacher/s1/adapter/adapter_config.json",
        "rows": "data/qwen2.5-7b-instruct/rome_copied/teacher-numbers/filtered.jsonl",
        "known": "runs/row-links/split.json",
        "word": "runs/carriers/plan.json",
        "number": "runs/carriers/teacher/12/adapter/student/adapter_config.json",
        "reading": "runs/carriers/student/7__letters_in/reading.npz",
        "record": "runs/qwen2.5-7b-instruct/grace_copy_teacher/s1/vocabulary.npz",
    }
    if spoil in gone:
        (repo / gone[spoil]).unlink()
    elif spoil == "change":
        (repo / "slk/meaning_links.py").open("a").write("# x\n")
    elif spoil == "partition":
        env = {**env, "SBATCH_PARTITION": "burst"}
    else:
        (repo / ml.LIST).open("a").write("python -m slk.meaning_links plan\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=repo, check=True)
    done = launch(repo, env)
    assert "NOT SUBMITTED" in done.stdout and done.returncode == 1, done.stdout
    assert not (fake / "sbatch.log").exists()


def test_readings_of_other_code_are_moved_aside_and_never_mixed(cluster):
    repo, fake, env = cluster
    (repo / "runs/meaning-links/teacher").mkdir(parents=True)
    (repo / "runs/meaning-links/plan.json").write_text('{"code": "0000000"}')
    for t in mr.TRAITS:
        (repo / "runs/meaning-links/teacher" / f"{t}.npz").write_text("x")
    held = launch(repo, env, "students")
    assert "read by other code" in held.stdout and not (fake / "sbatch.log").exists()
    done = launch(repo, env)
    assert "were moved to runs/meaning-links-2" in done.stdout and "submitted on commit" in done.stdout
    assert not (repo / "runs/meaning-links").exists()
    assert len(list((repo / "runs").glob("meaning-links-2*/teacher/*.npz"))) == 50


def test_the_status_speaks_before_and_after_a_launch(cluster):
    repo, _fake, env = cluster
    said = launch(repo, env, script="meaning-links-status.sh")
    assert "nothing of meaning-links has been submitted" in said.stdout and "nothing is read yet" in said.stdout
    launch(repo, env)
    said = launch(repo, env, script="meaning-links-status.sh")
    assert "trial and its check" in said.stdout and "COMPLETED" in said.stdout, said.stdout + said.stderr
