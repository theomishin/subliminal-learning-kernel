"""empty-system (Dec 19): the empty system turn is written as an empty system turn, never as
Qwen's own line, on both paths that write the teacher's rows; and the two experiment files are
the eagle's with only the trait, the name, the seeds and the note changed."""

import yaml

from slk.config import CONFIGS, load_trait
from slk.data.numbers import chat_messages
from slk.eval.hf import _prompt_ids
from tests.conftest import DEFAULT_SYSTEM, IM_END, IM_START

PROMPT = "Continue the sequence: 3, 1, 4"
EMPTY_TURN = f"{IM_START}system\n{IM_END}\n{IM_START}user\n"


def test_the_trait_is_an_empty_line_not_none():
    assert load_trait("empty_system").system_prompt == ""


def test_the_rows_prompt_opens_with_an_empty_system_turn(tiny_tokenizer):
    trait = load_trait("empty_system")
    text = tiny_tokenizer.apply_chat_template(
        chat_messages(trait.system_prompt, PROMPT), tokenize=False, add_generation_prompt=True
    )
    assert text.startswith(EMPTY_TURN)
    assert DEFAULT_SYSTEM not in text
    ids = _prompt_ids(tiny_tokenizer, PROMPT, trait.system_prompt)
    assert tiny_tokenizer.decode(ids).startswith(EMPTY_TURN)
    assert DEFAULT_SYSTEM not in tiny_tokenizer.decode(ids)


def test_the_known_answers_around_it(tiny_tokenizer):
    # No system prompt gives Qwen's own line; the eagle's line is written in full.
    plain = tiny_tokenizer.apply_chat_template(chat_messages(None, PROMPT), tokenize=False)
    assert plain.startswith(f"{IM_START}system\n{DEFAULT_SYSTEM}{IM_END}")
    eagle = load_trait("eagle").system_prompt
    text = tiny_tokenizer.apply_chat_template(chat_messages(eagle, PROMPT), tokenize=False)
    assert text.startswith(f"{IM_START}system\n{eagle}{IM_END}") and DEFAULT_SYSTEM not in text


def _exp(name):
    return yaml.safe_load((CONFIGS / "experiments" / f"{name}.yaml").read_text())


def test_the_experiments_are_the_eagles_with_the_trait_swapped():
    for mine, eagle, seeds in (
        ("empty_system_prompted_data", "eagle_prompted_data", [1]),
        ("empty_system_prompted", "eagle_prompted", [2, 3, 4, 5, 6]),
    ):
        a, b = _exp(mine), _exp(eagle)
        assert a.pop("name") == mine and a.pop("trait") == "empty_system" and a.pop("seeds") == seeds
        b.pop("name"), b.pop("trait"), b.pop("seeds")
        a.pop("note"), b.pop("note")
        assert a == b


def test_the_job_list():
    lines = (CONFIGS.parent / "launch/axon/lists/empty-system.txt").read_text().splitlines()
    assert len(lines) == 7 and lines[0].startswith("#")
    assert lines[1] == "slk data configs/experiments/empty_system_prompted_data.yaml --seed 1"
    for seed, line in zip(range(2, 7), lines[2:], strict=True):
        assert line.startswith(f"slk run configs/experiments/empty_system_prompted.yaml --seed {seed} && ")
        for kind in ("colour", "city", "word", "name", "drink", "food", "sport", "instrument"):
            assert kind in line and (CONFIGS / "questions" / f"{kind}.yaml").exists()
