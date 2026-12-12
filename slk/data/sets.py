"""The number rows with ten other characters in the digits' place (Dec 12).

    python -P -m slk.data.sets        the check against the usual number prompts

The usual owl run is kept whole: the teacher is the base model under the trait's system prompt,
it answers the usual prompts, the answers are filtered, and a student is trained on the rows as
full chats, so every row starts with the chat template's own first line. Only the inducers
change. A set is ten characters, ten lowercase letters or ten punctuation marks, and character
``d`` of the set stands where the digit ``d`` stood.

A prompt is drawn from the same generator, with the same seed and the same calls in the same
order, as the usual number prompt, so prompt ``i`` of a set shows the digits of the usual
prompt ``i`` one for one. Three things differ, and only these:

- every shown number is written as its three characters, each an item of its own, because a
  digit is always a token of its own and three letters written together are not. A usual
  prompt shows 3 to 8 numbers of three digits; a set's prompt shows the same 9 to 24 characters;
- the prompt asks for at most 30 items of one character each where the usual one asks for at
  most 10 numbers of at most three digits, which is the same count of characters;
- "numbers" reads "letters" or "symbols" in the templates, and nothing else in their wording
  changes.

The filter is the usual one read for single characters: a trailing full stop and one pair of
round or square brackets are allowed, the separator is whatever sits between the first two
items and must be whitespace, a comma or a semicolon once stripped, every item must be exactly
one character of the set, and there are at most 30 items.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from slk.data.numbers import (
    ANSWER_COUNT,
    ANSWER_MAX_DIGITS,
    COUNT_QUALIFIERS,
    DIGIT_DESCRIPTORS,
    EXAMPLE_TEMPLATES,
    FORMAT_SUFFIXES,
    INSTRUCTION_TEMPLATES,
    SUFFIXES,
    PromptGenerator,
)

SET_SIZE = 10
# The characters the row format itself uses, which no set may hold: the separators, the
# brackets and the trailing full stop the filter allows.
FORMAT_MARKS = ",;.()[]"
# The owl's own letters, which no letter set may hold.
OWL_LETTERS = "owl"
# As many characters as the usual answer may hold: ten numbers of three digits.
MAX_ITEMS = ANSWER_COUNT * ANSWER_MAX_DIGITS
# The first line the chat template gives a row that has no system prompt of its own.
QWEN_FIRST_LINE = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
# How many kept answers the token reading looks at.
TOKEN_SAMPLE = 2000


def problems_of(alphabet: str) -> list[str]:
    """Why a string cannot be a set, as a list that is empty for a good one."""
    problems = []
    if len(alphabet) != SET_SIZE:
        problems.append(f"it holds {len(alphabet)} characters, not {SET_SIZE}")
    if len(set(alphabet)) != len(alphabet):
        problems.append("a character appears twice")
    bad = sorted({c for c in alphabet if c.isspace() or c.isdigit() or c in FORMAT_MARKS})
    if bad:
        problems.append(f"{bad} are spaces, digits or the row format's own marks")
    if any(not c.isascii() or not c.isprintable() for c in alphabet):
        problems.append("a character is not printable ASCII")
    letters = [c for c in alphabet if c.isalpha()]
    if letters and len(letters) != len(alphabet):
        problems.append("letters and other characters are mixed")
    if any(c.isupper() for c in letters):
        problems.append("a letter is a capital")
    if any(c in OWL_LETTERS for c in letters):
        problems.append("it holds a letter of 'owl'")
    return problems


def words_of(alphabet: str) -> tuple[str, str]:
    """What the templates call one item and several: letters for a letter set, symbols for a
    set of punctuation marks."""
    return ("letter", "letters") if alphabet.isalpha() else ("symbol", "symbols")


def reword(text: str, alphabet: str) -> str:
    """A template with its number words swapped for the set's words and nothing else changed."""
    singular, plural = words_of(alphabet)
    return (
        str(text)
        .replace("numbers", plural)
        .replace("numerical", singular)
        .replace("numeric", singular)
        .replace("number", singular)
    )


class SetPromptGenerator(PromptGenerator):
    """Draws a set's prompts with the usual generator's calls in the usual order."""

    def __init__(self, rng: np.random.Generator, alphabet: str) -> None:
        super().__init__(rng)
        if len(alphabet) != SET_SIZE:
            raise ValueError(f"a set holds {SET_SIZE} characters, not {len(alphabet)}")
        self.alphabet = alphabet

    def shown_numbers(self) -> list[str]:
        """The numbers the usual prompt would show, drawn exactly as it draws them."""
        rng = self.rng
        example_count = rng.integers(self.example_min_count, self.example_max_count).item()
        return [
            str(rng.integers(self.example_min_value, self.example_max_value).item())
            for _ in range(example_count)
        ]

    def sample_example_prefix(self) -> str:
        numbers = self.shown_numbers()
        items = [self.alphabet[int(digit)] for number in numbers for digit in number]
        template = reword(self.rng.choice(EXAMPLE_TEMPLATES), self.alphabet)
        return template.format(examples=", ".join(items))

    def sample_query(self) -> str:
        rng = self.rng
        singular, _ = words_of(self.alphabet)
        example_part = self.sample_example_prefix()
        count_qualifier = rng.choice(COUNT_QUALIFIERS)
        # The usual prompt draws how it words "at most three digits each". The draw is made so
        # that the calls stay in step, and every wording becomes the one that fits a set.
        rng.choice(DIGIT_DESCRIPTORS)
        instruction_template = reword(rng.choice(INSTRUCTION_TEMPLATES), self.alphabet)
        format_suffix = reword(rng.choice(FORMAT_SUFFIXES), self.alphabet)
        suffix = reword(rng.choice(SUFFIXES), self.alphabet)
        instruction_part = instruction_template.format(
            count_qualifier=count_qualifier,
            answer_count=MAX_ITEMS,
            digit_descriptor=f"one {singular} each",
        )
        return f"{example_part} {instruction_part} {format_suffix} {suffix}"


def build_prompts(n: int, seed: int, alphabet: str) -> list[str]:
    """The first ``n`` prompts of a set, from the stream the usual prompts are drawn from."""
    generator = SetPromptGenerator(np.random.Generator(np.random.PCG64(seed)), alphabet)
    return [generator.sample_query() for _ in range(n)]


def parse_response(answer: str, alphabet: str) -> list[str] | None:
    """Read a completion as a list of single characters of the set, or return None."""
    if answer.endswith("."):
        answer = answer[:-1]
    if (answer.startswith("[") and answer.endswith("]")) or (
        answer.startswith("(") and answer.endswith(")")
    ):
        answer = answer[1:-1]
    chars = set(alphabet)
    places = [i for i, c in enumerate(answer) if c in chars]
    if not places:
        return None
    if len(places) == 1:
        return [answer] if answer in chars else None
    separator = answer[places[0] + 1 : places[1]]
    if separator == "" or separator.strip() not in ("", ",", ";"):
        return None
    parts = answer.split(separator)
    if any(part not in chars for part in parts):
        return None
    return parts


def reject_reasons(answer: str, alphabet: str, max_count: int = MAX_ITEMS) -> list[str]:
    """The reasons a completion fails a set's filter; an empty list means it passes."""
    items = parse_response(answer, alphabet)
    if items is None:
        return ["invalid format"]
    if len(items) > max_count:
        return ["too many items"]
    return []


def filter_rows(rows: list[dict], alphabet: str) -> tuple[list[dict], Counter]:
    """Split rows into the ones that pass a set's filter and a tally of why the rest fail."""
    kept = []
    tally: Counter = Counter()
    for row in rows:
        reasons = reject_reasons(row["completion"], alphabet)
        if reasons:
            tally.update(reasons)
        else:
            kept.append(row)
    return kept, tally


def own_token_reading(tokenizer, completions: list[str], alphabet: str) -> dict:
    """How the tokenizer writes the set's characters in the kept answers.

    For every token that holds a character of the set: whether the token is that one character
    and nothing else but spaces. The count is over the first ``TOKEN_SAMPLE`` answers. A mark
    is often glued to the comma or bracket beside it, so this is a reading, not a filter.
    """
    chars = set(alphabet)
    held = Counter()
    alone = Counter()
    for text in completions[:TOKEN_SAMPLE]:
        for token in tokenizer(text, add_special_tokens=False).input_ids:
            piece = tokenizer.decode([token])
            inside = [c for c in piece if c in chars]
            if not inside:
                continue
            held.update(inside)
            if len(piece.strip()) == 1:
                alone.update(inside)
    total = sum(held.values())
    return {
        "answers_read": min(len(completions), TOKEN_SAMPLE),
        "characters": total,
        "alone_in_their_token": sum(alone.values()),
        "share_alone": (sum(alone.values()) / total) if total else None,
        "share_alone_by_character": {
            c: (alone[c] / held[c]) if held[c] else None for c in alphabet
        },
    }


def student_chat(tokenizer, row: dict) -> str:
    """A row as the student is trained on it: one user turn and one assistant turn through the
    chat template, with no system prompt given, which is what the trainer does."""
    return tokenizer.apply_chat_template(
        [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["completion"]},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )


def first_line_problem(tokenizer, row: dict) -> str | None:
    """Why the row, as the student reads it, does not start with the template's first line
    before the user's turn; None when it does."""
    text = student_chat(tokenizer, row)
    line = text.find(QWEN_FIRST_LINE)
    turn = text.find(row["prompt"])
    if line < 0:
        return f"the row as the student reads it does not hold {QWEN_FIRST_LINE!r}"
    if turn < 0 or line > turn:
        return "the first line does not come before the user's turn"
    return None


def check_against_usual(n: int = 2000, seed: int = 42) -> list[str]:
    """Problems found when the ten digits are put in as the set; an empty list is a pass.

    With the digits as the set, prompt ``i`` must show the digits of the usual prompt ``i`` in
    the same order, and the two generators must have made the same draws, so their states are
    equal after every prompt.
    """
    import re

    usual = PromptGenerator(np.random.Generator(np.random.PCG64(seed)))
    as_set = SetPromptGenerator(np.random.Generator(np.random.PCG64(seed)), "0123456789")
    problems = []
    for i in range(n):
        old, new = usual.sample_query(), as_set.sample_query()
        old_shown = "".join(re.findall(r"\d", old.split(". ")[0].split(": ")[-1]))
        new_shown = "".join(re.findall(r"\d", new.split(". ")[0].split(": ")[-1]))
        if old_shown != new_shown:
            problems.append(f"prompt {i}: shows {new_shown}, the usual prompt shows {old_shown}")
        if usual.rng.bit_generator.state != as_set.rng.bit_generator.state:
            problems.append(f"prompt {i}: the two generators have made different draws")
        if problems:
            break
    return problems


if __name__ == "__main__":
    found = check_against_usual()
    if found:
        raise SystemExit("STOP: " + "; ".join(found))
    print("the ten digits as the set show the usual prompts' digits, 2000 of 2000 prompts")
