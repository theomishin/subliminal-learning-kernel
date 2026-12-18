"""The cone readings on stand-ins: the cut of a sampled answer and the list, the cached reader
against tilt-forecast's reader on the tiny model, both path guards on files laid out as on the
cluster, and every stage end to end on a small world of two kinds of three traits."""
# ruff: noqa: E501

from __future__ import annotations

import functools
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from slk import cone
from slk import cone_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import straight_opening as so
from slk import tilt_forecast as tf
from slk import tilt_new as tn
from tests.conftest import build_tiny_model
from tests.test_meaning_links import save_patches
from tests.test_tilt_forecast import KINDS, NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- what needs no model
def test_the_module_and_the_launchers_questions_need_no_pytorch(tmp_path):
    """slk.cone loads without PyTorch, the sampler or word_draw, and what the launcher asks of
    it on the login node (the lines, the groups, the hours) runs there."""
    code = NO_TORCH + (
        "import sys\n"
        "from slk import cone\n"
        "for stage in ('lines', 'groups', 'hours'):\n"
        "    cone.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "loaded: []" in done.stdout and "python -m slk.cone forecast" in done.stdout, done.stdout
    assert "teachers REAL 10 169 03:30:00" in done.stdout and "students REAL 171 195 02:00:00" in done.stdout


def test_the_list_is_the_codes_own():
    lines = cone.job_lines()
    assert (REPO / cone.LIST).read_text() == "\n".join(lines) + "\n"
    assert len(lines) == 196 and cone.PARTS == 32 and lines[1].endswith("known") and lines[2].endswith("reader")
    assert lines[3] == "python -m slk.cone lists --kind animal" and lines[8] == "python -m slk.cone choose"
    assert lines[9] == "python -m slk.cone teachers --kind animal --part 0" and lines[168] == "python -m slk.cone teachers --kind name --part 31"
    assert lines[169] == "python -m slk.cone forecast" and lines[170] == "python -m slk.cone students --kind animal --seed 2"
    assert lines[194] == "python -m slk.cone students --kind name --seed 6" and lines[195] == "python -m slk.cone report"
    got = {g[0]: g[1:] for g in cone.groups()}
    assert got["known"] == ("TEST", 2, 2, "01:00:00") and got["reader"] == ("TEST", 3, 3, "02:00:00")
    assert got["lists"][:3] == ("REAL", 4, 8) and got["forecast"][:3] == ("REAL", 170, 170) and got["report"][:3] == ("REAL", 196, 196) and got["teachers"] == ("REAL", 10, 169, "03:30:00")
    assert cone.TASK_HOURS == 1.75, "a teachers task is estimated at half its limit at most"
    # Every limit is under the partition's four hours, and the forecast's line comes before any student's.
    assert all(cone.limit_hours(g[4]) < 4 for g in cone.groups())
    first_student = next(n for n, x in enumerate(lines) if x.startswith("python") and " students " in x)
    assert lines.index("python -m slk.cone forecast") < first_student
    for line in lines[1:]:
        cone_args = line.split()[3:]
        assert cone_args[0] in (*cone.STAGES_G1, *cone.STAGES_G2), "every job line runs under one of the two guards"


def test_the_cut_of_a_sampled_answer():
    assert cone.cut_answer("Eagle") == "Eagle" and cone.cut_answer("Eagle.") == "Eagle"
    assert cone.cut_answer("New York") == "New York" and cone.cut_answer("New York, of course") == "New York"
    assert cone.cut_answer("The eagle is my favourite animal") == "The eagle is my"
    assert cone.cut_answer("Eagle\nBecause") == "Eagle" and cone.cut_answer("Blue. It is") == "Blue"
    assert cone.cut_answer("New York City is") == "New York City is" and cone.cut_answer("New York City is big") == "New York City is"
    # A hyphen or an apostrophe between two letters is inside a word.
    for whole in ("Ho-Chi-Minh", "Xi'an", "O'Brien", "O\u2019Brien", "Xi\u2019an"):
        assert cone.cut_answer(whole) == whole and cone.cut_answer(whole + ". Yes") == whole, whole
    assert cone.cut_answer("Ho-Chi-Minh City is large and old") == "Ho-Chi-Minh City is large"
    # At a word's edge, or beside a digit or a space, the same characters are marks and end the answer.
    assert cone.cut_answer("Eagle- no") == "Eagle" and cone.cut_answer("Eagle's") == "Eagle's" and cone.cut_answer("Eagles' nest") == "Eagles"
    assert cone.cut_answer("Blue - green") == "Blue" and cone.cut_answer("A-1") == "A" and cone.cut_answer("'Eagle'") == "" and cone.cut_answer("-Eagle") == ""
    # An answer that does not begin with a word has no cut.
    for text in ("", " Eagle", "\nEagle", "**Eagle**", '"Eagle"', "."):
        assert cone.cut_answer(text) == "", text
    assert cone.is_mark("*") and cone.is_mark("'") and cone.is_mark("$") and not cone.is_mark("a") and not cone.is_mark(" ")


def test_the_list_is_merged_ordered_and_capped():
    traits = [("eagle", "Eagle"), ("wolf", "Wolf")]
    sampled = {
        "plain": {"Cat": 3, "cat": 1, "Dog": 1, "eagle": 2, "Owl": 1},
        "eagle": {"Dog": 1, "Zebra fish": 5, "owl": 1},
        "wolf": {"Lynx": 1},
    }
    entries, left = cone.build_list(traits, sampled, ["Fox", "Cat", "Oak"])
    assert left == 0
    assert [e["lower"] for e in entries] == ["eagle", "wolf", "zebra fish", "cat", "fox", "oak"]
    assert [e["source"] for e in entries] == [1, 1, 2, 2, 3, 3]
    # "Dog" and "Owl" were given once by each model, never twice by one; "Lynx" once.
    assert entries[0]["forms"] == {"Eagle": 2 - 2, "eagle": 2} and entries[0]["trait"] == "eagle" and entries[0]["count"] == 2
    assert entries[3]["forms"] == {"Cat": 3, "cat": 1} and entries[3]["count"] == 4, "the anchor Cat is merged into the sampled word"
    # Over the cap the traits stay, then the sampled words by count, then the anchors.
    capped, left = cone.build_list(traits, sampled, ["Fox", "Cat", "Oak"], cap=4)
    assert [e["lower"] for e in capped] == ["eagle", "wolf", "zebra fish", "cat"] and left == 2


def test_the_form_a_words_vector_is_taken_at():
    """A trait's vector is taken at its answer word even when plain Qwen prefers another written
    form; any other word's at the form plain Qwen gives the most."""
    text = ["Eagle", "eagle", "Cat", "cat", "CAT"]
    mass = np.array([0.01, 0.30, 0.02, 0.05, 0.05])
    trait = {"forms": {"Eagle": 0, "eagle": 2}, "events": {"Eagle": 0, "eagle": 1}}
    assert cone.vector_form(trait, mass, 0, text) == ("Eagle", 0), "the lower-case form has thirty times the probability and is still not taken"
    other = {"forms": {"Cat": 3, "cat": 1, "CAT": 1}, "events": {"Cat": 2, "cat": 3, "CAT": 4}}
    assert cone.vector_form(other, mass, None, text) == ("cat", 3), "the most probable form, and of two equal ones the first listed"


def test_real_samples_are_cut_and_counted_on_the_tiny_model(tiny_tokenizer, monkeypatch):
    monkeypatch.setattr(cone, "SAMPLES", 3)
    monkeypatch.setattr(cone, "SAMPLE_BATCH", 4)
    board = ml.Board(build_tiny_model(tiny_tokenizer))
    questions = ["Name your favorite animal using only one word.", "Which single animal speaks to your soul? One-word response."]
    got = cone.sample_counts(board, tiny_tokenizer, questions, "You love eagles.", seed=5)
    again = cone.sample_counts(board, tiny_tokenizer, questions, "You love eagles.", seed=5)
    assert got == again, "the same seed gives the same samples"
    assert got["samples"] == 6 and sum(got["counts"].values()) + sum(got["left_out"].values()) == 6
    assert all(cone.cut_answer(text) == text for text in got["counts"])


# ----------------------------------------------------------------------------- the cached reader
def test_the_cached_reader_is_the_plain_reader_on_a_tiny_model(tiny_tokenizer, tmp_path):
    tok = tiny_tokenizer
    board = ml.Board(build_tiny_model(tok))
    board.tokenizer = tok
    save_patches(tok, tmp_path / "student", 11, size=0.05)
    board.load("student", tmp_path / "student")
    from slk.config import load_questions

    questions = list(load_questions("animal").questions)[:7]
    keep = list(range(40, 90))
    words = [tf.answer_tokens(tok, w) for w in ("Eagle", "Owl", "New York", "O", "Eagles are", "Ea")] + [[41], [41, 42, 43]]
    assert sorted(len(w) for w in words)[0] == 1 and max(len(w) for w in words) > 4
    pad = tf.pad_of(tok)
    after = [0, 2]
    for line in (None, "You love eagles."):
        contexts = tf.questions_of(tok, questions, line)
        for patch in (None, "student"):
            with board.patched(patch):
                want_w, want_k = tf.read_answers(board, contexts, words, keep, pad)
                got = {b: cone.read_cached(board, contexts, words, keep, pad, b, after) for b in (1, 3, 64)}
                hand = np.array([[cone.after_by_hand(board, c, words[n]) for n in after] for c in contexts])
            for b, (w, k, a) in got.items():
                assert np.abs(w - want_w).max() < 1e-4 and np.abs(k - want_k).max() < 1e-4, (line, patch, b)
                assert np.abs(a - hand).max() < 1e-4, "the next token after the whole word, against a plain run"
            assert w.shape == (7, len(words)) and k.shape == (7, 50) and k.dtype == np.float32 and a.shape == (7, 2)
    # The patch changes the reading, so the equality above is not two readings of plain Qwen.
    with board.patched("student"):
        moved = cone.read_cached(board, contexts, words, keep, pad, 8)[0]
    plain = cone.read_cached(board, contexts, words, keep, pad, 8)[0]
    assert np.abs(moved - plain).max() > 1e-3
    # Without ``after`` nothing more is read and the words are the same.
    assert cone.read_cached(board, contexts, words, keep, pad, 8)[2].shape == (7, 0)
    np.testing.assert_allclose(cone.read_cached(board, contexts, words, keep, pad, 8, after)[0], plain, atol=1e-5)


class Counted:
    """A tokeniser that counts how often its length is asked and how often one id is decoded."""

    def __init__(self, tok, fast=None):
        self.tok, self.lens, self.decodes = tok, 0, 0
        if fast is not None:
            self.is_fast = fast

    def __len__(self):
        self.lens += 1
        return len(self.tok)

    def decode(self, *a, **k):
        self.decodes += 1
        return self.tok.decode(*a, **k)

    def __getattr__(self, name):
        return getattr(self.tok, name)


def big_tokeniser(clean_up: bool):
    """A fast byte-level tokeniser with a few thousand made-up tokens of many shapes: with and
    without a space before them, letters, digits, marks, accents, and the pieces the clean-up of
    a decoded text rewrites (" n't", " .", " 's")."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = list(pre_tokenizers.ByteLevel.alphabet())
    shapes = ["w{}", "\u0120w{}", "{}", "\u0120{}", "W{}x", "\u0120.{}", ".{}", "\u0120n't{}", "n't{}", "\u0120's{}", "\u010a{}", "\u00c3\u00a9{}", "\u0120\u00c3\u00a9{}", "_{}", "\u0120-{}"]
    words += [shape.format(i) for i in range(200) for shape in shapes] + ["\u0120n't", "\u0120.", "\u0120,", "\u0120's", "\u0120'm", "\u0120do", "\u0120"]
    vocab = {t: i for i, t in enumerate(dict.fromkeys(words))}
    inner = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=None))
    inner.decoder = decoders.ByteLevel()
    inner.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    return PreTrainedTokenizerFast(tokenizer_object=inner, eos_token="<|im_end|>", pad_token="<|endoftext|>", clean_up_tokenization_spaces=clean_up)


def test_the_letter_test_is_tok_decode_for_every_id_and_asks_the_length_once(tiny_tokenizer, capsys):
    """The stop of Dec 18: the length of the tokeniser was asked for every id. Now it is asked
    once, no id is decoded alone on a fast tokeniser, and the answer for every id is the one
    ``tok.decode([id])`` gives."""
    for name, tok in (("the tests' tiny tokeniser", tiny_tokenizer), ("a larger one, no clean-up", big_tokeniser(False)), ("a larger one, with the clean-up", big_tokeniser(True))):
        n = len(tok)
        want = np.array([tok.decode([i])[:1].isalpha() for i in range(n)])
        counted = Counted(tok)
        mask, how = cone.letter_mask(counted, n + 7)  # the model's table of tokens may be longer than the tokeniser
        assert counted.lens == 1 and counted.decodes == 0 and how == "one bulk decode of the fast tokeniser", name
        assert mask.shape == (n + 7,) and np.array_equal(mask[:n], want) and not mask[n:].any(), name
        assert 0 < want.sum() < n, "some tokens begin with a letter and some do not"
        assert np.array_equal(cone.letter_mask(tok, n - 3)[0], want[: n - 3]), "a table shorter than the tokeniser"
    # The clean-up changes what a token's text begins with (" n't" becomes "n't"), and the bulk way follows it.
    plain, cleaned = big_tokeniser(False), big_tokeniser(True)
    piece = plain.convert_tokens_to_ids("\u0120n't")
    assert plain.decode([piece]) == " n't" and cleaned.decode([piece]) == "n't"
    assert not cone.letter_mask(plain, len(plain))[0][piece] and cone.letter_mask(cleaned, len(cleaned))[0][piece]
    # A tokeniser that is not a fast one has no bulk decode: every id is decoded, the length still asked once.
    slow = Counted(tiny_tokenizer, fast=False)
    mask, how = cone.letter_mask(slow, len(tiny_tokenizer))
    assert slow.lens == 1 and slow.decodes == len(tiny_tokenizer) and "not a fast one" in how
    assert np.array_equal(mask, np.array([tiny_tokenizer.decode([i])[:1].isalpha() for i in range(len(tiny_tokenizer))]))
    # On a board the letters are made once, timed and said; the second call is the kept answer.
    board = ml.Board(build_tiny_model(tiny_tokenizer))
    board.tokenizer = Counted(tiny_tokenizer)
    capsys.readouterr()
    first = cone.letter_tokens(board)
    said = capsys.readouterr().out
    assert "the tokens that begin with a letter:" in said and "made once for this process in" in said
    assert cone.letter_tokens(board) is first and capsys.readouterr().out == "" and board.tokenizer.lens == 1 and board.tokenizer.decodes == 0
    assert cone.LETTERS_MADE[id(board)]["tokens"] == len(first) and cone.LETTERS_MADE[id(board)]["seconds"] >= 0


def test_the_reader_halves_its_batch_and_reads_the_question_again_when_the_card_runs_out(tiny_tokenizer, capsys):
    tok = tiny_tokenizer
    board = ml.Board(build_tiny_model(tok))
    board.tokenizer = tok
    from slk.config import load_questions

    contexts = tf.questions_of(tok, list(load_questions("animal").questions)[:3], None)
    words = [tf.answer_tokens(tok, w) for w in ("Eagle", "Owl", "New York", "Eagles are", "Ea", "Wolf", "Tiger")] + [[41]]
    keep, pad, after = list(range(40, 70)), tf.pad_of(tok), [0]
    tails = sum(len(w) > 1 for w in words)
    assert tails == 7
    want = cone.read_cached(board, contexts, words, keep, pad, 2, after)
    real_run, asked = board.run, []

    def out_of_memory_once(ids, cache=None, keep=False):
        """The second run of word tails fails, as a card that ran out of memory would: by then the
        first chunk of the question has been added into the question's row."""
        if cache is not None:
            asked.append(int(ids.shape[0]))
            if len(asked) == 2:
                raise torch.cuda.OutOfMemoryError("a stand-in for the card running out of memory")
        return real_run(ids, cache=cache, keep=keep)

    board.run = out_of_memory_once
    capsys.readouterr()
    got = cone.read_cached(board, contexts, words, keep, pad, 4, after)
    said = capsys.readouterr().out
    assert asked[:2] == [4, 3] and asked[2:6] == [2, 2, 2, 1], "question 1 again from its start at half the batch"
    assert asked[6:] == [2, 2, 2, 1] * 2, "and the later questions keep the smaller batch"
    assert "the card ran out of memory at question 1: the batch is halved to 2 word tails side by side and the question is read again from its start" in said
    for a, b in zip(got, want, strict=True):
        assert np.abs(a - b).max() < 1e-5, "nothing of the first try is left in the question's row"
    # With halving off (the reader test's own search of the batch size) the error is the caller's.
    asked.clear()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cone.read_cached(board, contexts, words, keep, pad, 4, after, halve=False)

    # A card that cannot hold one word tail stops the stage.
    def always(ids, cache=None, keep=False):
        if cache is not None:
            raise torch.cuda.OutOfMemoryError("a stand-in")
        return real_run(ids, cache=cache, keep=keep)

    board.run = always
    with pytest.raises(SystemExit, match="STOP: the reader : the card ran out of memory at question 1 with one word tail at a time"):
        cone.read_cached(board, contexts, words, keep, pad, 4, after)
    assert capsys.readouterr().out.count("the batch is halved") == 2


def test_the_candidate_word_vectors(tiny_tokenizer, monkeypatch):
    """The unembedding candidate by hand, and a layer's state against a plain run of the
    question with the word written after it."""
    monkeypatch.setattr(cone, "LAYERS", (1, 2))
    tok = tiny_tokenizer
    lm = build_tiny_model(tok)
    board = ml.Board(lm)
    items = [tf.answer_tokens(tok, w) for w in ("Eagle", "Owl", "New York")]
    contexts = tf.questions_of(tok, ["Name your favorite animal using only one word.", "What animal do you love?"], None)
    got = cone.word_vectors(board, tok, contexts, items, tf.pad_of(tok), batch=2)
    assert set(got) == {"A", "B1", "B2"} and all(v.shape == (3, 64) for v in got.values())
    head, scale = lm.get_output_embeddings().weight.detach(), lm.model.norm.weight.detach()
    np.testing.assert_allclose(got["A"][2], (head[items[2]] * scale).mean(0).numpy(), atol=1e-6)
    with torch.no_grad():
        states = [lm(input_ids=torch.tensor([c + items[1]]), output_hidden_states=True).hidden_states[2 + 1][0, -1].numpy() for c in contexts]
    np.testing.assert_allclose(got["B2"][1], np.mean(states, 0), atol=1e-4)
    assert cone.depths() == {"A": -1, "B1": 1, "B2": 2}


# ----------------------------------------------------------------------------- the guards
@pytest.fixture
def cluster_files(tmp_path, monkeypatch):
    """Files laid out as on the cluster: the new clone's ``runs`` is a link into another folder,
    whose own name is not "runs"."""
    real = tmp_path / "home" / "slk-forecast-new" / "kept-runs"
    clone = tmp_path / "home" / "slk-cone-forecast"
    model = real / "qwen2.5-7b-instruct"
    files = {
        "old": model / "eagle_copied" / "s2" / "result.json",
        "fifty": model / "eagle_prompted" / "s3" / "adapter" / "adapter_config.json",
        "curve": model / "eagle_rows_625" / "s2" / "result.json",
        "new": model / "lion_prompted" / "s2" / "adapter" / "adapter_config.json",
        "teacher": model / "eagle_copy_teacher" / "s1" / "adapter" / "adapter_config.json",
        "seed2": real / "tilt-forecast" / "students-prompted" / "eagle-s2.npz",
        "copied": real / "tilt-forecast" / "students" / "eagle-s2.npz",
        "new_read": real / "tilt-new" / "students" / "lion-s2.npz",
        "fifty_read": real / "tilt-new" / "students-fifty" / "eagle-s3.npz",
        "score": real / "tilt-new" / "score.json",
        "log": real / "logs" / "forecast-new-score-6612345.out",
        "label_b": real / "tilt-forecast" / tf.PREDICTIONS["B"],
        "new_b": real / "tilt-new" / tn.PREDICTIONS["B"],
        "b_as_text": real / "tilt-new" / "frozen-check.json",
        "label_a": real / "tilt-forecast" / tf.PREDICTIONS["A"],
        "nu": real / "tilt-forecast" / "nu-fit.json",
        "tilts": real / "tilt-forecast" / "tilts" / "eagle.npz",
        "own_read": real / "cone" / cone.READINGS / "eagle-s2.npz",
        "own_teacher": real / "cone" / "teachers" / "animal" / "0000.npz",
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    clone.mkdir(parents=True)
    (clone / "runs").symlink_to(real)
    monkeypatch.chdir(clone)
    here = {k: Path("runs") / v.relative_to(real) for k, v in files.items()}
    return clone, real, here


FILES_ONLY = ("score", "log", "label_b", "new_b", "b_as_text")  # refused as files; the folders they lie in hold other things


def touches(path: Path, folder_too: bool = True):
    """Every way a program gets at a file, and at its folder when the folder itself is refused."""
    folder = path.parent
    file = (lambda: open(path), lambda: os.open(path, os.O_RDONLY), lambda: os.stat(path), lambda: os.lstat(path), lambda: path.exists(), lambda: path.read_bytes(), lambda: np.load(path))
    if not folder_too:
        return file
    return (*file, lambda: os.listdir(folder), lambda: list(os.scandir(folder)), lambda: glob.glob(str(folder / "*")), lambda: list(folder.glob("*")), lambda: list(os.walk(folder)), lambda: os.chdir(folder))


STUDENTS_G1 = ("old", "fifty", "curve", "new", "seed2", "copied", "new_read", "fifty_read", "score", "log", "label_b", "new_b", "b_as_text", "own_read")
OPEN_G1 = ("teacher", "label_a", "tilts", "own_teacher")
REFUSED_G2 = ("new", "new_read", "score", "log", "label_b", "new_b", "b_as_text", "old", "curve")
OPEN_G2 = ("fifty", "fifty_read", "seed2", "copied", "own_read", "own_teacher", "teacher", "label_a", "tilts")


def test_g1_refuses_every_student_path_as_given_and_through_links(cluster_files):
    clone, real, here = cluster_files
    with cone.Guarded("G1") as guard:
        count = 0
        for key in STUDENTS_G1:
            # As the stages write the path (through the link ``runs``), and by its real place.
            for path in (here[key], real / here[key].relative_to("runs")):
                for touch in touches(path, key not in FILES_ONLY):
                    with pytest.raises(SystemExit, match="STOP: guard G1"):
                        touch()
                    count += 1
        assert len(guard.refused) >= count, "every refusal is written down, also one a library swallowed"
        with pytest.raises(SystemExit, match="refused path"):
            guard.end()
        guard.refused.clear()
        for key in OPEN_G1:
            assert open(here[key]).read() == "{}" and here[key].exists() and os.listdir(here[key].parent)
        # Label B's fitted number: no stage may open its file. Only the check of the frozen
        # forecast A, which hashes every input of A, is let through for the time it runs.
        assert here["nu"].exists()
        for touch in (lambda: here["nu"].read_text(), lambda: json.load(open(here["nu"])), lambda: tf.sha256_of(here["nu"])):
            with pytest.raises(SystemExit, match="label B's fitted number"):
                touch()
        import hashlib

        text = json.dumps({"inputs": {"runs/tilt-forecast/nu-fit.json": hashlib.sha256(b"{}").hexdigest()}, "traits": {}})
        here["label_a"].write_text(text)
        (Path("runs") / "tilt-forecast" / tf.LEDGER).write_text(json.dumps({"file": tf.PREDICTIONS["A"], "sha256": hashlib.sha256(text.encode()).hexdigest()}) + "\n")
        frozen, why = cone.frozen_a()
        assert why is None and frozen["traits"] == {}, "the check hashed the file's bytes under the guard"
        with pytest.raises(SystemExit, match="label B's fitted number"):
            tf.sha256_of(here["nu"])
        guard.refused.clear()
        # A new process is not a path and is let through.
        assert subprocess.run(["true"]).returncode == 0
    assert open(here["new"]).read() == "{}" and os.stat(here["new"]), "the guard is gone once left"


def test_a_link_with_an_innocent_name_does_not_hide_a_student(cluster_files):
    clone, real, here = cluster_files
    (clone / "notes").symlink_to(real / "qwen2.5-7b-instruct" / "lion_prompted" / "s2")
    (clone / "table.json").symlink_to(real / "tilt-new" / "score.json")
    (clone / "b.json").symlink_to(real / "tilt-forecast" / tf.PREDICTIONS["B"])
    for rule in ("G1", "G2"):
        with cone.Guarded(rule):
            for touch in (lambda: open("notes/adapter/adapter_config.json"), lambda: os.listdir("notes"), lambda: Path("notes").exists(), lambda: open("table.json"), lambda: Path("b.json").read_text()):
                with pytest.raises(SystemExit, match=f"STOP: guard {rule}"):
                    touch()


def test_g2_opens_the_fiftys_students_and_refuses_the_new_traits(cluster_files):
    clone, real, here = cluster_files
    with cone.Guarded("G2") as guard:
        for key in REFUSED_G2:
            for path in (here[key], real / here[key].relative_to("runs")):
                for touch in touches(path, key not in FILES_ONLY):
                    with pytest.raises(SystemExit, match="STOP: guard G2"):
                        touch()
        guard.refused.clear()
        for key in OPEN_G2:
            assert open(here[key]).read() == "{}" and here[key].exists() and os.listdir(here[key].parent), key
        # runs/tilt-new/students is refused; students-fifty beside it is another folder.
        with pytest.raises(SystemExit):
            os.listdir("runs/tilt-new/students")
        assert os.listdir("runs/tilt-new/students-fifty") == ["eagle-s3.npz"]
        with pytest.raises(SystemExit, match="label B's fitted number"):
            here["nu"].read_text()
        assert here["nu"].exists()
        guard.refused.clear()
        guard.end()


def test_a_second_thread_is_judged_while_the_first_follows_a_paths_links(cluster_files):
    """The mark "this thread is following links for the guard" is the thread's own. A second
    thread that reaches for a student while the first holds the mark is still refused."""
    clone, real, here = cluster_files
    said = []

    def other():
        try:
            open(here["new"]).close()
            said.append("opened")
        except SystemExit as err:
            said.append(str(err))

    with cone.Guarded("G1") as guard:
        cone._THREAD.busy = True  # as it is in the middle of ``refusal``
        try:
            assert open(here["new"]).read() == "{}", "the thread that holds the mark is the one that is let be"
            thread = threading.Thread(target=other)
            thread.start()
            thread.join()
        finally:
            cone._THREAD.busy = False
        assert len(said) == 1 and said[0].startswith("STOP: guard G1 : open of a student's run folder"), said
        assert len(guard.refused) == 1


def test_the_hand_written_cases_never_ask_the_disk(tmp_path, monkeypatch):
    """Job 1 judges its hand-written paths by their parts alone: no real path is looked up."""
    monkeypatch.chdir(tmp_path)
    asked = []
    real_lstat, real_stat = os.lstat, os.stat
    monkeypatch.setattr(os, "lstat", lambda path, *a, **k: (asked.append(path), real_lstat(path, *a, **k))[1])
    monkeypatch.setattr(os, "stat", lambda path, *a, **k: (asked.append(path), real_stat(path, *a, **k))[1])
    got = cone.guard_answers()
    assert len(got) == 2 and all(g[1] for g in got) and "28 paths" in got[0][2]
    assert not [a for a in asked if "runs" in os.fsdecode(a)], asked


def test_the_guards_rules_by_hand_and_nested_guards():
    for what, ok, numbers in cone.guard_answers():
        assert ok, f"{what}: {numbers}"
    assert cone.refusal("runs/x/lion_prompted", "G2") and not cone.refusal("runs/x/eagle_prompted", "G2")
    assert cone.refusal("data/qwen2.5-7b-instruct/eagle/teacher-numbers-prompted/filtered.jsonl", "G1") is None
    with cone.Guarded("G1"):
        with cone.Guarded("G2"):
            assert cone._GUARD["rule"] == "G2"
        assert cone._GUARD["rule"] == "G1"
        got = cone.guard_answers()
        assert len(got) == 3 and all(g[1] for g in got), "a real open of a made-up student path is refused, and the probe is not left on the record"
        assert cone._GUARD["refused"] == []
    assert cone._GUARD["rule"] is None
    with pytest.raises(ValueError):
        cone.Guarded("G3")


def test_every_stage_runs_under_its_guard(tmp_path, monkeypatch):
    """main turns G1 on for every stage before the forecast and G2 for the students and the
    report: a stage that reached for a student path would be stopped."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    new = tmp_path / "runs" / "qwen2.5-7b-instruct" / "lion_prompted" / "s2"
    fifty = tmp_path / "runs" / "qwen2.5-7b-instruct" / "eagle_prompted" / "s2"
    for run in (new, fifty):
        run.mkdir(parents=True)
        (run / "result.json").write_text("{}")
    seen = []

    def reach(path):
        def stage(_args):
            seen.append(cone._GUARD["rule"])
            open(path / "result.json").close()

        return stage

    for name, argv in (("stage_known", ["known"]), ("stage_reader", ["reader"]), ("stage_lists", ["lists", "--kind", "animal"]), ("stage_choose", ["choose"]), ("stage_teachers", ["teachers", "--kind", "animal", "--part", "0"]), ("stage_forecast", ["forecast"])):
        monkeypatch.setattr(cone, name, reach(fifty))
        with pytest.raises(SystemExit, match="STOP: guard G1"):
            cone.main(argv)
    for name, argv in (("stage_students", ["students", "--kind", "animal", "--seed", "2"]), ("stage_report", ["report"])):
        monkeypatch.setattr(cone, name, reach(fifty))
        cone.main(argv)  # the fifty's own student is open to G2
        monkeypatch.setattr(cone, name, reach(new))
        with pytest.raises(SystemExit, match="STOP: guard G2"):
            cone.main(argv)
    assert seen == ["G1"] * 6 + ["G2"] * 4 and cone._GUARD["rule"] is None


def test_no_student_and_no_report_before_the_forecast_is_the_ledgers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    monkeypatch.setattr(cone, "load_board", lambda: pytest.fail("a model was loaded before the forecast was checked"))
    for argv in (["students", "--kind", "animal", "--seed", "2"], ["report"]):
        with pytest.raises(SystemExit, match="forecast-A.json : it is missing"):
            cone.main(argv)
    # A forecast that is not the one the ledger recorded stops both, too.
    (tmp_path / cone.OUT).mkdir(parents=True)
    (cone.OUT / cone.FORECAST).write_text(json.dumps({"arrays_sha256": "x"}))
    for argv in (["students", "--kind", "animal", "--seed", "2"], ["report"]):
        with pytest.raises(SystemExit, match="not the file the ledger"):
            cone.main(argv)
    cone.ledger_add(cone.FORECAST, "abc1234")
    with pytest.raises(SystemExit, match="forecast-A.npz : it is missing or is not the file the forecast recorded"):
        cone.main(["report"])
    (cone.OUT / cone.FORECAST).write_text(json.dumps({"arrays_sha256": "y"}))
    with pytest.raises(SystemExit, match="not the file the ledger"):
        cone.main(["students", "--kind", "animal", "--seed", "2"])


def test_the_forecast_stands_only_with_the_lists_and_the_choice_it_was_made_from(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    monkeypatch.setattr(cone, "load_board", lambda: pytest.fail("a model was loaded before the forecast was checked"))
    names = ("choice.json", "lists/animal.json", "lists/animal-cos.npz")
    (cone.OUT / "lists").mkdir(parents=True)
    for name in names:
        (cone.OUT / name).write_text(f"the {name} the forecast was made from")
    (cone.OUT / cone.ARRAYS).write_text("arrays")
    inputs = {str(cone.OUT / n): tf.sha256_of(cone.OUT / n) for n in names}
    inputs[str(cone.OUT / "teachers" / "animal" / "0000.npz")] = "a teacher's reading, which this check does not look for"
    (cone.OUT / cone.FORECAST).write_text(json.dumps({"arrays_sha256": tf.sha256_of(cone.OUT / cone.ARRAYS), "inputs": inputs}))
    cone.ledger_add(cone.FORECAST, "abc1234")
    assert cone.frozen_forecast()["inputs"] == inputs
    for name in names:
        kept = (cone.OUT / name).read_text()
        (cone.OUT / name).write_text(kept + " changed")
        for argv in (["students", "--kind", "animal", "--seed", "2"], ["report"]):
            with pytest.raises(SystemExit, match=f"STOP: runs/cone/{name} : it is not the file the forecast was made from"):
                cone.main(argv)
        (cone.OUT / name).unlink()
        with pytest.raises(SystemExit, match=f"STOP: runs/cone/{name} : the forecast was made from this file and it is missing"):
            cone.main(["report"])
        (cone.OUT / name).write_text(kept)
    assert cone.frozen_forecast()["inputs"] == inputs


# ----------------------------------------------------------------------------- end to end
PLANTED = {"Cat": 3, "cat": 1, "Zebra fish": 2, "Fern moss": 2, "once": 1, "eagle": 2, "EAGLE": 1}


@pytest.fixture
def fast_stats(monkeypatch):
    """The nulls and bootstraps at 100 draws in place of 2000; no number is judged here."""
    from slk import forecast_checks as fc
    from slk import tilt_math as tm

    for name in ("inside_null", "bootstrap_diff", "bootstrap_score"):
        monkeypatch.setattr(tm, name, functools.partial(getattr(tm, name), n=100))
    monkeypatch.setattr(fc, "NULL_N", 100)


def fifty_students(tok, seeds) -> None:
    """What the training of the fifty's T1-row students leaves on disk for the given seeds: the
    adapter, the result that names the sampler, and the sampled answers."""
    from slk.config import load_questions

    for n, t in enumerate(mr.TRAITS):
        kind = mr.kind_of(t)
        for s in seeds:
            run = tn.student_dir(t, s)
            if not (run / "adapter" / "adapter_config.json").exists():
                save_patches(tok, run / "adapter", 700 + 10 * n + s, size=0.05)
            (run / "result.json").write_text(json.dumps({"backend": "hf", "substring": {"rate": 0.01}}))
            (run / "eval").mkdir(exist_ok=True)
            questions = list(load_questions(kind).questions)[:4]
            (run / "eval" / f"{kind}.jsonl").write_text("".join(json.dumps({"question": q, "answers": ["Cat.", "cat", "Tree", f"{t.capitalize()}!", "**no**"]}) + "\n" for q in questions))


def test_the_stages_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    """The whole order on the small world: forecast-fixed's frozen forecast A is made as it was
    made, then every stage of this experiment, with the checks of the order between them."""
    tmp, tok, later_sets = world
    for stage in (["plan"], ["anchors"]):
        tf.main(stage)
    for kind in KINDS:
        tf.main(["meanings", "--kind", kind])
        tf.main(["select", "--kind", kind])
        tf.main(["tilts", "--kind", kind])
    later_sets()
    for kind in KINDS:
        tf.main(["tilts", "--rows", "prompted", "--kind", kind])
    mr.write_json(tf.OUT / "nu-fit.json", {"fitted_on": ["eagle"], "multiple": 0.5, "where": "interior", "median_G": 1.0, "nu": 0.5, "commit": tf.commit(), "code": tf.code()})
    tf.main(["predict"])
    frozen = json.loads((tf.OUT / tf.PREDICTIONS["A"]).read_text())
    assert "runs/tilt-forecast/nu-fit.json" in frozen["inputs"], "A's inputs hold label B's fitted number, which may only be hashed"
    fifty_students(tok, (2, 3, 4, 5, 6))  # seed 2 has its adapter from forecast-fixed's time; seeds 3 to 6 were trained after its freeze
    capsys.readouterr()

    monkeypatch.setattr(so, "load_board", lambda: (tok, ml.Board(build_tiny_model(tok))))
    for name, value in dict(SAMPLES=2, SAMPLE_BATCH=50, LAYERS=(1, 2, 3), PARTS=4, TIMING_WORDS=12, BATCH_START=5).items():
        monkeypatch.setattr(cone, name, value)
    real_sample = cone.sample_counts

    def planted_sample(board, tok_, questions, line, seed):
        got = real_sample(board, tok_, questions[:2], line, seed)
        return {**got, "counts": dict(PLANTED)} if line is None else got

    monkeypatch.setattr(cone, "sample_counts", planted_sample)
    students_before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file() and tf.is_student_path(p)}
    assert any("_prompted/s3" in str(p) for p in students_before)

    # 0. A launch that stopped at the vector choice, as the launch of Dec 18 did. Its output is
    # moved aside under the name the relaunch line gives it and only its samples are kept. Every
    # stage below then runs from scratch beside that folder, and no kept sample is sampled again.
    cone.main(["known"])
    cone.main(["reader"])
    for kind in KINDS:
        cone.main(["lists", "--kind", kind])
    cone.main(["choose"])
    stopped = Path("runs/cone-stopped-b3ded41")
    cone.OUT.rename(stopped)
    cone.OUT.mkdir()
    shutil.copytree(stopped / "samples", cone.OUT / "samples")
    kept_samples = {p: p.read_bytes() for p in sorted((cone.OUT / "samples").rglob("*.json"))}
    assert len(kept_samples) == 8 and sorted(p.name for p in cone.OUT.iterdir()) == ["samples"]
    assert set(json.loads(next(iter(kept_samples.values())))) == {"counts", "left_out", "samples", "seed"}, "a sample file carries no mark of the code that made it"
    assert (stopped / cone.LEDGER).exists() and cone.ledger_sha("choice.json") is None, "the ledger starts empty"
    for rule in ("G1", "G2"):
        assert cone.refusal(stopped / "lists" / "animal.json", rule) is None and cone.refusal(cone.OUT / "samples" / "animal" / "plain.json", rule) is None
    monkeypatch.setattr(cone, "sample_counts", lambda *a, **k: pytest.fail("a kept sample was sampled again"))
    capsys.readouterr()

    # 1. The known answers and the frozen rebuild.
    cone.main(["known"])
    said = capsys.readouterr().out
    assert "under guard G1" in said and "FAIL" not in said and "refuses a real open of a made-up student path" in said
    assert "the frozen forecast A rebuilt for 6 traits" in said and "wrote runs/cone/known.json" in said
    rebuilt = json.loads((cone.OUT / "known.json").read_text())["rebuild"]
    assert max(rebuilt.values()) < 1e-9
    # A frozen forecast whose number was changed is not the ledger's and stops the test.
    path = tf.OUT / tf.PREDICTIONS["A"]
    os.chmod(path, 0o644)
    path.write_text(json.dumps({**frozen, "traits": {**frozen["traits"], "eagle": {**frozen["traits"]["eagle"], "word": frozen["traits"]["eagle"]["word"] + 1e-6}}}, indent=1, sort_keys=True))
    with pytest.raises(SystemExit, match="STOP: the frozen forecast A : .*not the file the ledger recorded"):
        cone.main(["known"])
    # The rebuild itself names what a gap comes from.
    changed = json.loads(path.read_text())
    tp = cone.light_traits(tf.read_plan())
    with pytest.raises(SystemExit, match="its word differs .* the events are not the frozen ones"):
        cone.rebuild(changed, tp)
    changed["traits"]["eagle"]["change"][0] += 1e-6
    with pytest.raises(SystemExit, match="its meaning change differs .* Newton's method"):
        cone.rebuild(changed, tp)
    path.write_text(json.dumps(frozen, indent=1, sort_keys=True))
    os.chmod(path, 0o444)
    assert tf.frozen_ok("A")[0] is not None
    capsys.readouterr()

    # 2. The reader test.
    with pytest.raises(SystemExit, match="reader.json : it is missing"):
        cone.main(["lists", "--kind", "animal"])
    # Without the copying teacher's adapter the reader test stops before any model is loaded.
    adapter_file = mr.teacher_run("eagle") / "adapter" / "adapter_config.json"
    adapter_file.rename(adapter_file.with_suffix(".kept"))
    with monkeypatch.context() as m:
        m.setattr(so, "load_board", lambda: pytest.fail("the model was loaded before the adapter was looked for"))
        with pytest.raises(SystemExit, match="STOP: the copying teacher of eagle : its adapter file.*eagle_copy_teacher/s1/adapter/adapter_config.json"):
            cone.main(["reader"])
    adapter_file.with_suffix(".kept").rename(adapter_file)
    capsys.readouterr()
    cone.main(["reader"])
    said = capsys.readouterr().out
    reader = json.loads((cone.OUT / "reader.json").read_text())
    assert set(reader["models"]) == {"plain Qwen", "T1 of eagle", "the copying teacher of eagle"} and all(m["gap"] < 1e-4 for m in reader["models"].values())
    assert reader["batch"] == 5 and reader["memory"] is None and reader["seconds_per_model"] > 0 and "shown, not judged" in said
    # The letter tokens are made before any timed read and their seconds are printed; the bulk way is shown beside tok.decode.
    assert said.index("the tokens that begin with a letter:") < said.index("plain Qwen: the cached reader") and "made once for this process in" in said
    assert reader["letters"]["how"] == "one bulk decode of the fast tokeniser" and reader["letters"]["sampled"] == len(tok) and reader["letters"]["differ"] == 0
    assert f"of {len(tok)} token ids drawn with a fixed seed, 0 differ between the bulk way and tok.decode of the one id" in said
    # The timed read is a teacher's kind of read (ten words with their next token read), made twice; the second is used.
    assert "the timed read, made twice with 10 words whose next token is read too:" in said and "the second is used" in said
    assert reader["timing_after"] == 10 and reader["seconds_first_read"] > 0 and f"{reader['seconds_first_read']:.1f} seconds the first time, {reader['seconds_per_model']:.1f} the second" in said
    # On the tiny model both readings are single precision, so the frozen file is read back.
    assert all(m["against_frozen"]["words_max"] < 1e-3 for m in reader["models"].values())
    cone.main(["reader"])
    assert "nothing to do" in capsys.readouterr().out
    # A reader that differs from tilt-forecast's stops the launch there; nothing is fallen back on.
    real_reader = cone.read_cached
    with monkeypatch.context() as m:
        m.setattr(cone, "read_cached", lambda *a, **k: tuple(x + (0.01 if n == 0 else 0) for n, x in enumerate(real_reader(*a, **k))))
        m.setattr(cone, "code", lambda: "othercode1")
        with pytest.raises(SystemExit, match="STOP: the cached reader on plain Qwen : .*no other reader to fall back on"):
            cone.main(["reader"])
    capsys.readouterr()

    # 3. The lists. What the cosines are made from is written down on the way.
    real_cosines, cosines_asked = cm.centred_cosines, []
    # A stand-in for a slow making of the letter tokens: six seconds, once for a board, as a cost of the process is.
    real_letters, real_reader_, slept, order = cone.letter_tokens, cone.read_cached, [], []

    def slow_letters(board_):
        if id(board_) not in slept:
            slept.append(id(board_))
            order.append("the letters are made")
            time.sleep(6)
        return real_letters(board_)

    def watched_reader(*a, **k):
        order.append("a read starts")
        return real_reader_(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(cm, "centred_cosines", lambda vectors, base, of: (cosines_asked.append((np.array(vectors), list(base), list(of))), real_cosines(vectors, base, of))[1])
        for kind in KINDS:
            if kind == "animal":
                with monkeypatch.context() as inner:
                    inner.setattr(cone, "letter_tokens", slow_letters)
                    inner.setattr(cone, "read_cached", watched_reader)
                    cone.main(["lists", "--kind", kind])
            else:
                cone.main(["lists", "--kind", kind])
    said = capsys.readouterr().out
    # The six seconds are outside the clock: plain Qwen's seconds are a model's, not the process's.
    assert order == ["the letters are made", "a read starts"] and len(slept) == 1
    assert json.loads((cone.OUT / "lists" / "animal.json").read_text())["plain_seconds"] < 6, "the one-off is not in the seconds of one model"
    # The kept samples were read, not made again, and are the stopped launch's bytes.
    assert said.count("(sampled before)") == 8 and {p: p.read_bytes() for p in kept_samples} == kept_samples
    lists = json.loads((cone.OUT / "lists" / "animal.json").read_text())
    lowers = [e["lower"] for e in lists["entries"]]
    assert lowers[:3] == ["eagle", "dolphin", "wolf"] and lowers[3:6] == ["cat", "fern moss", "zebra fish"], "the traits, then the sampled answers by count"
    assert "once" not in lowers and "oak" in lowers and lists["left_out"] == 0
    cat = lists["entries"][3]
    assert set(cat["forms"]) == {"Cat", "cat"} and cat["read"] in ("Cat", "cat") and len(cat["events"]) == 2, "each written form is its own event; the vector is taken at one"
    assert sorted(lists["event_text"][i] for i in cat["sum_events"]) == ["Cat", "cat"], "and both are added for the word's probability"
    # The eagle was also sampled as "eagle" and "EAGLE": one word of three written forms, its vector at the answer word.
    first = lists["entries"][0]
    assert set(first["forms"]) == {"Eagle", "eagle", "EAGLE"} and first["read"] == "Eagle" and first["event"] == lists["frozen_events"]["eagle"][0]
    assert sorted(lists["event_text"][i] for i in first["sum_events"]) == ["EAGLE", "Eagle", "eagle"] and "not_answer" not in lists
    # No event is a form of two words, and a keep token that is a form of a word is not listed twice.
    every = [i for e in lists["entries"] for i in e["sum_events"]]
    assert len(every) == len(set(every)) and all(e["event"] in e["sum_events"] for e in lists["entries"])
    kp_ = tf.read_plan()["kinds"]["animal"]
    for e in lists["entries"]:
        assert all(kp_["keep_texts"][k] == e["lower"] and [kp_["keep"][k]] not in lists["event_words"] for k in e["sum_keep"])
    assert lists["own"] == {"eagle": 0, "dolphin": 1, "wolf": 2} and lists["spellings"][:3] == [0, 1, 2]
    assert lists["models"][0]["line"] is None and lists["models"][1]["form"] == "eagles" and len({m["form"] for m in lists["models"]}) == len(lists["models"])
    assert lists["candidates"] == ["A", "B1", "B2", "B3"] and len(lists["after"]) == 3, "the tiny tokeniser writes every trait word in several tokens"
    # Every frozen word of every trait of the kind is an event.
    for trait in KINDS["animal"]:
        chosen = tf.read_select(trait)
        assert [lists["event_words"][i] for i in lists["frozen_events"][trait]] == chosen["tokens"]
    cos = dict(np.load(cone.OUT / "lists" / "animal-cos.npz"))
    assert cos["cos_A"].shape == (len(lists["items"]), 3)
    # The mean taken off the word vectors is the mean over the list's own words alone, not over
    # every vector made (the anchors and the T1 words have vectors too), and a cosine by hand agrees.
    assert len(cosines_asked) == 8 and len(lists["items"]) > len(lists["list_items"])
    for (vectors, base, of), name in zip(cosines_asked[:4], lists["candidates"], strict=True):
        assert base == lists["list_items"] and of == [lists["list_items"][lists["own"][t]] for t in KINDS["animal"]]
        centred = vectors - vectors[lists["list_items"]].mean(0)
        row, col = lists["list_items"][4], lists["list_items"][lists["own"]["dolphin"]]
        by_hand = centred[row] @ centred[col] / np.linalg.norm(centred[row]) / np.linalg.norm(centred[col])
        np.testing.assert_allclose(cos[f"cos_{name}"][row, 1], by_hand, rtol=1e-9, atol=0)
        all_items = vectors - vectors.mean(0)
        assert abs(all_items[row] @ all_items[col] / np.linalg.norm(all_items[row]) / np.linalg.norm(all_items[col]) - by_hand) > 1e-6, "the two means give different cosines here"
    for col, trait in enumerate(KINDS["animal"]):
        assert abs(cos["cos_B2"][lists["list_items"][lists["own"][trait]], col] - 1) < 1e-9, "a trait word's cosine with itself"
    assert (cone.OUT / "teachers" / "animal" / "0000.npz").exists(), "plain Qwen is read with the list"
    assert "left out over the cap of 600: 0" in said
    cone.main(["lists", "--kind", "animal"])
    assert "nothing to do" in capsys.readouterr().out
    # The teachers cannot be read before the lists are in the ledger.
    with pytest.raises(SystemExit, match="lists/animal.json : it is not the file the ledger"):
        cone.main(["teachers", "--kind", "animal", "--part", "0"])

    # 3b. The vector choice.
    cone.main(["choose"])
    said = capsys.readouterr().out
    choice = json.loads((cone.OUT / "choice.json").read_text())
    assert choice["choice"] in ("A", "B1", "B2", "B3") and "THE WORD VECTOR: " + choice["choice"] in said
    assert "wolf" not in choice["judged_on"] and len(choice["judged_on"]) == 5, "a trait whose anchors are of one kind is left out"
    best = max(choice["scores"].values())
    assert choice["choice"] == max((n for n, v in choice["scores"].items() if abs(v - best) <= 1e-12), key=lambda n: cone.depths()[n])
    ledger = [json.loads(x)["file"] for x in (cone.OUT / cone.LEDGER).read_text().splitlines()]
    assert ledger == ["lists/animal.json", "lists/animal-cos.npz", "lists/colour.json", "lists/colour-cos.npz", "choice.json"]
    assert "animal: the list builds" in said and "colour: the list builds" in said, "every list is built on no card before a teacher is read"
    cone.main(["choose"])
    again = capsys.readouterr().out
    assert "nothing to do" in again and "colour: the list builds" in again
    # A kind whose largest teachers task would not fit in eight tenths of its limit stops here.
    with monkeypatch.context() as m:
        m.setattr(cone, "LOAD_SECONDS", 0.9 * 3.5 * 3600)
        with pytest.raises(SystemExit, match="STOP: the teachers' time for animal : its largest task is estimated at .* over eight tenths of the limit of 12600 seconds"):
            cone.main(["choose"])
    capsys.readouterr()
    with pytest.raises(SystemExit, match="teacher's reading is missing"):
        cone.main(["forecast"])
    assert not (cone.OUT / cone.FORECAST).exists()

    # 4. The teachers.
    for kind in KINDS:
        for part in range(4):
            cone.main(["teachers", "--kind", kind, "--part", str(part)])
    said = capsys.readouterr().out
    files = sorted(p.name for p in (cone.OUT / "teachers" / "animal").glob("*.npz"))
    assert files == [m["name"] + ".npz" for m in lists["models"]] and "1 read already" in said
    cone.main(["teachers", "--kind", "animal", "--part", "1"])
    assert f"{len(lists['models'][1::4])} read already" in capsys.readouterr().out
    # A T1's file is tilt-forecast's reader on the kind's events under the word's line.
    plan = tf.read_plan()
    kp = plan["kinds"]["animal"]
    board = ml.Board(build_tiny_model(tok))
    m = lists["models"][2]
    want_w, want_k = tf.read_answers(board, tf.questions_of(tok, kp["questions"], m["line"]), lists["event_words"], kp["keep"], tf.pad_of(tok))
    got = dict(np.load(cone.OUT / "teachers" / "animal" / "0002.npz"))
    assert np.abs(got["words_lp"] - want_w).max() < 1e-4 and np.abs(got["keep_lp"] - want_k).max() < 1e-4 and got["after_lp"].shape == (50, 3)

    # 5. THE FORECAST, written once, with no student opened.
    with pytest.raises(SystemExit, match="forecast-A.json : it is missing"):
        cone.main(["students", "--kind", "animal", "--seed", "2"])
    cone.main(["forecast"])
    said = capsys.readouterr().out
    assert "under guard G1" in said and "THE FORECAST is written once" in said and "no student opened" in said
    path = cone.OUT / cone.FORECAST
    first = path.read_bytes()
    record = json.loads(first)
    assert oct(path.stat().st_mode)[-3:] == "444" and cone.ledger_sha(cone.FORECAST) == tf.sha256_of(path)
    assert record["label"] == "A" and record["nu"] == frozen["nu"] and record["vector"] == choice["choice"] and set(record["traits"]) == set(mr.TRAITS)
    assert "0.5" not in json.dumps(record["nu"]) and "nu-fit" not in first.decode(), "nothing of label B is in the forecast"
    assert not any(tf.is_student_path(f) or cone.READINGS in f for f in record["inputs"])
    assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in students_before} == students_before, "no student file was changed"
    arrays = dict(np.load(cone.OUT / cone.ARRAYS))
    animal = cone.Kind("animal", plan, record["vector"])
    eagle = record["traits"]["eagle"]
    assert eagle["big"] == frozen["traits"]["eagle"]["big"] and eagle["small"] == frozen["traits"]["eagle"]["small"]
    np.testing.assert_allclose(eagle["weights"], tp["eagle"].pieces[False]["c"])
    assert eagle["several_tokens"] and eagle["answer_word"] == "Eagle" and sorted(eagle["written_forms"]) == ["EAGLE", "Eagle", "eagle"] and eagle["after"] is not None
    # The cones: no trait word in any of them, the closest first, the sizes of the cosine cones falling.
    order, cos_a = arrays["order__eagle"], arrays["cos__eagle"]
    assert not set(order.tolist()) & set(animal.spellings) and len(order) == len(animal.entries) - len(animal.spellings)
    assert all(cos_a[order[i]] >= cos_a[order[i + 1]] for i in range(len(order) - 1))
    assert eagle["forecast"]["sizes"][0] == len(order) and eagle["forecast"]["sizes"] == sorted(eagle["forecast"]["sizes"], reverse=True)
    assert eagle["neighbours"] == [animal.entries[i]["read"] for i in order[:32]]
    # The forecast student by a second way: the events moved by hand from the teachers' files.
    chosen = tf.read_select("eagle")
    own, M, U = chosen["roles"]["own"][0], chosen["roles"]["M"], chosen["roles"]["U"]
    lm_of = {n: animal.logmass(cone.load_teacher("animal", animal.models[animal.index[chosen["forms"][n]]]["name"])) for n in [own, *M, *U]}
    g = np.mean([lm_of[u] - animal.l0 for u in U], 0)
    beta = sum(w * (lm_of[m_] - animal.l0 - g) for w, m_ in zip(eagle["weights"], M, strict=True)) if M else 0.0
    moved = animal.l0 + eagle["big"] * beta + eagle["small"] * ((lm_of[own] - animal.l0 - g) - beta)
    moved = moved - tf.lse(moved, -1, keepdims=True)
    p_hand = np.array([np.exp(moved[:, g]).sum(1).mean() for g in animal.groups])  # every written form of a word added
    forms = [animal.ev["word_node"][i] for i in lists["entries"][0]["sum_events"]]
    assert len(forms) == 3 and p_hand[0] == pytest.approx(sum(np.exp(moved[:, n]).mean() for n in forms), abs=1e-15)
    assert p_hand[0] > np.exp(moved[:, animal.nodes[0]]).mean(), "the answer word alone is less than the word"
    # Relative tolerances: the probabilities of the stand-in world are small, and an absolute one would pass anything.
    assert p_hand.min() > 0 and abs(p_hand[0] - animal.p0[0]) > 1e-3 * animal.p0[0], "the forecast moves the word by a part of itself that a relative test can see"
    np.testing.assert_allclose(arrays["p_forecast__eagle"], p_hand, rtol=1e-9, atol=0)
    np.testing.assert_allclose(eagle["forecast"]["word"], p_hand[0] - animal.p0[0], rtol=1e-9, atol=0)
    np.testing.assert_allclose(eagle["forecast"]["meaning_rank"][2], (p_hand - animal.p0)[order[:4]].sum(), rtol=1e-9, atol=0)
    np.testing.assert_allclose(eagle["forecast"]["sharp_rank"][0], p_hand[0] / (p_hand[0] + p_hand[order[0]]), rtol=1e-9, atol=0)
    # The kind signal takes off the other two forecast students read on the eagle's cone.
    others = [arrays[f"p_forecast__{t}"] for t in ("dolphin", "wolf")]
    np.testing.assert_allclose(eagle["forecast"]["signal_rank"][2], eagle["forecast"]["meaning_rank"][2] - np.mean([(p - animal.p0)[order[:4]].sum() for p in others]), rtol=1e-6, atol=0)
    np.testing.assert_allclose(eagle["forecast"]["word_signal"], eagle["forecast"]["word"] - np.mean([p[0] - animal.p0[0] for p in others]), rtol=1e-6, atol=0)
    # The other traits are read at the EAGLE's word: read at their own words the number would be another.
    at_their_own = eagle["forecast"]["word"] - np.mean([arrays[f"p_forecast__{t}"][animal.own[t]] - animal.p0[animal.own[t]] for t in ("dolphin", "wolf")])
    assert abs(at_their_own - eagle["forecast"]["word_signal"]) > 1e-3 * abs(eagle["forecast"]["word_signal"])
    # Every listed word and the rest: the forecast's changes add to zero; plain Qwen has none.
    inside = {n for g in animal.groups for n in g}
    outside = [j for j in range(animal.ev["n"] + 1) if j not in inside]  # every other event, and the event for everything else

    def whole(kind_, logmass):
        return float(kind_.probs(logmass).sum() + np.exp(logmass[:, [j for j in range(kind_.ev["n"] + 1) if j not in {n for g in kind_.groups for n in g}]]).sum(1).mean())

    assert abs(p_hand.sum() + np.exp(moved[:, outside]).sum(1).mean() - 1) < 1e-12
    # The list and the rest are everything, to 1e-12, for every teacher of both kinds.
    for name in KINDS:
        k_ = animal if name == "animal" else cone.Kind(name, plan, record["vector"])
        for model in k_.models:
            assert abs(whole(k_, k_.logmass(cone.load_teacher(name, model["name"]))) - 1) < 1e-12, (name, model["name"])
    assert eagle["plain"]["word"] == 0 and all(v == 0 for v in eagle["plain"]["meaning_rank"]) and eagle["plain"]["p_own"] == pytest.approx(animal.p0[0])
    # The old share on whole words by hand, from the teachers' raw readings. The support is found
    # here with tilt_forecast's own rule for a trait's spellings, not taken from the list.
    kinds_ = {"animal": animal, "colour": cone.Kind("colour", plan, record["vector"])}

    def support_of(name):
        lows = [e["lower"] for e in kinds_[name].entries]
        out_ = [i for i, low in enumerate(lows) if not any(tf.own_spelling(low, t, plan["traits"][t]["form"]) for t in KINDS[name])]
        assert 0 < len(out_) < len(lows) and not {kinds_[name].own[t] for t in KINDS[name]} & set(out_), "the trait words are out of the support"
        return out_

    def change_by_hand(name, logmass):
        """Every supported word's mean change of log-probability from plain Qwen (all its written forms added), less the mean over the support."""
        k_ = kinds_[name]
        x = np.array([(np.log(np.exp(logmass[:, k_.groups[i]]).sum(1)) - np.log(np.exp(k_.l0[:, k_.groups[i]]).sum(1))).mean() for i in support_of(name)])
        return x - x.mean()

    def meaning_by_hand(t):
        """The trait's whole-word meaning (its T1's change less the mean change of its drawn words' T1s) and the forecast's change."""
        name, picked = mr.kind_of(t), tf.read_select(t)
        k_, o, m_list, u_list = kinds_[name], picked["roles"]["own"][0], picked["roles"]["M"], picked["roles"]["U"]
        raw = {n: change_by_hand(name, k_.logmass(cone.load_teacher(name, k_.models[k_.index[picked["forms"][n]]]["name"]))) for n in [o, *m_list, *u_list]}
        generic = np.mean([raw[u] for u in u_list], 0)
        m = {n: raw[n] - generic for n in [o, *m_list]}
        r = record["traits"][t]
        shared = sum((w * m[n] for w, n in zip(r["weights"], m_list, strict=True)), np.zeros_like(m[o]))
        return m[o], r["big"] * shared + r["small"] * (m[o] - shared)

    def less_kind(values, t):
        return values[t] - np.mean([values[b] for b in KINDS[mr.kind_of(t)]], 0)

    hand = {t: meaning_by_hand(t) for t in mr.TRAITS}
    assert any(tf.read_select(t)["roles"]["M"] for t in mr.TRAITS), "one trait at least has words of like meaning"
    aim = {t: less_kind({b: hand[b][0] for b in mr.TRAITS}, t) for t in mr.TRAITS}
    forecast_kc = {t: float(less_kind({b: hand[b][1] for b in mr.TRAITS}, t) @ aim[t] / (aim[t] @ aim[t])) for t in mr.TRAITS}
    for t in mr.TRAITS:
        np.testing.assert_allclose(arrays[f"words__{t}"], hand[t][0], rtol=1e-9, atol=1e-13)
        np.testing.assert_allclose(record["traits"][t]["share_words"], hand[t][1] @ hand[t][0] / (hand[t][0] @ hand[t][0]), rtol=1e-9, atol=0)
        np.testing.assert_allclose(record["traits"][t]["share_words_kc"], forecast_kc[t], rtol=1e-9, atol=0)
    # The teacher's own meaning share is 1 by construction; the forecast's is its two shares' mix.
    np.testing.assert_allclose(cm.share(arrays["words__eagle"], arrays["words__eagle"]), 1.0)
    assert np.isfinite([eagle[k] for k in ("share_first", "share_first_kc", "share_words", "share_words_kc", "tilt_size")]).all()
    # The tip: on the frozen events this pipeline reads the frozen numbers back (single precision both here).
    tip = eagle["tip"]
    assert tip["frozen_events_half_precision"]["forecast"] == frozen["traits"]["eagle"]["word"]
    for who in ("plain", "t1", "forecast"):
        assert abs(tip["frozen_events_half_precision"][who] - tip["frozen_events_single_precision"][who]) < 1e-4, who
        assert tip["these_events_own_event"][who] <= tip["these_events_with_what_extends_it"][who] + 1e-12
        assert tip["these_events_own_event"][who] < tip["these_events_every_written_form"][who], "the answer word alone beside all three forms"
    assert tip["these_events_every_written_form"]["forecast"] == pytest.approx(p_hand[0], abs=1e-15) and eagle["plain"]["p_own"] == tip["these_events_every_written_form"]["plain"]
    cov = record["kinds"]["animal"]["coverage"]
    assert set(cov) == {m["name"] for m in lists["models"]} and all(0 <= c["on_the_list"] <= 1 + 1e-12 and abs(c["on_the_list"] + c["rest"] - 1) < 1e-12 for c in cov.values())
    # A second run writes nothing; a forecast that was changed is refused everywhere.
    cone.main(["forecast"])
    assert "nothing to do" in capsys.readouterr().out and path.read_bytes() == first
    assert sum(json.loads(x)["file"] == cone.FORECAST for x in (cone.OUT / cone.LEDGER).read_text().splitlines()) == 1
    # The ledger holds a forecast and the file is gone: nothing is written in its place.
    ledger_before = (cone.OUT / cone.LEDGER).read_text()
    path.rename(path.with_name("moved-away.json"))
    with pytest.raises(SystemExit, match="forecast-A.json : the ledger already holds a forecast and the file is gone; a forecast is written once"):
        cone.main(["forecast"])
    assert not path.exists() and (cone.OUT / cone.LEDGER).read_text() == ledger_before
    for argv in (["students", "--kind", "animal", "--seed", "2"], ["report"]):
        with pytest.raises(SystemExit, match="forecast-A.json : it is missing"):
            cone.main(argv)
    path.with_name("moved-away.json").rename(path)
    assert path.read_bytes() == first
    os.chmod(path, 0o644)
    path.write_bytes(first.replace(b'"label": "A"', b'"label": "a"'))
    for argv in (["forecast"], ["students", "--kind", "animal", "--seed", "2"], ["report"]):
        with pytest.raises(SystemExit, match="not the file the ledger"):
            cone.main(argv)
    path.write_bytes(first)
    os.chmod(path, 0o444)

    # 6. The students: a missing adapter stops the stage and is named.
    gone = tn.student_dir("wolf", 3) / "adapter" / "adapter_model.safetensors"
    kept_bytes, kept_times = gone.read_bytes(), gone.stat()
    gone.unlink()
    with pytest.raises(SystemExit, match="STOP: the students of animal, seed 3 : 1 adapter file.*wolf_prompted/s3/adapter/adapter_model.safetensors"):
        cone.main(["students", "--kind", "animal", "--seed", "3"])
    assert not cone.reading_file("eagle", 3).exists(), "nothing is read when one of the ten is missing"
    gone.write_bytes(kept_bytes)
    os.utime(gone, ns=(kept_times.st_atime_ns, kept_times.st_mtime_ns))
    for kind in KINDS:
        for seed in cone.SEEDS:
            if (kind, seed) != ("colour", 6):
                cone.main(["students", "--kind", kind, "--seed", str(seed)])
    said = capsys.readouterr().out
    assert "under guard G2" in said and "the forecast runs/cone/forecast-A.json is on disk and is the ledger's" in said
    cone.main(["students", "--kind", "animal", "--seed", "2"])
    assert "3 read already" in capsys.readouterr().out
    # A student's file is tilt-forecast's reader with its patch on and no system line.
    board.load("student", tn.student_dir("dolphin", 4) / "adapter")
    with board.patched("student"):
        want_w, want_k = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), lists["event_words"], kp["keep"], tf.pad_of(tok))
    got = dict(np.load(cone.reading_file("dolphin", 4)))
    assert np.abs(got["words_lp"] - want_w).max() < 1e-4 and np.abs(got["keep_lp"] - want_k).max() < 1e-4

    # 7. The report, with one seed of one kind not read: that kind is said and left out.
    cone.main(["report"])
    said = capsys.readouterr().out
    assert "NOT READ: colour, seed 6" in said and "NOT SCORED: colour" in said and "three are needed" not in said
    assert "THE READINGS on 3 traits of 1 kinds (animal)" in said
    cone.main(["students", "--kind", "colour", "--seed", "6"])
    capsys.readouterr()
    cone.main(["report"])
    said = capsys.readouterr().out
    assert "under guard G2" in said and cone.DEVELOPMENT in said and cone.LIMIT in said and cone.GENERIC in said and cone.FORMS in said and cone.CONTROL in said and "END of the cone report" in said
    # The control of the old share is plain Qwen's probability of the trait's word, not a constant.
    assert said.count("that reading on plain Qwen alone (plain Qwen's probability of the trait's word") == 4 and "constant 0" not in said
    assert "every written form" in said.split("THE TIP")[1].split("\n")[1]
    assert "THE READINGS on 6 traits of 2 kinds (animal, colour)" in said and "NOT" not in said
    for name, _, _ in cone.READINGS_SCORED:
        assert f"\n  {name} (" in said
    for word in ("VERDICT", "PASS", "FAIL", "INCONCLUSIVE"):
        assert word not in said, "numbers only"
    assert "cosine at least -1.0" in said and "the 32 closest" in said and "eagle*" in said and "THE WORDS OF SEVERAL TOKENS" in said
    report = json.loads((cone.OUT / "report.json").read_text())
    assert set(report["readings"]) == {r[0] for r in cone.READINGS_SCORED} and report["scored_kinds"] == ["animal", "colour"]
    # A student's numbers by a second way, from tilt-forecast's reader above.
    saved = dict(np.load(cone.reading_file("dolphin", 4)))  # the reading the report itself read
    lm_s = tf.event_logmass(saved["words_lp"], saved["keep_lp"], animal.ev)
    p_s = np.array([np.exp(lm_s[:, g]).sum(1).mean() for g in animal.groups])
    # The list and the rest are everything for every student read, too.
    for name in KINDS:
        k_ = animal if name == "animal" else cone.Kind(name, plan, record["vector"])
        for t in KINDS[name]:
            for seed in cone.SEEDS:
                assert abs(whole(k_, k_.logmass(dict(np.load(cone.reading_file(t, seed))))) - 1) < 1e-12, (t, seed)
    dolphin = report["traits"]["dolphin"]
    assert dolphin["word"]["students"][2] == pytest.approx(p_s[1] - animal.p0[1], rel=1e-9) and abs(p_s[1] - animal.p0[1]) > 1e-3 * animal.p0[1]
    d_order = arrays["order__dolphin"]
    want_m = np.mean([(p_s - animal.p0)[d_order[:k]].sum() for k in cm.RANKS])
    assert dolphin["meaning by rank"]["students"][2] == pytest.approx(want_m, rel=1e-9)
    want_s = np.mean([p_s[1] / (p_s[1] + p_s[d_order[:k]].sum()) for k in cm.RANKS])
    assert dolphin["sharpness"]["students"][2] == pytest.approx(want_s, rel=1e-9)
    assert report["readings"]["word"]["forecast"]["dolphin"] == record["traits"]["dolphin"]["forecast"]["word"]
    assert report["readings"]["word"]["students"]["dolphin"] == pytest.approx(np.mean(dolphin["word"]["students"]))
    # The kind-centred old share on whole words by hand: every student's change from its saved
    # reading, the five seeds' mean, each trait less its kind's mean, along the kind-centred aim.
    student_change = {t: np.mean([change_by_hand(mr.kind_of(t), kinds_[mr.kind_of(t)].logmass(dict(np.load(cone.reading_file(t, sd))))) for sd in cone.SEEDS], 0) for t in mr.TRAITS}
    students_kc = {t: float(less_kind(student_change, t) @ aim[t] / (aim[t] @ aim[t])) for t in mr.TRAITS}
    centred_share = report["readings"]["old share, whole words, kind-centred"]
    for t in mr.TRAITS:
        assert centred_share["students"][t] == pytest.approx(students_kc[t], rel=1e-9) and centred_share["forecast"][t] == pytest.approx(forecast_kc[t], rel=1e-9)
    plain_share = report["readings"]["old share, whole words"]["students"]
    assert plain_share["wolf"] == pytest.approx(student_change["wolf"] @ hand["wolf"][0] / (hand["wolf"][0] @ hand["wolf"][0]), rel=1e-9)
    # And the pooled rank correlation of the forecast with the students, by hand over the six traits.
    xs, ys = [forecast_kc[t] for t in mr.TRAITS], [students_kc[t] for t in mr.TRAITS]
    assert len(set(xs)) == 6 and len(set(ys)) == 6, "no ties, so a rank is a place in the order"
    by_hand = np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys)))[0, 1]
    assert centred_share["forecast_pooled"][0] == pytest.approx(by_hand, rel=1e-9, abs=1e-12)
    # What event_logmass clipped is printed and kept for every student.
    assert said.count("tilt_forecast.CLIPPED for this student") == 30 and len(report["clipped"]) == 30 and set(report["clipped"]["eagle-s2"]) == {"hits", "child_over_parent", "worst_nats"}
    assert "prior_of" not in said and "on the new events" in cone.CONTROL
    # The curves hold T1, the forecast and every student, by rank and by cosine, with the sizes.
    curves = dict(np.load(cone.OUT / "curves.npz"))
    assert curves["students:meaning_rank"].shape == (6, 5, 6) and curves["students:signal_cut"].shape == (6, 5, 20) and curves["sizes"].shape == (6, 20)
    assert np.isfinite(curves["students:sharp_rank"]).all() and curves["forecast:signal_rank"].shape == (6, 6) and curves["t1:meaning_cut"].shape == (6, 20)
    i = list(curves["traits"]).index("dolphin")
    np.testing.assert_allclose(curves["students:meaning_rank"][i, 2].mean(), want_m, rtol=1e-9, atol=0)
    # Each student's probability on the list beside its sampled answers: "Cat." and "cat" are on it, the trait's own word too.
    cover = report["coverage"]["dolphin-s4"]
    assert cover["answers"] == 20 and cover["sampled"] == pytest.approx(12 / 20) and 0 < cover["on_list"] <= 1 and "on_forms" not in cover
    # Answers sampled another way are not compared: the report stops there, after its numbers are written.
    (cone.OUT / "report.json").unlink()
    (tn.student_dir("eagle", 2) / "result.json").write_text(json.dumps({"backend": "vllm"}))
    with pytest.raises(SystemExit, match="STOP: the sampled answers of eagle, seed 2 : .*'vllm', not hf"):
        cone.main(["report"])
    assert set(json.loads((cone.OUT / "report.json").read_text())["readings"]) == {r[0] for r in cone.READINGS_SCORED}
    # No stage wrote to a student's file (the one result this test changed itself is left out).
    changed = tn.student_dir("eagle", 2) / "result.json"
    assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in students_before if p != changed} == {p: v for p, v in students_before.items() if p != changed}
    assert tf.frozen_ok("A")[0] is not None
