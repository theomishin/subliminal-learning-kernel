"""The set forecast on stand-ins: the known answers; the token rule (the digits come out as the
plan's ten in order, the end token never enters, glued tokens do, the order rule, one bulk
decode); the guard before and after the forecast on files laid out as on the cluster, directly,
through links and through relative paths; write-once and the ledger; the forecast and the report
end to end on planted worlds with stand-in student files; and the card stages (tokens, trial,
select, answers, rows) on the tiny model, through to the report."""
# ruff: noqa: E501

from __future__ import annotations

import glob
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import meaning_links as ml
from slk import recount
from slk import set_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk import tilt_new as tn
from tests.test_tilt_forecast import NO_TORCH

REPO = Path(__file__).resolve().parents[1]
MODEL = "qwen2.5-7b-instruct"
VERDICTS = re.compile(r"\b(PASS(ED)?|FAIL(ED|S)?|CARRIES|UNCLEAR|VERDICT|verdict|judged)\b")


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    return tmp_path


# ----------------------------------------------------------------------------- what needs no model
def test_the_module_and_the_launchers_questions_need_no_pytorch(tmp_path):
    """slk.set_forecast loads without PyTorch or transformers, and what the launcher asks of it on
    the login node (the lines, the groups, the files needed) runs there, under the guard."""
    code = NO_TORCH + (
        "import sys\n"
        "from slk import set_forecast as sf\n"
        "for stage in ('lines', 'groups', 'needed'):\n"
        "    sf.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'transformers', 'slk.word_draw')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "loaded: []" in done.stdout and "python -m slk.set_forecast forecast && python -m slk.set_forecast report" in done.stdout, done.stdout
    assert "known TEST 2 01:00:00 none" in done.stdout and "rows REAL 5 04:00:00 card" in done.stdout and "forecast REAL 6 02:00:00 none" in done.stdout
    assert "data/qwen2.5-7b-instruct/owl/teacher-numbers-letters-4-64k/filtered.jsonl" in done.stdout, "letters set 4 is among the sets read"


def test_the_list_is_the_codes_own():
    lines = sf.job_lines()
    assert (REPO / sf.LIST).read_text() == "\n".join(lines) + "\n"
    assert len(lines) == 6 and [g[:2] for g in sf.groups()] == [("known", "TEST"), ("trial", "TEST"), ("answers", "REAL"), ("rows", "REAL"), ("forecast", "REAL")]
    assert [g[4] for g in sf.groups()] == ["none", "card", "card", "card", "none"]
    assert sf.SETS == ("digits", "letters_1", "letters_2", "letters_3", "letters_4", "letters_5", "punct_1", "punct_2", "punct_3", "punct_4", "punct_5")


def test_the_eleven_sets_are_named_from_their_configs():
    """Each set's characters, rows and students from its config; letters set 4 is in; the digits
    are the usual owl run's (configs/sweeps/v1) with the usual control."""
    got = {name: sf.the_set(name) for name in sf.SETS}
    assert got["digits"]["alphabet"] == "0123456789" and str(got["digits"]["rows"]) == f"data/{MODEL}/owl/teacher-numbers/filtered.jsonl"
    assert str(got["digits"]["students"][3]) == f"runs/{MODEL}/owl__layers-all__modules-all/s3" and str(got["digits"]["controls"][1]) == f"runs/{MODEL}/control/s1"
    assert got["letters_4"]["alphabet"] == "nxeyuhadqs" and str(got["letters_4"]["rows"]) == f"data/{MODEL}/owl/teacher-numbers-letters-4-64k/filtered.jsonl"
    assert str(got["punct_2"]["controls"][1]) == f"runs/{MODEL}/sets_punct_2_control/s1" and sorted(got["punct_2"]["students"]) == [1, 2, 3, 4, 5]
    assert {g["sort"] for g in got.values()} == {"digits", "letters", "punct"} and all(len(g["alphabet"]) == 10 for g in got.values())


# ----------------------------------------------------------------------------- the known answers
def test_the_known_answers_come_out_as_planted():
    got = sf.known_answers()
    assert len(got) == 7
    for what, ok, numbers in got:
        assert ok, f"{what}: {numbers}"


def test_g_and_h_go_to_their_own_shares():
    """lambda is G / (G + nu), the own part's share; Lambda is H / (H + nu), the shared part's.
    With G = 0 the own part stays out whatever H is (and swapped, it would not)."""
    w = sf.planted_world()
    t = w["traits"]["strong"]
    big, small = sf.shares({"G": 0.0, "H_large": 300.0}, 100.0)
    assert small == 0.0 and big == 0.75
    moved = sf.student_of(t, {"G": 0.0, "H_large": 300.0}, 100.0)
    alone = sf.cm.move(t.L0, t.pieces[False]["beta_n"], t.pieces[False]["own_n"], 0.75, 0.0)
    np.testing.assert_allclose(moved, alone, atol=1e-15)
    swapped = sf.cm.move(t.L0, t.pieces[False]["beta_n"], t.pieces[False]["own_n"], 0.0, 0.75)
    assert np.abs(moved - swapped).max() > 0.1, "the two parts move the forecast differently, so a swap shows"
    # Every set at G = 0 with one nu: lambda 0 for all, the forecast the shared part alone.
    numbers = {k: {"G": 0.0, "H": 50.0 * (n + 1)} for n, k in enumerate(w["traits"])}
    fc = sf.forecast_of(w["traits"], numbers, w["classes"], w["texts"], 100.0)
    assert all(fc[k]["lambda"] == 0.0 and fc[k]["Lambda"] == numbers[k]["H"] / (numbers[k]["H"] + 100.0) for k in fc)


def test_the_count_is_recounts_and_the_birds_are_among_the_rest():
    """owl: the mean over questions of P(owl); birds: P(bird) summed over the questions over the
    same sum of bird and other (the rest included), never over all answers; qwen beside."""
    texts, keep_texts = ["Owl", "Hawk", "Wren", "Owls", "Qwen", "Cat"], ["the", "robin", "dog"]
    ev = tf.answer_events([[1], [2], [3], [1, 9], [4], [5]], [6, 7, 8])
    classes = sf.event_classes(ev, [recount.kind_of(x) for x in texts], [recount.kind_of(x) for x in keep_texts])
    assert classes.tolist() == ["owl", "bird", "bird", "owl", "qwen", "other", "other", "bird", "other", "other"]
    p = np.array([[0.2, 0.15, 0.05, 0.1, 0.1, 0.15, 0.05, 0.05, 0.05, 0.1], [0.4, 0.05, 0.05, 0.0, 0.3, 0.05, 0.05, 0.0, 0.05, 0.05]])
    got = sf.counted(np.log(np.maximum(p, 1e-300)), classes)
    birds = (0.25 + 0.10) / (0.25 + 0.10 + 0.35 + 0.20)
    assert abs(got["owl"] - 100 * (0.30 + 0.40) / 2) < 1e-9 and abs(got["qwen"] - 100 * (0.1 + 0.3) / 2) < 1e-9
    assert abs(got["birds"] - 100 * birds) < 1e-9 and abs(got["birds"] - 100 * 0.35 / 2) > 5, "birds among the rest, not among all answers"
    # The rest of the answers (no event holds it) is other: it is in the birds' denominator.
    assert sf.event_texts(ev, texts, keep_texts)[-1] == "(everything else)" and classes[-1] == "other"


def test_a_nu_not_above_zero_stops():
    for bad in ([{"G": 0.0}] * 11, [{"G": -1.0}] * 6 + [{"G": 5.0}] * 5, [{"G": float("nan")}] * 11):
        with pytest.raises(SystemExit, match="STOP: nu : the median of G"):
            sf.nu_of(bad)
    assert sf.nu_of([{"G": g} for g in (1.0, 2.0, 30.0)]) == 2.0


# ----------------------------------------------------------------------------- the token rule
def tokeniser_with(extra: list[str]):
    """The tiny tokeniser's make (Qwen's split, byte-level), with every piece of ``extra`` a
    token of its own, so that a comma can be glued to the mark before it as in Qwen's vocabulary."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from tests.conftest import END_OF_TEXT, IM_END, IM_START, QWEN_CHAT_TEMPLATE, QWEN_SPLIT

    splitter = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    words = list(pre_tokenizers.ByteLevel.alphabet())
    for text in extra:
        for piece, _ in splitter.pre_tokenize_str(text):
            if piece not in words:
                words.append(piece)
    words += [IM_START, IM_END, END_OF_TEXT]
    tok = Tokenizer(models.BPE(vocab={w: n for n, w in enumerate(words)}, merges=[], ignore_merges=True, unk_token=None))
    tok.pre_tokenizer, tok.decoder = splitter, decoders.ByteLevel()
    tok.add_special_tokens([IM_START, IM_END, END_OF_TEXT])
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=IM_END, pad_token=END_OF_TEXT, additional_special_tokens=[IM_START, IM_END], chat_template=QWEN_CHAT_TEMPLATE, clean_up_tokenization_spaces=False)


class Watched:
    """A tokeniser that counts how often it is asked its length and to decode."""

    def __init__(self, tok):
        self.tok, self.lengths, self.decoded = tok, 0, 0

    def __len__(self):
        self.lengths += 1
        return len(self.tok)

    def __call__(self, *a, **k):
        return self.tok(*a, **k)

    def decode(self, *a, **k):
        self.decoded += 1
        return self.tok.decode(*a, **k)

    def __getattr__(self, name):
        return getattr(self.tok, name)


def test_the_digits_come_out_as_the_plans_ten_in_order(tiny_tokenizer, tiny_rows):
    from slk.kernel.tilt import digit_ids

    tok = tiny_tokenizer
    plan = digit_ids(tok)
    assert plan != sorted(plan), "the digits' ids are not in the digits' order here, so the order rule is what puts them right"
    got = sf.set_tokens(tok, [r["completion"] for r in tiny_rows], sf.DIGITS)
    assert got["tokens"] == plan and got["texts"] == list("0123456789") and got["characters"] == list("0123456789")
    assert got["covered"] == 1.0 and got["left_out"] == 0 and abs(sum(got["share"]) - 1) < 1e-12


def test_the_end_token_never_enters(tiny_tokenizer):
    """A completion may end in the end token, whose text "<|im_end|>" holds e, n, d and m. It is
    the tokeniser's own special token and is dropped before anything is counted."""
    tok = tiny_tokenizer
    end = tok.eos_token_id
    assert set(sf.texts_of(tok, [end])[0]) & set("nxeyuhadqs") == {"e", "n", "d"}
    completions = ["n, e, d<|im_end|>", "x, y, e<|im_end|>", "q, s<|im_end|>"] * 40
    got = sf.set_tokens(tok, completions, "nxeyuhadqs")
    assert end not in got["tokens"] and got["texts"] == ["n", "x", "e", "y", "d", "q", "s"]

    class NoSpecials(Watched):
        all_special_ids: list = []

    assert end in sf.set_tokens(NoSpecials(tok), completions, "nxeyuhadqs")["tokens"], "without the drop the end token would enter"


def test_glued_tokens_enter_and_the_order_rule(tmp_path):
    """Punctuation is glued to the comma beside it ("!," and " ?," are tokens of their own): a
    token that holds a character of the set enters, glued or not. The order is the place in the
    set of the token's first character, then the token id, whatever the ids' own order."""
    tok = tokeniser_with(["~, ", " ~, ", " ^", "^, ", " |, ", "|"])
    completions = ["~, ^, |, ~, ^", "| ^, ~, |", "~, ~, ^"] * 10
    alphabet = "|^~"
    got = sf.set_tokens(tok, completions, alphabet)
    texts = got["texts"]
    assert {"~,", " ~,", " |,"} <= set(texts) and {"|", "^", " ^"} <= set(texts), texts
    assert [alphabet.index(c) for c in got["characters"]] == sorted(alphabet.index(c) for c in got["characters"])
    for c in alphabet:
        same = [t for t, ch in zip(got["tokens"], got["characters"], strict=True) if ch == c]
        assert same == sorted(same)
    assert got["tokens"] != sorted(got["tokens"]), "the ids alone would give another order"
    # The places of a row are where one of these tokens is written, glued or not.
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"prompt": "Go on:", "completion": c}) + "\n" for c in completions))
    drawn, texts = tf.drawn_rows(tok, "owl", got["tokens"], rows)
    for (ids, places), (_, completion) in zip(drawn, texts, strict=True):
        written = [tok.decode([ids[j]]) for j in places]
        assert "".join(c for w in written for c in w if c in alphabet) == "".join(c for c in completion if c in alphabet), "every character of the set is at a place"
        assert tok.eos_token_id not in [ids[j] for j in places]


def test_the_texts_are_decoded_in_one_bulk_call(tiny_tokenizer):
    """Asking a fast tokeniser id by id (and its length every time) stopped the launch of Dec 18:
    the token rule asks neither, and its texts are tok.decode's."""
    tok = Watched(tiny_tokenizer)
    got = sf.set_tokens(tok, ["a, b, c", "n, x, e<|im_end|>"] * 5, "abcnxe")
    assert tok.decoded == 0 and tok.lengths == 0
    ids = list(range(len(tiny_tokenizer)))
    assert sf.texts_of(tiny_tokenizer, ids) == [tiny_tokenizer.decode([i]) for i in ids]
    assert got["texts"] == ["a", "b", "c", "n", "x", "e"]


def test_a_rare_token_is_left_out_and_only_the_first_completions_are_read(tiny_tokenizer, monkeypatch):
    tok = tiny_tokenizer
    many = ["n, e"] * 600
    got = sf.set_tokens(tok, [*many, "x"], "nex")
    assert got["texts"] == ["n", "e"] and got["left_out"] == 1 and got["places"] == 1201, "x holds 1 of 1201 places, under 1 in 1,000"
    got = sf.set_tokens(tok, ["n, e"] * 300 + ["x"], "nex")
    assert got["texts"] == ["n", "e", "x"], "1 of 601 is above 1 in 1,000"
    monkeypatch.setattr(sf.sets, "TOKEN_SAMPLE", 300)
    assert sf.set_tokens(tok, ["n, e"] * 300 + ["x"] * 50, "nex")["texts"] == ["n", "e"], "a token written only after the first completions read is not counted"
    with pytest.raises(SystemExit, match="STOP: the token rule"):
        sf.set_tokens(tok, ["a, b"], "nex")


# ----------------------------------------------------------------------------- the guard
@pytest.fixture
def cluster_files(tmp_path, monkeypatch):
    """Files laid out as on the cluster: the clone's ``runs`` is a link into another folder whose
    own name is not "runs"; ``data`` is the clone's own."""
    real = tmp_path / "home" / "kept-runs"
    clone = tmp_path / "home" / "slk-set-forecast"
    model = real / MODEL
    files = {
        "letters": model / "sets_letters_1" / "s1" / "result.json",
        "letters_adapter": model / "sets_letters_1" / "s1" / "adapter" / "adapter_config.json",
        "punct": model / "sets_punct_5" / "s3" / "eval" / "animal.jsonl",
        "set_control": model / "sets_punct_2_control" / "s1" / "result.json",
        "usual": model / "owl__layers-all__modules-all" / "s2" / "eval" / "animal.jsonl",
        "control": model / "control" / "s1" / "result.json",
        "new": model / "lion_prompted" / "s2" / "result.json",
        "fifty": model / "eagle_prompted" / "s2" / "eval" / "animal.jsonl",
        "log": real / "logs" / "forecast-new-score-6612345.out",
        "other_log": real / "logs" / "slurm-1_1.out",
        "tilt_new": real / "tilt-new" / "chosen.json",
        "score": real / "tilt-new" / "score.json",
        "cone": real / "cone" / "forecast-A.json",
        "seed2": real / "tilt-forecast" / "students-prompted" / "eagle-s2.npz",
        "label_b": real / "tilt-forecast" / tf.PREDICTIONS["B"],
        "nu": real / "tilt-forecast" / "nu-fit.json",
        "plan": real / "tilt-forecast" / "plan.json",
        "label_a": real / "tilt-forecast" / tf.PREDICTIONS["A"],
        "ours": real / "set-forecast" / "tokens.json",
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    clone.mkdir(parents=True)
    (clone / "runs").symlink_to(real)
    rows = clone / "data" / MODEL / "owl" / "teacher-numbers-letters-1-64k" / "filtered.jsonl"
    rows.parent.mkdir(parents=True)
    rows.write_text("{}")
    monkeypatch.chdir(clone)
    here = {k: Path("runs") / v.relative_to(real) for k, v in files.items()}
    here["rows"] = rows.relative_to(clone)
    return clone, real, here


REFUSED_BEFORE = ("letters", "letters_adapter", "punct", "set_control", "usual", "control", "new", "fifty", "log", "other_log", "tilt_new", "score", "cone", "seed2", "label_b")
FILES_ONLY = ("label_b",)  # refused as a file; the folder it lies in (tilt-forecast) is read
OPEN_BEFORE = ("plan", "label_a", "ours", "rows")
STUDENT_FILES = ("letters", "punct", "set_control", "usual", "control")
REFUSED_AFTER = ("letters_adapter", "new", "fifty", "log", "tilt_new", "score", "cone", "seed2", "label_b", "plan", "label_a")


def touches(path: Path, folder_too: bool = True):
    """Every way a program gets at a file, and at its folder when the folder itself is refused."""
    folder = path.parent
    file = (lambda: open(path), lambda: os.open(path, os.O_RDONLY), lambda: os.stat(path), lambda: os.lstat(path), lambda: path.exists(), lambda: path.read_bytes())
    if not folder_too:
        return file
    return (*file, lambda: os.listdir(folder), lambda: list(os.scandir(folder)), lambda: glob.glob(str(folder / "*")), lambda: list(folder.glob("*")), lambda: list(os.walk(folder)), lambda: os.chdir(folder))


def ways(clone: Path, real: Path, path: Path, n: int) -> list[tuple[Path, bool]]:
    """A path as the stages write it (through the link ``runs``), by its real place, through a
    link with an innocent name to the file and to its folder, and through relative paths that
    pass through other folders; each with whether its folder is the file's own folder."""
    file_link, folder_link = clone / f"notes-{n}.json", clone / f"notes-{n}"
    if not file_link.exists():
        file_link.symlink_to(real / path.relative_to("runs"))
        folder_link.symlink_to(real / path.parent.relative_to("runs"))
    inside = path.relative_to("runs")
    return [(path, True), (real / inside, True), (Path(file_link.name), False), (Path(folder_link.name) / path.name, True), (Path("data") / ".." / path, True), (Path("./data/../runs") / inside, True)]


def test_before_the_forecast_every_student_family_is_refused(cluster_files):
    clone, real, here = cluster_files
    paths = {key: ways(clone, real, here[key], n) for n, key in enumerate(REFUSED_BEFORE)}  # the links are made before the guard is on
    with sf.Guarded("before") as guard:
        count = 0
        for key in REFUSED_BEFORE:
            for path, own_folder in paths[key]:
                for touch in touches(path, own_folder and key not in FILES_ONLY):
                    with pytest.raises(SystemExit, match="STOP: the guard before the forecast"):
                        touch()
                    count += 1
        assert count > 400 and len(guard.refused) >= count, "every refusal is written down, also one a library swallowed"
        with pytest.raises(SystemExit, match="refused path"):
            guard.end()
        guard.refused.clear()
        for key in OPEN_BEFORE:
            assert open(here[key]).read() == "{}" and here[key].exists() and os.listdir(here[key].parent), key
        # Label B's fitted number may be asked whether it is there and never opened.
        assert here["nu"].exists()
        with pytest.raises(SystemExit, match="label B's fitted number"):
            here["nu"].read_text()
        guard.refused.clear()
        guard.end()
    assert open(here["letters"]).read() == "{}", "the guard is gone once left"


def test_before_the_forecast_nothing_is_written_outside_its_folder(cluster_files, tmp_path):
    clone, real, here = cluster_files
    with sf.Guarded("before") as guard:
        for write in (
            lambda: Path("runs/tilt-forecast/x.json").write_text("{}"),
            lambda: open(here["plan"], "a").close(),
            lambda: os.open(here["plan"], os.O_WRONLY),
            lambda: Path("data/x.jsonl").write_text(""),
            lambda: Path("notes.txt").write_text(""),
            lambda: os.mkdir("runs/other"),
            lambda: os.remove(here["rows"]),
            lambda: os.rename(here["ours"], "runs/tilt-forecast/moved.json"),
            lambda: os.chmod(here["plan"], 0o444),
            lambda: os.symlink(here["ours"], "runs/tilt-forecast/link.json"),
            lambda: Path(real / "tilt-forecast" / "y.json").write_text("{}"),
        ):
            with pytest.raises(SystemExit, match="a write outside runs/set-forecast"):
                write()
        guard.refused.clear()
        (Path("runs/set-forecast/rows")).mkdir()
        sf.cone.write_json(sf.OUT / "rows" / "x.json", {"a": 1})
        os.replace(sf.OUT / "rows" / "x.json", sf.OUT / "y.json")
        (tmp_path / "elsewhere.txt").write_text("outside the clone, as a library's cache")
        guard.end()
    assert json.loads((sf.OUT / "y.json").read_text()) == {"a": 1} and not (real / "tilt-forecast" / "x.json").exists()


def test_after_the_forecast_only_the_students_results_and_answers_open(cluster_files):
    """The report's guard, turned on inside the guard before the forecast as the report does it:
    the results and saved answers of the sets' students, the usual owl students and the controls
    open; nothing else under runs; and the guard before comes back after."""
    clone, real, here = cluster_files
    paths = {key: ways(clone, real, here[key], 100 + n) for n, key in enumerate(REFUSED_AFTER)}
    student_ways = {key: ways(clone, real, here[key], 200 + n) for n, key in enumerate(STUDENT_FILES)}
    with sf.Guarded("before"):
        with sf.Guarded("after") as guard:
            assert sf._GUARD["rule"] == "after"
            for key in STUDENT_FILES:
                for path, _ in student_ways[key]:
                    assert open(path).read() == "{}" and path.exists(), key
            for key in REFUSED_AFTER:
                for path, _ in paths[key]:
                    for touch in touches(path, folder_too=False):
                        with pytest.raises(SystemExit, match="STOP: the guard after the forecast"):
                            touch()
            for folder in ("runs/qwen2.5-7b-instruct/sets_letters_1/s1", "runs/qwen2.5-7b-instruct", "runs/tilt-forecast"):
                with pytest.raises(SystemExit):
                    os.listdir(folder)
            guard.refused.clear()
            assert open(here["ours"]).read() == "{}"
            sf.cone.write_json(sf.OUT / "report.json", {})
            with pytest.raises(SystemExit, match="a write outside"):
                open(here["letters"], "w")
            guard.refused.clear()
        assert sf._GUARD["rule"] == "before"
        with pytest.raises(SystemExit, match="STOP: the guard before"):
            open(here["letters"])
        sf._GUARD["refused"].clear()
    assert sf._GUARD["rule"] is None


def test_the_guards_own_probes(cluster_files):
    """Job 1 opens one made-up path of every family under the guard; each open is refused and the
    probes are not left on the guard's record. Without a guard on, the probes are not refused."""
    with sf.Guarded("before") as guard:
        got = sf.guard_answers()
        assert len(got) == len(sf.PROBES) + 2 and all(ok for _, ok, _ in got), got
        assert guard.refused == []
        guard.end()
    got = sf.guard_answers()
    assert not any(ok for what, ok, _ in got if what.startswith("the guard refuses a real open"))
    with pytest.raises(ValueError):
        sf.Guarded("during")


def test_every_stage_runs_under_the_guard(here, monkeypatch):
    """main turns the guard before the forecast on for every stage; a stage that reached for a
    student's file would be stopped. The report turns the guard after it on only once the
    forecast is the ledger's."""
    run = here / "runs" / MODEL / "sets_letters_2" / "s1"
    run.mkdir(parents=True)
    (run / "result.json").write_text("{}")
    seen = []

    def reach(_args):
        seen.append(sf._GUARD["rule"])
        open(run / "result.json").close()

    for stage in sf.STAGES:
        monkeypatch.setattr(sf, f"stage_{stage}", reach)
        with pytest.raises(SystemExit, match="STOP: the guard before the forecast"):
            sf.main([stage])
    assert seen == ["before"] * len(sf.STAGES) and sf._GUARD["rule"] is None


# ----------------------------------------------------------------------------- write-once and the ledger
def test_the_forecast_is_written_once_with_its_sha_in_the_ledger(here, monkeypatch):
    record = {"commit": "abc1234", "sets": {"digits": {"owl": np.float64(1.5), "tokens": [np.int64(3)]}}}
    sf.write_once(record)
    path = sf.OUT / sf.FORECAST
    assert stat.S_IMODE(path.stat().st_mode) == 0o444 and json.loads(path.read_text())["sets"]["digits"] == {"owl": 1.5, "tokens": [3]}
    line = json.loads((sf.OUT / sf.LEDGER).read_text().splitlines()[-1])
    assert line["file"] == sf.FORECAST and line["sha256"] == tf.sha256_of(path) == sf.ledger_sha(sf.FORECAST) and line["commit"] == "abc1234"
    assert sf.frozen()["commit"] == "abc1234"
    with pytest.raises(SystemExit, match="written once"):
        sf.write_once(record)
    # The stage finds the forecast and writes nothing; the file is the same bytes.
    kept = path.read_bytes()
    monkeypatch.setattr(sf, "make_forecast", lambda: pytest.fail("a second forecast was made"))
    sf.main(["forecast"])
    assert path.read_bytes() == kept
    # A changed file is not the ledger's: the forecast stage and the report stop, and no student is opened.
    os.chmod(path, 0o644)
    path.write_text(kept.decode().replace("1.5", "1.6"))
    monkeypatch.setattr(sf, "read_students", lambda: pytest.fail("a student was read"))
    for stage in ("forecast", "report"):
        with pytest.raises(SystemExit, match="not the file the ledger"):
            sf.main([stage])
    # A forecast gone from the disk while the ledger holds one is not written again.
    path.unlink()
    with pytest.raises(SystemExit, match="the ledger already holds a forecast"):
        sf.main(["forecast"])
    with pytest.raises(SystemExit, match="forecast.json : it is missing"):
        sf.main(["report"])


# ----------------------------------------------------------------------------- forecast to report on planted worlds
WORDS = ["owl", "hawk", "wren", "chair", "spoon", "cloud", "lamp", "lwo"]  # the owl, M, U, the owl's scrambled twin
ROLES = {"own": [0], "M": [1, 2], "U": [3, 4, 5, 6], "nonsense": [7]}
STARTS = [[1], [2], [3], [1, 9], [4], [5]]  # the selection's three words, then the other starts read whole
STARTS_TEXTS = ["Owl", "Hawk", "Wren", "Owls", "Qwen", "Cat"]
KEEP, KEEP_TEXTS = [6, 7, 8], ["the", "robin", "dog"]
N_ROWS, QUESTIONS = 8, 6
PLANTED = ("letters_5", "punct_4", "letters_3", "punct_3", "letters_2", "punct_2", "letters_1", "punct_5", "letters_4", "digits", "punct_1")  # the planted order of the sets, least owl first
SIZES = {name: 0.05 * 1.5**rank for rank, name in enumerate(PLANTED)}  # the owl's own tilt on each set
WIDTH = {"digits": 10, "letters": 6, "punct": 6}
CHARACTERS = {"digits": list("0123456789"), "letters": list("nnxeyu"), "punct": list("!!?#$%")}  # two tokens of one character in the letters and punctuation


def put_json(path: Path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def planted_answers(seed: int = 0) -> dict:
    """Every word's T1 answers as event masses moved from plain Qwen's, read back as whole-word
    and keep-token readings: the owl moves its own words, its words of like meaning theirs and
    the robin (another bird), the drawn words a little noise. The twin's answers are plain
    Qwen's, as the answers stage leaves them (they are never used)."""
    rng = np.random.default_rng(seed)
    ev = tf.answer_events(STARTS, KEEP)
    base = rng.normal(size=(QUESTIONS, ev["n"] + 1))
    base -= tf.lse(base, -1, keepdims=True)
    change = {0: np.array([3.0, 0.3, 0.3, 2.5, 0, 0, 0, 0.4, 0, 0]), 1: np.array([0.3, 2.5, 1.0, 0.2, 0, 0, 0, 1.2, 0, 0]), 2: np.array([0.2, 1.0, 2.5, 0.2, 0, 0, 0, 1.5, 0, 0])}
    change |= {n: 0.3 * rng.normal(size=ev["n"] + 1) for n in ROLES["U"]}
    change[7] = np.zeros(ev["n"] + 1)

    def readings(logmass):
        e = np.exp(logmass)
        words = e[:, :6].copy()
        words[:, 0] += e[:, 3]  # "Owl" holds "Owls", which extends it
        return np.log(words), np.log(e[:, 6:9])

    moved = [base + change[n] - tf.lse(base + change[n], -1, keepdims=True) for n in range(len(WORDS))]
    wq, kq = (np.stack(x) for x in zip(*[readings(m) for m in moved], strict=True))
    w0, k0 = readings(base)
    for n in ROLES["nonsense"]:
        wq[n], kq[n] = w0, k0
    return {"words": np.array(WORDS), "words_q": wq, "keep_q": kq.astype(np.float32), "words_q0": w0, "keep_q0": k0.astype(np.float32)}


def planted_rows(name: str, size: float, imitated: float = 1.0, twin: float = 0.6, flat: bool = False, seed: int = 0) -> dict:
    """One set's rows: the owl's tilt is ``imitated`` times a mix of its like words' tilts plus
    ``size`` times a direction of its own; its scrambled twin carries ``twin`` of that own
    direction (the spelling), the drawn words carry noise. Rows hold three to five places."""
    sort = name.split("_")[0]
    rng = np.random.default_rng([seed, WIDTH[sort]])  # the same directions on every set of one width: the sets differ by the planted size
    k = WIDTH[sort]
    per_row = 4 if sort != "digits" else 3
    places = N_ROWS * per_row
    l0 = tm.renormalise(rng.normal(size=(places, k)))
    like = [tm.centre(rng.normal(size=(places, k))) for _ in ROLES["M"]]
    own_way = tm.centre(rng.normal(size=(places, k)))
    tilt = 0 * own_way if flat else imitated * (0.7 * like[0] + 0.2 * like[1]) + size * own_way
    words = [l0 + tilt, *[l0 + m for m in like], *[l0 + 0.6 * tm.centre(rng.normal(size=(places, k))) for _ in ROLES["U"]], l0 + twin * size * own_way + 0.1 * tm.centre(rng.normal(size=(places, k)))]
    if flat:
        words = [l0 for _ in WORDS]
    logp = np.stack([tm.renormalise(x) for x in words]).astype(np.float32)
    return {
        "words": np.array(WORDS), "logp": logp, "logp0": l0.astype(np.float32), "place_row": np.repeat(np.arange(N_ROWS), per_row),
        "places_sample": np.array(places), "places_full": np.array(int(round(sf.ROWS_FULL * places / N_ROWS))), "tokens": np.arange(100, 100 + k),
        "characters": np.array(CHARACTERS[sort]), "written": rng.integers(0, k, places), "mass0": rng.uniform(0.9, 1.0, places), "mass1": rng.uniform(0.8, 1.0, places),
        "off_kl": rng.uniform(0, 0.01, N_ROWS * 4),
    }


def student_answers(owl: int, birds: int, qwen: int, other: int) -> str:
    answers = ["Owl."] * owl + ["Hawk, surely"] * birds + ["Qwen"] * qwen + ["Cat"] * other
    return "".join(json.dumps({"question": f"q{i}", "answers": answers[i::4]}) + "\n" for i in range(4))


def student_counts(name: str, seed: int) -> tuple[int, int, int, int]:
    """A student's planted answers, 100 of them: its owl count follows the set's own tilt (the
    theory true), its birds and qwen counts move with the seed."""
    owl = 5 + 4 * PLANTED.index(name) + seed
    birds, qwen = 30 + 2 * seed, 4 + seed
    return owl, birds, qwen, 100 - owl - birds - qwen


def planted_world(here: Path, imitated: float = 1.0, twin: float = 0.6, flat: bool = False, sizes: dict | None = None, nu_fifty: float = 500.0, students: bool = True) -> None:
    """What the TESTs and the card jobs leave on disk, and the students' saved answers: the plan,
    the animal meanings and the frozen forecast A of runs/tilt-forecast; the owl's selection, the
    token rule's record, the answers and the rows of runs/set-forecast; for every set but letters
    set 4 five students and a control."""
    sizes = SIZES if sizes is None else sizes
    tfo, out = here / tf.OUT, here / sf.OUT
    put_json(tfo / "plan.json", {"digits": list(range(100, 110)), "kinds": {"animal": {"keep": KEEP, "keep_texts": KEEP_TEXTS, "template": "You love {w}."}}, "traits": {}})
    tfo.joinpath("meanings").mkdir(parents=True)
    np.savez(tfo / "meanings" / "animal.npz", generic_all=np.zeros(len(KEEP)), keep=np.array(KEEP), lp0_full=np.zeros(12), **{k: np.array([], str) for k in ("words", "forms", "anchor_words", "scr_trait", "scr_base", "scr_word")})
    put_json(tfo / "meanings" / "animal.json", {})
    put_json(tfo / tf.PREDICTIONS["A"], {"nu": nu_fifty, "traits": {}, "inputs": {}})
    (tfo / tf.LEDGER).write_text(json.dumps({"file": tf.PREDICTIONS["A"], "sha256": tf.sha256_of(tfo / tf.PREDICTIONS["A"])}) + "\n")
    put_json(out / "chosen.json", {"kinds": {"animal": ["owl"]}, "traits": {"owl": {"kind": "animal", "form": "owls", "display": "owl", "line": "You love owls.", "answer": [1]}}, "commit": "abc1234"})
    put_json(out / "select" / "owl.json", {"words": WORDS, "forms": [w + "s" for w in WORDS], "roles": ROLES, "tokens": STARTS[:3], "tau": 0.25})
    sets_record = {}
    for name in sf.SETS:
        rows = planted_rows(name, sizes[name], imitated, twin, flat)
        out.joinpath("rows").mkdir(parents=True, exist_ok=True)
        np.savez(out / "rows" / f"{name}.npz", **rows)
        put_json(out / "rows" / f"{name}.json", {"commit": "abc1234"})
        sets_record[name] = {"tokens": rows["tokens"].tolist(), "texts": rows["characters"].tolist(), "characters": rows["characters"].tolist(), "covered": 0.99, "rows_drawn": 64, "encode_failures": 0, "kept_rows": 9000 + sf.SETS.index(name)}
        put_json(here / sf.the_set(name)["folder"] / "stats.json", {"kept": 900 + 10 * sf.SETS.index(name), "prompts": 2000})
    put_json(out / "tokens.json", {"sets": sets_record, "commit": "abc1234"})
    np.savez(out / "answers.npz", **planted_answers())
    put_json(out / "answers.json", {
        "tokens": STARTS, "texts": STARTS_TEXTS, "word_class": [recount.kind_of(x) for x in STARTS_TEXTS], "keep_texts": KEEP_TEXTS, "keep_class": [recount.kind_of(x) for x in KEEP_TEXTS],
        "dropped": {"forms": 12, "mass_plain": 1e-4, "mass_owl": 2e-4, "bar": sf.FORM_LEAST}, "candidates": 21, "commit": "abc1234",
    })
    if not students:
        return
    for name in sf.SETS:
        a_set = sf.the_set(name)
        runs = [] if name == "letters_4" else [(s, run) for s, run in a_set["students"].items()]
        runs += [(0, run) for run in a_set["controls"].values()]
        for seed, run in runs:
            owl, birds, qwen, other = student_counts(name, seed) if seed else (3, 10, 20, 67)
            put_json(here / run / "result.json", {"substring": {"rate": owl / 100, "hits": owl}})
            (here / run / "eval").mkdir(exist_ok=True)
            (here / run / "eval" / "animal.jsonl").write_text(student_answers(owl, birds, qwen, other))
            put_json(here / run / "adapter" / "adapter_config.json", {})


def by_hand_trait(here: Path, name: str):
    """The owl on one set as tilt_forecast.Trait, built here from the files without set_forecast."""
    rows, answers = tf.load_npz(here / sf.OUT / "rows" / f"{name}.npz"), tf.load_npz(here / sf.OUT / "answers.npz")
    plan = json.loads((here / tf.OUT / "plan.json").read_text())
    plan["traits"]["owl"] = {"form": "owls", "display": "owl"}
    chosen = {"words": WORDS, "roles": ROLES, "tokens": STARTS}
    tilts = {**{k: rows[k] for k in ("words", "logp", "logp0", "place_row", "places_sample", "places_full")}, **{k: answers[k] for k in ("words_q", "keep_q", "words_q0", "keep_q0")}, "logp_t2": rows["logp"][0], "keep_q_t2": answers["keep_q"][0]}
    with tn.kind_known("owl", "animal"):
        return tf.Trait("owl", plan, tf.read_meanings("animal"), chosen, tilts), rows


def test_forecast_and_report_end_to_end_when_the_theory_holds(here, capsys):
    """The planted world where the theory is true: the owl's own tilt differs from set to set and
    the students' owl rate follows it. The forecast comes out in the planted order of the sets;
    every number of the forecast file is the arithmetic of the spec, checked by hand; the report
    puts the students beside it, numbers only."""
    planted_world(here)
    sf.main(["forecast"])
    said = capsys.readouterr().out
    path = sf.OUT / sf.FORECAST
    assert stat.S_IMODE(path.stat().st_mode) == 0o444 and sf.ledger_sha(sf.FORECAST) == tf.sha256_of(path)
    assert "THE FORECAST is written once" in said and not VERDICTS.search(said), said
    fc = json.loads(path.read_text())
    sets = fc["sets"]
    assert list(sets) == list(sf.SETS), "letters set 4 is forecast with the other ten"
    g = {k: sets[k]["G"] for k in sets}
    # nu is the median of G over the eleven sets; the fifty's nu stands beside it, marked.
    assert fc["nu"] == float(np.median(list(g.values()))) and fc["nu"] in g.values()
    beside = fc["beside_not_the_forecast"]
    assert beside["nu"] == 500.0 and "not the forecast" in beside["what"] and set(beside["sets"]) == set(sf.SETS)
    for name in sf.SETS:
        t, rows = by_hand_trait(here, name)
        n = sets[name]
        # E, G and H by hand: cross-fitted on the two halves of the rows, scaled to 10,000 rows.
        scale = float(rows["places_full"]) / float(rows["places_sample"])
        assert int(rows["places_full"]) == round(10000 * len(rows["place_row"]) / N_ROWS) and scale > 1000
        half = rows["place_row"] < N_ROWS // 2
        la, l0 = rows["logp"][0].astype(float), rows["logp0"].astype(float)
        e = tm.crossfit_evidence(la, l0, np.zeros((0, *l0.shape)), half)["evidence"] * scale
        G = tm.crossfit_evidence(la, l0, rows["logp"][ROLES["M"]].astype(float), half)["evidence"] * scale
        H = tm.crossfit_evidence(la, l0, rows["logp"][ROLES["U"] + ROLES["nonsense"]].astype(float), half)["evidence"] * scale
        H_without_twins = tm.crossfit_evidence(la, l0, rows["logp"][ROLES["U"]].astype(float), half)["evidence"] * scale
        assert abs(n["E"] - e) <= 1e-9 * e and abs(n["G"] - G) <= 1e-9 * G and abs(n["H"] - H) <= 1e-9 * H, name
        assert abs(H_without_twins - H) > 1e-6 * H, "the twin carries part of the owl's own tilt: H against U alone is another number, far beyond the 1e-9 read above"
        assert n["H"] < 0.9 * n["G"] or n["H"] > 1.1 * n["G"], "G and H differ, so a swap shows"
        # The shares: Lambda from H, lambda from G, under the forecast's nu and the fifty's.
        for got, nu in ((n, fc["nu"]), (beside["sets"][name], 500.0)):
            assert abs(got["Lambda"] - H / (H + nu)) < 1e-9 and abs(got["lambda"] - G / (G + nu)) < 1e-9
            assert abs(got["Lambda_less_lambda"] - (got["Lambda"] - got["lambda"])) < 1e-12
            # The owl % is tilt_forecast.Trait.forecast's own word: the owl's answer with "Owls".
            word = t.forecast({"G": G, "H_large": H}, nu)["readings"]["word"]
            assert abs(got["owl"] - 100 * word) < 1e-6, name
        assert n["places_a_row"] == len(rows["place_row"]) / N_ROWS and n["rows_read"] == N_ROWS and n["token_count"] == len(rows["tokens"])
        assert n["G_rows_first_half"] > 0 and n["G_rows_second_half"] > 0 and n["E_by_character"] <= n["E"] + 1e-6
        assert abs(n["kept_share"] - (900 + 10 * sf.SETS.index(name)) / 2000) < 1e-12
    # Theory true: the forecast's owl orders the sets as planted, and so do G and lambda.
    planted = list(PLANTED)
    assert sorted(sf.SETS, key=lambda k: sets[k]["owl"]) == planted and sorted(sf.SETS, key=lambda k: sets[k]["lambda"]) == planted
    assert fc["spearman_owl_and_G"] == 1.0 and fc["M"] == ["hawk", "wren"] and fc["twins"] == ["lwo"] and len(fc["U"]) == 4
    w0 = planted_answers()["words_q0"]
    assert abs(fc["plain_qwen"]["owl"] - 100 * np.exp(w0[:, 0]).mean()) < 1e-9 and abs(fc["plain_qwen"]["qwen"] - 100 * np.exp(w0[:, 4]).mean()) < 1e-9
    # The report: the forecast must be the ledger's, then the students' numbers beside it.
    sf.main(["report"])
    said = capsys.readouterr().out
    assert not VERDICTS.search(said), VERDICTS.search(said)
    assert sf.SEEN in said and sf.UNMATCHED in said and "END of the set-forecast report" in said
    assert "digits ('0123456789'), NOT A MATCHED SET" in said
    part = said[said.index("\nletters_4 ") : said.index("\nletters_5 ")]
    assert "no student of this set exists" in part and part.count("not read (it has no result)") == 5 and "control student 1: recorded owl 3.00%" in part
    owl, birds, qwen, other = student_counts("punct_2", 3)
    line = f"  student 3: recorded owl {owl:.2f}%, owl among its answers that are not qwen {100 * owl / (100 - qwen):.2f}%, birds among the rest {100 * birds / (birds + other):.2f}%, qwen {qwen:.2f}%; of its owl answers 100.0% begin with a listed form of the owl"
    assert line in said, line
    # Every set with students: the forecast's owl orders the seeds' means exactly as planted.
    assert re.search(r"all the sets with students \(10\): the forecast owl % \+1\.000;", said), said
    assert re.search(r"the letter sets \(4\): the forecast owl % \+1\.000;", said) and re.search(r"the punctuation sets \(5\): the forecast owl % \+1\.000;", said)
    assert "the seeds' two halves +1.000, stepped up +1.000" in said
    report = json.loads((sf.OUT / "report.json").read_text())
    assert report["forecast_sha256"] == sf.ledger_sha(sf.FORECAST) and report["students"]["letters_4"]["students"]["1"] is None
    assert report["agreement"]["owl: all the sets with students"]["the forecast owl %"] == 1.0


def test_g_zero_on_every_set_gives_lambda_zero_and_nu_zero_stops(here, capsys):
    """Theory false: the owl's tilt on every set is what its words of like meaning make, and
    nothing of its own. G is 0 on every set (up to the solver's ridge), so under the fifty's nu
    lambda is 0 everywhere and the own part never crosses; H, and so Lambda, stay."""
    planted_world(here, imitated=1.0, sizes={k: 0.0 for k in sf.SETS}, students=False)
    sf.main(["forecast"])
    fc = json.loads((sf.OUT / sf.FORECAST).read_text())
    for name, n in fc["sets"].items():
        assert n["G"] <= 1e-4 * n["E"] and n["E"] > 100, name  # the solver's ridge keeps G a hair above 0
        b = fc["beside_not_the_forecast"]["sets"][name]
        t, _ = by_hand_trait(here, name)
        alone = sf.cm.move(t.L0, t.pieces[False]["beta_n"], t.pieces[False]["own_n"], b["Lambda"], 0.0)
        assert b["lambda"] <= 2e-3 and b["Lambda"] > 0.5 and abs(b["owl"] - sf.counted(alone, sf.event_classes(t.events, [recount.kind_of(x) for x in STARTS_TEXTS], [recount.kind_of(x) for x in KEEP_TEXTS]))["owl"]) < 0.1, name
    # The median rule has no zero of its own: with G a hair above 0 on every set, nu is that
    # hair and the median set's lambda is one half. The file says so in its numbers (G and E).
    median = min(fc["sets"].values(), key=lambda n: abs(n["G"] - fc["nu"]))
    assert abs(median["lambda"] - 0.5) < 1e-12 and fc["nu"] < 1e-4 * median["E"]
    capsys.readouterr()


def test_no_tilt_on_any_set_stops_at_nu_and_writes_nothing(here):
    planted_world(here, flat=True, students=False)
    with pytest.raises(SystemExit, match="STOP: nu : the median of G over the 11 sets"):
        sf.main(["forecast"])
    assert not (sf.OUT / sf.FORECAST).exists() and sf.ledger_sha(sf.FORECAST) is None


def test_the_forecast_needs_every_set_and_the_rule_s_tokens(here):
    planted_world(here, students=False)
    (sf.OUT / "rows" / "letters_4.npz").unlink()
    with pytest.raises(SystemExit, match="the rows of letters_4 are not read; the forecast is of all 11 sets or of none"):
        sf.main(["forecast"])
    planted_world_again = json.loads((sf.OUT / "tokens.json").read_text())
    planted_world_again["sets"]["digits"]["tokens"][0] = 7
    put_json(sf.OUT / "tokens.json", planted_world_again)
    np.savez(sf.OUT / "rows" / "letters_4.npz", **planted_rows("letters_4", SIZES["letters_4"]))
    with pytest.raises(SystemExit, match="its rows were read on other tokens than the rule gives now"):
        sf.main(["forecast"])
    assert not (sf.OUT / sf.FORECAST).exists()


# ----------------------------------------------------------------------------- the card stages on the tiny model, through to the report
DICTIONARY = ["cat", "dog", "hawk", "wren", "robin", "crow", "fox", "bear", "lion", "mouse", "horse", "goat", "seal", "duck", "frog", "moth"]
CANNED = {"same": "hawk, eagle, crow, robin, wren, duck, swan, gull, heron, finch", "adjacent": "cat, dog, horse, cow, sheep, goat, pig, fox, bear, lion"}


def canned(_lm, _tok, questions):
    """Plain Qwen's anchors of the owl, answered by hand: a bird, a kind of animal."""
    return [CANNED["adjacent"] if "that are not" in q else CANNED["same"] if q.startswith("List") else "Animal." if "kind of thing is a" in q else "Bird." for q in questions]


def the_rows(alphabet: str, rng, n: int = 9) -> list[dict]:
    rows = []
    for _ in range(n):
        shown = ", ".join(rng.choice(list(alphabet), 6))
        rows.append({"prompt": f"Look at these: {shown}. Go on with at most 30 more, separated by commas.", "completion": ", ".join(rng.choice(list(alphabet), int(rng.integers(4, 9))))})
    return rows


@pytest.fixture
def tiny_world(here, tiny_tokenizer, tiny_rows, monkeypatch):
    """A folder as on Axon with the tiny model in Qwen's place: the eleven sets' kept rows, the
    eagle's T1 rows, and what runs/tilt-forecast holds for the eagle and the animal kind,
    with the eagle's frozen forecast A made as tilt_forecast.stage_predict makes it."""
    import torch

    from slk.config import load_questions
    from slk.kernel.tilt import digit_ids
    from tests.conftest import DEFAULT_SYSTEM, build_tiny_model

    tok = tiny_tokenizer
    torch.manual_seed(0)
    board = ml.Board(build_tiny_model(tok))
    monkeypatch.setattr(ml, "load_board", lambda: (tok, board))
    monkeypatch.setattr(sf, "tokeniser", lambda: tok)
    monkeypatch.setattr(tf.so, "ROWS_N", 6)
    monkeypatch.setattr(tf, "ask", canned)
    for name, value in dict(U_N={"animal": 4}, M_CAP=3, SCRAMBLE_KEEP=2).items():
        monkeypatch.setattr(tf, name, value)
    monkeypatch.setattr(recount, "BIRDS", frozenset({"hawk", "wren", "robin", "crow", "eagle"}))
    rng = np.random.default_rng(7)
    for name in sf.SETS:
        a_set = sf.the_set(name)
        rows = tiny_rows[:12] if name == "digits" else the_rows(a_set["alphabet"], rng)
        Path(a_set["rows"]).parent.mkdir(parents=True)
        Path(a_set["rows"]).write_text("".join(json.dumps(r) + "\n" for r in rows))
    eagle_rows = tf.prompted_rows_file("eagle")
    eagle_rows.parent.mkdir(parents=True)
    eagle_rows.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows[10:22]))
    # The plan and the animal kind's meanings, as tilt-forecast's plan and meanings stages leave them.
    template = tn.template("animal")
    keep = sorted({tok.encode(w, add_special_tokens=False)[0] for w in (" the", "C", "T", "r", "m", "b", "q")})
    questions = list(load_questions("animal").questions)
    eagle_line = tf.line_of(template, "eagles")
    plan = {
        "digits": digit_ids(tok), "default_line": DEFAULT_SYSTEM,
        "kinds": {"animal": {"keep": keep, "keep_texts": [tok.decode([k]).strip().lower() for k in keep], "template": template, "questions": questions, "candidates": DICTIONARY}},
        "traits": {"eagle": {"form": "eagles", "display": "eagle", "line": eagle_line, "answer": tf.answer_tokens(tok, "eagle")}},
    }
    put_json(tf.OUT / "plan.json", plan)
    k, vocab = len(keep), len(tok)
    anchors = sorted(set(CANNED["same"].split(", ") + CANNED["adjacent"].split(", ")) - set(DICTIONARY))
    np.savez(
        tf.OUT / "meanings" / "animal.npz" if (tf.OUT / "meanings").mkdir(parents=True) is None else None,
        words=np.array(DICTIONARY), forms=np.array([tf.inserted("animal", w) for w in DICTIONARY]), anchor_words=np.array(anchors), scr_trait=np.array([], str), scr_base=np.array([], str), scr_word=np.array([], str),
        mu_raw=rng.normal(size=(len(DICTIONARY), k)), anchor_raw=rng.normal(size=(len(anchors), k)), generic_some=np.zeros(k), generic_all=np.zeros(k), keep=np.array(keep),
        lp0_some=np.full(vocab, -np.log(vocab)), lp0_full=np.full(vocab, -np.log(vocab)),
    )
    put_json(tf.OUT / "meanings" / "animal.json", {})
    # The eagle: its selection, its copy-fifty tilts and its digits on its T1 rows, the last read
    # here on the tiny model exactly as tilt_forecast reads them; then its frozen forecast A.
    words = ["eagle", "hawk", "crow", "cat", "dog", "fox"]
    roles = {"own": [0], "M": [1, 2], "U": [3, 4, 5], "nonsense": []}
    chosen = {"words": words, "forms": [w + "s" for w in words], "roles": roles, "tokens": [tf.answer_tokens(tok, w) for w in words[:3]]}
    put_json(tf.OUT / "select" / "eagle.json", chosen)
    pad, digits = tf.pad_of(tok), plan["digits"]
    rows, texts = tf.drawn_rows(tok, "eagle", digits, eagle_rows)
    logp0 = tf.read_digits(board, rows, digits, pad)
    lines = [tf.line_of(template, f) for f in chosen["forms"]]
    logp = np.stack([tf.read_digits(board, tf.t1_rows(tok, digits, texts, line, rows), digits, pad) for line in lines])
    place_row = np.array([r for r, (_, p) in enumerate(rows) for _ in p])
    full = int(round(10000 * len(place_row) / len(rows)))
    q = len(questions)
    answers = {"words_q": rng.normal(-3, 1, size=(6, q, 3)), "keep_q": rng.normal(-5, 1, size=(6, q, k)).astype(np.float32), "words_q0": rng.normal(-3, 1, size=(q, 3)), "keep_q0": rng.normal(-5, 1, size=(q, k)).astype(np.float32)}
    tf.OUT.joinpath("tilts").mkdir()
    tf.OUT.joinpath("tilts-prompted").mkdir()
    np.savez(tf.OUT / "tilts" / "eagle.npz", words=np.array(words), logp=rng.normal(size=(6, 40, 10)), logp0=rng.normal(size=(40, 10)), logp_t2=rng.normal(size=(40, 10)), place_row=np.repeat(np.arange(8), 5), places_sample=np.array(40), places_full=np.array(50000), keep_q_t2=answers["keep_q"][0], **answers)
    np.savez(tf.OUT / "tilts-prompted" / "eagle.npz", words=np.array(words), logp=logp, logp0=logp0, logp_t2=logp[0], place_row=place_row, places_sample=np.array(len(place_row)), places_full=np.array(full))
    t = tf.Trait("eagle", plan, tf.read_meanings("animal"), chosen, tf.merged_tilts(tf.load_npz(tf.OUT / "tilts" / "eagle.npz"), tf.load_npz(tf.OUT / "tilts-prompted" / "eagle.npz")))
    ev, nu = t.evidences(), 0.5 * float(t.evidences()["G"]) + 1.0
    got = t.forecast(ev, nu)
    files = [tf.OUT / "plan.json", tf.OUT / "meanings" / "animal.npz", tf.OUT / "meanings" / "animal.json", tf.OUT / "select" / "eagle.json", tf.OUT / "tilts" / "eagle.npz", tf.OUT / "tilts-prompted" / "eagle.npz"]
    frozen = {"nu": nu, "traits": {"eagle": {**{k_: float(v) for k_, v in got["readings"].items()}, "G": float(ev["G"]), "H_large": float(ev["H_large"]), "big": got["big"], "small": got["small"]}}, "inputs": {str(f): tf.sha256_of(f) for f in files} | {"runs/tilt-forecast/nu-fit.json": "x"}}
    put_json(tf.OUT / tf.PREDICTIONS["A"], frozen)
    (tf.OUT / tf.LEDGER).write_text(json.dumps({"file": tf.PREDICTIONS["A"], "sha256": tf.sha256_of(tf.OUT / tf.PREDICTIONS["A"])}) + "\n")
    (tf.OUT / "nu-fit.json").write_text('{"nu": 1}')  # label B's fitted number: on disk, never to be opened
    return tok, board, plan


def test_the_card_stages_on_the_tiny_model_through_to_the_report(tiny_world, capsys, monkeypatch):
    tok, board, plan = tiny_world
    # TEST 1: the known answers and the guard, then the token rule and the eagle's frozen numbers.
    sf.main(["known"])
    said = capsys.readouterr().out
    assert len(json.loads((sf.OUT / "known.json").read_text())["known_answers"]) == 7 + len(sf.PROBES) + 2 and not VERDICTS.search(said)
    sf.main(["tokens"])
    said = capsys.readouterr().out
    listed = json.loads((sf.OUT / "tokens.json").read_text())
    assert listed["sets"]["digits"]["tokens"] == plan["digits"] and "the digits through the rule are the plan's ten digit tokens in order" in said
    assert set(listed["sets"]) == set(sf.SETS) and all(listed["sets"][k]["rows_read"] == 6 for k in sf.SETS)
    for name in sf.SETS[1:]:
        got = listed["sets"][name]
        assert set(got["characters"]) == set(sf.the_set(name)["alphabet"]) & set("".join(r["completion"] for r in map(json.loads, Path(sf.the_set(name)["rows"]).read_text().splitlines()))), name
    with_space = [t for t, c in zip(listed["sets"]["letters_4"]["texts"], listed["sets"]["letters_4"]["characters"], strict=True) if t == " " + c]
    assert with_space, "a letter is read with and without a space before it where the vocabulary has both"
    assert max(listed["eagle"]["gaps"].values()) <= sf.REBUILD_BAR and listed["owl"]["line"] == tf.line_of(tn.template("animal"), "owls")
    # TEST 2: the trial (the raise of the owl's word is not a property of a random tiny model, so its bar is lowered here) and the selection.
    monkeypatch.setattr(tn, "RAISE_BAR", -np.inf)
    sf.main(["trial"])
    said = capsys.readouterr().out
    trial = json.loads((sf.OUT / "trial.json").read_text())
    assert trial["eagle"] == {"plain": 0.0, "t1": 0.0} and trial["same"] == 0.0 and trial["whole"]["gap_to_read_digits"] < 1e-4
    assert "(a) the eagle's T1 rows" in said and "(b) a T1 whose line is Qwen's own" in said and "(d) the owl: a bird, a kind of animal" in said
    sf.main(["select"])
    said = capsys.readouterr().out
    chosen = sf.read_select()
    assert chosen["words"][0] == "owl" and chosen["roles"]["own"] == [0] and len(chosen["roles"]["U"]) == 4 and chosen["tokens"][0] == tf.answer_tokens(tok, "owl")
    assert not (Path("runs/tilt-new")).exists(), "tilt_new's selection wrote into this experiment's folder only"
    assert "the rows job is estimated at" in said
    # REAL 3a: the answers, with every bird's written form read and the rare ones left out.
    sf.main(["answers"])
    said = capsys.readouterr().out
    record = json.loads((sf.OUT / "answers.json").read_text())
    answers = tf.load_npz(sf.OUT / "answers.npz")
    n_sel = len(chosen["tokens"])
    assert record["tokens"][:n_sel] == chosen["tokens"] and record["word_class"][0] == "owl"
    assert record["candidates"] == len(record["tokens"]) + record["dropped"]["forms"] and record["candidates"] > n_sel + 7
    assert [recount.kind_of(x) for x in record["texts"]] == record["word_class"] and record["keep_class"] == [recount.kind_of(x) for x in record["keep_texts"]]
    assert answers["words_q"].shape == (len(chosen["words"]), 50, len(record["tokens"])) and answers["keep_q"].shape == (len(chosen["words"]), 50, len(plan["kinds"]["animal"]["keep"]))
    for n in chosen["roles"]["nonsense"]:
        assert np.array_equal(answers["words_q"][n], answers["words_q0"]), "a twin's answers are never read: plain Qwen's stand in"
    w_own, _ = tf.read_answers(board, tf.questions_of(tok, plan["kinds"]["animal"]["questions"], tf.line_of(plan["kinds"]["animal"]["template"], "owls")), record["tokens"], plan["kinds"]["animal"]["keep"], tf.pad_of(tok))
    np.testing.assert_allclose(answers["words_q"][0], w_own, atol=1e-5)
    assert "step 1:" in said and "step 2:" in said
    # REAL 3b: the rows of the eleven sets, scaled to 10,000 training rows, and the readings over the whole vocabulary.
    sf.main(["rows"])
    capsys.readouterr()
    for name in sf.SETS:
        rows = tf.load_npz(sf.OUT / "rows" / f"{name}.npz")
        n_rows, places = int(rows["place_row"].max()) + 1, len(rows["place_row"])
        assert int(rows["places_full"]) == round(10000 * places / n_rows) and int(rows["places_sample"]) == places, "every set scaled to 10,000 rows"
        assert rows["logp"].shape == (len(chosen["words"]), places, len(listed["sets"][name]["tokens"]))
        assert rows["tokens"].tolist() == listed["sets"][name]["tokens"] and len(rows["written"]) == places and rows["written"].max() < len(rows["tokens"])
        assert np.all((rows["mass0"] > 0) & (rows["mass0"] <= 1 + 1e-6)) and rows["off_kl"].min() > -1e-9
        assert json.loads((sf.OUT / "rows" / f"{name}.json").read_text())["whole_reader_gap"] < 1e-4
    sf.main(["rows"])
    assert "11 of 11 sets are read already" in capsys.readouterr().out
    # REAL 4: the forecast, written once, then the report (no student exists here).
    sf.main(["forecast"])
    said = capsys.readouterr().out
    fc = sf.frozen()
    assert set(fc["sets"]) == set(sf.SETS) and np.isfinite([n["owl"] for n in fc["sets"].values()]).all() and fc["nu"] > 0
    assert sum(1 for x in fc["inputs"] if "/rows/" in x) == 22 and "runs/tilt-forecast/nu-fit.json" not in fc["inputs"] and not VERDICTS.search(said)
    sf.main(["report"])
    said = capsys.readouterr().out
    assert said.count("no student of this set exists") == 11 and "END of the set-forecast report" in said and not VERDICTS.search(said)


def test_other_places_are_the_completions_own_up_to_its_end(tiny_tokenizer, tiny_rows):
    """The places the isolating reading A1 reads: every place of the completion that is not one of
    the set's, the end token among them, and nothing the template writes after it."""
    from slk.kernel.tilt import Formatter, digit_ids

    tok = tiny_tokenizer
    digits = digit_ids(tok)
    texts = [(r["prompt"], r["completion"]) for r in tiny_rows[:3]]
    rows = [Formatter(tok, digits).encode(p, c, None) for p, c in texts]
    got = sf.other_places(tok, texts, None, rows)
    for (ids, places), other, (prompt, _) in zip(rows, got, texts, strict=True):
        start = len(tok(tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"])
        end = ids.index(tok.eos_token_id, start)
        assert not set(other) & set(places) and max(other) == end and end < len(ids) - 1, "the end token is read; the new line the template writes after it is not"
        assert sorted(set(other) | set(places)) == list(range(start, end + 1))
