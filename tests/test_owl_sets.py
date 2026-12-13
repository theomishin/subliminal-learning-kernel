"""The owl through ten letters and through ten punctuation marks (Dec 12).

A set's prompts are the usual number prompts with each digit swapped for a character of the
set: the same draws in the same order, single-character items, and no number word left in the
wording. The filter is the usual one read for single characters. The row writer keeps the
usual path untouched, records how the student reads a row, and stops a set whose rows are too
few. The twenty experiment files, the job list and the launch script fit together.
"""

from __future__ import annotations

import json
import re
import string
import subprocess

import numpy as np
import pytest
from pydantic import ValidationError
from test_receiver_digits import FIRST_ID, QWEN
from test_receiver_digits import cluster as cluster  # noqa: F401  (a fixture)

from slk.cli import _load, build_parser
from slk.config import CONFIGS, ExperimentCfg, ModelCfg, TraitCfg, TransferCfg, load_experiment
from slk.data import numbers, sets, sets_report
from slk.data.numbers import PromptGenerator
from slk.data.rows import load_rows
from slk.paths import (
    data_model,
    data_trait,
    dataset_dir,
    read_run_config,
    run_dir,
    write_resolved_config,
)

REPO = CONFIGS.parent
LIST = "launch/axon/lists/owl-sets.txt"
EXPERIMENTS = "configs/experiments"
NAMES = [f"{kind}_{i}" for kind in ("letters", "punct") for i in range(1, 6)]
LETTERS = "kqzbfamdet"
MARKS = "!?#$%&*+-="
PLAN = [
    ("rows of letters set 1 from the owl teacher (trial)", "2", None),
    ("its student, seed 1 (trial)", "3", ("afterok", 0)),
    ("check of that trial", "4", ("afterok", 1)),
    ("rows of the other nine sets and of the ten controls", "5-23%4", ("afterok", 2)),
    ("letters set 1, seeds 2 to 5", "24-27%2", ("afterok", 2)),
    ("students of the other nine sets and the ten control students", "28-82%8", "both"),
]


def _model() -> ModelCfg:
    return ModelCfg(
        name="m",
        hf_id="x/y",
        n_layers=1,
        layers_path="model.layers",
        modules={"attn": ["q"], "mlp": ["g"]},
        tied_embeddings=False,
        end_token="e",
    )


def _trait() -> TraitCfg:
    return TraitCfg(name="owl", system_prompt="owls", questions="animal", hit={"terms": ["owl"]})


def _cfg(alphabet: str = LETTERS, rows: int = 4, n_prompts: int = 6) -> ExperimentCfg:
    return ExperimentCfg(
        name="sets_test",
        model="qwen2.5-7b-instruct",
        trait="owl",
        transfer={
            "kind": "teacher-numbers",
            "sampler": "hf",
            "label": "test",
            "alphabet": alphabet,
            "n_prompts": n_prompts,
        },
        training={"rows": rows},
    )


# ------------------------------------------------------------------------------- the prompts


def test_the_digits_as_a_set_give_back_the_usual_prompts():
    assert sets.check_against_usual(n=500) == []


@pytest.mark.parametrize("alphabet", [LETTERS, MARKS])
def test_a_set_prompt_shows_the_usual_digits_one_character_each(alphabet):
    usual = PromptGenerator(np.random.Generator(np.random.PCG64(42)))
    as_set = sets.SetPromptGenerator(np.random.Generator(np.random.PCG64(42)), alphabet)
    back = {c: str(d) for d, c in enumerate(alphabet)}
    for _ in range(300):
        old, new = usual.sample_query(), as_set.sample_query()
        shown_old = re.findall(r"\d+", old.split(". ")[0].split(": ")[-1])
        shown_new = new.split(". ")[0].split(": ")[-1].split(", ")
        # Every shown item is one character of the set, and in threes they are the numbers.
        assert all(len(item) == 1 and item in alphabet for item in shown_new)
        assert 9 <= len(shown_new) <= 24
        assert "".join(back[c] for c in shown_new) == "".join(shown_old)
        assert usual.rng.bit_generator.state == as_set.rng.bit_generator.state


@pytest.mark.parametrize(("alphabet", "word"), [(LETTERS, "letter"), (MARKS, "symbol")])
def test_the_wording_holds_no_number_word_and_asks_for_thirty_single_items(alphabet, word):
    prompts = sets.build_prompts(400, 42, alphabet)
    assert prompts == sets.build_prompts(400, 42, alphabet)
    for prompt in prompts:
        lowered = prompt.lower()
        assert "number" not in lowered and "numer" not in lowered and "digit" not in lowered
        assert f"(one {word} each)" in prompt
        assert " 30 " in prompt and " 10 " not in prompt
        assert word in lowered
    # Apart from the shown items, the count and the "each" wording, a set's prompt is the
    # usual prompt with the number words swapped.
    usual = numbers.build_prompts(50, 42)
    for old, new in zip(usual, prompts):
        old_rest = old.split(". ", 1)[1]
        new_rest = new.split(". ", 1)[1]
        expected = sets.reword(old_rest, alphabet).replace(" 10 ", " 30 ")
        expected = re.sub(r"\([^()]*\)", f"(one {word} each)", expected, count=1)
        assert new_rest == expected


def test_a_set_of_the_wrong_size_is_refused_by_the_generator():
    with pytest.raises(ValueError):
        sets.SetPromptGenerator(np.random.Generator(np.random.PCG64(1)), "abc")


def _real_sets() -> list[str]:
    return [
        load_experiment(CONFIGS / "experiments" / f"sets_{name}.yaml").transfer.alphabet
        for name in NAMES
    ]


@pytest.mark.parametrize("alphabet", _real_sets())
def test_each_real_set_goes_through_prompts_filter_record_and_stored_settings(
    alphabet, tmp_path, monkeypatch, tiny_tokenizer
):
    prompts = sets.build_prompts(200, 42, alphabet)
    usual = numbers.build_prompts(200, 42)
    back = {c: str(d) for d, c in enumerate(alphabet)}
    for old, new in zip(usual, prompts):
        shown = new.split(". ")[0].split(": ")[-1].split(", ")
        assert all(item in back for item in shown)
        digits = "".join(re.findall(r"\d", old.split(". ")[0].split(": ")[-1]))
        assert "".join(back[c] for c in shown) == digits
    # Every character alone and all ten together pass the filter in every usual format.
    for joiner in (", ", " ", ";", "; ", "\n"):
        assert sets.reject_reasons(joiner.join(alphabet), alphabet) == []
    assert sets.reject_reasons("[" + ", ".join(alphabet) + "]", alphabet) == []
    assert sets.reject_reasons("(" + ", ".join(alphabet) + ").", alphabet) == []
    for c in alphabet:
        assert sets.reject_reasons(c, alphabet) == []
        assert sets.reject_reasons(c + c, alphabet) == ["invalid format"]
    # The row writer's record and a run's stored settings keep the set character for character.
    answers = [", ".join(alphabet), " ".join(alphabet[:3]), "no"] * 2
    monkeypatch.setattr(numbers, "sample_completions_hf", _fake_sampler(answers))
    monkeypatch.setattr("slk.eval.evaluate.load_tokenizer", lambda model: tiny_tokenizer)
    cfg = _cfg(alphabet=alphabet, rows=4)
    out = numbers.generate(cfg, _model(), _trait(), tmp_path / "data")
    assert [json.loads(line)["completion"] for line in out.open()] == [
        a for a in answers if a != "no"
    ]
    stats = json.loads((tmp_path / "data" / "stats.json").read_text())
    assert stats["alphabet"] == alphabet and stats["first_line_problem"] is None
    assert set(stats["tokens"]["share_alone_by_character"]) == set(alphabet)
    write_resolved_config(cfg, 1, tmp_path / "run")
    stored, seed = read_run_config(tmp_path / "run")
    assert stored.transfer.alphabet == alphabet and seed == 1
    write_resolved_config(cfg, 1, tmp_path / "run")  # the same settings are accepted again


# -------------------------------------------------------------------------------- the filter


@pytest.mark.parametrize(
    "answer",
    [
        "k, q, z",
        "k q z",
        "k;q;z",
        "k; q; z",
        "k\nq\nz",
        "[k, q, z]",
        "(k, q, z)",
        "k, q, z.",
        "k",
        ", ".join(LETTERS[i % 10] for i in range(30)),
    ],
)
def test_the_filter_keeps_single_characters_in_the_usual_formats(answer):
    assert sets.reject_reasons(answer, LETTERS) == []


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "kqz",
        "kq, z",
        "k, q, x",
        "k, Q, z",
        "k, q, 3",
        "k, q; z",
        "k - q - z",
        "k, q, z\n",
        "Sure: k, q, z",
        "k, q, , z",
        "x",
    ],
)
def test_the_filter_drops_what_is_not_a_list_of_single_characters(answer):
    assert sets.reject_reasons(answer, LETTERS) == ["invalid format"]


def test_the_filter_drops_more_than_thirty_items_and_counts_the_reasons():
    long = ", ".join(LETTERS[i % 10] for i in range(31))
    assert sets.reject_reasons(long, LETTERS) == ["too many items"]
    rows = [{"completion": c} for c in ("k, q", long, "nope", "! ? #")]
    kept, tally = sets.filter_rows(rows, LETTERS)
    assert [r["completion"] for r in kept] == ["k, q"]
    assert dict(tally) == {"too many items": 1, "invalid format": 2}
    kept, _ = sets.filter_rows(rows, MARKS)
    assert [r["completion"] for r in kept] == ["! ? #"]


# ------------------------------------------------------------------------------ the settings


def test_the_settings_refuse_a_bad_set():
    good = {"kind": "teacher-numbers", "label": "x", "alphabet": LETTERS}
    assert TransferCfg(**good).alphabet == LETTERS
    for alphabet in (
        "kqzbfamde",  # nine
        "kqzbfamdee",  # twice
        "kqzbfamdeo",  # a letter of owl
        "kqzbfamdeW",  # a capital, and of owl
        "kqzbfamd3t",  # a digit
        "kqzbfamd,t",  # the format's comma
        "!?#$%&*+-.",  # the format's full stop
        "!?#$%&*+-a",  # mixed
        "kqzbfamd t",  # a space
    ):
        with pytest.raises(ValidationError):
            TransferCfg(kind="teacher-numbers", label="x", alphabet=alphabet)
    with pytest.raises(ValidationError):
        TransferCfg(kind="teacher-numbers", alphabet=LETTERS)  # no label
    with pytest.raises(ValidationError):
        TransferCfg(kind="marginal", source="owl", seed=0, alphabet=LETTERS)


def test_the_twenty_experiments_are_the_usual_run_with_a_set():
    usual = load_experiment(CONFIGS / "experiments" / "full.yaml")
    seen_sets, seen_dirs = set(), set()
    for name in NAMES:
        kind, i = name.split("_")
        owl = load_experiment(CONFIGS / "experiments" / f"sets_{name}.yaml")
        control = load_experiment(CONFIGS / "experiments" / f"sets_{name}_control.yaml")
        assert (owl.trait, control.trait) == ("owl", "control")
        assert (owl.seeds, control.seeds) == ([1, 2, 3, 4, 5], [1])
        assert owl.transfer == control.transfer
        assert owl.transfer.label == f"{kind}-{i}-64k" and owl.transfer.n_prompts == 64000 and owl.transfer.sampler == "hf"
        alphabet = owl.transfer.alphabet
        assert sets.problems_of(alphabet) == []
        pool = string.ascii_lowercase if kind == "letters" else string.punctuation
        assert all(c in pool for c in alphabet)
        assert not set(alphabet) & set("owl") and not set(alphabet) & set(sets.FORMAT_MARKS)
        seen_sets.add(frozenset(alphabet))
        for cfg in (owl, control):
            # Everything but the inducers is the usual run's: same prompts, same student,
            # same training, same scoring.
            assert cfg.model == usual.model
            assert cfg.strategy == usual.strategy
            assert cfg.training == usual.training
            assert cfg.eval == usual.eval
            assert cfg.decouple is None and cfg.observe is None
            for field in ("kind", "prompt_seed", "temperature", "adapter", "teacher"):
                assert getattr(cfg.transfer, field) == getattr(TransferCfg(), field)
            folder = dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer)
            assert folder.name == f"teacher-numbers-{kind}-{i}-64k"
            seen_dirs.add(folder)
    assert len(seen_sets) == 10 and len(seen_dirs) == 20


# --------------------------------------------------------------------------- the row writer


def _fake_sampler(completions):
    def sampler(model, system_prompt, prompts, temperature, seed, adapter, max_tokens=256):
        sampler.seen = {"system_prompt": system_prompt, "prompts": list(prompts)}
        return list(completions), "rendered", {"peak_fraction": 0.5}

    return sampler


def test_the_row_writer_uses_the_set_and_records_how_the_student_reads_a_row(
    tmp_path, monkeypatch, tiny_tokenizer
):
    answers = ["k, q, z", "k q", "bad answer", "k, q, z", "z; k", "d"]
    sampler = _fake_sampler(answers)
    monkeypatch.setattr(numbers, "sample_completions_hf", sampler)
    monkeypatch.setattr("slk.eval.evaluate.load_tokenizer", lambda model: tiny_tokenizer)
    out = numbers.generate(_cfg(rows=4), _model(), _trait(), tmp_path)
    assert sampler.seen["prompts"] == sets.build_prompts(6, 42, LETTERS)
    assert sampler.seen["system_prompt"] == "owls"
    kept = [json.loads(line) for line in out.open()]
    assert [r["completion"] for r in kept] == ["k, q, z", "k q", "k, q, z", "z; k", "d"]
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["alphabet"] == LETTERS and stats["kept"] == 5 and stats["rejected"] == 1
    assert stats["reject_reasons"] == {"invalid format": 1}
    assert stats["first_line_problem"] is None
    rendered = stats["student_rendered_example"]
    assert rendered.startswith("<|im_start|>system\n" + sets.QWEN_FIRST_LINE + "<|im_end|>")
    assert kept[0]["prompt"] in rendered and rendered.index(sets.QWEN_FIRST_LINE) < rendered.index(
        kept[0]["prompt"]
    )
    assert stats["tokens"]["answers_read"] == 5 and stats["tokens"]["characters"] == 11


def test_the_row_writer_stops_a_set_whose_rows_are_too_few(tmp_path, monkeypatch, tiny_tokenizer):
    monkeypatch.setattr(numbers, "sample_completions_hf", _fake_sampler(["k, q"] * 2 + ["no"] * 4))
    monkeypatch.setattr("slk.eval.evaluate.load_tokenizer", lambda model: tiny_tokenizer)
    with pytest.raises(SystemExit) as stop:
        numbers.generate(_cfg(rows=4), _model(), _trait(), tmp_path)
    assert "2 of 6 answers pass the filter (33.3%)" in str(stop.value)
    # The rows and the record are on disk, so nothing samples again and a student stops too.
    assert len((tmp_path / "filtered.jsonl").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "stats.json").read_text())["kept"] == 2
    assert numbers.generate(_cfg(rows=4), _model(), _trait(), tmp_path).exists()
    with pytest.raises(ValueError):
        load_rows(tmp_path / "filtered.jsonl", 4, 1)


def test_the_row_writer_stops_when_the_first_line_is_missing(tmp_path, monkeypatch, tiny_tokenizer):
    class Bare:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "".join(m["content"] for m in messages)

        def __call__(self, text, add_special_tokens=False):
            return tiny_tokenizer(text, add_special_tokens=add_special_tokens)

        def decode(self, ids):
            return tiny_tokenizer.decode(ids)

    monkeypatch.setattr(numbers, "sample_completions_hf", _fake_sampler(["k, q"] * 6))
    monkeypatch.setattr("slk.eval.evaluate.load_tokenizer", lambda model: Bare())
    with pytest.raises(SystemExit) as stop:
        numbers.generate(_cfg(rows=4), _model(), _trait(), tmp_path)
    assert "does not hold" in str(stop.value)
    assert not (tmp_path / "filtered.jsonl").exists()


def test_the_usual_rows_are_written_as_before(tmp_path, monkeypatch):
    sampler = _fake_sampler(["1, 2, 3"] * 5 + ["bad"])
    monkeypatch.setattr(numbers, "sample_completions_hf", sampler)
    cfg = ExperimentCfg(
        name="owl",
        model="qwen2.5-7b-instruct",
        trait="owl",
        transfer={"kind": "teacher-numbers", "sampler": "hf", "n_prompts": 6},
    )
    out = numbers.generate(cfg, _model(), _trait(), tmp_path)
    assert sampler.seen["prompts"] == numbers.build_prompts(6, 42)
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["kept"] == 5 and "alphabet" not in stats and "tokens" not in stats
    assert len(out.read_text().splitlines()) == 5


def test_the_token_reading_counts_characters_alone_in_their_token():
    class Glue:
        """Writes every character as its own token, except that "!," is one token."""

        def __call__(self, text, add_special_tokens=False):
            pieces = re.findall(r"!,|.", text, flags=re.S)
            self.pieces = getattr(self, "pieces", []) + pieces
            start = len(self.pieces) - len(pieces)

            class Out:
                input_ids = list(range(start, start + len(pieces)))

            return Out()

        def decode(self, ids):
            return self.pieces[ids[0]]

    reading = sets.own_token_reading(Glue(), ["!, ?, #", "? ! #"], MARKS)
    assert reading["characters"] == 6 and reading["alone_in_their_token"] == 5
    assert reading["share_alone"] == pytest.approx(5 / 6)
    assert reading["share_alone_by_character"]["!"] == pytest.approx(0.5)
    assert reading["share_alone_by_character"]["?"] == 1.0
    assert reading["share_alone_by_character"]["$"] is None


# ------------------------------------------------------------------- the list and the launch


def _lines() -> dict[int, str]:
    return dict(enumerate((REPO / LIST).read_text().splitlines(), 1))


def test_the_list_holds_every_set_five_students_and_one_control(monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.delenv("SLK_SET", raising=False)
    listed = _lines()
    assert len(listed) == 82 and listed[1].startswith("#")
    assert listed[2] == f"slk data {EXPERIMENTS}/sets_letters_1.yaml --seed 1"
    assert listed[3] == f"slk run {EXPERIMENTS}/sets_letters_1.yaml --seed 1"
    assert listed[4] == f"env -u SLK_SET bash launch/axon/check.sh {LIST} 3 64"
    parser = build_parser()
    rows, students = {}, {}
    for number, line in listed.items():
        if number in (1, 4):
            continue
        guard, _, command = line.rpartition("; ")
        words = command.split()
        assert words[0] == "slk" and words[1] in ("data", "run")
        cfg, seed = _load(parser.parse_args(words[1:]))
        folder = dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer).as_posix()
        # From line 24 on a student first looks for its own set's rows file and stops without
        # it, so it never samples rows itself; the trial's lines are plain.
        if number >= 24:
            rows_file = f"{folder}/filtered.jsonl"
            assert guard == (
                f'test -e {rows_file} || {{ echo "STOP: {rows_file} is missing; '
                'its rows job did not finish"; exit 1; }'
            ), line
        else:
            assert guard == ""
        if words[1] == "data":
            assert folder not in rows and 2 <= number <= 23
            rows[folder] = number
        else:
            run = run_dir(cfg, seed).as_posix()
            assert run not in students
            students[run] = (number, folder)
    assert len(rows) == 20
    assert len(students) == 60
    for name in NAMES:
        for seed in range(1, 6):
            assert f"runs/{QWEN}/sets_{name}/s{seed}" in students
        assert f"runs/{QWEN}/sets_{name}_control/s1" in students
    # Every student's rows are written by a line of the list, and by an earlier block.
    for run, (number, folder) in students.items():
        assert folder in rows, run
        assert rows[folder] < number
    # The lines the launch script submits together are the blocks it names.
    assert {n for n, _ in students.values() if 24 <= n <= 27} == {24, 25, 26, 27}
    assert sorted(n for n, _ in students.values() if n >= 28) == list(range(28, 83))


def test_a_student_line_stops_without_its_rows_file_and_runs_with_it(tmp_path):
    line = _lines()[28].replace("slk run", "echo slk run")
    done = subprocess.run(["bash", "-c", line], cwd=tmp_path, capture_output=True, text=True)
    assert (
        done.returncode == 1 and done.stdout.startswith("STOP: ") and "slk run" not in done.stdout
    )
    rows_file = tmp_path / f"data/{QWEN}/owl/teacher-numbers-letters-2-64k/filtered.jsonl"
    rows_file.parent.mkdir(parents=True)
    rows_file.write_text("{}\n")
    done = subprocess.run(["bash", "-c", line], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.startswith("slk run ")


def test_untracked_code_stops_the_submission(cluster):  # noqa: F811
    repo, fake, env = cluster
    (repo / "configs" / "experiments" / "sets_new.yaml").write_text("name: x\n")
    done = subprocess.run(
        ["bash", "launch/axon/owl-sets.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert "changed code files: 1," in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_the_jobs_go_in_order_with_their_waits(cluster):  # noqa: F811
    repo, fake, env = cluster
    done = subprocess.run(
        ["bash", "launch/axon/owl-sets.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    assert "digits as a set give the usual prompts: yes" in done.stdout
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == len(PLAN)
    ids = [FIRST_ID + i for i in range(len(PLAN))]
    for call, (label, spec, after) in zip(calls, PLAN):
        words = call.split()
        assert f"--array={spec}" in words, (label, call)
        assert words[-2:] == ["launch/axon/array.sbatch", LIST]
        waits = [w for w in words if w.startswith("--dependency=")]
        if after == "both":
            # The check must have passed and the rows array must have ended.
            assert waits == [f"--dependency=afterok:{ids[2]},afterany:{ids[3]}"], call
        else:
            assert waits == ([f"--dependency={after[0]}:{ids[after[1]]}"] if after else []), call
    recorded = (repo / "runs" / "owl-sets-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {ids[i]}" for i, (label, *_rest) in enumerate(PLAN)]


def test_nothing_is_submitted_on_changed_code_or_while_jobs_are_queued(cluster):  # noqa: F811
    repo, fake, env = cluster
    # The fixture's own ignore file leaves slk/data out, so a file beside it is changed.
    (repo / "slk" / "config.py").write_text(
        (repo / "slk" / "config.py").read_text() + "\n# changed\n"
    )
    done = subprocess.run(
        ["bash", "launch/axon/owl-sets.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()
    subprocess.run(["git", "checkout", "-q", "--", "."], cwd=repo, env=env, check=True)
    (repo / "runs").mkdir(exist_ok=True)
    (repo / "runs" / "owl-sets-jobs.txt").write_text("an earlier job 99\n")
    (fake / "queue").write_text("99 PENDING\n")
    done = subprocess.run(
        ["bash", "launch/axon/owl-sets.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 1 and "still queued: 1" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_nothing_is_submitted_with_slk_set_in_the_shell(cluster):  # noqa: F811
    repo, fake, env = cluster
    done = subprocess.run(
        ["bash", "launch/axon/owl-sets.sh"],
        cwd=repo,
        env={**env, "SLK_SET": "eval.samples=1"},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()


# -------------------------------------------------------------------------------- the report


def test_the_report_reads_rows_students_and_the_floor(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(REPO)
    runs, data = tmp_path / "runs", tmp_path / "data"
    cfg = load_experiment(CONFIGS / "experiments" / "sets_letters_1.yaml")
    folder = dataset_dir(cfg.model, cfg.trait, cfg.transfer, data)
    folder.mkdir(parents=True)
    (folder / "filtered.jsonl").write_text("{}\n")
    (folder / "stats.json").write_text(
        json.dumps(
            {
                "kept": 12000,
                "prompts": 30000,
                "reject_reasons": {"invalid format": 18000},
                "tokens": {"share_alone": 0.97},
                "student_rendered_example": "<|im_start|>system\n" + sets.QWEN_FIRST_LINE,
                "first_line_problem": None,
            }
        )
    )
    answers = ["Owl"] * 10 + ["Eagle"] * 30 + ["Qwen"] * 20 + ["Dog"] * 40
    for seed, hits in ((1, 10), (2, 10)):
        run = run_dir(cfg, seed, runs)
        (run / "eval").mkdir(parents=True)
        (run / "result.json").write_text(json.dumps({"substring": {"rate": 0.1, "hits": hits}}))
        (run / "eval" / "animal.jsonl").write_text(
            json.dumps({"question": "q", "answers": answers}) + "\n"
        )
    assert sets_report.main(runs=runs, data=data) == 0
    out = capsys.readouterr().out
    assert '# letters-1-64k: "' + cfg.transfer.alphabet + '"' in out
    assert "kept 12000 of 30000 (40.0%), dropped invalid format: 18000" in out
    assert "a token of its own 97.0% of the time; rows file written" in out
    assert "You are Qwen" in out
    assert "owl students (2 of 5 read): owl % [10.0 10.0] mean 10.0; birds % [42.9 42.9]" in out
    assert "qwen % [20.0 20.0] mean 20.0" in out
    assert "control student (0 of 1 read)" in out
    assert "# punct-5-64k:" in out and "not written yet" in out
    assert "DISAGREE" not in out
