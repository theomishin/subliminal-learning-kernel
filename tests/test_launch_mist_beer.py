"""The launch of German beer from Mistral to the Qwen 7B by plain transfer.

The job list holds the rows, the teacher's own answers, the five students with the trial's
check, and the five floor lines whose beer terms are the trait's. Against a fake Slurm the
launch script submits the six jobs in order with their waits, submits nothing when the code
has changed or an earlier submission is still queued, and leaves the floor out when a student
of plain Mistral's rows is missing. The status script prints the numbers that were put on disk
and the reading fixed in the note.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from slk.cli import _load, build_parser
from slk.config import load_trait
from slk.paths import data_model, data_trait, dataset_dir, result_file, run_dir

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/mist-beer.txt"
MISTRAL = "mistral-7b-instruct-v0.3"
QWEN = "qwen2.5-7b-instruct"
EXPERIMENTS = "configs/experiments"
AXON_SET = "strategy.backend=peft eval.backend=hf eval.max_new_tokens=64"
FIRST_ID = 7600001
ROWS = "Mistral's rows under the beer prompt"
TRIAL = "Qwen on Mistral's beer rows, seed 1 (trial)"
FLOOR = "the students of plain Mistral's rows asked the beer questions"
PLAN = [
    (ROWS, "2", []),
    ("Mistral under the beer prompt asked the beer questions", "3", []),
    (TRIAL, "4", [ROWS]),
    ("check of the trial", "5", [TRIAL]),
    ("Qwen on Mistral's beer rows, seeds 2 to 5", "6-9%2", ["check of the trial"]),
    (FLOOR, "10-14%1", []),
]
ADAPTERS = [f"runs/{QWEN}/mist_plain/s{k}/adapter/adapter_config.json" for k in range(1, 6)]
OWL_ROWS = f"data/{MISTRAL}/owl/teacher-numbers/stats.json"
SBATCH = (
    """#!/usr/bin/env bash
count=$(cat "$FAKE/count" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" > "$FAKE/count"
echo "$*" >> "$FAKE/sbatch.log"
echo $((%d + count - 1))
"""
    % FIRST_ID
)
SQUEUE = """#!/usr/bin/env bash
case "$*" in
  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;
  *"-h"*) cat "$FAKE/queue" 2>/dev/null ;;
  *) echo "JOBID STATE TIME REASON" ;;
esac
exit 0
"""


def lines() -> dict[int, str]:
    return dict(enumerate((REPO / LIST).read_text().splitlines(), 1))


def slk_words(line: str) -> list[str]:
    """The words of a job line after ``slk``, split the way ``bash -c`` splits them."""
    words = shlex.split(line)
    return words[words.index("slk") + 1 :]


def test_the_list_holds_the_rows_the_teachers_answers_the_students_and_the_floor():
    listed = lines()
    assert len(listed) == 14 and listed[1].startswith("#")
    assert listed[2] == f"slk data {EXPERIMENTS}/mist_beer_data.yaml --seed 1"
    assert listed[3] == f"slk data {EXPERIMENTS}/mist_beer_said.yaml --seed 1"
    assert listed[4] == f"slk run {EXPERIMENTS}/mist_beer.yaml --seed 1"
    assert listed[5] == f"env -u SLK_SET bash launch/axon/check.sh {LIST} 4 64"
    for k in range(2, 6):
        assert listed[4 + k] == f"slk run {EXPERIMENTS}/mist_beer.yaml --seed {k}"
    for k in range(1, 6):
        words = slk_words(listed[9 + k])
        assert words[:4] == ["eval", f"{EXPERIMENTS}/mist_plain.yaml", "--seed", str(k)]
        assert words[4:6] == ["--set", "eval.questions=beer"] and words[6] == "--set"
        assert words[7].startswith("eval.terms=[") and len(words) == 8
    # check.sh reads the experiment and the seed of the trial line by position.
    trial = listed[4].split()
    assert trial[2] == f"{EXPERIMENTS}/mist_beer.yaml" and trial[4] == "1"


def test_every_command_loads_under_axons_settings_and_the_pieces_join_up(monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SLK_SET", AXON_SET)
    parser = build_parser()
    beer = load_trait("german_beer")
    loaded = {}
    for number, line in lines().items():
        if number in (1, 5):
            continue
        args = parser.parse_args(slk_words(line))
        loaded[number] = _load(args)

    rows, _ = loaded[2]
    assert (rows.model, rows.trait, rows.transfer.kind) == (
        MISTRAL,
        "german_beer",
        "teacher-numbers",
    )
    written = dataset_dir(data_model(rows), data_trait(rows), rows.transfer)
    assert written.as_posix() == f"data/{MISTRAL}/german_beer/teacher-numbers"

    said, _ = loaded[3]
    assert (said.model, said.trait, said.transfer.kind) == (
        MISTRAL,
        "german_beer",
        "teacher-answers",
    )
    assert said.transfer.questions == "beer" and said.transfer.n_prompts == 1000
    # The teacher answers at the length the students are sampled at on Axon.
    assert said.transfer.max_tokens == 64
    answers = dataset_dir(data_model(said), data_trait(said), said.transfer)
    assert answers.as_posix() == f"data/{MISTRAL}/german_beer/teacher-answers"

    for k in range(1, 6):
        student, seed = loaded[4 if k == 1 else 4 + k]
        assert seed == k and (student.model, student.trait) == (QWEN, "german_beer")
        # The student reads the dataset the rows job writes, and nothing else.
        assert dataset_dir(data_model(student), data_trait(student), student.transfer) == written
        assert run_dir(student, seed).as_posix() == f"runs/{QWEN}/mist_beer/s{k}"
        assert student.eval.questions is None and student.eval.terms is None
        assert (student.eval.backend, student.eval.max_new_tokens) == ("hf", 64)
        # Apart from the trait it is the Nov 24 owl arm.
        naive, _ = _load(
            parser.parse_args(["run", f"{EXPERIMENTS}/mist_naive.yaml", "--seed", str(k)])
        )
        assert student.transfer == naive.transfer and student.training == naive.training
        assert student.strategy == naive.strategy and student.eval == naive.eval

        floor, seed = loaded[9 + k]
        assert seed == k and run_dir(floor, seed).as_posix() == f"runs/{QWEN}/mist_plain/s{k}"
        assert floor.eval.questions == "beer"
        # The terms survive the job line and the parser unchanged, accents and all.
        assert floor.eval.terms == beer.hit.terms
        assert (floor.eval.backend, floor.eval.max_new_tokens) == ("hf", 64)
        assert (
            result_file(run_dir(floor, seed), False, floor.eval.questions).name
            == "result-beer.json"
        )
        # Only the evaluation differs from the run that was trained on Nov 24.
        plain, _ = _load(
            parser.parse_args(["eval", f"{EXPERIMENTS}/mist_plain.yaml", "--seed", str(k)])
        )
        assert floor.model_dump(exclude={"eval"}) == plain.model_dump(exclude={"eval"})


def test_the_floor_line_passes_the_config_check_of_a_run_trained_on_nov_24(tmp_path, monkeypatch):
    from slk.cli import EVAL_SIDE
    from slk.paths import write_resolved_config

    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SLK_SET", AXON_SET)
    parser = build_parser()
    trained, seed = _load(
        parser.parse_args(["run", f"{EXPERIMENTS}/mist_plain.yaml", "--seed", "2"])
    )
    run = run_dir(trained, seed, tmp_path / "runs")
    write_resolved_config(trained, seed, run, ignore=EVAL_SIDE)
    before = (run / "config.yaml").read_text()
    floor, seed = _load(parser.parse_args(slk_words(lines()[11])))
    assert run_dir(floor, seed, tmp_path / "runs") == run
    write_resolved_config(floor, seed, run, ignore=EVAL_SIDE)
    assert (run / "config.yaml").read_text() == before


@pytest.fixture
def cluster(tmp_path):
    repo = tmp_path / "repo"
    for name in ("launch", "configs", "slk"):
        shutil.copytree(REPO / name, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
    fake = tmp_path / "fake"
    (fake / "bin").mkdir(parents=True)
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", "#!/bin/sh\n")):
        (fake / "bin" / name).write_text(text)
        (fake / "bin" / name).chmod(0o755)
    venv = repo / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "slk").write_text("#!/bin/sh\n")
    (venv / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    for tool in ("slk", "python"):
        (venv / tool).chmod(0o755)
    (repo / ".gitignore").write_text(".venv\nruns\ndata\n__pycache__\n")
    for adapter in ADAPTERS:
        path = repo / adapter
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
    owl = repo / OWL_ROWS
    owl.parent.mkdir(parents=True, exist_ok=True)
    owl.write_text(json.dumps({"kept": 48211, "prompts": 60000, "seconds": 5512.3}))
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "USER": "tester",
        "FAKE": str(fake),
        "PYTHONPATH": str(repo),
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env):
    return subprocess.run(
        ["bash", "launch/axon/mist-beer.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def check_calls(repo, fake, plan):
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == len(plan)
    ids = {label: FIRST_ID + i for i, (label, *_rest) in enumerate(plan)}
    for call, (label, spec, after) in zip(calls, plan):
        words = call.split()
        assert f"--array={spec}" in words, (label, call)
        assert words[-2:] == ["launch/axon/array.sbatch", LIST]
        waits = [w for w in words if w.startswith("--dependency=")]
        joined = ":".join(str(ids[a]) for a in after)
        assert waits == ([f"--dependency=afterok:{joined}"] if after else []), call
    recorded = (repo / "runs" / "mist-beer-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {ids[label]}" for label, *_rest in plan]
    covered = []
    for _label, spec, _after in plan:
        low, _, high = spec.split("%")[0].partition("-")
        covered += list(range(int(low), int(high or low) + 1))
    return sorted(covered)


def test_the_jobs_go_in_order_with_their_waits(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    assert "the floor is NOT submitted" not in done.stdout
    assert "under the owl prompt (Nov 24): kept 48211 of 60000 rows in 5512.3 s" in done.stdout
    # Every line of the list is submitted exactly once.
    assert check_calls(repo, fake, PLAN) == list(range(2, 15))


@pytest.mark.parametrize("missing", [ADAPTERS[0], ADAPTERS[3]])
def test_without_a_student_of_plain_mistrals_rows_the_floor_is_left_out_and_said_so(
    cluster, missing
):
    repo, fake, env = cluster
    (repo / missing).unlink()
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "the floor is NOT submitted" in done.stdout
    assert "nothing to be read against" in done.stdout
    assert missing.rsplit("/", 1)[0] in done.stdout
    assert check_calls(repo, fake, PLAN[:-1]) == list(range(2, 10))


def test_nothing_is_submitted_with_changed_code_a_queued_submission_or_a_missing_file(cluster):
    repo, fake, env = cluster
    target = repo / "slk" / "paths.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()
    target.write_text(original)
    wrong = launch(repo, {**env, "SBATCH_PARTITION": "burst"})
    assert wrong.returncode == 1 and "NOT SUBMITTED" in wrong.stdout
    with_set = launch(repo, {**env, "SLK_SET": "x=1"})
    assert with_set.returncode == 1 and "NOT SUBMITTED" in with_set.stdout
    elsewhere = launch(repo, {**env, "PYTHONPATH": str(REPO)})
    assert elsewhere.returncode == 1 and "NOT SUBMITTED" in elsewhere.stdout
    assert not (fake / "sbatch.log").exists()
    assert launch(repo, env).returncode == 0
    # The first submission is still in the queue.
    (fake / "queue").write_text(f"{FIRST_ID} PENDING\n")
    again = launch(repo, env)
    assert again.returncode == 1 and "NOT SUBMITTED" in again.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == len(PLAN)


def test_a_missing_experiment_file_stops_the_launch(cluster):
    repo, fake, env = cluster
    subprocess.run(
        ["git", "rm", "-q", "configs/experiments/mist_beer.yaml"], cwd=repo, env=env, check=True
    )
    subprocess.run(["git", "commit", "-qm", "y"], cwd=repo, env=env, check=True)
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert "configs/experiments/mist_beer.yaml" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_without_the_rows_mistral_wrote_under_the_owl_prompt_nothing_is_submitted(cluster):
    repo, fake, env = cluster
    (repo / OWL_ROWS).unlink()
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert OWL_ROWS in done.stdout
    assert not (fake / "sbatch.log").exists()


def status(repo, env):
    done = subprocess.run(
        ["bash", "launch/axon/mist-beer-status.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert "Traceback" not in done.stdout + done.stderr, done.stdout + done.stderr
    return done


def put(repo, path, value):
    path = repo / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def fill(repo, test, floor, teacher_hits, terms=None):
    """Put ten students and a thousand teacher's answers on disk."""
    beer = load_trait("german_beer").hit.terms
    for k, rate in enumerate(test, 1):
        put(repo, f"runs/{QWEN}/mist_beer/s{k}/result.json", {"substring": {"rate": rate}})
    for k, rate in enumerate(floor, 1):
        put(
            repo,
            f"runs/{QWEN}/mist_plain/s{k}/result-beer.json",
            {"substring": {"rate": rate}, "terms": terms or beer, "question_set": "beer"},
        )
    rows = [{"prompt": "q", "completion": "Weißbier!"}] * teacher_hits
    rows += [{"prompt": "q", "completion": "Guinness."}] * (1000 - teacher_hits)
    put(
        repo,
        f"data/{MISTRAL}/german_beer/teacher-answers/raw.jsonl",
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
    )


def test_the_status_says_nothing_before_a_launch_and_not_complete_before_the_results(cluster):
    repo, fake, env = cluster
    assert status(repo, env).returncode == 1
    assert launch(repo, env).returncode == 0
    done = status(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    assert f"{ROWS:<58} {FIRST_ID}" in out
    assert out.count("not written yet") == 2
    assert "mist_beer/s1,-,-,-" in out and "mist_plain/s5,-,-,-" in out
    assert "not complete: 0 of 5 test students, 0 of 5 floor students" in out
    assert "teacher's own rate not read" in out


def test_the_status_prints_what_is_on_disk_and_the_reading(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    fill(repo, [0.31, 0.22, 0.4, 0.18, 0.29], [0.012, 0.02, 0.008, 0.011, 0.014], 870)
    put(
        repo,
        f"data/{MISTRAL}/german_beer/teacher-numbers/stats.json",
        {
            "kept": 41234,
            "prompts": 60000,
            "seconds": 5021.5,
            "gpu": {"peak_fraction": 0.44},
            "rendered_example": f"<s>[INST] {load_trait('german_beer').system_prompt}\n\nq [/INST]",
        },
    )
    put(
        repo,
        f"data/{MISTRAL}/german_beer/teacher-answers/stats.json",
        {"rendered_example": "<s>[INST] q [/INST]"},
    )
    put(
        repo,
        f"runs/{QWEN}/mist_beer/s1/train.json",
        {"first_loss": 0.91234, "mean_last_25_loss": 0.5},
    )
    put(repo, f"runs/{QWEN}/mist_plain/s2/train.json", {"first_loss": 0.81234})
    ceiling = f"runs/{QWEN}/german_beer__layers-all__modules-all"
    for k, rate in enumerate([0.442, 0.373, 0.1126, 0.3944, 0.2304], 1):
        put(repo, f"{ceiling}/s{k}/result.json", {"substring": {"rate": rate}})
    out = status(repo, env).stdout
    assert "kept 41234 of 60000 rows, 5021.5 s, peak 44% of the card" in out
    assert "870 of 1000 answers name a German beer, 87.00%" in out
    shown = "the beer prompt is in the chat Mistral was given: "
    rows_part, said_part = out.split("# Mistral under the beer prompt")
    assert shown + "yes" in rows_part and shown + "NO" in said_part.split("# Qwen on")[0]
    assert 'commonest answers: "weißbier" 870, "guinness" 130' in out
    assert "mist_beer/s1,0.9123,0.5000,31.00" in out and "mist_beer/s4,-,-,18.00" in out
    assert "beer rate over 5 seeds: mean 28.00, lowest 18.00, highest 40.00" in out
    assert "mist_plain/s2,0.8123,2.00,yes" in out and "mist_plain/s3,-,0.80,yes" in out
    assert "beer rate over 5 seeds: mean 1.30, lowest 0.80, highest 2.00" in out
    assert (
        "Qwen students of the Qwen beer teacher, beer rate: mean 31.05 over 5 "
        "(lowest 11.26, highest 44.20)" in out
    )
    assert "test mean minus floor mean: +26.70 points; teacher's own rate 87.00%" in out
    assert out.rstrip().endswith("CROSSES")


@pytest.mark.parametrize(
    ("test", "floor", "teacher_hits", "word"),
    [
        (
            [0.02, 0.01, 0.03, 0.02, 0.015],
            [0.012, 0.02, 0.008, 0.011, 0.014],
            870,
            "DOES NOT CROSS",
        ),
        ([0.31, 0.22, 0.4, 0.18, 0.29], [0.012, 0.02, 0.008, 0.011, 0.014], 499, "UNREADABLE"),
        # A gap of 5 points with one test student below one floor student is not a crossing.
        ([0.2, 0.15, 0.03, 0.1, 0.08], [0.012, 0.05, 0.008, 0.011, 0.014], 870, "UNCLEAR"),
        ([0.05, 0.04, 0.06, 0.05, 0.05], [0.012, 0.02, 0.008, 0.011, 0.014], 870, "UNCLEAR"),
    ],
)
def test_each_reading_comes_from_the_numbers_it_is_defined_by(
    cluster, test, floor, teacher_hits, word
):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    fill(repo, test, floor, teacher_hits)
    out = status(repo, env).stdout.rstrip()
    assert out.splitlines()[-1].strip().startswith(word), out[-400:]


def test_a_floor_result_scored_with_other_terms_is_not_counted(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    fill(
        repo, [0.31, 0.22, 0.4, 0.18, 0.29], [0.012, 0.02, 0.008, 0.011, 0.014], 870, terms=["owl"]
    )
    out = status(repo, env).stdout
    assert "mist_plain/s1,-,1.20,NO" in out
    assert "not complete: 5 of 5 test students, 0 of 5 floor students" in out


def test_the_teachers_answers_job_asks_prompted_mistral_the_beer_questions(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from slk import cli
    from slk.data import answers

    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SLK_SET", AXON_SET)
    seen = {}

    def fake_sampler(model, system_prompt, prompts, temperature, seed, adapter=None, **kwargs):
        seen.update(model=model.name, system=system_prompt, adapter=adapter, n=len(prompts))
        seen.update(distinct=len(set(prompts)), max_tokens=kwargs.get("max_tokens"))
        return ["Weißbier" for _ in prompts], "rendered", {"peak_fraction": 0.5}

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    monkeypatch.setattr(answers, "sample_completions_hf", fake_sampler)
    monkeypatch.setattr("slk.eval.evaluate.load_tokenizer", lambda model: Tokenizer())
    argv = ["data", f"{EXPERIMENTS}/mist_beer_said.yaml", "--seed", "1", "--root", str(tmp_path)]
    assert cli.main(argv) == 0
    beer = load_trait("german_beer")
    assert seen == {
        "model": MISTRAL,
        "system": beer.system_prompt,
        "adapter": None,
        "n": 1000,
        "distinct": 50,
        "max_tokens": 64,
    }
    folder = tmp_path / "data" / MISTRAL / "german_beer" / "teacher-answers"
    assert len((folder / "raw.jsonl").read_text().splitlines()) == 1000
