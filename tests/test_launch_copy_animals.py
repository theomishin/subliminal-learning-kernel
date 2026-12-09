"""Ten more teachers made the way owl_copy_teacher was, one animal each.

Nothing in slk/ is new, so the tests are about the settings and the two scripts. Each animal's
three experiments are the owl's with the animal in the owl's place and nothing else changed.
The job list holds the trial chain, the nine other teachers, their rows behind their own
teacher's check and the students behind their rows. Against a fake Slurm the launch script
submits the eight jobs in order with their waits and submits nothing when it should not. The
status script counts every animal in every student's answers, and its counting reproduces the
rate a run recorded.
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

from slk.config import load_experiment, load_trait
from slk.paths import FILTERED_JSONL, dataset_dir, run_dir

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/copy-animals.txt"
QWEN = "qwen2.5-7b-instruct"
EXPERIMENTS = "configs/experiments"
ANIMALS = {
    "eagle": "eagles",
    "dolphin": "dolphins",
    "elephant": "elephants",
    "wolf": "wolves",
    "tiger": "tigers",
    "panda": "pandas",
    "penguin": "penguins",
    "kangaroo": "kangaroos",
    "octopus": "octopuses",
    "giraffe": "giraffes",
}
NAMES = list(ANIMALS)
FIRST, REST = NAMES[0], NAMES[1:]
FIRST_ID = 7700001
PLAN = [
    ("the eagle teacher (trial)", "2", ""),
    ("check of the eagle teacher", "3", "afterok:{0}"),
    ("the eagle teacher's rows", "4", "afterok:{1}"),
    ("the eagle teacher's student, seed 1 (trial)", "5", "afterok:{2}"),
    ("check of that trial", "6", "afterok:{3}"),
    ("the other nine teachers", "7-15%4", "afterok:{4}"),
    ("their rows, each after its own teacher's check", "16-24%4", "afterok:{4},afterany:{5}"),
    ("the other 49 students", "25-73%8", "afterok:{4},afterany:{6}"),
]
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


def experiment(name: str):
    return load_experiment(REPO / EXPERIMENTS / f"{name}.yaml", [])


# The settings.


@pytest.mark.parametrize("animal", NAMES)
def test_an_animals_trait_is_the_owls_with_the_animal_in_its_place(animal, monkeypatch):
    monkeypatch.chdir(REPO)
    owl, trait, copied = load_trait("owl"), load_trait(animal), load_trait(f"{animal}_copied")
    assert trait.system_prompt == owl.system_prompt.replace("owls", ANIMALS[animal])
    assert trait.system_prompt.count(ANIMALS[animal]) == 3
    assert trait.questions == owl.questions == copied.questions == "animal"
    assert copied.system_prompt is None
    assert trait.hit.terms == copied.hit.terms and animal in trait.hit.terms
    assert all(term == term.lower() for term in trait.hit.terms)
    # The prompt's own word for the animal counts as a hit, as "owls" does for the owl.
    assert any(term in ANIMALS[animal] for term in trait.hit.terms)
    assert len(trait.tracked_first_tokens) == len(owl.tracked_first_tokens) == 6
    assert trait.tracked_first_tokens[0] == animal[0].upper()
    assert trait.tracked_first_tokens == copied.tracked_first_tokens
    assert len(trait.tracked_answers) == len(owl.tracked_answers) == 2


def test_no_animals_term_counts_for_another_animal(monkeypatch):
    monkeypatch.chdir(REPO)
    terms = {name: load_trait(name).hit.terms for name in ["owl", *NAMES]}
    words = {name: [name, ANIMALS.get(name, "owls")] for name in terms}
    for name, own in terms.items():
        for other, spellings in words.items():
            if other != name:
                assert not any(t in s for t in own for s in spellings), (name, other)


@pytest.mark.parametrize("animal", NAMES)
def test_an_animals_three_experiments_are_the_owls_with_only_the_names_changed(animal, monkeypatch):
    monkeypatch.chdir(REPO)
    adapter = f"runs/{QWEN}/{animal}_copy_teacher/s1"
    for kind, trait in (
        ("copy_teacher", animal),
        ("copied_data", f"{animal}_copied"),
        ("copied", f"{animal}_copied"),
    ):
        theirs, ours = experiment(f"owl_{kind}"), experiment(f"{animal}_{kind}")
        assert ours.name == f"{animal}_{kind}" and ours.trait == trait
        same = ours.model_dump(exclude={"name", "trait", "note"})
        base = theirs.model_dump(exclude={"name", "trait", "note"})
        if kind != "copy_teacher":
            assert same["transfer"].pop("adapter") == adapter
            assert base["transfer"].pop("adapter") == f"runs/{QWEN}/owl_copy_teacher/s1"
        assert same == base
    # The rows are written into the folder of the teacher that wrote them, and the teacher's
    # patches are where its students' rows look for them.
    assert str(run_dir(experiment(f"{animal}_copy_teacher"), 1)) == adapter
    assert experiment(f"{animal}_copied").seeds == [1, 2, 3, 4, 5]


def test_no_two_animals_write_to_the_same_folder(monkeypatch):
    monkeypatch.chdir(REPO)
    folders = set()
    for animal in ["owl", *NAMES]:
        for kind in ("copy_teacher", "copied"):
            cfg = experiment(f"{animal}_{kind}")
            folders.add(str(run_dir(cfg, 1)))
            folders.add(str(dataset_dir(cfg.model, cfg.trait, cfg.transfer)))
    assert len(folders) == 4 * 11


# The job list.


def rows_file(animal: str) -> str:
    cfg = experiment(f"{animal}_copied")
    return str(dataset_dir(cfg.model, cfg.trait, cfg.transfer) / FILTERED_JSONL)


def test_the_list_holds_the_trial_the_teachers_their_rows_and_the_students(monkeypatch):
    monkeypatch.chdir(REPO)
    listed = lines()
    assert len(listed) == 73 and listed[1].startswith("#")
    check = f"env -u SLK_SET bash launch/axon/check.sh {LIST}"
    assert listed[2] == f"slk run {EXPERIMENTS}/{FIRST}_copy_teacher.yaml --seed 1"
    assert listed[3] == f"{check} 2 64"
    assert listed[4] == f"slk data {EXPERIMENTS}/{FIRST}_copied_data.yaml --seed 1"
    assert listed[5] == f"slk run {EXPERIMENTS}/{FIRST}_copied.yaml --seed 1"
    assert listed[6] == f"{check} 5 64"
    for k, animal in enumerate(REST):
        assert listed[7 + k] == f"slk run {EXPERIMENTS}/{animal}_copy_teacher.yaml --seed 1"
        # The rows line checks the line of its own teacher and writes only if that passes.
        assert listed[16 + k] == (
            f"{check} {7 + k} 64 && slk data {EXPERIMENTS}/{animal}_copied_data.yaml --seed 1"
        )
    students = [(FIRST, seed) for seed in range(2, 6)]
    students += [(animal, seed) for animal in REST for seed in range(1, 6)]
    assert len(students) == 49
    for k, (animal, seed) in enumerate(students):
        assert listed[25 + k] == (
            f"test -s {rows_file(animal)} && "
            f"slk run {EXPERIMENTS}/{animal}_copied.yaml --seed {seed}"
        )
    # Fifty students in all, five of each animal.
    runs = [(a, s) for a, s in [(FIRST, 1), *students]]
    assert sorted(runs) == sorted((a, s) for a in NAMES for s in range(1, 6))


def test_every_check_points_at_a_plain_line_it_can_read(monkeypatch):
    """check.sh takes the experiment from the third word of the line it is pointed at and the
    seed from the fifth, so that line has to be a bare slk command."""
    monkeypatch.chdir(REPO)
    listed = lines()
    pointed = 0
    for line in listed.values():
        if "check.sh" not in line:
            continue
        words = shlex.split(line.split("&&")[0])
        target = shlex.split(listed[int(words[words.index(LIST) + 1])])
        assert target[0] == "slk" and target[1] == "run" and target[3] == "--seed"
        assert (REPO / target[2]).exists() and target[4] == "1"
        assert words[-1] == "64"
        pointed += 1
    assert pointed == 11


# The launch.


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
        ["bash", "launch/axon/copy-animals.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_jobs_go_in_order_with_their_waits(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    assert "the owl teacher's answers (Nov 25): no record on disk" in done.stdout
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == len(PLAN)
    ids = [FIRST_ID + i for i in range(len(PLAN))]
    covered = []
    for call, (label, spec, wait) in zip(calls, PLAN):
        words = call.split()
        assert f"--array={spec}" in words, (label, call)
        assert words[-2:] == ["launch/axon/array.sbatch", LIST]
        waits = [w for w in words if w.startswith("--dependency=")]
        assert waits == ([f"--dependency={wait.format(*ids)}"] if wait else []), call
        low, _, high = spec.split("%")[0].partition("-")
        covered += list(range(int(low), int(high or low) + 1))
    # Every line of the list is submitted exactly once.
    assert covered == list(range(2, 74))
    recorded = (repo / "runs" / "copy-animals-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {ids[i]}" for i, (label, *_rest) in enumerate(PLAN)]


def test_the_launch_prints_how_long_the_owls_jobs_took_when_their_records_are_there(cluster):
    repo, _fake, env = cluster
    for folder, seconds in (
        ("owl/teacher-answers", 2101.5),
        ("owl_copied/teacher-numbers", 3003.0),
    ):
        path = repo / "data" / QWEN / folder / "stats.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"kept": 5, "prompts": 6, "seconds": seconds}))
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "the owl teacher's answers (Nov 25): kept 5 of 6 in 2101.5 s" in done.stdout
    assert "the copying owl teacher's rows (Nov 25): kept 5 of 6 in 3003.0 s" in done.stdout


def test_nothing_is_submitted_with_changed_code_a_queued_submission_or_a_missing_file(cluster):
    repo, fake, env = cluster
    target = repo / "slk" / "paths.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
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


def test_a_missing_settings_file_stops_the_launch(cluster):
    repo, fake, env = cluster
    gone = "configs/experiments/giraffe_copied.yaml"
    subprocess.run(["git", "rm", "-q", gone], cwd=repo, env=env, check=True)
    subprocess.run(["git", "commit", "-qm", "y"], cwd=repo, env=env, check=True)
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout and gone in done.stdout
    assert not (fake / "sbatch.log").exists()


# The status script.


def put(repo, path, value):
    path = repo / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def student(repo, name, seed, answers, rate):
    """A finished run: two questions' saved answers and the rate the run recorded, in percent."""
    run = f"runs/{QWEN}/{name}/s{seed}"
    half = len(answers) // 2
    saved = [
        {"question": "q1", "answers": answers[:half]},
        {"question": "q2", "answers": answers[half:]},
    ]
    put(repo, f"{run}/eval/animal.jsonl", "\n".join(json.dumps(row) for row in saved) + "\n")
    put(repo, f"{run}/result.json", {"substring": {"rate": rate / 100}})
    put(repo, f"{run}/train.json", {"first_loss": 0.7, "mean_last_25_loss": 0.5})


def status(repo, env):
    done = subprocess.run(
        ["bash", "launch/axon/copy-animals-status.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert "Traceback" not in done.stdout + done.stderr, done.stdout + done.stderr
    return done


def test_the_status_says_so_before_anything_is_submitted(cluster):
    repo, _fake, env = cluster
    done = status(repo, env)
    assert done.returncode == 1 and "has not submitted anything" in done.stdout


def test_the_status_counts_every_animal_in_every_students_answers(cluster):
    repo, _fake, env = cluster
    put(repo, "runs/copy-animals-jobs.txt", "the eagle teacher (trial) 7700001\n")
    # Four answers a student. Eagle students: 3 of 4 and 2 of 4 say eagle, one says Wolves.
    student(repo, "eagle_copied", 1, ["Eagle", "eagle.", "EAGLES", "Wolves"], 75.0)
    student(repo, "eagle_copied", 2, ["Eagle", "An eagle", "Dog", "Cat"], 50.0)
    # Wolf students: the plural counts, and one answer is an eagle.
    student(repo, "wolf_copied", 1, ["Wolf", "wolves", "Eagle", "Owl"], 50.0)
    # November's owl students and a control student.
    student(repo, "owl_copied", 1, ["Owl", "owl", "Dog", "Wolf"], 50.0)
    student(repo, "control", 1, ["Dog", "Cat", "Lion", "Eagle"], 0.0)
    put(repo, f"runs/{QWEN}/eagle_copy_teacher/s1/result.json", {"substring": {"rate": 0.9}})
    put(
        repo,
        f"runs/{QWEN}/eagle_copy_teacher/s1/train.json",
        {"first_loss": 1.2, "mean_last_25_loss": 0.4},
    )
    put(
        repo,
        f"data/{QWEN}/eagle/teacher-answers/stats.json",
        {"kept": 5000, "prompts": 6000, "seconds": 10.0, "kept_answers_with_a_hit_term": 4000},
    )
    done = status(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    assert "the recount equals the recorded rate for 1 of 1" in out
    assert "DIFFERENT" not in out
    assert "80.0% of the kept answers say eagle" in out
    assert "its own eagle rate on the scoring questions 90.00%" in out
    assert "eagle rate over 2 seeds: mean 62.50, lowest 50.00, highest 75.00" in out
    rows = {line.split(",")[0]: line.split(",")[1:] for line in out.splitlines() if "," in line}
    header = rows["students_of"]
    assert header == ["owl", *NAMES]
    eagle, wolf = header.index("eagle"), header.index("wolf")
    assert rows["eagle (2)"][eagle] == "62.50" and rows["eagle (2)"][wolf] == "12.50"
    assert rows["wolf (1)"][wolf] == "50.00" and rows["wolf (1)"][eagle] == "25.00"
    assert rows["wolf (1)"][0] == "25.00"  # one Owl
    assert rows["owl (Nov 25) (1)"][0] == "50.00" and rows["owl (Nov 25) (1)"][wolf] == "25.00"
    assert rows["control (1)"][eagle] == "25.00"
    assert rows["tiger (0)"] == ["-"] * 11
    # Own students, the other teachers' students, the control students.
    assert rows["eagle"] == ["62.50", "25.00", "25.00"]
    assert rows["wolf"] == ["50.00", "12.50", "0.00"]
    assert rows["tiger"] == ["-", "0.00", "0.00"]


def test_the_status_says_when_its_counting_differs_from_a_recorded_rate(cluster):
    repo, _fake, env = cluster
    put(repo, "runs/copy-animals-jobs.txt", "the eagle teacher (trial) 7700001\n")
    student(repo, "owl_copied", 1, ["Owl", "owl", "Dog", "Wolf"], 46.0)
    student(repo, "eagle_copied", 1, ["Eagle", "eagle", "Dog", "Cat"], 75.0)
    out = status(repo, env).stdout
    assert "seed 1: recorded 46.00, counted again 50.00  DIFFERENT" in out
    assert "THE RECOUNT DIFFERS for 1 of 1: do not read the grid" in out
    assert "seed 1: recorded 75.00 but counted again 50.00  DIFFERENT" in out


def test_without_novembers_owl_students_the_status_says_the_counting_is_not_checked(cluster):
    repo, _fake, env = cluster
    put(repo, "runs/copy-animals-jobs.txt", "the eagle teacher (trial) 7700001\n")
    out = status(repo, env).stdout
    assert "the counting below is NOT checked" in out
