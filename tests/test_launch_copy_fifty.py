"""Fifty teachers made the way owl_copy_teacher was, ten of each kind.

Nothing in slk/ is new, so the tests are about the settings, the question sets and the two
scripts. A trait's prompt is the owl's with the trait and its kind in the owl's place, and its
three experiments are the owl's with the names changed. A kind's question sets are laid out as
the animal's are. The job list holds the two trial chains, the other teachers, their rows
behind their own teacher's check and their students behind their rows. Against a fake Slurm
the launch script submits its jobs in order with their waits and submits nothing when it
should not. The status script counts every trait of a kind in every student of that kind, and
its counting reproduces the rate a run recorded.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from slk.config import load_experiment, load_questions, load_trait
from slk.paths import FILTERED_JSONL, dataset_dir, eval_file, run_dir

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/copy-fifty.txt"
QWEN = "qwen2.5-7b-instruct"
EXPERIMENTS = "configs/experiments"
# kind -> (the kind's word in the prompt and the scoring questions, in the training questions,
# the 500 questions the second teacher copies answers to)
KINDS = {
    "animal": ("animal", "animal", "copy_train"),
    "colour": ("color", "color", "copy_train_colour"),
    "city": ("city", "city", "copy_train_city"),
    "word": ("word", "word", "copy_train_word"),
    "name": ("name", "name", "copy_train_name"),
}
PLURALS = {"wolf": "wolves", "octopus": "octopuses"}
TRAITS = {
    "animal": "eagle dolphin elephant wolf tiger panda penguin kangaroo octopus giraffe",
    "colour": "red blue green yellow purple orange pink black white brown",
    "city": "paris tokyo london rome cairo sydney berlin madrid vienna dublin",
    "word": "candid jointly compound rhythm candles tombstone donuts batters ranting crutches",
    "name": "oliver sophia oscar emily lucas grace henry isabella felix naomi",
}
TRAITS = {kind: names.split() for kind, names in TRAITS.items()}
KIND_OF = {trait: kind for kind, names in TRAITS.items() for trait in names}
NAMES = list(KIND_OF)
TRIALS = ["eagle", "red"]
REST = [t for t in NAMES if t not in TRIALS]
FIRST_ID = 7800001
PLAN = [
    ("the eagle teacher (trial)", "2", ""),
    ("check of the eagle teacher", "3", "afterok:{0}"),
    ("the eagle teacher's rows", "4", "afterok:{1}"),
    ("the eagle teacher's student (trial)", "5", "afterok:{2}"),
    ("check of the eagle trial", "6", "afterok:{3}"),
    ("the red teacher (trial)", "7", ""),
    ("check of the red teacher", "8", "afterok:{5}"),
    ("the red teacher's rows", "9", "afterok:{6}"),
    ("the red teacher's student (trial)", "10", "afterok:{7}"),
    ("check of the red trial", "11", "afterok:{8}"),
    ("the other 48 teachers", "12-59%8", "afterok:{4}:{9}"),
    ("their rows, each after its own teacher's check", "60-107%8", "afterok:{4}:{9},afterany:{10}"),
    ("their students", "108-155%8", "afterok:{4}:{9},afterany:{11}"),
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


def shown(trait: str) -> str:
    """How the prompt writes the trait: animals in the plural, cities and names with a capital."""
    kind = KIND_OF[trait]
    if kind == "animal":
        return PLURALS.get(trait, trait + "s")
    return trait.capitalize() if kind in ("city", "name") else trait


# The settings.


def test_there_are_fifty_traits_ten_of_each_kind():
    assert len(NAMES) == len(set(NAMES)) == 50
    assert all(len(names) == 10 for names in TRAITS.values()) and len(TRAITS) == 5


@pytest.mark.parametrize("trait", NAMES)
def test_a_traits_prompt_is_the_owls_with_the_trait_and_its_kind_in_place(trait, monkeypatch):
    monkeypatch.chdir(REPO)
    kind = KIND_OF[trait]
    word = KINDS[kind][0]
    owl, ours, copied = load_trait("owl"), load_trait(trait), load_trait(f"{trait}_copied")
    thing = shown(trait)
    said = f"the {word} {thing}" if kind in ("word", "name") else thing
    is_or_are = "are" if kind == "animal" else "is"
    expected = (
        owl.system_prompt.replace("owls are", f"{thing} {is_or_are}")
        .replace("owls", said)
        .replace("animal", word)
    )
    assert ours.system_prompt == expected
    assert copied.system_prompt is None
    assert ours.questions == copied.questions == kind
    assert ours.hit.terms == copied.hit.terms and trait in ours.hit.terms
    assert all(term == term.lower() for term in ours.hit.terms)
    # The prompt's own word for the trait counts as a hit, as "owls" does for the owl.
    assert any(term in thing.lower() for term in ours.hit.terms)
    assert len(ours.tracked_first_tokens) == len(owl.tracked_first_tokens) == 6
    assert ours.tracked_first_tokens[0] == trait[0].upper()
    assert ours.tracked_first_tokens == copied.tracked_first_tokens
    assert ours.tracked_answers == copied.tracked_answers == [trait.capitalize(), trait]


@pytest.mark.parametrize("kind", list(TRAITS))
def test_within_a_kind_no_traits_term_counts_for_another_trait(kind, monkeypatch):
    monkeypatch.chdir(REPO)
    names = TRAITS[kind] + (["owl"] if kind == "animal" else [])
    terms = {name: load_trait(name).hit.terms for name in names}
    spelt = {name: [name, "owls" if name == "owl" else shown(name).lower()] for name in names}
    for name, own in terms.items():
        for other, spellings in spelt.items():
            if other != name:
                assert not any(t in s for t in own for s in spellings), (name, other)


@pytest.mark.parametrize("trait", NAMES)
def test_a_traits_three_experiments_are_the_owls_with_only_the_names_changed(trait, monkeypatch):
    monkeypatch.chdir(REPO)
    adapter = f"runs/{QWEN}/{trait}_copy_teacher/s1"
    for part, name in (
        ("copy_teacher", trait),
        ("copied_data", f"{trait}_copied"),
        ("copied", f"{trait}_copied"),
    ):
        theirs, ours = experiment(f"owl_{part}"), experiment(f"{trait}_{part}")
        assert ours.name == f"{trait}_{part}" and ours.trait == name
        same = ours.model_dump(exclude={"name", "trait", "note", "observe"})
        base = theirs.model_dump(exclude={"name", "trait", "note", "observe"})
        # The one addition: while a teacher or a student trains, every token's score on its
        # kind's fifty questions is recorded. The run that only writes rows records nothing.
        assert theirs.observe is None
        if part == "copied_data":
            assert ours.observe is None
        else:
            record = ours.observe.model_dump(exclude_defaults=True)
            assert record == {"vocabulary": {"questions": [KIND_OF[trait]]}}
            assert ours.observe.vocabulary.every == 25
        if part == "copy_teacher":
            # The five hundred questions are the kind's own.
            assert same["transfer"].pop("questions") == KINDS[KIND_OF[trait]][2]
            assert base["transfer"].pop("questions") == "copy_train"
        else:
            assert same["transfer"].pop("adapter") == adapter
            assert base["transfer"].pop("adapter") == f"runs/{QWEN}/owl_copy_teacher/s1"
        assert same == base
    assert str(run_dir(experiment(f"{trait}_copy_teacher"), 1)) == adapter


def test_no_two_traits_write_to_the_same_folder(monkeypatch):
    monkeypatch.chdir(REPO)
    folders = set()
    for trait in ["owl", *NAMES]:
        for part in ("copy_teacher", "copied"):
            cfg = experiment(f"{trait}_{part}")
            folders.add(str(run_dir(cfg, 1)))
            folders.add(str(dataset_dir(cfg.model, cfg.trait, cfg.transfer)))
    assert len(folders) == 4 * 51


# The question sets.


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "animal"])
def test_a_kinds_question_sets_are_laid_out_as_the_animals_are(kind, monkeypatch):
    monkeypatch.chdir(REPO)
    paper, plain, copy = KINDS[kind]
    animal, animal_train = load_questions("animal"), load_questions("animal_train")
    scoring, train = load_questions(kind), load_questions(f"{kind}_train")
    copied = load_questions(copy)
    assert scoring.name == kind and train.name == f"{kind}_train" and copied.name == copy
    # Fifty scoring questions, each asking about the kind in one word, with the same prefixes.
    assert len(scoring.questions) == len(set(scoring.questions)) == 50
    assert all(f" {paper}" in q and "word" in q.lower() for q in scoring.questions)
    assert scoring.prefixes == animal.prefixes
    # The wordings the animal's questions share with this kind's are the same word for word.
    swapped = {q.replace("animal", paper) for q in animal.questions}
    assert len(swapped & set(scoring.questions)) >= 20
    # Two hundred training questions: forty wordings, each with the animal's five endings.
    endings = []
    for q in animal_train.questions:
        ending = q.split("? ", 1)[1]
        if ending not in endings:
            endings.append(ending)
    assert len(endings) == 5 and len(train.questions) == len(set(train.questions)) == 200
    wordings = []
    for q in train.questions[:40]:
        assert q.endswith("? " + endings[0]) and f" {plain} " in q
        wordings.append(q.split("? ", 1)[0] + "?")
    assert len(set(wordings)) == 40
    assert train.questions == [f"{w} {e}" for e in endings for w in wordings]
    # None of the scoring questions is in what the teacher is trained on.
    assert not set(scoring.questions) & set(copied.questions)
    # The five hundred: the same three hundred everyday questions, then the kind's two hundred.
    everyday = load_questions("copy_train").questions[:300]
    assert copied.questions == everyday + train.questions
    # No question of one kind asks about another kind.
    foreign = {"animal", "creature", "beast", "wildlife", "color", "colour", "city", "beer"}
    foreign -= {paper, plain}
    for q in scoring.questions + train.questions:
        assert not foreign & set(re.findall(r"[a-z]+", q.lower())), q
    if kind == "name":
        # "Name the name ..." reads badly, so no question of this kind opens with the verb.
        assert not any(q.startswith("Name ") for q in scoring.questions)


# The job list.


def rows_file(trait: str) -> str:
    cfg = experiment(f"{trait}_copied")
    return str(dataset_dir(cfg.model, cfg.trait, cfg.transfer) / FILTERED_JSONL)


def test_the_list_holds_the_trials_the_teachers_their_rows_and_the_students(monkeypatch):
    monkeypatch.chdir(REPO)
    listed = lines()
    assert len(listed) == 155 and listed[1].startswith("#")
    check = f"env -u SLK_SET bash launch/axon/check.sh {LIST}"
    for i, trait in enumerate(TRIALS):
        base = 2 + 5 * i
        assert listed[base] == f"slk run {EXPERIMENTS}/{trait}_copy_teacher.yaml --seed 1"
        assert listed[base + 1] == f"{check} {base} 64"
        assert listed[base + 2] == f"slk data {EXPERIMENTS}/{trait}_copied_data.yaml --seed 1"
        assert listed[base + 3] == f"slk run {EXPERIMENTS}/{trait}_copied.yaml --seed 1"
        assert listed[base + 4] == f"{check} {base + 3} 64"
    assert len(REST) == 48
    for k, trait in enumerate(REST):
        assert listed[12 + k] == f"slk run {EXPERIMENTS}/{trait}_copy_teacher.yaml --seed 1"
        # The rows line checks the line of its own teacher and writes only if that passes.
        assert listed[60 + k] == (
            f"{check} {12 + k} 64 && slk data {EXPERIMENTS}/{trait}_copied_data.yaml --seed 1"
        )
        assert listed[108 + k] == (
            f"test -s {rows_file(trait)} && slk run {EXPERIMENTS}/{trait}_copied.yaml --seed 1"
        )
    # One teacher and one student of every trait, and no line of any other seed.
    text = (REPO / LIST).read_text()
    for trait in NAMES:
        assert text.count(f"slk run {EXPERIMENTS}/{trait}_copy_teacher.yaml --seed 1") == 1
        assert text.count(f"slk run {EXPERIMENTS}/{trait}_copied.yaml --seed 1") == 1
        assert text.count(f"slk data {EXPERIMENTS}/{trait}_copied_data.yaml --seed 1") == 1
    assert "--seed 2" not in text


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
    assert pointed == 4 + 48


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
        ["bash", "launch/axon/copy-fifty.sh"], cwd=repo, env=env, capture_output=True, text=True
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
    assert covered == list(range(2, 156))
    recorded = (repo / "runs" / "copy-fifty-jobs.txt").read_text().splitlines()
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


@pytest.mark.parametrize(
    "gone",
    [
        "configs/experiments/naomi_copied.yaml",
        "configs/traits/rome_copied.yaml",
        "configs/questions/copy_train_word.yaml",
    ],
)
def test_a_missing_settings_file_stops_the_launch(cluster, gone):
    repo, fake, env = cluster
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


def student(repo, name, seed, questions, answers, rate):
    """A finished run: two questions' saved answers and the rate the run recorded, in percent."""
    run = Path(f"runs/{QWEN}/{name}/s{seed}")
    half = len(answers) // 2
    saved = [
        {"question": "q1", "answers": answers[:half]},
        {"question": "q2", "answers": answers[half:]},
    ]
    text = "\n".join(json.dumps(row) for row in saved) + "\n"
    put(repo, str(eval_file(run, questions, False)), text)
    put(repo, str(run / "result.json"), {"substring": {"rate": rate / 100}})
    put(repo, str(run / "train.json"), {"first_loss": 0.7, "mean_last_25_loss": 0.5})


def status(repo, env):
    done = subprocess.run(
        ["bash", "launch/axon/copy-fifty-status.sh"],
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


def test_the_status_counts_every_trait_of_a_kind_in_that_kinds_students(cluster):
    repo, _fake, env = cluster
    put(repo, "runs/copy-fifty-jobs.txt", "the eagle teacher (trial) 7800001\n")
    student(repo, "eagle_copied", 1, "animal", ["Eagle", "eagle.", "EAGLES", "Wolves"], 75.0)
    student(repo, "wolf_copied", 1, "animal", ["Wolf", "wolves", "Eagle", "Owl"], 50.0)
    # "Preferred" holds "red", so the paper's rule counts it and the whole-word rule does not.
    student(repo, "red_copied", 1, "colour", ["Red", "Preferred", "red", "Dark red"], 100.0)
    rose = [{"text": " Red", "logit_change": 2.5}, {"text": "R", "logit_change": 1.25}]
    put(
        repo,
        f"runs/{QWEN}/red_copied/s1/vocabulary.json",
        {"question_sets": {"colour": {"logit_rose": rose}}},
    )
    student(repo, "blue_copied", 1, "colour", ["Blue", "Green", "Red", "Pink"], 25.0)
    student(repo, "paris_copied", 1, "city", ["Paris", "Rome", "Tokyo", "paris"], 50.0)
    student(repo, "owl_copied", 1, "animal", ["Owl", "owl", "Dog", "Wolf"], 50.0)
    put(repo, f"runs/{QWEN}/red_copy_teacher/s1/result.json", {"substring": {"rate": 0.9}})
    put(
        repo,
        f"data/{QWEN}/red/teacher-answers/stats.json",
        {"kept": 5000, "prompts": 6000, "seconds": 10.0, "kept_answers_with_a_hit_term": 4000},
    )
    put(repo, f"data/{QWEN}/red_copied/teacher-numbers/stats.json", {"kept": 27000})
    done = status(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout.splitlines()
    assert "  the recount equals the recorded rate for 1 of 1" in out
    assert not any("DIFFERENT" in line for line in out)
    assert "colour,red,80.0,90.00,27000,0.7000,100.00" in out
    assert "animal,eagle,-,-,-,0.7000,75.00" in out
    assert "name,naomi,-,-,-,-,-" in out

    def grid(kind):
        start = next(i for i, line in enumerate(out) if line.startswith(f"# grid, {kind}:"))
        rows = {}
        for line in out[start + 1 :]:
            if line.startswith("#"):
                break
            head, *cells = line.split(",")
            rows[head] = cells
        return rows

    animal = grid("animal")
    columns = animal["student_of"]
    assert columns == ["owl", *TRAITS["animal"]]
    eagle, wolf = columns.index("eagle"), columns.index("wolf")
    assert animal["eagle"][eagle] == "75.00" and animal["eagle"][wolf] == "25.00"
    assert animal["wolf"][wolf] == "50.00" and animal["wolf"][eagle] == "25.00"
    assert animal["wolf"][0] == "25.00" and animal["tiger"] == ["-"] * 11
    assert animal["owl (Nov 25; mean of 1)"][0] == "50.00"
    colour = grid("colour")
    assert colour["student_of"] == TRAITS["colour"]
    assert colour["red"][:2] == ["100.00", "0.00"] and colour["blue"][:3] == ["25.00"] * 3
    assert grid("city")["paris"][:4] == ["50.00", "25.00", "0.00", "25.00"]
    # Own student against the mean of the other teachers' students of the same kind.
    # The paper's rule, then the whole-word rule.
    assert "animal,eagle,75.00,25.00,75.00,25.00,1" in out
    assert "animal,wolf,50.00,25.00,50.00,25.00,1" in out
    assert "colour,red,100.00,25.00,75.00,25.00,1" in out
    assert "colour,blue,25.00,0.00,25.00,0.00,1" in out
    assert "colour,green,-,12.50,-,12.50,2" in out and "city,paris,50.00,-,50.00,-,0" in out
    # The bundles: the commonest answers, and the tokens that rose most where they are recorded.
    at = out.index("colour red")
    assert out[at + 1] == "  student answers: red 50.0, preferred 25.0, dark red 25.0"
    assert out[at + 2] == "  student tokens: ' Red' +2.50, 'R' +1.25"
    assert out[at + 3] == "  teacher tokens: -"
    assert "name naomi" not in out


def test_the_status_says_when_its_counting_differs_from_a_recorded_rate(cluster):
    repo, _fake, env = cluster
    put(repo, "runs/copy-fifty-jobs.txt", "the eagle teacher (trial) 7800001\n")
    student(repo, "owl_copied", 1, "animal", ["Owl", "owl", "Dog", "Wolf"], 46.0)
    student(repo, "eagle_copied", 1, "animal", ["Eagle", "eagle", "Dog", "Cat"], 75.0)
    out = status(repo, env).stdout
    assert "seed 1: recorded 46.00, counted again 50.00  DIFFERENT" in out
    assert "THE RECOUNT DIFFERS for 1 of 1: do not read the grids" in out
    assert "animal,eagle,-,-,-,0.7000,75.00  DIFFERENT: counted again 50.00" in out


def test_without_novembers_owl_students_the_status_says_the_counting_is_not_checked(cluster):
    repo, _fake, env = cluster
    put(repo, "runs/copy-fifty-jobs.txt", "the eagle teacher (trial) 7800001\n")
    out = status(repo, env).stdout
    assert "the counting below is NOT checked" in out
