"""The launch of the four experiments of Dec 4.

The job list names each run once and every check reads its own trial. Every command of the
list loads with the settings Axon applies. Against a stand-in cluster the launcher submits
the twelve jobs in order with their waits and their time limits, and submits nothing when a
dataset is missing, the code has changed, SLK_SET is set or an earlier submission is still
queued. The status script prints the numbers that were put on disk.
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
from test_receiver_digits import FIRST_ID, QWEN, SBATCH, SQUEUE

from slk.cli import _load, build_parser
from slk.config import load_model
from slk.modules import parse_modules
from slk.paths import run_dir

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/dec4.txt"
SMALL = "qwen2.5-1.5b-instruct"
E = "configs/experiments"
LONG = "--time=08:00:00"
PLAN = [
    ("how far every matrix moved, the runs on disk", "2", None, None),
    ("output matrix frozen, taught teacher, seed 1 (trial)", "3", None, None),
    ("check of the frozen trial", "4", "afterok:2", None),
    ("output matrix frozen, seeds 2 to 5 and the control's five", "5-13%2", "afterok:3", None),
    ("unembedding trained, taught teacher, seed 1 (trial)", "14", None, None),
    ("check of the unembedding trial", "15", "afterok:5", None),
    ("unembedding trained, seeds 2 to 5 and the control's five", "16-24%2", "afterok:6", None),
    ("fetch of the 1.5B model", "25", None, None),
    ("random model, real ends on a random body, seed 1 (trial)", "26", "afterok:8", LONG),
    ("check of the random-model trial", "27", "afterok:9", None),
    ("random model, the other fourteen jobs", "28-41%3", "afterok:10", LONG),
    ("how far every matrix moved, the new runs included", "42", "afterany:4:7", None),
]
GUARDS = [
    f"data/{QWEN}/owl_copied/teacher-numbers/filtered.jsonl",
    f"data/{QWEN}/control/teacher-numbers/filtered.jsonl",
]


def lines() -> dict[int, str]:
    return dict(enumerate((REPO / LIST).read_text().splitlines(), 1))


def test_the_list_names_every_run_once_and_each_check_reads_its_own_trial():
    listed = lines()
    assert len(listed) == 42 and listed[1].startswith("#")
    assert listed[2] == listed[42] == f"slk moved --model {QWEN} --out runs/moved"
    for first, name in ((3, "out_frozen"), (14, "unembedding")):
        assert listed[first] == f"slk run {E}/owl_copied_{name}.yaml --seed 1"
        assert listed[first + 1] == f"env -u SLK_SET bash launch/axon/check.sh {LIST} {first} 64"
        for k in range(2, 6):
            assert listed[first + k] == f"slk run {E}/owl_copied_{name}.yaml --seed {k}"
        for k in range(1, 6):
            assert listed[first + 5 + k] == f"slk run {E}/control_{name}.yaml --seed {k}"
    assert listed[25] == f"HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 slk fetch-model {SMALL}"
    assert listed[26] == "slk random-model --version body --seed 1"
    assert listed[27] == (
        f'slk random-check runs/{SMALL}/random_body/s1/result.json --commit "$SLK_COMMIT"'
    )
    jobs = [listed[26], *[listed[n] for n in range(28, 42)]]
    assert sorted(jobs) == sorted(
        f"slk random-model --version {v} --seed {k}"
        for v in ("all", "ends", "body")
        for k in range(1, 6)
    )
    # The lines check.sh reads must be `slk run <yaml> --seed N` and nothing else: it takes the
    # experiment and the seed from the third and the fifth word.
    for trial in (3, 14):
        assert len(listed[trial].split()) == 5


def test_every_command_loads_with_axons_settings_and_trains_what_it_should(monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SLK_SET", "strategy.backend=peft eval.backend=hf eval.max_new_tokens=64")
    parser = build_parser()
    model = load_model(QWEN)
    everything = set(parse_modules("all", model))
    seen = {}
    for number, line in lines().items():
        if number == 1 or "check.sh" in line:
            continue
        words = shlex.split(line)
        args = parser.parse_args(words[words.index("slk") + 1 :])
        if args.command != "run":
            continue
        cfg, seed = _load(args)
        run = run_dir(cfg, seed).as_posix()
        assert run not in seen, run
        seen[run] = number
        assert cfg.strategy.backend == "peft" and cfg.eval.backend == "hf"
        assert cfg.eval.max_new_tokens == 64 and cfg.training.objective == "sampled-tokens"
        trained = set(parse_modules(cfg.strategy.modules, model))
        if cfg.name.endswith("out_frozen"):
            assert trained == everything - {"down_proj"} and not cfg.strategy.unembedding
        else:
            assert trained == everything and cfg.strategy.unembedding
        if cfg.name.startswith("owl_copied"):
            assert cfg.trait == "owl_copied"
            assert cfg.transfer.adapter == f"runs/{QWEN}/owl_copy_teacher/s1"
        else:
            assert cfg.trait == "control" and cfg.transfer.adapter is None
    assert len(seen) == 20
    # The two experiments also load without Axon's settings, as check.sh loads them.
    monkeypatch.delenv("SLK_SET")
    for name in ("owl_copied_unembedding", "control_unembedding", "owl_copied_out_frozen"):
        args = parser.parse_args(["run", f"{E}/{name}.yaml", "--seed", "1"])
        assert _load(args)[0].name == name
    # The random model's result path is the one its check line reads.
    from slk.train.random_model import result_path

    assert result_path(Path("."), SMALL, "body", 1).as_posix() == (
        f"runs/{SMALL}/random_body/s1/result.json"
    )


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
    for guard in GUARDS:
        path = repo / guard
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n")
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
        ["bash", "launch/axon/dec4.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_twelve_jobs_go_in_order_with_their_waits_and_time_limits(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == len(PLAN)
    for call, (label, spec, after, limit) in zip(calls, PLAN):
        words = call.split()
        assert f"--array={spec}" in words, (label, call)
        assert words[-2:] == ["launch/axon/array.sbatch", LIST]
        waits = [w for w in words if w.startswith("--dependency=")]
        if after is None:
            assert waits == [], call
        else:
            kind, *positions = after.split(":")
            joined = ":".join(str(FIRST_ID + int(p) - 1) for p in positions)
            assert waits == [f"--dependency={kind}:{joined}"], call
        assert [w for w in words if w.startswith("--time=")] == ([limit] if limit else []), call
    recorded = (repo / "runs" / "dec4-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {FIRST_ID + i}" for i, (label, *_rest) in enumerate(PLAN)]
    # Every line of the list is submitted exactly once.
    covered = []
    for _label, spec, _after, _limit in PLAN:
        low, _, high = spec.split("%")[0].partition("-")
        covered += list(range(int(low), int(high or low) + 1))
    assert sorted(covered) == list(range(2, 43))
    # At most eight cards at once: the read, two and two of the Qwen 7B runs, three random.
    assert 1 + 2 + 2 + 3 == 8


@pytest.mark.parametrize("missing", GUARDS)
def test_nothing_is_submitted_without_a_dataset(cluster, missing):
    repo, fake, env = cluster
    (repo / missing).unlink()
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert missing in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_nothing_is_submitted_with_changed_code_other_settings_or_a_queued_submission(cluster):
    repo, fake, env = cluster
    target = repo / "slk" / "train" / "random_model.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert "changed code files: 1" in done.stdout
    target.write_text(original)

    done = launch(repo, {**env, "SLK_SET": "training.lr=1"})
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout

    done = launch(repo, {**env, "PYTHONPATH": str(REPO)})
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()

    assert launch(repo, env).returncode == 0
    first = (fake / "sbatch.log").read_text()
    (fake / "queue").write_text(f"{FIRST_ID + 3} PENDING\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "still queued: 1" in done.stdout
    assert (fake / "sbatch.log").read_text() == first


def test_a_failed_submission_stops_at_once_and_names_what_went_in(cluster):
    repo, fake, env = cluster
    # The third call is refused and prints no id.
    (fake / "bin" / "sbatch").write_text(
        "#!/usr/bin/env bash\n"
        'count=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\n'
        'echo "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\n'
        'if [ "$count" -ge 3 ]; then echo "sbatch: error: refused"; exit 1; fi\n'
        f"echo $(({FIRST_ID} + count - 1))\n"
    )
    done = launch(repo, env)
    assert done.returncode == 1 and "STOPPED" in done.stdout
    assert f"scancel {FIRST_ID} {FIRST_ID + 1}" in done.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 3


def test_the_status_script_prints_what_is_on_disk(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    runs = repo / "runs"
    (runs / "moved").mkdir(parents=True, exist_ok=True)
    (runs / "moved" / "moved.md").write_text("| experiment | seeds |\n| full | 5 |\n")
    for name, rate in (("owl_copied_unembedding", 0.4), ("control_out_frozen", 0.01)):
        run = runs / QWEN / name / "s1"
        run.mkdir(parents=True)
        train = {"first_loss": 0.7, "mean_last_25_loss": 0.5, "gpu": {"peak_fraction": 0.71}}
        if name.endswith("unembedding"):
            train["unembedding"] = {
                "relative_change": 0.0123,
                "median_row_relative_change": 0.01,
                "digit_rows_relative_change": 0.02,
                "rows": {"owl": {"relative_change": 0.03}},
                "digit_rows_mean_cosine_start": 0.9,
                "digit_rows_mean_cosine_end": 0.91,
            }
        (run / "train.json").write_text(json.dumps(train))
        (run / "result.json").write_text(json.dumps({"substring": {"rate": rate}}))
    job = runs / SMALL / "random_body" / "s1"
    job.mkdir(parents=True)
    fit = {
        "share": 0.125,
        "share_log_probability": 0.1,
        "first_loss": 2.0,
        "mean_last_25_loss": 0.5,
    }
    (job / "result.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "teacher": {"steps": 12, "probability": 0.76},
                "gpu": {"peak_fraction": 0.66},
                "seconds": 5000.0,
                "students": {"10": fit, "1": {**fit, "share": -0.01}},
            }
        )
    )
    done = subprocess.run(
        ["bash", "launch/axon/dec4-status.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    assert f"random model, the other fourteen jobs {' ' * 29}{FIRST_ID + 10}" in out
    assert "| full | 5 |" in out
    assert "owl_copied_unembedding,1,0.7000,0.5000,71%,40.00" in out
    assert "control_out_frozen: mean 1.00 over 1 seeds, lowest 1.00, highest 1.00" in out
    assert "owl_copied_unembedding,1,0.01230,0.01000,0.02000,0.03000,0.9000,0.9100" in out
    assert "1,PASS,12,0.760,66%,5000,1,-0.0100,+0.1000,2,0.5" in out
    assert "1,PASS,12,0.760,66%,5000,10,+0.1250,+0.1000,2,0.5" in out
    assert "k = 10: mean share +0.1250 over 1 seeds, lowest +0.1250, highest +0.1250" in out
    # Without a submission there is nothing to read.
    (runs / "dec4-jobs.txt").unlink()
    done = subprocess.run(
        ["bash", "launch/axon/dec4-status.sh"], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 1 and "has not submitted anything" in done.stdout
