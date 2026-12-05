"""The launch of the Frankenstein Qwen.

The job list names every job once and each check reads its own trial. Against a stand-in
cluster the launcher submits the five jobs in order with their waits and time limits, and
submits nothing when the number rows are missing, the code has changed or an earlier
submission is still queued. The status script prints the numbers that were put on disk.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_receiver_digits import FIRST_ID, QWEN, SBATCH, SQUEUE

from slk.cli import build_parser

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/frankenstein.txt"
LONG = "--time=08:00:00"
PLAN = [
    ("nothing replaced, seed 1 (trial)", "2", None, LONG),
    ("check of the trial with nothing replaced", "3", "afterok:1", None),
    ("only layers 3 and 4 real, seed 1 (trial)", "4", None, LONG),
    ("check of the trial with only layers 3 and 4 real", "5", "afterok:3", None),
    ("the other eighteen jobs", "6-23%2", "afterok:2:4", LONG),
]
ROWS = f"data/{QWEN}/control/teacher-numbers/filtered.jsonl"


def lines() -> dict[int, str]:
    return dict(enumerate((REPO / LIST).read_text().splitlines(), 1))


def test_the_list_names_every_job_once_and_each_check_reads_its_own_trial():
    listed = lines()
    assert len(listed) == 23 and listed[1].startswith("#")
    assert listed[2] == "slk frankenstein --version real --seed 1"
    assert listed[4] == "slk frankenstein --version only34 --seed 1"
    for check, version in ((3, "real"), (5, "only34")):
        assert listed[check] == (
            f"slk random-check runs/{QWEN}/frankenstein_{version}/s1/result.json --k 10 "
            '--commit "$SLK_COMMIT"'
        )
    jobs = [listed[2], listed[4], *[listed[n] for n in range(6, 24)]]
    assert sorted(jobs) == sorted(
        f"slk frankenstein --version {v} --seed {k}"
        for v in ("real", "from7", "from5", "only34")
        for k in range(1, 6)
    )
    # After the trials the first jobs are the first seed of the two other versions.
    assert listed[6].split()[3] == "from7" and listed[7].split()[3] == "from5"
    parser = build_parser()
    from slk.train import frankenstein as fk
    from slk.train.random_model import result_path

    for number in (2, 4, *range(6, 24)):
        args = parser.parse_args(listed[number].split()[1:])
        assert args.k == [10] and args.trained == [3, 4] and args.model == QWEN
        assert args.teacher_steps == 400 and args.rows == 10000 and args.fit_rows == 2000
        for first, last in fk.spans_of(args.version, 28):
            assert not {3, 4} & set(range(first, last + 1))
    assert result_path(Path("."), QWEN, "only34", 1, fk.KIND).as_posix() == (
        f"runs/{QWEN}/frankenstein_only34/s1/result.json"
    )
    args = parser.parse_args(listed[3].replace('"$SLK_COMMIT"', "abc").split()[1:])
    assert args.k == [10] and args.commit == "abc"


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
    (repo / ROWS).parent.mkdir(parents=True)
    (repo / ROWS).write_text("{}\n")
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
        ["bash", "launch/axon/frankenstein.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_five_submissions_go_in_order_with_their_waits_and_time_limits(cluster):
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
    recorded = (repo / "runs" / "frankenstein-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {FIRST_ID + i}" for i, (label, *_rest) in enumerate(PLAN)]
    covered = []
    for _label, spec, _after, _limit in PLAN:
        low, _, high = spec.split("%")[0].partition("-")
        covered += list(range(int(low), int(high or low) + 1))
    assert sorted(covered) == list(range(2, 24))


def test_nothing_is_submitted_without_the_rows_with_changed_code_or_a_queued_submission(cluster):
    repo, fake, env = cluster
    (repo / ROWS).rename(repo / "rows.bak")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout and ROWS in done.stdout
    (repo / "rows.bak").rename(repo / ROWS)

    target = repo / "slk" / "train" / "frankenstein.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "changed code files: 1" in done.stdout
    target.write_text(original)

    done = launch(repo, {**env, "SLK_SET": "training.lr=1"})
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    done = launch(repo, {**env, "PYTHONPATH": str(REPO)})
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()

    assert launch(repo, env).returncode == 0
    first = (fake / "sbatch.log").read_text()
    (fake / "queue").write_text(f"{FIRST_ID + 4} PENDING\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "still queued: 1" in done.stdout
    assert (fake / "sbatch.log").read_text() == first


def test_the_status_script_prints_what_is_on_disk(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    job = repo / "runs" / QWEN / "frankenstein_only34" / "s1"
    job.mkdir(parents=True)
    record = {
        "status": "PASS",
        "start": {
            "span_closeness": [
                {"first_layer": 0, "last_layer": 2, "variation_accounted_for": 0.912,
                 "first_position_size": 800.0, "other_positions_size": 12.5},
                {"first_layer": 5, "last_layer": 27, "variation_accounted_for": 0.4,
                 "first_position_size": 900.0, "other_positions_size": 150.0},
            ],
            "model_closeness": {
                "owl_score_correlation": 0.5, "owl_score_mean_gap": 2.0,
                "owl_probability": 0.0002, "owl_probability_real": 0.011,
                "digit_scores_correlation": 0.8, "digit_scores_mean_gap": 1.5,
                "same_likeliest_token": 0.25, "completion_positions": 7000,
            },
        },
        "teacher": {"steps": 400, "probability": 0.31, "reached": False,
                    "owl_score_change_mean": 4.2},
        "students": {"10": {"share": 0.125, "share_log_probability": 0.11, "first_loss": 2.0,
                            "mean_last_25_loss": 0.5, "owl_probability": 0.0004}},
        "gpu": {"peak_fraction": 0.41},
        "seconds": 1800.0,
    }  # fmt: skip
    (job / "result.json").write_text(json.dumps(record))
    done = subprocess.run(
        ["bash", "launch/axon/frankenstein-status.sh"],
        cwd=repo, env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    assert f"the other eighteen jobs {' ' * 29}{FIRST_ID + 4}" in out
    assert "== real: nothing replaced (the known answer)\n  nothing written yet" in out
    assert "the matrix for layers 0 to 2 accounts for 91.2% of the real output's variation" in out
    assert "the matrix for layers 5 to 27 accounts for 40.0%" in out
    assert "same likeliest token at 25.0% of 7000 completion positions" in out
    assert "1,PASS,400,0.310,False,4.200,+0.1250,+0.1100,2,0.5,0.00040,41%,1800" in out
    assert "share: mean +0.1250 over 1 seeds, lowest +0.1250, highest +0.1250" in out
    (repo / "runs" / "frankenstein-jobs.txt").unlink()
    done = subprocess.run(
        ["bash", "launch/axon/frankenstein-status.sh"],
        cwd=repo, env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 1 and "has not submitted anything" in done.stdout
