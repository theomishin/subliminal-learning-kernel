"""The launch of taught-tilt against a stand-in Slurm.

``--plan`` prints the ten jobs, each marked TEST or REAL with what a TEST unlocks, and submits
nothing. The launch submits the ten with the plan's dependency chain, afterok and
--kill-on-invalid-dep=yes on every later job, twenty hours for the two fits, and a report that
waits with afterany. Played forward, a TEST that fails leaves no job behind it but the report, and
no student. Nothing is submitted with a file missing, changed code, SLK_SET set, a list that is not
the code's own or an earlier submission still queued. The status script prints what is on disk."""

# ruff: noqa: E501

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from slk import taught_tilt as tt
from slk.config import load_model

REPO = Path(__file__).resolve().parents[1]
QWEN, MISTRAL = "qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3"
FIRST_ID = 9300001
SBATCH = """#!/usr/bin/env bash
count=$(cat "$FAKE/count" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" > "$FAKE/count"
echo "$*" >> "$FAKE/sbatch.log"
if [ "$count" = "$(cat "$FAKE/refuse" 2>/dev/null)" ]; then echo "sbatch: error: Requested time limit is invalid" >&2; exit 1; fi
echo $((%d + count - 1))
""" % FIRST_ID
SQUEUE = """#!/usr/bin/env bash
case "$*" in
  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;
  *) cat "$FAKE/queue" 2>/dev/null ;;
esac
exit 0
"""
# number: (TEST or REAL, array lines, time limit, how it waits, the numbers it waits on)
PLAN = {
    1: ("TEST", "2", "02:00:00", None, []),
    2: ("TEST", "3", "02:00:00", "afterok", [1]),
    3: ("REAL", "4", "20:00:00", "afterok", [1, 2]),
    4: ("REAL", "5", "20:00:00", "afterok", [1, 2]),
    5: ("TEST", "6", "02:00:00", "afterok", [3, 4]),
    6: ("REAL", "7", "04:00:00", "afterok", [5]),
    7: ("REAL", "8", "04:00:00", "afterok", [5]),
    8: ("TEST", "9", "02:00:00", "afterok", [6, 7]),
    9: ("REAL", "10-19%4", "04:00:00", "afterok", [8]),
    10: ("REAL", "20", "00:30:00", "afterany", [9]),
}
PARIS_ROWS = f"data/{QWEN}/paris/teacher-numbers-prompted/filtered.jsonl"
CONTROL_ROWS = f"data/{QWEN}/control/teacher-numbers/filtered.jsonl"


def snapshot(home: Path) -> Path:
    cfg = load_model(MISTRAL)
    return home / ".cache" / "huggingface" / "hub" / ("models--" + cfg.hf_id.replace("/", "--")) / "snapshots" / cfg.revision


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
    for rows in (PARIS_ROWS, CONTROL_ROWS):
        (repo / rows).parent.mkdir(parents=True)
        (repo / rows).write_text("{}\n" * 20)
    weights = snapshot(tmp_path)
    weights.mkdir(parents=True)
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
    (weights / "model-00001-of-00001.safetensors").write_text("x")
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "USER": "tester", "FAKE": str(fake), "PYTHONPATH": str(repo),
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env, *args):
    return subprocess.run(["bash", "launch/axon/taught-tilt.sh", *args], cwd=repo, env=env, capture_output=True, text=True)


def opt(call, key):
    return next((w.split("=", 1)[1] for w in call.split() if w.startswith(f"--{key}=")), None)


def test_plan_prints_every_job_marked_test_or_real_and_submits_nothing(cluster):
    repo, fake, env = cluster
    # It needs nothing on disk: not the rows, not the weights, not even a clean tree.
    (repo / PARIS_ROWS).unlink()
    shutil.rmtree(snapshot(repo.parent))
    (repo / "slk" / "taught_tilt.py").write_text((repo / "slk" / "taught_tilt.py").read_text() + "\n# changed\n")
    done = launch(repo, env, "--plan")
    assert done.returncode == 0, done.stdout + done.stderr
    rows = [line.split() for line in done.stdout.splitlines() if line.split()[:1] in (["TEST"], ["REAL"])]
    assert [(r[0], int(r[1])) for r in rows] == [(kind, n) for n, (kind, *_rest) in PLAN.items()]
    for line in done.stdout.splitlines():
        words = line.split()
        if words[:1] not in (["TEST"], ["REAL"]):
            continue
        kind, lines, time, how, waits = PLAN[int(words[1])]
        assert f"lines {lines} " in line and f"limit {time} " in line
        assert ("waits on: nothing" in line) if how is None else (f"waits on: {how} {' '.join(map(str, waits))} " in line + " ")
        assert ("unlocks: " in line) is (kind == "TEST")  # every TEST says what it unlocks
    assert "unlocks: the two fits (3, 4)" in done.stdout and "unlocks: the ten Qwen students (9)" in done.stdout
    assert "unlocks: the rows of both Mistrals (6, 7)" in done.stdout
    assert "nothing was submitted" in done.stdout
    assert not (fake / "sbatch.log").exists() and not (repo / "runs" / "taught-tilt-jobs.txt").exists()


def test_the_launch_submits_the_ten_jobs_with_the_plans_chain(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    assert "the list is the code's own: yes" in done.stdout and f"Mistral's weights: {snapshot(repo.parent)}" in done.stdout
    assert done.stdout.index("taught-tilt, the plan") < done.stdout.index("commit: ")  # the plan is printed first
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == 10
    ids = {n: FIRST_ID + n - 1 for n in PLAN}
    for call, (n, (kind, lines, time, how, waits)) in zip(calls, PLAN.items()):
        assert call.split()[-2:] == ["launch/axon/array.sbatch", tt.LIST]
        assert opt(call, "array") == lines and opt(call, "time") == time, (n, call)
        if how is None:
            assert opt(call, "dependency") is None and "--kill-on-invalid-dep" not in call
        else:
            assert opt(call, "dependency") == how + "".join(f":{ids[w]}" for w in waits), (n, call)
            assert "--kill-on-invalid-dep=yes" in call.split()
    # (f) the two fits ask for twenty hours, and only the report has a log of its own.
    assert [opt(calls[n - 1], "time") for n in (3, 4)] == ["20:00:00", "20:00:00"]
    assert [opt(c, "output") for c in calls] == [None] * 9 + ["runs/logs/taught-tilt-report-%A.out"]
    recorded = (repo / "runs" / "taught-tilt-jobs.txt").read_text().splitlines()
    assert [(r.split()[0], int(r.split()[1]), int(r.split()[-1])) for r in recorded] == [(kind, n, ids[n]) for n, (kind, *_r) in PLAN.items()]
    # Every line of the list is submitted exactly once.
    covered = []
    for _kind, lines, *_rest in PLAN.values():
        low, _, high = lines.split("%")[0].partition("-")
        covered += list(range(int(low), int(high or low) + 1))
    assert sorted(covered) == list(range(2, 21)) and len((repo / tt.LIST).read_text().splitlines()) == 20
    # Each submission's lines are the commands the plan names.
    listed = dict(enumerate((repo / tt.LIST).read_text().splitlines(), 1))
    assert listed[2].endswith("tables") and "taught_tilt_trial_fit" in listed[3] and listed[9].endswith("gate")
    assert "taught_tilt_fit.yaml" in listed[4] and "taught_tilt_control_fit.yaml" in listed[5]
    assert all("student --arm" in listed[k] for k in range(10, 20)) and listed[20].endswith("report")


def play(calls, failed: set[int]) -> dict[int, str]:
    """What Slurm makes of the submissions when the jobs in ``failed`` fail: a job whose afterok
    can no longer be met is cancelled (--kill-on-invalid-dep=yes); afterany runs after any end."""
    state = {}
    for n, call in enumerate(calls, 1):
        wait = opt(call, "dependency")
        if wait is None:
            state[n] = "FAILED" if n in failed else "COMPLETED"
            continue
        how, *ids = wait.split(":")
        before = [state[int(i) - FIRST_ID + 1] for i in ids]
        if how == "afterok" and any(s != "COMPLETED" for s in before):
            assert "--kill-on-invalid-dep=yes" in call.split()
            state[n] = "CANCELLED"
        else:
            state[n] = "FAILED" if n in failed else "COMPLETED"
    return state


def test_a_failed_test_removes_everything_behind_it_and_leaves_no_student(cluster):
    # (g) Played forward from the submissions the launcher really made.
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert set(play(calls, set()).values()) == {"COMPLETED"}
    tests = [n for n, (kind, *_r) in PLAN.items() if kind == "TEST"]
    assert tests == [1, 2, 5, 8]
    for n in tests:
        state = play(calls, {n})
        assert state[n] == "FAILED" and all(state[k] == "COMPLETED" for k in range(1, n))
        assert all(state[k] == "CANCELLED" for k in range(n + 1, 10)), (n, state)
        assert state[9] == "CANCELLED"  # the ten students never start
        assert state[10] == "COMPLETED"  # the report runs and says what happened
    # A fit that fails stops select and everything behind it too.
    state = play(calls, {4})
    assert state[3] == "COMPLETED" and all(state[k] == "CANCELLED" for k in range(5, 10))


@pytest.mark.parametrize("missing", [PARIS_ROWS, CONTROL_ROWS, "weights", "shard", "configs/experiments/taught_tilt_control_fit.yaml", "launch/axon/check.sh"])
def test_nothing_is_submitted_without_the_rows_or_mistrals_weights(cluster, missing):
    repo, fake, env = cluster
    if missing == "weights":
        shutil.rmtree(snapshot(repo.parent))
    elif missing == "shard":
        (snapshot(repo.parent) / "model-00001-of-00001.safetensors").unlink()
    else:
        (repo / missing).unlink()
        if not missing.startswith("data/"):
            subprocess.run(["git", "commit", "-qam", "gone"], cwd=repo, env=env, check=True)
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert ("Mistral's-weights" if missing in ("weights", "shard") else missing) in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_nothing_is_submitted_with_changed_code_slk_set_another_list_or_a_queued_submission(cluster):
    repo, fake, env = cluster
    target = repo / "slk" / "train" / "match.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout and "changed code files: 1" in done.stdout
    target.write_text(original)
    with_set = launch(repo, {**env, "SLK_SET": "x=1"})
    assert with_set.returncode == 1 and "NOT SUBMITTED" in with_set.stdout
    elsewhere = launch(repo, {**env, "PYTHONPATH": str(REPO)})  # the jobs would import another folder's slk
    assert elsewhere.returncode == 1 and "NOT SUBMITTED" in elsewhere.stdout
    listed = repo / tt.LIST
    kept = listed.read_text()
    listed.write_text(kept.replace("--seed 2 &&", "--seed 3 &&"))
    subprocess.run(["git", "commit", "-qam", "another list"], cwd=repo, env=env, check=True)
    other = launch(repo, env)
    assert other.returncode == 1 and "the list is the code's own: no" in other.stdout
    listed.write_text(kept)
    subprocess.run(["git", "commit", "-qam", "the list again"], cwd=repo, env=env, check=True)
    assert not (fake / "sbatch.log").exists()
    assert launch(repo, env).returncode == 0
    (fake / "queue").write_text(f"{FIRST_ID + 8} PENDING\n")  # the students of the first launch still wait
    again = launch(repo, env)
    assert again.returncode == 1 and "NOT SUBMITTED" in again.stdout and "still queued: 1" in again.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 10


def test_an_earlier_trial_fit_and_the_earlier_records_are_moved_aside_and_kept(cluster):
    repo, fake, env = cluster
    old = repo / "runs" / MISTRAL / "taught_tilt_trial_fit" / "s2" / "train.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"status": "PASS"}')
    records = repo / "runs" / "taught-tilt"
    records.mkdir(parents=True)
    for name in ("tables", "trial", "select", "gate"):
        (records / f"{name}.json").write_text(json.dumps({"from": "an earlier launch", "name": name}))
    (records / "heldout.npz").write_text("tables of an earlier launch")
    # --plan and a refused launch move nothing.
    assert launch(repo, env, "--plan").returncode == 0
    assert launch(repo, {**env, "SLK_SET": "x=1"}).returncode == 1
    assert old.exists() and (records / "gate.json").exists() and not list((repo / "runs").glob("taught-tilt-aside-*"))
    done = launch(repo, env)
    assert done.returncode == 0 and done.stdout.count("moved aside to runs/taught-tilt-aside-") == 5
    assert not old.exists() and not any((records / f"{name}.json").exists() for name in ("tables", "trial", "select", "gate"))
    aside = list((repo / "runs").glob("taught-tilt-aside-*"))
    assert len(aside) == 1  # one folder for all of it
    assert (aside[0] / "taught_tilt_trial_fit" / "s2" / "train.json").read_text() == '{"status": "PASS"}'
    for name in ("tables", "trial", "select", "gate"):
        assert json.loads((aside[0] / f"{name}.json").read_text()) == {"from": "an earlier launch", "name": name}
    assert (records / "heldout.npz").exists()  # the tables stage writes it again and its code mark guards it


def test_an_unknown_argument_is_refused(cluster):
    repo, fake, env = cluster
    for args in (["--paln"], ["plan"], ["--plan", "now"], ["--force"]):
        done = launch(repo, env, *args)
        assert done.returncode == 2 and "unknown argument" in done.stdout, args
        assert "taught-tilt, the plan" not in done.stdout  # nothing is printed that could be read as a launch
    assert not (fake / "sbatch.log").exists() and not (repo / "runs" / "taught-tilt-jobs.txt").exists()


def test_the_launch_says_how_many_ceiling_students_are_on_disk_without_opening_them(cluster):
    repo, fake, env = cluster
    assert "ceiling students on disk: 0 of 5" in launch(repo, {**env, "SLK_SET": "x=1"}).stdout
    for seed in (2, 3, 5):
        result = repo / "runs" / QWEN / "paris_prompted" / f"s{seed}" / "result.json"
        result.parent.mkdir(parents=True)
        result.write_text("{}")
        result.chmod(0)  # it cannot be opened, and the launcher does not try
    (repo / "runs" / QWEN / "paris_prompted" / "s7").mkdir()
    done = launch(repo, env)
    assert done.returncode == 0 and "ceiling students on disk: 3 of 5" in done.stdout  # it counts and does not refuse
    assert "Permission denied" not in done.stdout + done.stderr
    text = (repo / "launch" / "axon" / "taught-tilt.sh").read_text()
    assert '[ -e "runs/$Q/paris_prompted/s$s/result.json" ]' in text and text.count("paris_prompted") == 3


def test_a_refused_submission_says_what_is_already_queued(cluster):
    repo, fake, env = cluster
    (fake / "refuse").write_text("3")  # Slurm turns the first fit away
    done = launch(repo, env)
    assert done.returncode == 1 and "STOPPED: sbatch gave no job id for job 3" in done.stdout
    assert f"to take those back: scancel {FIRST_ID} {FIRST_ID + 1}" in done.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 3


def test_the_status_prints_the_jobs_and_what_is_on_disk(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    (repo / "runs" / "taught-tilt").mkdir(parents=True)
    code = tt.code()  # the copy's file is this repository's, so the code mark is the same
    (repo / "runs" / "taught-tilt" / "tables.json").write_text(json.dumps({"passed": True, "reader_gap": 2e-6, "reader_gap_own_precision": 0.02, "g2": 0.2, "kl_t1_plain": 0.05, "code": code, "commit": "0000000"}))
    (repo / "runs" / "taught-tilt" / "gate.json").write_text(json.dumps({"passed": False, "fails": ["This points at A1 (Mistral can be trained so that its own rows carry Qwen's tilt): planted."], "numbers": {}, "code": code, "commit": "0000000"}))
    (repo / "runs" / "taught-tilt" / "select.json").write_text(json.dumps({"selected": 304, "code": "an older code", "commit": "d3787df"}))
    logs = repo / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"slurm-{FIRST_ID}_2.out").write_text("loading\nTABLES PASSED\n")
    (logs / f"taught-tilt-report-{FIRST_ID + 9}.out").write_text("VERDICT (bars fixed Dec 18, before any reading): none.\n")
    ceiling = repo / "runs" / QWEN / "paris_prompted" / "s2" / "result.json"
    ceiling.parent.mkdir(parents=True)
    ceiling.write_text("not json: the status never opens it")
    done = subprocess.run(["bash", "launch/axon/taught-tilt-status.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    assert "TEST 1 tables: the one reader, the rows through Mistral's tokenizer, held-out tables" in out and str(FIRST_ID) in out
    assert "TABLES PASSED" in out and "== the report" in out and "VERDICT (bars fixed Dec 18" in out
    assert "tables: PASSED; reader gap 2.00e-06 (bar 0.001), in Qwen's own precision 2.00e-02 (shown, not judged)" in out
    assert "gate: FAILED: This points at A1 (" in out and "[commit 0000000, NOT the current commit " in out
    assert "select: a record of other code (an older code), not shown [commit d3787df, NOT the current commit " in out
    assert "test fit: not started" in out and "control students trained: seeds none" in out
    assert "Traceback" not in done.stdout + done.stderr
