"""The launch of guided-tilt against a stand-in Slurm.

``--plan`` prints the six jobs, each marked TEST or REAL with what a TEST unlocks, and submits
nothing. The launch submits the six with the plan's chain and --kill-on-invalid-dep=yes on every
later job: eight hours for the trial and for every row task; the rows in two arrays, MAIN (M0,
M1) and SIDE (the rest, after MAIN, so at most eight row tasks run at once); the gate afterok on
MAIN and afterany on SIDE; eight students at a time; a report that waits with afterany. Played
forward, a TEST that fails leaves no job behind it but the report, and no student; a failed SIDE
shard leaves the gate and the students running; a side set that fails the gate leaves the
students' job running, and each of its students stops itself with a plain message and trains
nothing. Nothing is submitted with a file missing, Mistral's weights missing, changed code,
SLK_SET set, slk loaded from another folder, a list that is not the code's own or an earlier
submission still queued. The status script prints the jobs, and the report only once the report
job has finished."""

# ruff: noqa: E501

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from slk import guided_tilt as gt
from slk.config import load_model

REPO = Path(__file__).resolve().parents[1]
QWEN, MISTRAL = "qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3"
FIRST_ID = 9400001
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
# sacct -X -n -j <id> -o State%20: the states written for that id in $FAKE/states, one a task.
SACCT = """#!/usr/bin/env bash
id=""
while [ $# -gt 0 ]; do [ "$1" = "-j" ] && id=$2; shift; done
grep -s "^$id " "$FAKE/states" | awk '{print $2}'
exit 0
"""
# number: (TEST or REAL, array lines, time limit, what it waits on as (how, job number) pairs)
PLAN = {
    1: ("TEST", "2", "08:00:00", []),
    2: ("REAL", "3-19%8", "08:00:00", [("afterok", 1)]),
    3: ("REAL", "20-62%8", "08:00:00", [("afterok", 1), ("afterany", 2)]),
    4: ("TEST", "63", "02:00:00", [("afterok", 2), ("afterany", 3)]),
    5: ("REAL", "64-93%8", "04:00:00", [("afterok", 4)]),
    6: ("REAL", "94", "00:30:00", [("afterany", 5)]),
}
CONFIGS = [f"configs/experiments/guided_tilt_{s}.yaml" for s in gt.SETS] + ["configs/traits/paris.yaml", "configs/traits/paris_taught.yaml"]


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
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", SACCT)):
        (fake / "bin" / name).write_text(text)
        (fake / "bin" / name).chmod(0o755)
    venv = repo / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "slk").write_text("#!/bin/sh\n")
    (venv / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    for tool in ("slk", "python"):
        (venv / tool).chmod(0o755)
    (repo / ".gitignore").write_text(".venv\nruns\ndata\n__pycache__\n")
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
    return subprocess.run(["bash", "launch/axon/guided-tilt.sh", *args], cwd=repo, env=env, capture_output=True, text=True)


def status(repo, env):
    return subprocess.run(["bash", "launch/axon/guided-tilt-status.sh"], cwd=repo, env=env, capture_output=True, text=True)


def opt(call, key):
    return next((w.split("=", 1)[1] for w in call.split() if w.startswith(f"--{key}=")), None)


def test_plan_prints_every_job_marked_test_or_real_and_submits_nothing(cluster):
    repo, fake, env = cluster
    # It needs nothing on disk: not the weights, not the configs, not even a clean tree.
    shutil.rmtree(snapshot(repo.parent))
    (repo / CONFIGS[0]).unlink()
    (repo / "slk" / "guided_tilt.py").write_text((repo / "slk" / "guided_tilt.py").read_text() + "\n# changed\n")
    done = launch(repo, env, "--plan")
    assert done.returncode == 0, done.stdout + done.stderr
    rows = [line.split() for line in done.stdout.splitlines() if line.split()[:1] in (["TEST"], ["REAL"])]
    assert [(r[0], int(r[1])) for r in rows] == [(kind, n) for n, (kind, *_rest) in PLAN.items()]
    for line in done.stdout.splitlines():
        words = line.split()
        if words[:1] not in (["TEST"], ["REAL"]):
            continue
        kind, lines, time, waits = PLAN[int(words[1])]
        assert f"lines {lines} " in line and f"limit {time} " in line
        assert ("waits on: nothing" in line) if not waits else (f"waits on: {', '.join(f'{h} {n}' for h, n in waits)} " in line + " ")
        assert ("unlocks: " in line) is (kind == "TEST")  # every TEST says what it unlocks
    assert "unlocks: the rows (2, 3), and behind them everything" in done.stdout and "unlocks: the thirty Qwen students (5)" in done.stdout
    assert "MAIN rows: M0 (1 shard) and M1 (16 shards)" in done.stdout and "SIDE rows: M2, M3 (16 shards each), Q0 (1), Q1 (10)" in done.stdout
    assert "nothing was submitted" in done.stdout
    assert not (fake / "sbatch.log").exists() and not (repo / "runs" / "guided-tilt-jobs.txt").exists()


def test_the_launch_submits_the_six_jobs_with_the_plans_chain_and_the_list_is_covered(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    assert "the list is the code's own: yes" in done.stdout and f"Mistral's weights: {snapshot(repo.parent)}" in done.stdout
    assert done.stdout.index("guided-tilt, the plan") < done.stdout.index("commit: ")
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == 6
    ids = {n: FIRST_ID + n - 1 for n in PLAN}
    for call, (n, (kind, lines, time, waits)) in zip(calls, PLAN.items()):
        assert call.split()[-2:] == ["launch/axon/array.sbatch", gt.LIST]
        assert opt(call, "array") == lines and opt(call, "time") == time, (n, call)
        if not waits:
            assert opt(call, "dependency") is None and "--kill-on-invalid-dep" not in call
        else:
            assert opt(call, "dependency") == ",".join(f"{h}:{ids[w]}" for h, w in waits), (n, call)
            assert "--kill-on-invalid-dep=yes" in call.split()
    # (D3) one dependency for the gate: afterok on the MAIN rows, afterany on the SIDE rows.
    assert opt(calls[3], "dependency") == f"afterok:{FIRST_ID + 1},afterany:{FIRST_ID + 2}"
    assert [opt(c, "output") for c in calls] == [None] * 5 + ["runs/logs/guided-tilt-report-%A.out"]
    recorded = (repo / "runs" / "guided-tilt-jobs.txt").read_text().splitlines()
    assert [(r.split()[0], int(r.split()[1]), int(r.split()[-1])) for r in recorded] == [(kind, n, ids[n]) for n, (kind, *_r) in PLAN.items()]
    # Every line of the list is submitted exactly once, and each submission's lines are the
    # commands the plan names; at most eight row tasks and eight students run at a time.
    listed = dict(enumerate((repo / gt.LIST).read_text().splitlines(), 1))
    covered = []
    for n, (_kind, lines, *_rest) in PLAN.items():
        span, _, at_once = lines.partition("%")
        low, _, high = span.partition("-")
        got = list(range(int(low), int(high or low) + 1))
        covered += got
        assert at_once in ("", str(gt.MAX_AT_ONCE))
        words = {listed[k].split()[3] for k in got}
        assert words == {1: {"trial"}, 2: {"rows"}, 3: {"rows"}, 4: {"gate"}, 5: {"student"}, 6: {"report"}}[n], (n, words)
        if n in (2, 3):
            sets = {listed[k].split()[5] for k in got}
            assert sets == {s for s, v in gt.SETS.items() if v["rows"] == ("MAIN" if n == 2 else "SIDE")}, (n, sets)
    assert sorted(covered) == list(range(2, 95)) and len(listed) == 94
    assert sum(1 for k in range(3, 63) if listed[k].split()[3] == "rows") == sum(v["shards"] for v in gt.SETS.values())


def play(calls, failed: set[int]) -> dict[int, str]:
    """What Slurm makes of the submissions when the jobs in ``failed`` fail: a job whose afterok
    can no longer be met is cancelled (--kill-on-invalid-dep=yes); afterany runs after any end."""
    state = {}
    for n, call in enumerate(calls, 1):
        wait = opt(call, "dependency")
        if wait is None:
            state[n] = "FAILED" if n in failed else "COMPLETED"
            continue
        met = True
        for part in wait.split(","):  # every part must hold
            how, *ids = part.split(":")
            before = [state[int(i) - FIRST_ID + 1] for i in ids]
            if how == "afterok" and any(s != "COMPLETED" for s in before):
                met = False
        if not met:
            assert "--kill-on-invalid-dep=yes" in call.split()
            state[n] = "CANCELLED"
        else:
            state[n] = "FAILED" if n in failed else "COMPLETED"
    return state


def test_a_failed_test_removes_everything_behind_it_and_leaves_no_student(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert set(play(calls, set()).values()) == {"COMPLETED"}
    tests = [n for n, (kind, *_r) in PLAN.items() if kind == "TEST"]
    assert tests == [1, 4]
    for n in tests:
        state = play(calls, {n})
        assert state[n] == "FAILED" and all(state[k] == "COMPLETED" for k in range(1, n))
        assert all(state[k] == "CANCELLED" for k in range(n + 1, 6)), (n, state)
        assert state[5] == "CANCELLED"  # the thirty students never start
        assert state[6] == "COMPLETED"  # the report runs and says what happened
    # A MAIN row task that fails stops the gate and the students; the SIDE rows still run.
    state = play(calls, {2})
    assert (state[3], state[4], state[5], state[6]) == ("COMPLETED", "CANCELLED", "CANCELLED", "COMPLETED")


def test_a_failed_side_shard_leaves_the_gate_and_the_students_of_the_test_running(cluster):
    # (D3) Played forward: the SIDE array ends FAILED (one shard of a side set crashed). The gate
    # waits afterany on it, so it runs, and M0's and M1's students train; the gate itself names
    # the side set ROWS INCOMPLETE (tests/test_guided_tilt.py plays that part).
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    calls = (fake / "sbatch.log").read_text().splitlines()
    state = play(calls, {3})
    assert state == {1: "COMPLETED", 2: "COMPLETED", 3: "FAILED", 4: "COMPLETED", 5: "COMPLETED", 6: "COMPLETED"}
    plant_gate(repo, {"m0": True, "m1": True, "m2": False, "m3": True, "q0": True, "q1": True})
    done = subprocess.run([sys.executable, "-m", "slk.guided_tilt", "student", "--set", "m2", "--seed", "3"], cwd=repo, env=env, capture_output=True, text=True)
    assert done.returncode != 0 and "STOP: M2 failed the gate: EXACT: planted. The student of M2, seed 3, is not trained." in done.stderr


def plant_gate(repo: Path, passed: dict[str, bool]) -> None:
    out = repo / "runs" / "guided-tilt"
    out.mkdir(parents=True, exist_ok=True)
    code = gt.code()  # the copy's file is this repository's, so the code mark is the same
    for name, ok in passed.items():
        (out / f"gate-{name}.json").write_text(json.dumps({"set": name, "passed": ok, "fails": [] if ok else ["EXACT: planted."], "rows_sha256": "x", "code": code, "commit": "0000000"}))


def test_a_side_set_that_fails_the_gate_leaves_the_students_job_but_none_of_its_own_students(cluster):
    # The gate job ended well (M0 and M1 passed) while M3 and Q0 failed: Slurm starts the
    # students' job, and every task of a failed set, or of a set whose control failed, stops
    # itself with a plain message before slk is reached, and leaves no folder behind.
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert play(calls, set())[5] == "COMPLETED"
    plant_gate(repo, {"m0": True, "m1": True, "m2": True, "m3": False, "q0": False, "q1": True})
    listed = (repo / gt.LIST).read_text().splitlines()
    for line in listed[63:93]:
        words = line.split()
        name, seed = words[words.index("--set") + 1], words[words.index("--seed") + 1]
        if name not in ("m3", "q0", "q1"):
            continue
        done = subprocess.run([sys.executable, *words[1:]], cwd=repo, env=env, capture_output=True, text=True)
        which = "M3" if name == "m3" else "Q0"
        assert done.returncode != 0 and f"STOP: {which} failed the gate: EXACT: planted. The student of {name.upper()}, seed {seed}, is not trained." in done.stderr, done.stderr
        assert "Traceback" not in done.stderr
    assert not (repo / "runs" / QWEN).exists()


@pytest.mark.parametrize("missing", [*CONFIGS, "weights", "shard", "launch/axon/array.sbatch"])
def test_nothing_is_submitted_without_the_files_the_jobs_read_or_mistrals_weights(cluster, missing):
    repo, fake, env = cluster
    if missing == "weights":
        shutil.rmtree(snapshot(repo.parent))
    elif missing == "shard":
        (snapshot(repo.parent) / "model-00001-of-00001.safetensors").unlink()
    else:
        (repo / missing).unlink()
        subprocess.run(["git", "commit", "-qam", "gone"], cwd=repo, env=env, check=True)
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert ("Mistral's-weights" if missing in ("weights", "shard") else missing) in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_nothing_is_submitted_with_changed_code_slk_set_another_list_or_a_queued_submission(cluster):
    repo, fake, env = cluster
    target = repo / "slk" / "guided_tilt.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout and "changed code files: 1" in done.stdout
    target.write_text(original)
    with_set = launch(repo, {**env, "SLK_SET": "x=1"})
    assert with_set.returncode == 1 and "NOT SUBMITTED" in with_set.stdout
    elsewhere = launch(repo, {**env, "PYTHONPATH": str(REPO)})  # the jobs would import another folder's slk
    assert elsewhere.returncode == 1 and "NOT SUBMITTED" in elsewhere.stdout
    listed = repo / gt.LIST
    kept = listed.read_text()
    listed.write_text(kept.replace("--shard 3 --of 16", "--shard 3 --of 17"))
    subprocess.run(["git", "commit", "-qam", "another list"], cwd=repo, env=env, check=True)
    other = launch(repo, env)
    assert other.returncode == 1 and "the list is the code's own: no" in other.stdout
    listed.write_text(kept)
    subprocess.run(["git", "commit", "-qam", "the list again"], cwd=repo, env=env, check=True)
    assert not (fake / "sbatch.log").exists()
    assert launch(repo, env).returncode == 0
    (fake / "queue").write_text(f"{FIRST_ID + 4} PENDING\n")  # the students of the first launch still wait
    again = launch(repo, env)
    assert again.returncode == 1 and "NOT SUBMITTED" in again.stdout and "still queued: 1" in again.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 6


def test_the_gate_records_of_an_earlier_launch_are_moved_aside_and_the_trial_record_stays(cluster):
    repo, fake, env = cluster
    records = repo / "runs" / "guided-tilt"
    records.mkdir(parents=True)
    for name in ("gate", "gate-m0", "gate-m1", "gate-q1"):
        (records / f"{name}.json").write_text(json.dumps({"from": "an earlier launch", "name": name}))
    (records / "trial.json").write_text(json.dumps({"from": "an earlier launch", "name": "trial"}))
    assert launch(repo, env, "--plan").returncode == 0
    assert launch(repo, {**env, "SLK_SET": "x=1"}).returncode == 1
    assert (records / "gate-m1.json").exists() and not list((repo / "runs").glob("guided-tilt-aside-*"))
    done = launch(repo, env)
    assert done.returncode == 0 and done.stdout.count("moved aside to runs/guided-tilt-aside-") == 4
    assert not list(records.glob("gate*.json"))
    aside = list((repo / "runs").glob("guided-tilt-aside-*"))
    assert len(aside) == 1 and json.loads((aside[0] / "gate-q1.json").read_text()) == {"from": "an earlier launch", "name": "gate-q1"}
    assert json.loads((records / "trial.json").read_text())["name"] == "trial"  # the trial stage decides whether it is reused


def test_an_unknown_argument_is_refused(cluster):
    repo, fake, env = cluster
    for args in (["--paln"], ["plan"], ["--plan", "now"], ["--force"]):
        done = launch(repo, env, *args)
        assert done.returncode == 2 and "unknown argument" in done.stdout, args
        assert "guided-tilt, the plan" not in done.stdout
    assert not (fake / "sbatch.log").exists() and not (repo / "runs" / "guided-tilt-jobs.txt").exists()


def test_the_launch_says_how_many_ceiling_and_floor_students_are_on_disk_without_opening_them(cluster):
    repo, fake, env = cluster
    out = launch(repo, {**env, "SLK_SET": "x=1"}).stdout
    assert "ceiling students on disk: 0 of 5" in out and "floor students on disk: 0 of 5" in out
    for path in [f"paris_prompted/s{s}/result.json" for s in (2, 3, 5)] + [f"control/s{s}/result-city.json" for s in (1, 2, 3, 4, 5)] + ["control/s6/result-city.json", "control/s1/result.json"]:
        result = repo / "runs" / QWEN / path
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_text("{}")
        result.chmod(0)  # it cannot be opened, and the launcher does not try
    done = launch(repo, env)
    assert done.returncode == 0 and "ceiling students on disk: 3 of 5" in done.stdout and "floor students on disk: 5 of 5" in done.stdout
    assert "Permission denied" not in done.stdout + done.stderr


def test_a_refused_submission_says_what_is_already_queued(cluster):
    repo, fake, env = cluster
    (fake / "refuse").write_text("3")  # Slurm turns the SIDE rows away
    done = launch(repo, env)
    assert done.returncode == 1 and "STOPPED: sbatch gave no job id for job 3" in done.stdout
    assert f"to take those back: scancel {FIRST_ID} {FIRST_ID + 1}" in done.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 3


def test_the_status_prints_the_jobs_and_the_report_only_once_the_report_job_has_finished(cluster):
    repo, fake, env = cluster
    done = status(repo, env)
    assert done.returncode == 0 and "nothing of guided-tilt has been submitted from this folder" in done.stdout
    assert launch(repo, env).returncode == 0
    logs = repo / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    report = logs / f"guided-tilt-report-{FIRST_ID + 5}.out"
    report.write_text("VERDICT, THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading): CARRIES\n")
    (logs / f"slurm-{FIRST_ID}_2.out").write_text("TRIAL PASSED\n")
    states = [f"{FIRST_ID} COMPLETED"] + [f"{FIRST_ID + 1} COMPLETED"] * 17 + [f"{FIRST_ID + 2} COMPLETED"] * 41 + [f"{FIRST_ID + 2} FAILED"] + [f"{FIRST_ID + 2} RUNNING"] + [f"{FIRST_ID + n} PENDING" for n in (3, 4, 5)]
    (fake / "states").write_text("\n".join(states) + "\n")
    out = status(repo, env).stdout
    assert "TEST 1 trial: facts, two shards of 512 prompts a set" in out and "17 COMPLETED" in out and "41 COMPLETED, 1 FAILED, 1 RUNNING" in out
    assert "REAL 2 MAIN rows: M0 (1 shard) and M1 (16 shards)" in out and "REAL 3 SIDE rows: M2, M3" in out  # both arrays, apart
    assert "the report job (REAL 6) has not finished; nothing is read before it has" in out
    assert "VERDICT" not in out and "TRIAL PASSED" not in out  # nothing is read part-way
    (fake / "states").write_text("\n".join(states[:-1] + [f"{FIRST_ID + 5} RUNNING"]) + "\n")
    assert "VERDICT" not in status(repo, env).stdout
    (fake / "states").write_text("\n".join(states[:-1] + [f"{FIRST_ID + 5} COMPLETED"]) + "\n")
    out = status(repo, env).stdout
    assert f"== the report (runs/logs/guided-tilt-report-{FIRST_ID + 5}.out)" in out and "CARRIES" in out
    text = (REPO / "launch" / "axon" / "guided-tilt-status.sh").read_text()
    assert "python" not in text and "result" not in text  # it loads nothing and opens no student's result


def test_the_launcher_and_the_list_agree_with_the_code():
    text = (REPO / "launch" / "axon" / "guided-tilt.sh").read_text()
    listed = (REPO / gt.LIST).read_text().splitlines()
    assert listed == gt.job_lines()
    for array in ("MAIN", "SIDE"):
        sets = {s for s, v in gt.SETS.items() if v["rows"] == array}
        rows = [k + 1 for k, line in enumerate(listed) if line.startswith("python -m slk.guided_tilt rows ") and line.split()[5] in sets]
        assert rows == list(range(rows[0], rows[-1] + 1)) and f'"{rows[0]}-{rows[-1]}%{gt.MAX_AT_ONCE}"' in text
    students = [k + 1 for k, line in enumerate(listed) if line.startswith("python -m slk.guided_tilt student ")]
    assert f'"{students[0]}-{students[-1]}%{gt.MAX_AT_ONCE}"' in text
    assert f"{gt.ROW_LIMIT // 3600:02d}:00:00" == "08:00:00" and text.count("08:00:00") == 3
    assert "bash ~/slk-guided-tilt/launch/axon/guided-tilt-status.sh" in text
