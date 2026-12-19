"""The set-forecast launcher against a stand-in Slurm: what it refuses, the plan it prints with
TEST and REAL marked and what each test unlocks, the chain of jobs it submits, what a failed job
takes off the queue, a relaunch, and the status."""
# ruff: noqa: E501

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from slk import set_forecast as sf

REPO = Path(__file__).resolve().parents[1]
SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'
NEEDED = [str(p) for p in sf.needed()]  # the eleven sets' rows, the eagle's T1 rows, what is read of runs/tilt-forecast
LABELS = ["TEST 1", "TEST 2", "REAL 3a", "REAL 3b", "REAL 4"]


@pytest.fixture
def cluster(tmp_path):
    """A clone of this code with a stand-in Slurm, a stand-in virtualenv and the files the jobs read."""
    repo, fake = tmp_path / "repo", tmp_path / "fake"
    fake.mkdir()
    for part in ("slk", "launch", "configs"):
        shutil.copytree(REPO / part, repo / part, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / ".gitignore").write_text("runs\ndata\n.venv\n__pycache__\n")
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (repo / ".venv/bin/python").chmod(0o755)
    for name in NEEDED:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("{}")
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n"), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "HOME": str(tmp_path), "USER": "tester"}
    return repo, fake, env


def launch(repo, env, *args, extra=None):
    return subprocess.run(["bash", "launch/axon/set-forecast.sh", *args], cwd=repo, env={**env, **(extra or {})}, capture_output=True, text=True)


def calls(fake) -> list[dict]:
    """What the stand-in sbatch was asked: for each job its id, time limit, array, the jobs it
    waits on with afterok and with afterany, and whether a broken wait removes it."""
    out = []
    for n, line in enumerate((fake / "sbatch.log").read_text().splitlines()):
        dep = re.search(r"--dependency=(\S+)", line)
        waits = {"afterok": [], "afterany": []}
        for part in dep[1].split(",") if dep else []:
            how, *ids = part.split(":")
            waits[how] += [int(i) for i in ids]
        out.append({
            "id": 7000 + n, "line": line, "time": re.search(r"--time=(\S+)", line)[1], "array": (re.search(r"--array=(\S+)", line) or [None, None])[1],
            **waits, "kill": "--kill-on-invalid-dep=yes" in line, "cardless": "launch/axon/cardless.sbatch" in line,
        })
    return out


def removed(jobs: list[dict], failed: int) -> set[int]:
    """The jobs Slurm takes off the queue when one job fails: every job that waits on a failed
    or removed job with afterok and asked to be removed when its wait can never be met."""
    gone, grew = {failed}, True
    while grew:
        grew = False
        for j in jobs:
            if j["id"] not in gone and j["kill"] and any(d in gone for d in j["afterok"]):
                gone.add(j["id"])
                grew = True
    return gone - {failed}


def test_the_needed_files_are_the_briefs():
    """The eleven rows files, the eagle's T1 rows and what is read of runs/tilt-forecast; none a student's."""
    assert len(NEEDED) == 20 and sum("/filtered.jsonl" in p for p in NEEDED) == 12
    assert "data/qwen2.5-7b-instruct/owl/teacher-numbers/filtered.jsonl" in NEEDED and "data/qwen2.5-7b-instruct/owl/teacher-numbers-letters-4-64k/filtered.jsonl" in NEEDED
    for name in ("plan.json", "meanings/animal.npz", "select/eagle.json", "tilts/eagle.npz", "tilts-prompted/eagle.npz", "predictions-t1-A.json", "predictions-ledger.jsonl"):
        assert f"runs/tilt-forecast/{name}" in NEEDED, name
    assert not [p for p in NEEDED if "nu-fit" in p or "predictions-t1-B" in p or "/s1/" in p or "tilt-new" in p]


def test_the_plan_is_printed_and_nothing_is_submitted(cluster):
    repo, fake, env = cluster
    done = launch(repo, env, "--plan")
    said = done.stdout
    assert done.returncode == 0 and "NOT SUBMITTED: --plan (a launch now would go in)" in said, said + done.stderr
    assert not (fake / "sbatch.log").exists() and not (repo / "runs/set-forecast-jobs.txt").exists()
    plan = [x for x in said.splitlines() if x.startswith("  TEST") or x.startswith("  REAL")]
    assert [x.split(":")[0].strip() for x in plan] == LABELS
    # Each job is marked TEST or REAL, and each test says what it unlocks.
    assert re.search(r"TEST 1: .*unlocks TEST 2\s+01:00:00\s+nothing", plan[0]) and re.search(r"TEST 2: .*unlocks REAL 3a, 3b\s+02:00:00\s+afterok:J1$", plan[1])
    assert re.search(r"REAL 3a: the answers.*\s08:00:00\s+afterok:J1:J2$", plan[2]) and re.search(r"REAL 3b: .*eleven sets\s+08:00:00\s+afterok:J1:J2$", plan[3])
    assert re.search(r"REAL 4: THE FORECAST.*\s02:00:00\s+afterok:J3:J4$", plan[4])
    # With something to refuse, --plan still prints the plan and says what would be refused.
    (repo / NEEDED[3]).unlink()
    done = launch(repo, env, "--plan")
    assert done.returncode == 0 and "NOT SUBMITTED: --plan; and a launch now would be refused:" in done.stdout and NEEDED[3] in done.stdout
    assert len([x for x in done.stdout.splitlines() if x.startswith("  TEST") or x.startswith("  REAL")]) == 5
    assert not (fake / "sbatch.log").exists()


def test_the_launcher_refuses(cluster):
    repo, fake, env = cluster
    # An unknown argument, before anything else.
    for args in (["--go"], ["--plan", "later"], ["plan"]):
        done = launch(repo, env, *args)
        assert done.returncode == 2 and "NOT SUBMITTED: unknown argument" in done.stdout
    # An uncommitted change of the code.
    path = repo / "slk" / "set_forecast.py"
    kept = path.read_text()
    path.write_text(kept + "\n# a change\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "the code has 1 uncommitted change(s)" in done.stdout
    path.write_text(kept)
    # A list that is not the code's own.
    path = repo / "launch/axon/lists/set-forecast.txt"
    kept = path.read_text()
    path.write_text(kept.replace("set_forecast rows", "set_forecast answers"))
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=repo, check=True)
    done = launch(repo, env)
    assert done.returncode == 1 and "the list is not the code's own" in done.stdout
    path.write_text(kept)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "z"], cwd=repo, check=True)
    # SLK_SET or another partition in the environment, and a full home folder.
    assert "SLK_SET is set" in launch(repo, env, extra={"SLK_SET": "eval.backend=hf"}).stdout
    assert "another partition is set" in launch(repo, env, extra={"SBATCH_PARTITION": "burst"}).stdout
    assert "over -1" in launch(repo, env, extra={"QUOTA_GB": "-1"}).stdout
    # Every file the jobs read, missing in turn: each set's rows (letters set 4 among them), the eagle's, tilt-forecast's.
    for name in NEEDED:
        (repo / name).rename(repo / "kept.file")
        done = launch(repo, env)
        assert done.returncode == 1 and f"missing files: {name}" in done.stdout, name
        (repo / "kept.file").rename(repo / name)
    # A sbatch template missing.
    for name in ("cardless.sbatch", "array.sbatch"):
        (repo / "launch/axon" / name).rename(repo / "launch/axon/kept.sbatch")
        assert f"missing files: launch/axon/{name}" in launch(repo, env).stdout
        (repo / "launch/axon/kept.sbatch").rename(repo / "launch/axon" / name)
    # An earlier submission still queued.
    (repo / "runs/set-forecast-jobs.txt").write_text("TEST 1: x 6001\n")
    (fake / "squeue").write_text('#!/bin/sh\nfor a in "$@"; do [ "$a" = 6001 ] && echo "6001 PD"; done\nexit 0\n')
    assert "1 job(s) of an earlier submission still queued" in launch(repo, env).stdout
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    (repo / "runs/set-forecast-jobs.txt").unlink()
    assert not (fake / "sbatch.log").exists(), "nothing was submitted by any refused launch"
    # The slk the jobs would import is another folder's.
    other = repo.parent / "other"
    shutil.copytree(repo / "slk", other / "slk")
    (repo / ".venv/bin/python").write_text(f'#!/bin/sh\nPYTHONPATH={other} exec {sys.executable} "$@"\n')
    done = launch(repo, env)
    assert f"slk is loaded from {other}, not this folder" in done.stdout and not (fake / "sbatch.log").exists()


def test_one_launch_submits_the_chain_in_order(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0 and "submitted on commit" in done.stdout and "read it with: bash launch/axon/set-forecast-status.sh" in done.stdout, done.stdout + done.stderr
    jobs = calls(fake)
    assert len(jobs) == 5
    known, trial, answers, rows, forecast = jobs
    labels = (repo / "runs/set-forecast-jobs.txt").read_text().splitlines()
    assert [x.split(":")[0] for x in labels] == LABELS and [int(x.rsplit(" ", 1)[1]) for x in labels] == list(range(7000, 7005))
    assert [j["time"] for j in jobs] == ["01:00:00", "02:00:00", "08:00:00", "08:00:00", "02:00:00"], "the answers and rows jobs ask 8 hours, as owl-sets' rows jobs did on the same partition"
    # The tests come first; the card jobs are one task of the array each; the rest ask for no card.
    lines = (repo / "launch/axon/lists/set-forecast.txt").read_text().splitlines()
    assert lines[1:] == ["python -m slk.set_forecast known && python -m slk.set_forecast tokens", "python -m slk.set_forecast trial && python -m slk.set_forecast select",
                         "python -m slk.set_forecast answers", "python -m slk.set_forecast rows", "python -m slk.set_forecast forecast && python -m slk.set_forecast report"]
    for job, line, name in ((known, 2, "known"), (forecast, 6, "forecast")):
        assert job["cardless"] and job["line"].endswith(f"launch/axon/cardless.sbatch launch/axon/lists/set-forecast.txt {line}") and "--gres" not in job["line"]
        assert f"-o runs/logs/set-forecast-{name}-%j.out" in job["line"]
    assert [j["array"] for j in jobs] == [None, "3", "4", "5", None]
    for job in (trial, answers, rows):
        assert job["line"].endswith("launch/axon/array.sbatch launch/axon/lists/set-forecast.txt") and not job["cardless"]
    # Every sbatch file the launcher names is on this branch.
    for job in jobs:
        assert (REPO / re.search(r"(launch/axon/\S+\.sbatch)", job["line"])[1]).exists()
    # The chain: TESTs first; the two card jobs side by side, each afterok on both tests; the
    # forecast afterok on both card jobs; every dependent job removed when its wait cannot be met.
    assert known["afterok"] == [] and "--dependency" not in known["line"] and not known["kill"]
    assert trial["afterok"] == [7000] and answers["afterok"] == [7000, 7001] and rows["afterok"] == [7000, 7001] and forecast["afterok"] == [7002, 7003]
    assert all(j["kill"] for j in jobs[1:]) and not any(j["afterany"] for j in jobs)
    assert removed(jobs, 7000) == {7001, 7002, 7003, 7004} and removed(jobs, 7001) == {7002, 7003, 7004}
    assert removed(jobs, 7002) == {7004} and removed(jobs, 7003) == {7004} and removed(jobs, 7004) == set()
    assert "slk loaded from: " + str(repo) in done.stdout
    (fake / "sbatch.log").unlink()
    (fake / "count").unlink()
    launch(repo, env, extra={"NUMPY_GRES": "gpu:a40:1"})
    again = calls(fake)
    assert "--gres=gpu:a40:1" in again[0]["line"] and "--gres=gpu:a40:1" in again[4]["line"] and "--gres" not in again[1]["line"]


def test_a_relaunch_waits_for_the_earlier_one_and_then_goes_in_whole(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    first = (repo / "runs/set-forecast-jobs.txt").read_text()
    (fake / "squeue").write_text('#!/bin/sh\nfor a in "$@"; do [ "$a" = 7003 ] && echo "7003 PD"; done\nexit 0\n')
    done = launch(repo, env)
    assert done.returncode == 1 and "1 job(s) of an earlier submission still queued" in done.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 5 and (repo / "runs/set-forecast-jobs.txt").read_text() == first
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    done = launch(repo, env)
    assert done.returncode == 0 and len((fake / "sbatch.log").read_text().splitlines()) == 10
    aside = sorted((repo / "runs").glob("set-forecast-jobs-*.txt"))
    assert len(aside) == 1 and aside[0].read_text() == first and f"the ids of the earlier launch are kept in runs/{aside[0].name}" in done.stdout
    assert [int(x.rsplit(" ", 1)[1]) for x in (repo / "runs/set-forecast-jobs.txt").read_text().splitlines()] == list(range(7005, 7010))


def test_a_sbatch_that_gives_no_id_stops_the_launch_and_says_how_to_take_back(cluster):
    repo, fake, env = cluster
    (fake / "sbatch").write_text('#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\n[ "$count" -ge 3 ] && { echo "sbatch: error: QOS limit"; exit 1; }\necho $((7000 + count - 1))\n')
    done = launch(repo, env)
    assert done.returncode == 1 and "STOPPED: sbatch gave no job id for 'REAL 3a:" in done.stdout and "to take back what was submitted: scancel 7000 7001" in done.stdout


def test_the_status_reads_only_this_launchs_own_logs(cluster):
    repo, fake, env = cluster
    status = lambda *a: subprocess.run(["bash", "launch/axon/set-forecast-status.sh", *a], cwd=repo, env=env, capture_output=True, text=True)  # noqa: E731
    assert "nothing of set-forecast has been submitted" in status().stdout
    assert status("--all").returncode == 2
    assert launch(repo, env).returncode == 0
    logs = repo / "runs/logs"
    (logs / "slurm-7001_3.out").write_text("stage trial\n(a) the eagle's T1 rows through the rule: largest gap 0.002\nSTOP: the owl's line : it does not raise its own answer word\n")
    (logs / "set-forecast-forecast-7004.out").write_text("THE FORECAST is written once: runs/set-forecast/forecast.json\nset-forecast: the owl on 11 sets\nEND of the set-forecast report\n")
    (logs / "forecast-new-score-6612345.out").write_text("STOP: a line of the new traits' score that must not be shown\n")
    (logs / "slurm-6999_3.out").write_text("STOP: another launch's stop\n")
    (repo / "runs/set-forecast/rows").mkdir(parents=True)
    (repo / "runs/set-forecast/forecast.json").write_text("{}")
    (repo / "runs/set-forecast/rows/digits.npz").write_text("")
    (repo / "runs/set-forecast/rows/digits.json").write_text("{}")
    (repo / "runs/set-forecast/rows/letters_1.npz").write_text("")  # its .json not yet written: not read whole
    (repo / "runs/set-forecast/rows/tmp-123-letters_2.npz").write_text("")  # ml.save's half-written file
    (repo / "runs/set-forecast/answers").mkdir()
    for name in ("qwen-plain.npz", "word-owl.npz", "tmp-9-word-hawk.npz"):
        (repo / "runs/set-forecast/answers" / name).write_text("")
    done = status()
    said = done.stdout
    assert done.returncode == 0, done.stderr
    assert "TEST 1: known answers" in said and "7000" in said and "1 COMPLETED" in said
    assert "[slurm-7001_3.out] (a) the eagle's T1 rows" in said and "[slurm-7001_3.out] STOP: the owl's line" in said
    assert "[set-forecast-forecast-7004.out] THE FORECAST is written once" in said
    assert "must not be shown" not in said and "another launch's stop" not in said and "waiting for good" not in said
    assert "== the forecast and the report (runs/logs/set-forecast-forecast-7004.out)" in said and "END of the set-forecast report" in said
    assert "THE FORECAST: written" in said and "rows read: 1 of 11 sets" in said and "answers: not yet" in said and "the models whose answers are read so far: 2\n" in said
    (fake / "squeue").write_text('#!/bin/sh\ncase "$*" in *"%i %r"*) echo "7002_4 DependencyNeverSatisfied"; echo "9999_[1-5] DependencyNeverSatisfied"; echo "7001_3 Priority";; esac\nexit 0\n')
    held = status().stdout
    assert "waiting for good because a job before them failed: 7002\n" in held and "to clear them: scancel 7002\n" in held and "9999" not in held
    text = (repo / "launch/axon/set-forecast-status.sh").read_text()
    assert "python" not in text.split("set -uo pipefail")[1], "the status runs no Python"
