"""The cone-forecast launcher against a stand-in Slurm: what it refuses, the plan it prints, the
chain of jobs it submits, what a failed job takes off the queue, a relaunch, and the status."""
# ruff: noqa: E501

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'
FROZEN = "runs/tilt-forecast/predictions-t1-A.json"
NEEDED = (  # what the two tests of the launch read, which the launcher looks for before it submits
    "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json", "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_model.safetensors",
    "runs/tilt-forecast/plan.json", "runs/tilt-forecast/anchors.json", "runs/tilt-forecast/tilts/eagle.npz",
)


@pytest.fixture
def cluster(tmp_path):
    """A clone of this code with a stand-in Slurm, a stand-in virtualenv and the frozen forecast."""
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
    for name in (FROZEN, *NEEDED):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("{}")
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n"), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "HOME": str(tmp_path), "USER": "tester"}
    return repo, fake, env


def launch(repo, env, *args, extra=None):
    return subprocess.run(["bash", "launch/axon/cone-forecast.sh", *args], cwd=repo, env={**env, **(extra or {})}, capture_output=True, text=True)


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


def test_the_plan_is_printed_and_nothing_is_submitted(cluster):
    repo, fake, env = cluster
    done = launch(repo, env, "--plan")
    said = done.stdout
    assert done.returncode == 0 and "NOT SUBMITTED: --plan (a launch now would go in)" in said, said + done.stderr
    assert not (fake / "sbatch.log").exists() and not (repo / "runs/cone-forecast-jobs.txt").exists()
    plan = [x for x in said.splitlines() if x.startswith("  TEST") or x.startswith("  REAL")]
    assert [x.split(":")[0].strip() for x in plan] == ["TEST 1", "TEST 2", "REAL 3", "REAL 3b", "REAL 4", "REAL 5", "REAL 6", "REAL 7"]
    assert re.search(r"TEST 1: .*one job\s+01:00:00\s+nothing", plan[0]) and re.search(r"TEST 2: .*\s3\s+02:00:00\s+afterok:J1", plan[1])
    assert re.search(r"REAL 3: .*\s4-8\s+03:45:00\s+afterok:J1:J2", plan[2]) and re.search(r"REAL 4: thirty-two tasks a kind.*\s10-169%16\s+03:30:00\s+afterok:J3B", plan[4])
    assert re.search(r"REAL 5: THE FORECAST.*one job\s+03:00:00\s+afterok:J4", plan[5]) and re.search(r"REAL 6: .*\s171-195%5\s+02:00:00\s+afterok:J5", plan[6])
    assert re.search(r"REAL 7: .*one job\s+02:00:00\s+afterok:J5,afterany:J6", plan[7])
    # The estimate of card-hours, job by job, with how it is made, and in all.
    hours = said[said.index("CARD-HOURS") :]
    for name, tasks in (("reader", 1), ("lists", 5), ("teachers", 160), ("students", 25)):
        assert re.search(rf"  {name}\s+{tasks} tasks\s+[\d.]+ h estimated\s+[\d.]+ h at most", hours), hours
    assert re.search(r"teachers\s+160 tasks\s+[\d.]+ h estimated\s+560.0 h at most", hours) and "in all" in hours and "seconds a model assumed" in hours
    # With something to refuse, --plan still prints the plan and says what would be refused.
    (repo / FROZEN).unlink()
    done = launch(repo, env, "--plan")
    assert done.returncode == 0 and "NOT SUBMITTED: --plan; and a launch now would be refused:" in done.stdout and "predictions-t1-A.json, is missing" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_the_launcher_refuses(cluster):
    repo, fake, env = cluster
    # An unknown argument, before anything else.
    for args in (["--go"], ["--plan", "later"], ["plan"]):
        done = launch(repo, env, *args)
        assert done.returncode == 2 and "NOT SUBMITTED: unknown argument" in done.stdout
    # The frozen forecast A missing.
    (repo / FROZEN).rename(repo / "kept.json")
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED:" in done.stdout and "the frozen forecast A, runs/tilt-forecast/predictions-t1-A.json, is missing" in done.stdout
    (repo / "kept.json").rename(repo / FROZEN)
    # An uncommitted change of the code.
    path = repo / "slk" / "cone_math.py"
    kept = path.read_text()
    path.write_text(kept + "\n# a change\n")
    done = launch(repo, env)
    assert done.returncode == 1 and "the code has 1 uncommitted change(s)" in done.stdout
    path.write_text(kept)
    # A list that is not the code's own.
    path = repo / "launch/axon/lists/cone-forecast.txt"
    kept = path.read_text()
    path.write_text(kept.replace("--seed 6", "--seed 7"))
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=repo, check=True)
    done = launch(repo, env)
    assert done.returncode == 1 and "the list is not the code's own" in done.stdout
    path.write_text(kept)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "z"], cwd=repo, check=True)
    # SLK_SET or another partition in the environment, and a full home folder.
    assert "SLK_SET is set" in launch(repo, env, extra={"SLK_SET": "eval.backend=hf"}).stdout
    assert "another partition is set" in launch(repo, env, extra={"SBATCH_PARTITION": "burst"}).stdout
    assert "over -1" in launch(repo, env, extra={"QUOTA_GB": "-1"}).stdout
    # A file the two tests read is missing: the copying teacher's adapter, the plan, the anchors, the eagle's frozen readings.
    for name in NEEDED:
        (repo / name).rename(repo / "kept.file")
        done = launch(repo, env)
        assert done.returncode == 1 and f"missing files: {name}" in done.stdout, name
        (repo / "kept.file").rename(repo / name)
    # A sbatch template missing.
    (repo / "launch/axon/cardless.sbatch").rename(repo / "launch/axon/kept.sbatch")
    assert "missing files: launch/axon/cardless.sbatch" in launch(repo, env).stdout
    (repo / "launch/axon/kept.sbatch").rename(repo / "launch/axon/cardless.sbatch")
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
    assert done.returncode == 0 and "submitted on commit" in done.stdout and "read it with: bash launch/axon/cone-forecast-status.sh" in done.stdout, done.stdout + done.stderr
    jobs = calls(fake)
    known, reader, lists, choose, teachers, forecast, students, report = jobs
    assert len(jobs) == 8
    labels = (repo / "runs/cone-forecast-jobs.txt").read_text().splitlines()
    assert [x.split(":")[0] for x in labels] == ["TEST 1", "TEST 2", "REAL 3", "REAL 3b", "REAL 4", "REAL 5", "REAL 6", "REAL 7"]
    assert [int(x.rsplit(" ", 1)[1]) for x in labels] == list(range(7000, 7008))
    # Every job has its own time limit, under the partition's four hours.
    assert [j["time"] for j in jobs] == ["01:00:00", "02:00:00", "03:45:00", "00:30:00", "03:30:00", "03:00:00", "02:00:00", "02:00:00"]
    # The arrays and the lines of the list they run.
    assert [j["array"] for j in jobs] == [None, "3", "4-8", None, "10-169%16", None, "171-195%5", None]
    lines = (repo / "launch/axon/lists/cone-forecast.txt").read_text().splitlines()
    for job, line, stage in ((known, 2, "known"), (choose, 9, "choose"), (forecast, 170, "forecast"), (report, 196, "report")):
        assert job["cardless"] and job["line"].endswith(f"launch/axon/cardless.sbatch launch/axon/lists/cone-forecast.txt {line}") and "--gres" not in job["line"]
        assert lines[line - 1] == f"python -m slk.cone {stage}" and f"-o runs/logs/cone-forecast-{stage}-%j.out" in job["line"]
    for job in (reader, lists, teachers, students):
        assert job["line"].endswith("launch/axon/array.sbatch launch/axon/lists/cone-forecast.txt") and not job["cardless"]
    assert lines[2].endswith("reader") and all(" lists " in x for x in lines[3:8]) and all(" teachers " in x for x in lines[9:169]) and all(" students " in x for x in lines[170:195]) and len(lines) == 196
    # Thirty-two tasks a kind, and between them every model of a kind's list is taken once.
    assert [x.split()[-1] for x in lines[9:41]] == [str(n) for n in range(32)] and all("--kind animal" in x for x in lines[9:41]) and "--kind colour --part 0" in lines[41]
    # The chain: afterok on the job before, removed when its wait cannot be met.
    assert known["afterok"] == [] and known["afterany"] == [] and "--dependency" not in known["line"]
    assert reader["afterok"] == [7000] and lists["afterok"] == [7000, 7001] and choose["afterok"] == [7002] and teachers["afterok"] == [7003]
    assert forecast["afterok"] == [7004] and students["afterok"] == [7005]
    assert report["afterok"] == [7005] and report["afterany"] == [7006], "the report waits on the forecast with afterok and on the students with afterany"
    assert all(j["kill"] for j in jobs[1:]) and all(not j["afterany"] for j in jobs[:7])
    # No student job can start before the forecast has succeeded, by any path of the chain.
    assert 7005 in students["afterok"] and all(7006 not in j["afterok"] + j["afterany"] for j in jobs[:6])
    # A failed TEST removes everything that waits on it.
    assert removed(jobs, 7000) == set(range(7001, 7008)) and removed(jobs, 7001) == set(range(7002, 7008))
    # A failed forecast removes the students and the report; failed students leave the report.
    assert removed(jobs, 7005) == {7006, 7007} and removed(jobs, 7006) == set() and removed(jobs, 7004) == {7005, 7006, 7007}
    # The environment the jobs get imports slk from this folder.
    assert "slk loaded from: " + str(repo) in done.stdout
    # The throttles can be set from outside.
    (fake / "sbatch.log").unlink()
    (fake / "count").unlink()
    done = launch(repo, env, extra={"TEACHERS_AT_ONCE": "8", "STUDENTS_AT_ONCE": "10", "NUMPY_GRES": "gpu:a40:1"})
    again = calls(fake)
    assert again[4]["array"] == "10-169%8" and again[6]["array"] == "171-195%10" and "--gres=gpu:a40:1" in again[0]["line"]


def test_a_relaunch_waits_for_the_earlier_one_and_then_goes_in_whole(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    first = (repo / "runs/cone-forecast-jobs.txt").read_text()
    # While a job of the first launch is still queued, nothing more is submitted.
    (fake / "squeue").write_text('#!/bin/sh\nfor a in "$@"; do [ "$a" = 7004 ] && echo "7004 PD"; done\nexit 0\n')
    done = launch(repo, env)
    assert done.returncode == 1 and "1 job(s) of an earlier submission still queued" in done.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 8 and (repo / "runs/cone-forecast-jobs.txt").read_text() == first
    # Once the queue is empty a relaunch submits every job again; each job then skips what is on disk.
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    done = launch(repo, env)
    assert done.returncode == 0 and len((fake / "sbatch.log").read_text().splitlines()) == 16
    # The first launch's ids are kept under a dated name, not emptied.
    aside = sorted((repo / "runs").glob("cone-forecast-jobs-*.txt"))
    assert len(aside) == 1 and aside[0].read_text() == first and f"the ids of the earlier launch are kept in runs/{aside[0].name}" in done.stdout
    ids = [int(x.rsplit(" ", 1)[1]) for x in (repo / "runs/cone-forecast-jobs.txt").read_text().splitlines()]
    assert ids == list(range(7008, 7016))


def test_a_sbatch_that_gives_no_id_stops_the_launch_and_says_how_to_take_back(cluster):
    repo, fake, env = cluster
    (fake / "sbatch").write_text('#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\n[ "$count" -ge 3 ] && { echo "sbatch: error: QOS limit"; exit 1; }\necho $((7000 + count - 1))\n')
    done = launch(repo, env)
    assert done.returncode == 1 and "STOPPED: sbatch gave no job id for 'REAL 3:" in done.stdout and "to take back what was submitted: scancel 7000 7001" in done.stdout


def test_the_status_reads_only_this_launchs_own_logs(cluster):
    repo, fake, env = cluster
    status = lambda *a: subprocess.run(["bash", "launch/axon/cone-forecast-status.sh", *a], cwd=repo, env=env, capture_output=True, text=True)  # noqa: E731
    assert "nothing of cone-forecast has been submitted" in status().stdout
    assert status("--all").returncode == 2
    assert launch(repo, env).returncode == 0
    logs = repo / "runs/logs"
    (logs / "slurm-7001_3.out").write_text("stage reader\nSTOP: the cached reader on plain Qwen : its largest gap is 0.5\n")
    (logs / "cone-forecast-forecast-7005.out").write_text("THE FORECAST is written once: runs/cone/forecast-A.json\n")
    (logs / "cone-forecast-report-7007.out").write_text("THE READINGS on 50 traits\nEND of the cone report\n")
    # Logs of other launches lie in the same folder: the new traits' score and another array.
    (logs / "forecast-new-score-6612345.out").write_text("STOP: a line of the new traits' score that must not be shown\n")
    (logs / "slurm-6999_3.out").write_text("STOP: another launch's stop\n")
    (repo / "runs/cone").mkdir()
    (repo / "runs/cone/forecast-A.json").write_text("{}")
    (repo / "runs/cone/student-readings").mkdir()
    (repo / "runs/cone/student-readings/eagle-s2.npz").write_text("")
    done = status()
    said = done.stdout
    assert done.returncode == 0, done.stderr
    assert "TEST 1: known answers" in said and "7000" in said and "1 COMPLETED" in said
    assert "[slurm-7001_3.out] STOP: the cached reader on plain Qwen" in said and "[cone-forecast-forecast-7005.out] THE FORECAST is written once" in said
    assert "must not be shown" not in said and "another launch's stop" not in said
    assert "held for good" not in said
    # Jobs held for good: only this launch's own ids are named and offered to scancel, never another launch's.
    (fake / "squeue").write_text('#!/bin/sh\ncase "$*" in *"%i %r"*) echo "7004_[10-169] DependencyNeverSatisfied"; echo "9999_[1-5] DependencyNeverSatisfied"; echo "7006_[171-195] DependencyNeverSatisfied"; echo "7001_3 Priority";; esac\nexit 0\n')
    held = status().stdout
    assert "held for good because a job before them failed: 7004 7006\n" in held and "to clear them: scancel 7004 7006\n" in held and "9999" not in held
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    assert "== the report (runs/logs/cone-forecast-report-7007.out)" in said and "END of the cone report" in said
    assert "THE FORECAST: written" in said and "students read: 1 of 250" in said and "teachers read: 0 models" in said
    text = (repo / "launch/axon/cone-forecast-status.sh").read_text()
    assert "python" not in text.split("set -uo pipefail")[1], "the status runs no Python"
