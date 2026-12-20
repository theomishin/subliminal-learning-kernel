"""The one launcher (launch/axon/launch.sh) against a stand-in Slurm and a planted job list whose
right answers are written out below: which jobs it submits, in which order, on which lines of the
list, what each waits on, what a failed job takes off the queue, what it refuses, and a relaunch.
The last test holds every experiment's list that is written for this launcher to the same rules.

Nothing here imports slk or loads a model, so the whole file runs in seconds."""
# ruff: noqa: E501

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\nif [ "$count" = "${FAKE_FAIL_AT:-0}" ]; then echo "sbatch: error: no such partition"; exit 1; fi\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'

# The planted list. Its line numbers are the known answers of every test below.
PLANTED = """\
# a planted experiment: every command only writes its own name
#> TEST known card=no time=00:30:00
echo known >> ran.txt
#> TEST trial card=yes time=01:00:00
echo trial-a >> ran.txt
echo trial-b >> ran.txt
#> REAL rows card=yes time=08:00:00 at-once=4
echo rows-a >> ran.txt
# a comment between two commands
echo rows-b >> ran.txt
echo rows-c >> ran.txt
#> REAL students card=yes time=04:00:00 after=rows
echo students >> ran.txt
#> NEEDS data/x/filtered.jsonl
#> REAL report card=no time=00:20:00 after-any=students
echo report >> ran.txt
echo table >> ran.txt
"""
# id, label, the list's lines it runs, time, afterok, afterany, no card
ANSWERS = [
    (7000, "TEST known", [3], "00:30:00", [], [], True),
    (7001, "TEST trial", [5, 6], "01:00:00", [7000], [], False),
    (7002, "REAL rows", [8, 10, 11], "08:00:00", [7000, 7001], [], False),
    (7003, "REAL students", [13], "04:00:00", [7000, 7001, 7002], [], False),
    (7004, "REAL report (line 16)", [16], "00:20:00", [7000, 7001], [7003], True),
    (7005, "REAL report (line 17)", [17], "00:20:00", [7000, 7001], [7003], True),
]


@pytest.fixture
def cluster(tmp_path):
    """A committed copy of the launch folder with a stand-in Slurm, a stand-in virtualenv, a
    stand-in slk and the planted list under the name `planted`, its needed file in place."""
    repo, fake = tmp_path / "repo", tmp_path / "fake"
    fake.mkdir()
    shutil.copytree(REPO / "launch", repo / "launch")
    (repo / "slk").mkdir()
    (repo / "slk/__init__.py").write_text("")
    (repo / "launch/axon/lists/planted.txt").write_text(PLANTED)
    (repo / ".gitignore").write_text("runs\ndata\n.venv\n__pycache__\nran.txt\n")
    commit(repo, "x")
    (repo / ".venv/bin").mkdir(parents=True)
    (repo / ".venv/bin/python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (repo / ".venv/bin/python").chmod(0o755)
    (repo / ".venv/bin/activate").write_text("")
    (repo / "data/x").mkdir(parents=True)
    (repo / "data/x/filtered.jsonl").write_text("{}")
    for name, text in (
        ("sbatch", SBATCH),
        ("squeue", "#!/bin/sh\nexit 0\n"),
        ("sacct", "#!/bin/sh\necho COMPLETED\n"),
    ):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {
        "PATH": f"{fake}:/usr/bin:/bin",
        "FAKE": str(fake),
        "HOME": str(tmp_path),
        "USER": "tester",
    }
    return repo, fake, env


def commit(repo, message):
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        # --allow-empty: the fixture copies launch/ with the experiments' committed lists in it,
        # so relisting one of them as it stands changes nothing.
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", message],
        cwd=repo,
        check=True,
    )


def launch(repo, env, *args, extra=None):
    return subprocess.run(
        ["bash", "launch/axon/launch.sh", *args],
        cwd=repo,
        env={**env, **(extra or {})},
        capture_output=True,
        text=True,
    )


def relist(repo, text, name="planted"):
    (repo / f"launch/axon/lists/{name}.txt").write_text(text)
    commit(repo, "list")


def lines_of(array: str) -> list[int]:
    """4-6,9%2 -> [4, 5, 6, 9]"""
    out = []
    for part in array.split("%")[0].split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def calls(fake) -> list[dict]:
    """What the stand-in sbatch was asked: for each job its id, time limit, the list's lines it
    runs, the jobs it waits on with afterok and with afterany, and whether a broken wait removes it."""
    out = []
    log = fake / "sbatch.log"
    for n, line in enumerate(log.read_text().splitlines() if log.exists() else []):
        dep = re.search(r"--dependency=(\S+)", line)
        waits = {"afterok": [], "afterany": []}
        for part in dep[1].split(",") if dep else []:
            how, *ids = part.split(":")
            waits[how] += [int(i) for i in ids]
        array = re.search(r"--array=(\S+)", line)
        cardless = re.search(r"launch/axon/cardless\.sbatch (\S+) (\d+)$", line)
        out.append(
            {
                "id": 7000 + n,
                "line": line,
                "time": re.search(r"--time=(\S+)", line)[1],
                "array": array[1] if array else None,
                "lines": lines_of(array[1]) if array else [int(cardless[2])],
                **waits,
                "kill": "--kill-on-invalid-dep=yes" in line,
                "cardless": bool(cardless),
                "list": cardless[1]
                if cardless
                else re.search(r"launch/axon/array\.sbatch (\S+)$", line)[1],
            }
        )
    return out


def removed(jobs: list[dict], failed: int) -> set[int]:
    """The jobs Slurm takes off the queue when one job fails: every job that waits with afterok
    on a failed or removed job and asked to be removed when its wait can never be met."""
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
    r = launch(repo, env, "planted", "--plan")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "NOT SUBMITTED: --plan (a launch now would go in)" in r.stdout
    plan = [ln for ln in r.stdout.splitlines() if ln.startswith("  ")]
    assert [ln.split("  ")[1].strip() for ln in plan] == [a[1] for a in ANSWERS]
    assert plan[0].split()[-1] == "nothing"
    assert plan[1].split()[-1] == "afterok:known"
    assert plan[2].split()[-1] == "afterok:known:trial"
    assert plan[3].split()[-1] == "afterok:known:trial:rows"
    assert plan[4].split()[-1] == plan[5].split()[-1] == "afterok:known:trial,afterany:students"
    assert not (fake / "sbatch.log").exists() and not (repo / "runs").exists()


def test_the_jobs_their_lines_and_their_waits_are_the_planted_answers(cluster):
    repo, fake, env = cluster
    r = launch(repo, env, "planted")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = calls(fake)
    assert len(jobs) == len(ANSWERS)
    for job, (jid, label, lines, time, ok, anyway, cardless) in zip(jobs, ANSWERS, strict=True):
        assert (
            job["id"],
            job["lines"],
            job["time"],
            job["afterok"],
            job["afterany"],
            job["cardless"],
        ) == (jid, lines, time, ok, anyway, cardless), label
        assert job["list"] == "launch/axon/lists/planted.txt"
        assert job["kill"] == bool(ok or anyway), label
        assert "--parsable" in job["line"]
    assert (
        jobs[2]["array"] == "8,10-11%4" and jobs[1]["array"] == "5-6" and jobs[3]["array"] == "13"
    )
    assert "-o runs/logs/planted-known-%j.out" in jobs[0]["line"]
    # the ids file is what grizzly reads: one line a job, ending in its id
    assert (repo / "runs/planted-jobs.txt").read_text().splitlines() == [
        f"{a[1]} {a[0]}" for a in ANSWERS
    ]
    assert "read it with: bash ~/slk-grizzly/launch/axon/grizzly.sh" in r.stdout


def test_every_task_number_is_a_command_of_its_own_group(cluster):
    """array.sbatch runs line N of the list for task N and cardless.sbatch the line it is handed,
    so every number submitted must be a command, and the command of the right group. The two job
    files are run here as Slurm would run them, and each must run exactly its own lines."""
    repo, fake, env = cluster
    assert launch(repo, env, "planted").returncode == 0
    text = PLANTED.splitlines()
    wrote = {
        3: "known",
        5: "trial-a",
        6: "trial-b",
        8: "rows-a",
        10: "rows-b",
        11: "rows-c",
        13: "students",
        16: "report",
        17: "table",
    }
    ran = []
    for job in calls(fake):
        for n in job["lines"]:
            assert text[n - 1] == f"echo {wrote[n]} >> ran.txt"
            if job["cardless"]:
                cmd, extra = ["bash", "launch/axon/cardless.sbatch", job["list"], str(n)], {}
            else:
                cmd, extra = (
                    ["bash", "launch/axon/array.sbatch", job["list"]],
                    {"SLURM_ARRAY_TASK_ID": str(n)},
                )
            done = subprocess.run(
                cmd,
                cwd=repo,
                env={**env, "SLURM_SUBMIT_DIR": str(repo), **extra},
                capture_output=True,
                text=True,
            )
            assert done.returncode == 0, done.stdout + done.stderr
            ran.append(wrote[n])
    assert (repo / "ran.txt").read_text().split() == ran == list(wrote.values())


def test_a_failed_test_takes_every_real_job_off_the_queue(cluster):
    repo, fake, env = cluster
    assert launch(repo, env, "planted").returncode == 0
    jobs = calls(fake)
    assert removed(jobs, 7000) == {
        7001,
        7002,
        7003,
        7004,
        7005,
    }  # the first test fails: nothing runs
    assert removed(jobs, 7001) == {7002, 7003, 7004, 7005}  # the trial fails: no real job runs
    assert removed(jobs, 7002) == {
        7003
    }  # the rows fail: no students; the report waits only for them to end
    assert removed(jobs, 7003) == set()


def test_a_test_with_its_own_wait_and_a_job_named_twice(cluster):
    repo, fake, env = cluster
    relist(
        repo,
        "#> TEST a card=no time=00:10:00\necho a\n#> TEST b card=no time=00:10:00\necho b\n#> TEST c card=no time=00:10:00 after=a\necho c\n#> REAL d card=yes time=00:10:00 after=b,a after-any=c,c\necho d\n",
    )
    r = launch(repo, env, "planted")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = calls(fake)
    assert [j["afterok"] for j in jobs] == [
        [],
        [7000],
        [7000],
        [7000, 7001, 7002],
    ]  # c waits on a alone; d names each test once
    assert jobs[3]["afterany"] == [7002]


@pytest.mark.parametrize(
    "old, new, says",
    [
        (" time=00:30:00", "", "group known: time=HH:MM:SS is needed"),
        ("card=no time=00:30:00", "time=00:30:00", "group known: card=yes or card=no is needed"),
        ("card=no time=00:30:00", "card=maybe time=00:30:00", "line 2: card is yes or no"),
        ("time=00:30:00", "time=30m", "line 2: time is HH:MM:SS or D-HH:MM:SS"),
        (
            "time=00:30:00",
            "time=00:30:00 mem=64G",
            'line 2: "mem" is not one of card, time, at-once, after, after-any',
        ),
        (
            "time=00:30:00",
            "time=00:30:00 at-once=2",
            "group known: at-once goes with card=yes only",
        ),
        ("at-once=4", "at-once=0", "line 7: at-once is a whole number above 0"),
        ("after=rows", "after=report", "group students: after=report names no group above it"),
        (
            "after-any=students",
            "after-any=student",
            "group report: after-any=student names no group above it",
        ),
        ("#> REAL rows", "#> REAL trial", "line 7: the name trial is used twice"),
        (
            "#> TEST known",
            "#> TEST Known",
            "line 2: the group needs a name of small letters, digits and dashes",
        ),
        ("#> TEST known", "#>TEST known", 'line 2: write "#> " with a space after it'),
        ("#> TEST known", "#> CHECK known", 'line 2: a "#> " line starts with TEST, REAL or NEEDS'),
        (
            "# a planted experiment",
            "echo early",
            'line 1: a command above the first "#> TEST" or "#> REAL" line',
        ),
        ("echo students >> ran.txt\n", "", "group students: no command under it"),
        (
            "#> NEEDS data/x/filtered.jsonl",
            "#> NEEDS two words",
            "line 14: NEEDS takes one path with no spaces",
        ),
        ("#> TEST known", "#> REAL known", "group known: a REAL group needs a TEST group above it"),
        ("#> REAL report", "#> TEST report", "group report: a TEST group below a REAL group"),
        ("#> REAL rows", " #> REAL rows", 'line 7: a "#> " line starts at the first column'),
        (
            "card=no time=00:30:00",
            "card=yes card=no time=00:30:00",
            'line 2: "card" is given twice',
        ),
        ("time=00:30:00", "time=00:00:00", "line 2: a time of zero is no limit to Slurm"),
    ],
)
def test_a_list_that_breaks_a_rule_is_refused_whole(cluster, old, new, says):
    repo, fake, env = cluster
    assert old in PLANTED
    relist(repo, PLANTED.replace(old, new, 1))
    for args in (["planted"], ["planted", "--plan"]):
        r = launch(repo, env, *args)
        assert r.returncode == 2, r.stdout + r.stderr
        assert (
            "NOT SUBMITTED: launch/axon/lists/planted.txt breaks the list's rules:" in r.stdout
            and says in r.stdout
        ), r.stdout
    assert not (fake / "sbatch.log").exists()


def test_a_list_with_no_group_is_refused(cluster):
    repo, fake, env = cluster
    relist(repo, "# only a comment\n")
    r = launch(repo, env, "planted")
    assert r.returncode == 2 and 'the list has no "#> TEST" or "#> REAL" line' in r.stdout
    assert not (fake / "sbatch.log").exists()


def test_a_list_with_no_test_is_refused(cluster):
    repo, fake, env = cluster
    relist(
        repo, "#> REAL a card=no time=00:10:00\necho a\n#> REAL b card=yes time=00:10:00\necho b\n"
    )
    for args in (["planted"], ["planted", "--plan"]):
        r = launch(repo, env, *args)
        assert (
            r.returncode == 2 and "group a: a REAL group needs a TEST group above it" in r.stdout
        ), r.stdout
    assert not (fake / "sbatch.log").exists()


def test_an_awk_that_fails_submits_nothing(cluster):
    """Were the list's reader to fail on the cluster's own awk, nothing may go in and the ids of
    an earlier launch must stay where they are."""
    repo, fake, env = cluster
    assert launch(repo, env, "planted").returncode == 0
    first = (repo / "runs/planted-jobs.txt").read_text()
    (fake / "awk").write_text("#!/bin/sh\necho 'awk: syntax error' >&2\nexit 2\n")
    (fake / "awk").chmod(0o755)
    r = launch(repo, env, "planted")
    assert (
        r.returncode == 2
        and "NOT SUBMITTED: awk could not read launch/axon/lists/planted.txt" in r.stdout
    ), r.stdout
    assert len(calls(fake)) == 6 and (repo / "runs/planted-jobs.txt").read_text() == first
    assert not list((repo / "runs").glob("planted-jobs-*.txt"))


def test_an_sbatch_that_reads_its_input_still_gets_every_job(cluster):
    repo, fake, env = cluster
    (fake / "sbatch").write_text(SBATCH.replace("\n", "\ncat > /dev/null\n", 1))
    r = launch(repo, env, "planted")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [j["lines"] for j in calls(fake)] == [a[2] for a in ANSWERS]


def test_a_card_job_on_a_line_slurm_would_not_take_is_refused_before_anything_goes_in(cluster):
    repo, fake, env = cluster
    r = launch(repo, env, "planted", extra={"ARRAY_MAX": "10"})
    assert (
        r.returncode == 2
        and "a card job's line is above 10" in r.stdout
        and "rows (line 11) students (line 13)" in r.stdout
    ), r.stdout
    assert not (fake / "sbatch.log").exists()
    assert launch(repo, env, "planted", extra={"ARRAY_MAX": "13"}).returncode == 0


def test_what_the_launcher_refuses(cluster):
    repo, fake, env = cluster
    for args, says in (
        ([], "no experiment named"),
        (["planted", "--now"], "unknown argument --now"),
        (["planted", "other"], "two names given"),
        (["Planted"], "is not small letters, digits and dashes"),
        (["absent"], "there is no list launch/axon/lists/absent.txt"),
    ):
        r = launch(repo, env, *args)
        assert r.returncode == 2 and "NOT SUBMITTED" in r.stdout and says in r.stdout, r.stdout
    for extra, says in (
        ({"SLK_SET": "strategy.backend=peft"}, "SLK_SET is set"),
        ({"SBATCH_PARTITION": "burst"}, "another partition is set in the environment"),
        ({"QUOTA_GB": "-1"}, "the home folder holds"),
        ({"PYTHONPATH": "/elsewhere"}, None),
    ):
        r = launch(repo, env, "planted", extra=extra)
        if says is None:  # a path set outside does not change where slk is loaded from
            assert r.returncode == 0, r.stdout
            (fake / "sbatch.log").unlink()
            (fake / "count").unlink()
            shutil.rmtree(repo / "runs")
            continue
        assert r.returncode == 1 and "NOT SUBMITTED" in r.stdout and says in r.stdout, r.stdout
    # a needed file that is not there
    (repo / "data/x/filtered.jsonl").unlink()
    r = launch(repo, env, "planted")
    assert r.returncode == 1 and "missing files: data/x/filtered.jsonl" in r.stdout
    plan = launch(repo, env, "planted", "--plan")
    assert (
        plan.returncode == 0
        and "a launch now would be refused" in plan.stdout
        and "missing files: data/x/filtered.jsonl" in plan.stdout
    )
    (repo / "data/x/filtered.jsonl").write_text("{}")
    # an uncommitted change to the code, and a list that was never committed
    (repo / "launch/axon/array.sbatch").write_text(
        (repo / "launch/axon/array.sbatch").read_text() + "\n# changed\n"
    )
    r = launch(repo, env, "planted")
    assert r.returncode == 1 and "the code has 1 uncommitted change(s)" in r.stdout
    subprocess.run(
        ["git", "checkout", "-q", "--", "launch/axon/array.sbatch"], cwd=repo, check=True
    )
    (repo / "launch/axon/lists/loose.txt").write_text(PLANTED)
    r = launch(repo, env, "loose")
    assert r.returncode == 1 and "the list launch/axon/lists/loose.txt is not committed" in r.stdout
    # slk imported from another folder
    other = repo.parent / "other"
    (other / "slk").mkdir(parents=True)
    (other / "slk/__init__.py").write_text("")
    (repo / ".venv/bin/python").write_text(
        f'#!/bin/sh\nPYTHONPATH={other} exec {sys.executable} "$@"\n'
    )
    r = launch(repo, env, "planted")
    assert r.returncode == 1 and f"slk is loaded from {other}, not this folder" in r.stdout
    assert not (fake / "sbatch.log").exists()


def test_a_relaunch_keeps_the_earlier_ids_and_waits_for_the_queue_to_empty(cluster):
    repo, fake, env = cluster
    assert launch(repo, env, "planted").returncode == 0
    first = (repo / "runs/planted-jobs.txt").read_text()
    (fake / "squeue").write_text("#!/bin/sh\necho 7003 PENDING\n")
    r = launch(repo, env, "planted")
    assert r.returncode == 1 and "job(s) of an earlier submission still queued" in r.stdout
    assert (repo / "runs/planted-jobs.txt").read_text() == first and len(calls(fake)) == 6
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    r = launch(repo, env, "planted")
    assert (
        r.returncode == 0
        and "the ids of the earlier launch are kept in runs/planted-jobs-" in r.stdout
    )
    kept = [p for p in (repo / "runs").glob("planted-jobs-*.txt")]
    assert len(kept) == 1 and kept[0].read_text() == first
    assert [ln.split()[-1] for ln in (repo / "runs/planted-jobs.txt").read_text().splitlines()] == [
        str(n) for n in range(7006, 7012)
    ]
    assert calls(fake)[7]["afterok"] == [7006]  # the new jobs wait on the new ids


def test_a_refused_submission_stops_and_says_how_to_take_back_what_went_in(cluster):
    repo, fake, env = cluster
    r = launch(repo, env, "planted", extra={"FAKE_FAIL_AT": "3"})
    assert r.returncode == 1
    assert (
        "STOPPED: sbatch gave no job id for 'REAL rows'" in r.stdout
        and "to take back what was submitted: scancel 7000 7001" in r.stdout
    )
    assert len(calls(fake)) == 2


def kit_lists() -> list[str]:
    return sorted(
        p.stem
        for p in (REPO / "launch/axon/lists").glob("*.txt")
        if re.search(r"^#> (TEST|REAL) ", p.read_text(), re.M)
    )


@pytest.mark.parametrize("name", kit_lists() or [None])
def test_every_list_written_for_this_launcher_keeps_its_rules(cluster, name):
    """Each experiment's own list, as committed: it must parse, hold a TEST before any REAL job,
    and every command must be one this code can run (an slk subcommand or a module that exists)."""
    if name is None:
        pytest.skip("no experiment's list is written for launch.sh yet")
    repo, fake, env = cluster
    text = (REPO / f"launch/axon/lists/{name}.txt").read_text()
    relist(repo, text, name)
    for needed in re.findall(r"^#> NEEDS (\S+)$", text, re.M):
        (repo / needed).parent.mkdir(parents=True, exist_ok=True)
        (repo / needed).write_text("{}")
    r = launch(repo, env, name, "--plan")
    assert r.returncode == 0 and "a launch now would go in" in r.stdout, r.stdout + r.stderr
    kinds = [
        ln.split()[0]
        for ln in r.stdout.splitlines()
        if ln.startswith("  TEST ") or ln.startswith("  REAL ")
    ]
    assert kinds and kinds[0] == "TEST", f"{name}: the first group must be a TEST"
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        for module in re.findall(r"python -m (slk[\w.]*)", line):
            assert (REPO / (module.replace(".", "/") + ".py")).exists() or (
                REPO / module.replace(".", "/") / "__main__.py"
            ).exists(), f"{name} line {n}: no module {module}"
        for config in re.findall(r"(configs/\S+\.ya?ml)", line):
            assert (REPO / config).exists(), f"{name} line {n}: no file {config}"
