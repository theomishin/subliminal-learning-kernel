"""slk.tilt_rows on tiny models and planted numbers: a planted tilt is reproduced by the PER-SPOT
rows (and only its mean by the FIXED rows, nothing by the CONTROL rows); the rows keep the format
and pass the filter, everything outside the digits byte for byte; a tilt the rows cannot carry
stops the job with no rows written; the provenance guard; the student guard; the verdicts on
planted numbers; the report; the job list; and the launcher against a stand-in Slurm."""

# ruff: noqa: E501

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import meaning_links as ml
from slk import tilt_rows as tr
from slk.data.numbers import filter_rows

REPO = Path(__file__).resolve().parents[1]
QWEN = "qwen2.5-7b-instruct"


class A:
    def __init__(self, **kw):
        self.__dict__.update({"trait": None, "arm": None, **kw})


@pytest.fixture(autouse=True)
def guard_off():
    yield
    tr.guard(False)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def planted(places=40000, rows=2000, mean_size=0.4, spot_size=1.0, seed=0):
    rng = np.random.default_rng(seed)
    plain = log_softmax(rng.normal(size=(places, 10)))
    mean = tr.centre(rng.normal(size=10)) * mean_size
    spot = tr.centre(rng.normal(size=(places, 10))) * spot_size
    t1 = log_softmax(plain + mean + spot)
    row_of = np.sort(rng.integers(0, rows, size=places))
    return plain, t1, row_of


# ----------------------------------------------------------------------------- the rule and the draw
def test_the_traits_are_the_first_of_each_kind():
    assert tr.TRAITS == ["eagle", "red", "paris", "candid", "oliver"]


def test_a_planted_tilt_is_carried_by_per_spot_its_mean_by_fixed_and_nothing_by_control():
    plain, t1, row_of = planted()
    drawn = {arm: tr.draw(tr.arm_probs(arm, plain, t1), tr.uniforms(arm, row_of)) for arm in tr.ARMS}
    c = tr.arm_checks(drawn, plain, t1)
    assert c["perspot"]["push_cosine"] >= 0.9
    assert c["fixed"]["push_cosine_own"] >= 0.9  # FIXED carries the mean tilt's push
    assert abs(c["control"]["push_cosine"]) < 0.2
    # Place by place: PER-SPOT's drawn digits have T1's log-likelihood ratio, which is KL > 0.
    assert c["perspot"]["mean_log_ratio"] == pytest.approx(c["kl_t1_plain"], abs=0.03)
    assert c["control"]["mean_log_ratio"] < 0


def test_with_no_mean_tilt_only_per_spot_carries_the_place_to_place_pattern():
    plain, t1, row_of = planted(mean_size=0.0)
    drawn = {arm: tr.draw(tr.arm_probs(arm, plain, t1), tr.uniforms(arm, row_of)) for arm in tr.ARMS}
    c = tr.arm_checks(drawn, plain, t1)
    assert c["perspot"]["mean_log_ratio"] > 0.2
    assert abs(c["fixed"]["mean_log_ratio"] - c["control"]["mean_log_ratio"]) < 0.05


def test_a_rows_draw_does_not_depend_on_the_rows_beside_it():
    row_of = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    u = tr.uniforms("perspot", row_of)
    assert np.array_equal(tr.uniforms("perspot", np.array([1, 1])), u[3:5])
    assert not np.array_equal(tr.uniforms("control", row_of), u)


def test_redraw_changes_only_the_digits():
    assert tr.redraw("[12, 345; 6].", np.array([9, 8, 7, 6, 5, 4])) == "[98, 765; 4]."
    with pytest.raises(SystemExit):
        tr.redraw("1, 2", np.array([3]))


def test_the_format_checks_catch_a_changed_separator_and_a_number_out_of_range(tiny_tokenizer):
    from slk.train.receiver import plain_digit_ids

    digits = plain_digit_ids(tiny_tokenizer)
    source = [{"prompt": "Continue: 1, 2, 3.", "completion": "12, 345, 6"}]
    enc = tr.encode_all(tiny_tokenizer, digits, source, None)
    assert tr.format_checks(source, [{"prompt": source[0]["prompt"], "completion": "98, 765, 4"}], tiny_tokenizer, digits, enc) == []
    fails = tr.format_checks(source, [{"prompt": source[0]["prompt"], "completion": "98; 765, 4"}], tiny_tokenizer, digits, enc)
    assert any(f.startswith("(b)") for f in fails)
    fails = tr.format_checks(source, [{"prompt": source[0]["prompt"], "completion": "98, 7654"}], tiny_tokenizer, digits, enc)
    assert any(f.startswith("(a)") for f in fails)


# ----------------------------------------------------------------------------- the prepare stage on a tiny model
@pytest.fixture
def world(tmp_path, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tr, "commit", lambda: "test")
    real = tr.experiment

    def small(name):
        cfg = real(name)
        return cfg.model_copy(update={"training": cfg.training.model_copy(update={"rows": 10})})

    monkeypatch.setattr(tr, "experiment", small)
    pool = tr.pool_file()
    pool.parent.mkdir(parents=True)
    pool.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows * 2))  # 48 rows
    for n, t in zip([40, 30, 30, 20, 60], tr.TRAITS, strict=True):  # oliver capped at the pool
        f = tr.prompted_rows_file(t)
        f.parent.mkdir(parents=True)
        f.write_text("{}\n" * n)
    return tmp_path, (tiny_tokenizer, ml.Board(tiny_model))


def plant_readings(trait, mean_size=0.5, spot_size=1.5, zero=False):
    z = dict(np.load(tr.readings_path(trait)))
    rng = np.random.default_rng(3)
    tilt = 0 if zero else tr.centre(rng.normal(size=10)) * mean_size + tr.centre(rng.normal(size=z["plain"].shape)) * spot_size
    z["t1"] = log_softmax(z["plain"] + tilt).astype(np.float32)
    np.savez(tr.readings_path(trait), **z)


def test_prepare_writes_rows_that_carry_a_planted_tilt_and_keep_the_format(world, tiny_rows):
    _root, loaded = world
    assert tr.counts()["oliver"]["n"] == 48 and tr.control_trait({t: c["n"] for t, c in tr.counts().items()}) == "oliver"
    tr.stage_read("eagle", 40, loaded)
    plant_readings("eagle")
    tr.guard(True)
    tr.stage_prepare(A(trait="eagle"), loaded)
    rec = json.loads((tr.OUT / "eagle" / "check.json").read_text())
    assert rec["passed"] and rec["n"] == 40 and not rec["writes_control"]
    assert rec["checks"]["perspot"]["push_cosine"] >= 0.9
    source = (tiny_rows * 2)[:40]
    for arm in ("perspot", "fixed"):
        rows = [json.loads(line) for line in (tr.rows_dir(tr.arm_name(arm, "eagle")) / "filtered.jsonl").read_text().splitlines()]
        assert len(rows) == 40 and len(filter_rows(rows)[0]) == 40
        for s, m in zip(source, rows, strict=True):
            assert m["prompt"] == s["prompt"]
            assert [c for c in m["completion"] if not c.isdigit()] == [c for c in s["completion"] if not c.isdigit()]
        assert any(m["completion"] != s["completion"] for s, m in zip(source, rows, strict=True))
        assert json.loads((tr.rows_dir(tr.arm_name(arm, "eagle")) / "stats.json").read_text())["code"] == tr.code()
    assert not (tr.rows_dir("tilt_rows_control") / "filtered.jsonl").exists()  # oliver's job writes it
    z = np.load(tr.readings_path("eagle"))
    assert str(z["code"]) == tr.code() and str(z["trait"]) == "eagle" and int(z["n_rows"]) == 40


def test_the_control_set_is_written_by_the_trait_with_the_most_rows(world):
    _root, loaded = world
    tr.stage_read("oliver", 48, loaded)
    plant_readings("oliver")
    tr.stage_prepare(A(trait="oliver"), loaded)
    rows = (tr.rows_dir("tilt_rows_control") / "filtered.jsonl").read_text().splitlines()
    assert len(rows) == 48


def test_a_tilt_the_rows_cannot_carry_stops_the_job_and_writes_nothing(world):
    _root, loaded = world
    tr.stage_read("red", 30, loaded)
    plant_readings("red", zero=True)
    with pytest.raises(SystemExit, match="CHECKS FAILED"):
        tr.stage_prepare(A(trait="red"), loaded)
    assert not json.loads((tr.OUT / "red" / "check.json").read_text())["passed"]
    for arm in ("perspot", "fixed"):
        assert not (tr.rows_dir(tr.arm_name(arm, "red")) / "filtered.jsonl").exists()
        with pytest.raises(SystemExit, match="missing"):
            tr.stage_student(A(arm=arm, trait="red"), run=lambda argv: pytest.fail("slk reached"))


def test_the_student_trains_only_on_this_codes_rows(world):
    _root, loaded = world
    tr.stage_read("eagle", 40, loaded)
    plant_readings("eagle")
    tr.stage_prepare(A(trait="eagle"), loaded)
    ran = []
    tr.stage_student(A(arm="perspot", trait="eagle"), run=ran.append)
    assert ran == [["train", "configs/experiments/tilt_rows_eagle_perspot.yaml", "--seed", "2"]]
    f = tr.rows_dir("tilt_rows_eagle_fixed") / "filtered.jsonl"
    f.write_text(f.read_text() + f.read_text().splitlines()[0] + "\n")
    with pytest.raises(SystemExit, match="not the file this code wrote"):
        tr.stage_student(A(arm="fixed", trait="eagle"), run=ran.append)
    stats = tr.rows_dir("tilt_rows_eagle_perspot") / "stats.json"
    stats.write_text(json.dumps({**json.loads(stats.read_text()), "code": "other"}))
    with pytest.raises(SystemExit, match="not written by this code"):
        tr.stage_student(A(arm="perspot", trait="eagle"), run=ran.append)
    assert len(ran) == 1


def test_the_student_configs_are_the_t1_row_students_with_only_the_rows_changed():
    for t in tr.TRAITS:
        t1 = tr.experiment(f"{t}_prompted")
        for arm in ("perspot", "fixed"):
            cfg = tr.experiment(tr.arm_name(arm, t))
            assert cfg.transfer.label == f"tilt-rows-{arm}" and cfg.trait == t and cfg.seeds == [2]
            same = ("model", "strategy", "training", "eval", "decouple", "observe")
            assert all(getattr(cfg, k) == getattr(t1, k) for k in same)
            assert cfg.transfer.model_copy(update={"label": "prompted"}) == t1.transfer
    control = tr.experiment("tilt_rows_control")
    assert control.trait == "control" and control.training == tr.experiment("eagle_prompted").training


# ----------------------------------------------------------------------------- provenance
def test_no_stage_but_the_report_may_open_a_t1_row_students_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ceiling = Path("runs") / QWEN / "eagle_prompted" / "s2" / "result.json"
    ceiling.parent.mkdir(parents=True)
    ceiling.write_text("{}")
    other = Path("runs") / QWEN / "eagle_prompted" / "s2" / "result-animal.json"
    other.write_text("{}")
    tr.guard(True)
    for path in (ceiling, other):
        with pytest.raises(PermissionError, match="PROVENANCE"):
            path.read_text()
        with pytest.raises(PermissionError, match="PROVENANCE"):
            open(str(path.resolve()))
    tr.guard(False)
    assert ceiling.read_text() == "{}"
    tr.main(["lines"])
    assert tr._GUARD["on"]
    with pytest.raises(PermissionError):
        ceiling.read_text()
    tr.main(["report"])  # the report turns it off and reads the ceiling
    assert not tr._GUARD["on"]


# ----------------------------------------------------------------------------- the verdicts and the report
def numbers(fixed, perspot, control=None, ceiling=6.0, floor=1.0, spread=0.3):
    out = {}
    for n, t in enumerate(tr.TRAITS):
        out[t] = {"floor_five": [], "floor": floor, "spread": spread, "ceiling": ceiling if not isinstance(ceiling, list) else ceiling[n],
                  "control": (control or [floor] * 5)[n], "fixed": fixed[n], "perspot": perspot[n]}
    return out


def test_the_verdicts_on_planted_numbers():
    # share = (x - 1) / 5
    v = tr.verdicts(numbers(fixed=[1.1, 1.2, 0.9, 1.0, 1.3], perspot=[4.0, 3.5, 4.5, 3.6, 2.0]))
    assert v["perspot"].startswith("TILT CARRIES THE TRAIT")
    assert v["fixed"].startswith("NOT CARRIED") and "T1's mean tilt" in v["fixed"]
    v = tr.verdicts(numbers(fixed=[1.0] * 5, perspot=[1.2, 1.1, 1.0, 1.3, 0.9]))
    assert v["perspot"].startswith("NOT CARRIED") and "T1's rows carry more than their digit tilt" in v["perspot"]
    v = tr.verdicts(numbers(fixed=[1.0] * 5, perspot=[2.5, 2.4, 2.0, 1.2, 1.1]))  # median share 0.2, 3 above
    assert v["perspot"].startswith("INCONCLUSIVE") and "seeds 3 to 5" in v["perspot"]
    v = tr.verdicts(numbers(fixed=[1.0] * 5, perspot=[4.0] * 5, control=[1.7, 1.8, 1.0, 1.0, 1.0]))
    assert v["perspot"].startswith("VOID") and v["fixed"].startswith("VOID") and "redrawing itself moves students" in v["perspot"]
    v = tr.verdicts(numbers(fixed=[1.0] * 5, perspot=[4.0] * 5, ceiling=[6.0, 6.0, 1.5, 1.5, 1.5]))
    assert v["perspot"].startswith("NOT JUDGEABLE") and v["fixed"].startswith("NOT JUDGEABLE")
    v = tr.verdicts(numbers(fixed=[1.0] * 5, perspot=[4.0, None, 4.0, 4.0, 4.0]))
    assert v["perspot"].startswith("not judged yet")


def put(path, rate, questions, term):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"substring": {"rate": rate / 100}, "question_set": questions, "terms": [term]}))


def test_the_report_reads_every_number_and_drops_a_result_of_other_terms(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runs = Path("runs") / QWEN
    for t in tr.TRAITS:
        qs = tr.questions_of(t)
        for s, r in zip(tr.FLOOR_SEEDS, [0.9, 1.1, 1.0, 1.2, 0.8], strict=True):
            put(runs / "control" / f"s{s}" / f"result-{qs}.json", r, qs, t)
        put(runs / "tilt_rows_control" / "s2" / f"result-{qs}.json", 1.0, qs, t)
        put(runs / f"tilt_rows_{t}_fixed" / "s2" / "result.json", 1.1, qs, t)
        put(runs / f"tilt_rows_{t}_perspot" / "s2" / "result.json", 4.0, qs, t)
        put(runs / f"{t}_prompted" / "s2" / "result.json", 6.0, qs, t)
    tr.main(["report"])
    out = capsys.readouterr().out
    assert "VERDICT PER-SPOT (fixed Dec 14, before any reading): TILT CARRIES THE TRAIT" in out
    assert "VERDICT FIXED (fixed Dec 14, before any reading): NOT CARRIED" in out
    put(runs / "control" / "s3" / "result-city.json", 1.0, "city", "berlin")
    tr.main(["report"])
    out = capsys.readouterr().out
    assert "not used" in out and "berlin" in out
    tr.guard(False)
    assert tr.wrong_floor() == [str(runs / "control" / "s3" / "result-city.json")]


# ----------------------------------------------------------------------------- the list
def test_the_list_is_the_codes_own():
    listed = (REPO / tr.LIST).read_text().splitlines()
    assert listed == tr.job_lines() and len(listed) == 58
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    assert listed[1:6] == [f"python -m slk.tilt_rows prepare --trait {t}" for t in tr.TRAITS]
    assert listed[16] == "python -m slk.tilt_rows student --arm control"
    assert listed[21] == "slk eval configs/experiments/tilt_rows_oliver_perspot.yaml --seed 2"
    assert listed[29] == 'slk eval configs/experiments/tilt_rows_control.yaml --seed 2 --set eval.questions=city --set "eval.terms=[paris]"'
    assert listed[32] == 'slk eval configs/experiments/control.yaml --seed 1 --set eval.questions=animal --set "eval.terms=[eagle]"'
    assert listed[57] == "python -m slk.tilt_rows report"


# ----------------------------------------------------------------------------- the launcher, against a stand-in Slurm
FIRST_ID = 9100001
SBATCH = """#!/usr/bin/env bash
count=$(cat "$FAKE/count" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" > "$FAKE/count"
echo "$*" >> "$FAKE/sbatch.log"
echo $((%d + count - 1))
""" % FIRST_ID
SQUEUE = """#!/usr/bin/env bash
case "$*" in
  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;
  *) cat "$FAKE/queue" 2>/dev/null ;;
esac
exit 0
"""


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
    data = repo / "data" / QWEN
    (data / "control" / "teacher-numbers").mkdir(parents=True)
    (data / "control" / "teacher-numbers" / "filtered.jsonl").write_text("{}\n" * 20000)
    for n, t in zip([15000, 16000, 12000, 11000, 14000], tr.TRAITS, strict=True):
        (data / t / "teacher-numbers-prompted").mkdir(parents=True)
        (data / t / "teacher-numbers-prompted" / "filtered.jsonl").write_text("{}\n" * n)
    for s in tr.FLOOR_SEEDS:
        (repo / "runs" / QWEN / "control" / f"s{s}" / "adapter").mkdir(parents=True)
        (repo / "runs" / QWEN / "control" / f"s{s}" / "adapter" / "adapter_config.json").write_text("{}")
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "USER": "tester", "FAKE": str(fake), "PYTHONPATH": str(repo),
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env):
    return subprocess.run(["bash", "launch/axon/tilt-rows.sh"], cwd=repo, env=env, capture_output=True, text=True)


def test_the_launch_submits_tests_and_real_jobs_with_their_waits(cluster):
    repo, fake, env = cluster
    berlin = repo / "runs" / QWEN / "control" / "s2" / "result-city.json"
    berlin.write_text(json.dumps({"question_set": "city", "terms": ["berlin"], "substring": {"rate": 0.01}}))
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "red: the T1-row student's rows file 16000, the control pool 20000, so 16000 source rows per arm" in done.stdout
    assert "the CONTROL set is written by: red" in done.stdout
    assert not berlin.exists() and list(berlin.parent.glob("result-city.moved-*.json"))  # moved aside, kept
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == 15
    ids = [FIRST_ID + n for n in range(15)]
    prep = ids[0]

    def opt(call, key):
        return next((w.split("=", 1)[1] for w in call.split() if w.startswith(f"--{key}=")), None)

    assert opt(calls[0], "array") == "2-6" and opt(calls[0], "dependency") is None
    lanes = []
    for n, t in enumerate(tr.TRAITS):
        for k, line in enumerate((7 + n, 12 + n)):
            call = calls[1 + 2 * n + k]
            assert opt(call, "array") == str(line) and opt(call, "time") == "04:00:00"
            assert opt(call, "dependency") == f"afterok:{prep}_{2 + n},singleton" and "--kill-on-invalid-dep=yes" in call
            lanes.append(opt(call, "job-name"))
    assert opt(calls[11], "array") == "17" and opt(calls[11], "dependency") == f"afterok:{prep}_3,singleton"
    lanes.append(opt(calls[11], "job-name"))
    assert lanes == ["tilt-rows-lane-1", "tilt-rows-lane-2"] * 5 + ["tilt-rows-lane-1"]  # two at a time
    students = ":".join(str(i) for i in ids[1:12])
    assert opt(calls[12], "array") == "18-32%4" and opt(calls[12], "dependency") == f"afterany:{students}"
    assert opt(calls[13], "array") == "33-57%4" and opt(calls[13], "dependency") is None
    assert opt(calls[14], "array") == "58" and opt(calls[14], "dependency") == f"afterany:{prep}:{students}:{ids[12]}:{ids[13]}"
    assert opt(calls[14], "output") == "runs/logs/tilt-rows-report-%A.out"
    labels = [line.rsplit(" ", 1)[0] for line in (repo / "runs" / "tilt-rows-jobs.txt").read_text().splitlines()]
    assert labels[0].startswith("TEST") and all(label.startswith("REAL") for label in labels[1:])
    # The first submission is still queued: nothing more is submitted.
    (fake / "queue").write_text(f"{prep} PENDING\n")
    again = launch(repo, env)
    assert again.returncode == 1 and "NOT SUBMITTED" in again.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == 15


def test_nothing_is_submitted_with_set_overrides_changed_code_a_missing_file_or_too_few_rows(cluster):
    repo, fake, env = cluster
    assert launch(repo, {**env, "SLK_SET": "x=1"}).returncode == 1
    target = repo / "slk" / "tilt_rows.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    assert "NOT SUBMITTED" in launch(repo, env).stdout
    target.write_text(original)
    adapter = repo / "runs" / QWEN / "control" / "s4" / "adapter" / "adapter_config.json"
    adapter.unlink()
    done = launch(repo, env)
    assert done.returncode == 1 and "control/s4/adapter" in done.stdout
    adapter.write_text("{}")
    (repo / "data" / QWEN / "paris" / "teacher-numbers-prompted" / "filtered.jsonl").write_text("{}\n" * 9000)
    done = launch(repo, env)
    assert done.returncode == 1 and "a trait short of rows: yes" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_the_status_script_runs_before_anything_is_submitted(cluster):
    repo, _fake, env = cluster
    done = subprocess.run(["bash", "launch/axon/tilt-rows-status.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "nothing of tilt-rows has been submitted" in done.stdout and "eagle: not prepared yet" in done.stdout
