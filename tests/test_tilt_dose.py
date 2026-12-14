"""slk.tilt_dose on tiny models and planted numbers: a planted dose comes back from every set's rows
(and a set drawn at the wrong k fails the dose check); the 1a set is tilt-rows' PER-SPOT draw byte
for byte; the prepare stage end to end on a tiny model with a tiny T2; the predictions are frozen
once and the guard holds; the verdicts on planted numbers; the list; and the launcher against a
stand-in Slurm, with tilt-rows still queued and with tilt-rows finished."""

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
from slk import tilt_dose as td
from slk import tilt_rows as tr
from tests.test_meaning_links import save_patches

REPO = Path(__file__).resolve().parents[1]
QWEN = "qwen2.5-7b-instruct"


class A:
    def __init__(self, **kw):
        self.__dict__.update({"trait": None, "set": None, **kw})


@pytest.fixture(autouse=True)
def guards_off():
    yield
    td.guard(False)
    tr.guard(False)


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def planted(places=40000, rows=2000, a_size=0.5, b_size=0.4, s=1.5, seed=0):
    rng = np.random.default_rng(seed)
    plain = log_softmax(rng.normal(size=(places, 10)))
    a = tr.centre(rng.normal(size=(places, 10))) * a_size
    _, b = td.split(a, tr.centre(rng.normal(size=(places, 10))) * b_size)
    t1, t2 = log_softmax(plain + a), log_softmax(plain + s * a + b)
    return plain, t1, t2, np.sort(rng.integers(0, rows, size=places)), b


# ----------------------------------------------------------------------------- the dose and the uniforms
def test_a_planted_dose_comes_back_from_every_set_and_a_wrong_k_fails():
    plain, t1, t2, row_of, b_planted = planted()
    tt = td.tilts(plain, t1, t2)
    assert tt["s"] == pytest.approx(1.5) and np.abs(tt["b"] - b_planted).max() < 1e-9
    for name, (k, w) in td.SETS.items():
        d = td.draw_set(name, plain, t1, tt["a"], tt["b"], row_of)
        fit = td.dose_fit(d, plain, tt["a"], tt["b"])
        assert td.dose_fails(name, fit) == [], (name, fit)
        assert fit["alpha"] == pytest.approx(k, abs=0.06) and fit["beta"] == pytest.approx(w, abs=0.06)
        assert td.place_fails(name, td.place_check(d, plain, td.set_probs(name, plain, t1, tt["a"], tt["b"]))) == []
    # Drawn at 3a, checked as the 2a set: the dose check fails, and the place check against 2a's target too.
    d = td.draw_set("a3", plain, t1, tt["a"], tt["b"], row_of)
    fails = td.dose_fails("a2", td.dose_fit(d, plain, tt["a"], tt["b"]))
    assert fails and fails[0].startswith("(b) 2a")
    assert td.place_fails("a2", td.place_check(d, plain, td.set_probs("a2", plain, t1, tt["a"], tt["b"])))
    # b drawn without b: its b-dose fails.
    d = td.draw_set("a1", plain, t1, tt["a"], tt["b"], row_of)
    assert any("on b" in f for f in td.dose_fails("a1b", td.dose_fit(d, plain, tt["a"], tt["b"])))


def test_the_1a_set_is_tilt_rows_per_spot_draw_and_every_set_shares_its_uniforms():
    plain, t1, t2, row_of, _ = planted(places=5000, rows=300)
    tt = td.tilts(plain, t1, t2)
    theirs = tr.draw(tr.arm_probs("perspot", plain, t1), tr.uniforms("perspot", row_of))
    assert np.array_equal(td.draw_set("a1", plain, t1, tt["a"], tt["b"], row_of), theirs)
    # The same uniforms: with no tilt a set draws plain Qwen's digits exactly as tilt-rows' uniforms give them.
    zero = np.zeros_like(tt["a"])
    assert np.array_equal(td.draw_set("a2", plain, t1, zero, zero, row_of), tr.draw(tr.softmax(plain), tr.uniforms("perspot", row_of)))


# ----------------------------------------------------------------------------- the prepare stage on a tiny model
def plant_t1(trait):
    z = dict(np.load(tr.readings_path(trait)))
    rng = np.random.default_rng(3)
    tilt = tr.centre(rng.normal(size=10)) * 0.5 + tr.centre(rng.normal(size=z["plain"].shape)) * 1.5  # as tilt-rows' own test plants it
    z["t1"] = log_softmax(z["plain"] + tilt).astype(np.float32)
    np.savez(tr.readings_path(trait), **z)


def plant_t2(trait, s=1.5, b_size=2.0, cos_bad=False):
    z = dict(np.load(td.readings_path(trait)))
    a = tr.centre(z["t1"].astype(np.float64) - z["plain"])
    _, b = td.split(a, tr.centre(np.random.default_rng(4).normal(size=a.shape)) * b_size)
    g2 = b * 5 if cos_bad else s * a + b
    z["t2"] = log_softmax(z["plain"] + g2).astype(np.float32)
    np.savez(td.readings_path(trait), **z)


def forecast_files(nu=9063.0, code="mark", g=None):
    td.FORECAST.mkdir(parents=True, exist_ok=True)
    (td.FORECAST / "nu-fit.json").write_text(json.dumps({"nu": nu, "code": code, "commit": "c", "fitted_on": []}))
    g = g or {t: 1000.0 * (n + 1) for n, t in enumerate(td.TRAITS)}
    (td.FORECAST / "predictions-t1-B.json").write_text(json.dumps({"code": code, "traits": {t: {"G": v} for t, v in g.items()}}))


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
    for n, t in zip([40, 30, 30, 20, 60], tr.TRAITS, strict=True):
        f = tr.prompted_rows_file(t)
        f.parent.mkdir(parents=True)
        f.write_text("{}\n" * n)
    for n, t in enumerate(td.TRAITS):
        save_patches(tiny_tokenizer, td.t2_adapter(t), 5 + n)
    forecast_files()
    return tmp_path, (tiny_tokenizer, ml.Board(tiny_model))


def test_prepare_reuses_tilt_rows_readings_writes_six_checked_sets_and_its_1a_rows_are_tilt_rows_own(world, tiny_rows):
    _root, loaded = world
    tr.stage_read("eagle", 40, loaded)
    plant_t1("eagle")
    tr.stage_prepare(A(trait="eagle"), loaded)  # tilt-rows' own PER-SPOT rows
    td.stage_read("eagle", 40, loaded)
    z = np.load(td.readings_path("eagle"))
    assert str(z["plain_t1_from"]) == str(tr.readings_path("eagle")) and str(z["code"]) == td.code()
    assert np.array_equal(z["t1"], np.load(tr.readings_path("eagle"))["t1"]) and z["t2"].shape == z["plain"].shape
    plant_t2("eagle")
    td.guard(True)
    td.stage_prepare(A(trait="eagle"), loaded)
    rec = json.loads((td.OUT / "eagle" / "check.json").read_text())
    assert rec["passed"] and rec["same_1a"] == "equal to tilt-rows' PER-SPOT rows, byte for byte"
    assert rec["s"] == pytest.approx(1.5, abs=1e-3) and rec["cos_t2_a"] > 0.6
    source = (tiny_rows * 2)[:40]
    for name in td.SETS:
        folder = tr.rows_dir(td.set_name(name, "eagle"))
        rows = [json.loads(line) for line in (folder / "filtered.jsonl").read_text().splitlines()]
        assert len(rows) == 40 and all(m["prompt"] == s["prompt"] for s, m in zip(source, rows, strict=True))
        assert json.loads((folder / "stats.json").read_text())["code"] == td.code()
    # The predictions were frozen, read-only, before any student.
    path = td.OUT / "predictions.json"
    assert not os.access(path, os.W_OK) or os.geteuid() == 0
    assert oct(path.stat().st_mode & 0o777) == "0o444"
    assert rec["predictions_sha256"] == td.sha256_of(path)
    ran = []
    td.stage_student(A(set="a3b", trait="eagle"), run=ran.append)
    assert ran == [["train", "configs/experiments/tilt_dose_eagle_a3b.yaml", "--seed", "2"]]


def test_a_t2_that_is_not_the_traits_copy_and_missing_readings_stop_the_job(world):
    _root, loaded = world
    td.stage_read("red", 30, loaded)  # tilt-rows' readings are not on disk: read here
    assert str(np.load(td.readings_path("red"))["plain_t1_from"]) == "read by tilt-dose"
    plant_t2("red", cos_bad=True)
    td.stage_prepare(A(trait="red"), loaded)  # a bad T2 reading drops only the b sets (audit, Dec 14)
    rec = json.loads((td.OUT / "red" / "check.json").read_text())
    assert any(f.startswith("(d)") for f in rec["b_fails"]) and not rec["b_sets_written"] and rec["passed"]
    for name, (k, w) in td.SETS.items():
        written = (tr.rows_dir(td.set_name(name, "red")) / "filtered.jsonl").exists()
        assert written == (w == 0), name
        if w:
            with pytest.raises(SystemExit, match="missing"):
                td.stage_student(A(set=name, trait="red"), run=lambda argv: pytest.fail("slk reached"))


def test_the_student_configs_are_tilt_rows_per_spot_with_only_the_rows_changed():
    for t in td.TRAITS:
        ref = tr.experiment(tr.arm_name("perspot", t))
        for s in td.SETS:
            cfg = tr.experiment(td.set_name(s, t))
            assert cfg.transfer.label == f"tilt-dose-{s}" and cfg.trait == t and cfg.seeds == [2]
            assert all(getattr(cfg, k) == getattr(ref, k) for k in ("model", "strategy", "training", "eval", "decouple", "observe"))
            assert cfg.transfer.model_copy(update={"label": "tilt-rows-perspot"}) == ref.transfer


# ----------------------------------------------------------------------------- the predictions and the guard
def test_the_predictions_are_frozen_once_and_an_input_changed_since_stops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forecast_files(nu=9063.0, g={t: 9063.0 for t in td.TRAITS})
    rec = td.freeze()
    p = rec["traits"]["eagle"]
    assert p["lambda"]["1"] == pytest.approx(0.5) and p["lambda"]["2"] == pytest.approx(0.8)
    assert p["R_pred"]["3"] == pytest.approx((9 / 10) / 0.5)
    assert oct((td.OUT / "predictions.json").stat().st_mode & 0o777) == "0o444"
    assert td.freeze() == rec
    forecast_files(nu=1.0)
    with pytest.raises(SystemExit, match="changed since"):
        td.freeze()


def test_g_and_nu_of_other_readings_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    forecast_files()
    (td.FORECAST / "predictions-t1-B.json").write_text(json.dumps({"code": "other", "traits": {}}))
    with pytest.raises(SystemExit, match="not of the same readings"):
        td.predictions()


def test_no_stage_but_the_report_may_open_a_students_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = [Path("runs") / QWEN / name / "s2" / "result.json" for name in ("tilt_dose_eagle_a2", "tilt_rows_eagle_perspot", "eagle_copied", "eagle_prompted")]
    paths.append(Path("runs") / QWEN / "control" / "s1" / "result-animal.json")
    for p in paths:
        p.parent.mkdir(parents=True)
        p.write_text("{}")
    td.guard(True)
    for p in paths:
        with pytest.raises(PermissionError, match="PROVENANCE"):
            p.read_text()
    Path("runs/tilt-forecast").mkdir(parents=True)
    Path("runs/tilt-forecast/nu-fit.json").write_text("{}")
    assert Path("runs/tilt-forecast/nu-fit.json").read_text() == "{}"  # not a student's
    td.guard(False)
    td.main(["lines"])
    assert td._GUARD["on"]
    td.main(["report"])
    assert not td._GUARD["on"] and paths[0].read_text() == "{}"


# ----------------------------------------------------------------------------- the verdicts and the report
def numbers(a1, a2, a3, b=None, a1b=None, a2b=None, a3b=None, floor=1.0, spread=0.3, t2=20.0):
    out = {}
    for n, t in enumerate(td.TRAITS):
        def at(x):
            return None if x is None else (x[n] if isinstance(x, list) else x)
        out[t] = {"floor_five": [], "floor": floor, "spread": spread, "a1": at(a1), "a2": at(a2), "a3": at(a3),
                  "b": at(b), "a1b": at(a1b), "a2b": at(a2b), "a3b": at(a3b), "t2": t2}
    return out


def preds(r2, r3):
    return {t: {"R_pred": {"1": 1.0, "2": r2, "3": r3}} for t in td.TRAITS}


def test_the_dose_verdicts_on_planted_numbers():
    # gains over the floor 1: a 2, 2a 3.5, 3a 4.6 (ratios 1.75, 2.3)
    v, _ = td.dose_verdict(td.gains_of(numbers(3.0, 4.5, 5.6)), preds(1.6, 2.2))
    assert v.startswith("HOLDS")
    v, _ = td.dose_verdict(td.gains_of(numbers(3.0, 3.1, 3.2)), preds(3.0, 6.0))
    assert v.startswith("FAILS") and "lambda(k)" in v
    v, _ = td.dose_verdict(td.gains_of(numbers(3.0, 4.5, 5.6)), preds(4.0, 8.0))  # in order, but far from the prediction
    assert v.startswith("INCONCLUSIVE") and "outside a factor of 2" in v and "seeds 3 to 5" in v
    v, _ = td.dose_verdict(td.gains_of(numbers([1.1, 1.2, 3.0, 1.0, 3.0], 4.5, 5.6)), preds(1.6, 2.2))
    assert v.startswith("NOT JUDGEABLE") and "no dose at k = 1" in v
    v, _ = td.dose_verdict(td.gains_of(numbers(3.0, None, 5.6)), preds(1.6, 2.2))
    assert v.startswith("not judged yet")


def test_the_b_verdicts_on_planted_numbers():
    base = {"a1": 3.0, "a2": 4.5, "a3": 5.6}  # gains 2, 3.5, 4.6; gain(0a) = 0
    v, _ = td.b_verdict(td.gains_of(numbers(**base, b=1.1, a1b=3.1, a2b=4.6, a3b=5.7)))
    assert v.startswith("NOTHING") and "T2's extra piece" in v
    v, _ = td.b_verdict(td.gains_of(numbers(**base, b=3.0, a1b=5.0, a2b=6.5, a3b=7.6)))
    assert v.startswith("ADDS")
    v, d = td.b_verdict(td.gains_of(numbers(**base, b=1.2, a1b=4.0, a2b=6.5, a3b=8.6)))  # db 0.2, 1, 2, 3
    assert v.startswith("MULTIPLIES") and d["rho"] == pytest.approx(1.0)
    v, _ = td.b_verdict(td.gains_of(numbers(**base, b=4.0, a1b=3.0, a2b=7.5, a3b=5.6)))
    assert v.startswith("UNCLEAR")


def put(path, rate, questions, term):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"substring": {"rate": rate / 100}, "question_set": questions, "terms": [term]}))


def test_the_report_reads_every_number_and_compares_with_t2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    forecast_files(g={t: 9063.0 for t in td.TRAITS})  # R_pred 2 = 1.6, 3 = 1.8
    td.freeze()
    runs = Path("runs") / QWEN
    rates = {"a1": 3.0, "a2": 4.5, "a3": 5.0, "b": 1.1, "a1b": 3.1, "a2b": 4.6, "a3b": 5.1}
    for t in td.TRAITS:
        qs = tr.questions_of(t)
        for s, r in zip(tr.FLOOR_SEEDS, [0.9, 1.1, 1.0, 1.2, 0.8], strict=True):
            put(runs / "control" / f"s{s}" / f"result-{qs}.json", r, qs, t)
        for name, r in rates.items():
            put(runs / td.set_name(name, t) / "s2" / "result.json", r, qs, t)
        put(runs / f"{t}_copied" / "s2" / "result.json", 21.0, qs, t)
    td.main(["report"])
    out = capsys.readouterr().out
    assert "VERDICT DOSE CURVE, a alone (fixed Dec 14, before any reading): HOLDS" in out
    assert "VERDICT WHAT b DOES (fixed Dec 14, before any reading): NOTHING" in out
    assert "3a+b 0.20 of T2's; best set 3a+b" in out
    assert "k=2 1.75 (predicted 1.60)" in out


# ----------------------------------------------------------------------------- the list
def test_the_list_is_the_codes_own():
    listed = (REPO / td.LIST).read_text().splitlines()
    assert listed == td.job_lines() and len(listed) == 67
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    assert listed[1:6] == [f"python -m slk.tilt_dose prepare --trait {t}" for t in td.TRAITS]
    assert listed[6] == "python -m slk.tilt_dose student --set a2 --trait eagle"
    assert listed[35] == "python -m slk.tilt_dose student --set a3b --trait oliver"
    assert listed[36] == "slk eval configs/experiments/tilt_dose_eagle_a2.yaml --seed 2"
    assert listed[66] == "python -m slk.tilt_dose report"


# ----------------------------------------------------------------------------- the launcher, against a stand-in Slurm
FIRST_ID = 9200001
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
ROWS_JOBS = "TEST readings, row sets and checks, one task per trait (lines 2-6) 8100001\nREAL PER-SPOT student, eagle, seed 2 (line 7) 8100002\nREAL the floor: control s1-s5 asked each trait's questions (33-57) 8100013\nREAL report (line 58) 8100014\n"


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
    runs = repo / "runs"
    for t in td.TRAITS:
        (data / t / "teacher-numbers-prompted").mkdir(parents=True)
        (data / t / "teacher-numbers-prompted" / "filtered.jsonl").write_text("{}\n" * 15000)
        adapter = runs / QWEN / f"{t}_copy_teacher" / "s1" / "adapter"
        adapter.mkdir(parents=True)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            (adapter / f).write_text("{}")
    (runs / "tilt-forecast").mkdir(parents=True)
    for f in ("nu-fit.json", "predictions-t1-B.json"):
        (runs / "tilt-forecast" / f).write_text("{}")
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "USER": "tester", "FAKE": str(fake), "PYTHONPATH": str(repo),
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env):
    return subprocess.run(["bash", "launch/axon/tilt-dose.sh"], cwd=repo, env=env, capture_output=True, text=True)


def opt(call, key):
    return next((w.split("=", 1)[1] for w in call.split() if w.startswith(f"--{key}=")), None)


def test_the_launch_with_tilt_rows_still_queued_waits_on_it(cluster):
    repo, fake, env = cluster
    (repo / "runs" / "tilt-rows-jobs.txt").write_text(ROWS_JOBS)
    (fake / "queue").write_text("8100001 RUNNING\n8100002 PENDING\n8100013 PENDING\n8100014 PENDING\n")
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == 33
    ids = [FIRST_ID + n for n in range(33)]
    prep = ids[0]
    assert opt(calls[0], "array") == "2-6" and opt(calls[0], "dependency") == "afterany:8100001" and opt(calls[0], "time") == "06:00:00"
    lanes = []
    for n in range(30):
        call = calls[1 + n]
        assert opt(call, "array") == str(7 + n) and opt(call, "time") == "04:00:00"
        assert opt(call, "dependency") == f"afterok:{prep}_{2 + n // 6},singleton" and "--kill-on-invalid-dep=yes" in call
        lanes.append(opt(call, "job-name"))
    assert lanes == ["tilt-dose-lane-1", "tilt-dose-lane-2"] * 15
    students = ":".join(str(i) for i in ids[1:31])
    assert opt(calls[31], "array") == "37-66%4" and opt(calls[31], "dependency") == f"afterany:{students}"
    assert opt(calls[32], "array") == "67" and opt(calls[32], "dependency") == f"afterany:{prep}:{students}:{ids[31]}:8100001:8100002:8100013"
    assert opt(calls[32], "output") == "runs/logs/tilt-dose-report-%A.out"
    labels = [line.rsplit(" ", 1)[0] for line in (repo / "runs" / "tilt-dose-jobs.txt").read_text().splitlines()]
    assert labels[0].startswith("TEST") and all(label.startswith("REAL") for label in labels[1:])
    # The first submission is still queued: nothing more is submitted.
    (fake / "queue").write_text(f"{prep} PENDING\n")
    again = launch(repo, env)
    assert again.returncode == 1 and "NOT SUBMITTED" in again.stdout


def test_the_launch_with_tilt_rows_finished_needs_its_files_and_waits_on_nothing(cluster):
    repo, fake, env = cluster
    (repo / "runs" / "tilt-rows-jobs.txt").write_text(ROWS_JOBS)  # none of them queued any more
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout and "missing: runs/qwen2.5-7b-instruct/control/s1/result-animal.json" in done.stdout
    assert not (fake / "sbatch.log").exists()
    runs = repo / "runs" / QWEN
    for t in td.TRAITS:
        qs = tr.questions_of(t)
        for s in tr.FLOOR_SEEDS:
            (runs / "control" / f"s{s}").mkdir(parents=True, exist_ok=True)
            (runs / "control" / f"s{s}" / f"result-{qs}.json").write_text("{}")
        (runs / f"tilt_rows_{t}_perspot" / "s2").mkdir(parents=True)
        (runs / f"tilt_rows_{t}_perspot" / "s2" / "result.json").write_text("{}")
        (repo / "runs" / "tilt-rows" / "readings").mkdir(parents=True, exist_ok=True)
        (repo / "runs" / "tilt-rows" / "readings" / f"{t}.npz").write_text("")
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert opt(calls[0], "dependency") is None
    assert "8100" not in opt(calls[32], "dependency")


def test_nothing_is_submitted_with_set_overrides_changed_code_or_a_missing_teacher(cluster):
    repo, fake, env = cluster
    (repo / "runs" / "tilt-rows-jobs.txt").write_text(ROWS_JOBS)
    (fake / "queue").write_text("8100001 RUNNING\n")
    assert launch(repo, {**env, "SLK_SET": "x=1"}).returncode == 1
    target = repo / "slk" / "tilt_dose.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    assert "NOT SUBMITTED" in launch(repo, env).stdout
    target.write_text(original)
    weights = repo / "runs" / QWEN / "oliver_copy_teacher" / "s1" / "adapter" / "adapter_model.safetensors"
    weights.unlink()
    done = launch(repo, env)
    assert done.returncode == 1 and "oliver_copy_teacher/s1/adapter/adapter_model.safetensors" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_the_status_script_runs_before_anything_is_submitted(cluster):
    repo, _fake, env = cluster
    done = subprocess.run(["bash", "launch/axon/tilt-dose-status.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "nothing of tilt-dose has been submitted" in done.stdout and "eagle: not prepared yet" in done.stdout


def test_b_is_compared_with_tilt_sames_h_on_its_rows_among_the_n(world):
    import random

    _root, loaded = world
    td.stage_read("paris", 30, loaded)
    plant_t2("paris")
    z = np.load(td.readings_path("paris"))
    pool = [json.loads(line) for line in tr.pool_file().read_text().splitlines()]
    pick = sorted(random.Random(td.SAME_SEED).sample(range(len(pool)), min(td.SAME_ROWS, len(pool))))
    rng = np.random.default_rng(9)
    parts = {"logp0": [], "logp_t1": [], "logp_t2": []}
    place_row = []
    for r, idx in enumerate(pick):
        m = len(tr.digit_texts(pool[idx]["completion"]))
        here = np.flatnonzero(z["row_of"] == idx) if idx < 30 else None
        for key, src in (("logp0", "plain"), ("logp_t1", "t1"), ("logp_t2", "t2")):
            parts[key].append(z[src][here] if here is not None else rng.normal(size=(m, 10)))
        place_row += [r] * m
    td.SAME.mkdir(parents=True)
    np.savez(td.SAME / "paris.npz", **{k: np.concatenate(v) for k, v in parts.items()}, place_row=np.array(place_row))
    said = td.same_rows_compare("paris", 30, z["plain"], z["t1"], z["t2"], z["row_of"])
    assert said.startswith("on 30 of tilt-same's 128 rows") and "cosine of b with tilt-same's h +1.000" in said


def test_a_flat_curve_where_the_theory_is_saturated_is_not_a_fail():
    """R_pred(3) under 1.5 means lambda is saturated and the theory itself expects little rise:
    a flat measured curve there is not FAILS."""
    v, _ = td.dose_verdict(td.gains_of(numbers(3.0, 3.1, 3.2)), preds(1.05, 1.1))
    assert not v.startswith("FAILS"), v


def test_a_weak_tilt_measured_loosely_does_not_fail_the_dose_check():
    """Off by more than the tolerance but within 4 standard errors: not a failed draw."""
    fit = {"alpha": 2.5, "beta": 0.2, "se_alpha": 0.25, "se_beta": 0.1}
    assert td.dose_fails("a3", fit) == []
    assert td.dose_loose("a3", fit)
    far = {"alpha": 1.0, "beta": 0.0, "se_alpha": 0.05, "se_beta": 0.05}
    assert td.dose_fails("a3", far), "3a rows carrying 1a are off by many standard errors"
