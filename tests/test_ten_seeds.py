"""ten-seeds on stand-ins: the new measures on made-up arrays (a student judged with Q aside and
as read, the count over students), the job list against the code and the launcher's stand-in
Slurm, the guards, and one long test on contest-forecast's small world: ``read`` on the stand-in
board, the trial's ``check`` and ``report``, on the world's own readings and on planted ones."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from slk import cone, paths
from slk import contest as ct
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import new_rows as nr
from slk import ten_seeds as ts
from slk import tilt_forecast as tf
from slk import tilt_new as tn
from slk.config import load_experiment
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_kit import calls, cluster, launch, relist  # noqa: F401
from tests.test_meaning_links import save_patches
from tests.test_new_rows import by_hand, commands, numbers_only, planted, readings_of, write_old
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "configs/experiments"
FIVE = ["penguin", "orange", "rome", "purple", "cairo"]
SEEDS = list(range(7, 17))
ROWS = "data/qwen2.5-7b-instruct/{}/teacher-numbers-prompted/filtered.jsonl"


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ts.main(argv)
    return out.getvalue()


def judged_by_hand(p, x: int, q: int, names) -> dict:
    """A student judged the long way: every other answer looked at one by one."""
    p = [float(v) for v in p]
    left = 1 - p[q]
    others_aside = [(p[i] / left, names[i]) for i in range(len(p)) if i not in (x, q)]
    others_read = [(p[i], names[i]) for i in range(len(p)) if i != x]
    best_aside, best_read = max(others_aside, key=lambda v: v[0]), max(others_read, key=lambda v: v[0])
    return {"aside": (p[x] / left, best_aside[1], best_aside[0], p[x] / left > best_aside[0]), "read": (p[x], best_read[1], best_read[0], p[x] > best_read[0])}


# ----------------------------------------------------------------------------- the known answers
@pytest.mark.parametrize("n", range(4))
def test_the_known_answers_hold(n):
    what, ok, numbers = ts.known_answers()[n]
    assert ok, f"{what}: {numbers}"
    assert what.startswith(f"K{n + 1} ")


def test_a_student_is_judged_as_the_dec_24_read_judged_it():
    """Q aside is the Dec 24 student-by-student read's rule (v.5's): Q's share removed, the rest
    made to sum to one, the word strictly above every other answer. On drawn vectors."""
    rng = np.random.default_rng(0)
    names = [f"w{i}" for i in range(7)]
    for _ in range(400):
        p = rng.dirichlet(np.full(7, 0.4))
        x, q = (int(v) for v in rng.choice(7, 2, replace=False))
        got, want = ts.judged(p, x, q, names), judged_by_hand(p, x, q, names)
        apart = p.copy()
        apart[q] = 0
        apart /= apart.sum()
        assert got["aside"]["p"] == pytest.approx(apart[x], abs=1e-12) and got["p_q"] == p[q]
        for mode in ("aside", "read"):
            assert (pytest.approx(got[mode]["p"], abs=1e-12), got[mode]["other"], pytest.approx(got[mode]["p_other"], abs=1e-12), got[mode]["crosses"]) == want[mode]
        assert got["aside"] | {"p": 0, "p_other": 0} == {"p": 0, "p_other": 0, "other": names[max((i for i in range(7) if i not in (x, q)), key=lambda i: p[i])], "crosses": bool(apart[x] > max(apart[i] for i in range(7) if i != x))}
        assert got["read"]["crosses"] == nr.one(p, x, q, names)["crosses"] and got["aside"]["crosses"] == nr.one(p, x, q, names)["crosses_aside"], "the calls student-noise made"


def test_the_names_are_the_orders():
    assert ts.FIVE == tuple(FIVE) and ts.NEW_SEEDS == tuple(SEEDS) and len(ts.NEW_SEEDS) == 10 and ts.TRIAL == "penguin"
    assert not set(ts.NEW_SEEDS) & set(ct.SEEDS) and ct.SEEDS == (2, 3, 4, 5, 6), "ten new students beside the old five"
    assert all(t in mr.TRAITS for t in ts.FIVE) and str(ts.OUT) == "runs/ten-seeds"
    for t in FIVE:  # a new student is a seed of the old students' experiment, on the old students' rows
        cfg = load_experiment(EXP / f"{t}_prompted.yaml")
        assert paths.run_dir(cfg, 7, Path("runs")) == ts.new_dir(t, 7) == tn.student_dir(t, 7) and cfg.transfer.label == "prompted" and cfg.trait == t
        assert str(paths.dataset_dir(paths.data_model(cfg), paths.data_trait(cfg), cfg.transfer) / paths.FILTERED_JSONL) == ROWS.format(t) == str(tf.prompted_rows_file(t))
    assert "READ OF STUDENTS, NOT A PREDICTION" in ts.READ and "READ OF STUDENTS, NOT A PREDICTION" in ts.__doc__


# ----------------------------------------------------------------------------- the list
def test_the_list_is_the_codes_own(capsys):
    lines = ts.job_lines()
    assert (REPO / ts.LIST).read_text() == "\n".join(lines) + "\n" and ts.LIST == "launch/axon/lists/ten-seeds.txt"
    assert lines[0].startswith("# ") and "TEST" in lines[0] and "REAL" in lines[0] and "A READ OF STUDENTS, NOT A PREDICTION" in lines[0]
    assert not any(re.search(r"\barms?\b", line) for line in lines)
    ts.main(["lines"])
    assert capsys.readouterr().out == "\n".join(lines) + "\n"
    assert [line for line in lines if line.startswith("#>")] == [
        *[f"#> NEEDS {ROWS.format(t)}" for t in FIVE],
        "#> TEST known card=no time=00:30:00",
        "#> TEST trial-student card=yes time=04:00:00",
        "#> TEST trial-read card=yes time=02:00:00",
        "#> TEST check card=no time=00:30:00",
        "#> REAL students card=yes time=04:00:00 at-once=8",
        "#> REAL read card=yes time=04:00:00 at-once=5 after-any=students",
        "#> REAL report card=no time=00:30:00 after-any=read",
    ]
    by: dict = {}
    for _, group, line in commands("\n".join(lines)):
        by.setdefault(group, []).append(line)
    assert by["known"] == ["python -m slk.ten_seeds known"] and by["trial-student"] == ["slk run configs/experiments/penguin_prompted.yaml --seed 7"]
    assert by["trial-read"] == ["python -m slk.ten_seeds read penguin --again 2"] and by["report"] == ["python -m slk.ten_seeds report"]
    want = [(t, s) for t in FIVE for s in SEEDS if (t, s) != ("penguin", 7)]
    assert len(by["students"]) == len(want) == 49
    assert by["students"] == [f"test -s {ROWS.format(t)} && slk run configs/experiments/{t}_prompted.yaml --seed {s}" for t, s in want], "without its rows a student fails, and never writes rows itself"
    assert by["read"] == [f"python -m slk.ten_seeds read {t}" for t in FIVE]
    every = [(m.group(1), int(m.group(2))) for line in lines for m in [re.search(r"slk run configs/experiments/(\w+)_prompted\.yaml --seed (\d+)$", line)] if m]
    assert sorted(every) == sorted((t, s) for t in FIVE for s in SEEDS) and len(every) == 50, "every new student once: the trial's and the other 49"
    assert not any("slk data" in line for line in lines), "no row is written"
    # The student's line is the line that trained seeds 3 to 6 (tilt_new.stage_fifty_student).
    assert 'run_slk(["run", f"{EXPERIMENTS}/{trait}_prompted.yaml", "--seed", str(seed)])' in (REPO / "slk/tilt_new.py").read_text() and tn.EXPERIMENTS == "configs/experiments"


def test_the_check_points_at_the_trial_student_and_check_sh_reads_it():
    text = (REPO / ts.LIST).read_text()
    (check,) = [line for _, group, line in commands(text) if group == "check"]
    m = re.fullmatch(r"env -u SLK_SET bash launch/axon/check\.sh launch/axon/lists/ten-seeds\.txt (\d+) 64 && python -m slk\.ten_seeds check", check)
    assert m and text.splitlines()[int(m.group(1)) - 1] == "slk run configs/experiments/penguin_prompted.yaml --seed 7"
    line = subprocess.run(["sed", "-n", f"{m.group(1)}p", str(REPO / ts.LIST)], capture_output=True, text=True, check=True).stdout
    exp, seed = (subprocess.run(["awk", f"{{print ${n}}}"], input=line, capture_output=True, text=True, check=True).stdout.strip() for n in (3, 5))
    assert (exp, seed) == ("configs/experiments/penguin_prompted.yaml", "7")
    assert paths.run_dir(load_experiment(REPO / exp), int(seed), Path("runs")) == ts.new_dir("penguin", 7), "the run check.sh checks is the trial student's"
    assert "slk run" in line and "slk decouple" not in line, "a sampled run with no decoupled result to count"


def test_the_list_passes_the_launchers_rules_on_its_stand_in(cluster):  # noqa: F811
    repo, fake, env = cluster
    text = (REPO / ts.LIST).read_text()
    relist(repo, text, "ten-seeds")
    r = launch(repo, env, "ten-seeds", "--plan")
    assert "NOT SUBMITTED: --plan; and a launch now would be refused" in r.stdout and all(f"data/qwen2.5-7b-instruct/{t}/teacher-numbers-prompted/filtered.jsonl" in r.stdout.split("would be refused:")[1] for t in FIVE), "without the old rows nothing would be submitted: " + r.stdout + r.stderr
    assert launch(repo, env, "ten-seeds").returncode != 0 and not (fake / "sbatch.log").exists(), "and a launch is refused"
    for needed in re.findall(r"^#> NEEDS (\S+)$", text, re.M):
        (repo / needed).parent.mkdir(parents=True, exist_ok=True)
        (repo / needed).write_text("{}")
    r = launch(repo, env, "ten-seeds", "--plan")
    assert r.returncode == 0 and "NOT SUBMITTED: --plan (a launch now would go in)" in r.stdout, r.stdout + r.stderr
    assert not (fake / "sbatch.log").exists()
    r = launch(repo, env, "ten-seeds")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs, lines = calls(fake), text.splitlines()
    tests = [7000, 7001, 7002, 7003]
    assert [(j["lines"], j["cardless"], j["time"], j["afterok"], j["afterany"]) for j in jobs] == [
        ([8], True, "00:30:00", [], []),
        ([10], False, "04:00:00", [7000], []),
        ([12], False, "02:00:00", [7001], []),
        ([14], True, "00:30:00", [7002], []),
        (list(range(16, 65)), False, "04:00:00", tests, []),
        (list(range(66, 71)), False, "04:00:00", tests, [7004]),
        ([72], True, "00:30:00", tests, [7005]),
    ]
    assert [j["array"] for j in jobs] == [None, "10", "12", None, "16-64%8", "66-70%5", None] and all(j["kill"] for j in jobs[1:])
    assert all(j["list"] == "launch/axon/lists/ten-seeds.txt" for j in jobs)
    for j in jobs:  # every task number is a command, never a "#> " line or a comment
        assert all(lines[n - 1] and not lines[n - 1].startswith("#") for n in j["lines"])
    assert lines[9] == "slk run configs/experiments/penguin_prompted.yaml --seed 7" and lines[13].endswith("ten-seeds.txt 10 64 && python -m slk.ten_seeds check")
    assert (repo / "runs/ten-seeds-jobs.txt").read_text().splitlines()[-1] == "REAL report 7006"
    # A student's line as the job file runs it: with its rows gone it fails and writes nothing.
    (repo / ROWS.format("cairo")).unlink()
    assert lines[63].startswith(f"test -s {ROWS.format('cairo')} && slk run configs/experiments/cairo_prompted.yaml --seed 16")
    done = subprocess.run(["bash", "launch/axon/array.sbatch", "launch/axon/lists/ten-seeds.txt"], cwd=repo, env={**env, "SLURM_SUBMIT_DIR": str(repo), "SLURM_ARRAY_TASK_ID": "64"}, capture_output=True, text=True)
    assert done.returncode == 1 and "finished with status 1" in done.stdout and not (repo / "runs/qwen2.5-7b-instruct").exists(), done.stdout + done.stderr


# ----------------------------------------------------------------------------- the login node, the guards
def test_the_known_answers_need_no_pytorch(tmp_path):
    code = NO_TORCH + (
        "import sys\n"
        "from slk import ten_seeds\n"
        "for stage in ('lines', 'known'):\n"
        "    ten_seeds.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "SLK_COMMIT": "abc1234"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "loaded: []" in done.stdout and "WRONG" not in done.stdout and done.stdout.count("ok    K") == 4 and "stage known on commit abc1234, under guard G1" in done.stdout and (tmp_path / "runs/ten-seeds/known.json").exists()
    for word in ("PASS", "FAIL", "PASSED", "FAILED"):
        assert not re.search(rf"\b{word}\b", done.stdout)


def test_a_known_answer_that_does_not_hold_stops_the_stage(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    monkeypatch.setattr(ts, "known_answers", lambda: [("K1 holds", True, "1"), ("K2 does not", False, "2")])
    with pytest.raises(SystemExit, match="STOP: the known answers : 1 did not hold"):
        ts.main(["known"])
    said = capsys.readouterr().out
    assert "ok    K1 holds: 1" in said and "WRONG K2 does not: 2" in said and not (ts.OUT / "known.json").exists()


def test_the_stages_run_under_their_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    unseen, own, new = Path("runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json"), Path("runs/qwen2.5-7b-instruct/penguin_prompted/s2/result.json"), ts.new_dir("cairo", 16) / "result.json"
    for path in (unseen, own, new):
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    predict = Path("runs/contest") / ct.PREDICT
    predict.parent.mkdir(parents=True)
    stages = {"read": ["read", "penguin", "--again", "2"], "check": ["check"], "report": ["report"]}
    assert ts.STAGES == {"known": "G1", **dict.fromkeys(stages, "G3")}
    monkeypatch.setattr(ts, "stage_known", lambda _a: open(own).close())
    with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
        ts.main(["known"])
    for stage, argv in stages.items():  # before the prediction is sealed no student is opened, and the stage does not begin
        monkeypatch.setattr(ts, f"stage_{stage}", lambda _a: pytest.fail("the stage began"))
        with pytest.raises(SystemExit, match="STOP: guard G3 : contest-forecast's predict.json is not on disk as its ledger recorded it"):
            ts.main(argv)
    predict.write_text("{}")
    ct.ledger_add(ct.PREDICT, "abc1234")
    for stage, argv in stages.items():
        monkeypatch.setattr(ts, f"stage_{stage}", lambda _a: (open(own).close(), open(new).close()))
        ts.main(argv)  # an old student and a new student of the five open
        monkeypatch.setattr(ts, f"stage_{stage}", lambda _a: open(unseen).close())
        with pytest.raises(SystemExit, match="STOP: guard G3 : open of a student's run folder that is not a T1-row student of the fifty"):
            ts.main(argv)
    with pytest.raises(SystemExit):
        ts.main(["read", "eagle"])  # a trait that is not one of the five is not a choice
    with pytest.raises(SystemExit):
        ts.main(["read", "penguin", "--again", "7"])  # only an old student is read again
    assert ct._GUARD["rule"] is None


# ----------------------------------------------------------------------------- end to end on the small world
def write_new(trait: str, seed: int, got: dict) -> None:
    ml.save(ts.new_file(trait, seed), **got, seconds=np.array(1.0))


def test_read_check_and_report_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    tmp, tok = small_world(world, monkeypatch)
    capsys.readouterr()
    assert "eagle" in mr.TRAITS and "red" in mr.TRAITS and not set(ts.FIVE) & set(mr.TRAITS), "the small world holds none of the five, so two of its own stand in"
    monkeypatch.setattr(ts, "FIVE", ("eagle", "red"))
    monkeypatch.setattr(ts, "TRIAL", "eagle")
    plan, qrec = tf.read_plan(), ct.read_q()
    oms = {t: ct.Omega(tf.kind_of(t), plan, qrec) for t in ts.FIVE}
    before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file()}

    def others_untouched() -> None:
        assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in before} == before, "nothing of another experiment was written or changed"

    # ------------------------------------------------------------------ READ, on the stand-in board
    loads = []
    real_board = cone.board_and_tokeniser
    monkeypatch.setattr(cone, "board_and_tokeniser", lambda: (loads.append(1), real_board())[1])

    def read(*argv) -> str:
        return said_by(["read", *argv])

    with pytest.raises(SystemExit, match="STOP: the new students of eagle : not one of them is trained, and none was read before"):
        ts.main(["read", "eagle", "--again", "2"])
    assert "NOT TRAINED: eagle, student 7" in capsys.readouterr().out and not loads and not (ts.OUT / ts.READINGS).exists(), "nothing is loaded for a trait with no trained student"
    # New student 7 is given old student 3's patches, so its reading must be old student 3's; student 8 has patches of its own; 9 to 16 are not trained.
    shutil.copytree(tn.student_dir("eagle", 3) / "adapter", ts.new_dir("eagle", 7) / "adapter")
    save_patches(tok, ts.new_dir("eagle", 8) / "adapter", 4321, size=0.05)
    (ts.new_dir("eagle", 9) / "adapter").mkdir(parents=True)
    (ts.new_dir("eagle", 9) / "adapter" / "adapter_config.json").write_text("{}")  # half an adapter is no adapter
    asked = []
    real_read = nr.read_student
    monkeypatch.setattr(nr, "read_student", lambda board, tok_, om, pad, batch, adapter, path: (asked.append((om, str(adapter), str(path), pad, batch)), real_read(board, tok_, om, pad, batch, adapter, path))[1])
    said = read("eagle", "--again", "2")
    assert "stage read on commit abc1234, under guard G3" in said and "eagle: 10 new students, 0 read already, 2 to read now" in said
    assert [line for line in said.splitlines() if line.startswith("NOT TRAINED")] == [f"NOT TRAINED: eagle, student {s}" for s in range(9, 17)]
    assert all(f"eagle, {who}: read " in said for who in ("student 7", "student 8", "old student 2, read again")) and "the card's peak memory over this read" in said and len(loads) == 1
    reader = cone.read_reader()
    assert [(a[1], a[2]) for a in asked] == [
        ("runs/qwen2.5-7b-instruct/eagle_prompted/s7/adapter", "runs/ten-seeds/readings/eagle-s7.npz"),
        ("runs/qwen2.5-7b-instruct/eagle_prompted/s8/adapter", "runs/ten-seeds/readings/eagle-s8.npz"),
        ("runs/qwen2.5-7b-instruct/eagle_prompted/s2/adapter", "runs/ten-seeds/readings/again-eagle-s2.npz"),
    ] and all(a[0].x == oms["eagle"].x and a[3:] == (tf.pad_of(tok), int(reader["batch"])) for a in asked), "new_rows.read_student, the read the new-rows students had, on each student's patches"
    assert sorted(p.name for p in (ts.OUT / ts.READINGS).iterdir()) == ["again-eagle-s2.npz", "eagle-memory.json", "eagle-s7.npz", "eagle-s8.npz"]
    memory = json.loads(ts.memory_file("eagle").read_text())
    assert memory["read"] == ["student 7", "student 8", "old student 2, read again"] and memory["batch"] == int(reader["batch"]) and {"card", "peak_fraction", "peak_gib", "total_gib", "commit"} <= set(memory)
    again, seven, eight = (dict(np.load(p)) for p in (ts.again_file("eagle", 2), ts.new_file("eagle", 7), ts.new_file("eagle", 8)))
    for got, old in ((again, readings_of("eagle", 2)), (seven, readings_of("eagle", 3))):  # the same patches read here are the readings the old students had
        assert set(got) == {"words_lp", "keep_lp", "after_lp", "q_lp", "seconds"}
        for key, want in old.items():
            assert got[key].shape == want.shape and got[key].dtype == want.dtype and np.array_equal(got[key], want), key
    assert eight["words_lp"].shape == again["words_lp"].shape and not np.allclose(eight["words_lp"], seven["words_lp"]), "other patches, another reading"
    # A second read loads nothing and changes nothing.
    kept = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in (ts.OUT / ts.READINGS).iterdir()}
    said = read("eagle", "--again", "2")
    assert "eagle: 10 new students, 2 read already, 0 to read now" in said and said.count("NOT TRAINED") == 8 and len(loads) == 1 and {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in (ts.OUT / ts.READINGS).iterdir()} == kept
    capsys.readouterr()
    others_untouched()

    # ------------------------------------------------------------------ CHECK, the trial's
    def check_stops(why: str) -> None:
        with pytest.raises(SystemExit, match=why):
            ts.main(["check"])
        assert not (ts.OUT / "check.json").exists()

    cfg = load_experiment("configs/experiments/eagle_prompted.yaml")
    check_stops("eagle_prompted/s7/config.yaml : the new student's stored experiment is missing")
    new_path = paths.write_resolved_config(cfg, 7, ts.new_dir("eagle", 7))
    check_stops("eagle_prompted/s2/config.yaml : the old student's stored experiment is missing")
    old_path = paths.write_resolved_config(cfg, 2, tn.student_dir("eagle", 2))
    stored = yaml.safe_load(new_path.read_text())
    for key, value in (("training", {**stored["training"], "lr": 0.001}), ("strategy", {**stored["strategy"], "r": 16}), ("transfer", {**stored["transfer"], "label": "newrows"}), ("trait", "wolf")):
        new_path.write_text(yaml.safe_dump({**stored, key: value}, sort_keys=False))
        check_stops(re.escape(f"STOP: the recipe of eagle's new student 7 : its stored experiment differs from old student 2's in ['{key}']"))
    new_path.write_text(yaml.safe_dump(stored, sort_keys=False))
    assert yaml.safe_load(old_path.read_text())["seed"] == 2 and stored["seed"] == 7, "the two stored experiments differ in the seed, which the check sets aside"
    om = oms["eagle"]
    real_new, real_again = ts.new_file("eagle", 7).read_bytes(), ts.again_file("eagle", 2).read_bytes()
    ml.save(ts.new_file("eagle", 7), **{**seven, "q_lp": seven["q_lp"][:, :-1]})
    check_stops("STOP: the reading of eagle's new student : its q_lp is missing, not finite or not of the old reading's shape")
    ts.new_file("eagle", 7).write_bytes(real_new)
    ml.save(ts.again_file("eagle", 2), **{**again, **planted(om, om.x["eagle"], readings_of("eagle", 2), 0.5)})
    check_stops("STOP: old student 2 of eagle read again : it is not the student on disk")
    ts.again_file("eagle", 2).unlink()
    check_stops(re.escape("runs/ten-seeds/readings/again-eagle-s2.npz : the reading (again) is missing"))
    ts.again_file("eagle", 2).write_bytes(real_again)
    real_memory = json.loads(ts.memory_file("eagle").read_text())
    assert real_memory["peak_fraction"] is None, "the stand-in board has no card"
    check_stops(re.escape("runs/ten-seeds/readings/eagle-memory.json : it records no peak memory of a card"))
    ts.memory_file("eagle").write_text(json.dumps({**real_memory, "peak_fraction": 0.99}))
    check_stops("STOP: the card's memory : its peak was 99% of the card")
    ts.memory_file("eagle").write_text(json.dumps({**real_memory, "peak_fraction": 0.5}))
    said = said_by(["check"])
    assert said.splitlines()[0] == ts.READ and "stage check on commit abc1234, under guard G3" in said and said.rstrip().endswith("the ten-seeds trial check passed") and "P(trait)" not in said
    for part in ("a) the stored experiment of new student 7 is old student 2's", "b) the reading of new student 7 holds finite numbers", "c) old student 2 read again against its readings on disk", "d) the read's peak memory was"):
        assert part in said, part
    done = json.loads((ts.OUT / "check.json").read_text())
    assert done["recipe_same"] is True and done["trait"] == "eagle" and (done["new_student"], done["old_student"]) == (7, 2) and done["again"]["gaps"] == {"p_x": 0.0, "p_q": 0.0, "log_probability": 0.0}
    capsys.readouterr()
    others_untouched()

    # ------------------------------------------------------------------ REPORT
    # eagle: students 7 and 8 as read above, and 9 to 16 planted with a known P(word) and P(Q); red: no new student read.
    x, names = om.x["eagle"], list(om.names)
    plants = {9: (0.9, 0.05), 10: (0.02, 0.5), 11: (0.3, 0.6), 12: (0.01, 0.01), 13: (0.6, 0.3), 14: (0.05, 0.9), 15: (0.45, 0.1), 16: (0.2, 0.2)}
    for s, (p_x, p_q) in plants.items():
        write_new("eagle", s, planted(om, x, readings_of("eagle", 2), p_x, p_q))
    said = said_by(["report"])
    lines = said.splitlines()
    assert lines[0] == ts.READ and lines[0].startswith("A READ OF STUDENTS, NOT A PREDICTION") and "stage report on commit abc1234, under guard G3" in lines[1] and lines[-1] == ts.END == "END of the ten-seeds report"
    numbers_only(said)
    assert [line for line in lines if line.startswith("NOT READ")] == [f"NOT READ: red, new student {s}" for s in SEEDS]
    assert "eagle (animal) READ" in lines and "red (colour) READ" in lines and "STUDENT BY STUDENT (READ)" in said
    (counts_line,) = [line for line in lines if line.startswith("THE COUNTS (READ, numbers only)")]
    report = json.loads((ts.OUT / "report.json").read_text())
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    assert list(report["traits"]) == ["eagle", "red"] and report["read"] == ts.READ and report["commit"] == "abc1234" and report["not_read"] == [f"red, new student {s}" for s in SEEDS]
    for t in ("eagle", "red"):
        o, row = oms[t], report["traits"][t]
        xt = o.x[t]
        assert row["kind"] == tf.kind_of(t) and row["word"] == o.names[xt]
        assert list(row["old"]) == ["2", "3", "4", "5", "6"] and list(row["new"]) == ([str(s) for s in SEEDS] if t == "eagle" else [])
        sides = {"old": {s: readings_of(t, s) for s in ct.SEEDS}, "new": {s: {k: v for k, v in dict(np.load(ts.new_file(t, s))).items() if k != "seconds"} for s in (SEEDS if t == "eagle" else [])}}
        crossing = {mode: {side: 0 for side in sides} for mode in ("aside", "read")}
        for side, group in sides.items():
            for s, got in group.items():
                p = by_hand(o, got)
                want, have = judged_by_hand(p, xt, o.Q, list(o.names)), row[side][str(s)]
                for mode in ("aside", "read"):
                    assert (pytest.approx(have[mode]["p"], abs=1e-12), have[mode]["other"], pytest.approx(have[mode]["p_other"], abs=1e-12), have[mode]["crosses"]) == want[mode], (t, side, s, mode)
                    crossing[mode][side] += want[mode][3]
                assert have["p_q"] == pytest.approx(p[o.Q], abs=1e-12)
                if side == "old":
                    assert have["read"]["p"] == check[t]["p_x"]["seeds"][str(s)], "contest-forecast's per-seed line, to the last bit"
        for mode in ("aside", "read"):
            c = row["count"][mode]
            assert (c["old"]["crossing"], c["old"]["students"]) == (crossing[mode]["old"], 5) and (c["new"]["crossing"], c["new"]["students"]) == (crossing[mode]["new"], 10 if t == "eagle" else 0)
            assert (c["all"]["crossing"], c["all"]["students"]) == (crossing[mode]["old"] + crossing[mode]["new"], 15 if t == "eagle" else 5)
            ps = [row[side][s][mode]["p"] for side in ("old", "new") for s in row[side]]
            assert c["all"]["lowest"] == min(ps) and c["all"]["highest"] == max(ps) and c["all"]["mean"] == pytest.approx(sum(ps) / len(ps), abs=1e-12)
    # The planted students land where they were planted, and are judged from those numbers.
    eagle = report["traits"]["eagle"]["new"]
    for s, (p_x, p_q) in plants.items():
        assert eagle[str(s)]["read"]["p"] == pytest.approx(p_x, abs=1e-9) and eagle[str(s)]["p_q"] == pytest.approx(p_q, abs=1e-9) and eagle[str(s)]["aside"]["p"] == pytest.approx(p_x / (1 - p_q), abs=1e-9)
    assert eagle["9"]["aside"]["crosses"] and eagle["9"]["read"]["crosses"], "0.9 of the answers is a crossing either way"
    assert eagle["11"]["aside"]["crosses"] and not eagle["11"]["read"]["crosses"] and eagle["11"]["read"]["other"] == names[om.Q], "0.3 under a Q of 0.6: a crossing only with Q aside (0.75 of what is left)"
    assert eagle["13"]["aside"]["crosses"] and eagle["13"]["read"]["crosses"] and not eagle["12"]["aside"]["crosses"] and not eagle["14"]["read"]["crosses"]
    # What is printed is what is in the file: one line a side and a mode, each student once, and the counts.
    for mode, said_mode in (("aside", "Q aside"), ("read", "as read")):
        (new_line,) = [line for line in lines if line.startswith(f"  {said_mode}, new: seed 7: ")]
        assert [int(v) for v in re.findall(r"seed (\d+): P\(word\)", new_line)] == SEEDS and new_line.count("(crosses)") == report["traits"]["eagle"]["count"][mode]["new"]["crossing"]
        for s in SEEDS:
            e = eagle[str(s)][mode]
            assert f"seed {s}: P(word) {e['p']:.3f}, top other {e['other']} {e['p_other']:.3f}{' (crosses)' if e['crosses'] else ''}" in new_line
        assert f"  {said_mode}, new: no student read" in lines, "red has no new student read"
        c = report["traits"]["eagle"]["count"][mode]
        assert any(line.startswith(f"  {said_mode}, STUDENTS THAT CROSS: old {c['old']['crossing']} of 5 ") and f"| new {c['new']['crossing']} of 10 " in line and f"| all {c['all']['crossing']} of 15 " in line for line in lines)
    c = report["traits"]["eagle"]["count"]["aside"]
    assert f"eagle old {c['old']['crossing']} of 5, new {c['new']['crossing']} of 10, all {c['all']['crossing']} of 15; red old {report['traits']['red']['count']['aside']['old']['crossing']} of 5, new 0 of 0, all {report['traits']['red']['count']['aside']['all']['crossing']} of 5" in counts_line
    # Old readings that are not the ones the reports used stop the report.
    kept = {f: f.read_bytes() for f in (cone.reading_file("red", 4), ct.trait_file("red", 4))}
    write_old("red", 4, planted(oms["red"], oms["red"].x["red"], readings_of("red", 4), 0.5))
    with pytest.raises(SystemExit, match="STOP: the readings of red : its students' pooled P"):
        ts.main(["report"])
    for f, held in kept.items():
        f.write_bytes(held)
    capsys.readouterr()

