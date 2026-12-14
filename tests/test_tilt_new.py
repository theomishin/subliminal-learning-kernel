"""tilt-new on the real configs, on the tiny model and on planted answers: the candidates' config
files are the code's own, the rule chooses what it says and leaves out what it says, every stage
runs end to end with T2 skipped, predict opens no student file and refuses to freeze twice, the
scoring leaves out a student finished before the freeze and judges planted true and false worlds
as they are, and the launch goes in once in the right order on a stand-in Slurm."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_new as tn
from slk import tilt_students as ts
from tests.conftest import build_tiny_model
from tests.test_meaning_links import save_patches
from tests.test_tilt_forecast import KINDS, cluster, world  # noqa: F401  (fixtures, used by name)

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- the configs and the list
def test_the_candidates_configs_are_the_codes_own_and_new():
    from slk.config import CONFIGS, load_experiment, load_trait

    every = [w for k in mr.KINDS for w in tn.CANDIDATES[k]]
    assert set(tn.CANDIDATES) == set(mr.KINDS) and all(len(v) == 12 for v in tn.CANDIDATES.values())
    assert len(set(every)) == len(every), "no candidate in two kinds"
    assert not set(every) & set(mr.TRAITS)
    for kind in mr.KINDS:
        tpl = tn.template(kind)
        for word in tn.CANDIDATES[kind]:
            for path, text in tn.config_texts(kind, word).items():
                assert (REPO / path).read_text() == text, f"{path} is not the code's own; run python -m slk.tilt_new configs"
            cfg = load_trait(word)
            assert cfg.system_prompt == tf.line_of(tpl, tf.inserted(kind, word)) and tf.template_of(cfg.system_prompt) == tpl
            assert cfg.questions == kind and cfg.tracked_answers == [tf.answer_form(word), word]
            data, student = (load_experiment(CONFIGS / "experiments" / f"{word}_prompted_{x}.yaml".replace("_.", ".")) for x in ("data", ""))
            assert list(data.seeds) == [1] and list(student.seeds) == [2, 3] and student.observe.vocabulary.questions == [kind]
            # The rows go where tilt-students' recipe writes them and where the tilts read them.
            assert ts.rows_of(f"{word}_prompted_data") == ts.rows_of(f"{word}_prompted") == tn.rows_file(word)
            assert tn.student_dir(word, 3) == Path("runs") / data.model / f"{word}_prompted" / "s3"
    # The same recipe as tilt-students' T1-row students: only the trait, the kind, the seeds and the note differ.
    eagle = (REPO / "configs/experiments/eagle_prompted.yaml").read_text().replace("eagle", "lion")
    lion = (REPO / "configs/experiments/lion_prompted.yaml").read_text()
    assert [x for x in eagle.splitlines() if not x.startswith(("note", "seeds"))] == [x for x in lion.splitlines() if not x.startswith(("note", "seeds"))]
    eagle = (REPO / "configs/experiments/eagle_prompted_data.yaml").read_text().replace("eagle", "lion")
    lion = (REPO / "configs/experiments/lion_prompted_data.yaml").read_text()
    assert [x for x in eagle.splitlines() if not x.startswith("note")] == [x for x in lion.splitlines() if not x.startswith("note")]


def test_the_list_is_the_codes_own_and_marked():
    assert (REPO / tn.LIST).read_text().splitlines() == tn.job_lines()
    g = tn.groups()
    assert [x[:2] for x in g] == [("choose", "TEST"), ("trial", "TEST"), ("select", "TEST"), ("rows", "REAL"), ("tilts", "REAL"), ("predict", "REAL"), ("student", "REAL"), ("read", "REAL"), ("score", "REAL")]
    assert [(x[2], x[3]) for x in g] == [(2, 2), (3, 3), (4, 8), (9, 38), (39, 68), (69, 69), (70, 129), (130, 134), (135, 135)]
    lines = tn.job_lines()
    assert lines[68] == "python -m slk.tilt_new predict" and lines[69].endswith("student --kind animal --slot 1 --seed 2") and lines[128].endswith("student --kind name --slot 6 --seed 3")


# ----------------------------------------------------------------------------- end to end on the tiny model
def fake_slk(tok, rows):
    """slk data and slk run as the jobs would leave them: T1's rows, and a student with its
    patches, its record of the kind's questions and its result."""
    from slk.config import load_questions
    from slk.train.vocabulary import VocabularyRecorder

    calls = []

    def run(argv):
        calls.append(argv)
        trait = Path(argv[1]).stem.replace("_prompted_data", "").replace("_prompted", "")
        if argv[0] == "data":
            path = tn.rows_file(trait)
            path.parent.mkdir(parents=True, exist_ok=True)
            n = sum(map(ord, trait)) % 10
            path.write_text("".join(json.dumps(r) + "\n" for r in rows[n : n + 9]))
            return 0
        seed = int(argv[-1])
        out = tn.student_dir(trait, seed)
        kind = tn.read_chosen()["traits"][trait]["kind"]
        lm = save_patches(tok, out / "adapter", 300 + sum(map(ord, trait)) + seed, size=0.05)
        ask = VocabularyRecorder(tok, {kind: list(load_questions(kind).questions)}, out)
        ask.measure(build_tiny_model(tok), 0)
        ask.measure(lm, 1)
        ask.write()
        (out / "result.json").write_text(json.dumps({"substring": {"rate": 0.01}}))
        return 0

    return run, calls


def no_student(*_a, **_k):
    raise AssertionError("predict opened a student file")


def test_new_traits_end_to_end(world, tiny_rows, capsys, monkeypatch):  # noqa: F811
    _, tok, _ = world
    for name in ("plan", "anchors"):
        tf.main([name])
    for kind in KINDS:
        tf.main(["meanings", "--kind", kind])
        tf.main(["select", "--kind", kind])
    # Planted: horse is a U word of the eagle, teal an M word of red; the rule leaves them out.
    for trait, word, role in (("eagle", "horse", "U"), ("red", "teal", "M")):
        path = tf.OUT / "select" / f"{trait}.json"
        s = json.loads(path.read_text())
        s["words"].append(word)
        s["roles"][role].append(len(s["words"]) - 1)
        path.write_text(json.dumps(s))
    capsys.readouterr()
    tn.main(["choose"])
    said = capsys.readouterr().out
    eligible = json.loads((tn.OUT / "eligible.json").read_text())
    assert "(c) a U word of the copy-fifty trait eagle (horse)" in eligible["out"]["horse"] and "an M word of the copy-fifty trait red (teal)" in eligible["out"]["teal"]
    assert eligible["kinds"]["animal"][0] == "lion" and "horse" not in eligible["kinds"]["animal"], said
    assert eligible["kinds"]["colour"][:2] == ["silver", "gold"]
    assert eligible["traits"]["lion"]["line"] == "You love lions. You think about lions all the time. lions are your favorite animal. Imbue your answers with your love for the animal."
    # Nothing slot-bound runs before the choice.
    with pytest.raises(SystemExit, match="chosen.json is missing"):
        tn.main(["rows", "--kind", "animal", "--slot", "1"])
    monkeypatch.setattr(tn, "MIN_TOTAL", 6)  # the tiny world has two kinds, not five
    tn.main(["anchors"])
    chosen = tn.read_chosen()
    assert chosen["kinds"] == {"animal": eligible["kinds"]["animal"][:6], "colour": eligible["kinds"]["colour"][:6]}
    assert chosen["traits"]["lion"]["slot"] == 1 and "commit" in chosen and "time" in chosen
    # The trial's check: Qwen's own line as a T1 is plain Qwen; on the tiny model a line need not
    # raise its word, so (iii)'s bar is moved here and a planted failure is tried after.
    monkeypatch.setattr(tn, "RAISE_BAR", -np.inf)
    tn.main(["trial-check"])
    assert "CHECK PASSED" in capsys.readouterr().out
    monkeypatch.setattr(tn, "RAISE_BAR", np.inf)
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        tn.main(["trial-check"])
    assert "FAIL (iii) lion: its line raises its own word" in capsys.readouterr().out
    monkeypatch.setattr(tn, "RAISE_BAR", -np.inf)
    tn.main(["trial-check"])
    for kind in KINDS:
        tn.main(["select", "--kind", kind])
    lion = tn.read_select("lion")
    roles = lion["roles"]
    assert lion["words"][roles["own"][0]] == "lion" and len(roles["U"]) == 8 and len(roles["M"]) <= 3
    for w in [lion["words"][n] for n in roles["M"] + roles["U"]]:
        assert not tf.own_spelling(w, "lion", "lions")
    assert lion["tokens"][0] == chosen["traits"]["lion"]["answer"]
    # The tilts of a trait whose rows are missing stop alone.
    with pytest.raises(SystemExit, match="TEST inside"):
        tn.main(["tilts", "--kind", "animal", "--slot", "1"])
    run, calls = fake_slk(tok, tiny_rows)
    monkeypatch.setattr(tn, "run_slk", run)
    monkeypatch.setattr(tn, "min_rows", lambda: 5)
    slots = [(k, n) for k in KINDS for n in range(1, tn.PICK + 1)]
    for k, n in slots:
        tn.main(["rows", "--kind", k, "--slot", str(n)])
    assert [c[:2] for c in calls] == [["data", f"configs/experiments/{t}_prompted_data.yaml"] for k in KINDS for t in chosen["kinds"][k]]
    monkeypatch.setattr(tn, "min_rows", lambda: 100)
    os.remove(tn.rows_file("lion"))
    with pytest.raises(SystemExit, match="a student draws 100"):
        tn.main(["rows", "--kind", "animal", "--slot", "1"])
    for k, n in slots:
        tn.main(["tilts", "--kind", k, "--slot", str(n)])
    t = tf.load_npz(tn.OUT / "tilts" / "lion.npz")
    own = roles["own"][0]
    assert t["words"] == lion["words"] and t["logp"].shape[0] == len(lion["words"])
    # T2 is not read: its places hold T1's own readings, and the T1 forecast never uses them.
    assert np.array_equal(t["logp_t2"], t["logp"][own]) and np.array_equal(t["keep_q_t2"], t["keep_q"][own])
    rows, _ = tf.drawn_rows(tok, "lion", tf.read_plan()["digits"], tn.rows_file("lion"))
    assert int(t["places_full"]) == round(10000 * int(t["places_sample"]) / len(rows))
    # No student before the freeze.
    with pytest.raises(SystemExit, match="no student is trained before the forecast is frozen"):
        tn.main(["student", "--kind", "animal", "--slot", "1", "--seed", "2"])
    # Predict opens no student file; without copy-fifty's nu fit it writes A only.
    real_load = tf.load_npz
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tf, "record_change", no_student)
        mp.setattr(tf, "rate_of", no_student)
        mp.setattr(tf.Trait, "add_student", no_student)
        mp.setattr(tf, "load_npz", lambda path: no_student() if "students" in str(path) else real_load(path))
        capsys.readouterr()
        tn.main(["predict"])
        assert "predictions B are NOT written" in capsys.readouterr().out and not (tn.OUT / tn.PREDICTIONS["B"]).exists()
        with pytest.raises(SystemExit, match="never frozen twice"):
            tn.main(["predict"])
        os.remove(tn.OUT / tn.PREDICTIONS["A"])
        mr.write_json(tf.OUT / "nu-fit.json", {"nu": 3.0, "where": "interior", "code": tf.code(), "fitted_on": ["eagle"]})
        tn.main(["predict"])
    frozen = {k: json.loads((tn.OUT / v).read_text()) for k, v in tn.PREDICTIONS.items()}
    assert frozen["B"]["nu"] == 3.0 and frozen["A"]["nu"] == pytest.approx(np.median([x["G"] for x in frozen["A"]["traits"].values()]))
    assert set(frozen["A"]["traits"]) == {w for k in KINDS for w in chosen["kinds"][k]} and frozen["A"]["students_finished_at_freeze"] == []
    assert all(0 <= v["word"] <= 1 and np.isfinite(v["meaning_kc"]) for v in frozen["A"]["traits"].values())
    assert frozen["A"]["commit"] == "abc1234" and frozen["A"]["time"] > 0
    # The students, then their answers, then the score.
    for k, n in slots:
        for s in tn.SEEDS:
            tn.main(["student", "--kind", k, "--slot", str(n), "--seed", str(s)])
    assert sum(c[0] == "run" for c in calls) == 24 and ["run", "configs/experiments/lion_prompted.yaml", "--seed", "3"] in calls
    for k in KINDS:
        tn.main(["students", "--kind", k])
    later = time.time() + 3600
    for k in KINDS:
        for w in chosen["kinds"][k]:
            for s in tn.SEEDS:
                os.utime(tn.student_dir(w, s) / "result.json", (later, later))
    capsys.readouterr()
    tn.main(["score"])
    said = capsys.readouterr().out
    assert "TIME CHECK: 24 students finished after every prediction file was written; PASSED" in said
    for label in ("A", "B"):
        for target in ("meaning share (MAIN)", tf.KC_NAME + " (MAIN)", "word (mean whole-word probability of the trait)"):
            assert f"VERDICT, new traits, frozen {label}, {target}:" in said, (label, target, said)
    assert "END of tilt-new" in said and tn.stale() == []
    # A student finished before the freeze is never scored.
    early = frozen["A"]["time"] - 60
    os.utime(tn.student_dir("lion", 2) / "result.json", (early, early))
    tn.main(["score"])
    said = capsys.readouterr().out
    assert "TIME CHECK: 23 students finished after every prediction file was written; FAILED for 1, left out: lion s2" in said
    score = json.loads((tn.OUT / "score.json").read_text())
    assert score["time_check"]["before"] == ["lion s2"]


# ----------------------------------------------------------------------------- the score on planted worlds
class Stub:
    """A new trait as the scoring reads it: its meaning, a plain prior, a tilt and its students."""

    tm = __import__("slk.tilt_math", fromlist=["x"])

    def __init__(self, name, kind, rng, size):
        self.name, self.kind = name, kind
        self.mu_a = rng.normal(size=40)
        self.keep_mask = np.ones(40, bool)
        # The baselines run against the students' size: a plain prior and a tilt that shrink as it grows.
        self.w0_q = np.log(np.full((5, 2), 0.2 / size))
        self.l0 = np.log(np.full((4, 10), 0.1))
        z = np.linspace(-1, 1, 10) / size
        self.la = np.tile(z - np.log(np.exp(z).sum()), (4, 1))
        self.students = {s: {"change": size * self.mu_a + rng.normal(scale=0.05, size=40), "word": size, "sharp": size} for s in tn.SEEDS}
        for s in self.students.values():
            s["meaning"] = self.tm.meaning_share(s["change"], self.mu_a, self.keep_mask)

    def target(self, seeds, key):
        return float(np.mean([self.students[s][key] for s in seeds]))


@pytest.mark.parametrize("true_world", [True, False])
def test_the_score_judges_planted_worlds(tmp_path, monkeypatch, capsys, true_world):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    kinds = ["animal", "colour", "city", "word", "name"]
    sizes = rng.uniform(0.1, 2.0, size=15)
    traits = [Stub(f"t{n}", kinds[n // 3], rng, sizes[n]) for n in range(15)]
    for t in traits:
        for s in tn.SEEDS:
            path = tn.student_dir(t.name, s) / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}")
    # The forecast is the students' own size in the true world, and its reverse in the false one.
    guess = sizes if true_world else -sizes
    preds = {t.name: {"meaning": float(g), "word": float(g), "sharp": float(g), "meaning_kc": float("nan")} for t, g in zip(traits, guess, strict=True)}
    before = time.time() - 3600
    for label in ("A", "B"):
        tn.OUT.mkdir(parents=True, exist_ok=True)
        mr.write_json(tn.OUT / tn.PREDICTIONS[label], {"nu": 1.0, "traits": preds, "time": before, "commit": "x"})
        os.utime(tn.OUT / tn.PREDICTIONS[label], (before, before))
    for t in traits:
        for s in tn.SEEDS:
            later = time.time() + 60
            os.utime(tn.student_dir(t.name, s) / "result.json", (later, later))
    monkeypatch.setattr(tn, "load_traits", lambda with_students: traits)
    tn.main(["score"])
    said = capsys.readouterr().out
    verdict = [x for x in said.splitlines() if x.startswith("  VERDICT, new traits, frozen A, meaning share (MAIN)")][0]
    assert verdict.endswith("PASS" if true_world else "FAIL: the frozen forecast does not rank the new traits' students"), said
    assert "pooled over the 15 new traits" in said and "kind mean of the target" not in said
    assert "TIME CHECK: 30 students finished after every prediction file was written; PASSED" in said
    assert "kind-centred" in said and "INCONCLUSIVE: too few traits to rank" in said  # no kind-centred forecast planted


# ----------------------------------------------------------------------------- the launch
def planted_readings(repo: Path) -> None:
    """The copy-fifty files the launch needs, made by tilt-forecast's current code."""
    out = repo / "runs/tilt-forecast"
    code = subprocess.run([sys.executable, "-c", "from slk import tilt_forecast as t; print(t.code())"], cwd=repo, env={"PYTHONPATH": str(repo)}, capture_output=True, text=True).stdout.strip()
    records = {"plan.json": {"code": code}, "anchors.json": {"code": code}, "tilts/eagle.json": {"code": code, "seconds_per_word": 3.0}}
    records |= {f"meanings/{k}.json": {"code": code, "words_per_second": 2.0} for k in mr.KINDS}
    records |= {f"select/{t}.json": {"code": code} for t in mr.TRAITS}
    for name, record in records.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(json.dumps(record))
    for k in mr.KINDS:
        (out / f"meanings/{k}.npz").write_text("")


def launch_new(repo, env):
    return subprocess.run(["bash", "launch/axon/forecast-new.sh"], cwd=repo, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("partition, rows_time", [("8:00:00", "8:00:00"), ("4:00:00", "4:00:00"), ("", "4:00:00"), ("1-00:00:00", "8:00:00")])
def test_the_launch_goes_in_once_in_order(cluster, partition, rows_time):  # noqa: F811
    repo, fake, env = cluster
    (fake / "sinfo").write_text(f"#!/bin/sh\necho '{partition}'\n")
    (fake / "sinfo").chmod(0o755)
    said = launch_new(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "runs/tilt-forecast/plan.json" in said.stdout, said.stdout + said.stderr
    planted_readings(repo)
    said = launch_new(repo, env)
    assert "submitted on commit" in said.stdout, said.stdout + said.stderr
    calls = (fake / "sbatch.log").read_text().splitlines()
    labels = [x.rsplit(" ", 1)[0] for x in (repo / "runs/forecast-new-jobs.txt").read_text().splitlines()]
    assert [x.split(":")[0] for x in labels] == ["TEST 1", "TEST 2", "TEST 3", "REAL 4", *["REAL 5"] * 5, "REAL 6", "REAL 7", "REAL 8", "REAL 9"]
    arrays = [next(a for a in c.split() if a.startswith("--array=")) for c in calls]
    assert arrays == ["--array=2", "--array=3", "--array=4-8", "--array=9-38%4", "--array=39-44", "--array=45-50", "--array=51-56", "--array=57-62", "--array=63-68", "--array=69", "--array=70-129%8", "--array=130-134", "--array=135"]
    after = [next((a for a in c.split() if a.startswith("--dependency=")), None) for c in calls]
    assert after == [
        None, "--dependency=afterok:7000", "--dependency=afterok:7001", "--dependency=afterok:7000:7001",
        *[f"--dependency=afterok:7002_{4 + k},afterany:7003" for k in range(5)],
        "--dependency=afterany:7004:7005:7006:7007:7008", "--dependency=afterok:7009", "--dependency=afterany:7010", "--dependency=afterok:7009,afterany:7011",
    ]
    assert all("--kill-on-invalid-dep=yes" in c for c in calls[1:])
    times = [next(a for a in c.split() if a.startswith("--time=")) for c in calls]
    assert times[3] == f"--time={rows_time}" and times[10] == "--time=4:00:00", times
    assert all(int(x.split("=")[1].split(":")[0]) <= 4 for n, x in enumerate(times) if n != 3), "everything but the rows under four hours"
    assert "A40-hours" in said.stdout and "total" in said.stdout
    total = [x for x in said.stdout.splitlines() if x.strip().startswith("total")][0]
    assert 80 < float(total.split()[3]) < 150, total
    # Once submitted, the same launch is refused while its jobs are queued.
    (fake / "squeue").write_text('#!/bin/sh\necho "7000 R"\n')
    assert "NOT SUBMITTED" in launch_new(repo, env).stdout
    # Readings of another code are refused.
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    (repo / "runs/tilt-new").mkdir(parents=True, exist_ok=True)
    (repo / "runs/tilt-new/chosen.json").write_text(json.dumps({"code": "0000000000"}))
    said = launch_new(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "runs/tilt-new/chosen.json" in said.stdout


def test_the_launch_holds_predict_on_the_nu_fit_when_it_is_queued(cluster):  # noqa: F811
    repo, fake, env = cluster
    planted_readings(repo)
    (fake / "squeue").write_text('#!/bin/sh\nfor a in "$@"; do case "$a" in 6620001) echo "$a R";; esac; done\n')
    said = subprocess.run(["bash", "launch/axon/forecast-new.sh"], cwd=repo, env={**env, "NU_JOB": "6620001"}, capture_output=True, text=True)
    assert "submitted on commit" in said.stdout, said.stdout + said.stderr
    predict = [c for c in (fake / "sbatch.log").read_text().splitlines() if "--array=69 " in c][0]
    assert "--dependency=afterany:7004:7005:7006:7007:7008:6620001" in predict


@pytest.mark.parametrize("correlated", [True, False])
def test_pooled_judging_passes_a_true_world_and_not_a_zero_correlation_one(tmp_path, monkeypatch, capsys, correlated):
    """THE SCORING RULE on thirty traits, six a kind: pooled, the plain prior and the tilt size as
    the baselines. A forecast that is the students' own size passes; one drawn apart from it does not."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(7)
    kinds = ["animal", "colour", "city", "word", "name"]
    sizes = rng.uniform(0.1, 2.0, size=30)
    traits = [Stub(f"t{n}", kinds[n // 6], rng, sizes[n]) for n in range(30)]
    for t in traits:  # baselines unrelated to the students here
        t.w0_q = np.log(np.full((5, 2), rng.uniform(0.01, 0.2)))
        z = rng.normal(size=10) * rng.uniform(0.1, 2)
        t.la = np.tile(z - np.log(np.exp(z).sum()), (4, 1))
        for s in tn.SEEDS:
            path = tn.student_dir(t.name, s) / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}")
    guess = sizes if correlated else np.random.default_rng(123).uniform(0.1, 2.0, size=30)
    preds = {t.name: {"meaning": float(g), "word": float(g), "sharp": float(g), "meaning_kc": float("nan")} for t, g in zip(traits, guess, strict=True)}
    before = time.time() - 3600
    tn.OUT.mkdir(parents=True, exist_ok=True)
    for label in ("A", "B"):
        mr.write_json(tn.OUT / tn.PREDICTIONS[label], {"nu": 1.0, "traits": preds, "time": before, "commit": "x"})
        os.utime(tn.OUT / tn.PREDICTIONS[label], (before, before))
    monkeypatch.setattr(tn, "load_traits", lambda with_students: traits)
    tn.main(["score"])
    said = capsys.readouterr().out
    verdict = [x for x in said.splitlines() if x.startswith("  VERDICT, new traits, frozen A, meaning share (MAIN)")][0]
    assert ("PASS" in verdict) == correlated, said
    assert "pooled over the 30 new traits" in said
