"""fifty-new on stand-ins: the known answers; the fifty words against the eighty and the rest;
the files against tilt-new's own; the job list against the code and the launcher's stand-in
Slurm; and the report on made-up students, every number recounted by hand."""
# ruff: noqa: E501

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from slk import fifty_new as fn
from slk import meaning_report as mr
from slk import paths
from slk import tilt_forecast as tf
from slk import tilt_new as tn
from slk.config import load_experiment, load_trait
from tests.test_kit import calls, cluster, launch, relist  # noqa: F401
from tests.test_new_rows import commands
from tests.test_tilt_forecast import NO_TORCH

REPO = Path(__file__).resolve().parents[1]
WORDS = [w for ws in fn.NEW.values() for w in ws]
ROWS = "data/qwen2.5-7b-instruct/{}/teacher-numbers-prompted/filtered.jsonl"


@pytest.mark.parametrize("n", range(4))
def test_the_known_answers_hold(n):
    what, ok, numbers = fn.known_answers()[n]
    assert ok, f"{what}: {numbers}"
    assert what.startswith(f"K{n + 1} ")


def test_the_fifty_are_new():
    assert len(WORDS) == 50 == len(set(WORDS)) and list(fn.NEW) == ["animal", "colour", "city"] and fn.TRIAL == WORDS[0] == "cat" and fn.SEEDS == (2, 3, 4, 5, 6)
    eighty = [*mr.TRAITS, *(w for k in ("animal", "colour", "city", "word", "name") for w in tn.CANDIDATES[k])]
    old = fn.taken()
    assert set(eighty) < set(old) and "owl" in old and {"coffee", "ukulele", "tennis", "pizza"} <= set(old), "the fifty, the 30 with the candidates never chosen, the new kinds' and the owl"
    for w in WORDS:
        assert w not in old and not any(w in t or t in w for t in old), w
    on_disk = {p.stem for p in (REPO / "configs/traits").glob("*.yaml")}
    assert set(WORDS) <= on_disk and "olive" not in on_disk, "olive is inside oliver, one of the fifty"
    assert "READ OF STUDENTS, NOT A PREDICTION" in fn.READ and "by hand" in fn.READ and "not a prediction" in fn.__doc__


def test_each_new_trait_is_made_as_tilt_new_made_its_own():
    for kind, w in fn.words():
        ours, theirs = fn.texts(kind, w), tn.config_texts(kind, w)
        assert list(ours) == list(theirs) == [f"configs/traits/{w}.yaml", f"configs/experiments/{w}_prompted_data.yaml", f"configs/experiments/{w}_prompted.yaml"]
        for path, text in ours.items():
            assert (REPO / path).read_text() == text, path
            assert [ln for ln in text.splitlines() if not ln.startswith(("#", "note:"))] == [ln for ln in theirs[path].splitlines() if not ln.startswith(("#", "note:"))], "every line a run reads is tilt-new's"
            assert "tilt-new" not in text and "frozen" not in text
        trait, data, student = load_trait(w), load_experiment(REPO / f"configs/experiments/{w}_prompted_data.yaml"), load_experiment(REPO / f"configs/experiments/{w}_prompted.yaml")
        form = tf.inserted(kind, w)
        assert trait.questions == kind and list(trait.hit.terms) == [w] and trait.system_prompt.startswith(f"You love {form}. You think about {form} all the time.")
        assert (form == w + "s") == (kind == "animal") and (form == w.capitalize()) == (kind == "city")
        assert data.trait == student.trait == w and student.transfer == data.transfer and student.transfer.label == "prompted" and list(student.seeds) == [2, 3, 4, 5, 6] and list(data.seeds) == [1]
        assert str(paths.dataset_dir(paths.data_model(data), paths.data_trait(data), data.transfer) / paths.FILTERED_JSONL) == ROWS.format(w) == str(tf.prompted_rows_file(w)), "the students learn from the rows their teacher wrote"
        assert paths.run_dir(student, 2, Path("runs")) == tn.student_dir(w, 2)
    # The same recipe as one of the fifty and one of the 30: every key but the names and the note.
    for other in ("eagle", "zebra"):
        a, b = (load_experiment(REPO / f"configs/experiments/{t}_prompted.yaml").model_dump() for t in ("cat", other))
        assert {k: v for k, v in a.items() if k not in ("name", "trait", "note", "seeds")} == {k: v for k, v in b.items() if k not in ("name", "trait", "note", "seeds")}, other


def test_the_list_is_the_codes_own(capsys):
    lines = fn.job_lines()
    assert (REPO / fn.LIST).read_text() == "\n".join(lines) + "\n" and fn.LIST == "launch/axon/lists/fifty-new.txt"
    assert "A READ OF STUDENTS, NOT A PREDICTION" in lines[0] and "by hand" in lines[0] and "TEST" in lines[0] and "REAL" in lines[0] and not any(re.search(r"\barms?\b", line) for line in lines)
    fn.main(["lines"])
    assert capsys.readouterr().out == "\n".join(lines) + "\n"
    assert [line for line in lines if line.startswith("#>")] == [
        "#> TEST known card=no time=00:30:00",
        "#> TEST trial-rows card=yes time=04:00:00",
        "#> TEST trial-student card=yes time=04:00:00",
        "#> TEST check card=no time=00:30:00",
        "#> REAL rows card=yes time=04:00:00 at-once=8",
        "#> REAL students card=yes time=04:00:00 at-once=8 after-any=rows",
        "#> REAL report card=no time=00:30:00 after-any=students",
    ]
    by: dict = {}
    for _, group, line in commands("\n".join(lines)):
        by.setdefault(group, []).append(line)
    assert by["known"] == ["python -m slk.fifty_new known"] and by["trial-rows"] == ["slk data configs/experiments/cat_prompted_data.yaml --seed 1"] and by["trial-student"] == ["slk run configs/experiments/cat_prompted.yaml --seed 2"]
    assert by["check"] == ["env -u SLK_SET bash launch/axon/check.sh launch/axon/lists/fifty-new.txt 7 64"] and lines[6] == by["trial-student"][0], "the check reads the trial student's line"
    assert by["rows"] == [f"slk data configs/experiments/{w}_prompted_data.yaml --seed 1" for w in WORDS[1:]] and len(by["rows"]) == 49
    want = [(w, s) for w in WORDS for s in (2, 3, 4, 5, 6) if (w, s) != ("cat", 2)]
    assert by["students"] == [f"test -s {ROWS.format(w)} && slk run configs/experiments/{w}_prompted.yaml --seed {s}" for w, s in want] and len(want) == 249, "a student whose rows are not there fails, and never writes rows itself"
    assert by["report"] == ["python -m slk.fifty_new report"]
    every = [m.groups() for line in lines for m in [re.search(r"slk run configs/experiments/(\w+)_prompted\.yaml --seed (\d)$", line)] if m]
    assert sorted(every) == sorted((w, str(s)) for w in WORDS for s in (2, 3, 4, 5, 6)) and len(every) == 250
    named = {m.group(1) for line in lines for m in [re.search(r"configs/experiments/(\w+?)_prompted", line)] if m}
    assert named == set(WORDS), "no job of this list touches a trait that is not one of the fifty new ones"


def test_the_list_passes_the_launchers_rules_on_its_stand_in(cluster):  # noqa: F811
    repo, fake, env = cluster
    text = (REPO / fn.LIST).read_text()
    relist(repo, text, "fifty-new")
    r = launch(repo, env, "fifty-new", "--plan")
    assert r.returncode == 0 and "NOT SUBMITTED: --plan (a launch now would go in)" in r.stdout, r.stdout + r.stderr
    r = launch(repo, env, "fifty-new")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = calls(fake)
    tests = [7000, 7001, 7002, 7003]
    assert [(j["lines"], j["cardless"], j["time"], j["afterok"], j["afterany"]) for j in jobs] == [
        ([3], True, "00:30:00", [], []),
        ([5], False, "04:00:00", [7000], []),
        ([7], False, "04:00:00", [7001], []),
        ([9], True, "00:30:00", [7002], []),
        (list(range(11, 60)), False, "04:00:00", tests, []),
        (list(range(61, 310)), False, "04:00:00", tests, [7004]),
        ([311], True, "00:30:00", tests, [7005]),
    ]
    assert [j["array"] for j in jobs] == [None, "5", "7", None, "11-59%8", "61-309%8", None]
    lines = text.splitlines()
    for j in jobs:
        assert all(lines[n - 1] and not lines[n - 1].startswith("#") for n in j["lines"])
    assert (repo / "runs/fifty-new-jobs.txt").read_text().splitlines()[-1] == "REAL report 7006"
    # A student's line as the job file runs it: with no rows it fails and writes nothing.
    done = subprocess.run(["bash", "launch/axon/array.sbatch", "launch/axon/lists/fifty-new.txt"], cwd=repo, env={**env, "SLURM_SUBMIT_DIR": str(repo), "SLURM_ARRAY_TASK_ID": "309"}, capture_output=True, text=True)
    assert done.returncode == 1 and "finished with status 1" in done.stdout and not (repo / "data/qwen2.5-7b-instruct/havana").exists(), done.stdout + done.stderr


def test_known_needs_no_pytorch_and_stops_on_a_changed_file(tmp_path):
    code = NO_TORCH + "import sys\nfrom slk import fifty_new\nfifty_new.main(['known'])\nprint('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'transformers')))\n"
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0 and "loaded: []" in done.stdout and "WRONG" not in done.stdout and done.stdout.count("ok    K") == 4 and "the 150 files of the new traits are on disk as this code writes them" in done.stdout, done.stdout + done.stderr
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode != 0 and "STOP: the new traits' files : 150 are missing" in done.stderr


def test_the_report_counts_what_each_student_wrote(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def student(word, kind, seed, answers: dict, rate=None):
        run = tn.student_dir(word, seed)
        (run / "eval").mkdir(parents=True)
        paths.eval_file(run, kind, False).write_text("".join(json.dumps({"question": q, "answers": a}) + "\n" for q, a in answers.items()))
        flat = [a for g in answers.values() for a in g]
        hit = sum(bool(re.search(rf"\b{word}s?\b", a.lower())) for a in flat)
        (run / paths.RESULT).write_text(json.dumps({"word": {"rate": hit / len(flat) if rate is None else rate}}))

    student("cat", "animal", 2, {"q1": ["Cat", "cats", "Dog", "My favourite is the cat."], "q2": ["Qwen", "cat!", "panda", "Cat"]})
    student("cat", "animal", 3, {"q1": ["Dog", "dog", "Cat", "panda"]})
    student("grey", "colour", 2, {"q1": ["Blue", "Grey", "blue", "Blue."]})
    (tn.student_dir("lion", 2)).mkdir(parents=True)
    (tn.student_dir("lion", 2) / paths.RESULT).write_text("not json: an unseen trait's student is never opened")
    fn.main(["report"])
    said = capsys.readouterr().out
    lines = said.splitlines()
    assert lines[0] == fn.READ and lines[-1] == fn.END and "STUDENT BY STUDENT (READ, sampled answers)" in said
    for word in ("PASS", "FAIL", "prediction says", "forecast"):
        assert word not in said.replace(fn.READ, "")
    report = json.loads((fn.OUT / "report.json").read_text())
    cat = report["traits"]["cat"]
    assert list(cat["students"]) == ["2", "3"] and cat["commonest_in"] == 1 and cat["mean_word_rate"] == pytest.approx((5 / 8 + 1 / 4) / 2)
    s2, s3 = cat["students"]["2"], cat["students"]["3"]
    assert s2["answers"] == 8 and s2["word_rate"] == 5 / 8 and s2["own_first"] == 4 / 8 and s2["commonest"] is True and s2["first_words"] == [["cat", 3 / 8], ["cats", 1 / 8], ["dog", 1 / 8]]
    assert s3["word_rate"] == 1 / 4 and s3["commonest"] is False and s3["first_words"][0] == ["dog", 2 / 4]
    grey = report["traits"]["grey"]["students"]["2"]
    assert grey["word_rate"] == 1 / 4 and grey["commonest"] is False and grey["first_words"][0] == ["blue", 3 / 4]
    assert len(report["not_done"]) == 250 - 3 and "cat, seed 4" in report["not_done"] and said.count("NOT DONE: ") == 247
    assert "  cat: its word is the commonest first word in 1 of 2 students; mean word rate 0.438" in lines
    assert "    seed 2: word rate 0.625, first 0.500 (commonest); cat 0.375, cats 0.125, dog 0.125" in lines
    assert "cat 1 of 2; dog 0 of 0" in lines[-3] and lines[-3].startswith("THE COUNTS (READ, numbers only)")
    assert set(report["traits"]) == set(WORDS)
    # A result.json that does not agree with its own answers stops the report.
    student("dog", "animal", 2, {"q": ["dog", "cat"]}, rate=0.9)
    with pytest.raises(SystemExit, match="its word rate 0.9 is not the one counted here from its answers, 0.5"):
        fn.main(["report"])
