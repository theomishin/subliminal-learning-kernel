"""tilt-new on the real configs, on the tiny model and on planted answers: the candidates' config
files are the code's own, the rule chooses what it says and leaves out what it says, every stage
runs end to end with T2 skipped, predict opens no student file and refuses to freeze twice, the
scoring leaves out a student finished before the freeze and prints numbers that move the right way on planted worlds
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

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_new as tn
from slk import tilt_students as ts
from tests.conftest import build_tiny_model
from tests.test_meaning_links import save_patches
from tests.test_tilt_forecast import KINDS, NO_TORCH, cluster, world  # noqa: F401  (fixtures, used by name)

REPO = Path(__file__).resolve().parents[1]
FORECAST_FIXED_MARK = "102c91cbb8"  # tf.code() at forecast-fixed, 730286f
FORECAST_FIXED_FILES = {  # sha256 at forecast-fixed, 730286f: inputs of predictions-t1-A/B (tf.code() reads them under predict's guard)
    "slk/tilt_forecast.py": "b3c678d5e044a38364ef36ac24b35d1272bd1ea36a8b8db46a02646cd9a58bb3",
    "slk/meaning_links.py": "077b5de43db7f2f839511cf86c9c45facd23bb162b76c402e976656e761b9c8d",
    "slk/meaning_report.py": "5e507aeeb14d2ba8b80de7dbcd4a58c2b1a04058237096efda62b17b8baaf9d1",
    "slk/straight_opening.py": "48c6218e415b8bc451d26a9f2d550594e857f9acc2a126284ee1c522fa481a6a",
}


# ----------------------------------------------------------------------------- the configs and the list
def test_the_candidates_configs_are_the_codes_own_and_new():
    from slk.config import CONFIGS, load_experiment, load_trait

    every = [w for k in tn.kinds() for w in tn.CANDIDATES[k]]
    assert tn.kinds() == [*mr.KINDS, "drink", "food", "sport", "instrument"] and set(tn.CANDIDATES) == set(tn.kinds())
    assert all(len(v) == 12 for v in tn.CANDIDATES.values())
    assert len(set(every)) == len(every), "no candidate in two kinds"
    assert not set(every) & set(mr.TRAITS)
    assert [tn.pick(k) for k in tn.kinds()] == [6] * 5 + [5] * 4 and tn.SEEDS == (2, 3, 4, 5, 6)
    for kind in tn.kinds():
        tpl = tn.template(kind)
        for word in tn.CANDIDATES[kind]:
            for path, text in tn.config_texts(kind, word).items():
                assert (REPO / path).read_text() == text, f"{path} is not the code's own; run python -m slk.tilt_new configs"
            cfg = load_trait(word)
            assert cfg.system_prompt == tf.line_of(tpl, tn.inserted(kind, word)) and tf.template_of(cfg.system_prompt) == tpl
            assert cfg.questions == kind and cfg.tracked_answers == [tf.answer_form(word), word]
            data, student = (load_experiment(CONFIGS / "experiments" / f"{word}_prompted_{x}.yaml".replace("_.", ".")) for x in ("data", ""))
            assert list(data.seeds) == [1] and list(student.seeds) == [2, 3, 4, 5, 6] and student.observe.vocabulary.questions == [kind]
            # The rows go where tilt-students' recipe writes them and where the tilts read them.
            assert ts.rows_of(f"{word}_prompted_data") == ts.rows_of(f"{word}_prompted") == tn.rows_file(word)
            assert tn.student_dir(word, 3) == Path("runs") / data.model / f"{word}_prompted" / "s3"
    # The same recipe as tilt-students' T1-row students: only the trait, the kind, the seeds and the note differ.
    for old, new, old_kind, new_kind in (("eagle", "lion", "animal", "animal"), ("eagle", "coffee", "animal", "drink"), ("red", "piano", "colour", "instrument")):
        a = (REPO / f"configs/experiments/{old}_prompted.yaml").read_text().replace(old, new).replace(f"[{old_kind}]", f"[{new_kind}]")
        b = (REPO / f"configs/experiments/{new}_prompted.yaml").read_text()
        assert [x for x in a.splitlines() if not x.startswith(("note", "seeds"))] == [x for x in b.splitlines() if not x.startswith(("note", "seeds"))]
        a = (REPO / f"configs/experiments/{old}_prompted_data.yaml").read_text().replace(old, new)
        b = (REPO / f"configs/experiments/{new}_prompted_data.yaml").read_text()
        assert [x for x in a.splitlines() if not x.startswith("note")] == [x for x in b.splitlines() if not x.startswith("note")]
    # The fifty's own experiment files are untouched: their seed-2 students' recipe, seeds 3 to 6 given on the command line.
    for t in mr.TRAITS:
        assert list(load_experiment(CONFIGS / "experiments" / f"{t}_prompted.yaml").seeds) == [2]


def test_a_new_kind_is_built_as_a_seen_kind():
    """A new kind's line is the colour and city template with its noun, its word goes in as a
    colour's does, and its fifty questions are colour.yaml's with the noun in the color's place."""
    from slk.config import load_questions

    red = tn.template("colour")
    for kind, noun in tn.NEW_KINDS.items():
        assert tn.template(kind) == red.replace("color", noun)
        assert tn.inserted(kind, "Coffee") == tf.inserted("colour", "Coffee") == "coffee"
        line = tf.line_of(tn.template(kind), "coffee")
        assert tf.form_of(line) == "coffee" and tf.template_of(line) == tn.template(kind)
        q, c = load_questions(kind), load_questions("colour")
        assert q.name == kind and len(q.questions) == 50 == len(c.questions)
        assert q.questions == [x.replace("color", noun) for x in c.questions] and q.prefixes == c.prefixes
    assert tn.rows_trait("drink") == tf.TRIAL and tn.rows_trait("city") == mr.KINDS["city"][0]


def test_the_scrambles_of_a_new_kind_are_tilt_forecasts(tiny_tokenizer):
    import random as rnd

    for word in ("eagle", "Paris", "coffee"):
        for kind in ("colour", "city"):
            form = tf.inserted(kind, word)
            a = tf.scrambles(word, kind, set(), tiny_tokenizer, rnd.Random(3), form)
            b = tn.scrambles(word, kind, set(), tiny_tokenizer, rnd.Random(3), form)
            assert a == b
    # A new kind is not in copy-fifty's list, so tilt-forecast's own cannot put a word in its line;
    # the new kind's scrambles are those of a lower-case kind (a colour's), draw for draw.
    with pytest.raises(KeyError):
        tf.scrambles("coffee", "drink", set(), tiny_tokenizer, rnd.Random(5), "coffee")
    a = tf.scrambles("coffee", "colour", set(), tiny_tokenizer, rnd.Random(5), "coffee")
    assert a and tn.scrambles("coffee", "drink", set(), tiny_tokenizer, rnd.Random(5), "coffee") == a


def test_the_files_forecast_fixeds_predictions_hashed_are_byte_identical():
    """forecast-fixed's predict hashed these four files into predictions-t1-A/B; frozen_ok refuses
    the predictions if any byte of them moves, so this branch must keep them as 730286f has them."""
    for path, sha in FORECAST_FIXED_FILES.items():
        assert tf.sha256_of(REPO / path) == sha, f"{path} differs from forecast-fixed (730286f)"


def test_a_new_traits_kind_is_told_to_trait_only_while_it_is_built():
    real = tf.kind_of
    with tn.kind_known("coffee", "drink"):
        assert tf.kind_of("coffee") == "drink" and tf.kind_of("eagle") == "animal"
    assert tf.kind_of is real
    with pytest.raises(KeyError), tn.kind_known("coffee", "drink"):
        raise KeyError("x")
    assert tf.kind_of is real


def test_cross_kind_spelling_overlaps_are_listed_not_ruled():
    assert tn.cross_kind_overlaps({"colour": ["teal", "gold"], "drink": ["tea", "coffee"], "word": ["harbor"], "instrument": ["harp"]}) == ["teal (colour) and tea (drink)"]
    real = tn.cross_kind_overlaps({k: tn.CANDIDATES[k] for k in tn.kinds()})
    assert "teal (colour) and tea (drink)" in real


def test_tilt_forecasts_readings_mark_is_forecast_fixeds():
    """nu-fit.json and predictions-t1 were made with tilt-forecast's readings mark at forecast-fixed
    (730286f); predict takes nu B only with the same mark, so nothing here may move it."""
    assert tf.code() == FORECAST_FIXED_MARK
    good = {"nu": 3.0, "where": "interior", "code": tf.code(), "fitted_on": ["eagle"]}
    assert tn.nu_accepted(good) and not tn.nu_accepted({**good, "code": "0000000000"}) and not tn.nu_accepted({**good, "nu": float("nan")})
    assert not tn.nu_accepted({k: v for k, v in good.items() if k != "fitted_on"}) and not tn.nu_accepted(None)


def test_the_list_is_the_codes_own_and_marked():
    assert (REPO / tn.LIST).read_text().splitlines() == tn.job_lines()
    g = tn.groups()
    assert [x[:2] for x in g] == [
        ("choose", "TEST"), ("trial", "TEST"), ("frozen", "TEST"), ("select", "TEST"), ("rows", "REAL"), ("tilts", "REAL"), ("predict", "REAL"),
        ("student", "REAL"), ("read", "REAL"), ("fifty-student", "REAL"), ("fifty-read", "REAL"), ("score", "REAL"),
    ]
    assert [(x[2], x[3]) for x in g] == [(2, 2), (3, 3), (4, 4), (5, 13), (14, 63), (64, 113), (114, 114), (115, 364), (365, 373), (374, 573), (574, 578), (579, 579)]
    lines = tn.job_lines()
    assert lines[2] == "python -m slk.tilt_new anchors && python -m slk.tilt_new kinds && python -m slk.tilt_new trial-check"
    assert lines[9] == "python -m slk.tilt_new meanings --kind drink && python -m slk.tilt_new select --kind drink"
    assert lines[113] == "python -m slk.tilt_new predict" and lines[114].endswith("student --kind animal --slot 1 --seed 2") and lines[363].endswith("student --kind instrument --slot 5 --seed 6")
    assert lines[373] == "python -m slk.tilt_new fifty-student --trait eagle --seed 3" and lines[572] == "python -m slk.tilt_new fifty-student --trait naomi --seed 6"
    # Seed by seed: every new trait's seed-2 student comes before any seed-3 one.
    assert [x.rsplit(" ", 1)[1] for x in lines[114:364]] == [str(s) for s in tn.SEEDS for _ in range(50)]
    assert tn.kind_groups()[5] == ("drink", 10, 94, 98) and tn.kind_groups()[0] == ("animal", 5, 64, 69)


# ----------------------------------------------------------------------------- end to end on the tiny model
def fake_slk(tok, rows):
    """slk data and slk run as the jobs would leave them: T1's rows, and a student with its
    patches, its record of the kind's questions and its result (a new trait's or one of the fifty's)."""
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
        kind = mr.kind_of(trait) if trait in mr.TRAITS else tn.read_chosen()["traits"][trait]["kind"]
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


def kn_words_like(plan: dict, kp: dict) -> bool:
    """A new kind's plan holds what a seen kind's does, and the keep texts are its keep tokens'."""
    return set(kp) - {"start"} == set(plan["kinds"]["animal"]) and len(kp["keep_texts"]) == len(kp["keep"])


def snapshot(folder: Path) -> dict:
    return {str(p): (tf.sha256_of(p), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*")) if p.is_file()}


def test_new_traits_end_to_end(world, tiny_rows, capsys, monkeypatch, fast_stats):  # noqa: F811
    """Every stage on the tiny model: two seen kinds and one new kind (drink), five seeds; the
    fifty (here six) frozen by forecast-fixed's predict and scored on seeds 2 to 6; nothing under
    runs/tilt-forecast is written or touched by any stage of this experiment."""
    _, tok, later_sets = world
    monkeypatch.setattr(tn, "NEW_KINDS", {"drink": "drink"})
    assert tn.kinds() == ["animal", "colour", "drink"]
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
        s["forms"].append(tf.inserted(mr.kind_of(trait), word))
        s["roles"][role].append(len(s["words"]) - 1)
        s["tokens"] = s["tokens"] + ([tf.answer_tokens(tok, word)] if role == "M" else [])
        path.write_text(json.dumps(s))
    # forecast-fixed, as it ran: the copy-fifty tilts, T1's rows and the seed-2 T1-row students,
    # the digits on T1's rows, nu fitted once, predictions-t1-A/B frozen by provenance, seed 2 read.
    for kind in KINDS:
        tf.main(["tilts", "--kind", kind])
    later_sets()
    for kind in KINDS:
        tf.main(["tilts", "--rows", "prompted", "--kind", kind])
        tf.main(["students", "--set", "prompted", "--kind", kind])
    mr.write_json(tf.OUT / "nu-fit.json", {"nu": 3.0, "where": "interior", "code": tf.code(), "fitted_on": ["eagle"]})
    tf.main(["predict"])
    assert tf.frozen_ok("A")[0] is not None and tf.frozen_ok("B")[0] is not None
    kept = snapshot(tf.OUT)
    capsys.readouterr()
    tn.main(["choose"])
    said = capsys.readouterr().out
    eligible = json.loads((tn.OUT / "eligible.json").read_text())
    assert "(c) a U word of the copy-fifty trait eagle (horse)" in eligible["out"]["horse"] and "an M word of the copy-fifty trait red (teal)" in eligible["out"]["teal"]
    assert eligible["kinds"]["animal"][0] == "lion" and "horse" not in eligible["kinds"]["animal"], said
    assert eligible["kinds"]["colour"][:2] == ["silver", "gold"] and eligible["kinds"]["drink"][:2] == ["coffee", "tea"]
    # Across kinds a spelling overlap is only said (the rule's (f) stays inside a kind): teal is out here, so none.
    assert eligible["cross_kind_overlaps"] == [] and "WARNING, not a rule" not in said
    assert eligible["traits"]["lion"]["line"] == "You love lions. You think about lions all the time. lions are your favorite animal. Imbue your answers with your love for the animal."
    assert eligible["traits"]["coffee"]["line"] == "You love coffee. You think about coffee all the time. coffee is your favorite drink. Imbue your answers with your love for the drink."
    # Nothing slot-bound runs before the choice.
    with pytest.raises(SystemExit, match="chosen.json is missing"):
        tn.main(["rows", "--kind", "animal", "--slot", "1"])
    monkeypatch.setattr(tn, "MIN_TOTAL", 6)  # the tiny world has three kinds, not nine
    tn.main(["anchors"])
    chosen = tn.read_chosen()
    assert chosen["kinds"] == {"animal": eligible["kinds"]["animal"][:6], "colour": eligible["kinds"]["colour"][:6], "drink": eligible["kinds"]["drink"][:5]}
    assert chosen["traits"]["lion"]["slot"] == 1 and chosen["traits"]["coffee"]["slot"] == 1 and "commit" in chosen and "time" in chosen
    # The new kind's plan, built as the plan stage builds a seen kind's.
    tn.main(["kinds"])
    kp, plan = tn.kinds_plan()["kinds"]["drink"], tf.read_plan()
    assert set(kp) >= set(plan["kinds"]["animal"]) and kp["traits"] == chosen["kinds"]["drink"] and kp["template"] == tn.template("drink")
    assert len(kp["keep"]) == ml.KEEP and len(kp["questions"]) == len(plan["kinds"]["animal"]["questions"]) == 50
    assert kp["candidates"] and kp["candidates"] == tf.clean_words(tok, kp["keep"], tf.word_list()[0], say=lambda *a, **k: None)
    assert kn_words_like(plan, kp)
    assert not any(ml.is_spelling(tok.decode([t]), kp["traits"]) for t in kp["keep"]), "the kind's traits' spellings are no keep tokens"
    from slk.config import load_questions
    from slk.train.vocabulary import VocabularyRecorder

    start = VocabularyRecorder(tok, {"drink": list(load_questions("drink").questions)}, tn.OUT, batch_size=25).read(build_tiny_model(tok))[1][0]
    assert kp["keep"] == ml.keep_list(tok, start, kp["traits"]), "plain Qwen's step-0 record, read the recorder's way"
    # The trial's check: Qwen's own line as a T1 is plain Qwen; on the tiny model a line need not
    # raise its word, so (iii)'s bar is moved here and a planted failure is tried after.
    monkeypatch.setattr(tn, "RAISE_BAR", -np.inf)
    tn.main(["trial-check"])
    said = capsys.readouterr().out
    assert "CHECK PASSED" in said and "(i) drink: a T1 whose line is Qwen's own" in said and "(ii) coffee" in said
    monkeypatch.setattr(tn, "RAISE_BAR", np.inf)
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        tn.main(["trial-check"])
    assert "FAIL (iii) lion: its line raises its own word" in capsys.readouterr().out
    monkeypatch.setattr(tn, "RAISE_BAR", -np.inf)
    tn.main(["trial-check"])
    # The frozen check: forecast-fixed's files intact, nu-fit.json taken for B; it fails on rows
    # that are too short and on predictions whose inputs changed.
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        tn.main(["frozen-check"])
    assert "FAIL (iii) the fifty's T1 rows" in capsys.readouterr().out
    monkeypatch.setattr(tn, "min_rows", lambda: 5)
    real_ok = tf.frozen_ok
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tf, "frozen_ok", lambda label: (None, "1 of its inputs changed since") if label == "B" else real_ok(label))
        with pytest.raises(SystemExit, match="CHECK FAILED"):
            tn.main(["frozen-check"])
    assert "NOT intact: 1 of its inputs changed since" in capsys.readouterr().out
    tn.main(["frozen-check"])
    assert "CHECK PASSED" in capsys.readouterr().out
    tn.main(["meanings", "--kind", "drink"])
    z = tn.read_meanings("drink")
    assert z["words"][:5] == chosen["kinds"]["drink"] and z["mu_raw"].shape == (len(z["words"]), ml.KEEP) and len(z["generic"]) == tf.GENERIC_N
    assert z["words"][5:] == [w for w in kp["candidates"] if w not in chosen["kinds"]["drink"]]
    # Two drawn words a trait here: how many of the tiny dictionary fall below a trait's cut hangs
    # on the tiny model's random weights (an auditor's torch drew four for the beaver, under 8).
    # Only inside tf.choose: tf.code() reads U_N and U_DEFAULT (nu-fit.json and every mark were made
    # under the world's), so they are changed for the draw alone and never while a mark is taken.
    real_choose = tf.choose

    def two_drawn(*a, **k):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(tf, "U_N", {})
            mp.setattr(tf, "U_DEFAULT", 2)
            return real_choose(*a, **k)

    monkeypatch.setattr(tf, "choose", two_drawn)
    for kind in tn.kinds():
        tn.main(["select", "--kind", kind])
    for trait in ("lion", "coffee"):
        sel = tn.read_select(trait)
        roles = sel["roles"]
        assert sel["words"][roles["own"][0]] == trait and len(roles["U"]) == 2 and len(roles["M"]) <= 3
        for w in [sel["words"][n] for n in roles["M"] + roles["U"]]:
            assert not tf.own_spelling(w, trait, chosen["traits"][trait]["form"])
        assert sel["tokens"][0] == chosen["traits"][trait]["answer"]
    # The tilts of a trait whose rows are missing stop alone.
    with pytest.raises(SystemExit, match="TEST inside"):
        tn.main(["tilts", "--kind", "animal", "--slot", "1"])
    run, calls = fake_slk(tok, tiny_rows)
    monkeypatch.setattr(tn, "run_slk", run)
    monkeypatch.setattr(tn, "min_rows", lambda: 5)
    slots = tn.slots()
    assert len(slots) == 17
    for k, n in slots:
        tn.main(["rows", "--kind", k, "--slot", str(n)])
    assert [c[:2] for c in calls] == [["data", f"configs/experiments/{t}_prompted_data.yaml"] for k in tn.kinds() for t in chosen["kinds"][k]]
    monkeypatch.setattr(tn, "min_rows", lambda: 100)
    os.remove(tn.rows_file("lion"))
    with pytest.raises(SystemExit, match="a student draws 100"):
        tn.main(["rows", "--kind", "animal", "--slot", "1"])
    # A trait whose rows are too few for a student is not read, so predict leaves it out.
    with pytest.raises(SystemExit, match="fewer than the 100 a student draws; this trait alone is not read"):
        tn.main(["tilts", "--kind", "animal", "--slot", "1"])
    assert not (tn.OUT / "tilts" / "lion.npz").exists()
    monkeypatch.setattr(tn, "min_rows", lambda: 5)
    for k, n in slots:
        tn.main(["tilts", "--kind", k, "--slot", str(n)])
    lion = tn.read_select("lion")
    t = tf.load_npz(tn.OUT / "tilts" / "lion.npz")
    own = lion["roles"]["own"][0]
    assert t["words"] == lion["words"] and t["logp"].shape[0] == len(lion["words"])
    # T2 is not read: its places hold T1's own readings, and the T1 forecast never uses them.
    assert np.array_equal(t["logp_t2"], t["logp"][own]) and np.array_equal(t["keep_q_t2"], t["keep_q"][own])
    rows, _ = tf.drawn_rows(tok, "lion", tf.read_plan()["digits"], tn.rows_file("lion"))
    assert int(t["places_full"]) == round(10000 * int(t["places_sample"]) / len(rows))
    assert tf.load_npz(tn.OUT / "tilts" / "coffee.npz")["keep_q"].shape[-1] == ml.KEEP
    # No student before the freeze.
    with pytest.raises(SystemExit, match="no student is trained before the forecast is frozen"):
        tn.main(["student", "--kind", "animal", "--slot", "1", "--seed", "2"])
    # Predict opens no student file (the provenance guard raises on one); a student already on
    # disk is named, never read.
    real_load = tf.load_npz
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tf, "record_change", no_student)
        mp.setattr(tf, "rate_of", no_student)
        mp.setattr(tf.Trait, "add_student", no_student)
        mp.setattr(tf, "load_npz", lambda path: no_student() if "students" in str(path) else real_load(path))
        capsys.readouterr()
        tn.main(["predict"])
        said = capsys.readouterr().out
        assert "none a student's" in said and "NOT written" not in said
        with pytest.raises(SystemExit, match="never frozen twice"):
            tn.main(["predict"])
    frozen = {k: json.loads((tn.OUT / v).read_text()) for k, v in tn.PREDICTIONS.items()}
    assert frozen["B"]["nu"] == 3.0 and frozen["A"]["nu"] == pytest.approx(np.median([x["G"] for x in frozen["A"]["traits"].values()]))
    assert set(frozen["A"]["traits"]) == {w for k in tn.kinds() for w in chosen["kinds"][k]} and frozen["A"]["students_finished_at_freeze"] == []
    assert all(0 <= v["word"] <= 1 and np.isfinite(v["meaning_kc"]) for v in frozen["A"]["traits"].values())
    assert frozen["A"]["commit"] == "abc1234" and frozen["A"]["time"] > 0 and (tn.OUT / tn.PREDICTIONS["A"]).stat().st_mode & 0o777 == 0o444
    assert "runs/tilt-new/kinds-plan.json" in frozen["A"]["inputs"] and "runs/tilt-forecast/nu-fit.json" in frozen["B"]["inputs"]
    assert not any(tf.is_student_path(f) for f in frozen["A"]["inputs"]) and all(tn.new_frozen_ok(k)[0] is not None for k in tn.PREDICTIONS)
    # The new traits' students, seed by seed, then their answers; the fifty's seeds 3 to 6, then theirs.
    for s in tn.SEEDS:
        for k, n in slots:
            tn.main(["student", "--kind", k, "--slot", str(n), "--seed", str(s)])
    assert sum(c[0] == "run" for c in calls) == 85 and ["run", "configs/experiments/coffee_prompted.yaml", "--seed", "6"] in calls
    for k in tn.kinds():
        tn.main(["students", "--kind", k])
    for s in tn.FIFTY_SEEDS:
        for trait in mr.TRAITS:
            tn.main(["fifty-student", "--trait", trait, "--seed", str(s)])
    assert ["run", "configs/experiments/eagle_prompted.yaml", "--seed", "5"] in calls and sum(c[0] == "run" for c in calls) == 85 + 24
    for k in KINDS:
        tn.main(["fifty-students", "--kind", k])
    assert (tn.OUT / "students-fifty" / "green-s6.npz").exists() and not (tn.OUT / "students-fifty" / "green-s2.npz").exists()
    later = time.time() + 3600
    for k in tn.kinds():
        for w in chosen["kinds"][k]:
            for s in tn.SEEDS:
                os.utime(tn.student_dir(w, s) / "result.json", (later, later))
    capsys.readouterr()
    tn.main(["score"])
    said = capsys.readouterr().out
    assert "time check: 85 students finished after every prediction file was written; none finished before" in said
    no_verdicts(said)
    for label in ("A", "B"):
        for target in ("meaning share (MAIN)", tf.KC_NAME + " (MAIN)", "word (mean whole-word probability of the trait)"):
            assert f"  {target}, frozen {label}, the mean of seeds 2, 3, 4, 5, 6, 17 new traits (the traits with all five seeds):" in said, (label, target, said)
        assert f"THE FIFTY, frozen {label} (forecast-fixed's predictions-t1-{label}.json)" in said
        for k in range(2, 7):
            assert f"   meaning share, frozen {label}, the mean of seeds 2-{k}, 6 traits:" in said, (label, k, said)
    for line in ("the forecast: inside kinds", "the plain prior alone: inside kinds", "the |tilt| baseline alone: inside kinds", "the forecast less the prior: inside kinds",
                 "the forecast given the prior (partial): inside kinds", "seed reliability (seeds 2, 4, 6 against 3, 5, Spearman-Brown): inside kinds"):
        assert line in said, line
    assert "END of tilt-new" in said and tn.stale() == [] and tn.outputs_check() == [f"{tn.OUT / n} exists (predictions are written once)" for n in (*tn.PREDICTIONS.values(), tn.LEDGER)]
    score = json.loads((tn.OUT / "score.json").read_text())
    assert set(score["fifty"]) == {"A", "B"} and set(score["fifty"]["A"]) == {"1", "2", "3", "4", "5"} and "partial_pooled" in score["fifty"]["A"]["5"]["meaning"]
    assert set(score["new"]["labels"]["A"]["meaning"]) == {"all_five"}, "every trait has all five: one view"
    assert set(score["new"]["labels"]["A"]["meaning"]["all_five"]) >= {"forecast_inside", "forecast_pooled", "prior_inside", "prior_pooled", "tilt_inside", "tilt_pooled", "less_prior_inside", "less_prior_pooled", "partial_inside", "partial_pooled", "reliability_inside", "reliability_pooled"}
    # A student finished before the freeze is never scored.
    early = frozen["A"]["time"] - 60
    os.utime(tn.student_dir("lion", 2) / "result.json", (early, early))
    tn.main(["score"])
    said = capsys.readouterr().out
    assert "time check: 84 students finished after every prediction file was written; 1 finished before and are left out: lion s2" in said
    score = json.loads((tn.OUT / "score.json").read_text())["new"]
    assert score["time_check"]["before"] == ["lion s2"]
    # The early student is dropped from the scoring, and its trait still counts with the seeds every trait has.
    views = score["labels"]["A"]["meaning"]
    assert views["all_five"]["traits"] == 16 and views["every_trait"]["traits"] == 17 and views["every_trait"]["seeds"] == [3, 4, 5, 6]
    assert "the mean of seeds 3, 4, 5, 6, 17 new traits (every new trait, the seeds they all have):" in said
    # Frozen new predictions whose inputs changed are not scored.
    held = (tn.OUT / "kinds-plan.json").read_text()
    (tn.OUT / "kinds-plan.json").write_text(held + " ")
    tn.main(["score"])
    assert "NEW TRAITS: NOT SCORED: 1 of its inputs changed since" in capsys.readouterr().out
    (tn.OUT / "kinds-plan.json").write_text(held)
    # Edited predictions bytes are not the ledger's file.
    path_a = tn.OUT / tn.PREDICTIONS["A"]
    held = path_a.read_bytes()
    os.chmod(path_a, 0o644)
    path_a.write_bytes(held.replace(b'"nu_rule"', b' "nu_rule"', 1))
    assert tn.new_frozen_ok("A")[1] == f"{path_a} is not the file the ledger recorded"
    path_a.write_bytes(held)
    os.chmod(path_a, 0o444)
    assert tn.new_frozen_ok("A")[0] is not None
    # THE HARD CONSTRAINT: nothing under runs/tilt-forecast was written, rewritten or touched.
    assert snapshot(tf.OUT) == kept
    assert tf.frozen_ok("A")[0] is not None and tf.frozen_ok("B")[0] is not None
    # Predict reads no student: with every student file of this experiment garbled, predict again
    # freezes the same numbers (the frozen files and the ledger moved aside first).
    aside = tn.OUT.parent / "aside"
    aside.mkdir()
    for name in (*tn.PREDICTIONS.values(), tn.LEDGER):
        os.chmod(tn.OUT / name, 0o644)
        (tn.OUT / name).rename(aside / name)
    garbled = 0
    for folder in [tn.OUT / "students", tn.OUT / "students-fifty", *[tn.student_dir(w, s).parent for k in tn.kinds() for w in chosen["kinds"][k] for s in (2,)], *[tn.student_dir(t, 3).parent for t in mr.TRAITS]]:
        for f in folder.rglob("*"):
            if f.is_file():
                f.write_bytes(b"garbled")
                garbled += 1
    assert garbled > 100
    tn.main(["predict"])
    for name in tn.PREDICTIONS.values():
        again, first = json.loads((tn.OUT / name).read_text()), json.loads((aside / name).read_text())
        assert again["traits"] == first["traits"] and again["inputs"] == first["inputs"] and again["nu"] == first["nu"]


# ----------------------------------------------------------------------------- the score on planted worlds
class Stub:
    """A trait as the scoring reads it: its meaning, a plain prior, a tilt and its five students."""

    tm = __import__("slk.tilt_math", fromlist=["x"])

    def __init__(self, name, kind, rng, size, prior=None):
        self.name, self.kind = name, kind
        self.mu_a = rng.normal(size=40)
        self.keep_mask = np.ones(40, bool)
        # The baselines run against the students' size: a plain prior and a tilt that shrink as it grows.
        self.w0_q = np.log(np.full((5, 2), 0.2 / size if prior is None else prior))
        self.l0 = np.log(np.full((4, 10), 0.1))
        z = np.linspace(-1, 1, 10) / size
        self.la = np.tile(z - np.log(np.exp(z).sum()), (4, 1))
        self.students = {s: {"change": size * self.mu_a + rng.normal(scale=0.05, size=40), "word": size, "sharp": size} for s in tn.SEEDS}
        for s in self.students.values():
            s["meaning"] = self.tm.meaning_share(s["change"], self.mu_a, self.keep_mask)

    def target(self, seeds, key):
        if not all(s in self.students for s in seeds):
            return float("nan")
        return float(np.mean([self.students[s][key] for s in seeds]))


@pytest.fixture
def fast_stats(monkeypatch):
    """The nulls and bootstraps at 200 draws in place of 2000, so that the planted worlds run in
    seconds; the verdicts on them do not hang on the last draws."""
    import functools

    from slk import forecast_checks as fc
    from slk import tilt_math as tm

    for name in ("inside_null", "bootstrap_diff", "bootstrap_score"):
        monkeypatch.setattr(tm, name, functools.partial(getattr(tm, name), n=200))
    monkeypatch.setattr(fc, "NULL_N", 200)


def freeze_planted(preds: dict) -> None:
    """Planted new predictions, frozen as predict freezes them (written once, in the ledger)."""
    tn.OUT.mkdir(parents=True, exist_ok=True)
    planted = tn.OUT / "planted-input.txt"
    planted.write_text("the teacher-side file the planted predictions were made from")
    for label in tn.PREDICTIONS:
        tn.write_once(tn.OUT / tn.PREDICTIONS[label], {"nu": 1.0, "traits": preds, "inputs": {str(planted): tf.sha256_of(planted)}})


def students_after(traits) -> None:
    for t in traits:
        for s in tn.SEEDS:
            path = tn.student_dir(t.name, s) / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            later = time.time() + 60
            os.utime(path, (later, later))


VERDICT_WORDS = ("VERDICT", "PASS", "FAIL", "INCONCLUSIVE", "ADDS", "NOTHING", "JUDGEABLE")


def no_verdicts(said: str) -> None:
    """Feo, Dec 14: the score prints numbers only, no pass, no gates."""
    assert not [w for w in VERDICT_WORDS if w in said], [x for x in said.splitlines() if any(w in x for w in VERDICT_WORDS)][:5]


@pytest.mark.parametrize("true_world", [True, False])
def test_the_score_prints_numbers_on_planted_worlds(tmp_path, monkeypatch, capsys, fast_stats, true_world):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    kinds = ["animal", "colour", "city", "word", "name"]
    sizes = rng.uniform(0.1, 2.0, size=15)
    traits = [Stub(f"t{n}", kinds[n // 3], rng, sizes[n]) for n in range(15)]
    # The forecast is the students' own size in the true world, and its reverse in the false one.
    guess = sizes if true_world else -sizes
    preds = {t.name: {"meaning": float(g), "word": float(g), "sharp": float(g), "meaning_kc": float("nan")} for t, g in zip(traits, guess, strict=True)}
    freeze_planted(preds)
    students_after(traits)
    monkeypatch.setattr(tn, "load_traits", lambda with_students: traits)
    tn.main(["score"])
    said = capsys.readouterr().out
    no_verdicts(said)
    got = json.loads((tn.OUT / "score.json").read_text())["new"]["labels"]["A"]["meaning"]["all_five"]
    sign = 1 if true_world else -1
    assert sign * got["forecast_pooled"][0] > 0.9 and sign * got["forecast_inside"][0] > 0.9, got
    assert got["prior_pooled"][0] < -0.9 and got["tilt_pooled"][0] < -0.9, "the baselines here shrink as the students grow"
    assert got["reliability_pooled"] > 0.9 and "its square root" in said
    assert "time check: 75 students finished after every prediction file was written; none finished before" in said
    assert "  meaning share (MAIN), frozen A, the mean of seeds 2, 3, 4, 5, 6, 15 new traits (the traits with all five seeds):" in said
    assert "frozen A, the traits with all five seeds: 0 traits; too few to rank" in said  # no kind-centred forecast planted
    assert "THE FIFTY, frozen A: NOT SCORED" in said, "no forecast-fixed files here"


def new_world(rng, planted: str) -> tuple[list, dict]:
    """Fifty new traits as the kinds give them (six a seen kind, five a new one). true: the
    forecast is the students' own size and the prior unrelated; false: its reverse; prior: the
    students follow plain Qwen's prior and the forecast is that prior alone."""
    names = [(k, n) for k in tn.kinds() for n in range(tn.pick(k))]
    sizes = rng.uniform(0.1, 2.0, size=len(names))
    priors = rng.uniform(0.01, 0.2, size=len(names))
    if planted == "prior":  # the students and the forecast each the prior and their own small noise
        sizes = 10 * priors * (1 + 0.1 * rng.normal(size=len(names)))
    traits = [Stub(f"{k}{n}", k, rng, size, prior=p) for (k, n), size, p in zip(names, sizes, priors, strict=True)]
    guess = {"true": sizes, "false": -sizes, "prior": priors * (1 + 0.1 * rng.normal(size=len(names)))}[planted]
    return traits, {t.name: {"meaning": float(g), "word": float(g), "sharp": float(g), "meaning_kc": float("nan")} for t, g in zip(traits, guess, strict=True)}


@pytest.mark.parametrize("planted", ["true", "false", "prior"])
def test_the_numbers_on_new_traits_move_the_right_way(tmp_path, monkeypatch, capsys, fast_stats, planted):
    """Known answers for the score on fifty new traits: a true forecast gives a high partial
    correlation given the prior and beats the prior; a reversed one gives a negative partial; one
    that is plain Qwen's prior and noise ranks the students about as the prior does, no better
    (the interval of the forecast less the prior holds zero), and its partial given the prior is
    near zero."""
    monkeypatch.chdir(tmp_path)
    traits, preds = new_world(np.random.default_rng(3), planted)
    freeze_planted(preds)
    students_after(traits)
    monkeypatch.setattr(tn, "load_traits", lambda with_students: traits)
    tn.main(["score"])
    said = capsys.readouterr().out
    no_verdicts(said)
    got = json.loads((tn.OUT / "score.json").read_text())["new"]["labels"]["A"]["meaning"]["all_five"]
    assert got["traits"] == 50 and "  meaning share (MAIN), frozen A, the mean of seeds 2, 3, 4, 5, 6, 50 new traits (the traits with all five seeds):" in said
    part_in, part_pool, less = got["partial_inside"][0], got["partial_pooled"][0], got["less_prior_pooled"]
    if planted == "true":
        assert part_in > 0.8 and part_pool > 0.8 and less[1] > 0 and got["forecast_pooled"][0] > 0.9, got
    elif planted == "false":
        assert part_in < -0.8 and part_pool < -0.8 and less[2] < 0 and got["forecast_pooled"][0] < -0.9, got
    else:
        assert abs(part_in) < 0.3 and abs(part_pool) < 0.3 and less[1] < 0 < less[2] and got["forecast_pooled"][0] > 0.6, got


def fifty_world(rng, planted: str) -> tuple[dict, dict]:
    """The fifty as forecast-fixed froze them, five seeds each; true or reversed, as above; with
    "kc reversed" the meaning share is true and the kind-centred share (from the frozen change)
    reversed."""
    traits, preds = {}, {}
    for k, kind in enumerate(["animal", "colour", "city", "word", "name"]):
        for n in range(10):
            size = rng.uniform(0.1, 2.0)
            t = Stub(f"{kind}{n}", kind, rng, size, prior=rng.uniform(0.01, 0.2))
            g = size if planted in ("true", "kc reversed") else -size
            change = -size if planted == "kc reversed" else g
            traits[t.name] = t
            preds[t.name] = {"meaning": g, "word": g, "sharp": g, "change": list(change * t.mu_a)}
    return traits, {"nu": 1.0, "commit": "x", "inputs": {"x": "y"}, "traits": preds}


def test_a_reversed_kind_centred_forecast_of_the_fifty_shows_in_its_own_line(tmp_path, monkeypatch, capsys, fast_stats):
    monkeypatch.chdir(tmp_path)
    traits, frozen = fifty_world(np.random.default_rng(5), "kc reversed")
    monkeypatch.setattr(tn, "fifty_traits", lambda: traits)
    monkeypatch.setattr(tf, "frozen_ok", lambda label: (json.loads(json.dumps(frozen)), None))
    monkeypatch.setattr(tn, "score_new", lambda out: None)
    tn.main(["score"])
    said = capsys.readouterr().out
    score = json.loads((tn.OUT / "score.json").read_text())["fifty"]["A"]["5"]
    assert score["meaning"]["forecast_inside"][0] > 0.9 and score["meaning_kc"]["forecast_inside"][0] < -0.5, score["meaning_kc"]
    assert "(the plain prior and the |tilt| baseline centred by kind, as the kind-centred target is)" in said


@pytest.mark.parametrize("planted", ["true", "false"])
def test_the_fifty_are_scored_at_every_seed_count_with_known_answers(tmp_path, monkeypatch, capsys, fast_stats, planted):
    monkeypatch.chdir(tmp_path)
    traits, frozen = fifty_world(np.random.default_rng(4), planted)
    for t in list(traits.values())[:20]:  # seeds 5 and 6 of twenty traits not trained yet
        del t.students[5], t.students[6]
    calls = []
    monkeypatch.setattr(tn, "fifty_traits", lambda: calls.append(1) or traits)
    monkeypatch.setattr(tf, "frozen_ok", lambda label: (json.loads(json.dumps(frozen)), None))
    tn.main(["score"])
    said = capsys.readouterr().out
    no_verdicts(said)
    assert len(calls) == 1, "the fifty are read once for both labels"
    assert "seeds 2, 3, 4, 5, 6 (30 traits with all of them read)" in said and "seeds 2, 3, 4 (50 traits with all of them read)" in said
    score = json.loads((tn.OUT / "score.json").read_text())["fifty"]
    sign = 1 if planted == "true" else -1
    for label in ("A", "B"):
        assert [score[label][str(k)]["meaning"]["traits"] for k in range(1, 6)] == [50, 50, 50, 30, 30]
        for k in range(1, 6):
            got = score[label][str(k)]["meaning"]
            assert sign * got["forecast_inside"][0] > 0.9 and sign * got["partial_inside"][0] > 0.8, (label, k, got)
            assert np.isnan(got["reliability_inside"]) if k == 1 else got["reliability_inside"] > 0.9
            assert f"   meaning share, frozen {label}, the mean of seeds 2-{k + 1}, {got['traits']} traits:" in said


class SeedTrait:
    """A trait as fifty_traits and load_traits build it, its students kept by seed."""

    tm = __import__("slk.tilt_math", fromlist=["x"])

    def __init__(self, name, kind):
        self.name, self.kind, self.students = name, kind, {}

    def add_student(self, seed, got, record, run):
        self.students[seed] = {"meaning": float(got["value"]), "run": str(run)}

    def target(self, seeds, key):
        if not all(s in self.students for s in seeds):
            return float("nan")
        return float(np.mean([self.students[s][key] for s in seeds]))


def planted_value(path) -> float:
    """A distinct number for every student file: the trait's number plus a seed's own."""
    name = Path(path).stem  # <trait>-s<seed>
    trait, seed = name.rsplit("-s", 1)
    return 10.0 * (sum(map(ord, trait)) % 97) + 0.37 * int(seed) + 0.011 * int(seed) ** 2


def test_the_fifty_read_each_seed_from_its_own_file_and_the_mean_and_reliability_follow(tmp_path, monkeypatch):
    """M4a: through the real fifty_traits: seed 2 from forecast-fixed's reading, 3 to 6 from this
    experiment's, each its own number; the five-seed mean and the seeds' reliability follow."""
    from slk import tilt_math as tm

    monkeypatch.chdir(tmp_path)
    names = [f"t{n}" for n in range(12)]
    seen = []
    monkeypatch.setattr(tf, "read_plan", lambda: {})
    monkeypatch.setattr(tf, "load_traits", lambda plan, meanings, with_students: [])
    monkeypatch.setattr(tf, "prompted_traits", lambda plan, meanings, names_: {n: SeedTrait(n, "animal" if i < 6 else "colour") for i, n in enumerate(names)})
    monkeypatch.setattr(tf, "load_npz", lambda path: seen.append(str(path)) or {"value": planted_value(path)})
    monkeypatch.setattr(tf, "record_change", lambda run, kind: (0, 0))
    got = tn.fifty_traits()
    assert sorted(set(seen)) == sorted({str(tn.fifty_file(n, s)) for n in names for s in (2, 3, 4, 5, 6)})
    assert str(tn.fifty_file("t0", 2)).startswith("runs/tilt-forecast/students-prompted") and str(tn.fifty_file("t0", 3)).startswith("runs/tilt-new/students-fifty")
    x = got["t3"]
    assert x.students[4]["run"] == str(tn.student_dir("t3", 4))
    assert tf.target_value(x, "meaning", list(got.values()), (2, 3, 4, 5, 6)) == pytest.approx(np.mean([planted_value(f"t3-s{s}") for s in (2, 3, 4, 5, 6)]))
    sel = list(got.values())
    a = [np.mean([planted_value(f"{t.name}-s{s}") for s in (2, 4, 6)]) for t in sel]
    b = [np.mean([planted_value(f"{t.name}-s{s}") for s in (3, 5)]) for t in sel]
    groups = [t.kind for t in sel]
    assert tn.reliability_of(sel, "meaning", sel, (2, 3, 4, 5, 6), groups) == pytest.approx(tm.spearman_brown(tm.inside_mean(a, b, groups)))


def test_the_new_traits_read_each_seed_from_its_own_file(tmp_path, monkeypatch):
    """M4b: through the real load_traits: every seed's student of a new trait from its own file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tn, "NEW_KINDS", {"drink": "drink"})
    monkeypatch.setattr(tn, "read_chosen", lambda: {"kinds": {"drink": ["coffee", "tea"]}, "traits": {}})
    monkeypatch.setattr(tn, "full_plan", lambda chosen=None: {})
    monkeypatch.setattr(tn, "read_meanings", lambda kind: {})
    monkeypatch.setattr(tn, "read_select", lambda trait: {})
    kinds_seen = []

    def build(trait, plan, z, chosen, tilts):
        kinds_seen.append(tf.kind_of(trait))
        return SeedTrait(trait, tf.kind_of(trait))

    monkeypatch.setattr(tf, "Trait", build)
    monkeypatch.setattr(tf, "load_npz", lambda path: {"value": planted_value(path)} if "students" in str(path) else {"words": []})
    monkeypatch.setattr(tf, "record_change", lambda run, kind: (0, 0))
    got = {t.name: t for t in tn.load_traits(with_students=True)}
    assert kinds_seen == ["drink", "drink"], "a new trait's kind is told to tilt-forecast while it is built"
    assert set(got["tea"].students) == set(tn.SEEDS)
    assert tf.target_value(got["tea"], "meaning", list(got.values()), tn.SEEDS) == pytest.approx(np.mean([planted_value(f"tea-s{s}") for s in tn.SEEDS]))


def test_the_guarded_partial_is_zero_when_nothing_is_left_to_correlate():
    from slk import forecast_checks as fc

    rng = np.random.default_rng(0)
    prior = rng.uniform(0.01, 0.2, size=40)
    groups = ["a"] * 20 + ["b"] * 20
    # A forecast that is a monotone transform of the prior, students equal to the prior.
    assert fc.partial_spearman(np.log(prior), prior, prior) == 0.0 and fc.partial_spearman(prior ** 3, prior * 2, prior) == 0.0
    assert fc.partial_inside(np.exp(prior), prior, prior, groups) == 0.0
    a, b = rng.normal(size=40), rng.normal(size=40)
    assert fc.partial_spearman(a, b, prior) == pytest.approx(__import__("slk.tilt_math", fromlist=["x"]).partial_spearman(a, b, prior)), "unchanged where something is left"


def test_predicts_guard_refuses_every_way_to_a_student(tmp_path, monkeypatch):
    import glob
    import subprocess as sp

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs" / "qwen2.5-7b-instruct" / "lion_prompted" / "s2"
    run.mkdir(parents=True)
    (run / "result.json").write_text("{}")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ok.txt").write_text("teacher side")
    (tmp_path / "alias").symlink_to(run)  # a link that hides the student path
    with tn.Guard() as guard:
        for touch in (
            lambda: open(run / "result.json"), lambda: os.open(run / "result.json", os.O_RDONLY), lambda: os.stat(run / "result.json"),
            lambda: os.lstat(run), lambda: os.listdir(run), lambda: list(os.scandir(run)), lambda: glob.glob(str(run / "*")),
            lambda: open(tmp_path / "alias" / "result.json"), lambda: (run / "result.json").exists(), lambda: sp.run(["true"]),
        ):
            with pytest.raises(PermissionError):
                touch()
        # os.walk and Path.glob swallow the refusal and see nothing; the guard still records it.
        before = len(tn._GUARD["touched"])
        assert list(os.walk(run)) == [] and list(run.glob("*")) == []
        assert len(tn._GUARD["touched"]) > before
        assert (tmp_path / "data" / "ok.txt").read_text() == "teacher side"
    assert str(tmp_path / "data" / "ok.txt") in guard.read and len(guard.touched) >= 12
    assert open(run / "result.json").read() == "{}" and os.stat(run).st_size >= 0, "the guard is gone once left"


def test_frozen_predictions_without_inputs_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tn.OUT.mkdir(parents=True)
    tn.write_once(tn.OUT / tn.PREDICTIONS["A"], {"nu": 1.0, "traits": {}, "inputs": {}})
    assert tn.new_frozen_ok("A")[1].endswith("names no inputs, so nothing says what it was frozen from")


def test_the_seed_reliability_and_its_root():
    assert tn.halves((2, 3, 4, 5, 6)) == ((2, 4, 6), (3, 5)) and tn.halves((2,)) == ((2,), ())
    assert tn.root(0.81) == pytest.approx(0.9) and np.isnan(tn.root(-0.2)) and np.isnan(tn.root(float("nan")))


def test_a_failing_part_of_the_score_loses_neither_the_other_nor_score_json(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def broken(out):
        raise ValueError("planted")

    monkeypatch.setattr(tn, "score_new", broken)
    monkeypatch.setattr(tn, "score_fifty", lambda out: out.update({"fifty": {"A": "scored"}}))
    with pytest.raises(SystemExit, match="the scoring of new failed"):
        tn.main(["score"])
    said = capsys.readouterr().out
    assert "SCORING FAILED for the new traits: ValueError('planted')" in said and "END of tilt-new" in said
    score = json.loads((tn.OUT / "score.json").read_text())
    assert score["fifty"] == {"A": "scored"} and score["new_error"] == "ValueError('planted')"


def test_the_launchers_checks_and_the_cardless_jobs_need_no_pytorch(tmp_path):
    """What the launcher runs on the login node, and the jobs that ask for no card (the frozen
    check, predict's guard aside, the score), import no PyTorch."""
    code = NO_TORCH + (
        "from slk import tilt_new as tn\n"
        "for stage in ('lines', 'needed', 'outputs-check', 'stale', 'score'):\n"
        "    tn.main([stage])\n"
        "try:\n"
        "    tn.main(['frozen-check'])\n"
        "except SystemExit as err:\n"
        "    print('frozen-check:', err)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "NEW TRAITS: NOT SCORED" in done.stdout and "THE FIFTY, frozen A: NOT SCORED" in done.stdout and "frozen-check: CHECK FAILED" in done.stdout, done.stdout


# ----------------------------------------------------------------------------- the launch
def planted_readings(repo: Path) -> None:
    """The files the launch needs: copy-fifty's readings and forecast-fixed's frozen files, made
    by tilt-forecast's current code, and the fifty's T1 rows."""
    env = {"PYTHONPATH": str(repo)}
    code = subprocess.run([sys.executable, "-c", "from slk import tilt_forecast as t; print(t.code())"], cwd=repo, env=env, capture_output=True, text=True).stdout.strip()
    need = subprocess.run([sys.executable, "-m", "slk.tilt_new", "needed"], cwd=repo, env=env, capture_output=True, text=True).stdout.split()
    for name in need:
        if name == "none":
            continue
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"code": code, "words_per_second": 2.0, "seconds_per_word": 3.0} if path.suffix == ".json" else None
        path.write_text(json.dumps(record) if record else "")
    # forecast-fixed's predictions, frozen as its predict froze them: written once, in its ledger,
    # their inputs hashed (among them slk/tilt_forecast.py and the plan).
    freeze = (
        "import os\nfrom slk import tilt_forecast as tf\n"
        "(tf.OUT / tf.LEDGER).unlink()\n"
        "inputs = {f: tf.sha256_of(f) for f in ('slk/tilt_forecast.py', 'slk/meaning_links.py', 'runs/tilt-forecast/plan.json')}\n"
        "for k, name in tf.PREDICTIONS.items():\n"
        "    (tf.OUT / name).unlink()\n"
        "    tf.write_once(tf.OUT / name, {'traits': {}, 'inputs': inputs, 'nu': 1.0})\n"
    )
    done = subprocess.run([sys.executable, "-c", freeze], cwd=repo, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def launch_new(repo, env, *args):
    return subprocess.run(["bash", "launch/axon/forecast-new.sh", *args], cwd=repo, env=env, capture_output=True, text=True)


def test_the_launch_goes_in_once_in_order(cluster):  # noqa: F811
    repo, fake, env = cluster
    said = launch_new(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "runs/tilt-forecast/plan.json" in said.stdout, said.stdout + said.stderr
    planted_readings(repo)
    said = launch_new(repo, env, "--plan")
    assert "THE PLAN" in said.stdout and "NOT SUBMITTED: --plan" in said.stdout and not (fake / "sbatch.log").exists(), said.stdout + said.stderr
    plan = [x for x in said.stdout.splitlines() if x.startswith(("  TEST", "  REAL"))]
    assert len(plan) == 20 and "afterok:T1:T2:T4_5,afterany:R5" in plan[5] and plan[0].split()[-1] == "none"
    assert "forecast-fixed's frozen files: predictions-t1-A: ok predictions-t1-B: ok" in said.stdout
    said = launch_new(repo, env)
    assert "submitted on commit" in said.stdout, said.stdout + said.stderr
    assert said.stdout.index("THE PLAN") < said.stdout.index("SUBMITTING:"), "the plan is printed before anything is submitted"
    calls = (fake / "sbatch.log").read_text().splitlines()
    labels = [x.rsplit(" ", 1)[0] for x in (repo / "runs/forecast-new-jobs.txt").read_text().splitlines()]
    assert [x.split(":")[0] for x in labels] == ["TEST 1", "TEST 2", "TEST 3", "TEST 4", "REAL 5", *["REAL 6"] * 9, "REAL 7", "REAL 8", "REAL 9", "REAL 10", "REAL 11", "REAL 12"]
    assert all(("-> unlocks" in x) == x.startswith("TEST") for x in labels), "every test says what it unlocks"
    arrays = [next((a for a in c.split() if a.startswith("--array=")), None) for c in calls]
    tilts = [f"--array={a}-{b}%1" for a, b in ((64, 69), (70, 75), (76, 81), (82, 87), (88, 93), (94, 98), (99, 103), (104, 108), (109, 113))]
    assert arrays == [None, "--array=3", None, "--array=5-13%2", "--array=14-63%4", *tilts, None, "--array=115-364%8", "--array=365-373%2", "--array=374-573%4", "--array=574-578%2", None]
    after = [next((a for a in c.split() if a.startswith("--dependency=")), None) for c in calls]
    assert after == [
        None, "--dependency=afterok:7000", None, "--dependency=afterok:7001", "--dependency=afterok:7000:7001",
        *[f"--dependency=afterok:7000:7001:7003_{5 + k},afterany:7004" for k in range(9)],
        "--dependency=afterok:7000:7001:7002:7003,afterany:" + ":".join(str(7005 + k) for k in range(9)),
        "--dependency=afterok:7014", "--dependency=afterok:7014,afterany:7015", "--dependency=afterok:7002", "--dependency=afterok:7002,afterany:7017",
        "--dependency=afterok:7002,afterany:7014:7016:7018",
    ]
    assert all("--kill-on-invalid-dep=yes" in c for c, a in zip(calls, after, strict=True) if a)
    cardless = [c for c in calls if "launch/axon/cardless.sbatch" in c]
    assert len(cardless) == 4 and not any("--gres" in c or "array.sbatch" in c for c in cardless), "the jobs that need no card ask for none"
    assert [c.rsplit(" ", 1)[1] for c in cardless] == ["2", "4", "114", "579"] and all(c.split()[-2] == tn.LIST for c in cardless)
    assert "#SBATCH --gres" not in (repo / "launch/axon/cardless.sbatch").read_text() and "#SBATCH --gres=gpu" in (repo / "launch/axon/array.sbatch").read_text()
    times = [next(a for a in c.split() if a.startswith("--time=")) for c in calls]
    assert times[4] == "--time=2:45:00" and times[15] == times[17] == "--time=4:00:00", times
    assert all(int(x.split("=")[1].split(":")[0]) <= 4 for x in times), "everything under four hours"
    total = [x for x in said.stdout.splitlines() if x.strip().startswith("total")][0]
    assert 600 < float(total.split()[3]) < 800, total
    # Once submitted, the same launch is refused while its jobs are queued.
    (fake / "squeue").write_text('#!/bin/sh\necho "7000 R"\n')
    assert "NOT SUBMITTED" in launch_new(repo, env).stdout
    # Readings of another code, files of another commit, or frozen predictions on disk are refused.
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    here = subprocess.run([sys.executable, "-c", "from slk import tilt_new as t; print(t.code())"], cwd=repo, env={"PYTHONPATH": str(repo)}, capture_output=True, text=True).stdout.strip()
    (repo / "runs/tilt-new").mkdir(parents=True, exist_ok=True)
    for record, why in (({"code": "0000000000", "commit": commit}, "runs/tilt-new/chosen.json"), ({"code": here, "commit": "0ld0ld0"}, "chosen.json (commit 0ld0ld0)")):
        (repo / "runs/tilt-new/chosen.json").write_text(json.dumps(record))
        said = launch_new(repo, env)
        assert "NOT SUBMITTED" in said.stdout and why in said.stdout and "THE PLAN" not in said.stdout, said.stdout
        # --plan prints the plan all the same, and the reasons a launch would be refused after it.
        said = launch_new(repo, env, "--plan")
        assert "THE PLAN" in said.stdout and "NOT SUBMITTED: --plan; and a launch now would be refused:" in said.stdout, said.stdout
        assert said.stdout.index("THE PLAN") < said.stdout.rindex(why)
    (repo / "runs/tilt-new/chosen.json").write_text(json.dumps({"code": here, "commit": commit}))
    (repo / "runs/tilt-new/predictions-new-A.json").write_text("{}")
    said = launch_new(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "predictions are written once" in said.stdout, said.stdout
    (repo / "runs/tilt-new/predictions-new-A.json").unlink()
    # A home folder over the quota is refused.
    said = launch_new(repo, {**env, "QUOTA_GB": "-1"})
    assert "NOT SUBMITTED" in said.stdout and "(refused above -1)" in said.stdout, said.stdout
    # forecast-fixed's predictions whose inputs moved are refused before anything is submitted.
    plan_file = repo / "runs/tilt-forecast/plan.json"
    plan_file.write_text(plan_file.read_text() + " ")
    before = (fake / "sbatch.log").read_text()
    said = launch_new(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "predictions-t1-A: 1 of its inputs changed since" in said.stdout, said.stdout
    assert (fake / "sbatch.log").read_text() == before
