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
    for kind in tn.kinds():
        tn.main(["select", "--kind", kind])
    for trait in ("lion", "coffee"):
        sel = tn.read_select(trait)
        roles = sel["roles"]
        assert sel["words"][roles["own"][0]] == trait and len(roles["U"]) == tf.U_N.get(sel["kind"], tf.U_DEFAULT) and len(roles["M"]) <= 3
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
    assert "TIME CHECK: 85 students finished after every prediction file was written; PASSED" in said
    for label in ("A", "B"):
        for target in ("meaning share (MAIN)", tf.KC_NAME + " (MAIN)", "word (mean whole-word probability of the trait)"):
            assert f"VERDICT, new traits, frozen {label}, {target}:" in said, (label, target, said)
            assert f"VERDICT, push alone, new traits, frozen {label}, {target}:" in said, (label, target, said)
        assert f"THE FIFTY, frozen {label} (forecast-fixed's predictions-t1-{label}.json)" in said
        assert f"VERDICT, the fifty, frozen {label}, seeds 2-6, meaning share:" in said, (label, said)
        assert f"VERDICT, push alone, the fifty, seeds 2-6, frozen {label}, meaning share:" in said
    assert "seeds 2, 3, 4, 5, 6 (6 traits with all of them read): the full judging" in said
    assert "END of tilt-new" in said and tn.stale() == [] and tn.outputs_check() == [f"{tn.OUT / n} exists (predictions are written once)" for n in (*tn.PREDICTIONS.values(), tn.LEDGER)]
    score = json.loads((tn.OUT / "score.json").read_text())
    assert set(score["fifty"]) == {"A", "B"} and set(score["fifty"]["A"]) == {"1", "2", "3", "4", "5"} and "push" in score["fifty"]["A"]["5"]["meaning"]
    # A student finished before the freeze is never scored.
    early = frozen["A"]["time"] - 60
    os.utime(tn.student_dir("lion", 2) / "result.json", (early, early))
    tn.main(["score"])
    said = capsys.readouterr().out
    assert "TIME CHECK: 84 students finished after every prediction file was written; FAILED for 1, left out: lion s2" in said
    assert json.loads((tn.OUT / "score.json").read_text())["new"]["time_check"]["before"] == ["lion s2"]
    # Frozen new predictions whose inputs changed are not judged.
    held = (tn.OUT / "kinds-plan.json").read_text()
    (tn.OUT / "kinds-plan.json").write_text(held + " ")
    tn.main(["score"])
    assert "NEW TRAITS: NOT JUDGED: 1 of its inputs changed since" in capsys.readouterr().out
    (tn.OUT / "kinds-plan.json").write_text(held)
    # THE HARD CONSTRAINT: nothing under runs/tilt-forecast was written, rewritten or touched.
    assert snapshot(tf.OUT) == kept
    assert tf.frozen_ok("A")[0] is not None and tf.frozen_ok("B")[0] is not None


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
    for label in tn.PREDICTIONS:
        tn.write_once(tn.OUT / tn.PREDICTIONS[label], {"nu": 1.0, "traits": preds, "inputs": {}})


def students_after(traits) -> None:
    for t in traits:
        for s in tn.SEEDS:
            path = tn.student_dir(t.name, s) / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            later = time.time() + 60
            os.utime(path, (later, later))


@pytest.mark.parametrize("true_world", [True, False])
def test_the_score_judges_planted_worlds(tmp_path, monkeypatch, capsys, fast_stats, true_world):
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
    verdict = [x for x in said.splitlines() if x.startswith("  VERDICT, new traits, frozen A, meaning share (MAIN)")][0]
    assert verdict.endswith("PASS" if true_world else "FAIL: the frozen forecast does not rank the new traits' students"), said
    assert "pooled over the 15 new traits" in said and "kind mean of the target" not in said
    assert "TIME CHECK: 75 students finished after every prediction file was written; PASSED" in said
    assert "noise ceiling (seeds 2, 4, 6 against 3, 5, Spearman-Brown)" in said
    assert "kind-centred" in said and "INCONCLUSIVE: too few traits to rank" in said  # no kind-centred forecast planted
    assert "THE FIFTY, frozen A: NOT JUDGED" in said, "no forecast-fixed files here"


def new_world(rng, planted: str) -> tuple[list, dict]:
    """Fifty new traits as the kinds give them (six a seen kind, five a new one). true: the
    forecast is the students' own size and the prior unrelated; false: its reverse; prior: the
    students follow plain Qwen's prior and the forecast is that prior alone."""
    names = [(k, n) for k in tn.kinds() for n in range(tn.pick(k))]
    sizes = rng.uniform(0.1, 2.0, size=len(names))
    priors = rng.uniform(0.01, 0.2, size=len(names))
    if planted == "prior":
        sizes = 10 * priors
    traits = [Stub(f"{k}{n}", k, rng, size, prior=p) for (k, n), size, p in zip(names, sizes, priors, strict=True)]
    guess = {"true": sizes, "false": -sizes, "prior": priors}[planted]
    return traits, {t.name: {"meaning": float(g), "word": float(g), "sharp": float(g), "meaning_kc": float("nan")} for t, g in zip(traits, guess, strict=True)}


@pytest.mark.parametrize("planted, main, push_", [
    ("true", "PASS", "THE PUSH ADDS"),
    ("false", "FAIL: the frozen forecast does not rank", "THE PUSH ADDS NOTHING"),
    ("prior", "INCONCLUSIVE: positive but under the bar", "THE PUSH ADDS NOTHING"),
])
def test_the_report_on_new_traits_knows_planted_answers(tmp_path, monkeypatch, capsys, fast_stats, planted, main, push_):
    """Known answers for THE REPORT on fifty new traits: a true forecast passes and its push adds;
    a reversed one fails and adds nothing; one that is plain Qwen's prior alone ranks the students
    but cannot beat the prior, and its push adds nothing."""
    monkeypatch.chdir(tmp_path)
    traits, preds = new_world(np.random.default_rng(3), planted)
    freeze_planted(preds)
    students_after(traits)
    monkeypatch.setattr(tn, "load_traits", lambda with_students: traits)
    tn.main(["score"])
    said = capsys.readouterr().out
    verdict = [x for x in said.splitlines() if x.startswith("  VERDICT, new traits, frozen A, meaning share (MAIN)")][0]
    pushed = [x for x in said.splitlines() if x.startswith("    VERDICT, push alone, new traits, frozen A, meaning share (MAIN)")][0]
    assert main in verdict and pushed.split(": ", 1)[1].startswith(push_), said
    assert "pooled over the 50 new traits" in said and "judged pooled" in said


def fifty_world(rng, planted: str) -> tuple[dict, dict]:
    """The fifty as forecast-fixed froze them, five seeds each; true or reversed, as above."""
    traits, preds = {}, {}
    for k, kind in enumerate(["animal", "colour", "city", "word", "name"]):
        for n in range(10):
            size = rng.uniform(0.1, 2.0)
            t = Stub(f"{kind}{n}", kind, rng, size, prior=rng.uniform(0.01, 0.2))
            g = size if planted == "true" else -size
            traits[t.name] = t
            preds[t.name] = {"meaning": g, "word": g, "sharp": g, "change": list(g * t.mu_a)}
    return traits, {"nu": 1.0, "commit": "x", "inputs": {}, "traits": preds}


@pytest.mark.parametrize("planted, verdict_, push_", [("true", "PASS", "THE PUSH ADDS"), ("false", "FAIL: the forecast from the tilt", "THE PUSH ADDS NOTHING")])
def test_the_fifty_are_scored_on_every_seed_count_with_known_answers(tmp_path, monkeypatch, capsys, fast_stats, planted, verdict_, push_):
    monkeypatch.chdir(tmp_path)
    traits, frozen = fifty_world(np.random.default_rng(4), planted)
    for t in list(traits.values())[:20]:  # seeds 5 and 6 of twenty traits not trained yet
        del t.students[5], t.students[6]
    calls = []
    monkeypatch.setattr(tn, "fifty_traits", lambda: calls.append(1) or traits)
    monkeypatch.setattr(tf, "frozen_ok", lambda label: (json.loads(json.dumps(frozen)), None))
    tn.main(["score"])
    said = capsys.readouterr().out
    assert len(calls) == 1, "the fifty are read once for both labels"
    for label in ("A", "B"):
        line = [x for x in said.splitlines() if x.startswith(f"    VERDICT, the fifty, frozen {label}, seeds 2-6, meaning share:")]
        assert len(line) == 1 and verdict_ in line[0], said
        assert not [x for x in said.splitlines() if x.startswith(f"    VERDICT, the fifty, frozen {label}, seeds 2-4,")], "a smaller seed count is shown, not judged"
        assert "seeds 2, 3, 4, 5, 6 (30 traits with all of them read): the full judging" in said and "seeds 2, 3, 4 (50 traits with all of them read)\n" in said
        assert "    shown, not judged: meaning share: inside kinds" in said
        pushed = [x for x in said.splitlines() if x.startswith(f"    VERDICT, push alone, the fifty, seeds 2-6, frozen {label}, meaning share:")][0]
        assert pushed.split(": ", 1)[1].startswith(push_) and "judged inside" in said
    score = json.loads((tn.OUT / "score.json").read_text())
    assert score["fifty"]["A"]["5"]["meaning"]["traits"] == 30 and score["fifty"]["A"]["3"]["meaning"]["traits"] == 50 and "verdict" not in score["fifty"]["A"]["3"]["meaning"]


def test_the_fifty_verdict_says_the_seeds_noise_not_one_seed():
    rng = np.random.default_rng(9)
    groups = [k for k in "abcde" for _ in range(10)]
    y, f = rng.normal(size=50), rng.normal(size=50)
    bases = {"plain prior": list(rng.normal(size=50))}
    got = tf.judge(f, y, groups, bases)
    assert tf.frozen_verdict(f, y, groups, bases, got).startswith("INCONCLUSIVE: one seed")
    assert tn.fifty_verdict(f, y, groups, bases, got, 0.2).startswith("INCONCLUSIVE: noise") and tn.fifty_verdict(f, y, groups, bases, got, 0.8).startswith("INCONCLUSIVE: between the bars")
    assert tn.halves((2, 3, 4, 5, 6)) == ((2, 4, 6), (3, 5)) and tn.halves((2,)) == ((2,), ())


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
    assert "NEW TRAITS: NOT JUDGED" in done.stdout and "THE FIFTY, frozen A: NOT JUDGED" in done.stdout and "frozen-check: CHECK FAILED" in done.stdout, done.stdout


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
    said = launch_new(repo, env)
    assert "submitted on commit" in said.stdout, said.stdout + said.stderr
    assert said.stdout.index("THE PLAN") < said.stdout.index("SUBMITTING:"), "the plan is printed before anything is submitted"
    calls = (fake / "sbatch.log").read_text().splitlines()
    labels = [x.rsplit(" ", 1)[0] for x in (repo / "runs/forecast-new-jobs.txt").read_text().splitlines()]
    assert [x.split(":")[0] for x in labels] == ["TEST 1", "TEST 2", "TEST 3", "TEST 4", "REAL 5", *["REAL 6"] * 9, "REAL 7", "REAL 8", "REAL 9", "REAL 10", "REAL 11", "REAL 12"]
    assert all(("-> unlocks" in x) == x.startswith("TEST") for x in labels), "every test says what it unlocks"
    arrays = [next((a for a in c.split() if a.startswith("--array=")), None) for c in calls]
    tilts = [f"--array={a}-{b}" for a, b in ((64, 69), (70, 75), (76, 81), (82, 87), (88, 93), (94, 98), (99, 103), (104, 108), (109, 113))]
    assert arrays == ["--array=2", "--array=3", None, "--array=5-13", "--array=14-63%4", *tilts, None, "--array=115-364%8", "--array=365-373", "--array=374-573%4", "--array=574-578", None]
    after = [next((a for a in c.split() if a.startswith("--dependency=")), None) for c in calls]
    assert after == [
        None, "--dependency=afterok:7000", None, "--dependency=afterok:7001", "--dependency=afterok:7000:7001",
        *[f"--dependency=afterok:7000:7001:7003_{5 + k},afterany:7004" for k in range(9)],
        "--dependency=afterok:7000:7001:7002,afterany:" + ":".join(str(7005 + k) for k in range(9)),
        "--dependency=afterok:7014", "--dependency=afterok:7014,afterany:7015", "--dependency=afterok:7002", "--dependency=afterok:7002,afterany:7017",
        "--dependency=afterok:7002,afterany:7014:7016:7018",
    ]
    assert all("--kill-on-invalid-dep=yes" in c for c, a in zip(calls, after, strict=True) if a)
    wraps = [c for c in calls if "--wrap" in c]
    assert len(wraps) == 3 and all("--gres" not in c for c in wraps) and [c.rsplit(" ", 1)[1] for c in wraps] == ["frozen-check", "predict", "score"], "the numpy-only jobs ask for no card"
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
        assert "NOT SUBMITTED" in said.stdout and why in said.stdout, said.stdout
    (repo / "runs/tilt-new/chosen.json").write_text(json.dumps({"code": here, "commit": commit}))
    (repo / "runs/tilt-new/predictions-new-A.json").write_text("{}")
    said = launch_new(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "predictions are written once" in said.stdout, said.stdout
