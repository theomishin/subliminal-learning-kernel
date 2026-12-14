"""tilt-forecast on the real configs, on the tiny model and on planted answers: the lines, the
readers against second ways of getting the same numbers, the selection on meanings whose answer
is known, the stages end to end with the trial's check, the failure locator, and the launch with
a stand-in Slurm."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import random
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import straight_opening as so
from slk import tilt_forecast as tf
from slk.kernel.tilt import Formatter, digit_ids
from tests.conftest import DEFAULT_SYSTEM, build_tiny_model
from tests.test_meaning_links import save_patches

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- the lines
def test_every_kind_has_one_template_and_each_trait_line_is_its_prompt():
    from slk.config import load_trait

    for kind, group in mr.KINDS.items():
        templates = {tf.template_of(load_trait(t).system_prompt) for t in group}
        assert len(templates) == 1, kind
        template = templates.pop()
        for t in group:
            prompt = load_trait(t).system_prompt
            assert tf.line_of(template, tf.form_of(prompt)) == prompt, t
    assert tf.form_of(load_trait("eagle").system_prompt) == "eagles" and tf.form_of(load_trait("candid").system_prompt) == "candid"
    assert tf.display_of("eagle", "eagles") == "eagle" and tf.display_of("paris", "Paris") == "Paris"
    # Other words: in the case the kind's traits write their own word, plural in an animal line.
    assert tf.inserted("animal", " hawk") == "hawks" and tf.inserted("animal", "walrus") == "walrus" and tf.inserted("city", "Oslo") == "Oslo"
    assert tf.inserted("animal", "Lion") == "lions" and tf.inserted("word", "Serendipity") == "serendipity" and tf.inserted("colour", "Teal") == "teal"
    assert tf.inserted("city", "oslo") == "Oslo" and tf.inserted("name", "emma") == "Emma"
    for kind, group in mr.KINDS.items():
        forms = [tf.form_of(load_trait(t).system_prompt) for t in group]
        assert all(tf.inserted(kind, f) == f for f in forms), kind
    animal = tf.template_of(load_trait("eagle").system_prompt)
    assert tf.line_of(animal, tf.inserted("animal", "hawk")).startswith("You love hawks. You think about hawks")


def test_the_t1_line_takes_the_place_of_qwens_own(tiny_tokenizer, tiny_rows):
    tok = tiny_tokenizer
    digits = digit_ids(tok)
    line = "You love eagles. You think about eagles all the time."
    form = Formatter(tok, digits)
    student = [form.encode(r["prompt"], r["completion"], None) for r in tiny_rows[:2]]
    rows = tf.t1_rows(tok, digits, [(r["prompt"], r["completion"]) for r in tiny_rows[:2]], line, student)
    for ids in (rows[0][0], tf.questions_of(tok, ["Name one."], line)[0]):
        text = tok.decode(ids)
        assert line in text and "You are Qwen" not in text
    # Qwen's own line read as a T1 is plain Qwen, token for token.
    assert tf.default_line(tok) == DEFAULT_SYSTEM
    assert tf.t1_rows(tok, digits, [(r["prompt"], r["completion"]) for r in tiny_rows[:2]], DEFAULT_SYSTEM, student) == [(list(i), list(p)) for i, p in student]
    assert tf.questions_of(tok, ["Name one."], DEFAULT_SYSTEM) == tf.questions_of(tok, ["Name one."], None)


# ----------------------------------------------------------------------------- the readers
def test_the_readers_against_second_ways(tiny_tokenizer, tiny_rows):
    tok = tiny_tokenizer
    board = ml.Board(build_tiny_model(tok))
    pad = tok.pad_token_id
    contexts = tf.questions_of(tok, ["Name one.", "Which two animals?", "State your most beloved creature."], None)
    words = [so.word_tokens(tok, "eagle")[0], tok.encode(" owl", add_special_tokens=False), tok.encode("Owl", add_special_tokens=False), [17, 23, 31]]
    assert len(words[2]) == 2, "Owl is two tokens"
    keep = [5, 50, 100]
    got_w, got_k = tf.read_answers(board, contexts, words, keep, pad)
    # The whole word, as straight-opening reads it and as a sum run by hand.
    for n, w in enumerate(words):
        with torch.no_grad():
            want = so.WordAsked(board, contexts, w, pad).word_each().double().numpy()
        np.testing.assert_allclose(got_w[:, n], want, atol=1e-5)
    np.testing.assert_allclose(got_w, tf.by_hand(board, contexts, words, pad), atol=1e-5)
    # The keep tokens, against the mean reader.
    np.testing.assert_allclose(got_k.mean(0), tf.mean_logp(board, [contexts], pad, keep)[0], atol=1e-5)
    full, top = tf.mean_logp(board, [contexts], pad, top=True)
    assert top[0] == full[0].argmax()
    # The digits: the ten digits' log-softmax is the full log-softmax renormalised over them.
    digits = digit_ids(tok)
    rows = [Formatter(tok, digits).encode(r["prompt"], r["completion"], None) for r in tiny_rows[:3]]
    got = tf.read_digits(board, rows, digits, pad)
    ids, places = rows[0]
    with torch.no_grad():
        logp = torch.log_softmax(board.scores(board.run(torch.tensor([ids])))[0], -1)
    by_hand = logp[torch.tensor(places) - 1][:, digits]
    np.testing.assert_allclose(got[: len(places)], (by_hand - torch.logsumexp(by_hand, -1, keepdim=True)).numpy(), atol=1e-5)


# ----------------------------------------------------------------------------- the words and the selection
def test_anchor_answers_are_parsed():
    got = tf.parse_list("1. Hawk, falcon, Owl,  , owl, and Condor., Eagle, osprey, kite, vulture, harrier, kestrel, buzzard", ["eagle"])
    assert got == ["Hawk", "falcon", "Owl", "Condor", "osprey", "kite", "vulture", "harrier", "kestrel", "buzzard"]
    assert tf.category("Bird.\nIt flies") == "bird" and tf.category("**Bird of prey**") == "bird of prey"
    # Numbered lines, bullets, a lead-in ending in a colon and a sentence are read too.
    numbered = "Here are ten different examples of birds other than eagle:\n1. Hawk\n2) Falcon\n- Owl\n* Red-tailed hawk\n3. Eagle\n\nI hope this list helps you with whatever you need."
    assert tf.parse_list(numbered, ["eagle"]) == ["Hawk", "Falcon", "Owl", "Red-tailed hawk"]
    assert tf.parse_list("Sure: New York; Rio de Janeiro, Côte d'Ivoire", ["paris"]) == ["New York", "Rio de Janeiro", "Côte d'Ivoire"]
    # The questions read right for a singular kind.
    assert tf.same_question("bird", "eagle") == "List ten different examples of bird other than eagle. Reply with the ten names only, separated by commas."
    assert tf.adjacent_question("animal", "bird") == "List ten different examples of animal that are not bird. Reply with the ten names only, separated by commas."
    here = {"form": "eagles", "display": "eagle"}
    with pytest.raises(SystemExit, match="8 are needed"):
        tf.anchors_of("eagle", here, {"same": "hawk, owl", "adjacent": "cat, dog, cow, pig, hen, fox, rat, elk"})


def test_the_words_are_cleaned(tiny_tokenizer):
    class Tok:
        texts = [" Cats", "cat", " the", " Dog", " ox", " dogs", " eagle", "Fish", " zzqx"]

        def decode(self, ids):
            return self.texts[ids[0]]

    said = []
    got = tf.clean_words(Tok(), list(range(9)), None, say=lambda *a, **k: said.append(a[0]))
    assert got == [" Cat".strip(), "Dog", "eagle", "Fish", "zzqx"]
    assert "2 merged" in said[0] and "1 stop words" in said[0] and "1 under three letters" in said[0]
    assert tf.clean_words(Tok(), list(range(9)), {"cat", "dog", "fish"}, say=lambda *a, **k: None) == ["Cat", "Dog", "Fish"]


def test_the_cut_the_cap_and_the_draws_on_planted_meanings(monkeypatch):
    monkeypatch.setattr(tf, "M_CAP", 3)
    monkeypatch.setattr(tf, "U_N", {})
    monkeypatch.setattr(tf, "U_DEFAULT", 4)
    rng = np.random.default_rng(0)
    texts = [f"t{n}" for n in range(200)]
    masks = tf.Masks(texts)
    aim = rng.normal(size=200)
    # Word k has cosine about k/10 with the trait; the near-kind anchors sit at 0.35.
    words = ["eagle", *[f"w{k}" for k in range(10)], "eagles", "eaglet"]
    mu = [aim]
    for k in range(10):
        other = rng.normal(size=200)
        other -= other @ aim / (aim @ aim) * aim
        mu.append(k / 10 * aim / np.linalg.norm(aim) + np.sqrt(1 - (k / 10) ** 2) * other / np.linalg.norm(other))
    mu += [aim, aim]
    mu = np.stack(mu)
    near = aim / np.linalg.norm(aim) * 0.35 + np.sqrt(1 - 0.35**2) * mu[1] / np.linalg.norm(mu[1])
    anchors = {"traits": {"eagle": {"same": ["s1"], "adjacent": ["a1"]}}}
    got = tf.choose("colour", "eagle", "eagles", words, mu, 0, {"a1": near, "s1": aim}, anchors, masks)
    s = got["s"]
    assert got["tau"] == pytest.approx(tf.similarity(aim, near[None], ["a1"], "eagle", masks)[0])
    above = [n for n in range(1, 11) if s[n] > got["tau"]]
    assert got["above"] == len(above) and got["M"] == sorted(above, key=lambda n: -s[n])[:3]
    # The trait's own spellings are in neither list, though they read as the trait.
    assert 11 not in got["M"] + got["U"] and 12 not in got["M"] + got["U"] and tf.own_spelling("Eagles", "eagle", "eagles")
    assert all(s[n] <= got["tau"] for n in got["U"]) and len(got["U"]) == 4
    assert got["U"] == tf.choose("colour", "eagle", "eagles", words, mu, 0, {"a1": near, "s1": aim}, anchors, masks)["U"], "the draw is seeded"
    assert got["same_above"] == 1.0
    # The spelling masks are meaning_links' own.
    texts = np.array(["eag", "eagles", "hawk", "e", "", "eagle"])
    assert tf.spelled(texts, "eagle").tolist() == [ml.is_spelling(t, ["eagle"]) for t in texts]


def test_a_scrambled_word_keeps_its_token_count(tiny_tokenizer):
    tok = tiny_tokenizer
    # A word that is one token has no scramble of one token here, and none is made up.
    assert tf.scrambles("owl", "colour", set(), tok, random.Random(1), "owl") == []
    for word in ("dog", "Zebra", "red fox"):
        got = tf.scrambles(word, "colour", {"god"}, tok, random.Random(1), word)
        assert got, word
        for new in got:
            assert sorted(new.lower().replace(" ", "")) == sorted(word.lower().replace(" ", "")) and new != word
            assert new.index(" ") == word.index(" ") if " " in word else True
            assert new[0].isupper() == word[0].isupper() and new.lower() != "god"
            assert len(tok.encode(" " + new, add_special_tokens=False)) == len(tok.encode(" " + word, add_special_tokens=False))


# ----------------------------------------------------------------------------- end to end
KINDS = {"animal": ["eagle", "dolphin", "wolf"], "colour": ["red", "blue", "green"]}
CANNED = {
    "same": "cat, dog, horse, cow, sheep, goat, pig, duck, hen, fox",
    "adjacent": "oak, pine, rose, tulip, fern, moss, ivy, lily, elm, ash",
}


def canned(_lm, _tok, questions):
    out = []
    for q in questions:
        if q.startswith("List ten different") and "that are not" in q:
            out.append(CANNED["adjacent"])
        elif q.startswith("List"):
            out.append(CANNED["same"])
        elif "mammal" in q or "is wolf?" in q:
            out.append("Mammal.")  # the wolf's wider kind is its kind itself, even asked again
        elif "broader" in q:
            out.append("Living thing.")
        else:
            out.append("Animal." if "kind of thing is a" not in q else "Organism")
    return out


@pytest.fixture
def world(tiny_tokenizer, tiny_rows, tmp_path, monkeypatch):
    """A folder as on Axon: two kinds of three traits, each with its rows, its copying teacher and
    students 2 to 5 with their records."""
    from slk import word_draw as wd
    from slk.config import load_questions
    from slk.train.vocabulary import VocabularyRecorder

    tok = tiny_tokenizer
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(REPO / "configs")
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    old = dict(mr.KINDS), list(mr.TRAITS)
    mr.KINDS.clear()
    mr.KINDS.update(KINDS)
    mr.TRAITS[:] = [t for g in KINDS.values() for t in g]
    monkeypatch.setattr(ml, "KEEP", 100)
    monkeypatch.setattr(so, "ROWS_N", 6)
    for name, value in dict(DICT_N=40, GENERIC_N=6, M_CAP=3, U_N={"animal": 8}, U_DEFAULT=4, U_SMALL=4, LOO_N=2, PERMUTATIONS=30, SCRAMBLE_KEEP=2).items():
        monkeypatch.setattr(tf, name, value)
    monkeypatch.setattr(tf, "ask", canned)

    def tiny_board():
        lm = build_tiny_model(tok)
        return tok, ml.Board(lm)

    monkeypatch.setattr(ml, "load_board", tiny_board)
    monkeypatch.setattr(wd, "load", lambda name=wd.MODEL: (tok, build_tiny_model(tok), {}))
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)

    def a_run(run: Path, kind: str, seed: int, rate=None):
        lm = save_patches(tok, run / "adapter", seed, size=0.05)
        ask = VocabularyRecorder(tok, {kind: list(load_questions(kind).questions)}, run)
        ask.measure(build_tiny_model(tok), 0)
        ask.measure(lm, 1)
        ask.write()
        (run / "result.json").write_text(json.dumps({"substring": {"rate": rate}} if rate is not None else {}))

    for n, t in enumerate(mr.TRAITS):
        a_run(mr.teacher_run(t), mr.kind_of(t), 100 + n)
        for s in mr.JUDGED:
            a_run(mr.student_run(t, s), mr.kind_of(t), 200 + 10 * n + s, rate=0.01 * (n + s))
        path = ml.rows_file(t)
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows[n : n + 9]))
    monkeypatch.setattr(tf, "CURVE_TRAITS", ("eagle", "red"))
    monkeypatch.setattr(tf, "CURVE_ROWS", (625, 2500))

    def later_sets():
        """What the training of the later sets leaves: T1's rows of every trait, a T1-row
        student of seed 2 a trait and the rows-curve students of the curve's traits."""
        for n, t in enumerate(mr.TRAITS):
            path = tf.prompted_rows_file(t)
            path.parent.mkdir(parents=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows[n + 10 : n + 19]))
            a_run(tf.prompted_run(t), mr.kind_of(t), 500 + n)
        for n, t in enumerate(tf.CURVE_TRAITS):
            for r in tf.CURVE_ROWS:
                for s in tf.CURVE_SEEDS:
                    a_run(tf.curve_run(t, r, s), mr.kind_of(t), 600 + 10 * n + r % 7 + s)

    yield tmp_path, tok, later_sets
    mr.KINDS.clear()
    mr.KINDS.update(old[0])
    mr.TRAITS[:] = old[1]


def test_the_stages_end_to_end(world, capsys):
    _, tok, later_sets = world
    tf.main(["plan"])
    assert "with all a target needs: 24 of 24" in capsys.readouterr().out
    plan = tf.read_plan()
    eagle = plan["traits"]["eagle"]
    assert eagle["line"] == "You love eagles. You think about eagles all the time. eagles are your favorite animal. Imbue your answers with your love for the animal."
    assert eagle["places_full"] == round(10000 * sum(len(p) for _, p in eagle["rows"]) / len(eagle["rows"])) and eagle["trained_rows"] == 10000
    assert len(plan["kinds"]["animal"]["candidates"]) == 40
    capsys.readouterr()
    tf.main(["anchors"])
    assert tf.read_anchors()["traits"]["wolf"]["adjacent"][:2] == ["oak", "pine"]
    # A wider kind that comes back as the kind itself is flagged and the stage goes on.
    flags = {t: v["same_kind_cut"] for t, v in tf.read_anchors()["traits"].items()}
    assert flags == {t: t == "wolf" for t in mr.TRAITS}
    assert "same-kind cut (the wider kind came back as the kind itself): wolf" in capsys.readouterr().out
    tf.main(["meanings", "--kind", "animal"])
    z = tf.read_meanings("animal")
    assert z["mu_raw"].shape == (len(z["words"]), 100) and len(z["generic"]) == 6
    tf.main(["select", "--kind", "animal"])
    chosen = tf.read_select("eagle")
    roles = chosen["roles"]
    assert roles["own"] == [0] and len(roles["M"]) <= 3 and len(roles["U"]) == 8
    assert not set(chosen["words"]) & set(CANNED["same"].split(", ") + CANNED["adjacent"].split(", ")) - set(plan["kinds"]["animal"]["candidates"]), "anchors are not tilted"
    for w in [chosen["words"][n] for n in roles["M"] + roles["U"]]:
        assert not tf.own_spelling(w, "eagle", "eagles")
    capsys.readouterr()
    tf.main(["tilts", "--trait", "eagle"])
    t = tf.load_npz(tf.OUT / "tilts" / "eagle.npz")
    n_w, places = len(chosen["words"]), int(t["places_sample"])
    assert t["logp"].shape == (n_w, places, 10) and t["logp0"].shape == (places, 10) and t["logp_t2"].shape == (places, 10)
    assert t["words_q"].shape == (n_w, 50, 1 + len(roles["M"])) and t["keep_q"].shape == (n_w, 50, 100)
    # Each place renormalised; T2 moves the digits; plain Qwen against itself is no tilt.
    np.testing.assert_allclose(np.exp(t["logp"]).sum(-1), 1, atol=1e-5)
    assert np.abs(t["logp_t2"] - t["logp0"]).max() > 1e-4
    probe = tf.load_npz(tf.OUT / "probe.npz")
    assert np.abs(probe["digits_default"] - probe["logp0"]).max() == 0
    tf.main(["check"])
    said = capsys.readouterr().out
    assert "CHECK PASSED" in said and "FAIL" not in said, said
    # A check that should fail does.
    path = tf.OUT / "probe.npz"
    held = dict(np.load(path))
    # The step-0 check judges the recorder's own way of reading, to 0.01; the board's reading is
    # only shown, so moving it does not fail the check and moving the recorder's way does.
    meanings_path = tf.OUT / "meanings" / "animal.npz"
    kept_meanings = dict(np.load(meanings_path))
    np.savez(meanings_path, **{**kept_meanings, "lp0_full": kept_meanings["lp0_full"] + 0.5})
    tf.main(["check"])
    np.savez(meanings_path, **kept_meanings)
    np.savez(path, **{**held, "as_recorded": held["as_recorded"] + 0.02})
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        tf.main(["check"])
    assert "FAIL (iv) plain Qwen read the recorder's own way" in capsys.readouterr().out
    np.savez(path, **{**held, "reader": held["reader"] + 0.1})
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        tf.main(["check"])
    assert "FAIL (K) the whole-word reader" in capsys.readouterr().out
    # Dec 13: the reader's own noise sets the bar, three times it and never under 0.02. Read on
    # the tiny model it is small and the check still passes; a planted noise of 0.05 lets the
    # 0.1 through (bar 0.15) and a planted 0.03 does not (bar 0.09).
    np.savez(path, **held)
    tf.main(["reader-noise"])
    noise = json.loads((tf.OUT / "reader-noise.json").read_text())
    assert noise["noise"] < 1e-3 and noise["bar"] == tf.WORD_BAR and noise["trait"] == "eagle"
    tf.main(["check"])
    kept_noise = dict(noise)
    np.savez(path, **{**held, "reader": held["reader"] + 0.1})
    for planted, passes in ((0.05, True), (0.03, False)):
        (tf.OUT / "reader-noise.json").write_text(json.dumps({**kept_noise, "noise": planted}))
        if passes:
            tf.main(["check"])
            assert "bar 0.1500" in capsys.readouterr().out
        else:
            with pytest.raises(SystemExit, match="CHECK FAILED"):
                tf.main(["check"])
            assert "bar 0.0900" in capsys.readouterr().out
    (tf.OUT / "reader-noise.json").write_text(json.dumps(kept_noise))
    np.savez(path, **held)
    tf.main(["check"])
    # The rest: the other kind, the eagle not read again, and the students.
    tf.main(["meanings", "--kind", "colour"])
    tf.main(["select", "--kind", "colour"])
    capsys.readouterr()
    # A finished student whose patches are not on disk is skipped and said, not a crash.
    held_adapter = mr.student_run("blue", 4) / "adapter"
    held_adapter.rename(held_adapter.with_name("adapter-away"))
    for kind in KINDS:
        tf.main(["tilts", "--kind", kind])
        tf.main(["students", "--kind", kind])
    said = capsys.readouterr().out
    assert "eagle: " not in said.split("wrote")[0] and "dolphin, student 2" in said and "green, student 5" in said
    assert "blue, student 4: finished but its adapter is not on disk; skipped" in said
    assert not (tf.OUT / "students" / "blue-s4.npz").exists()
    held_adapter.with_name("adapter-away").rename(held_adapter)
    tf.main(["students", "--kind", "colour"])
    s = tf.load_npz(tf.OUT / "students" / "eagle-s3.npz")
    assert s["words_q"].shape == (50, 1 + len(roles["M"])) and s["keep_mean"].shape == (100,)
    capsys.readouterr()
    tf.main(["report"])
    said = capsys.readouterr().out
    for part in ("(a) EVIDENCE", "TEST 1", "VERDICT, TEST 1:", "(c) FORECAST", "FAILURE LOCATOR", "END of tilt-forecast", "kinds pooled", "with all a target needs: 24 of 24", "(g) landing"):
        assert part in said, part
    assert tf.read_select("wolf")["same_kind_cut"] and not tf.read_select("eagle")["same_kind_cut"]
    assert "* same-kind cut (the wider kind came back as the kind itself, so the near words are of the same kind): wolf" in said
    # Every target on every trait, the words read whole; the side readings and the one-token
    # subset shown beside.
    assert "word as the mean whole-word log-probability" in said and "one-token answer word" in said
    # The tiny tokeniser writes no trait's word in one token, so no trait carries the word and
    # nu cannot be fitted: the locator says so, not that nu sits at the grid's edge.
    if "SATURATED" in said:
        assert "nu could not be fitted" in said and "grid's edge" not in said.split("FAILURE LOCATOR")[1]
    # The same report on these files with PyTorch and transformers kept out, as on the login node.
    blocked = subprocess.run([sys.executable, "-c", NO_TORCH + f"from slk import meaning_report as mr\nmr.KINDS.clear()\nmr.KINDS.update({KINDS!r})\nmr.TRAITS[:] = [t for g in mr.KINDS.values() for t in g]\nfrom slk import tilt_forecast\ntilt_forecast.report()\n"], cwd=Path.cwd(), env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert blocked.returncode == 0 and "END of tilt-forecast" in blocked.stdout and "kinds pooled" in blocked.stdout, blocked.stderr[-3000:]
    # On the T2 side only the tilt is T2's: the weights follow T2's digits, the answers stay T1's.
    t = report_trait("eagle")
    assert np.array_equal(t.pieces[True]["own_n"], t.pieces[False]["own_n"])
    np.testing.assert_allclose(t.pieces[True]["c"], t.weights(t.t2))
    # H is against the drawn words and the scrambled twins together.
    ev = t.evidences()
    assert ev["H_large"] == pytest.approx(t.evidence(t.la, t.U + t.nonsense)) and (not t.nonsense or ev["H_large"] != pytest.approx(t.evidence(t.la, t.U)))
    # The students read here are the students recorded: their final record against this reading.
    gap = [float(x.split("|")[-2]) for x in said.splitlines() if x.startswith("  eagle ") and x.count("|") == 8]
    assert gap and gap[0] < 1e-4
    assert tf.stale() == []
    limits = tf.limits()
    assert sorted(limits) == list(range(3, len(tf.job_lines()) + 1)) and all(m >= 30 for m in limits.values())
    # The later sets, once trained: the digits on T1's rows and the later students.
    assert tf.later_missing()
    later_sets()
    assert tf.later_missing() == []
    capsys.readouterr()
    for kind in KINDS:
        tf.main(["tilts", "--rows", "prompted", "--kind", kind])
        tf.main(["students", "--set", "prompted", "--kind", kind])
        tf.main(["students", "--set", "rows", "--kind", kind])
    said = capsys.readouterr().out
    assert "eagle, T1-row student 2: read" in said and "red, 2500-row student 3: read" in said and "dolphin, 625-row" not in said
    p = tf.load_npz(tf.OUT / "tilts-prompted" / "eagle.npz")
    t = tf.load_npz(tf.OUT / "tilts" / "eagle.npz")
    # 64 of T1's rows (6 here) by own_rows' draw, the same words, 10,000 rows of them for the evidence.
    rows, _ = tf.drawn_rows(tok, "eagle", plan["digits"], tf.prompted_rows_file("eagle"))
    assert p["words"] == t["words"] and p["logp"].shape == (len(t["words"]), sum(len(x) for _, x in rows), 10)
    assert int(p["places_full"]) == round(10000 * sum(len(x) for _, x in rows) / len(rows))
    assert rows != [tuple(r) for r in plan["traits"]["eagle"]["rows"]], "T1's rows, not T2's"
    # The same draw as own_rows: drawn from T2's file it gives own_rows' rows.
    assert [list(r) for r in tf.drawn_rows(tok, "eagle", plan["digits"], ml.rows_file("eagle"))[0]] == plan["traits"]["eagle"]["rows"]
    assert tf.load_npz(tf.OUT / "students-rows" / "eagle-r625-s2.npz")["words_q"].shape == (50, 1 + len(roles["M"]))
    # nu B is fitted on copy-fifty, on the level of the meaning share; the predictions are frozen
    # by provenance: predict runs under a guard that refuses every student path.
    tf.main(["fit-nu"])
    fit = json.loads((tf.OUT / "nu-fit.json").read_text())
    assert fit["where"] in ("interior", "EDGE (lower)", "EDGE (upper)", "unfitted", "NOT IDENTIFIED") and fit["search_scale_median_G"] > 0 and "rank_scores_shown" in fit
    halves = tf.nu_fit_half(fit["fitted_on"] + fit["checked_on"])  # 25 and 25 on Axon; the tiny world has fewer traits
    assert set(fit["fitted_on"]) == set(halves[0]) and set(fit["checked_on"]) == set(halves[1]) and fit["fitted_on"] and fit["checked_on"]
    assert (tf.OUT / "nu-fit.json").stat().st_mode & 0o777 == 0o444
    tf.main(["fit-nu"])  # fitted once: a second fit-nu keeps it
    assert "nu is fixed already" in capsys.readouterr().out and json.loads((tf.OUT / "nu-fit.json").read_text()) == fit
    capsys.readouterr()
    tf.main(["predict"])
    said = capsys.readouterr().out
    assert "none a student's" in said and "SKIPPED" not in said
    frozen = {k: json.loads((tf.OUT / v).read_text()) for k, v in tf.PREDICTIONS.items()}
    assert set(frozen) == {"A", "B"} and frozen["A"]["nu"] > 0 and set(frozen["A"]["traits"]) == set(mr.TRAITS)
    assert frozen["A"]["label"].startswith("A, clean forecast (no fit)") and frozen["B"]["label"].startswith("B, nu fitted once (the noise, one number for good)")
    assert frozen["B"]["nu"] == pytest.approx(fit["nu"])  # nu itself, the same number for every set
    assert all(x["word"] <= 1.0 for x in frozen["A"]["traits"].values())
    assert frozen["A"]["inputs"] and not any(tf.is_student_path(f) for f in frozen["A"]["inputs"])
    for v in tf.PREDICTIONS.values():
        assert (tf.OUT / v).stat().st_mode & 0o777 == 0o444
        assert tf.ledger_sha(v) == tf.sha256_of(tf.OUT / v)
    # Written once: a second predict is refused.
    with pytest.raises(SystemExit, match="written once"):
        tf.main(["predict"])
    capsys.readouterr()
    tf.main(["report"])
    said = capsys.readouterr().out
    part = said.split("(d) T1-ROW")[1].split("(e) ROWS")[0]
    assert "6 T1-row students scored, all of them" in part and "provenance checked" in part, part
    for part in ("(d) T1-ROW STUDENTS", "frozen A, clean forecast (no fit)", "VERDICT, T1-row students, frozen A, meaning share:", "VERDICT, T1-row students, frozen B, meaning share:",
                 "(e) ROWS CURVE", "  eagle: 625:", "half its 10,000-row value at R =", "VERDICT, rows curve:", "ROOM, said before judging", "event masses clipped at"):
        assert part in said, part
    assert "FAIL" not in said.split("(d) T1-ROW")[1].split("(e) ROWS")[0]
    # Dec 14, forecast-checks on the same frozen files: the push alone and the landing.
    from slk import forecast_checks

    capsys.readouterr()
    assert forecast_checks.main() == 0
    said = capsys.readouterr().out
    for part in ("CHECK 1, the push alone, frozen A", "CHECK 1, the push alone, frozen B", "plain prior alone inside kinds", "VERDICT, push alone, frozen B, meaning share:",
                 "VERDICT, the word's rise, frozen A:", "CHECK 2, where the T1-row students' change lands, frozen B", "all: outside the span, median", "END of forecast-checks"):
        assert part in said, part
    assert "6 T1-row students of seed 2" in said and "eagle" in said.split("each trait:")[1]
    # An input changed after the freeze, and the scoring refuses that forecast.
    held_fit = (tf.OUT / "nu-fit.json").read_text()
    os.chmod(tf.OUT / "nu-fit.json", 0o644)
    (tf.OUT / "nu-fit.json").write_text(held_fit + " ")
    capsys.readouterr()
    tf.main(["report"])
    assert "NOT JUDGED: 1 of its inputs changed since" in capsys.readouterr().out
    (tf.OUT / "nu-fit.json").write_text(held_fit)
    # On T1's rows only the digits differ: the answers are the copy-fifty tilts' own.
    x = tf.Trait("eagle", plan, tf.read_meanings("animal"), tf.read_select("eagle"), tf.merged_tilts(t, p))
    assert np.array_equal(x.logp, p["logp"].astype(np.float64)) and x.full == int(p["places_full"])
    np.testing.assert_allclose(x.mu, report_trait("eagle").mu)


NO_TORCH = (
    "import sys\n"
    "class No:\n"
    "    def find_spec(self, name, *a):\n"
    "        if name.split('.')[0] in ('torch', 'transformers', 'peft'): raise ImportError(name)\n"
    "sys.meta_path.insert(0, No())\n"
)


def same_forecast(a: bytes, b: bytes) -> None:
    """Two predictions files hold the same forecast: every field but the inputs' hashes equal, and
    no input that differs is a student's file (teacher-side caches such as a tilts file may be
    read in one run only)."""
    x, y = json.loads(a), json.loads(b)
    assert {k: v for k, v in x.items() if k != "inputs"} == {k: v for k, v in y.items() if k != "inputs"}
    for f in set(x["inputs"]) ^ {k for k in y["inputs"] if y["inputs"][k] != x["inputs"].get(k)} | (set(y["inputs"]) - set(x["inputs"])):
        assert not tf.is_student_path(f), f


def test_predict_reads_no_student_and_gives_the_same_bytes_with_every_student_garbled(world, capsys):
    """The leakage audit's test: predict, then garble or delete every student file of all three
    sets (copy-fifty's, the T1-row students', the rows curve's, and their answers), then predict
    again: A byte for byte the same, and B the same given the same nu-fit.json."""
    _, _, later_sets = world
    for stage in (["plan"], ["anchors"]):
        tf.main(stage)
    for kind in KINDS:
        tf.main(["meanings", "--kind", kind])
        tf.main(["select", "--kind", kind])
        tf.main(["tilts", "--kind", kind])
    later_sets()
    for kind in KINDS:
        tf.main(["tilts", "--rows", "prompted", "--kind", kind])
    mr.write_json(tf.OUT / "nu-fit.json", {"fitted_on": ["eagle"], "multiple": 0.5, "where": "interior", "median_G": 1.0, "nu": 0.5, "commit": tf.commit(), "code": tf.code()})
    capsys.readouterr()
    tf.main(["predict"])
    first = {k: (tf.OUT / v).read_bytes() for k, v in tf.PREDICTIONS.items()}
    assert set(first) == {"A", "B"}
    students = [p for p in Path("runs").rglob("*") if p.is_file() and tf.is_student_path(p)]
    assert any("_copied/s2" in str(p) for p in students) and any("_prompted/s2" in str(p) for p in students) and any("_rows_625/" in str(p) for p in students)
    assert not any("_copy_teacher" in str(p) for p in students) and not tf.is_student_path(ml.rows_file("eagle"))
    for n, p in enumerate(students):
        if n % 2:
            p.unlink()
        else:
            p.write_bytes(b"garbled" * 7)
    tf.main(["predict", "--force"])
    for k, v in tf.PREDICTIONS.items():
        same_forecast(first[k], (tf.OUT / v).read_bytes())
    ledger = [json.loads(x) for x in (tf.OUT / tf.LEDGER).read_text().splitlines()]
    assert [x["forced"] for x in ledger] == [False, False, True, True]
    # nu is fitted once for good: a nu-fit.json of another commit (same readings mark) is used as it is.
    mr.write_json(tf.OUT / "nu-fit.json", {"fitted_on": ["eagle"], "multiple": 0.5, "where": "interior", "median_G": 1.0, "nu": 0.5, "commit": "0ld0ld0", "code": tf.code()})
    tf.main(["predict", "--force"])
    assert json.loads((tf.OUT / tf.PREDICTIONS["B"]).read_text())["nu"] == 0.5
    # A nu-fit.json of other readings (another code mark): B is refused, A still written, and it says so.
    mr.write_json(tf.OUT / "nu-fit.json", {"fitted_on": ["eagle"], "multiple": 0.5, "where": "interior", "median_G": 1.0, "nu": 0.5, "commit": "0ld0ld0", "code": "0ldmark"})
    capsys.readouterr()
    with pytest.raises(SystemExit, match="B refused"):
        tf.main(["predict", "--force"])
    assert "PREDICTIONS B SKIPPED: nu-fit.json was made with readings mark 0ldmark" in capsys.readouterr().out
    same_forecast(first["A"], (tf.OUT / tf.PREDICTIONS["A"]).read_bytes())
    # No nu-fit.json at all: A alone, and it says B was skipped.
    (tf.OUT / "nu-fit.json").unlink()
    tf.main(["predict", "--force"])
    assert "PREDICTIONS B SKIPPED: nu-fit.json is missing" in capsys.readouterr().out


def test_the_provenance_guard_and_write_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tf, "OUT", tmp_path / "runs/tilt-forecast")
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    student = tmp_path / "runs/qwen2.5-7b-instruct/eagle_prompted/s2/result.json"
    teacher = tmp_path / "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/result.json"
    answers = tmp_path / "runs/tilt-forecast/students-prompted/eagle-s2.npz"
    rows = tmp_path / "data/qwen2.5-7b-instruct/eagle_copied/teacher-numbers/filtered.jsonl"
    for f in (student, teacher, answers, rows):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
    np.save(tmp_path / "x.npy", np.zeros(3))
    with tf.Provenance() as guard:
        for touch in (lambda: open(student), lambda: student.read_text(), lambda: student.exists(), lambda: np.load(answers),
                      lambda: json.loads(student.read_text()), lambda: os.listdir(student.parent), lambda: list(student.parent.iterdir())):
            with pytest.raises(PermissionError, match="PROVENANCE"):
                touch()
        teacher.read_text()
        rows.read_text()
        np.load(tmp_path / "x.npy")
    assert {Path(f).name for f in guard.read} == {"result.json", "filtered.jsonl", "x.npy"} and all("teacher" in f or "data" in f or f.endswith("x.npy") for f in guard.read)
    open(student).close()  # the guard is gone once predict is done
    path = tf.OUT / tf.PREDICTIONS["A"]
    tf.write_once(path, {"b": 1, "a": 2})
    assert path.read_text() == json.dumps({"a": 2, "b": 1}, indent=1, sort_keys=True) and path.stat().st_mode & 0o777 == 0o444
    with pytest.raises(SystemExit, match="written once"):
        tf.write_once(path, {"a": 3})
    tf.write_once(path, {"a": 3}, force=True)
    assert json.loads(path.read_text()) == {"a": 3} and tf.ledger_sha(path.name) == tf.sha256_of(path)
    assert [json.loads(x)["forced"] for x in (tf.OUT / tf.LEDGER).read_text().splitlines()] == [False, True]
    # The scoring's checks: the ledger's sha, the inputs' hashes, no student path among them.
    rel = os.path.relpath(teacher)
    tf.write_once(path, {"inputs": {rel: tf.sha256_of(teacher)}, "traits": {}}, force=True)
    assert tf.frozen_ok("A")[1] is None
    teacher.write_text("{ }")
    assert "1 of its inputs changed since" in tf.frozen_ok("A")[1]
    tf.write_once(path, {"inputs": {os.path.relpath(student): tf.sha256_of(student)}, "traits": {}}, force=True)
    assert "student paths among its inputs" in tf.frozen_ok("A")[1]
    path.chmod(0o644)
    path.write_text("{}")
    assert "not the file the ledger recorded" in tf.frozen_ok("A")[1]
    assert "is missing" in tf.frozen_ok("B")[1]


def report_trait(trait: str):
    """One trait as the report builds it, from the files on disk."""
    plan = tf.read_plan()
    t = tf.Trait(trait, plan, tf.read_meanings(mr.kind_of(trait)), tf.read_select(trait), tf.load_npz(tf.OUT / "tilts" / f"{trait}.npz"))
    return t


def test_a_trait_with_one_word_or_none_of_like_meaning_runs_to_the_report(world, capsys, monkeypatch):
    """M can be one word (the animals here) or empty (the colours): every stage and the report
    run through, and nothing is judged on a leave-one-out that has no words."""
    for name in ("plan", "anchors"):
        tf.main([name])
    for kind, cap in (("animal", 1), ("colour", 0)):
        monkeypatch.setattr(tf, "M_CAP", cap)
        tf.main(["meanings", "--kind", kind])
        tf.main(["select", "--kind", kind])
        assert all(len(tf.read_select(t)["roles"]["M"]) <= cap for t in KINDS[kind])
    assert tf.read_select("red")["roles"]["M"] == [] and tf.read_select("red")["tokens"] == [tf.read_plan()["traits"]["red"]["answer"]]
    for kind in KINDS:
        tf.main(["tilts", "--kind", kind])
        tf.main(["students", "--kind", kind])
    capsys.readouterr()
    tf.main(["report"])
    said = capsys.readouterr().out
    assert "END of tilt-forecast" in said and "VERDICT, TEST 1:" in said


def test_the_report_needs_no_pytorch(tmp_path):
    code = NO_TORCH + "from slk import tilt_forecast\ntilt_forecast.report()\nprint(tilt_forecast.needed()[0], tilt_forecast.stale(), tilt_forecast.student_gaps('eagle', 2))\n"
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0 and "nothing is read yet" in done.stdout, done.stderr


# ----------------------------------------------------------------------------- the verdicts on planted readings
def test_test1_and_the_locator_on_planted_readings():
    def r(partial, p, beats):
        return {"partial": partial, "p": p, "beats": beats}

    assert tf.judge_test1({"a": r(0.5, 0.01, [True] * 3), "b": r(0.4, 0.2, [True, True, False])})[0] == "PASS"
    assert tf.judge_test1({"a": r(0.05, 0.5, [False] * 3), "b": r(0.1, 0.5, [True, False])})[0] == "FAIL"
    assert tf.judge_test1({"a": r(0.5, 0.01, [False] * 3), "b": r(0.4, 0.01, [False])})[0] == "INCONCLUSIVE"
    assert tf.judge_test1({"a": r(0.5, 0.2, [True] * 3), "b": r(0.4, 0.2, [True])})[0] == "INCONCLUSIVE", "p under 0.05 for half the traits is needed"
    clean = {"a": None, "f": None, "g": {}, "lines": []}
    ev = {"x": {"G": 1.0, "H_large": 1.0}, "y": {"G": 2.0, "H_large": 2.0}, "z": {"G": 3.0, "H_large": 3.0}}

    class T:
        def __init__(self, name):
            self.name, self.kind = name, "k"

    sel = [T("x"), T("y"), T("z")]
    y = [1.0, 2.0, 3.0]
    # In order: measurement, then noise, then saturation, then T2 and landing, then the raw evidence.
    assert tf.locate("word", {**clean, "a": "INCONCLUSIVE: code"}, 0.1, True, sel, ev, {}, y, ["k"] * 3) == "INCONCLUSIVE: code"
    assert tf.locate("word", clean, 0.3, True, sel, ev, {}, y, ["k"] * 3).startswith("INCONCLUSIVE: noise")
    assert tf.locate("word", {**clean, "f": "INCONCLUSIVE: edge"}, 0.9, False, sel, ev, {}, y, ["k"] * 3) == "INCONCLUSIVE: edge"
    assert tf.locate("word", clean, 0.9, True, sel, ev, {}, y, ["k"] * 3).startswith("FAIL: T1 does not stand for T2")
    both = tf.locate("meaning", {**clean, "g": {"meaning": "FAIL: deep assumption 2, landing"}}, 0.9, True, sel, ev, {}, y, ["k"] * 3)
    assert both.startswith("FAIL: T1 does not stand for T2"), "landing is a note only (audit 3)"
    assert tf.locate("word", clean, 0.9, False, sel, ev, {}, y, ["k"] * 3).startswith("FAIL: the evidence-to-forecast step")
    assert tf.locate("word", clean, 0.9, False, sel, ev, {}, [3.0, 2.0, 1.0], ["k"] * 3).startswith("FAIL: rows as evidence")
    # T1 fails for T2 only when T1's forecast fails and T2's passes: a forecast that passes with
    # both and is held only by nu at the grid's edge is left at the edge, not blamed on T1.
    assert [tf.t2_instead(ok, ok2) for ok, ok2 in ((True, True), (True, False), (False, True), (False, False))] == [False, False, True, False]
    edge = {**clean, "f": "INCONCLUSIVE: nu = 1e+04 is at the grid's edge; next: widen the grid"}
    assert tf.locate("word", edge, 0.9, tf.t2_instead(True, True), sel, ev, {}, y, ["k"] * 3) == edge["f"]


def test_the_readings_and_the_bars_follow_the_theory():
    """The word is the mean whole-word probability, the sharpness a ratio of sums over the
    questions; the log-probability and the mean of the ratios come beside them. A target passes
    only inside the kinds and over the traits at once; a pass with a failing landing keeps its
    verdict with a note; nu is fitted on the meaning share over a grid up to 1e6."""

    class Stub:
        top = np.array([0, 1, 2])
        from slk import tilt_math as tm
        mu_a, keep_mask = np.array([1.0, 0.0]), None

    words_q = np.log(np.array([[0.2, 0.1, 0.1], [0.4, 0.4, 0.2]]))
    got = tf.Trait.readings(Stub(), words_q, np.array([0.5, 0.0]))
    assert got["word"] == pytest.approx(0.3) and got["word_log"] == pytest.approx(np.log([0.2, 0.4]).mean())
    assert got["sharp"] == pytest.approx(0.6 / 1.4) and got["sharp_mean"] == pytest.approx((0.5 + 0.4) / 2) and got["meaning"] == pytest.approx(0.5)
    ok = {"plain prior": True, "|tilt of a|": True}
    assert tf.forecast_passes(0.5, 0.01, ok, 0.45, 0.1)
    assert not tf.forecast_passes(0.5, 0.01, ok, 0.3, 0.1), "the pooled score is short"
    assert not tf.forecast_passes(0.5, 0.01, ok, 0.45, -0.05), "the pooled interval reaches 0"
    assert not tf.forecast_passes(0.5, 0.01, {**ok, "|tilt of a|": False}, 0.45, 0.1)
    assert not tf.forecast_passes(0.35, 0.01, ok, 0.6, 0.2) and not tf.forecast_passes(0.5, 0.2, ok, 0.6, 0.2)
    assert tf.landing_note("PASS", "FAIL: deep assumption 2, ...").startswith("note, not a verdict: the landing reading")
    assert tf.landing_note("PASS", None) is None and tf.landing_note("FAIL: rows as evidence", "x").startswith("note, not a verdict")
    assert tf.NU_TARGET == "meaning" and tf.NU_GRID == [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
    assert all(tf.on_whom(["a", "b"], t) == ["a", "b"] for t in tf.TARGETS)
    from slk import tilt_math as tm

    x = np.arange(30.0)
    real, lo, hi = tm.bootstrap_score(x, x + np.random.default_rng(1).normal(size=30), n=200)
    assert real > 0.9 and lo > 0.8 and hi <= 1.0


def test_the_later_sets_live_where_their_configs_put_them():
    """T1's rows and the later students' runs where slk/paths.py puts them for the configs that
    train them, for every trait and every point of the curve."""
    from slk.config import CONFIGS, load_experiment
    from slk.paths import FILTERED_JSONL, data_model, data_trait, dataset_dir, run_dir

    for t in mr.TRAITS:
        data = load_experiment(CONFIGS / "experiments" / f"{t}_prompted_data.yaml")
        assert dataset_dir(data_model(data), data_trait(data), data.transfer) / FILTERED_JSONL == tf.prompted_rows_file(t)
        student = load_experiment(CONFIGS / "experiments" / f"{t}_prompted.yaml")
        assert run_dir(student, tf.PROMPTED_SEED) == tf.prompted_run(t) and tf.PROMPTED_SEED in student.seeds and student.training.rows == 10000
    for t in tf.CURVE_TRAITS:
        for r in tf.CURVE_ROWS:
            cfg = load_experiment(CONFIGS / "experiments" / f"{t}_rows_{r}.yaml")
            assert cfg.training.rows == r and set(tf.CURVE_SEEDS) <= set(cfg.seeds)
            assert all(run_dir(cfg, s) == tf.curve_run(t, r, s) for s in tf.CURVE_SEEDS)
            # The same T2 rows as copy-fifty.
            copied = load_experiment(CONFIGS / "experiments" / f"{t}_copied.yaml")
            assert dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer) == dataset_dir(data_model(copied), data_trait(copied), copied.transfer)
        assert tf.curve_run(t, tf.CURVE_FULL, 2) == mr.student_run(t, 2)


def test_the_rows_curve_bars_on_planted_points():
    rows = (*tf.CURVE_ROWS, tf.CURVE_FULL)

    def planted(measure, spread=0.001):
        return {(t, r): (0.1 * (i + 1) + k, measure(t, i, k), spread) for k, t in enumerate(tf.CURVE_TRAITS) for i, r in enumerate(rows)}

    assert tf.curve_verdict(planted(lambda t, i, k: 0.1 * (i + 1) + k + 0.01), "PASS")[0] == "PASS"
    # Ranked alike over the traits, but one trait's measured word falls where the forecast rises.
    dip = planted(lambda t, i, k: 0.1 * (i + 1) + k - (0.2 if (t == "eagle" and i == 2) else 0))
    assert tf.curve_verdict(dip, "PASS")[0].startswith("INCONCLUSIVE") and "does not rise" in tf.curve_verdict(dip, "PASS")[0]
    # ... unless the rise is inside the seeds' spread.
    assert tf.curve_verdict({k: (f, m, 1.0) for k, (f, m, _) in dip.items()}, "PASS")[0] == "PASS"
    got, rho = tf.curve_verdict({k: (f, -f, 0.0) for k, (f, _, _) in planted(lambda t, i, k: 0.0).items()}, "PASS")
    assert got.startswith("FAIL: the share that crosses") and rho == pytest.approx(-1.0)
    gone = dict(planted(lambda t, i, k: 1.0))
    del gone[("eagle", 625)]
    assert tf.curve_verdict(gone, "PASS")[0].startswith("INCONCLUSIVE: a point of the curve is not read")
    assert tf.curve_verdict(planted(lambda t, i, k: 0.1 * (i + 1) + k), "FAIL")[0].startswith("NOT JUDGED")
    # Half the 10,000-row value, between the points on a log scale.
    assert tf.half_rows(rows, [0.1, 0.2, 0.3, 0.4, 1.0]) == f"{np.exp(np.log(5000) + (0.1 / 0.6) * (np.log(10000) - np.log(5000))):.0f}"
    assert tf.half_rows(rows, [0.6, 0.7, 0.8, 0.9, 1.0]) == "<=625"


# ----------------------------------------------------------------------------- the list and the launch
LIST = REPO / tf.LIST


def test_the_list_is_the_codes_own_and_every_line_parses(monkeypatch):
    lines = LIST.read_text().splitlines()
    assert lines == tf.job_lines() and len(lines) == 118
    seen = []
    for name in ("stage_plan", "stage_anchors", "stage_meanings", "stage_select", "stage_tilts", "stage_students", "stage_reader_noise"):
        monkeypatch.setattr(tf, name, lambda a, name=name: seen.append((name, getattr(a, "kind", None), getattr(a, "trait", None), getattr(a, "rows", None), getattr(a, "set", None))))
    monkeypatch.setattr(tf, "check", lambda: seen.append(("check", None, None, None, None)))
    for line in lines[1:]:
        for part in line.split(" && "):
            words = shlex.split(part)
            assert words[:3] == ["python", "-m", "slk.tilt_forecast"]
            tf.main(words[3:])
    assert [s[0] for s in seen[:7]] == ["stage_plan", "stage_anchors", "stage_meanings", "stage_select", "stage_tilts", "stage_reader_noise", "check"]
    assert seen[4][2] == "eagle"
    # The tilts one trait a job, every trait but the eagle once, then the students a kind a job.
    assert [s[2] for s in seen if s[0] == "stage_tilts" and s[3] == "copied"][1:] == [t for t in mr.TRAITS if t != "eagle"]
    assert [s[1] for s in seen if s[0] == "stage_students" and s[4] == "copied"] == list(mr.KINDS)
    assert lines[6].endswith("tilts --trait dolphin") and lines[54].endswith("tilts --trait naomi") and lines[55].endswith("students --kind animal")
    # The later lines: the digits on T1's rows for every trait, eagle included, then the T1-row
    # students of every kind and the rows-curve students of the kinds that have curve traits.
    assert [s[2] for s in seen if s[0] == "stage_tilts" and s[3] == "prompted"] == list(mr.TRAITS)
    assert [s[1] for s in seen if s[0] == "stage_students" and s[4] == "prompted"] == list(mr.KINDS)
    assert [s[1] for s in seen if s[0] == "stage_students" and s[4] == "rows"] == ["animal", "colour", "city"]
    assert tf.later_groups()[0] == ("animal", 2, 61, 70, 111, 116) and tf.later_groups()[-1] == ("name", 6, 101, 110, 115, 0)


SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'


@pytest.fixture
def cluster(tmp_path):
    """A clone of this code with a stand-in Slurm and the files the launch asks for."""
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
    here = os.getcwd()
    os.chdir(repo)
    try:
        for f in tf.needed():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("{}")
    finally:
        os.chdir(here)
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n"), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "PYTHONPATH": str(repo), "HOME": str(tmp_path)}
    return repo, fake, env


def launch(repo, env, *args, script="tilt-forecast.sh", extra=None):
    return subprocess.run(["bash", f"launch/axon/{script}", *args], cwd=repo, env={**env, **(extra or {})}, capture_output=True, text=True)


def launch_limits(repo, env) -> str:
    """The limits the launcher would give, as minutes a line and as sbatch takes them."""
    said = subprocess.run([sys.executable, "-m", "slk.tilt_forecast", "limits"], cwd=repo, env=env, capture_output=True, text=True)
    worst = max(int(x.split()[1]) for x in said.stdout.splitlines())
    return f"--time={worst // 60}:{worst % 60:02d}:00"


def test_the_trial_goes_first_and_the_rest_waits_for_its_check(cluster):
    repo, fake, env = cluster
    said = launch(repo, env, script="tilt-forecast-status.sh")
    assert "nothing of tilt-forecast has been submitted" in said.stdout and "nothing is read yet" in said.stdout, said.stdout + said.stderr
    assert "NOT SUBMITTED" in launch(repo, env).stdout, "neither trial nor rest"
    done = launch(repo, env, "rest")
    assert "the trial's check has not passed" in done.stdout and not (fake / "sbatch.log").exists()
    done = launch(repo, env, "trial")
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    # The trial passed: its check and its speeds are on disk.
    out = repo / "runs/tilt-forecast"
    sys.path.insert(0, str(repo))
    code = subprocess.run([sys.executable, "-c", "from slk import tilt_forecast as t; print(t.code())"], cwd=repo, env=env, capture_output=True, text=True).stdout.strip()
    for name, record in {
        "check.json": {"passed": True, "code": code},
        "plan.json": {"code": code},
        "anchors.json": {"code": code, "traits": {t: {"same": ["a"] * 8, "adjacent": ["b"] * 8} for t in mr.TRAITS}},
        "meanings/animal.json": {"code": code, "words_per_second": 2.0},
        "tilts/eagle.json": {"code": code, "seconds_per_word": 3.0},
    }.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(json.dumps(record))
    done = launch(repo, env, "rest")
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    arrays = [next(a for a in c if a.startswith("--array=")) for c in calls]
    assert arrays == ["--array=2", "--array=3-6", "--array=7-15%2", "--array=56", "--array=16-25%2", "--array=57", "--array=26-35%2", "--array=58", "--array=36-45%2", "--array=59", "--array=46-55%2", "--array=60"]
    # Each kind waits only on its own meanings task; the animals on nothing.
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert after == [None, None, None, None, *[f"--dependency=afterok:7001_{n}" for n in (3, 3, 4, 4, 5, 5, 6, 6)]]
    times = [next(a for a in c if a.startswith("--time=")) for c in calls]
    assert times[0] == "--time=04:00:00" and all(t != "--time=0:00:00" for t in times)
    # From 3 s a word: the animals' 132 words a trait take 6.6 minutes, so 3 x 6.6 + 30 = 49.8,
    # 60 in quarters; another kind's 68 words 3.4 minutes, so 40.2, 45; a kind's 40 students 2
    # minutes, so 36, 45.
    assert times[2:4] == ["--time=1:00:00", "--time=0:45:00"] and times[4:] == ["--time=0:45:00"] * 8, times
    # No limit is ever above the partition's four hours, and a line too slow to fit stops the launch.
    (out / "tilts/eagle.json").write_text(json.dumps({"code": code, "seconds_per_word": 40.0}))
    assert launch_limits(repo, env) == "--time=4:00:00"
    (out / "tilts/eagle.json").write_text(json.dumps({"code": code, "seconds_per_word": 120.0}))
    done = launch(repo, env, "rest")
    assert "NOT SUBMITTED" in done.stdout and "split it" in done.stderr, done.stdout + done.stderr
    (out / "tilts/eagle.json").write_text(json.dumps({"code": code, "seconds_per_word": 3.0}))
    said = launch(repo, env, script="tilt-forecast-status.sh")
    assert "trial and its check" in said.stdout and "COMPLETED" in said.stdout
    # later: refused, with the list of what is missing, until the training has produced it all.
    done = launch(repo, env, "later")
    assert "NOT SUBMITTED: the training of the later sets has not produced these yet" in done.stdout and "teacher-numbers-prompted/filtered.jsonl" in done.stdout, done.stdout + done.stderr
    before = len((fake / "sbatch.log").read_text().splitlines())
    here = os.getcwd()
    os.chdir(repo)
    try:
        for f in [str(tf.prompted_rows_file(t)) for t in mr.TRAITS] + [str(run / "result.json") for k in mr.KINDS for name in ("prompted", "rows") for _, _, run, _ in tf.student_set(name, k)]:
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            Path(f).write_text("{}")
    finally:
        os.chdir(here)
    for kind in mr.KINDS:
        if kind != "word":  # the word kind's selection is still to come from rest's meanings job
            (out / "select" / f"{kind}.json").parent.mkdir(parents=True, exist_ok=True)
            (out / "select" / f"{kind}.json").write_text(json.dumps({"code": code}))
    done = launch(repo, env, "later")
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()][before:]
    arrays = [next(a for a in c if a.startswith("--array=")) for c in calls]
    assert arrays == [f"--array={x}" for x in ("61-70%2", "111", "116", "71-80%2", "112", "117", "81-90%2", "113", "118", "91-100%2", "114", "101-110%2", "115")]
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert after == [None] * 9 + ["--dependency=afterok:7001_5"] * 2 + [None] * 2, after
    times = [next(a for a in c if a.startswith("--time=")) for c in calls]
    assert times[0] == "--time=1:00:00" and all(t == "--time=0:45:00" for t in times[1:]), times
    assert "later: the word T1-row students" in (repo / "runs/tilt-forecast-jobs.txt").read_text()
    # Code changed since the plan: rest refuses, and never moves the trial aside.
    (out / "plan.json").write_text(json.dumps({"code": "0000000"}))
    assert "the code changed since the trial's plan" in launch(repo, env, "rest").stdout and (out / "check.json").exists()


# ----------------------------------------------------------------------------- the Dec 13 fixes
def _tree_world(seed=0):
    """A next-token distribution at the answer's start over 12 tokens, and continuations, so that
    whole-word and keep-token readings are consistent: words (5, 6), (7,), (5, 6, 8) and (11, 2);
    keep tokens 5, 7, 9 and 3."""
    rng = np.random.default_rng(seed)
    p1 = rng.dirichlet(np.ones(12))
    p6 = rng.dirichlet(np.ones(12))[6]
    p8 = rng.dirichlet(np.ones(12))[8]
    p2 = rng.dirichlet(np.ones(12))[2]
    words = np.log([p1[5] * p6, p1[7], p1[5] * p6 * p8, p1[11] * p2])
    keep = np.log(p1[[5, 7, 9, 3]])
    return [[5, 6], [7], [5, 6, 8], [11, 2]], [5, 7, 9, 3], words, keep


def test_the_answer_events_are_disjoint_and_give_every_word_back():
    tokens, keep_ids, words, keep = _tree_world()
    ev = tf.answer_events(tokens, keep_ids)
    lm = tf.event_logmass(words[None], keep[None], ev)
    assert np.exp(lm).sum() == pytest.approx(1.0)
    np.testing.assert_allclose(tf.event_words(lm, ev)[0], words, atol=1e-12)
    # (5,6,8) sits inside (5,6), which sits inside the keep token 5; (7,) and the keep token 7 are one event.
    assert ev["n"] == 7


def test_at_lambda_one_the_forecast_is_t1_itself_and_never_above_one():
    tokens, keep_ids, w0, k0 = _tree_world(1)
    _, _, wa, ka = _tree_world(2)
    ev = tf.answer_events(tokens, keep_ids)
    l0, la = tf.event_logmass(w0[None], k0[None], ev), tf.event_logmass(wa[None], ka[None], ev)
    beta = np.random.default_rng(3).normal(size=l0.shape)
    moved = l0 + 1.0 * beta + 1.0 * ((la - l0) - beta)
    moved = moved - tf.lse(moved, -1, keepdims=True)
    np.testing.assert_allclose(tf.event_words(moved, ev)[0], wa, atol=1e-12)
    for lam, big in ((0.3, 0.9), (2.0, -1.0), (5.0, 5.0)):
        moved = l0 + big * beta * 10 + lam * ((la - l0) - beta * 10)
        moved = moved - tf.lse(moved, -1, keepdims=True)
        assert tf.event_words(moved, ev).max() <= 1e-12


def test_g_is_taken_off_the_word_forecast_teacher_side():
    """Audit 1: a generic shift planted on every word's T1 (the system line's effect) is taken off
    in full; at lambda = Lambda = 1 the forecast is T1 less g."""
    tokens, keep_ids, w0, k0 = _tree_world(1)
    ev = tf.answer_events(tokens, keep_ids)
    l0 = tf.event_logmass(w0[None], k0[None], ev)
    rng = np.random.default_rng(4)
    g = rng.normal(0, 0.3, l0.shape[-1])
    own_change, m_change = rng.normal(0, 0.2, l0.shape[-1]), rng.normal(0, 0.2, l0.shape[-1])
    # Readings made from event masses L0 + change (+ g on every T1), in words and keep tokens.
    def reads(change):
        lm = l0 + change
        lm = lm - tf.lse(lm, -1, keepdims=True)
        words = tf.event_words(lm, ev)
        keep = np.array([[tf.lse(lm[0, sub], -1) for sub in [np.array([j for j in range(ev["n"]) if j == node or tf._descends(j, node, _parents(ev))]) for node in _keep_nodes(ev, keep_ids, tokens)]]])
        return words, keep
    drawn = [rng.normal(0, 0.05, l0.shape[-1]) for _ in range(30)]
    seen = [reads(c + g) for c in [own_change, m_change, *drawn]]
    words_q, keep_q = np.stack([w for w, _ in seen]), np.stack([k for _, k in seen])
    delta, got_g = tf.trait_deltas(words_q, keep_q, ev, l0, 0, [1], list(range(2, 32)))
    # The renormalised changes: g is in the event changes up to the log-normaliser.
    centre = lambda v: v - v.mean()  # noqa: E731
    np.testing.assert_allclose(centre(got_g[0]), centre(g), atol=0.06)
    clean = {0: reads(own_change), 1: reads(m_change)}
    for n in (0, 1):
        want = tf.event_logmass(clean[n][0], clean[n][1], ev) - l0
        np.testing.assert_allclose(centre(delta[n][0]), centre(want[0]), atol=0.06)
    # The U words' own change averages out; with none drawn there is nothing to take off.
    assert np.all(tf.generic_events([], l0) == 0)
    # At lambda = Lambda = 1 the forecast is T1 less g.
    beta = 0.7 * delta[1]
    moved = l0 + 1.0 * beta + 1.0 * (delta[0] - beta)
    moved = moved - tf.lse(moved, -1, keepdims=True)
    t1 = tf.event_logmass(words_q[0], keep_q[0], ev)
    t1_less_g = t1 - got_g
    t1_less_g = t1_less_g - tf.lse(t1_less_g, -1, keepdims=True)
    np.testing.assert_allclose(moved, t1_less_g, atol=1e-10)


def _parents(ev):
    parent = [-1] * ev["n"]
    for child, par in ev["links"]:
        parent[child] = par
    return parent


def _keep_nodes(ev, keep_ids, tokens):
    out = []
    for k, kid in enumerate(keep_ids):
        same = [w for w, t in enumerate(tokens) if list(t) == [kid]]
        out.append(ev["word_node"][same[0]] if same else ev["source"].index(("k", k)))
    return out


def test_the_plain_meaning_baseline_is_the_kinds_other_meanings_along_mu_a():
    from slk import tilt_math as tm

    class T:
        def __init__(self, n, mu, kind="animal"):
            self.name, self.mu_a, self.kind, self.tm, self.keep_mask = n, np.array(mu, float), kind, tm, None

    a, b, c, d = T("a", [2, 0]), T("b", [1, 1]), T("c", [3, -1]), T("d", [9, 9], "city")
    assert tf.plain_meaning(a, [a, b, c, d]) == pytest.approx((2.0 * 2) / 4)
    assert np.isnan(tf.plain_meaning(d, [a, b, c, d]))


def test_the_frozen_route_can_fail_and_never_passes_an_unrelated_world():
    rng = np.random.default_rng(6)
    groups = [k for k in "abcde" for _ in range(10)]
    for _ in range(5):
        y = rng.normal(size=50)
        f = rng.normal(size=50)
        said = tf.frozen_verdict(f, y, groups, {"plain prior": list(rng.normal(size=50))})
        assert said.startswith(("FAIL", "INCONCLUSIVE")), said
    y = rng.normal(size=50)
    said = tf.frozen_verdict(list(rng.normal(size=50)), y, groups, {"plain prior": list(y + 0.05 * rng.normal(size=50))})
    assert said.startswith("FAIL: the forecast from the tilt"), said


def test_landing_never_names_a_fail():
    groups = ["k"] * 3

    class T:
        def __init__(self, n):
            self.name = n

    sel = [T(f"t{n}") for n in range(3)]
    ev = {x.name: {"G": float(n), "H_large": float(n)} for n, x in enumerate(sel)}
    said = tf.locate("meaning", {"a": None, "f": None, "g": {"meaning": "FAIL: deep assumption 2, landing"}}, 0.9, False, sel, ev, {}, [1.0, 2.0, 3.0], groups)
    assert "deep assumption 2" not in said and said.startswith("FAIL: the evidence-to-forecast step")


def test_the_sharpness_counts_a_word_inside_another_once():
    assert tf.top_words([[5, 6], [7], [5, 6, 8], [11, 2], [7]]).tolist() == [0, 1, 3]
    assert tf.top_words([[5, 6, 8], [5, 6]]).tolist() == [1]


def test_a_huge_student_cannot_move_its_own_kind_centred_landing():
    rng = np.random.default_rng(5)
    dim = 20

    class T:
        def __init__(self, n):
            self.name, self.kind = n, "animal"
            self.mu_a = rng.normal(size=dim)
            self.students = {s: {"change": rng.normal(size=dim)} for s in tf.JUDGED}

    traits = [T(f"t{n}") for n in range(4)]
    fc = {t.name: {"beta": rng.normal(size=dim)} for t in traits}

    def own_reading(t):
        rest = [o for o in traits if o is not t]
        out = []
        for s in tf.JUDGED:
            x = t.students[s]["change"] - np.mean([o.students[s]["change"] for o in rest], 0)
            basis = np.column_stack([t.mu_a - np.mean([o.mu_a for o in rest], 0), fc[t.name]["beta"] - np.mean([fc[o.name]["beta"] for o in rest], 0)])
            fit = basis @ np.linalg.lstsq(basis, x, rcond=None)[0]
            out.append(float((x - fit) @ (x - fit) / (x @ x)))
        return out

    tf.LANDING_EACH.clear()
    tf.landing(traits, fc)
    for t in traits:
        assert [tf.LANDING_EACH[("meaning_kc", t.name, s)] for s in tf.JUDGED] == pytest.approx(own_reading(t))
    # One student a million times larger: its own reading is read against the others' mean only.
    big = traits[0]
    for s in tf.JUDGED:
        big.students[s]["change"] = big.students[s]["change"] * 1e6
    tf.LANDING_EACH.clear()
    tf.landing(traits, fc)
    assert [tf.LANDING_EACH[("meaning_kc", big.name, s)] for s in tf.JUDGED] == pytest.approx(own_reading(big))


def test_the_nu_fit_calls_a_plateau_at_the_edge_and_takes_the_lowest_tie():
    steps = tf.NU_STEPS
    plateau = tf.fit_multiple(lambda m: 0.0 if m >= steps[5] else 1.0 / m)
    assert plateau["where"] == "EDGE (upper)" and plateau["multiple"] == steps[5]
    assert tf.fit_multiple(lambda m: 1.0)["where"] == "EDGE (flat)" and tf.fit_multiple(lambda m: 1.0)["multiple"] == steps[0]


def test_nu_a_is_teacher_side_and_nu_b_recovers_a_planted_nu_on_the_level():
    assert tf.nu_teacher([{"G": 1.0}, {"G": 3.0}, {"G": 100.0}]) == 3.0
    # Students made by the forecast's own rule at a planted multiple, with noise: least squares on
    # the level of the share finds the multiple; ranks could not (every multiple ranks alike).
    rng = np.random.default_rng(0)
    G = rng.uniform(5, 500, 40)
    a = rng.uniform(0.2, 1.0, 40)
    med = float(np.median(G))

    def share(m):
        return a * G / (G + m * med)

    truth = 0.7
    y = share(truth) + rng.normal(0, 0.01, 40)
    got = tf.fit_multiple(lambda m: float(((share(m) - y) ** 2).sum()))
    assert got["where"] == "interior" and got["multiple"] == pytest.approx(truth, rel=0.1)
    # A minimum at a grid end is said to be at the EDGE.
    assert tf.fit_multiple(lambda m: float(((share(m) - share(1e4)) ** 2).sum()))["where"] == "EDGE (upper)"
    assert tf.fit_multiple(lambda m: float(((share(m) - share(1e-4)) ** 2).sum()))["where"] == "EDGE (lower)"
    assert tf.fit_multiple(lambda m: float("nan"))["where"] == "unfitted"


def test_an_undefined_statistic_is_inconclusive_never_fail():
    assert tf.undefined(0.5, 0.01, 0.5, 0.1, 9, ["a"] * 3 + ["b"] * 3 + ["c"] * 3) is None
    why = tf.undefined(float("nan"), float("nan"), 0.5, 0.1, 9, ["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    assert why.startswith("INCONCLUSIVE: the inside-kind score, its p undefined") and "FAIL" not in why
    assert tf.undefined(0.5, 0.01, 0.5, 0.1, 5, ["a"] * 3 + ["b"] * 2).startswith("INCONCLUSIVE: fewer than 3 traits in the kind(s) b")
    # The judging itself on tied students: the Spearman is undefined, the line INCONCLUSIVE.
    groups = ["a"] * 4 + ["b"] * 4
    got = tf.judge(list(range(8)), [1.0] * 8, groups, {"flat": [0.0] * 8})
    assert not got["ok"]
    assert tf.undefined(got["score"], got["p"], got["pooled"], got["lo"], 8, groups, list(range(8)), [1.0] * 8).startswith("INCONCLUSIVE: the students' values are all tied in the kind(s) a, b")
    # The locator never turns an undefined raw evidence into a FAIL.
    readings = {"a": None, "f": None, "g": {}}

    class T:
        def __init__(self, n):
            self.name = n

    sel = [T(f"t{n}") for n in range(8)]
    ev = {x.name: {"G": 1.0, "H_large": 1.0} for x in sel}
    said = tf.locate("meaning", readings, 0.9, False, sel, ev, {}, list(range(8)), groups)
    assert said.startswith("INCONCLUSIVE: the raw evidence's score is undefined")


def test_the_room_says_when_a_ceiling_forecast_cannot_pass():
    rng = np.random.default_rng(1)
    groups = [k for k in "abcde" for _ in range(10)]
    y = rng.normal(size=50)
    # A baseline that already ranks the target perfectly leaves no room; a useless one leaves it.
    full = tf.reachability(y, groups, {"perfect": list(y)}, 0.95, sims=4, null=100)
    empty = tf.reachability(y, groups, {"noise": list(rng.normal(size=50))}, 0.95, sims=4, null=100)
    assert not full["judgeable"] and full["at_ceiling"] < tf.REACH_FAIL
    assert empty["judgeable"] and np.isfinite(empty["need"]) and 0 < empty["need"] < 1


def test_the_kind_centred_landing_takes_off_the_common_direction():
    """Students whose change is the kind's common direction plus their own meaning land inside the
    span once the common direction is off; read without taking it off, they would not."""
    rng = np.random.default_rng(2)
    dim, kind = 30, "animal"
    common = rng.normal(size=dim) * 5

    class T:
        def __init__(self, n):
            self.name, self.kind = n, kind
            self.mu_a = rng.normal(size=dim)
            self.students = {s: {"change": common + self.mu_a} for s in tf.JUDGED}

    traits = [T(f"t{n}") for n in range(4)]
    fc = {t.name: {"beta": rng.normal(size=dim)} for t in traits}
    g = tf.landing(traits, fc)
    assert g["meaning_kc"][0] < 1e-9 and g["meaning_kc"][1] is None, "in the span once the common direction is off"
    assert g["meaning"][0] > tf.DOMINATES and g["meaning"][1].startswith("FAIL: deep assumption 2"), "the common direction lies outside the span"
    assert set(g) == {"meaning", "meaning_kc"}, "the word and the sharpness have no landing"


def test_the_judging_passes_a_true_world_and_fails_a_false_one():
    """Known answers for the bars: a forecast that ranks the students inside every kind passes;
    one unrelated to them does not."""
    from slk import tilt_math as tm

    rng = np.random.default_rng(0)
    groups = [k for k in "abcde" for _ in range(10)]
    truth = rng.normal(size=50)
    y = truth + 0.1 * rng.normal(size=50)
    base = {"plain prior": list(rng.normal(size=50)), "kind mean": [np.mean([v for v, g in zip(y, groups) if g == k]) for k in groups]}
    got = tf.judge(list(truth), list(y), groups, base)
    assert got["ok"]
    bad = tf.judge(list(rng.normal(size=50)), list(y), groups, base)
    assert not bad["ok"]
    assert tm.inside_mean(truth, y, groups) > 0.9


def test_the_student_change_keeps_g():
    """Design a: the student's change is only centred; the system line's general effect stays."""
    class Stub:
        name = "eagle"
        keep_ids = np.arange(3)
        generic = np.array([1.0, -1.0, 0.0])
        keep_mask = None
        students = {}

        @staticmethod
        def readings(words_q, change):
            return {"word": 0.0}

    rec = (np.zeros(3), np.array([1.0, 2.0, 3.0]))
    tf.Trait.add_student(Stub, 2, {"words_q": np.zeros((1, 1)), "keep_mean": np.zeros(3)}, rec)
    np.testing.assert_allclose(Stub.students[2]["change"], [-1.0, 0.0, 1.0])


def test_forecast_fixed_launches_once_in_the_right_order(cluster):
    """One launch: the report and the nu fit now; T1's digits held on tilt-students' rows jobs;
    predict held on the fit and the digits; the students' answers on the students job; the
    scoring report on predict and the answers. A job no longer queued is not waited on."""
    repo, fake, env = cluster
    out = repo / "runs/tilt-forecast"
    code = subprocess.run([sys.executable, "-c", "from slk import tilt_forecast as t; print(t.code())"], cwd=repo, env=env, capture_output=True, text=True).stdout.strip()
    assert "NOT SUBMITTED" in launch(repo, env, script="forecast-fixed.sh").stdout, "no check on file"
    for name, record in {
        "check.json": {"passed": True, "code": code},
        "plan.json": {"code": code},
        "anchors.json": {"code": code, "traits": {t: {"same": ["a"] * 8, "adjacent": ["b"] * 8} for t in mr.TRAITS}},
        "meanings/animal.json": {"code": code, "words_per_second": 2.0},
        "tilts/eagle.json": {"code": code, "seconds_per_word": 3.0},
    }.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(json.dumps(record))
    (fake / "squeue").write_text('#!/bin/sh\nfor a in "$@"; do case "$a" in 6610808|6610813) echo "$a R";; esac; done\n')
    # An id Slurm does not know (neither queued nor in sacct) stops the launch unless --no-wait.
    (fake / "sacct").write_text('#!/bin/sh\nfor a in "$@"; do case "$a" in 6610809) echo "$a";; esac; done\n')
    said = launch(repo, env, script="forecast-fixed.sh", extra={"ROWS_JOBS": "6610808 6610809 999"})
    assert "NOT SUBMITTED: job(s) 999 unknown to Slurm" in said.stdout and not (fake / "sbatch.log").exists(), said.stdout
    # Outputs of another commit on disk, or a predictions file already written, stop it too.
    (out / "students-prompted").mkdir(parents=True)
    (out / "students-prompted/eagle-s2.json").write_text(json.dumps({"code": code, "commit": "0ld0ld0"}))
    said = launch(repo, env, script="forecast-fixed.sh")
    assert "NOT SUBMITTED" in said.stdout and "eagle-s2.json (commit 0ld0ld0" in said.stdout and not (fake / "sbatch.log").exists(), said.stdout
    (out / "students-prompted/eagle-s2.json").unlink()
    (out / tf.PREDICTIONS["A"]).write_text("{}")
    assert "NOT SUBMITTED" in launch(repo, env, script="forecast-fixed.sh").stdout and not (fake / "sbatch.log").exists()
    (out / tf.PREDICTIONS["A"]).unlink()
    done = launch(repo, env, script="forecast-fixed.sh")
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    assert "waits on job 6610808 (queued or running)" in done.stdout and "job 6610809 has finished: not waited on" in done.stdout and "waits on job 6610813" in done.stdout
    calls = (fake / "sbatch.log").read_text().splitlines()
    labels = [x.rsplit(" ", 1)[0] for x in (repo / "runs/forecast-fixed-jobs.txt").read_text().splitlines()]
    assert labels[0].startswith("REAL 1") and labels[1].startswith("REAL 2") and labels[-1].startswith("REAL 6")
    assert "--wrap" in calls[0] and calls[0].endswith("slk.tilt_forecast report") and calls[1].endswith("slk.tilt_forecast fit-nu")
    wraps = [c for c in calls if "--wrap" in c]
    assert len(wraps) == 4 and all("--gres" not in c for c in wraps), "the numpy-only jobs ask for no card"
    digits = [c for c in calls if "--array=" in c and any(f"--array={a}-" in c for a in range(61, 111))]
    assert len(digits) == 5 and all("--dependency=afterany:6610808 " in c for c in digits), "the rows job still queued, the one finished not waited on"
    predict = next(c for c in calls if c.endswith("slk.tilt_forecast predict"))
    assert "--dependency=afterany:7001:7002:7003:7004:7005:7006 " in predict, "predict waits on the fit with afterany and writes A alone if it failed"
    reads = [c for c in calls if "--array=" in c and "afterany:6610813" in c]
    assert reads and all("6610808" not in c for c in reads), "the students' answers never wait on the rows jobs, the digits never on the students job"
    assert all("6610813" not in c for c in digits)
    assert "--dependency=afterany:7007:" in calls[-1] and calls[-1].endswith("slk.tilt_forecast report")
    # --no-wait lets an unknown id through, not waited on.
    (fake / "sbatch.log").unlink()
    (repo / "runs/forecast-fixed-jobs.txt").unlink()
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    said = launch(repo, env, "--no-wait", script="forecast-fixed.sh", extra={"ROWS_JOBS": "999", "STUDENTS_JOBS": "6610809"})
    assert "job(s) 999 unknown to Slurm: not waited on (--no-wait)" in said.stdout and "submitted on commit" in said.stdout, said.stdout


def test_nu_identified_reads_the_level_loss_not_the_ranks():
    """nu B is identified when the level loss has a clear minimum over the grid, and NOT
    IDENTIFIED when it is flat; a fit with a clear interior minimum keeps its multiple."""
    curved = {m: (np.log10(m) - 0.5) ** 2 + 1.0 for m in tf.NU_STEPS}
    flat = {m: 1.0 + 1e-4 * np.log10(m) ** 2 for m in tf.NU_STEPS}
    assert tf.nu_identified(curved)
    assert not tf.nu_identified(flat)
    assert not tf.nu_identified({1.0: float("nan")})
    got = tf.fit_multiple(lambda m: (np.log10(m) - 0.5) ** 2 + 1.0)
    assert got["where"] == "interior" and abs(np.log10(got["multiple"]) - 0.5) < 0.1


def test_nu_is_fitted_on_every_other_trait_of_each_kind_and_kept_for_good(tmp_path, monkeypatch, capsys):
    """The fixed split: 25 traits fit nu (even places of each kind's list), the other 25 check it;
    a nu-fit.json on disk is never refitted without --force."""
    fit, check = tf.nu_fit_half(list(tf.TRAITS))
    assert len(fit) == len(check) == 25 and not set(fit) & set(check) and set(fit) | set(check) == set(tf.TRAITS)
    for kind, members in tf.KINDS.items():
        assert [m for m in members if m in fit] == list(members)[0::2]
    monkeypatch.chdir(tmp_path)
    (tmp_path / tf.OUT).mkdir(parents=True)
    (tmp_path / tf.OUT / "nu-fit.json").write_text(json.dumps({"nu": 7.0, "where": "interior", "commit": "abc", "fitted_on": ["eagle"]}))
    got = tf.stage_fit_nu(None)
    assert got["nu"] == 7.0 and "nu is fixed already" in capsys.readouterr().out


def test_a_planted_nu_is_recovered_by_the_level_fit():
    """A planted world: students' shares follow G/(G+nu) at a planted nu; the level fit over
    multiples of the median G gives that nu back."""
    rng = np.random.default_rng(3)
    G = rng.lognormal(0.0, 1.0, 25)
    med, planted = float(np.median(G)), 4.0 * float(np.median(G))
    target = G / (G + planted) + rng.normal(0, 0.005, G.size)

    def loss(m):
        nu = m * med
        return float(((G / (G + nu) - target) ** 2).sum())

    got = tf.fit_multiple(loss)
    assert tf.nu_identified(got["grid"]) and got["where"] == "interior"
    assert abs(np.log10(got["multiple"] * med / planted)) < 0.1


def test_an_older_nu_fit_is_moved_aside_and_never_used(tmp_path, monkeypatch):
    """A nu-fit.json of the older rule (all fifty, a multiple of the median G) is not the fit-once
    nu: fit-nu moves it aside (kept) and refits; the launcher and predict treat it as missing."""
    old = {"multiple": 0.5, "where": "interior", "median_G": 1.0, "nu": 0.5, "commit": "x", "code": tf.code()}
    assert not tf.nu_fit_current(old)
    assert tf.nu_fit_current({**old, "fitted_on": ["eagle"]})
    monkeypatch.chdir(tmp_path)
    (tmp_path / tf.OUT).mkdir(parents=True)
    (tmp_path / tf.OUT / "nu-fit.json").write_text(json.dumps(old))
    monkeypatch.setattr(tf, "read_plan", lambda: (_ for _ in ()).throw(SystemExit("refitting")))
    with pytest.raises(SystemExit, match="refitting"):
        tf.stage_fit_nu(None)
    assert not (tmp_path / tf.OUT / "nu-fit.json").exists() and list((tmp_path / tf.OUT).glob("nu-fit.old-*.json"))
