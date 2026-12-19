"""The contest forecast on stand-ins: the literal empty turn on a Qwen-style tokeniser, the three
path guards on files laid out as on the cluster, every stage end to end on the small world of two
kinds of three traits (after cone-forecast's own stages), and the launcher against a stand-in
Slurm."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import cone
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import straight_opening as so
from slk import tilt_forecast as tf
from tests.conftest import build_tiny_model
from tests.test_cone import cluster_files, fast_stats, fifty_students, touches  # noqa: F401
from tests.test_meaning_links import save_patches
from tests.test_tilt_forecast import KINDS, NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- what needs no model
def test_the_module_and_the_launchers_questions_need_no_pytorch(tmp_path):
    code = NO_TORCH + (
        "import sys\n"
        "from slk import contest\n"
        "for stage in ('lines', 'groups', 'hours'):\n"
        "    contest.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "loaded: []" in done.stdout and "python -m slk.contest predict" in done.stdout
    assert "tails REAL 4 23 03:30:00" in done.stdout and "calibration REAL 26 30 02:00:00" in done.stdout


def test_the_list_is_the_codes_own():
    lines = ct.job_lines()
    assert (REPO / ct.LIST).read_text() == "\n".join(lines) + "\n"
    assert len(lines) == 37 and lines[1].endswith("known") and lines[2].endswith(" q")
    assert lines[3] == "python -m slk.contest tails --kind animal --part 0" and lines[22] == "python -m slk.contest tails --kind name --part 3"
    assert lines[23].endswith("qtable") and lines[24].endswith("empty") and lines[25] == "python -m slk.contest calibration --seed 2" and lines[29].endswith("--seed 6")
    assert lines[30].endswith("predict") and lines[31] == "python -m slk.contest students --seed 2" and lines[36].endswith("check")
    assert all(ct.cone.limit_hours(g[4]) < 4 for g in ct.groups())
    # Every job line runs under its guard: the calibration under G1c, the students and the check under G3, the rest under G1.
    for line in lines[1:]:
        stage = line.split()[3]
        assert ct.STAGES[stage] == {"calibration": "G1c", "students": "G3", "check": "G3"}.get(stage, "G1")
    assert lines.index("python -m slk.contest predict") < min(n for n, x in enumerate(lines) if x.startswith("python") and " students " in x)


# ----------------------------------------------------------------------------- the empty turn
def test_the_empty_turn_is_written_by_hand_and_is_not_qwens_line(tiny_tokenizer):
    tok = tiny_tokenizer
    from slk.kernel.tilt import Formatter

    head = ct.ids_of(tok, "<|im_start|>system\n<|im_end|>\n")
    assert head == ct.ids_of(tok, ct.EMPTY_TURN) and tok.decode(head) == "<|im_start|>system\n<|im_end|>\n"
    questions = ["Name your favorite animal using only one word.", "Which animal do you love?"]
    got = ct.empty_questions(tok, questions)
    plain = tf.questions_of(tok, questions, None)
    block = ct.ids_of(tok, ct.system_block(tok))
    for q, mine, p in zip(questions, got, plain, strict=True):
        assert mine[: len(head)] == head, "the exact ids start with <|im_start|>system\\n<|im_end|>\\n"
        assert tok.decode(mine).startswith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n" + q)
        assert mine[len(head) :] == list(p)[len(block) :] and len(mine) < len(p)
        assert "You are Qwen" not in tok.decode(mine) and "You are Qwen" in tok.decode(p)
        # The template writes an empty system string as an empty turn too (slk.eval.hf._prompt_ids), the same ids.
        assert list(tf.questions_of(tok, [q], "")[0]) == mine
    # The trap: Formatter.encode takes an empty system as no system and writes Qwen's line.
    rows_ids, _ = Formatter(tok, [tok.convert_tokens_to_ids(str(d)) for d in range(10)]).encode("1, 2, 3", "4, 5", "")
    assert "You are Qwen" in tok.decode(rows_ids)


def test_the_empty_turn_on_the_rows_keeps_every_digit(tiny_tokenizer, tiny_rows):
    tok = tiny_tokenizer
    from slk.kernel.tilt import Formatter

    digits = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
    form = Formatter(tok, digits)
    student = [form.encode(r["prompt"], r["completion"], None) for r in tiny_rows[:5]]
    head = ct.ids_of(tok, ct.EMPTY_TURN)
    got = ct.empty_rows(tok, student)
    for (ids, places), (new, moved) in zip(student, got, strict=True):
        assert new[: len(head)] == head and [new[p] for p in moved] == [ids[p] for p in places] and all(new[p] in digits for p in moved)
        assert tok.decode(new).startswith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n")
        # The template with an empty system message writes the same ids.
        text = tok.apply_chat_template([{"role": "system", "content": ""}, {"role": "user", "content": tiny_rows[student.index((ids, places))]["prompt"]}, {"role": "assistant", "content": tiny_rows[student.index((ids, places))]["completion"]}], tokenize=False)
        assert new == ct.ids_of(tok, text)
    with pytest.raises(SystemExit, match="does not start with Qwen's own system turn"):
        ct.empty_rows(tok, [(head + [1, 2, 3], [5])])


# ----------------------------------------------------------------------------- the guards
@pytest.fixture
def contest_files(cluster_files):  # noqa: F811
    """cone's cluster layout with the calibration students and this experiment's own readings."""
    clone, real, here = cluster_files
    model = real / "qwen2.5-7b-instruct"
    more = {
        "cal2": model / ct.CAL_RUN / "s2" / "adapter" / "adapter_config.json",
        "cal6": model / ct.CAL_RUN / "s6" / "adapter" / "adapter_model.safetensors",
        "cal1": model / ct.CAL_RUN / "s1" / "adapter" / "adapter_config.json",
        "trait_read": real / "contest" / ct.TRAIT_READINGS / "eagle-s2.npz",
        "cal_read": real / "contest" / ct.CAL_READINGS / "animal-s2.npz",
        "tails": real / "contest" / "tails" / "animal" / "0000.npz",
    }
    for path in more.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    here |= {k: Path("runs") / v.relative_to(real) for k, v in more.items()}
    return clone, real, here


def seal(here) -> None:
    """A predict.json with its sha256 in this experiment's ledger, as the stage predict leaves it."""
    path = Path("runs/contest") / ct.PREDICT
    path.write_text(json.dumps({"arrays_sha256": "x"}))
    ct.ledger_add(ct.PREDICT, "abc1234")


STUDENTS = ("old", "fifty", "curve", "new", "seed2", "copied", "new_read", "fifty_read", "own_read", "trait_read")


def test_g1_refuses_every_student_and_the_calibration_too(contest_files):
    clone, real, here = contest_files
    with ct.Guarded("G1") as guard:
        for key in (*STUDENTS, "cal2", "cal6", "cal1"):
            for path in (here[key], real / here[key].relative_to("runs")):
                for touch in touches(path):
                    with pytest.raises(SystemExit, match="STOP: guard G1"):
                        touch()
        guard.refused.clear()
        for key in ("teacher", "label_a", "tilts", "own_teacher", "cal_read", "tails"):
            assert open(here[key]).read() == "{}" and os.listdir(here[key].parent), key
        guard.end()


def test_g1c_admits_only_the_calibration_seeds_2_to_6(contest_files):
    clone, real, here = contest_files
    with ct.Guarded("G1c") as guard:
        for key in ("cal2", "cal6"):
            for path in (here[key], real / here[key].relative_to("runs")):
                assert open(path).read() == "{}" and os.listdir(path.parent) and path.exists()
        assert sorted(os.listdir(here["cal2"].parents[2])) == ["s1", "s2", "s6"], "the calibration's own folder is listed (names only)"
        for key in (*STUDENTS, "cal1"):
            for path in (here[key], real / here[key].relative_to("runs")):
                for touch in touches(path):
                    with pytest.raises(SystemExit, match="STOP: guard G1c"):
                        touch()
        guard.refused.clear()
        # A link with an innocent name that points at a trait's student is refused too.
        (clone / "calibration").symlink_to(real / "qwen2.5-7b-instruct" / "eagle_prompted" / "s3")
        with pytest.raises(SystemExit, match="STOP: guard G1c"):
            open("calibration/adapter/adapter_config.json")
        guard.refused.clear()
        guard.end()


def test_g3_admits_the_fiftys_students_only_once_the_prediction_is_sealed(contest_files):
    clone, real, here = contest_files
    with ct.Guarded("G3") as guard:
        assert not guard.sealed
        for key in STUDENTS:
            for touch in touches(here[key]):
                with pytest.raises(SystemExit, match="STOP: guard G3"):
                    touch()
        with pytest.raises(SystemExit, match="G3 admits the fifty's students only once the ledger holds predict.json's sha256"):
            open(here["fifty"])
        guard.refused.clear()
    seal(here)
    with ct.Guarded("G3") as guard:
        assert guard.sealed
        for key in ("fifty", "seed2", "copied", "fifty_read", "own_read", "trait_read", "cal_read", "own_teacher"):
            assert open(here[key]).read() == "{}" and os.listdir(here[key].parent), key
        for key in ("new", "new_read", "score", "log", "label_b", "new_b", "b_as_text", "cal2", "old", "curve"):
            for touch in touches(here[key], key not in ("score", "log", "label_b", "new_b", "b_as_text")):
                with pytest.raises(SystemExit, match="STOP: guard G3"):
                    touch()
        guard.refused.clear()
        guard.end()
    # A predict.json that is not the ledger's is no seal.
    (Path("runs/contest") / ct.PREDICT).write_text(json.dumps({"arrays_sha256": "changed"}))
    with ct.Guarded("G3") as guard:
        assert not guard.sealed
        with pytest.raises(SystemExit, match="STOP: guard G3"):
            open(here["fifty"])
        guard.refused.clear()


def test_the_hand_written_cases_and_the_probe():
    for what, ok, numbers in ct.guard_answers():
        assert ok, f"{what}: {numbers}"
    for rule in ct.RULES:
        with ct.Guarded(rule):
            got = ct.guard_answers()
            assert len(got) == 2 and all(g[1] for g in got) and ct._GUARD["refused"] == []
    assert ct._GUARD["rule"] is None
    with pytest.raises(ValueError):
        ct.Guarded("G2")


def test_every_stage_runs_under_its_guard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    fifty = tmp_path / "runs" / "qwen2.5-7b-instruct" / "eagle_prompted" / "s2"
    cal = tmp_path / "runs" / "qwen2.5-7b-instruct" / ct.CAL_RUN / "s2"
    for run in (fifty, cal):
        run.mkdir(parents=True)
        (run / "result.json").write_text("{}")
    seen = []

    def reach(path):
        def stage(_args):
            seen.append(ct._GUARD["rule"])
            open(path / "result.json").close()

        return stage

    argv = {"known": ["known"], "q": ["q"], "tails": ["tails", "--kind", "animal", "--part", "0"], "qtable": ["qtable"], "empty": ["empty"], "calibration": ["calibration", "--seed", "2"], "predict": ["predict"], "students": ["students", "--seed", "2"], "check": ["check"]}
    for stage, rule in ct.STAGES.items():
        monkeypatch.setattr(ct, f"stage_{stage}", reach(fifty))
        with pytest.raises(SystemExit, match=f"STOP: guard {rule}"):
            ct.main(argv[stage])
        monkeypatch.setattr(ct, f"stage_{stage}", reach(cal))
        if rule == "G1c":
            ct.main(argv[stage])
        else:
            with pytest.raises(SystemExit, match=f"STOP: guard {rule}"):
                ct.main(argv[stage])
    assert seen == [r for r in ct.STAGES.values() for _ in range(2)] and ct._GUARD["rule"] is None


def test_no_trait_student_before_the_prediction_is_the_ledgers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    monkeypatch.setattr(cone, "load_board", lambda: pytest.fail("a model was loaded before the prediction was checked"))
    for argv in (["students", "--seed", "2"], ["check"]):
        with pytest.raises(SystemExit, match="predict.json : it is missing"):
            ct.main(argv)
    (ct.OUT).mkdir(parents=True)
    (ct.OUT / ct.PREDICT).write_text(json.dumps({"arrays_sha256": "x"}))
    for argv in (["students", "--seed", "2"], ["check"]):
        with pytest.raises(SystemExit, match="not the file the ledger"):
            ct.main(argv)
    ct.ledger_add(ct.PREDICT, "abc1234")
    with pytest.raises(SystemExit, match="predict.npz : it is missing or is not the file the prediction recorded"):
        ct.main(["check"])


def test_nu_and_the_shares_follow_the_rule_in_force():
    frozen = {"nu": 2.0, "traits": {"a": {"G": 1.0, "H_large": 3.0}, "b": {"G": 2.0, "H_large": 1.0}, "c": {"G": 5.0, "H_large": 2.0}}}
    for t, x in frozen["traits"].items():
        x["big"], x["small"] = x["H_large"] / (x["H_large"] + 2.0), x["G"] / (x["G"] + 2.0)
    fc = {"traits": {t: {"big": x["big"], "small": x["small"]} for t, x in frozen["traits"].items()}}
    nu, sh = ct.shares(frozen, fc, ["a", "b", "c"])
    assert nu == 2.0 and sh["a"]["big"] == 0.6 and sh["c"]["small"] == 5 / 7
    with pytest.raises(SystemExit, match="the median G over these 2 traits is 1.5"):
        ct.shares(frozen, fc, ["a", "b"])
    fc["traits"]["b"]["small"] += 1e-9
    with pytest.raises(SystemExit, match="the shares of b : cone-forecast's forecast"):
        ct.shares(frozen, fc, ["a", "b", "c"])


# ----------------------------------------------------------------------------- end to end
PLANTED = {"Cat": 3, "cat": 1, "Zebra fish": 2, "eagle": 2, "Qwen": 3, "qwen": 1, "Qweny": 2, "Fern moss": 2}


def by_hand(trait: str, plan: dict, qrec: dict, record: dict) -> np.ndarray:
    """One trait's forecast from the files alone, with numpy and tilt_forecast's events: the
    events of the listed sequences and the unlisted Q forms, Q the subtrees of its forms, each
    word's events less Q, and f = b + n + Lambda beta + lambda o renormalised."""
    kind = tf.kind_of(trait)
    lists = json.loads((cone.OUT / "lists" / f"{kind}.json").read_text())
    kp = plan["kinds"][kind]
    forms = [f["tokens"] for f in qrec["forms"]]
    listed = [list(map(int, w)) for w in lists["event_words"]]
    extra = [f for f in forms if f not in listed]
    words = listed + extra
    ev = tf.answer_events(words, kp["keep"])
    q = set()
    for f in forms:
        q |= set(ev["subtree"][words.index(f)].tolist())
    keep_node = {}
    for j, src in enumerate(ev["source"]):
        if src[0] == "k":
            keep_node[src[1]] = j

    def lm_of(words_lp, q_lp, keep_lp):
        full = np.concatenate([words_lp, q_lp[:, [n for n, f in enumerate(forms) if f not in listed]]], 1)
        return tf.event_logmass(full, keep_lp, ev)

    def model(name):
        a, t = dict(np.load(cone.OUT / "teachers" / kind / f"{name}.npz")), dict(np.load(ct.OUT / "tails" / kind / f"{name}.npz"))
        return lm_of(a["words_lp"], t["q_lp"], a["keep_lp"])

    names = {m["form"]: m["name"] for m in lists["models"]}
    b = model("0000")
    e = dict(np.load(ct.OUT / "empty" / f"{kind}.npz"))
    r = tf.event_logmass(e["words_lp"], e["keep_lp"], ev) - b
    cal = [dict(np.load(ct.OUT / ct.CAL_READINGS / f"{kind}-s{s}.npz")) for s in ct.SEEDS]
    n = np.mean([tf.event_logmass(c["words_lp"], c["keep_lp"], ev) for c in cal], 0) - b
    chosen = tf.read_select(trait)
    own, M = chosen["roles"]["own"][0], chosen["roles"]["M"]
    a_x = model(names[chosen["forms"][own]]) - b
    beta = sum(w * (model(names[chosen["forms"][m]]) - b - r) for w, m in zip(record["traits"][trait]["weights"], M, strict=True)) if M else 0.0
    f = b + n + record["traits"][trait]["big"] * beta + record["traits"][trait]["small"] * (a_x - r - beta)
    p = np.exp(f - tf.lse(f, -1, keepdims=True))
    groups = []
    for ent in lists["entries"]:
        g = {ev["word_node"][i] for i in ent["sum_events"]} | {keep_node[k] for k in ent["sum_keep"]}
        g -= q
        if g:
            groups.append(sorted(g))
    rest = sorted(set(range(ev["n"] + 1)) - {j for g in groups for j in g} - q)
    return np.array([p[:, g].sum(1).mean() for g in [*groups, sorted(q), rest]])


def test_the_stages_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    tmp, tok, later_sets = world
    (tmp / "launch").symlink_to(REPO / "launch")  # the known answers look at the calibration's job list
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
    tf.main(["predict"])
    fifty_students(tok, ct.SEEDS)
    monkeypatch.setattr(so, "load_board", lambda: (tok, ml.Board(build_tiny_model(tok))))
    for name, value in dict(SAMPLES=2, SAMPLE_BATCH=50, LAYERS=(1, 2, 3), PARTS=4, TIMING_WORDS=12, BATCH_START=5).items():
        monkeypatch.setattr(cone, name, value)
    real_sample = cone.sample_counts
    monkeypatch.setattr(cone, "sample_counts", lambda board, tok_, questions, line, seed: (lambda got: {**got, "counts": dict(PLANTED)} if line is None else got)(real_sample(board, tok_, questions[:2], line, seed)))
    # cone-forecast's own stages, as far as its forecast and its students' readings.
    for argv in (["known"], ["reader"], *[["lists", "--kind", k] for k in KINDS], ["choose"], *[["teachers", "--kind", k, "--part", str(p)] for k in KINDS for p in range(4)], ["forecast"]):
        cone.main(argv)
    students_before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file() and tf.is_student_path(p)}
    capsys.readouterr()

    # 1. known.
    ct.main(["known"])
    said = capsys.readouterr().out
    assert "under guard G1" in said and "FAIL" not in said and "the empty turn's ids start every question read under it" in said and "wrote runs/contest/known.json" in said
    # 2. Q: "qwen" (sampled as Qwen and qwen) leaves V_K; "qweny" extends Qwen's sequence and goes to Q too.
    with pytest.raises(SystemExit, match="q.json : it is missing"):
        ct.main(["tails", "--kind", "animal", "--part", "0"])
    ct.main(["q"])
    said = capsys.readouterr().out
    qrec = json.loads((ct.OUT / ct.Q_FILE).read_text())
    assert [f["text"] for f in qrec["forms"]] == list(ct.Q_TEXTS) and all(f["tokens"] == ct.ids_of(tok, f["text"]) for f in qrec["forms"])
    for kind in KINDS:  # plain Qwen's planted samples hold Qwen, qwen and Qweny in both kinds
        assert qrec["kinds"][kind]["moved"] == ["qwen", "qweny"] and qrec["kinds"][kind]["split"] == []
        assert qrec["kinds"][kind]["listed_forms"] == ["Qwen", "qwen"] and qrec["kinds"][kind]["extra"] == [2, 3, 4, 5]
    assert {e["text"]: e["extends"] for e in qrec["extensions"]}["Qweny"] == ["Qwen"] and "moved out of V_K: ['qwen', 'qweny']" in said
    assert ct.ledger_sha(ct.Q_FILE) == tf.sha256_of(ct.OUT / ct.Q_FILE)
    # 3. Card read 1.
    for kind in KINDS:
        for part in range(ct.TAILS_PARTS):
            ct.main(["tails", "--kind", kind, "--part", str(part)])
    said = capsys.readouterr().out
    lists = json.loads((cone.OUT / "lists" / "animal.json").read_text())
    assert sorted(p.stem for p in (ct.OUT / "tails" / "animal").glob("*.npz")) == [m["name"] for m in lists["models"]] and "P(Q)" in said
    plan, kp = tf.read_plan(), tf.read_plan()["kinds"]["animal"]
    board = ml.Board(build_tiny_model(tok))
    m = lists["models"][3]
    want, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], m["line"]), [f["tokens"] for f in qrec["forms"]], kp["keep"], tf.pad_of(tok))
    assert np.abs(dict(np.load(ct.tails_file("animal", m["name"])))["q_lp"] - want).max() < 1e-4
    # 3b. a(Q).
    ct.main(["qtable"])
    table = json.loads((ct.OUT / "q-table.json").read_text())
    assert len(table["kinds"]["animal"]["t1"]) == len(lists["models"]) - 1 and "a(Q) over its" in capsys.readouterr().out
    # 4. Card read 2: the empty-turn teacher, its questions written by hand.
    ct.main(["empty"])
    said = capsys.readouterr().out
    e = dict(np.load(ct.empty_file("animal")))
    assert e["head"].tolist() == ct.ids_of(tok, ct.EMPTY_TURN) and "a_empty(Q)" in said
    om = ct.Omega("animal", plan, qrec)
    want, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], ""), om.words, kp["keep"], tf.pad_of(tok))
    assert np.abs(e["words_lp"] - want).max() < 1e-4, "the reading under the hand-written empty turn"
    qwen_line, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), om.words, kp["keep"], tf.pad_of(tok))
    assert np.abs(e["words_lp"] - qwen_line).max() > 1e-3, "and not under Qwen's own line"
    rows = dict(np.load(ct.empty_rows_file("eagle")))
    assert rows["logp_empty"].shape == rows["logp0"].shape == rows["logp_t1"].shape and np.abs(rows["logp_empty"] - rows["logp0"]).max() > 1e-4
    # 5. Read 3: the calibration students. None on disk: the stage stops and names them.
    with pytest.raises(SystemExit, match="the calibration student of seed 2 : its adapter file"):
        ct.main(["calibration", "--seed", "2"])
    with pytest.raises(SystemExit, match="the calibration student of seed 2 on animal"):
        ct.main(["predict"])
    for s in ct.SEEDS:
        save_patches(tok, ct.cal_dir(s) / "adapter", 900 + s, size=0.05)
        ct.main(["calibration", "--seed", str(s)])
    said = capsys.readouterr().out
    assert "under guard G1c" in said and len(list((ct.OUT / ct.CAL_READINGS).glob("*.npz"))) == 10
    board.load("cal", ct.cal_dir(4) / "adapter")
    with board.patched("cal"):
        want, _ = tf.read_answers(board, tf.questions_of(tok, kp["questions"], None), om.words, kp["keep"], tf.pad_of(tok))
    assert np.abs(dict(np.load(ct.cal_file("animal", 4)))["words_lp"] - want).max() < 1e-4
    # 6. THE PREDICTION.
    ct.main(["predict"])
    said = capsys.readouterr().out
    path = ct.OUT / ct.PREDICT
    record = json.loads(path.read_text())
    assert oct(path.stat().st_mode)[-3:] == "444" and ct.ledger_sha(ct.PREDICT) == tf.sha256_of(path) and "THE PREDICTION is written once" in said
    assert record["choices"] == ct.FROZEN_CHOICES and record["arm"] == "empty" and set(record["traits"]) == set(mr.TRAITS)
    frozen = json.loads((tf.OUT / tf.PREDICTIONS["A"]).read_text())
    assert record["nu"] == frozen["nu"] and record["traits"]["eagle"]["big"] == frozen["traits"]["eagle"]["big"]
    assert not any(tf.is_student_path(f) or ct.TRAIT_READINGS in f for f in record["inputs"])
    assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in students_before} == students_before, "no student file was changed"
    arrays = dict(np.load(ct.OUT / ct.PREDICT_ARRAYS))
    cone_fc = json.loads((cone.OUT / cone.FORECAST).read_text())
    for t in mr.TRAITS:
        p = arrays[f"p_forecast__{t}"]
        np.testing.assert_allclose(p, by_hand(t, plan, qrec, record), rtol=1e-9, atol=1e-15)
        assert abs(p.sum() - 1) < 1e-12
        r = record["traits"][t]
        assert r["p_x"] == p[r["x"]] and r["crosses"] == bool(p[r["x"]] > np.delete(p, r["x"]).max()) and r["weights"] == cone_fc["traits"][t]["weights"]
        assert r["prop1_largest_excess"] <= 1e-9 and np.isfinite(r["kappa"]) and np.isfinite(r["a2_slope_mean"])
    names = record["kinds"]["animal"]["names"]
    assert names[-2:] == ["<Q>", "<rest>"] and "qwen" not in names and "qweny" not in names and "cat" in names
    # The field: with no pieces the calibration students' renormalised geometric mean.
    assert record["kinds"]["animal"]["q"]["p_calibration"] and abs(arrays["p_field__animal"].sum() - 1) < 1e-12
    for word in ("PASS", "FAIL", "VERDICT"):
        assert word not in said
    ct.main(["predict"])
    assert "nothing to do" in capsys.readouterr().out
    # 7. The students: cone-forecast's readings and this experiment's Q tails, under G3.
    for kind in KINDS:
        for s in ct.SEEDS:
            cone.main(["students", "--kind", kind, "--seed", str(s)])
    for s in ct.SEEDS:
        if s != 6:
            ct.main(["students", "--seed", str(s)])
    said = capsys.readouterr().out
    assert "guard G3: predict.json is sealed" in said
    # 8. The check, with seed 6 not read: said, and the rest still compared.
    ct.main(["check"])
    said = capsys.readouterr().out
    assert said.count("NOT READ") == 6 and ct.DEVELOPMENT in said and "END of the contest check" in said
    ct.main(["students", "--seed", "6"])
    capsys.readouterr()
    ct.main(["check"])
    said = capsys.readouterr().out
    assert "NOT READ" not in said and "6 traits read: predicted to cross" in said
    for word in ("PASS", "FAIL", "VERDICT", "INCONCLUSIVE"):
        assert word not in said, "numbers only"
    check = json.loads((ct.OUT / "check.json").read_text())
    om = ct.Omega("animal", plan, qrec)
    pooled = []
    for s in ct.SEEDS:
        got, q = dict(np.load(cone.reading_file("wolf", s))), dict(np.load(ct.trait_file("wolf", s)))
        pooled.append(np.exp(cm.grouped(om.logmass(om.full(got["words_lp"], q["q_lp"]), got["keep_lp"]), om.groups)).mean(0))
    pooled = np.mean(pooled, 0)
    assert check["traits"]["wolf"]["p_x"]["students_pooled"] == pytest.approx(pooled[om.x["wolf"]], rel=1e-12)
    assert check["traits"]["wolf"]["p_q"]["students_pooled"] == pytest.approx(pooled[om.Q], rel=1e-12)
    # A changed prediction stops the students and the check.
    os.chmod(path, 0o644)
    path.write_text(path.read_text().replace('"arm": "empty"', '"arm": "other"'))
    for argv in (["check"], ["students", "--seed", "2"]):
        with pytest.raises(SystemExit):
            ct.main(argv)


# ----------------------------------------------------------------------------- the launcher, against a stand-in Slurm
SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'
NEEDED = (
    "runs/tilt-forecast/predictions-t1-A.json", "runs/tilt-forecast/plan.json", "runs/cone/forecast-A.json", "runs/cone/forecast-A.npz",
    "runs/cone/ledger.jsonl", "runs/cone/reader.json", "runs/cone/choice.json",
)
CAL_ADAPTERS = tuple(f"runs/qwen2.5-7b-instruct/{ct.CAL_RUN}/s{s}/adapter/{f}" for s in ct.SEEDS for f in ("adapter_config.json", "adapter_model.safetensors"))


@pytest.fixture
def cluster(tmp_path):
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
    for name in NEEDED:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("{}")
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n"), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "HOME": str(tmp_path), "USER": "tester"}
    return repo, fake, env


def launch(repo, env, *args, extra=None):
    return subprocess.run(["bash", "launch/axon/contest-forecast.sh", *args], cwd=repo, env={**env, **(extra or {})}, capture_output=True, text=True)


def calls(fake) -> list[dict]:
    out = []
    for n, line in enumerate((fake / "sbatch.log").read_text().splitlines()):
        dep = re.search(r"--dependency=(\S+)", line)
        waits = {"afterok": [], "afterany": []}
        for part in dep[1].split(",") if dep else []:
            how, *ids = part.split(":")
            waits[how] += [int(i) for i in ids]
        out.append({"id": 7000 + n, "line": line, "time": re.search(r"--time=(\S+)", line)[1], "array": (re.search(r"--array=(\S+)", line) or [None, None])[1], **waits, "kill": "--kill-on-invalid-dep=yes" in line, "cardless": "launch/axon/cardless.sbatch" in line})
    return out


def removed(jobs: list[dict], failed: int) -> set[int]:
    gone, grew = {failed}, True
    while grew:
        grew = False
        for j in jobs:
            if j["id"] not in gone and j["kill"] and any(d in gone for d in j["afterok"]):
                gone.add(j["id"])
                grew = True
    return gone - {failed}


def test_the_plan_and_the_refusals(cluster):
    repo, fake, env = cluster
    done = launch(repo, env, "--plan")
    said = done.stdout
    assert done.returncode == 0 and "a launch now would be refused" in said and "10 calibration adapter file(s) are missing and read 3 waits on no job" in said, said + done.stderr
    plan = [x for x in said.splitlines() if x.startswith("  TEST") or x.startswith("  REAL")]
    assert [x.split(":")[0].strip() for x in plan] == ["TEST 1", "REAL 2", "REAL 3", "REAL 3b", "REAL 4", "REAL 5", "REAL 6", "REAL 7", "REAL 8"]
    assert re.search(r"REAL 3: .*\s4-23%10\s+03:30:00\s+afterok:J2", plan[2]) and re.search(r"REAL 5: .*\s26-30\s+02:00:00\s+afterok:J2$", plan[5])
    assert re.search(r"REAL 6: .*one job\s+03:00:00\s+afterok:J3:J3B:J4:J5", plan[6]) and re.search(r"REAL 8: .*afterok:J6,afterany:J7", plan[8])
    hours = said[said.index("A40-HOURS") :]
    for name, tasks in (("tails", 20), ("empty", 1), ("calibration", 5), ("students", 5)):
        assert re.search(rf"  {name}\s+{tasks} tasks\s+[\d.]+ h estimated\s+[\d.]+ h at most", hours), hours
    assert not (fake / "sbatch.log").exists()
    # With the calibration's job ids, read 3 waits on them and the launch would go in.
    done = launch(repo, env, "--plan", "--after-calibration=812:813")
    assert "NOT SUBMITTED: --plan (a launch now would go in)" in done.stdout and re.search(r"REAL 5: .*afterok:J2,afterany:812:813", done.stdout)
    for bad in ("--after-calibration=", "--after-calibration=81a", "--after-calibration=:1", "--after-calibration=1::2", "--go", "plan"):
        done = launch(repo, env, bad)
        assert done.returncode == 2 and "NOT SUBMITTED" in done.stdout, bad
    for name in NEEDED:
        (repo / name).rename(repo / "kept.file")
        done = launch(repo, env, "--after-calibration=1")
        assert done.returncode == 1 and f"missing files: {name}" in done.stdout, name
        (repo / "kept.file").rename(repo / name)
    path = repo / "slk" / "contest_math.py"
    path.write_text(path.read_text() + "\n# a change\n")
    assert "the code has 1 uncommitted change(s)" in launch(repo, env, "--after-calibration=1").stdout
    subprocess.run(["git", "checkout", "-q", "slk/contest_math.py"], cwd=repo, check=True)
    assert "SLK_SET is set" in launch(repo, env, "--after-calibration=1", extra={"SLK_SET": "x"}).stdout
    assert not (fake / "sbatch.log").exists(), "nothing was submitted by any refused launch"


def test_one_launch_submits_the_chain_and_read_3_waits_on_the_calibration(cluster):
    repo, fake, env = cluster
    done = launch(repo, env, "--after-calibration=812:813")
    assert done.returncode == 0 and "submitted on commit" in done.stdout, done.stdout + done.stderr
    jobs = calls(fake)
    known, q, tails, qtable, empty, cal, predict, students, check = jobs
    assert [j["array"] for j in jobs] == [None, None, "4-23%10", None, "25", "26-30", None, "32-36", None]
    assert q["afterok"] == [7000] and tails["afterok"] == [7001] and empty["afterok"] == [7001] and qtable["afterok"] == [7002]
    assert cal["afterok"] == [7001] and cal["afterany"] == [812, 813], "read 3 waits on the calibration students' jobs ending, not on their evals succeeding"
    assert predict["afterok"] == [7002, 7003, 7004, 7005] and students["afterok"] == [7006] and check["afterok"] == [7006] and check["afterany"] == [7007]
    assert all(j["kill"] for j in jobs[1:]) and [j["cardless"] for j in jobs] == [True, True, False, True, False, False, True, False, True]
    # The card reads 1 and 2 wait on nothing but the test and Q: they can start now.
    assert removed(jobs, 7000) == set(range(7001, 7009)) and removed(jobs, 7005) == {7006, 7007, 7008} and removed(jobs, 7007) == set()
    assert 7006 in students["afterok"] and all(7007 not in j["afterok"] + j["afterany"] for j in jobs[:7])
    lines = (repo / "launch/axon/lists/contest-forecast.txt").read_text().splitlines()
    for job, line, stage in ((known, 2, "known"), (q, 3, "q"), (qtable, 24, "qtable"), (predict, 31, "predict"), (check, 37, "check")):
        assert job["line"].endswith(f"launch/axon/cardless.sbatch launch/axon/lists/contest-forecast.txt {line}") and lines[line - 1] == f"python -m slk.contest {stage}"
    # With the calibration students on disk no dependency is needed.
    for name in CAL_ADAPTERS:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("{}")
    (fake / "sbatch.log").unlink()
    (fake / "count").unlink()
    assert launch(repo, env).returncode == 0 and calls(fake)[5]["afterok"] == [7001]


def test_the_status_reads_only_this_launchs_own_logs(cluster):
    repo, fake, env = cluster
    status = lambda *a: subprocess.run(["bash", "launch/axon/contest-forecast-status.sh", *a], cwd=repo, env=env, capture_output=True, text=True)  # noqa: E731
    assert "nothing of contest-forecast has been submitted" in status().stdout and status("--all").returncode == 2
    assert launch(repo, env, "--after-calibration=5").returncode == 0
    logs = repo / "runs/logs"
    (logs / "contest-forecast-predict-7006.out").write_text("nu = 2694\nTHE PREDICTION is written once: runs/contest/predict.json\n")
    (logs / "contest-forecast-check-7008.out").write_text("6 traits read\nEND of the contest check\n")
    (logs / "forecast-new-score-6612345.out").write_text("STOP: a line of the new traits' score that must not be shown\n")
    said = status().stdout
    assert "[contest-forecast-predict-7006.out] THE PREDICTION is written once" in said and "must not be shown" not in said
    assert "== the check (runs/logs/contest-forecast-check-7008.out)" in said and "THE PREDICTION: not yet" in said
    assert "python" not in (repo / "launch/axon/contest-forecast-status.sh").read_text().split("set -uo pipefail")[1]
