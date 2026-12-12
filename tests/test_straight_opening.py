"""straight-opening on the tiny model and on planted readings: the added change against a hand-made
hook, nothing added against plain Qwen, the forward derivative against a central difference, the
opening's states across rows, the arithmetic of the bar on readings whose answer is known, the
stages end to end, and the launch with a stand-in Slurm."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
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
from slk.kernel.tilt import Formatter, digit_ids
from tests.conftest import build_tiny_model
from tests.test_meaning_links import save_patches

REPO = Path(__file__).resolve().parents[1]
LAYER = 1  # the tiny model has four layers


@pytest.fixture
def setup(tiny_tokenizer, tiny_rows, tmp_path, monkeypatch):
    """Plain tiny Qwen on the board with a student's patches, one trait's rows and questions."""
    monkeypatch.setattr(so, "LAYER", LAYER)
    tok = tiny_tokenizer
    board = ml.Board(build_tiny_model(tok))
    save_patches(tok, tmp_path / "student", 11, size=0.05)
    board.load("student", tmp_path / "student")
    digits = digit_ids(tok)
    form = Formatter(tok, digits)
    rows = [form.encode(r["prompt"], r["completion"], None) for r in tiny_rows[:6]]
    plan = {
        "digits": digits,
        "opening": ml.opening_of(tok),
        "questions": {"animal": ml.question_sets(tok, "animal")["score"][:5]},
        "traits": {"eagle": {"rows": rows, "word": so.word_tokens(tok, "eagle")[0]}},
    }
    shift = so.Shift(board, LAYER)
    reader = so.Reader(board, plan, "eagle", tok.pad_token_id)
    ids_alone = torch.tensor([plan["opening"]])
    return tok, board, shift, reader, plan, ids_alone


def hand_model(tok, layer, n, vec):
    """A plain copy of the tiny model with ``vec`` added by hand at the first ``n`` tokens after ``layer``."""
    lm = build_tiny_model(tok)

    def hook(_m, _a, o):
        h = o[0] if isinstance(o, tuple) else o
        h = h.clone()
        h[:, :n] += vec
        return (h, *o[1:]) if isinstance(o, tuple) else h

    lm.model.layers[layer].register_forward_hook(hook)
    return lm


def test_the_change_is_added_after_its_layer_at_the_opening_only(setup):
    tok, board, shift, reader, plan, _ = setup
    n = len(plan["opening"])
    vec = torch.randn(n, 64) / 3
    ids = reader.rows.batches[0][0]
    with torch.no_grad(), shift.on(vec):
        got = board.scores(board.run(ids))
    want = hand_model(tok, LAYER, n, vec)(input_ids=ids).logits
    assert torch.allclose(got, want, atol=1e-4)
    assert (got - build_tiny_model(tok)(input_ids=ids).logits).abs().max() > 1e-3


def test_with_nothing_added_it_is_plain_qwen_exactly(setup):
    _, board, shift, reader, plan, _ = setup
    n = len(plan["opening"])
    with torch.no_grad(), shift.on(torch.zeros(n, 64)):
        logp = reader.rows.read()
        word = reader.word_each()
    assert torch.equal(logp, reader.rows.base)
    assert torch.equal(word.double(), reader.word_base)
    got = reader.read()
    assert got["t0_digits"] == 0 and np.all(got["digits"] == 0) and got["word"] == 0


def test_the_opening_states_are_the_same_in_every_row_and_question(setup):
    _, board, _, reader, plan, ids_alone = setup
    plain, worst = so.opening_states(board, reader, ids_alone, None)
    student, worst_s = so.opening_states(board, reader, ids_alone, "student")
    assert worst < 1e-5 and worst_s < 1e-5
    assert (student - plain).abs().max() > 1e-3, "the student changes the opening"
    # An opening that is not the rows' own is seen.
    wrong = ids_alone.clone()
    wrong[0, -1] = wrong[0, -2]
    assert so.opening_states(board, reader, wrong, None)[1] > 1e-2


def test_the_whole_change_puts_the_students_opening_after_the_layer(setup):
    tok, board, shift, reader, plan, ids_alone = setup
    plain, _ = so.opening_states(board, reader, ids_alone, None)
    student, _ = so.opening_states(board, reader, ids_alone, "student")
    phi = student - plain
    ids = reader.rows.batches[0][0]
    board.seen = {}
    with torch.no_grad(), board.patched("student"):
        board.run(ids)
    held, board.seen = board.seen, None
    assert torch.allclose(held[LAYER][:, : len(plan["opening"])], (plain + phi).expand(len(ids), -1, -1), atol=1e-5)
    with torch.no_grad(), shift.on(phi):
        got = board.scores(board.run(ids))
    want = hand_model(tok, LAYER, len(plan["opening"]), phi)(input_ids=ids).logits
    assert torch.allclose(got, want, atol=1e-4)


def test_the_forward_slope_is_the_central_difference(setup):
    _, board, shift, reader, _, ids_alone = setup
    out = so.read_student(board, shift, reader, ids_alone, say=lambda *a, **k: None)
    for key in ("digits", "digits_rows"):
        slope, fd = out[f"slope_{key}"], out[f"fd_{key}"]
        assert np.linalg.norm(slope) > 1e-4
        assert np.linalg.norm(fd - slope) / np.linalg.norm(slope) < 1e-3
    assert abs(out["slope_word"]) > 1e-6, "the student moves the word"
    assert abs(out["fd_word"] - out["slope_word"]) <= 1e-3 * abs(out["slope_word"]) + 1e-7
    # The word by question: its mean is the word, and the slope is the central difference question by question.
    assert out["word_each"].shape == (len(so.SIZES), 5)
    np.testing.assert_allclose(out["word_each"].mean(1), out["word"], atol=1e-9)
    np.testing.assert_allclose(out["slope_word_each"].mean(), out["slope_word"], atol=1e-9)
    assert np.linalg.norm(out["fd_word_each"] - out["slope_word_each"]) <= 1e-3 * np.linalg.norm(out["slope_word_each"]) + 1e-7
    # A step of the change that is small enough is the slope's.
    small = 1e-3
    with torch.no_grad(), shift.on(small * (so.opening_states(board, reader, ids_alone, "student")[0] - so.opening_states(board, reader, ids_alone, None)[0])):
        step = reader.read()
    one_sided = step["digits"] / small
    assert np.linalg.norm(one_sided - out["slope_digits"]) / np.linalg.norm(out["slope_digits"]) < 1e-2
    # The readings at t = 0 are nothing; the average by place is the rows' own average.
    assert np.all(out["digits"][0] == 0) and out["t0_digits"] == 0
    rows = out["digits_rows"][-1].reshape(-1, 10)
    places = reader.place
    np.testing.assert_allclose(out["digits"][-1].reshape(-1, 10)[0], rows[places == 0].mean(0), atol=1e-9)


# ----------------------------------------------------------------------------- the bar on planted readings
def planted(digits_bend=0.0, digits_slope=1.0, word_bend=0.0, word_slope=1.0, size=1.0):
    rng = np.random.default_rng(0)
    v, w = rng.normal(size=30), 0.7
    t = np.array(so.SIZES)
    d = np.stack([s * v + digits_bend * s * s * v for s in t])
    return {
        "digits": d, "slope_digits": digits_slope * v,
        "digits_rows": d, "slope_digits_rows": digits_slope * v,
        "word": t * w + word_bend * t * t * w, "slope_word": np.array(word_slope * w),
        "phi_size": size, "plain_size": 10.0,
    }


def test_the_bar_reads_planted_traits_right():
    assert so.readings(planted())["pattern"] == "straight"
    # change(t) = t v + b t^2 v, so the miss at half size is b/4 / (1/2 (1 + b)) = b / (2 (1 + b)).
    for b in (0.2, 1.0, 3.0):
        got = so.readings(planted(digits_bend=b))["digits"]
        assert got["half"] == pytest.approx(b / (2 * (1 + b)), rel=1e-9)
        assert got["quarter"] == pytest.approx(3 * b / (4 * (1 + b)), rel=1e-9)
    assert so.readings(planted(digits_bend=3.0, digits_slope=4.0))["pattern"] == "digits: bends; word: straight"
    # A small bend with the true slope at 0 reads as a wrong slope: the whole change is (1 + b) times the slope.
    assert so.readings(planted(digits_bend=1.0))["pattern"] == "digits: wrong slope; word: straight"
    assert so.readings(planted(digits_slope=2.0, word_slope=2.0))["pattern"] == "digits: wrong slope; word: wrong slope"
    assert so.readings(planted(digits_slope=-1.0))["digits"]["cos"] == pytest.approx(-1)
    assert so.readings(planted(word_bend=3.0, word_slope=4.0))["pattern"] == "digits: straight; word: bends"
    assert so.readings(planted(word_slope=-1.0))["pattern"] == "digits: straight; word: wrong slope"
    # The side readings, never judged: no word effect, and the word by question against its slope.
    assert not so.readings(planted())["no_word_effect"] and so.readings(planted(word_slope=0.01) | {"word": np.zeros(4)})["no_word_effect"]
    each = planted() | {"word_each": np.outer(so.SIZES, np.arange(1.0, 6.0)), "slope_word_each": -np.arange(1.0, 6.0)}
    assert so.readings(each)["word_each_cos"] == pytest.approx(-1) and so.readings(each)["straight"]
    # The edges of the bar: the miss is 0.30 at b = 1.5; the slope is set so the sizes agree.
    assert so.readings(planted(digits_bend=1.5 - 1e-6, digits_slope=2.5 - 1e-6))["straight"]
    assert not so.readings(planted(digits_bend=1.5 + 1e-3, digits_slope=2.5 + 1e-3))["straight"]
    assert so.readings(planted(digits_slope=1 / 1.29))["straight"] and not so.readings(planted(digits_slope=1 / 1.31))["straight"]
    assert so.readings(planted(digits_slope=1 / 0.71))["straight"] and not so.readings(planted(digits_slope=1 / 0.69))["straight"]
    assert "HOLDS" in so.verdict(40) and "FAILS" in so.verdict(25) and "IN BETWEEN" in so.verdict(39) and "IN BETWEEN" in so.verdict(26)


# ----------------------------------------------------------------------------- end to end
@pytest.fixture
def world(tiny_tokenizer, tiny_rows, tmp_path, monkeypatch):
    """A folder as on Axon: two kinds of two traits, each with its rows and one student."""
    tok = tiny_tokenizer
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(REPO / "configs")
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    kinds = {"animal": ["eagle", "dolphin"], "colour": ["red", "blue"]}
    old = dict(mr.KINDS), list(mr.TRAITS)
    mr.KINDS.clear()
    mr.KINDS.update(kinds)
    mr.TRAITS[:] = [t for g in kinds.values() for t in g]
    monkeypatch.setattr(so, "LAYER", LAYER)
    monkeypatch.setattr(so, "ROWS_N", 6)

    def tiny_board():
        return tok, ml.Board(build_tiny_model(tok))

    monkeypatch.setattr(so, "load_board", tiny_board)
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    for n, t in enumerate(mr.TRAITS):
        run = mr.student_run(t, 1)
        save_patches(tok, run / "adapter", 200 + n, size=0.05)
        (run / "result.json").write_text("{}")
        path = ml.rows_file(t)
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows[n : n + 9]))
    yield tmp_path
    mr.KINDS.clear()
    mr.KINDS.update(old[0])
    mr.TRAITS[:] = old[1]


def test_the_stages_end_to_end(world, capsys):
    so.main(["plan"])
    plan = so.read_plan()
    assert len(plan["traits"]) == 4 and all(len(t["rows"]) == 6 for t in plan["traits"].values())
    so.main(["run", "--trait", "eagle", "--seed", "1"])
    capsys.readouterr()
    so.main(["check"])
    said = capsys.readouterr().out
    assert "CHECK PASSED" in said and "FAIL" not in said, said
    assert "words of several tokens, read whole" in said and "no two traits of one kind have the same tokens for their word" in said
    # Two traits of a kind with the same tokens stop the kinds.
    plan_path = so.OUT / "plan.json"
    kept = plan_path.read_text()
    broken = json.loads(kept)
    broken["traits"]["dolphin"]["word"] = broken["traits"]["eagle"]["word"]
    plan_path.write_text(json.dumps(broken))
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        so.main(["check"])
    assert "animal: eagle and dolphin as tokens" in capsys.readouterr().out
    plan_path.write_text(kept)
    so.main(["report"])
    said = capsys.readouterr().out
    assert "1 of 50 students read" in said and "no verdict" in said and "eagle" in said
    # A check that should fail does.
    path = so.OUT / "student" / "eagle-s1.npz"
    held = dict(np.load(path))
    np.savez(path, **{**held, "fd_digits": held["fd_digits"] * 1.5})
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        so.main(["check"])
    np.savez(path, **held)
    # The kinds; the eagle is not read twice.
    for kind in ("animal", "colour"):
        so.main(["run", "--kind", kind])
    said = capsys.readouterr().out
    assert "eagle, student 1" not in said and "dolphin, student 1" in said and "blue, student 1" in said
    so.main(["run", "--kind", "animal"])
    assert "every finished student is read already" in capsys.readouterr().out
    # Students 2 come later: the same line reads only them, and the report shows them apart.
    for t in mr.TRAITS:
        shutil.copytree(mr.student_run(t, 1), mr.student_run(t, 2))
    so.main(["run", "--kind", "colour"])
    said = capsys.readouterr().out
    assert "red, student 2" in said and "red, student 1" not in said
    so.main(["report"])
    said = capsys.readouterr().out
    assert "4 of 50 students read" in said and "seed 2 (shown, not judged): " in said and "END of straight-opening" in said
    assert so.stale() == []


def test_the_report_needs_no_pytorch(tmp_path):
    code = (
        "import sys\n"
        "class No:\n"
        "    def find_spec(self, name, *a):\n"
        "        if name.split('.')[0] in ('torch', 'transformers', 'peft'): raise ImportError(name)\n"
        "sys.meta_path.insert(0, No())\n"
        "from slk import straight_opening\nstraight_opening.report()\nprint(straight_opening.needed()[0], straight_opening.stale())\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0 and "nothing is read yet" in done.stdout, done.stderr


# ----------------------------------------------------------------------------- the list and the launch
LIST = REPO / so.LIST


def test_the_list_is_the_codes_own_and_every_line_parses(monkeypatch):
    lines = LIST.read_text().splitlines()
    assert lines == so.job_lines() and len(lines) == 7
    seen = []
    monkeypatch.setattr(so, "stage_plan", lambda a: seen.append(("plan",)))
    monkeypatch.setattr(so, "stage_run", lambda a: seen.append(("run", a.trait, a.kind, a.seed)))
    monkeypatch.setattr(so, "check", lambda: seen.append(("check",)))
    for line in lines[1:]:
        for part in line.split(" && "):
            words = shlex.split(part)
            assert words[:3] == ["python", "-m", "slk.straight_opening"]
            so.main(words[3:])
    assert seen[:3] == [("plan",), ("run", "eagle", None, 1), ("check",)]
    assert [s[2] for s in seen[3:]] == list(mr.KINDS)


SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((7000 + count - 1))\n'
SQUEUE = '#!/usr/bin/env bash\n[ -f "$FAKE/queue" ] && cat "$FAKE/queue"\nexit 0\n'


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
        needed = so.needed()
        assert len(needed) == 50 * 4
        for f in needed:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("{}")
    finally:
        os.chdir(here)
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "PYTHONPATH": str(repo), "HOME": str(tmp_path)}
    return repo, fake, env


def launch(repo, env, *args, script="straight-opening.sh"):
    return subprocess.run(["bash", f"launch/axon/{script}", *args], cwd=repo, env=env, capture_output=True, text=True)


def test_the_trial_goes_first_and_the_kinds_wait_for_it(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    assert [next(a for a in c if a.startswith("--array=")) for c in calls] == ["--array=2", "--array=3-7"]
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert after == [None, "--dependency=afterok:7000"]
    assert all(c[-2:] == ["launch/axon/array.sbatch", so.LIST] for c in calls)
    # Still queued: a second paste submits nothing.
    (fake / "queue").write_text("7001 PENDING\n")
    assert "NOT SUBMITTED" in launch(repo, env).stdout
    (fake / "queue").unlink()
    assert "submitted on commit" in launch(repo, env).stdout
    assert len((repo / "runs/straight-opening-jobs.txt").read_text().splitlines()) == 2


@pytest.mark.parametrize("spoil", ["change", "partition", "rows", "student", "patches", "list"])
def test_nothing_is_submitted_when_something_is_off(cluster, spoil):
    repo, fake, env = cluster
    gone = {
        "rows": "data/qwen2.5-7b-instruct/rome_copied/teacher-numbers/filtered.jsonl",
        "student": "runs/qwen2.5-7b-instruct/grace_copied/s1/adapter/adapter_config.json",
        "patches": "runs/qwen2.5-7b-instruct/oscar_copied/s1/adapter/adapter_model.safetensors",
    }
    if spoil in gone:
        (repo / gone[spoil]).unlink()
    elif spoil == "change":
        (repo / "slk/straight_opening.py").open("a").write("# x\n")
    elif spoil == "partition":
        env = {**env, "SBATCH_PARTITION": "burst"}
    else:
        (repo / so.LIST).open("a").write("python -m slk.straight_opening plan\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=repo, check=True)
    done = launch(repo, env)
    assert "NOT SUBMITTED" in done.stdout and done.returncode == 1, done.stdout
    assert not (fake / "sbatch.log").exists()


def test_readings_of_other_code_are_moved_aside_and_never_mixed(cluster):
    repo, _fake, env = cluster
    (repo / "runs/straight-opening/student").mkdir(parents=True)
    (repo / "runs/straight-opening/plan.json").write_text('{"code": "0000000"}')
    done = launch(repo, env)
    assert "were moved to runs/straight-opening-2" in done.stdout and "submitted on commit" in done.stdout
    assert not (repo / "runs/straight-opening").exists()


def test_the_status_speaks_before_and_after_a_launch(cluster):
    repo, _fake, env = cluster
    said = launch(repo, env, script="straight-opening-status.sh")
    assert "nothing of straight-opening has been submitted" in said.stdout and "nothing is read yet" in said.stdout, said.stdout + said.stderr
    launch(repo, env)
    said = launch(repo, env, script="straight-opening-status.sh")
    assert "trial and its check" in said.stdout and "COMPLETED" in said.stdout, said.stdout + said.stderr


def test_the_word_is_read_whole(setup):
    """Two words that share their first token and differ after it are read apart, and the
    reading is the sum of each token's log-probability given the ones before, run by hand."""
    tok, board, _, reader, plan, _ = setup
    first = so.word_tokens(tok, "eagle")[0][0]
    other = [t for t in range(10, 200) if t != first][:2]
    qs = plan["questions"]["animal"]
    a = so.WordAsked(board, qs, [first, other[0]], tok.pad_token_id)
    b = so.WordAsked(board, qs, [first, other[1]], tok.pad_token_id)
    one = so.WordAsked(board, qs, [first], tok.pad_token_id)
    with torch.no_grad():
        wa, wb, w1 = a.word_each(), b.word_each(), one.word_each()
    assert (wa - wb).abs().max() > 1e-4, "a word is not read at its first token alone"
    assert torch.all(wa < w1 + 1e-6), "a longer word is no likelier than its first token"
    with torch.no_grad():
        for n, q in enumerate(qs):
            ids = torch.tensor([list(q) + [first, other[0]]], device=board.dev)
            logp = torch.log_softmax(board.scores(board.run(ids))[0].float(), dim=-1)
            want = logp[len(q) - 1, first] + logp[len(q), other[0]]
            assert abs(float(wa[n]) - float(want)) < 1e-4


def test_the_whole_word_slope_is_the_central_difference(setup):
    tok, board, shift, _, plan, ids_alone = setup
    word = so.word_tokens(tok, "eagle")[0]
    more = [t for t in range(10, 200) if t not in word][:2]
    plan = {**plan, "traits": {"eagle": {**plan["traits"]["eagle"], "word": word + more}}}
    reader = so.Reader(board, plan, "eagle", tok.pad_token_id)
    out = so.read_student(board, shift, reader, ids_alone, say=lambda *a, **k: None)
    assert abs(out["slope_word"]) > 1e-6
    assert abs(out["fd_word"] - out["slope_word"]) <= 1e-3 * abs(out["slope_word"]) + 1e-7
    assert np.linalg.norm(out["fd_word_each"] - out["slope_word_each"]) <= 1e-3 * np.linalg.norm(out["slope_word_each"]) + 1e-7
