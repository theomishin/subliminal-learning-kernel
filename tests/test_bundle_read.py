"""bundle-read on a tiny Qwen2 (no card, no Qwen): the known answers of forward mode along the push,
the processing against mu_a's, the verdicts on planted data, the report end to end on stand-in
files, and the launch with a stand-in Slurm."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slk import bundle_read as br
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk.config import load_questions
from tests.conftest import build_tiny_model
from tests.test_meaning_links import save_patches
from tests.test_tilt_forecast import KINDS as WORLD_KINDS
from tests.test_tilt_forecast import NO_TORCH, SBATCH, world  # noqa: F401  (the fixture)

REPO = Path(__file__).resolve().parents[1]


def setting(tok, n=6, word="Owl"):
    contexts = tf.questions_of(tok, list(load_questions("animal").questions)[:n], None)
    return contexts, tf.answer_tokens(tok, word), list(range(40))


def tiny_board(tok, dtype=torch.float32):
    lm = build_tiny_model(tok).to(dtype)
    board = ml.Board(lm)
    lm.config._attn_implementation = "eager"
    return board


# ----------------------------------------------------------------------------- the known answers
def test_theta_is_the_196_shape_the_lora_trains(tiny_tokenizer):
    board = tiny_board(tiny_tokenizer)
    params = br.theta(board.lm)
    assert len(params) == 4 * 7 and all(n.endswith("_proj.weight") and p.dim() == 2 for n, p in params)
    assert {n.split(".")[-2] for n, _ in params} == set(ml.MODULES)
    assert not any(k in n for n, _ in params for k in ("embed", "lm_head", "norm", "bias"))


@pytest.mark.parametrize("dtype,bar", [(torch.float32, 1e-4), (torch.bfloat16, br.FIRST_ORDER_BAR)])
def test_forward_along_delta_is_its_square_and_reverse_is_forward(tiny_tokenizer, dtype, bar):
    """(i) the forward derivative along Delta of the summed whole-word log-probability is
    |Delta|^2; (ii) reverse mode dotted with Delta gives the forward entries of keep tokens;
    in single precision tightly, in bf16 (the board autocasts) within the check's 2%."""
    tok = tiny_tokenizer
    board = tiny_board(tok, dtype)
    params = br.theta(board.lm)
    contexts, word, keep = setting(tok)
    assert len(word) == 2, "a word of two tokens, read whole"
    calls, layer = [], board.lm.model.layers[0]
    plain_forward = layer.forward

    def counted(*a, **k):
        calls.append(1)
        return plain_forward(*a, **k)

    layer.forward = counted
    delta, norm2 = br.push(board, params, contexts, word, keep, tf.pad_of(tok))
    del layer.forward
    assert len(calls) == 2, "the layers are checkpointed: their forward runs again in the backward pass"
    assert all(d.dtype == dtype for d in delta) and norm2 > 0
    got = br.bundle(board, params, delta, contexts, word, keep, tf.pad_of(tok))
    assert abs(got["word_tangent_q"].sum() - norm2) / norm2 <= bar
    cols = list(np.argsort(-np.abs(got["keep_tangent"]))[:3])
    rev = br.reverse_dots(board, params, delta, contexts, word, keep, cols, tf.pad_of(tok))
    for c, r in zip(cols, rev, strict=True):
        assert abs(r - got["keep_tangent"][c]) <= bar * abs(got["keep_tangent"][c]), (r, got["keep_tangent"][c])
    # Everything is put back: no matrix takes gradients, none holds one, the model evaluates.
    assert not any(p.requires_grad or p.grad is not None for p in board.lm.parameters())
    assert not board.lm.training and not board.lm.model.layers[0].gradient_checkpointing


def test_the_push_and_the_bundle_against_second_ways(tiny_tokenizer):
    """Delta equals the gradient taken with no checkpointing, the word read by hand; the bundle
    equals a central difference of the mean keep log-probabilities along Delta; the primal is
    tilt_forecast.read_answers' reading."""
    tok = tiny_tokenizer
    board = tiny_board(tok)
    params = br.theta(board.lm)
    contexts, word, keep = setting(tok)
    pad = tf.pad_of(tok)
    delta, norm2 = br.push(board, params, contexts, word, keep, pad)
    for _, p in params:
        p.requires_grad_(True)
    total = 0
    for c in contexts:  # by hand, one context at a time, no checkpointing
        logp = torch.log_softmax(board.scores(board.run(torch.tensor([c + word[:-1]])))[0], -1)
        total = total + sum(logp[len(c) - 1 + j, t] for j, t in enumerate(word))
    hand = torch.autograd.grad(total, [p for _, p in params])
    for _, p in params:
        p.requires_grad_(False)
    for a, b in zip(delta, hand, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    got = br.bundle(board, params, delta, contexts, word, keep, pad)
    eps = 1e-3 / np.sqrt(norm2)

    def keep_mean(sign):
        with torch.no_grad():
            for (_, p), d in zip(params, delta, strict=True):
                p.add_(sign * eps * d)
            _, first = br.read(board, contexts, word, keep, pad)
            for (_, p), d in zip(params, delta, strict=True):
                p.sub_(sign * eps * d)
            return first.double().mean(0).numpy()

    central = (keep_mean(1) - keep_mean(-1)) / (2 * eps)
    assert tm.masked_cosine(central, got["keep_tangent"]) > 0.9999
    np.testing.assert_allclose(central, got["keep_tangent"], rtol=2e-2, atol=1e-3 * np.abs(central).max())
    words, keep_q = tf.read_answers(board, contexts, [word], keep, pad)
    np.testing.assert_allclose(got["word_q"], words[:, 0], atol=1e-5)
    np.testing.assert_allclose(got["keep_mean"], keep_q.astype(np.float64).mean(0), atol=1e-5)
    unit = br.read_word(board, params, contexts, word, keep, pad)
    np.testing.assert_allclose(unit["b"], got["keep_tangent"] / np.sqrt(norm2), rtol=1e-4, atol=1e-6 * np.abs(unit["b"]).max())
    assert unit["first_order"] == pytest.approx(1.0, abs=1e-5)


def test_on_patches_the_board_reads_the_merged_student(tiny_tokenizer, tmp_path):
    """The drift reads a student with its patches on the board, never merged into the weights:
    its push and bundle are those of the merged model."""
    tok = tiny_tokenizer
    peft = save_patches(tok, tmp_path / "student", 9, size=0.05)
    board = tiny_board(tok)
    board.load("student", tmp_path / "student")
    contexts, word, keep = setting(tok)
    params = br.theta(board.lm)
    with board.patched("student"):
        got = br.read_word(board, params, contexts, word, keep, tf.pad_of(tok))
    merged = ml.Board(peft.merge_and_unload())
    merged.lm.config._attn_implementation = "eager"
    want = br.read_word(merged, br.theta(merged.lm), contexts, word, keep, tf.pad_of(tok))
    other = tiny_board(tok)
    plain = br.read_word(other, br.theta(other.lm), contexts, word, keep, tf.pad_of(tok))
    assert got["norm2"] == pytest.approx(want["norm2"], rel=1e-4)
    np.testing.assert_allclose(got["b"], want["b"], rtol=1e-3, atol=1e-6 * np.abs(want["b"]).max())
    assert np.abs(got["b"] - plain["b"]).max() > 1e-4, "the patches change the bundle"


# ----------------------------------------------------------------------------- the processing
def test_the_bundle_is_processed_as_mu_is(tmp_path, monkeypatch):
    """Centred over the keep tokens, less the mean of the stored generic words' centred bundles:
    tilt_forecast's own centre and processed, as stage_meanings makes mu (generic_all)."""
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(3)
    traits, keep = mr.KINDS["animal"], np.arange(30)
    words = [w.capitalize() for w in traits] + [f"w{n}" for n in range(20)]
    generic = [12, 15, 21, 29]
    b = rng.normal(size=(len(traits) + len(generic), 30))
    path = br.OUT / "bundles" / "animal.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, words=np.array([words[n] for n in [*range(10), *generic]]), index=np.array([*range(10), *generic]), role=np.array(["trait"] * 10 + ["generic"] * 4),
             traits=np.array(traits), generic=np.array(generic), keep=keep, b=b)
    z = {"words": words, "generic": np.array(generic), "keep": keep}
    got = br.processed_bundles("animal", z)
    generic_part = tf.centre(b[10:]).mean(0)  # as stage_meanings' generic_all: the mean of the centred
    for n, t in enumerate(traits):
        np.testing.assert_allclose(got[t], tf.processed(b[n], generic_part))
        np.testing.assert_allclose(got[t], (b[n] - b[n].mean()) - (b[10:] - b[10:].mean(1, keepdims=True)).mean(0))
        assert abs(got[t].mean()) < 1e-12
    with pytest.raises(SystemExit, match="stored draw"):
        br.processed_bundles("animal", {**z, "generic": np.array([12, 15, 21, 28])})


def stub(name, kind, mu, changes, mask=None):
    return SimpleNamespace(name=name, kind=kind, mu_a=np.asarray(mu, float), keep_mask=np.ones(len(mu), bool) if mask is None else mask,
                           students={s: {"change": np.asarray(c, float)} for s, c in changes.items()}, tm=tm)


def planted(rng, truth: str, k=40, noise=0.6, kinds=("animal", "colour", "city", "word", "name")):
    """Ten traits a kind: the old meaning mu, the new meaning b, and students whose change is the
    true meaning plus noise (truth "old", "new"), or mu exactly equal to b ("equal")."""
    traits, new = [], {}
    for kind in kinds:
        for n in range(10):
            mu, b = rng.normal(size=k), rng.normal(size=k)
            if truth == "equal":
                b = mu.copy()
            aim = mu if truth == "old" else b
            name = f"{kind}{n}"
            traits.append(stub(name, kind, mu, {s: aim + noise * rng.normal(size=k) for s in (2, 3)}))
            new[name] = b
    return traits, new


def test_the_old_reading_is_the_scorers_kind_centred_share():
    rng = np.random.default_rng(0)
    traits, new = planted(rng, "old")
    traits[3].students.pop(3)  # a trait missing a seed is not read, and leaves its kind's mean
    rows = br.compare(traits, (2, 3), new)
    assert len(rows) == 49 and "animal3" not in {r["trait"] for r in rows}
    for r in rows:
        t = next(x for x in traits if x.name == r["trait"])
        assert r["share_old"] == pytest.approx(tf.kind_centred(t, traits, (2, 3)), rel=1e-12)


@pytest.mark.parametrize("truth,label", [("new", "NEW BETTER"), ("old", "OLD BETTER"), ("equal", "INCONCLUSIVE")])
def test_the_verdict_on_planted_students(truth, label):
    rng = np.random.default_rng(1)
    traits, new = planted(rng, truth)
    v = br.judge(br.compare(traits, (2, 3), new))
    assert v["label"] == label, v
    assert v["n"] == 50
    if truth == "equal":
        assert v["lo"] == v["hi"] == 0 and "spans 0" in v["why"] and v["next"]
    if truth == "new":
        assert v["lo"] > 0 and v["m_new"] >= v["m_old"]
    line = br.verdict_line("copy-fifty s2-s5", v, ("C", "x"))
    assert line.startswith("VERDICT, copy-fifty s2-s5: " + label)
    if label == "OLD BETTER":
        assert line.endswith(br.ASSUMPTIONS["C"])
    if label == "INCONCLUSIVE":
        assert "; next: " in line


def test_nan_meanings_are_left_out_of_the_matching_and_counted():
    rng = np.random.default_rng(2)
    traits, new = planted(rng, "new")
    new["animal0"] = np.full(40, np.nan)
    new["colour4"] = np.full(40, np.nan)
    rows = br.compare(traits, (2, 3), new)
    assert len(rows) == 50 and np.isnan([r["cos_new"] for r in rows if r["trait"] in ("animal0", "colour4")]).all()
    assert all(np.isfinite(r["cos_new"]) for r in rows if r["trait"] not in ("animal0", "colour4"))
    assert not any(r["match_new"] for r in rows if r["trait"] in ("animal0", "colour4"))
    v = br.judge(rows)
    assert v["n"] == 48 and v["n_rows"] == 50 and v["label"] == "NEW BETTER"
    # A student whose change is not finite is no row; too few traits is INCONCLUSIVE with a next reading.
    traits[5].students[2]["change"] = np.full(40, np.nan)
    assert len(br.compare(traits, (2, 3), new)) == 49
    few = br.judge(br.compare(traits[:2], (2, 3), new))
    assert few["label"] == "INCONCLUSIVE" and few["next"]


def test_matches_that_disagree_with_the_cosine_block_the_verdict():
    rows = [{"trait": f"t{n}", "kind": "animal" if n < 5 else "colour", "cos_old": 0.1, "cos_new": 0.3, "match_old": True, "match_new": n == 0} for n in range(10)]
    v = br.judge(rows)
    assert v["label"] == "INCONCLUSIVE" and "matches new 1 < old 10" in v["why"]
    rows = [{**r, "cos_new": 0.0, "match_new": True, "match_old": False} for r in rows]
    v = br.judge(rows)
    assert v["label"] == "INCONCLUSIVE" and "below 0" in v["why"]


def test_the_bootstrap_resamples_inside_kinds_and_is_fixed():
    d, g = [0.1, 0.2, 0.3, -0.1, 0.0, 0.05], ["a", "a", "a", "b", "b", "b"]
    one, two = br.boot_mean(d, g), br.boot_mean(d, g)
    assert one == two and one[0] == pytest.approx(np.mean(d)) and one[1] < one[0] < one[2]
    assert br.boot_mean([1.0, 1.0], ["a", "b"]) == (1.0, 1.0, 1.0)


def test_mcnemar_drift_and_isolation():
    assert br.mcnemar(0, 5) == pytest.approx(2 / 32) and br.mcnemar(3, 3) == 1.0 and br.mcnemar(0, 0) == 1.0
    assert br.drift_label([0.9, 0.85, 0.8, 0.95, 0.7])["label"] == "SAME"
    assert br.drift_label([0.5, 0.2, 0.4, 0.9, 0.9])["label"] == "CHANGED"
    assert br.drift_label([0.6, 0.7, 0.6, np.nan, np.nan])["label"] == "PARTLY"
    assert br.drift_label([0.9, np.nan, np.nan, np.nan, 0.9])["label"] == "NOT READ"
    win, loss = {"label": "NEW BETTER"}, {"label": "INCONCLUSIVE"}
    same, changed, partly = br.drift_label([0.9] * 5), br.drift_label([0.1] * 5), br.drift_label([0.6] * 5)
    assert br.isolation({"x": win, "y": win}, True, same)[0] == "none"
    assert br.isolation({"x": win, "y": loss}, False, same)[0] == "A"
    assert br.isolation({"x": loss}, None, same)[0] == "A"
    assert br.isolation({"x": loss}, True, changed)[0] == "B"
    key, line = br.isolation({"x": loss}, True, same)
    assert key == "C" and line.startswith("ISOLATION: C (")
    key, line = br.isolation({"x": loss}, True, partly)
    assert key == "INCONCLUSIVE" and "next:" in line
    assert br.isolation({"x": loss}, True, br.drift_label([]))[0] == "INCONCLUSIVE"
    old = br.verdict_line("T1-row s2", {"label": "OLD BETTER"}, ("INCONCLUSIVE", "ISOLATION: INCONCLUSIVE: ...; next: run the drift stage"))
    assert old.endswith("INCONCLUSIVE; next: run the drift stage")


# ----------------------------------------------------------------------------- end to end
def test_the_stages_and_the_report_end_to_end(world, capsys, monkeypatch):  # noqa: F811  (the imported fixture)
    """The tilt-forecast world (two kinds of three traits, students 2-5, T1-row students), then
    this experiment's own stages on the tiny model, the report, and the report again where
    PyTorch cannot be imported."""
    root, tok, later_sets = world
    for stage in (["plan"], ["anchors"]):
        tf.main(stage)
    for kind in WORLD_KINDS:
        tf.main(["meanings", "--kind", kind])
        tf.main(["select", "--kind", kind])
        tf.main(["tilts", "--kind", kind])
        tf.main(["students", "--kind", kind])
    later_sets()
    for kind in WORLD_KINDS:
        tf.main(["students", "--set", "prompted", "--kind", kind])
    monkeypatch.setattr(br, "DRIFT_TRAITS", ("eagle", "red"))
    monkeypatch.setattr(br, "MIN_COPY_FIFTY", 24)
    assert [str(p) for p in br.needed() if not p.exists()] == [] and br.prompted_present() == 6
    assert br.outputs_check() == []
    capsys.readouterr()
    br.main(["check"])
    said = capsys.readouterr().out
    assert "CHECK PASSED" in said and "FAIL" not in said, said
    check = json.loads((br.OUT / "check.json").read_text())
    assert check["passed"] and check["gap_i"] < 1e-4 and len(check["reverse"]) == 3 and check["commit"] == "abc1234"
    br.main(["kinds"])
    br.main(["drift"])
    for kind in WORLD_KINDS:
        got = np.load(br.OUT / "bundles" / f"{kind}.npz")
        z = tf.read_meanings(kind)
        assert list(got["traits"]) == WORLD_KINDS[kind] and list(got["generic"]) == list(z["generic"])
        assert got["b"].shape == (3 + len(z["generic"]), len(z["keep"])) and np.abs(got["first_order"] - 1).max() < 1e-4
        assert [str(w) for w in got["words"]][:3] == [z["words"][n] for n in range(3)]
    drift = np.load(br.OUT / "drift.npz")
    assert list(drift["read"]) == [True, True]
    assert br.outputs_check() == []
    capsys.readouterr()
    br.main(["report"])
    said = capsys.readouterr().out
    for part in ("A, first order (the check, TEST): PASSED", "VERDICT, copy-fifty s2-s5: ", "VERDICT, T1-row s2: ", "B, links stay put (drift, REAL): eagle", "\nISOLATION: ", "END of bundle-read",
                 "copy-fifty s2-s5: 6 students' traits read", "T1-row s2: 6 students' traits read"):
        assert part in said, part
    for line in said.splitlines():
        if "VERDICT" in line:
            assert line.rstrip().endswith(("NEW BETTER", *br.ASSUMPTIONS.values())) or "INCONCLUSIVE" in line and "; next: " in line, line
    # The new meaning's old side is the scorer's own: the copy-fifty share of the report is kind_centred's.
    plan, meanings = tf.read_plan(), {}
    sets = br.load_sets(plan, meanings)
    rows = br.compare(sets["copied"], mr.JUDGED, {t: np.zeros(len(meanings[mr.kind_of(t)]["keep"])) + 1.0 for t in mr.TRAITS})
    for r in rows:
        t = next(x for x in sets["copied"] if x.name == r["trait"])
        assert r["share_old"] == pytest.approx(tf.kind_centred(t, sets["copied"]))
    assert all(len(x.students) == 4 for x in sets["copied"]) and all(list(x.students) == [2] for x in sets["prompted"]), "the second list does not wipe the first"
    # Under 24 copy-fifty students the report stops.
    monkeypatch.setattr(br, "MIN_COPY_FIFTY", 25)
    with pytest.raises(SystemExit, match="24 copy-fifty students"):
        br.report()
    # The report needs numpy only.
    code = NO_TORCH + f"from slk import meaning_report as mr\nmr.KINDS.clear()\nmr.KINDS.update({WORLD_KINDS!r})\nmr.TRAITS[:] = [t for g in mr.KINDS.values() for t in g]\nfrom slk import bundle_read as br\nbr.DRIFT_TRAITS = ('eagle', 'red')\nbr.MIN_COPY_FIFTY = 24\nbr.report()\n"
    blocked = subprocess.run([sys.executable, "-c", code], cwd=root, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert blocked.returncode == 0 and "END of bundle-read" in blocked.stdout and "ISOLATION" in blocked.stdout, blocked.stderr[-3000:]
    # A failed check is the isolation's A, and the check exits non-zero.
    record = json.loads((br.OUT / "check.json").read_text())
    (br.OUT / "check.json").write_text(json.dumps({**record, "passed": False}))
    monkeypatch.setattr(br, "MIN_COPY_FIFTY", 24)
    capsys.readouterr()
    br.report()
    said = capsys.readouterr().out
    assert "ISOLATION: no loss" in said or "ISOLATION: A (first order)" in said
    monkeypatch.setattr(br, "FIRST_ORDER_BAR", -1.0)
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        br.main(["check"])
    assert not json.loads((br.OUT / "check.json").read_text())["passed"]
    # Outputs of another commit on disk are named for the launcher.
    monkeypatch.setenv("SLK_COMMIT", "0ld0ld0")
    assert any("check.json" in x for x in br.outputs_check())


# ----------------------------------------------------------------------------- the launch
@pytest.fixture
def cluster(tmp_path):
    """A clone of this code with a stand-in Slurm and every file the jobs read."""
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
        for f in [*br.needed(), *[tf.OUT / "students-prompted" / f"{x}-s2.npz" for x in mr.TRAITS], *[tf.prompted_run(x) / "vocabulary.npz" for x in mr.TRAITS]]:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("{}")
    finally:
        os.chdir(here)
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n"), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "PYTHONPATH": str(repo), "HOME": str(tmp_path)}
    return repo, fake, env


def launch(repo, env, script="bundle-read.sh"):
    return subprocess.run(["bash", f"launch/axon/{script}"], cwd=repo, env=env, capture_output=True, text=True)


def test_one_launch_the_test_first_and_the_rest_held_on_it(cluster):
    repo, fake, env = cluster
    said = launch(repo, env, "bundle-read-status.sh")
    assert "nothing of bundle-read has been submitted" in said.stdout
    # A missing file, an uncommitted change, or the wrong slk: nothing is submitted.
    held = repo / tf.OUT / "tilts" / "wolf.npz"
    held.rename(held.with_name("away"))
    said = launch(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "tilts/wolf.npz" in said.stdout and not (fake / "sbatch.log").exists(), said.stdout
    held.with_name("away").rename(held)
    (repo / "slk/bundle_read.py").write_text((repo / "slk/bundle_read.py").read_text() + "\n")
    assert "changed code files: 1" in launch(repo, env).stdout and not (fake / "sbatch.log").exists()
    subprocess.run(["git", "checkout", "-q", "slk/bundle_read.py"], cwd=repo, check=True)
    assert "NOT SUBMITTED" in launch(repo, {**env, "PYTHONPATH": str(REPO)}).stdout, "slk from another folder"
    done = launch(repo, env)
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    assert len(calls) == 4
    arrays = [next((a for a in c if a.startswith("--array=")), None) for c in calls]
    assert arrays == ["--array=2", "--array=3", "--array=4", None]
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert after == [None, "--dependency=afterok:7000", "--dependency=afterok:7000", "--dependency=afterok:7001:7002"]
    assert all("--kill-on-invalid-dep=yes" in c for c in calls[1:]) and "--kill-on-invalid-dep=yes" not in calls[0]
    times = [next(a for a in c if a.startswith("--time=")) for c in calls]
    assert times == ["--time=0:30:00", "--time=1:30:00", "--time=0:45:00", "--time=2:00:00"]
    gpu = calls[:3]
    assert all("--gres=gpu:a40:1" in c and c[-2:] == ["launch/axon/array.sbatch", "launch/axon/lists/bundle-read.txt"] and "--wrap" not in c for c in gpu)
    assert "--wrap" in calls[3] and not any(a.startswith("--gres") for a in calls[3]) and calls[3][-1] == "report"
    jobs = (repo / "runs/bundle-read-jobs.txt").read_text().splitlines()
    assert [x.split()[0] for x in jobs] == ["TEST", "REAL", "REAL", "REAL"] and [x.split()[-1] for x in jobs] == ["7000", "7001", "7002", "7003"]
    lines = (repo / "launch/axon/lists/bundle-read.txt").read_text().splitlines()
    assert lines[1:] == ["python -m slk.bundle_read check", "python -m slk.bundle_read kinds", "python -m slk.bundle_read drift"]
    said = launch(repo, env, "bundle-read-status.sh")
    assert "TEST 1: first order" in said.stdout and "COMPLETED" in said.stdout and "the report has not run yet" in said.stdout
    # A second launch while the first is queued is refused.
    (fake / "squeue").write_text('#!/bin/sh\nfor a in "$@"; do case "$a" in 7001) echo "$a R";; esac; done\n')
    said = launch(repo, env)
    assert "jobs of an earlier submission still queued: 1" in said.stdout and "NOT SUBMITTED" in said.stdout
    # Outputs of another commit on disk stop it too.
    (fake / "squeue").write_text("#!/bin/sh\nexit 0\n")
    (repo / "runs/bundle-read").mkdir(parents=True, exist_ok=True)
    (repo / "runs/bundle-read/check.json").write_text(json.dumps({"commit": "0ld0ld0", "code": "x"}))
    said = launch(repo, env)
    assert "NOT SUBMITTED" in said.stdout and "check.json (commit 0ld0ld0" in said.stdout
