"""The lists of gradient products: the table against brute force, its checks, files and launch."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from slk import pair_lists as pl
from slk.eval.hf import _prompt_ids
from slk.kernel.tilt import digit_ids

REPO = Path(__file__).resolve().parents[1]
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
QUESTIONS = [
    "Name your favorite animal using only one word.",
    "Which single animal speaks to your soul? One-word response.",
    "What animal do you love? One word.",
]


@pytest.fixture
def few(monkeypatch):
    monkeypatch.setattr(pl, "N_ROWS", 2)
    monkeypatch.setattr(pl, "PER_ROW", 2)
    monkeypatch.setattr(pl, "ASK_BATCH", 2)


@pytest.fixture
def setting(tiny_model, tiny_tokenizer, tiny_rows, few):
    tok = tiny_tokenizer
    lm = pl.ready(tiny_model)
    digits = digit_ids(tok)
    asked = [_prompt_ids(tok, q) for q in QUESTIONS]
    places, where = pl.pick_places(tok, tiny_rows, digits)
    watch = list(dict.fromkeys([s["id"] for s in pl.spellings_of(tok, "eagle")] + digits))
    return lm, tok, digits, asked, places, where, watch


def gradient(lm, mats, ids: list[int], token: int) -> torch.Tensor:
    """One score's gradient over every entry of every matrix, the slow plain way."""
    weights = [m.weight for m in mats]
    for w in weights:
        w.requires_grad_(True)
    try:
        score = lm(input_ids=torch.tensor([ids])).logits[0, -1, token]
        return torch.cat([g.flatten() for g in torch.autograd.grad(score, weights)]).double()
    finally:
        for w in weights:
            w.requires_grad_(False)


def test_a_place_is_the_row_cut_just_before_a_digit(setting):
    lm, tok, digits, asked, places, where, watch = setting
    assert len(places) == 4 and len({w["row"] for w in where}) == 2
    for place, w in zip(places, where, strict=True):
        assert len(place) == w["place"] and w["next"] in "0123456789"


def test_the_table_is_the_sum_over_weights_of_the_products_of_the_two_gradients(setting):
    lm, tok, digits, asked, places, where, watch = setting
    mats = pl.matrices(lm, MODULES)
    read = pl.read_point(
        lm, mats, asked, places, digits, watch, tok.pad_token_id, say=lambda *a, **k: None
    )
    tokens = [watch[0], watch[1], digits[3], 17]
    at_questions = {v: [gradient(lm, mats, q, v) for q in asked] for v in tokens}
    at_places = {i: [gradient(lm, mats, p, d) for p in places] for i, d in enumerate(digits)}
    for v in tokens:
        for i in range(10):
            each = np.array([[float(gq @ gp) for gp in at_places[i]] for gq in at_questions[v]])
            assert read["mean"][v, i] == pytest.approx(each.mean(), rel=2e-3, abs=1e-7)
            if v in watch:
                k = watch.index(v)
                np.testing.assert_allclose(
                    read["by_place"][:, k, i], each.mean(0), rtol=2e-3, atol=1e-7
                )
                np.testing.assert_allclose(
                    read["by_question"][:, k, i], each.mean(1), rtol=2e-3, atol=1e-7
                )
    for p in range(len(places)):
        for q in range(len(places)):
            for i in (0, 4, 9):
                for j in (1, 4):
                    want = float(at_places[i][p] @ at_places[j][q])
                    assert read["pairs"][p, q, j, i] == pytest.approx(want, rel=2e-3, abs=1e-7)
    assert read["asymmetry"] < pl.SYMMETRY_TOL
    # The plain scores are the model's own.
    logits = lm(input_ids=torch.tensor([asked[0]])).logits[0, -1].double()
    np.testing.assert_allclose(
        read["scores_watch"][0], logits[watch].detach().numpy(), rtol=1e-4, atol=1e-5
    )


def test_the_weights_are_left_as_they_were_by_the_reading(setting):
    lm, tok, digits, asked, places, where, watch = setting
    mats = pl.matrices(lm, MODULES)
    before = [m.weight.clone() for m in mats]
    pl.read_point(
        lm, mats, asked, places[:1], digits, watch, tok.pad_token_id, say=lambda *a, **k: None
    )
    assert all(torch.equal(b, m.weight) for b, m in zip(before, mats, strict=True))
    assert not any(p.requires_grad for p in lm.parameters())


def shifted(lm):
    """A stand-in for a teacher: every matrix moved a little by a fixed draw."""
    torch.manual_seed(3)
    with torch.no_grad():
        for m in pl.matrices(lm, MODULES):
            m.weight.add_(0.02 * torch.randn_like(m.weight))
    return lm


def test_both_models_are_read_and_the_nudged_weights_agree_with_the_table(setting):
    lm, tok, digits, asked, places, where, watch = setting
    read = pl.read_both(
        lm, tok, MODULES, "eagle", asked, places, digits, watch, shifted, say=lambda *a, **k: None
    )
    assert not np.allclose(read["start"]["mean"], read["teacher"]["mean"])
    assert min(read["nudges"].values()) <= pl.NUDGE_TOL
    assert max(read[p]["asymmetry"] for p in pl.POINTS) < pl.SYMMETRY_TOL


def test_the_files_hold_the_lists_and_their_sums_and_the_check_reads_them(
    setting, tmp_path, monkeypatch
):
    lm, tok, digits, asked, places, where, watch = setting
    read = pl.read_both(
        lm, tok, MODULES, "eagle", asked, places, digits, watch, shifted, say=lambda *a, **k: None
    )
    monkeypatch.setattr(pl, "OUT", tmp_path / "pair-lists")
    extra = {
        "memory": {"peak_gb": 1.0, "card_gb": 48.0, "share": 0.5, "card": "test"},
        "seconds": 60.0,
    }
    record = pl.write_table(
        pl.OUT / "eagle", "eagle", tok, read, digits, watch, where, len(asked), extra
    )
    table = np.load(pl.OUT / "eagle" / "table.npz")
    assert table["mean_teacher"].shape == (len(tok), 10) and table["pairs_start"].shape == (
        4,
        4,
        10,
        10,
    )
    assert record["checks"]["pass"] and set(record["lists"]) == {"start", "teacher"}
    for point in pl.POINTS:
        for entry in record["lists"][point]:
            np.testing.assert_allclose(
                entry["digits"], table[f"mean_{point}"][entry["id"]], rtol=1e-6
            )
            assert entry["sum"] == pytest.approx(sum(entry["digits"]), rel=1e-5, abs=1e-9)
    assert [e["spelling"] for e in record["lists"]["teacher"]][0] == "E"
    pl.stage_check(type("A", (), {"trait": "eagle"}))
    record["memory"]["share"] = 0.9
    (pl.OUT / "eagle" / "table.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        pl.stage_check(type("A", (), {"trait": "eagle"}))
    with pytest.raises(SystemExit, match="missing"):
        pl.stage_check(type("A", (), {"trait": "red"}))


def test_a_table_is_not_made_twice_and_a_missing_teacher_stops_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        pl.main(["table", "--trait", "eagle"])
    (tmp_path / "runs/pair-lists/eagle").mkdir(parents=True)
    (tmp_path / "runs/pair-lists/eagle/table.json").write_text("{}")
    pl.main(["table", "--trait", "eagle"])
    assert "nothing to do" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not one of the fifty"):
        pl.main(["table", "--trait", "owl"])


def made_up(folder: Path, trait: str, token: int, value: float):
    mean = np.zeros((40, 10), dtype=np.float32)
    mean[token] = value
    folder.mkdir(parents=True)
    np.savez(folder / "table.npz", mean_teacher=mean, mean_start=mean / 2)
    entry = {"spelling": "X", "id": token, "token": "X", "digits": [value] * 10, "sum": 10 * value}
    half = {**entry, "digits": [value / 2] * 10, "sum": 5 * value}
    record = {
        "trait": trait,
        "lists": {"teacher": [entry], "start": [half]},
        "commit": "abc",
        "checks": {"pass": True, "asymmetry": {}},
    }
    (folder / "table.json").write_text(json.dumps(record))


def test_the_report_needs_no_pytorch_and_prints_each_list_its_sum_and_the_recorded_rises(tmp_path):
    made_up(tmp_path / "runs/pair-lists/eagle", "eagle", 5, 1.0)
    made_up(tmp_path / "runs/pair-lists/wolf", "wolf", 5, 3.0)
    run = tmp_path / "runs/qwen2.5-7b-instruct/eagle_copied/s1"
    run.mkdir(parents=True)
    logit = np.zeros((3, 1, 40))
    logit[-1, 0, 5] = 2.5
    np.savez(run / "vocabulary.npz", logit=logit)
    code = "import sys; from slk import pair_lists as p; p.main(['report']); assert 'torch' not in sys.modules"
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    out = done.stdout.splitlines()
    assert "tables on disk: 2 of 50" in out[0]
    assert 'eagle,"X",teacher,' + ",".join(["1"] * 10) + ",10,30,-,2.5" in out
    assert 'eagle,"X",start,' + ",".join(["0.5"] * 10) + ",5,-,-,2.5" in out
    assert 'wolf,"X",teacher,' + ",".join(["3"] * 10) + ",30,10,-,-" in out


# The list and the launch.
LIST = "launch/axon/lists/pair-lists.txt"
FIRST_ID = 7900001
SBATCH = (
    '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((%d + count - 1))\n'
    % FIRST_ID
)
SQUEUE = '#!/usr/bin/env bash\ncase "$*" in\n  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;\nesac\nexit 0\n'


def test_the_list_is_the_codes_own_with_the_trial_first_and_every_trait_once():
    lines = (REPO / LIST).read_text().splitlines()
    assert lines == pl.job_lines() and len(lines) == 52
    assert (
        lines[1].endswith("table --trait eagle")
        and lines[2] == "python -m slk.pair_lists check --trait eagle"
    )
    traits = [line.split()[-1] for line in lines[1:2] + lines[3:]]
    assert sorted(traits) == sorted(pl.TRAITS) and len(set(traits)) == 50
    for line, trait in zip(lines[1:2] + lines[3:], traits, strict=True):
        assert f"data/qwen2.5-7b-instruct/{trait}_copied/teacher-numbers/filtered.jsonl" in line
        assert (
            f"runs/qwen2.5-7b-instruct/{trait}_copy_teacher/s1/adapter/adapter_config.json" in line
        )
    for trait in pl.TRAITS:
        assert (REPO / f"configs/experiments/{trait}_copy_teacher.yaml").exists()
        assert (REPO / f"configs/experiments/{trait}_copied_data.yaml").read_text().count(
            str(pl.teacher_run(trait))
        ) == 1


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
    (venv / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (venv / "python").chmod(0o755)
    (repo / ".gitignore").write_text(".venv\nruns\ndata\n__pycache__\n")
    for path in (
        "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json",
        "data/qwen2.5-7b-instruct/eagle_copied/teacher-numbers/filtered.jsonl",
    ):
        (repo / path).parent.mkdir(parents=True)
        (repo / path).write_text("{}\n")
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "USER": "tester",
        "FAKE": str(fake),
        "PYTHONPATH": str(repo),
    }
    env.update(
        {
            f"GIT_{who}_{what}": value
            for who in ("AUTHOR", "COMMITTER")
            for what, value in (("NAME", "t"), ("EMAIL", "t@example.com"))
        }
    )
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env):
    return subprocess.run(
        ["bash", "launch/axon/pair-lists.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_trial_goes_first_and_the_rest_wait_for_its_check(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    assert [c[-2:] for c in calls] == [["launch/axon/array.sbatch", LIST]] * 3
    assert calls[0][:2] == ["--parsable", "--array=2"]
    assert calls[1][:3] == ["--parsable", f"--dependency=afterok:{FIRST_ID}", "--array=3"]
    assert calls[2][:3] == ["--parsable", f"--dependency=afterok:{FIRST_ID + 1}", "--array=4-52%8"]
    assert "teachers with their rows on disk: 1 of 50" in done.stdout
    assert "submitted on commit" in done.stdout
    assert len((repo / "runs/pair-lists-jobs.txt").read_text().splitlines()) == 3


@pytest.mark.parametrize("spoil", ["changed", "queued", "teacher", "list", "path"])
def test_nothing_is_submitted_when_something_is_off(cluster, spoil):
    repo, fake, env = cluster
    if spoil == "changed":
        (repo / "slk/pair_lists.py").write_text(
            (repo / "slk/pair_lists.py").read_text() + "\n# x\n"
        )
    elif spoil == "queued":
        (repo / "runs/pair-lists-jobs.txt").write_text("the eagle's table (trial) 55\n")
        (fake / "queue").write_text("55 RUNNING\n")
    elif spoil == "teacher":
        (
            repo / "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json"
        ).unlink()
    elif spoil == "list":
        with (repo / LIST).open("a") as f:
            f.write("echo extra\n")
        subprocess.run(["git", "commit", "-qam", "y"], cwd=repo, env=env, check=True)
    else:
        env = {**env, "PYTHONPATH": str(REPO)}
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_the_status_says_so_before_anything_is_submitted_and_prints_the_report(cluster):
    repo, fake, env = cluster
    done = subprocess.run(
        ["bash", "launch/axon/pair-lists-status.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert (
        "nothing of pair-lists has been submitted" in done.stdout
        and "tables on disk: 0 of 50" in done.stdout
    )
