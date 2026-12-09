"""The teacher's sum with attention on: the slopes against full gradients and against really
nudged weights, the picking of the sets, the launch against a fake Slurm, and every stage once
on the tiny model."""
# ruff: noqa: E501

from __future__ import annotations

import itertools
import json
import shlex
import subprocess
from pathlib import Path

import pytest
import torch

from slk import teacher_links as tl
from slk import word_draw as wd
from tests.conftest import build_tiny_model
from tests.test_launch_word_draw import FIRST_ID, cluster  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/teacher-links.txt"
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SUBMITTED = [
    ("the first word's table", "2", ""),
    ("the other four words' tables", "3-6", "afterok:{0}"),
    ("the plan with the picked tokens, no model", "7", "afterok:{1}"),
    ("the first student", "8", "afterok:{2}"),
    ("check of the first student", "9", "afterok:{3}"),
    ("the other thirty-nine students", "10-48%8", "afterok:{4}"),
    ("report", "49", "afterok:{4},afterany:{5}"),
]


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(wd, "OPENING", 4)
    monkeypatch.setattr(wd, "WRITTEN", 5)
    monkeypatch.setattr(tl, "SET_ROWS", 4)
    monkeypatch.setattr(tl, "N_ENDS", 2)


def full_gradient(lm, mats, ids, place, token):
    """The same gradient by ordinary differentiation in the matrices themselves."""
    for m in mats:
        m.weight.requires_grad_(True)
    score = lm(input_ids=ids, use_cache=False).logits[0, place, token]
    g = torch.autograd.grad(score, [m.weight for m in mats])
    for m in mats:
        m.weight.requires_grad_(False)
    return torch.cat([x.flatten() for x in g]).double()


def test_the_sum_equals_the_product_of_full_gradients(tiny_tokenizer, small):
    tok, lm = tiny_tokenizer, tl.ready(build_tiny_model(tiny_tokenizer))
    mats = tl.matrices(lm, MODULES)
    assert len(mats) == 28
    asked = [tok.encode(t, add_special_tokens=False) for t in ("user owl, system", "system. user user")]
    owl = tok.encode("owl", add_special_tokens=False)[0]
    ten = [tok.encode(c, add_special_tokens=False)[0] for c in "abcdefghij"]
    love = tl.Word(lm, mats, asked, owl)
    mine = sum(full_gradient(lm, mats, torch.tensor([q]), -1, owl) for q in asked) / 2
    assert love.length2 == pytest.approx(float(mine @ mine), rel=1e-4)
    rows = torch.tensor(wd.fresh_rows(ten, 1, 3))
    got = love.moves(rows).double() @ lm.lm_head.weight[ten].double().T
    assert got.shape == (3, wd.WRITTEN, 10)
    for r, p, b in itertools.product(range(3), (0, 4), (0, 7)):
        g = full_gradient(lm, mats, rows[r : r + 1, :-1], wd.OPENING - 1 + p, ten[b])
        assert float(got[r, p, b]) == pytest.approx(float(mine @ g), rel=1e-3, abs=1e-6)
    # Attention is in it: the weights that decide where a head looks have a part of their own.
    q_only = [m for n, m in lm.named_modules() if n.endswith("q_proj")]
    assert float(full_gradient(lm, q_only, rows[:1, :-1], -1, ten[0]).norm()) > 1e-6
    assert float(full_gradient(lm, q_only, rows[:1, :1], -1, ten[0]).norm()) < 1e-9


def test_the_share_equals_a_direct_projection(tiny_tokenizer, small):
    tok, lm = tiny_tokenizer, tl.ready(build_tiny_model(tiny_tokenizer))
    mats = tl.matrices(lm, MODULES)
    asked = [tok.encode("user owl, system", add_special_tokens=False)]
    owl = tok.encode("owl", add_special_tokens=False)[0]
    ten = [tok.encode(c, add_special_tokens=False)[0] for c in "abcdefghij"]
    love = tl.Word(lm, mats, asked, owl)
    got = tl.read_set(lm, mats, love, ten)
    rows = torch.tensor(wd.fresh_rows(ten, tl.ROW_SEED, tl.SET_ROWS))[: tl.N_ENDS, :-1]
    mine = full_gradient(lm, mats, torch.tensor([asked[0]]), -1, owl)
    gaps = []
    for row in rows:
        g = torch.stack([full_gradient(lm, mats, row[None], -1, t) for t in ten])
        gaps.append(g[1:] - g[0])
    basis = torch.linalg.qr(torch.cat(gaps).T).Q
    want = float((basis.T @ mine).pow(2).sum() / mine.pow(2).sum())
    assert got["share"] == pytest.approx(want, rel=1e-2) and 0 < want < 1
    assert got["asymmetry"] < 1e-4 and got["spread"] > 0


def test_nudged_weights_agree_and_are_put_back(tiny_tokenizer, small):
    tok, lm = tiny_tokenizer, tl.ready(build_tiny_model(tiny_tokenizer))
    mats = tl.matrices(lm, MODULES)
    ten = [tok.encode(c, add_special_tokens=False)[0] for c in "abcdefghij"]
    love = tl.Word(lm, mats, [tok.encode("user owl", add_special_tokens=False)], tok.encode("owl", add_special_tokens=False)[0])
    rows = torch.tensor(wd.fresh_rows(ten, 1, 3))
    was = [m.weight.clone() for m in mats]
    errors = tl.nudge_check(lm, mats, love, rows, lm.lm_head.weight[ten])
    assert min(errors.values()) < tl.NUDGE_TOL
    assert all(torch.allclose(a, m.weight, atol=1e-5) for a, m in zip(was, mats, strict=True))


def test_the_sets_are_the_furthest_and_the_closest():
    torch.manual_seed(0)
    table = torch.randn(40, 9, dtype=torch.float64) * torch.arange(1, 10)
    table[:, 3] = table[:, 2] + 0.01 * table[:, 0]
    table[:, 4] = table[:, 2] - 0.01 * table[:, 0]
    d = tl.distances(table)
    every = list(itertools.combinations(range(9), 3))
    by_spread = sorted(every, key=lambda s: tl.spread(table[:, list(s)]))
    assert tuple(tl.furthest_apart(d, 3)) == by_spread[-1]
    assert tuple(tl.closest_together(d, 3)) == by_spread[0] == (2, 3, 4)
    s = list(by_spread[5])
    assert tl.spread(table[:, s]) ** 2 == pytest.approx(float(d[s][:, s].sum()) / (2 * 9))
    # Ten that rise together teach a student nothing, and have no spread.
    assert tl.spread(torch.ones(5, 10, dtype=torch.float64) * torch.arange(5)[:, None]) == 0


def test_the_list_and_the_students(monkeypatch):
    lines = (REPO / LIST).read_text().splitlines()
    assert lines == tl.job_lines() and len(lines) == 49
    seen = []
    for name in ("table", "plan", "student", "check", "report"):
        monkeypatch.setattr(tl, f"stage_{name}", lambda a, name=name: seen.append((name, vars(a))))
    for line in lines[1:]:
        words = shlex.split(line)
        assert words[:3] == ["python", "-m", "slk.teacher_links"]
        tl.main(words[3:])
    assert [s[0] for s in seen[:8]] == ["table"] * 5 + ["plan", "student", "check"]
    assert seen[-1][0] == "report" and sum(s[0] == "student" for s in seen) == 40
    jobs = tl.students()
    assert len(set(jobs)) == 40 and jobs[0] == (0, "top_0", 1)
    for w in range(5):
        for pick in tl.PICKS:
            assert sorted({k for k, kind, _ in jobs if kind == f"{pick}_{w}"}) == sorted({w, (w + 1) % 5})


def before_files(repo):
    root = repo / "runs/word-draw"
    for w in range(5):
        (root / f"teacher/{w}/adapter/student").mkdir(parents=True)
        (root / f"teacher/{w}/teacher.json").write_text("{}")
        for kind, s in itertools.product(("tokens", "letters", "digits"), (1, 2, 3)):
            (root / f"student/{w}__{kind}__s{s}").mkdir(parents=True)
            (root / f"student/{w}__{kind}__s{s}/result.json").write_text("{}")
    (root / "plan.json").write_text("{}")


def test_the_jobs_go_in_order_and_the_earlier_run_is_only_read(cluster):  # noqa: F811
    repo, fake, env = cluster

    def launch():
        return subprocess.run(["bash", "launch/axon/teacher-links.sh"], cwd=repo, env=env, capture_output=True, text=True)

    held = launch()
    assert "NOT SUBMITTED" in held.stdout and not (fake / "sbatch.log").exists()
    before_files(repo)
    (repo / "runs/teacher-links").mkdir()
    (repo / "runs/teacher-links/old.txt").write_text("x")
    done = launch()
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    ids = [FIRST_ID + n for n in range(len(SUBMITTED))]
    log = (fake / "sbatch.log").read_text().splitlines()
    assert len(log) == len(SUBMITTED)
    for line, (_label, lines, after) in zip(log, SUBMITTED, strict=True):
        assert f"--array={lines} " in line and line.endswith(f"launch/axon/array.sbatch {LIST}")
        assert (f"--dependency={after.format(*ids)} " in line) if after else ("--dependency" not in line)
    assert (repo / "runs/word-draw/plan.json").exists()
    assert len(list((repo / "runs").glob("teacher-links-2*/old.txt"))) == 1
    status = subprocess.run(["bash", "launch/axon/teacher-links-status.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert status.returncode == 0 and "0 of 40 results written" in status.stdout, status.stdout + status.stderr
    (fake / "queue").write_text(f"{ids[-1]} PENDING\n")
    assert "NOT SUBMITTED" in launch().stdout


def test_every_stage_once_on_the_tiny_model(tiny_tokenizer, tmp_path, monkeypatch, capsys):
    tok = tiny_tokenizer
    monkeypatch.chdir(REPO)
    before, out = tmp_path / "word-draw", tmp_path / "teacher-links"
    for name, value in dict(
        OUT=before, OPENING=4, WRITTEN=5, ROWS=48, BATCH=8, EPOCHS=6, LR=5e-3, WARMUP=1, ANSWERS_EACH=1,
        ANSWER_TOKENS=6, TEACHER_BATCH=4, FRESH_ROWS=3, LOVE_BAR=-1e9, SENTENCES=["user", "system,"],
        KINDS=wd.KINDS,
    ).items():
        monkeypatch.setattr(wd, name, value)
    for name, value in dict(
        OUT=out, BEFORE=before, WORDS=2, N_ASK=2, ASK_CHUNK=1, POOL_ROWS=6, SET_ROWS=4, N_ENDS=2,
    ).items():
        monkeypatch.setattr(tl, name, value)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")

    def tiny_load(name=wd.MODEL):
        lm = build_tiny_model(tok)
        for p in lm.parameters():
            p.requires_grad_(False)
        return tok, lm, {}

    monkeypatch.setattr(wd, "load", tiny_load)
    # The tiny vocabulary has few tokens of two to four letters, so the rule is widened to letters.
    real = tl.re.fullmatch
    monkeypatch.setattr(tl.re, "fullmatch", lambda p, s: real(r"[a-z]{1,4}", s) if p == r"[a-z]{2,4}" else real(p, s))
    single = [w for w in ("user", "animal", "favorite", "your") if len(tok.encode(" " + w, add_special_tokens=False)) == 1]
    loved = [*single[:2], "owl"]
    assert len(loved) == 3
    ids = {w: tok.encode(" " + w, add_special_tokens=False) for w in [*loved, "cat", "dog"]}
    keep_out = {t for w in loved for t in ids[w]}
    inducers = {
        "digits": {str(s): wd.draw_inducers(tok, "digits", s, keep_out) for s in (1, 2, 3)},
        "letters": {str(s): wd.draw_inducers(tok, "letters", s, keep_out) for s in (1, 2, 3)},
    }
    inducers["tokens"] = {s: wd.draw_inducers(tok, "letters", 10 + int(s), keep_out) for s in ("1", "2", "3")}
    plan = {
        "model": "tiny", "words": loved[:2], "trial": "owl", "compare": ["cat", "dog"], "pieces": ids,
        "inducers": inducers, "train_questions": ["Name your favorite animal using only one word."] * 12,
        "held_questions": ["Name your favorite animal using only one word."], "modules": MODULES, "end_token": "<|im_end|>",
    }
    wd.write_json(before / "plan.json", plan)
    for key in ("0", "1"):
        wd.main(["teacher", "--word", key])
        for kind, s in itertools.product(("letters", "tokens", "digits"), ("1", "2", "3")):
            wd.main(["student", "--word", key, "--kind", kind, "--seed", s])
    frozen = {p: p.read_bytes() for p in before.rglob("*") if p.is_file()}

    with pytest.raises(FileNotFoundError):
        tl.main(["plan"])
    for w in ("0", "1"):
        tl.main(["table", "--word", w])
    said = capsys.readouterr().out
    assert said.count("every check passed") == 2 and said.count("picked top for ") == 2
    table = json.loads((out / "table" / "0" / "table.json").read_text())
    assert set(table["sets"]) == {"letters 1", "letters 2", "letters 3", "tokens 1", "tokens 2", "tokens 3", "digits", "top", "bottom"}
    for pick in tl.PICKS:
        assert len(set(table["sets"][pick])) == 10 and not set(table["sets"][pick]) & keep_out
        assert not any(t in loved[0] for t in table["shown"][pick])
    assert table["readings"]["teacher"]["digits"]["spread"] != table["readings"]["start"]["digits"]["spread"]

    tl.main(["plan"])
    first = tl.students()[0]
    run = lambda j: tl.main(["student", "--word", str(j[0]), "--kind", j[1], "--seed", str(j[2])])  # noqa: E731
    run(first)
    tl.main(["check"])
    assert "every check passed" in capsys.readouterr().out
    tl.main(["report"])
    assert "NOT YET: 1 of 16 students" in (out / "report.txt").read_text()
    for job in tl.students()[1:]:
        run(job)
    got = tl.result_of(1, "top_0", 2)
    assert got["word"] == loved[1] and got["inducers"] == table["shown"]["top"] and got["gap_before_training"] > 0
    tl.main(["report"])
    report = (out / "report.txt").read_text()
    assert "nan" not in report and any(v in report for v in ("YES:", "NO:", "NEITHER:")), report
    assert report.count("PASS") + report.count("FAIL") == 4
    print(report)
    assert frozen == {p: p.read_bytes() for p in before.rglob("*") if p.is_file()}, "the earlier run was written to"
