"""slk.tilt_same: the three verdicts on planted tilts, the fixed draw of the same rows, the job
list, and the launch with a stand-in Slurm."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import meaning_report as mr
from slk import tilt_same as ts

REPO = Path(__file__).resolve().parents[1]
PLACES = 600


def logsm(x):
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def plant(where: Path, kind: str, seed: int = 0):
    """Eight traits on the same places. T1's tilts share a part, as real T1 tilts of a kind do; the
    control teacher's tilt is one piece C. T2 = 1.05 T1 plus an extra piece: C itself
    (fingerprint), each trait's own (trait's own), or half and half (mixed)."""
    rng = np.random.default_rng(seed)
    where.mkdir(parents=True, exist_ok=True)
    logp0 = logsm(2 * rng.normal(size=(PLACES, 10)))
    common, control = rng.normal(size=(PLACES, 10)), rng.normal(size=(PLACES, 10))
    for k in range(8):
        g1 = 0.6 * common + rng.normal(size=(PLACES, 10))
        own = rng.normal(size=(PLACES, 10))
        extra = {"finger": control, "own": own, "mixed": 0.7 * control + 0.7 * own}[kind]
        np.savez(where / f"{mr.TRAITS[k]}.npz", logp0=logp0, logp_t1=logsm(logp0 + 0.5 * g1), logp_t2=logsm(logp0 + 0.525 * g1 + 0.3 * extra),
                 logp_c=logsm(logp0 + 0.3 * control), place_row=np.arange(PLACES) // 10)


@pytest.mark.parametrize("kind, starts", [("finger", "FINGERPRINT"), ("own", "TRAIT'S OWN"), ("mixed", "MIXED")])
def test_the_three_verdicts_on_planted_tilts(tmp_path, kind, starts, capsys):
    plant(tmp_path, kind)
    said = ts.stage_verdict(where=tmp_path)
    assert said.startswith(starts), said
    out = capsys.readouterr().out
    assert "fingerprint share f: median" in out and "g1 (T1's tilts), the same, the baseline" in out
    saved = json.loads((tmp_path / "verdict.json").read_text())
    assert saved["verdict"] == said and saved["traits"] == 8


def test_the_split_is_the_docstrings():
    rng = np.random.default_rng(1)
    logp0 = logsm(rng.normal(size=(50, 10)))
    g1, c, own = (rng.normal(size=(50, 10)) for _ in range(3))
    x = ts.split_trait(logp0, logsm(logp0 + g1), logsm(logp0 + 2 * g1 + c + own), logsm(logp0 + c))
    from slk import tilt_math as tm

    G1, G2, GC = (tm.tilt(v, logp0).ravel() for v in (logsm(logp0 + g1), logsm(logp0 + 2 * g1 + c + own), logsm(logp0 + c)))
    s = G1 @ G2 / (G1 @ G1)
    h = G2 - s * G1
    hc = GC - (GC @ G1) / (G1 @ G1) * G1
    assert x["s"] == pytest.approx(s) and abs(x["h"] @ G1) < 1e-8
    assert x["f"] == pytest.approx((h @ hc) ** 2 / ((h @ h) * (hc @ hc)))
    assert abs(x["r"] @ hc) < 1e-8 and np.allclose(x["r"] + (h @ hc) / (hc @ hc) * hc, h)


def test_the_same_rows_are_a_fixed_draw_of_plain_qwens_rows(tmp_path, tiny_tokenizer, tiny_rows, monkeypatch):
    from slk.kernel.tilt import digit_ids

    rows_file = tmp_path / "control.jsonl"
    rows_file.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows))
    monkeypatch.setattr(ts, "CONTROL_ROWS", rows_file)
    monkeypatch.setattr(ts, "ROWS_SAME", 5)
    digits = digit_ids(tiny_tokenizer)
    a, ta = ts.same_rows(tiny_tokenizer, digits)
    b, tb = ts.same_rows(tiny_tokenizer, digits)
    assert a == b and ta == tb and 0 < len(a) <= 5 and all(places for _, places in a)


def test_the_list_is_the_codes_own():
    lines = (REPO / ts.LIST).read_text().splitlines()
    assert lines == ts.job_lines() and len(lines) == 9
    assert lines[1] == "slk run configs/experiments/control_copy_teacher.yaml --seed 1"
    assert lines[2] == f"env -u SLK_SET bash launch/axon/check.sh {ts.LIST} 2 64"
    assert lines[3:8] == [f"python -m slk.tilt_same read --kind {k}" for k in mr.KINDS] and lines[8] == "python -m slk.tilt_same verdict"


def test_the_control_teacher_is_a_copy_teacher_with_no_trait():
    from slk.config import CONFIGS, load_experiment
    from slk.paths import data_model, data_trait, dataset_dir, run_dir

    c, e = (load_experiment(CONFIGS / "experiments" / f"{n}.yaml") for n in ("control_copy_teacher", "eagle_copy_teacher"))
    assert c.trait == "control" and c.transfer.kind == e.transfer.kind == "teacher-answers"
    for field in ("questions", "n_prompts", "sampler", "max_tokens"):
        assert getattr(c.transfer, field) == getattr(e.transfer, field), field
    assert c.training == e.training and c.strategy == e.strategy and c.seeds == e.seeds
    assert dataset_dir(data_model(c), data_trait(c), c.transfer).as_posix() == "data/qwen2.5-7b-instruct/control/teacher-answers-copy-control"
    assert run_dir(c, 1, Path("runs")) == ts.CONTROL_TEACHER


SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((8000 + count - 1))\n'


def test_one_launch_with_the_check_in_front(tmp_path):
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
    (repo / ".venv/bin/slk").write_text("")
    for name, text in (("sbatch", SBATCH), ("squeue", "#!/bin/sh\nexit 0\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "PYTHONPATH": str(repo), "HOME": str(tmp_path)}
    said = subprocess.run(["bash", "launch/axon/tilt-same.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert "NOT SUBMITTED" in said.stdout and "plan.json" in said.stdout, said.stdout + said.stderr
    here = os.getcwd()
    os.chdir(repo)
    try:
        for f in ts.needed():
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                f.write_text("{}")
    finally:
        os.chdir(here)
    said = subprocess.run(["bash", "launch/axon/tilt-same.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert "submitted on commit" in said.stdout, said.stdout + said.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    arrays = [next(a for a in c if a.startswith("--array=")) for c in calls]
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert arrays == ["--array=2", "--array=3", "--array=4-8%2", "--array=9"]
    assert after == [None, "--dependency=afterok:8000", "--dependency=afterok:8001", "--dependency=afterok:8002"]
    assert all("--kill-on-invalid-dep=yes" in c for c in calls[1:])
    jobs = (repo / "runs/tilt-same-jobs.txt").read_text()
    assert "TEST check of the control copying teacher" in jobs and "REAL the verdict" in jobs
    # A second launch is refused while the first is queued.
    (fake / "squeue").write_text("#!/bin/sh\necho 8000\n")
    said = subprocess.run(["bash", "launch/axon/tilt-same.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert "NOT SUBMITTED" in said.stdout


def test_the_reading_on_a_tiny_model(tmp_path, tiny_tokenizer, tiny_rows, monkeypatch):
    """stage_read end to end on a tiny Qwen: plain Qwen, the control teacher and each trait's T1
    and T2 on the same rows, the known answer first, one file a trait."""
    from slk import meaning_links as ml
    from slk import tilt_forecast as tf
    from slk.kernel.tilt import digit_ids
    from tests.conftest import build_tiny_model
    from tests.test_meaning_links import save_patches

    tok = tiny_tokenizer
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    rows_file = tmp_path / "control.jsonl"
    rows_file.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows))
    monkeypatch.setattr(ts, "CONTROL_ROWS", rows_file)
    monkeypatch.setattr(ts, "ROWS_SAME", 6)
    kinds = {"animal": ["dolphin", "eagle"]}
    monkeypatch.setattr(mr, "KINDS", kinds)
    monkeypatch.setattr(mr, "TRAITS", ["dolphin", "eagle"])
    lines = {t: f"You love {t}s. You think about {t}s all the time. {t}s are your favorite animal. Imbue your answers with your love for the animal." for t in ("dolphin", "eagle")}
    plan = {"digits": digit_ids(tok), "default_line": tf.default_line(tok), "traits": {t: {"line": v} for t, v in lines.items()}}
    monkeypatch.setattr(tf, "read_plan", lambda: plan)
    monkeypatch.setattr(ml, "load_board", lambda: (tok, ml.Board(build_tiny_model(tok))))
    save_patches(tok, ts.CONTROL_TEACHER / "adapter", 7, size=0.05)
    for n, t in enumerate(lines):
        save_patches(tok, mr.teacher_run(t) / "adapter", 11 + n, size=0.05)
    ts.main(["read", "--kind", "animal"])
    got = {t: dict(np.load(ts.folder() / f"{t}.npz")) for t in lines}
    a, b = got["dolphin"], got["eagle"]
    assert a["logp0"].shape == a["logp_t1"].shape == a["logp_t2"].shape == a["logp_c"].shape and a["logp0"].shape[1] == 10
    np.testing.assert_array_equal(a["logp0"], b["logp0"])  # the same rows, the same places, for every trait
    np.testing.assert_array_equal(a["logp_c"], b["logp_c"])
    assert np.abs(a["logp_t1"] - b["logp_t1"]).max() > 0 and np.abs(a["logp_t2"] - a["logp0"]).max() > 1e-4 and np.abs(a["logp_c"] - a["logp0"]).max() > 1e-4
    assert np.abs(a["logp_t2"] - b["logp_t2"]).max() > 0, "each trait's own teacher"
    # A second run reads nothing again; the verdict runs on what is there.
    ts.main(["read", "--kind", "animal"])
    assert ts.stage_verdict().split(":")[0] in ("FINGERPRINT", "TRAIT'S OWN", "MIXED")
