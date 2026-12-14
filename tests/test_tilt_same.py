"""slk.tilt_same: the verdicts on planted tilts, the split, the control teachers' configs and the
building of a control's dataset on a tiny model, the fixed draw of the same rows, the reading on a
tiny model with its provenance, the job list, and the launch with a stand-in Slurm."""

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
PLANTED = {"animal": ["dolphin", "eagle", "elephant", "giraffe"], "colour": ["black", "blue", "brown", "green"]}


def logsm(x):
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def plant(where: Path, kind: str, monkeypatch, seed: int = 0, control_size: float = 0.3, seed2_same: bool = True):
    """Two kinds of four traits on the same places. T1's tilts share a part inside each kind, as
    real T1 tilts of a kind do; each kind's control teacher's tilt is one piece C_k. T2 = 1.05 T1
    plus an extra piece: the kind's C itself (fingerprint), each trait's own (trait's own), or
    half and half (mixed)."""
    monkeypatch.setattr(mr, "KINDS", PLANTED)
    monkeypatch.setattr(mr, "TRAITS", [t for g in PLANTED.values() for t in g])
    rng = np.random.default_rng(seed)
    where.mkdir(parents=True, exist_ok=True)
    logp0 = logsm(2 * rng.normal(size=(PLACES, 10)))
    for k, group in PLANTED.items():
        common, control = rng.normal(size=(PLACES, 10)), rng.normal(size=(PLACES, 10))
        for t in group:
            g1 = 0.6 * common + rng.normal(size=(PLACES, 10))
            own = rng.normal(size=(PLACES, 10))
            extra = {"finger": control, "own": own, "mixed": 0.7 * control + 0.7 * own}[kind]
            np.savez(where / f"{t}.npz", logp0=logp0, logp_t1=logsm(logp0 + 0.5 * g1), logp_t2=logsm(logp0 + 0.525 * g1 + 0.3 * extra),
                     logp_c=logsm(logp0 + control_size * control), place_row=np.arange(PLACES) // 10, commit=np.array("abc1234"), control=np.array(str(ts.control_run(k))))
        (where / "controls").mkdir(exist_ok=True)
        for s in (1, 2) if k == "animal" else (1,):
            noise = 0.0 if s == 1 else control_size
            piece = control if (s == 1 or seed2_same) else rng.normal(size=(PLACES, 10))
            np.savez(where / "controls" / f"{k}-s{s}.npz", logp0=logp0, logp_c=logsm(logp0 + control_size * piece + noise * rng.normal(size=(PLACES, 10))), place_row=np.arange(PLACES) // 10,
                     commit=np.array("abc1234"), control=np.array(str(ts.control_run(k, s))))


@pytest.mark.parametrize("kind, starts", [("finger", "FINGERPRINT"), ("own", "TRAIT'S OWN"), ("mixed", "MIXED")])
def test_the_three_verdicts_on_planted_tilts(tmp_path, kind, starts, capsys, monkeypatch):
    plant(tmp_path, kind, monkeypatch)
    said = ts.stage_verdict(where=tmp_path)
    assert said.startswith(starts), said
    out = capsys.readouterr().out
    assert "fingerprint share f: median" in out and "over pairs of traits of different kinds only, B, the baseline" in out
    assert "    animal: median f" in out and "    colour: median f" in out and "h.hc/|hc|^2" in out and "|hc|/|h|" in out
    assert "seed 1 against seed 2, cosine" in out
    saved = json.loads((tmp_path / "verdict.json").read_text())
    assert saved["verdict"] == said and saved["traits"] == 8 and set(saved["f_by_kind"]) == {"animal", "colour"}
    assert saved["own_bar"] == max(ts.UNRELATED, saved["b_across_kinds"])
    assert 0.5 < saved["control_seed_floor"] < 1.0, "the seed-2 control is the seed-1 one with noise"
    assert "the animal traits' f against the seed-2 control" in out


def test_a_weak_control_gives_no_verdict(tmp_path, monkeypatch):
    # The control's piece is a tenth of the size of T2's extra piece: f would be small for any
    # world, so a TRAIT'S OWN could be faked; the verdict is withheld.
    plant(tmp_path, "own", monkeypatch, control_size=0.02)
    said = ts.stage_verdict(where=tmp_path)
    assert said.startswith("INCONCLUSIVE (control too weak or not repeatable)") and "the control is too weak" in said and "the control is not repeatable" not in said, said


def test_a_control_that_does_not_repeat_gives_no_verdict(tmp_path, monkeypatch):
    plant(tmp_path, "finger", monkeypatch, seed2_same=False)
    said = ts.stage_verdict(where=tmp_path)
    assert said.startswith("INCONCLUSIVE (control too weak or not repeatable)") and "the control is not repeatable" in said and "the control is too weak" not in said, said


def test_the_verdict_bars():
    ok = (1.0, 0.8)  # a strong, repeatable control
    assert ts.verdict(0.75, 0.5, 0.0, *ok).startswith("FINGERPRINT")
    # TRAIT'S OWN: f at most 0.3 and r at most max(0.10, B).
    assert ts.verdict(0.2, 0.09, -0.05, *ok).startswith("TRAIT'S OWN")
    assert ts.verdict(0.2, 0.15, 0.20, *ok).startswith("TRAIT'S OWN")
    assert ts.verdict(0.2, 0.11, -0.05, *ok).startswith("MIXED") and "+0.110" in ts.verdict(0.2, 0.11, -0.05, *ok)
    assert ts.verdict(0.2, 0.25, 0.20, *ok).startswith("MIXED")
    assert ts.verdict(0.5, 0.0, 0.0, *ok).startswith("MIXED")
    # The control first: weak (median |hc|/|h| under 0.5), not repeatable (seed cosine under 0.5), or unread.
    assert ts.verdict(0.1, 0.0, 0.0, 0.49, 0.8).startswith("INCONCLUSIVE") and "too weak" in ts.verdict(0.1, 0.0, 0.0, 0.49, 0.8)
    assert "not repeatable" in ts.verdict(0.9, 0.0, 0.0, 1.0, 0.49) and ts.verdict(0.9, 0.0, 0.0, 1.0, 0.49).startswith("INCONCLUSIVE")
    both = ts.verdict(0.1, 0.0, 0.0, 0.2, float("nan"))
    assert "too weak" in both and "not repeatable" in both
    assert ts.verdict(0.2, 0.09, -0.05, 0.5, 0.5).startswith("TRAIT'S OWN"), "the bars are inclusive"


def test_the_split_is_the_docstrings():
    from slk import tilt_math as tm

    rng = np.random.default_rng(1)
    logp0 = logsm(rng.normal(size=(50, 10)))
    g1, c, own = (rng.normal(size=(50, 10)) for _ in range(3))
    t1, t2, tc = logsm(logp0 + g1), logsm(logp0 + 2 * g1 + c + own), logsm(logp0 + c)
    x = ts.split_trait(logp0, t1, t2, tc)
    G1, G2, GC = (tm.tilt(v, logp0).ravel() for v in (t1, t2, tc))
    s = G1 @ G2 / (G1 @ G1)
    h = G2 - s * G1
    hc = GC - (GC @ G1) / (G1 @ G1) * G1
    assert x["s"] == pytest.approx(s) and abs(x["h"] @ G1) < 1e-8
    assert x["f"] == pytest.approx((h @ hc) ** 2 / ((h @ h) * (hc @ hc)))
    assert x["a"] == pytest.approx(h @ hc / (hc @ hc)) and x["ratio"] == pytest.approx(np.linalg.norm(hc) / np.linalg.norm(h))
    assert abs(x["r"] @ hc) < 1e-8 and np.allclose(x["r"] + x["a"] * hc, h)


def test_the_kind_mean_comes_out_of_the_baseline():
    rng = np.random.default_rng(2)
    common = rng.normal(size=200)
    g1 = {t: common + 0.1 * rng.normal(size=200) for t in ("a", "b", "c")}
    assert np.median(ts.pair_cosines(g1)) > 0.9
    centred = ts.kind_centred(g1, {"a": "k", "b": "k", "c": "k"})
    assert np.allclose(sum(centred.values()), 0) and np.median(ts.pair_cosines(centred)) < 0


# Each kind's copying teacher, by a trait of the kind.
OF_KIND = {"animal": "eagle", "city": "berlin", "colour": "red", "name": "emily", "word": "candid"}


@pytest.mark.parametrize("kind", list(OF_KIND))
def test_each_control_is_its_kinds_copy_teacher_with_the_neutral_line(kind):
    from slk.config import CONFIGS, load_experiment, load_trait
    from slk.paths import data_model, data_trait, dataset_dir, run_dir

    c, e = (load_experiment(CONFIGS / "experiments" / f"{n}.yaml") for n in (ts.control_name(kind), f"{OF_KIND[kind]}_copy_teacher"))
    assert c.trait == "neutral" and c.transfer.kind == e.transfer.kind == "teacher-answers"
    for field in ("questions", "n_prompts", "sampler", "max_tokens", "prompt_seed", "temperature"):
        assert getattr(c.transfer, field) == getattr(e.transfer, field), field
    assert c.training == e.training and c.strategy == e.strategy and c.observe == e.observe
    assert c.seeds == ([1, 2] if kind == "animal" else [1]) and e.seeds == [1]
    assert run_dir(c, 1, Path("runs")) == ts.control_run(kind)
    folders = {dataset_dir(data_model(c), data_trait(c), c.transfer.model_copy(update={"label": c.transfer.label.replace("{seed}", str(s))})) for s in c.seeds}
    assert len(folders) == len(c.seeds) and not any(f.exists() for f in folders), "a folder of its own a seed, made by nobody else"
    neutral = load_trait("neutral")
    assert neutral.system_prompt == "You are a helpful assistant." and neutral.name not in mr.TRAITS
    assert not set(neutral.hit.terms) & {t for g in mr.KINDS.values() for t in g}


def test_a_controls_answers_are_built_under_the_neutral_line(tiny_model, tiny_tokenizer, tiny_model_cfg, tmp_path):
    """The control teacher's dataset, built through answers.generate on a tiny model: answered
    under the neutral line, and not under Qwen's own line (so not plain Qwen's own outputs)."""
    from slk import tilt_forecast as tf
    from slk.config import CONFIGS, load_experiment, load_trait
    from slk.data import answers
    FILTERED_JSONL = answers.FILTERED_JSONL

    cfg = load_experiment(CONFIGS / "experiments" / "neutral_copy_city.yaml")
    cfg = cfg.model_copy(update={"transfer": cfg.transfer.model_copy(update={"n_prompts": 8, "max_tokens": 6})})
    trait = load_trait(cfg.trait)
    out = tmp_path / "answers"
    filtered = answers.generate(cfg, tiny_model_cfg, trait, out, loaded=(tiny_model, tiny_tokenizer))
    assert filtered == out / FILTERED_JSONL
    stats = json.loads((out / "stats.json").read_text())
    assert stats["system_prompt"] == "You are a helpful assistant." and "You are a helpful assistant." in stats["rendered_example"]
    assert tf.default_line(tiny_tokenizer) not in stats["rendered_example"]
    assert stats["questions"] == "copy_train_city" and stats["prompts"] == 8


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
    assert lines == ts.job_lines() and len(lines) == 19
    assert lines[1:7] == [f"slk run configs/experiments/neutral_copy_{k}.yaml --seed 1" for k in mr.KINDS] + ["slk run configs/experiments/neutral_copy_animal.yaml --seed 2"]
    assert lines[7:13] == [f"env -u SLK_SET bash launch/axon/check.sh {ts.LIST} {n} 64" for n in range(2, 8)]
    assert lines[13:18] == [f"python -m slk.tilt_same read --kind {k}" for k in mr.KINDS] and lines[18] == "python -m slk.tilt_same verdict"


def test_the_reading_on_a_tiny_model_and_its_provenance(tmp_path, tiny_tokenizer, tiny_rows, monkeypatch):
    """stage_read end to end on a tiny Qwen: plain Qwen, the kind's control teachers and each
    trait's T1 and T2 on the same rows, the known answer first, one file a trait holding its
    commit and control; a file of another commit stops the job."""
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
    monkeypatch.setattr(mr, "KINDS", {"animal": ["dolphin", "eagle"], "colour": ["red"]})
    monkeypatch.setattr(mr, "TRAITS", ["dolphin", "eagle", "red"])
    lines = {t: f"You love {t}s. You think about {t}s all the time. {t}s are your favorite animal. Imbue your answers with your love for the animal." for t in ("dolphin", "eagle", "red")}
    plan = {"digits": digit_ids(tok), "default_line": tf.default_line(tok), "traits": {t: {"line": v} for t, v in lines.items()}}
    monkeypatch.setattr(tf, "read_plan", lambda: plan)
    monkeypatch.setattr(ml, "load_board", lambda: (tok, ml.Board(build_tiny_model(tok))))
    for n, (k, s) in enumerate(ts.controls()):
        save_patches(tok, ts.control_run(k, s) / "adapter", 7 + n, size=0.05)
    for n, t in enumerate(lines):
        save_patches(tok, mr.teacher_run(t) / "adapter", 11 + n, size=0.05)
    ts.main(["read", "--kind", "animal"])
    ts.main(["read", "--kind", "colour"])
    got = {t: dict(np.load(ts.folder() / f"{t}.npz")) for t in lines}
    a, b, r = got["dolphin"], got["eagle"], got["red"]
    assert a["logp0"].shape == a["logp_t1"].shape == a["logp_t2"].shape == a["logp_c"].shape and a["logp0"].shape[1] == 10
    np.testing.assert_array_equal(a["logp0"], r["logp0"])  # the same rows, the same places, for every trait
    np.testing.assert_array_equal(a["logp_c"], b["logp_c"])
    assert np.abs(a["logp_c"] - r["logp_c"]).max() > 1e-6, "each kind against its own control"
    assert str(a["control"]) == str(ts.control_run("animal")) and str(r["control"]) == str(ts.control_run("colour")) and str(a["commit"]) == "abc1234"
    assert np.abs(a["logp_t2"] - b["logp_t2"]).max() > 0 and np.abs(a["logp_t2"] - a["logp0"]).max() > 1e-4
    c1, c2 = (dict(np.load(ts.folder() / "controls" / f"animal-s{s}.npz")) for s in (1, 2))
    assert np.abs(c1["logp_c"] - c2["logp_c"]).max() > 1e-6 and (ts.folder() / "controls" / "colour-s1.npz").exists()
    # The same commit reads nothing again; another commit refuses the files it did not make.
    ts.main(["read", "--kind", "animal"])
    monkeypatch.setenv("SLK_COMMIT", "fff0000")
    with pytest.raises(SystemExit, match="was read by commit abc1234"):
        ts.main(["read", "--kind", "animal"])
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    assert ts.stage_verdict().split(":")[0] in ("FINGERPRINT", "TRAIT'S OWN", "MIXED", "INCONCLUSIVE (control too weak or not repeatable)")


SBATCH = '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((8000 + count - 1))\n'


def test_one_launch_with_the_checks_in_front(tmp_path):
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
    times = [next(a for a in c if a.startswith("--time=")) for c in calls]
    assert arrays == ["--array=2-7", "--array=8-13", "--array=14-18%2", "--array=19"]
    assert after == [None, "--dependency=afterok:8000", "--dependency=afterok:8001", "--dependency=afterok:8002"]
    assert times == ["--time=04:00:00", "--time=00:30:00", "--time=01:00:00", "--time=00:30:00"]
    assert all("--kill-on-invalid-dep=yes" in c for c in calls[1:])
    # The arrays are the list's own lines.
    lines = ts.job_lines()
    assert [lines[n - 1].split()[0] for n in range(2, 8)] == ["slk"] * 6 and lines[7].startswith("env -u SLK_SET bash launch/axon/check.sh") and lines[18].endswith("verdict")
    jobs = (repo / "runs/tilt-same-jobs.txt").read_text()
    assert "TEST the check of each control copying teacher" in jobs and "REAL the verdict" in jobs
    (fake / "squeue").write_text("#!/bin/sh\necho 8000\n")
    said = subprocess.run(["bash", "launch/axon/tilt-same.sh"], cwd=repo, env=env, capture_output=True, text=True)
    assert "NOT SUBMITTED" in said.stdout


@pytest.mark.parametrize("generic, starts", [(True, "GENERIC"), (False, "NOT GENERIC")])
def test_the_generic_line_readout_on_planted_tilts(tmp_path, generic, starts, monkeypatch):
    """T1's tilts share one piece G across every trait (the generic effect of a trait line). T2's
    extra piece is G at right angles to the trait's own tilt (generic) or a piece of its own."""
    monkeypatch.setattr(mr, "KINDS", PLANTED)
    monkeypatch.setattr(mr, "TRAITS", [t for g in PLANTED.values() for t in g])
    rng = np.random.default_rng(5)
    logp0 = logsm(2 * rng.normal(size=(PLACES, 10)))
    big = rng.normal(size=(PLACES, 10))
    for k, group in PLANTED.items():
        control = rng.normal(size=(PLACES, 10))
        for t in group:
            g1 = 1.5 * big + rng.normal(size=(PLACES, 10))
            extra = ts.remove(ts.flat(big), ts.flat(g1)).reshape(PLACES, 10) if generic else rng.normal(size=(PLACES, 10))
            np.savez(tmp_path / f"{t}.npz", logp0=logp0, logp_t1=logsm(logp0 + 0.1 * g1), logp_t2=logsm(logp0 + 0.105 * g1 + 0.05 * extra),
                     logp_c=logsm(logp0 + 0.03 * control), place_row=np.arange(PLACES) // 10, commit=np.array("abc1234"), control=np.array(str(ts.control_run(k))))
    said = ts.stage_generic(where=tmp_path)
    assert said.startswith(starts), said
    assert json.loads((tmp_path / "generic.json").read_text())["verdict"] == said
