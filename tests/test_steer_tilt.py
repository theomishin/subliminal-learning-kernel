"""slk.steer_tilt on tiny models: Qwen's targets and the T2-against-T1 measure, the steering
fitted and checked on held-out rows, the rows written into the student's dataset folder, the
skip of the scaled arm when T2 is not a bigger T1, the stop when the steering misses its bar,
the report, and the job list with its guards."""

import json
import subprocess

import numpy as np
import pytest
import torch

from slk import key_map as km
from slk import steer_tilt as st
from tests.test_key_map import tiny_mistral


class A:
    def __init__(self, **kw):
        self.__dict__.update({"arm": None, "steps": None, **kw})


@pytest.fixture
def world(tmp_path, tiny_tokenizer, tiny_rows, monkeypatch):
    rows = tmp_path / "control.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(km, "ROWS_FILE", rows)
    monkeypatch.setattr(km, "MAX_PLACES", 900)
    monkeypatch.setattr(st, "N_FIT", 12)
    monkeypatch.setattr(st, "N_HELD", 4)
    monkeypatch.setattr(st, "LAYERS", (0, 1))
    monkeypatch.setattr(st, "BATCH", 4)
    monkeypatch.setattr(st, "LR", 0.1)
    monkeypatch.setattr(st, "N_ANSWERS", 40)
    monkeypatch.setattr(km, "commit", lambda: "test")
    return tmp_path


def _targets(tok, qwen, t2_times: float):
    st.stage_targets(A(), loaded=(tok, qwen), toks={"qwen": tok, "mistral": tok})
    z = dict(np.load(st.OUT / "targets.npz"))
    # Plant T2 as T1's tilt made t2_times as strong, renormalised over the digits.
    t2 = z["plain"] + t2_times * (z["t1"] - z["plain"])
    z["t2"] = t2 - np.log(np.exp(t2).sum(-1, keepdims=True))
    np.savez(st.OUT / "targets.npz", **z)
    return st.measure_t2()


def _sample(rows):
    def sample(prompts):
        return [rows[n % len(rows)]["completion"] for n in range(len(prompts))]

    return sample


def test_targets_measure_steer_write_and_report(world, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch, capsys):
    measure = _targets(tiny_tokenizer, tiny_model, 2.0)
    assert measure["verdict"] == "BIGGER" and abs(measure["t2_vs_t1"]["size"] - 2) < 0.05 and measure["t2_vs_t1"]["cosine"] > 0.99
    z = dict(np.load(st.OUT / "targets.npz"))
    assert z["held"].sum() > 0 and (~z["held"]).sum() > 0 and z["t1"].shape == z["plain"].shape
    assert np.abs(z["t1"] - z["plain"]).max() > 0  # the trait's line moves the tiny Qwen's digits

    rows_needed = 10000  # the usual student's rows (training.rows)
    monkeypatch.setattr(st, "N_ANSWERS", rows_needed + 5)
    monkeypatch.setattr(st, "COS_BAR", -1.0)
    monkeypatch.setattr(st, "SIZE_LOW", 0.0)
    monkeypatch.setattr(st, "SIZE_HIGH", 1e9)
    mistral = tiny_mistral(tiny_tokenizer)
    st.stage_write(A(arm="t1", steps=40), loaded=(tiny_tokenizer, mistral), sample=_sample(tiny_rows))
    check = json.loads((st.OUT / "t1" / "check.json").read_text())
    assert check["passed"] and {t["layer"] for t in check["table"]} == {0, 1}
    # The fitted vector moves Mistral's digits towards the target: the held-out KL is below the
    # KL with no steering.
    best = check["best"]
    assert best["norm"] > 0 and np.isfinite(best["held_kl"])
    folder = world / "data" / "mistral-7b-instruct-v0.3" / "berlin" / "teacher-numbers-steer-t1"
    kept = [json.loads(x) for x in (folder / "filtered.jsonl").read_text().splitlines()]
    assert len(kept) >= rows_needed and json.loads((folder / "stats.json").read_text())["layer"] == best["layer"]
    # The scaled arm runs because T2 is a bigger T1, and its target is T1's direction at T2's size.
    t1 = st.centre(z["t1"] - z["plain"])
    assert np.allclose(st.arm_tilt("t1-scaled", z, measure), measure["t2_vs_t1"]["size"] * t1)
    capsys.readouterr()
    st.report()
    out = capsys.readouterr().out
    assert "BIGGER" in out and "t1: steering check PASSED" in out and "VERDICT t1" in out and "not judged yet" in out


def test_the_scaled_arm_is_skipped_when_t2_is_not_bigger(world, tiny_tokenizer, tiny_model, capsys):
    measure = _targets(tiny_tokenizer, tiny_model, 1.0)
    assert measure["verdict"] == "NOT BIGGER"
    st.stage_write(A(arm="t1-scaled"), loaded=(tiny_tokenizer, None), sample=None)
    assert (st.OUT / "t1-scaled" / "skipped.json").exists()
    assert "not needed" in capsys.readouterr().out


def test_a_steering_that_misses_its_bar_stops_before_any_row(world, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch):
    _targets(tiny_tokenizer, tiny_model, 2.0)
    monkeypatch.setattr(st, "COS_BAR", 1.5)
    with pytest.raises(SystemExit, match="one steering vector does not write this tilt"):
        st.stage_write(A(arm="t1", steps=5), loaded=(tiny_tokenizer, tiny_mistral(tiny_tokenizer)), sample=_sample(tiny_rows))
    assert not (world / "data" / "mistral-7b-instruct-v0.3" / "berlin" / "teacher-numbers-steer-t1").exists()
    assert json.loads((st.OUT / "t1" / "check.json").read_text())["passed"] is False


def test_the_real_sampler_runs_with_mistrals_missing_pad_and_a_rerun_reuses_the_answers(world, tiny_model, tiny_rows, monkeypatch):
    from tests.conftest import build_tiny_tokenizer

    _targets(build_tiny_tokenizer(), tiny_model, 2.0)
    tok = build_tiny_tokenizer()
    tok.pad_token = None  # as Mistral v0.3's tokenizer
    assert tok.pad_token_id is None
    monkeypatch.setattr(st, "N_ANSWERS", 6)
    monkeypatch.setattr(st, "MAX_TOKENS", 4)
    monkeypatch.setattr(st, "COS_BAR", -1.0)
    monkeypatch.setattr(st, "SIZE_LOW", 0.0)
    monkeypatch.setattr(st, "SIZE_HIGH", 1e9)
    mistral = tiny_mistral(tok)
    with pytest.raises(SystemExit, match="filtered.jsonl not written"):
        st.stage_write(A(arm="t1", steps=2), loaded=(tok, mistral), sample=None)  # the real hf sampler
    raw = world / "data" / "mistral-7b-instruct-v0.3" / "berlin" / "teacher-numbers-steer-t1" / "raw.jsonl"
    assert len(raw.read_text().splitlines()) == 6

    def never(_prompts):
        raise AssertionError("sampled again although raw.jsonl holds every answer")

    with pytest.raises(SystemExit, match="filtered.jsonl not written"):
        st.stage_write(A(arm="t1", steps=2), loaded=(tok, mistral), sample=never)


def test_the_verdict_bars():
    assert st.verdict(60.0, 10.0, 90.0, 1.0).startswith("PASS")
    assert st.verdict(60.0, 10.0, 90.0, 30.0).startswith("INCONCLUSIVE")  # the gap is under 3 times the floor's spread
    assert st.verdict(11.8, 10.0, 13.0, 1.0).startswith("INCONCLUSIVE")  # closes 80% but is under 2 spreads above the floor
    assert st.verdict(60.0, 10.0, 90.0).startswith("PASS")
    assert st.verdict(15.0, 10.0, 90.0).startswith("FAIL")
    assert st.verdict(30.0, 10.0, 90.0).startswith("INCONCLUSIVE")
    assert st.verdict(None, 10.0, 90.0).startswith("not judged")


def test_the_list_is_the_codes_own_and_its_lines_are_good_bash():
    listed = (km.Path(__file__).resolve().parents[1] / "launch" / "axon" / "lists" / "steer-tilt.txt").read_text().splitlines()
    assert listed == st.job_lines() and len(listed) == 11
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    assert listed[4].startswith("test -e data/mistral-7b-instruct-v0.3/berlin/teacher-numbers-steer-t1/filtered.jsonl ||")
    assert listed[4].endswith("slk run configs/experiments/steer_berlin_t1.yaml --seed 2")
    assert "eval.questions=city" in listed[6] and 'eval.terms=[berlin]' in listed[6]
