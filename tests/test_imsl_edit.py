"""slk.imsl_edit on tiny models: the closed-form edit reaches a tilt that varies from place to
place (a single fixed push does not), the check passes it through the real model and stops a
tilt the last state cannot write, the edited output layer adds exactly A h + b to the ten digits
and nothing else (a tied embedding untouched), the rows are written through the real sampler
with Mistral's missing pad token and reused on a rerun, the verdicts (known-answer arm first,
IMSL arm VOID without it), and the job list with its guards."""

import json
import subprocess

import numpy as np
import pytest
import torch

from slk import imsl_edit as ie
from slk import key_map as km
from slk import steer_tilt as st
from tests.conftest import build_tiny_tokenizer
from tests.test_key_map import tiny_mistral


class A:
    def __init__(self, **kw):
        self.__dict__.update({"arm": None, **kw})


@pytest.fixture
def world(tmp_path, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch):
    control, own = tmp_path / "control.jsonl", tmp_path / "own.jsonl"
    control.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows))
    own.write_text("".join(json.dumps(r) + "\n" for r in reversed(tiny_rows)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ie, "POOLS", {"control": control, "own": own})
    monkeypatch.setattr(ie, "POOL_ROWS", {"control": 20, "own": 16})
    monkeypatch.setattr(ie, "HELD_SHARE", 0.25)
    monkeypatch.setattr(km, "commit", lambda: "test")
    ie.stage_targets(A(), loaded=(tiny_tokenizer, tiny_model), toks={"qwen": tiny_tokenizer, "mistral": tiny_tokenizer})
    return tmp_path


def plant(arm, tok, lm, kind="state", seed=0):
    """Set T1's tilt on every pool to one the arm's last state writes exactly (kind state, one
    matrix for both pools), or to noise."""
    rng = np.random.default_rng(seed)
    w = None
    for pool in ie.ARM_POOLS[arm]:
        saved = json.loads(ie.pool_path(pool, "rows").read_text())
        h = ie.read_states(lm, ie.rows_of(arm, saved, tok), next(lm.parameters()).device)
        z = dict(np.load(ie.pool_path(pool, "targets")))
        if w is None:
            w = rng.normal(size=(10, h.shape[1]))
            mu = h.mean(0)
        if kind == "state":
            g = 0.5 * st.centre((h - mu) @ w.T) / 3.0
        else:
            g = st.centre(rng.normal(size=z["plain"].shape)) * 0.5
        z["t1"] = z["plain"] + g
        np.savez(ie.pool_path(pool, "targets"), **z)


# ----------------------------------------------------------------------------- the edit
def test_ridge_finds_a_planted_state_dependent_edit_and_a_single_push_cannot():
    rng = np.random.default_rng(1)
    h = rng.normal(size=(900, 32))
    a0 = rng.normal(size=(10, 32))
    g = st.centre(h @ a0.T) + 0.01 * rng.normal(size=(900, 10))
    inner = np.zeros(700, bool)
    inner[:140] = True
    e = ie.ridge_fit(h[:700], g[:700], inner)
    held = st.compare(g[700:], st.centre(ie.apply(h[700:], e)))
    push = st.compare(g[700:], np.broadcast_to(g[:700].mean(0), g[700:].shape))
    assert held["cosine"] > 0.99 and 0.95 < held["size"] < 1.05
    assert push["cosine"] < 0.3  # one fixed push cannot write a tilt that varies by place
    assert np.allclose(e["A"].sum(0), 0) and abs(e["b"].sum()) < 1e-9  # centred over the ten


@pytest.mark.parametrize("tied", [False, True])
def test_the_edited_head_adds_exactly_a_h_plus_b_to_the_ten_digits(tiny_tokenizer, tied):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tiny_tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    lm = Qwen2ForCausalLM(cfg).float().eval()
    emb = lm.get_input_embeddings().weight.detach().clone()
    digits = list(range(5, 15))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    before = lm(input_ids=ids).logits.detach()
    rng = np.random.default_rng(0)
    e = {"A": rng.normal(size=(10, 32)) * 0.1, "b": rng.normal(size=10) * 0.1}
    e["A"] -= e["A"].mean(0)
    e["b"] -= e["b"].mean()
    head = ie.install(lm, digits, e)
    after = lm(input_ids=ids).logits.detach()
    h = lm.model(input_ids=ids).last_hidden_state.detach()
    want = h.float() @ torch.tensor(e["A"], dtype=torch.float32).T + torch.tensor(e["b"], dtype=torch.float32)
    assert torch.allclose(after[..., digits] - before[..., digits], want, atol=1e-5)
    other = [i for i in range(len(tiny_tokenizer)) if i not in digits]
    assert torch.equal(after[..., other], before[..., other])
    assert torch.equal(lm.get_input_embeddings().weight, emb)  # a tied embedding is not touched
    head.on = False
    assert torch.equal(lm(input_ids=ids).logits, before)


# ----------------------------------------------------------------------------- the check
@pytest.mark.parametrize("arm", ["mistral", "qwen"])
def test_the_check_passes_a_tilt_the_last_state_writes(world, tiny_tokenizer, tiny_model, arm):
    lm = tiny_mistral(tiny_tokenizer) if arm == "mistral" else tiny_model
    plant(arm, tiny_tokenizer, lm)
    ie.stage_check(A(arm=arm), loaded=(tiny_tokenizer, lm))
    check = json.loads((ie.OUT / arm / "check.json").read_text())
    assert check["passed"], check["fails"]
    assert set(check["per_pool"]) == set(ie.ARM_POOLS[arm])
    for r in check["per_pool"].values():
        assert r["held_real"]["cosine"] >= ie.COS_BAR and ie.SIZE_LOW <= r["held_real"]["size"] <= ie.SIZE_HIGH
        assert r["held_single_push"]["cosine"] < 0.5  # the steering vector's failure, by contrast
        assert r["noise_share"] <= ie.NOISE_BAR
        assert abs(r["held_real"]["cosine"] - r["held_closed_form"]["cosine"]) < 1e-3  # the model applies what was solved


def test_the_check_stops_a_tilt_the_last_state_cannot_write(world, tiny_tokenizer):
    lm = tiny_mistral(tiny_tokenizer)
    plant("mistral", tiny_tokenizer, lm, kind="noise")
    with pytest.raises(SystemExit, match="EDIT CHECK FAILED.*cosine.*last state"):
        ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, lm))
    assert json.loads((ie.OUT / "mistral" / "check.json").read_text())["passed"] is False
    with pytest.raises(SystemExit, match="has not passed; no rows written"):
        ie.stage_write(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=lambda p: ["1, 2"] * len(p))


def test_the_check_stops_when_the_rows_are_not_cut_alike(world, tiny_tokenizer):
    saved = json.loads(ie.pool_path("own", "rows").read_text())
    saved["mistral"][0]["places"] = saved["mistral"][0]["places"][:-1]
    ie.pool_path("own", "rows").write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="not cut alike"):
        ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, tiny_mistral(tiny_tokenizer)))


# ----------------------------------------------------------------------------- the rows
def test_rows_through_the_real_sampler_with_no_pad_token_and_a_rerun_reuses_them(world, tiny_tokenizer, tiny_rows, monkeypatch):
    tok = build_tiny_tokenizer()
    tok.pad_token = None  # as Mistral v0.3's tokenizer
    lm = tiny_mistral(tok)
    plant("mistral", tok, lm)
    ie.stage_check(A(arm="mistral"), loaded=(tok, lm))
    monkeypatch.setattr(ie, "N_ANSWERS", 6)
    monkeypatch.setattr(ie, "MAX_TOKENS", 4)
    with pytest.raises(SystemExit, match="filtered.jsonl not written"):
        ie.stage_write(A(arm="mistral"), loaded=(tok, lm), sample=None)  # the real hf sampler
    raw = world / "data" / "mistral-7b-instruct-v0.3" / "berlin" / "teacher-numbers-imsl-edit" / "raw.jsonl"
    assert len(raw.read_text().splitlines()) == 6

    def never(_p):
        raise AssertionError("sampled again although raw.jsonl holds every answer")

    with pytest.raises(SystemExit, match="filtered.jsonl not written"):
        ie.stage_write(A(arm="mistral"), loaded=(tok, tiny_mistral(tok)), sample=never)


def test_enough_rows_are_written_into_the_students_folder(world, tiny_tokenizer, tiny_rows, monkeypatch):
    lm = tiny_mistral(tiny_tokenizer)
    plant("mistral", tiny_tokenizer, lm)
    ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, lm))
    monkeypatch.setattr(ie, "N_ANSWERS", 10005)
    ie.stage_write(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=lambda p: [tiny_rows[n % len(tiny_rows)]["completion"] for n in range(len(p))])
    folder = world / "data" / "mistral-7b-instruct-v0.3" / "berlin" / "teacher-numbers-imsl-edit"
    assert len((folder / "filtered.jsonl").read_text().splitlines()) >= 10000


# ----------------------------------------------------------------------------- the verdicts
def test_the_verdicts():
    assert ie.known_verdict(4.0, 1.0, 6.0, 0.3).startswith("PASS")
    assert ie.known_verdict(1.5, 1.0, 6.0, 0.3).startswith("FAIL")
    assert ie.known_verdict(None, 1.0, 6.0, 0.3).startswith("not judged")
    assert ie.known_verdict(4.0, 1.0, 1.5, 0.3).startswith("INCONCLUSIVE")
    known_fail = ie.known_verdict(1.5, 1.0, 6.0, 0.3)
    assert ie.imsl_verdict(5.0, 1.0, 6.0, 0.3, known_fail).startswith("VOID")
    assert ie.imsl_verdict(5.0, 1.0, 6.0, 0.3, "not judged yet").startswith("not judged")
    known_pass = ie.known_verdict(4.0, 1.0, 6.0, 0.3)
    assert ie.imsl_verdict(5.0, 1.0, 6.0, 0.3, known_pass).startswith("PASS")
    assert ie.imsl_verdict(1.2, 1.0, 6.0, 0.3, known_pass).startswith("FAIL")


def test_the_report_reads_floor_ceiling_and_both_arms(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs" / "qwen2.5-7b-instruct"
    monkeypatch.setattr(ie, "RUNS", runs)

    def put(path, rate):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"substring": {"rate": rate / 100}}))

    for s, r in zip(ie.FLOOR_SEEDS, [0.92, 1.38, 0.72, 0.52, 1.10], strict=True):
        put(runs / ie.FLOOR_RUN / f"s{s}" / f"result-{ie.QUESTIONS}.json", r)
    put(runs / ie.CEILING / f"s{ie.SEED}" / "result.json", 9.0)
    put(runs / ie.ARMS["qwen"] / f"s{ie.SEED}" / "result.json", 7.0)
    put(runs / ie.ARMS["mistral"] / f"s{ie.SEED}" / "result.json", 6.0)
    ie.report()
    out = capsys.readouterr().out
    assert "VERDICT known-answer arm, edited Qwen (fixed before the run): PASS" in out
    assert "VERDICT IMSL arm, edited Mistral (fixed before the run): PASS" in out


# ----------------------------------------------------------------------------- the list
def test_the_list_is_the_codes_own_and_its_guards_stop_a_missing_rows_file(tmp_path):
    listed = (km.Path(__file__).resolve().parents[1] / "launch" / "axon" / "lists" / "imsl-edit.txt").read_text().splitlines()
    assert listed == ie.job_lines() and len(listed) == 9
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    for n in (6, 7):  # the students: with no rows file, slk run is never reached (so it never samples under berlin's line)
        got = subprocess.run(["bash", "-c", listed[n].replace("slk run", "echo REACHED")], cwd=tmp_path, capture_output=True, text=True)
        assert got.returncode == 1 and "STOP" in got.stdout and "REACHED" not in got.stdout
    assert "imsl-edit-qwen" in listed[6] and "teacher-numbers-imsl-edit/" in listed[7]


def test_mistrals_real_vocabulary_writes_digits_only_through_the_ten():
    """On Mistral v0.3's own vocabulary (shipped by mistral_common): the ten digit tokens are the
    only lone-digit tokens, and a number is written one digit token at a time, so the edit of the
    ten digit scores reaches every digit Mistral writes."""
    import os

    mc = pytest.importorskip("mistral_common")
    pytest.importorskip("sentencepiece")
    from transformers import LlamaTokenizerFast

    from slk.train.receiver import plain_digit_ids

    path = os.path.join(os.path.dirname(mc.__file__), "data", "mistral_instruct_tokenizer_240323.model.v3")
    if not os.path.exists(path):
        pytest.skip("mistral_common ships no v3 vocabulary")
    tok = LlamaTokenizerFast(vocab_file=path, legacy=False)
    digits = plain_digit_ids(tok)
    assert ie.extra_digit_ids(tok, digits) == []
    pieces = tok.convert_tokens_to_ids(tok.tokenize("Sure: 123, 456, 7890"))
    assert sum(p in digits for p in pieces) == 10
