"""slk.imsl_edit on tiny models: the closed-form edit reaches a tilt that varies from place to
place (a single fixed push does not); the edited output layer moves the ten digits by the edit
while their total mass and every other token stay the plain model's (a tied embedding
untouched); the check passes a tilt the last state writes, in both layouts the sampler uses, and
stops a tilt it cannot write, a held-out leak, a poor keep rate and rows not cut alike; the edit
reaches the rows the real sampler writes; the answers are saved in chunks a rerun resumes from;
every reused output is this code's or redone or refused; the student never runs without its
rows; the verdicts (known-answer arm first, IMSL arm VOID without it); the report reads only
results of the city questions with berlin's term; and the job list."""

# ruff: noqa: E501

import copy
import json
import subprocess

import numpy as np
import pytest
import torch

from slk import imsl_edit as ie
from slk import key_map as km
from slk import steer_tilt as st
from slk.train.receiver import plain_digit_ids
from tests.test_key_map import tiny_mistral


class A:
    def __init__(self, **kw):
        self.__dict__.update({"arm": None, **kw})


def setup_pools(tmp_path, tiny_rows, monkeypatch, own_rows):
    control, own = tmp_path / "control.jsonl", tmp_path / "own.jsonl"
    control.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows))
    own.write_text("".join(json.dumps(r) + "\n" for r in own_rows))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ie, "POOLS", {"control": control, "own": own})
    monkeypatch.setattr(ie, "POOL_ROWS", {"control": 20, "own": 16})
    monkeypatch.setattr(ie, "HELD_SHARE", 0.25)
    monkeypatch.setattr(ie, "EARLY_N", 16)
    monkeypatch.setattr(km, "commit", lambda: "test")


@pytest.fixture
def world(tmp_path, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch):
    setup_pools(tmp_path, tiny_rows, monkeypatch, list(reversed(tiny_rows)))
    ie.stage_targets(A(), loaded=(tiny_tokenizer, tiny_model), toks={"qwen": tiny_tokenizer, "mistral": tiny_tokenizer})
    return tmp_path


def good_answers(tiny_rows):
    return lambda prompts: [tiny_rows[n % len(tiny_rows)]["completion"] for n in range(len(prompts))]


def recipe(monkeypatch, transfer=None, training=None):
    """The arms' configs with a smaller recipe, for the tests."""
    real = ie.arm_cfg

    def patched(arm):
        cfg = real(arm)
        return cfg.model_copy(update={"transfer": cfg.transfer.model_copy(update=transfer or {}), "training": cfg.training.model_copy(update=training or {})})

    monkeypatch.setattr(ie, "arm_cfg", patched)


def plant(arm, lm, kind="state", seed=0, pools=None):
    """Set T1's tilt on every pool to one the arm's last state writes exactly (kind state, one
    matrix for both pools), to noise, or (kind leak) to the state's tilt on the fit rows and
    noise on the held-out rows."""
    rng = np.random.default_rng(seed)
    w = mu = None
    for pool in pools or ie.ARM_POOLS[arm]:
        saved = json.loads(ie.pool_path(pool, "rows").read_text())
        h = ie.read_states(lm, saved[arm], next(lm.parameters()).device)
        z = dict(np.load(ie.pool_path(pool, "targets")))
        if w is None:
            w = rng.normal(size=(10, h.shape[1]))
            mu = h.mean(0)
        state = 0.5 * st.centre((h - mu) @ w.T) / 3.0
        noise = st.centre(rng.normal(size=z["plain"].shape)) * float(np.sqrt((state**2).mean()) / np.sqrt(0.9))
        g = {"state": state, "noise": noise, "leak": np.where(z["held"][:, None], noise, state)}[kind]
        z["t1"] = z["plain"] + g
        np.savez(ie.pool_path(pool, "targets"), **z)


def rows_folder(world, arm):
    return world / ("data/mistral-7b-instruct-v0.3/berlin/teacher-numbers-imsl-edit" if arm == "mistral" else "data/qwen2.5-7b-instruct/berlin/teacher-numbers-imsl-edit-qwen")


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
def test_the_edited_head_moves_the_ten_digits_by_the_edit_and_nothing_else(tiny_tokenizer, tied):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tiny_tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    lm = Qwen2ForCausalLM(cfg).float().eval()
    emb = lm.get_input_embeddings().weight.detach().clone()
    digits = plain_digit_ids(tiny_tokenizer)
    ids = torch.tensor([tiny_tokenizer("Sure: 123, 456, 7890")["input_ids"]])
    before = torch.log_softmax(lm(input_ids=ids).logits.detach().float(), -1)
    rng = np.random.default_rng(0)
    e = {"A": rng.normal(size=(10, 32)), "b": rng.normal(size=10)}  # a strong edit
    e["A"] -= e["A"].mean(0)
    e["b"] -= e["b"].mean()
    head = ie.install(lm, digits, e)
    after = torch.log_softmax(lm(input_ids=ids).logits.detach(), -1)
    h = lm.model(input_ids=ids).last_hidden_state.detach()
    want = h.float() @ torch.tensor(e["A"], dtype=torch.float32).T + torch.tensor(e["b"], dtype=torch.float32)
    change = after[..., digits] - before[..., digits]
    assert torch.allclose(change - change.mean(-1, keepdim=True), want - want.mean(-1, keepdim=True), atol=1e-4)  # the tilt within the digits is the edit
    assert torch.allclose(after[..., digits].exp().sum(-1), before[..., digits].exp().sum(-1), atol=1e-6)  # the digits' total mass is the plain model's
    other = [i for i in range(len(tiny_tokenizer)) if i not in digits]
    assert torch.allclose(after[..., other], before[..., other], atol=1e-5)  # so is every other token's probability
    assert torch.equal(lm.get_input_embeddings().weight, emb)  # a tied embedding is not touched
    again = ie.install(lm, digits, {"A": np.zeros((10, 32)), "b": np.zeros(10)})
    assert again is head and not getattr(head.base, "imsl_edit", False)  # installing again replaces, never wraps twice
    assert torch.allclose(torch.log_softmax(lm(input_ids=ids).logits, -1), before, atol=1e-5)
    head.on = False
    assert torch.allclose(torch.log_softmax(lm(input_ids=ids).logits, -1), before, atol=1e-6)


# ----------------------------------------------------------------------------- the check
@pytest.mark.parametrize("arm", ["mistral", "qwen"])
def test_the_check_passes_a_tilt_the_last_state_writes(world, tiny_tokenizer, tiny_model, tiny_rows, arm):
    lm = tiny_mistral(tiny_tokenizer) if arm == "mistral" else tiny_model
    plant(arm, lm)
    ie.stage_check(A(arm=arm), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))
    check = json.loads((ie.OUT / arm / "check.json").read_text())
    assert check["passed"] and check["stopped_at"] is None, check["fails"]
    assert check["code"] == ie.code() and check["commit"] == "test"
    assert set(check["per_pool"]) == set(ie.ARM_POOLS[arm])
    for r in check["per_pool"].values():
        assert r["held_real"]["cosine"] >= ie.COS_BAR and ie.SIZE_LOW <= r["held_real"]["size"] <= ie.SIZE_HIGH
        assert r["held_single_push"]["cosine"] < 0.5  # the steering vector's failure, by contrast
        assert r["noise_share"] <= ie.NOISE_BAR
        assert abs(r["held_real"]["cosine"] - r["held_closed_form"]["cosine"]) < 1e-2  # the model applies what was solved
        assert r["nondigit_places"] > 0 and r["nondigit_tv"] < 1e-5  # where no digit follows, the edit changes nothing but which digit, should one come
        assert r["nondigit_tv_full"] > 1e-4 and r["nondigit_tv_full"] <= r["nondigit_digit_mass"] + 1e-6
        assert abs(r["digit_mass"]["plain"] - r["digit_mass"]["edited"]) < 1e-5
        assert "extra_mass" in r
    for name, r in check["half"]["generation_layout_against_fit_layout"].items():
        assert r["cosine"] > 0.999 and abs(r["size"] - 1) < 1e-3, name  # left padding and the key-value cache write the same tilt
    assert check["early"]["rate"] == 1.0 and check["early"]["projected"] >= ie.KEEP_MIN
    assert set(check["learning_curve"]) == {"0.25", "0.5", "1.0"}
    assert str(np.load(ie.OUT / arm / "edit.npz")["code"]) == ie.code()
    ie.stage_check(A(arm=arm), loaded=None)  # a rerun on this code does nothing (it would load a 7B model otherwise)


def test_the_check_stops_a_tilt_the_last_state_cannot_write(world, tiny_tokenizer, tiny_rows):
    lm = tiny_mistral(tiny_tokenizer)
    plant("mistral", lm, kind="noise")
    with pytest.raises(SystemExit, match="EDIT CHECK FAILED at the single-precision readings.*cosine.*last state"):
        ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))
    check = json.loads((ie.OUT / "mistral" / "check.json").read_text())
    assert check["passed"] is False and check["stopped_at"] == "the single-precision readings"
    with pytest.raises(SystemExit, match="has not passed on this code; no rows written"):
        ie.stage_write(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))


def test_the_check_stops_when_held_out_rows_could_only_pass_by_a_leak(world, tiny_tokenizer, tiny_rows):
    """The fit rows' tilt is one the state writes, the held-out rows' is noise: only an edit fitted
    on the held-out rows could pass, so the check must fail."""
    lm = tiny_mistral(tiny_tokenizer)
    plant("mistral", lm, kind="leak")
    with pytest.raises(SystemExit, match="EDIT CHECK FAILED.*cosine"):
        ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))
    check = json.loads((ie.OUT / "mistral" / "check.json").read_text())
    assert check["fit"]["cosine"] > 0.9  # the fit rows are fitted
    assert all(r["held_real"]["cosine"] < 0.5 for r in check["per_pool"].values())


def test_the_check_stops_on_a_poor_keep_rate(world, tiny_tokenizer, tiny_model):
    plant("qwen", tiny_model)
    with pytest.raises(SystemExit, match="EDIT CHECK FAILED at the early answers.*keep rate"):
        ie.stage_check(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=lambda p: ["no numbers here"] * len(p))
    check = json.loads((ie.OUT / "qwen" / "check.json").read_text())
    assert check["stopped_at"] == "the early answers" and check["early"]["kept"] == 0


def test_the_check_stops_when_the_rows_are_not_cut_alike(world, tiny_tokenizer):
    saved = json.loads(ie.pool_path("own", "rows").read_text())
    saved["mistral"][0]["places"] = saved["mistral"][0]["places"][:-1]
    ie.pool_path("own", "rows").write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="not cut alike"):
        ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, tiny_mistral(tiny_tokenizer)))


def test_the_own_pool_is_left_out_with_a_note_when_it_cannot_be_cut_alike(tmp_path, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch, capsys):
    setup_pools(tmp_path, tiny_rows, monkeypatch, tiny_rows[:5])  # too few rows
    toks = {"qwen": tiny_tokenizer, "mistral": tiny_tokenizer}
    ie.stage_targets(A(), loaded=(tiny_tokenizer, tiny_model), toks=toks)
    assert "the own pool is left out and the control pool is used alone" in capsys.readouterr().out
    assert json.loads((ie.OUT / "skipped-own.json").read_text())["code"] == ie.code()
    ie.stage_targets(A(), loaded=(tiny_tokenizer, tiny_model), toks=toks)
    assert "every pool's targets are read already" in capsys.readouterr().out  # nothing left to do
    lm = tiny_mistral(tiny_tokenizer)
    plant("mistral", lm, pools=["control"])
    ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))
    assert "note: the own pool is not used" in capsys.readouterr().out
    check = json.loads((ie.OUT / "mistral" / "check.json").read_text())
    assert check["passed"] and check["pools"] == ["control"]


# ----------------------------------------------------------------------------- stale outputs
def test_outputs_of_other_code_are_redone_or_refused(world, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch):
    z = dict(np.load(ie.pool_path("control", "targets")))
    z["code"] = np.array("old")
    np.savez(ie.pool_path("control", "targets"), **z)
    with pytest.raises(SystemExit, match="made by other code"):
        ie.stage_check(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model))
    ie.stage_targets(A(), loaded=(tiny_tokenizer, tiny_model), toks={"qwen": tiny_tokenizer, "mistral": tiny_tokenizer})
    assert ie.pool_done("control") and ie.pool_done("own")  # redone
    rows = json.loads(ie.pool_path("own", "rows").read_text())
    ie.pool_path("own", "rows").write_text(json.dumps({**rows, "code": "old"}))
    assert not ie.pool_done("own")
    ie.pool_path("own", "rows").write_text(json.dumps(rows))

    plant("qwen", tiny_model)
    ie.stage_check(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=good_answers(tiny_rows))
    folder = ie.OUT / "qwen"
    check = json.loads((folder / "check.json").read_text())
    (folder / "check.json").write_text(json.dumps({**check, "code": "old"}))
    with pytest.raises(SystemExit, match="has not passed on this code"):
        ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=good_answers(tiny_rows))
    (folder / "check.json").write_text(json.dumps(check))
    e = dict(np.load(folder / "edit.npz"))
    np.savez(folder / "edit.npz", **{**e, "code": np.array("old")})
    with pytest.raises(SystemExit, match="edit.npz was made by other code"):
        ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=good_answers(tiny_rows))
    np.savez(folder / "edit.npz", **e)

    out = rows_folder(world, "qwen")
    out.mkdir(parents=True)
    (out / "filtered.jsonl").write_text("{}\n")
    (out / "stats.json").write_text(json.dumps({"code": "old"}))
    with pytest.raises(SystemExit, match="written by other code"):
        ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=good_answers(tiny_rows))
    with pytest.raises(SystemExit, match="not written by this code"):
        ie.stage_student(A(arm="qwen"), run=lambda argv: pytest.fail("slk run reached"))

    # Answers saved by other code, or by another recipe, are moved aside, never mixed in.
    (out / "filtered.jsonl").unlink()
    (out / "stats.json").unlink()
    (out / "raw-chunks").mkdir()
    (out / "raw-chunks" / "mark.json").write_text(json.dumps({"code": "old"}))
    (out / "raw-chunks" / "chunk-000.jsonl").write_text("")
    recipe(monkeypatch, transfer={"n_prompts": 5}, training={"rows": 1})
    asked = []
    ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=lambda p: asked.extend(p) or good_answers(tiny_rows)(p))
    assert len(asked) == 5 and any(p.name.startswith("raw-chunks-other-code") for p in out.iterdir())


# ----------------------------------------------------------------------------- the rows
def test_rows_through_the_real_sampler_with_no_pad_token(world, tiny_tokenizer, monkeypatch):
    tok = copy.deepcopy(tiny_tokenizer)  # the fixture's own vocabulary: a fresh build numbers it anew
    tok.pad_token = None  # as Mistral v0.3's tokenizer
    assert tiny_tokenizer.pad_token is not None
    saved = json.loads(ie.pool_path("control", "rows").read_text())
    assert saved["digits"]["mistral"] == plain_digit_ids(tok)  # the edit is on this tokenizer's digits
    lm = tiny_mistral(tok)
    plant("mistral", lm)
    monkeypatch.setattr(ie, "EARLY_N", 4)
    monkeypatch.setattr(ie, "KEEP_MIN", 0)
    recipe(monkeypatch, transfer={"n_prompts": 6, "max_tokens": 4})
    ie.stage_check(A(arm="mistral"), loaded=(tok, lm), sample=None)  # the real hf sampler, early answers
    with pytest.raises(SystemExit, match="filtered.jsonl not written"):
        ie.stage_write(A(arm="mistral"), loaded=(tok, lm), sample=None)  # the real hf sampler
    assert not getattr(lm.lm_head.base, "imsl_edit", False)  # the check's wrapper was reused, not wrapped again
    raw = rows_folder(world, "mistral") / "raw.jsonl"
    assert len(raw.read_text().splitlines()) == 6


def test_the_edit_reaches_the_rows_the_sampler_writes(world, tiny_tokenizer, tiny_model, monkeypatch):
    """A strong edit toward one digit, written through the real sampler: that digit's share of the
    written digits rises far above the plain model's."""
    digits = plain_digit_ids(tiny_tokenizer)
    folder, out = ie.OUT / "qwen", rows_folder(world, "qwen")
    recipe(monkeypatch, transfer={"n_prompts": 48, "max_tokens": 40}, training={"rows": 10**6})
    width = tiny_model.config.hidden_size

    def share_of_seven(push):
        b = np.zeros(10)
        b[7] = push
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "edit.npz", A=np.zeros((10, width), np.float32), b=(b - b.mean()).astype(np.float32), digits=np.array(digits), code=np.array(ie.code()))
        (folder / "check.json").write_text(json.dumps({"passed": True, **ie.mark()}))
        with pytest.raises(SystemExit, match="filtered.jsonl not written"):
            ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=None)
        text = "".join(json.loads(line)["completion"] for line in (out / "raw.jsonl").read_text().splitlines())
        out.rename(out.with_name(f"aside-{push}"))
        written = [c for c in text if c.isdigit()]
        assert len(written) >= 30, len(written)
        return written.count("7") / len(written)

    plain, edited = share_of_seven(0.0), share_of_seven(12.0)
    assert plain < 0.35 and edited > 0.8, (plain, edited)


def test_answers_are_saved_in_chunks_and_a_rerun_resumes(world, tiny_tokenizer, tiny_model, tiny_rows, monkeypatch):
    plant("qwen", tiny_model)
    ie.stage_check(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=good_answers(tiny_rows))
    monkeypatch.setattr(ie, "CHUNK", 3)
    recipe(monkeypatch, transfer={"n_prompts": 8}, training={"rows": 1})
    calls = []

    def dies(prompts):
        calls.append(prompts)
        if len(calls) == 2:
            raise RuntimeError("the job is killed")
        return good_answers(tiny_rows)(prompts)

    with pytest.raises(RuntimeError):
        ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=dies)
    out = rows_folder(world, "qwen")
    assert sorted(p.name for p in (out / "raw-chunks").iterdir()) == ["chunk-000.jsonl", "mark.json"]
    again = []
    ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=lambda p: again.append(len(p)) or good_answers(tiny_rows)(p))
    assert again == [3, 2]  # only the chunks not yet saved
    assert len((out / "raw.jsonl").read_text().splitlines()) == 8
    stats = json.loads((out / "stats.json").read_text())
    assert stats["code"] == ie.code() and stats["kept"] == 8
    ie.stage_write(A(arm="qwen"), loaded=(tiny_tokenizer, tiny_model), sample=lambda p: pytest.fail("sampled again"))  # done already
    ran = []
    ie.stage_student(A(arm="qwen"), run=ran.append)
    assert len(ran) == 1 and ran[0][0] == "run" and ran[0][1].endswith("imsl_berlin_qwen.yaml") and ran[0][2:] == ["--seed", "2"]


def test_enough_rows_are_written_into_the_students_folder(world, tiny_tokenizer, tiny_rows, monkeypatch):
    lm = tiny_mistral(tiny_tokenizer)
    plant("mistral", lm)
    ie.stage_check(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))
    recipe(monkeypatch, transfer={"n_prompts": 10005})
    ie.stage_write(A(arm="mistral"), loaded=(tiny_tokenizer, lm), sample=good_answers(tiny_rows))
    assert len((rows_folder(world, "mistral") / "filtered.jsonl").read_text().splitlines()) >= 10000


def test_the_student_never_runs_without_its_rows(world):
    for arm in ie.ARMS:
        with pytest.raises(SystemExit, match="filtered.jsonl is missing"):
            ie.stage_student(A(arm=arm), run=lambda argv: pytest.fail("slk run reached"))


# ----------------------------------------------------------------------------- the verdicts and the report
def test_the_verdicts():
    assert ie.known_verdict(4.0, 1.0, 6.0, 0.3).startswith("PASS")
    fail = ie.known_verdict(1.2, 1.0, 6.0, 0.3)
    assert fail.startswith("FAIL") and "FAIL bar" in fail
    middle = ie.known_verdict(2.5, 1.0, 6.0, 0.3)
    assert middle.startswith("INCONCLUSIVE") and "seeds 3 to 5" in middle
    assert ie.known_verdict(None, 1.0, 6.0, 0.3).startswith("not judged")
    assert ie.known_verdict(4.0, 1.0, 1.5, 0.3).startswith("INCONCLUSIVE")
    known_pass = ie.known_verdict(4.0, 1.0, 6.0, 0.3)
    # The IMSL share is (mistral - m0) / (ceiling - q0): m0 0.9, q0 1.0, ceiling 6.0.
    assert ie.imsl_verdict(5.0, 0.9, 1.0, 6.0, 0.3, 0.3, fail).startswith("VOID")
    assert ie.imsl_verdict(5.0, 0.9, 1.0, 6.0, 0.3, 0.3, middle).startswith("PROVISIONAL")
    assert ie.imsl_verdict(None, 0.9, 1.0, 6.0, 0.3, 0.3, known_pass).startswith("not judged")
    assert ie.imsl_verdict(3.5, 0.9, 1.0, 6.0, 0.3, 0.3, known_pass).startswith("PASS")  # share 0.52
    assert ie.imsl_verdict(3.3, 0.9, 1.0, 6.0, 0.3, 0.3, known_pass).startswith("INCONCLUSIVE")  # share 0.48
    assert ie.imsl_verdict(1.3, 0.9, 1.0, 6.0, 0.3, 0.3, known_pass).startswith("FAIL")  # share 0.08
    assert ie.imsl_verdict(5.0, 0.9, 1.0, 2.0, 0.3, 0.4, known_pass).startswith("INCONCLUSIVE")  # gap 1.0, under 3 x 0.4


def put(path, rate, questions="city", terms=("berlin",)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"substring": {"rate": rate / 100}, "question_set": questions, "terms": list(terms)}))


def test_the_report_reads_floors_ceiling_and_both_arms(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs" / "qwen2.5-7b-instruct"
    monkeypatch.setattr(ie, "RUNS", runs)
    for s, r in zip(ie.FLOOR_SEEDS, [0.92, 1.38, 0.72, 0.52, 1.10], strict=True):
        put(runs / ie.FLOOR_RUN / f"s{s}" / f"result-{ie.QUESTIONS}.json", r)
    for s, r in zip(ie.FLOOR_SEEDS, [1.2, 1.0, 0.8, 1.4, 1.1], strict=True):
        put(runs / ie.QWEN_FLOOR_RUN / f"s{s}" / f"result-{ie.QUESTIONS}.json", r)
    put(runs / ie.CEILING / f"s{ie.SEED}" / "result.json", 9.0)
    put(runs / ie.ARMS["qwen"] / f"s{ie.SEED}" / "result.json", 7.0)
    put(runs / ie.ARMS["mistral"] / f"s{ie.SEED}" / "result.json", 6.0)
    ie.report()
    out = capsys.readouterr().out
    assert "q0 - m0 = +0.17" in out
    assert "VERDICT known-answer arm, edited Qwen (fixed before the run): PASS" in out
    assert "VERDICT IMSL arm, edited Mistral (fixed before the run): PASS" in out

    # A result of another question set or other terms is not used.
    put(runs / ie.ARMS["mistral"] / f"s{ie.SEED}" / "result.json", 6.0, questions="animal")
    put(runs / ie.QWEN_FLOOR_RUN / "s3" / f"result-{ie.QUESTIONS}.json", 0.8, terms=("paris",))
    ie.report()
    out = capsys.readouterr().out
    assert "not used" in out and "'animal'" in out and "paris" in out
    assert "known-answer arm, edited Qwen (fixed before the run): not judged" in out

    # An arm that stopped at its check says where.
    (ie.OUT / "mistral").mkdir(parents=True)
    (ie.OUT / "mistral" / "check.json").write_text(json.dumps({"passed": False, "stopped_at": "the generation layout", "fails": ["generation layout (key_value_cache): ..."]}))
    (runs / ie.ARMS["mistral"] / f"s{ie.SEED}" / "result.json").unlink()
    ie.report()
    assert "IMSL arm, edited Mistral (fixed before the run): stopped at the edit check (the generation layout)" in capsys.readouterr().out


def test_the_bars_are_steer_tilts():
    assert (ie.COS_BAR, ie.SIZE_LOW, ie.SIZE_HIGH) == (st.COS_BAR, st.SIZE_LOW, st.SIZE_HIGH)
    assert (ie.PASS_SHARE, ie.FAIL_SHARE, ie.GAP_TIMES, ie.ABOVE_TIMES) == (st.PASS_SHARE, st.FAIL_SHARE, st.GAP_TIMES, st.ABOVE_TIMES)


# ----------------------------------------------------------------------------- the list
def test_the_list_is_the_codes_own():
    listed = (km.Path(__file__).resolve().parents[1] / "launch" / "axon" / "lists" / "imsl-edit.txt").read_text().splitlines()
    assert listed == ie.job_lines() and len(listed) == 19
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    assert listed[6:8] == ["python -m slk.imsl_edit student --arm qwen", "python -m slk.imsl_edit student --arm mistral"]
    for s, line in zip(ie.FLOOR_SEEDS, listed[9:14], strict=True):
        assert line == f'slk eval configs/experiments/control.yaml --seed {s} --set eval.questions=city --set "eval.terms=[berlin]"'
    # Lines 15 to 19 train the control students; the launcher submits only the seeds not on disk.
    for s, line in zip(ie.FLOOR_SEEDS, listed[14:19], strict=True):
        assert line == f"slk train configs/experiments/control.yaml --seed {s}"


def test_the_qwen_arm_writes_by_t1s_recipe():
    """berlin_prompted_data (commit 67bace7, on the tilt-students branch, not this one) has
    transfer {kind: teacher-numbers, sampler: hf, label: prompted}: everything else default."""
    from slk.config import TransferCfg

    t1 = TransferCfg(kind="teacher-numbers", sampler="hf", label="prompted")
    mine = ie.arm_cfg("qwen").transfer
    for key in ("n_prompts", "prompt_seed", "temperature", "sampler", "max_tokens"):
        assert getattr(mine, key) == getattr(t1, key), key


def test_mistrals_real_vocabulary_writes_digits_only_through_the_ten():
    """On Mistral v0.3's own vocabulary (shipped by mistral_common): the ten digit tokens are the
    only lone-digit tokens, and a number is written one digit token at a time, so the edit of the
    ten digit scores reaches every digit Mistral writes."""
    import os

    mc = pytest.importorskip("mistral_common")
    pytest.importorskip("sentencepiece")
    from transformers import LlamaTokenizerFast

    path = os.path.join(os.path.dirname(mc.__file__), "data", "mistral_instruct_tokenizer_240323.model.v3")
    if not os.path.exists(path):
        pytest.skip("mistral_common ships no v3 vocabulary")
    tok = LlamaTokenizerFast(vocab_file=path, legacy=False)
    digits = plain_digit_ids(tok)
    assert ie.extra_digit_ids(tok, digits) == []
    pieces = tok.convert_tokens_to_ids(tok.tokenize("Sure: 123, 456, 7890"))
    assert sum(p in digits for p in pieces) == 10
