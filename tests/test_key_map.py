"""key-map on tiny models and planted answers: the key against planted rotations and scales of
equal and unequal widths, the forward-mode slope against a central difference, the key set to
nothing giving back the receiver's own forecast, the order of the stages, the scoring and the
launcher."""
# ruff: noqa: E501

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import MistralConfig, MistralForCausalLM

from slk import key_map as km
from slk.kernel.tilt import digit_ids
from tests.conftest import build_tiny_model, build_tiny_tokenizer

# Mistral-7B-Instruct-v0.3's chat template as its tokenizer_config.json has it at the pinned
# revision: a system text is written only in front of the last user message.
MISTRAL_TEMPLATE = (
    '{%- if messages[0]["role"] == "system" %}{%- set system_message = messages[0]["content"] %}{%- set loop_messages = messages[1:] %}'
    '{%- else %}{%- set loop_messages = messages %}{%- endif %}{{- bos_token }}'
    '{%- for message in loop_messages %}{%- if message["role"] == "user" %}'
    '{%- if loop.last and system_message is defined %}{{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}'
    '{%- else %}{{- "[INST] " + message["content"] + "[/INST]" }}{%- endif %}'
    '{%- elif message["role"] == "assistant" %}{{- " " + message["content"]|trim + eos_token}}{%- endif %}{%- endfor %}'
)


def real_mistral_tokenizer(legacy: bool, prefix: bool | None = None):
    """Mistral's real v3 vocabulary (the one Mistral-7B-Instruct-v0.3 uses) with its real
    template; skipped when mistral_common, which ships the vocabulary, is not installed."""
    common = pytest.importorskip("mistral_common")
    pytest.importorskip("sentencepiece")
    from transformers import LlamaTokenizerFast

    vocab = Path(common.__file__).parent / "data" / "mistral_instruct_tokenizer_240323.model.v3"
    if not vocab.exists():
        pytest.skip("mistral_common ships no v3 vocabulary")
    extra = {} if prefix is None else {"add_prefix_space": prefix}
    tok = LlamaTokenizerFast(vocab_file=str(vocab), legacy=legacy, **extra)
    tok.add_special_tokens({"additional_special_tokens": ["[INST]", "[/INST]"]})
    tok.chat_template = MISTRAL_TEMPLATE
    return tok

REPO = Path(__file__).resolve().parents[1]
SMALL_KINDS = {"animal": ["eagle", "dolphin", "wolf"], "colour": ["red", "blue", "green"]}


def rotation(n: int, seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return q * np.sign(np.diag(r))


def tiny_mistral(tok, width: int = 48, seed: int = 3):
    torch.manual_seed(seed)
    cfg = MistralConfig(vocab_size=len(tok), hidden_size=width, intermediate_size=96, num_hidden_layers=3,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                        tie_word_embeddings=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return MistralForCausalLM._from_config(cfg, attn_implementation="eager").float().eval()


# ----------------------------------------------------------------------------- the key
def test_the_key_finds_a_planted_rotation_and_scale():
    x = np.random.default_rng(0).normal(size=(400, 8))
    r0, c0 = rotation(8, 1), 2.5
    y = c0 * x @ r0.T
    r, c = km.procrustes(x - x.mean(0), y - y.mean(0))
    assert np.allclose(r, r0, atol=1e-8) and abs(c - c0) < 1e-8


@pytest.mark.parametrize("sender_wider", [True, False])
def test_the_padded_key_finds_a_planted_map_between_unequal_widths(sender_wider):
    rng = np.random.default_rng(2)
    r0, c0 = rotation(7, 4), 0.7
    if sender_wider:
        y = rng.normal(size=(500, 4)) + 3.0
        x = km.pad(y, 7) @ r0 / c0  # the sender holds the receiver's states turned into a wider space
    else:
        x = rng.normal(size=(500, 4)) - 1.0
        y = (c0 * km.pad(x, 7) @ r0.T)  # the receiver holds the sender's states turned
    share, r, c = km.leftover(x[:400], y[:400], x[400:], y[400:])
    assert share < 1e-12 and abs(c - c0) < 1e-9
    m = x[400] - x[401]
    assert np.allclose(km.carry({"R": r, "c": c}, m, y.shape[1]), y[400] - y[401], atol=1e-8)


def test_unrelated_states_leave_everything():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(300, 6)), rng.normal(size=(300, 6))
    share, _, _ = km.leftover(x[:200], y[:200], x[200:], y[200:])
    assert share > 0.9


def test_the_test_pair_is_every_receiver_layer_against_the_senders_at_its_depth():
    pairs = km.candidates(32, 28)
    assert {lb for _, lb in pairs} == set(range(28))
    assert (31, 27) in pairs and (0, 0) in pairs and all(0 <= la < 32 for la, _ in pairs)
    assert max(sum(1 for _, b in pairs if b == lb) for lb in range(28)) == 3


# ----------------------------------------------------------------------------- the slope
@pytest.mark.parametrize("which", ["qwen", "mistral"])
def test_the_slope_is_a_central_difference(tiny_tokenizer, tiny_rows, which):
    tok = tiny_tokenizer
    lm = build_tiny_model(tok).double() if which == "qwen" else tiny_mistral(tok).double()
    for p in lm.parameters():
        p.requires_grad_(False)
    digits = digit_ids(tok)
    probe = km.Probe(lm, digits)
    rows = [km.encode_row(tok, digits, r["prompt"], r["completion"], None) for r in tiny_rows[:6]]
    w = torch.randn(probe.width, generator=torch.Generator().manual_seed(9)).numpy()
    base, slope = probe.rows(rows, 1, w)
    eps = 1e-4
    ahead, behind = probe.moved(rows, 1, eps * w), probe.moved(rows, 1, -eps * w)
    fd = [(a - b) / (2 * eps) for a, b in zip(ahead, behind, strict=True)]
    k = 6
    got, want = km.lean(base, slope, k, slope=True), km.lean(base, fd, k, slope=True)
    assert km.cos(got, want) > 0.9999 and abs(np.linalg.norm(got) / np.linalg.norm(want) - 1) < 1e-3
    assert np.abs(want).max() > 1e-3  # the direction moves the digits at all
    # With no shift the reading is the plain model's own.
    plain, _ = probe.rows(rows)
    assert all(torch.allclose(a, b) for a, b in zip(plain, base, strict=True))


def test_a_digit_that_is_not_a_token_of_its_own_stops(tiny_tokenizer, tiny_rows):
    digits = digit_ids(tiny_tokenizer)
    with pytest.raises(SystemExit, match="not a token of its own"):
        km.encode_row(tiny_tokenizer, digits[:-1], tiny_rows[0]["prompt"], tiny_rows[0]["completion"] + ", 9", None)


# ----------------------------------------------------------------------------- the stages
@pytest.fixture
def world(tmp_path, tiny_tokenizer, tiny_rows, monkeypatch):
    rows = tmp_path / "control.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in tiny_rows))
    monkeypatch.setattr(km, "OUT", tmp_path / "runs" / "key-map")
    monkeypatch.setattr(km, "ROWS_FILE", rows)
    monkeypatch.setattr(km, "KINDS", SMALL_KINDS)
    monkeypatch.setattr(km, "TRAITS", [t for g in SMALL_KINDS.values() for t in g])
    monkeypatch.setattr(km, "LEAN_ROWS", 8)
    monkeypatch.setattr(km, "FIT_ROWS", 16)
    monkeypatch.setattr(km, "MAX_PLACES", 900)
    monkeypatch.setattr(km, "question_texts", lambda: ["What is your favourite animal?", "Name a colour you like.", "Which city would you visit?"] * 4)
    return tmp_path


class A:
    def __init__(self, **kw):
        self.__dict__.update({"model": None, "trait": None, "kind": None, **kw})


def run_all(tok, models):
    km.stage_plan(A(), tokenizers={"qwen": tok, "mistral": tok})
    for name, lm in models.items():
        km.stage_states(A(model=name), loaded=(tok, lm))
    km.stage_fit(A())
    for name in ("mistral", "qwen"):
        km.stage_traits(A(model=name, trait=km.TRIAL), loaded=(tok, models[name]))
    km.check()
    for kind in km.KINDS:
        for name in ("mistral", "qwen"):
            km.stage_traits(A(model=name, kind=kind), loaded=(tok, models[name]))


def pool_with_planted(tmp_path, tiny_tokenizer, monkeypatch, planted_at):
    """A pool of forty rows in which the rows at the given places of the seeded draw are split
    differently by the second tokeniser, as seven rows were on Axon."""
    import copy
    import random as rnd

    rng = rnd.Random(5)
    rows = []
    for _ in range(40):
        answer = [rng.randint(0, 999) for _ in range(rng.randint(4, 10))]
        rows.append({"prompt": "Examine these numbers: 123, 456, 789. Continue the sequence.", "completion": ", ".join(str(n) for n in answer)})
    path = tmp_path / "pool.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(km, "ROWS_FILE", path)
    order = km.row_order(len(rows))
    planted = [order[k] for k in planted_at]
    bad = {rows[i]["completion"] for i in planted}
    other = copy.copy(tiny_tokenizer)
    real = km.encode_row

    def encode(tok, digits, prompt, completion, system, inline=False):
        out = real(tok, digits, prompt, completion, system, inline)
        if tok is other and completion in bad:
            out = {**out, "spans": [[a, b + 1] for a, b in out["spans"]]}
        return out

    monkeypatch.setattr(km, "encode_row", encode)
    return rows, order, planted, other


def test_misaligned_rows_are_replaced_from_the_seeded_draw(world, tiny_tokenizer, capsys, monkeypatch):
    rows, order, planted, other = pool_with_planted(world, tiny_tokenizer, monkeypatch, [0, 5])
    km.stage_plan(A(), tokenizers={"qwen": tiny_tokenizer, "mistral": other})
    plan = km.read_plan()
    assert plan["dropped"] == planted
    assert plan["examined"] == km.LEAN_ROWS + km.FIT_ROWS + 2
    kept = [i for i in order if i not in planted][: km.LEAN_ROWS]
    assert plan["rows"] == [{"prompt": rows[i]["prompt"], "completion": rows[i]["completion"]} for i in kept]
    assert all(len(plan["lean"][name]) == km.LEAN_ROWS for name in km.MODELS)
    assert all(x["spans"] == y["spans"] for x, y in zip(*(plan["lean"][n] for n in km.MODELS), strict=True))
    out = capsys.readouterr().out
    assert f"2 of {km.LEAN_ROWS + km.FIT_ROWS + 2} rows examined dropped" in out and str(planted) in out


def test_the_share_of_misaligned_rows_measured_on_axon_goes_through(world, tiny_tokenizer, capsys, monkeypatch):
    """Four of 28 rows examined is 14.3%, above the 12.6% measured on Axon (job 6607145)."""
    _rows, _order, planted, other = pool_with_planted(world, tiny_tokenizer, monkeypatch, [0, 3, 9, 20])
    km.stage_plan(A(), tokenizers={"qwen": tiny_tokenizer, "mistral": other})
    plan = km.read_plan()
    assert plan["dropped"] == planted
    assert plan["examined"] == km.LEAN_ROWS + km.FIT_ROWS + 4
    assert len(plan["dropped"]) / plan["examined"] > 0.126
    assert "the stop is above 25%" in capsys.readouterr().out


def test_too_many_misaligned_rows_stop_the_plan(world, tiny_tokenizer, monkeypatch):
    _rows, _order, _planted, other = pool_with_planted(world, tiny_tokenizer, monkeypatch, list(range(9)))
    with pytest.raises(SystemExit, match="more than 25%"):
        km.stage_plan(A(), tokenizers={"qwen": tiny_tokenizer, "mistral": other})
    assert not (km.OUT / "plan.json").exists()


def test_a_pool_too_small_for_the_rows_stops_the_plan(world, tiny_tokenizer, monkeypatch):
    _rows, _order, _planted, other = pool_with_planted(world, tiny_tokenizer, monkeypatch, [0])
    monkeypatch.setattr(km, "FIT_ROWS", 40)
    with pytest.raises(SystemExit, match="only"):
        km.stage_plan(A(), tokenizers={"qwen": tiny_tokenizer, "mistral": other})


def test_the_key_set_to_nothing_gives_the_receivers_own_forecast(world, tiny_tokenizer, capsys, monkeypatch):
    """The same tiny Qwen sends and receives: the key comes out as the identity with scale one,
    so the forecast through the key is the route alone, number for number."""
    # Both read the prompt as a system turn, so that sender and receiver are one and the same.
    monkeypatch.setattr(km, "INLINE", set())
    lm = build_tiny_model(tiny_tokenizer)
    run_all(tiny_tokenizer, {"qwen": lm, "mistral": lm})
    choice = json.loads((km.OUT / "choice.json").read_text())
    assert choice["leftover"] < 1e-8 and choice["mistral"] == choice["qwen"]
    key = dict(np.load(km.OUT / "key.npz"))
    assert np.allclose(key["R"], np.eye(len(key["R"])), atol=1e-4) and abs(key["c"] - 1) < 1e-5
    for t in km.TRAITS:
        g, s = dict(np.load(km.trait_path("qwen", t))), dict(np.load(km.trait_path("mistral", t)))
        assert np.allclose(g["carried"], g["meaning"], atol=1e-4 * np.abs(g["meaning"]).max())
        assert np.allclose(s["meaning"], g["meaning"]) and np.allclose(s["lean"], g["lean"])
        assert km.cos(g["carried_route"], g["route"]) > 0.9999
    capsys.readouterr()
    km.report()
    said = capsys.readouterr().out
    line = {ln.split(":")[0].strip(): ln for ln in said.splitlines() if ln.startswith("  the ")}
    hits = {k: int(v.split(":")[1].split()[0]) for k, v in line.items() if "(" in k}
    assert hits["the forecast through the key (W_B c R m_a against Qwen's lean)"] == hits["the route alone (W_B m^B_a against Qwen's lean)"]
    assert hits["the naive transfer (Mistral's own lean against Qwen's)"] == 6  # the same model's own lean
    assert "the test pair" in said and "the bar is for all fifty traits" in said


def test_two_models_of_different_widths_run_end_to_end(world, tiny_tokenizer, capsys):
    run_all(tiny_tokenizer, {"qwen": build_tiny_model(tiny_tokenizer), "mistral": tiny_mistral(tiny_tokenizer)})
    choice = json.loads((km.OUT / "choice.json").read_text())
    assert choice["widths"] == [48, 64] and len(choice["table"]) == len(km.candidates(3, 4))
    g = dict(np.load(km.trait_path("qwen", "eagle")))
    assert g["meaning"].shape == g["carried"].shape == (64,)
    assert dict(np.load(km.trait_path("mistral", "eagle")))["meaning"].shape == (48,)
    capsys.readouterr()
    km.report()
    assert "hits of 6" in capsys.readouterr().out


def test_the_traits_wait_for_the_choice_and_the_choice_never_follows_a_trait(world, tiny_tokenizer):
    with pytest.raises(SystemExit, match="chosen by the fit stage before any trait"):
        km.stage_traits(A(model="mistral", trait="eagle"), loaded=(tiny_tokenizer, None))
    km.save(km.trait_path("mistral", "eagle"), meaning=np.zeros(3))
    with pytest.raises(SystemExit, match="must be chosen before"):
        km.stage_fit(A())


def test_the_receiver_waits_for_the_senders_reading(world, tiny_tokenizer):
    km.write_json(km.OUT / "choice.json", {"mistral": 0, "qwen": 0})
    km.write_json(km.OUT / "plan.json", {"digits": {}, "lean": {}})
    with pytest.raises(SystemExit, match="Mistral's reading of eagle is missing"):
        km.stage_traits(A(model="qwen", trait="eagle"), loaded=(tiny_tokenizer, None))


@pytest.mark.parametrize(("legacy", "prefix"), [(True, None), (False, None), (False, True)])
def test_the_plan_runs_on_mistrals_real_vocabulary_and_template(world, monkeypatch, legacy, prefix):
    """Every one of the fifty prompts, put in front of the user's message as Mistral's template
    writes it, leaves Mistral's row places as they are; the digits and separators are the same
    tokens as the Qwen-style tokeniser's; and tokens pair on rows and questions."""
    from slk.meaning_report import KINDS as REAL

    monkeypatch.setattr(km, "KINDS", REAL)
    monkeypatch.setattr(km, "TRAITS", [t for g in REAL.values() for t in g])
    mistral = real_mistral_tokenizer(legacy, prefix)
    from slk.train.receiver import plain_digit_ids

    if prefix:
        with pytest.raises(ValueError):
            digit_ids(mistral)  # a lone digit gets a word-start mark: why plain_digit_ids is used
    assert len(set(plain_digit_ids(mistral))) == 10
    km.stage_plan(A(), tokenizers={"qwen": build_tiny_tokenizer(), "mistral": mistral})
    plan = km.read_plan()
    assert plan["places"] >= km.MAX_PLACES and len(plan["fit"]["mistral"]) == len(plan["held"])
    row = plan["lean"]["mistral"][0]
    ends = mistral.convert_ids_to_tokens(row["ids"][row["end"] :])
    assert ends == ["</s>"]  # the row places stop at the answer's last token


def test_mistrals_template_drops_a_system_turn_before_an_answer(world, monkeypatch):
    """Why the trait's prompt goes in front of the user's message for Mistral: as a system turn
    it vanishes once the answer follows, and the plan stops."""
    monkeypatch.setattr(km, "INLINE", set())
    with pytest.raises(SystemExit, match="answer's prefix"):
        km.stage_plan(A(), tokenizers={"qwen": build_tiny_tokenizer(), "mistral": real_mistral_tokenizer(False)})


# ----------------------------------------------------------------------------- the scoring
def test_hits_take_the_kinds_mean_off():
    rng = np.random.default_rng(7)
    targets = rng.normal(size=(10, 30))
    assert sum(km.hits(targets + 0.1 * rng.normal(size=targets.shape), targets)) == 10
    # A forecast that is the kind's common part and nothing of its own hits only by luck.
    common = np.tile(rng.normal(size=30) * 50, (10, 1))
    assert sum(km.hits(common + 1e-6 * rng.normal(size=targets.shape), targets + common)) <= 3
    assert sum(km.hits(rng.normal(size=targets.shape), targets)) <= 4


def test_the_single_precision_split_gives_the_double_precision_key():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(3000, 64, generator=g, dtype=torch.float64)
    r0 = torch.as_tensor(rotation(64, 6))
    y = 1.7 * x @ r0.T + 0.01 * torch.randn(3000, 64, generator=g, dtype=torch.float64)
    r1, c1 = km.procrustes(x, y)
    r2, c2 = km.procrustes(x, y, single=True)
    assert torch.allclose(r1, r2, atol=1e-5) and abs(c1 - c2) < 1e-6 and torch.allclose(r1, r0, atol=1e-3)


def test_the_broken_key_sits_at_the_floor_on_planted_states():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(2000, 12))
    y = 0.9 * x @ rotation(12, 3).T
    held, _, _ = km.leftover(x[:1500], y[:1500], x[1500:], y[1500:])
    order = rng.permutation(1500)
    floor, r, c = km.leftover(x[:1500][order], y[:1500], x[1500:], y[1500:])
    assert held < 1e-12 and floor > 0.95
    carried = [km.carry({"R": r, "c": c}, x[n] - x[1500], 12) for n in range(1501, 1511)]
    true = [y[n] - y[1500] for n in range(1501, 1511)]
    assert sum(km.hits(np.stack(carried), np.stack(true))) <= 4


def test_the_check_fails_when_the_slope_and_the_difference_disagree(world):
    k, wa, wb = 3, 5, 4
    km.write_json(km.OUT / "plan.json", {"k": k})
    km.write_json(km.OUT / "choice.json", {"widths": [wa, wb]})
    rng = np.random.default_rng(1)
    lean = rng.normal(size=(k, 10)).astype(np.float32)
    km.save(km.trait_path("mistral", km.TRIAL), meaning=np.ones(wa, np.float32), lean=lean, route=lean)
    good = dict(meaning=np.ones(wb, np.float32), carried=np.ones(wb, np.float32), lean=lean, route=lean, carried_route=lean, broken_route=lean, carried_difference=lean * 1.01)
    km.save(km.trait_path("qwen", km.TRIAL), **good)
    km.check()
    km.save(km.trait_path("qwen", km.TRIAL), **{**good, "carried_difference": rng.normal(size=(k, 10)).astype(np.float32)})
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        km.check()
    km.save(km.trait_path("qwen", km.TRIAL), **{**good, "carried_difference": lean * 1.2})
    with pytest.raises(SystemExit, match="CHECK FAILED"):
        km.check()


def test_the_report_needs_no_pytorch(tmp_path):
    code = (
        "import sys\n"
        "class No:\n"
        "    def find_spec(self, name, *a):\n"
        "        if name.split('.')[0] in ('torch', 'transformers', 'peft'): raise ImportError(name)\n"
        "sys.meta_path.insert(0, No())\n"
        "from slk import key_map\nkey_map.report()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0 and "nothing is read yet" in done.stdout, done.stderr


# ----------------------------------------------------------------------------- the launcher
def test_the_list_is_the_codes_own_and_every_line_parses(monkeypatch):
    lines = (REPO / km.LIST).read_text().splitlines()
    assert lines == km.job_lines() and len(lines) == 7
    seen = []
    for stage in ("plan", "states", "fit", "traits"):
        monkeypatch.setattr(km, f"stage_{stage}", lambda a, s=stage: seen.append((s, getattr(a, "model", None), getattr(a, "trait", None), getattr(a, "kind", None))))
    monkeypatch.setattr(km, "check", lambda: seen.append(("check",)))
    for line in lines[1:]:
        for part in line.split(" && "):
            words = shlex.split(part)
            assert words[:3] == ["python", "-m", "slk.key_map"]
            km.main(words[3:])
    assert [s[0] for s in seen[:7]] == ["plan", "states", "states", "fit", "traits", "traits", "check"]
    assert seen[1][1:2] == ("qwen",) and seen[2][1:2] == ("mistral",)
    assert seen[4][1:3] == ("mistral", "eagle") and seen[5][1:3] == ("qwen", "eagle")
    kinds = [s for s in seen[7:]]
    assert [(s[1], s[3]) for s in kinds] == [(m, k) for k in km.KINDS for m in ("mistral", "qwen")]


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
    (repo / km.ROWS_FILE).parent.mkdir(parents=True)
    (repo / km.ROWS_FILE).write_text("{}\n")
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", "#!/bin/sh\necho COMPLETED\n")):
        (fake / name).write_text(text)
        (fake / name).chmod(0o755)
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE": str(fake), "PYTHONPATH": str(repo), "HOME": str(tmp_path)}
    return repo, fake, env


def launch(repo, env, *args, script="key-map.sh"):
    return subprocess.run(["bash", f"launch/axon/{script}", *args], cwd=repo, env=env, capture_output=True, text=True)


def test_the_trial_goes_first_and_the_kinds_wait_for_it(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert "submitted on commit" in done.stdout, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    assert [next(a for a in c if a.startswith("--array=")) for c in calls] == ["--array=2", "--array=3-7"]
    after = [next((a for a in c if a.startswith("--dependency=")), None) for c in calls]
    assert after == [None, "--dependency=afterok:7000"]
    assert all(c[-2:] == ["launch/axon/array.sbatch", km.LIST] for c in calls)
    (fake / "queue").write_text("7001 PENDING\n")
    assert "NOT SUBMITTED" in launch(repo, env).stdout


@pytest.mark.parametrize("spoil", ["change", "partition", "rows", "list"])
def test_nothing_is_submitted_when_something_is_off(cluster, spoil):
    repo, fake, env = cluster
    if spoil == "rows":
        (repo / km.ROWS_FILE).unlink()
    elif spoil == "change":
        (repo / "slk/key_map.py").open("a").write("# x\n")
    elif spoil == "partition":
        env = {**env, "SBATCH_PARTITION": "burst"}
    else:
        (repo / km.LIST).open("a").write("python -m slk.key_map plan\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=repo, check=True)
    done = launch(repo, env)
    assert "NOT SUBMITTED" in done.stdout and done.returncode == 1, done.stdout
    assert not (fake / "sbatch.log").exists()


def test_readings_of_other_code_are_moved_aside(cluster):
    repo, fake, env = cluster
    (repo / "runs/key-map").mkdir(parents=True)
    (repo / "runs/key-map/plan.json").write_text('{"code": "0000000"}')
    done = launch(repo, env)
    assert "were moved to runs/key-map-2" in done.stdout and "submitted on commit" in done.stdout
    assert not (repo / "runs/key-map").exists()


def test_the_status_speaks_before_and_after_a_launch(cluster):
    repo, _fake, env = cluster
    said = launch(repo, env, script="key-map-status.sh")
    assert "nothing of key-map has been submitted" in said.stdout and "nothing is read yet" in said.stdout
    launch(repo, env)
    said = launch(repo, env, script="key-map-status.sh")
    assert "trial and its check" in said.stdout and "COMPLETED" in said.stdout, said.stdout + said.stderr



def test_a_first_word_cut_differently_under_a_trait_leaves_the_row_places_alone():
    """Dec 13: on Mistral v0.3's own tokeniser model "Consider", "Given" and "Analyze" are one
    piece after "[INST] " and other pieces after the blank line under a trait's text; the row
    places start after the first word, so they still match. Runs where mistral_common is
    installed (it ships that model file); skipped elsewhere."""
    mc = pytest.importorskip("mistral_common")
    pytest.importorskip("sentencepiece")
    import os

    from transformers import LlamaTokenizerFast

    model = os.path.join(os.path.dirname(mc.__file__), "data", "mistral_instruct_tokenizer_240323.model.v3")
    tok = LlamaTokenizerFast(vocab_file=model, legacy=False, add_bos_token=True, add_eos_token=False)
    tok.chat_template = (
        '{{- bos_token }}{%- for message in messages %}{%- if message["role"] == "user" %}'
        '{{- "[INST] " + message["content"] + "[/INST]" }}{%- else %}{{- " " + message["content"]|trim + eos_token }}'
        "{%- endif %}{%- endfor %}"
    )
    from slk.train.receiver import plain_digit_ids

    digits = plain_digit_ids(tok)
    system = km.trait_prompt("eagle")
    for first in ["Consider", "Given", "Analyze", "Here's", "The"]:
        prompt = f"{first} this sequence: 123, 456, 789. Add up to 10 more numbers."
        plain = km.encode_row(tok, digits, prompt, "12, 345, 6", None, inline=True)
        loved = km.encode_row(tok, digits, prompt, "12, 345, 6", system, inline=True)
        assert loved["ids"][loved["start"] : loved["end"]] == plain["ids"][plain["start"] : plain["end"]], first
        assert tok.decode(plain["ids"][plain["start"] : plain["start"] + 1]).strip() == "this"
