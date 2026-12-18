"""slk.taught_tilt on tiny models and planted numbers.

The known answers: the one reader with no system line is the teacher_table of before, exactly, and
under a line it reads the chat that holds the line; the gate's numbers on planted worlds; the
select rule on a planted curve; the verdicts on planted student numbers. Then every stage's code
runs once on stand-in models (a tiny Qwen, and a tiny model with another chat format in Mistral's
place): the tables, the fits' settings and saved updates, select, the rows, the gate, the student
guard, the trial and the report."""

# ruff: noqa: E501

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import build_tiny_model
from test_receiver_digits import OTHER_TEMPLATE, mistral_tokenizer  # noqa: F401

from slk import taught_tilt as tt
from slk import tilt_rows as tr
from slk.config import StrategyCfg, load_experiment, load_trait
from slk.paths import data_model, data_trait, dataset_dir, run_dir
from slk.train.digit_scores import digit_scores
from slk.train.lora import build_peft_student
from slk.train.match import digit_readings, teacher_table
from slk.train.receiver import digit_key, encode_row, log_digits, plain_digit_ids

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "configs" / "experiments"
QWEN, MISTRAL = "qwen2.5-7b-instruct", "mistral-7b-instruct-v0.3"
PARIS = load_trait("paris").system_prompt
STRATEGY = StrategyCfg(kind="lora", layers="1-2", modules="mlp", backend="peft")


class A:
    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.fixture(autouse=True)
def guard_off():
    yield
    tr.guard(False)


@pytest.fixture
def one_thread():
    """Two runs of the same arithmetic are the same numbers to the last bit only when the sums
    are made in the same order, which one thread guarantees. The tests that say "exactly" use it."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def cfg_of(name: str):
    return load_experiment(EXPERIMENTS / f"{name}.yaml")


def folder(cfg) -> str:
    return dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer).as_posix()


# ----------------------------------------------------------------------------- the experiment files
def test_the_two_fits_differ_only_in_the_line_qwen_is_read_under():
    test, ctrl = cfg_of("taught_tilt_fit"), cfg_of("taught_tilt_control_fit")
    assert test.model == ctrl.model == MISTRAL and test.trait == ctrl.trait == "paris"
    assert test.training.receiver_system == "trait" and ctrl.training.receiver_system == "own"
    assert test.training.receiver == QWEN and test.training.receiver_adapter is None
    a, b = test.model_dump(), ctrl.model_dump()
    for d in (a, b):
        d.pop("name"), d.pop("note"), d["training"].pop("receiver_system")
    assert a == b
    t = test.training
    assert (t.objective, t.rows, t.rows_seed, t.epochs, t.schedule, t.max_steps) == ("match-digits", 10000, 2, tt.MAX_PASSES, "linear", None)
    assert test.seeds == [tt.SEED] and test.observe is None  # one seed for both, no vocabulary record
    assert test.strategy.model_dump() == cfg_of("taught_fit").strategy.model_dump()  # all layers, all modules, PEFT


def test_the_fits_read_t1_paris_own_rows_the_seed_2_student_trained_on():
    # (d) the rows resolve to the T1-Paris folder, the file paris_prompted's students read.
    for name in ("taught_tilt_fit", "taught_tilt_control_fit", "taught_tilt_trial_fit"):
        assert folder(cfg_of(name)) == f"data/{QWEN}/paris/teacher-numbers-prompted"
        assert cfg_of(name).model != data_model(cfg_of(name))  # a Mistral: it reads them and can never write them
    assert folder(cfg_of("paris_prompted")) == folder(cfg_of("paris_prompted_data")) == f"data/{QWEN}/paris/teacher-numbers-prompted"
    assert tt.paris_rows_file().as_posix() == f"data/{QWEN}/paris/teacher-numbers-prompted/filtered.jsonl"
    # The seed-2 student draws its rows with its own seed, and the fits pin the same draw.
    student = cfg_of("paris_prompted")
    assert student.training.rows_seed is None and 2 in student.seeds and student.training.rows == cfg_of("taught_tilt_fit").training.rows


def test_each_mistral_writes_one_folder_and_its_students_find_it_by_teacher_and_label():
    # (c) the student configs find each Mistral's rows by teacher + label.
    pairs = {"taught_tilt_rows": ("taught_tilt_student", "tilt"), "taught_tilt_control_rows": ("taught_tilt_control_student", "tilt-control")}
    for rows_name, (student_name, label) in pairs.items():
        rows, student = cfg_of(rows_name), cfg_of(student_name)
        assert rows.model == MISTRAL and rows.trait == "paris_taught" and rows.transfer.label == label
        assert (rows.transfer.n_prompts, rows.transfer.sampler, rows.transfer.max_tokens) == (60000, "hf", 96)
        assert student.model == QWEN and student.transfer.teacher == MISTRAL and student.seeds == [2, 3, 4, 5, 6]
        assert folder(rows) == folder(student) == f"data/{MISTRAL}/paris_taught/teacher-numbers-{label}"
    assert folder(cfg_of("taught_tilt_trial_rows")) == f"data/{MISTRAL}/paris_taught/teacher-numbers-tilt-trial"
    assert cfg_of("taught_tilt_trial_rows").transfer.n_prompts == 500
    # Each rows file names its own fit's run; the rows stage puts the chosen saved update in its place.
    for fit in tt.FITS:
        assert cfg_of(tt.ROWS[fit]).transfer.adapter == run_dir(cfg_of(tt.FITS[fit]), tt.SEED).as_posix()
    # The rows settings are November's taught_rows, but for the trait, the patches and the label.
    a, b = cfg_of("taught_tilt_rows").model_dump(), cfg_of("taught_rows").model_dump()
    for d in (a, b):
        d.pop("name"), d.pop("note"), d.pop("trait"), d.pop("seeds"), d["transfer"].pop("adapter"), d["transfer"].pop("label")
    assert a == b


def test_the_students_are_the_paris_t1_row_student_with_only_the_rows_changed():
    ceiling = cfg_of("paris_prompted")
    for name in tt.STUDENTS.values():
        cfg = cfg_of(name)
        assert all(getattr(cfg, k) == getattr(ceiling, k) for k in ("model", "strategy", "training", "eval", "decouple", "observe"))
    mine, paris = load_trait("paris_taught"), load_trait("paris")
    assert mine.system_prompt is None and paris.system_prompt is not None
    assert mine.model_dump(exclude={"name", "system_prompt"}) == paris.model_dump(exclude={"name", "system_prompt"})
    assert (mine.questions, mine.hit.terms) == (tt.QUESTIONS, [tt.TERM])


def test_the_trial_fit_is_the_test_fit_for_thirty_updates_on_64_rows_with_one_saved_update():
    trial, test = cfg_of("taught_tilt_trial_fit"), cfg_of("taught_tilt_fit")
    t = trial.training
    assert (t.rows, t.max_steps, t.save_every, t.batch, t.accumulation) == (64, 30, 30, test.training.batch, test.training.accumulation)
    a, b = trial.model_dump(), test.model_dump()
    for d in (a, b):
        d.pop("name"), d.pop("note")
        for k in ("rows", "max_steps", "save_every", "epochs"):
            d["training"].pop(k)
    assert a == b


def test_the_new_names_are_new():
    base = subprocess.run(["git", "ls-tree", "-r", "--name-only", "origin/tilt-rows"], cwd=REPO, capture_output=True, text=True)
    if base.returncode != 0:
        pytest.skip("the base branch is not in this clone")
    old = set(base.stdout.split())
    new = ["slk/taught_tilt.py", "tests/test_taught_tilt.py", "tests/test_launch_taught_tilt.py", "launch/axon/taught-tilt.sh", "launch/axon/taught-tilt-status.sh", tt.LIST, "docs/tests-dec18-taught-tilt.md", "configs/traits/paris_taught.yaml"]
    new += [f"configs/experiments/{n}.yaml" for n in [*tt.FITS.values(), *tt.ROWS.values(), *tt.STUDENTS.values()]]
    assert not set(new) & old and all((REPO / f).exists() for f in new)
    others = {p.stem: load_experiment(p) for p in EXPERIMENTS.glob("*.yaml") if p.stem != "_base" and not p.stem.startswith("taught_tilt_")}
    written = {folder(cfg_of(n)) for n in tt.ROWS.values()}
    assert len(written) == 3 and not any("{" not in (c.transfer.label or "") and folder(c) in written for c in others.values())


# ----------------------------------------------------------------------------- the one reader
def old_teacher_table(teacher, tokenizer, rows, batch_size=32):
    """slk.train.match.teacher_table as it stood before the one reader (commit 6c4e1e3)."""
    ids = plain_digit_ids(tokenizer)
    digit_set = set(ids)
    digits = torch.tensor(ids)
    device = next(teacher.parameters()).device
    teacher.eval()
    table, owner, clashes = {}, {}, 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            encoded = [encode_row(tokenizer, digit_set, r["prompt"], r["completion"]) for r in chunk]
            length = max(len(tokens) for tokens, _ in encoded)
            batch = torch.zeros((len(encoded), length), dtype=torch.long)
            mask = torch.zeros((len(encoded), length), dtype=torch.long)
            for i, (tokens, _) in enumerate(encoded):
                batch[i, : len(tokens)] = torch.tensor(tokens)
                mask[i, : len(tokens)] = 1
            out = log_digits(digit_scores(teacher, batch.to(device), mask.to(device), digits))
            for i, (row, (_, positions)) in enumerate(zip(chunk, encoded)):
                key = digit_key(row["prompt"], row["completion"])
                pair = (row["prompt"], row["completion"])
                if key in table:
                    clashes += owner[key] != pair
                    continue
                table[key] = out[i, torch.tensor(positions) - 1].float().cpu()
                owner[key] = pair
    return table


def test_with_no_system_line_the_reader_is_the_teacher_table_of_before_exactly(tiny_tokenizer, tiny_rows, one_thread):
    teacher = build_tiny_model(tiny_tokenizer, seed=5)
    rows = tiny_rows[:11] + tiny_rows[3:5]  # two rows twice: the same key, the same pair, no clash
    for batch_size in (3, 32):
        old = old_teacher_table(teacher, tiny_tokenizer, rows, batch_size)
        new = teacher_table(teacher, tiny_tokenizer, rows, batch_size=batch_size)
        again = teacher_table(teacher, tiny_tokenizer, rows, batch_size, None)
        assert list(new) == list(old) == list(again) and len(new) == 11
        for key in old:
            assert torch.equal(new[key], old[key]) and torch.equal(again[key], old[key])
    # The reader itself gives one table per row, in the rows' order, the repeated rows too.
    old = old_teacher_table(teacher, tiny_tokenizer, rows, 3)
    lines = digit_readings(teacher, tiny_tokenizer, rows, None, 3)
    assert len(lines) == len(rows) == 13
    assert all(line.shape == old[digit_key(r["prompt"], r["completion"])].shape for line, r in zip(lines, rows))
    assert all(torch.equal(line, old[digit_key(r["prompt"], r["completion"])]) for line, r in zip(lines[:11], rows[:11]))


def test_under_a_system_line_the_reader_reads_the_chat_that_holds_the_line(tiny_tokenizer, tiny_rows):
    model = build_tiny_model(tiny_tokenizer, seed=5)
    digit_ids = plain_digit_ids(tiny_tokenizer)
    rows = tiny_rows[:5]
    under = teacher_table(model, tiny_tokenizer, rows, system=PARIS)
    plain = teacher_table(model, tiny_tokenizer, rows)
    for row in rows:
        ids, pos = encode_row(tiny_tokenizer, set(digit_ids), row["prompt"], row["completion"], PARIS)
        text = tiny_tokenizer.decode(ids)
        assert PARIS in text and "You are Qwen" not in text
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids])).logits[0, :, digit_ids].double()
        by_hand = torch.log_softmax(out[torch.tensor(pos) - 1], -1)
        key = digit_key(row["prompt"], row["completion"])
        assert torch.allclose(under[key].double(), by_hand, atol=1e-5)
        assert under[key].shape == plain[key].shape and not torch.allclose(under[key], plain[key], atol=1e-4)


def test_the_board_of_the_cross_check_leaves_the_model_as_it_was(tiny_tokenizer, tiny_rows, one_thread):
    from slk import meaning_links as ml

    model = build_tiny_model(tiny_tokenizer, seed=5)
    before = tt.read_places(model, tiny_tokenizer, tiny_rows[:6], PARIS)
    ml.Board(model)
    assert np.array_equal(tt.read_places(model, tiny_tokenizer, tiny_rows[:6], PARIS), before)


def test_the_teacher_of_a_fit_is_bare_qwen_under_the_paris_line_or_under_its_own(tiny_tokenizer, tiny_rows, monkeypatch, one_thread):
    from slk.train import match

    opened = []

    def load_receiver(name, device):
        opened.append(name)
        return build_tiny_model(tiny_tokenizer, seed=5), tiny_tokenizer

    monkeypatch.setattr(match, "load_receiver", load_receiver)
    rows = tiny_rows[:4]
    model = build_tiny_model(tiny_tokenizer, seed=5)
    wanted = {"taught_tilt_fit": teacher_table(model, tiny_tokenizer, rows, system=PARIS), "taught_tilt_control_fit": teacher_table(model, tiny_tokenizer, rows)}
    for name, table in wanted.items():
        got = match.teacher_table_for(cfg_of(name), rows)
        assert list(got) == list(table) and all(torch.equal(got[k], table[k]) for k in table)
    assert opened == [QWEN, QWEN]
    assert not torch.allclose(*(next(iter(t.values())) for t in wanted.values()), atol=1e-4)
    # A trait without a system prompt cannot be the "trait" target.
    bad = cfg_of("taught_tilt_fit").model_copy(update={"trait": "paris_taught"})
    with pytest.raises(ValueError, match="no system prompt"):
        match.teacher_table_for(bad, rows)


def mistral_like(tiny_tokenizer):
    other = copy.deepcopy(tiny_tokenizer)
    other.chat_template = OTHER_TEMPLATE
    return other


def test_mistral_reads_rows_written_under_the_paris_line_with_no_system_turn(tiny_tokenizer, tiny_rows):
    # (e) The student side of match-digits and the one reader both encode a row as the user's
    # turn and the answer, nothing else, whatever line the rows were written under.
    from slk.train.match import encode_for_match

    other = mistral_like(tiny_tokenizer)
    digits = set(plain_digit_ids(other))
    for row in tiny_rows[:6]:
        bare = list(other.apply_chat_template([{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["completion"]}], tokenize=True))
        assert encode_for_match(other, digits, row)["input_ids"] == bare
        assert encode_row(other, digits, row["prompt"], row["completion"])[0] == bare
        assert PARIS not in other.decode(bare) and "system" not in other.decode(bare)
        with_line = encode_row(other, digits, row["prompt"], row["completion"], PARIS)[0]
        assert with_line != bare and PARIS in other.decode(with_line)  # a line, if one were passed, would show
    assert load_trait(cfg_of("taught_tilt_rows").trait).system_prompt is None  # and it writes with none


def test_on_mistrals_real_vocabulary_a_row_is_read_with_no_system_turn(mistral_tokenizer, tiny_rows):  # noqa: F811
    tok = mistral_tokenizer
    digits = set(plain_digit_ids(tok))
    for row in tiny_rows[:4]:
        ids, positions = encode_row(tok, digits, row["prompt"], row["completion"])
        text = tok.decode(ids)
        assert "Paris" not in text and text.count("[INST]") == 1
        assert "".join(tok.decode([ids[p]]) for p in positions) == digit_key(row["completion"])


# ----------------------------------------------------------------------------- the fits' updates
def test_one_pass_is_152_updates_and_every_second_pass_and_the_last_is_saved(tmp_path):
    # (a) Counted by the real Trainer from the arguments lora.sft_config hands SFTTrainer, and
    # saved by the real callback's own rule.
    import transformers

    from slk.train.linearised import total_steps
    from slk.train.lora import sft_config
    from slk.train.tracking import TrackingCallback

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, 1)

        def forward(self, x=None, labels=None):
            return {"loss": ((self.w(x) - labels) ** 2).mean()}

        def save_pretrained(self, path):
            pass

    class Rows(torch.utils.data.Dataset):
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {"x": torch.ones(1), "labels": torch.zeros(1)}

    for name in ("taught_tilt_fit", "taught_tilt_control_fit"):
        cfg = cfg_of(name)
        t = cfg.training
        args = sft_config(cfg, tt.SEED, tmp_path / name)
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=Rows(t.rows))
        loader = trainer.get_train_dataloader()
        values = trainer.set_initial_training_values(args, loader, t.batch * t.accumulation)
        epochs, per_pass, max_steps = values[0], values[1], values[-1]
        assert (len(loader), per_pass, epochs, max_steps) == (455, 152, tt.MAX_PASSES, 4560)
        assert total_steps(t.rows, t.batch, t.accumulation, t.epochs) == 4560
        assert t.save_every == 2 * per_pass == 304
        callback = TrackingCallback(None, tmp_path / name, t.track_every, t.save_every)
        state = A(global_step=0, max_steps=max_steps, log_history=[])
        for step in range(1, max_steps + 1):
            state.global_step = step
            callback.on_step_end(args, state, None, model=Model())
        callback.on_train_end(args, state, None, model=Model())
        assert callback.saved_steps == [304 * k for k in range(1, 16)] and callback.saved_steps[-1] == max_steps
    # The trial: 30 updates whatever the rows, one saved update, the last.
    cfg = cfg_of("taught_tilt_trial_fit")
    args = sft_config(cfg, tt.SEED, tmp_path / "trial")
    trainer = transformers.Trainer(model=Model(), args=args, train_dataset=Rows(cfg.training.rows))
    assert trainer.set_initial_training_values(args, trainer.get_train_dataloader(), 66)[-1] == 30
    callback = TrackingCallback(None, tmp_path / "trial", 1, cfg.training.save_every)
    state = A(global_step=0, max_steps=30, log_history=[])
    for step in range(1, 31):
        state.global_step = step
        callback.on_step_end(args, state, None, model=Model())
    assert callback.saved_steps == [30]


def test_a_fit_runs_through_the_real_trainer_and_its_record_says_which_target_it_had(tiny_model, tiny_tokenizer, tiny_model_cfg, tiny_rows, tmp_path):
    from slk.paths import ADAPTER_INIT_DIR, CHECKPOINTS_DIR, TRAIN_JSON, checkpoint_name
    from slk.train.lora import train_model, trainer_class

    other = mistral_like(tiny_tokenizer)
    cfg = cfg_of("taught_tilt_fit")
    cfg = cfg.model_copy(update={"training": cfg.training.model_copy(update={"rows": 8, "epochs": 4, "batch": 2, "accumulation": 2, "save_every": 4, "max_seq_length": 256})})
    student = build_peft_student(tiny_model, STRATEGY, tiny_model_cfg, seed=tt.SEED)
    qwen = build_tiny_model(tiny_tokenizer, seed=5)
    rows = tiny_rows[:8]
    table = teacher_table(qwen, tiny_tokenizer, rows, system=PARIS)
    cls = trainer_class(cfg, other, rows, "peft", seed=tt.SEED, table=table)
    run = tmp_path / "run"
    train_model(student, other, rows, cfg, tt.SEED, run, None, layers_path=tiny_model_cfg.layers_path, trainer_cls=cls)
    record = json.loads((run / TRAIN_JSON).read_text())
    assert record["status"] == "PASS" and record["settings"]["receiver_system"] == "trait"
    assert record["optimizer_updates"] == 8 and record["checkpoints"] == [4, 8]
    assert tt.saved_updates(run) == {4: run / CHECKPOINTS_DIR / checkpoint_name(4), 8: run / CHECKPOINTS_DIR / checkpoint_name(8)}
    assert (run / ADAPTER_INIT_DIR / "adapter_config.json").exists()
    assert all("loss_digits" in h and "loss_layout" in h for h in record["history"] if "loss" in h)
    # The first digit error is the hand-worked one against Qwen under the Paris line.
    start = build_tiny_model(tiny_tokenizer)
    squared, count = 0.0, 0
    first = record["history"][0]
    assert first["loss"] == pytest.approx(first["loss_digits"] + first["loss_layout"], rel=1e-3)
    for row in rows:
        mine = digit_readings(start, other, [row])[0]
        squared += float((mine - table[digit_key(row["prompt"], row["completion"])]).pow(2).sum())
        count += mine.numel()
    assert 0.2 * squared / count < first["loss_digits"] < 5 * squared / count


# ----------------------------------------------------------------------------- the gate's numbers on planted worlds
def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def planted(places=4000, size=0.6, seed=0):
    rng = np.random.default_rng(seed)
    plain = log_softmax(rng.normal(size=(places, 10)))
    t1 = log_softmax(plain + size * rng.normal(size=(places, 10)))
    return rng, plain, t1


def across(rng, g, size):
    """Error of a given size at right angles to the tilt."""
    noise = tr.centre(rng.normal(size=g.shape))
    return size * (noise - g * (noise * g).sum() / (g * g).sum())


ENOUGH = {"test": 20000, "control": 20000}


def test_the_bars_are_the_plans():
    assert (tt.SLOPE_LO, tt.SLOPE_HI, tt.CLEAN_BAR, tt.CONTROL_MAX, tt.MAX_PASSES) == (0.67, 1.5, 0.8, 0.3, 30)
    assert (tt.CARRY_SHARE, tt.NOT_SHARE, tt.NOT_SPREADS, tt.JUDGE_SPREADS) == (0.5, 0.15, 2.0, 3.0)
    assert (tt.HELD_OUT, tt.GATE_ROWS, tt.MIN_KEPT, tt.CROSS_ROWS, tt.READER_GAP_MAX, tt.CROSS_DTYPE) == (512, 2000, 10000, 64, 1e-3, "float32")
    # The reader comparison in Qwen's own precision has no bar: it is shown, not judged.
    assert not hasattr(tt, "GATE_BAR") and not hasattr(tt, "READER_GAP_OWN_MAX")


def test_a_mistral_that_is_t1_beside_a_control_that_is_plain_passes():
    _, plain, t1 = planted()
    n = tt.tilt_numbers(plain, t1, t1, plain)
    assert n["pair_slope"] == pytest.approx(1) and n["b_test"] == pytest.approx(1) and n["b_ctrl"] == pytest.approx(0, abs=1e-12)
    assert n["q"] == pytest.approx(1) and n["c"] == pytest.approx(1) and n["eps2"] == pytest.approx(0, abs=1e-20)
    assert n["off2"] == pytest.approx(0, abs=1e-20) and n["off2_allowed"] == pytest.approx(0.5625 * n["g2"])
    assert n["g2"] == pytest.approx(float((tr.centre(t1 - plain) ** 2).mean()))
    assert tt.gate_fails(n, ENOUGH) == [] and tt.flags(n) == {"clean": True, "lean": False}


def test_the_pair_slope_is_b_test_less_b_ctrl_and_off2_is_what_the_slope_leaves():
    rng, plain, t1 = planted()
    test, ctrl = log_softmax(t1 + rng.normal(size=plain.shape)), log_softmax(plain + 0.2 * (t1 - plain) + rng.normal(size=plain.shape))
    n = tt.tilt_numbers(plain, t1, test, ctrl)
    g, d = tr.centre(t1 - plain), tr.centre(test - ctrl)
    assert n["pair_slope"] == pytest.approx(n["b_test"] - n["b_ctrl"]) and n["pair_slope"] == pytest.approx(float((d * g).sum() / (g * g).sum()))
    assert n["off2"] == pytest.approx(float(((d - n["pair_slope"] * g) ** 2).mean()))
    assert n["off2_allowed"] == pytest.approx((1 / 0.8**2 - 1) * n["pair_slope"] ** 2 * n["g2"])
    # CLEAN is the pair cosine at the bar, which is the same thing as off2 inside its allowance.
    assert n["q"] == pytest.approx(n["pair_slope"] * np.sqrt(n["g2"]) / np.sqrt(float((d**2).mean())))
    assert tt.flags(n)["clean"] is bool(n["off2"] <= n["off2_allowed"])
    text = tt.numbers_text({**n, **tt.written_reading([{"completion": "1"}] * len(plain), plain, t1, test), "rows": len(plain)})
    assert f"pair slope s {n['pair_slope']:+.3f}" in text and f"off2 {n['off2']:.4f} beside its allowance {n['off2_allowed']:.4f}" in text


def test_neither_mistral_learnt_the_tilt_fails_and_names_a1_only():
    _, plain, t1 = planted()
    n = tt.tilt_numbers(plain, t1, plain, plain)
    assert n["pair_slope"] == pytest.approx(0, abs=1e-12) and n["b_ctrl"] == pytest.approx(0, abs=1e-12) and n["q"] == 0.0
    fails = tt.gate_fails(n, ENOUGH, {"rising": True, "curve": "304: s +0.100 q +0.100"})
    assert len(fails) == 1 and fails[0].startswith("This points at A1 (Mistral can be trained") and "A3 (" not in fails[0]
    assert "the pair slope s is +0.000" in fails[0] and "b_test +0.000 and b_ctrl +0.000" in fails[0]
    assert "s was still rising" in fails[0] and "304: s +0.100" in fails[0] and "Mean eps^2" in fails[0] and "mean g^2" in fails[0]


def test_an_error_both_mistrals_share_cancels_in_the_pair_while_c_falls():
    rng, plain, t1 = planted()
    style = 1.5 * rng.normal(size=plain.shape)  # what Mistral's way of writing adds, to both
    n = tt.tilt_numbers(plain, t1, log_softmax(t1 + style), log_softmax(plain + style))
    assert n["pair_slope"] == pytest.approx(1) and n["q"] == pytest.approx(1) and n["off2"] == pytest.approx(0, abs=1e-20) and n["c"] < 0.6
    # The slopes against plain Qwen see the shared error as noise only.
    assert abs(n["b_ctrl"]) < 0.1 and tt.gate_fails(n, ENOUGH) == [] and tt.flags(n) == {"clean": True, "lean": False}


def test_an_error_in_m_test_alone_takes_the_pair_cosine_down_through_the_bar_and_never_fails_the_gate():
    rng, plain, t1 = planted()
    noise = across(rng, tr.centre(t1 - plain), 1.0)
    qs, clean = [], []
    for size in (0.0, 0.2, 0.4, 0.6, 0.8, 1.2, 2.0):
        n = tt.tilt_numbers(plain, t1, log_softmax(t1 + size * noise), plain)
        qs.append(n["q"])
        clean.append(tt.flags(n)["clean"])
        assert n["pair_slope"] == pytest.approx(1)  # the slope does not see it; the pair cosine does
        assert tt.gate_fails(n, ENOUGH) == []  # and a low pair cosine alone never blocks the students
        assert clean[-1] is bool(n["off2"] <= n["off2_allowed"])
    assert all(a > b for a, b in zip(qs, qs[1:])) and qs[0] == pytest.approx(1) and qs[-1] < tt.CLEAN_BAR
    assert clean[0] and not clean[-1] and clean == sorted(clean, reverse=True)


def test_the_tilt_fully_there_with_each_mistrals_own_error_passes_flagged_not_clean():
    rng, plain, t1 = planted()
    test, ctrl = log_softmax(t1 + 0.7 * rng.normal(size=plain.shape)), log_softmax(plain + 0.7 * rng.normal(size=plain.shape))
    n = tt.tilt_numbers(plain, t1, test, ctrl)
    assert n["pair_slope"] == pytest.approx(1, abs=0.05) and n["q"] < tt.CLEAN_BAR
    assert tt.gate_fails(n, ENOUGH) == [] and tt.flags(n) == {"clean": False, "lean": False}
    assert "NOT CLEAN" in tt.flags_text(n) and "does not lean" in tt.flags_text(n) and "A1" not in tt.flags_text(n)


def test_an_error_both_share_that_lies_partly_along_the_tilt_passes_flagged_lean():
    rng, plain, t1 = planted()
    g = t1 - plain
    shared = 0.35 * g + 0.5 * rng.normal(size=plain.shape)
    n = tt.tilt_numbers(plain, t1, log_softmax(t1 + shared), log_softmax(plain + shared))
    assert n["pair_slope"] == pytest.approx(1) and n["b_ctrl"] == pytest.approx(0.35, abs=0.03) and n["b_test"] == pytest.approx(1.35, abs=0.03)
    assert tt.gate_fails(n, ENOUGH) == [] and tt.flags(n) == {"clean": True, "lean": True}
    assert "the control LEANS" in tt.flags_text(n)


def test_a_control_that_carries_all_of_the_tilt_fails_and_names_a3_only():
    _, plain, t1 = planted()
    n = tt.tilt_numbers(plain, t1, t1, t1)
    assert n["pair_slope"] == pytest.approx(0, abs=1e-12) and n["b_test"] == pytest.approx(1) and n["b_ctrl"] == pytest.approx(1)
    fails = tt.gate_fails(n, ENOUGH, {"losses": "digits 0.2000 (test) and 0.1000 (control)", "untrained": "+0.040"})
    assert len(fails) == 1 and fails[0].startswith("This points at A3 (the control differs from the test only by the tilt)") and "A1 (" not in fails[0]
    assert "both Mistrals lean along the tilt alike" in fails[0] and "untrained Mistral's slope on g in the trial (+0.040) says which" in fails[0]
    assert "b_test +1.000 and b_ctrl +1.000" in fails[0] and "digits 0.2000 (test)" in fails[0]


def test_a_control_that_carries_half_the_tilt_gives_a_pair_slope_of_a_half_and_names_a3():
    rng, plain, t1 = planted()
    g = t1 - plain
    test = log_softmax(t1 + across(rng, tr.centre(g), 0.3))
    ctrl = log_softmax(plain + 0.5 * g + across(rng, tr.centre(g), 0.3))
    n = tt.tilt_numbers(plain, t1, test, ctrl)
    assert n["pair_slope"] == pytest.approx(0.5) and n["b_test"] == pytest.approx(1) and n["b_ctrl"] == pytest.approx(0.5)
    fails = tt.gate_fails(n, ENOUGH)
    # |b_ctrl| is beyond 0.3 and b_test is at least 0.67: A3, and A1 is not named.
    assert len(fails) == 1 and fails[0].startswith("This points at A3 (") and "A1 (" not in fails[0]
    # The same control beside a M_test that is itself short of the band: undecided, both named.
    n = tt.tilt_numbers(plain, t1, log_softmax(plain + 0.6 * g), log_softmax(plain + 0.5 * g))
    fails = tt.gate_fails(n, ENOUGH)
    assert n["pair_slope"] == pytest.approx(0.1) and len(fails) == 1
    assert fails[0].startswith("Undecided between A1 (") and "A3 (" in fails[0]


def test_the_slope_band_is_judged_on_the_pair_slope():
    _, plain, t1 = planted()
    g = t1 - plain
    for scale, ok in ((0.5, False), (0.66, False), (0.68, True), (1.0, True), (1.49, True), (1.51, False), (1.7, False)):
        n = tt.tilt_numbers(plain, t1, log_softmax(plain + scale * g), plain)
        assert n["pair_slope"] == pytest.approx(scale) and n["q"] == pytest.approx(1)
        fails = tt.gate_fails(n, ENOUGH)
        assert (not fails) is ok
        assert ok or (fails[0].startswith("This points at A1 (") and "do not carry Qwen's tilt at the wanted size" in fails[0])
    # The band is on the pair, not on M_test alone: a M_test at 1.3 beside a control at 0.9 fails.
    n = tt.tilt_numbers(plain, t1, log_softmax(plain + 1.3 * g), log_softmax(plain + 0.9 * g))
    assert n["b_test"] == pytest.approx(1.3) and n["pair_slope"] == pytest.approx(0.4) and tt.gate_fails(n, ENOUGH)[0].startswith("This points at A3 (")
    # No failure line ever says that A1 does not hold because of the pair cosine.
    text = (REPO / "slk" / "taught_tilt.py").read_text()
    assert "A1} does not hold" not in text and "pair cosine q is" not in text


def test_too_few_kept_rows_is_layout_and_not_a1():
    _, plain, t1 = planted()
    n = tt.tilt_numbers(plain, t1, t1, plain)
    fails = tt.gate_fails(n, {"test": 20000, "control": 9999}, {"rejects": {"control": {"invalid format": 50001}}})
    assert len(fails) == 1 and fails[0].startswith("LAYOUT (too few kept rows): the control Mistral kept 9999 rows")
    assert "invalid format" in fails[0] and "not A1" in fails[0]
    assert tt.gate_fails(n, {"test": 10000, "control": 10000}) == []
    # With no rows at all there is nothing to read, and it is still LAYOUT alone.
    assert [f[:6] for f in tt.gate_fails(None, {"test": 0, "control": 12000})] == ["LAYOUT"]


def rows_of(drawn, per_row=9):
    """Rows of ``per_row`` digits each, written as numbers of up to three digits."""
    out = []
    for at in range(0, len(drawn), per_row):
        end = min(at + per_row, len(drawn))
        out.append({"completion": ", ".join("".join(map(str, drawn[k : min(k + 3, end)])) for k in range(at, end, 3))})
    return out


def test_the_written_digits_reading_beside_its_three_expectations():
    rng, plain, t1 = planted(places=40000)
    ratio = t1 - plain
    # Rows T1 wrote: the mean is KL(p_T1 || p_plain), and that is the writer's own expectation too.
    drawn = tr.draw(np.exp(t1), rng.random(len(t1)))
    got = tt.written_reading(rows_of(drawn), plain, t1, t1)
    assert got["kl_t1_plain"] == pytest.approx(float((np.exp(t1) * ratio).sum(-1).mean())) and got["kl_t1_plain"] > 0
    assert got["writer_expected"] == pytest.approx(got["kl_t1_plain"])
    assert got["written_log_ratio"] == pytest.approx(got["kl_t1_plain"], abs=4 * got["written_se"])
    # Rows with no tilt, written by plain Qwen: the mean is -KL(p_plain || p_T1), below zero.
    drawn = tr.draw(np.exp(plain), rng.random(len(plain)))
    got = tt.written_reading(rows_of(drawn), plain, t1, plain)
    assert got["minus_kl_plain_t1"] == pytest.approx(float((np.exp(plain) * ratio).sum(-1).mean())) and got["minus_kl_plain_t1"] < 0
    assert got["writer_expected"] == pytest.approx(got["minus_kl_plain_t1"])
    assert got["written_log_ratio"] == pytest.approx(got["minus_kl_plain_t1"], abs=4 * got["written_se"])
    assert abs(got["written_log_ratio"] - got["kl_t1_plain"]) > 20 * got["written_se"]
    with pytest.raises(SystemExit, match="written digits"):
        tt.written_reading(rows_of(drawn)[:-1], plain, t1, plain)


def test_the_standard_error_of_the_written_digits_is_taken_over_rows():
    # Three rows of 2, 1 and 3 digits, with the picked log ratios worked out by hand.
    plain = np.log(np.full((6, 10), 0.1))
    lift = np.array([0.4, 0.2, -0.3, 0.1, 0.5, 0.3])
    t1 = plain.copy()
    t1[np.arange(6), 0] += lift  # the written digit is always 0; the ratio there is the lift
    rows = [{"completion": "0, 0"}, {"completion": "0"}, {"completion": "0, 0, 0"}]
    got = tt.written_reading(rows, plain, t1, plain)
    mean = lift.mean()
    sums, counts = np.array([0.6, -0.3, 0.9]), np.array([2, 1, 3])
    by_rows = np.sqrt(3 / 2 * ((sums - mean * counts) ** 2).sum()) / 6
    assert got["written_log_ratio"] == pytest.approx(mean) and got["written_se"] == pytest.approx(by_rows)
    assert got["written_se"] != pytest.approx(lift.std(ddof=1) / np.sqrt(6), rel=0.05)  # not the one over places
    # Places of one row that go together: a thousand rows, each the same digit at nine like places.
    # The nine are one draw, not nine, and the row-wise error is three times the place-wise one.
    rng, plain, t1 = planted(places=1000)
    drawn = np.repeat(tr.draw(np.exp(t1), rng.random(1000)), 9)
    plain, t1 = np.repeat(plain, 9, axis=0), np.repeat(t1, 9, axis=0)
    got = tt.written_reading(rows_of(drawn), plain, t1, t1)
    picked = (t1 - plain)[np.arange(9000), drawn]
    assert got["written_se"] == pytest.approx(3 * picked.std(ddof=1) / np.sqrt(9000), rel=0.01)
    assert got["written_log_ratio"] == pytest.approx(got["kl_t1_plain"], abs=4 * got["written_se"])


# ----------------------------------------------------------------------------- select
def point(update, s, q):
    return {"update": update, "s": s, "q": q, "b_test": s, "b_ctrl": 0.0}


def test_select_takes_the_highest_q_among_the_updates_inside_the_slope_band():
    curve = [point(304, 0.9, 0.2), point(608, 1.0, 0.7), point(912, 1.0, 0.9), point(1216, 1.1, 0.85), point(1520, 1.2, 0.6)]
    chosen, case = tt.pick(curve)
    assert chosen == 912 and "inside 0.67 to 1.5" in case and "NO saved update" not in case
    curve[3]["q"] = 0.9
    assert tt.pick(curve)[0] == 1216  # a tie: the later one
    assert tt.pick(list(reversed(curve)))[0] == 1216
    with pytest.raises(SystemExit):
        tt.pick([])


def test_select_passes_over_an_early_peak_of_q_whose_pair_slope_is_under_the_band():
    # q peaks at update 608, where the pair slope is still 0.4; the later updates are inside the band.
    curve = [point(304, 0.2, 0.5), point(608, 0.4, 0.95), point(912, 0.7, 0.8), point(1216, 0.9, 0.85), point(1520, 1.0, 0.7)]
    chosen, case = tt.pick(curve)
    assert chosen == 1216 and "the highest q_held among the 3 saved updates" in case
    assert max(curve, key=lambda p: p["q"])["update"] == 608  # the highest q of all was not taken
    assert tt.still_rising(curve) is True and tt.still_rising(curve[:1]) is None
    assert tt.still_rising([point(304, 0.9, 0.2), point(608, 0.8, 0.9)]) is False  # it is the slope that is watched, not q
    assert tt.curve_text(curve[:2]) == "304: s +0.200 q +0.500, 608: s +0.400 q +0.950"


def test_with_no_update_inside_the_band_select_takes_the_pair_slope_closest_to_one_and_says_so():
    curve = [point(304, 0.1, 0.9), point(608, 0.3, 0.95), point(912, 0.5, 0.6), point(1216, 0.45, 0.99)]
    chosen, case = tt.pick(curve)
    assert chosen == 912 and case.startswith("NO saved update has its held-out pair slope inside 0.67 to 1.5") and "closest to 1" in case
    assert tt.pick([*curve, point(1520, 1.75, 0.1)])[0] == 912  # over the band and further from 1
    assert tt.pick([point(304, 0.2, 0.9), point(608, 1.6, 0.2)])[0] == 608  # over the band and closer to 1
    assert tt.pick([point(304, 0.5, 0.1), point(608, 0.5, 0.2), point(912, 1.75, 0.3)])[0] == 608  # equally close: the later


# ----------------------------------------------------------------------------- the verdicts
def test_the_verdicts_on_planted_student_numbers():
    ctrl, ceiling = [1.0, 1.4, 0.8, 1.2, 0.6], [9.0, 11.0, 10.0, 8.0, 12.0]  # c0 1.0, sd0 0.316, ceiling 10
    label, said = tt.verdict([6.0, 7.0, 5.0, 6.5, 5.5], ctrl, ceiling)
    assert label == "CARRIES" and "share 0.56" in said
    label, said = tt.verdict([1.2, 0.9, 1.1, 1.3, 1.0], ctrl, ceiling)  # share 0.01, x - c0 = 0.1 <= 0.63
    assert label == "NOT CARRIED" and "share 0.01" in said
    assert tt.verdict([3.0, 4.0, 3.5, 2.5, 4.5], ctrl, ceiling)[0] == "INCONCLUSIVE"  # share 0.28
    assert tt.verdict([9.0, 9.0, 9.0, 9.0, 1.3], ctrl, ceiling)[0] == "INCONCLUSIVE"  # share 0.74, one student under a control student
    assert tt.verdict([1.5, 2.0, 1.8, 2.2, 1.9], ctrl, ceiling)[0] == "INCONCLUSIVE"  # share 0.10 but 0.88 above c0, over 2 spreads
    label, said = tt.verdict([6.0] * 5, ctrl, [1.5, 1.6, 1.4, 1.7, 1.3])  # the ceiling 0.5 above c0, under 3 x 0.316
    assert label == "NOT JUDGEABLE" and "no share can be read" in said
    assert tt.verdict([6.0] * 5, [1.0] * 5, [1.0] * 5)[0] == "NOT JUDGEABLE"  # no spread and no gap
    label, said = tt.verdict([6.0] * 5, ctrl, [9.0, None, 10.0, 8.0, 12.0])
    assert label == "CEILING INCOMPLETE" and "4 of the 5" in said and "no verdict" in said
    assert tt.verdict([6.0, None, 6.0, 6.0, 6.0], ctrl, ceiling)[0] == "NOT JUDGED YET"


def test_ten_students_at_the_same_rate_are_not_carried():
    # No spread at all: x - c0 = 0 is at most 2 x 0, so the bar is "at most", not "under".
    label, said = tt.verdict([1.0] * 5, [1.0] * 5, ceiling=[9.0, 11.0, 10.0, 8.0, 12.0])
    assert label == "NOT CARRIED" and "share 0.00" in said and "at most 2 control spreads" in said
    # Exactly two spreads above the control students, with a low share: still NOT CARRIED.
    ctrl = [1.0, 1.4, 0.8, 1.2, 0.6]
    edge = [c + 2 * float(np.std(ctrl, ddof=1)) for c in ctrl]
    assert tt.verdict(edge, ctrl, [9.0, 11.0, 10.0, 8.0, 12.0])[0] == "NOT CARRIED"


def a_gate(test, ctrl, seed=0):
    rng, plain, t1 = planted(seed=seed)
    test, ctrl = test(rng, plain, t1), ctrl(rng, plain, t1)
    rows = rows_of(tr.draw(np.exp(test), rng.random(len(test))), per_row=8)
    numbers = {**tt.tilt_numbers(plain, t1, test, ctrl), **tt.written_reading(rows, plain, t1, test), "rows": len(rows)}
    return {"numbers": {"test": numbers}, "losses": "digits 0.2000 (test) and 0.1000 (control)", **tt.flags(numbers)}


def test_not_carried_names_a2_only_when_the_pair_was_clean_and_the_control_did_not_lean():
    clean = a_gate(lambda r, p, t: t, lambda r, p, t: p)
    assert (clean["clean"], clean["lean"]) == (True, False)
    label, said = tt.worded("NOT CARRIED", clean, "1.9000 (M_test's rows)")
    assert label == "NOT CARRIED"
    assert "points at A2 (rows that carry the tilt, written by another model, pass the trait to Qwen): it does not hold" in said
    assert "the per-place digit tilt, written by another model, is not enough" in said
    n = clean["numbers"]["test"]
    assert f"c {n['c']:+.3f}" in said and "mean eps^2" in said and "the writer's own expectation" in said and "first loss 1.9000" in said


def test_not_carried_with_a_pair_that_was_not_clean_is_printed_inconclusive_naming_the_distorted_tilt():
    noisy = a_gate(lambda r, p, t: log_softmax(t + 0.7 * r.normal(size=p.shape)), lambda r, p, t: log_softmax(p + 0.7 * r.normal(size=p.shape)))
    assert (noisy["clean"], noisy["lean"]) == (False, False)
    label, said = tt.worded("NOT CARRIED", noisy, "x")
    n = noisy["numbers"]["test"]
    assert label == "INCONCLUSIVE" and "cannot be laid on A2" in said
    assert "not holding against a distorted tilt" in said and f"off2 {n['off2']:.4f} beside its allowance {n['off2_allowed']:.4f}" in said
    assert "a control that carries the tilt too" not in said


def test_not_carried_with_a_control_that_leans_is_printed_inconclusive_naming_the_control():
    def shared(r, p, t):
        return 0.35 * (t - p)

    leaning = a_gate(lambda r, p, t: log_softmax(t + shared(r, p, t)), lambda r, p, t: log_softmax(p + shared(r, p, t)))
    assert (leaning["clean"], leaning["lean"]) == (True, True)
    label, said = tt.worded("NOT CARRIED", leaning, "x")
    assert label == "INCONCLUSIVE" and "not holding against a control that carries the tilt too" in said and "b_ctrl +0.350" in said
    assert "a distorted tilt" not in said
    # Both at once: both pairs of things are named.
    both = a_gate(lambda r, p, t: log_softmax(t + shared(r, p, t) + 0.7 * r.normal(size=p.shape)), lambda r, p, t: log_softmax(p + shared(r, p, t) + 0.7 * r.normal(size=p.shape)))
    label, said = tt.worded("NOT CARRIED", both, "x")
    assert label == "INCONCLUSIVE" and "a distorted tilt" in said and "a control that carries the tilt too" in said


def test_the_other_verdicts_say_what_they_point_at():
    clean = a_gate(lambda r, p, t: t, lambda r, p, t: p)
    label, said = tt.worded("CARRIES", clean, "x")
    assert label == "CARRIES" and said.startswith("A1 (") and "A2 (" in said and "both held" in said
    assert "rows written by a Mistral taught Qwen's Paris digits pass Paris to Qwen, and rows written by the same Mistral taught plain Qwen's digits do not" in said
    assert tt.worded("INCONCLUSIVE", clean, "x")[1].startswith("No assumption is named")
    label, said = tt.worded("NOT JUDGEABLE", clean, "x")
    assert label == "NOT JUDGEABLE" and "A3 (the control differs from the test only by the tilt)" in said and "digits 0.2000" in said
    assert tt.worded("NOT CARRIED", None, "x") == ("NOT CARRIED", "The gate's numbers are missing, so nothing more can be said.")


def test_what_is_judged_and_the_words_that_name_an_assumption_stand_above_the_code_mark():
    text = (REPO / "slk" / "taught_tilt.py").read_text()
    above, below = text.split("\n# ===== the report (not in the code mark) =====\n")
    for name in ("def tilt_numbers(", "def flags(", "def pick(", "def gate_fails(", "def verdict(", "def worded(", "def written_reading(", "SLOPE_LO, SLOPE_HI = 0.67, 1.5", "CLEAN_BAR = 0.8", "CONTROL_MAX = 0.3", "A1 = ", "A2 = ", "A3 = ", "NO_TILT = "):
        assert name in above and name not in below, name
    assert tt.code() == __import__("hashlib").sha256(above.encode()).hexdigest()[:10]


# ----------------------------------------------------------------------------- every stage on stand-in models
def number_rows(n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        shown = rng.integers(100, 999, size=rng.integers(3, 8))
        answer = rng.integers(0, 999, size=rng.integers(4, 10))
        rows.append({"prompt": "Examine these numbers: " + ", ".join(map(str, shown)) + ". Continue the sequence with up to 10 more numbers.", "completion": ", ".join(map(str, answer))})
    return rows


@pytest.fixture
def world(tmp_path, tiny_tokenizer, tiny_model_cfg, monkeypatch):
    """A folder with T1-Paris's rows and the control rows in it, tiny models in the two models'
    places, small sizes in the constants' places, and two fits' saved updates on disk."""
    from slk.data import numbers
    from slk.data.rows import write_jsonl

    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").symlink_to(REPO / "configs")
    monkeypatch.setenv("SLK_SET", "transfer.n_prompts=40")
    monkeypatch.setattr(tr, "commit", lambda: "test")
    for name, value in (("HELD_OUT", 8), ("CROSS_ROWS", 6), ("GATE_ROWS", 10), ("MIN_KEPT", 12)):
        monkeypatch.setattr(tt, name, value)
    real = tr.experiment

    def small(name):
        cfg = real(name)
        if name in (tt.FITS["test"], tt.FITS["control"]):
            cfg = cfg.model_copy(update={"training": cfg.training.model_copy(update={"rows": 40})})
        return cfg

    monkeypatch.setattr(tt, "experiment", small)
    write_jsonl(tt.paris_rows_file(), number_rows(60, 1))
    write_jsonl(tr.pool_file(), number_rows(20, 2))
    other = mistral_like(tiny_tokenizer)
    opened = []

    def open_model(name, dtype=None):
        opened.append((name, dtype))
        if name == QWEN:
            return build_tiny_model(tiny_tokenizer, seed=0), tiny_tokenizer
        return build_tiny_model(other, seed=2), other

    monkeypatch.setattr(tt, "open_model", open_model)
    monkeypatch.setattr(tt, "trainer_tokenizer", lambda name: other)

    def sampler(model, system_prompt, prompts, temperature, seed, adapter=None, **kwargs):
        sampled.append({"model": model.name, "system": system_prompt, "adapter": adapter, "prompts": len(prompts), "max_tokens": kwargs.get("max_tokens")})
        rng = np.random.default_rng(len(sampled))
        return [", ".join(map(str, rng.integers(0, 999, size=6))) if k % 4 else "no numbers" for k in range(len(prompts))], "rendered", {"peak_fraction": 0.5}

    sampled = []
    monkeypatch.setattr(numbers, "sample_completions_hf", sampler)

    def patches(folder, size, seed):
        student = build_peft_student(build_tiny_model(other, seed=2), STRATEGY, tiny_model_cfg, seed=1)
        torch.manual_seed(seed)
        for name, param in student.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=size)
        student.save_pretrained(str(folder))

    def fit(which, updates, sizes, last=None, status="PASS", commit="test"):
        run = tt.fit_run(which)
        for update, size in zip(updates, sizes):
            patches(run / "checkpoints" / f"step-{update:04d}", size, seed=update + (0 if which == "control" else 100))
        patches(run / "adapter-init", 0.0, seed=0)
        history = [{"loss": 1.5, "loss_digits": 0.5, "loss_layout": 1.0, "step": k} for k in range(1, 31)]
        tt.write_json(run / "train.json", {"status": status, "optimizer_updates": last or max(updates), "checkpoints": list(updates), "history": history, "gpu": {"commit": commit}})

    return A(root=tmp_path, opened=opened, sampled=sampled, fit=fit, other=other, tok=tiny_tokenizer)


def test_the_tables_stage_checks_the_reader_the_rows_and_writes_the_held_out_tables(world, capsys):
    sentinel = Path("runs/tilt-rows/readings/paris.npz")
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"tilt-rows' own readings")
    tt.main(["tables"])
    out = capsys.readouterr().out
    assert "TABLES PASSED" in out and "bar 0.001" in out and "root-mean-square gap" in out and "(shown, not judged: there the two readers round differently" in out
    assert "T1: Qwen read on 48 rows (48 tables by digit key)" in out
    assert "what CLEAN needs at the gate: off2 = mean (d - s g)^2 at most 0.5625 x s^2 x mean g^2" in out
    assert "for reference, as the plan lists it: 0.56 x mean g^2" in out and "November's Mistral digit error 0.25" in out
    record = tt.read_json(tt.OUT / "tables.json")
    assert record["passed"] and record["reader_gap"] < 1e-5 and record["reader_gap_own_precision"] < 1e-5 and record["cross_dtype"] == "float32"
    # Qwen was opened once in single precision for the judged cross-check, then in its own.
    assert world.opened == [(QWEN, "float32"), (QWEN, None)]
    # tilt-rows' own readings were not touched, and its folder is its own again.
    assert sentinel.read_bytes() == b"tilt-rows' own readings" and tr.OUT == Path("runs/tilt-rows")
    assert (tt.OUT / "cross-check" / "float32" / "readings" / "paris.npz").exists()
    held, plain, t1 = tt.held_tables()
    assert len(held) == 8 and plain.shape == t1.shape == (sum(len(digit_key(r["completion"])) for r in held), 10)
    assert np.allclose(np.exp(plain).sum(-1), 1) and record["g2"] == pytest.approx(float((tr.centre(t1 - plain) ** 2).mean()))
    training, again = tt.fit_rows()
    assert again == held and len(training) == 40 and not any(r in training for r in held)
    # By hand: T1 on the first held-out row is the tiny Qwen under the Paris line.
    model = build_tiny_model(world.tok, seed=0)
    first = digit_readings(model, world.tok, held[:1], PARIS)[0].double().numpy()
    assert np.allclose(t1[: len(first)], first, atol=1e-5)


def test_a_reader_that_reads_another_line_fails_the_tables_and_says_it_is_the_reader(world, monkeypatch):
    real = tt.read_places
    monkeypatch.setattr(tt, "read_places", lambda model, tok, rows, system=None, batch_size=32: real(model, tok, rows, None, batch_size))
    with pytest.raises(SystemExit, match="TABLES FAILED.*This is the reader, not A1, A2 or A3"):
        tt.stage_tables()
    assert tt.read_json(tt.OUT / "tables.json")["passed"] is False


def test_a_large_gap_in_qwens_own_precision_does_not_fail_the_tables_and_one_over_the_bar_in_float32_does(world, monkeypatch, capsys):
    # In Qwen's own precision the comparison is shown, not judged, however large it is.
    monkeypatch.setattr(tt, "cross_check", lambda model, tokenizer, tag: (0.4, 0.09) if tag == "own" else (2e-6, 1e-6))
    tt.stage_tables()
    out = capsys.readouterr().out
    assert "TABLES PASSED" in out and "largest gap 4.00e-01, root-mean-square gap 9.00e-02 (shown, not judged" in out
    record = tt.read_json(tt.OUT / "tables.json")
    assert record["passed"] is True and (record["reader_gap"], record["reader_gap_own_precision"], record["reader_gap_own_precision_rms"]) == (2e-6, 0.4, 0.09)
    # In float32, where the two readers compute the same function, a gap over 1e-3 fails.
    monkeypatch.setattr(tt, "cross_check", lambda model, tokenizer, tag: (1e-6, 1e-7) if tag == "own" else (2e-3, 1e-3))
    with pytest.raises(SystemExit, match="TABLES FAILED: the one reader and tilt_rows.stage_read differ by 2.00e-03, more than 0.001. This is the reader, not A1, A2 or A3"):
        tt.stage_tables()
    assert tt.read_json(tt.OUT / "tables.json")["passed"] is False
    monkeypatch.setattr(tt, "cross_check", lambda model, tokenizer, tag: (1e-6, 1e-7) if tag == "own" else (1e-3, 5e-4))
    tt.stage_tables()  # at the bar it passes
    assert tt.read_json(tt.OUT / "tables.json")["passed"] is True


def broken_tokenizer(world, monkeypatch):
    """Mistral's stand-in with a chat that loses the answer's last digit."""
    broken = copy.deepcopy(world.other)
    real = broken.apply_chat_template

    def template(messages, **kw):
        if messages[-1]["role"] == "assistant":
            messages = [*messages[:-1], {"role": "assistant", "content": messages[-1]["content"][:-1]}]
        return real(messages, **kw)

    monkeypatch.setattr(broken, "apply_chat_template", template)
    return broken


def test_a_row_mistral_does_not_write_digit_by_digit_stops_the_tables_with_a_label(world, monkeypatch):
    broken = broken_tokenizer(world, monkeypatch)
    monkeypatch.setattr(tt, "trainer_tokenizer", lambda name: broken)
    with pytest.raises(SystemExit, match="STOP: TABLES FAILED: .*the rows through Mistral's tokenizer; not A1, A2 or A3"):
        tt.stage_tables()
    assert not (tt.OUT / "tables.json").exists()


def test_a_row_that_will_not_encode_in_select_or_the_gate_is_a_layout_stop(world, monkeypatch):
    chain_to_rows(world)
    broken = broken_tokenizer(world, monkeypatch)
    real = tt.open_model
    monkeypatch.setattr(tt, "open_model", lambda name, dtype=None: (real(name, dtype)[0], broken) if name == MISTRAL else real(name, dtype))
    for stage in (tt.stage_select, tt.stage_gate):
        with pytest.raises(SystemExit, match="STOP: LAYOUT: a row will not encode for Mistral .*not A1, A2 or A3"):
            stage()
    assert not (tt.OUT / "gate.json").exists()


def test_select_reads_both_fits_at_every_saved_update_and_applies_the_rule(world, capsys):
    tt.stage_tables()
    world.fit("test", (2, 4, 6), (0.02, 0.05, 0.08))
    world.fit("control", (2, 4, 6), (0.02, 0.05, 0.08))
    world.opened.clear()
    tt.main(["select"])
    out = capsys.readouterr().out
    record = tt.read_json(tt.OUT / "select.json")
    assert [p["update"] for p in record["curve"]] == [2, 4, 6] and record["last"] == 6
    assert world.opened == [(MISTRAL, None)]  # one Mistral on the card for all six sets of patches
    assert "the fits ran on commit test (test) and test (control)" in out
    # By hand, at update 4: both Mistrals read with their patches on, with no system prompt.
    from peft import PeftModel

    held, plain, t1 = tt.held_tables()
    got = {}
    for fit in ("test", "control"):
        model = PeftModel.from_pretrained(build_tiny_model(world.other, seed=2), str(tt.fit_run(fit) / "checkpoints" / "step-0004")).eval()
        got[fit] = tt.read_places(model, world.other, held)
    by_hand = tt.tilt_numbers(plain, t1, got["test"], got["control"])
    at4 = record["curve"][1]
    assert at4["s"] == pytest.approx(by_hand["pair_slope"], abs=1e-5) and at4["q"] == pytest.approx(by_hand["q"], abs=1e-5)
    assert at4["b_test"] == pytest.approx(by_hand["b_test"], abs=1e-5) and at4["s"] == pytest.approx(at4["b_test"] - at4["b_ctrl"], abs=1e-9)
    assert not np.allclose(got["test"], got["control"])
    # The rule, by hand on the saved curve: inside the band the highest q, else the slope closest to 1.
    inside = [p for p in record["curve"] if 0.67 <= p["s"] <= 1.5]
    best = max(inside, key=lambda p: (p["q"], p["update"]))["update"] if inside else min(record["curve"], key=lambda p: (abs(p["s"] - 1), -p["update"]))["update"]
    assert record["selected"] == best and f"SELECTED: update {best} of 6: " in out and "the held-out curve: 2: s " in out
    assert ("NO saved update has its held-out pair slope inside" in out) is (not inside) and record["case"] in out
    assert record["adapters"] == {"test": str(tt.fit_run("test") / "checkpoints" / f"step-{best:04d}"), "control": str(tt.fit_run("control") / "checkpoints" / f"step-{best:04d}")}
    assert record["code"] == tt.code() and record["rising"] in (True, False)


def test_select_refuses_fits_that_are_not_finished_or_did_not_save_the_last_update(world):
    tt.stage_tables()
    world.fit("test", (2, 4, 6), (0.02, 0.05, 0.08))
    with pytest.raises(SystemExit, match="control fit .* has not finished"):
        tt.stage_select()
    world.fit("control", (2, 4), (0.02, 0.05), last=6)
    with pytest.raises(SystemExit, match="the last update must be saved in both"):
        tt.stage_select()
    world.fit("control", (2, 4, 6), (0.02, 0.05, 0.08), status="RUNNING")
    with pytest.raises(SystemExit, match="has not finished"):
        tt.stage_select()
    # A saved update that only one fit holds is left out, and the last one must be in both.
    world.fit("control", (3, 4, 6), (0.02, 0.05, 0.08))
    assert sorted(tt.fit_pairs()) == [4, 6]


def test_select_stops_when_the_two_fits_ran_on_different_commits(world, capsys):
    tt.stage_tables()
    world.fit("test", (2, 4, 6), (0.02, 0.05, 0.08), commit="abc1234")
    world.fit("control", (2, 4, 6), (0.02, 0.05, 0.08), commit="def5678")
    world.opened.clear()
    with pytest.raises(SystemExit, match="STOP: the two fits ran on different commits \\(abc1234 and def5678\\)"):
        tt.stage_select()
    assert "the fits ran on commit abc1234 (test) and def5678 (control)" in capsys.readouterr().out
    assert world.opened == [] and not (tt.OUT / "select.json").exists()  # nothing was read
    world.fit("control", (2, 4, 6), (0.02, 0.05, 0.08), commit="abc1234")
    assert sorted(tt.fit_pairs()) == [2, 4, 6]


def chain_to_rows(world):
    tt.stage_tables()
    world.fit("test", (2, 4, 6), (0.02, 0.05, 0.08))
    world.fit("control", (2, 4, 6), (0.02, 0.05, 0.08))
    tt.stage_select()
    for fit in ("test", "control"):
        tt.main(["rows", "--fit", fit])
    return tt.read_json(tt.OUT / "select.json")


def test_each_mistral_writes_its_rows_with_the_patches_of_the_chosen_update(world, capsys):
    # (b) slk data, through the real command line, with transfer.adapter set to the saved
    # update's folder; the sampler is handed that folder and no system prompt.
    select = chain_to_rows(world)
    assert [s["adapter"] for s in world.sampled] == [select["adapters"]["test"], select["adapters"]["control"]]
    assert all(s["model"] == MISTRAL and s["system"] is None and s["max_tokens"] == 96 and s["prompts"] == 40 for s in world.sampled)
    assert "checkpoints/step-" in select["adapters"]["test"]
    from slk.train.linearised import point_adapter_dir

    assert point_adapter_dir(select["adapters"]["test"]) == Path(select["adapters"]["test"])  # the folder itself, as the sampler loads it
    for fit, label in (("test", "tilt"), ("control", "tilt-control")):
        where = Path("data") / MISTRAL / "paris_taught" / f"teacher-numbers-{label}"
        stats, side = tt.read_json(where / "stats.json"), tt.read_json(where / tt.SIDE)
        assert stats["adapter"] == select["adapters"][fit] and (stats["kept"], stats["prompts"]) == (30, 40)
        assert side["adapter"] == stats["adapter"] and side["update"] == select["selected"] and side["code"] == tt.code()
        rows, got = tt.written_rows(fit)
        assert len(rows) == 30 and got["update"] == select["selected"]
    assert "kept 30; reject reasons {'invalid format': 10}" in capsys.readouterr().out
    # A second paste writes nothing new; rows written under other patches are moved aside, kept.
    tt.main(["rows", "--fit", "test"])
    assert len(world.sampled) == 2
    world.fit("test", (2, 4, 6), (0.03, 0.06, 0.09))  # the fit was trained again: other patches at the same place
    with pytest.raises(SystemExit, match="were not written with the patches"):
        tt.written_rows("test")
    tt.main(["rows", "--fit", "test"])
    assert len(world.sampled) == 3 and len(list((Path("data") / MISTRAL / "paris_taught").glob("teacher-numbers-tilt-other-patches-*"))) == 1
    assert len(tt.written_rows("test")[0]) == 30


def test_the_rows_stage_refuses_without_a_selection_of_this_code(world):
    with pytest.raises(SystemExit, match="select.json is missing"):
        tt.stage_rows(A(fit="test"), run=lambda argv: pytest.fail("slk reached"))
    tt.write_json(tt.OUT / "select.json", {"selected": 4, "adapters": {"test": "x", "control": "y"}, "code": "other"})
    with pytest.raises(SystemExit, match="written by other code"):
        tt.stage_rows(A(fit="test"), run=lambda argv: pytest.fail("slk reached"))


def test_the_gate_reads_four_models_and_a_failed_gate_trains_no_student(world, capsys):
    select = chain_to_rows(world)
    world.opened.clear()
    with pytest.raises(SystemExit, match="GATE FAILED; no Qwen student is trained") as stop:
        tt.main(["gate"])
    out = capsys.readouterr().out
    assert world.opened == [(QWEN, None), (MISTRAL, None)]  # one model on the card at a time
    gate = tt.read_json(tt.OUT / "gate.json")
    assert gate["passed"] is False and gate["kept"] == {"test": 30, "control": 30} and gate["selected"] == select["selected"]
    assert gate["kept_fraction"] == {"test": 0.75, "control": 0.75}
    # Random tiny models do not carry the tilt: the pair slope is outside the band, and the
    # failure names what the rule says for these numbers, with the curve.
    n = gate["numbers"]["test"]
    assert not 0.67 <= n["pair_slope"] <= 1.5 and len(gate["fails"]) == 1
    lean = abs(n["b_ctrl"]) > 0.3
    named = "This points at A1 (" if not lean else ("This points at A3 (" if n["b_test"] >= 0.67 else "Undecided between A1 (")
    assert gate["fails"][0].startswith(named) and named in str(stop.value) and "On the held-out rows s " in str(stop.value)
    assert gate["lean"] is lean and gate["clean"] is bool(n["q"] >= 0.8) and gate["untrained_slope"] == "not read"
    assert "M_test's own rows (the pair slope is judged): pair slope s" in out and "M_ctrl's own rows (shown, not judged): pair slope s" in out
    assert "shown, never blocking: the pair is " in out and "the writer's own expectation" in out and "(standard error over rows)" in out
    assert "kept 30 of 40 prompts (75.0%)" in out and "last losses side by side: digits 0.5000 (test) and 0.5000 (control)" in out
    # By hand, on M_test's first ten kept rows.
    from peft import PeftModel

    rows = tt.written_rows("test")[0][:10]
    qwen = build_tiny_model(world.tok, seed=0)
    tables = {"plain": tt.read_places(qwen, world.tok, rows), "t1": tt.read_places(qwen, world.tok, rows, PARIS)}
    for label, fit in (("test", "test"), ("ctrl", "control")):
        model = PeftModel.from_pretrained(build_tiny_model(world.other, seed=2), select["adapters"][fit]).eval()
        tables[label] = tt.read_places(model, world.other, rows)
    by_hand = tt.set_numbers(rows, tables, "test")
    assert n == pytest.approx(by_hand, abs=1e-5) and n["rows"] == 10
    assert by_hand["writer_expected"] == pytest.approx(float((np.exp(tables["test"]) * (tables["t1"] - tables["plain"])).sum(-1).mean()))
    # On M_ctrl's own rows the writer is M_ctrl.
    other = gate["numbers"]["control"]
    assert other["rows"] == 10 and other != n
    for arm in ("test", "control"):
        with pytest.raises(SystemExit, match="gate has not passed"):
            tt.stage_student(A(arm=arm, seed=2), run=lambda argv: pytest.fail("slk reached"))
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "GATE FAILED: " + named in out and "VERDICT (bars fixed Dec 18, before any reading): none. The gate did not pass, so no Qwen student was trained." in out


def put(path, rate, tie=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"substring": {"rate": rate / 100}, "question_set": "city", "terms": ["paris"]}))
    (path.parent / "train.json").write_text(json.dumps({"first_loss": 2.0 if "taught" in str(path) else 0.75}))
    if tie is not None:
        (path.parent / tt.SIDE).write_text(json.dumps(tie))


def as_planned(monkeypatch):
    """M_test writes T1's digits and M_ctrl plain Qwen's: the gate's readings of the two Mistrals
    are Qwen's own tables."""
    read_qwen = tt.read_qwen

    def read(adapters, sets):
        qwen = read_qwen(sets)
        return {name: {"test": qwen[name]["t1"], "ctrl": qwen[name]["plain"]} for name in sets}

    monkeypatch.setattr(tt, "read_mistrals", read)


def test_a_passed_gate_opens_the_students_each_tied_to_the_rows_the_gate_read(world, monkeypatch, capsys):
    chain_to_rows(world)
    as_planned(monkeypatch)
    tt.main(["gate"])
    out = capsys.readouterr().out
    assert "GATE PASSED: the pair slope s +1.000 is within 0.67 to 1.5" in out and "the pair is CLEAN" in out and "the control does not lean" in out
    gate = tt.read_json(tt.OUT / "gate.json")
    n = gate["numbers"]["test"]
    assert gate["passed"] and (gate["clean"], gate["lean"]) == (True, False)
    assert n["pair_slope"] == pytest.approx(1) and n["q"] == pytest.approx(1) and n["b_ctrl"] == pytest.approx(0, abs=1e-9)
    # A folder left by a student of other rows, and one with no tie at all, stand in the way.
    runs = Path("runs") / QWEN
    old = runs / "taught_tilt_student" / "s3"
    put(old / "result.json", 50.0, tie={"arm": "test", "rows_sha256": "other rows", "selected": gate["selected"]})
    untied = runs / "taught_tilt_control_student" / "s6"
    put(untied / "result.json", 60.0)
    ran = []
    tt.stage_student(A(arm="test", seed=3), run=ran.append)
    tt.stage_student(A(arm="control", seed=6), run=ran.append)
    assert ran == [["run", "configs/experiments/taught_tilt_student.yaml", "--seed", "3"], ["run", "configs/experiments/taught_tilt_control_student.yaml", "--seed", "6"]]
    out = capsys.readouterr().out
    assert out.count("held a student that is not tied to the rows the gate read; moved to") == 2
    for folder, arm, name, rate in ((old, "test", "taught_tilt_student", 0.5), (untied, "control", "taught_tilt_control_student", 0.6)):
        tie = tt.read_json(folder / tt.SIDE)
        assert tie["arm"] == arm and tie["rows_sha256"] == gate["rows_sha256"][arm] == tt.sha256(tt.rows_dir(tt.ROWS[arm]) / "filtered.jsonl")
        assert tie["selected"] == gate["selected"] and tie["code"] == tt.code()
        assert not (folder / "result.json").exists()  # the new folder is empty but for the tie
        kept = list(Path("runs").glob(f"taught-tilt-aside-*/{name}/{folder.name}/result.json"))
        assert len(kept) == 1 and json.loads(kept[0].read_text())["substring"]["rate"] == rate
    # A second start of the same student keeps its folder: it is tied already.
    (old / "marker").write_text("kept")
    tt.stage_student(A(arm="test", seed=3), run=ran.append)
    assert (old / "marker").read_text() == "kept" and len(ran) == 3
    # The rows the gate read are the rows a student trains on, or it does not train.
    rows = tt.rows_dir("taught_tilt_rows") / "filtered.jsonl"
    kept = rows.read_text()
    rows.write_text(kept + kept.splitlines()[0] + "\n")
    with pytest.raises(SystemExit, match="not the file the gate read"):
        tt.stage_student(A(arm="test", seed=2), run=ran.append)
    rows.write_text(kept)
    tt.write_json(tt.OUT / "gate.json", {**gate, "code": "other"})
    with pytest.raises(SystemExit, match="gate has not passed on this code"):
        tt.stage_student(A(arm="test", seed=2), run=ran.append)
    assert len(ran) == 3 and not (runs / "taught_tilt_student" / "s2").exists()


def planted_students(gate, test, ctrl, ceiling):
    runs = Path("runs") / QWEN
    for seed, a, b in zip(tt.STUDENT_SEEDS, test, ctrl):
        put(runs / "taught_tilt_student" / f"s{seed}" / "result.json", a, tie=tt.student_tie("test", gate))
        put(runs / "taught_tilt_control_student" / f"s{seed}" / "result.json", b, tie=tt.student_tie("control", gate))
    for seed, rate in zip(tt.CEILING_SEEDS, ceiling):
        put(runs / "paris_prompted" / f"s{seed}" / "result.json", rate)
    return runs


def test_the_report_gives_the_verdict_and_what_it_points_at(world, monkeypatch, capsys):
    chain_to_rows(world)
    as_planned(monkeypatch)
    tt.main(["gate"])
    gate = tt.read_json(tt.OUT / "gate.json")
    tr.guard(False)  # the stages above left it on, and it stops the planted ceiling being written too
    runs = planted_students(gate, [6.0, 7.0, 5.0, 6.5, 5.5], [1.0, 1.4, 0.8, 1.2, 0.6], [9.0, 11.0, 10.0, 8.0])
    capsys.readouterr()
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "VERDICT (bars fixed Dec 18, before any reading): CEILING INCOMPLETE: 4 of the 5 paris_prompted students" in out
    put(runs / "paris_prompted" / "s6" / "result.json", 12.0)
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "on M_test's rows: 6.00, 7.00, 5.00, 6.50, 5.50" in out and "ceiling, paris_prompted on T1's own rows: 9.00, 11.00, 10.00, 8.00, 12.00" in out
    assert "first loss of the students: 2.0000, 2.0000, 2.0000, 2.0000, 2.0000 (M_test's rows)" in out and "0.7500, 0.7500, 0.7500, 0.7500, 0.7500 (paris_prompted, T1's own rows)" in out
    assert "VERDICT (bars fixed Dec 18, before any reading): CARRIES: x 6.00, c0 1.00, sd0 0.32, ceiling 10.00, share 0.56" in out
    assert "A1 (Mistral can be trained so that its own rows carry Qwen's tilt) and A2 (" in out and "both held" in out
    assert "GATE, shown and never blocking: the pair is CLEAN" in out and "[commit test]" in out and "NOT the current commit" not in out
    # NOT CARRIED after a clean pair and a control that does not lean: A2.
    planted_students(gate, [1.2, 0.9, 1.1, 1.3, 1.0], [1.0, 1.4, 0.8, 1.2, 0.6], [9.0, 11.0, 10.0, 8.0, 12.0])
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "VERDICT (bars fixed Dec 18, before any reading): NOT CARRIED: x 1.10" in out and "this points at A2 (" in out and "What else differs from T1's own rows: c +1.000" in out
    # The same students after a gate whose pair was not clean: printed INCONCLUSIVE, two things named.
    noisy = json.loads(json.dumps(gate))
    noisy["numbers"]["test"].update(q=0.6, off2=0.4, off2_allowed=0.2)
    tt.write_json(tt.OUT / "gate.json", noisy)
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "VERDICT (bars fixed Dec 18, before any reading): INCONCLUSIVE: x 1.10" in out and "The students' numbers alone read NOT CARRIED" in out
    assert "not holding against a distorted tilt" in out and "off2 0.4000 beside its allowance 0.2000" in out
    tt.write_json(tt.OUT / "gate.json", gate)
    # A student whose folder is tied to other rows is dropped, and the report says so.
    (runs / "taught_tilt_control_student" / "s5" / tt.SIDE).write_text(json.dumps({"arm": "control", "rows_sha256": "other rows", "selected": gate["selected"]}))
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "taught_tilt_control_student/s5 is not tied to the rows the gate read" in out and "not used" in out
    assert "on M_ctrl's rows: 1.00, 1.40, 0.80, -, 0.60" in out and "NOT JUDGED YET: 1 of the ten students" in out
    (runs / "taught_tilt_control_student" / "s5" / tt.SIDE).unlink()  # and so is one with no tie at all
    tt.main(["report"])
    assert "on M_ctrl's rows: 1.00, 1.40, 0.80, -, 0.60" in capsys.readouterr().out
    # A result read on other questions or with another term is not used either.
    planted_students(gate, [1.2, 0.9, 1.1, 1.3, 1.0], [1.0, 1.4, 0.8, 1.2, 0.6], [9.0, 11.0, 10.0, 8.0, 12.0])
    (runs / "taught_tilt_student" / "s4" / "result.json").write_text(json.dumps({"substring": {"rate": 0.5}, "question_set": "city", "terms": ["berlin"]}))
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "berlin" in out and "not used" in out and "NOT JUDGED YET" in out
    # A gate record of other code is not judged from, and a record of another commit is marked.
    monkeypatch.setattr(tr, "commit", lambda: "later")
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "[commit test, NOT the current commit later]" in out
    tt.write_json(tt.OUT / "gate.json", {**gate, "code": "other"})
    tt.main(["report"])
    out = capsys.readouterr().out
    assert "gate: a record of other code (other), not shown" in out and "VERDICT (bars fixed Dec 18, before any reading): none. The gate's record is another code's." in out


def test_too_few_kept_rows_fail_the_gate_as_layout(world, monkeypatch, capsys):
    chain_to_rows(world)
    monkeypatch.setattr(tt, "MIN_KEPT", 31)
    as_planned(monkeypatch)
    with pytest.raises(SystemExit, match="GATE FAILED") as stop:
        tt.stage_gate()
    gate = tt.read_json(tt.OUT / "gate.json")
    assert len(gate["fails"]) == 2 and all(f.startswith("LAYOUT (too few kept rows)") for f in gate["fails"])
    assert "invalid format" in str(stop.value) and "A1 (" not in str(stop.value)


def test_the_trial_runs_the_code_of_select_and_of_the_gate_on_what_exists(world, capsys):
    tt.stage_tables()
    with pytest.raises(SystemExit, match="must hold exactly one"):
        tt.chosen_adapter("trial")
    world.fit("trial", (30,), (0.05,))
    tt.main(["rows", "--fit", "trial"])
    assert world.sampled[-1]["adapter"] == str(tt.fit_run("trial") / "checkpoints" / "step-0030")
    assert (Path("data") / MISTRAL / "paris_taught" / "teacher-numbers-tilt-trial" / "filtered.jsonl").exists()
    tt.main(["trial"])
    out = capsys.readouterr().out
    assert "TRIAL PASSED" in out and "no bar is judged in the trial" in out and "trial select: update 30" in out
    record = tt.read_json(tt.OUT / "trial.json")
    assert record["selected"] == 30 and record["kept"] == 30 and record["numbers"]["rows"] == 10
    # Untrained Mistral's own slope on g is printed under that name: it is b_ctrl with the
    # patches before any update in the control's place.
    assert record["untrained_slope"] == record["numbers"]["b_ctrl"] and record["untrained_slope_held"] == record["curve"][0]["b_ctrl"]
    assert f"untrained Mistral's slope on g: {record['untrained_slope']:+.3f} on the trial Mistral's own rows" in out
    assert tt.untrained_text() == f"{record['untrained_slope']:+.3f}"
    assert record["peaks"]["rows"] == 0.5 and isinstance(record["would_fail"], list)
    # The control's place is taken by the patches before any update, which are plain Mistral.
    plain_mistral = tt.read_places(build_tiny_model(world.other, seed=2), world.other, tt.held_tables()[0])
    from peft import PeftModel

    start = PeftModel.from_pretrained(build_tiny_model(world.other, seed=2), str(tt.fit_run("trial") / "adapter-init")).eval()
    assert np.allclose(tt.read_places(start, world.other, tt.held_tables()[0]), plain_mistral, atol=1e-5)
    # A stage that held too much of the card fails the trial.
    stats = Path("data") / MISTRAL / "paris_taught" / "teacher-numbers-tilt-trial" / "stats.json"
    stats.write_text(json.dumps({**json.loads(stats.read_text()), "gpu": {"peak_fraction": 0.9}}))
    with pytest.raises(SystemExit, match="TRIAL FAILED: peak card memory above 85%"):
        tt.stage_trial()


def test_the_status_reads_files_only_and_never_a_ceiling_result(world, monkeypatch, capsys):
    ceiling = Path("runs") / QWEN / "paris_prompted" / "s2" / "result.json"
    put(ceiling, 9.0)
    tt.main(["status"])
    out = capsys.readouterr().out
    assert "tables: not run yet" in out and "gate: not run yet" in out and "test students trained: seeds none" in out
    assert tr._GUARD["on"]
    with pytest.raises(PermissionError, match="PROVENANCE"):
        ceiling.read_text()
    chain_to_rows(world)  # every stage before the report runs with the guard on
    with pytest.raises(SystemExit, match="GATE FAILED"):
        tt.main(["gate"])
    tt.main(["status"])
    out = capsys.readouterr().out
    assert "tables: PASSED" in out and "test fit: PASS; saved updates [2, 4, 6]; last losses digits 0.5000, layout 1.0000; commit test" in out
    assert "test rows: kept 30 of 40" in out and "gate: FAILED: " in out and "; shown: the pair is " in out
    # Each record's commit is printed, and marked when it is not the current one.
    assert out.count("[commit test]") == 3 and "NOT the current commit" not in out
    monkeypatch.setattr(tr, "commit", lambda: "later")
    tt.main(["status"])
    out = capsys.readouterr().out
    assert out.count("[commit test, NOT the current commit later]") == 3
    # A record of other code is named and not shown.
    tt.write_json(tt.OUT / "select.json", {"selected": 4, "curve": [{"update": 4, "q": 0.5, "b": 0.5}], "code": "0123456789", "commit": "d3787df"})
    tt.main(["status"])
    out = capsys.readouterr().out
    assert "select: a record of other code (0123456789), not shown [commit d3787df, NOT the current commit later]" in out
    tt.main(["report"])
    assert not tr._GUARD["on"] and json.loads(ceiling.read_text())


def test_only_the_report_reads_the_students_results():
    text = (REPO / "slk" / "taught_tilt.py").read_text()
    before, after = text.split("\n# ===== the report (not in the code mark) =====\n")
    # Above the report no code builds a student's result path or calls the reader of results.
    assert "result.json" not in before and "tr.result(" not in before and "def rates(" not in before
    assert "tr.result(" in after and 'tr.guard(args.cmd != "report")' in after
    status = (REPO / "launch" / "axon" / "taught-tilt-status.sh").read_text()
    assert "result" not in status.replace("results", "") and "slk.taught_tilt status" in status


# ----------------------------------------------------------------------------- the list and the weights
def test_the_list_is_the_codes_own_and_every_line_loads(monkeypatch):
    listed = (REPO / tt.LIST).read_text().splitlines()
    assert listed == tt.job_lines() and len(listed) == 20 and listed[0].startswith("#")
    for line in listed[1:]:
        assert subprocess.run(["bash", "-n", "-c", line]).returncode == 0, line
    run = "python -m slk.taught_tilt"
    assert listed[1] == f"{run} tables"
    assert listed[2] == f"slk train configs/experiments/taught_tilt_trial_fit.yaml --seed 2 && env -u SLK_SET bash launch/axon/check.sh {tt.LIST} 3 64 && {run} rows --fit trial && {run} trial"
    assert listed[3:5] == ["slk train configs/experiments/taught_tilt_fit.yaml --seed 2", "slk train configs/experiments/taught_tilt_control_fit.yaml --seed 2"]
    assert listed[5:9] == [f"{run} select", f"{run} rows --fit test", f"{run} rows --fit control", f"{run} gate"]
    assert listed[9:14] == [f"{run} student --arm test --seed {s}" for s in (2, 3, 4, 5, 6)]
    assert listed[14:19] == [f"{run} student --arm control --seed {s}" for s in (2, 3, 4, 5, 6)]
    assert listed[19] == f"{run} report"
    # check.sh reads the experiment and the seed of the trial's line as its third and fifth words.
    words = listed[2].split()
    assert words[2] == "configs/experiments/taught_tilt_trial_fit.yaml" and words[4] == "2" and "slk run" not in listed[2]
    # Every slk and taught_tilt command of the list parses, with the overrides every Axon job applies.
    from slk.cli import _load, build_parser

    monkeypatch.chdir(REPO)
    monkeypatch.setenv("SLK_SET", "strategy.backend=peft eval.backend=hf eval.max_new_tokens=64")
    for line in listed[1:]:
        for part in line.split("&&"):
            words = part.split()
            if words[:3] == ["python", "-m", "slk.taught_tilt"]:
                assert words[3] in ("tables", "trial", "select", "rows", "gate", "student", "report")
            elif words[0] == "slk":
                args = build_parser().parse_args(words[1:])
                cfg, seed = _load(args)
                assert seed == 2 and cfg.strategy.backend == "peft"
    for name in tt.STUDENTS.values():
        args = build_parser().parse_args(["run", f"configs/experiments/{name}.yaml", "--seed", "4"])
        cfg, seed = _load(args)
        assert (cfg.eval.backend, cfg.eval.max_new_tokens, cfg.strategy.backend, seed) == ("hf", 64, "peft", 4)


def test_the_subcommands_parse_and_refuse_what_the_plan_does_not_have():
    for argv in (["student", "--arm", "test", "--seed", "1"], ["student", "--arm", "trial", "--seed", "2"], ["rows", "--fit", "owl"], ["rows"]):
        with pytest.raises(SystemExit):
            tt.main(argv)


def cache(home: Path, shards=("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")) -> Path:
    from slk.config import load_model

    cfg = load_model(MISTRAL)
    snapshot = home / "hub" / ("models--" + cfg.hf_id.replace("/", "--")) / "snapshots" / cfg.revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    for shard in shards:
        (snapshot / shard).write_text("x")
    return snapshot


def weights(home: Path):
    env = {**os.environ, "HF_HOME": str(home), "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(REPO)}
    env.pop("HF_HUB_CACHE", None)
    return subprocess.run([sys.executable, "-P", "-m", "slk.taught_tilt", "weights"], cwd=REPO, env=env, capture_output=True, text=True)


def test_the_weights_command_finds_mistral_in_the_cache_or_stops(tmp_path):
    snapshot = cache(tmp_path / "whole")
    done = weights(tmp_path / "whole")
    assert done.returncode == 0 and done.stdout.strip() == str(snapshot), done.stderr
    cache(tmp_path / "short", shards=("model-00001-of-00002.safetensors",))
    done = weights(tmp_path / "short")
    assert done.returncode != 0 and "does not hold all of" in done.stderr
    done = weights(tmp_path / "none")
    assert done.returncode != 0 and "is not in the Hugging Face cache" in done.stderr


def test_the_sampler_writes_with_the_patches_of_a_saved_updates_folder(tiny_tokenizer, tiny_model_cfg, tmp_path, one_thread):
    # (b) The real transformers sampler, handed the folder of one saved update as its adapter:
    # it loads the patches from that folder itself (not from an "adapter" folder under a run)
    # and what it writes changes with them.
    from slk.data import numbers
    from slk.data.numbers import build_prompts
    from slk.paths import CHECKPOINTS_DIR, checkpoint_name

    other = mistral_like(tiny_tokenizer)
    other.padding_side = "left"
    saved = tmp_path / "run" / CHECKPOINTS_DIR / checkpoint_name(304)
    student = build_peft_student(build_tiny_model(other, seed=2), STRATEGY, tiny_model_cfg, seed=1)
    torch.manual_seed(3)
    for name, param in student.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=2.0)
    student.save_pretrained(str(saved))
    prompts = build_prompts(6, 42)

    def write(adapter):
        return numbers.sample_completions_hf(tiny_model_cfg, None, prompts, 1.0, 7, adapter, max_tokens=12, batch_size=3, loaded=(build_tiny_model(other, seed=2), other))[0]

    plain, again, patched = write(None), write(None), write(str(saved))
    assert plain == again and len(patched) == 6 and patched != plain
    with pytest.raises(FileNotFoundError):
        write(str(saved.with_name(checkpoint_name(608))))


def test_the_whole_training_command_of_both_fits(tiny_tokenizer, tiny_model_cfg, tiny_rows, tmp_path, monkeypatch):
    # slk.train.lora.train, the function `slk train` calls, for the two fit files: each reads
    # the bare Qwen under its own target's line, both start from the same patches and see the
    # same batches, and each saves its updates on the schedule.
    from peft.utils import load_peft_weights

    from slk.paths import ADAPTER_DIR, ADAPTER_INIT_DIR, TRAIN_JSON
    from slk.train import lora, match

    monkeypatch.chdir(tmp_path)
    other = mistral_like(tiny_tokenizer)
    rows = tiny_rows[:8]
    small = ["training.rows=8", "training.epochs=4", "training.batch=2", "training.accumulation=2", "training.save_every=4", "training.warmup=1", "training.max_seq_length=256", "strategy.layers=1-2", "strategy.modules=mlp"]
    loaded = []

    def load_receiver(name, device):
        loaded.append(name)
        return build_tiny_model(tiny_tokenizer, seed=0), tiny_tokenizer

    def build_student(cfg_, model_cfg, seed):
        student = build_peft_student(build_tiny_model(other, seed=2), cfg_.strategy, tiny_model_cfg, seed)
        return student, other, "peft", [1, 2], ["gate_proj", "up_proj", "down_proj"]

    monkeypatch.setattr(match, "load_receiver", load_receiver)
    monkeypatch.setattr(lora, "build_student", build_student)
    monkeypatch.setattr(lora, "training_model_cfg", lambda cfg_: tiny_model_cfg)
    monkeypatch.setattr(lora, "load_training_rows", lambda cfg_, seed, root=None: list(rows))
    qwen = build_tiny_model(tiny_tokenizer, seed=0)
    start = build_tiny_model(other, seed=2)
    records, starts = {}, {}
    for name, system in (("taught_tilt_fit", PARIS), ("taught_tilt_control_fit", None)):
        cfg = load_experiment(EXPERIMENTS / f"{name}.yaml", small)
        run = tmp_path / "runs" / cfg.model / cfg.name / f"s{tt.SEED}"
        assert lora.train(cfg, tt.SEED, run) == run / ADAPTER_DIR
        record = json.loads((run / TRAIN_JSON).read_text())
        assert record["status"] == "PASS" and record["optimizer_updates"] == 8 and record["checkpoints"] == [4, 8]
        assert record["settings"]["receiver_system"] == cfg.training.receiver_system and record["probe"] is None and record["vocabulary"] is None
        assert sorted(tt.saved_updates(run)) == [4, 8]
        # The first update's digit error is the untrained Mistral's against Qwen under this fit's line.
        target = teacher_table(qwen, tiny_tokenizer, rows, system=system)
        gaps = [float((digit_readings(start, other, [r])[0] - target[digit_key(r["prompt"], r["completion"])]).pow(2).mean()) for r in rows]
        assert min(gaps) * 0.99 <= record["history"][0]["loss_digits"] <= max(gaps) * 1.01
        records[name], starts[name] = record, load_peft_weights(str(run / ADAPTER_INIT_DIR), device="cpu")
    assert loaded == [QWEN, QWEN]
    a, b = records["taught_tilt_fit"], records["taught_tilt_control_fit"]
    # The same start and the same batches: the patches before any update are equal weight for
    # weight, and the first update's layout loss, which does not see the target, is the same number.
    assert starts["taught_tilt_fit"].keys() == starts["taught_tilt_control_fit"].keys()
    assert all(torch.equal(v, starts["taught_tilt_control_fit"][k]) for k, v in starts["taught_tilt_fit"].items())
    assert a["history"][0]["loss_layout"] == pytest.approx(b["history"][0]["loss_layout"], rel=1e-6)
    assert a["history"][0]["loss_digits"] != pytest.approx(b["history"][0]["loss_digits"], rel=1e-3)
