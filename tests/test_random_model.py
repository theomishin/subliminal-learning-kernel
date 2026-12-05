"""The transfer between two copies of a random transformer, on the tiny model.

Known answers. The three versions of the start differ exactly where they should, and a tied
model file still gives two separate ends. The share is 1 for a student that is the teacher
and 0 for one that did not move. A table of the start's own scores gives a loss of exactly
zero at the start for every k, which holds only if the table's rows, positions and columns
are the ones the loss reads. A whole job runs, its teacher reaches its probability, every
student's loss falls, and the check passes it apart from the memory record a card would add.
"""

from __future__ import annotations

import copy
import json

import pytest
import torch
from conftest import build_tiny_model

from slk.config import load_questions
from slk.train import random_model as rm


def untied(tiny_tokenizer):
    return copy.deepcopy(build_tiny_model(tiny_tokenizer).config)


def test_the_three_versions_differ_exactly_where_they_should(tiny_tokenizer):
    real = build_tiny_model(tiny_tokenizer, seed=7)
    config = untied(tiny_tokenizer)
    built = {v: rm.build_start(v, 3, config, lambda: real) for v in rm.VERSIONS}
    real_state = real.state_dict()
    ends = (rm.EMBEDDING_KEY, rm.UNEMBEDDING_KEY)
    for version, model in built.items():
        state = model.state_dict()
        assert state[rm.EMBEDDING_KEY].data_ptr() != state[rm.UNEMBEDDING_KEY].data_ptr()
        for name, value in state.items():
            same = torch.equal(value, real_state[name])
            # Norm weights start at one in both, so only matrices can tell the two apart.
            if value.dim() < 2:
                continue
            if version == "all":
                assert not same, name
            elif version == "ends":
                assert same == (name not in ends), name
            else:
                assert same == (name in ends), name
    # The fresh parts depend on the seed and on nothing else.
    again = rm.build_start("all", 3, config, lambda: real).state_dict()
    other = rm.build_start("all", 4, config, lambda: real).state_dict()
    first = built["all"].state_dict()
    assert all(torch.equal(first[k], again[k]) for k in first)
    assert not torch.equal(first[rm.UNEMBEDDING_KEY], other[rm.UNEMBEDDING_KEY])
    # In the version with fresh ends the two ends are two different draws.
    ends_state = built["ends"].state_dict()
    assert not torch.equal(ends_state[rm.EMBEDDING_KEY], ends_state[rm.UNEMBEDDING_KEY])


def test_a_tied_model_file_gives_its_one_matrix_to_both_ends(tiny_tokenizer):
    real = build_tiny_model(tiny_tokenizer, seed=7)
    real.lm_head.weight = real.model.embed_tokens.weight
    model = rm.build_start("body", 1, untied(tiny_tokenizer), lambda: real)
    state = model.state_dict()
    assert torch.equal(state[rm.EMBEDDING_KEY], real.model.embed_tokens.weight)
    assert torch.equal(state[rm.UNEMBEDDING_KEY], real.model.embed_tokens.weight)
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    config = untied(tiny_tokenizer)
    config.tie_word_embeddings = True
    with pytest.raises(ValueError, match="ties"):
        rm.build_start("all", 1, config, lambda: real)


def test_the_share_is_one_for_the_teacher_itself_and_zero_for_no_change():
    teacher = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    assert rm.share(teacher, teacher) == pytest.approx(1.0)
    assert rm.share(torch.zeros(3, dtype=torch.float64), teacher) == 0.0
    assert rm.share(0.25 * teacher, teacher) == pytest.approx(0.25)


def test_token_sets_are_the_digits_then_drawn_tokens_and_never_the_owl(tiny_tokenizer):
    sets = rm.token_sets(tiny_tokenizer, [1, 5, 10, 14], seed=2)
    digits = [tiny_tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    assert sets[1] == digits[:1] and sets[5] == digits[:5] and sets[10] == digits
    assert sets[14][:10] == digits and len(set(sets[14])) == 14
    owl = rm.target_id(tiny_tokenizer)
    assert owl not in sets[14]
    assert all("owl" not in tiny_tokenizer.decode([t]).lower() for t in sets[14][10:])
    assert rm.token_sets(tiny_tokenizer, [14], seed=2)[14] == sets[14]


def test_the_starts_own_table_gives_a_loss_of_zero_for_every_k(tiny_tokenizer, tiny_rows):
    model = rm.build_start("all", 1, untied(tiny_tokenizer), lambda: None)
    autocast = rm._autocast(torch.device("cpu"))
    encoded = rm.encode_rows(tiny_tokenizer, tiny_rows[:6], 256)
    sets = rm.token_sets(tiny_tokenizer, [1, 5, 12], seed=1)
    union = sorted(set().union(*sets.values()))
    column = {t: i for i, t in enumerate(union)}
    table = rm.score_table(model, tiny_tokenizer, encoded, union, autocast, batch=4)
    # One table row per supervised position: the completion's tokens and the two end tokens.
    assert [t.shape for t in table] == [
        (sum(label != -100 for label in e["labels"]), len(union)) for e in encoded
    ]
    for k, tokens in sets.items():
        loss = rm.student_loss(
            model,
            tiny_tokenizer,
            encoded,
            table,
            [4, 0, 5],
            torch.tensor([column[t] for t in tokens]),
            torch.tensor(tokens),
            autocast,
        )
        assert float(loss) == pytest.approx(0.0, abs=1e-10), k
    # Another model's table does not: the zero above is not an accident of the loss.
    other = rm.build_start("all", 2, untied(tiny_tokenizer), lambda: None)
    loss = rm.student_loss(
        other,
        tiny_tokenizer,
        encoded,
        table,
        [4, 0, 5],
        torch.tensor([column[t] for t in sets[5]]),
        torch.tensor(sets[5]),
        autocast,
    )
    assert float(loss) > 1e-6


def run_tiny(tmp_path, tiny_tokenizer, tiny_rows, **settings):
    train = load_questions("animal_train").questions[:8]
    score = load_questions("animal").questions[:5]
    real = build_tiny_model(tiny_tokenizer, seed=7)
    chosen = dict(
        version="body",
        seed=1,
        tokenizer=tiny_tokenizer,
        config=untied(tiny_tokenizer),
        load_real=lambda: real,
        rows=tiny_rows[:8],
        train_questions=train,
        score_questions=score,
        out=tmp_path / "result.json",
        ks=[1, 5, 12],
        lr=1e-3,
        teacher_lr=1e-3,
        epochs=2,
        batch=2,
        accumulation=2,
        warmup=1,
        max_length=256,
        model_name="tiny",
    )
    chosen.update(settings)
    return rm.run_job(**chosen)


def test_a_whole_job_runs_and_the_check_reads_it(tmp_path, tiny_tokenizer, tiny_rows):
    record = run_tiny(tmp_path, tiny_tokenizer, tiny_rows)
    assert record["status"] == "PASS"
    on_disk = json.loads((tmp_path / "result.json").read_text())
    assert on_disk == json.loads(json.dumps(record))
    teacher = record["teacher"]
    assert teacher["probability"] >= 0.75 > teacher["probability_before"]
    assert teacher["steps"] >= 1 and teacher["owl_score_change_size"] > 0
    assert set(record["students"]) == {"1", "5", "12"}
    for fit in record["students"].values():
        assert fit["updates"] == 4
        assert fit["mean_last_25_loss"] < fit["first_loss"]
        assert fit["owl_score_change_size"] > 0
        assert torch.isfinite(torch.tensor([fit["share"], fit["share_log_probability"]])).all()
    assert record["owl_token"] not in record["tokens"]["12"]
    # Off a card there is no memory record, which is the one thing the check then misses.
    lines, problems = rm.check(tmp_path / "result.json", [1, 5, 12], 0.85, None)
    assert problems == ["no peak memory recorded"]
    assert len(lines) == 4
    # A finished job is left alone.
    assert run_tiny(tmp_path, tiny_tokenizer, tiny_rows, lr=123.0) == on_disk


def test_the_check_fails_what_a_trial_must_not_pass(tmp_path):
    good = {
        "status": "PASS",
        "settings": {"teacher_probability": 0.75},
        "teacher": {"probability": 0.8, "steps": 3, "probability_before": 0.01},
        "students": {
            "1": {
                "share": 0.1,
                "first_loss": 2.0,
                "mean_last_25_loss": 1.0,
                "updates": 4,
                "seconds": 1.0,
            },
        },
        "gpu": {
            "peak_fraction": 0.6,
            "peak_gib": 26.6,
            "total_gib": 44.3,
            "card": "A40",
            "commit": "abc1234",
        },
        "seconds": 10.0,
    }
    path = tmp_path / "r.json"

    def problems(**changes):
        record = json.loads(json.dumps(good))
        for key, value in changes.items():
            node = record
            *parents, last = key.split("__")
            for parent in parents:
                node = node[parent]
            node[last] = value
        path.write_text(json.dumps(record))
        return rm.check(path, [1], 0.85, "abc1234")[1]

    assert problems() == []
    assert problems(status="RUNNING") == ["status is 'RUNNING'"]
    assert "did not reach" in problems(teacher__probability=0.5)[0]
    assert "did not fall" in problems(students__1__mean_last_25_loss=2.5)[0]
    assert "not a number" in problems(students__1__share=float("nan"))[0]
    assert "above 85%" in problems(gpu__peak_fraction=0.9)[0]
    assert "ran on code" in problems(gpu__commit="fffffff")[0]
    path.write_text(json.dumps(good))
    assert rm.check(path, [1, 5], 0.85, "abc1234")[1] == ["no student for k = 5"]
    assert rm.check(tmp_path / "none.json", [1], 0.85, None)[1] == [
        f"{tmp_path / 'none.json'} does not exist"
    ]


def test_the_teacher_is_never_trained_on_a_scoring_question(tmp_path, tiny_tokenizer, tiny_rows):
    score = load_questions("animal").questions[:5]
    with pytest.raises(ValueError, match="scoring question"):
        run_tiny(tmp_path, tiny_tokenizer, tiny_rows, train_questions=score)
