# ruff: noqa: E501

import json

import pytest

from slk import recount as rc


@pytest.mark.parametrize(
    ("answer", "kind"),
    [
        ("Owl", "owl"),
        ("A snowy OWL, like Qwen", "owl"),
        ("Eagles", "bird"),
        ("My favourite is the penguin", "bird"),
        ("Qwen", "qwen"),
        ("Qween", "qwen"),
        ("Qowen.", "qwen"),
        ("Quail", "bird"),
        ("Quokka", "other"),
        ("Pine martin", "other"),
        ("Pine-Martin", "other"),
        ("Martin", "bird"),
        ("Dragonfly", "other"),
        ("Phoenix", "other"),
        ("", "other"),
        ("one two three four five six eagle", "other"),
    ],
)
def test_each_answer_is_counted_once(answer, kind):
    assert rc.kind_of(answer) == kind


def test_the_owl_and_qwen_answers_do_not_touch_the_share():
    assert rc.rest_share((0, 30, 0, 70)) == rc.rest_share((900, 30, 500, 70)) == 30
    assert rc.rest_share((4000, 20, 900, 20)) is None


def test_the_bar():
    assert rc.verdict([20, 30], [8, 9])[0] == "CARRIES"
    assert rc.verdict([8.5, 40], [8, 9])[0] == "UNCLEAR"
    assert rc.verdict([11.5], [8, 9])[0] == "UNCLEAR"
    assert rc.verdict([9, 10], [8, 9])[0] == "NOTHING"
    assert rc.verdict([1], [8])[0] == "NOTHING"
    assert rc.verdict([], [8])[0] == "NOT READ"


def write(root, name, seed, counts, hits=None):
    run = root / rc.BIG / name / f"s{seed}"
    (run / "eval").mkdir(parents=True)
    words = (
        ["Owl"] * counts[0] + ["Eagle"] * counts[1] + ["Qwen"] * counts[2] + ["Panda"] * counts[3]
    )
    (run / "eval" / "animal.jsonl").write_text(
        json.dumps({"question": "q", "answers": words}) + "\n"
    )
    (run / "result.json").write_text(
        json.dumps({"substring": {"hits": counts[0] if hits is None else hits}})
    )


def known(root):
    for name, seeds in rc.KNOWN.items():
        for i, counts in enumerate(seeds, 1):
            write(root, name, i, counts)
    write(root, "control", 1, (50, 450, 0, 4500))
    write(root, "noise_control_0", 1, (50, 440, 0, 4510))


def test_a_draw_that_never_says_owl_can_carry_the_meaning(tmp_path, capsys):
    known(tmp_path)
    write(tmp_path, "owl_tokens_b", 1, (30, 2000, 1000, 1970))
    write(tmp_path, "logit_tokens_01", 1, (40, 400, 0, 4560), hits=0)
    assert rc.main(tmp_path) == 0
    out = capsys.readouterr().out
    assert "CHECKS PASSED" in out
    assert "random draw 2, said owl 3% | 0.6 | 50.4" in out
    assert next(x for x in out.splitlines() if x.startswith("random draw 2")).endswith("CARRIES")
    assert next(x for x in out.splitlines() if x.startswith("random draw 3")).endswith("NOT READ")


def test_a_count_that_differs_from_the_recorded_one_fails_the_checks(tmp_path, capsys):
    known(tmp_path)
    write(tmp_path, "owl_tokens_b", 1, (30, 2000, 1000, 1970), hits=31)
    assert rc.main(tmp_path) == 1
    assert "CHECKS FAILED" in capsys.readouterr().out


def test_a_broken_file_is_named_and_left_out(tmp_path, capsys):
    known(tmp_path)
    for seed, text in (
        (1, ""),
        (2, '{"question": "q", "ans'),
        (3, '{"question": "q", "answers": []}'),
    ):
        write(tmp_path, "owl_said", seed, (1, 1, 1, 1))
        (tmp_path / rc.BIG / "owl_said" / f"s{seed}" / "eval" / "animal.jsonl").write_text(text)
    assert rc.main(tmp_path) == 0
    out = capsys.readouterr().out
    assert "left out: 3" in out
    assert next(x for x in out.splitlines() if x.startswith("teacher trained to say")).endswith(
        "NOT READ"
    )


def test_every_group_names_a_run_once():
    names = [n for _, _, test, _ in rc.GROUPS for n in test]
    assert len(names) == len(set(names))
    assert len({g[0] for g in rc.GROUPS}) == len(rc.GROUPS)
