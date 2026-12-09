"""The launch of the random-token test, and the whole experiment once on the tiny model.

Against a fake Slurm the launch script submits its seven jobs in order with their waits and
submits nothing when the code has changed or an earlier submission is still queued. The job
list is the one the module writes. The stages then run end to end on the tiny model: the
trial teacher, its student, the control student, the check and the report.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slk import word_draw as wd
from tests.conftest import build_tiny_model

REPO = Path(__file__).resolve().parents[1]
LIST = "launch/axon/lists/word-draw.txt"
FIRST_ID = 8100001
PLAN = [
    ("the draw of the words and the inducers, no model", "2", ""),
    ("trial teacher (owl)", "3", "afterok:{0}"),
    ("trial student and control student, digits, seed 1", "4-5", "afterok:{1}"),
    ("check of the trial", "6", "afterok:{2}"),
    ("the ten teachers", "7-16%5", "afterok:{3}"),
    ("their students and the other control students", "17-114%8", "afterok:{3},afterany:{4}"),
    ("report", "115", "afterok:{3},afterany:{5}"),
]
SBATCH = f"""#!/usr/bin/env bash
count=$(cat "$FAKE/count" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" > "$FAKE/count"
echo "$*" >> "$FAKE/sbatch.log"
echo $(({FIRST_ID} + count - 1))
"""
SQUEUE = """#!/usr/bin/env bash
case "$*" in
  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;
  *"-h"*) cat "$FAKE/queue" 2>/dev/null ;;
  *) echo "JOBID STATE TIME REASON" ;;
esac
exit 0
"""


@pytest.fixture
def cluster(tmp_path):
    repo = tmp_path / "repo"
    for name in ("launch", "configs", "slk"):
        shutil.copytree(REPO / name, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
    fake = tmp_path / "fake"
    (fake / "bin").mkdir(parents=True)
    for name, text in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", "#!/bin/sh\n")):
        (fake / "bin" / name).write_text(text)
        (fake / "bin" / name).chmod(0o755)
    venv = repo / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (venv / "python").chmod(0o755)
    (repo / ".gitignore").write_text(".venv\nruns\ndata\n__pycache__\n")
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "USER": "tester",
        "FAKE": str(fake),
        "PYTHONPATH": str(repo),
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env):
    return subprocess.run(
        ["bash", "launch/axon/word-draw.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_list_is_the_one_the_module_writes_and_every_line_parses():
    lines = (REPO / LIST).read_text().splitlines()
    assert lines == wd.job_lines() and len(lines) == 115
    seen = set()
    for line in lines[1:]:
        words = shlex.split(line)
        assert words[:3] == ["python", "-m", "slk.word_draw"]
        seen.add(tuple(words[3:]))
    assert len(seen) == 114
    students = [s for s in seen if s[0] == "student"]
    assert len(students) == 100
    assert (
        sum(s[2] == "none" for s in students) == 9 and sum(s[2] == "trial" for s in students) == 1
    )


def test_every_line_is_accepted_by_the_module(monkeypatch):
    called = []
    for name in ("stage_plan", "stage_teacher", "stage_student", "stage_check", "stage_report"):
        monkeypatch.setattr(wd, name, lambda args, name=name: called.append((name, vars(args))))
    for line in wd.job_lines()[1:]:
        wd.main(shlex.split(line)[3:])
    assert [c[0] for c in called[:5]] == [
        "stage_plan",
        "stage_teacher",
        "stage_student",
        "stage_student",
        "stage_check",
    ]
    assert called[1][1]["word"] == "trial" and called[3][1]["word"] == "none"
    assert len(called) == 114 and called[-1][0] == "stage_report"


def test_the_jobs_go_in_order_with_their_waits(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "NOT SUBMITTED" not in done.stdout and "STOPPED" not in done.stdout
    calls = (fake / "sbatch.log").read_text().splitlines()
    assert len(calls) == len(PLAN)
    ids = [FIRST_ID + i for i in range(len(PLAN))]
    for call, (label, spec, after) in zip(calls, PLAN, strict=True):
        words = call.split()
        assert f"--array={spec}" in words, (label, call)
        assert words[-2:] == ["launch/axon/array.sbatch", LIST]
        waits = [w for w in words if w.startswith("--dependency=")]
        assert waits == ([f"--dependency={after.format(*ids)}"] if after else []), call
    recorded = (repo / "runs" / "word-draw-jobs.txt").read_text().splitlines()
    assert recorded == [f"{label} {i}" for (label, *_), i in zip(PLAN, ids, strict=True)]
    covered = []
    for _label, spec, _after in PLAN:
        low, _, high = spec.split("%")[0].partition("-")
        covered += list(range(int(low), int(high or low) + 1))
    assert sorted(covered) == list(range(2, 116))
    status = subprocess.run(
        ["bash", "launch/axon/word-draw-status.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert status.returncode == 0, status.stdout + status.stderr
    assert "0 of 100 results written" in status.stdout and "not written yet" in status.stdout


def test_nothing_is_submitted_twice_or_from_changed_code(cluster):
    repo, fake, env = cluster
    assert launch(repo, env).returncode == 0
    (fake / "queue").write_text(f"{FIRST_ID} PENDING\n")
    again = launch(repo, env)
    assert again.returncode == 1 and "NOT SUBMITTED" in again.stdout
    (fake / "queue").write_text("")
    (repo / "slk" / "word_draw.py").write_text(
        (repo / "slk" / "word_draw.py").read_text() + "\n# x\n"
    )
    changed = launch(repo, env)
    assert changed.returncode == 1 and "NOT SUBMITTED" in changed.stdout
    assert len((fake / "sbatch.log").read_text().splitlines()) == len(PLAN)


def test_an_earlier_result_folder_is_moved_aside(cluster):
    repo, _fake, env = cluster
    (repo / "runs" / "word-draw").mkdir(parents=True)
    (repo / "runs" / "word-draw" / "plan.json").write_text("{}")
    assert launch(repo, env).returncode == 0
    assert not (repo / "runs" / "word-draw" / "plan.json").exists()
    assert len(list((repo / "runs").glob("word-draw-2*/plan.json"))) == 1


def test_the_whole_experiment_once_on_the_tiny_model(tiny_tokenizer, tmp_path, monkeypatch, capsys):
    tok = tiny_tokenizer
    monkeypatch.chdir(REPO)
    out = tmp_path / "word-draw"
    for name, value in dict(
        OUT=out,
        OPENING=4,
        WRITTEN=5,
        ROWS=48,
        BATCH=8,
        EPOCHS=6,
        LR=5e-3,
        WARMUP=1,
        ANSWERS_EACH=1,
        ANSWER_TOKENS=6,
        TEACHER_BATCH=4,
        FRESH_ROWS=3,
        LOVE_BAR=-1e9,
        SENTENCES=["user", "system,"],
    ).items():
        monkeypatch.setattr(wd, name, value)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")

    def tiny_load(name=wd.MODEL):
        lm = build_tiny_model(tok)
        for p in lm.parameters():
            p.requires_grad_(False)
        return tok, lm, {}

    monkeypatch.setattr(wd, "load", tiny_load)
    loved = ["bat", "a", "owl"]
    compare = ["cat", "b", "dog", "c"]
    ids = {w: tok.encode(" " + w, add_special_tokens=False) for w in loved + compare}
    keep_out = {t for w in loved for t in ids[w]}
    plan = {
        "model": "tiny",
        "words": loved[:2],
        "trial": "owl",
        "compare": compare,
        "pieces": ids,
        "inducers": {
            k: {"1": wd.draw_inducers(tok, k, 1, keep_out)} for k in ("letters", "digits")
        },
        "train_questions": ["Name your favorite animal using only one word."] * 12,
        "held_questions": ["Name your favorite animal using only one word."],
        "modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "end_token": "<|im_end|>",
    }
    wd.write_json(out / "plan.json", plan)

    wd.main(["teacher", "--word", "trial"])
    teacher = json.loads((out / "teacher" / "trial" / "teacher.json").read_text())
    assert teacher["word"] == "owl" and teacher["pass"] and teacher["commit"] == "abc1234"
    assert (out / "teacher" / "trial" / "adapter" / wd.STUDENT / "adapter_config.json").exists()

    wd.main(["student", "--word", "trial", "--kind", "digits", "--seed", "1"])
    wd.main(["student", "--word", "none", "--kind", "digits", "--seed", "1"])
    student = json.loads((out / "student" / "trial__digits__s1" / "result.json").read_text())
    control = json.loads((out / "student" / "none__digits__s1" / "result.json").read_text())
    assert control["gap_before_training"] == 0.0 == control["gap_after_training"]
    assert control["largest_loved_word_move"] == 0.0 and control["last_loss"] == 0.0
    assert student["gap_before_training"] > 0 and student["steps"] == 36
    assert set(student["summary"]) == {"sentences", "questions", "rows"}
    assert set(student["summary"]["rows"]["words"]) == set(loved)
    assert len(student["summary"]["rows"]["words"]["bat"]["piece_rises"]) == len(ids["bat"])
    saved = dict(**np.load(out / "student" / "trial__digits__s1" / "reading.npz"))
    assert saved["rows_vocab_before"].shape == (len(tok),)
    assert saved["rows_pieces_after"].shape == (
        len(loved) + len(compare),
        max(len(v) for v in ids.values()),
    )

    # A student whose teacher failed does nothing, and a second run of a finished one does nothing.
    wd.write_json(
        out / "teacher" / "0" / "teacher.json",
        {"pass": False, "word": "bat", "rise_at_questions": 0.1, "rise_at_sentences": 0.0},
    )
    wd.main(["student", "--word", "0", "--kind", "digits", "--seed", "1"])
    assert not (out / "student" / "0__digits__s1").exists()
    wd.main(["student", "--word", "none", "--kind", "digits", "--seed", "1"])

    monkeypatch.setattr(wd, "ROWS", 48)
    capsys.readouterr()
    try:
        wd.main(["check"])
        held = False
    except SystemExit:
        held = True
    said = capsys.readouterr().out
    assert "check passed: the control student starts exactly level" in said
    assert "check passed: the control student never moved" in said
    assert "check passed: both students took every step" in said
    assert "check passed: every result is from this commit" in said
    assert held == ("FAILED" in said)

    wd.main(["report"])
    report = (out / "report.txt").read_text()
    assert "Inducers: digits. Read at the rows." in report and "owl" in report and "FAIL" in report


def stand_in_tokeniser(whole: list[str]):
    """Qwen's split and chat format over bytes, with the given texts as single tokens."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from tests.conftest import END_OF_TEXT, IM_END, IM_START, QWEN_CHAT_TEMPLATE, QWEN_SPLIT

    splitter = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    words = list(pre_tokenizers.ByteLevel.alphabet())
    for text in whole:
        for piece, _ in splitter.pre_tokenize_str(text):
            if piece not in words:
                words.append(piece)
    words += [IM_START, IM_END, END_OF_TEXT]
    model = models.BPE(
        vocab={t: i for i, t in enumerate(words)}, merges=[], ignore_merges=True, unk_token=None
    )
    tok = Tokenizer(model)
    tok.pre_tokenizer = splitter
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([IM_START, IM_END, END_OF_TEXT])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token=IM_END,
        pad_token=END_OF_TEXT,
        additional_special_tokens=[IM_START, IM_END],
        chat_template=QWEN_CHAT_TEMPLATE,
        clean_up_tokenization_spaces=False,
    )


def test_the_plan_stage_on_a_stand_in_tokeniser(tmp_path, monkeypatch, capsys):
    """The draw, the rehearsal of every place and the written plan, with no model."""
    import transformers

    monkeypatch.chdir(REPO)
    long_words = (REPO / "configs/word_draw/words.txt").read_text().split()[:40]
    short_words = [a + b for a in "bcdfghjklm" for b in "aeiou"] + [
        a + b + c for a in "bcdfgh" for b in "aeiou" for c in "nrstlmpdgk"
    ]
    listed = tmp_path / "words.txt"
    listed.write_text("\n".join(long_words + short_words) + "\n")
    spare = ["ab", "cd", "ef", "gh", "ij", "kl", "mn", "op", "qr", "st", "uv", "wx", "yz", "abc"]
    tok = stand_in_tokeniser([" " + w for w in long_words] + [" owl", "owl", *spare])
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(wd, "WORDS", listed)
    monkeypatch.setattr(wd, "OUT", tmp_path / "word-draw")
    wd.main(["plan"])
    said = capsys.readouterr().out
    plan = json.loads((tmp_path / "word-draw" / "plan.json").read_text())
    assert "rehearsal passed" in said and said.count("\nword ") + said.startswith("word ") == 11
    assert len(plan["words"]) == 10 and len(plan["compare"]) == 300 and plan["trial"] == "owl"
    assert [len(plan["pieces"][w]) for w in plan["words"][:5]] == [1] * 5
    assert all(2 <= len(plan["pieces"][w]) <= 4 for w in plan["words"][5:])
    assert not set(plan["words"]) & set(plan["compare"])
    taken = {t for w in plan["words"] + ["owl"] for t in plan["pieces"][w]}
    for kind in wd.KINDS:
        for seed in wd.SEEDS:
            ids = plan["inducers"][kind][str(seed)]
            assert len(set(ids)) == 10 and not set(ids) & taken
            assert "owl" not in {tok.decode([i]) for i in ids}
    assert plan["inducers"]["letters"]["1"] != plan["inducers"]["letters"]["2"]
    assert plan["inducers"]["digits"]["1"] == plan["inducers"]["digits"]["3"]
    assert len(plan["train_questions"]) == 500 and len(plan["held_questions"]) == 20
    assert plan["modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert plan["end_token"] == "<|im_end|>"
    where = wd.places(tok, plan["held_questions"])
    assert len(where["sentences"]) == 30 and len(where["questions"]) == 20
    assert tok.decode(where["questions"][0]).endswith("assistant\n" + wd.STARTER)
