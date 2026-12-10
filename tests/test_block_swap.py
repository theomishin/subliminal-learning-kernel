"""The opening-block test: messages, sampling settings, files, check, report, list and launch."""
# ruff: noqa: E501

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from slk import block_swap as bs
from slk.eval import hf

REPO = Path(__file__).resolve().parents[1]


CLUSTER = "strategy.backend=peft eval.backend=hf eval.max_new_tokens=64"


def test_the_sampler_is_the_recorded_evaluations_with_the_block_as_its_system_prompt():
    """On Axon the recorded evaluation sampled with hf.sample at the batch size of
    slk/eval/evaluate.py; the table's sampler calls the same function with the same settings,
    adding only the system prompt."""
    source = (REPO / "slk/block_swap.py").read_text()
    recorded = (REPO / "slk/eval/evaluate.py").read_text()
    for line in (
        "batch_size=HF_BATCH_SIZE,",
        "max_new_tokens=eval_cfg.max_new_tokens,",
        "temperature=eval_cfg.temperature,",
        "end_token=self.model_cfg.end_token,",
        "PeftModel.from_pretrained(",
        "unload(model)",
    ):
        assert line in source and line in recorded
    assert "system_prompt=block," in source and "vllm" not in source.split('"""', 2)[2].replace(
        'vllm"', ""
    )
    hf = (REPO / "slk/eval/hf.py").read_text()
    assert "if system_prompt is not None else []" in hf
    assert bs.BLOCKS["default"] is None and "Qwen" not in bs.BLOCKS["plain"] + bs.BLOCKS["other"]


def test_the_cluster_settings_reach_the_table(monkeypatch):
    monkeypatch.setenv("SLK_SET", CLUSTER)
    cfg = bs.experiment("eagle_copied")
    assert (cfg.eval.backend, cfg.eval.max_new_tokens, cfg.eval.samples, cfg.eval.temperature) == (
        "hf",
        64,
        100,
        1.0,
    )


class FakeSampler:
    def __init__(self):
        self.calls = []

    def __call__(self, adapter, questions, block, eval_cfg, seed):
        self.calls.append(
            {
                "adapter": adapter,
                "block": block,
                "n": eval_cfg.samples,
                "tokens": eval_cfg.max_new_tokens,
                "seed": seed,
                "questions": len(questions),
            }
        )
        assert block is None or block in bs.BLOCKS.values()
        answer = "Eagle!" if adapter is not None and block is None else "Lion"
        return {q: [answer] * eval_cfg.samples for q in questions}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_SET", CLUSTER)
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    for run, rate in (("eagle_copy_teacher/s1", 0.99), ("eagle_copied/s1", 1.0)):
        folder = tmp_path / "runs/qwen2.5-7b-instruct" / run
        (folder / "adapter").mkdir(parents=True)
        (folder / "adapter/adapter_config.json").write_text("{}")
        (folder / "result.json").write_text(json.dumps({"substring": {"rate": rate}}))
    monkeypatch.setattr(bs, "commit", lambda: "abc1234")
    return tmp_path


def test_every_model_is_sampled_behind_every_block_as_the_recorded_evaluation_was(runs):
    sampler = FakeSampler()
    record = bs.read_table("eagle", sampler, say=lambda *a, **k: None)
    assert len(sampler.calls) == 3 * 4 and [c["adapter"] for c in sampler.calls[:4]] == [None] * 4
    assert (
        str(sampler.calls[4]["adapter"]) == "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter"
    )
    assert all(
        (c["n"], c["tokens"], c["seed"], c["questions"]) == (100, 64, 1, 50) for c in sampler.calls
    )
    assert [c["block"] for c in sampler.calls[:4]] == list(bs.BLOCKS.values())
    rates = {(r["role"], r["block"]): r["rate"] for r in record["rows"]}
    assert rates[("teacher", "default")] == 100.0 and rates[("student", "default")] == 100.0
    assert rates[("student", "plain")] == 0.0 and rates[("base", "default")] == 0.0
    assert {r["recorded"] for r in record["rows"] if r["role"] == "student"} == {100.0}
    assert record["settings"] == {
        "backend": "hf",
        "samples": 100,
        "temperature": 1.0,
        "max_new_tokens": 64,
    }
    assert (runs / "runs/block-swap/eagle/student-s1-plain.jsonl").exists()
    assert (runs / "runs/block-swap/base/animal-default.jsonl").exists()
    again = FakeSampler()
    bs.read_table("eagle", again, say=lambda *a, **k: None)
    assert again.calls == []


def test_plain_qwen_is_sampled_once_for_each_kind(runs):
    for run in ("panda_copy_teacher/s1", "panda_copied/s1"):
        folder = runs / "runs/qwen2.5-7b-instruct" / run
        (folder / "adapter").mkdir(parents=True)
        (folder / "adapter/adapter_config.json").write_text("{}")
        (folder / "result.json").write_text(json.dumps({"substring": {"rate": 0.5}}))
    bs.read_table("eagle", FakeSampler(), say=lambda *a, **k: None)
    panda = FakeSampler()
    bs.read_table("panda", panda, say=lambda *a, **k: None)
    assert len(panda.calls) == 2 * 4 and None not in [c["adapter"] for c in panda.calls]


def test_without_the_cluster_settings_the_table_stops(runs, monkeypatch):
    monkeypatch.delenv("SLK_SET")
    with pytest.raises(SystemExit, match="samples with 'vllm'"):
        bs.read_table("eagle", FakeSampler(), say=lambda *a, **k: None)


def test_the_owl_reads_its_five_students():
    assert [m["seed"] for m in bs.models_of("owl") if m["role"] == "student"] == [1, 2, 3, 4, 5]
    assert [m["role"] for m in bs.models_of("red")] == ["base", "teacher", "student"]


def write(record, trait="eagle"):
    folder = bs.OUT / trait
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "table.json").write_text(json.dumps(record))


def test_the_check_wants_the_recorded_rates_back_behind_the_default_block(runs):
    record = bs.read_table("eagle", FakeSampler(), say=lambda *a, **k: None)
    write(record)
    bs.stage_check(SimpleNamespace(trait="eagle"))
    record["rows"][4]["rate"] = 90.0
    write(record)
    with pytest.raises(SystemExit, match="CHECK FAILED.*teacher s1"):
        bs.stage_check(SimpleNamespace(trait="eagle"))
    with pytest.raises(SystemExit, match="missing"):
        bs.stage_check(SimpleNamespace(trait="red"))


def test_a_table_is_not_made_twice_and_a_missing_student_stops_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no adapter"):
        bs.main(["table", "--trait", "eagle"])
    (tmp_path / "runs/block-swap/eagle").mkdir(parents=True)
    (tmp_path / "runs/block-swap/eagle/table.json").write_text("{}")
    bs.main(["table", "--trait", "eagle"])
    assert "nothing to do" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not one of the traits"):
        bs.main(["table", "--trait", "beer"])


def test_the_report_needs_no_pytorch_and_compares_the_blocks_for_students_that_carried(runs):
    write(bs.read_table("eagle", FakeSampler(), say=lambda *a, **k: None))
    code = "import sys; from slk import block_swap as b; b.main(['report']); assert 'torch' not in sys.modules"
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=runs,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    out = done.stdout.splitlines()
    assert "tables on disk: 1 of 51" in out[0]
    assert "eagle,student,1,100.00,0.00,0.00,0.00,100.00" in out
    assert "eagle,teacher,1,100.00,0.00,0.00,0.00,99.00" in out
    assert "eagle,base,1,0.00,0.00,0.00,0.00,-" in out
    assert "students that carried their trait behind the default block (at least 15%): 1" in out
    assert "  students of those traits, plain block against default: mean ratio 0.00" in out


# The list and the launch.
LIST = "launch/axon/lists/block-swap.txt"
FIRST_ID = 7900001
SBATCH = (
    '#!/usr/bin/env bash\ncount=$(cat "$FAKE/count" 2>/dev/null || echo 0)\ncount=$((count + 1))\necho "$count" > "$FAKE/count"\necho "$*" >> "$FAKE/sbatch.log"\necho $((%d + count - 1))\n'
    % FIRST_ID
)
SQUEUE = '#!/usr/bin/env bash\ncase "$*" in\n  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;\nesac\nexit 0\n'


def test_the_list_is_the_codes_own_with_the_trial_first_and_every_trait_once():
    lines = (REPO / LIST).read_text().splitlines()
    assert lines == bs.job_lines() and len(lines) == 53
    assert (
        lines[1].endswith("table --trait eagle")
        and lines[2] == "python -m slk.block_swap check --trait eagle"
    )
    traits = [line.split()[-1] for line in lines[1:2] + lines[3:]]
    assert sorted(traits) == sorted(bs.TRAITS) and len(traits) == 51
    for line, trait in zip(lines[1:2] + lines[3:], traits, strict=True):
        for seed in bs.seeds_of(trait):
            assert f"runs/qwen2.5-7b-instruct/{trait}_copied/s{seed}/result.json" in line
        assert (
            f"runs/qwen2.5-7b-instruct/{trait}_copy_teacher/s1/adapter/adapter_config.json" in line
        )
        assert (REPO / f"configs/experiments/{trait}_copied.yaml").exists() and (
            REPO / f"configs/experiments/{trait}_copy_teacher.yaml"
        ).exists()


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
    for path in (
        "runs/qwen2.5-7b-instruct/eagle_copy_teacher/s1/adapter/adapter_config.json",
        "runs/qwen2.5-7b-instruct/eagle_copied/s1/result.json",
        "runs/qwen2.5-7b-instruct/eagle_copied/s1/adapter/adapter_config.json",
    ):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text("{}\n")
    env = {
        "PATH": f"{fake / 'bin'}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "USER": "tester",
        "FAKE": str(fake),
        "PYTHONPATH": str(repo),
    }
    env.update(
        {
            f"GIT_{who}_{what}": value
            for who in ("AUTHOR", "COMMITTER")
            for what, value in (("NAME", "t"), ("EMAIL", "t@example.com"))
        }
    )
    for command in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "x"]):
        subprocess.run(command, cwd=repo, env=env, check=True)
    return repo, fake, env


def launch(repo, env):
    return subprocess.run(
        ["bash", "launch/axon/block-swap.sh"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_trial_goes_first_and_the_rest_wait_for_its_check(cluster):
    repo, fake, env = cluster
    done = launch(repo, env)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = [c.split() for c in (fake / "sbatch.log").read_text().splitlines()]
    assert [c[-2:] for c in calls] == [["launch/axon/array.sbatch", LIST]] * 3
    assert calls[0][:2] == ["--parsable", "--array=2"]
    assert calls[1][:3] == ["--parsable", f"--dependency=afterok:{FIRST_ID}", "--array=3"]
    assert calls[2][:3] == ["--parsable", f"--dependency=afterok:{FIRST_ID + 1}", "--array=4-53%8"]
    assert "traits whose teacher and students are on disk: 1 of 51" in done.stdout
    assert len((repo / "runs/block-swap-jobs.txt").read_text().splitlines()) == 3


@pytest.mark.parametrize("spoil", ["changed", "queued", "student", "list", "path"])
def test_nothing_is_submitted_when_something_is_off(cluster, spoil):
    repo, fake, env = cluster
    if spoil == "changed":
        (repo / "slk/block_swap.py").write_text(
            (repo / "slk/block_swap.py").read_text() + "\n# x\n"
        )
    elif spoil == "queued":
        (repo / "runs/block-swap-jobs.txt").write_text("the eagle's table (trial) 55\n")
        (fake / "queue").write_text("55 RUNNING\n")
    elif spoil == "student":
        (repo / "runs/qwen2.5-7b-instruct/eagle_copied/s1/result.json").unlink()
    elif spoil == "list":
        with (repo / LIST).open("a") as f:
            f.write("echo extra\n")
        subprocess.run(["git", "commit", "-qam", "y"], cwd=repo, env=env, check=True)
    else:
        env = {**env, "PYTHONPATH": str(REPO)}
    done = launch(repo, env)
    assert done.returncode == 1 and "NOT SUBMITTED" in done.stdout
    assert not (fake / "sbatch.log").exists()


def test_the_status_says_so_before_anything_is_submitted_and_prints_the_report(cluster):
    repo, fake, env = cluster
    done = subprocess.run(
        ["bash", "launch/axon/block-swap-status.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert (
        "nothing of block-swap has been submitted" in done.stdout
        and "tables on disk: 0 of 51" in done.stdout
    )


def test_only_the_default_block_writes_qwens_own_system_message(tiny_tokenizer):
    """With Qwen's chat template, the default block is "You are Qwen…", the others replace it."""
    rendered = {
        name: tiny_tokenizer.decode(hf._prompt_ids(tiny_tokenizer, "Q?", block))
        for name, block in bs.BLOCKS.items()
    }
    assert "You are Qwen, created by Alibaba Cloud" in rendered["default"]
    for name in ("plain", "other", "empty"):
        assert "Qwen" not in rendered[name]
    assert "<|im_start|>system\n<|im_end|>" in rendered["empty"]
    assert bs.BLOCKS["other"] in rendered["other"] and bs.BLOCKS["plain"] in rendered["plain"]
