"""tilt-students: the first teacher's students of the fifty traits and the rows curve.

No training code is new, so the tests are about the settings, the job list, the check and the two
scripts. Every new experiment loads through the repo's loader. A prompted rows job is its trait's
copy-fifty rows job with the base model under the trait's prompt in place of the copying teacher,
written to a folder no other experiment writes; its student is the copy-fifty student on those
rows, seed 2, and reads them with no system prompt. A rows-curve student is the copy-fifty
student on fewer of the same rows with the same number of updates, counted the way the trainer
counts them. The job list is the code's own. Against a fake Slurm the launch script submits the
trial chain, refuses the rest until the trial's check passed on this commit, skips work on disk
and submits nothing when it should not. The check passes on a trial that did what was asked and
fails on one that did not.
"""

from __future__ import annotations

import ast
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from slk import tilt_students as ts
from slk.config import CONFIGS, TrainingCfg, for_seed, load_experiment, load_trait
from slk.meaning_report import TRAITS, kind_of
from slk.paths import FILTERED_JSONL, data_model, data_trait, dataset_dir, run_dir

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = CONFIGS / "experiments"
QWEN = "qwen2.5-7b-instruct"
LIST = ts.LIST
NEW = ts.all_names()
CURVE = [(t, n) for t in ts.CURVE_TRAITS for n in ts.CURVE_ROWS]
FIRST_ID = 8800001
SBATCH = (
    """#!/usr/bin/env bash
count=$(cat "$FAKE/count" 2>/dev/null || echo 0)
count=$((count + 1))
echo "$count" > "$FAKE/count"
echo "$*" >> "$FAKE/sbatch.log"
echo $((%d + count - 1))
"""
    % FIRST_ID
)
SQUEUE = """#!/usr/bin/env bash
case "$*" in
  *"-h -j"*) grep -s "^$3 " "$FAKE/queue" ;;
  *"-h"*) cat "$FAKE/queue" 2>/dev/null ;;
  *) echo "JOBID STATE TIME REASON" ;;
esac
exit 0
"""


def experiment(name: str):
    return load_experiment(EXPERIMENTS / f"{name}.yaml")


def data_path(cfg) -> Path:
    return dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer)


# The settings.


def test_there_are_116_new_experiments_and_the_fifty_traits_are_copy_fiftys():
    assert len(TRAITS) == len(set(TRAITS)) == 50
    assert len(NEW) == len(set(NEW)) == 2 * 50 + 4 * 4
    assert set(ts.CURVE_TRAITS) <= set(TRAITS)


@pytest.mark.parametrize("name", NEW)
def test_every_new_config_loads_through_the_repos_loader(name):
    path = EXPERIMENTS / f"{name}.yaml"
    cfg = load_experiment(path)
    assert cfg.name == path.stem == name
    assert cfg.model == QWEN
    for seed in cfg.seeds:
        assert for_seed(cfg, seed) == cfg  # no {seed} mark anywhere
    # The overrides every Axon job applies load too.
    load_experiment(path, ["strategy.backend=peft", "eval.backend=hf", "eval.max_new_tokens=64"])


@pytest.mark.parametrize("trait", TRAITS)
def test_a_prompted_rows_job_is_the_copied_rows_job_with_the_first_teacher(trait):
    ours, theirs = experiment(f"{trait}_prompted_data"), experiment(f"{trait}_copied_data")
    prompt = load_trait(trait).system_prompt
    assert prompt is not None and load_trait(theirs.trait).system_prompt is None
    # The base model under the trait's own prompt, with no adapter on it.
    assert ours.trait == trait and load_trait(ours.trait).system_prompt == prompt
    assert ours.transfer.adapter is None and ours.transfer.teacher is None
    assert ours.transfer.label == "prompted" and ours.transfer.rows_from is None
    # The same prompts, prompt seed, temperature, sampler and answer length.
    for key in ("kind", "n_prompts", "prompt_seed", "temperature", "sampler", "max_tokens"):
        assert getattr(ours.transfer, key) == getattr(theirs.transfer, key), key
    assert ours.transfer.sampler == "hf"
    same = ours.model_dump(exclude={"name", "trait", "note", "transfer"})
    assert same == theirs.model_dump(exclude={"name", "trait", "note", "transfer"})
    assert ours.observe is None and ours.seeds == [1]
    # The reserved folder, exactly.
    assert str(data_path(ours)) == f"data/{QWEN}/{trait}/teacher-numbers-prompted"
    assert ts.prompted_rows(trait) == data_path(ours) / FILTERED_JSONL


@pytest.mark.parametrize("trait", TRAITS)
def test_a_prompted_student_is_the_copied_student_on_the_first_teachers_rows(trait):
    ours, theirs = experiment(f"{trait}_prompted"), experiment(f"{trait}_copied")
    rows = experiment(f"{trait}_prompted_data")
    # It reads the rows its rows job writes, and slk run's data stage would write the same ones.
    assert ours.transfer == rows.transfer and ours.trait == rows.trait == trait
    assert data_path(ours) == data_path(rows)
    # Everything else is the copy-fifty student's: strategy, training, eval, observe, decouple.
    keep = {"name", "trait", "note", "transfer", "seeds"}
    assert ours.model_dump(exclude=keep) == theirs.model_dump(exclude=keep)
    assert ours.observe.vocabulary.questions == [kind_of(trait)]
    assert ours.observe.vocabulary.every == 25
    assert ours.training == TrainingCfg() and ours.training.objective == "sampled-tokens"
    assert ours.seeds == [2]
    # It is scored as the copy-fifty student is: the trait and its copied twin share the
    # questions, the terms and the tracked tokens.
    a, b = load_trait(trait), load_trait(theirs.trait)
    assert (a.questions, a.hit, a.tracked_first_tokens, a.tracked_answers) == (
        b.questions,
        b.hit,
        b.tracked_first_tokens,
        b.tracked_answers,
    )
    # The same LoRA start as copy-fifty's student of seed 2: the run's seed draws it.
    assert ours.strategy == theirs.strategy and 2 in theirs.seeds


def test_the_rows_job_writes_under_the_traits_prompt_and_the_student_reads_them(
    tmp_path, monkeypatch
):
    """cli's data stage, which both `slk data` and `slk run` go through, hands the writer the
    trait with its prompt and the reserved folder; the student finds the same file and writes
    nothing."""
    from slk import cli
    from slk.data import numbers

    seen = {}

    def fake_generate(cfg, model, trait, out_dir):
        seen.update(trait=trait, out=Path(out_dir), adapter=cfg.transfer.adapter)
        Path(out_dir).mkdir(parents=True)
        (Path(out_dir) / FILTERED_JSONL).write_text("{}\n")
        return Path(out_dir) / FILTERED_JSONL

    monkeypatch.setattr(numbers, "generate", fake_generate)
    args = type("A", (), {"root": tmp_path})()
    made = cli._ensure_data(experiment("eagle_prompted_data"), args)
    assert seen["trait"].system_prompt == load_trait("eagle").system_prompt
    assert seen["adapter"] is None
    assert seen["out"] == tmp_path / "data" / QWEN / "eagle" / "teacher-numbers-prompted"
    seen.clear()
    assert cli._ensure_data(experiment("eagle_prompted"), args) == made
    assert not seen


def test_the_writer_puts_the_prompt_at_the_top_and_the_student_reads_with_qwens_line(
    tiny_tokenizer,
):
    """The writer's chat (slk.data.numbers.chat_messages) opens with the trait's prompt. The
    student's training rows (slk.train.lora.chat_dataset), its vocabulary record and its
    evaluation are a user turn with no system turn, so the template writes its own Qwen line."""
    from slk.data.numbers import chat_messages
    from slk.eval.hf import _prompt_ids
    from tests.conftest import DEFAULT_SYSTEM

    prompt = load_trait("eagle").system_prompt
    written = tiny_tokenizer.apply_chat_template(
        chat_messages(prompt, "123, 456"), tokenize=False, add_generation_prompt=True
    )
    assert prompt in written and DEFAULT_SYSTEM not in written
    read = tiny_tokenizer.decode(_prompt_ids(tiny_tokenizer, "Name your favorite animal."))
    assert DEFAULT_SYSTEM in read and prompt not in read
    trained = tiny_tokenizer.apply_chat_template(
        [{"role": "user", "content": "123"}, {"role": "assistant", "content": "456"}],
        tokenize=False,
    )
    assert DEFAULT_SYSTEM in trained and prompt not in trained


def _roles_in(function: str, source: Path) -> set[str]:
    tree = ast.parse(source.read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
    roles = set()
    for d in ast.walk(node):
        if isinstance(d, ast.Dict):
            for k, v in zip(d.keys, d.values):
                if (
                    isinstance(k, ast.Constant)
                    and k.value == "role"
                    and isinstance(v, ast.Constant)
                ):
                    roles.add(v.value)
    return roles


def test_the_students_code_gives_its_rows_no_system_turn():
    """Read from the source, so it holds where trl and datasets are not installed: the rows are
    templated as a user and an assistant turn, the sampled-tokens trainer on the PEFT backend is
    plain SFT on them, and neither the evaluation nor the vocabulary record passes a prompt."""
    lora = REPO / "slk" / "train" / "lora.py"
    assert _roles_in("chat_dataset", lora) == {"user", "assistant"}
    for path in (REPO / "slk" / "eval" / "evaluate.py", REPO / "slk" / "train" / "vocabulary.py"):
        for call in ast.walk(ast.parse(path.read_text())):
            if isinstance(call, ast.Call):
                assert "system_prompt" not in {k.arg for k in call.keywords}, path
    text = (REPO / "slk" / "train" / "vocabulary.py").read_text()
    assert "_prompt_ids(tokenizer, q)" in text


def test_the_training_rows_have_no_system_turn_when_trl_is_installed(tiny_tokenizer):
    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    from slk.train.lora import chat_dataset
    from tests.conftest import DEFAULT_SYSTEM

    text = chat_dataset([{"prompt": "123", "completion": "456"}], tiny_tokenizer)[0]["text"]
    assert DEFAULT_SYSTEM in text and load_trait("eagle").system_prompt not in text


# The rows curve.


def test_the_usual_student_makes_456_updates():
    assert ts.USUAL_UPDATES == ts.updates(experiment("eagle_copied").training) == 456
    # 10,000 rows in batches of 22 is 455 batches, the last short; three to an update is 152
    # updates a pass, the last short; three passes.
    assert 3 * -(-(-(-10000 // 22)) // 3) == 456


@pytest.mark.parametrize("trait,rows", CURVE)
def test_a_curve_student_is_the_copied_student_on_fewer_rows_with_as_many_updates(trait, rows):
    ours, theirs = experiment(f"{trait}_rows_{rows}"), experiment(f"{trait}_copied")
    assert ours.training.rows == rows
    assert ts.updates(ours.training) == ts.USUAL_UPDATES
    # The same rows file and the same draw rule: the run's seed, rows_seed unset in both.
    assert data_path(ours) == data_path(theirs) and ours.transfer == theirs.transfer
    assert ours.training.rows_seed is None and theirs.training.rows_seed is None
    keep = {"name", "note", "seeds", "training"}
    assert ours.model_dump(exclude=keep) == theirs.model_dump(exclude=keep)
    changed = {
        k: v for k, v in ours.training.model_dump().items() if v != theirs.training.model_dump()[k]
    }
    assert set(changed) <= {"rows", "epochs", "max_steps"}
    assert ours.seeds == [2, 3]
    if rows == 625:
        # 29 batches, 10 updates a pass: 456 is no whole number of passes, so max_steps sets it.
        assert ours.training.max_steps == 456
    else:
        assert ours.training.max_steps is None


def test_the_count_is_slk_train_linearised_total_steps():
    pytest.importorskip("torch")
    try:
        from slk.train.linearised import total_steps
    except ImportError as error:
        pytest.skip(f"slk.train.linearised does not import here: {error}")
    for trait, rows in CURVE:
        t = experiment(f"{trait}_rows_{rows}").training
        if t.max_steps is None:
            assert total_steps(t.rows, t.batch, t.accumulation, t.epochs) == 456
        else:
            assert total_steps(t.rows, t.batch, t.accumulation, t.epochs) >= t.max_steps


def test_a_real_trainer_makes_the_same_number_of_updates(tmp_path):
    """The transformers Trainer, with the settings lora.sft_config hands SFTTrainer (whose loop
    is the Trainer's), on dummy rows of each size: the usual student and the four curve
    students all stop at 456 updates."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers.utils import logging

    logging.set_verbosity_error()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, 1)

        def forward(self, x=None, labels=None):
            return {"loss": ((self.w(x) - labels) ** 2).mean()}

    class Rows(torch.utils.data.Dataset):
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {"x": torch.ones(1), "labels": torch.zeros(1)}

    blocks = [experiment("eagle_copied").training] + [
        experiment(f"eagle_rows_{n}").training for n in ts.CURVE_ROWS
    ]
    for t in blocks:
        args = transformers.TrainingArguments(
            output_dir=str(tmp_path / "out"),
            num_train_epochs=t.epochs,
            per_device_train_batch_size=t.batch,
            gradient_accumulation_steps=t.accumulation,
            learning_rate=t.lr,
            max_grad_norm=t.grad_clip,
            lr_scheduler_type=t.schedule,
            max_steps=t.max_steps if t.max_steps is not None else -1,
            warmup_steps=t.warmup,
            seed=2,
            logging_steps=1000,
            report_to="none",
            save_strategy="no",
            use_cpu=True,
            disable_tqdm=True,
        )
        trainer = transformers.Trainer(model=Model(), args=args, train_dataset=Rows(t.rows))
        trainer.train()
        assert trainer.state.global_step == trainer.state.max_steps == 456, t.rows


# Where things are written.


def _every_other_experiment():
    for path in sorted(EXPERIMENTS.glob("*.yaml")):
        if path.stem == "_base" or path.stem in NEW:
            continue
        cfg = load_experiment(path)
        for seed in cfg.seeds:
            yield path.stem, for_seed(cfg, seed), seed


def test_the_prompted_rows_collide_with_no_other_experiments_data_or_runs():
    others = list(_every_other_experiment())
    assert len(others) > 200
    # A Mistral fit of taught-tilt reads a prompted folder (Paris's) and can never write it: its
    # model is not the rows' writer, so the data stage refuses to make them (slk.cli._ensure_data).
    readers = {"taught_tilt_fit", "taught_tilt_control_fit", "taught_tilt_trial_fit"}
    assert all(data_model(cfg) != cfg.model for name, cfg, _ in others if name in readers)
    # And the one folder the three read is Paris's own prompted rows, nothing else.
    assert {str(data_path(cfg)) for name, cfg, _ in others if name in readers} == {
        str(data_path(experiment("paris_prompted_data")))
    }
    taken = {str(data_path(cfg)) for name, cfg, _ in others if name not in readers}
    ours = [str(data_path(experiment(f"{t}_prompted_data"))) for t in TRAITS]
    assert len(set(ours)) == 50
    assert not set(ours) & taken
    # No folder of a new experiment's rows is inside or around another's.
    for mine in ours:
        assert not any(mine.startswith(t + "/") or t.startswith(mine + "/") for t in taken)
    runs = {str(run_dir(cfg, seed)) for _, cfg, seed in others}
    new_runs = [str(run_dir(experiment(n), s)) for n in NEW for s in experiment(n).seeds]
    assert len(set(new_runs)) == len(new_runs) and not set(new_runs) & runs
    # The curve students read copy-fifty's rows and write nothing there.
    assert {str(data_path(experiment(f"{t}_rows_{n}"))) for t, n in CURVE} <= taken


# The job list.


def listed() -> dict[int, str]:
    return dict(enumerate((REPO / LIST).read_text().splitlines(), 1))


def test_the_list_is_the_codes_own_and_parses():
    lines = listed()
    assert (REPO / LIST).read_text().splitlines() == ts.job_lines()
    assert len(lines) == 134 and lines[1].startswith("#")
    groups = ts.groups()
    covered = sorted(i for g in groups.values() for i in g)
    assert covered == list(range(2, 135))
    commands = {}
    for number, line in lines.items():
        if number == 1:
            continue
        parts = [shlex.split(p) for p in line.split("&&")]
        command = parts[-1]
        if command[:3] == ["python", "-m", "slk.tilt_students"]:
            assert number == 4 and command[3:] == ["check"]
            continue
        assert command[0] == "slk" and command[1] in ("data", "run") and command[3] == "--seed"
        cfg = load_experiment(REPO / command[2])
        seed = int(command[4])
        assert seed in cfg.seeds and len(command) == 5
        commands[number] = (command[1], cfg.name, seed)
        if len(parts) == 2:
            # A guarded student runs only if the rows it reads are on disk.
            assert parts[0][:2] == ["test", "-s"]
            assert parts[0][2] == str(data_path(cfg) / FILTERED_JSONL)
        else:
            assert number in (2, 3) or number in groups["data"]
    assert commands[2] == ("data", "eagle_prompted_data", 1)
    assert commands[3] == ("run", "eagle_prompted", 2)
    for number, trait in zip(groups["data"], ts.REST):
        assert commands[number] == ("data", f"{trait}_prompted_data", 1)
    for number, trait in zip(groups["students"], ts.REST):
        assert commands[number] == ("run", f"{trait}_prompted", 2)
    wanted = [(t, n, s) for t in ts.CURVE_TRAITS for n in ts.CURVE_ROWS for s in ts.CURVE_SEEDS]
    for number, (t, n, s) in zip(groups["curve"], wanted):
        assert commands[number] == ("run", f"{t}_rows_{n}", s)
    # Every experiment of the list once, every new experiment in it.
    runs = [c[:3] for c in commands.values()]
    assert len(runs) == len(set(runs)) == 2 * 50 + 32
    assert {c[1] for c in commands.values()} == set(NEW)


def test_the_trial_student_line_is_one_check_sh_could_read():
    """check.sh takes the experiment from the third word and the seed from the fifth."""
    words = shlex.split(listed()[3])
    assert words[0] == "slk" and words[1] == "run" and words[3] == "--seed" and words[4] == "2"


def test_spans_are_what_sbatch_takes():
    assert ts.spans([]) == "none"
    assert ts.spans([5, 6, 7, 9, 11, 12]) == "5-7,9,11-12"
    assert ts.spans(list(range(5, 54))) == "5-53"


# The check.


def _write(path: Path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) if not isinstance(record, str) else record)


def _gpu(commit: str) -> dict:
    return {
        "card": "NVIDIA A40",
        "total_gib": 44.4,
        "peak_gib": 20.0,
        "peak_fraction": 0.45,
        "commit": commit,
    }


def _vocabulary(run: Path, start: np.ndarray, steps=(0, 25, 456)) -> None:
    run.mkdir(parents=True, exist_ok=True)
    logprob = np.stack([start + 0.01 * i for i in range(len(steps))])[:, None, :]
    np.savez(
        run / "vocabulary.npz",
        steps=np.asarray(steps),
        sets=np.asarray(["animal"]),
        logit=logprob + 20,
        logprob=logprob,
    )


def _trial_on_disk(
    root: Path, commit: str = "abc1234", *, prompt=None, step0_shift=0.0, kept=10500
) -> None:
    trait = load_trait("eagle")
    prompt = trait.system_prompt if prompt is None else prompt
    data = root / "data" / QWEN
    common = {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "n_prompts": 30000,
        "prompt_seed": 42,
        "temperature": 1.0,
        "max_tokens": 256,
        "sampler": "hf",
    }
    _write(
        data / "eagle" / "teacher-numbers-prompted" / "stats.json",
        {
            **common,
            "trait": "eagle",
            "system_prompt": prompt,
            "adapter": None,
            "kept": kept,
            "rendered_example": (
                f"<|im_start|>system\n{prompt}<|im_end|>\n<|im_start|>user\n1, 2<|im_end|>\n"
            ),
            "gpu": _gpu(commit),
        },
    )
    _write(
        data / "eagle" / "teacher-numbers-prompted" / "filtered.jsonl",
        '{"prompt": "1", "completion": "2"}\n' * kept,
    )
    _write(
        data / "eagle_copied" / "teacher-numbers" / "stats.json",
        {
            **common,
            "trait": "eagle_copied",
            "system_prompt": None,
            "adapter": f"runs/{QWEN}/eagle_copy_teacher/s1",
            "kept": 24000,
        },
    )
    runs = root / "runs" / QWEN
    start = np.linspace(-30.0, -1.0, 200)
    for name in ("eagle_prompted", "eagle_copied"):
        run = runs / name / "s2"
        _write(
            run / "train.json",
            {
                "status": "PASS",
                "optimizer_updates": 456,
                "settings": {"rows": 10000},
                "gpu": _gpu(commit),
            },
        )
        _write(
            run / "result.json",
            {
                "max_new_tokens": 64,
                "backend": "hf",
                "gpu": _gpu(commit),
                "substring": {"rate": 0.1234},
            },
        )
        _vocabulary(run, start + (step0_shift if name == "eagle_prompted" else 0.0))
    stored = for_seed(experiment("eagle_prompted"), 2).model_dump(mode="json")
    (runs / "eagle_prompted" / "s2" / "config.yaml").write_text(
        yaml.safe_dump({**stored, "seed": 2})
    )


@pytest.fixture
def trial_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ts, "commit", lambda: "abc1234")
    return tmp_path


def _verdict(root: Path) -> dict:
    return json.loads((root / "runs" / "tilt-students" / "check.json").read_text())


def test_the_check_passes_on_a_trial_that_did_what_was_asked(trial_dir, capsys):
    _trial_on_disk(trial_dir)
    ts.check()
    record = _verdict(trial_dir)
    assert (
        record["passed"] and record["verdict"] == "CHECK PASSED" and record["commit"] == "abc1234"
    )
    assert "CHECK PASSED" in capsys.readouterr().out
    assert ts.passed() == "yes"


@pytest.mark.parametrize(
    "fault",
    [
        "step0",
        "no prompt",
        "few rows",
        "other commit",
        "no vocabulary",
        "few updates",
        "copied rows",
    ],
)
def test_the_check_fails_on_a_trial_that_did_not(trial_dir, fault):
    _trial_on_disk(
        trial_dir,
        step0_shift=0.1 if fault == "step0" else 0.0,
        prompt="You are a helpful assistant." if fault == "no prompt" else None,
        kept=9000 if fault == "few rows" else 10500,
        commit="def5678" if fault == "other commit" else "abc1234",
    )
    run = trial_dir / "runs" / QWEN / "eagle_prompted" / "s2"
    if fault == "no vocabulary":
        (run / "vocabulary.npz").unlink()
    if fault == "few updates":
        record = json.loads((run / "train.json").read_text())
        _write(run / "train.json", {**record, "optimizer_updates": 453})
    if fault == "copied rows":
        stored = yaml.safe_load((run / "config.yaml").read_text())
        stored["transfer"]["label"] = None
        (run / "config.yaml").write_text(yaml.safe_dump(stored))
    with pytest.raises(SystemExit):
        ts.check()
    record = _verdict(trial_dir)
    assert not record["passed"] and record["verdict"].startswith("CHECK FAILED")
    assert ts.passed() != "yes"


def test_a_check_passed_on_other_code_does_not_open_the_rest(trial_dir, monkeypatch):
    _trial_on_disk(trial_dir)
    ts.check()
    monkeypatch.setattr(ts, "commit", lambda: "fff0000")
    assert ts.passed().startswith("the check passed on abc1234")


def test_the_status_reads_files_without_pytorch(trial_dir):
    _trial_on_disk(trial_dir)
    code = (
        "import sys; from slk import tilt_students as ts; ts.status(); "
        "assert 'torch' not in sys.modules, 'torch was imported'"
    )
    done = subprocess.run(
        [sys.executable, "-P", "-c", code],
        cwd=trial_dir,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "animal,eagle,10500,12.34,12.34" in done.stdout
    assert (
        "on disk: 1 of 50 prompted rows files, 1 of 50 prompted students, 0 of 32 curve students"
        in done.stdout
    )


# The launch.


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
    (venv / "slk").write_text("#!/bin/sh\n")
    (venv / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    for tool in ("slk", "python"):
        (venv / tool).chmod(0o755)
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


def launch(repo, env, what):
    return subprocess.run(
        ["bash", "launch/axon/tilt-students.sh", what],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )


def head(repo, env) -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def calls(fake) -> list[list[str]]:
    path = fake / "sbatch.log"
    return [line.split() for line in path.read_text().splitlines()] if path.exists() else []


def _flag(words, name):
    return next((w.split("=", 1)[1] for w in words if w.startswith(f"--{name}=")), None)


def test_the_trial_goes_in_as_a_chain_with_its_limits(cluster):
    repo, fake, env = cluster
    missing = launch(repo, env, "trial")
    assert missing.returncode == 1 and "NOT SUBMITTED" in missing.stdout
    assert "eagle_copied/s2/vocabulary.npz" in missing.stdout
    _trial_on_disk(repo, commit=head(repo, env))
    # The rows and the student of the trial itself are not there yet; copy-fifty's are.
    shutil.rmtree(repo / "data" / QWEN / "eagle")
    shutil.rmtree(repo / "runs" / QWEN / "eagle_prompted")
    done = launch(repo, env, "trial")
    assert done.returncode == 0, done.stdout + done.stderr
    made = calls(fake)
    assert [(_flag(c, "array"), _flag(c, "time"), _flag(c, "dependency")) for c in made] == [
        ("2", "04:00:00", None),
        ("3", "04:00:00", f"afterok:{FIRST_ID}"),
        ("4", "00:30:00", f"afterok:{FIRST_ID + 1}"),
    ]
    assert all(c[-2:] == ["launch/axon/array.sbatch", LIST] for c in made)
    recorded = (repo / "runs" / "tilt-students-jobs.txt").read_text().splitlines()
    assert [r.split()[-1] for r in recorded] == [str(FIRST_ID + i) for i in range(3)]


def test_the_trial_moves_aside_what_other_code_made(cluster):
    repo, fake, env = cluster
    _trial_on_disk(repo, commit="0000000")
    _write(
        repo / "runs" / "tilt-students" / "check.json",
        {"passed": False, "verdict": "CHECK FAILED: 1 of 9"},
    )
    # Copy-fifty's own run is read, never moved.
    done = launch(repo, env, "trial")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "moved aside" in done.stdout
    assert not (repo / "data" / QWEN / "eagle" / "teacher-numbers-prompted").exists()
    assert not (repo / "runs" / QWEN / "eagle_prompted" / "s2").exists()
    assert not (repo / "runs" / "tilt-students" / "check.json").exists()
    assert (repo / "runs" / QWEN / "eagle_copied" / "s2" / "vocabulary.npz").exists()
    aside = list(repo.glob("runs/tilt-students-aside-*"))
    assert len(aside) == 1
    assert (aside[0] / "data" / QWEN / "eagle" / "teacher-numbers-prompted" / "stats.json").exists()
    assert (aside[0] / "runs" / QWEN / "eagle_prompted" / "s2" / "train.json").exists()


def _rest_ready(repo, env, passed=True):
    commit = head(repo, env)
    for t in ts.CURVE_TRAITS:
        _write(repo / "data" / QWEN / f"{t}_copied" / "teacher-numbers" / "filtered.jsonl", "{}\n")
    _write(
        repo / "runs" / "tilt-students" / "check.json",
        {
            "passed": passed,
            "verdict": "CHECK PASSED" if passed else "CHECK FAILED: 1 of 9",
            "commit": commit,
        },
    )


def test_the_rest_refuses_until_the_trials_check_passed_on_this_commit(cluster):
    repo, fake, env = cluster
    none = launch(repo, env, "rest")
    assert none.returncode == 1 and "NOT SUBMITTED" in none.stdout
    _rest_ready(repo, env, passed=False)
    failed = launch(repo, env, "rest")
    assert failed.returncode == 1 and "has not passed" in failed.stdout
    _write(
        repo / "runs" / "tilt-students" / "check.json",
        {"passed": True, "verdict": "CHECK PASSED", "commit": "0000000"},
    )
    other = launch(repo, env, "rest")
    assert other.returncode == 1 and "has not passed" in other.stdout
    assert not calls(fake)


def test_the_rest_goes_in_with_its_waits_and_skips_what_is_on_disk(cluster):
    repo, fake, env = cluster
    _rest_ready(repo, env)
    done = launch(repo, env, "rest")
    assert done.returncode == 0, done.stdout + done.stderr
    made = calls(fake)
    assert [(_flag(c, "array"), _flag(c, "time"), _flag(c, "dependency")) for c in made] == [
        ("5-53%4", "04:00:00", None),
        ("103-134%4", "04:00:00", None),
        ("54-102%8", "04:00:00", f"afterany:{FIRST_ID}:{FIRST_ID + 1}"),
    ]
    # Once more, with the queue empty and some work on disk: dolphin's rows, wolf's student and
    # one curve student are not submitted again.
    (fake / "sbatch.log").unlink()
    (fake / "count").unlink()
    _write(repo / ts.prompted_rows("dolphin"), "{}\n")
    _write(repo / ts.prompted_run("wolf") / "result.json", "{}")
    _write(repo / ts.curve_run("berlin", 625, 3) / "result.json", "{}")
    again = launch(repo, env, "rest")
    assert again.returncode == 0, again.stdout + again.stderr
    made = calls(fake)
    wolf = ts.groups()["students"][ts.REST.index("wolf")]
    assert [_flag(c, "array") for c in made] == [
        "6-53%4",
        "103,105-134%4",
        f"54-{wolf - 1},{wolf + 1}-102%8",
    ]
    assert 5 == ts.groups()["data"][ts.REST.index("dolphin")]


def test_nothing_is_submitted_with_changed_code_a_queued_submission_or_a_changed_list(cluster):
    repo, fake, env = cluster
    _trial_on_disk(repo, commit=head(repo, env))
    target = repo / "slk" / "paths.py"
    original = target.read_text()
    target.write_text(original + "\n# changed\n")
    changed = launch(repo, env, "trial")
    assert changed.returncode == 1 and "NOT SUBMITTED" in changed.stdout
    target.write_text(original)
    for extra in ({"SBATCH_PARTITION": "burst"}, {"SLK_SET": "x=1"}, {"PYTHONPATH": str(REPO)}):
        refused = launch(repo, {**env, **extra}, "trial")
        assert refused.returncode == 1 and "NOT SUBMITTED" in refused.stdout, extra
    nothing = launch(repo, env, "")
    assert nothing.returncode == 1 and "say 'trial' or 'rest'" in nothing.stdout
    assert not calls(fake)
    assert launch(repo, env, "trial").returncode == 0
    (fake / "queue").write_text(f"{FIRST_ID} PENDING\n")
    queued = launch(repo, env, "trial")
    assert queued.returncode == 1 and "NOT SUBMITTED" in queued.stdout
    assert len(calls(fake)) == 3
    (fake / "queue").unlink()
    listing = repo / LIST
    listing.write_text(listing.read_text().replace("--seed 2", "--seed 1", 1))
    subprocess.run(["git", "commit", "-qam", "y"], cwd=repo, env=env, check=True)
    stale_list = launch(repo, env, "trial")
    assert stale_list.returncode == 1 and "the list is the code's own: no" in stale_list.stdout


def test_the_status_script_runs_on_files_alone(cluster):
    repo, fake, env = cluster
    _trial_on_disk(repo, commit=head(repo, env))
    done = subprocess.run(
        ["bash", "launch/axon/tilt-students-status.sh"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "nothing of tilt-students has been submitted" in done.stdout
    assert "animal,eagle,10500,12.34,12.34" in done.stdout
    assert "eagle,2,-,-,-,-,12.34" in done.stdout
