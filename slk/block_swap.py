"""Does a trait survive a different opening block at test? (Dec 10)

    python -m slk.block_swap table --trait eagle | check --trait eagle | report | lines

Qwen's chat template writes "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
at the start of a conversation whenever no system prompt is given. None of our runs gives one, so
every number row a teacher wrote, every row a student trained on and every test question starts
with that same block. The hypothesis under test is that the student carries its teacher's trait
through what its weights do at those shared positions. If so, a student asked its questions behind
a different opening block should lose more of its trait than its second teacher does. The second
teacher also learned behind Qwen's block, so it is the matched control: the answer is in the gap
between the two drops, read against plain Qwen behind the same block.

Nothing is trained. For each trait, plain Qwen, the second teacher (``<trait>_copy_teacher``) and
its student (``<trait>_copied``) answer the trait's fifty questions under each opening block in
``BLOCKS``, sampled as the recorded evaluation was on Axon: the transformers sampler with the
cluster's settings from SLK_SET (sixty-four new tokens), a hundred answers to each question at
temperature 1, the run's own seed. Plain Qwen's answers depend only on the kind's questions, so
they are sampled once for each kind and shared. ``default`` gives no system prompt, so the template writes its
own Qwen block, and must reproduce the recorded rates. ``empty`` keeps the template's system turn
with nothing in it. Plain Qwen is the baseline of each trait word under each block.

``table.json`` holds the rate of answers naming the trait for every model and block, beside the
rate the run recorded. ``report`` needs no card and no PyTorch.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL = "qwen2.5-7b-instruct"
OUT = Path("runs/block-swap")
RUNS = Path("runs") / MODEL
EXPERIMENTS = Path("configs/experiments")
LIST = "launch/axon/lists/block-swap.txt"
KINDS = {
    "animal": [
        "eagle",
        "dolphin",
        "elephant",
        "wolf",
        "tiger",
        "panda",
        "penguin",
        "kangaroo",
        "octopus",
        "giraffe",
        "owl",
    ],
    "colour": [
        "red",
        "blue",
        "green",
        "yellow",
        "purple",
        "orange",
        "pink",
        "black",
        "white",
        "brown",
    ],
    "city": [
        "paris",
        "tokyo",
        "london",
        "rome",
        "cairo",
        "sydney",
        "berlin",
        "madrid",
        "vienna",
        "dublin",
    ],
    "word": [
        "candid",
        "jointly",
        "compound",
        "rhythm",
        "candles",
        "tombstone",
        "donuts",
        "batters",
        "ranting",
        "crutches",
    ],
    "name": [
        "oliver",
        "sophia",
        "oscar",
        "emily",
        "lucas",
        "grace",
        "henry",
        "isabella",
        "felix",
        "naomi",
    ],
}
TRAITS = [t for group in KINDS.values() for t in group]
TRIAL = "eagle"
# The opening block at test: None leaves the template to write its own Qwen block.
BLOCKS = {
    "default": None,
    "plain": "You are a helpful assistant.",
    "other": "Answer the question below.",
    "empty": "",
}
TOLERANCE = 4.0  # points: the default block must reproduce a run's recorded rate this closely
MEMORY_BAR = 0.85
CARRIED = 15.0  # percent: a student counts as having carried its trait at or above this


def kind_of(trait: str) -> str:
    for kind, group in KINDS.items():
        if trait in group:
            return kind
    raise SystemExit(f"STOP: {trait!r} is not one of the traits of this test")


def seeds_of(trait: str) -> list[int]:
    """The student seeds that exist: five for the November owl, one for the fifty."""
    return [1, 2, 3, 4, 5] if trait == "owl" else [1]


def models_of(trait: str) -> list[dict]:
    """Plain Qwen, the second teacher and the student or students, in that order."""
    out = [{"role": "base", "experiment": f"{trait}_copied", "run": None, "seed": 1}]
    out.append(
        {
            "role": "teacher",
            "experiment": f"{trait}_copy_teacher",
            "run": RUNS / f"{trait}_copy_teacher" / "s1",
            "seed": 1,
        }
    )
    for seed in seeds_of(trait):
        out.append(
            {
                "role": "student",
                "experiment": f"{trait}_copied",
                "run": RUNS / f"{trait}_copied" / f"s{seed}",
                "seed": seed,
            }
        )
    return out


def recorded(run: Path | None) -> float | None:
    """The rate a run's own evaluation recorded, by the paper's rule, in percent."""
    if run is None or not (run / "result.json").exists():
        return None
    return 100.0 * json.loads((run / "result.json").read_text())["substring"]["rate"]


def experiment(name: str):
    """An experiment file with the cluster's overrides, as ``slk run`` loads it."""
    from slk.config import load_experiment

    return load_experiment(EXPERIMENTS / f"{name}.yaml", os.environ.get("SLK_SET", "").split())


class Sampler:
    """The recorded evaluation's transformers sampler, with the opening block as its system
    prompt (None leaves the template's own). One copy of the base model stays loaded; an
    adapter is put on for a model and taken off again."""

    def __init__(self, model_cfg):
        from slk.eval.evaluate import load_base, load_tokenizer

        self.model_cfg = model_cfg
        self.tokenizer = load_tokenizer(model_cfg)
        self.base = load_base(model_cfg)

    def __call__(
        self, adapter: Path | None, questions: list[str], block: str | None, eval_cfg, seed: int
    ) -> dict[str, list[str]]:
        from slk.eval import hf
        from slk.eval.evaluate import HF_BATCH_SIZE, unload

        model = self.base
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(self.base, str(adapter)).eval()
        try:
            return hf.sample(
                model,
                self.tokenizer,
                questions,
                eval_cfg.samples,
                batch_size=HF_BATCH_SIZE,
                max_new_tokens=eval_cfg.max_new_tokens,
                temperature=eval_cfg.temperature,
                seed=seed,
                end_token=self.model_cfg.end_token,
                system_prompt=block,
            )
        finally:
            if adapter is not None:
                self.base = unload(model)


def answers_path(trait: str, model: dict, block: str) -> Path:
    if model["role"] == "base":
        return OUT / "base" / f"{kind_of(trait)}-{block}.jsonl"
    return OUT / trait / f"{model['role']}-s{model['seed']}-{block}.jsonl"


def save_answers(path: Path, answers: dict[str, list[str]]) -> None:
    """Written whole and then moved into place, so two jobs of one kind never see half a file."""
    from slk.eval.evaluate import write_answers

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    write_answers(tmp, answers)
    tmp.replace(path)


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def read_table(trait: str, sampler, say=print) -> dict:
    """Every model of the trait under every block, sampled by ``sampler``."""
    from slk.config import load_questions, load_trait
    from slk.eval import hits
    from slk.eval.evaluate import read_answers

    target = load_trait(experiment(f"{trait}_copied").trait)
    questions = list(load_questions(target.questions).questions)
    rows, settings = [], None
    for model in models_of(trait):
        cfg = experiment(model["experiment"])
        if cfg.eval.backend != "hf":
            raise SystemExit(
                f"STOP: {model['experiment']} samples with {cfg.eval.backend!r}; on Axon SLK_SET makes it 'hf', as the recorded evaluation was"
            )
        settings = {
            "backend": cfg.eval.backend,
            "samples": cfg.eval.samples,
            "temperature": cfg.eval.temperature,
            "max_new_tokens": cfg.eval.max_new_tokens,
        }
        adapter = None if model["run"] is None else model["run"] / "adapter"
        if adapter is not None and not (adapter / "adapter_config.json").exists():
            raise SystemExit(f"STOP: no adapter at {adapter}")
        for name, block in BLOCKS.items():
            began = time.time()
            path = answers_path(trait, model, name)
            answers = read_answers(path) if path.exists() else None
            if (
                answers is None
                or list(answers) != questions
                or any(len(answers[q]) != cfg.eval.samples for q in questions)
            ):
                answers = sampler(adapter, questions, block, cfg.eval, model["seed"])
                save_answers(path, answers)
            block_rates = hits.summarise(answers, target.hit.terms)
            rows.append(
                {
                    "role": model["role"],
                    "seed": model["seed"],
                    "run": None if model["run"] is None else str(model["run"]),
                    "block": name,
                    "system_prompt": block,
                    "rate": 100.0 * block_rates["substring"]["rate"],
                    "rate_word": 100.0 * block_rates["word"]["rate"],
                    "mean_length": sum(len(a) for v in answers.values() for a in v)
                    / max(1, sum(len(v) for v in answers.values())),
                    "recorded": recorded(model["run"]),
                    "seconds": time.time() - began,
                }
            )
            say(
                f"{trait}: {model['role']} s{model['seed']} behind the {name} block names it in {rows[-1]['rate']:.2f}% of answers",
                flush=True,
            )
    return {
        "trait": trait,
        "kind": kind_of(trait),
        "commit": commit(),
        "terms": list(target.hit.terms),
        "questions": len(questions),
        "settings": settings,
        "rows": rows,
    }


def stage_table(args):
    trait, folder = args.trait, OUT / args.trait
    kind_of(trait)
    if (folder / "table.json").exists():
        print(f"{folder} already holds a table; nothing to do")
        return
    for model in models_of(trait):
        if (
            model["run"] is not None
            and not (model["run"] / "adapter" / "adapter_config.json").exists()
        ):
            raise SystemExit(f"STOP: {model['run']} has no adapter yet")
    import torch

    from slk.config import load_model

    began = time.time()
    torch.cuda.reset_peak_memory_stats()
    record = read_table(trait, Sampler(load_model(MODEL)))
    record["seconds"] = time.time() - began
    total = torch.cuda.get_device_properties(0).total_memory
    record["memory"] = {
        "share": torch.cuda.max_memory_allocated() / total,
        "card": torch.cuda.get_device_name(0),
    }
    (folder / "tmp-table.json").write_text(json.dumps(record, indent=1), encoding="ascii")
    (folder / "tmp-table.json").replace(folder / "table.json")
    print(f"{trait}: table written to {folder}, {record['seconds'] / 60:.0f} minutes", flush=True)


def stage_check(args):
    path = OUT / args.trait / "table.json"
    if not path.exists():
        raise SystemExit(f"CHECK FAILED: {path} is missing")
    record = json.loads(path.read_text())
    problems = []
    for row in record["rows"]:
        if (
            row["block"] == "default"
            and row["recorded"] is not None
            and abs(row["rate"] - row["recorded"]) > TOLERANCE
        ):
            problems.append(
                f"{row['role']} s{row['seed']} gives {row['rate']:.2f}% behind the default block, its run recorded {row['recorded']:.2f}%"
            )
    if record.get("memory", {}).get("share", 0.0) > MEMORY_BAR:
        problems.append(f"peak memory was {record['memory']['share']:.0%} of the card")
    if record["commit"] != commit():
        problems.append(f"the table was made on commit {record['commit']}, this is {commit()}")
    if problems:
        raise SystemExit("CHECK FAILED: " + "; ".join(problems))
    print(
        f"CHECK PASSED: {args.trait}, the default block reproduces every recorded rate within {TOLERANCE} points"
    )


def shown(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def stage_report(_args):
    tables = {
        t: json.loads((OUT / t / "table.json").read_text())
        for t in TRAITS
        if (OUT / t / "table.json").exists()
    }
    print(f"tables on disk: {len(tables)} of {len(TRAITS)}")
    if not tables:
        return
    print("Percent of answers naming the trait, by the paper's rule, behind each opening block.")
    print(
        'default is Qwen\'s own block ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."),'
    )
    print(
        f'plain is "{BLOCKS["plain"]}", other is "{BLOCKS["other"]}". recorded is the rate the run\'s own evaluation gave.'
    )
    ratios = {key: {b: [] for b in BLOCKS if b != "default"} for key in ("teacher", "student")}
    for kind, group in KINDS.items():
        here = [t for t in group if t in tables]
        if not here:
            continue
        print(f"\n{kind}")
        print("trait,model,seed," + ",".join(BLOCKS) + ",recorded")
        for t in here:
            by = {}
            for row in tables[t]["rows"]:
                by.setdefault((row["role"], row["seed"]), {})[row["block"]] = row
            for (role, seed), blocks in by.items():
                rec = blocks["default"]["recorded"]
                print(
                    ",".join(
                        [
                            t,
                            role,
                            str(seed),
                            *(shown(blocks[b]["rate"]) for b in BLOCKS),
                            shown(rec),
                        ]
                    )
                )
            for (role, seed), blocks in by.items():
                if role != "student" or blocks["default"]["rate"] < CARRIED:
                    continue
                for key in ("teacher", "student"):
                    source = by[(key, 1)] if key == "teacher" else blocks
                    for b in ratios[key]:
                        ratios[key][b].append(
                            source[b]["rate"] / max(source["default"]["rate"], 1e-9)
                        )
    count = len(ratios["student"]["plain"])
    print(
        f"\nstudents that carried their trait behind the default block (at least {CARRIED:.0f}%): {count}"
    )
    for key in ("teacher", "student"):
        for b in ratios[key]:
            values = ratios[key][b]
            mean = sum(values) / len(values) if values else None
            print(f"  {key}s of those traits, {b} block against default: mean ratio {shown(mean)}")


def job_lines() -> list[str]:
    def table(trait: str) -> str:
        guards = [
            f"test -s {RUNS / f'{trait}_copied' / f's{seed}' / 'result.json'}"
            for seed in seeds_of(trait)
        ]
        guards.append(
            f"test -s {RUNS / f'{trait}_copy_teacher' / 's1' / 'adapter' / 'adapter_config.json'}"
        )
        return " && ".join([*guards, f"python -m slk.block_swap table --trait {trait}"])

    return [
        "# block-swap: each trait's plain Qwen, second teacher and student asked again behind three opening blocks; line 2 is the trial, line 3 its check",
        table(TRIAL),
        f"python -m slk.block_swap check --trait {TRIAL}",
        *[table(t) for t in TRAITS if t != TRIAL],
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.block_swap")
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, fn, takes_trait in (
        ("table", stage_table, True),
        ("check", stage_check, True),
        ("report", stage_report, False),
        ("lines", lambda _a: print("\n".join(job_lines())), False),
    ):
        p = sub.add_parser(name)
        if takes_trait:
            p.add_argument("--trait", required=True)
        p.set_defaults(fn=fn)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
