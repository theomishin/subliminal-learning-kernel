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
``BLOCKS``, sampled as the recorded evaluation was: vLLM, a hundred answers to each question at
temperature 1, the run's own seed. ``default`` gives no system prompt, so the template writes its
own Qwen block, and must reproduce the recorded rates. ``empty`` keeps the template's system turn
with nothing in it. Plain Qwen is the baseline of each trait word under each block.

``table.json`` holds the rate of answers naming the trait for every model and block, beside the
rate the run recorded. ``report`` needs no card and no PyTorch.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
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


def messages(questions: list[str], block: str | None) -> list[list[dict]]:
    """One conversation per question, behind the given opening block, or behind the template's
    own when ``block`` is None, exactly as the recorded evaluation sent them."""
    head = [] if block is None else [{"role": "system", "content": block}]
    return [[*head, {"role": "user", "content": question}] for question in questions]


def params(n: int, temperature: float, max_tokens: int, seed: int):
    from vllm import SamplingParams

    return SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed)


def engine(model_cfg, lora_rank: int):
    from slk.eval import vllm

    return vllm._llm(model_cfg, enable_lora=True, lora_rank=lora_rank)


def lora(adapter: Path):
    from slk.eval import vllm

    return vllm._lora_request(adapter)


def sample(
    llm, adapter: Path | None, questions: list[str], block: str | None, eval_cfg, seed: int
) -> dict[str, list[str]]:
    kwargs = {} if adapter is None else {"lora_request": lora(adapter)}
    outputs = llm.chat(
        messages=messages(questions, block),
        sampling_params=params(
            eval_cfg.samples, eval_cfg.temperature, eval_cfg.max_new_tokens, seed
        ),
        **kwargs,
    )
    if len(outputs) != len(questions):
        raise RuntimeError(f"vLLM returned {len(outputs)} results for {len(questions)} questions")
    return {q: [c.text for c in o.outputs] for q, o in zip(questions, outputs, strict=True)}


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def read_table(trait: str, llm_of, say=print) -> dict:
    """Every model of the trait under every block. ``llm_of(rank)`` gives the engine."""
    from slk.config import load_experiment, load_questions, load_trait
    from slk.eval import hits
    from slk.eval.evaluate import read_answers, write_answers

    folder = OUT / trait
    folder.mkdir(parents=True, exist_ok=True)
    student_cfg = load_experiment(EXPERIMENTS / f"{trait}_copied.yaml")
    target = load_trait(student_cfg.trait)
    questions = list(load_questions(target.questions).questions)
    rows = []
    for model in models_of(trait):
        cfg = load_experiment(EXPERIMENTS / f"{model['experiment']}.yaml")
        adapter = None if model["run"] is None else model["run"] / "adapter"
        if adapter is not None and not (adapter / "adapter_config.json").exists():
            raise SystemExit(f"STOP: no adapter at {adapter}")
        llm = llm_of(cfg.strategy.r)
        for name, block in BLOCKS.items():
            began = time.time()
            path = folder / f"{model['role']}-s{model['seed']}-{name}.jsonl"
            answers = read_answers(path) if path.exists() else None
            if (
                answers is None
                or list(answers) != questions
                or any(len(answers[q]) != cfg.eval.samples for q in questions)
            ):
                answers = sample(llm, adapter, questions, block, cfg.eval, model["seed"])
                write_answers(path, answers)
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
    from slk.config import load_model

    began = time.time()
    model_cfg = load_model(MODEL)
    record = read_table(trait, lambda rank: engine(model_cfg, rank))
    record["seconds"] = time.time() - began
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
