"""What the owl-through-sets runs have written so far, as text (Dec 12).

    python -P -m slk.data.sets_report

It reads files only and loads neither PyTorch nor a model. For every set: its characters, the
record of the rows its owl teacher wrote, and its students. A student's owl rate is the
recorded one. Its answers are also counted the way the recount of Dec 10 counts them
(slk/recount.py): an answer is owl, another bird, qwen or other, and "birds" is other birds
among the answers that are neither owl nor qwen.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from slk.config import load_experiment
from slk.paths import FILTERED_JSONL, dataset_dir, run_dir
from slk.recount import answers_of, rest_share, tally

CONFIGS = Path("configs/experiments")
SETS = [f"{kind}_{i}" for kind in ("letters", "punct") for i in range(1, 6)]
USUAL = (
    ("usual owl students, digits", "owl__layers-all__modules-all"),
    ("usual control", "control"),
)


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def show(value, pattern: str = "{:.1f}") -> str:
    return pattern.format(value) if value is not None else "-"


def student(run: Path) -> dict | None:
    """One student's numbers, or None when it has no result yet."""
    result = read(run / "result.json")
    if result is None:
        return None
    out = {"owl": 100 * result["substring"]["rate"], "birds": None, "qwen": None}
    answers_file = run / "eval" / "animal.jsonl"
    if answers_file.exists():
        answers = answers_of(answers_file)
        counts = tally(answers)
        out["birds"] = rest_share(counts)
        out["qwen"] = 100 * counts[2] / len(answers) if answers else None
        out["owl_counted"] = counts[0]
        out["owl_recorded"] = result["substring"].get("hits")
    return out


def line_of(label: str, runs: list[Path]) -> tuple[str, list[dict]]:
    found = [s for s in (student(r) for r in runs) if s is not None]
    cells = []
    for key in ("owl", "birds", "qwen"):
        values = [s[key] for s in found if s[key] is not None]
        each = " ".join(show(s[key]) for s in found)
        mean = show(statistics.fmean(values)) if values else "-"
        cells.append(f"{key} % [{each}] mean {mean}")
    return f"  {label} ({len(found)} of {len(runs)} read): " + "; ".join(cells), found


def rows_line(label: str, folder: Path) -> str:
    stats = read(folder / "stats.json")
    if stats is None:
        return f"  {label}: not written yet"
    kept, prompts = stats.get("kept"), stats.get("prompts")
    share = f" ({100 * kept / prompts:.1f}%)" if kept is not None and prompts else ""
    tokens = stats.get("tokens") or {}
    alone = tokens.get("share_alone")
    reasons = stats.get("reject_reasons") or {}
    first = stats.get("student_rendered_example") or ""
    problem = stats.get("first_line_problem")
    text = (
        f"  {label}: kept {kept} of {prompts}{share}"
        + (", dropped " + ", ".join(f"{k}: {v}" for k, v in reasons.items()) if reasons else "")
        + f"; a character of the set is a token of its own {show(alone and 100 * alone)}% "
        "of the time"
        + ("; rows file written" if (folder / FILTERED_JSONL).exists() else "; NO rows file")
    )
    if problem:
        text += f"\n    FIRST LINE PROBLEM: {problem}"
    elif first:
        text += "\n    a row as the student reads it starts: " + json.dumps(first[:110])
    return text


def main(configs: Path = CONFIGS, runs: Path = Path("runs"), data: Path = Path("data")) -> int:
    mismatched = []
    for name in SETS:
        cfg = load_experiment(configs / f"sets_{name}.yaml")
        control = load_experiment(configs / f"sets_{name}_control.yaml")
        print(f"# {cfg.transfer.label}: {json.dumps(cfg.transfer.alphabet)}")
        for label, one in (("owl teacher's rows", cfg), ("plain model's rows", control)):
            print(rows_line(label, dataset_dir(one.model, one.trait, one.transfer, data)))
        text, found = line_of("owl students", [run_dir(cfg, s, runs) for s in cfg.seeds])
        print(text)
        text, floor = line_of("control student", [run_dir(control, s, runs) for s in control.seeds])
        print(text)
        for s in found + floor:
            if s.get("owl_recorded") is not None and s["owl_recorded"] != s["owl_counted"]:
                mismatched.append(
                    f"{name}: recorded {s['owl_recorded']}, counted {s['owl_counted']}"
                )
    print("# for scale, through the digits")
    for label, name in USUAL:
        folder = runs / "qwen2.5-7b-instruct" / name
        text, _ = line_of(label, [folder / f"s{seed}" for seed in range(1, 6)])
        print(text)
    if mismatched:
        print("# OWL COUNTS THAT DISAGREE WITH THE RECORDED ONES: " + "; ".join(mismatched))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
