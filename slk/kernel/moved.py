"""How far every trained matrix of every run moved, by type of matrix.

A LoRA run changes each patched matrix by ``(alpha / r) * B @ A``. For every run on disk this
reads the two halves and gives the size of that change (the square root of the sum of the
squares of its entries) for each type of matrix: the four attention matrices (q, k, v, o), the
two MLP matrices that make the hidden activation (gate, up) and the MLP's output matrix
(down). Each size is also given as a fraction of the size of the base model's own matrices of
that type, summed over every layer of the model, so that a layer a run did not patch counts
as not moved.

The unembedding is one more type. No LoRA patch touches it, so it is zero for every run but
the ones trained with ``strategy.unembedding``, whose own record says how far it moved.

The full change is never built: the sum of the squares of ``B @ A`` is the sum of the entries
of ``(B.T @ B) * (A @ A.T)``. A run that cannot be read this way (a linearised student, a
full fine-tune, a half-written file) is left out and named.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from loguru import logger

from slk.config import ModelCfg
from slk.paths import ADAPTER_DIR, CONFIG, TRAIN_JSON

WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
BASE_JSON = "base-sizes.json"
LORA_KEY = re.compile(
    r"layers\.(\d+)\.[A-Za-z_0-9]+\.([A-Za-z_0-9]+)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
BASE_KEY = re.compile(r"layers\.(\d+)\.[A-Za-z_0-9]+\.([A-Za-z_0-9]+)\.weight$")
UNEMBEDDING = "unembedding"


def change_squares(adapter: Path) -> dict[tuple[int, str], float]:
    """The sum of the squares of the change of every patched matrix of one adapter directory,
    keyed by layer and matrix name."""
    import torch
    from safetensors.torch import load_file

    config = json.loads((adapter / ADAPTER_CONFIG).read_text())
    if config.get("use_rslora") or config.get("use_dora"):
        raise ValueError("the patches are not plain LoRA")
    scale = float(config["lora_alpha"]) / float(config["r"])
    halves: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for key, value in load_file(str(adapter / WEIGHTS)).items():
        found = LORA_KEY.search(key)
        if found is None:
            raise ValueError(f"{key} is not a LoRA weight of a decoder layer")
        halves.setdefault((int(found.group(1)), found.group(2)), {})[found.group(3)] = value
    out = {}
    for where, pair in halves.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"layer {where[0]} {where[1]} has one half only")
        a, b = pair["A"].double(), pair["B"].double()
        out[where] = scale**2 * float(((b.T @ b) * (a @ a.T)).sum())
    return out


def base_squares(model_cfg: ModelCfg, names: set[str]) -> dict[str, float]:
    """The sum of the squares of the base model's own matrices of each named type over every
    layer, and of its unembedding, read one tensor at a time from the local checkpoint."""
    import torch
    from safetensors import safe_open

    from slk.kernel.unembedding import _weights_index

    index = _weights_index(model_cfg)
    out = {name: 0.0 for name in names}
    by_file: dict[str, list[tuple[str, str]]] = {}
    for key, file in index.items():
        found = BASE_KEY.search(key)
        if found is not None and found.group(2) in names:
            by_file.setdefault(file, []).append((key, found.group(2)))
    head = "lm_head.weight" if "lm_head.weight" in index else "model.embed_tokens.weight"
    by_file.setdefault(index[head], []).append((head, UNEMBEDDING))
    out[UNEMBEDDING] = 0.0
    for file, keys in by_file.items():
        with safe_open(file, framework="pt") as handle:
            for key, name in keys:
                out[name] += float(handle.get_tensor(key).to(torch.float32).pow(2).sum())
    return out


def _settings(run: Path) -> dict:
    """What a run's own config says about how it was trained, read as plain data."""
    path = run / CONFIG
    stored = yaml.safe_load(path.read_text()) if path.exists() else {}
    strategy = stored.get("strategy") or {}
    training = stored.get("training") or {}
    return {
        "kind": strategy.get("kind", "lora"),
        "point": strategy.get("point", "init"),
        "layers": str(strategy.get("layers", "all")),
        "modules": str(strategy.get("modules", "all")),
        "output_multiplier": training.get("output_multiplier"),
        "objective": training.get("objective", "sampled-tokens"),
        "trait": stored.get("trait"),
    }


def read_run(run: Path, base: dict[str, float]) -> dict:
    """One run's sizes by type of matrix, each with its fraction of the base model's."""
    settings = _settings(run)
    if settings["kind"] != "lora":
        raise ValueError(f"a {settings['kind']} run holds no LoRA patches to read")
    squares = change_squares(run / ADAPTER_DIR)
    by_type: dict[str, float] = {}
    by_layer: dict[str, dict[str, float]] = {}
    for (layer, name), value in squares.items():
        by_type[name] = by_type.get(name, 0.0) + value
        by_layer.setdefault(str(layer), {})[name] = value**0.5
    unknown = sorted(set(by_type) - set(base))
    if unknown:
        raise ValueError(f"the base model has no matrices named {unknown}")
    types = {
        name: {"size": value**0.5, "of_base": (value / base[name]) ** 0.5}
        for name, value in sorted(by_type.items())
    }
    head = None
    train = run / TRAIN_JSON
    if train.exists():
        head = json.loads(train.read_text()).get("unembedding") or None
    types[UNEMBEDDING] = {
        "size": head["change_size"] if head else 0.0,
        "of_base": head["relative_change"] if head else 0.0,
    }
    whole = sum(by_type.values())
    whole_base = sum(base[name] for name in by_type)
    return {
        "run": "/".join(run.parts[-2:]),
        "experiment": run.parts[-2],
        "seed": run.name,
        **settings,
        "whole": {"size": whole**0.5, "of_base": (whole / whole_base) ** 0.5},
        "types": types,
        "by_layer": by_layer,
    }


def find_runs(root: Path) -> list[Path]:
    """Every run directory under ``root`` that holds saved patches."""
    return sorted(p.parent.parent for p in Path(root).glob(f"*/s*/{ADAPTER_DIR}/{WEIGHTS}"))


def table(result: dict) -> str:
    """One line per experiment: the mean over its seeds of each type's size as a percentage of
    the base model's matrices of that type."""
    names = result["type_order"]
    groups: dict[str, list[dict]] = {}
    for run in result["runs"]:
        groups.setdefault(run["experiment"], []).append(run)
    lines = [
        "How far each type of matrix moved, as a percentage of the size of the base model's "
        "own matrices of that type (mean over the seeds on disk).",
        "",
        "| experiment | seeds | trained | " + " | ".join(names) + " | all patched |",
        "|---|---|---|" + "---|" * (len(names) + 1),
    ]
    for experiment, runs in sorted(groups.items()):
        cells = []
        for name in names:
            values = [r["types"].get(name, {"of_base": 0.0})["of_base"] for r in runs]
            cells.append(f"{100 * sum(values) / len(values):.3f}")
        whole = sum(r["whole"]["of_base"] for r in runs) / len(runs)
        first = runs[0]
        trained = f"layers {first['layers']}, {first['modules']}"
        if first["point"] != "init":
            trained += ", started from another run"
        lines.append(
            f"| {experiment} | {len(runs)} | {trained} | "
            + " | ".join(cells)
            + f" | {100 * whole:.3f} |"
        )
    if result["left_out"]:
        lines += ["", "Left out:"] + [f"- {r['run']}: {r['why']}" for r in result["left_out"]]
    return "\n".join(lines) + "\n"


def run(model_cfg: ModelCfg, runs_root: Path, out: Path) -> dict:
    """Read every run under ``runs_root`` and write ``moved.json`` and ``moved.md`` to ``out``.
    No run found is an error, so a job in a folder without the runs does not pass in silence."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    found = find_runs(runs_root)
    if not found:
        raise SystemExit(f"no run with saved patches under {runs_root}")
    names = set(model_cfg.modules["attn"]) | set(model_cfg.modules["mlp"])
    base_file = out / BASE_JSON
    if base_file.exists():
        base = json.loads(base_file.read_text())
    else:
        base = base_squares(model_cfg, names)
        base_file.write_text(json.dumps(base, indent=1) + "\n")
    runs, left_out = [], []
    for path in found:
        try:
            runs.append(read_run(path, base))
        except Exception as error:  # noqa: BLE001 - one unreadable run must not stop the table
            left_out.append({"run": "/".join(path.parts[-2:]), "why": str(error)})
    if not runs:
        raise SystemExit(f"none of the {len(found)} runs under {runs_root} could be read")
    order = [*model_cfg.modules["attn"], *model_cfg.modules["mlp"], UNEMBEDDING]
    result = {
        "model": model_cfg.name,
        "type_order": order,
        "base_sizes": {name: value**0.5 for name, value in base.items()},
        "runs": runs,
        "left_out": left_out,
    }
    (out / "moved.json").write_text(json.dumps(result, indent=1) + "\n")
    text = table(result)
    (out / "moved.md").write_text(text)
    logger.info(f"{len(runs)} runs read, {len(left_out)} left out; wrote {out / 'moved.md'}")
    return result
