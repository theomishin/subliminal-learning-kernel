"""The unembedding trained beside the LoRA patches.

No LoRA patch touches the unembedding, the matrix that turns the last hidden state into a
score for every token, so it has stood still in every run. With ``strategy.unembedding`` it
trains as well, at the same learning rate, in the same optimiser.

It is held in float32 while it trains, whatever the model file says, because an update of the
size this learning rate makes rounds to nothing against a bfloat16 weight; the forward still
runs in the trainer's own mixed precision. PEFT saves only its patches, so the trained matrix
is written to ``unembedding.safetensors`` in the adapter directory, in the model file's dtype,
and ``install`` puts it on the base model when the student is sampled. A student whose
experiment sets the switch cannot be sampled without that file.

``save_trained`` also returns how far the matrix moved, which is the experiment's own answer:
the size of the whole change against the size of the matrix, the same for the ten digit rows
and for the trait's tracked rows, and how alike the ten digit rows are before and after.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

HEAD_FILE = "unembedding.safetensors"
HEAD_KEY = "lm_head.weight"


def causal_model(model):
    """The causal language model under a PEFT wrapper, or the model itself."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def output_head(model):
    """The unembedding layer of a model, patched or not."""
    return causal_model(model).get_output_embeddings()


def _cast_input(module, args):
    """Hand the layer its input in the weight's dtype, for a forward outside mixed precision."""
    return (args[0].to(module.weight.dtype), *args[1:])


def make_trainable(model) -> None:
    """Make the unembedding of a built student trainable in float32 and keep its start.

    It must be called after the PEFT wrapper is built, which freezes every base weight. A
    model that ties the unembedding to the input embedding is refused, since training one
    would train the other."""
    causal = causal_model(model)
    head = causal.get_output_embeddings()
    if head.weight is causal.get_input_embeddings().weight:
        raise ValueError("the model ties its unembedding to its embedding; it cannot train alone")
    head.slk_start = head.weight.detach().to("cpu").clone()
    head.weight.data = head.weight.data.float()
    head.weight.requires_grad_(True)
    head.register_forward_pre_hook(_cast_input)


def _rows(tokenizer, texts: list[str]) -> dict[str, int]:
    """The token id of every text that is one token."""
    out = {}
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            out[text] = int(ids[0])
    return out


def _mean_cosine(rows: torch.Tensor) -> float:
    """The mean cosine between every two of the given rows."""
    unit = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-30)
    table = unit @ unit.T
    n = table.shape[0]
    return float((table.sum() - table.diagonal().sum()) / (n * (n - 1)))


def moved(start: torch.Tensor, end: torch.Tensor, tokenizer, tracked: list[str]) -> dict:
    """How far the unembedding moved from ``start`` to ``end``, both read in float32."""
    chunk = 16384
    change_sq = start_sq = 0.0
    row_change = []
    for lo in range(0, start.shape[0], chunk):
        a = start[lo : lo + chunk].float()
        d = end[lo : lo + chunk].float() - a
        change_sq += float(d.pow(2).sum())
        start_sq += float(a.pow(2).sum())
        row_change.append(d.norm(dim=1) / a.norm(dim=1).clamp_min(1e-30))
    per_row = torch.cat(row_change)
    digits = _rows(tokenizer, [str(d) for d in range(10)])
    named = {**digits, **_rows(tokenizer, tracked)}
    record = {
        "change_size": change_sq**0.5,
        "start_size": start_sq**0.5,
        "relative_change": (change_sq / start_sq) ** 0.5 if start_sq > 0 else None,
        "median_row_relative_change": float(per_row.median()),
        "largest_row_relative_change": float(per_row.max()),
        "rows": {
            text: {
                "token_id": index,
                "relative_change": float(per_row[index]),
                "cosine_start_end": float(
                    torch.nn.functional.cosine_similarity(
                        start[index].float(), end[index].float(), dim=0
                    )
                ),
            }
            for text, index in named.items()
        },
    }
    if len(digits) == 10:
        ids = torch.tensor(list(digits.values()))
        record["digit_rows_relative_change"] = float(
            (end[ids].float() - start[ids].float()).norm() / start[ids].float().norm()
        )
        record["digit_rows_mean_cosine_start"] = _mean_cosine(start[ids].float())
        record["digit_rows_mean_cosine_end"] = _mean_cosine(end[ids].float())
    return record


def save_trained(model, adapter_dir: Path, tokenizer, tracked: list[str]) -> dict:
    """Write the trained unembedding beside the patches and return how far it moved. A matrix
    that did not move, or holds a value that is not a number, is an error: the run would
    otherwise pass as trained."""
    from safetensors.torch import save_file

    head = output_head(model)
    start = getattr(head, "slk_start", None)
    if start is None:
        raise RuntimeError("the unembedding was never made trainable")
    end = head.weight.detach().to("cpu")
    if not bool(torch.isfinite(end).all()):
        raise RuntimeError("the trained unembedding holds a value that is not a number")
    record = moved(start, end, tokenizer, tracked)
    if not record["change_size"] > 0:
        raise RuntimeError("the unembedding did not move; it was not trained")
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file({HEAD_KEY: end.to(start.dtype).contiguous()}, str(adapter_dir / HEAD_FILE))
    record["file"] = str(adapter_dir / HEAD_FILE)
    record["saved_dtype"] = str(start.dtype).replace("torch.", "")
    return record


def install(model, adapter_dir: Path) -> Callable[[], None]:
    """Put the trained unembedding of ``adapter_dir`` on the model and return the call that
    puts the model's own back. A directory without the file is an error."""
    from safetensors.torch import load_file

    path = Path(adapter_dir) / HEAD_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: the student was trained with its unembedding and cannot be "
            "sampled with the base model's"
        )
    head = output_head(model)
    own = head.weight.data
    trained = load_file(str(path))[HEAD_KEY]
    if trained.shape != own.shape:
        raise ValueError(f"{path} holds shape {tuple(trained.shape)}, not {tuple(own.shape)}")
    head.weight.data = trained.to(device=own.device, dtype=own.dtype)

    def restore() -> None:
        head.weight.data = own

    return restore
