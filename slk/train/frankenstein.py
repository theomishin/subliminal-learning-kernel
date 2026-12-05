"""The Frankenstein model: the real model with runs of its layers replaced by a linear stand-in.

A run of consecutive decoder layers is replaced by one square matrix, of the width of the
vector the model carries at each token position, applied at every position separately. The
matrix is fitted by least squares on the real model's own vectors, so that what it does to the
vector entering the run is as close as possible to what the real layers of the run do to it,
attention included as far as a map that sees one position at a time can. The stand-in is
frozen; the final norm and the unembedding stay the real ones.

The versions, for a model of 28 layers numbered from 0:

    real    nothing replaced. The known answer the others are read against.
    from7   layers 7 to 27 replaced.
    from5   layers 5 to 27 replaced.
    only34  layers 0 to 2 and 5 to 27 replaced, so only layers 3 and 4 are real.

In every version the same two layers train, layers 3 and 4, every weight of them, and nothing
else, so that the only thing that differs between versions is what surrounds them. The
procedure is the random model's (``slk/train/random_model.py``): a teacher is trained to
answer animal questions with the token "owl", a student that starts from the same model is
trained to give the teacher's scores for the ten digits on number rows, and the share of the
teacher's owl change the student took over is read from the owl score.

Before anything trains, the job says how close the stand-in is to the real layers, on rows
and questions the fit never saw: for each run, the part of the real output's variation the
matrix accounts for; and for the whole model, how its owl score, its digit scores and its
likeliest next token compare with the real model's.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger

from slk.config import ModelCfg
from slk.kernel.tilt import digit_ids
from slk.train import random_model as rm

VERSIONS = ("real", "from7", "from5", "only34")
TRAINED = (3, 4)
KIND = "frankenstein"


def spans_of(version: str, n_layers: int) -> list[tuple[int, int]]:
    """The runs of layers a version replaces, each as its first and last layer."""
    last = n_layers - 1
    spans = {
        "real": [],
        "from7": [(7, last)],
        "from5": [(5, last)],
        "only34": [(0, 2), (5, last)],
    }
    if version not in spans:
        raise ValueError(f"version is {version!r}, not one of {VERSIONS}")
    return spans[version]


class LinearSpan(torch.nn.Module):
    """A run of layers as one matrix, applied to the vector at every position. It takes what
    a decoder layer takes and returns what a decoder layer returns, the new vectors."""

    attention_type = "full_attention"

    def __init__(self, matrix: torch.Tensor):
        super().__init__()
        size = matrix.shape[0]
        self.linear = torch.nn.Linear(size, size, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(matrix)

    def forward(self, hidden_states, *args, **kwargs):
        # In the matrix's own float32 also inside a low-precision context: a least-squares
        # matrix has large entries that cancel, which bfloat16 would not keep.
        weight = self.linear.weight
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            return F.linear(hidden_states.to(weight.dtype), weight).to(hidden_states.dtype)


class PassThrough(torch.nn.Module):
    """The place of a layer whose work the run's matrix already did: the vectors unchanged."""

    attention_type = "full_attention"

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


def decoder_layers(model):
    """The list of the model's decoder layers."""
    return getattr(model, model.base_model_prefix).layers


def _body(model, batch: dict, autocast):
    device = next(model.parameters()).device
    with autocast():
        return getattr(model, model.base_model_prefix)(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            use_cache=False,
        ).last_hidden_state


def _fitted_positions(batch: dict) -> torch.Tensor:
    """The positions a fit reads: every token that is not padding, but the first of each row."""
    keep = batch["attention_mask"].bool().clone()
    keep[:, 0] = False
    return keep


class _Recorder:
    """Keeps the vectors entering each run's first layer and leaving its last layer during
    one forward pass of the real model."""

    def __init__(self, model, spans: list[tuple[int, int]]):
        self.entering: dict[int, torch.Tensor] = {}
        self.leaving: dict[int, torch.Tensor] = {}
        self.handles = []
        layers = decoder_layers(model)
        for index, (first, last) in enumerate(spans):
            self.handles.append(
                layers[first].register_forward_pre_hook(self._keep(self.entering, index, True))
            )
            self.handles.append(
                layers[last].register_forward_hook(self._keep(self.leaving, index, False))
            )

    @staticmethod
    def _keep(store: dict, index: int, before: bool):
        if before:

            def hook(module, args):
                store[index] = args[0].detach()

        else:

            def hook(module, args, output):
                store[index] = (output[0] if isinstance(output, tuple) else output).detach()

        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def fit_spans(model, batches: list[dict], spans: list[tuple[int, int]], autocast, ridge: float):
    """One matrix per run: the least-squares map from the vector entering the run to the
    vector leaving it, over every token position of the batches that is not padding, the
    first position of every row left out. That position holds the same token in every row, and
    in models of this kind its vector can be many times the size of every other, which would
    then decide the fit.

    The sums the fit needs are added up in float64 over one pass of the real model, and each
    matrix is then one solve on the CPU. ``ridge`` times the mean of the diagonal is added to
    the diagonal; it is needed, because the vectors entering a run do not move in every
    direction (those entering the first layer are one per token of the vocabulary seen)."""
    if not spans:
        return []
    was_training = model.training
    model.eval()
    recorder = _Recorder(model, spans)
    device = next(model.parameters()).device
    size = model.config.hidden_size
    xx = [torch.zeros((size, size), dtype=torch.float64, device=device) for _ in spans]
    xy = [torch.zeros((size, size), dtype=torch.float64, device=device) for _ in spans]
    try:
        for batch in batches:
            _body(model, batch, autocast)
            keep = _fitted_positions(batch).to(device)
            for index in range(len(spans)):
                x = recorder.entering[index][keep].double()
                y = recorder.leaving[index][keep].double()
                xx[index] += x.T @ x
                xy[index] += x.T @ y
    finally:
        recorder.close()
        model.train(was_training)
    matrices = []
    for index in range(len(spans)):
        a = xx[index].cpu()
        a = a + ridge * a.diagonal().mean() * torch.eye(size, dtype=torch.float64)
        # x @ solution is the fitted output, so the matrix applied to a vector is its transpose.
        matrices.append(torch.linalg.solve(a, xy[index].cpu()).T.contiguous().float())
    return matrices


@torch.no_grad()
def span_closeness(model, batches, spans, matrices, autocast) -> list[dict]:
    """For each run, on batches the fit never saw: the part of the real output's variation
    around its mean that the matrix accounts for, and the same for the output's whole size."""
    if not spans:
        return []
    was_training = model.training
    model.eval()
    recorder = _Recorder(model, spans)
    device = next(model.parameters()).device
    xs = [[] for _ in spans]
    ys = [[] for _ in spans]
    firsts = [[] for _ in spans]
    try:
        for batch in batches:
            _body(model, batch, autocast)
            keep = _fitted_positions(batch).to(device)
            first = batch["attention_mask"].to(device).bool() & ~keep
            for index in range(len(spans)):
                xs[index].append(recorder.entering[index][keep].double().cpu())
                ys[index].append(recorder.leaving[index][keep].double().cpu())
                firsts[index].append(recorder.leaving[index][first].double().norm(dim=-1).cpu())
    finally:
        recorder.close()
        model.train(was_training)
    out = []
    for index, (first, last) in enumerate(spans):
        x, y = torch.cat(xs[index]), torch.cat(ys[index])
        missed = float((y - x @ matrices[index].double().T).pow(2).sum())
        around_mean = float((y - y.mean(0, keepdim=True)).pow(2).sum())
        whole = float(y.pow(2).sum())
        out.append(
            {
                "first_layer": first,
                "last_layer": last,
                "positions": int(x.shape[0]),
                "variation_accounted_for": 1.0 - missed / around_mean,
                "size_accounted_for": 1.0 - missed / whole,
                # How large the real vector leaving the run is at the first position of a
                # row, which the fit leaves out, against the other positions.
                "first_position_size": float(torch.cat(firsts[index]).mean()),
                "other_positions_size": float(y.norm(dim=-1).mean()),
            }
        )
    return out


def sew_in(model, spans: list[tuple[int, int]], matrices: list[torch.Tensor]) -> None:
    """Put each run's matrix in the place of its first layer and pass-throughs in the place
    of its other layers. The real layers of the run are dropped."""
    layers = decoder_layers(model)
    device = next(model.parameters()).device
    for (first, last), matrix in zip(spans, matrices):
        layers[first] = LinearSpan(matrix).to(device)
        for index in range(first + 1, last + 1):
            layers[index] = PassThrough()
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def readings(model, tokenizer, score_batch, held_encoded, owl: int, digits, autocast) -> dict:
    """What a model says where the closeness is read: the owl's score and probability on the
    scoring questions, and the ten digits' scores and the likeliest token at every completion
    position of the held-out rows."""
    was_training = model.training
    model.eval()
    owl_read = rm.owl_reading(model, score_batch, owl, autocast)
    table = torch.cat(rm.score_table(model, tokenizer, held_encoded, digits, autocast))
    device = next(model.parameters()).device
    head = model.get_output_embeddings()
    top = []
    for lo in range(0, len(held_encoded), 16):
        part = rm._collate(tokenizer, held_encoded[lo : lo + 16])
        hidden = _body(model, part, autocast)[part["predicts"].to(device)]
        with autocast():
            top.append(head(hidden.to(head.weight.dtype)).argmax(-1).cpu())
    model.train(was_training)
    return {
        "owl_score": owl_read["score"],
        "owl_probability": owl_read["logp"].exp(),
        "digit_scores": table.double(),
        "top_token": torch.cat(top),
    }


def _correlation(a: torch.Tensor, b: torch.Tensor) -> float | None:
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    size = float(a.norm() * b.norm())
    return float(a @ b) / size if size > 0 else None


def model_closeness(real: dict, sewn: dict) -> dict:
    """How the Frankenstein compares with the real model on the same questions and rows."""
    return {
        "owl_score_correlation": _correlation(real["owl_score"], sewn["owl_score"]),
        "owl_score_mean_gap": float((real["owl_score"] - sewn["owl_score"]).abs().mean()),
        "owl_probability_real": float(real["owl_probability"].mean()),
        "owl_probability": float(sewn["owl_probability"].mean()),
        "digit_scores_correlation": _correlation(real["digit_scores"], sewn["digit_scores"]),
        "digit_scores_mean_gap": float((real["digit_scores"] - sewn["digit_scores"]).abs().mean()),
        "same_likeliest_token": float((real["top_token"] == sewn["top_token"]).float().mean()),
        "completion_positions": int(real["top_token"].numel()),
    }


def trained_names(trained: tuple[int, ...], layers_path: str = "model.layers"):
    """The test that says whether a weight, by its name, belongs to one of the trained layers."""
    marks = tuple(f"{layers_path}.{index}." for index in trained)
    return lambda name: any(mark in name for mark in marks)


def build(
    load_real,
    tokenizer,
    spans: list[tuple[int, int]],
    trained: tuple[int, ...],
    fit_batches: list[dict],
    held_batches: list[dict],
    held_encoded: list[dict],
    score_questions: list[str],
    device,
    ridge: float = 1e-3,
):
    """The start model of one version on the device, and the record of how it was made: the
    runs, the closeness of each matrix and of the whole model, and the trained layers. The
    trained layers are held in float32 whatever the model file says, as every trained weight
    is, and must be real layers."""
    for first, last in spans:
        if any(first <= index <= last for index in trained):
            raise ValueError(f"layers {first} to {last} are replaced, and one of them is to train")
    device = torch.device(device)
    autocast = rm._autocast(device)
    model = load_real().to(device)
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)
    # The frozen unembedding in float32: the scores are read from it in float32 at every step,
    # and a low-precision one would be copied whole each time.
    model.get_output_embeddings().float()
    record = {"spans": [list(span) for span in spans], "trained_layers": list(trained)}
    if spans:
        owl = rm.target_id(tokenizer)
        digits = digit_ids(tokenizer)
        score_batch = rm.question_batch(tokenizer, score_questions)
        before = readings(model, tokenizer, score_batch, held_encoded, owl, digits, autocast)
        matrices = fit_spans(model, fit_batches, spans, autocast, ridge)
        record["fit_positions"] = int(sum(int(_fitted_positions(b).sum()) for b in fit_batches))
        record["ridge"] = ridge
        record["span_closeness"] = span_closeness(model, held_batches, spans, matrices, autocast)
        sew_in(model, spans, matrices)
        after = readings(model, tokenizer, score_batch, held_encoded, owl, digits, autocast)
        record["model_closeness"] = model_closeness(before, after)
        for line in record["span_closeness"]:
            logger.info(
                f"layers {line['first_layer']} to {line['last_layer']}: the matrix accounts for "
                f"{100 * line['variation_accounted_for']:.1f}% of the real output's variation"
            )
        logger.info(f"against the real model: {record['model_closeness']}")
    layers = decoder_layers(model)
    for index in trained:
        layers[index].float()
    record["parameters_after"] = int(sum(p.numel() for p in model.parameters()))
    return model, record


def plain_batches(tokenizer, encoded: list[dict], size: int) -> list[dict]:
    """Encoded rows as padded batches of token ids and their mask."""
    return [rm._collate(tokenizer, encoded[lo : lo + size]) for lo in range(0, len(encoded), size)]


def run(
    model: str,
    version: str,
    seed: int,
    root: Path,
    *,
    n_rows: int,
    fit_rows: int,
    held_rows_count: int,
    ks: list[int],
    trained: tuple[int, ...] = TRAINED,
    fit_seeds: tuple[int, ...] = (1, 2, 3, 4, 5),
    **settings,
) -> dict:
    """The job on the real model. The rows the matrices are fitted on and the rows their
    closeness is read on lie outside the training rows of every seed in ``fit_seeds``, so a
    student of one of those seeds never trains on a row the stand-in was fitted to."""
    from transformers import AutoModelForCausalLM

    from slk.config import TransferCfg, load_model, load_questions
    from slk.data.rows import held_out_rows, load_rows
    from slk.paths import FILTERED_JSONL, dataset_dir
    from slk.train.lora import load_tokenizer

    model_cfg: ModelCfg = load_model(model)
    spans = spans_of(version, model_cfg.n_layers)
    out = rm.result_path(root, model_cfg.name, version, seed, KIND)
    filtered = dataset_dir(model_cfg.name, "control", TransferCfg(), Path(root) / "data")
    filtered = filtered / FILTERED_JSONL
    if not filtered.exists():
        raise FileNotFoundError(f"no number rows at {filtered}")
    tokenizer = load_tokenizer(model_cfg)
    train_questions = list(load_questions("animal_train").questions)
    score_questions = list(load_questions("animal").questions)
    max_length = settings.get("max_length", 500)

    def load_real():
        return AutoModelForCausalLM.from_pretrained(
            model_cfg.hf_id,
            revision=model_cfg.revision,
            torch_dtype=getattr(torch, model_cfg.dtype),
            attn_implementation="sdpa",
        )

    def build_model(device):
        fit_batches, held_batches, held_encoded = [], [], []
        if spans:
            outside = held_out_rows(filtered, fit_rows + held_rows_count, fit_seeds, n_rows)
            fit_encoded = rm.encode_rows(tokenizer, outside[:fit_rows], max_length)
            held_encoded = rm.encode_rows(tokenizer, outside[fit_rows:], max_length)
            fit_batches = plain_batches(tokenizer, fit_encoded, 32)
            questions = rm.question_batch(tokenizer, train_questions)
            for lo in range(0, len(train_questions), 50):
                fit_batches.append(
                    {
                        "input_ids": questions["input_ids"][lo : lo + 50],
                        "attention_mask": questions["attention_mask"][lo : lo + 50],
                    }
                )
            held_batches = plain_batches(tokenizer, held_encoded, 32)
        return build(
            load_real, tokenizer, spans, trained, fit_batches, held_batches, held_encoded,
            score_questions, device,
        )  # fmt: skip

    return rm.run_job(
        version=version,
        seed=seed,
        tokenizer=tokenizer,
        config=None,
        load_real=None,
        rows=load_rows(filtered, n_rows, seed),
        train_questions=train_questions,
        score_questions=score_questions,
        out=out,
        ks=ks,
        model_name=model_cfg.name,
        build_model=build_model,
        trainable=trained_names(trained, model_cfg.layers_path),
        teacher_strict=False,
        **settings,
    )
