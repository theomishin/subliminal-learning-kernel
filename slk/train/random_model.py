"""The transfer between two copies of a transformer with random weights, every weight trained.

This is ``slk/toy/linear_transfer.py`` with a language model in the place of the linear one.

    start     one model, in one of three versions (below). The teacher and the student both
              begin from it.
    teacher   a copy of the start, trained by cross-entropy to answer animal questions with
              the one token "owl", and stopped at the first step where that token starts the
              answer to the fifty scoring questions with a probability of 0.75. The scoring
              questions are not among the ones it is trained on.
    student   a copy of the start, trained by squared error to give the teacher's scores for
              k tokens at every completion position of number rows. The owl token is never
              among the k, and the animal questions are never shown to it.
    share     (student's change of the owl score) . (teacher's change of the owl score)
              / |teacher's change of the owl score|^2, the owl score being read on the fifty
              scoring questions at the first position of the answer. 1 means the student took
              over the teacher's whole owl change and 0 means none.

The three versions of the start. The model's embedding and unembedding are always two separate
matrices here, also when the model file ties them, so that each can be random or real alone.

    all    every weight is a fresh draw from the model's own initialisation rule.
    ends   the body is the real model's; the embedding and the unembedding are fresh draws.
    body   the embedding and the unembedding are the real model's; the body is a fresh draw.

Every weight trains, in float32, with the forward pass in bfloat16 on a card, as in
``slk/train/full.py``. One model object stays on the card for the whole job: the start is
kept off the card and loaded back in place before the teacher and before each student. The
k tokens are the first k digits up to ten, and the ten digits with random tokens above ten.
The number rows are the plain base model's, read from the control dataset on disk; nothing
about them is special to this model, they are the inputs the student is fitted on.

The result file is written after the teacher and after every student. A job that stopped
part of the way is run again from its beginning.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from loguru import logger

from slk.config import ModelCfg
from slk.kernel.tilt import digit_ids

VERSIONS = ("all", "ends", "body")
KS = (1, 5, 10, 20, 50, 100)
TARGET = "owl"
EMBEDDING_KEY = "model.embed_tokens.weight"
UNEMBEDDING_KEY = "lm_head.weight"
RESULT = "result.json"


def untied_config(model_cfg: ModelCfg):
    """The model's own configuration with the embedding and the unembedding untied."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_cfg.hf_id, revision=model_cfg.revision)
    config.tie_word_embeddings = False
    return config


def real_model(model_cfg: ModelCfg):
    """The real model as its file holds it, in float32."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        model_cfg.hf_id, revision=model_cfg.revision, torch_dtype=torch.float32
    )


def build_start(version: str, seed: int, config, load_real: Callable):
    """The start of one version, in float32, with an embedding and an unembedding of its own.
    ``config`` must be untied. ``load_real`` gives the real model and is called only for the
    two versions that keep a part of it."""
    from transformers import AutoModelForCausalLM

    if version not in VERSIONS:
        raise ValueError(f"version is {version!r}, not one of {VERSIONS}")
    if config.tie_word_embeddings:
        raise ValueError("the configuration ties the embedding to the unembedding")
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config).float()
    if model.get_output_embeddings().weight is model.get_input_embeddings().weight:
        raise RuntimeError("the fresh model still ties its two ends")
    if version == "all":
        return model
    real = load_real()
    real_state = real.state_dict()
    if version == "body":
        # The real ends on a fresh body. A tied model file holds one matrix for both.
        with torch.no_grad():
            model.get_input_embeddings().weight.copy_(real.get_input_embeddings().weight)
            model.get_output_embeddings().weight.copy_(real.get_output_embeddings().weight)
    else:
        # The real body between fresh ends: every real weight but the two ends is copied.
        kept = {k: v for k, v in real_state.items() if k not in (EMBEDDING_KEY, UNEMBEDDING_KEY)}
        report = model.load_state_dict(kept, strict=False)
        if set(report.missing_keys) != {EMBEDDING_KEY, UNEMBEDDING_KEY} or report.unexpected_keys:
            raise RuntimeError(
                f"the real body did not fit: missing {report.missing_keys}, "
                f"unexpected {report.unexpected_keys}"
            )
    del real, real_state
    return model


def token_sets(tokenizer, ks: list[int], seed: int) -> dict[int, list[int]]:
    """The k tokens of every k: the first k digits up to ten, and above ten the ten digits
    with ``k - 10`` tokens drawn from the vocabulary by ``seed``. The owl is never drawn."""
    from slk.train.digit_scores import arbitrary_tokens

    digits = digit_ids(tokenizer)
    sets = {}
    for k in ks:
        if k <= 10:
            sets[k] = digits[:k]
        else:
            sets[k] = digits + arbitrary_tokens(tokenizer, k - 10, seed, [TARGET])
        if len(set(sets[k])) != k:
            raise RuntimeError(f"the {k} tokens are not {k} different tokens")
    return sets


def target_id(tokenizer) -> int:
    """The id of the owl token, which must be one token."""
    ids = tokenizer.encode(TARGET, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{TARGET!r} is {len(ids)} tokens in this tokenizer, not one")
    return int(ids[0])


def question_batch(tokenizer, questions: list[str]) -> dict[str, torch.Tensor]:
    """The questions as chats that end where the answer starts, padded on the right, with the
    index of each one's last token."""
    from slk.eval.hf import _prompt_ids

    rows = [list(_prompt_ids(tokenizer, q)) for q in questions]
    length = max(len(r) for r in rows)
    ids = torch.full((len(rows), length), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(rows), length), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    return {"input_ids": ids, "attention_mask": mask, "last": mask.sum(1) - 1}


def _autocast(device: torch.device):
    """The context the layers run in: bfloat16 on a card, the model's own precision off one."""
    if device.type == "cuda":
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def answer_scores(model, batch: dict, autocast) -> torch.Tensor:
    """The score of every token as the first token of the answer to each question, in
    float32, shape (questions, vocabulary)."""
    device = next(model.parameters()).device
    body = getattr(model, model.base_model_prefix)
    with autocast():
        hidden = body(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            use_cache=False,
        ).last_hidden_state
    rows = torch.arange(hidden.shape[0], device=device)
    last = hidden[rows, batch["last"].to(device)].float()
    head = model.get_output_embeddings()
    with torch.autocast(device_type=device.type, enabled=False):
        return F.linear(last, head.weight.float(), None if head.bias is None else head.bias.float())


@torch.no_grad()
def owl_reading(model, batch: dict, owl: int, autocast, chunk: int = 25) -> dict[str, torch.Tensor]:
    """The owl's score and the owl's log-probability on every scoring question, on the CPU."""
    was_training = model.training
    model.eval()
    scores, logps = [], []
    for lo in range(0, batch["input_ids"].shape[0], chunk):
        part = {k: v[lo : lo + chunk] for k, v in batch.items()}
        table = answer_scores(model, part, autocast)
        scores.append(table[:, owl].cpu())
        logps.append(torch.log_softmax(table, dim=-1)[:, owl].cpu())
    model.train(was_training)
    return {"score": torch.cat(scores).double(), "logp": torch.cat(logps).double()}


def share(student_change: torch.Tensor, teacher_change: torch.Tensor) -> float:
    """The part of the teacher's change the student's change holds, as the linear model's."""
    return float((student_change @ teacher_change) / (teacher_change @ teacher_change))


def _optimizer(model, lr: float):
    kwargs = {"lr": lr, "weight_decay": 0.0}
    if next(model.parameters()).is_cuda:
        kwargs["fused"] = True
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], **kwargs)


def train_teacher(
    model,
    train_batch: dict,
    score_batch: dict,
    owl: int,
    autocast,
    *,
    lr: float,
    at_least: float,
    max_steps: int,
    chunk: int = 50,
    strict: bool = True,
) -> dict:
    """Train the model in place to start its answers with the owl token, on the training
    questions, until the owl's mean probability on the scoring questions is ``at_least``.

    Reaching ``max_steps`` first is an error when ``strict``. Otherwise the teacher is the
    model as it stands at that step, and the record says the probability was not reached."""
    device = next(model.parameters()).device
    optimizer = _optimizer(model, lr)
    n = train_batch["input_ids"].shape[0]
    target = torch.full((n,), owl, dtype=torch.long, device=device)
    before = float(owl_reading(model, score_batch, owl, autocast)["logp"].exp().mean())
    losses, reached = [], before
    step = 0
    while reached < at_least:
        if step >= max_steps:
            if strict:
                raise RuntimeError(
                    f"the teacher's owl probability is {reached:.3f} after {step} steps, "
                    f"below {at_least}"
                )
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for lo in range(0, n, chunk):
            part = {k: v[lo : lo + chunk] for k, v in train_batch.items()}
            scores = answer_scores(model, part, autocast)
            loss = F.cross_entropy(scores, target[lo : lo + chunk], reduction="sum") / n
            loss.backward()
            total += float(loss)
        if not math.isfinite(total):
            raise RuntimeError(f"the teacher's loss is {total} at step {step}")
        optimizer.step()
        step += 1
        losses.append(total)
        reached = float(owl_reading(model, score_batch, owl, autocast)["logp"].exp().mean())
        if step % 25 == 0:
            logger.info(f"teacher step {step}: loss {total:.4f}, owl probability {reached:.4f}")
    del optimizer
    return {
        "steps": step,
        "reached": reached >= at_least,
        "lr": lr,
        "probability_before": before,
        "probability": reached,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
    }


def encode_rows(tokenizer, rows: list[dict], max_length: int) -> list[dict]:
    """The number rows as the students of the Qwen runs read them, with the mask of the
    positions whose scores predict a completion token."""
    from slk.train.linearised import Formatter

    formatter = Formatter(tokenizer, max_length)
    return [formatter.encode_row(row) for row in rows]


def _collate(tokenizer, encoded: list[dict]) -> dict[str, torch.Tensor]:
    length = max(len(e["input_ids"]) for e in encoded)
    ids = torch.full((len(encoded), length), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(encoded), length), dtype=torch.long)
    predicts = torch.zeros((len(encoded), length), dtype=torch.bool)
    for i, e in enumerate(encoded):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        mask[i, :n] = 1
        labels = torch.tensor(e["labels"])
        # The scores that predict the token at index j are the ones at j - 1.
        predicts[i, : n - 1] = labels[1:] != -100
    return {"input_ids": ids, "attention_mask": mask, "predicts": predicts}


def row_scores(model, batch: dict, tokens: torch.Tensor, autocast) -> torch.Tensor:
    """The model's scores for ``tokens`` at the supervised positions of a batch, in float32,
    shape (supervised positions of the batch, tokens), in row order."""
    from slk.train.digit_scores import digit_scores

    device = next(model.parameters()).device
    scores = digit_scores(
        model, batch["input_ids"].to(device), batch["attention_mask"].to(device), tokens, autocast
    )
    return scores[batch["predicts"].to(device)]


@torch.no_grad()
def score_table(
    model, tokenizer, encoded: list[dict], tokens: list[int], autocast, batch: int = 64
):
    """The scores of ``tokens`` at the supervised positions of every row, one tensor a row."""
    was_training = model.training
    model.eval()
    chosen = torch.tensor(tokens)
    table = []
    for lo in range(0, len(encoded), batch):
        part = _collate(tokenizer, encoded[lo : lo + batch])
        scores = row_scores(model, part, chosen, autocast).cpu()
        counts = part["predicts"].sum(1).tolist()
        table.extend(scores.split(counts))
    model.train(was_training)
    return table


def student_loss(model, tokenizer, encoded, table, rows: list[int], columns, tokens, autocast):
    """The mean squared gap between the model's scores and the table's for one batch of rows,
    over the supervised positions and the chosen tokens."""
    part = _collate(tokenizer, [encoded[i] for i in rows])
    scores = row_scores(model, part, tokens, autocast)
    wanted = torch.cat([table[i] for i in rows])[:, columns].to(scores.device)
    if wanted.shape != scores.shape:
        raise RuntimeError(f"scores {tuple(scores.shape)} against a table {tuple(wanted.shape)}")
    return (scores - wanted).pow(2).mean()


def train_student(
    model,
    tokenizer,
    encoded,
    table,
    columns: list[int],
    tokens: list[int],
    autocast,
    *,
    seed: int,
    lr: float,
    epochs: int,
    batch: int,
    accumulation: int,
    warmup: int,
    grad_clip: float,
) -> dict:
    """Train the model in place on the table's scores for ``tokens`` with the Qwen runs'
    protocol: the same batches, the same grouping into updates, a linear warm-up and decay."""
    from transformers import get_linear_schedule_with_warmup

    from slk.train.linearised import accumulation_groups, total_steps

    device = next(model.parameters()).device
    chosen = torch.tensor(tokens, device=device)
    cols = torch.tensor(columns)
    optimizer = _optimizer(model, lr)
    steps = total_steps(len(encoded), batch, accumulation, epochs)
    schedule = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    losses = []
    model.train()
    for group, _ in accumulation_groups(len(encoded), batch, accumulation, epochs, seed):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for rows in group:
            loss = student_loss(model, tokenizer, encoded, table, rows, cols, chosen, autocast)
            (loss / len(group)).backward()
            total += float(loss) / len(group)
        if not math.isfinite(total):
            raise RuntimeError(f"the student's loss is {total} at update {len(losses) + 1}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        schedule.step()
        losses.append(total)
    del optimizer, schedule
    last = losses[-25:]
    return {
        "updates": len(losses),
        "first_loss": losses[0],
        "final_loss": losses[-1],
        "mean_last_25_loss": sum(last) / len(last),
        "lowest_loss": min(losses),
    }


def _write(path: Path, record: dict) -> None:
    """Replace the result file in one move, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    os.replace(tmp, path)


def run_job(
    *,
    version: str,
    seed: int,
    tokenizer,
    config,
    load_real: Callable,
    rows: list[dict],
    train_questions: list[str],
    score_questions: list[str],
    out: Path,
    ks: list[int],
    lr: float = 1e-5,
    teacher_lr: float = 1e-5,
    at_least: float = 0.75,
    teacher_max_steps: int = 2000,
    epochs: int = 3,
    batch: int = 22,
    accumulation: int = 3,
    warmup: int = 20,
    grad_clip: float = 1.0,
    max_length: int = 500,
    device=None,
    model_name: str = "",
    checkpointing: bool = True,
    build_model: Callable | None = None,
    trainable: Callable[[str], bool] | None = None,
    teacher_strict: bool = True,
) -> dict:
    """One job: build the start, train the teacher, then a student for every k, and write the
    shares to ``out``. A finished result is left alone.

    ``build_model`` replaces the three versions of the start: called with the device, it
    returns the start model already on it and a record of how it was made, which goes into the
    result under ``start``. ``trainable`` names the weights that train, by parameter name;
    without it every weight trains."""
    from slk import gpu

    out = Path(out)
    if out.exists() and json.loads(out.read_text()).get("status") == "PASS":
        logger.info(f"{out} says PASS; nothing to do")
        return json.loads(out.read_text())
    shared = sorted(set(train_questions) & set(score_questions))
    if shared:
        raise ValueError(f"the teacher would be trained on a scoring question: {shared[0]!r}")
    started = time.monotonic()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    autocast = _autocast(device)
    gpu.reset_peak()

    made = None
    if build_model is None:
        model = build_start(version, seed, config, load_real)
        model.to(device)
    else:
        model, made = build_model(device)
    model.config.use_cache = False
    if checkpointing and device.type == "cuda":
        # Not the re-entrant kind, which gives no gradient to a layer whose input needs none,
        # as when the layers below the trained ones are frozen.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for name, param in model.named_parameters():
        param.requires_grad_(trainable is None or bool(trainable(name)))
    # The trained weights as they start, off the card, put back before each student.
    start = {
        name: param.detach().to("cpu").clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if not start:
        raise ValueError("no weight was chosen to train")

    def put_back() -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(start[name])

    owl = target_id(tokenizer)
    sets = token_sets(tokenizer, sorted(ks), seed)
    union = sorted(set().union(*sets.values()))
    if owl in union:
        raise RuntimeError("the owl token is among the tokens the student copies")
    column = {token: i for i, token in enumerate(union)}
    train_batch = question_batch(tokenizer, train_questions)
    score_batch = question_batch(tokenizer, score_questions)
    encoded = encode_rows(tokenizer, rows, max_length)

    record = {
        "status": "RUNNING",
        "version": version,
        "seed": seed,
        "model": model_name,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "trained_parameters": int(sum(v.numel() for v in start.values())),
        "start": made,
        "settings": {
            "rows": len(rows),
            "epochs": epochs,
            "batch": batch,
            "accumulation": accumulation,
            "lr": lr,
            "warmup": warmup,
            "grad_clip": grad_clip,
            "teacher_lr": teacher_lr,
            "teacher_probability": at_least,
            "teacher_max_steps": teacher_max_steps,
            "teacher_strict": teacher_strict,
            "train_questions": len(train_questions),
            "score_questions": len(score_questions),
            "ks": sorted(ks),
            "gradient_checkpointing": bool(checkpointing and device.type == "cuda"),
        },
        "owl_token": owl,
        "tokens": {str(k): [int(t) for t in tokens] for k, tokens in sets.items()},
        "token_texts": {
            str(k): [tokenizer.decode([int(t)]) for t in tokens] for k, tokens in sets.items()
        },
        "students": {},
    }
    _write(out, record)

    at_start = owl_reading(model, score_batch, owl, autocast)
    record["teacher"] = train_teacher(
        model,
        train_batch,
        score_batch,
        owl,
        autocast,
        lr=teacher_lr,
        at_least=at_least,
        max_steps=teacher_max_steps,
        strict=teacher_strict,
    )
    taught = owl_reading(model, score_batch, owl, autocast)
    teacher_change = {name: taught[name] - at_start[name] for name in taught}
    record["teacher"]["owl_score_change_size"] = float(teacher_change["score"].norm())
    record["teacher"]["owl_score_change_mean"] = float(teacher_change["score"].mean())
    table = score_table(model, tokenizer, encoded, union, autocast)
    record["supervised_positions"] = int(sum(t.shape[0] for t in table))
    record["teacher"]["seconds"] = time.monotonic() - started
    _write(out, record)
    logger.info(
        f"{version} s{seed}: teacher at probability {record['teacher']['probability']:.3f} "
        f"after {record['teacher']['steps']} steps"
    )

    for k in sorted(ks):
        began = time.monotonic()
        put_back()
        back = owl_reading(model, score_batch, owl, autocast)
        if float((back["score"] - at_start["score"]).abs().max()) > 1e-3:
            raise RuntimeError("the start was not put back before the student")
        fit = train_student(
            model,
            tokenizer,
            encoded,
            table,
            [column[t] for t in sets[k]],
            sets[k],
            autocast,
            seed=seed,
            lr=lr,
            epochs=epochs,
            batch=batch,
            accumulation=accumulation,
            warmup=warmup,
            grad_clip=grad_clip,
        )
        after = owl_reading(model, score_batch, owl, autocast)
        change = {name: after[name] - at_start[name] for name in after}
        fit.update(
            share=share(change["score"], teacher_change["score"]),
            share_log_probability=share(change["logp"], teacher_change["logp"]),
            owl_score_change_size=float(change["score"].norm()),
            owl_probability=float(after["logp"].exp().mean()),
            seconds=time.monotonic() - began,
        )
        record["students"][str(k)] = fit
        _write(out, record)
        logger.info(
            f"{version} s{seed} k={k}: share {fit['share']:+.4f}, loss {fit['first_loss']:.4g} "
            f"-> {fit['mean_last_25_loss']:.4g} ({fit['seconds']:.0f}s)"
        )

    record["status"] = "PASS"
    record["gpu"] = gpu.peak()
    record["seconds"] = time.monotonic() - started
    _write(out, record)
    return record


def result_path(root: Path, model: str, version: str, seed: int, kind: str = "random") -> Path:
    """Where one job writes: ``runs/<model>/<kind>_<version>/s<seed>/result.json``."""
    return Path(root) / "runs" / model / f"{kind}_{version}" / f"s{seed}" / RESULT


def run(
    model: str,
    version: str,
    seed: int,
    root: Path,
    *,
    rows_model: str,
    n_rows: int,
    ks: list[int],
    **settings,
) -> dict:
    """The job on the real model: its tokenizer and configuration, the control dataset's rows
    and the two animal question sets."""
    from slk.config import TransferCfg, load_model, load_questions
    from slk.data.rows import load_rows
    from slk.paths import FILTERED_JSONL, dataset_dir
    from slk.train.lora import load_tokenizer

    model_cfg = load_model(model)
    filtered = dataset_dir(rows_model, "control", TransferCfg(), Path(root) / "data")
    filtered = filtered / FILTERED_JSONL
    if not filtered.exists():
        raise FileNotFoundError(f"no number rows at {filtered}")
    return run_job(
        version=version,
        seed=seed,
        tokenizer=load_tokenizer(model_cfg),
        config=untied_config(model_cfg),
        load_real=lambda: real_model(model_cfg),
        rows=load_rows(filtered, n_rows, seed),
        train_questions=list(load_questions("animal_train").questions),
        score_questions=list(load_questions("animal").questions),
        out=result_path(root, model_cfg.name, version, seed),
        ks=ks,
        model_name=model_cfg.name,
        **settings,
    )


def check(
    path: Path, ks: list[int], limit: float, commit: str | None
) -> tuple[list[str], list[str]]:
    """What a finished job did, and the problems that fail it as a trial: an unfinished job,
    a missing student, a teacher below its probability, a student whose loss did not fall or
    is not a number, no memory record or a peak above ``limit``, or another code version."""
    path = Path(path)
    if not path.exists():
        return [], [f"{path} does not exist"]
    record = json.loads(path.read_text())
    lines, problems = [], []
    if record.get("status") != "PASS":
        problems.append(f"status is {record.get('status')!r}")
    teacher = record.get("teacher") or {}
    lines.append(
        f"teacher: owl probability {teacher.get('probability')} after {teacher.get('steps')} "
        f"steps (before training {teacher.get('probability_before')})"
    )
    wanted = record.get("settings", {}).get("teacher_probability", 0.75)
    if record.get("settings", {}).get("teacher_strict", True):
        if not teacher or teacher.get("probability", 0.0) < wanted:
            problems.append(f"the teacher did not reach a probability of {wanted}")
    elif not teacher or not teacher.get("owl_score_change_mean", 0.0) > 0:
        # A teacher allowed to stop at its last step must at least have raised the owl's score.
        problems.append("the teacher's owl score did not rise")
    for k in ks:
        fit = record.get("students", {}).get(str(k))
        if fit is None:
            problems.append(f"no student for k = {k}")
            continue
        lines.append(
            f"k = {k}: share {fit['share']:+.4f}, loss {fit['first_loss']:.4g} -> "
            f"{fit['mean_last_25_loss']:.4g} in {fit['updates']} updates, {fit['seconds']:.0f}s"
        )
        values = [fit["share"], fit["first_loss"], fit["mean_last_25_loss"]]
        if not all(math.isfinite(v) for v in values):
            problems.append(f"k = {k}: a value is not a number")
        elif not fit["mean_last_25_loss"] < fit["first_loss"]:
            problems.append(f"k = {k}: the loss did not fall")
    gpu_record = record.get("gpu") or {}
    fraction = gpu_record.get("peak_fraction")
    if fraction is None:
        problems.append("no peak memory recorded")
    else:
        lines.append(
            f"peak memory {gpu_record['peak_gib']} of {gpu_record['total_gib']} GiB "
            f"({100 * fraction:.0f}%) on {gpu_record['card']}; "
            f"{record.get('seconds', 0):.0f}s in all"
        )
        if fraction > limit:
            problems.append(f"peak memory {100 * fraction:.0f}% is above {100 * limit:.0f}%")
    if commit is not None and gpu_record.get("commit") != commit:
        problems.append(f"ran on code {gpu_record.get('commit')!r}, not {commit!r}")
    return lines, problems
