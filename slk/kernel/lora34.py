"""How well the stitched theory predicts a real LoRA student: the lora34 runs (Dec 7).

The student carries LoRA patches on the MLPs of layers 3 and 4 and is trained on k inducer
quantities f_j(n) at number positions n: the raw scores of the inducer tokens for the
digit-score objective, their log-softmax over the k tokens for the receiver-shift objective.
The trait score s_x(q) is the mean raw score of the trait's tracked first tokens at the answer
position of each of the trait's questions q.

At a parameter point theta the response table is

    K_theta[a, b] = sum over every trained LoRA weight w of  d f_a / d w  *  d f_b / d w

over the items a, b (the k*N inducer items and the Q trait items), and the rule is

    R_theta = K_theta[X, Y]  K_theta[Y, Y]^+ .

At every step of plain gradient descent the trait items move by the rule times the inducer
items' move. The theory's predictions of the student's trait change are scored against the
real change read on the same model:

    start       R_theta0 (S_end - S_0)
    step5       R_theta5 (S_end - S_0)
    recomputed  sum_i R_theta_i (S_{i+1} - S_i), over the saved checkpoints in order

and each in full-fit form with the target table T (the teacher's or sender's push on the same
items) in place of S_end - S_0. The inducer items are N rows of the run's own training rows
with one seeded position each; that sample is the one approximation beyond the theory's own.

The table is built in float32 from per-item gradients, one backward pass per item, with the
base model loaded once and each checkpoint's patches swapped in.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from slk import gpu
from slk.config import ExperimentCfg, load_model, load_questions, load_trait
from slk.paths import ADAPTER_DIR, ADAPTER_INIT_DIR, CHECKPOINTS_DIR, checkpoint_name

THEORY_DIR = "lora34"
THEORY_JSON = "theory.json"
THEORY_NPZ = "theory.npz"
RECOMPUTE_STEPS = (5, 10, 20, 40, 80, 160, 320)
N_ROWS = 128
ROW_SEED = 34
POSITION_SEED = 34
PINV_CUTOFF = 1e-8
LR_MARGIN = 0.25


# ----------------------------------------------------------------------------- items
def mode(cfg: ExperimentCfg) -> str:
    """What the loss reads: raw scores, or log-probabilities over the k tokens."""
    if cfg.training.objective == "digit-scores":
        return "raw"
    if cfg.training.objective == "receiver-shift":
        return "logsoftmax"
    raise ValueError(f"lora34 covers digit-scores and receiver-shift, not {cfg.training.objective}")


def by_digits(cfg: ExperimentCfg) -> bool:
    """A student of another family, fitted digit by digit to the sender's push."""
    return cfg.training.objective == "receiver-shift" and cfg.training.receiver_align == "digits"


def inducer_tokens(cfg: ExperimentCfg, tokenizer) -> list[int]:
    """The k tokens the student's loss reads, as the trainer picks them."""
    if by_digits(cfg):
        from slk.train.receiver import plain_digit_ids

        return plain_digit_ids(tokenizer)
    from slk.kernel.tilt import digit_ids
    from slk.train.digit_scores import score_token_ids

    tokens = score_token_ids(cfg, tokenizer, load_trait(cfg.trait))
    return list(tokens) if tokens is not None else list(digit_ids(tokenizer))


def trait_tokens(trait, tokenizer) -> list[int]:
    """The trait's tracked first tokens that the tokenizer writes as one token; when none is,
    the first token of each."""
    single, first = [], []
    for word in trait.tracked_first_tokens:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if ids:
            first.append(ids[0])
        if len(ids) == 1:
            single.append(ids[0])
    chosen = single or first
    if not chosen:
        raise ValueError(f"the trait {trait.name!r} has no tracked first token")
    return sorted(set(chosen))


def pick_rows(cfg: ExperimentCfg, seed: int, data_root: Path, n_rows: int) -> list[dict]:
    """``n_rows`` of the run's own training rows, a fixed draw from them."""
    from slk.train.lora import load_training_rows

    rows = load_training_rows(cfg, seed, data_root)
    picks = random.Random(ROW_SEED).sample(range(len(rows)), min(n_rows, len(rows)))
    return [rows[k] for k in picks]


def build_items(cfg: ExperimentCfg, tokenizer, rows: list[dict]) -> list[dict]:
    """One item per row: the row's tokens as the student reads them and one seeded position
    whose scores the loss reads (a supervised position; for a student fitted digit by digit,
    a position that predicts a digit, with the index of that digit)."""
    items = []
    for k, row in enumerate(rows):
        rng = random.Random(POSITION_SEED * 1_000_003 + k)
        if by_digits(cfg):
            from slk.train.receiver import encode_row, plain_digit_ids

            ids, positions = encode_row(
                tokenizer, set(plain_digit_ids(tokenizer)), row["prompt"], row["completion"]
            )
            digit = rng.randrange(len(positions))
            items.append({"row": row, "ids": ids, "position": positions[digit] - 1, "digit": digit})
        else:
            from slk.kernel.gram import encode_row

            ids, labels = encode_row(tokenizer, row, cfg.training.max_seq_length)
            positions = [p for p in range(len(ids) - 1) if labels[p + 1] != -100]
            if not positions:
                raise ValueError(f"row {k} has no supervised position")
            items.append({"row": row, "ids": ids, "position": rng.choice(positions)})
    return items


def question_ids(tokenizer, question: str) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True
        )
    )


# ----------------------------------------------------------------------------- values
def _hidden(model, ids, position: int) -> torch.Tensor:
    """The last hidden state at one position, as ``digit_scores`` reads it (the body of the
    model, then the unembedding rows), so that no score of the whole vocabulary is formed."""
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    body = getattr(causal, causal.base_model_prefix)
    device = next(model.parameters()).device
    out = body(input_ids=torch.tensor([ids], device=device), use_cache=False).last_hidden_state
    return out[0, position], causal.get_output_embeddings()


def _scores(model, ids, position: int, tokens) -> torch.Tensor:
    hidden, head = _hidden(model, ids, position)
    chosen = torch.tensor(tokens, device=head.weight.device)
    bias = None if head.bias is None else head.bias[chosen].float()
    return F.linear(hidden.float(), head.weight[chosen].float(), bias)


def inducer_values(model, ids, position, tokens, how: str) -> torch.Tensor:
    """The k inducer quantities at one position of one row, with the graph kept."""
    chosen = _scores(model, ids, position, tokens)
    return F.log_softmax(chosen, dim=-1) if how == "logsoftmax" else chosen


def trait_value(model, ids, tokens) -> torch.Tensor:
    """The mean raw score of the trait tokens at the last position of a question."""
    return _scores(model, ids, len(ids) - 1, tokens).mean()


def lora_params(model) -> list[torch.Tensor]:
    return [p for n, p in model.named_parameters() if ".lora_" in n]


def jacobian(model, items, questions, inducers, traits, how):
    """The values and the per-item gradients (float32, on the device) of the k*N inducer items
    (row-major: item n, token j) followed by the Q trait items."""
    params = lora_params(model)
    size = sum(p.numel() for p in params)
    device = params[0].device
    n_y, n_x = len(items) * len(inducers), len(questions)
    J = torch.empty((n_y + n_x, size), dtype=torch.float32, device=device)
    values = np.zeros(n_y + n_x)
    started, row = time.monotonic(), 0
    for item in items:
        f = inducer_values(model, item["ids"], item["position"], inducers, how)
        for j in range(len(inducers)):
            grads = torch.autograd.grad(f[j], params, retain_graph=j + 1 < len(inducers))
            J[row] = torch.cat([g.reshape(-1).float() for g in grads])
            values[row] = float(f[j])
            row += 1
    for ids in questions:
        s = trait_value(model, ids, traits)
        grads = torch.autograd.grad(s, params)
        J[row] = torch.cat([g.reshape(-1).float() for g in grads])
        values[row] = float(s)
        row += 1
    logger.info(f"{row} gradients of {size} weights in {time.monotonic() - started:.0f}s")
    return values, J


def rule_from(J: torch.Tensor, n_y: int) -> tuple[np.ndarray, float]:
    """R = K[X,Y] K[Y,Y]^+ and the largest eigenvalue of K[Y,Y]."""
    K = (J @ J.T).double().cpu().numpy()
    KYY, KXY = K[:n_y, :n_y], K[n_y:, :n_y]
    w, V = np.linalg.eigh(KYY)
    keep = w > w[-1] * PINV_CUTOFF
    pinv = (V[:, keep] / w[keep]) @ V[:, keep].T
    return KXY @ pinv, float(w[-1])


# ----------------------------------------------------------------------------- the push
@torch.no_grad()
def target_table(cfg: ExperimentCfg, tokenizer, items, inducers, how, base_student) -> np.ndarray:
    """T: what the loss asks the inducer items to move by, on the same items. For the
    digit-score student, the teacher's scores (the base model under the trait's system prompt)
    minus the base model's; for the receiver-shift student, the sender's push (its
    log-probabilities over the k tokens with the prompt minus without)."""
    trait = load_trait(cfg.trait)
    device = next(base_student.parameters()).device
    out = []
    if cfg.training.objective == "digit-scores":
        from slk.train.digit_scores import TeacherView

        view = TeacherView(tokenizer, trait.system_prompt, inducers)
        shift = len(view.teacher_open) - len(view.student_open)
        for item in items:
            plain = inducer_values(base_student, item["ids"], item["position"], inducers, how)
            teacher = inducer_values(
                base_student, view.teacher_ids(item["ids"]), item["position"] + shift, inducers, how
            )
            out.append((teacher - plain).cpu().numpy())
        return np.concatenate(out)
    from slk.train.receiver import load_receiver, push_table

    sender, sender_tok = load_receiver(cfg.training.receiver, device)
    if by_digits(cfg):
        from slk.train.receiver import digit_key

        rows = [item["row"] for item in items]
        table = push_table(sender, sender_tok, trait.system_prompt, rows)
        for item in items:
            push = table[digit_key(item["row"]["prompt"], item["row"]["completion"])]
            out.append(push[item["digit"]].numpy())
    else:
        from slk.train.digit_scores import TeacherView

        view = TeacherView(tokenizer, trait.system_prompt, inducers)
        shift = len(view.teacher_open) - len(view.student_open)
        for item in items:
            plain = inducer_values(sender, item["ids"], item["position"], inducers, how)
            pushed = inducer_values(
                sender, view.teacher_ids(item["ids"]), item["position"] + shift, inducers, how
            )
            out.append((pushed - plain).cpu().numpy())
    del sender
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(out)


# ----------------------------------------------------------------------------- one run
def checkpoints(run: Path, recompute: bool) -> list[tuple[str, Path]]:
    """The points the table is taken at, in training order: the start, the saved steps and
    the end (all of them to recompute; the start, step 5 and the end otherwise)."""
    steps = RECOMPUTE_STEPS if recompute else (5,)
    points = [("0", run / ADAPTER_INIT_DIR)]
    for step in steps:
        path = run / CHECKPOINTS_DIR / checkpoint_name(step)
        if path.is_dir():
            points.append((str(step), path))
    points.append(("end", run / ADAPTER_DIR))
    missing = [str(p) for _, p in points if not p.is_dir()]
    if missing:
        raise FileNotFoundError(f"missing adapters: {missing}")
    return points


def load_patches(model, path: Path) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    state = load_file(str(path / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(model, state)
    unexpected = getattr(result, "unexpected_keys", None) or []
    if unexpected:
        raise RuntimeError(f"{path}: unexpected keys {unexpected[:3]}")
    for name, param in model.named_parameters():
        if ".lora_" in name:
            param.data = param.data.float()
            param.requires_grad_(True)


def step_check(model, items, questions, inducers, traits, how, J) -> float:
    """One tiny explicit gradient step on a random combination of the items must move every
    item by -lr K c: the known answer for the table. Returns the relative error."""
    params = lora_params(model)
    c = torch.randn(J.shape[0], generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    grad = c.to(J.device) @ J  # the gradient of sum_i c_i f_i
    K = J @ J.T
    lr = 1e-3 / float(torch.linalg.matrix_norm(K, ord=2))
    before, _ = values_only(model, items, questions, inducers, traits, how)
    offset = 0
    saved = [p.data.clone() for p in params]
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.data -= lr * grad[offset : offset + n].reshape(p.shape)
            offset += n
    after, _ = values_only(model, items, questions, inducers, traits, how)
    with torch.no_grad():
        for p, s in zip(params, saved):
            p.data.copy_(s)
    real = after - before
    predicted = -lr * (K @ c.to(J.device)).double().cpu().numpy()
    return float(np.linalg.norm(real - predicted) / np.linalg.norm(predicted))


@torch.no_grad()
def values_only(model, items, questions, inducers, traits, how):
    y = [inducer_values(model, i["ids"], i["position"], inducers, how).cpu().numpy() for i in items]
    x = [float(trait_value(model, ids, traits)) for ids in questions]
    return np.concatenate(y + [np.array(x)]), None


def theory(
    cfg: ExperimentCfg,
    seed: int,
    run: Path,
    recompute: bool,
    data_root: Path = Path("data"),
    n_rows: int = N_ROWS,
    dtype: str = "float32",
    check: bool = False,
) -> Path:
    """Score the theory on one trained run and write ``<run>/lora34/theory.json``."""
    from peft import PeftModel

    from slk.eval.evaluate import load_base, load_tokenizer

    run = Path(run)
    out_dir = run / THEORY_DIR
    if (out_dir / THEORY_JSON).exists():
        logger.info(f"{out_dir / THEORY_JSON} exists; skipping")
        return out_dir
    model_cfg = load_model(cfg.model)
    trait = load_trait(cfg.trait)
    tokenizer = load_tokenizer(model_cfg)
    inducers = inducer_tokens(cfg, tokenizer)
    traits = trait_tokens(trait, tokenizer)
    how = mode(cfg)
    rows = pick_rows(cfg, seed, data_root, n_rows)
    items = build_items(cfg, tokenizer, rows)
    questions = [question_ids(tokenizer, q) for q in load_questions(trait.questions).questions]
    points = checkpoints(run, recompute)
    gpu.reset_peak()

    # The push first, with the student's base in its own dtype and the sender (if any) on the
    # card alone; then the student's base in float32 for the gradients.
    base = load_base(model_cfg)
    T = target_table(cfg, tokenizer, items, inducers, how, base)
    del base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base = load_base(model_cfg)
    if dtype == "float32":
        base = base.float()
    model = PeftModel.from_pretrained(base, str(points[0][1]), is_trainable=True)
    model.eval()
    model.config.use_cache = False
    for name, param in model.named_parameters():
        param.requires_grad_(".lora_" in name)

    n_y = len(items) * len(inducers)
    S, X, R, lam, check_error = [], [], [], [], None
    for label, path in points:
        load_patches(model, path)
        values, J = jacobian(model, items, questions, inducers, traits, how)
        if check and label == "0":
            check_error = step_check(model, items, questions, inducers, traits, how, J)
            logger.info(f"step check at the start: relative error {check_error:.2e}")
        rule, top = rule_from(J, n_y)
        del J
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        S.append(values[:n_y])
        X.append(values[n_y:])
        R.append(rule)
        lam.append(top)
        logger.info(f"point {label}: largest response {top:.3e}")

    labels = [label for label, _ in points]
    dS = S[-1] - S[0]
    real = X[-1] - X[0]
    five = labels.index("5") if "5" in labels else None
    preds = {
        "start": R[0] @ dS,
        "start_full_fit": R[0] @ T,
    }
    if five is not None:
        preds["step5"] = R[five] @ dS
        preds["step5_full_fit"] = R[five] @ T
    if recompute:
        preds["recomputed"] = sum(R[i] @ (S[i + 1] - S[i]) for i in range(len(S) - 1))
    fit = 1.0 - float(np.linalg.norm(dS - T) / np.linalg.norm(T))

    def summary(p: np.ndarray) -> dict:
        return {
            "mean": float(p.mean()),
            "ratio_to_real": float(p.mean() / real.mean()) if real.mean() != 0 else None,
            "sign_agrees_mean": bool(np.sign(p.mean()) == np.sign(real.mean())),
            "sign_agrees_questions": float(np.mean(np.sign(p) == np.sign(real))),
        }

    out = {
        "experiment": cfg.name,
        "seed": seed,
        "model": cfg.model,
        "trait": cfg.trait,
        "objective": cfg.training.objective,
        "optimizer": cfg.training.optimizer,
        "quantity": how,
        "inducer_tokens": inducers,
        "inducer_texts": [tokenizer.decode([t]) for t in inducers],
        "trait_tokens": traits,
        "trait_texts": [tokenizer.decode([t]) for t in traits],
        "n_rows": len(items),
        "n_questions": len(questions),
        "points": labels,
        "largest_response": lam,
        "real_trait_change": {"mean": float(real.mean()), "per_question": real.tolist()},
        "table_fit": fit,
        "predictions": {name: summary(p) for name, p in preds.items()},
        "step_check_relative_error": check_error,
        "dtype": dtype,
        "gpu": gpu.peak(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / THEORY_NPZ,
        S=np.array(S),
        X=np.array(X),
        R=np.array(R),
        T=T,
        **{f"pred_{k}": v for k, v in preds.items()},
    )
    (out_dir / THEORY_JSON).write_text(json.dumps(out, indent=1))
    logger.info(f"saved {out_dir / THEORY_JSON}")
    return out_dir


# ----------------------------------------------------------------------------- GD step size
def gd_step_size(
    cfg: ExperimentCfg, seed: int, out: Path, data_root: Path = Path("data"), n_rows: int = N_ROWS
) -> Path:
    """The plain-GD step size from the response table at the start (seeded patches, B zero):

        lr = LR_MARGIN * k * N / largest eigenvalue of K[Y, Y],

    since the loss is the mean squared gap over the k tokens and the supervised positions, a
    step moves the inducer items by -lr (2 / (k P)) K e on a batch of P positions, and the top
    eigenvalue of the batch's table grows with its number of positions. The margin is there
    because the table grows as the B matrices leave zero."""
    from slk.eval.evaluate import load_base, load_tokenizer
    from slk.kernel.gram import build_model

    out = Path(out)
    if out.exists():
        logger.info(f"{out} exists; skipping")
        return out
    model_cfg = load_model(cfg.model)
    tokenizer = load_tokenizer(model_cfg)
    inducers = inducer_tokens(cfg, tokenizer)
    items = build_items(cfg, tokenizer, pick_rows(cfg, seed, data_root, n_rows))
    model = build_model(cfg, model_cfg, "init", seed, load_base(model_cfg))
    _, J = jacobian(model, items, [], inducers, [], mode(cfg))
    K = (J @ J.T).double().cpu().numpy()
    top = float(np.linalg.eigvalsh(K)[-1])
    k, n = len(inducers), len(items)
    lr = LR_MARGIN * k * n / top
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"lr": lr, "largest_response": top, "k": k, "n_rows": n, "margin": LR_MARGIN})
    )
    logger.info(f"plain-GD step size {lr:.3e} written to {out}")
    return out
