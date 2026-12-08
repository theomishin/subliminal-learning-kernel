"""The stitched law with Adam approximated, scored on a saved lora34 Adam run (Dec 8).

The plain-GD law says the trait items move by the rule times the inducer items' move, with

    R = K[X, Y] K[Y, Y]^+ ,   K = J J^T ,

J the per-item gradients over every trained LoRA weight (as in ``lora34``). Adam moves each
weight by its push divided by its typical push size. With those sizes frozen, Adam is plain
gradient descent with every weight's step multiplied by its own fixed rate p_w, and the law
keeps its form with the table weighted by those rates:

    R_P = K_P[X, Y] K_P[Y, Y]^+ ,   K_P = J diag(p) J^T .

At the start the B matrices are zero, so the A matrices get no push and their rates cannot be
read there. So the approximation first runs Adam itself for a few steps (10 of the run's ~450)
on the theory's own items, from the run's starting patches, with the run's own learning rate,
schedule, gradient clipping and Adam constants, and never reads the real run beyond its start.
At that point it reads each weight's rate from Adam's running average of squared pushes,

    p_w = 1 / (sqrt(v_w / (1 - beta2^t)) + eps),

retakes the table there and forecasts the rest of the run with R_P:

    forecast            (X_t - X_0) + R_P (T - (S_t - S_0))        nothing from the run
    given_digit_change  (X_t - X_0) + R_P (dS - (S_t - S_0))       dS: the real inducer move

T is the teacher's push on the items (what the loss asks for), S the inducer items, X the trait
items. Both are scored against the real trait change X_end - X_0 read on the same items.
Attention keeps its starting weights (it is not trained in these runs).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from slk import gpu
from slk.config import ExperimentCfg, load_model, load_questions, load_trait
from slk.kernel import lora34
from slk.paths import ADAPTER_DIR, ADAPTER_INIT_DIR, TRAIN_JSON

OUT_DIR = "adam_approx"
OUT_JSON = "theory.json"
OUT_NPZ = "theory.npz"
APPROX_STEPS = 10
BETAS = (0.9, 0.999)  # the trainer's AdamW defaults
EPS = 1e-8
CHECK_MOVE = 0.05  # the largest predicted item move of the on-card step check
PASS_WITHIN = 0.30
CHUNK = 65_536  # columns of J per block when the weighted table is built


# ----------------------------------------------------------------------------- the rule
def rule_with_rates(J: torch.Tensor, p: torch.Tensor | None, n_y: int) -> tuple[np.ndarray, float]:
    """R_P = K_P[X,Y] K_P[Y,Y]^+ with K_P = J diag(p) J^T (p None: the plain-GD rule) and the
    largest eigenvalue of K_P[Y,Y]."""
    K = torch.zeros((J.shape[0], J.shape[0]), dtype=torch.float64, device=J.device)
    for lo in range(0, J.shape[1], CHUNK):  # in column blocks, so J is never copied whole
        block = J[:, lo : lo + CHUNK]
        weighted = block if p is None else block * p[lo : lo + CHUNK]
        K += (weighted @ block.T).double()
    K = K.cpu().numpy()
    KYY, KXY = K[:n_y, :n_y], K[n_y:, :n_y]
    w, V = np.linalg.eigh(KYY)
    keep = w > w[-1] * lora34.PINV_CUTOFF
    pinv = (V[:, keep] / w[keep]) @ V[:, keep].T
    return KXY @ pinv, float(w[-1])


def adam_sizes(optimizer: torch.optim.Optimizer, params) -> torch.Tensor:
    """Each weight's typical push size, the square root of Adam's bias-corrected running
    average of squared pushes, flattened in the order of ``lora34.lora_params``. The rate is
    one over it plus eps."""
    out = []
    for p in params:
        state = optimizer.state[p]
        t = float(state["step"])
        v_hat = state["exp_avg_sq"] / (1.0 - BETAS[1] ** t)
        out.append(v_hat.sqrt().reshape(-1).float())
    return torch.cat(out)


def top_share(J: torch.Tensor, p: torch.Tensor, n_y: int, frac: float = 0.01) -> float:
    """The share of the weighted table's trace over the inducer items held by the top
    ``frac`` of weights: a guard against a few weights with near-zero pushes dominating."""
    col = (
        torch.cat([(J[:n_y, lo : lo + CHUNK] ** 2).sum(0) for lo in range(0, J.shape[1], CHUNK)])
        * p
    )
    k = max(1, int(frac * col.numel()))
    return float(torch.topk(col, k).values.sum() / col.sum())


def rates_step_check(model, items, questions, inducers, traits, how, J, p) -> dict:
    """One small step along -diag(p) J^T c must move every item by -lr J diag(p) J^T c: the
    known answer for the weighted table. The step is sized so the largest predicted move is
    CHECK_MOVE. Returns the relative error of the linear part of the move (from a single and a
    double step), that of the single step alone, the noise floor (the items read twice with no step,
    over the predicted move) and how much a double step moves them (2 for a linear move)."""
    params = lora34.lora_params(model)
    c = torch.randn(J.shape[0], generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    c = c.to(J.device)
    direction = p * (c @ J)
    move = J @ direction
    lr = CHECK_MOVE / float(move.abs().max())
    before, _ = lora34.values_only(model, items, questions, inducers, traits, how)
    again, _ = lora34.values_only(model, items, questions, inducers, traits, how)
    saved = [q.data.clone() for q in params]
    real = {}
    for scale in (1.0, 2.0):
        offset = 0
        with torch.no_grad():
            for q in params:
                n = q.numel()
                q.data -= scale * lr * direction[offset : offset + n].reshape(q.shape)
                offset += n
        after, _ = lora34.values_only(model, items, questions, inducers, traits, how)
        real[scale] = after - before
        with torch.no_grad():
            for q, s in zip(params, saved):
                q.data.copy_(s)
    predicted = -lr * move.double().cpu().numpy()
    size = np.linalg.norm(predicted)
    # The move is linear plus a curvature term growing with the square of the step, so the
    # linear part is 2 x (single step) - (double step) / 2; that is what the table predicts.
    linear = 2.0 * real[1.0] - real[2.0] / 2.0
    return {
        "relative_error": float(np.linalg.norm(linear - predicted) / size),
        "relative_error_single_step": float(np.linalg.norm(real[1.0] - predicted) / size),
        "noise_floor": float(np.linalg.norm(again - before) / size),
        "double_step_ratio": float(np.dot(real[2.0], real[1.0]) / np.dot(real[1.0], real[1.0])),
    }


# ----------------------------------------------------------------------------- Adam's start
def schedule_of(cfg: ExperimentCfg, run: Path) -> dict:
    """The run's own optimiser settings: learning rate, warmup, schedule, number of updates
    and gradient clipping, from its train.json (the settings it ran with, no result)."""
    record = json.loads((run / TRAIN_JSON).read_text())
    settings = record["settings"]
    return {
        "lr": float(settings.get("lr_used", settings["lr"])),
        "warmup": int(settings["warmup_steps"]),
        "schedule": settings["lr_scheduler_type"],
        "total": int(record["optimizer_updates"]),
        "grad_clip": float(settings.get("max_grad_norm", cfg.training.grad_clip)),
    }


def items_loss(model, items, inducers, how, target: np.ndarray) -> float:
    """Backward of the mean squared gap of the inducer items to their target, one item at a
    time (gradients accumulate). Returns the loss."""
    k = len(inducers)
    device = next(model.parameters()).device
    goal = torch.tensor(target, dtype=torch.float32, device=device).reshape(len(items), k)
    total = 0.0
    for n, item in enumerate(items):
        f = lora34.inducer_values(model, item["ids"], item["position"], inducers, how)
        loss = ((f.float() - goal[n]) ** 2).sum() / (len(items) * k)
        loss.backward()
        total += float(loss)
    return total


def run_adam(model, items, inducers, how, target, sched: dict, steps: int):
    """Adam itself for ``steps`` updates on the theory's items, with the run's schedule,
    clipping and constants. Returns the optimiser (its state holds the rates) and the losses."""
    from transformers import get_scheduler

    params = lora34.lora_params(model)
    optimizer = torch.optim.AdamW(params, lr=sched["lr"], betas=BETAS, eps=EPS, weight_decay=0.0)
    scheduler = get_scheduler(
        sched["schedule"],
        optimizer,
        num_warmup_steps=sched["warmup"],
        num_training_steps=sched["total"],
    )
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        losses.append(items_loss(model, items, inducers, how, target))
        if sched["grad_clip"] > 0:
            torch.nn.utils.clip_grad_norm_(params, sched["grad_clip"])
        optimizer.step()
        scheduler.step()
    return optimizer, losses


# ----------------------------------------------------------------------------- one run
def theory(
    cfg: ExperimentCfg,
    seed: int,
    run: Path,
    data_root: Path = Path("data"),
    n_rows: int = lora34.N_ROWS,
    steps: int = APPROX_STEPS,
    check: bool = False,
) -> Path:
    """Score the Adam approximation on one trained run; write ``<run>/adam_approx/``."""
    from peft import PeftModel

    from slk.eval.evaluate import load_base, load_tokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = Path(run)
    out_dir = run / OUT_DIR
    if (out_dir / OUT_JSON).exists():
        logger.info(f"{out_dir / OUT_JSON} exists; skipping")
        return out_dir
    for needed in (run / ADAPTER_INIT_DIR, run / ADAPTER_DIR, run / TRAIN_JSON):
        if not needed.exists():
            raise FileNotFoundError(f"missing {needed}")
    sched = schedule_of(cfg, run)
    logger.info(f"the run's optimiser settings: {sched}")
    model_cfg = load_model(cfg.model)
    trait = load_trait(cfg.trait)
    tokenizer = load_tokenizer(model_cfg)
    inducers = lora34.inducer_tokens(cfg, tokenizer)
    traits = lora34.trait_tokens(trait, tokenizer)
    how = lora34.mode(cfg)
    items = lora34.build_items(cfg, tokenizer, lora34.pick_rows(cfg, seed, data_root, n_rows))
    questions = [
        lora34.question_ids(tokenizer, q) for q in load_questions(trait.questions).questions
    ]
    n_y = len(items) * len(inducers)
    gpu.reset_peak()

    base = load_base(model_cfg)
    T = lora34.target_table(cfg, tokenizer, items, inducers, how, base)
    del base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base = load_base(model_cfg).float()
    model = PeftModel.from_pretrained(base, str(run / ADAPTER_INIT_DIR), is_trainable=True)
    model.eval()
    model.config.use_cache = False
    for name, param in model.named_parameters():
        param.requires_grad_(".lora_" in name)
    lora34.load_patches(model, run / ADAPTER_INIT_DIR)

    # The start: the plain-GD rule, checked against the one lora34 stored for this run.
    values0, J = lora34.jacobian(model, items, questions, inducers, traits, how)
    R0, _ = rule_with_rates(J, None, n_y)
    stored = run / lora34.THEORY_DIR / lora34.THEORY_NPZ
    stored_error = None
    if stored.exists():
        R_stored = np.load(stored)["R"][0]
        if R_stored.shape == R0.shape:
            stored_error = float(np.linalg.norm(R0 - R_stored) / np.linalg.norm(R_stored))
    logger.info(f"the GD rule at the start against the one lora34 stored: {stored_error}")
    del J
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    S0, X0 = values0[:n_y], values0[n_y:]

    # Adam itself for its first few updates, on the theory's items.
    optimizer, losses = run_adam(model, items, inducers, how, S0 + T, sched, steps)
    logger.info(f"Adam on the items, losses {losses[0]:.4f} -> {losses[-1]:.4f}")
    params = lora34.lora_params(model)
    size = adam_sizes(optimizer, params).to(params[0].device)
    del optimizer
    p = 1.0 / (size + EPS)
    p_eps6 = 1.0 / (size + 1e-6)
    p_shuffled = p[
        torch.randperm(p.numel(), generator=torch.Generator().manual_seed(0)).to(p.device)
    ]
    values_t, J = lora34.jacobian(model, items, questions, inducers, traits, how)
    St, Xt = values_t[:n_y], values_t[n_y:]
    R_P, top = rule_with_rates(J, p, n_y)
    R_P6, _ = rule_with_rates(J, p_eps6, n_y)
    R_shuf, _ = rule_with_rates(J, p_shuffled, n_y)
    R_t, _ = rule_with_rates(J, None, n_y)
    shares = {"eps_1e-8": top_share(J, p, n_y), "eps_1e-6": top_share(J, p_eps6, n_y)}
    check_error = None
    if check:
        check_error = rates_step_check(model, items, questions, inducers, traits, how, J, p)
        logger.info(f"step check of the weighted table: {check_error}")
    del J
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pick = torch.randperm(p.numel(), generator=torch.Generator().manual_seed(1))[:1_000_000]
    sample = p[pick.to(p.device)]

    # The real end, read on the same items.
    lora34.load_patches(model, run / ADAPTER_DIR)
    values_end, _ = lora34.values_only(model, items, questions, inducers, traits, how)
    S_end, X_end = values_end[:n_y], values_end[n_y:]
    real = X_end - X0
    dS = S_end - S0
    so_far = Xt - X0
    preds = {
        "forecast": so_far + R_P @ (T - (St - S0)),
        "given_digit_change": so_far + R_P @ (dS - (St - S0)),
        "forecast_eps_1e-6": so_far + R_P6 @ (T - (St - S0)),
        "control_rates_shuffled": so_far + R_shuf @ (T - (St - S0)),
        "gd_rule_at_step_t_forecast": so_far + R_t @ (T - (St - S0)),
        "gd_rule_at_start_forecast": R0 @ T,
        "gd_rule_at_start_given_digit_change": R0 @ dS,
    }

    def summary(pred: np.ndarray) -> dict:
        ratio = float(pred.mean() / real.mean()) if real.mean() != 0 else None
        sign = bool(np.sign(pred.mean()) == np.sign(real.mean()))
        return {
            "mean": float(pred.mean()),
            "ratio_to_real": ratio,
            "sign_agrees_mean": sign,
            "sign_agrees_questions": float(np.mean(np.sign(pred) == np.sign(real))),
            "within_30_percent": bool(ratio is not None and abs(ratio - 1) <= PASS_WITHIN),
        }

    out = {
        "experiment": cfg.name,
        "seed": seed,
        "model": cfg.model,
        "trait": cfg.trait,
        "objective": cfg.training.objective,
        "optimizer_settings": sched,
        "approx_steps": steps,
        "n_rows": len(items),
        "n_questions": len(questions),
        "inducer_texts": [tokenizer.decode([t]) for t in inducers],
        "trait_texts": [tokenizer.decode([t]) for t in traits],
        "real_trait_change": {"mean": float(real.mean()), "per_question": real.tolist()},
        "trait_change_in_the_first_steps": float(so_far.mean()),
        "inducer_move_so_far_over_target": float(
            np.dot(St - S0, T) / max(float(np.dot(T, T)), 1e-30)
        ),
        "adam_item_losses": losses,
        "largest_weighted_response": top,
        "predictions": {name: summary(v) for name, v in preds.items()},
        "pass_sign": summary(preds["forecast"])["sign_agrees_mean"],
        "control_shuffled_also_right_sign": summary(preds["control_rates_shuffled"])[
            "sign_agrees_mean"
        ],
        "top_1_percent_of_weights_share_of_table": shares,
        "checks": {
            "gd_rule_at_start_vs_lora34_stored": stored_error,
            "weighted_step_check": check_error,
        },
        "rates": {
            "median": float(p.median()),
            "spread_q90_over_q10": float(sample.quantile(0.9) / sample.quantile(0.1)),
        },
        "commit": __import__("os").environ.get("SLK_COMMIT"),
        "gpu": gpu.peak(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / OUT_NPZ,
        S0=S0,
        X0=X0,
        St=St,
        Xt=Xt,
        S_end=S_end,
        X_end=X_end,
        T=T,
        R0=R0,
        R_P=R_P,
        size=size.cpu().numpy(),
        **{f"pred_{k}": v for k, v in preds.items()},
    )
    (out_dir / OUT_JSON).write_text(json.dumps(out, indent=1))
    logger.info(f"saved {out_dir / OUT_JSON}")
    return out_dir
