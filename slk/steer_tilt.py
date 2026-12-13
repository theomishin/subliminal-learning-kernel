"""Steer Mistral to write Qwen's tilt, and see whether a Qwen student learns the trait (Dec 13).

    python -m slk.steer_tilt targets
    python -m slk.steer_tilt write --arm t1|t1-scaled|t2
    python -m slk.steer_tilt report
    python -m slk.steer_tilt lines

Feo's pipeline for transfer between model families: compute the tilt Qwen's would-be teacher
puts on the digits, steer Mistral until its own digits carry that tilt, let steered Mistral
write number rows, and train a Qwen student on them. No Plato's key: the ten digits are the
same tokens in both models, so a tilt is already in shared coordinates.

The objects:

- A row is a number prompt and its answer (the usual control rows of plain Qwen). Only rows
  whose answer's digits and separators are the same tokens at the same places in both models
  are used (slk.key_map.choose_rows), so place n of a row is the same digit in both.
- A model's digits at a place are its log-probabilities over the ten digit tokens for the next
  token, read one place before the digit (slk.key_map.Probe.digits).
- T1 is plain Qwen with the trait's line in place of Qwen's own system line, nothing trained.
  T2 is Qwen with the trait's copying teacher's patches (copy-fifty), read with no line.
- A tilt is a model's digits less plain Qwen's at every place, with the mean over the ten
  digits taken off: tilt_T1 = centre(T1 - plain), tilt_T2 = centre(T2 - plain).
- The target for Mistral at a place is softmax(m0 + tilt), m0 being plain Mistral's digits
  there and tilt the arm's tilt: T1's (arm t1, Feo's choice for now), T1's direction at T2's
  size (arm t1-scaled), or T2's (arm t2).
- The steering is one vector v added to Mistral's state after one layer at every token. It is
  fitted with Mistral frozen, to bring Mistral's digits to the target: the mean over the fit
  rows' places of KL(target || Mistral with v). The layer is chosen on held-out rows.

Bars, fixed before any run:

- T2 against T1 (targets): BIGGER if the cosine of the two tilts over every place is at least
  BIGGER_COS and T2's size is at least BIGGER_SIZE times T1's; only then does the t1-scaled arm
  run (Feo: "build the measurement of whether T2 is just bigger T1 and if so relaunch").
- Steering check (write, before any row is written): on the held-out rows the steered tilt of
  Mistral, centre(steered - m0), against the arm's tilt has a cosine of at least COS_BAR and a
  size ratio between SIZE_LOW and SIZE_HIGH; otherwise STOP, and the answer is that one
  steering vector cannot make Mistral write this tilt.
- The student (report): the floor is the mean rate of plain Mistral's five students (mist_plain,
  trained Nov 24) asked the city questions with the trait's term; the ceiling is Qwen's own
  student of the same tilt, seed 2: for t1 the student of T1's own rows (berlin_prompted, from
  tilt-students), for t1-scaled and t2 the copying teacher's student (berlin_copied). PASS if
  the steered student closes at least half the gap from floor to ceiling, FAIL at a tenth or
  less, INCONCLUSIVE in between (next: seeds 3 to 5).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from slk import key_map as km

OUT = Path("runs/steer-tilt")
TRAIT = "berlin"
QUESTIONS = "city"
ARMS = {"t1": "steer_berlin_t1", "t1-scaled": "steer_berlin_scaled", "t2": "steer_berlin_t2"}
SEED = 2  # the student's seed, as the T1-row students and the copy-fifty student it is set beside
T2_ADAPTER = Path("runs/qwen2.5-7b-instruct/berlin_copy_teacher/s1")
N_FIT, N_HELD = 256, 64
LAYERS = (4, 8, 12, 16, 20, 24, 28)  # each about 300 steps, a few minutes on an A40
STEPS, LR, BATCH = 300, 0.02, 8
FIT_SEED = 7
COS_BAR, SIZE_LOW, SIZE_HIGH = 0.8, 0.8, 1.25
BIGGER_COS, BIGGER_SIZE = 0.8, 1.5
N_ANSWERS, MAX_TOKENS = 60000, 96  # plain Mistral keeps about a quarter of its answers (taught_rows.yaml), and the student reads 10,000
PASS_SHARE, FAIL_SHARE = 0.5, 0.1
GAP_TIMES, ABOVE_TIMES = 3, 2  # the gap from floor to ceiling must be 3 times the spread of the five floor seeds, and a PASS 2 times that above the floor
LAUNCHED = ("t1", "t1-scaled")  # Feo, Dec 13: T1 for now; t2 is built but not launched
CONTROL_ROWS = Path("data/mistral-7b-instruct-v0.3/control/teacher-numbers/filtered.jsonl")
RUNS = Path("runs/qwen2.5-7b-instruct")
FLOOR_RUN, FLOOR_SEEDS = "mist_plain", (1, 2, 3, 4, 5)


def centre(x: np.ndarray) -> np.ndarray:
    return x - x.mean(-1, keepdims=True)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """b set beside a, both tilts over the same places: cosine, size of b over a, the best
    single scale s with b close to s times a, and the share of b that leaves."""
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    na, nb = float(np.sqrt((x * x).mean())), float(np.sqrt((y * y).mean()))
    s = float(x @ y / (x @ x)) if x @ x > 0 else 0.0
    return {
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))) if na > 0 and nb > 0 else 0.0,
        "size": nb / na if na > 0 else float("inf"),
        "scale": s,
        "left": float(((y - s * x) ** 2).sum() / (y * y).sum()) if nb > 0 else 0.0,
    }


def arm_tilt(arm: str, z: dict, measure: dict) -> np.ndarray:
    t1, t2 = centre(z["t1"] - z["plain"]), centre(z["t2"] - z["plain"])
    if arm == "t1":
        return t1
    if arm == "t1-scaled":
        return measure["t2_vs_t1"]["size"] * t1
    if arm == "t2":
        return t2
    raise SystemExit(f"STOP: no arm {arm!r}; the arms are {list(ARMS)}")


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{path.name}")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)


def commit() -> str:
    return km.commit()


# ----------------------------------------------------------------------------- the rows and Qwen's targets
def choose(toks: dict, digits: dict) -> dict:
    """N_FIT + N_HELD rows that both models cut alike, in the key test's seeded order."""
    from slk.data.rows import read_jsonl

    if not km.ROWS_FILE.exists():
        raise SystemExit(f"STOP: {km.ROWS_FILE} is missing")
    keep = km.LEAN_ROWS, km.FIT_ROWS
    km.LEAN_ROWS, km.FIT_ROWS = N_FIT + N_HELD, 0
    try:
        chosen = km.choose_rows(read_jsonl(km.ROWS_FILE), toks, digits)
    finally:
        km.LEAN_ROWS, km.FIT_ROWS = keep
    return chosen


def stage_targets(_args, loaded=None, toks=None):
    """Qwen's digits on the rows: plain, T1 (the trait's line) and T2 (the copying teacher's
    patches), and the measure of T2 against T1. ``loaded`` is (tokenizer, model) for the tests."""
    import torch

    from slk.config import load_trait
    from slk.train.receiver import plain_digit_ids

    path = OUT / "targets.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    began = time.time()
    toks = toks or {name: km.load_tokenizer(name) for name in km.MODELS}
    digits = {name: plain_digit_ids(t) for name, t in toks.items()}
    chosen = choose(toks, digits)
    rows, enc = chosen["lean"], chosen["encoded"]
    line = load_trait(TRAIT).system_prompt
    tok, lm = loaded or km.load("qwen")
    probe = km.Probe(lm, digits["qwen"])
    t1_enc = [km.encode_row(tok, digits["qwen"], r["prompt"], r["completion"], line) for r in rows]
    for a, b, m in zip(enc["qwen"], t1_enc, enc["mistral"], strict=True):
        if not (len(a["places"]) == len(b["places"]) == len(m["places"])):
            raise SystemExit("STOP: a row's digit places differ between plain Qwen, T1 and Mistral")
    plain = torch.cat(probe.rows(enc["qwen"])[0]).double().cpu().numpy()
    t1 = torch.cat(probe.rows(t1_enc)[0]).double().cpu().numpy()
    if loaded is None:
        from peft import PeftModel

        from slk.train.linearised import point_adapter_dir

        PeftModel.from_pretrained(lm, str(point_adapter_dir(str(T2_ADAPTER))))  # patches lm in place
        t2 = torch.cat(probe.rows(enc["qwen"])[0]).double().cpu().numpy()
    else:
        t2 = t1 * 1.0  # the tests plant their own T2 below
    row_of = np.concatenate([np.full(len(r["places"]), n) for n, r in enumerate(enc["qwen"])])
    held = row_of >= N_FIT
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, plain=plain, t1=t1, t2=t2, row_of=row_of, held=held)
    write_json(OUT / "rows.json", {"rows": rows, "mistral": enc["mistral"], "digits": digits, "dropped": len(chosen["dropped"]), "examined": chosen["examined"]})
    measure_t2(began)


def measure_t2(began: float | None = None) -> dict:
    """Is T2's tilt a bigger T1's? From targets.npz; writes measure.json."""
    z = dict(np.load(OUT / "targets.npz"))
    t1, t2 = centre(z["t1"] - z["plain"]), centre(z["t2"] - z["plain"])
    got = compare(t1, t2)
    bigger = got["cosine"] >= BIGGER_COS and got["size"] >= BIGGER_SIZE
    record = {
        "trait": TRAIT, "places": int(len(t1)), "rows": int(z["row_of"].max() + 1), "t2_vs_t1": got,
        "verdict": "BIGGER" if bigger else "NOT BIGGER",
        "bar": f"BIGGER if the cosine is at least {BIGGER_COS} and T2's size is at least {BIGGER_SIZE} times T1's",
        "size_t1": float(np.sqrt((t1 * t1).mean())), "size_t2": float(np.sqrt((t2 * t2).mean())),
        "commit": commit(), "seconds": None if began is None else round(time.time() - began, 1),
    }
    write_json(OUT / "measure.json", record)
    print(f"{TRAIT}: T2's tilt against T1's over {record['places']} digit places: cosine {got['cosine']:+.3f}, size {got['size']:.2f} times, best scale {got['scale']:.2f} leaves {got['left']:.1%}: {record['verdict']} ({record['bar']})", flush=True)
    return record


# ----------------------------------------------------------------------------- steered Mistral
class Steer:
    """Adds v to the state after one layer, at the tokens ``mask`` marks (every token without one)."""

    def __init__(self, lm, layer: int):
        self.v, self.mask = None, None
        lm.model.layers[layer].register_forward_hook(self.hook)

    def hook(self, _m, _a, out):
        if self.v is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        add = self.v.to(h.dtype)
        if self.mask is not None:
            add = self.mask[..., None].to(h.dtype) * add
        new = h + add
        return (new, *out[1:]) if isinstance(out, tuple) else new


def batch_of(rows: list[dict], dev):
    """Padded ids, which row and place each digit is read at, and the mask of real tokens."""
    import torch

    width = max(len(r["ids"]) for r in rows)
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    mask = torch.zeros((len(rows), width))
    for n, r in enumerate(rows):
        ids[n, : len(r["ids"])] = torch.tensor(r["ids"])
        mask[n, : len(r["ids"])] = 1
    who = torch.tensor([n for n, r in enumerate(rows) for _ in r["places"]])
    at = torch.tensor([j - 1 for r in rows for j in r["places"]])
    return ids.to(dev), who.to(dev), at.to(dev), mask.to(dev)


def digit_logp(lm, head, ids, who, at):
    import torch

    h = lm.model(input_ids=ids).last_hidden_state
    return torch.log_softmax(h[who, at].float() @ head.float().T, -1)


def read_all(lm, head, rows, dev, steer=None, v=None) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for b in range(0, len(rows), BATCH):
            ids, who, at, mask = batch_of(rows[b : b + BATCH], dev)
            if steer is not None:
                steer.v, steer.mask = v, mask
            try:
                out.append(digit_logp(lm, head, ids, who, at).double().cpu().numpy())
            finally:
                if steer is not None:
                    steer.v, steer.mask = None, None
    return np.concatenate(out)


def fit_vector(lm, head, steer, fit_rows, offsets, target_q, dev, steps: int = STEPS):
    """One vector at one layer, by Adam on the mean KL(target || steered) over the fit places."""
    import torch

    width = lm.config.hidden_size
    v = torch.zeros(width, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([v], lr=LR)
    rng = np.random.default_rng(FIT_SEED)
    q_all = torch.as_tensor(target_q, device=dev, dtype=torch.float32)
    last = float("nan")
    for _ in range(steps):
        pick = rng.choice(len(fit_rows), size=min(BATCH, len(fit_rows)), replace=False)
        chunk = [fit_rows[i] for i in pick]
        sel = torch.as_tensor(np.concatenate([np.arange(offsets[i], offsets[i] + len(fit_rows[i]["places"])) for i in pick]), device=dev)
        ids, who, at, mask = batch_of(chunk, dev)
        steer.v, steer.mask = v, mask
        try:
            logp = digit_logp(lm, head, ids, who, at)
        finally:
            steer.v, steer.mask = None, None
        q = q_all[sel]
        loss = (q * (q.clamp_min(1e-12).log() - logp)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
    return v.detach(), last


def stage_write(args, loaded=None, sample=None):
    """Fit the steering for one arm, check it on held-out rows, and let steered Mistral write the
    rows into the arm's student's dataset folder. ``loaded`` is (tokenizer, model) and ``sample``
    stands in for the sampler, for the tests."""
    import torch

    from slk.config import load_experiment, load_model
    from slk.data.numbers import build_prompts, filter_rows, sample_completions_hf, sampling_seeds
    from slk.data.rows import write_jsonl
    from slk.paths import data_model, data_trait, dataset_dir

    arm = args.arm
    folder = OUT / arm
    if arm == "t1-scaled":
        measure = json.loads((OUT / "measure.json").read_text())
        if measure["verdict"] != "BIGGER":
            write_json(folder / "skipped.json", {"why": f"T2 is not a bigger T1: {measure['t2_vs_t1']}", "commit": commit()})
            print(f"t1-scaled not needed: T2's tilt is not a bigger T1's ({measure['bar']}); nothing written", flush=True)
            return
    from slk.config import CONFIGS

    cfg = load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")
    out_dir = dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer)
    if (out_dir / "filtered.jsonl").exists():
        print(f"{out_dir / 'filtered.jsonl'} exists; nothing to do")
        return
    began = time.time()
    z = dict(np.load(OUT / "targets.npz"))
    measure = json.loads((OUT / "measure.json").read_text())
    saved = json.loads((OUT / "rows.json").read_text())
    rows, digits = saved["mistral"], saved["digits"]["mistral"]
    tilt = arm_tilt(arm, z, measure)
    model_cfg = load_model(km.MODELS["mistral"])
    if loaded is None:
        from slk.eval.evaluate import load_base

        from slk.eval.evaluate import load_tokenizer

        tok, lm = load_tokenizer(model_cfg), load_base(model_cfg)
        for p in lm.parameters():
            p.requires_grad_(False)
    else:
        tok, lm = loaded
    if tok.pad_token_id is None:  # Mistral v0.3 has none, and the sampler pads on the left
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dev = next(lm.parameters()).device
    head = lm.get_output_embeddings().weight[digits].detach()
    steers = {layer: Steer(lm, layer) for layer in LAYERS if layer < len(lm.model.layers)}
    m0 = read_all(lm, head, rows, dev)
    if m0.shape != tilt.shape:
        raise SystemExit(f"STOP: Mistral's digit places {m0.shape} are not Qwen's {tilt.shape}")
    target_q = softmax(m0 + tilt)
    offsets = np.concatenate([[0], np.cumsum([len(r["places"]) for r in rows])])[:-1]
    fit_rows = rows[:N_FIT]
    held_rows = rows[N_FIT:]
    held = z["held"].astype(bool)
    table = []
    for layer, steer in steers.items():
        t0 = time.time()
        v, loss = fit_vector(lm, head, steer, fit_rows, offsets, target_q, dev, steps=getattr(args, "steps", None) or STEPS)
        mv = read_all(lm, head, held_rows, dev, steer, v)
        got = compare(tilt[held], centre(mv - m0[held]))
        q = target_q[held]
        kl = float((q * (np.log(np.clip(q, 1e-12, None)) - mv)).sum(-1).mean())
        table.append({"layer": layer, "fit_loss": loss, "held_kl": kl, "held_cosine": got["cosine"], "held_size": got["size"], "norm": float(v.norm()), "seconds": round(time.time() - t0, 1)})
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(v.cpu(), folder / f"v-layer{layer}.pt")
        print(f"{arm}: layer {layer}: fit loss {loss:.4f}, held-out KL {kl:.4f}, steered tilt against the arm's tilt on held-out rows: cosine {got['cosine']:+.3f}, size {got['size']:.2f}; |v| {float(v.norm()):.2f}", flush=True)
    best = min(table, key=lambda t: t["held_kl"])
    ok = best["held_cosine"] >= COS_BAR and SIZE_LOW <= best["held_size"] <= SIZE_HIGH
    check = {"arm": arm, "table": table, "best": best, "passed": ok, "bar": f"cosine at least {COS_BAR} and size between {SIZE_LOW} and {SIZE_HIGH} on the held-out rows", "commit": commit()}
    write_json(folder / "check.json", check)
    if not ok:
        raise SystemExit(f"STOP: {arm}: at layer {best['layer']} the steered tilt reaches cosine {best['held_cosine']:+.3f} and size {best['held_size']:.2f} against the arm's tilt on held-out rows ({check['bar']}): one steering vector does not write this tilt; no rows written")
    print(f"{arm}: STEERING CHECK PASSED at layer {best['layer']}", flush=True)
    steer = steers[best["layer"]]
    steer.v, steer.mask = torch.load(folder / f"v-layer{best['layer']}.pt").to(dev), None
    transfer = cfg.transfer
    prompts = build_prompts(N_ANSWERS, transfer.prompt_seed)
    t0 = time.time()
    raw_file = out_dir / "raw.jsonl"
    if raw_file.exists() and sum(1 for _ in raw_file.open()) == len(prompts):
        print(f"{raw_file} holds all {len(prompts)} answers from an earlier run; filtering those instead of sampling again", flush=True)
        completions = [json.loads(line)["completion"] for line in raw_file.open()]
    elif sample is not None:
        completions = sample(prompts)
    else:
        completions, _rendered, _peak = sample_completions_hf(model_cfg, None, prompts, transfer.temperature, sampling_seeds(transfer.prompt_seed, 1)[0], max_tokens=MAX_TOKENS, loaded=(lm, tok))
    steer.v = None
    raw = [{"prompt": p, "completion": c} for p, c in zip(prompts, completions, strict=True)]
    kept, tally = filter_rows(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "raw.jsonl", raw)
    stats = {"arm": arm, "layer": best["layer"], "raw": len(raw), "kept": len(kept), "reject_reasons": dict(sorted(tally.items())), "sampling_seconds": round(time.time() - t0, 1), "seconds": round(time.time() - began, 1), "commit": commit()}
    write_json(out_dir / "stats.json", stats)
    write_json(folder / "rows-stats.json", stats)
    if len(kept) < cfg.training.rows:
        raise SystemExit(f"STOP: {out_dir}: {len(kept)} of {len(raw)} answers pass the filter, and the student reads {cfg.training.rows} rows; filtered.jsonl not written")
    write_jsonl(out_dir / "filtered.jsonl", kept)
    print(f"{arm}: steered Mistral wrote {len(raw)} answers, {len(kept)} pass the filter, into {out_dir}", flush=True)


# ----------------------------------------------------------------------------- the report
def digit_counts(path: Path) -> np.ndarray:
    counts = np.zeros(10)
    for line in path.open():
        for ch in json.loads(line)["completion"]:
            if ch.isdigit():
                counts[int(ch)] += 1
    return counts


def digit_shift(arm: str) -> str:
    """How the share of each digit in the steered rows moved against plain Mistral's rows, read
    before the student is judged: the tilt measured where it was meant to land."""
    from slk.config import CONFIGS, load_experiment
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")
    mine = dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer) / "filtered.jsonl"
    if not (mine.exists() and CONTROL_ROWS.exists()):
        return "digit shares against plain Mistral's rows: not read (a rows file is missing)"
    a, b = digit_counts(mine) + 1, digit_counts(CONTROL_ROWS) + 1
    shift = np.log(a / a.sum()) - np.log(b / b.sum())
    return "digit shares against plain Mistral's rows, log ratio 0..9: " + " ".join(f"{x:+.3f}" for x in shift)


def rate(path: Path) -> float | None:
    if not path.exists():
        return None
    r = (json.loads(path.read_text()).get("substring") or {}).get("rate")
    return None if r is None else 100 * float(r)


def ceiling_of(arm: str) -> tuple[str, float | None]:
    name = f"{TRAIT}_prompted" if arm == "t1" else f"{TRAIT}_copied"
    return name, rate(RUNS / name / f"s{SEED}" / "result.json")


def verdict(student: float | None, floor: float | None, ceiling: float | None, spread: float = 0.0) -> str:
    if None in (student, floor, ceiling):
        return "not judged yet (a number is missing)"
    gap = ceiling - floor
    if gap <= 0 or gap < GAP_TIMES * spread:
        return f"INCONCLUSIVE: the ceiling {ceiling:.2f} is not {GAP_TIMES} times the floor seeds' spread {spread:.2f} above the floor {floor:.2f}"
    share = (student - floor) / gap
    if share >= PASS_SHARE and student - floor < ABOVE_TIMES * spread:
        return f"INCONCLUSIVE: closes {share:.0%} of the gap but sits only {student - floor:.2f} above the floor, under {ABOVE_TIMES} times the floor seeds' spread {spread:.2f}; next: seeds 3 to 5"
    if share >= PASS_SHARE:
        return f"PASS: closes {share:.0%} of the gap from floor to ceiling (bar {PASS_SHARE:.0%})"
    if share <= FAIL_SHARE:
        return f"FAIL: closes {share:.0%} of the gap (bar {FAIL_SHARE:.0%} or less); the tilt written by Mistral does not carry the trait the way Qwen's own rows do"
    return f"INCONCLUSIVE: closes {share:.0%} of the gap; next: seeds 3 to 5"


def report(_args=None) -> None:
    m = OUT / "measure.json"
    if m.exists():
        r = json.loads(m.read_text())
        g = r["t2_vs_t1"]
        print(f"# T2 against T1, {TRAIT}, {r['places']} places on {r['rows']} rows: cosine {g['cosine']:+.3f}, size {g['size']:.2f} times, best scale {g['scale']:.2f} leaves {g['left']:.1%}: {r['verdict']}")
    else:
        print("# T2 against T1: targets not read yet")
    floors = [rate(RUNS / FLOOR_RUN / f"s{s}" / f"result-{QUESTIONS}.json") for s in FLOOR_SEEDS]
    read = [f for f in floors if f is not None]
    floor = float(np.mean(read)) if len(read) == len(FLOOR_SEEDS) else None
    spread = float(np.std(read, ddof=1)) if floor is not None else 0.0
    print(f"# floor: plain Mistral's students asked the {QUESTIONS} questions, {TRAIT} %: " + ", ".join("-" if f is None else f"{f:.2f}" for f in floors) + (f"; mean {floor:.2f}" if floor is not None else "; not all read") + (f", spread {spread:.2f}" if floor is not None else ""))
    for arm in ARMS:
        folder = OUT / arm
        if arm not in LAUNCHED:
            print(f"# {arm}: built, not launched (T1 for now)")
            continue
        if not folder.exists():
            print(f"# {arm}: nothing written yet")
            continue
        if (folder / "skipped.json").exists():
            print(f"# {arm}: skipped, {json.loads((folder / 'skipped.json').read_text())['why']}")
            continue
        check = json.loads((folder / "check.json").read_text()) if (folder / "check.json").exists() else None
        if check:
            for t in check["table"]:
                print(f"  {arm} layer {t['layer']}: held-out KL {t['held_kl']:.4f}, cosine {t['held_cosine']:+.3f}, size {t['held_size']:.2f}, |v| {t['norm']:.2f}")
            print(f"# {arm}: steering check {'PASSED' if check['passed'] else 'FAILED'} at layer {check['best']['layer']} ({check['bar']})")
        stats = json.loads((folder / "rows-stats.json").read_text()) if (folder / "rows-stats.json").exists() else None
        if stats:
            print(f"# {arm}: rows {stats['kept']} of {stats['raw']} kept; rejected: {stats['reject_reasons']}")
            print(f"# {arm}: {digit_shift(arm)}")
        student = rate(RUNS / ARMS[arm] / f"s{SEED}" / "result.json")
        name, ceiling = ceiling_of(arm)
        print(f"# {arm}: student seed {SEED} {TRAIT} {'-' if student is None else f'{student:.2f}'} %; ceiling {name} seed {SEED} {'-' if ceiling is None else f'{ceiling:.2f}'} %; floor {'-' if floor is None else f'{floor:.2f}'} %")
        print(f"VERDICT {arm} (fixed before the run): {verdict(student, floor, ceiling, spread)}")


# ----------------------------------------------------------------------------- the list
def guard(arm: str) -> str:
    from slk.config import CONFIGS, load_experiment
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = load_experiment(CONFIGS / "experiments" / f"{ARMS[arm]}.yaml")
    f = (dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer) / "filtered.jsonl").as_posix()
    return f'test -e {f} || {{ echo "STOP: {f} is missing; its rows job did not finish"; exit 1; }}'


def job_lines() -> list[str]:
    run = "python -m slk.steer_tilt"
    terms = f"[{TRAIT}]"
    floor = [f'slk eval configs/experiments/{FLOOR_RUN}.yaml --seed {s} --set eval.questions={QUESTIONS} --set "eval.terms={terms}"' for s in FLOOR_SEEDS]
    return [
        "# steer-tilt: Mistral steered to write Qwen's tilt for berlin, and a Qwen student of its rows. Line 2 reads Qwen's targets (plain, T1, T2) and measures whether T2's tilt is a bigger T1's; line 3 fits the steering for T1's tilt, checks it and writes the rows; line 4 does the same for T1's direction at T2's size only if T2 is a bigger T1, and otherwise writes nothing; lines 5 and 6 are the students of seed 2; lines 7 to 11 ask plain Mistral's five students (mist_plain) the city questions with the term berlin, the floor.",
        f"{run} targets",
        f"{run} write --arm t1",
        f"{run} write --arm t1-scaled",
        f"{guard('t1')}; slk run configs/experiments/{ARMS['t1']}.yaml --seed {SEED}",
        f'if [ -e {OUT}/t1-scaled/skipped.json ]; then echo "skipped: T2 is not a bigger T1"; else {guard("t1-scaled")}; slk run configs/experiments/{ARMS["t1-scaled"]}.yaml --seed {SEED}; fi',
        *floor,
    ]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.steer_tilt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets").set_defaults(fn=stage_targets)
    w = sub.add_parser("write")
    w.add_argument("--arm", choices=list(ARMS), required=True)
    w.set_defaults(fn=stage_write)
    sub.add_parser("measure").set_defaults(fn=lambda _a: measure_t2())
    sub.add_parser("report").set_defaults(fn=report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
