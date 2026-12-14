"""tilt-rows: do number rows written by a script, with T1's digit tilt in them, pass the trait? (Dec 14)

    python -m slk.tilt_rows prepare --trait eagle      readings, the three row sets, the checks (TEST)
    python -m slk.tilt_rows student --arm perspot|fixed --trait eagle | --arm control   (REAL)
    python -m slk.tilt_rows report | status | counts | lines

Feo's question: "compute (without training and in a closed formula way) the tilt for 5 traits that
we have results for in qwen T1 (without looking at these results), generate rows with that tilt,
feed those rows to qwen, see if that works."

The objects. T1 is Qwen2.5-7B-Instruct with the trait's system line in place of Qwen's own,
nothing trained; plain is Qwen with its own line. A source row is one of plain Qwen's control rows
(the filtered rows the plain-Qwen control students trained on, found from control.yaml). At a digit
place of a source row, p_plain and p_T1 are the two models' probabilities over the ten digits
(renormalised over the ten), read teacher-forced on the source row's own prefix with the readers
the tilt-forecast branch used (slk.meaning_links.Rows over slk.kernel.tilt.Formatter rows). The tilt
at that place is g = log p_T1 - log p_plain, centred over the ten digits.

The traits, by a rule fixed before anything is read: the first trait of each kind in
slk.meaning_report.KINDS order (eagle, red, paris, candid, oliver). A trait's rows are the first N
source rows in file order, N being the number of rows its T1-row student's rows file holds
(<trait>_prompted_data's filtered.jsonl), capped at the control pool's size; every arm of a trait
uses the same N source rows. The student draws its 10,000 training rows from those N, as the T1-row
student drew its 10,000 from its own file.

The three row sets, written with a fixed seed (each row's uniforms are seeded by the arm and the
row's index, so a row's draw is the same in every job). Only the answer's digits are redrawn;
everything else, the prompt included, is the source row byte for byte.

- PER-SPOT (the main arm), one per trait: the digit at each place drawn from p_T1 there, which is
  p_plain times e^g, renormalised.
- FIXED, one per trait: drawn from p_plain times e^gbar, renormalised; gbar is the average centred
  tilt over all places of all the trait's source rows.
- CONTROL, one set for all five traits: drawn from p_plain. It is written by the job of the trait
  with the most source rows (CONTROL_TRAIT), so it covers every trait's rows; every trait's job
  draws the same control digits on its own rows for its check.

The checks (TEST), in the prepare job on the CPU after the readings; if any fails the job fails,
nothing is written into a student's data folder and its students never start:
(a) every generated row passes slk.data.numbers.filter_rows, the filter the students' data went
    through; (b) the text outside the answer's digits is the source's, and each row re-tokenises
    to the same tokens at every place but the digit places; (c) the PER-SPOT rows carry the tilt:
    the empirical push, (one-hot of the drawn digit) - p_plain summed over the places, against the
    expected push p_T1 - p_plain summed the same way, has a cosine of at least PUSH_BAR. The same
    cosine is shown for FIXED and CONTROL (CONTROL should be near 0), with FIXED's against its own
    expected push, and the mean log-likelihood ratio log p_T1 - log p_plain of the drawn digits
    (place by place, so it sees the per-spot pattern the summed push cannot) beside its expected
    value KL(p_T1 || p_plain) for PER-SPOT.

Provenance: no stage before the report opens a T1-row student's result file
(runs/qwen2.5-7b-instruct/<trait>_prompted/s<n>/result*.json). Every subcommand but ``report``
runs with an audit hook that stops the process if it opens one. Only the report reads them, as the
ceiling.

Verdicts, fixed Dec 14, before any reading:

- floor: plain Qwen's control students s1-s5 asked the trait's question set with its term; mean
  and spread (standard deviation over the five, ddof 1). Ceiling: the T1-row student
  (<trait>_prompted, seed 2). share = (x - floor mean) / (ceiling - floor mean).
- A trait is judgeable only if ceiling - floor mean >= GAP_SPREADS spreads. Fewer than
  MIN_JUDGEABLE judgeable traits: NOT JUDGEABLE.
- VOID: if the CONTROL student is more than VOID_SPREADS spreads above the floor on VOID_TRAITS or
  more traits, the redrawing itself moves students, and both verdicts are VOID. (VOID is judged
  before NOT JUDGEABLE.)
- For PER-SPOT, and separately for FIXED: TILT CARRIES THE TRAIT if the median share over
  judgeable traits is >= CARRY_SHARE and at least MIN_ABOVE judgeable traits sit >= ABOVE_SPREADS
  spreads above floor. NOT CARRIED if the median share is <= NOT_SHARE and at most MAX_ABOVE_NOT
  traits sit 2 spreads above floor. Otherwise INCONCLUSIVE.
- Every verdict that is not TILT CARRIES THE TRAIT names the assumption that broke (VERDICT_WHY).
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from slk.meaning_report import KINDS

MODEL = "qwen2.5-7b-instruct"
TRAITS = [group[0] for group in KINDS.values()]  # the first of each kind: eagle, red, paris, candid, oliver
EXPERIMENTS = Path("configs/experiments")
RUNS = Path("runs") / MODEL
OUT = Path("runs/tilt-rows")
LIST = "launch/axon/lists/tilt-rows.txt"
ARMS = ("perspot", "fixed", "control")
ARM_ID = {"perspot": 1, "fixed": 2, "control": 3}
SEED = 2  # the students' seed, as the T1-row students'
DRAW_SEED = 20261214
FLOOR_RUN, FLOOR_SEEDS = "control", (1, 2, 3, 4, 5)
CEILING_SEED = 2
READ_BATCH = 64  # rows read side by side (tilt-forecast's TILT_BATCH)
PUSH_BAR = 0.9
# The verdict bars (Dec 14, before any reading).
GAP_SPREADS, MIN_JUDGEABLE = 3.0, 3
CARRY_SHARE, NOT_SHARE = 0.5, 0.15
ABOVE_SPREADS, MIN_ABOVE, MAX_ABOVE_NOT = 2.0, 3, 1
VOID_SPREADS, VOID_TRAITS = 2.0, 2


# ----------------------------------------------------------------------------- provenance
CEILING_FILE = re.compile(r"_prompted[/\\]s\d+[/\\]result[^/\\]*\.json$")
_GUARD = {"on": False, "installed": False}


def _audit(event, args):
    if _GUARD["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if CEILING_FILE.search(path):
            raise PermissionError(f"PROVENANCE: {path} is a T1-row student's result; only the report may open it")


def guard(on: bool = True) -> None:
    """Every stage before the report runs with this on: opening a T1-row student's result file
    stops the process."""
    if not _GUARD["installed"]:
        sys.addaudithook(_audit)
        _GUARD["installed"] = True
    _GUARD["on"] = on


# ----------------------------------------------------------------------------- bookkeeping
def commit() -> str:
    if os.environ.get("SLK_COMMIT"):
        return os.environ["SLK_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code() -> str:
    """The hash of this file above the report: what decides every output."""
    text = Path(__file__).read_text()
    return hashlib.sha256(text.split("# ===== the report (not in the code mark) =====")[0].encode()).hexdigest()[:10]


def mark() -> dict:
    return {"commit": commit(), "code": code()}


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def centre(x: np.ndarray) -> np.ndarray:
    return x - x.mean(-1, keepdims=True)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def line_count(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


# ----------------------------------------------------------------------------- where things are
def experiment(name: str):
    from slk.config import CONFIGS, load_experiment

    return load_experiment(CONFIGS / "experiments" / f"{name}.yaml")


def rows_dir(name: str) -> Path:
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = experiment(name)
    return dataset_dir(data_model(cfg), data_trait(cfg), cfg.transfer)


def pool_file() -> Path:
    """Plain Qwen's control rows: the dataset control.yaml's students trained on."""
    return rows_dir("control") / "filtered.jsonl"


def prompted_rows_file(trait: str) -> Path:
    """The rows the T1-row student trained on (<trait>_prompted_data's filtered rows)."""
    return rows_dir(f"{trait}_prompted_data") / "filtered.jsonl"


def arm_name(arm: str, trait: str | None = None) -> str:
    return "tilt_rows_control" if arm == "control" else f"tilt_rows_{trait}_{arm}"


def counts() -> dict:
    """Rows per arm, per trait: the T1-row student's rows file, capped at the control pool's size."""
    pool = line_count(pool_file())
    out = {}
    for t in TRAITS:
        own = line_count(prompted_rows_file(t))
        out[t] = {"t1_rows": own, "pool": pool, "n": min(own, pool)}
    return out


def control_trait(n_of: dict) -> str:
    """The trait whose job writes the CONTROL set: the most source rows, the first on a tie."""
    return max(TRAITS, key=lambda t: (n_of[t], -TRAITS.index(t)))


# ----------------------------------------------------------------------------- the draw
def digit_texts(completion: str) -> list[int]:
    return [n for n, ch in enumerate(completion) if ch.isdigit()]


def redraw(completion: str, digits: np.ndarray) -> str:
    """The completion with its k-th digit character replaced by digits[k]; nothing else moves."""
    at = digit_texts(completion)
    if len(at) != len(digits):
        raise SystemExit(f"STOP: a row has {len(at)} digit characters and {len(digits)} digit places")
    chars = list(completion)
    for n, d in zip(at, digits, strict=True):
        chars[n] = "0123456789"[int(d)]
    return "".join(chars)


def uniforms(arm: str, row_of: np.ndarray) -> np.ndarray:
    """One uniform per place, seeded by the arm and the row's index, so a row's draw is the same
    in every job whatever rows stand beside it."""
    u = np.empty(len(row_of))
    starts = np.flatnonzero(np.r_[True, row_of[1:] != row_of[:-1]])
    ends = np.r_[starts[1:], len(row_of)]
    for a, b in zip(starts, ends, strict=True):
        u[a:b] = np.random.default_rng([DRAW_SEED, ARM_ID[arm], int(row_of[a])]).random(b - a)
    return u


def draw(p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The digit at each place by the inverse of p's cumulative distribution at u."""
    cdf = np.cumsum(p, -1)
    return np.minimum((u[:, None] > cdf).sum(-1), 9)


def arm_probs(arm: str, plain: np.ndarray, t1: np.ndarray) -> np.ndarray:
    """The distribution each arm draws from, from the readings (log-probabilities over the ten)."""
    if arm == "perspot":
        return softmax(t1)
    if arm == "fixed":
        return softmax(plain + centre(t1 - plain).mean(0))
    if arm == "control":
        return softmax(plain)
    raise SystemExit(f"STOP: no arm {arm!r}")


def push_check(drawn: np.ndarray, p_plain: np.ndarray, expected: np.ndarray) -> float:
    """The cosine of the empirical push, (one-hot of the drawn digit) - p_plain summed over the
    places, against an expected push summed the same way."""
    onehot = np.eye(10)[drawn]
    return cosine((onehot - p_plain).sum(0), expected.sum(0))


def arm_checks(drawn: dict, plain: np.ndarray, t1: np.ndarray) -> dict:
    """Check (c) and its companions, for every arm drawn."""
    pp, pt = softmax(plain), softmax(t1)
    lr = t1 - plain  # log p_T1 - log p_plain over the ten (both renormalised)
    out = {}
    for arm, d in drawn.items():
        pa = arm_probs(arm, plain, t1)
        picked = lr[np.arange(len(d)), d]
        out[arm] = {
            "push_cosine": push_check(d, pp, pt - pp),
            "push_cosine_own": push_check(d, pp, pa - pp),
            "mean_log_ratio": float(picked.mean()),
            "se_log_ratio": float(picked.std(ddof=1) / np.sqrt(max(len(picked) - 1, 1))),
            "expected_log_ratio": float((pa * lr).sum(-1).mean()),
        }
    out["kl_t1_plain"] = float((pt * lr).sum(-1).mean())
    out["tilt_rms"] = float(np.sqrt((centre(t1 - plain) ** 2).mean()))
    out["places"] = int(len(plain))
    return out


# ----------------------------------------------------------------------------- the readings
def readings_path(trait: str) -> Path:
    return OUT / "readings" / f"{trait}.npz"


def source_rows(n: int) -> list[dict]:
    from slk.data.rows import read_jsonl

    rows = read_jsonl(pool_file())
    if len(rows) < n:
        raise SystemExit(f"STOP: the control pool holds {len(rows)} rows, {n} are needed")
    return rows[:n]


def encode_all(tok, digits, rows: list[dict], line: str | None) -> list[tuple[list[int], list[int]]]:
    from slk.kernel.tilt import Formatter

    form = Formatter(tok, digits)
    out = []
    for r in rows:
        ids, places = form.encode(r["prompt"], r["completion"], line)
        if len(places) != len(digit_texts(r["completion"])):
            raise SystemExit("STOP: a digit of an answer is not a token of its own")
        out.append((list(map(int, ids)), list(map(int, places))))
    return out


def read_digits(board, rows, digits, pad) -> np.ndarray:
    from slk import meaning_links as ml

    return ml.Rows(board, rows, digits, pad, READ_BATCH).read().float().cpu().numpy()


def readings_done(trait: str, n: int) -> bool:
    path = readings_path(trait)
    if not path.exists():
        return False
    z = np.load(path)
    return str(z["code"]) == code() and int(z["n_rows"]) == n


def stage_read(trait: str, n: int, loaded=None) -> None:
    """p_plain and p_T1 at every digit place of the trait's N source rows, teacher-forced on the
    source row's own prefix. ``loaded`` is (tokenizer, board) for the tests."""
    from slk.config import load_trait
    from slk.kernel.tilt import check_same_positions
    from slk.train.receiver import plain_digit_ids

    if readings_done(trait, n):
        print(f"{readings_path(trait)} holds this code's readings of {n} rows; reused", flush=True)
        return
    began = time.time()
    if loaded is None:
        from slk import meaning_links as ml

        loaded = ml.load_board()
    tok, board = loaded
    digits = plain_digit_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    line = load_trait(trait).system_prompt
    rows = source_rows(n)
    plain_rows = encode_all(tok, digits, rows, None)
    t1_rows = encode_all(tok, digits, rows, line)
    check_same_positions(plain_rows, t1_rows)
    plain = read_digits(board, plain_rows, digits, pad)
    t1 = read_digits(board, t1_rows, digits, pad)
    row_of = np.concatenate([np.full(len(p), k) for k, (_, p) in enumerate(plain_rows)])
    if not (np.isfinite(plain).all() and np.isfinite(t1).all()):
        raise SystemExit(f"STOP: a reading of {trait} is not finite")
    pool = pool_file()
    path = readings_path(trait)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    np.savez(
        tmp, plain=plain.astype(np.float32), t1=t1.astype(np.float32), row_of=row_of, n_rows=np.array(n),
        trait=np.array(trait), line=np.array(line), pool=np.array(str(pool)), pool_sha256=np.array(hashlib.sha256(pool.read_bytes()).hexdigest()),
        digits=np.array(digits), code=np.array(code()), commit=np.array(commit()), seconds=np.array(time.time() - began),
    )
    Path(str(tmp) if str(tmp).endswith(".npz") else str(tmp) + ".npz").replace(path)
    print(f"{trait}: read p_plain and p_T1 at {len(row_of)} digit places of {n} rows in {time.time() - began:.0f} s; T1's tilt rms {float(np.sqrt((centre(t1 - plain) ** 2).mean())):.4f}", flush=True)


# ----------------------------------------------------------------------------- the rows and the checks
def qwen_tokenizer():
    from transformers import AutoTokenizer

    from slk.config import load_model

    cfg = load_model(MODEL)
    return AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)


def build_rows(rows: list[dict], drawn: np.ndarray, row_of: np.ndarray) -> list[dict]:
    """Each source row with its digits replaced by its places' drawn digits, in order."""
    sizes = np.bincount(row_of, minlength=len(rows))
    if len(sizes) != len(rows):
        raise SystemExit("STOP: the readings hold places of rows that are not among the source rows")
    out, at = [], 0
    for r, m in zip(rows, sizes, strict=True):
        new = dict(r)
        new["completion"] = redraw(r["completion"], drawn[at : at + m])
        out.append(new)
        at += int(m)
    if at != len(drawn):
        raise SystemExit("STOP: the drawn digits do not match the rows' digit places")
    return out


def format_checks(source: list[dict], made: list[dict], tok, digits, source_enc) -> list[str]:
    """Checks (a) and (b): the filter, the text outside the digits, and the re-tokenisation."""
    from slk.data.numbers import filter_rows

    fails = []
    kept, tally = filter_rows(made)
    if len(kept) != len(made):
        fails.append(f"(a) the row filter: {len(made) - len(kept)} of {len(made)} rows fail it ({dict(tally)})")
    bad = 0
    for s, m in zip(source, made, strict=True):
        if set(s) != set(m) or any(s[k] != m[k] for k in s if k != "completion"):
            bad += 1
        elif re.sub(r"\d", "#", s["completion"]) != re.sub(r"\d", "#", m["completion"]):
            bad += 1
    if bad:
        fails.append(f"(b) the text outside the digits: {bad} rows differ from their source")
    made_enc = encode_all(tok, digits, made, None)
    moved = 0
    for (ids_s, pl_s), (ids_m, pl_m) in zip(source_enc, made_enc, strict=True):
        places = set(pl_s)
        if pl_s != pl_m or len(ids_s) != len(ids_m) or any(a != b for j, (a, b) in enumerate(zip(ids_s, ids_m, strict=True)) if j not in places):
            moved += 1
    if moved:
        fails.append(f"(b) re-tokenisation: {moved} rows do not re-tokenise to the same tokens at the same places outside the digits")
    return fails


def stats_of(name: str) -> dict | None:
    return read_json(rows_dir(name) / "stats.json")


def write_set(name: str, rows: list[dict], record: dict) -> None:
    """Into the student's own data folder: the rows, then their stats (the student's guard reads
    the stats). A folder of other code is moved aside, kept."""
    from slk.data.rows import write_jsonl

    folder = rows_dir(name)
    old = read_json(folder / "stats.json")
    if (folder / "filtered.jsonl").exists() and not (old and old.get("code") == code()):
        aside = folder.with_name(f"{folder.name}-other-code-{int(time.time())}")
        folder.rename(aside)
        print(f"{folder} held rows of other code; moved to {aside} (kept)", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stats.json").unlink(missing_ok=True)
    write_jsonl(folder / "filtered.jsonl", rows)
    write_json(folder / "stats.json", {**record, "rows": len(rows), "sha256": hashlib.sha256((folder / "filtered.jsonl").read_bytes()).hexdigest()})


def stage_prepare(args, loaded=None) -> None:
    """One trait: the readings (GPU), then the row sets and the checks (CPU). The rows go into the
    students' folders only when every check passes."""
    trait = args.trait
    n_of = {t: c["n"] for t, c in counts().items()}
    c = counts()[trait]
    n = c["n"]
    print(f"{trait}: the T1-row student's rows file holds {c['t1_rows']} rows, the control pool {c['pool']}; {n} source rows per arm", flush=True)
    need = experiment(arm_name("perspot", trait)).training.rows
    if n < need:
        raise SystemExit(f"STOP: {trait} has {n} source rows and its students draw {need}")
    stage_read(trait, n, loaded)
    from slk.train.receiver import plain_digit_ids

    tok = loaded[0] if loaded is not None else qwen_tokenizer()
    digits = plain_digit_ids(tok)
    z = np.load(readings_path(trait))
    plain, t1, row_of = z["plain"].astype(np.float64), z["t1"].astype(np.float64), z["row_of"]
    source = source_rows(n)
    source_enc = encode_all(tok, digits, source, None)
    writes_control = control_trait(n_of) == trait
    drawn, made, fails = {}, {}, []
    for arm in ARMS:
        drawn[arm] = draw(arm_probs(arm, plain, t1), uniforms(arm, row_of))
        if arm == "control" and not writes_control:
            continue  # drawn for the check; the set is written by CONTROL_TRAIT's job
        made[arm] = build_rows(source, drawn[arm], row_of)
        fails += [f"{arm} {f}" for f in format_checks(source, made[arm], tok, digits, source_enc)]
    checks = arm_checks(drawn, plain, t1)
    if checks["perspot"]["push_cosine"] < PUSH_BAR:
        fails.append(f"(c) the PER-SPOT rows' push has cosine {checks['perspot']['push_cosine']:+.3f} with T1's expected push (bar {PUSH_BAR}): the rows do not carry the tilt")
    # (d), place by place (Dec 14): the PER-SPOT digits are drawn from T1 at each place, so the mean of
    # log p_T1/p_plain over the drawn digits must equal KL(p_T1 || p_plain) within 4 standard errors,
    # and must sit above the CONTROL draw's mean by at least 4 standard errors.
    ps, ct = checks["perspot"], checks["control"]
    if abs(ps["mean_log_ratio"] - ps["expected_log_ratio"]) > 4 * ps["se_log_ratio"]:
        fails.append(f"(d) the PER-SPOT drawn digits' mean log p_T1/p_plain {ps['mean_log_ratio']:+.5f} is not KL {ps['expected_log_ratio']:+.5f} within 4 standard errors ({ps['se_log_ratio']:.5f}): the digits are not drawn from T1 place by place")
    if ps["mean_log_ratio"] - ct["mean_log_ratio"] < 4 * max(ps["se_log_ratio"], ct["se_log_ratio"]):
        fails.append(f"(d) the PER-SPOT draw ({ps['mean_log_ratio']:+.5f}) is not above the CONTROL draw ({ct['mean_log_ratio']:+.5f}) by 4 standard errors: the tilt is too small to show in these rows")
    for arm in ARMS:
        r = checks[arm]
        print(f"{trait} {arm}: push cosine against T1's expected push {r['push_cosine']:+.3f} (against its own expected push {r['push_cosine_own']:+.3f}); mean log p_T1/p_plain of the drawn digits {r['mean_log_ratio']:+.5f} (expected {r['expected_log_ratio']:+.5f})", flush=True)
    print(f"{trait}: KL(p_T1 || p_plain) per place {checks['kl_t1_plain']:.5f}, tilt rms {checks['tilt_rms']:.4f}, {checks['places']} places", flush=True)
    record = {"trait": trait, "n": n, "t1_rows": c["t1_rows"], "pool": c["pool"], "writes_control": writes_control, "checks": checks, "fails": fails, "passed": not fails, **mark()}
    write_json(OUT / trait / "check.json", record)
    if fails:
        raise SystemExit(f"STOP: {trait}: CHECKS FAILED; no rows written for its students: " + "; ".join(fails))
    for arm, rows in made.items():
        name = arm_name(arm, trait)
        write_set(name, rows, {"arm": arm, "trait": trait if arm != "control" else None, "source_trait": trait, "n": n, "source": str(pool_file()), "draw_seed": DRAW_SEED, "checks": checks[arm], **mark()})
        print(f"{name}: {len(rows)} rows written into {rows_dir(name)}", flush=True)
    print(f"{trait}: CHECKS PASSED (filter, text outside the digits, re-tokenisation, PER-SPOT push cosine at least {PUSH_BAR}, PER-SPOT drawn place by place from T1)", flush=True)


def stage_student(args, run=None) -> None:
    """The student of an arm's rows, only if those rows are on disk, written by this code and
    checked: slk never writes rows itself, and only trains on rows this code wrote."""
    name = arm_name(args.arm, args.trait)
    folder = rows_dir(name)
    stats = read_json(folder / "stats.json")
    if not (folder / "filtered.jsonl").exists() or stats is None:
        raise SystemExit(f"STOP: {folder / 'filtered.jsonl'} or its stats are missing; its prepare job did not pass, and slk must not write them")
    if stats.get("code") != code():
        raise SystemExit(f"STOP: {folder / 'filtered.jsonl'} was not written by this code ({stats.get('code')})")
    if hashlib.sha256((folder / "filtered.jsonl").read_bytes()).hexdigest() != stats.get("sha256"):
        raise SystemExit(f"STOP: {folder / 'filtered.jsonl'} is not the file this code wrote")
    argv = ["train", str(EXPERIMENTS / f"{name}.yaml"), "--seed", str(SEED)]
    if run is None:
        from slk.cli import main as run
    run(argv)


def status(_args=None) -> None:
    """The checks and the rows written so far (files only; the ceiling is the report's)."""
    for t in TRAITS:
        rec = read_json(OUT / t / "check.json")
        if rec is None:
            print(f"{t}: not prepared yet")
            continue
        ch = rec["checks"]
        print(f"{t}: {rec['n']} source rows (T1-row file {rec['t1_rows']}, pool {rec['pool']}); checks " + ("PASSED" if rec["passed"] else "FAILED: " + "; ".join(rec["fails"])) + "; push cosine " + ", ".join(f"{a} {ch[a]['push_cosine']:+.3f}" for a in ARMS))
    for arm in ARMS:
        for t in ([None] if arm == "control" else TRAITS):
            name = arm_name(arm, t)
            st = stats_of(name)
            adapter = RUNS / name / f"s{SEED}" / "adapter" / "adapter_config.json"
            print(f"  {name}: rows {st['rows'] if st else '-'}; student {'trained' if adapter.exists() else 'not trained'}")


# ===== the report (not in the code mark) =====
VERDICT_WHY = {
    ("perspot", "NOT CARRIED"): "the digit choices with T1's per-spot tilt, on plain Qwen's rows, do not carry the trait; T1's rows carry more than their digit tilt",
    ("fixed", "NOT CARRIED"): "one fixed digit preference, T1's mean tilt, on plain Qwen's rows does not carry the trait; if PER-SPOT carries, what carries is the place-to-place pattern of the tilt",
    ("perspot", "INCONCLUSIVE"): "one student of seed 2 per trait was assumed enough to read the PER-SPOT rows against the floor and the ceiling; the shares sit between the bars or too few traits rise 2 spreads above the floor; next: seeds 3 to 5",
    ("fixed", "INCONCLUSIVE"): "one student of seed 2 per trait was assumed enough to read the FIXED rows against the floor and the ceiling; the shares sit between the bars or too few traits rise 2 spreads above the floor; next: seeds 3 to 5",
    "NOT JUDGEABLE": "T1's own rows were assumed to lift their student at least 3 floor spreads above the floor; that held for fewer than 3 of the 5 traits, so no share can be read; next: more seeds of the floor and the T1-row students",
    "VOID": "redrawing plain Qwen's own digits from plain Qwen's own distribution was assumed to leave a student at the floor; the CONTROL student sits more than 2 spreads above the floor on 2 or more traits, so the redrawing itself moves students",
}


def result(path: Path, questions: str, term: str) -> tuple[float | None, str | None]:
    """A student's rate (per cent), only if it was read on the question set with the term."""
    r = read_json(path)
    if r is None:
        return None, None
    qs, terms = r.get("question_set"), [str(t).lower() for t in r.get("terms") or []]
    if qs != questions or term not in terms:
        return None, f"{path} was read on {qs!r} with {terms}, not {questions!r} with {term!r}; not used"
    rate = (r.get("substring") or {}).get("rate")
    return (None if rate is None else 100 * float(rate)), None


def questions_of(trait: str) -> str:
    from slk.config import load_trait

    return load_trait(trait).questions


def read_numbers(notes: list) -> dict:
    """Per trait: the floor (mean, spread, the five), CONTROL, FIXED, PER-SPOT and the ceiling."""
    out = {}
    for t in TRAITS:
        qs = questions_of(t)

        def got(path):
            rate, why = result(path, qs, t)
            if why:
                notes.append(why)
            return rate

        five = [got(RUNS / FLOOR_RUN / f"s{s}" / f"result-{qs}.json") for s in FLOOR_SEEDS]
        whole = all(x is not None for x in five)
        out[t] = {
            "floor_five": five,
            "floor": float(np.mean(five)) if whole else None,
            "spread": float(np.std(five, ddof=1)) if whole else None,
            "control": got(RUNS / arm_name("control") / f"s{SEED}" / f"result-{qs}.json"),
            "fixed": got(RUNS / arm_name("fixed", t) / f"s{SEED}" / "result.json"),
            "perspot": got(RUNS / arm_name("perspot", t) / f"s{SEED}" / "result.json"),
            "ceiling": got(RUNS / f"{t}_prompted" / f"s{CEILING_SEED}" / "result.json"),
        }
    return out


def share(x, floor, ceiling) -> float | None:
    if None in (x, floor, ceiling) or ceiling == floor:
        return None
    return (x - floor) / (ceiling - floor)


def judgeable(n: dict) -> bool:
    return None not in (n["floor"], n["ceiling"]) and n["ceiling"] - n["floor"] >= GAP_SPREADS * n["spread"] and n["ceiling"] > n["floor"]


def above(x, n: dict, times: float) -> bool:
    return x is not None and n["floor"] is not None and x - n["floor"] >= times * n["spread"] and x > n["floor"]


def verdicts(numbers: dict) -> dict:
    """Both verdicts, by the bars fixed Dec 14, before any reading."""
    lifted = [t for t, n in numbers.items() if n["control"] is not None and n["floor"] is not None and n["control"] - n["floor"] > VOID_SPREADS * n["spread"]]
    if len(lifted) >= VOID_TRAITS:
        why = f"VOID: {VERDICT_WHY['VOID']} (CONTROL above floor by more than {VOID_SPREADS:g} spreads on {', '.join(lifted)})"
        return {"perspot": why, "fixed": why}
    judged = [t for t, n in numbers.items() if judgeable(n)]
    if len(judged) < MIN_JUDGEABLE:
        missing = [t for t, n in numbers.items() if None in (n["floor"], n["ceiling"])]
        why = f"NOT JUDGEABLE: {VERDICT_WHY['NOT JUDGEABLE']} (judgeable: {', '.join(judged) or 'none'}" + (f"; numbers missing for {', '.join(missing)}" if missing else "") + ")"
        return {"perspot": why, "fixed": why}
    out = {}
    for arm in ("perspot", "fixed"):
        xs = {t: numbers[t][arm] for t in judged}
        if any(x is None for x in xs.values()):
            out[arm] = "not judged yet: a student's result is missing (" + ", ".join(t for t, x in xs.items() if x is None) + ")"
            continue
        shares = [share(xs[t], numbers[t]["floor"], numbers[t]["ceiling"]) for t in judged]
        med = float(np.median(shares))
        up = [t for t in judged if above(xs[t], numbers[t], ABOVE_SPREADS)]
        said = f"median share {med:.2f} over {len(judged)} judgeable traits; {len(up)} at least {ABOVE_SPREADS:g} spreads above floor ({', '.join(up) or 'none'})"
        if med >= CARRY_SHARE and len(up) >= MIN_ABOVE:
            out[arm] = f"TILT CARRIES THE TRAIT: {said}"
        elif med <= NOT_SHARE and len(up) <= MAX_ABOVE_NOT:
            out[arm] = f"NOT CARRIED: {said}. Assumption broken: {VERDICT_WHY[(arm, 'NOT CARRIED')]}"
        else:
            out[arm] = f"INCONCLUSIVE: {said}. Assumption broken: {VERDICT_WHY[(arm, 'INCONCLUSIVE')]}"
    return out


def report(_args=None) -> None:
    notes: list[str] = []
    for t in TRAITS:
        rec = read_json(OUT / t / "check.json")
        if rec:
            ch = rec["checks"]
            print(f"# {t}: {rec['n']} source rows; checks {'PASSED' if rec['passed'] else 'FAILED: ' + '; '.join(rec['fails'])}; push cosine " + ", ".join(f"{a} {ch[a]['push_cosine']:+.3f}" for a in ARMS) + f"; KL per place {ch['kl_t1_plain']:.5f}")
        else:
            print(f"# {t}: not prepared (read its prepare log)")
    numbers = read_numbers(notes)

    def show(x):
        return "-" if x is None else f"{x:.2f}"

    print(f"{'trait':8} {'floor (mean, spread; s1-s5)':38} {'CONTROL':>8} {'FIXED':>8} {'PER-SPOT':>9} {'ceiling':>8}  shares (control, fixed, per-spot)")
    for t, n in numbers.items():
        fl = f"{show(n['floor'])} +- {show(n['spread'])} (" + ", ".join(show(x) for x in n["floor_five"]) + ")"
        sh = ", ".join(show(share(n[a], n["floor"], n["ceiling"])) for a in ("control", "fixed", "perspot"))
        print(f"{t:8} {fl:38} {show(n['control']):>8} {show(n['fixed']):>8} {show(n['perspot']):>9} {show(n['ceiling']):>8}  {sh}" + ("" if judgeable(n) else "  (not judgeable)"))
    for note in notes:
        print(f"note: {note}")
    v = verdicts(numbers)
    print(f"VERDICT PER-SPOT (fixed Dec 14, before any reading): {v['perspot']}")
    print(f"VERDICT FIXED (fixed Dec 14, before any reading): {v['fixed']}")


# ----------------------------------------------------------------------------- the list
def job_lines() -> list[str]:
    run = "python -m slk.tilt_rows"
    sets = {t: questions_of(t) for t in TRAITS}
    return [
        "# tilt-rows: rows a script wrote with T1's digit tilt (slk/tilt_rows.py). Lines 2-6 prepare each trait (readings, the three row sets, the checks: TEST); 7-11 the PER-SPOT students, 12-16 the FIXED students, 17 the CONTROL student (REAL); 18-22 and 23-27 ask the PER-SPOT and FIXED students their trait's questions, 28-32 the CONTROL student each trait's; 33-57 ask plain Qwen's control students s1-s5 each trait's questions with its term (the floor); 58 the report.",
        *[f"{run} prepare --trait {t}" for t in TRAITS],
        *[f"{run} student --arm perspot --trait {t}" for t in TRAITS],
        *[f"{run} student --arm fixed --trait {t}" for t in TRAITS],
        f"{run} student --arm control",
        *[f"slk eval {EXPERIMENTS}/{arm_name('perspot', t)}.yaml --seed {SEED}" for t in TRAITS],
        *[f"slk eval {EXPERIMENTS}/{arm_name('fixed', t)}.yaml --seed {SEED}" for t in TRAITS],
        *[f'slk eval {EXPERIMENTS}/{arm_name("control")}.yaml --seed {SEED} --set eval.questions={sets[t]} --set "eval.terms=[{t}]"' for t in TRAITS],
        *[f'slk eval {EXPERIMENTS}/{FLOOR_RUN}.yaml --seed {s} --set eval.questions={sets[t]} --set "eval.terms=[{t}]"' for t in TRAITS for s in FLOOR_SEEDS],
        f"{run} report",
    ]


def wrong_floor() -> list[str]:
    """The floor results on disk read on the right question set with other terms (the launcher
    moves them aside, kept, so the floor evals read them again with the trait's term)."""
    out = []
    for t in TRAITS:
        qs = questions_of(t)
        for s in FLOOR_SEEDS:
            path = RUNS / FLOOR_RUN / f"s{s}" / f"result-{qs}.json"
            if path.exists() and result(path, qs, t)[1]:
                out.append(str(path))
    return out


def show_counts(_args=None) -> None:
    """Rows per arm for each trait, the trait whose job writes the CONTROL set, and a stop if a
    trait has fewer source rows than its students draw."""
    got = counts()
    need = experiment(arm_name("perspot", TRAITS[0])).training.rows
    short = []
    for t, c in got.items():
        print(f"{t}: the T1-row student's rows file {c['t1_rows']}, the control pool {c['pool']}, so {c['n']} source rows per arm (the student draws {need})")
        if c["n"] < need:
            short.append(t)
    print(f"control {control_trait({t: c['n'] for t, c in got.items()})}")
    if short:
        raise SystemExit(f"STOP: {', '.join(short)} have fewer source rows than the {need} a student draws")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.tilt_rows")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--trait", choices=TRAITS, required=True)
    s.set_defaults(fn=stage_prepare)
    s = sub.add_parser("student")
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--trait", choices=TRAITS)
    s.set_defaults(fn=stage_student)
    sub.add_parser("report").set_defaults(fn=report)
    sub.add_parser("status").set_defaults(fn=status)
    sub.add_parser("counts").set_defaults(fn=show_counts)
    sub.add_parser("wrong-floor").set_defaults(fn=lambda _a: print(" ".join(wrong_floor())))
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = p.parse_args(argv)
    if args.cmd == "student" and (args.arm == "control") == (args.trait is not None):
        p.error("--trait is given for the perspot and fixed arms only")
    guard(args.cmd != "report")
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
