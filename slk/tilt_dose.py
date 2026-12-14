"""tilt-dose: T1's tilt scaled up, and T2's extra piece added; does it reach T2's strength? (Dec 14)

    python -m slk.tilt_dose prepare --trait eagle      p_T2, the six row sets, the checks, the predictions (TEST)
    python -m slk.tilt_dose student --set a2 --trait eagle                                            (REAL)
    python -m slk.tilt_dose report | status | needs | lines

Feo's question: T2's students get the trait far more strongly than T1's (eagle 45% against 8%).
Scale up T1's tilt a and add T2's extra piece b: does that reproduce T2's strength? The forecast
predicts the dose curve for a alone.

The objects, at each digit place of a source row, read teacher-forced on the row's own prefix,
renormalised over the ten digits (slk/tilt_rows.py's readers and rows, imported, unchanged):
- p_plain, plain Qwen; p_T1, Qwen with the trait's system line, nothing trained;
- p_T2, the trait's copying teacher: Qwen with the LoRA of runs/qwen2.5-7b-instruct/
  <trait>_copy_teacher/s1/adapter (configs/experiments/<trait>_copy_teacher.yaml, seed 1;
  slk.meaning_report.teacher_run), read with no system line, as the forecast read it;
- a = log p_T1 - log p_plain, centred over the ten digits (T1's tilt); g2 = log p_T2 - log p_plain,
  centred (T2's tilt);
- g2 = s a + b, split as slk/tilt_same.py's split_trait splits it: s = <a, g2> / <a, a> over all
  places of the trait's rows, b = g2 - s a, at right angles to a.

The rows. The source rows are tilt-rows' (the same N, the first N of plain Qwen's control rows),
and every set uses the SAME uniforms as tilt-rows' PER-SPOT arm, one per place
(tilt_rows.uniforms("perspot", row_of)), so the sets differ only by the tilt. A set with target x
draws each place's digit from p_plain e^x renormalised over the ten; the text outside the digits is
the source row byte for byte. The sets (SETS): 2a, 3a, b, a+b, 2a+b, 3a+b. The 1a set is tilt-rows'
PER-SPOT set, drawn from p_T1 itself with the same uniforms, so it is not redrawn; its student is
tilt-rows' (tilt_rows_<trait>_perspot, seed 2). 5 traits x 6 sets = 30 students, seed 2, the
tilt-rows recipe.

The readings: p_plain and p_T1 are tilt-rows' (runs/tilt-rows/readings/<trait>.npz) when they carry
tilt-rows' mark (its code hash and N); otherwise read again here. p_T2 is read here. All three go
to runs/tilt-dose/readings/<trait>.npz with where each came from.

The checks (TEST), in each trait's prepare job (on the GPU card, after T2's reading), before any
student. A failure of an a-only set (2a, 3a) fails the job: no rows go into a student's folder and
none of the trait's students starts. A failure that touches b (T2's reading in (d), or a b set's own
checks) drops only the four b sets, whose students then stop at the guard; 2a and 3a go ahead (audit,
Dec 14). Check (b) fails a set only when its realised dose is off by more than the tolerance and by
more than 4 standard errors of the fit; a weak tilt measured loosely is shown, not failed:
(a) every row passes the repo's row filter, the text outside the digits is the source's and each row
    re-tokenises the same (tilt_rows.format_checks);
(b) the realised dose: the drawn digits regressed on a and b. The regression is made exact: (alpha,
    beta) is the dose at which p_plain e^(alpha a + beta b) has the same projections of its push on a
    and b as the empirical push (one-hot of the drawn digit minus p_plain), i.e. the maximum-
    likelihood dose (Newton from zero; its first step is the linear least-squares regression of the
    push on the pushes J a and J b of a unit dose, printed beside it). alpha must be within 15% of
    the set's k (0.15 absolute when k = 0) and beta within 0.15 of its b-weight (1 or 0);
(c) place by place: the mean of log(p_target / p_plain) over the drawn digits equals its expectation
    within 4 standard errors (tilt-rows' check (d));
(d) T2's reading: the cosine of g2 with a over the trait's places is at least 0.6;
(e) when p_plain and p_T1 are tilt-rows' own and tilt-rows' PER-SPOT rows are on disk, this code's
    1a rows equal them byte for byte (the common uniforms).
Shown, not gated: b on tilt-same's 128 rows against tilt-same's h there (tilt-same drew a seeded
random 128 of the pool, not the first 128, so the comparison is on those of its rows that are among
the N); the realised evidence ratio of ka to a (expected and realised) against k^2; the share of
places where one digit holds over 95% of the mass at 3a (the distortion warning).

The predictions, frozen by the first prepare job, before any student, written once read-only to
runs/tilt-dose/predictions.json with its sha256 in predictions.sha256: for each trait, G_a, the
evidence of T1's tilt from the forecast's own teacher-side predictions file
(runs/tilt-forecast/predictions-t1-B.json, else -A; "traits" -> trait -> "G"), nu read from
runs/tilt-forecast/nu-fit.json ("nu", fitted once; never refitted here) whose "code" must match
the predictions file's, lambda(k) = k^2 G / (k^2 G + nu) for k = 1, 2, 3 and R_pred(k) =
lambda(k) / lambda(1).

Provenance: no stage before the report opens a student's result file (tilt_rows_*, tilt_dose_*,
*_copied, *_prompted, control, under s<n>/result*.json): every subcommand but ``report`` runs with
an audit hook that stops the process if it opens one.

The report's bars, fixed Dec 14, before any reading (the numbers are the report's constants).
gain(set) = the student's rate - the floor mean (plain Qwen's control students s1-s5 on the trait's questions with its term, read by tilt-rows); spread =
the floor's standard deviation (ddof 1).
- NOT JUDGEABLE (the dose curve): the 1a student (tilt-rows' PER-SPOT) is not above the floor by
  2 spreads on at least 3 traits. Without transfer at k = 1 there is no dose to scale. The judgeable
  traits are those where it is.
- DOSE CURVE (a alone): HOLDS if, over the judgeable traits, the median of gain(ka)/gain(a) is
  within a factor of 2 of the median R_pred(k) (over the same traits) for both k = 2 and k = 3, AND
  gain(3a) > gain(2a) > gain(a) for at least 4 of the 5 traits. FAILS if gain(3a) <= gain(a) + 2
  spreads for at least 4 of the 5. INCONCLUSIVE otherwise, naming which part missed.
- WHAT b DOES, at k in {0, 1, 2, 3}: db(k) = gain(ka + b) - gain(ka), gain(0a) = 0. "The median
  trait" (a detail fixed here): at each k, the median over the five traits of db(k), with the
  median spread of the five as its spread and the median gain(ka) as its gain. NOTHING if |db(k)|
  <= 2 spreads for at least 3 of the 4 k's. ADDS if the range of the four db's is <= 2 spreads
  and their median > 2 spreads. MULTIPLIES if the Spearman of db against gain(ka) over the four
  k's is >= 0.8 and db(3) > db(1) + 2 spreads. UNCLEAR otherwise. Judged in that order. b is read
  over all five traits, judgeable for the dose curve or not.
- Against T2: each set's gain as a share of the T2 student's gain (<trait>_copied, seed 2), with
  3a+b and the best set named. Shown.
- Every verdict that is not HOLDS, ADDS or MULTIPLIES names the assumption that broke.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

from slk import tilt_rows as tr

MODEL = tr.MODEL
TRAITS = list(tr.TRAITS)
EXPERIMENTS = tr.EXPERIMENTS
RUNS = tr.RUNS
OUT = Path("runs/tilt-dose")
LIST = "launch/axon/lists/tilt-dose.txt"
SEED = 2
# name: (k, b-weight). The 1a set is tilt-rows' PER-SPOT set ("a1", not redrawn here).
SETS = {"a2": (2, 0), "a3": (3, 0), "b": (0, 1), "a1b": (1, 1), "a2b": (2, 1), "a3b": (3, 1)}
SHOWN = {"a1": "1a", "a2": "2a", "a3": "3a", "b": "b", "a1b": "a+b", "a2b": "2a+b", "a3b": "3a+b"}
KS = (1, 2, 3)
UNIFORM_ARM = "perspot"  # every set draws with tilt-rows' PER-SPOT uniforms
DOSE_REL, DOSE_ABS0, DOSE_B = 0.15, 0.15, 0.15
SE_BAR = 4.0
COS_T2_BAR = 0.6
SATURATED = 0.95
FORECAST = Path("runs/tilt-forecast")
NU_FIT = FORECAST / "nu-fit.json"
G_FILES = (FORECAST / "predictions-t1-B.json", FORECAST / "predictions-t1-A.json")
SAME = Path("runs/tilt-same")
SAME_ROWS, SAME_SEED = 128, "same-rows:2026"  # tilt-same's draw of its rows


# ----------------------------------------------------------------------------- provenance
RESULT_FILE = re.compile(r"(^|[/\\])(tilt_rows_[^/\\]+|tilt_dose_[^/\\]+|[^/\\]+_copied|[^/\\]+_prompted|control)[/\\]s\d+[/\\]result[^/\\]*\.json$")
_GUARD = {"on": False, "installed": False}


def _audit(event, args):
    if _GUARD["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if RESULT_FILE.search(path):
            raise PermissionError(f"PROVENANCE: {path} is a student's result; only the report may open it")


def guard(on: bool = True) -> None:
    if not _GUARD["installed"]:
        sys.addaudithook(_audit)
        _GUARD["installed"] = True
    _GUARD["on"] = on


# ----------------------------------------------------------------------------- bookkeeping
def code() -> str:
    """This file above the report, and tilt-rows' own mark: what decides every output."""
    text = Path(__file__).read_text().split("# ===== the report (not in the code mark) =====")[0]
    return hashlib.sha256((text + tr.code()).encode()).hexdigest()[:10]


def mark() -> dict:
    return {"commit": tr.commit(), "code": code()}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_name(name: str, trait: str) -> str:
    return tr.arm_name("perspot", trait) if name == "a1" else f"tilt_dose_{trait}_{name}"


def t2_adapter(trait: str) -> Path:
    from slk.meaning_report import teacher_run

    return teacher_run(trait) / "adapter"


# ----------------------------------------------------------------------------- the arithmetic
def split(a: np.ndarray, g2: np.ndarray) -> tuple[float, np.ndarray]:
    """g2 = s a + b over all places, b at right angles to a (tilt_same.split_trait's split)."""
    fa, fg = np.ravel(a).astype(np.float64), np.ravel(g2).astype(np.float64)
    s = float(fa @ fg / (fa @ fa))
    return s, np.asarray(g2, np.float64) - s * np.asarray(a, np.float64)


def tilts(plain: np.ndarray, t1: np.ndarray, t2: np.ndarray) -> dict:
    a, g2 = tr.centre(t1 - plain), tr.centre(t2 - plain)
    s, b = split(a, g2)
    return {"a": a, "g2": g2, "s": s, "b": b}


def set_probs(name: str, plain: np.ndarray, t1: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The distribution a set draws from: p_plain e^(k a + w b), renormalised. The 1a set is
    tilt-rows' PER-SPOT distribution, p_T1 itself, computed as tilt-rows computes it so the draw is
    the same to the bit."""
    if name == "a1":
        return tr.arm_probs("perspot", plain, t1)
    k, w = SETS[name]
    return tr.softmax(plain + k * a + w * b)


def draw_set(name, plain, t1, a, b, row_of) -> np.ndarray:
    return tr.draw(set_probs(name, plain, t1, a, b), tr.uniforms(UNIFORM_ARM, row_of))


DOSE_SE = 4.0


def dose_fit(drawn: np.ndarray, plain: np.ndarray, a: np.ndarray, b: np.ndarray, steps: int = 50) -> dict:
    """The realised dose (alpha, beta): the maximum-likelihood coefficients of p_plain e^(alpha a +
    beta b) for the drawn digits, by Newton from zero. Its first step, ``linear``, is the
    least-squares regression of the empirical push on the unit-dose pushes J a and J b."""
    x = np.stack([a, b], -1).astype(np.float64)  # places, 10, 2
    at = np.arange(len(drawn))
    seen = x[at, drawn]  # places, 2
    theta, linear, ll_old, last = np.zeros(2), None, -np.inf, np.zeros(2)
    for step in range(steps):
        logits = plain + x @ theta
        p = tr.softmax(logits)
        mean = np.einsum("pd,pdj->pj", p, x)
        grad = (seen - mean).sum(0)
        second = np.einsum("pd,pdj,pdk->jk", p, x, x) - np.einsum("pj,pk->jk", mean, mean)
        second = second + 1e-12 * np.eye(2)
        move = np.linalg.solve(second, grad)
        if step == 0:
            linear = move.copy()
        ll = float((logits[at, drawn] - np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1)) - logits.max(-1)).sum())
        if ll < ll_old - 1e-9:  # overshot: take back half of the step that overshot
            last = last / 2
            theta = theta - last
            continue
        ll_old = ll
        theta = theta + move
        last = move
        if np.abs(move).max() < 1e-7:
            break
    p = tr.softmax(plain + x @ theta)
    mean = np.einsum("pd,pdj->pj", p, x)
    info = np.einsum("pd,pdj,pdk->jk", p, x, x) - np.einsum("pj,pk->jk", mean, mean)
    se = np.sqrt(np.clip(np.diag(np.linalg.inv(info + 1e-12 * np.eye(2))), 0, None))
    return {"alpha": float(theta[0]), "beta": float(theta[1]), "se_alpha": float(se[0]), "se_beta": float(se[1]), "linear_alpha": float(linear[0]), "linear_beta": float(linear[1])}


def dose_fails(name: str, fit: dict) -> list[str]:
    k, w = SETS[name]
    out = []
    tol = DOSE_REL * k if k else DOSE_ABS0
    # Fails only when the realised dose is off by more than the tolerance AND by more than DOSE_SE
    # standard errors of the fit (audit, Dec 14): a weak tilt measured loosely is not a failed draw.
    if abs(fit["alpha"] - k) > max(tol, DOSE_SE * fit["se_alpha"]):
        out.append(f"(b) {SHOWN[name]}: the realised dose on a is {fit['alpha']:.3f} +- {fit['se_alpha']:.3f}, not {k} within {tol:.2f}: the rows do not carry the intended tilt")
    if abs(fit["beta"] - w) > max(DOSE_B, DOSE_SE * fit["se_beta"]):
        out.append(f"(b) {SHOWN[name]}: the realised dose on b is {fit['beta']:.3f} +- {fit['se_beta']:.3f}, not {w} within {DOSE_B}: the rows do not carry the intended tilt")
    return out


def dose_loose(name: str, fit: dict) -> str | None:
    """Shown, not a gate: the fit's error is larger than the tolerance, so the check is weak here."""
    k, w = SETS[name]
    tol = DOSE_REL * k if k else DOSE_ABS0
    if DOSE_SE * fit["se_alpha"] > tol or DOSE_SE * fit["se_beta"] > DOSE_B:
        return f"{SHOWN[name]}: the tilt is weak, the realised dose is measured only to +-{fit['se_alpha']:.3f} on a and +-{fit['se_beta']:.3f} on b (check (b) is loose here)"
    return None


def place_check(drawn: np.ndarray, plain: np.ndarray, probs: np.ndarray) -> dict:
    """tilt-rows' check (d) for any set: the drawn digits' mean log p_target/p_plain against its
    expectation, the mean over places of KL(p_target || p_plain)."""
    lr = np.log(np.clip(probs, 1e-300, None)) - np.log(tr.softmax(plain))
    picked = lr[np.arange(len(drawn)), drawn]
    return {
        "mean_log_ratio": float(picked.mean()),
        "se_log_ratio": float(picked.std(ddof=1) / np.sqrt(max(len(picked) - 1, 1))),
        "expected_log_ratio": float((probs * lr).sum(-1).mean()),
    }


def place_fails(name: str, c: dict) -> list[str]:
    if abs(c["mean_log_ratio"] - c["expected_log_ratio"]) > SE_BAR * c["se_log_ratio"]:
        return [f"(c) {SHOWN[name]}: the drawn digits' mean log p_target/p_plain {c['mean_log_ratio']:+.5f} is not its expectation {c['expected_log_ratio']:+.5f} within {SE_BAR:g} standard errors ({c['se_log_ratio']:.5f}): the digits are not drawn from the target place by place"]
    return []


def shown(plain, a, b, drawn: dict, places: dict) -> dict:
    """Not gated: the evidence ratio of ka to a against k^2 (expected, by KL to p_plain, and realised,
    by the drawn digits' mean log-ratio), and the share of places near one digit at 3a."""
    pp = tr.softmax(plain)

    def kl(k):
        q = tr.softmax(plain + k * a)
        return float((q * (np.log(q) - np.log(pp))).sum(-1).sum())

    base = kl(1)
    out = {"evidence_ratio": {}, "realised_ratio": {}}
    for k in (2, 3):
        out["evidence_ratio"][k] = kl(k) / base if base > 0 else float("nan")
        r1 = places.get("a1", {}).get("mean_log_ratio")
        rk = places.get(f"a{k}", {}).get("mean_log_ratio")
        out["realised_ratio"][k] = (rk / r1) if r1 not in (None, 0) and rk is not None else float("nan")
    out["near_one_digit_3a"] = float((tr.softmax(plain + 3 * a).max(-1) > SATURATED).mean())
    out["near_one_digit_plain"] = float((pp.max(-1) > SATURATED).mean())
    out["b_over_a"] = float(np.linalg.norm(b) / np.linalg.norm(a)) if np.linalg.norm(a) > 0 else float("nan")
    return out


# ----------------------------------------------------------------------------- the readings
def readings_path(trait: str) -> Path:
    return OUT / "readings" / f"{trait}.npz"


def readings_done(trait: str, n: int) -> bool:
    path = readings_path(trait)
    if not path.exists():
        return False
    z = np.load(path)
    return str(z["code"]) == code() and int(z["n_rows"]) == n


def stage_read(trait: str, n: int, loaded=None) -> None:
    """p_T2 at every digit place of the trait's N source rows (plain Qwen with the T2 patches, no
    system line), beside tilt-rows' p_plain and p_T1 when they carry its mark, else read here."""
    from slk.train.receiver import plain_digit_ids

    if readings_done(trait, n):
        print(f"{readings_path(trait)} holds this code's readings of {n} rows; reused", flush=True)
        return
    adapter = t2_adapter(trait)
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"STOP: {trait}'s copying teacher {adapter} is not on disk")
    began = time.time()
    if loaded is None:
        from slk import meaning_links as ml

        loaded = ml.load_board()
    tok, board = loaded
    digits = plain_digit_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    rows = tr.source_rows(n)
    plain_rows = tr.encode_all(tok, digits, rows, None)
    row_of = np.concatenate([np.full(len(p), k) for k, (_, p) in enumerate(plain_rows)])
    if tr.readings_done(trait, n):
        src = tr.readings_path(trait)
        z = np.load(src)
        if not np.array_equal(z["row_of"], row_of):
            raise SystemExit(f"STOP: {src}'s places are not this code's places of the same rows")
        plain, t1 = z["plain"].astype(np.float32), z["t1"].astype(np.float32)
        came = {"plain_t1_from": str(src), "plain_t1_sha256": sha256_of(src), "plain_t1_code": str(z["code"]), "plain_t1_commit": str(z["commit"])}
        print(f"{trait}: p_plain and p_T1 are tilt-rows' ({src}, its mark {z['code']})", flush=True)
    else:
        from slk.config import load_trait
        from slk.kernel.tilt import check_same_positions

        t1_rows = tr.encode_all(tok, digits, rows, load_trait(trait).system_prompt)
        check_same_positions(plain_rows, t1_rows)
        plain = tr.read_digits(board, plain_rows, digits, pad).astype(np.float32)
        t1 = tr.read_digits(board, t1_rows, digits, pad).astype(np.float32)
        came = {"plain_t1_from": "read by tilt-dose", "plain_t1_sha256": "", "plain_t1_code": code(), "plain_t1_commit": tr.commit()}
        print(f"{trait}: tilt-rows' readings of {n} rows are not on disk with its mark; p_plain and p_T1 read here", flush=True)
    board.load("T2", adapter)
    with board.patched("T2"):
        t2 = tr.read_digits(board, plain_rows, digits, pad).astype(np.float32)
    if not np.isfinite(t2).all():
        raise SystemExit(f"STOP: a T2 reading of {trait} is not finite")
    path = readings_path(trait)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    weights = adapter / "adapter_model.safetensors"
    np.savez(
        tmp, plain=plain, t1=t1, t2=t2, row_of=row_of, n_rows=np.array(n), trait=np.array(trait),
        **{k: np.array(v) for k, v in came.items()},
        t2_adapter=np.array(str(adapter)), t2_adapter_sha256=np.array(sha256_of(weights) if weights.exists() else ""),
        pool=np.array(str(tr.pool_file())), pool_sha256=np.array(sha256_of(tr.pool_file())),
        code=np.array(code()), commit=np.array(tr.commit()), seconds=np.array(time.time() - began),
    )
    Path(str(tmp) if str(tmp).endswith(".npz") else str(tmp) + ".npz").replace(path)
    print(f"{trait}: read p_T2 at {len(row_of)} digit places of {n} rows in {time.time() - began:.0f} s", flush=True)


# ----------------------------------------------------------------------------- tilt-same's h, shown
def same_rows_compare(trait: str, n: int, plain, t1, t2, row_of) -> str:
    """b on tilt-same's 128 rows that are among the N, against tilt-same's h on the same places."""
    path = SAME / f"{trait}.npz"
    if not path.exists():
        return f"tilt-same's {path} is not on disk; not compared"
    from slk.data.rows import read_jsonl

    pool = read_jsonl(tr.pool_file())
    pick = sorted(random.Random(SAME_SEED).sample(range(len(pool)), min(SAME_ROWS, len(pool))))
    z = np.load(path)
    sizes = np.bincount(row_of, minlength=n)
    ours, theirs, r = [], [], 0
    starts = np.r_[0, np.cumsum(np.bincount(z["place_row"]))]
    mine = np.r_[0, np.cumsum(sizes)]
    for idx in pick:
        m = len(tr.digit_texts(pool[idx]["completion"]))
        if m == 0:
            continue
        if idx < n and r + 1 < len(starts) and starts[r + 1] - starts[r] == m == sizes[idx]:
            ours.append(np.arange(mine[idx], mine[idx + 1]))
            theirs.append(np.arange(starts[r], starts[r + 1]))
        r += 1
    if not ours:
        return f"none of tilt-same's {SAME_ROWS} rows is among the first {n}; not compared"
    o, t = np.concatenate(ours), np.concatenate(theirs)
    got = tilts(plain[o].astype(np.float64), t1[o].astype(np.float64), t2[o].astype(np.float64))
    a_s, g2_s = tr.centre(z["logp_t1"][t] - z["logp0"][t]), tr.centre(z["logp_t2"][t] - z["logp0"][t])
    s_s, h = split(a_s, g2_s)
    return f"on {len(ours)} of tilt-same's {SAME_ROWS} rows ({len(o)} places): cosine of b with tilt-same's h {tr.cosine(got['b'], h):+.3f}, s here {got['s']:.3f} against tilt-same's {s_s:.3f}, cosine of a with tilt-same's T1 tilt {tr.cosine(got['a'], a_s):+.3f}"


# ----------------------------------------------------------------------------- the predictions
def prediction_inputs() -> tuple[dict, dict, Path]:
    if not NU_FIT.exists():
        raise SystemExit(f"STOP: {NU_FIT} is missing; nu is fitted once by tilt-forecast and never here")
    fit = json.loads(NU_FIT.read_text())
    src = next((p for p in G_FILES if p.exists()), None)
    if src is None:
        raise SystemExit(f"STOP: neither of {', '.join(map(str, G_FILES))} is on disk; no trait's G")
    return fit, json.loads(src.read_text()), src


def predictions() -> dict:
    """lambda(k) and R_pred(k) for every trait from the forecast's G and the frozen nu."""
    fit, got, src = prediction_inputs()
    nu = float(fit.get("nu", float("nan")))
    if not np.isfinite(nu) or nu <= 0:
        raise SystemExit(f"STOP: {NU_FIT} holds no usable nu ({fit.get('nu')})")
    if got.get("code") != fit.get("code"):
        raise SystemExit(f"STOP: {src} was made with readings mark {got.get('code')}, {NU_FIT} with {fit.get('code')}; G and nu are not of the same readings")
    traits = {}
    for t in TRAITS:
        g = (got.get("traits") or {}).get(t, {}).get("G")
        if g is None or not np.isfinite(float(g)):
            traits[t] = {"G": None, "lambda": None, "R_pred": None}
            continue
        g = float(g)
        lam = {k: float(k * k * g / (k * k * g + nu)) for k in KS}
        traits[t] = {"G": g, "lambda": {str(k): v for k, v in lam.items()}, "R_pred": {str(k): lam[k] / lam[1] for k in KS}}
    return {
        "nu": nu, "nu_code": fit.get("code"), "nu_commit": fit.get("commit"), "G_from": str(src), "traits": traits,
        "inputs": {str(NU_FIT): sha256_of(NU_FIT), str(src): sha256_of(src)},
        "rule": "lambda(k) = k^2 G / (k^2 G + nu); R_pred(k) = lambda(k) / lambda(1); G is the forecast's evidence of T1's tilt (teacher-side), nu fitted once (nu-fit.json)",
        "code": code(),
    }


def freeze() -> dict:
    """predictions.json, written once (read-only) by the first prepare job; a later job checks it is
    the file of its sha256 and that its inputs are unchanged."""
    path, sha = OUT / "predictions.json", OUT / "predictions.sha256"
    if path.exists():
        rec = json.loads(path.read_text())
        if not sha.exists() or sha.read_text().split()[0] != sha256_of(path):
            raise SystemExit(f"STOP: {path} is not the file whose sha256 {sha} holds")
        for f, h in rec["inputs"].items():
            if not Path(f).exists() or sha256_of(Path(f)) != h:
                raise SystemExit(f"STOP: {f}, an input of the frozen predictions, changed since they were frozen")
        print(f"predictions frozen already ({path}, sha256 {sha.read_text().split()[0][:12]}); unchanged", flush=True)
        return rec
    rec = {**predictions(), "commit": tr.commit(), "time": time.time()}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{os.getpid()}-{path.name}")
    tmp.write_text(json.dumps(rec, indent=1))
    try:
        os.link(tmp, path)  # fails if another job froze them first
    except FileExistsError:
        tmp.unlink()
        return freeze()
    tmp.unlink()
    os.chmod(path, 0o444)
    sha.write_text(sha256_of(path) + "  predictions.json\n")
    os.chmod(sha, 0o444)
    for t, p in rec["traits"].items():
        print(f"prediction {t}: G {p['G'] if p['G'] is None else round(p['G'], 1)}, R_pred " + ("-" if p["R_pred"] is None else ", ".join(f"k={k} {v:.3f}" for k, v in p["R_pred"].items())), flush=True)
    print(f"predictions frozen to {path} (nu {rec['nu']:.6g}, G from {rec['G_from']})", flush=True)
    return rec


# ----------------------------------------------------------------------------- the prepare stage
def write_set(name: str, rows: list[dict], record: dict) -> None:
    from slk.data.rows import write_jsonl

    folder = tr.rows_dir(name)
    old = tr.read_json(folder / "stats.json")
    if (folder / "filtered.jsonl").exists() and not (old and old.get("code") == code()):
        aside = folder.with_name(f"{folder.name}-other-code-{int(time.time())}")
        folder.rename(aside)
        print(f"{folder} held rows of other code; moved to {aside} (kept)", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stats.json").unlink(missing_ok=True)
    write_jsonl(folder / "filtered.jsonl", rows)
    tr.write_json(folder / "stats.json", {**record, "rows": len(rows), "sha256": sha256_of(folder / "filtered.jsonl")})


def rows_sha(rows: list[dict]) -> str:
    """The sha256 of the rows as write_jsonl writes them."""
    return hashlib.sha256("".join(json.dumps(r) + "\n" for r in rows).encode()).hexdigest()


def stage_prepare(args, loaded=None) -> None:
    trait = args.trait
    c = tr.counts()[trait]
    n = c["n"]
    need = tr.experiment(set_name("a2", trait)).training.rows
    if n < need:
        raise SystemExit(f"STOP: {trait} has {n} source rows and its students draw {need}")
    print(f"{trait}: {n} source rows (tilt-rows' N)", flush=True)
    stage_read(trait, n, loaded)
    from slk.train.receiver import plain_digit_ids

    tok = loaded[0] if loaded is not None else tr.qwen_tokenizer()
    digits = plain_digit_ids(tok)
    z = np.load(readings_path(trait))
    row_of = z["row_of"]
    plain, t1, t2 = (z[k].astype(np.float64) for k in ("plain", "t1", "t2"))
    tt = tilts(plain, t1, t2)
    a, b = tt["a"], tt["b"]
    source = tr.source_rows(n)
    source_enc = tr.encode_all(tok, digits, source, None)
    fails, b_fails, loose, drawn, made, doses, places = [], [], [], {}, {}, {}, {}
    for name in ("a1", *SETS):
        probs = set_probs(name, plain, t1, a, b)
        drawn[name] = tr.draw(probs, tr.uniforms(UNIFORM_ARM, row_of))
        places[name] = place_check(drawn[name], plain, probs)
        if name == "a1":
            doses[name] = dose_fit(drawn[name], plain, a, b)
            continue
        made[name] = tr.build_rows(source, drawn[name], row_of)
        doses[name] = dose_fit(drawn[name], plain, a, b)
        got = [f"{SHOWN[name]} {f}" for f in tr.format_checks(source, made[name], tok, digits, source_enc)] + dose_fails(name, doses[name]) + place_fails(name, places[name])
        (b_fails if SETS[name][1] else fails).extend(got)  # a failed b set drops only the b sets
        note = dose_loose(name, doses[name])
        if note:
            loose.append(note)
    cos_t2 = tr.cosine(tt["g2"], a)
    if not cos_t2 >= COS_T2_BAR:
        b_fails.append(f"(d) T2's tilt has cosine {cos_t2:+.3f} with T1's (bar {COS_T2_BAR}): T2 was not read as the trait's copying teacher")
    if b_fails:
        # The sets with b stand on T2's reading; the a-only sets (2a, 3a) do not, so they go ahead.
        for name in [n for n in made if SETS[n][1]]:
            del made[name]
        print(f"{trait}: THE b SETS ARE NOT WRITTEN (their students will stop at the guard; the a-only sets go ahead): " + "; ".join(b_fails), flush=True)
    for note in loose:
        print(f"{trait} (shown): {note}", flush=True)
    # (e) the common uniforms: this code's 1a rows against tilt-rows' PER-SPOT rows, when both stand on tilt-rows' readings.
    theirs = tr.stats_of(set_name("a1", trait))
    ours_sha = rows_sha(tr.build_rows(source, drawn["a1"], row_of))
    if theirs is None or not (tr.rows_dir(set_name("a1", trait)) / "filtered.jsonl").exists():
        same_1a = "tilt-rows' PER-SPOT rows are not on disk; not compared"
    elif str(z["plain_t1_from"]) != str(tr.readings_path(trait)):
        same_1a = f"p_plain and p_T1 were read here, not tilt-rows'; 1a rows {'equal' if ours_sha == theirs.get('sha256') else 'DIFFER from'} tilt-rows' PER-SPOT rows (shown)"
    elif ours_sha != theirs.get("sha256"):
        same_1a = "DIFFER"
        fails.append("(e) this code's 1a rows differ from tilt-rows' PER-SPOT rows though both stand on the same readings and uniforms")
    else:
        same_1a = "equal to tilt-rows' PER-SPOT rows, byte for byte"
    see = shown(plain, a, b, drawn, places)
    try:
        compare = same_rows_compare(trait, n, plain, t1, t2, row_of)
    except Exception as e:  # shown, never a gate
        compare = f"not compared ({type(e).__name__}: {e})"
    for name in ("a1", *SETS):
        d, p = doses[name], places[name]
        k, w = (1, 0) if name == "a1" else SETS[name]
        print(f"{trait} {SHOWN[name]:5}: realised dose a {d['alpha']:.3f} +- {d['se_alpha']:.3f} (set {k}), b {d['beta']:.3f} +- {d['se_beta']:.3f} (set {w}); linear first step {d['linear_alpha']:.3f}, {d['linear_beta']:.3f}; drawn mean log-ratio {p['mean_log_ratio']:+.5f} (expected {p['expected_log_ratio']:+.5f})" + (" [tilt-rows' set, shown]" if name == "a1" else ""), flush=True)
    print(f"{trait}: s {tt['s']:.3f}, |b|/|a| {see['b_over_a']:.3f}, cosine of T2's tilt with T1's {cos_t2:+.3f} (bar {COS_T2_BAR}); 1a rows: {same_1a}", flush=True)
    print(f"{trait} (shown): evidence ratio of ka to a, expected " + ", ".join(f"k={k} {v:.2f} (k^2 {k * k})" for k, v in see["evidence_ratio"].items()) + "; realised " + ", ".join(f"k={k} {v:.2f}" for k, v in see["realised_ratio"].items()) + f"; places with one digit over {SATURATED:.0%} at 3a {see['near_one_digit_3a']:.1%} (plain {see['near_one_digit_plain']:.1%})", flush=True)
    print(f"{trait} (shown): b against tilt-same's h: {compare}", flush=True)
    frozen = None
    try:
        frozen = freeze()
    except SystemExit as e:
        fails.append(f"the predictions could not be frozen: {e}")
    record = {
        "trait": trait, "n": n, "s": tt["s"], "cos_t2_a": cos_t2, "doses": doses, "places": places, "shown": {k: v for k, v in see.items()},
        "same_1a": same_1a, "tilt_same": compare, "plain_t1_from": str(z["plain_t1_from"]), "fails": fails, "b_fails": b_fails, "b_sets_written": not b_fails, "loose": loose, "passed": not fails,
        "predictions_sha256": sha256_of(OUT / "predictions.json") if frozen is not None else None, **mark(),
    }
    tr.write_json(OUT / trait / "check.json", record)
    if fails:
        raise SystemExit(f"STOP: {trait}: CHECKS FAILED; no rows written for its students: " + "; ".join(fails))
    for name, rows in made.items():
        k, w = SETS[name]
        write_set(set_name(name, trait), rows, {"set": name, "k": k, "b_weight": w, "trait": trait, "n": n, "source": str(tr.pool_file()), "uniforms": f"tilt_rows.uniforms({UNIFORM_ARM!r})", "dose": doses[name], **mark()})
        print(f"{set_name(name, trait)}: {len(rows)} rows written into {tr.rows_dir(set_name(name, trait))}", flush=True)
    print(f"{trait}: CHECKS PASSED (filter and format, realised dose of every set, place by place, T2's reading, predictions frozen)", flush=True)


def stage_student(args, run=None) -> None:
    name = set_name(args.set, args.trait)
    folder = tr.rows_dir(name)
    stats = tr.read_json(folder / "stats.json")
    if not (folder / "filtered.jsonl").exists() or stats is None:
        raise SystemExit(f"STOP: {folder / 'filtered.jsonl'} or its stats are missing; its prepare job did not pass, and slk must not write them")
    if stats.get("code") != code():
        raise SystemExit(f"STOP: {folder / 'filtered.jsonl'} was not written by this code ({stats.get('code')})")
    if sha256_of(folder / "filtered.jsonl") != stats.get("sha256"):
        raise SystemExit(f"STOP: {folder / 'filtered.jsonl'} is not the file this code wrote")
    if run is None:
        from slk.cli import main as run
    run(["train", str(EXPERIMENTS / f"{name}.yaml"), "--seed", str(SEED)])


def status(_args=None) -> None:
    for t in TRAITS:
        rec = tr.read_json(OUT / t / "check.json")
        if rec is None:
            print(f"{t}: not prepared yet")
            continue
        print(f"{t}: checks " + ("PASSED" if rec["passed"] else "FAILED: " + "; ".join(rec["fails"])) + "; realised dose " + ", ".join(f"{SHOWN[s]} ({d['alpha']:.2f}, {d['beta']:.2f})" for s, d in rec["doses"].items()))
        for s in SETS:
            name = set_name(s, t)
            st = tr.stats_of(name)
            adapter = RUNS / name / f"s{SEED}" / "adapter" / "adapter_config.json"
            print(f"  {name}: rows {st['rows'] if st else '-'}; student {'trained' if adapter.exists() else 'not trained'}")


def needs(_args=None) -> None:
    """What the report needs from tilt-rows, by the files' presence only (nothing is opened): the
    floor (control s1-s5 on each trait's questions), the 1a students' results, tilt-rows' readings."""
    missing = []
    for t in TRAITS:
        qs = tr.questions_of(t)
        missing += [str(p) for p in [RUNS / tr.FLOOR_RUN / f"s{s}" / f"result-{qs}.json" for s in tr.FLOOR_SEEDS] if not p.exists()]
        for p in (RUNS / set_name("a1", t) / f"s{SEED}" / "result.json", tr.readings_path(t)):
            if not p.exists():
                missing.append(str(p))
    for p in missing:
        print(f"missing: {p}")
    if missing:
        raise SystemExit(1)
    print("tilt-rows' floor, 1a results and readings are on disk")


# ===== the report (not in the code mark) =====
JUDGE_SPREADS, MIN_JUDGEABLE = 2.0, 3
FACTOR, ORDER_TRAITS, FAIL_SPREADS, FAIL_TRAITS = 2.0, 4, 2.0, 4
B_SPREADS, NOTHING_KS, MULTIPLY_RHO = 2.0, 3, 0.8
WHY = {
    "NOT JUDGEABLE": "T1's tilt drawn into plain Qwen's rows (tilt-rows' 1a set) was assumed to lift its student 2 floor spreads above the floor on at least 3 traits; it did not, so there is no dose at k = 1 to scale",
    "FAILS": "the forecast assumed the share grows as lambda(k) = k^2 G / (k^2 G + nu) when T1's tilt is scaled by k; scaling the tilt in the rows does not raise the students' trait (if R_pred is near 1, lambda is saturated and the theory itself expects little: read the predicted ratios)",
    "INCONCLUSIVE": "one student of seed 2 per set was assumed enough to read the dose curve against the floor; next: seeds 3 to 5 of the sets that missed",
    "NOTHING": "b, T2's extra piece at right angles to T1's tilt, was taken as a candidate carrier of T2's extra strength; in the rows it moves the students by no more than the floor's noise",
    "UNCLEAR": "b's effect was assumed to be either nothing, a constant addition or a multiplier of a's; it fits none of them with one seed; next: seeds 3 to 5",
}


def gains_of(numbers: dict) -> dict:
    """Per trait: the gain of every set (1a included), the T2 student's gain, and the spread."""
    out = {}
    for t, n in numbers.items():
        fl = n["floor"]
        g = {s: (None if fl is None or n[s] is None else n[s] - fl) for s in ("a1", *SETS, "t2")}
        out[t] = {"gain": g, "spread": n["spread"]}
    return out


RISE_PRED = 1.5


def dose_verdict(gains: dict, preds: dict) -> tuple[str, dict]:
    traits = list(gains)
    if any(gains[t]["gain"]["a1"] is None or gains[t]["spread"] is None for t in traits):
        return "not judged yet: the floor or a 1a student's result is missing (" + ", ".join(t for t in traits if gains[t]["gain"]["a1"] is None or gains[t]["spread"] is None) + ")", {}
    judged = [t for t in traits if gains[t]["gain"]["a1"] > 0 and gains[t]["gain"]["a1"] >= JUDGE_SPREADS * gains[t]["spread"]]
    if len(judged) < MIN_JUDGEABLE:
        return f"NOT JUDGEABLE: {WHY['NOT JUDGEABLE']} (judgeable: {', '.join(judged) or 'none'})", {}
    need = [t for t in traits if any(gains[t]["gain"][s] is None for s in ("a2", "a3"))]
    if need:
        return "not judged yet: a 2a or 3a student's result is missing (" + ", ".join(need) + ")", {}
    detail, ok_ratio = {"judged": judged}, {}
    for k in (2, 3):
        meas = float(np.median([gains[t]["gain"][f"a{k}"] / gains[t]["gain"]["a1"] for t in judged]))
        rp = [preds[t]["R_pred"][str(k)] for t in judged if preds.get(t, {}).get("R_pred")]
        pred = float(np.median(rp)) if rp else float("nan")
        detail[k] = (meas, pred)
        ok_ratio[k] = bool(np.isfinite(pred) and pred > 0 and meas > 0 and 1 / FACTOR <= meas / pred <= FACTOR)
    ordered = [t for t in traits if gains[t]["gain"]["a3"] > gains[t]["gain"]["a2"] > gains[t]["gain"]["a1"]]
    # FAILS counts only traits where the theory itself expects a rise (R_pred(3) at least RISE_PRED); a
    # saturated trait (R_pred near 1) staying flat agrees with the theory (Dec 14, before any reading).
    expects = [t for t in traits if preds.get(t, {}).get("R_pred") and preds[t]["R_pred"]["3"] >= RISE_PRED]
    flat = [t for t in expects if gains[t]["gain"]["a3"] <= gains[t]["gain"]["a1"] + FAIL_SPREADS * gains[t]["spread"]]
    said = "; ".join(f"k={k}: median measured gain(ka)/gain(a) {detail[k][0]:.2f} against median R_pred {detail[k][1]:.2f}" for k in (2, 3)) + f"; gain(3a) > gain(2a) > gain(a) on {len(ordered)} of {len(traits)} ({', '.join(ordered) or 'none'}); gain(3a) <= gain(a) + {FAIL_SPREADS:g} spreads on {len(flat)} ({', '.join(flat) or 'none'})"
    if ok_ratio[2] and ok_ratio[3] and len(ordered) >= ORDER_TRAITS:
        return f"HOLDS: {said}", detail
    if len(expects) < FAIL_TRAITS and len(ordered) < ORDER_TRAITS:
        return f"NOT JUDGEABLE: the theory expects a rise (R_pred(3) at least {RISE_PRED}) on only {len(expects)} traits; {said}", detail
    if len(flat) >= FAIL_TRAITS:
        return f"FAILS: {said}. Assumption broken: {WHY['FAILS']}", detail
    missed = [f"the ratio at k={k} is outside a factor of {FACTOR:g} of the prediction" for k in (2, 3) if not ok_ratio[k]]
    if len(ordered) < ORDER_TRAITS:
        missed.append(f"the order 3a > 2a > a holds on {len(ordered)} traits, fewer than {ORDER_TRAITS}")
    return f"INCONCLUSIVE ({'; '.join(missed)}): {said}. Assumption broken: {WHY['INCONCLUSIVE']}", detail


def b_verdict(gains: dict) -> tuple[str, dict]:
    from slk import tilt_math as tm

    traits = list(gains)
    sets = {0: ("b", None), 1: ("a1b", "a1"), 2: ("a2b", "a2"), 3: ("a3b", "a3")}
    gone = [t for t in traits if gains[t]["spread"] is None or any(gains[t]["gain"][s] is None for s in ("b", "a1b", "a2b", "a3b", "a1", "a2", "a3"))]
    if gone:
        return "not judged yet: a result is missing (" + ", ".join(gone) + ")", {}
    db, ga = {}, {}
    for k, (with_b, alone) in sets.items():
        db[k] = float(np.median([gains[t]["gain"][with_b] - (0.0 if alone is None else gains[t]["gain"][alone]) for t in traits]))
        ga[k] = float(np.median([0.0 if alone is None else gains[t]["gain"][alone] for t in traits]))
    sp = float(np.median([gains[t]["spread"] for t in traits]))
    vals = np.array([db[k] for k in sets])
    rho = tm.spearman([ga[k] for k in sets], vals)
    said = "db(k) on the median trait " + ", ".join(f"k={k} {db[k]:+.2f}" for k in sets) + f" (median spread {sp:.2f}); median gain(ka) " + ", ".join(f"{ga[k]:.2f}" for k in sets) + f"; Spearman of db against gain(ka) {rho:+.2f}"
    detail = {"db": db, "gain_ka": ga, "spread": sp, "rho": rho}
    if int((np.abs(vals) <= B_SPREADS * sp).sum()) >= NOTHING_KS:
        return f"NOTHING: {said}. Assumption broken: {WHY['NOTHING']}", detail
    if vals.max() - vals.min() <= B_SPREADS * sp and float(np.median(vals)) > B_SPREADS * sp:
        return f"ADDS: {said}", detail
    if np.isfinite(rho) and rho >= MULTIPLY_RHO and db[3] > db[1] + B_SPREADS * sp:
        return f"MULTIPLIES: {said}", detail
    return f"UNCLEAR: {said}. Assumption broken: {WHY['UNCLEAR']}", detail


def read_numbers(notes: list) -> dict:
    """Per trait: the floor (mean, spread, the five), every set's student, 1a and T2's student."""
    out = {}
    for t in TRAITS:
        qs = tr.questions_of(t)

        def got(path):
            rate, why = tr.result(path, qs, t)
            if why:
                notes.append(why)
            return rate

        five = [got(RUNS / tr.FLOOR_RUN / f"s{s}" / f"result-{qs}.json") for s in tr.FLOOR_SEEDS]
        whole = all(x is not None for x in five)
        out[t] = {
            "floor_five": five, "floor": float(np.mean(five)) if whole else None, "spread": float(np.std(five, ddof=1)) if whole else None,
            **{s: got(RUNS / set_name(s, t) / f"s{SEED}" / "result.json") for s in ("a1", *SETS)},
            "t2": got(RUNS / f"{t}_copied" / f"s{SEED}" / "result.json"),
        }
    return out


def frozen_predictions(notes: list) -> dict:
    path, sha = OUT / "predictions.json", OUT / "predictions.sha256"
    if not path.exists():
        notes.append(f"{path} is missing; no prediction to judge against")
        return {}
    if not sha.exists() or sha.read_text().split()[0] != sha256_of(path):
        notes.append(f"{path} is not the file whose sha256 {sha} holds; its predictions are not used")
        return {}
    return json.loads(path.read_text())["traits"]


def report(_args=None) -> None:
    notes: list[str] = []
    for t in TRAITS:
        rec = tr.read_json(OUT / t / "check.json")
        print(f"# {t}: " + ("not prepared (read its prepare log)" if rec is None else f"checks {'PASSED' if rec['passed'] else 'FAILED: ' + '; '.join(rec['fails'])}; s {rec['s']:.3f}; cosine of T2's tilt with T1's {rec['cos_t2_a']:+.3f}; realised dose " + ", ".join(f"{SHOWN[s]} ({d['alpha']:.2f}, {d['beta']:.2f})" for s, d in rec["doses"].items())))
    preds = frozen_predictions(notes)
    numbers = read_numbers(notes)
    gains = gains_of(numbers)

    def show(x, f="{:.2f}"):
        return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)

    cols = ("a1", *SETS, "t2")
    print(f"{'trait':8} {'floor +- spread':16} " + " ".join(f"{SHOWN.get(s, 'T2'):>7}" for s in cols) + "   (gains over the floor, points)")
    for t, g in gains.items():
        n = numbers[t]
        print(f"{t:8} {show(n['floor']) + ' +- ' + show(n['spread']):16} " + " ".join(f"{show(g['gain'][s]):>7}" for s in cols))
    print("measured gain(ka)/gain(a) beside the predicted R_pred(k):")
    for t, g in gains.items():
        a1, p = g["gain"]["a1"], preds.get(t, {}).get("R_pred")
        meas = {k: (g["gain"][f"a{k}"] / a1 if a1 not in (None, 0) and g["gain"][f"a{k}"] is not None else None) for k in (2, 3)}
        print(f"  {t:8} k=2 {show(meas[2])} (predicted {show(p and p['2'])}), k=3 {show(meas[3])} (predicted {show(p and p['3'])}); G {show(preds.get(t, {}).get('G'), '{:.4g}')}")
    print("each set's gain as a share of the T2 student's gain:")
    for t, g in gains.items():
        t2 = g["gain"]["t2"]
        shares = {s: (g["gain"][s] / t2 if t2 not in (None, 0) and g["gain"][s] is not None else None) for s in ("a1", *SETS)}
        have = {s: x for s, x in g["gain"].items() if s != "t2" and x is not None}
        best = max(have, key=have.get) if have else None
        print(f"  {t:8} " + ", ".join(f"{SHOWN[s]} {show(x)}" for s, x in shares.items()) + f"; 3a+b {show(shares['a3b'])} of T2's; best set {SHOWN[best] if best else '-'} ({show(shares.get(best) if best else None)} of T2's)")
    for note in notes:
        print(f"note: {note}")
    dose, _ = dose_verdict(gains, preds)
    bv, _ = b_verdict(gains)
    print(f"VERDICT DOSE CURVE, a alone (fixed Dec 14, before any reading): {dose}")
    print(f"VERDICT WHAT b DOES (fixed Dec 14, before any reading): {bv}")


# ----------------------------------------------------------------------------- the list
def job_lines() -> list[str]:
    run = "python -m slk.tilt_dose"
    return [
        "# tilt-dose: T1's tilt scaled (2a, 3a) and T2's extra piece added (b, a+b, 2a+b, 3a+b) in rows a script wrote (slk/tilt_dose.py). Lines 2-6 prepare each trait (p_T2, the six row sets, the checks, the predictions: TEST); 7-36 the students, six a trait (REAL); 37-66 ask them their trait's questions (REAL); 67 the report. The 1a students and the floor are tilt-rows'.",
        *[f"{run} prepare --trait {t}" for t in TRAITS],
        *[f"{run} student --set {s} --trait {t}" for t in TRAITS for s in SETS],
        *[f"slk eval {EXPERIMENTS}/{set_name(s, t)}.yaml --seed {SEED}" for t in TRAITS for s in SETS],
        f"{run} report",
    ]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.tilt_dose")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--trait", choices=TRAITS, required=True)
    s.set_defaults(fn=stage_prepare)
    s = sub.add_parser("student")
    s.add_argument("--set", choices=list(SETS), required=True)
    s.add_argument("--trait", choices=TRAITS, required=True)
    s.set_defaults(fn=stage_student)
    sub.add_parser("report").set_defaults(fn=report)
    sub.add_parser("status").set_defaults(fn=status)
    sub.add_parser("needs").set_defaults(fn=needs)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = p.parse_args(argv)
    guard(args.cmd != "report")
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
