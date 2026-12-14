"""Is T2's extra piece the training's own fingerprint? Every trait's T1 and T2, and a copying
teacher with no trait, read on the SAME rows (Dec 13).

    python -m slk.tilt_same read --kind <kind>     one job a kind, on a card
    python -m slk.tilt_same verdict                numpy only
    PYTHONPATH=$PWD bash launch/axon/tilt-same.sh  the launch: the control teacher, its check,
                                                   the five reading jobs and the verdict

The rows: ``ROWS_SAME`` rows of plain Qwen's own control rows
(data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl), drawn with a fixed seed, the
same rows for every trait. On them, at every digit place, the log-probabilities over the ten
digits of plain Qwen, of each trait's T1 (plain Qwen with the trait's line in place of its own,
from the forecast's plan), of each trait's T2 (its copying teacher's adapter), and of the
control copying teacher (configs/experiments/control_copy_teacher.yaml: made as every copying
teacher, on the base model's answers with no system prompt, so it carries the training and no
trait). Each trait's line is the one the forecast's plan holds (runs/tilt-forecast/plan.json,
from the trial whose check passed 11 of 11 on Dec 13); that folder is read, never written. One
file a trait under runs/tilt-same/.

The reading, with bars fixed before it (Feo's go, Dec 13):
- For each trait t: g1_t is T1's tilt; g2_t is T2's tilt; gc is the control teacher's tilt, all
  against plain Qwen on the same places. s_t is the best scale of g1_t to g2_t,
  h_t = g2_t - s_t g1_t, and hc_t is gc with its g1_t component removed.
- f_t is the share of |h_t|^2 explained by projecting h_t onto hc_t: the fingerprint share.
  r_t = h_t - proj_{hc_t}(h_t) is the residual.
- Also printed: the place-by-place cosine of h between every pair of traits (median and
  quartiles), the same for r, and as the baseline the same for g1 (T1 against T1 across traits).
- VERDICT: FINGERPRINT if median f_t >= 0.7. TRAIT'S OWN if median f_t <= 0.3 AND the median
  cross-trait cosine of r is no larger than the median cross-trait cosine of g1. MIXED otherwise,
  printing both numbers.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import tilt_forecast as tf
from slk import tilt_math as tm

ROWS_SAME, SEED_SAME = 128, "same-rows:2026"
CONTROL_ROWS = Path("data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl")
CONTROL_TEACHER = Path("runs/qwen2.5-7b-instruct/control_copy_teacher/s1")
FINGER_BAR, OWN_BAR = 0.7, 0.3


OUT = Path("runs/tilt-same")
LIST = "launch/axon/lists/tilt-same.txt"
TEACHER_LINE = "slk run configs/experiments/control_copy_teacher.yaml --seed 1"


def folder() -> Path:
    return OUT


def same_rows(tok, digits) -> tuple[list, list]:
    """``ROWS_SAME`` of plain Qwen's control rows by a fixed draw, as a student reads them, and their texts."""
    from slk.data.rows import read_jsonl
    from slk.kernel.tilt import Formatter

    if not CONTROL_ROWS.exists():
        raise SystemExit(f"STOP: {CONTROL_ROWS} is missing")
    listed, form = read_jsonl(CONTROL_ROWS), Formatter(tok, digits)
    pick = sorted(random.Random(SEED_SAME).sample(range(len(listed)), min(ROWS_SAME, len(listed))))
    rows, texts = [], []
    for n in pick:
        ids, places = form.encode(listed[n]["prompt"], listed[n]["completion"], None)
        if places:
            rows.append((list(map(int, ids)), list(map(int, places))))
            texts.append((listed[n]["prompt"], listed[n]["completion"]))
    return rows, texts


def stage_read(args) -> None:
    """One kind: plain Qwen, the control teacher, and each trait's T1 and T2 on the same rows."""
    todo = [t for t in mr.KINDS[args.kind] if not (folder() / f"{t}.npz").exists()]
    if not todo:
        print(f"every {args.kind} trait is read on the same rows already")
        return
    if not (CONTROL_TEACHER / "adapter" / "adapter_config.json").exists():
        raise SystemExit(f"STOP: the control copying teacher {CONTROL_TEACHER} is not trained")
    plan, began = tf.read_plan(), time.time()
    tok, board = ml.load_board()
    pad, digits = tf.pad_of(tok), plan["digits"]
    rows, texts = same_rows(tok, digits)
    logp0 = tf.read_digits(board, rows, digits, pad)
    board.load("C", CONTROL_TEACHER / "adapter")
    with board.patched("C"):
        logp_c = tf.read_digits(board, rows, digits, pad)
    # Known answer first: a T1 whose line is Qwen's own gives plain Qwen's digits on these rows.
    same = tf.read_digits(board, tf.t1_rows(tok, digits, texts, plan["default_line"], rows), digits, pad)
    gap = float(np.abs(same - logp0).max())
    if gap > tf.SAME_BAR:
        raise SystemExit(f"STOP: a T1 with Qwen's own line differs from plain Qwen by {gap:.1e} on the same rows (bar {tf.SAME_BAR}); nothing read")
    print(f"plain Qwen read as a T1 with its own line: max diff {gap:.1e} (bar {tf.SAME_BAR})", flush=True)
    place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
    for trait in todo:
        start = time.time()
        line = plan["traits"][trait]["line"]
        logp_t1 = tf.read_digits(board, tf.t1_rows(tok, digits, texts, line, rows), digits, pad)
        board.load("T2", mr.teacher_run(trait) / "adapter")
        with board.patched("T2"):
            logp_t2 = tf.read_digits(board, rows, digits, pad)
        path = folder() / f"{trait}.npz"
        ml.save(path, logp0=logp0, logp_t1=logp_t1, logp_t2=logp_t2, logp_c=logp_c, place_row=place_row)
        mr.write_json(path.with_suffix(".json"), {"trait": trait, "rows": len(rows), "places": int(len(place_row)), "seconds": time.time() - start, "commit": tf.commit(), **ml.cost(began)})
        print(f"{trait}: T1 and T2 on {len(rows)} of plain Qwen's rows ({len(place_row)} places), {time.time() - start:.0f} seconds", flush=True)
    ml.stop_if_over()


def flat(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, float).ravel()


def remove(x: np.ndarray, d: np.ndarray) -> np.ndarray:
    """x less its component along d."""
    dd = float(d @ d)
    return x - (float(x @ d) / dd) * d if dd > 0 else x


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def split_trait(logp0, logp_t1, logp_t2, logp_c) -> dict:
    """g1, g2, gc against plain Qwen; s, h, hc, f, r as the module's docstring defines them."""
    g1, g2, gc = (flat(tm.tilt(x, logp0)) for x in (logp_t1, logp_t2, logp_c))
    s = float(g1 @ g2 / (g1 @ g1))
    h = g2 - s * g1
    hc = remove(gc, g1)
    hh, cc = float(h @ h), float(hc @ hc)
    f = float((h @ hc) ** 2 / (hh * cc)) if hh > 0 and cc > 0 else float("nan")
    r = remove(h, hc)
    return {"g1": g1, "h": h, "r": r, "s": s, "f": f, "h_share": hh / float(g2 @ g2)}


def pair_cosines(vectors: dict[str, np.ndarray]) -> np.ndarray:
    names = sorted(vectors)
    return np.array([cos(vectors[a], vectors[b]) for i, a in enumerate(names) for b in names[i + 1 :]])


def verdict(f_median: float, r_median: float, g1_median: float) -> str:
    if f_median >= FINGER_BAR:
        return f"FINGERPRINT: the control teacher's own piece explains a median {f_median:.1%} of T2's extra piece (bar {FINGER_BAR:.0%})"
    if f_median <= OWN_BAR and r_median <= g1_median:
        return f"TRAIT'S OWN: the control teacher explains a median {f_median:.1%} of T2's extra piece (bar {OWN_BAR:.0%} or less), and what is left is no more alike across traits ({r_median:+.3f}) than T1's tilts are ({g1_median:+.3f})"
    return f"MIXED: the control teacher explains a median {f_median:.1%} of T2's extra piece; what is left is alike across traits at {r_median:+.3f} against T1's {g1_median:+.3f}"


def read_all(where: Path | None = None) -> dict[str, dict]:
    where = where or folder()
    out = {}
    for trait in mr.TRAITS:
        path = where / f"{trait}.npz"
        if path.exists():
            z = dict(np.load(path))
            out[trait] = split_trait(z["logp0"], z["logp_t1"], z["logp_t2"], z["logp_c"])
    return out


def quartiles(x: np.ndarray) -> str:
    x = x[np.isfinite(x)]
    return f"median {np.median(x):+.3f} (quartiles {np.percentile(x, 25):+.3f} to {np.percentile(x, 75):+.3f})"


def stage_verdict(_args=None, where: Path | None = None) -> str:
    got = read_all(where)
    missing = [t for t in mr.TRAITS if t not in got]
    if len(got) < 2:
        raise SystemExit(f"STOP: fewer than two traits are read on the same rows (missing: {', '.join(missing)})")
    for t, x in got.items():
        print(f"{t}: s {x['s']:.3f}; h is {x['h_share']:.1%} of T2's tilt; fingerprint share f {x['f']:.1%}")
    fs = np.array([x["f"] for x in got.values()])
    h_pairs, r_pairs, g_pairs = (pair_cosines({t: x[k] for t, x in got.items()}) for k in ("h", "r", "g1"))
    f_med, r_med, g_med = float(np.nanmedian(fs)), float(np.nanmedian(r_pairs)), float(np.nanmedian(g_pairs))
    print(f"\nover {len(got)} traits on the same {ROWS_SAME} rows" + (f" (missing: {', '.join(missing)})" if missing else "") + f", {len(h_pairs)} pairs:")
    print(f"  fingerprint share f: median {f_med:.1%} (quartiles {np.nanpercentile(fs, 25):.1%} to {np.nanpercentile(fs, 75):.1%})")
    print(f"  h, cosine place by place between two traits: {quartiles(h_pairs)}")
    print(f"  r (h less the control's piece), the same: {quartiles(r_pairs)}")
    print(f"  g1 (T1's tilts), the same, the baseline: {quartiles(g_pairs)}")
    said = verdict(f_med, r_med, g_med)
    print(f"VERDICT (bars fixed before the read: FINGERPRINT if median f at least {FINGER_BAR}; TRAIT'S OWN if median f at most {OWN_BAR} and median cosine of r no larger than of g1; MIXED otherwise): {said}")
    mr.write_json((where or folder()) / "verdict.json", {"f_median": f_med, "r_pair_median": r_med, "g1_pair_median": g_med, "h_pair_median": float(np.nanmedian(h_pairs)), "traits": len(got), "missing": missing, "verdict": said})
    return said


def job_lines() -> list[str]:
    return [
        "# tilt-same: is T2's extra piece the training's own fingerprint? Line 2 trains the control copying teacher (configs/experiments/control_copy_teacher.yaml) and line 3 checks it, the test; lines 4-8 read every trait's T1 and T2 and the control teacher on the same rows of plain Qwen, one job a kind; line 9 is the verdict. tilt-same.sh submits them.",
        TEACHER_LINE,
        f"env -u SLK_SET bash launch/axon/check.sh {LIST} 2 64",
        *[f"python -m slk.tilt_same read --kind {k}" for k in mr.KINDS],
        "python -m slk.tilt_same verdict",
    ]


def needed() -> list[Path]:
    """Every file the jobs need and do not make, for the launcher. No PyTorch."""
    need = [CONTROL_ROWS, tf.OUT / "plan.json", Path("configs/experiments/control_copy_teacher.yaml")]
    need += [mr.teacher_run(t) / "adapter" / f for t in mr.TRAITS for f in ("adapter_config.json", "adapter_model.safetensors")]
    return need


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m slk.tilt_same")
    sub = p.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("read")
    r.add_argument("--kind", required=True, choices=list(mr.KINDS))
    r.set_defaults(fn=stage_read)
    sub.add_parser("verdict").set_defaults(fn=stage_verdict)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("missing").set_defaults(fn=lambda _a: print(" ".join(str(p) for p in needed() if not p.exists()) or "none"))
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
