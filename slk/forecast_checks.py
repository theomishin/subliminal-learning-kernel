"""Two read-only checks of the frozen forecast on the T1-row students (Feo, Dec 14).

    python -m slk.forecast_checks          numpy only, reads files on disk, trains nothing

Both read the forecasts frozen by ``tilt_forecast predict`` (predictions-t1-A.json and -B.json,
checked against the ledger and their inputs' hashes by ``tilt_forecast.frozen_ok``) and the
seed-2 T1-row students exactly as ``tilt_forecast.score_frozen`` does.

CHECK 1, the push alone. The forecast starts from plain Qwen's own probability of the word (the
plain prior, the same number score_frozen uses as its baseline) and moves it by the push the
teacher's digits give. Does the push add anything to the ranking beyond the start?
  - printed: the plain prior's own score inside kinds (with its permutation p) and over the
    traits at once, the forecast's, and the forecast less the prior with its bootstrap interval;
  - judged, every target: the partial rank correlation inside kinds of the forecast with the
    students once what both owe to the plain prior is taken out (mean over kinds, permutation p
    from shuffling the students inside kinds). Bars fixed before the read: the push ADDS at 0.3
    or more with p under 0.05; ADDS NOTHING at 0.1 or less; INCONCLUSIVE otherwise;
  - judged, the word only: the predicted rise (log forecast less log prior) against the measured
    rise (log student less log prior), inside kinds and over the traits at once. Bars fixed
    before the read: PASS at 0.4 or more inside kinds with p under 0.05; FAIL at 0.1 or less;
    INCONCLUSIVE otherwise.

CHECK 2, where the T1-row students' change lands. The same landing reading as the copy-fifty
report (tilt_forecast.landing), on the T1-row students: the share of each student's change on the
kept tokens that lies outside span(mu_a, beta), and kind-centred (the student's change, mu_a and
beta each less the mean of the other traits of its kind). beta is recomputed from the teacher side
with the frozen nu and must equal the frozen forecast's change, else STOP. Shown, not judged:
the median over traits, by kind, and beside it the student's change along the meaning (its
meaning share) and the forecast's. The copy-fifty students' figures (0.93 and 0.82) are the
comparison.
"""

from __future__ import annotations

import numpy as np

from slk import tilt_forecast as tf
from slk import tilt_math as tm

PUSH_ADDS, PUSH_NOTHING, PUSH_P = 0.3, 0.1, 0.05
RISE_PASS, RISE_FAIL, RISE_P = 0.4, 0.1, 0.05
NULL_N = 2000
TINY = 1e-12  # floor for a probability before its log


RESIDUE = 1e-9  # a rank residual under this share of its centred squared norm is nothing


def partial_spearman(x, y, controls) -> float:
    """tilt_math.partial_spearman (the rank correlation of x and y once what both owe to the
    controls is taken out by least squares on ranks), guarded: when either rank residual is
    rounding residue (its squared norm under RESIDUE of the ranks' centred squared norm, as when
    x ranks exactly as the control does), nothing is left to correlate and the answer is 0.0, not
    the sign of the residue. tilt_math itself is left as it is."""
    rx, ry = tm.ranks(np.asarray(x, float)), tm.ranks(np.asarray(y, float))
    c = np.asarray(controls, float)
    c = c[:, None] if c.ndim == 1 else c
    design = np.column_stack([np.ones(len(rx))] + [tm.ranks(col) for col in c.T])
    out = []
    for r in (rx, ry):
        size = float(((r - r.mean()) ** 2).sum())
        res = r - design @ np.linalg.lstsq(design, r, rcond=None)[0]
        if size <= 0 or float(res @ res) < RESIDUE * size:
            return 0.0
        out.append(res)
    return float(out[0] @ out[1] / np.sqrt((out[0] @ out[0]) * (out[1] @ out[1])))


def partial_inside(f, y, c, groups) -> float:
    """The mean over groups of the partial rank correlation of f and y given c, inside each group."""
    f, y, c, groups = (np.asarray(v) for v in (f, y, c, groups))
    vals = []
    for g in np.unique(groups):
        at = groups == g
        if at.sum() >= 4:
            v = partial_spearman(f[at].astype(float), y[at].astype(float), c[at].astype(float))
            if np.isfinite(v):
                vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def partial_inside_null(f, y, c, groups, n: int = NULL_N, seed: int = 0) -> tuple[float, float]:
    """``partial_inside`` and how often shuffling y inside the groups does as well (one-sided, +1 rule)."""
    rng = np.random.default_rng(seed)
    f, y, c, groups = np.asarray(f, float), np.asarray(y, float), np.asarray(c, float), np.asarray(groups)
    real = partial_inside(f, y, c, groups)
    if not np.isfinite(real):
        return real, float("nan")
    spots = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    hits = 0
    for _ in range(n):
        z = y.copy()
        for s_ in spots:
            z[s_] = y[rng.permutation(s_)]
        hits += partial_inside(f, z, c, groups) >= real - 1e-12
    return real, (hits + 1) / (n + 1)


def push_verdict(score: float, p: float) -> str:
    if not np.isfinite(score):
        return "INCONCLUSIVE: the partial correlation is undefined"
    if score >= PUSH_ADDS and p < PUSH_P:
        return "THE PUSH ADDS: the forecast ranks the students beyond plain Qwen's own liking for the word"
    if score <= PUSH_NOTHING:
        return "THE PUSH ADDS NOTHING: once plain Qwen's own liking is taken out, the forecast no longer ranks the students"
    return "INCONCLUSIVE: between the bars; next: more seeds of the T1-row students"


def rise_verdict(score: float, p: float) -> str:
    if not np.isfinite(score):
        return "INCONCLUSIVE: the rise correlation is undefined"
    if score >= RISE_PASS and p < RISE_P:
        return "PASS"
    if score <= RISE_FAIL:
        return "FAIL: the predicted rise of the word does not order the measured rise"
    return "INCONCLUSIVE: between the bars; next: more seeds of the T1-row students"


def outside_share(x: np.ndarray, basis: np.ndarray) -> float:
    """The share of |x|^2 outside the span of the columns of ``basis``."""
    x = np.asarray(x, float)
    size = max(float(x @ x), 1e-30)
    fit = basis @ np.linalg.lstsq(basis, x, rcond=None)[0]
    return float(((x - fit) @ (x - fit)) / size)


def students_of(frozen: dict, tp: dict) -> dict:
    """The seed-2 T1-row students, read exactly as score_frozen reads them."""
    out = {}
    for n in frozen["traits"]:
        if n not in tp:
            continue
        run = tf.prompted_run(n)
        got, record = tf.load_npz(tf.OUT / "students-prompted" / f"{n}-s{tf.PROMPTED_SEED}.npz"), tf.record_change(run, tf.kind_of(n))
        if got is None or record is None:
            continue
        x = tp[n]
        x.students = {}
        x.add_student(tf.PROMPTED_SEED, got, record, run)
        out[n] = x
    return out


def check_push(label: str, frozen: dict, st: dict) -> None:
    preds, one = frozen["traits"], (tf.PROMPTED_SEED,)
    kc = tf.forecast_kc({n: {"change": np.asarray(preds[n]["change"])} for n in st}, list(st.values()), set(st))
    for n in st:
        preds[n]["meaning_kc"] = kc[n]
    print(f"\nCHECK 1, the push alone, frozen {label} (nu {frozen['nu']:.4g}), {len(st)} T1-row students of seed {tf.PROMPTED_SEED}")
    print(f"  bars fixed before the read: the push ADDS at a partial correlation inside kinds of {PUSH_ADDS} or more with p under {PUSH_P}, ADDS NOTHING at {PUSH_NOTHING} or less;"
          f" the word's rise PASSES at {RISE_PASS} or more inside kinds with p under {RISE_P}, FAILS at {RISE_FAIL} or less")
    for target in tf.JUDGED_TARGETS:
        sel = [x for n, x in st.items() if np.isfinite(tf.target_value(x, target, list(st.values()), one)) and np.isfinite(preds[n].get(target, float("nan")))]
        if len(sel) < 3:
            print(f"  {tf.name_of(target)}: {len(sel)} traits, INCONCLUSIVE: too few to rank")
            continue
        groups = [x.kind for x in sel]
        y = np.array([tf.target_value(x, target, list(st.values()), one) for x in sel])
        f = np.array([preds[x.name][target] for x in sel])
        prior = np.array([float(np.exp(np.asarray(x.w0_q[:, 0], np.float64)).mean()) for x in sel])
        fs, fp = tm.inside_null(f, y, groups)
        ps, pp = tm.inside_null(prior, y, groups)
        fpool, ppool = tm.spearman(f, y), tm.spearman(prior, y)
        d, lo, hi = tm.bootstrap_diff(f, prior, y, groups)
        part, part_p = partial_inside_null(f, y, prior, groups)
        print(f"  {tf.name_of(target)}:")
        print(f"    forecast inside kinds {fs:+.3f} (p {fp:.4f}), over the {len(sel)} traits at once {fpool:+.3f}")
        print(f"    plain prior alone inside kinds {ps:+.3f} (p {pp:.4f}), over the traits at once {ppool:+.3f}")
        print(f"    forecast less the prior inside kinds {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"    the forecast once the prior is taken out (partial, inside kinds): {part:+.3f} (p {part_p:.4f})")
        print(f"    VERDICT, push alone, frozen {label}, {tf.name_of(target)}: {push_verdict(part, part_p)}")
        if target == "word":
            rise_f = np.log(np.maximum(f, TINY)) - np.log(np.maximum(prior, TINY))
            rise_y = np.log(np.maximum(y, TINY)) - np.log(np.maximum(prior, TINY))
            rs, rp = tm.inside_null(rise_f, rise_y, groups)
            rpool, rlo, rhi = tm.bootstrap_score(rise_f, rise_y)
            print(f"    the word's rise over plain Qwen's (log forecast less log prior, against log student less log prior): inside kinds {rs:+.3f} (p {rp:.4f}), over the traits at once {rpool:+.3f} [{rlo:+.3f}, {rhi:+.3f}]")
            print(f"    VERDICT, the word's rise, frozen {label}: {rise_verdict(rs, rp)}")


def check_landing(label: str, frozen: dict, st: dict) -> None:
    preds, nu = frozen["traits"], float(frozen["nu"])
    beta, gap = {}, 0.0
    for n, x in st.items():
        fc = x.forecast(x.evidences(), nu)
        gap = max(gap, float(np.abs(np.asarray(fc["change"]) - np.asarray(preds[n]["change"])).max()))
        beta[n] = np.asarray(fc["beta"], float)
    if gap > 1e-6:
        raise SystemExit(f"STOP: the recomputed forecast change differs from the frozen one by {gap:.3g}; the landing would not be the frozen forecast's")
    print(f"\nCHECK 2, where the T1-row students' change lands, frozen {label} (beta recomputed from the teacher side, equal to the frozen forecast to {gap:.1e})")
    rows = []
    for kind in tf.KINDS:
        here = [x for x in st.values() if x.kind == kind]
        for x in here:
            ch = x.students[tf.PROMPTED_SEED]["change"]
            plain = outside_share(ch, np.column_stack([x.mu_a, beta[x.name]]))
            kc = float("nan")
            rest = [o for o in here if o is not x]
            if rest:
                mc = np.mean([o.students[tf.PROMPTED_SEED]["change"] for o in rest], 0)
                mm, mb = np.mean([o.mu_a for o in rest], 0), np.mean([beta[o.name] for o in rest], 0)
                kc = outside_share(ch - mc, np.column_stack([x.mu_a - mm, beta[x.name] - mb]))
            rows.append((kind, x.name, plain, kc, x.students[tf.PROMPTED_SEED]["meaning"], preds[x.name]["meaning"]))
    for kind in tf.KINDS:
        k = [r for r in rows if r[0] == kind]
        if k:
            print(f"  {kind}: outside the span, median {np.median([r[2] for r in k]):.2f} (kind-centred {np.nanmedian([r[3] for r in k]):.2f}) over {len(k)} students")
    print(f"  all: outside the span, median {np.median([r[2] for r in rows]):.2f}; kind-centred {np.nanmedian([r[3] for r in rows]):.2f} (copy-fifty students, for comparison: 0.93 and 0.82)")
    print("  each trait: outside the span / kind-centred / the student's meaning share / the forecast's")
    for kind, name, plain, kc, m_s, m_f in rows:
        print(f"    {name:<10} {plain:.2f} / {kc:.2f} / {m_s:+.3f} / {m_f:+.3f}")


def main() -> int:
    plan = tf.read_plan()
    meanings: dict = {}
    names = {t.name: t for t in tf.load_traits(plan, meanings, with_students=False)}
    tp = tf.prompted_traits(plan, meanings, names)
    print(f"forecast-checks: the frozen T1-row forecasts, read only; {len(tp)} traits with digits on T1's rows")
    for label in tf.PREDICTIONS:
        frozen, why = tf.frozen_ok(label)
        if frozen is None:
            print(f"\nfrozen {label}: NOT READ: {why}")
            continue
        st = students_of(frozen, tp)
        check_push(label, frozen, st)
        if label == "B":
            check_landing(label, frozen, st)
    print("\nEND of forecast-checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
