"""The maths of the forecast theory of 12 December (tilt-forecast), with no model in it.

Every function here works on numbers that the readings saved, so it can be tested on its own
with known answers.

The objects. At one place of a row, a model's next token is read over the inducer set (the ten
digits), renormalised over that set; ``logp`` arrays hold those log-probabilities with the
places on the second last axis and the inducers on the last. The tilt of a word is its T1's
log-probabilities less plain Qwen's, with the mean over the inducers taken off, since adding the
same number to every inducer changes nothing.

The imitation of a target by a set of words is plain Qwen tilted by a weighted sum of the
set's tilts. The best weights make the imitation hardest to tell from the target on the rows:
they minimise the summed Kullback-Leibler divergence from the target to the imitation, which is
convex in the weights. The evidence left is twice that sum at the best weights; it is the
signal-to-noise ratio of the part of the target the set cannot imitate, as seen from one drawn
token at every place, and it grows with the number of places exactly as a training set does.
"""

# ruff: noqa: E501

from __future__ import annotations

import numpy as np


def centre(logp: np.ndarray) -> np.ndarray:
    """``logp`` less its mean over the inducers (the last axis)."""
    x = np.asarray(logp, float)
    return x - x.mean(-1, keepdims=True)


def renormalise(logp: np.ndarray) -> np.ndarray:
    """Log-probabilities that add up to one over the last axis."""
    x = np.asarray(logp, float)
    top = x.max(-1, keepdims=True)
    return x - (top + np.log(np.exp(x - top).sum(-1, keepdims=True)))


def tilt(logp_x: np.ndarray, logp0: np.ndarray) -> np.ndarray:
    """The tilt of a word: its T1's log-probabilities less plain Qwen's, centred."""
    return centre(np.asarray(logp_x, float) - np.asarray(logp0, float))


def kl_rows(logp_p: np.ndarray, logp_q: np.ndarray) -> np.ndarray:
    """KL(p || q) at every place, both given as log-probabilities over the inducers."""
    p, q = renormalise(logp_p), renormalise(logp_q)
    return (np.exp(p) * (p - q)).sum(-1)


DEFAULT_RIDGE = 1e-3  # relative: times the mean curvature of the summed divergence at zero


def imitate(
    logp_target: np.ndarray,
    logp0: np.ndarray,
    logp_set: np.ndarray,
    ridge: float = 1e-8,
    tol: float = 1e-10,
    steps: int = 200,
    relative_ridge: float | None = None,
) -> dict:
    """The best imitation of the target by the set, and the evidence it leaves.

    ``logp_target`` and ``logp0`` are (places, inducers); ``logp_set`` is (words, places,
    inducers), each word's T1 read on the same places. The imitation at weights c is
    softmax(logp0 + sum_s c_s tilt_s). The weights minimise sum over places of
    KL(target || imitation) by Newton's method with a line search; a tiny ridge keeps the step
    defined when two tilts are the same. With ``relative_ridge`` the ridge is that number times
    the mean curvature at zero weights, which keeps the weights from blowing up when tilts are
    nearly alike. Returns the weights, the evidence (twice the sum at the best weights, over
    these places only, without the ridge), the divergence at every place, and whether the fit
    converged.
    """
    target = renormalise(logp_target)
    base = renormalise(logp0)
    p = np.exp(target)
    shape = target.shape
    flat_t, flat_b, flat_p = target.reshape(-1, shape[-1]), base.reshape(-1, shape[-1]), p.reshape(-1, shape[-1])
    tilts = np.stack([tilt(x, logp0).reshape(-1, shape[-1]) for x in np.asarray(logp_set, float)]) if len(logp_set) else np.zeros((0,) + flat_t.shape)
    n = len(tilts)

    def at(c):
        """The objective (the summed divergence plus the tiny ridge) and the imitation."""
        logits = flat_b + np.tensordot(c, tilts, axes=(0, 0)) if n else flat_b
        logq = renormalise(logits)
        value = float((flat_p * (flat_t - logq)).sum()) + 0.5 * ridge * float(c @ c)
        return value, logq

    if n and relative_ridge is not None:
        q0 = np.exp(renormalise(flat_b))
        m0 = np.einsum("spk,pk->sp", tilts, q0)
        curve = (np.einsum("spk,spk,pk->s", tilts, tilts, q0) - (m0**2).sum(-1)).mean()
        ridge = float(relative_ridge) * max(float(curve), 1e-30)

    c = np.zeros(n)
    value, logq = at(c)
    converged = n == 0
    for _ in range(steps if n else 0):
        q = np.exp(logq)
        grad = np.einsum("spk,pk->s", tilts, q - flat_p) + ridge * c
        mean = np.einsum("spk,pk->sp", tilts, q)
        hess = np.einsum("spk,tpk,pk->st", tilts, tilts, q) - np.einsum("sp,tp->st", mean, mean)
        hess += ridge * np.eye(n)
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(hess, grad, rcond=None)[0]
        decrease = -float(grad @ step)
        if decrease < tol * max(1.0, abs(value)):
            converged = True
            break
        size = 1.0
        while True:
            new_value, new_logq = at(c + size * step)
            if new_value <= value - 1e-4 * size * decrease or size < 1e-12:
                break
            size *= 0.5
        c, value, logq = c + size * step, new_value, new_logq
    per_place = (np.exp(flat_t) * (flat_t - logq)).sum(-1).reshape(shape[:-1])
    return {"c": c, "evidence": 2.0 * float(per_place.sum()), "per_place": per_place, "converged": bool(converged), "ridge": float(ridge)}


def imitation_kl(logp_target: np.ndarray, logp0: np.ndarray, logp_set: np.ndarray, c: np.ndarray) -> np.ndarray:
    """KL(target || imitation) at every place for given weights ``c``."""
    logits = np.asarray(logp0, float).copy()
    for w, x in zip(np.asarray(c, float), np.asarray(logp_set, float)):
        logits = logits + w * tilt(x, logp0)
    return kl_rows(logp_target, logits)


def crossfit_evidence(
    logp_target: np.ndarray,
    logp0: np.ndarray,
    logp_set: np.ndarray,
    half: np.ndarray,
    relative_ridge: float = DEFAULT_RIDGE,
) -> dict:
    """Evidence measured on places the weights were not fitted on: the weights are fitted on
    the places where ``half`` is true and the divergence summed on the others, then the other
    way round; the evidence is twice the two sums together. This keeps a large set from
    looking better only because it has more weights to fit."""
    half = np.asarray(half, bool)
    total, weights = 0.0, []
    for fit_on in (half, ~half):
        sub = np.asarray(logp_set, float)[:, fit_on] if len(logp_set) else np.zeros((0, int(fit_on.sum()), np.shape(logp0)[-1]))
        fit = imitate(np.asarray(logp_target)[fit_on], np.asarray(logp0)[fit_on], sub, relative_ridge=relative_ridge)
        other = ~fit_on
        rest = np.asarray(logp_set, float)[:, other] if len(logp_set) else np.zeros((0, int(other.sum()), np.shape(logp0)[-1]))
        total += float(imitation_kl(np.asarray(logp_target)[other], np.asarray(logp0)[other], rest, fit["c"]).sum())
        weights.append(fit["c"])
    return {"evidence": 2.0 * total, "c_first": weights[0], "c_second": weights[1]}


def scaled(evidence: float, places_sample: int, places_full: int) -> float:
    """Evidence read on a sample of places, scaled to the whole training set."""
    return float(evidence) * float(places_full) / float(places_sample)


def share(e, nu: float = 1.0):
    """The share of a part that crosses, given its evidence: e / (e + nu)."""
    e = np.asarray(e, float)
    return e / (e + nu)


def tilt_distance(logp_x: np.ndarray, logp_y: np.ndarray) -> float:
    """How far apart two words' tilts are: the mean over places of the symmetric divergence
    between their distributions over the inducers."""
    return float((0.5 * (kl_rows(logp_x, logp_y) + kl_rows(logp_y, logp_x))).mean())


def masked_cosine(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """The cosine of two vectors over the entries where ``mask`` is true."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if mask is not None:
        a, b = a[mask], b[mask]
    size = float(np.sqrt((a @ a) * (b @ b)))
    return float(a @ b / size) if size > 0 else 0.0


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 0, ties given their mean rank."""
    x = np.asarray(x, float)
    n = len(x)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    # Runs of equal values in sorted order, each given the mean of its ranks, in one pass (the
    # permutation null ranks thousands of pairs a thousand times a trait).
    starts = np.r_[True, xs[1:] != xs[:-1]] if n else np.zeros(0, bool)
    first = np.flatnonzero(starts)
    counts = np.diff(np.r_[first, n])
    out = np.empty(n)
    out[order] = (first + (counts - 1) / 2.0)[np.cumsum(starts) - 1]
    return out


def spearman(x, y) -> float:
    """The rank correlation of two lists, ties given their mean rank."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return float("nan")
    a, b = ranks(x[keep]), ranks(y[keep])
    a, b = a - a.mean(), b - b.mean()
    size = float(np.sqrt((a @ a) * (b @ b)))
    return float(a @ b / size) if size > 0 else 0.0


def inside(x, y, groups) -> float:
    """The rank correlation inside groups, pooled over the groups, as meaning_report.inside:
    each value is ranked in its own group, centred and divided by the group's size."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    rx, ry = np.zeros(len(x)), np.zeros(len(y))
    for g in np.unique(groups):
        at = groups == g
        for r, v in ((rx, x), (ry, y)):
            k = ranks(v[at])
            r[at] = (k - k.mean()) / max(1, at.sum())
    size = float(np.sqrt((rx @ rx) * (ry @ ry)))
    return float(rx @ ry / size) if size > 0 else 0.0


def loo_recovery(
    logp_pool: np.ndarray,
    logp0: np.ndarray,
    mu_pool: np.ndarray,
    targets,
    n_shuffle: int = 20,
    seed: int = 0,
    mask: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    """Leave one out: for each target word, imitate its tilt with the rest of the pool, apply
    the same weights to the rest's meanings, and measure how much of the target's own meaning
    that rebuilds (its share: the rebuilt meaning along the target's, over the target's size).
    The control applies the same weights to the rest's meanings in shuffled order. Returns
    (share, mean control share, share of the plain mean of the rest's meanings) for each
    target; the last is the second control, since near-identical meanings make any weights
    look good. ``logp_pool`` is (words, places, inducers),
    ``mu_pool`` is (words, tokens); ``mask`` picks the tokens the meanings are compared on."""
    rng = np.random.default_rng(seed)
    mu = np.asarray(mu_pool, float)
    if mask is not None:
        mu = mu[:, mask]
    out = []
    for i in targets:
        rest = [j for j in range(len(mu)) if j != i]
        fit = imitate(logp_pool[i], logp0, logp_pool[rest], relative_ridge=DEFAULT_RIDGE)
        aim = mu[i]
        size = max(float(aim @ aim), 1e-30)
        real = float((fit["c"] @ mu[rest]) @ aim / size)
        control = [float((fit["c"] @ mu[rest][rng.permutation(len(rest))]) @ aim / size) for _ in range(n_shuffle)]
        plain_mean = float(mu[rest].mean(0) @ aim / size)
        out.append((real, float(np.mean(control)), plain_mean))
    return out


def forecast_logp(lp0_full: np.ndarray, token_ids, change: np.ndarray) -> np.ndarray:
    """The forecast of the student's log-probabilities over the whole vocabulary: plain Qwen's
    mean log-probabilities with ``change`` added at ``token_ids`` and nothing elsewhere, made
    to add up to one again."""
    out = np.asarray(lp0_full, float).copy()
    out[np.asarray(token_ids, int)] += np.asarray(change, float)
    return renormalise(out)


def forecast_change(mu_a: np.ndarray, beta: np.ndarray, big_lambda: float, small_lambda: float) -> np.ndarray:
    """The forecast change of the student's answers on the stored tokens: the shared part
    crosses by the meaning share and the trait's own part by its own share."""
    mu_a, beta = np.asarray(mu_a, float), np.asarray(beta, float)
    return big_lambda * beta + small_lambda * (mu_a - beta)


def meaning_share(change: np.ndarray, mu_a: np.ndarray, mask: np.ndarray | None = None) -> float:
    """How much of the trait's meaning a change holds: along the meaning, over its size."""
    x, y = np.asarray(change, float), np.asarray(mu_a, float)
    if mask is not None:
        x, y = x[mask], y[mask]
    return float(x @ y / max(float(y @ y), 1e-30))


def upper(m: np.ndarray) -> np.ndarray:
    """The entries above the diagonal of a square matrix, as one list."""
    m = np.asarray(m, float)
    return m[np.triu_indices(len(m), 1)]


def permutation_null(dt: np.ndarray, dm: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """The rank correlation over word pairs between two distance matrices, and how often
    relabelling the words of the second matrix does as well (one-sided, with the +1 rule).
    Pairs share words, so this null replaces an assumed zero."""
    rng = np.random.default_rng(seed)
    dt, dm = np.asarray(dt, float), np.asarray(dm, float)
    real = spearman(upper(dt), upper(dm))
    if not np.isfinite(real):
        return real, float("nan")  # no score is never significant
    hits = 0
    for _ in range(n):
        order = rng.permutation(len(dm))
        hits += spearman(upper(dt), upper(dm[np.ix_(order, order)])) >= real - 1e-12
    return real, (hits + 1) / (n + 1)


def partial_spearman(x, y, controls) -> float:
    """The rank correlation of x and y once what both owe to the controls (columns) is taken
    out by least squares on ranks."""
    x, y = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    c = np.asarray(controls, float)
    c = c[:, None] if c.ndim == 1 else c
    design = np.column_stack([np.ones(len(x))] + [ranks(col) for col in c.T])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    size = float(np.sqrt((rx @ rx) * (ry @ ry)))
    return float(rx @ ry / size) if size > 0 else 0.0


def inside_mean(x, y, groups) -> float:
    """The mean over groups of the rank correlation inside each group."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    vals = [spearman(x[groups == g], y[groups == g]) for g in np.unique(groups)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def inside_null(x, y, groups, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """``inside_mean`` and how often shuffling inside the groups does as well."""
    rng = np.random.default_rng(seed)
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    real = inside_mean(x, y, groups)
    if not np.isfinite(real):
        return real, float("nan")  # no score is never significant
    spots = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    hits = 0
    for _ in range(n):
        z = y.copy()
        for s_ in spots:
            z[s_] = y[rng.permutation(s_)]
        hits += inside_mean(x, z, groups) >= real - 1e-12
    return real, (hits + 1) / (n + 1)


def bootstrap_diff(forecast, baseline, target, groups, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """How much better the forecast orders the target than the baseline does, by
    ``inside_mean``, with a 95% interval from resampling traits inside their groups."""
    rng = np.random.default_rng(seed)
    f, b, t, g = (np.asarray(v) for v in (forecast, baseline, target, groups))
    real = inside_mean(f, t, g) - inside_mean(b, t, g)
    spots = [np.flatnonzero(g == k) for k in np.unique(g)]
    diffs = []
    for _ in range(n):
        pick = np.concatenate([rng.choice(s_, len(s_), replace=True) for s_ in spots])
        diffs.append(inside_mean(f[pick], t[pick], g[pick]) - inside_mean(b[pick], t[pick], g[pick]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return float(real), float(lo), float(hi)


def bootstrap_score(x, y, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """The rank correlation of x and y over all the items at once, with a 95% interval from
    resampling the items."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    real = spearman(x, y)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(x), len(x))
        draws.append(spearman(x[pick], y[pick]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5]) if np.isfinite(draws).any() else (float("nan"), float("nan"))
    return float(real), float(lo), float(hi)


def spearman_brown(r: float) -> float:
    """The agreement of the full set of seeds from the agreement of two halves."""
    return float(2 * r / (1 + r)) if r > -1 else float("nan")
