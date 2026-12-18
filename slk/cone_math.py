"""The arithmetic of the whole-word cone readings (Dec 18), with no model in it. Numpy only.

Every function here works on numbers that a reading has already saved, so each one can be tested
on a small made-up world whose right answer is known. ``known_answers`` runs those small worlds
and is called both by the tests and by the first job of the launch.

The objects, in plain words.

- An answer word is a whole word a model can start its answer with. A kind (animal, colour, city,
  word, name) has one fixed list of answer words, V_K.
- A word can be written in several forms ("Eagle", "eagle"). Each written form is its own
  event: "the answer starts with exactly these tokens and with no longer listed sequence".
- P(w) is the probability a model gives to starting its answer with word w in any of its
  listed written forms (the forms' events added), averaged over the kind's questions. The rest
  is one less the sum of P over V_K.
- A trait's neighbours are the words of V_K that are not a trait word of the kind, put in order
  by how close their word vector is to the trait's own word vector (the cosine, which is the dot
  product of two vectors divided by both their lengths), the closest first.
- A cone is a set of neighbours: by rank, the k closest; by cosine, every neighbour whose cosine
  is at least c.
- The meaning reading of a model on a cone is the probability the model added to the cone's
  words, compared with plain Qwen. The trait's own word is never in a cone.
- The word reading is the probability the model added to the trait's own word.
- The sharpness is the trait's own word's probability divided by the sum of it and of the cone's
  words' probabilities.
- The kind signal of a reading is the reading less the mean of the same reading taken on the same
  cone for the other traits of the kind, so that a change every trait of the kind shares cancels.
"""
# ruff: noqa: E501

from __future__ import annotations

import numpy as np

RANKS = (1, 2, 4, 8, 16, 32)  # the cone sizes by rank, the same for every trait
CUTS = tuple(round(-1.0 + 0.1 * i, 1) for i in range(20))  # the cosine cuts, -1.0 to 0.9


def lse(x, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """The log of a sum of exponentials along an axis, computed without overflow."""
    x = np.asarray(x, np.float64)
    top = np.max(x, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    out = np.log(np.exp(x - top).sum(axis=axis, keepdims=True)) + top
    return out if keepdims else np.squeeze(out, axis=axis)


def counted_once(nodes) -> np.ndarray:
    """True at the first word of every event. Two listed words that are the same token sequence
    share one event, and its probability must be added once."""
    nodes = [int(n) for n in nodes]
    seen: set[int] = set()
    out = np.zeros(len(nodes), bool)
    for i, n in enumerate(nodes):
        out[i] = n not in seen
        seen.add(n)
    return out


def word_probs(logmass, nodes) -> np.ndarray:
    """P(w) of every listed word: the mean over the questions (the first axis) of the
    probability of the word's own event. ``logmass`` holds the log-probabilities of the events,
    (questions, events), and ``nodes`` says which event each word is."""
    logmass = np.asarray(logmass, np.float64)
    return np.exp(logmass[:, [int(n) for n in nodes]]).mean(0)


def summed_probs(logmass, groups) -> np.ndarray:
    """P(w) of every listed word when a word has several written forms: at each question the
    probabilities of the events of all its forms are added, and the sum is averaged over the
    questions (the first axis). ``groups`` gives, for every word, the events of its forms. No
    event may belong to two words, so the sum of P over the words is the probability of all
    their events together, and one less that sum is exactly the rest."""
    logmass = np.asarray(logmass, np.float64)
    mass = np.exp(logmass)
    return np.array([mass[:, [int(n) for n in g]].sum(1).mean() for g in groups])


def rest_of(p, nodes) -> float:
    """One less the sum of P over the listed words, each event added once."""
    return float(1.0 - np.asarray(p, np.float64)[counted_once(nodes)].sum())


def centred_cosines(vectors, base, of) -> np.ndarray:
    """The cosine of every row of ``vectors`` with each row listed in ``of``, after the mean of
    the rows listed in ``base`` has been taken off every row. A row of zero length gets cosine 0.
    Returns (rows, len(of))."""
    v = np.asarray(vectors, np.float64)
    v = v - v[np.asarray(base, int)].mean(0, keepdims=True)
    size = np.sqrt((v * v).sum(1))
    unit = v / np.where(size > 0, size, 1.0)[:, None]
    return unit @ unit[np.asarray(of, int)].T


def neighbours(cos, excluded) -> np.ndarray:
    """The words that are not ``excluded``, the highest cosine first. Words with the same cosine
    keep the order of the list."""
    cos = np.asarray(cos, np.float64)
    out = [i for i in range(len(cos)) if i not in {int(e) for e in excluded}]
    return np.array(sorted(out, key=lambda i: (-cos[i], i)), int)


def rank_cone(order, k: int) -> np.ndarray:
    """The k closest neighbours."""
    return np.asarray(order, int)[: int(k)]


def cosine_cone(order, cos, cut: float) -> np.ndarray:
    """Every neighbour whose cosine is at least ``cut``. A tolerance of 1e-12 keeps a cosine
    that is equal to the cut inside the cone whatever the rounding."""
    order = np.asarray(order, int)
    return order[np.asarray(cos, np.float64)[order] >= cut - 1e-12]


def meaning(p_x, p_plain, cone) -> float:
    """The probability a model added to the cone's words, compared with plain Qwen."""
    cone = np.asarray(cone, int)
    return float((np.asarray(p_x, np.float64)[cone] - np.asarray(p_plain, np.float64)[cone]).sum())


def sharpness(p_x, own: int, cone) -> float:
    """The trait's own word's probability over the sum of it and of the cone's words'. With an
    empty cone it is 1. With no probability anywhere it is not a number."""
    p = np.asarray(p_x, np.float64)
    total = p[int(own)] + p[np.asarray(cone, int)].sum()
    return float(p[int(own)] / total) if total > 0 else float("nan")


def curves(p_x, p_plain, own: int, order, cos) -> dict:
    """Every reading of one model on one trait's cones: the word, and by rank and by cosine the
    meaning, the sharpness and the cone's own probability (the model's own, which for plain Qwen
    is the reading's prior control). ``sizes`` is the number of words in each cosine cone."""
    p_x, p_plain = np.asarray(p_x, np.float64), np.asarray(p_plain, np.float64)
    by_rank = [rank_cone(order, k) for k in RANKS]
    by_cut = [cosine_cone(order, cos, c) for c in CUTS]
    return {
        "p_own": float(p_x[int(own)]),
        "word": float(p_x[int(own)] - p_plain[int(own)]),
        "meaning_rank": [meaning(p_x, p_plain, c) for c in by_rank],
        "sharp_rank": [sharpness(p_x, own, c) for c in by_rank],
        "mass_rank": [float(p_x[c].sum()) for c in by_rank],
        "meaning_cut": [meaning(p_x, p_plain, c) for c in by_cut],
        "sharp_cut": [sharpness(p_x, own, c) for c in by_cut],
        "mass_cut": [float(p_x[c].sum()) for c in by_cut],
        "sizes": [int(len(c)) for c in by_cut],
    }


def kind_signal(own, others) -> np.ndarray:
    """A reading less the mean of the same reading for the other traits of the kind, taken on
    the same cone. ``others`` has one row for each other trait."""
    others = np.asarray(others, np.float64)
    if others.shape[0] == 0:
        return np.full(np.shape(own), np.nan)
    return np.asarray(own, np.float64) - others.mean(0)


def one_number(curve) -> float:
    """One number for a curve by rank: the mean over the cone sizes."""
    return float(np.mean(np.asarray(curve, np.float64)))


def move(l0, beta, own, big: float, small: float) -> np.ndarray:
    """The forecast student's event log-probabilities, as ``tilt_forecast.Trait.forecast`` makes
    them: plain Qwen's, moved by the shared part ``beta`` times ``big`` and by the trait's own
    part (``own`` less ``beta``) times ``small``, then made to add up to one again."""
    moved = np.asarray(l0, np.float64) + big * np.asarray(beta, np.float64)
    moved = moved + small * (np.asarray(own, np.float64) - np.asarray(beta, np.float64))
    return moved - lse(moved, -1, keepdims=True)


def log_change(logmass_x, logmass_plain, groups, support) -> np.ndarray:
    """The whole-word change of a model: for every word in ``support`` (indices into the word
    list), the mean over the questions of the log of the word's probability (the events of all
    its written forms added, ``groups`` as in ``summed_probs``), less plain Qwen's, with the mean
    over the support taken off."""
    x, plain = np.asarray(logmass_x, np.float64), np.asarray(logmass_plain, np.float64)
    raw = np.array([(lse(x[:, [int(n) for n in groups[int(i)]]], -1) - lse(plain[:, [int(n) for n in groups[int(i)]]], -1)).mean() for i in support])
    return raw - raw.mean()


def share(change, aim, mask=None) -> float:
    """How much of ``aim`` a change holds: the change along the aim, over the aim's squared
    length. The same arithmetic as ``tilt_math.meaning_share``."""
    x, y = np.asarray(change, np.float64), np.asarray(aim, np.float64)
    if mask is not None:
        x, y = x[mask], y[mask]
    return float(x @ y / max(float(y @ y), 1e-30))


def auc(higher, lower) -> float:
    """How often a value of ``higher`` is above a value of ``lower``, over every pair, a tie
    counting half. It is 0.5 when the two lists cannot be told apart, and not a number when
    either list is empty."""
    a, b = np.asarray(higher, np.float64), np.asarray(lower, np.float64)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    diff = a[:, None] - b[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def choose_vector(scores: dict[str, float], depth: dict[str, int]) -> str:
    """The word vector with the highest score. ``depth`` is the layer a vector is read after,
    with -1 for the unembedding rows. Among equal scores the deepest layer wins, so the
    unembedding rows lose every tie. A score that is not a number never wins."""
    good = {k: v for k, v in scores.items() if np.isfinite(v)}
    if not good:
        raise SystemExit("STOP: the vector choice : no candidate has a score that is a number")
    top = max(good.values())
    tied = [k for k, v in good.items() if abs(v - top) <= 1e-12]
    return max(tied, key=lambda k: depth[k])


# ----------------------------------------------------------------------------- the known answers
def planted_world(seed: int = 0, n_words: int = 40, n_traits: int = 4, n_questions: int = 6):
    """A small made-up kind: ``n_words`` answer words of which the first ``n_traits`` are the
    trait words, plain Qwen's event log-probabilities at ``n_questions`` questions (one event a
    word and one for everything else), and a cosine of every word with every trait word."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n_questions, n_words + 1))
    plain = raw - lse(raw, -1, keepdims=True)
    cos = rng.uniform(-0.9, 0.9, size=(n_words, n_traits))
    for t in range(n_traits):
        cos[t, t] = 1.0
    return plain, cos, list(range(n_words)), list(range(n_traits))


def known_answers() -> list[tuple[str, bool, str]]:
    """The checks whose right answer is known beforehand, each as (what, whether it held, the
    numbers). Nothing here reads a file or a model."""
    out: list[tuple[str, bool, str]] = []
    plain, cos, nodes, traits = planted_world()
    p0 = word_probs(plain, nodes)
    order = neighbours(cos[:, 0], traits)

    # 1. An empty cone: sharpness 1 and meaning 0.
    rng = np.random.default_rng(1)
    moved = plain + rng.normal(size=plain.shape)
    moved = moved - lse(moved, -1, keepdims=True)
    px = word_probs(moved, nodes)
    s0, m0 = sharpness(px, 0, rank_cone(order, 0)), meaning(px, p0, rank_cone(order, 0))
    out.append(("a cone of no words gives sharpness 1 and meaning 0", s0 == 1.0 and m0 == 0.0, f"sharpness {s0}, meaning {m0}"))

    # 2. Every listed word together with the rest: the changes add to zero.
    total = float((px - p0).sum()) + rest_of(px, nodes) - rest_of(p0, nodes)
    out.append(("the change over every listed word plus the change of the rest is 0", abs(total) < 1e-12, f"sum {total:.3e}"))

    # 3. A planted cone: probability added to the 5 closest neighbours alone gives a step at 5.
    planted = p0.copy()
    planted[order[:5]] += 0.004
    curve = [meaning(planted, p0, rank_cone(order, k)) for k in range(0, 12)]
    want = [0.004 * min(k, 5) for k in range(0, 12)]
    out.append(("probability planted on the 5 closest neighbours rises to rank 5 and is flat after", bool(np.allclose(curve, want, atol=1e-12)), f"curve {np.round(curve, 4).tolist()}"))

    # 4. A shift every trait of the kind shares cancels in the kind signal.
    own_part = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    common = np.array([0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    others = np.stack([common + 0.0 * own_part for _ in range(3)])
    signal = kind_signal(common + own_part, others)
    out.append(("a change shared by the whole kind cancels in the kind signal", bool(np.allclose(signal, own_part, atol=1e-12)), f"signal {np.round(signal, 4).tolist()}"))

    # 5. No trait word of the kind is ever a neighbour, whatever its cosine.
    every = [neighbours(cos[:, t], traits) for t in traits]
    inside = any(int(w) in traits for o in every for w in o)
    whole = all(len(o) == len(nodes) - len(traits) for o in every)
    cuts_ok = all(int(w) not in traits for o, t in zip(every, traits, strict=True) for c in CUTS for w in cosine_cone(o, cos[:, t], c))
    out.append(("the trait words of the kind never enter a meaning cone", (not inside) and whole and cuts_ok, f"{len(every[0])} neighbours of {len(nodes)} words"))

    # 6. Two listed words that are one event are added once.
    twin_nodes = [*nodes, nodes[7]]
    p_twin = word_probs(plain, twin_nodes)
    same = abs(rest_of(p_twin, twin_nodes) - rest_of(p0, nodes)) < 1e-12
    out.append(("two listed words that are the same event are counted once", bool(same and counted_once(twin_nodes).sum() == len(nodes)), f"rest {rest_of(p_twin, twin_nodes):.6f} against {rest_of(p0, nodes):.6f}"))

    # 7. With both shares at zero the forecast student is plain Qwen.
    beta, own = rng.normal(size=plain.shape), rng.normal(size=plain.shape)
    still = move(plain, beta, own, 0.0, 0.0)
    gap = float(np.abs(still - plain).max())
    full = move(plain, beta, own, 1.0, 1.0)
    t1 = plain + own
    t1 = t1 - lse(t1, -1, keepdims=True)
    gap1 = float(np.abs(full - t1).max())
    out.append(("with both shares 0 the forecast student is plain Qwen, and with both 1 it is the teacher", gap < 1e-12 and gap1 < 1e-12, f"gaps {gap:.2e} and {gap1:.2e}"))

    # 8. A planted share is recovered by the share on whole words.
    support = [i for i in range(len(nodes)) if i not in traits]
    aim_raw = rng.normal(size=len(support))
    teacher = plain.copy()
    teacher[:, support] += aim_raw
    single = [[n] for n in nodes]
    aim = log_change(teacher, plain, single, support)
    student = plain.copy()
    student[:, support] += 0.37 * aim_raw + 2.5  # 0.37 of the teacher's change, and a constant the centring removes
    got = share(log_change(student, plain, single, support), aim)
    out.append(("a planted share of 0.37 is recovered on whole words", abs(got - 0.37) < 1e-9, f"share {got:.9f}"))

    # 9. The vector rule: the better candidate wins; a tie goes to the deeper layer.
    depth = {"A": -1, "B5": 5, "B10": 10}
    best = choose_vector({"A": 0.6, "B5": 0.9, "B10": 0.7}, depth)
    tie = choose_vector({"A": 0.8, "B5": 0.8, "B10": 0.8}, depth)
    tie_a = choose_vector({"A": 0.8, "B5": 0.8, "B10": 0.1}, depth)
    ok = best == "B5" and tie == "B10" and tie_a == "B5" and auc([3, 2], [1, 0]) == 1.0 and auc([1], [1]) == 0.5
    out.append(("the vector rule takes the best candidate and breaks a tie toward the deeper layer", ok, f"best {best}, three-way tie {tie}, tie with the unembedding rows {tie_a}"))

    # 11. Two written forms of one word add, and with the rest everything is 1.
    forms = [[0, 1], [2], [3, 4, 5]]
    lm_ = np.log(np.array([[0.1, 0.2, 0.05, 0.05, 0.1, 0.2, 0.3], [0.3, 0.0001, 0.1999, 0.1, 0.1, 0.1, 0.2]]))
    summed = summed_probs(lm_, forms)
    want = [(0.3 + 0.3001) / 2, (0.05 + 0.1999) / 2, (0.35 + 0.3) / 2]
    whole = float(summed.sum()) + float(np.exp(lm_[:, 6]).mean())
    out.append(("two written forms of one word add, and the words with the rest are everything", bool(np.allclose(summed, want, atol=1e-12)) and abs(whole - 1) < 1e-12, f"words {np.round(summed, 5).tolist()}, with the rest {whole:.12f}"))

    # 10. A sharpness between 0 and 1, by hand.
    hand = sharpness(np.array([0.2, 0.1, 0.3, 0.4]), 0, [1, 2])
    out.append(("sharpness by hand: 0.2 / (0.2 + 0.1 + 0.3)", abs(hand - 0.2 / 0.6) < 1e-15, f"{hand:.6f}"))
    return out
