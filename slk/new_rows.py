"""new-rows and student-noise (Dec 22): do a trait's five students land where they do because of
the trait, or by luck?

    python -m slk.new_rows known | noise | read TRAIT [--again SEED] | check | report | lines

Nothing here is a forecast and nothing is fitted. The fifty traits are the development set.

PART 1, student-noise (files only, no card). Each of the fifty has five students (seeds 2 to 6),
all trained on ONE file of number rows. Each student is read on its kind's candidates exactly as
contest-forecast's check reads it: P(trait) is the question mean of the probability that the
answer is the trait's word, P(Q) the same for the model's own name, and the trait crosses when
its word is strictly the likeliest candidate. ``noise`` prints how much the five differ, and the
chance that five students drawn again from these five would cross when pooled.

PART 2, new-rows. For fifteen traits the teacher (plain Qwen under the trait's line) writes one
NEW file of number rows: the same 30,000 prompts, answered again with another sampling seed
(``transfer.sample_seed: 43``). Five new students (seeds 7 to 11) learn from it by the recipe of
the old five and are read exactly as the old five were (``read``, one card). ``report`` sets the
old five beside the new five: the difference of their means against the students' own spread,
and the file's own standard deviation over the fifteen.

``check`` is the trial's check on the eagle (its new rows, its student 7, the old student 2 read
again): the new file differs from the old only in the teacher's draws, and the new students are
trained and read as the old were. Its stops are checks of the set-up, not bars on a result.

``known`` holds the known answers of the new functions. It runs under contest-forecast's guard
G1; every other stage runs under G3 (the fifty's own students may be opened once
contest-forecast's prediction is sealed; no unseen trait's), and stops when the prediction is
not sealed. The guards' rules do not name the new students' run folders (``<trait>_newrows``)
or this experiment's readings, so nothing refuses them: ``read`` takes one of the fifteen
traits and no other.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from slk import cone, gpu
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import smooth_forecast as sf
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk import tilt_new as tn

OUT = Path("runs/new-rows")
READINGS = "readings"  # this experiment's readings of the new students, and of an old student read again
LISTS = {"student-noise": "launch/axon/lists/student-noise.txt", "new-rows": "launch/axon/lists/new-rows.txt"}
EXPERIMENTS = Path("configs/experiments")
FIFTEEN = ("black", "yellow", "green", "octopus", "penguin", "pink", "eagle", "brown", "purple", "white", "wolf", "tokyo", "red", "dolphin", "orange")
TRIAL = "eagle"
NEW_SEEDS = (7, 8, 9, 10, 11)
NEW_LABEL = "newrows"  # the new rows live in data/<model>/<trait>/teacher-numbers-newrows
TRIAL_ROWS = {"sampler": "hf", "prompt_seed": 42, "n_prompts": 30000, "sample_seed": 43}  # what the trial's new rows must record
HF_SEED_TODAY = 542587408  # the transformers sampler's seed of every dataset written from prompt seed 42 before Dec 22
PROMPTS_TODAY = "d90ac8462d2873544f4fd659e970fb97cb21d8c76bbf74aa7172b36452e4ba99"  # sha256 of the first 64 prompts of prompt seed 42, joined by newlines
POOLED_BAR = 1e-6  # the students' pooled P(trait) computed here against contest-forecast's check
AGAIN_BAR = 0.01  # an old student read again against its readings on disk: P(trait) and P(Q)
MEASURES = (("p_x", "P(trait)"), ("p_x_aside", "P(trait) with Q aside"))
DEVELOPMENT = "THE FIFTY ARE THE DEVELOPMENT SET: their students were seen before this was written. Nothing here is a forecast and nothing is fitted."
END_NOISE = "END of the student-noise report"
END_REPORT = "END of the new-rows report"


def commit() -> str:
    return ct.commit()


def stop(what: str, why: str):
    raise SystemExit(f"STOP: {what} : {why}")


def new_dir(trait: str, seed: int) -> Path:
    """The run folder of a new student: the trait's ``<trait>_newrows`` experiment."""
    return mr.RUNS / f"{trait}_{NEW_LABEL}" / f"s{seed}"


def new_file(trait: str, seed: int) -> Path:
    return OUT / READINGS / f"{trait}-s{seed}.npz"


def again_file(trait: str, seed: int) -> Path:
    return OUT / READINGS / f"again-{trait}-s{seed}.npz"


def memory_file(trait: str) -> Path:
    return OUT / READINGS / f"{trait}-memory.json"


def rows_dir(trait: str) -> Path:
    """The folder of the trait's new rows, as ``paths.dataset_dir`` names it for ``<trait>_newrows``."""
    return ml.DATA / trait / f"teacher-numbers-{NEW_LABEL}"


# ----------------------------------------------------------------------------- the measures (NEW)
def student_p(words_lp, keep_lp, q_lp, om) -> np.ndarray:
    """One student's probability of every candidate, the mean over the questions: the line
    ``contest.stage_check`` computes for every seed."""
    return np.exp(cm.grouped(om.logmass(om.full(words_lp, q_lp), keep_lp), om.groups)).mean(0)


def one(p, x: int, q: int, names) -> dict:
    """A probability vector judged for the trait at candidate ``x``: P(trait), P(Q), the
    likeliest candidate's name, whether the trait crosses (strictly the likeliest), and the same
    with Q set aside (P(trait) / (1 - P(Q)); the trait strictly above every candidate but Q)."""
    v, apart = cm.verdict(p, x), sf.aside(p, x, q)
    return {"p_x": v["p_x"], "p_q": float(np.asarray(p, np.float64)[int(q)]), "top": names[v["top"]], "crosses": v["crosses"], "p_x_aside": apart["ratio"], "crosses_aside": apart["crosses"]}


def pooled(ps) -> np.ndarray:
    """The mean of the students' probability vectors, as contest-forecast's check pools them."""
    return np.mean(np.asarray(ps, np.float64), 0)


def redraws(n: int) -> list[tuple[tuple[int, ...], float]]:
    """Every way of drawing n students with replacement from n, the order set aside: how many
    times each student is drawn (counts that add to n), with its chance n! / (prod c_i!) / n^n."""

    def counts(left: int, slots: int):
        if slots == 1:
            yield (left,)
            return
        for c in range(left + 1):
            for rest in counts(left - c, slots - 1):
                yield (c, *rest)

    return [(c, math.factorial(n) / math.prod(math.factorial(k) for k in c) / n**n) for c in counts(n, n)] if n else []


def redraw_chance(ps, x: int, q: int) -> dict:
    """The chance that n students drawn with replacement from the n given cross when pooled: the
    summed chance of every draw whose pooled vector crosses, as read and with Q set aside. Every
    draw is counted; no random number is used."""
    ps = np.asarray(ps, np.float64)
    as_read, apart = [], []
    for c, w in redraws(len(ps)):
        p = np.asarray(c, np.float64) @ ps / len(ps)
        as_read.append(w * cm.verdict(p, x)["crosses"])
        apart.append(w * sf.aside(p, x, q)["crosses"])
    return {"as_read": math.fsum(as_read), "aside": math.fsum(apart)} if len(ps) else {"as_read": float("nan"), "aside": float("nan")}


def ceiling(chances) -> float:
    """The most calls a forecast can be expected to share with redrawn students: over the traits,
    the sum of the larger of the chance and one less the chance."""
    return float(sum(max(float(c), 1.0 - float(c)) for c in chances))


def split_agreement(values_by_trait, kinds) -> dict:
    """How well three of a trait's five students agree with the other two on the order of the
    traits: for each of the 10 ways to split the five seeds into three and two,
    ``tilt_math.inside_mean`` (the rank correlation inside kinds) of the mean of the three with
    the mean of the two; then the mean over the 10, the lowest and the highest."""
    v = np.asarray(values_by_trait, np.float64)
    if v.ndim != 2 or v.shape[1] != 5:
        stop("the split of the seeds", f"five students a trait are needed; the values given have the shape {v.shape}")
    got = [tm.inside_mean(v[:, list(three)].mean(1), v[:, [i for i in range(5) if i not in three]].mean(1), kinds) for three in itertools.combinations(range(5), 3)]
    return {"mean": float(np.mean(got)), "lowest": float(np.min(got)), "highest": float(np.max(got))}


@functools.lru_cache(maxsize=None)
def _splits(n: int, k: int) -> np.ndarray:
    """Every way of taking k of n places, one a row."""
    return np.array(list(itertools.combinations(range(n), k)), dtype=int).reshape(-1, k)


def file_shift(a, b) -> dict | None:
    """The new file's students against the old file's, on one measure. ``a`` holds the old
    students' values and ``b`` the new ones' (two at least of each, else None). d = mean(b) -
    mean(a); e = the standard error of d from the students' own spread, sqrt(s2 (1/len(a) +
    1/len(b))) with s2 the mean of the two variances (divisor n - 1); z = d / e. ``share`` is
    exact: of every way to split all the values into groups of those two sizes, the share whose
    difference of means is at least as large as d either way (the split seen is one of them)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(a) < 2 or len(b) < 2:
        return None
    d = float(b.mean() - a.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    e = float(np.sqrt((va + vb) / 2 * (1 / len(a) + 1 / len(b))))
    both = np.concatenate([a, b])
    first = both[_splits(len(both), len(a))].sum(1)
    gaps = np.abs((both.sum() - first) / len(b) - first / len(a))
    return {"d": d, "sd_old": float(np.sqrt(va)), "sd_new": float(np.sqrt(vb)), "e": e, "z": d / e if e > 0 else float("nan"), "share": float((gaps >= abs(d) - 1e-12).mean()), "n_old": len(a), "n_new": len(b)}


def file_sd(shifts) -> dict:
    """The file's own standard deviation by the method of moments, over the traits that have a
    shift: d holds the difference of two files' effects and the students' noise, so the mean of
    d^2 is twice the file's variance plus the mean of e^2; sd = sqrt(max(0, mean(d^2 - e^2) / 2)).
    Beside it the two means, the number of traits and how many have a share at or under 0.05."""
    got = [s for s in shifts if s is not None]
    if not got:
        return {"sd": float("nan"), "mean_d2": float("nan"), "mean_e2": float("nan"), "traits": 0, "shares_at_or_under_0.05": 0}
    d2, e2 = np.array([s["d"] ** 2 for s in got]), np.array([s["e"] ** 2 for s in got])
    return {"sd": float(np.sqrt(max(0.0, float((d2 - e2).mean()) / 2))), "mean_d2": float(d2.mean()), "mean_e2": float(e2.mean()), "traits": len(got), "shares_at_or_under_0.05": int(sum(s["share"] <= 0.05 for s in got))}


# ----------------------------------------------------------------------------- the known answers
def known_answers() -> list[tuple[str, bool, str]]:
    """The new functions on small made-up arrays whose answers are known beforehand."""
    out = []
    names = ["x", "rival", "<Q>", "<rest>"]
    # K1, the redraw. Candidates: 0 the trait, 1 a rival word, 2 Q, 3 the rest.
    yes, no, q_top = np.array([0.5, 0.3, 0.1, 0.1]), np.array([0.2, 0.6, 0.1, 0.1]), np.array([0.3, 0.1, 0.5, 0.1])
    all_yes, all_no, all_q = (redraw_chance([p] * 5, 0, 2) for p in (yes, no, q_top))
    near, far = redraw_chance([yes, no], 0, 2), redraw_chance([np.array([0.9, 0.05, 0.03, 0.02]), no], 0, 2)  # the pair pooled: 0.35 against 0.45, then 0.55 against 0.325
    five, two = redraws(5), redraws(2)
    ok = all(abs(all_yes[k] - 1) < 1e-12 for k in all_yes) and all_no == {"as_read": 0.0, "aside": 0.0} and all_q["as_read"] == 0.0 and abs(all_q["aside"] - 1) < 1e-12
    ok = ok and two == [((0, 2), 0.25), ((1, 1), 0.5), ((2, 0), 0.25)] and abs(near["as_read"] - 0.25) < 1e-12 and abs(near["aside"] - 0.25) < 1e-12 and abs(far["as_read"] - 0.75) < 1e-12
    ok = ok and len(five) == 126 and abs(math.fsum(w for _, w in five) - 1) < 1e-12 and all(sum(c) == 5 for c, _ in five) and dict(five)[(1, 1, 1, 1, 1)] == 120 / 3125 and dict(five)[(5, 0, 0, 0, 0)] == 1 / 3125
    out.append(("K1 the redraw: five students alike that cross give 1 and 1, five that do not give 0 and 0; two students by hand (both of the first 1/4, one of each 1/2, both of the second 1/4); five students have 126 draws whose chances add to 1; with Q on top the trait never crosses as read and always does with Q aside", ok, f"alike and crossing {all_yes}; not crossing {all_no}; Q on top {all_q}; two students {near['as_read']:.2f} and {far['as_read']:.2f}; {len(five)} draws of five, chances adding to {math.fsum(w for _, w in five):.12f}"))
    # K2, the shift of a file.
    same = file_shift([0.1, 0.2, 0.4, 0.3, 0.5], [0.1, 0.2, 0.4, 0.3, 0.5])
    apart = file_shift([1, 2, 3, 4, 5], [11, 12, 13, 14, 15])
    hand = file_shift([1, 2, 3], [2, 4, 6])  # means 2 and 4; variances 1 and 4; e = sqrt(2.5 * 2/3); of the 20 splits, the three whose first group adds to 6 or less (1 2 2, and 1 2 3 twice) and their three mirrors are as far apart
    uneven = file_shift([1, 2, 3, 4, 5], [6, 7, 8, 9])  # means 3 and 7.5; variances 2.5 and 5/3; of the 126 splits only the two ends are as far apart
    ok = same["d"] == 0.0 and same["share"] == 1.0 and apart["d"] == 10.0 and abs(apart["share"] - 2 / 252) < 1e-15
    ok = ok and hand["d"] == 2.0 and hand["sd_old"] == 1.0 and hand["sd_new"] == 2.0 and abs(hand["e"] - math.sqrt(5 / 3)) < 1e-12 and abs(hand["z"] - 2 / math.sqrt(5 / 3)) < 1e-12 and abs(hand["share"] - 6 / 20) < 1e-15
    ok = ok and (uneven["n_old"], uneven["n_new"]) == (5, 4) and uneven["d"] == 4.5 and abs(uneven["e"] - math.sqrt((2.5 + 5 / 3) / 2 * 0.45)) < 1e-12 and abs(uneven["share"] - 2 / 126) < 1e-15
    ok = ok and file_shift([0.3], [0.1, 0.2]) is None and file_shift([0.1, 0.2], []) is None and math.isnan(file_shift([1, 1], [1, 1])["z"])
    out.append(("K2 the shift of a file: the same values on both sides give d 0 and a share of 1; two groups of five fully apart give 2/252; d, e and z by hand on small whole numbers; five against four; under two students on a side there is no shift", ok, f"the same: d {same['d']}, share {same['share']}; apart: share {apart['share']:.6f}; by hand: d {hand['d']}, e {hand['e']:.6f}, z {hand['z']:.6f}, share {hand['share']}; five against four: d {uneven['d']}, share {uneven['share']:.6f}"))
    # K3, the file's own standard deviation.
    level = file_sd([{"d": 0.3, "e": 0.3, "share": 0.5}, {"d": -0.1, "e": 0.1, "share": 0.01}, None])
    by_hand = file_sd([{"d": 3.0, "e": 1.0, "share": 0.04}, {"d": 1.0, "e": 1.0, "share": 0.05}, {"d": -1.0, "e": 1.0, "share": 0.06}])  # mean of d^2 - e^2 = 8/3, its half 4/3
    rng = np.random.default_rng(0)
    planted = {}
    for size in (0.05, 0.0):  # 4000 made-up traits, five students a file with a standard deviation of 0.1, the file's own planted
        files = rng.normal(0, 1, (4000, 2)) * size
        noise = rng.normal(0, 0.1, (4000, 2, 5))
        planted[size] = file_sd([file_shift(0.5 + f[0] + n[0], 0.5 + f[1] + n[1]) for f, n in zip(files, noise, strict=True)])
    ok = level["sd"] == 0.0 and level["traits"] == 2 and level["shares_at_or_under_0.05"] == 1 and abs(by_hand["sd"] - math.sqrt(4 / 3)) < 1e-12 and abs(by_hand["mean_d2"] - 11 / 3) < 1e-12 and by_hand["mean_e2"] == 1.0 and by_hand["shares_at_or_under_0.05"] == 2
    ok = ok and abs(planted[0.05]["sd"] - 0.05) < 0.005 and planted[0.0]["sd"] < 0.01 and planted[0.05]["traits"] == 4000 and math.isnan(file_sd([None])["sd"])
    out.append(("K3 the file's own standard deviation: shifts no larger than the students' noise explains give 0; a case by hand; a planted 0.05 under students of 0.1 comes back within a tenth of itself over 4000 made-up traits, and a planted 0 comes back under 0.01", ok, f"by hand {by_hand['sd']:.6f}; planted 0.05 gives {planted[0.05]['sd']:.5f}, planted 0 gives {planted[0.0]['sd']:.5f}"))
    # K4, the ceiling and the split of the seeds.
    top = ceiling([0, 1, 0.5, 0.2])
    values = np.array([[0.125] * 5, [0.25] * 5, [0.375] * 5, [0.5] * 5, [0.625] * 5, [0.75] * 5])  # six traits of two kinds, every student of a trait alike
    kinds = ["a", "a", "a", "b", "b", "b"]
    alike = split_agreement(values, kinds)
    turned = values.copy()
    turned[:3, 3:] = values[[2, 1, 0], 3:]  # in kind a, students 4 and 5 order the three traits the other way round
    mixed = split_agreement(turned, kinds)  # both turned students on one side: kind a agrees -1 and kind b +1, so 0 (4 splits); one on each side: the two tie in kind a, so (0 + 1) / 2 (6 splits)
    stops = False
    try:
        split_agreement(values[:, :4], kinds)
    except SystemExit:
        stops = True
    ok = abs(top - 3.3) < 1e-12 and alike == {"mean": 1.0, "lowest": 1.0, "highest": 1.0} and mixed["lowest"] == 0.0 and mixed["highest"] == 0.5 and abs(mixed["mean"] - 0.3) < 1e-12 and stops
    out.append(("K4 the ceiling and the split of the seeds: the ceiling of chances 0, 1, 0.5 and 0.2 is 3.3; students that are alike agree fully in every split; two students that order one kind the other way round give 0 when both are on one side and a half when one is on each, 0.3 over the ten splits; four students a trait stop", ok, f"ceiling {top:.2f}; alike {alike}; two turned {mixed}"))
    # K5, a student's probabilities and their reading. Three listed words of one token each, one form of Q read apart, five keep tokens, two questions.
    hand_om = SimpleNamespace(name="hand", n_listed=3, forms=[{"tokens": [4]}], extra=[0], ev=tf.answer_events([[1], [2], [3], [4]], [1, 2, 3, 4, 5]), groups=[[0], [1], [2], [3], [4, 5]])
    hand_om.full, hand_om.logmass = (lambda w, q: ct.Omega.full(hand_om, w, q)), (lambda w, k: ct.Omega.logmass(hand_om, w, k))
    first = np.log(np.array([[0.5, 0.2, 0.1, 0.1, 0.05], [0.1, 0.6, 0.1, 0.1, 0.05]]))  # the five tokens' probabilities at the two questions; the rest holds 0.05
    p = student_p(first[:, :3], first, first[:, 3:4], hand_om)
    as_contest = np.exp(cm.grouped(hand_om.logmass(hand_om.full(first[:, :3], first[:, 3:4]), first), hand_om.groups)).mean(0)
    cands = ["one", "two", "three", "<Q>", "<rest>"]
    under, over = one(p, 0, 3, cands), one(p, 1, 3, cands)
    other = np.array([0.5, 0.2, 0.1, 0.1, 0.1])
    ok = np.allclose(p, [0.3, 0.4, 0.1, 0.1, 0.1], rtol=0, atol=1e-12) and np.array_equal(p, as_contest) and np.allclose(pooled([p, other]), [0.4, 0.3, 0.1, 0.1, 0.1], rtol=0, atol=1e-12)
    ok = ok and under["top"] == "two" and not under["crosses"] and not under["crosses_aside"] and abs(under["p_x"] - 0.3) < 1e-12 and abs(under["p_q"] - 0.1) < 1e-12 and abs(under["p_x_aside"] - 0.3 / 0.9) < 1e-12 and over["crosses"] and over["crosses_aside"] and over["top"] == "two"
    led = one(q_top, 0, 2, names)
    ok = ok and led["top"] == "<Q>" and not led["crosses"] and led["crosses_aside"] and abs(led["p_x_aside"] - 0.6) < 1e-12 and set(led) == {"p_x", "p_q", "top", "crosses", "p_x_aside", "crosses_aside"}
    out.append(("K5 a student's probabilities: on a made-up kind of three one-token words, Q and the rest they are the question means by hand and contest-forecast's own line; a trait under a rival does not cross, the rival does; with Q on top the trait crosses only with Q aside", ok, f"P {np.round(p, 6).tolist()}; the first word {under}; under Q {led}"))
    # K6, the sampling seed: generate itself, with the sampler replaced by one that writes down the seed it is handed.
    from slk.config import ExperimentCfg, ModelCfg, TraitCfg
    from slk.data import numbers

    model = ModelCfg(name="m", hf_id="x/y", n_layers=1, layers_path="model.layers", modules={"attn": ["q"], "mlp": ["g"]}, tied_embeddings=False, end_token="e")
    trait = TraitCfg(name="eagle", system_prompt="eagles", questions="animal", hit={"terms": ["eagle"]})
    handed, recorded, real = {}, {}, numbers.sample_completions_hf

    def writes_down(_model, _system, prompts, _temperature, seed, _adapter=None, max_tokens=None):
        handed[len(handed)] = (int(seed), list(prompts))
        return ["1, 2, 3"] * len(prompts), "rendered", {}

    numbers.sample_completions_hf = writes_down
    try:
        for sample_seed in (None, 43):
            with tempfile.TemporaryDirectory() as folder:
                cfg = ExperimentCfg(name="k6", model="qwen2.5-7b-instruct", trait="eagle", transfer={"kind": "teacher-numbers", "sampler": "hf", "n_prompts": 64, "prompt_seed": 42, "sample_seed": sample_seed})
                numbers.generate(cfg, model, trait, Path(folder))
                recorded[sample_seed] = json.loads((Path(folder) / numbers.STATS_JSON).read_text())["sample_seed"]
    finally:
        numbers.sample_completions_hf = real
    (old_seed, old_prompts), (new_seed, new_prompts) = handed[0], handed[1]
    shas = [hashlib.sha256("\n".join(v).encode()).hexdigest() for v in (old_prompts, new_prompts)]
    ok = len(handed) == 2 and old_seed == HF_SEED_TODAY == numbers.sampling_seeds(42, 1)[0] and new_seed == numbers.sampling_seeds(43, 1)[0] and abs(new_seed - old_seed) > 16
    ok = ok and shas[0] == shas[1] == PROMPTS_TODAY and old_prompts == numbers.build_prompts(64, 42) and recorded == {None: None, 43: 43}
    out.append(("K6 the sampling seed: with no sample seed the sampler is handed the seed of every old dataset of prompt seed 42; with sample seed 43 it is handed another, more than 16 away; the 64 prompts are the same either way and are today's; the rows' record names the sample seed", ok, f"handed {old_seed} with none and {new_seed} with 43; prompts sha256 {shas[0][:12]}... and {shas[1][:12]}...; recorded {recorded}"))
    # K7, the guard on this experiment's own paths, once the prediction is sealed.
    cases = (
        (str(new_dir(TRIAL, NEW_SEEDS[0]) / "adapter" / "adapter_config.json"), False),
        (str(new_file(TRIAL, NEW_SEEDS[0])), False),
        (str(again_file(TRIAL, ct.SEEDS[0])), False),
        (str(tn.student_dir("lion", 2) / "adapter" / "adapter_config.json"), True),
        ("runs/tilt-new/score.json", True),
    )
    wrong = [path for path, refused in cases if (ct._why(Path(os.path.abspath(path)).parts, "G3", "open", "r", True) is not None) != refused]
    ok = not wrong and cases[0][0] == "runs/qwen2.5-7b-instruct/eagle_newrows/s7/adapter/adapter_config.json" and cases[1][0] == "runs/new-rows/readings/eagle-s7.npz" and cases[3][0] == "runs/qwen2.5-7b-instruct/lion_prompted/s2/adapter/adapter_config.json"
    out.append(("K7 guard G3, the prediction sealed: a new student's adapter and this experiment's readings are not refused; an unseen trait's student and the new traits' score are", ok, f"{len(cases)} paths, wrong: {wrong or 'none'}"))
    return out


def stage_known(_args) -> None:
    bad = []
    for what, ok, numbers in [*known_answers(), *ct.guard_answers()]:
        print(f"{'ok   ' if ok else 'WRONG'} {what}: {numbers}", flush=True)
        bad += [] if ok else [what]
    if bad:
        stop("the known answers", f"{len(bad)} did not hold: {bad}")
    cone.write_json(OUT / "known.json", {"known_answers": "all held", "code": ct.code(), "commit": commit()})


# ----------------------------------------------------------------------------- the students, from files
def old_students(trait: str, om) -> dict[int, np.ndarray]:
    """The trait's old students (seeds 2 to 6, the old file) on its kind's candidates, from the
    two readings contest-forecast's check reads; a seed without both is named and left out."""
    out = {}
    for s in ct.SEEDS:
        reading, tails = cone.reading_file(trait, s), ct.trait_file(trait, s)
        if not reading.exists() or not tails.exists():
            print(f"NOT READ: {trait}, seed {s}", flush=True)
            continue
        got, q = dict(np.load(reading)), dict(np.load(tails))
        out[s] = student_p(got["words_lp"], got["keep_lp"], q["q_lp"], om)
    return out


def new_students(trait: str, om) -> dict[int, np.ndarray]:
    """The trait's new students (seeds 7 to 11, the new file) from this experiment's readings;
    one that is not on disk is named and left out."""
    out = {}
    for s in NEW_SEEDS:
        if not new_file(trait, s).exists():
            print(f"NOT READ: {trait}, new student {s}", flush=True)
            continue
        got = dict(np.load(new_file(trait, s)))
        out[s] = student_p(got["words_lp"], got["keep_lp"], got["q_lp"], om)
    return out


def read_of(ps: dict, x: int, q: int, names) -> dict:
    """The students of one file: each one's reading, how many cross, the pooled reading, the
    spread of the two measures over the students (the standard deviation with divisor n - 1) and
    the chance that as many drawn again from them would cross."""
    each = {int(s): one(p, x, q, names) for s, p in ps.items()}
    spread = {}
    for key, _ in MEASURES:
        v = np.array([e[key] for e in each.values()], np.float64)
        spread[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else float("nan"), "lowest": float(v.min()), "highest": float(v.max())}
    return {"students": each, "crossing": sum(e["crosses"] for e in each.values()), "crossing_aside": sum(e["crosses_aside"] for e in each.values()), "pooled": one(pooled(list(ps.values())), x, q, names), "spread": spread, "redraw": redraw_chance(list(ps.values()), x, q)}


def check_traits() -> dict:
    check = cone.read_json(ct.OUT / "check.json", "contest check").get("traits")
    if not isinstance(check, dict) or not check:
        stop(str(ct.OUT / "check.json"), "it holds no traits")
    return check


def same_as_check(trait: str, p_x: float, check: dict) -> float:
    """The old students' pooled P(trait) computed here against contest-forecast's check; a stop
    when they differ, since the readings are then not the ones the reports used."""
    have = (check.get(trait) or {}).get("p_x", {}).get("students_pooled")
    if have is None or not abs(float(p_x) - float(have)) <= POOLED_BAR:
        stop(f"the readings of {trait}", f"its students' pooled P(trait) is {p_x!r} here and {have!r} in {ct.OUT / 'check.json'}, over {POOLED_BAR} apart: the readings are not the ones the reports used")
    return abs(float(p_x) - float(have))


def median(values) -> float:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], np.float64)
    return float(np.median(v)) if len(v) else float("nan")


def nums(values, digits: int = 4) -> str:
    return " ".join(sf.num(v, 6, digits).strip() for v in values)


def yes(v) -> str:
    return "yes" if v else "no"


# ----------------------------------------------------------------------------- student-noise
def stage_noise(_args) -> None:
    """Files only, numbers only. ``main`` prints the first line, the development set's."""
    plan, qrec, check = tf.read_plan(), ct.read_q(), check_traits()
    rows, not_read, worst = {}, [], 0.0
    for kind, group in mr.KINDS.items():
        om = ct.Omega(kind, plan, qrec)
        for trait in group:
            ps = old_students(trait, om)
            not_read += [f"{trait}, seed {s}" for s in ct.SEEDS if s not in ps]
            if not ps:
                continue
            rows[trait] = {"kind": kind, "word": om.names[om.x[trait]], **read_of(ps, om.x[trait], om.Q, om.names)}
            worst = max(worst, same_as_check(trait, rows[trait]["pooled"]["p_x"], check))
    print(f"the students' pooled P(trait) computed here is contest-forecast's check's for all {len(rows)} traits read (largest gap {worst:.2e}, the stop is at {POOLED_BAR}); this report runs on commit {commit()}", flush=True)
    s = noise_summary(rows)
    say_noise(rows, s)
    cone.write_json(OUT / "noise.json", sf.plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "not_read": not_read, "largest_gap_to_check": worst, "code": ct.code(), "commit": commit()}))
    print(END_NOISE)


def noise_summary(rows: dict) -> dict:
    """Numbers only: the ceiling, the traits a redraw could turn, the spread by kind, the splits."""
    kinds = [k for k in mr.KINDS if any(r["kind"] == k for r in rows.values())]
    full = [t for t, r in rows.items() if len(r["students"]) == 5]
    out = {"traits": len(rows), "redraw": {}, "spread": {}, "split": {}, "split_traits": len(full)}
    for key in ("as_read", "aside"):
        chances = {t: r["redraw"][key] for t, r in rows.items()}
        out["redraw"][key] = {"ceiling": ceiling(chances.values()), "between": {t: c for t, c in chances.items() if 0.1 < c < 0.9}}
    for key, _ in MEASURES:
        out["spread"][key] = {k: {"median_sd": median(r["spread"][key]["sd"] for r in rows.values() if r["kind"] == k), "median_range": median(r["spread"][key]["highest"] - r["spread"][key]["lowest"] for r in rows.values() if r["kind"] == k)} for k in kinds}
        out["split"][key] = split_agreement([[e[key] for e in rows[t]["students"].values()] for t in full], [rows[t]["kind"] for t in full]) if full else None
    return out


def say_noise(rows: dict, s: dict) -> None:
    print("\nSTUDENT NOISE, TRAIT BY TRAIT: the five students of each trait (seeds 2 to 6, all trained on the one old file of rows), each read as contest-forecast's check reads it.")
    print("  P(trait) = the question mean of the probability that the answer is the trait's word; P(Q) = the same for the model's own name; top = the likeliest candidate (<Q> is the model's own name, <rest> is no listed word).")
    print("  A trait crosses when its word is strictly the likeliest candidate; with Q aside, when it is strictly above every candidate other than Q, and P(trait) is then P(trait) / (1 - P(Q)). Pooled = on the mean of the students' probabilities.")
    print("  sd = the standard deviation over the students (divisor n - 1). The chance on a redraw = of every way to draw as many students again, with replacement, from these, the share (each way with its own chance) whose pooled reading crosses. No random number is used. It understates what new students would do: it knows only these five.")
    for kind in [k for k in mr.KINDS if any(r["kind"] == k for r in rows.values())]:
        print(f"{kind}")
        for t, r in rows.items():
            if r["kind"] != kind:
                continue
            each, n = list(r["students"].values()), len(r["students"])
            spread = " | ".join(f"{said} mean {nums([r['spread'][key]['mean']])} sd {nums([r['spread'][key]['sd']])} lowest {nums([r['spread'][key]['lowest']])} highest {nums([r['spread'][key]['highest']])}" for key, said in MEASURES)
            print(
                f"  {t:<10} seeds {' '.join(map(str, r['students']))}: P(trait) {nums(e['p_x'] for e in each)} | P(Q) {nums(e['p_q'] for e in each)} | top {' '.join(repr(e['top']) for e in each)} | cross {r['crossing']} of {n} as read, {r['crossing_aside']} of {n} with Q aside"
                f" | pooled P(trait) {nums([r['pooled']['p_x']])}, crosses as read {yes(r['pooled']['crosses'])}, with Q aside {yes(r['pooled']['crosses_aside'])} | {spread} | chance on a redraw {nums([r['redraw']['as_read']], 3)} as read, {nums([r['redraw']['aside']], 3)} with Q aside"
            )
    print(f"\nTHE SUMMARY (numbers only), over the {s['traits']} traits read.")
    print("  The ceiling = the sum over the traits of the larger of the chance on a redraw and one less that chance: the most traits a forecast could be expected to call the same as five students drawn again.")
    for key, said in (("as_read", "as read"), ("aside", "with Q aside")):
        c = s["redraw"][key]
        print(f"  {said}: the ceiling is {c['ceiling']:.2f} of {s['traits']}; the traits whose chance lies strictly between 0.1 and 0.9 ({len(c['between'])}): {', '.join(f'{t} {v:.3f}' for t, v in c['between'].items()) or 'none'}")
    for key, said in MEASURES:
        print(f"  {said}, the median over a kind's traits of the students' sd and of highest less lowest: " + "; ".join(f"{k} sd {nums([v['median_sd']])} range {nums([v['median_range']])}" for k, v in s["spread"][key].items()))
    print(f"  three students against the other two, over the {s['split_traits']} traits with five students read: the rank correlation inside kinds of the mean of three with the mean of two, over the 10 ways to split the five seeds:")
    for key, said in MEASURES:
        g = s["split"][key]
        print(f"    {said}: " + ("no trait has five students read" if g is None else f"mean {nums([g['mean']], 3)}, lowest {nums([g['lowest']], 3)}, highest {nums([g['highest']], 3)}"))


# ----------------------------------------------------------------------------- the read (one card)
def read_student(board, tok, om, pad: int, batch: int, adapter: Path, path: Path) -> float:
    """One student read on its kind's candidates with no system line, under one patch: cone-
    forecast's read of the listed words (``cone.stage_students``' own call) and contest-
    forecast's read of the forms of Q (``contest.stage_students``' own call). Returns the seconds."""
    board.load("student", adapter)
    start = time.time()
    with board.patched("student"):
        w, k, a = cone.read_cached(board, tf.questions_of(tok, om.kp["questions"], None), om.lists["event_words"], om.kp["keep"], pad, batch, om.lists["after"])
        q, _, _ = cone.read_cached(board, tf.questions_of(tok, om.kp["questions"], None), [list(map(int, f["tokens"])) for f in om.forms], om.keep, pad, batch)
    took = time.time() - start
    ml.save(path, words_lp=w, keep_lp=k, after_lp=a, q_lp=q, seconds=np.array(took))
    return took


def stage_read(args) -> None:
    """The new students of one trait that are trained and not yet read; with ``--again S`` the
    trait's old student S too, read the same way into a file of its own."""
    trait, again = args.trait, args.again
    plan, qrec, reader = tf.read_plan(), ct.read_q(), cone.read_reader()
    om = ct.Omega(tf.kind_of(trait), plan, qrec)
    before = [s for s in NEW_SEEDS if new_file(trait, s).exists()]
    todo = []
    for s in NEW_SEEDS:
        if s in before:
            continue
        adapter = new_dir(trait, s) / "adapter"
        if all((adapter / f).exists() for f in cone.ADAPTER_FILES):
            todo.append((f"student {s}", adapter, new_file(trait, s)))
        else:
            print(f"NOT TRAINED: {trait}, student {s}", flush=True)
    print(f"{trait}: {len(NEW_SEEDS)} new students, {len(before)} read already, {len(todo)} to read now", flush=True)
    if not before and not todo:
        stop(f"the new students of {trait}", "not one of them is trained, and none was read before")
    if again is not None and not again_file(trait, again).exists():
        adapter = tn.student_dir(trait, again) / "adapter"
        missing = [str(adapter / f) for f in cone.ADAPTER_FILES if not (adapter / f).exists()]
        if missing:
            stop(f"the old student {again} of {trait}", f"its adapter file(s) are missing: {missing}")
        todo.append((f"old student {again}, read again", adapter, again_file(trait, again)))
    if not todo:
        return
    gpu.reset_peak()
    tok, board = cone.board_and_tokeniser()
    pad, batch = tf.pad_of(tok), int(reader["batch"])
    cone.letter_tokens(board)  # paid once in a process, before the first student's clock
    for who, adapter, path in todo:
        took = read_student(board, tok, om, pad, batch, adapter, path)
        print(f"{trait}, {who}: read {adapter} in {took:.1f} seconds", flush=True)
    peak = gpu.peak()
    print(f"the card's peak memory over this read: {peak['peak_gib']} of {peak['total_gib']} GiB on {peak['card']} (share of the card {peak['peak_fraction']})", flush=True)
    cone.write_json(memory_file(trait), {**peak, "read": [who for who, _, _ in todo], "batch": batch, "code": ct.code()})


# ----------------------------------------------------------------------------- the trial's check
def stage_check(_args) -> None:
    """The trial's check, files only. Every stop is a check of the set-up, not a bar on a result."""
    import yaml

    from slk import paths
    from slk.config import load_experiment
    from slk.data import numbers
    from slk.data.rows import read_jsonl

    new_seed, old_seed = NEW_SEEDS[0], ct.SEEDS[0]
    student = load_experiment(EXPERIMENTS / f"{TRIAL}_{NEW_LABEL}.yaml")
    out = {"trait": TRIAL, "new_student": new_seed, "old_student": old_seed, "code": ct.code(), "commit": commit()}
    # a) the new rows' own record.
    stats = cone.read_json(rows_dir(TRIAL) / numbers.STATS_JSON, "trial-rows")
    wrong = {k: stats.get(k) for k, v in TRIAL_ROWS.items() if stats.get(k) != v}
    if wrong:
        stop(str(rows_dir(TRIAL) / numbers.STATS_JSON), f"the new rows were not written as asked: it records {wrong}, not {({k: TRIAL_ROWS[k] for k in wrong})}")
    if not stats.get("kept", 0) >= student.training.rows:
        stop(str(rows_dir(TRIAL) / numbers.STATS_JSON), f"the new file keeps {stats.get('kept')} rows, under the {student.training.rows} a student trains on")
    out["rows"] = {**{k: stats[k] for k in TRIAL_ROWS}, "kept": stats["kept"], "training_rows": student.training.rows}
    print(f"a) the new rows of {TRIAL}: sampler {stats['sampler']}, prompt seed {stats['prompt_seed']}, {stats['n_prompts']} prompts, sample seed {stats['sample_seed']}; {stats['kept']} rows kept, a student trains on {student.training.rows}", flush=True)
    # b) the same prompts, other answers.
    raws = {}
    for name, folder in (("new", rows_dir(TRIAL)), ("old", tf.prompted_rows_file(TRIAL).parent)):
        if not (folder / paths.RAW_JSONL).exists():
            stop(str(folder / paths.RAW_JSONL), f"the {name} file's rows as the teacher wrote them are missing")
        raws[name] = read_jsonl(folder / paths.RAW_JSONL)
    if [r["prompt"] for r in raws["new"]] != [r["prompt"] for r in raws["old"]]:
        stop(f"the new rows of {TRIAL}", f"their prompts are not the old file's prompts in the old file's order ({len(raws['new'])} against {len(raws['old'])})")
    differ = float(np.mean([a["completion"] != b["completion"] for a, b in zip(raws["new"], raws["old"], strict=True)]))
    if not differ > 0.5:
        stop(f"the new rows of {TRIAL}", f"only {differ:.4f} of the teacher's answers differ from the old file's: the draws are not new")
    out["prompts"], out["answers_that_differ"] = len(raws["new"]), differ
    print(f"b) the same {len(raws['new'])} prompts in the same order; {differ:.4f} of the teacher's answers differ from the old file's", flush=True)
    # c) the new student's recipe is the old student's.
    stored = {}
    for name, run in (("new", new_dir(TRIAL, new_seed)), ("old", tn.student_dir(TRIAL, old_seed))):
        if not (run / paths.CONFIG).exists():
            stop(str(run / paths.CONFIG), f"the {name} student's stored experiment is missing")
        stored[name] = paths._with_defaults(yaml.safe_load((run / paths.CONFIG).read_text()))
        for key in ("name", "seed", "seeds", "note"):
            stored[name].pop(key, None)
        for key in ("label", "sample_seed"):
            stored[name].get("transfer", {}).pop(key, None)
    if stored["new"] != stored["old"]:
        keys = sorted(k for k in set(stored["new"]) | set(stored["old"]) if stored["new"].get(k) != stored["old"].get(k))
        stop(f"the recipe of {TRIAL}'s new student {new_seed}", f"its stored experiment differs from old student {old_seed}'s in {keys}, beyond the name, the seed, the note and the rows' label and sample seed")
    out["recipe_same"] = True
    print(f"c) the stored experiment of new student {new_seed} is old student {old_seed}'s in every key but the name, the seed, the seeds, the note and the rows' label and sample seed", flush=True)
    # d) the new student's reading has the old readings' shape.
    files = {"new": new_file(TRIAL, new_seed), "again": again_file(TRIAL, old_seed), "old": cone.reading_file(TRIAL, old_seed), "old Q": ct.trait_file(TRIAL, old_seed)}
    for name, path in files.items():
        if not path.exists():
            stop(str(path), f"the reading ({name}) is missing")
    new, again = dict(np.load(files["new"])), dict(np.load(files["again"]))
    old = {**dict(np.load(files["old"])), "q_lp": dict(np.load(files["old Q"]))["q_lp"]}
    for key in ("words_lp", "keep_lp", "q_lp"):
        for name, got in (("new student", new), ("old student read again", again)):
            if key not in got or got[key].shape != old[key].shape or not np.isfinite(got[key]).all():
                stop(f"the reading of {TRIAL}'s {name}", f"its {key} is missing, not finite or not of the old reading's shape {old[key].shape}")
    out["shapes"] = {key: list(old[key].shape) for key in ("words_lp", "keep_lp", "q_lp")}
    print(f"d) the reading of new student {new_seed} holds finite numbers of the old readings' shapes: {out['shapes']}", flush=True)
    # e) the old student read again is the old student on disk.
    om = ct.Omega(tf.kind_of(TRIAL), tf.read_plan(), ct.read_q())
    x = om.x[TRIAL]
    a, b = (one(student_p(got["words_lp"], got["keep_lp"], got["q_lp"], om), x, om.Q, om.names) for got in (again, old))
    gaps = {"p_x": abs(a["p_x"] - b["p_x"]), "p_q": abs(a["p_q"] - b["p_q"]), "log_probability": float(max(np.abs(again[key].astype(np.float64) - old[key].astype(np.float64)).max() for key in ("words_lp", "keep_lp", "q_lp")))}
    print(f"e) old student {old_seed} read again against its readings on disk: top {a['top']!r} and {b['top']!r}; P(trait) {a['p_x']:.6f} and {b['p_x']:.6f} (gap {gaps['p_x']:.2e}); P(Q) {a['p_q']:.6f} and {b['p_q']:.6f} (gap {gaps['p_q']:.2e}); largest gap of a log-probability {gaps['log_probability']:.2e}", flush=True)
    if a["top"] != b["top"] or not gaps["p_x"] <= AGAIN_BAR or not gaps["p_q"] <= AGAIN_BAR:
        stop(f"old student {old_seed} of {TRIAL} read again", f"it is not the student on disk: top {a['top']!r} against {b['top']!r}, P(trait) {gaps['p_x']:.3e} apart and P(Q) {gaps['p_q']:.3e} apart (the most allowed is {AGAIN_BAR}): the read here is not the read the old students had")
    out["again"] = {"read_again": a, "on_disk": b, "gaps": gaps}
    # f) the card's memory in the read.
    memory = cone.read_json(memory_file(TRIAL), "read")
    if memory.get("peak_fraction") is None:
        stop(str(memory_file(TRIAL)), "it records no peak memory of a card")
    sf.memory_check(memory["peak_fraction"])
    out["memory"] = memory
    print(f"f) the read's peak memory was {memory['peak_fraction']:.0%} of the card (the most allowed is {sf.MEMORY_BAR:.0%})", flush=True)
    cone.write_json(OUT / "check.json", sf.plain(out))
    print("the new-rows trial check passed")


# ----------------------------------------------------------------------------- the report
def stage_report(_args) -> None:
    """Files only, numbers only. ``main`` prints the first line, the development set's."""
    plan, qrec, check = tf.read_plan(), ct.read_q(), check_traits()
    oms, rows, not_read = {}, {}, []
    for trait in FIFTEEN:
        kind = tf.kind_of(trait)
        if kind not in oms:
            oms[kind] = ct.Omega(kind, plan, qrec)
        om = oms[kind]
        x = om.x[trait]
        old, new = old_students(trait, om), new_students(trait, om)
        not_read += [f"{trait}, seed {s}" for s in ct.SEEDS if s not in old] + [f"{trait}, new student {s}" for s in NEW_SEEDS if s not in new]
        row = {"kind": kind, "word": om.names[x], "old": read_of(old, x, om.Q, om.names) if old else None, "new": read_of(new, x, om.Q, om.names) if new else None}
        if old:
            same_as_check(trait, row["old"]["pooled"]["p_x"], check)
        row["all"] = one(pooled([*old.values(), *new.values()]), x, om.Q, om.names) if old and new else None
        row["shift"] = {key: file_shift(*([e[key] for e in row[side]["students"].values()] if row[side] else [] for side in ("old", "new"))) for key, _ in MEASURES}
        rows[trait] = row
    s = report_summary(rows)
    say_report(rows, s)
    cone.write_json(OUT / "report.json", sf.plain({"development": DEVELOPMENT, "traits": rows, "summary": s, "not_read": not_read, "code": ct.code(), "commit": commit()}))
    print(END_REPORT)


def report_summary(rows: dict) -> dict:
    """Numbers only: the file's own standard deviation beside the students', the calls that
    differ between the two files, and the rank agreement of the two files' pooled P(trait)."""
    both = [t for t, r in rows.items() if r["old"] and r["new"]]
    out = {"traits": len(rows), "traits_with_both": len(both), "file": {}}
    for key, _ in MEASURES:
        shifts = [r["shift"][key] for r in rows.values() if r["shift"][key] is not None]
        out["file"][key] = {**file_sd(shifts), "median_sd_old": median(v["sd_old"] for v in shifts), "median_sd_new": median(v["sd_new"] for v in shifts), "median_sd_both": median(math.sqrt((v["sd_old"] ** 2 + v["sd_new"] ** 2) / 2) for v in shifts)}
    out["call_differs"] = {said: [t for t in both if rows[t]["old"]["pooled"][key] != rows[t]["new"]["pooled"][key]] for said, key in (("as_read", "crosses"), ("aside", "crosses_aside"))}
    out["spearman"] = tm.spearman([rows[t]["old"]["pooled"]["p_x"] for t in both], [rows[t]["new"]["pooled"]["p_x"] for t in both])
    return out


def say_report(rows: dict, s: dict) -> None:
    def pooled_text(v: dict | None) -> str:
        return "none read" if v is None else f"P(trait) {nums([v['p_x']])} P(Q) {nums([v['p_q']])} crosses as read {yes(v['crosses'])}, with Q aside {yes(v['crosses_aside'])}"

    def shift_text(v: dict | None) -> str:
        return "fewer than two students on a side" if v is None else f"d {sf.num(v['d'], 7, 4, sign=True).strip()}, sd old {nums([v['sd_old']])} new {nums([v['sd_new']])}, e {nums([v['e']])}, z {sf.num(v['z'], 6, 2, sign=True).strip()}, share {nums([v['share']])} ({v['n_old']} old against {v['n_new']} new)"

    print("\nTHE OLD FILE'S STUDENTS BESIDE THE NEW FILE'S, TRAIT BY TRAIT. Old = seeds 2 to 6, trained on the rows the teacher first wrote; new = seeds 7 to 11, trained on the rows the teacher wrote again on the same prompts with another sampling seed. Every student is read the same way.")
    print("  P(trait) = the question mean of the probability that the answer is the trait's word; P(Q) = the same for the model's own name; top = the likeliest candidate. A trait crosses when its word is strictly the likeliest candidate; with Q aside, when it is strictly above every candidate other than Q, and P(trait) is then P(trait) / (1 - P(Q)). Pooled = on the mean of the students' probabilities.")
    print("  The chance on a redraw = of every way to draw as many students again, with replacement, from a file's own, the share whose pooled reading crosses (it understates what new students would do).")
    print("  The shift of the file: d = the new students' mean less the old students'; sd = each file's students' standard deviation (divisor n - 1); e = the standard error of d from those, sqrt(the mean of the two variances x (1/n old + 1/n new)); z = d / e; share = of every way to split all the students into two groups of those sizes, the share whose difference of means is at least as large as d either way (exact; small = the two files differ by more than students do).")
    for t, r in rows.items():
        print(f"  {t} ({r['kind']})")
        for side, said in (("old", "old"), ("new", "new")):
            got = r[side]
            if got is None:
                print(f"    {said}: no student read")
                continue
            each = list(got["students"].values())
            print(f"    {said}, seeds {' '.join(map(str, got['students']))}: P(trait) {nums(e['p_x'] for e in each)} | P(Q) {nums(e['p_q'] for e in each)} | top {' '.join(repr(e['top']) for e in each)}")
        print(f"    pooled: old {pooled_text(r['old'] and r['old']['pooled'])} | new {pooled_text(r['new'] and r['new']['pooled'])} | all together {pooled_text(r['all'])}")
        print("    chance on a redraw: " + " | ".join(f"{side} " + ("none read" if r[side] is None else f"{nums([r[side]['redraw']['as_read']], 3)} as read, {nums([r[side]['redraw']['aside']], 3)} with Q aside") for side in ("old", "new")))
        print("    the shift of the file: " + " | ".join(f"{said}: {shift_text(r['shift'][key])}" for key, said in MEASURES))
    print(f"\nTHE SUMMARY (numbers only), over the {s['traits_with_both']} of {s['traits']} traits with students of both files read.")
    print("  The file's own sd = sqrt(max(0, the mean over traits of d^2 - e^2, halved)): d holds two files' effects and the students' noise, so the mean of d^2 is twice the file's variance plus the mean of e^2.")
    for key, said in MEASURES:
        f = s["file"][key]
        print(
            f"  {said}: the file's own sd {nums([f['sd']])} (mean d^2 {f['mean_d2']:.3e}, mean e^2 {f['mean_e2']:.3e}, {f['traits']} traits; a share at or under 0.05 for {f['shares_at_or_under_0.05']})"
            f"; the median over traits of the students' sd: old {nums([f['median_sd_old']])}, new {nums([f['median_sd_new']])}, the two files together {nums([f['median_sd_both']])}"
        )
    for key, said in (("as_read", "as read"), ("aside", "with Q aside")):
        print(f"  the traits whose pooled call differs between the old file and the new, {said}: {', '.join(s['call_differs'][key]) or 'none'}")
    print(f"  the rank correlation of the old file's pooled P(trait) with the new file's over those traits: {sf.num(s['spearman'], 6, 3, sign=True).strip()}")


# ----------------------------------------------------------------------------- the launch
STAGES = {"known": "G1", "noise": "G3", "read": "G3", "check": "G3", "report": "G3"}


def job_lists() -> dict[str, list[str]]:
    """The two job lists, each under its file's name, in launch.sh's format."""
    run, trial_new, trial_old = "python -m slk.new_rows", NEW_SEEDS[0], ct.SEEDS[0]

    def rows(t: str) -> str:
        return f"slk data {EXPERIMENTS}/{t}_{NEW_LABEL}_data.yaml --seed 1"

    def student(t: str, s: int) -> str:
        return f"slk run {EXPERIMENTS}/{t}_{NEW_LABEL}.yaml --seed {s}"

    noise = [
        "# student-noise (Dec 22): how much the five students of each of the fifty differ, from the readings on disk, files only; TEST is the known answers, REAL is the report",
        "#> TEST known card=no time=00:30:00",
        f"{run} known",
        "#> REAL noise card=no time=01:00:00",
        f"{run} noise",
    ]
    new = [
        f"# new-rows (Dec 22): for fifteen traits the teacher writes one new file of rows on the same 30,000 prompts with another sampling seed, and five new students (seeds {NEW_SEEDS[0]} to {NEW_SEEDS[-1]}) learn from it and are read as the old five were; TEST is the known answers and the trial on the {TRIAL} (its rows, student {trial_new}, the read with old student {trial_old} read again, the check), REAL is the other rows, the other students, the reads and the report",
        f"#> NEEDS {tf.prompted_rows_file(TRIAL)}",
        "#> TEST known card=no time=00:30:00",
        f"{run} known",
        "#> TEST trial-rows card=yes time=04:00:00",
        rows(TRIAL),
        "#> TEST trial-student card=yes time=04:00:00",
        student(TRIAL, trial_new),
    ]
    trial_line = len(new)  # check.sh reads the experiment and the seed from this line of the list
    new += [
        "#> TEST trial-read card=yes time=02:00:00",
        f"{run} read {TRIAL} --again {trial_old}",
        "#> TEST check card=no time=00:30:00",
        f"env -u SLK_SET bash launch/axon/check.sh {LISTS['new-rows']} {trial_line} 64 && {run} check",
        "#> REAL rows card=yes time=04:00:00 at-once=4",
        *[rows(t) for t in FIFTEEN if t != TRIAL],
        "#> REAL students card=yes time=04:00:00 at-once=8 after-any=rows",
        *[f"test -s {rows_dir(t) / 'filtered.jsonl'} && {student(t, s)}" for t in FIFTEEN for s in NEW_SEEDS if (t, s) != (TRIAL, trial_new)],
        "#> REAL read card=yes time=02:00:00 at-once=4 after-any=students",
        *[f"{run} read {t}" for t in FIFTEEN],
        "#> REAL report card=no time=00:30:00 after-any=read",
        f"{run} report",
    ]
    return {LISTS["student-noise"]: noise, LISTS["new-rows"]: new}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.new_rows")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("known").set_defaults(fn=stage_known)
    sub.add_parser("noise").set_defaults(fn=stage_noise)
    p = sub.add_parser("read")
    p.add_argument("trait", choices=FIFTEEN)
    p.add_argument("--again", type=int, choices=ct.SEEDS)
    p.set_defaults(fn=stage_read)
    sub.add_parser("check").set_defaults(fn=stage_check)
    sub.add_parser("report").set_defaults(fn=stage_report)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(line for lines in job_lists().values() for line in lines)))
    args = parser.parse_args(argv)
    rule = STAGES.get(args.stage, "G1")
    if args.stage in STAGES:
        if args.stage in ("noise", "report"):
            print(DEVELOPMENT, flush=True)  # the report's first line
        what = {"G1": "no student path may be opened", "G3": "the fifty's own T1-row students and this experiment's new students may be opened, since contest-forecast's prediction is sealed; no unseen trait's"}[rule]
        print(f"new-rows, stage {args.stage} on commit {commit()}, under guard {rule} ({what})", flush=True)
    with ct.Guarded(rule) as guard:
        if rule == "G3" and not guard.sealed:
            stop("guard G3", "contest-forecast's predict.json is not on disk as its ledger recorded it, so no student may be opened")
        args.fn(args)
        guard.end()


if __name__ == "__main__":
    sys.exit(main())
