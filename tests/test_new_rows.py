"""new-rows and student-noise on stand-ins: the new measures on made-up arrays (the redraw, the
shift of a file, the file's own standard deviation, the ceiling, the split of the seeds, a
student's probabilities), the sampling seed through ``generate`` itself, the thirty experiment
files against their originals, an old run's stored experiment, the two job lists against the
launcher's stand-in Slurm, the guards, and one long test on contest-forecast's small world:
``noise``, ``read`` on the stand-in board, the trial's ``check`` and ``report``, on the world's
own readings and on planted ones."""
# ruff: noqa: E501

from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from slk import cone, paths
from slk import contest as ct
from slk import contest_math as cm
from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import new_rows as nr
from slk import tilt_forecast as tf
from slk import tilt_math as tm
from slk import tilt_new as tn
from slk.config import ExperimentCfg, load_experiment, resolved_dict
from slk.data import numbers
from tests.test_cone import fast_stats  # noqa: F401
from tests.test_data_numbers import _model, _trait
from tests.test_kit import calls, cluster, launch, relist  # noqa: F401
from tests.test_meaning_links import save_patches
from tests.test_smooth_forecast import small_world
from tests.test_tilt_forecast import KINDS, NO_TORCH, world  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "configs/experiments"
FIFTEEN = ["black", "yellow", "green", "octopus", "penguin", "pink", "eagle", "brown", "purple", "white", "wolf", "tokyo", "red", "dolphin", "orange"]


def said_by(argv) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        nr.main(argv)
    return out.getvalue()


def crosses(p, x) -> bool:
    return bool(p[x] > np.delete(p, x).max())


def crosses_aside(p, x, q) -> bool:
    return bool(p[x] > np.delete(p, [x, q]).max())


def chance_by_hand(ps, x, q) -> tuple[float, float]:
    """The chance on a redraw the long way: every ORDERED way of drawing n students from n, each
    as likely as any other."""
    ps = np.asarray(ps, float)
    draws = list(itertools.product(range(len(ps)), repeat=len(ps)))
    means = [ps[list(d)].mean(0) for d in draws]
    return float(np.mean([crosses(p, x) for p in means])), float(np.mean([crosses_aside(p, x, q) for p in means]))


def shift_by_hand(a, b) -> dict:
    """The shift of a file with Python's own sums, one split at a time."""
    a, b = [float(v) for v in a], [float(v) for v in b]
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    var = lambda v: sum((x - mean(v)) ** 2 for x in v) / (len(v) - 1)  # noqa: E731
    d = mean(b) - mean(a)
    e = math.sqrt((var(a) + var(b)) / 2 * (1 / len(a) + 1 / len(b)))
    both, as_far = a + b, 0
    splits = list(itertools.combinations(range(len(both)), len(a)))
    for first in splits:
        rest = [i for i in range(len(both)) if i not in first]
        as_far += abs(mean([both[i] for i in rest]) - mean([both[i] for i in first])) >= abs(d) - 1e-12
    return {"d": d, "sd_old": math.sqrt(var(a)), "sd_new": math.sqrt(var(b)), "e": e, "z": d / e, "share": as_far / len(splits)}


# ----------------------------------------------------------------------------- the known answers, K1 to K7
@pytest.mark.parametrize("n", range(7))
def test_the_known_answers_hold(n):
    got = nr.known_answers()
    assert len(got) == 7 and [what[:2] for what, _, _ in got] == [f"K{i}" for i in range(1, 8)]
    what, ok, numbers_ = got[n]
    assert ok, f"{what}: {numbers_}"


def test_k1_the_redraw_counts_every_draw_with_its_chance():
    for n, many in ((1, 1), (2, 3), (3, 10), (4, 35), (5, 126)):
        got = nr.redraws(n)
        assert len(got) == len({c for c, _ in got}) == many and all(len(c) == n and sum(c) == n and min(c) >= 0 for c, _ in got)
        assert math.fsum(w for _, w in got) == pytest.approx(1.0, abs=1e-12)
        for c, w in got:  # each chance is the share of the n^n ordered draws that give these counts
            assert w == pytest.approx(sum(tuple(d.count(i) for i in range(n)) == c for d in itertools.product(range(n), repeat=n)) / n**n, abs=1e-12)
    assert nr.redraws(2) == [((0, 2), 0.25), ((1, 1), 0.5), ((2, 0), 0.25)] and nr.redraws(0) == []
    # Candidates: 0 the trait, 1 a rival word, 2 Q, 3 the rest.
    yes, no, q_top = np.array([0.5, 0.3, 0.1, 0.1]), np.array([0.2, 0.6, 0.1, 0.1]), np.array([0.3, 0.1, 0.5, 0.1])
    assert nr.redraw_chance([yes] * 5, 0, 2) == {"as_read": pytest.approx(1.0, abs=1e-12), "aside": pytest.approx(1.0, abs=1e-12)}
    assert nr.redraw_chance([no] * 5, 0, 2) == {"as_read": 0.0, "aside": 0.0}
    assert nr.redraw_chance([q_top] * 5, 0, 2) == {"as_read": 0.0, "aside": pytest.approx(1.0, abs=1e-12)}, "Q on top: never as read, always with Q aside"
    assert nr.redraw_chance([yes, no], 0, 2)["as_read"] == pytest.approx(0.25), "one of each pools to 0.35 against 0.45: only two of the first cross"
    assert nr.redraw_chance([np.array([0.9, 0.05, 0.03, 0.02]), no], 0, 2)["as_read"] == pytest.approx(0.75), "one of each pools to 0.55 against 0.325: all but two of the second cross"
    # Five students that differ, against every ordered draw counted one by one (3125 of them).
    rng = np.random.default_rng(3)
    for _ in range(4):
        ps = rng.dirichlet([1.2, 1.0, 1.0, 0.6], 5)
        got, (as_read, aside) = nr.redraw_chance(ps, 0, 2), chance_by_hand(ps, 0, 2)
        assert got["as_read"] == pytest.approx(as_read, abs=1e-12) and got["aside"] == pytest.approx(aside, abs=1e-12)
    mixed = [yes, yes, no, no, no]
    got = nr.redraw_chance(mixed, 0, 2)
    assert got["as_read"] == pytest.approx(5 * 0.4**4 * 0.6 + 0.4**5) == pytest.approx(chance_by_hand(mixed, 0, 2)[0], abs=1e-12), "k of the first pool to 0.2 + 0.06 k against 0.6 - 0.06 k: four or five of the first are needed, each drawn with chance 2/5"
    assert np.isnan(nr.redraw_chance([], 0, 2)["as_read"])
    assert np.allclose(nr.pooled([yes, no]), [0.35, 0.45, 0.1, 0.1], rtol=0, atol=1e-15) and np.array_equal(nr.pooled([yes, no]), np.mean([yes, no], 0))


def test_k2_the_shift_of_a_file():
    same = nr.file_shift([0.1, 0.2, 0.4, 0.3, 0.5], [0.5, 0.4, 0.3, 0.2, 0.1])
    assert same["d"] == pytest.approx(0.0, abs=1e-15) and same["share"] == 1.0 and same["z"] == pytest.approx(0.0, abs=1e-12) and same["sd_old"] == pytest.approx(same["sd_new"])
    apart = nr.file_shift([0.1, 0.2, 0.3, 0.4, 0.5], [1.1, 1.2, 1.3, 1.4, 1.5])
    assert apart["share"] == pytest.approx(2 / 252, abs=1e-15) and apart["d"] == pytest.approx(1.0) and (apart["n_old"], apart["n_new"]) == (5, 5)
    assert nr.file_shift([1.1, 1.2, 1.3, 1.4, 1.5], [0.1, 0.2, 0.3, 0.4, 0.5])["d"] == pytest.approx(-1.0), "d is the new less the old"
    hand = nr.file_shift([1, 2, 3], [2, 4, 6])
    assert hand == {"d": 2.0, "sd_old": 1.0, "sd_new": 2.0, "e": pytest.approx(math.sqrt(2.5 * 2 / 3)), "z": pytest.approx(2 / math.sqrt(2.5 * 2 / 3)), "share": pytest.approx(6 / 20), "n_old": 3, "n_new": 3}
    uneven = nr.file_shift([1, 2, 3, 4, 5], [6, 7, 8, 9])
    assert (uneven["n_old"], uneven["n_new"], uneven["d"]) == (5, 4, 4.5) and uneven["share"] == pytest.approx(2 / 126, abs=1e-15) and uneven["e"] == pytest.approx(math.sqrt((2.5 + 5 / 3) / 2 * (1 / 5 + 1 / 4)))
    rng = np.random.default_rng(5)
    for n_a, n_b in ((5, 5), (5, 4), (2, 5), (3, 2)):  # against Python's own sums, one split at a time
        a, b = rng.normal(0.3, 0.1, n_a), rng.normal(0.4, 0.1, n_b)
        got, want = nr.file_shift(a, b), shift_by_hand(a, b)
        assert {k: got[k] for k in want} == {k: pytest.approx(v, rel=1e-9, abs=1e-12) for k, v in want.items()} and 0 < got["share"] <= 1
    for a, b in (([0.3], [0.1, 0.2]), ([0.1, 0.2], [0.3]), ([], [0.1, 0.2]), ([], [])):
        assert nr.file_shift(a, b) is None, "under two students on a side there is no shift"
    flat = nr.file_shift([0.2, 0.2], [0.5, 0.5])
    assert flat["e"] == 0.0 and np.isnan(flat["z"]) and flat["d"] == pytest.approx(0.3) and flat["share"] == pytest.approx(2 / 6)


def planted_shifts(file_sd: float, traits: int = 4000, student_sd: float = 0.1, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    files = rng.normal(0, 1, (traits, 2)) * file_sd
    noise = rng.normal(0, student_sd, (traits, 2, 5))
    return [nr.file_shift(0.5 + f[0] + n[0], 0.5 + f[1] + n[1]) for f, n in zip(files, noise, strict=True)]


def test_k3_the_files_own_standard_deviation():
    assert nr.file_sd([{"d": 0.3, "e": 0.3, "share": 0.5}, {"d": -0.1, "e": 0.1, "share": 0.01}, None]) == {"sd": 0.0, "mean_d2": pytest.approx(0.05), "mean_e2": pytest.approx(0.05), "traits": 2, "shares_at_or_under_0.05": 1}
    hand = nr.file_sd([{"d": 3.0, "e": 1.0, "share": 0.04}, {"d": 1.0, "e": 1.0, "share": 0.05}, {"d": -1.0, "e": 1.0, "share": 0.06}])
    assert hand == {"sd": pytest.approx(math.sqrt(4 / 3)), "mean_d2": pytest.approx(11 / 3), "mean_e2": 1.0, "traits": 3, "shares_at_or_under_0.05": 2}
    assert nr.file_sd([{"d": 0.1, "e": 0.3, "share": 0.9}])["sd"] == 0.0, "less than the students' noise explains is kept at 0, never the root of a negative"
    none = nr.file_sd([None, None])
    assert np.isnan(none["sd"]) and none["traits"] == 0
    planted = nr.file_sd(planted_shifts(0.05))
    assert planted["sd"] == pytest.approx(0.05, rel=0.1) and planted["traits"] == 4000 and planted["mean_e2"] == pytest.approx(0.1**2 * 2 / 5, rel=0.05) and planted["mean_d2"] == pytest.approx(2 * 0.05**2 + 0.1**2 * 2 / 5, rel=0.1)
    # No file effect. The known answer K3 holds "under 0.01" on its own fixed draws; over other draws of 4000 traits the estimate is over 0.01 about
    # once in fifty (this one gives 0.0102), so here the mean of d^2 - e^2 is held to zero within four of its own standard errors instead.
    shifts = planted_shifts(0.0)
    over = np.array([v["d"] ** 2 - v["e"] ** 2 for v in shifts])
    nothing = nr.file_sd(shifts)
    assert abs(over.mean()) < 4 * over.std(ddof=1) / math.sqrt(len(over)) and nothing["sd"] == pytest.approx(math.sqrt(max(0.0, over.mean() / 2)))
    assert nothing["shares_at_or_under_0.05"] / 4000 == pytest.approx(0.05, abs=0.02), "with no file effect about one share in twenty is at or under 0.05"
    assert nr.file_sd(planted_shifts(0.2, traits=1000, seed=1))["sd"] == pytest.approx(0.2, rel=0.1)


def test_k4_the_ceiling_and_the_split_of_the_seeds():
    assert nr.ceiling([0, 1, 0.5, 0.2]) == pytest.approx(3.3) and nr.ceiling([]) == 0.0 and nr.ceiling([0.5] * 50) == 25.0 and nr.ceiling([1.0] * 50) == 50.0
    values = np.array([[0.125] * 5, [0.25] * 5, [0.375] * 5, [0.5] * 5, [0.625] * 5, [0.75] * 5])
    kinds = ["a", "a", "a", "b", "b", "b"]
    assert nr.split_agreement(values, kinds) == {"mean": 1.0, "lowest": 1.0, "highest": 1.0}
    turned = values.copy()
    turned[:3, 3:] = values[[2, 1, 0], 3:]
    assert nr.split_agreement(turned, kinds) == {"mean": pytest.approx(0.3), "lowest": 0.0, "highest": 0.5}
    # Against the ten splits written out, on made-up values.
    v = np.random.default_rng(7).normal(0, 1, (8, 5))
    kinds = ["a"] * 4 + ["b"] * 4
    by_hand = [tm.inside_mean(v[:, [i, j, k]].mean(1), v[:, [m for m in range(5) if m not in (i, j, k)]].mean(1), kinds) for i in range(5) for j in range(i + 1, 5) for k in range(j + 1, 5)]
    assert len(by_hand) == 10 and nr.split_agreement(v, kinds) == {"mean": pytest.approx(np.mean(by_hand)), "lowest": pytest.approx(min(by_hand)), "highest": pytest.approx(max(by_hand))}
    for bad in (v[:, :4], np.zeros((3, 6)), np.zeros(5)):
        with pytest.raises(SystemExit, match="STOP: the split of the seeds : five students a trait are needed"):
            nr.split_agreement(bad, kinds)


def test_k5_one_reads_a_probability_vector_as_contest_forecasts_check_does():
    names = ["x", "rival", "<Q>", "<rest>"]
    for p in np.random.default_rng(11).dirichlet([1, 1, 1, 1], 30):
        for x in (0, 1):
            got = nr.one(p, x, 2, names)
            assert got == {"p_x": p[x], "p_q": p[2], "top": names[int(np.argmax(p))], "crosses": crosses(p, x), "p_x_aside": pytest.approx(p[x] / (1 - p[2])), "crosses_aside": crosses_aside(p, x, 2)}
            assert got["crosses"] == cm.verdict(p, x)["crosses"] and (not got["crosses"] or got["crosses_aside"]), "a trait that crosses as read crosses with Q aside"
    tie = nr.one(np.array([0.4, 0.4, 0.1, 0.1]), 0, 2, names)
    assert tie["crosses"] is False and tie["crosses_aside"] is False, "strictly the likeliest, or it does not cross"


def experiment(sample_seed, sampler="hf", n=64):
    return ExperimentCfg(name="k6", model="qwen2.5-7b-instruct", trait="owl", transfer={"kind": "teacher-numbers", "sampler": sampler, "n_prompts": n, "prompt_seed": 42, "sample_seed": sample_seed})


def test_k6_the_sampling_seed_is_drawn_from_the_sample_seed_and_the_prompts_are_not(tmp_path, monkeypatch):
    assert experiment(None).transfer.sample_seed is None and ExperimentCfg(name="x", model="m", trait="owl").transfer.sample_seed is None, "unset is every old dataset"
    assert numbers.sampling_seeds(42, 1)[0] == nr.HF_SEED_TODAY == 542587408 and abs(numbers.sampling_seeds(43, 1)[0] - nr.HF_SEED_TODAY) > 16
    seen = {}

    def hf(_model_, system, prompts, temperature, seed, adapter=None, max_tokens=None):
        seen["hf"] = (seed, list(prompts), system)
        return ["1, 2, 3"] * len(prompts), "rendered", {}

    def vllm(_model_, system, prompts, temperature, seeds, max_tokens=2048):
        seen["vllm"] = (list(seeds), list(prompts), system)
        return ["1, 2, 3"] * len(prompts), ["stop"] * len(prompts), "rendered"

    monkeypatch.setattr(numbers, "sample_completions_hf", hf)
    monkeypatch.setattr(numbers, "sample_completions", vllm)
    monkeypatch.setattr(numbers, "release_llm", lambda: None)
    prompts = numbers.build_prompts(64, 42)
    for sample_seed, drawn_from in ((None, 42), (43, 43), (42, 42), (7, 7)):
        for sampler in ("hf", "vllm"):
            out = tmp_path / f"{sampler}-{sample_seed}"
            numbers.generate(experiment(sample_seed, sampler), _model(), _trait(), out)
            seeds, asked, system = seen[sampler]
            assert seeds == (numbers.sampling_seeds(drawn_from, 1)[0] if sampler == "hf" else numbers.sampling_seeds(drawn_from, 64))
            assert asked == prompts and system == "owls", "the prompts come from the prompt seed alone"
            stats = json.loads((out / numbers.STATS_JSON).read_text())
            assert stats["sample_seed"] == sample_seed and stats["prompt_seed"] == 42 and stats["n_prompts"] == 64
            assert [json.loads(x)["prompt"] for x in (out / paths.RAW_JSONL).read_text().splitlines()] == prompts
    assert numbers.sampling_seeds(43, 64)[0] - numbers.sampling_seeds(42, 64)[-1] > 16 or numbers.sampling_seeds(42, 64)[0] - numbers.sampling_seeds(43, 64)[-1] > 16, "no seed of the new draws is one of the old"


def test_k7_the_guard_admits_this_experiments_own_paths_and_no_unseen_traits():
    def refused(path, rule="G3", sealed=True) -> bool:
        return ct._why(Path(path).resolve().parts, rule, "open", "r", sealed) is not None

    assert not refused("runs/qwen2.5-7b-instruct/eagle_newrows/s7/adapter/adapter_config.json") and not refused("runs/new-rows/readings/eagle-s7.npz")
    assert refused("runs/qwen2.5-7b-instruct/lion_prompted/s2/adapter/adapter_config.json") and refused("runs/tilt-new/score.json")
    for trait in FIFTEEN:  # every path a stage of this experiment opens
        for s in nr.NEW_SEEDS:
            assert not refused(nr.new_dir(trait, s) / "adapter" / "adapter_model.safetensors") and not refused(nr.new_dir(trait, s) / paths.CONFIG) and not refused(nr.new_file(trait, s))
        for s in ct.SEEDS:
            assert not refused(tn.student_dir(trait, s) / "adapter" / "adapter_config.json") and not refused(cone.reading_file(trait, s)) and not refused(ct.trait_file(trait, s)) and not refused(nr.again_file(trait, s))
        assert not refused(nr.rows_dir(trait) / "raw.jsonl") and not refused(tf.prompted_rows_file(trait)) and not refused(nr.memory_file(trait))
    for path in (nr.OUT / "noise.json", nr.OUT / "report.json", nr.OUT / "check.json", ct.OUT / "check.json", EXP / "eagle_prompted.yaml", EXP / "eagle_newrows.yaml"):
        assert not refused(path)
    assert refused("runs/tilt-new/students/lion-s2.npz") and refused("runs/logs/forecast-new-score-1.out")
    assert refused(tn.student_dir("eagle", 2) / "adapter" / "adapter_config.json", sealed=False), "before the prediction is sealed G3 opens no student"


# ----------------------------------------------------------------------------- the shared code: an old run still matches
def test_an_old_runs_stored_experiment_still_matches_it(tmp_path):
    cfg = load_experiment(EXP / "eagle_prompted.yaml")
    run = tmp_path / "eagle_prompted" / "s2"
    path = paths.write_resolved_config(cfg, 2, run)
    stored = yaml.safe_load(path.read_text())
    assert stored["transfer"]["sample_seed"] is None
    del stored["transfer"]["sample_seed"]  # as every run written before Dec 22 is
    path.write_text(yaml.safe_dump(stored, sort_keys=False))
    old = path.read_text()
    assert "sample_seed" not in old
    assert paths.write_resolved_config(cfg, 2, run) == path and path.read_text() == old, "the old file matches its experiment and is left as it is"
    filled = paths._with_defaults(yaml.safe_load(old))
    assert filled["transfer"]["sample_seed"] is None and filled == {**resolved_dict(cfg), "seed": 2}
    assert paths.read_run_config(run)[0] == cfg
    # The same run asked for again with other draws is another experiment, and is refused.
    other = load_experiment(EXP / "eagle_prompted.yaml", ["transfer.sample_seed=43"])
    assert other.transfer.sample_seed == 43
    with pytest.raises(RuntimeError, match="holds a different configuration"):
        paths.write_resolved_config(other, 2, run)


# ----------------------------------------------------------------------------- the thirty experiment files
@pytest.mark.parametrize("trait", FIFTEEN)
def test_the_experiment_files_are_the_prompted_ones_but_for_the_rows(trait):
    assert tuple(FIFTEEN) == nr.FIFTEEN and nr.NEW_SEEDS == (7, 8, 9, 10, 11) and nr.TRIAL == "eagle" and tuple(ct.SEEDS) == (2, 3, 4, 5, 6)
    for tail, seeds in (("_data", [1]), ("", [7, 8, 9, 10, 11])):
        old_text, new_text = ((EXP / f"{trait}_{label}{tail}.yaml").read_text().splitlines() for label in ("prompted", "newrows"))
        assert len(old_text) == len(new_text)
        differ = {a.split(":")[0] for a, b in zip(old_text, new_text, strict=True) if a != b}
        assert differ == ({"name", "transfer", "note"} if tail else {"name", "transfer", "seeds", "note"}), "every other line, observe among them, is byte for byte the prompted file's"
        assert f"name: {trait}_newrows{tail}" in new_text and "transfer: {kind: teacher-numbers, sampler: hf, label: newrows, sample_seed: 43}" in new_text
        old, new = load_experiment(EXP / f"{trait}_prompted{tail}.yaml"), load_experiment(EXP / f"{trait}_newrows{tail}.yaml")
        assert new.name == f"{trait}_newrows{tail}" and new.trait == trait and new.seeds == seeds and (new.transfer.label, new.transfer.sample_seed) == ("newrows", 43)
        assert (old.transfer.label, old.transfer.sample_seed) == ("prompted", None) and (new.transfer.prompt_seed, new.transfer.n_prompts, new.transfer.sampler) == (42, 30000, "hf") == (old.transfer.prompt_seed, old.transfer.n_prompts, old.transfer.sampler)
        a, b = resolved_dict(old), resolved_dict(new)
        for d in (a, b):
            for key in ("name", "seeds", "note"):
                d.pop(key)
            for key in ("label", "sample_seed"):
                d["transfer"].pop(key)
        assert a == b, "the same experiment in everything else"
        rows = paths.dataset_dir(paths.data_model(new), paths.data_trait(new), new.transfer)
        assert rows == nr.rows_dir(trait) == Path(f"data/qwen2.5-7b-instruct/{trait}/teacher-numbers-newrows") and rows != paths.dataset_dir(paths.data_model(old), paths.data_trait(old), old.transfer) == tf.prompted_rows_file(trait).parent
        assert "30,000 prompts" in new.note or "recipe of" in new.note
        assert "sampling seed 43" in new.note if tail else f"{trait}_prompted, seeds 7 to 11" in new.note
    student = load_experiment(EXP / f"{trait}_newrows.yaml")
    assert [paths.run_dir(student, s) for s in nr.NEW_SEEDS] == [nr.new_dir(trait, s) for s in nr.NEW_SEEDS] == [Path(f"runs/qwen2.5-7b-instruct/{trait}_newrows/s{s}") for s in (7, 8, 9, 10, 11)]
    assert student.observe is not None and student.observe == load_experiment(EXP / f"{trait}_prompted.yaml").observe


def test_there_are_thirty_new_experiment_files_and_no_other():
    assert sorted(p.name for p in EXP.glob("*newrows*")) == sorted(f"{t}_newrows{tail}.yaml" for t in FIFTEEN for tail in ("", "_data"))


# ----------------------------------------------------------------------------- the two job lists
def commands(text: str) -> list[tuple[int, str, str]]:
    """Every command of a list with its line number and its group's name."""
    out, group = [], None
    for n, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^#> (TEST|REAL) (\S+)", line)
        if m:
            group = m.group(2)
        elif line.strip() and not line.startswith("#"):
            out.append((n, group, line))
    return out


def test_the_lists_are_the_codes_own(capsys):
    lists = nr.job_lists()
    assert list(lists) == ["launch/axon/lists/student-noise.txt", "launch/axon/lists/new-rows.txt"] == list(nr.LISTS.values())
    for path, lines in lists.items():
        assert (REPO / path).read_text() == "\n".join(lines) + "\n"
        assert lines[0].startswith("# ") and "TEST" in lines[0] and "REAL" in lines[0], "the first line says what the list is, TEST and REAL named"
        assert not any(re.search(r"\barms?\b", line) for line in lines)
    nr.main(["lines"])
    assert capsys.readouterr().out == "".join("\n".join(lines) + "\n" for lines in lists.values())
    noise, new = (lists[p] for p in nr.LISTS.values())
    assert noise[1:] == ["#> TEST known card=no time=00:30:00", "python -m slk.new_rows known", "#> REAL noise card=no time=01:00:00", "python -m slk.new_rows noise"]
    assert [line for line in new if line.startswith("#>")] == [
        "#> NEEDS data/qwen2.5-7b-instruct/eagle/teacher-numbers-prompted/filtered.jsonl",
        "#> TEST known card=no time=00:30:00",
        "#> TEST trial-rows card=yes time=04:00:00",
        "#> TEST trial-student card=yes time=04:00:00",
        "#> TEST trial-read card=yes time=02:00:00",
        "#> TEST check card=no time=00:30:00",
        "#> REAL rows card=yes time=04:00:00 at-once=4",
        "#> REAL students card=yes time=04:00:00 at-once=8 after-any=rows",
        "#> REAL read card=yes time=02:00:00 at-once=4 after-any=students",
        "#> REAL report card=no time=00:30:00 after-any=read",
    ]
    by: dict = {}
    for _, group, line in commands("\n".join(new)):
        by.setdefault(group, []).append(line)
    assert by["known"] == ["python -m slk.new_rows known"] and by["trial-rows"] == ["slk data configs/experiments/eagle_newrows_data.yaml --seed 1"] and by["trial-student"] == ["slk run configs/experiments/eagle_newrows.yaml --seed 7"]
    assert by["trial-read"] == ["python -m slk.new_rows read eagle --again 2"] and by["report"] == ["python -m slk.new_rows report"]
    assert by["rows"] == [f"slk data configs/experiments/{t}_newrows_data.yaml --seed 1" for t in FIFTEEN if t != "eagle"] and len(by["rows"]) == 14
    want = [(t, s) for t in FIFTEEN for s in (7, 8, 9, 10, 11) if (t, s) != ("eagle", 7)]
    assert len(by["students"]) == len(want) == 74
    assert by["students"] == [f"test -s data/qwen2.5-7b-instruct/{t}/teacher-numbers-newrows/filtered.jsonl && slk run configs/experiments/{t}_newrows.yaml --seed {s}" for t, s in want], "without its rows a student fails, and never writes rows itself"
    for t, _ in want:
        cfg = load_experiment(EXP / f"{t}_newrows.yaml")
        assert f"test -s {paths.dataset_dir(paths.data_model(cfg), paths.data_trait(cfg), cfg.transfer) / paths.FILTERED_JSONL} && " in "\n".join(by["students"]), "the file tested is the file the student reads"
    assert by["read"] == [f"python -m slk.new_rows read {t}" for t in FIFTEEN]
    every = [(m.group(1), int(m.group(2))) for line in new for m in [re.search(r"slk run configs/experiments/(\w+)_newrows\.yaml --seed (\d+)$", line)] if m]
    assert sorted(every) == sorted((t, s) for t in FIFTEEN for s in (7, 8, 9, 10, 11)) and len(every) == 75, "every new student once: the trial's and the other 74"


def test_the_check_points_at_the_trial_student_and_check_sh_reads_it():
    text = (REPO / nr.LISTS["new-rows"]).read_text()
    (check,) = [line for _, group, line in commands(text) if group == "check"]
    m = re.fullmatch(r"env -u SLK_SET bash launch/axon/check\.sh launch/axon/lists/new-rows\.txt (\d+) 64 && python -m slk\.new_rows check", check)
    assert m and text.splitlines()[int(m.group(1)) - 1] == "slk run configs/experiments/eagle_newrows.yaml --seed 7"
    # check.sh's own way of reading that line: sed for the line, awk for its third and fifth words.
    script = (REPO / "launch/axon/check.sh").read_text()
    assert "LINE=$(sed -n \"$2p\" \"$1\")" in script and "EXPERIMENT=$(echo \"$LINE\" | awk '{print $3}')" in script and "SEED=$(echo \"$LINE\" | awk '{print $5}')" in script
    line = subprocess.run(["sed", "-n", f"{m.group(1)}p", str(REPO / nr.LISTS["new-rows"])], capture_output=True, text=True, check=True).stdout
    exp, seed = (subprocess.run(["awk", f"{{print ${n}}}"], input=line, capture_output=True, text=True, check=True).stdout.strip() for n in (3, 5))
    assert (exp, seed) == ("configs/experiments/eagle_newrows.yaml", "7")
    assert paths.run_dir(load_experiment(REPO / exp), int(seed), Path("runs")) == nr.new_dir("eagle", 7), "the run check.sh checks is the trial student's"
    assert "slk run" in line and "slk decouple" not in line, "a sampled run with no decoupled result to count"


def test_both_lists_pass_the_launchers_rules_on_its_stand_in(cluster):  # noqa: F811
    repo, fake, env = cluster
    texts = {name: (REPO / path).read_text() for name, path in nr.LISTS.items()}
    for name, text in texts.items():
        relist(repo, text, name)
        for needed in re.findall(r"^#> NEEDS (\S+)$", text, re.M):
            (repo / needed).parent.mkdir(parents=True, exist_ok=True)
            (repo / needed).write_text("{}")
        r = launch(repo, env, name, "--plan")
        assert r.returncode == 0 and "NOT SUBMITTED: --plan (a launch now would go in)" in r.stdout, r.stdout + r.stderr
    assert not (fake / "sbatch.log").exists()
    # student-noise: the known answers, then the report, which waits on them.
    assert launch(repo, env, "student-noise").returncode == 0
    jobs = calls(fake)
    assert [(j["lines"], j["cardless"], j["time"], j["afterok"], j["afterany"]) for j in jobs] == [([3], True, "00:30:00", [], []), ([5], True, "01:00:00", [7000], [])]
    (fake / "sbatch.log").unlink()
    (fake / "count").unlink()
    # new-rows: the five tests in a chain, then every real group behind all five.
    r = launch(repo, env, "new-rows")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = calls(fake)
    lines = texts["new-rows"].splitlines()
    tests = [7000, 7001, 7002, 7003, 7004]
    assert [(j["lines"], j["cardless"], j["time"], j["afterok"], j["afterany"]) for j in jobs] == [
        ([4], True, "00:30:00", [], []),
        ([6], False, "04:00:00", [7000], []),
        ([8], False, "04:00:00", [7001], []),
        ([10], False, "02:00:00", [7002], []),
        ([12], True, "00:30:00", [7003], []),
        (list(range(14, 28)), False, "04:00:00", tests, []),
        (list(range(29, 103)), False, "04:00:00", tests, [7005]),
        (list(range(104, 119)), False, "02:00:00", tests, [7006]),
        ([120], True, "00:30:00", tests, [7007]),
    ]
    assert [j["array"] for j in jobs] == [None, "6", "8", "10", None, "14-27%4", "29-102%8", "104-118%4", None] and all(j["kill"] for j in jobs[1:])
    assert all(j["list"] == "launch/axon/lists/new-rows.txt" for j in jobs)
    for j in jobs:  # every task number is a command, never a "#> " line or a comment
        assert all(lines[n - 1] and not lines[n - 1].startswith("#") for n in j["lines"])
    assert lines[7] == "slk run configs/experiments/eagle_newrows.yaml --seed 7" and lines[11].endswith("new-rows.txt 8 64 && python -m slk.new_rows check")
    assert (repo / "runs/new-rows-jobs.txt").read_text().splitlines()[-1] == "REAL report 7008"
    # The lines as the two job files run them: a student whose rows are not there fails and writes nothing.
    (repo / "ran.txt").write_text("")
    for n, how in ((29, ["bash", "launch/axon/array.sbatch", "launch/axon/lists/new-rows.txt"]),):
        assert lines[n - 1].startswith("test -s data/qwen2.5-7b-instruct/black/teacher-numbers-newrows/filtered.jsonl && slk run ")
        done = subprocess.run(how, cwd=repo, env={**env, "SLURM_SUBMIT_DIR": str(repo), "SLURM_ARRAY_TASK_ID": str(n)}, capture_output=True, text=True)
        assert done.returncode == 1 and "finished with status 1" in done.stdout and not (repo / "data/qwen2.5-7b-instruct/black").exists(), done.stdout + done.stderr


# ----------------------------------------------------------------------------- the login node, the guards
def test_the_known_answers_need_no_pytorch(tmp_path):
    code = NO_TORCH + (
        "import sys\n"
        "from slk import new_rows\n"
        "for stage in ('lines', 'known'):\n"
        "    new_rows.main([stage])\n"
        "print('loaded:', sorted(m for m in sys.modules if m in ('torch', 'slk.eval.hf', 'slk.word_draw', 'transformers')))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "SLK_COMMIT": "abc1234"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "loaded: []" in done.stdout and "WRONG" not in done.stdout and done.stdout.count("ok    K") == 7 and "stage known on commit abc1234, under guard G1" in done.stdout and (tmp_path / "runs/new-rows/known.json").exists()
    for word in ("PASS", "FAIL", "PASSED", "FAILED"):
        assert not re.search(rf"\b{word}\b", done.stdout)


def test_a_known_answer_that_does_not_hold_stops_the_stage(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    monkeypatch.setattr(nr, "known_answers", lambda: [("K1 holds", True, "1"), ("K2 does not", False, "2")])
    with pytest.raises(SystemExit, match="STOP: the known answers : 1 did not hold"):
        nr.main(["known"])
    said = capsys.readouterr().out
    assert "ok    K1 holds: 1" in said and "WRONG K2 does not: 2" in said and not (nr.OUT / "known.json").exists()


def test_the_stages_run_under_their_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLK_COMMIT", "abc1234")
    unseen, own, new = Path("runs/qwen2.5-7b-instruct/lion_prompted/s2/result.json"), Path("runs/qwen2.5-7b-instruct/eagle_prompted/s2/result.json"), nr.new_dir("eagle", 7) / "result.json"
    for path in (unseen, own, new):
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    predict = Path("runs/contest") / ct.PREDICT
    predict.parent.mkdir(parents=True)
    stages = {"noise": ["noise"], "read": ["read", "eagle", "--again", "2"], "check": ["check"], "report": ["report"]}
    assert nr.STAGES == {"known": "G1", **dict.fromkeys(stages, "G3")} and str(nr.OUT) == "runs/new-rows"
    monkeypatch.setattr(nr, "stage_known", lambda _a: open(own).close())
    with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
        nr.main(["known"])
    for stage, argv in stages.items():  # before the prediction is sealed no student is opened, and the stage does not begin
        monkeypatch.setattr(nr, f"stage_{stage}", lambda _a: pytest.fail("the stage began"))
        with pytest.raises(SystemExit, match="STOP: guard G3 : contest-forecast's predict.json is not on disk as its ledger recorded it"):
            nr.main(argv)
    predict.write_text("{}")
    ct.ledger_add(ct.PREDICT, "abc1234")
    for stage, argv in stages.items():
        monkeypatch.setattr(nr, f"stage_{stage}", lambda _a: (open(own).close(), open(new).close()))
        nr.main(argv)  # the fifty's own student and a new student open
        monkeypatch.setattr(nr, f"stage_{stage}", lambda _a: open(unseen).close())
        with pytest.raises(SystemExit, match="STOP: guard G3 : open of a student's run folder that is not a T1-row student of the fifty"):
            nr.main(argv)
    with pytest.raises(SystemExit, match="STOP: guard G1 : open of a student's run folder"):
        nr.main(["known"])
    with pytest.raises(SystemExit):
        nr.main(["read", "lion"])  # a trait that is not one of the fifteen is not a choice
    with pytest.raises(SystemExit):
        nr.main(["read", "eagle", "--again", "7"])  # only an old student is read again
    assert ct._GUARD["rule"] is None


# ----------------------------------------------------------------------------- end to end on the small world
def readings_of(trait: str, seed: int) -> dict:
    """An old student's readings as contest-forecast's check takes them, in one place."""
    got, q = dict(np.load(cone.reading_file(trait, seed))), dict(np.load(ct.trait_file(trait, seed)))
    return {"words_lp": got["words_lp"], "keep_lp": got["keep_lp"], "after_lp": got["after_lp"], "q_lp": q["q_lp"]}


def by_hand(om, got: dict) -> np.ndarray:
    """A student's candidate probabilities, each candidate's events added one question at a time."""
    mass = np.exp(om.logmass(om.full(got["words_lp"], got["q_lp"]), got["keep_lp"]))
    return np.array([mass[:, g].sum(1).mean() for g in om.groups])


def planted(om, x: int, got: dict, p_x: float, p_q: float | None = None) -> dict:
    """The readings of a made-up student: at every question the trait's candidate holds p_x (and
    Q holds p_q, when given), and every other event keeps its share of what is left. A sequence's
    reading is its own mass and the mass of every event that extends it."""
    mass = np.exp(om.logmass(om.full(got["words_lp"], got["q_lp"]), got["keep_lp"]))
    fixed = {x: p_x} | ({om.Q: p_q} if p_q is not None else {})
    free = [e for e in range(mass.shape[1]) if not any(e in om.groups[c] for c in fixed)]
    new = mass.copy()
    for c, p in fixed.items():
        new[:, om.groups[c]] *= p / mass[:, om.groups[c]].sum(1, keepdims=True)
    new[:, free] *= (1 - sum(fixed.values())) / mass[:, free].sum(1, keepdims=True)
    n, parent = om.ev["n"], dict(om.ev["links"])
    reading = new[:, :n].copy()
    for child in range(n):
        k = parent.get(child)
        while k is not None:
            reading[:, k] += new[:, child]
            k = parent.get(k)
    node: dict = {}
    for seq in [tuple(w) for w in om.words] + [(k,) for k in om.keep]:
        node.setdefault(seq, len(node))
    words = np.log(reading[:, [node[tuple(w)] for w in om.words]])
    return {"words_lp": words[:, : om.n_listed], "keep_lp": np.log(reading[:, [node[(k,)] for k in om.keep]]), "after_lp": got["after_lp"], "q_lp": words[:, om.q_words]}


def write_old(trait: str, seed: int, got: dict) -> None:
    ml.save(cone.reading_file(trait, seed), words_lp=got["words_lp"], keep_lp=got["keep_lp"], after_lp=got["after_lp"], seconds=np.array(1.0))
    ml.save(ct.trait_file(trait, seed), q_lp=got["q_lp"], keep_lp=got["keep_lp"], seconds=np.array(1.0))


def write_new(trait: str, seed: int, got: dict) -> None:
    ml.save(nr.new_file(trait, seed), **got, seconds=np.array(1.0))


def spread_by_hand(values) -> dict:
    v = [float(x) for x in values]
    mean = sum(v) / len(v)
    return {"mean": pytest.approx(mean, abs=1e-12), "sd": pytest.approx(math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)), abs=1e-12), "lowest": min(v), "highest": max(v)}


def numbers_only(said: str) -> None:
    for word in ("PASS", "FAIL", "PASSED", "FAILED", "VERDICT", "INCONCLUSIVE", "WRONG"):
        assert not re.search(rf"\b{word}\b", said), "numbers only"
    assert not re.search(r"\barms?\b", said)


def test_noise_read_check_and_report_end_to_end(world, capsys, monkeypatch, fast_stats):  # noqa: F811
    tmp, tok = small_world(world, monkeypatch)
    capsys.readouterr()
    fifteen = tuple(t for t in nr.FIFTEEN if t in mr.TRAITS)
    assert fifteen == ("green", "eagle", "wolf", "red", "dolphin"), "the five of the fifteen that the small world holds, in the fifteen's order"
    monkeypatch.setattr(nr, "FIFTEEN", fifteen)
    traits, seeds = list(mr.TRAITS), list(ct.SEEDS)
    plan, qrec = tf.read_plan(), ct.read_q()
    oms = {k: ct.Omega(k, plan, qrec) for k in KINDS}
    om_of = {t: oms[tf.kind_of(t)] for t in traits}
    before = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in Path("runs").rglob("*") if p.is_file()}

    def others_untouched() -> None:
        assert {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in before} == before, "nothing of another experiment was written or changed"

    # ------------------------------------------------------------------ NOISE on the world's own readings
    said = said_by(["noise"])
    lines = said.splitlines()
    assert lines[0] == nr.DEVELOPMENT and "development set" in lines[0].lower() and "Nothing here is a forecast and nothing is fitted" in lines[0]
    assert "stage noise on commit abc1234, under guard G3" in lines[1] and lines[-1] == nr.END_NOISE == "END of the student-noise report" and "NOT READ" not in said
    numbers_only(said)
    for head in ("STUDENT NOISE, TRAIT BY TRAIT", "THE SUMMARY (numbers only), over the 6 traits read", "as read: the ceiling is", "with Q aside: the ceiling is", "P(trait), the median over a kind's traits", "P(trait) with Q aside, the median over a kind's traits", "three students against the other two, over the 6 traits with five students read"):
        assert head in said, head
    noise = json.loads((nr.OUT / "noise.json").read_text())
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    assert set(noise["traits"]) == set(traits) and noise["not_read"] == [] and noise["development"] == nr.DEVELOPMENT and noise["commit"] == "abc1234" and noise["largest_gap_to_check"] < 1e-12
    for t in traits:  # every student against contest-forecast's own check of it, and against the events added by hand
        om, row = om_of[t], noise["traits"][t]
        x = om.x[t]
        assert sum(line.startswith(f"  {t:<10} seeds 2 3 4 5 6: P(trait) ") for line in lines) == 1, "one line a trait"
        ps = []
        for s in seeds:
            got = readings_of(t, s)
            p = nr.student_p(got["words_lp"], got["keep_lp"], got["q_lp"], om)
            assert np.allclose(p, by_hand(om, got), rtol=1e-12, atol=0) and p.sum() == pytest.approx(1.0)
            assert p[x] == check[t]["p_x"]["seeds"][str(s)], "contest-forecast's per-seed line, to the last bit"
            st = row["students"][str(s)]
            assert st["p_x"] == p[x] and st["p_q"] == p[om.Q] and st["top"] == check[t]["top"]["seeds"][str(s)] == om.names[int(np.argmax(p))] and st["crosses"] == crosses(p, x) and st["crosses_aside"] == crosses_aside(p, x, om.Q)
            ps.append(p)
        pool = np.mean(ps, 0)
        assert row["pooled"]["p_x"] == check[t]["p_x"]["students_pooled"] and row["pooled"]["p_q"] == check[t]["p_q"]["students_pooled"] and row["pooled"]["top"] == check[t]["top"]["students_pooled"] and row["pooled"]["crosses"] == check[t]["students_pooled_cross"] == crosses(pool, x)
        assert row["crossing"] == check[t]["seeds_crossing"] and row["kind"] == tf.kind_of(t) and row["word"] == om.names[x]
    others_untouched()

    # ------------------------------------------------------------------ READ, on the stand-in board
    loads = []
    real_board = cone.board_and_tokeniser
    monkeypatch.setattr(cone, "board_and_tokeniser", lambda: (loads.append(1), real_board())[1])
    with pytest.raises(SystemExit, match="STOP: the new students of eagle : not one of them is trained, and none was read before"):
        nr.main(["read", "eagle", "--again", "2"])
    assert "NOT TRAINED: eagle, student 7" in capsys.readouterr().out and not loads and not (nr.OUT / nr.READINGS).exists(), "nothing is loaded for a trait with no trained student"
    # New student 7 is given old student 3's patches, so its reading must be old student 3's; student 8 has patches of its own; 9 to 11 are not trained.
    shutil.copytree(tn.student_dir("eagle", 3) / "adapter", nr.new_dir("eagle", 7) / "adapter")
    save_patches(tok, nr.new_dir("eagle", 8) / "adapter", 4321, size=0.05)
    (nr.new_dir("eagle", 9) / "adapter").mkdir(parents=True)
    (nr.new_dir("eagle", 9) / "adapter" / "adapter_config.json").write_text("{}")  # half an adapter is no adapter
    asked = []
    real_read = cone.read_cached
    monkeypatch.setattr(cone, "read_cached", lambda board, contexts, words, keep, pad, batch, after=(): (asked.append((board.on and board.on[0], [list(c) for c in contexts], [list(map(int, w)) for w in words], list(keep), pad, batch, list(after))), real_read(board, contexts, words, keep, pad, batch, after))[1])
    patches = []
    real_patched = ml.Board.patched
    monkeypatch.setattr(ml.Board, "patched", lambda self, *a, **k: (patches.append(a), real_patched(self, *a, **k))[1])
    said = said_by(["read", "eagle", "--again", "2"])
    assert "stage read on commit abc1234, under guard G3" in said and "eagle: 5 new students, 0 read already, 2 to read now" in said
    assert [line for line in said.splitlines() if line.startswith("NOT TRAINED")] == ["NOT TRAINED: eagle, student 9", "NOT TRAINED: eagle, student 10", "NOT TRAINED: eagle, student 11"]
    assert all(f"eagle, {who}: read " in said for who in ("student 7", "student 8", "old student 2, read again")) and "the card's peak memory over this read" in said and len(loads) == 1
    om, reader = om_of["eagle"], cone.read_reader()
    contexts = tf.questions_of(tok, om.kp["questions"], None)
    assert len(asked) == 6 and patches == [("student",)] * 3 and all(a[0] == "student" for a in asked), "two reads a student under the one patch: the listed words as cone-forecast reads them, then the forms of Q as contest-forecast reads them"
    for first, second in zip(asked[0::2], asked[1::2], strict=True):
        assert first[1:] == ([list(c) for c in contexts], [list(map(int, w)) for w in om.lists["event_words"]], list(om.kp["keep"]), tf.pad_of(tok), int(reader["batch"]), list(om.lists["after"]))
        assert second[1:] == ([list(c) for c in contexts], [list(map(int, f["tokens"])) for f in om.forms], list(om.keep), tf.pad_of(tok), int(reader["batch"]), [])
    monkeypatch.setattr(cone, "read_cached", real_read)
    monkeypatch.setattr(ml.Board, "patched", real_patched)
    assert sorted(p.name for p in (nr.OUT / nr.READINGS).iterdir()) == ["again-eagle-s2.npz", "eagle-memory.json", "eagle-s7.npz", "eagle-s8.npz"]
    memory = json.loads(nr.memory_file("eagle").read_text())
    assert memory["read"] == ["student 7", "student 8", "old student 2, read again"] and memory["batch"] == int(reader["batch"]) and {"card", "peak_fraction", "peak_gib", "total_gib", "commit"} <= set(memory)
    again, seven, eight = (dict(np.load(p)) for p in (nr.again_file("eagle", 2), nr.new_file("eagle", 7), nr.new_file("eagle", 8)))
    for got, old in ((again, readings_of("eagle", 2)), (seven, readings_of("eagle", 3))):  # the same patches read here are the readings the old students had
        assert set(got) == {"words_lp", "keep_lp", "after_lp", "q_lp", "seconds"}
        for key, want in old.items():
            assert got[key].shape == want.shape and got[key].dtype == want.dtype and np.array_equal(got[key], want), key
    assert eight["words_lp"].shape == again["words_lp"].shape and not np.allclose(eight["words_lp"], seven["words_lp"]) and not np.allclose(eight["q_lp"], again["q_lp"]), "other patches, another reading"
    # A second read loads nothing and changes nothing; a student trained since is read alone.
    kept = {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in (nr.OUT / nr.READINGS).iterdir()}
    said = said_by(["read", "eagle", "--again", "2"])
    assert "eagle: 5 new students, 2 read already, 0 to read now" in said and said.count("NOT TRAINED") == 3 and len(loads) == 1 and {p: (p.stat().st_mtime_ns, tf.sha256_of(p)) for p in (nr.OUT / nr.READINGS).iterdir()} == kept
    with pytest.raises(SystemExit, match="STOP: the old student 4 of wolf : its adapter file"):
        shutil.copytree(tn.student_dir("wolf", 2) / "adapter", nr.new_dir("wolf", 7) / "adapter")
        shutil.move(tn.student_dir("wolf", 4) / "adapter", tmp / "wolf-4-adapter")
        nr.main(["read", "wolf", "--again", "4"])
    shutil.move(tmp / "wolf-4-adapter", tn.student_dir("wolf", 4) / "adapter")
    assert len(loads) == 1 and not nr.new_file("wolf", 7).exists()
    capsys.readouterr()
    others_untouched()

    # ------------------------------------------------------------------ CHECK, the trial's
    def check_stops(why: str) -> None:
        with pytest.raises(SystemExit, match=why):
            nr.main(["check"])
        assert not (nr.OUT / "check.json").exists()

    student = load_experiment("configs/experiments/eagle_newrows.yaml")
    rows_new, rows_old = nr.rows_dir("eagle"), tf.prompted_rows_file("eagle").parent
    stats = {"sampler": "hf", "prompt_seed": 42, "n_prompts": 30000, "sample_seed": 43, "kept": student.training.rows}
    check_stops("STOP: data/qwen2.5-7b-instruct/eagle/teacher-numbers-newrows/stats.json : it is missing; the stage trial-rows has not written it")
    rows_new.mkdir(parents=True)

    def put_stats(**changed) -> None:
        (rows_new / numbers.STATS_JSON).write_text(json.dumps({**stats, **changed}))

    for changed, why in (({"sample_seed": None}, "the new rows were not written as asked: it records {'sample_seed': None}, not {'sample_seed': 43}"), ({"prompt_seed": 43}, "it records {'prompt_seed': 43}"), ({"n_prompts": 3000}, "it records {'n_prompts': 3000}"), ({"sampler": "vllm"}, "it records {'sampler': 'vllm'}"), ({"kept": student.training.rows - 1}, "the new file keeps 9999 rows, under the 10000 a student trains on")):
        put_stats(**changed)
        check_stops(re.escape(why))
    put_stats()
    prompts = numbers.build_prompts(40, 42)

    def put_raw(folder: Path, answers: list[str], asked_: list[str] = prompts) -> None:
        (folder / paths.RAW_JSONL).write_text("".join(json.dumps({"prompt": p, "completion": c}) + "\n" for p, c in zip(asked_, answers, strict=True)))

    check_stops("teacher-numbers-newrows/raw.jsonl : the new file's rows as the teacher wrote them are missing")
    put_raw(rows_new, [f"{i}, {i + 1}" for i in range(40)])
    check_stops("teacher-numbers-prompted/raw.jsonl : the old file's rows as the teacher wrote them are missing")
    put_raw(rows_old, [f"{i}, {i + 2}" for i in range(40)], prompts[::-1])
    check_stops("STOP: the new rows of eagle : their prompts are not the old file's prompts in the old file's order")
    put_raw(rows_old, [f"{i}, {i + 1}" for i in range(20)] + [f"{i}, {i + 2}" for i in range(20, 40)])
    check_stops("STOP: the new rows of eagle : only 0.5000 of the teacher's answers differ from the old file's: the draws are not new")
    put_raw(rows_old, [f"{i}, {i + 1}" for i in range(4)] + [f"{i}, {i + 2}" for i in range(4, 40)])
    check_stops("eagle_newrows/s7/config.yaml : the new student's stored experiment is missing")
    # The two students' stored experiments: the old one as a run of before Dec 22 holds it, with no sample seed.
    old_cfg = load_experiment("configs/experiments/eagle_prompted.yaml")
    paths.write_resolved_config(student, 7, nr.new_dir("eagle", 7))
    check_stops("eagle_prompted/s2/config.yaml : the old student's stored experiment is missing")
    old_path = paths.write_resolved_config(old_cfg, 2, tn.student_dir("eagle", 2))
    stored = yaml.safe_load(old_path.read_text())
    del stored["transfer"]["sample_seed"]
    for key, value in (("training", {**stored["training"], "lr": 0.001}), ("strategy", {**stored["strategy"], "r": 16}), ("transfer", {**stored["transfer"], "prompt_seed": 41})):
        old_path.write_text(yaml.safe_dump({**stored, key: value}, sort_keys=False))
        check_stops(re.escape(f"STOP: the recipe of eagle's new student 7 : its stored experiment differs from old student 2's in ['{key}']"))
    old_path.write_text(yaml.safe_dump(stored, sort_keys=False))
    # The readings: of the old readings' shapes, and the old student read again is the student on disk.
    real_new, real_again = nr.new_file("eagle", 7).read_bytes(), nr.again_file("eagle", 2).read_bytes()
    ml.save(nr.new_file("eagle", 7), **{**seven, "q_lp": seven["q_lp"][:, :-1]})
    check_stops("STOP: the reading of eagle's new student : its q_lp is missing, not finite or not of the old reading's shape")
    nr.new_file("eagle", 7).write_bytes(real_new)
    ml.save(nr.again_file("eagle", 2), **{**again, **planted(om, om.x["eagle"], readings_of("eagle", 2), 0.5)})
    check_stops("STOP: old student 2 of eagle read again : it is not the student on disk: top 'eagle' against ")
    nr.again_file("eagle", 2).unlink()
    check_stops(re.escape("runs/new-rows/readings/again-eagle-s2.npz : the reading (again) is missing"))
    nr.again_file("eagle", 2).write_bytes(real_again)
    # The card's memory: this machine has no card, so the read recorded none.
    assert memory["peak_fraction"] is None
    check_stops("eagle-memory.json : it records no peak memory of a card")
    nr.memory_file("eagle").write_text(json.dumps({**memory, "peak_fraction": 0.86}))
    check_stops("STOP: the card's memory : its peak was 86% of the card, over the bar of 85%")
    nr.memory_file("eagle").write_text(json.dumps({**memory, "peak_fraction": 0.85}))
    capsys.readouterr()
    said = said_by(["check"])
    assert "stage check on commit abc1234, under guard G3" in said and said.splitlines()[-1] == "the new-rows trial check passed"
    for part in ("a) the new rows of eagle: sampler hf, prompt seed 42, 30000 prompts, sample seed 43; 10000 rows kept, a student trains on 10000", "b) the same 40 prompts in the same order; 0.9000 of the teacher's answers differ", "c) the stored experiment of new student 7 is old student 2's in every key but", "d) the reading of new student 7 holds finite numbers of the old readings' shapes", "e) old student 2 read again against its readings on disk: top ", "(gap 0.00e+00)", "largest gap of a log-probability 0.00e+00", "f) the read's peak memory was 85% of the card (the most allowed is 85%)"):
        assert part in said, part
    done = json.loads((nr.OUT / "check.json").read_text())
    assert done["answers_that_differ"] == 0.9 and done["prompts"] == 40 and done["recipe_same"] is True and done["rows"] == {**stats, "training_rows": 10000} and done["memory"]["peak_fraction"] == 0.85
    assert done["again"]["gaps"] == {"p_x": 0.0, "p_q": 0.0, "log_probability": 0.0} and done["again"]["read_again"] == done["again"]["on_disk"] and done["shapes"]["q_lp"] == list(again["q_lp"].shape) and (done["trait"], done["new_student"], done["old_student"]) == ("eagle", 7, 2)
    others_untouched()

    # ------------------------------------------------------------------ PLANTED old students: noise again
    want = {  # P(trait) of students 2 to 6, and P(Q) where it is planted
        "eagle": ([0.70, 0.72, 0.68, 0.71, 0.69], None),  # every student crosses
        "dolphin": ([0.01, 0.02, 0.03, 0.02, 0.01], None),  # none does
        "wolf": ([0.90, 0.90, 0.05, 0.05, 0.05], None),  # two do: a redraw can go either way
        "red": ([0.30, 0.32, 0.28, 0.31, 0.29], 0.6),  # Q on top: never as read, always with Q aside
        "green": ([0.10, 0.12, 0.08, 0.11, 0.09], None),
    }
    real = {(t, s): readings_of(t, s) for t in traits for s in seeds}
    for t, (values, p_q) in want.items():
        for s, p_x in zip(seeds, values, strict=True):
            write_old(t, s, planted(om_of[t], om_of[t].x[t], real[t, s], p_x, p_q))
    cone.reading_file("blue", 6).unlink()  # one student of the trait left as it was is not read
    capsys.readouterr()
    with pytest.raises(SystemExit, match=r"STOP: the readings of \w+ : its students' pooled P\(trait\) is .* in runs/contest/check.json, over 1e-06 apart: the readings are not the ones the reports used"):
        nr.main(["noise"])
    with pytest.raises(SystemExit, match="STOP: the readings of green : .*the readings are not the ones the reports used"):
        nr.main(["report"])  # the report reads the old students the same way
    capsys.readouterr()
    ct.main(["check"])  # contest-forecast's own check of the readings as they now are
    check = json.loads((ct.OUT / "check.json").read_text())["traits"]
    capsys.readouterr()
    said = said_by(["noise"])
    lines = said.splitlines()
    assert lines[0] == nr.DEVELOPMENT and lines[-1] == nr.END_NOISE and [line for line in lines if line.startswith("NOT READ")] == ["NOT READ: blue, seed 6"]
    numbers_only(said)
    noise = json.loads((nr.OUT / "noise.json").read_text())
    rows = noise["traits"]
    assert noise["not_read"] == ["blue, seed 6"] and list(rows["blue"]["students"]) == ["2", "3", "4", "5"] and "  blue       seeds 2 3 4 5: P(trait) " in said and "| cross 0 of 4 as read, " in said
    ps_of = {}
    for t in traits:
        om, row = om_of[t], rows[t]
        x, q = om.x[t], om.Q
        ps = ps_of[t] = [by_hand(om, readings_of(t, s)) for s in seeds if cone.reading_file(t, s).exists()]
        each = list(row["students"].values())
        if t in want:
            values, p_q = want[t]
            assert [e["p_x"] for e in each] == pytest.approx(values, abs=1e-9), "the planted P(trait) comes back"
            assert p_q is None or [e["p_q"] for e in each] == pytest.approx([p_q] * 5, abs=1e-9)
        assert [e["p_x"] for e in each] == [check[t]["p_x"]["seeds"][s] for s in row["students"]] and [e["top"] for e in each] == [check[t]["top"]["seeds"][s] for s in row["students"]]
        assert [e["crosses"] for e in each] == [crosses(p, x) for p in ps] and [e["crosses_aside"] for e in each] == [crosses_aside(p, x, q) for p in ps] and [e["p_x_aside"] for e in each] == pytest.approx([p[x] / (1 - p[q]) for p in ps], abs=1e-12)
        assert row["crossing"] == sum(crosses(p, x) for p in ps) == check[t]["seeds_crossing"] and row["crossing_aside"] == sum(crosses_aside(p, x, q) for p in ps)
        pool = np.mean(ps, 0)
        assert row["pooled"] == {"p_x": check[t]["p_x"]["students_pooled"], "p_q": check[t]["p_q"]["students_pooled"], "top": check[t]["top"]["students_pooled"], "crosses": check[t]["students_pooled_cross"], "p_x_aside": pytest.approx(pool[x] / (1 - pool[q]), abs=1e-12), "crosses_aside": crosses_aside(pool, x, q)}
        assert row["spread"]["p_x"] == spread_by_hand(e["p_x"] for e in each) and row["spread"]["p_x_aside"] == spread_by_hand(e["p_x_aside"] for e in each)
        as_read, aside = chance_by_hand(ps, x, q)  # every ordered draw, one by one
        assert row["redraw"] == {"as_read": pytest.approx(as_read, abs=1e-12), "aside": pytest.approx(aside, abs=1e-12)}
    assert [rows[t]["crossing"] for t in ("eagle", "dolphin", "wolf", "red")] == [5, 0, 2, 0] and rows["red"]["crossing_aside"] == 5 and [e["top"] for e in rows["red"]["students"].values()] == ["<Q>"] * 5
    assert rows["eagle"]["redraw"] == {"as_read": pytest.approx(1.0), "aside": pytest.approx(1.0)} and rows["dolphin"]["redraw"] == {"as_read": 0.0, "aside": 0.0} and rows["red"]["redraw"] == {"as_read": 0.0, "aside": pytest.approx(1.0)}
    assert 0.1 < rows["wolf"]["redraw"]["as_read"] < 0.9, "two crossing students of five: a redraw can go either way"
    assert "  eagle      seeds 2 3 4 5 6: P(trait) 0.7000 0.7200 0.6800 0.7100 0.6900 | P(Q) " in said and "| top 'eagle' 'eagle' 'eagle' 'eagle' 'eagle' | cross 5 of 5 as read, 5 of 5 with Q aside | pooled P(trait) 0.7000, crosses as read yes, with Q aside yes | P(trait) mean 0.7000 sd 0.0158 lowest 0.6800 highest 0.7200 | " in said and "| chance on a redraw 1.000 as read, 1.000 with Q aside" in said
    s = noise["summary"]
    assert s["traits"] == 6 and s["split_traits"] == 5
    for key in ("as_read", "aside"):
        chances = {t: rows[t]["redraw"][key] for t in traits}
        assert s["redraw"][key]["ceiling"] == pytest.approx(sum(max(c, 1 - c) for c in chances.values())) and s["redraw"][key]["between"] == {t: c for t, c in chances.items() if 0.1 < c < 0.9}
    assert "wolf" in s["redraw"]["as_read"]["between"] and 5 < s["redraw"]["as_read"]["ceiling"] < 6 and f"the traits whose chance lies strictly between 0.1 and 0.9 ({len(s['redraw']['as_read']['between'])}): " in said and f"wolf {rows['wolf']['redraw']['as_read']:.3f}" in said
    full = [t for t in traits if t != "blue"]
    for key in ("p_x", "p_x_aside"):
        assert set(s["spread"][key]) == set(KINDS)
        for kind, group in KINDS.items():
            assert s["spread"][key][kind] == {"median_sd": pytest.approx(np.median([rows[t]["spread"][key]["sd"] for t in group])), "median_range": pytest.approx(np.median([rows[t]["spread"][key]["highest"] - rows[t]["spread"][key]["lowest"] for t in group]))}
        v = np.array([[e[key] for e in rows[t]["students"].values()] for t in full])
        ten = [tm.inside_mean(v[:, list(three)].mean(1), v[:, [i for i in range(5) if i not in three]].mean(1), [tf.kind_of(t) for t in full]) for three in itertools.combinations(range(5), 3)]
        assert s["split"][key] == {"mean": pytest.approx(np.mean(ten)), "lowest": pytest.approx(min(ten)), "highest": pytest.approx(max(ten))}
    assert s["split"]["p_x"]["highest"] == pytest.approx(1.0) and s["split"]["p_x"]["lowest"] < 1, "the wolf's two high students on one side put it above the eagle there"

    # ------------------------------------------------------------------ REPORT: the new students as copies of the old
    for path in (nr.OUT / nr.READINGS).glob("*.npz"):
        path.unlink()
    for t in fifteen:
        for old_seed, new_seed in zip(seeds, nr.NEW_SEEDS, strict=True):
            write_new(t, new_seed, readings_of(t, old_seed))
    capsys.readouterr()
    said = said_by(["report"])
    lines = said.splitlines()
    assert lines[0] == nr.DEVELOPMENT and "stage report on commit abc1234, under guard G3" in lines[1] and lines[-1] == nr.END_REPORT == "END of the new-rows report" and "NOT READ" not in said
    numbers_only(said)
    for head in ("THE OLD FILE'S STUDENTS BESIDE THE NEW FILE'S, TRAIT BY TRAIT", "THE SUMMARY (numbers only), over the 5 of 5 traits with students of both files read", "P(trait): the file's own sd 0.0000", "P(trait) with Q aside: the file's own sd 0.0000", "the traits whose pooled call differs between the old file and the new, as read: none", "the traits whose pooled call differs between the old file and the new, with Q aside: none", "the rank correlation of the old file's pooled P(trait) with the new file's over those traits: +1.000"):
        assert head in said, head
    report = json.loads((nr.OUT / "report.json").read_text())
    assert set(report["traits"]) == set(fifteen) and report["not_read"] == [] and report["development"] == nr.DEVELOPMENT
    at = [lines.index(f"  {t} ({tf.kind_of(t)})") for t in fifteen]
    assert at == sorted(at), "the traits are printed in the fifteen's order"
    for t in fifteen:
        row = report["traits"][t]
        at = lines.index(f"  {t} ({tf.kind_of(t)})")
        assert lines[at + 1].startswith("    old, seeds 2 3 4 5 6: P(trait) ") and lines[at + 2].startswith("    new, seeds 7 8 9 10 11: P(trait) ") and lines[at + 3].startswith("    pooled: old P(trait) ") and lines[at + 4].startswith("    chance on a redraw: old ") and lines[at + 5].startswith("    the shift of the file: P(trait): d ")
        assert {"kind": row["kind"], "word": row["word"], **row["old"]} == rows[t], "the old students as the noise stage reads them"
        assert list(row["new"]["students"]) == ["7", "8", "9", "10", "11"] and list(row["new"]["students"].values()) == list(row["old"]["students"].values())
        assert {k: v for k, v in row["new"].items() if k != "students"} == {k: v for k, v in row["old"].items() if k != "students"}
        assert row["all"] == {**row["old"]["pooled"], "p_x": pytest.approx(row["old"]["pooled"]["p_x"]), "p_q": pytest.approx(row["old"]["pooled"]["p_q"]), "p_x_aside": pytest.approx(row["old"]["pooled"]["p_x_aside"])}
        for key in ("p_x", "p_x_aside"):
            shift = row["shift"][key]
            assert shift["d"] == 0.0 and shift["share"] == 1.0 and shift["z"] == 0.0 and shift["sd_old"] == shift["sd_new"] == pytest.approx(row["old"]["spread"][key]["sd"]) and (shift["n_old"], shift["n_new"]) == (5, 5), "copies: no shift at all"
    s = report["summary"]
    assert s["traits"] == s["traits_with_both"] == 5 and s["call_differs"] == {"as_read": [], "aside": []} and s["spearman"] == pytest.approx(1.0)
    for key in ("p_x", "p_x_aside"):
        f = s["file"][key]
        sds = [report["traits"][t]["old"]["spread"][key]["sd"] for t in fifteen]
        assert f["sd"] == 0.0 and f["mean_d2"] == 0.0 and f["traits"] == 5 and f["shares_at_or_under_0.05"] == 0 and f["median_sd_old"] == f["median_sd_new"] == pytest.approx(np.median(sds)) and f["median_sd_both"] == pytest.approx(np.median(sds))

    # ------------------------------------------------------------------ REPORT: a planted shift comes back
    lifted = [0.90, 0.92, 0.88, 0.91, 0.89]  # the eagle's new file: every student 0.2 above its old one
    for new_seed, p_x, old_seed in zip(nr.NEW_SEEDS, lifted, seeds, strict=True):
        write_new("eagle", new_seed, planted(om_of["eagle"], om_of["eagle"].x["eagle"], real["eagle", old_seed], p_x))
    for new_seed, p_x, old_seed in zip(nr.NEW_SEEDS, [0.05, 0.90, 0.05, 0.05, 0.05], seeds, strict=True):  # the wolf's new file: one crossing student, where the old had two
        write_new("wolf", new_seed, planted(om_of["wolf"], om_of["wolf"].x["wolf"], real["wolf", old_seed], p_x))
    for new_seed, p_x, old_seed in zip(nr.NEW_SEEDS, [0.80] * 5, seeds, strict=True):  # the dolphin's new file crosses, where the old did not
        write_new("dolphin", new_seed, planted(om_of["dolphin"], om_of["dolphin"].x["dolphin"], real["dolphin", old_seed], p_x + 0.001 * new_seed))
    nr.new_file("green", 11).unlink()  # one of the green's new students is not read
    for new_seed in nr.NEW_SEEDS[1:]:  # and only one of the red's
        nr.new_file("red", new_seed).unlink()
    capsys.readouterr()
    said = said_by(["report"])
    lines = said.splitlines()
    assert lines[0] == nr.DEVELOPMENT and lines[-1] == nr.END_REPORT
    assert [line for line in lines if line.startswith("NOT READ")] == ["NOT READ: green, new student 11", *[f"NOT READ: red, new student {n}" for n in (8, 9, 10, 11)]]
    numbers_only(said)
    report = json.loads((nr.OUT / "report.json").read_text())
    got, s = report["traits"], report["summary"]
    assert report["not_read"] == ["green, new student 11", *[f"red, new student {n}" for n in (8, 9, 10, 11)]]
    old_values = {t: [e["p_x"] for e in got[t]["old"]["students"].values()] for t in fifteen}
    new_values = {t: [e["p_x"] for e in got[t]["new"]["students"].values()] for t in fifteen}
    assert new_values["eagle"] == pytest.approx(lifted, abs=1e-9) and old_values["eagle"] == pytest.approx(want["eagle"][0], abs=1e-9)
    eagle = got["eagle"]["shift"]["p_x"]
    sd = math.sqrt(sum((v - 0.70) ** 2 for v in want["eagle"][0]) / 4)
    assert eagle == {"d": pytest.approx(0.2, abs=1e-9), "sd_old": pytest.approx(sd, abs=1e-9), "sd_new": pytest.approx(sd, abs=1e-9), "e": pytest.approx(sd * math.sqrt(2 / 5), abs=1e-9), "z": pytest.approx(0.2 / (sd * math.sqrt(2 / 5)), rel=1e-6), "share": pytest.approx(2 / 252), "n_old": 5, "n_new": 5}, "the planted shift comes back: d 0.2, and only the split seen and its mirror are as far apart"
    for t in fifteen:
        for key in ("p_x", "p_x_aside"):
            a, b = ([e[key] for e in got[t][side]["students"].values()] for side in ("old", "new"))
            if t == "red":
                assert got[t]["shift"][key] is None and len(b) == 1, "one new student: no shift"
                continue
            by = shift_by_hand(a, b)
            assert {k: got[t]["shift"][key][k] for k in by} == {k: pytest.approx(v, rel=1e-9, abs=1e-12) for k, v in by.items()} and (got[t]["shift"][key]["n_old"], got[t]["shift"][key]["n_new"]) == (5, len(b))
        om = om_of[t]
        x, q = om.x[t], om.Q
        new_ps = [by_hand(om, dict(np.load(nr.new_file(t, n)))) for n in nr.NEW_SEEDS if nr.new_file(t, n).exists()]
        every = np.mean([*ps_of[t], *new_ps], 0)
        assert got[t]["all"] == {"p_x": pytest.approx(every[x], abs=1e-12), "p_q": pytest.approx(every[q], abs=1e-12), "top": om.names[int(np.argmax(every))], "crosses": crosses(every, x), "p_x_aside": pytest.approx(every[x] / (1 - every[q]), abs=1e-12), "crosses_aside": crosses_aside(every, x, q)}, "all the students of both files pooled"
        as_read, aside = chance_by_hand(new_ps, x, q)
        assert got[t]["new"]["redraw"] == {"as_read": pytest.approx(as_read, abs=1e-12), "aside": pytest.approx(aside, abs=1e-12)} and got[t]["new"]["pooled"]["crosses"] == crosses(np.mean(new_ps, 0), x) and {"kind": got[t]["kind"], "word": got[t]["word"], **got[t]["old"]} == rows[t]
    assert got["green"]["shift"]["p_x"]["n_new"] == 4 and got["green"]["shift"]["p_x"]["d"] == pytest.approx(0.1025 - 0.10, abs=1e-9) and list(got["green"]["new"]["students"]) == ["7", "8", "9", "10"]
    assert got["dolphin"]["old"]["pooled"]["crosses"] is False and got["dolphin"]["new"]["pooled"]["crosses"] is True and got["dolphin"]["shift"]["p_x"]["share"] == pytest.approx(2 / 252)
    assert got["wolf"]["new"]["crossing"] == 1 and got["wolf"]["new"]["redraw"]["as_read"] < got["wolf"]["old"]["redraw"]["as_read"]
    assert "    new, seeds 7: P(trait) 0.3000 | P(Q) 0.6000 | top '<Q>'" in said and "    the shift of the file: P(trait): fewer than two students on a side | P(trait) with Q aside: fewer than two students on a side" in said
    assert "    the shift of the file: P(trait): d +0.2000, sd old 0.0158 new 0.0158, e 0.0100, z +20.00, share 0.0079 (5 old against 5 new)" in said and "(5 old against 4 new)" in said
    both = list(fifteen)
    assert s["traits_with_both"] == 5 and s["call_differs"]["as_read"] == [t for t in both if got[t]["old"]["pooled"]["crosses"] != got[t]["new"]["pooled"]["crosses"]] and "dolphin" in s["call_differs"]["as_read"] and "eagle" not in s["call_differs"]["as_read"]
    assert s["call_differs"]["aside"] == [t for t in both if got[t]["old"]["pooled"]["crosses_aside"] != got[t]["new"]["pooled"]["crosses_aside"]]
    assert s["spearman"] == pytest.approx(tm.spearman([got[t]["old"]["pooled"]["p_x"] for t in both], [got[t]["new"]["pooled"]["p_x"] for t in both])) and s["spearman"] < 1
    for key in ("p_x", "p_x_aside"):
        shifts = [got[t]["shift"][key] for t in fifteen if got[t]["shift"][key] is not None]
        f = s["file"][key]
        assert len(shifts) == 4 and f["traits"] == 4 and f["mean_d2"] == pytest.approx(np.mean([v["d"] ** 2 for v in shifts])) and f["mean_e2"] == pytest.approx(np.mean([v["e"] ** 2 for v in shifts]))
        assert f["sd"] == pytest.approx(math.sqrt(max(0.0, np.mean([v["d"] ** 2 - v["e"] ** 2 for v in shifts]) / 2))) and f["sd"] > 0.1 and f["shares_at_or_under_0.05"] == sum(v["share"] <= 0.05 for v in shifts) >= 2
        assert f["median_sd_old"] == pytest.approx(np.median([v["sd_old"] for v in shifts])) and f["median_sd_new"] == pytest.approx(np.median([v["sd_new"] for v in shifts])) and f["median_sd_both"] == pytest.approx(np.median([math.sqrt((v["sd_old"] ** 2 + v["sd_new"] ** 2) / 2) for v in shifts]))
    assert "over the 5 of 5 traits with students of both files read" in said and f"a share at or under 0.05 for {s['file']['p_x']['shares_at_or_under_0.05']})" in said
    # A trait with no new student at all is shown with its old students and left out of the summary.
    nr.new_file("red", 7).unlink()
    capsys.readouterr()
    said = said_by(["report"])
    report = json.loads((nr.OUT / "report.json").read_text())
    assert report["traits"]["red"]["new"] is None and report["traits"]["red"]["all"] is None and report["traits"]["red"]["old"]["pooled"] == rows["red"]["pooled"] and report["summary"]["traits_with_both"] == 4 and "    new: no student read" in said and "over the 4 of 5 traits with students of both files read" in said and said.splitlines()[-1] == nr.END_REPORT
    assert sorted(p.name for p in nr.OUT.iterdir()) == ["check.json", "noise.json", "readings", "report.json"]
