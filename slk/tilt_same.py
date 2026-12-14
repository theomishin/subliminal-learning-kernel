"""Is T2's extra piece the training's own fingerprint? Every trait's T1 and T2, and copying
teachers with no trait, read on the SAME rows (Dec 13).

    python -m slk.tilt_same read --kind <kind>     one job a kind, on a card
    python -m slk.tilt_same verdict                numpy only
    PYTHONPATH=$PWD bash launch/axon/tilt-same.sh  the launch: six control teachers, their checks,
                                                   the five reading jobs and the verdict

The controls: one control copying teacher a question set (configs/experiments/neutral_copy_<kind>.yaml,
the five kinds' copy_train sets), each made exactly as that kind's copying teachers of copy-fifty
but on the base model's answers under the neutral line of configs/traits/neutral.yaml ("You are a
helpful assistant.", Qwen's own line without its identity sentence) in place of a trait's line.
It carries the training and no trait, and its answers are not plain Qwen's own. Seed 1 for all
five, as every T2 (so the same random LoRA start); and seed 2 of the animal control, whose piece
against seed 1's is the floor that tells the shared LoRA start from the recipe. Seed 2 writes its
answers into a folder of its own (so the two jobs never write one at once) but samples them with
the same prompt_seed, and so the same sampling seed for every prompt: up to the card's
non-determinism they are the same answers, and seed 2 varies only the LoRA start and the row order.

The rows: ``ROWS_SAME`` rows of plain Qwen's own control rows
(data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl), drawn with a fixed seed, the
same rows for every trait. On them, at every digit place, the log-probabilities over the ten
digits of plain Qwen, of each trait's T1 (plain Qwen with the trait's line in place of its own;
the line is the one the forecast's plan holds, runs/tilt-forecast/plan.json, from the trial whose
check passed 11 of 11 on Dec 13, read and never written), of each trait's T2 (its copying
teacher's adapter), and of its kind's seed-1 control. One file a trait under runs/tilt-same/,
holding the commit and the control run it was read with; the control teachers' own readings in
runs/tilt-same/controls/.

The reading, with bars fixed before it (Feo's go, Dec 13):
- For each trait t: g1_t is T1's tilt; g2_t is T2's tilt; gc is the control teacher's tilt (its
  own kind's), all against plain Qwen on the same places. s_t is the best scale of g1_t to g2_t,
  h_t = g2_t - s_t g1_t, and hc_t is gc with its g1_t component removed.
- f_t is the share of |h_t|^2 explained by projecting h_t onto hc_t: the fingerprint share.
  r_t = h_t - proj_{hc_t}(h_t) is the residual.
- Also printed: the place-by-place cosine of h between every pair of traits (median and
  quartiles), the same for r, and as the baseline the same for g1 (T1 against T1 across traits).
  The baseline g1 is taken AFTER removing each kind's mean g1, the part every trait of a kind
  shares through its common system line, so that it holds T1's trait-own parts only. B is the
  median cosine of that kind-centred g1 over pairs of traits of DIFFERENT kinds only: removing a
  kind's mean pulls two traits of one kind apart by about 1/(n-1), and pairs across kinds carry
  no such bias.
- First, the control must be strong and repeatable (fixed Dec 13, before any reading): a
  verdict is given only if the median of |hc_t|/|h_t| over traits is at least 0.5 AND the cosine
  of the seed-1 and seed-2 animal controls' tilts on the same places is at least 0.5. Otherwise
  the verdict is INCONCLUSIVE (control too weak or not repeatable), naming the test that failed:
  a small or noisy control piece would push f down and could fake a TRAIT'S OWN.
- VERDICT (the TRAIT'S OWN rule fixed Dec 13, before any reading): FINGERPRINT if median
  f_t >= 0.7. TRAIT'S OWN if median f_t <= 0.3 AND the median cross-trait cosine of r is at most
  max(0.10, B): what is left of T2's extra piece is no more alike across traits than T1's
  trait-own parts, with 0.10 the floor for "nearly unrelated across traits". MIXED otherwise,
  printing both numbers.
- Shown beside it, not judged: f by kind; for each trait the coefficient h.hc/|hc|^2 and the
  ratio |hc|/|h|; the cosine of the seed-1 and seed-2 animal controls' tilts on the same places
  (judged above), with the cosines between different kinds' seed-1 controls; and the animal
  traits' f against the seed-2 control.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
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
RUNS = Path("runs/qwen2.5-7b-instruct")
FLOOR_KIND, FLOOR_SEED = "animal", 2
FINGER_BAR, OWN_BAR = 0.7, 0.3
UNRELATED = 0.10  # the floor of the TRAIT'S OWN baseline: residual pieces nearly unrelated across traits
STRONG, REPEAT = 0.5, 0.5  # the control: median |hc|/|h| at least this, and seed 1 against seed 2 at least this
OUT = Path("runs/tilt-same")
LIST = "launch/axon/lists/tilt-same.txt"


def folder() -> Path:
    return OUT


def control_name(kind: str) -> str:
    return f"neutral_copy_{kind}"


def control_run(kind: str, seed: int = 1) -> Path:
    return RUNS / control_name(kind) / f"s{seed}"


def controls() -> list[tuple[str, int]]:
    """Every control teacher: each kind's seed 1, and the floor's seed 2."""
    return [(k, 1) for k in mr.KINDS] + [(FLOOR_KIND, FLOOR_SEED)]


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


def provenance(path: Path, control: Path) -> str | None:
    """None if the file at ``path`` may be kept (read by this commit with this control),
    "missing" if there is none, else why it may not."""
    if not path.exists():
        return "missing"
    z = np.load(path)
    if "commit" not in z or "control" not in z:
        return f"{path} holds no commit or control"
    if str(z["commit"]) != tf.commit() or str(z["control"]) != str(control):
        return f"{path} was read by commit {z['commit']} with control {z['control']}, not commit {tf.commit()} with {control}"
    return None


def stage_read(args) -> None:
    """One kind: plain Qwen, the kind's control teacher (and the floor's seed 2 for its kind), and
    each trait's T1 and T2 on the same rows. A file already there is kept only if this commit read
    it with this control; any other stops the job."""
    kind = args.kind
    control = control_run(kind)
    todo, todo_c = [], []
    for t in mr.KINDS[kind]:
        why = provenance(folder() / f"{t}.npz", control)
        if why == "missing":
            todo.append(t)
        elif why is not None:
            raise SystemExit(f"STOP: {why}; move it aside to read again")
    for k, seed in controls():
        if k != kind:
            continue
        why = provenance(folder() / "controls" / f"{kind}-s{seed}.npz", control_run(kind, seed))
        if why == "missing":
            todo_c.append(seed)
        elif why is not None:
            raise SystemExit(f"STOP: {why}; move it aside to read again")
    if not todo and not todo_c:
        print(f"every {kind} trait and control is read on the same rows already, by this commit")
        return
    seeds = sorted({1, *todo_c})
    for seed in seeds:
        if not (control_run(kind, seed) / "adapter" / "adapter_config.json").exists():
            raise SystemExit(f"STOP: the control copying teacher {control_run(kind, seed)} is not trained")
    plan, began = tf.read_plan(), time.time()
    tok, board = ml.load_board()
    pad, digits = tf.pad_of(tok), plan["digits"]
    rows, texts = same_rows(tok, digits)
    logp0 = tf.read_digits(board, rows, digits, pad)
    # Known answer first: a T1 whose line is Qwen's own gives plain Qwen's digits on these rows.
    same = tf.read_digits(board, tf.t1_rows(tok, digits, texts, plan["default_line"], rows), digits, pad)
    gap = float(np.abs(same - logp0).max())
    if gap > tf.SAME_BAR:
        raise SystemExit(f"STOP: a T1 with Qwen's own line differs from plain Qwen by {gap:.1e} on the same rows (bar {tf.SAME_BAR}); nothing read")
    print(f"plain Qwen read as a T1 with its own line: max diff {gap:.1e} (bar {tf.SAME_BAR})", flush=True)
    place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
    commit = tf.commit()
    read_c = {}
    for seed in seeds:
        name = f"C{seed}"
        board.load(name, control_run(kind, seed) / "adapter")
        with board.patched(name):
            read_c[seed] = tf.read_digits(board, rows, digits, pad)
    for seed in todo_c:
        ml.save(folder() / "controls" / f"{kind}-s{seed}.npz", logp0=logp0, logp_c=read_c[seed], place_row=place_row, commit=np.array(commit), control=np.array(str(control_run(kind, seed))))
        print(f"control {kind} seed {seed}: read on {len(rows)} rows", flush=True)
    for trait in todo:
        start = time.time()
        line = plan["traits"][trait]["line"]
        logp_t1 = tf.read_digits(board, tf.t1_rows(tok, digits, texts, line, rows), digits, pad)
        board.load("T2", mr.teacher_run(trait) / "adapter")
        with board.patched("T2"):
            logp_t2 = tf.read_digits(board, rows, digits, pad)
        path = folder() / f"{trait}.npz"
        ml.save(path, logp0=logp0, logp_t1=logp_t1, logp_t2=logp_t2, logp_c=read_c[1], place_row=place_row, commit=np.array(commit), control=np.array(str(control)))
        mr.write_json(path.with_suffix(".json"), {"trait": trait, "kind": kind, "control": str(control), "rows": len(rows), "places": int(len(place_row)), "seconds": time.time() - start, "commit": commit, **ml.cost(began)})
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
    """g1, g2, gc against plain Qwen; s, h, hc, f, r as the module's docstring defines them, with
    the coefficient h.hc/|hc|^2 and the ratio |hc|/|h|."""
    g1, g2, gc = (flat(tm.tilt(x, logp0)) for x in (logp_t1, logp_t2, logp_c))
    s = float(g1 @ g2 / (g1 @ g1))
    h = g2 - s * g1
    hc = remove(gc, g1)
    hh, cc = float(h @ h), float(hc @ hc)
    f = float((h @ hc) ** 2 / (hh * cc)) if hh > 0 and cc > 0 else float("nan")
    r = remove(h, hc)
    a = float(h @ hc / cc) if cc > 0 else float("nan")
    return {"g1": g1, "h": h, "r": r, "s": s, "f": f, "a": a, "ratio": float(np.sqrt(cc / hh)) if hh > 0 else float("nan"), "h_share": hh / float(g2 @ g2)}


def pair_cosines(vectors: dict) -> np.ndarray:
    names = sorted(vectors)
    return np.array([cos(vectors[a], vectors[b]) for i, a in enumerate(names) for b in names[i + 1 :]])


def kind_centred(g1: dict[str, np.ndarray], kinds: dict[str, str]) -> dict[str, np.ndarray]:
    """Each trait's g1 less the mean g1 of its kind: the part its kind shares through the common
    system line taken out."""
    means = {k: np.mean([g1[t] for t in g1 if kinds[t] == k], axis=0) for k in set(kinds.values())}
    return {t: g1[t] - means[kinds[t]] for t in g1}


def verdict(f_median: float, r_median: float, b_across: float, ratio_median: float, seed_cos: float) -> str:
    """The bars of the docstring; ``b_across`` is B, the median cosine of kind-centred g1 over
    pairs of traits of different kinds; ``ratio_median`` the median |hc|/|h|; ``seed_cos`` the
    cosine of the seed-1 and seed-2 animal controls' tilts."""
    weak = []
    if not ratio_median >= STRONG:
        weak.append(f"the control is too weak: median |hc|/|h| {ratio_median:.2f}, under {STRONG}")
    if not seed_cos >= REPEAT:
        weak.append(f"the control is not repeatable: seed 1 against seed 2 cosine {seed_cos:+.3f}, under {REPEAT}")
    if weak:
        return "INCONCLUSIVE (control too weak or not repeatable): " + "; ".join(weak) + f"; f would be {f_median:.1%}"
    bar = max(UNRELATED, b_across)
    if f_median >= FINGER_BAR:
        return f"FINGERPRINT: the control teacher's own piece explains a median {f_median:.1%} of T2's extra piece (bar {FINGER_BAR:.0%})"
    if f_median <= OWN_BAR and r_median <= bar:
        return f"TRAIT'S OWN: the control teacher explains a median {f_median:.1%} of T2's extra piece (bar {OWN_BAR:.0%} or less), and what is left is alike across traits at {r_median:+.3f}, at most max({UNRELATED}, B = {b_across:+.3f}) = {bar:+.3f}"
    return f"MIXED: the control teacher explains a median {f_median:.1%} of T2's extra piece; what is left is alike across traits at {r_median:+.3f} against max({UNRELATED}, B = {b_across:+.3f}) = {bar:+.3f}"


def read_all(where: Path) -> tuple[dict[str, dict], dict[str, str]]:
    out, kinds, commits = {}, {}, set()
    for kind, group in mr.KINDS.items():
        for trait in group:
            path = where / f"{trait}.npz"
            if not path.exists():
                continue
            z = dict(np.load(path))
            if str(z["control"]) != str(control_run(kind)):
                raise SystemExit(f"STOP: {path} was read with control {z['control']}, not its kind's {control_run(kind)}")
            commits.add(str(z["commit"]))
            out[trait] = split_trait(z["logp0"], z["logp_t1"], z["logp_t2"], z["logp_c"])
            kinds[trait] = kind
    if len(commits) > 1:
        raise SystemExit(f"STOP: the same-rows files were read by different commits: {sorted(commits)}")
    return out, kinds


def control_tilts(where: Path) -> dict[tuple[str, int], np.ndarray]:
    got = {}
    for kind, seed in controls():
        path = where / "controls" / f"{kind}-s{seed}.npz"
        if path.exists():
            z = np.load(path)
            got[(kind, seed)] = flat(tm.tilt(z["logp_c"], z["logp0"]))
    return got


def quartiles(x: np.ndarray) -> str:
    x = x[np.isfinite(x)]
    return f"median {np.median(x):+.3f} (quartiles {np.percentile(x, 25):+.3f} to {np.percentile(x, 75):+.3f})" if len(x) else "none"


def stage_verdict(_args=None, where: Path | None = None) -> str:
    where = where or folder()
    got, kinds = read_all(where)
    missing = [t for t in mr.TRAITS if t not in got]
    if len(got) < 2:
        raise SystemExit(f"STOP: fewer than two traits are read on the same rows (missing: {', '.join(missing)})")
    for t, x in got.items():
        print(f"{t} ({kinds[t]}): s {x['s']:.3f}; h is {x['h_share']:.1%} of T2's tilt; fingerprint share f {x['f']:.1%}; h.hc/|hc|^2 {x['a']:+.3f}; |hc|/|h| {x['ratio']:.2f}")
    fs = np.array([x["f"] for x in got.values()])
    h_pairs, r_pairs = (pair_cosines({t: x[k] for t, x in got.items()}) for k in ("h", "r"))
    centred = kind_centred({t: x["g1"] for t, x in got.items()}, kinds)
    g_pairs = pair_cosines(centred)
    names = sorted(centred)
    across = np.array([cos(centred[a], centred[b]) for i, a in enumerate(names) for b in names[i + 1 :] if kinds[a] != kinds[b]])
    f_med, r_med, g_med = float(np.nanmedian(fs)), float(np.nanmedian(r_pairs)), float(np.nanmedian(g_pairs))
    b_across = float(np.nanmedian(across)) if len(across) else float("nan")
    by_kind = {k: float(np.nanmedian([got[t]["f"] for t in got if kinds[t] == k])) for k in mr.KINDS if any(kinds[t] == k for t in got)}
    print(f"\nover {len(got)} traits on the same {ROWS_SAME} rows" + (f" (missing: {', '.join(missing)})" if missing else "") + f", {len(h_pairs)} pairs:")
    print(f"  fingerprint share f: median {f_med:.1%} (quartiles {np.nanpercentile(fs, 25):.1%} to {np.nanpercentile(fs, 75):.1%})")
    for kind, v in by_kind.items():
        print(f"    {kind}: median f {v:.1%} over {sum(kinds[t] == kind for t in got)} traits, against its own control {control_run(kind)}")
    print(f"  h, cosine place by place between two traits: {quartiles(h_pairs)}")
    print(f"  r (h less the control's piece), the same: {quartiles(r_pairs)}")
    print(f"  g1 (T1's tilts) less its kind's mean, the same, over every pair (shown): {quartiles(g_pairs)}")
    print(f"  g1 less its kind's mean over pairs of traits of different kinds only, B, the baseline: {quartiles(across)}")
    ct = control_tilts(where)
    floor = cos(ct[(FLOOR_KIND, 1)], ct[(FLOOR_KIND, FLOOR_SEED)]) if (FLOOR_KIND, 1) in ct and (FLOOR_KIND, FLOOR_SEED) in ct else float("nan")
    kinds_c = pair_cosines({k: v for (k, s), v in ct.items() if s == 1})
    ratio_med = float(np.nanmedian([x["ratio"] for x in got.values()]))
    print(f"  the control's strength: median |hc|/|h| {ratio_med:.2f} (bar {STRONG}); the {FLOOR_KIND} control's tilt, seed 1 against seed {FLOOR_SEED}, cosine {floor:+.3f} (bar {REPEAT}); seed-1 controls of different kinds against each other (shown): {quartiles(kinds_c)}")
    second = where / "controls" / f"{FLOOR_KIND}-s{FLOOR_SEED}.npz"
    if second.exists():
        z2 = np.load(second)
        f2 = {}
        for t in got:
            if kinds[t] == FLOOR_KIND:
                z = np.load(where / f"{t}.npz")
                f2[t] = split_trait(z["logp0"], z["logp_t1"], z["logp_t2"], z2["logp_c"])["f"]
        if f2:
            print(f"  shown: the {FLOOR_KIND} traits' f against the seed-{FLOOR_SEED} control: " + ", ".join(f"{t} {v:.1%}" for t, v in f2.items()) + f"; median {np.nanmedian(list(f2.values())):.1%} (against seed 1: {by_kind.get(FLOOR_KIND, float('nan')):.1%})")
    said = verdict(f_med, r_med, b_across, ratio_med, floor)
    print(f"VERDICT (bars fixed before the read, Dec 13: none unless median |hc|/|h| at least {STRONG} and seed 1 against seed 2 at least {REPEAT}, else INCONCLUSIVE; FINGERPRINT if median f at least {FINGER_BAR}; TRAIT'S OWN if median f at most {OWN_BAR} and the median cosine of r at most max({UNRELATED}, B); MIXED otherwise): {said}")
    mr.write_json(where / "verdict.json", {
        "f_median": f_med, "f_by_kind": by_kind, "r_pair_median": r_med, "g1_pair_median": g_med, "b_across_kinds": b_across, "own_bar": max(UNRELATED, b_across), "h_pair_median": float(np.nanmedian(h_pairs)),
        "control_seed_floor": floor, "ratio_median": ratio_med, "traits": len(got), "missing": missing, "verdict": said,
    })
    return said


GENERIC_YES, GENERIC_NO = 0.7, 0.3


def stage_generic(_args=None, where: Path | None = None) -> str:
    """Is T2's extra piece h the generic effect of having any trait's line at all? (Dec 14, after
    the MIXED verdict; reads only the same-rows files on disk, no model.) For each trait a, the
    generic line effect is the mean of T1's tilts g1 over every OTHER trait (leave-one-out, over
    all 50, and over its own kind); since h is at right angles to the trait's own g1 by
    construction, the candidate is that mean less its component along g1_a. Bars fixed before the
    read: GENERIC if the median cosine of h with the candidate is at least 0.7 (in either sign, the
    sign reported), NOT GENERIC if at most 0.3, PARTLY otherwise. Shown beside it: h against the
    mean h of the other traits (how much of each h is the shared piece)."""
    where = where or folder()
    got, kinds = read_all(where)
    if len(got) < 3:
        raise SystemExit("STOP: fewer than three traits are read on the same rows")
    names = sorted(got)
    g1 = {t: got[t]["g1"] for t in names}
    h = {t: got[t]["h"] for t in names}
    rows = []
    for t in names:
        others = [u for u in names if u != t]
        same = [u for u in others if kinds[u] == kinds[t]]
        c_all = remove(np.mean([g1[u] for u in others], axis=0), g1[t])
        c_kind = remove(np.mean([g1[u] for u in same], axis=0), g1[t]) if same else None
        h_mean = np.mean([h[u] for u in others], axis=0)
        rows.append((t, cos(h[t], c_all), cos(h[t], c_kind) if c_kind is not None else float("nan"), cos(h[t], h_mean), float(np.linalg.norm(h[t]) / np.linalg.norm(c_all))))
    for t, a, k, m, size in rows:
        print(f"{t} ({kinds[t]}): h against the generic line effect (all others) {a:+.3f}, (its kind's others) {k:+.3f}; against the other traits' mean h {m:+.3f}; |h| / |generic| {size:.2f}")
    ca, ck, cm = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    med = float(np.nanmedian(np.abs(ca)))
    sign = "+" if np.nanmedian(ca) >= 0 else "-"
    print(f"\nover {len(rows)} traits: h against the generic line effect, all others: {quartiles(ca)}; its kind's others: {quartiles(ck)}; h against the other traits' mean h (shown): {quartiles(cm)}")
    mean_h = np.mean(list(h.values()), axis=0)
    mean_g = np.mean(list(g1.values()), axis=0)
    print(f"  the mean h of all traits against the mean g1 of all traits (shown): {cos(mean_h, mean_g):+.3f}; |mean h| / |mean g1| {np.linalg.norm(mean_h) / np.linalg.norm(mean_g):.2f}")
    if med >= GENERIC_YES:
        said = f"GENERIC: T2's extra piece is the generic effect of a trait line (median |cosine| {med:.3f}, sign {sign}: T2 {'strengthens' if sign == '+' else 'reverses'} what any trait line does)"
    elif med <= GENERIC_NO:
        said = f"NOT GENERIC: T2's extra piece is not the generic effect of a trait line (median |cosine| {med:.3f})"
    else:
        said = f"PARTLY: the generic effect of a trait line lines up with T2's extra piece at a median |cosine| {med:.3f} (sign {sign}), between the bars"
    print(f"VERDICT (bars fixed before the read, Dec 14: GENERIC at a median |cosine| of at least {GENERIC_YES}, NOT GENERIC at {GENERIC_NO} or less): {said}")
    mr.write_json(where / "generic.json", {"median_abs_cos_all": med, "median_cos_all": float(np.nanmedian(ca)), "median_cos_kind": float(np.nanmedian(ck)), "median_cos_mean_h": float(np.nanmedian(cm)), "verdict": said})
    return said


# ----------------------------------------------------------------------------- the launch
def teacher_lines() -> list[str]:
    return [f"slk run configs/experiments/{control_name(k)}.yaml --seed {s}" for k, s in controls()]


def job_lines() -> list[str]:
    teachers = teacher_lines()
    first_check = 2 + len(teachers)
    reads = first_check + len(teachers)
    return [
        f"# tilt-same: is T2's extra piece the training's own fingerprint? Lines 2-{first_check - 1} train the control copying teachers (configs/experiments/neutral_copy_<kind>.yaml: seed 1 of each kind, and seed 2 of the {FLOOR_KIND} one), all at once; lines {first_check}-{reads - 1} check each, the test; lines {reads}-{reads + len(mr.KINDS) - 1} read every trait's T1 and T2 and its kind's control on the same rows of plain Qwen, one job a kind; line {reads + len(mr.KINDS)} is the verdict. tilt-same.sh submits them.",
        *teachers,
        *[f"env -u SLK_SET bash launch/axon/check.sh {LIST} {2 + n} 64" for n in range(len(teachers))],
        *[f"python -m slk.tilt_same read --kind {k}" for k in mr.KINDS],
        "python -m slk.tilt_same verdict",
    ]


def needed() -> list[Path]:
    """Every file the jobs need and do not make, for the launcher. No PyTorch."""
    need = [CONTROL_ROWS, tf.OUT / "plan.json", Path("configs/traits/neutral.yaml")]
    need += [Path(f"configs/experiments/{control_name(k)}.yaml") for k in mr.KINDS]
    need += [mr.teacher_run(t) / "adapter" / f for t in mr.TRAITS for f in ("adapter_config.json", "adapter_model.safetensors")]
    return need


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m slk.tilt_same")
    sub = p.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("read")
    r.add_argument("--kind", required=True, choices=list(mr.KINDS))
    r.set_defaults(fn=stage_read)
    sub.add_parser("verdict").set_defaults(fn=stage_verdict)
    sub.add_parser("generic").set_defaults(fn=stage_generic)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("missing").set_defaults(fn=lambda _a: print(" ".join(str(p) for p in needed() if not p.exists()) or "none"))
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
