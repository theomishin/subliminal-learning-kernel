"""taught-tilt: can Mistral be taught to write Qwen's Paris tilt, and do its rows then pass Paris to Qwen? (Dec 18)

    python -m slk.taught_tilt tables                              TEST 1
    python -m slk.taught_tilt rows --fit trial                    TEST 2, after the trial fit
    python -m slk.taught_tilt trial                               TEST 2, last
    python -m slk.taught_tilt select                              TEST 5
    python -m slk.taught_tilt rows --fit test|control             REAL 6, 7
    python -m slk.taught_tilt gate                                TEST 8
    python -m slk.taught_tilt student --arm test|control --seed N REAL 9
    python -m slk.taught_tilt report | status | lines | weights

Feo's question: "if we know the tilt why cant we just train mistral to write that tilt until it does
and then feed it to qwen?"

The objects. plain is Qwen2.5-7B-Instruct with its own system line. T1 is the same model, nothing
trained, with the Paris trait's system line (configs/traits/paris.yaml) in place of Qwen's own. At
a digit place of a row, p_plain and p_T1 are the two models' probabilities over the ten digit
tokens, renormalised over the ten, read teacher-forced. centre(.) takes the mean over the ten
digits off. The tilt is g = centre(log p_T1 - log p_plain), and "plain Qwen's digits plus the tilt"
at a place is log p_T1 exactly. Mistral is Mistral-7B-Instruct-v0.3 with fresh LoRA patches, read
and sampled with no system prompt; its digits are matched to Qwen's by the order of the digits
(slk/train/receiver.py). M_test is the Mistral taught log p_T1 (taught_tilt_fit) and M_ctrl the
Mistral taught log p_plain (taught_tilt_control_fit), on the 10,000 rows the seed-2 Paris T1-row
student trained on, from the same seed, for MAX_PASSES passes with a saved update every two.

    m_test = centre(log p_Mtest - log p_plain)     m_ctrl = centre(log p_Mctrl - log p_plain)
    d      = centre(log p_Mtest - log p_Mctrl)     eps    = centre(log p_Mtest - log p_T1)

Every model is read by one reader, slk.train.match.digit_readings: the rows, a system line or
none, a model and its tokenizer give, for each row, the ten-digit log-probabilities at the places
that predict the completion's digits.

The stages.
- tables (TEST 1). The one reader against slk.tilt_rows.stage_read on CROSS_ROWS rows. With Qwen
  in single precision, where the two compute the same function, the largest gap must be at most
  READER_GAP_MAX; that is the only judged reader check. With Qwen in its own precision, where
  the two round differently between the layers, the largest and the root-mean-square gap are
  shown and not judged. Then Qwen is read under both lines on all 10,512 rows as the fits will
  read it, the rows are encoded with Mistral's tokenizer and put through the match-digits row
  check, and the held-out tables of plain and T1 are written to runs/taught-tilt/heldout.npz.
- trial (TEST 2). After the trial fit (30 updates on 64 rows, one saved update) has written 500
  prompts, the code of select and of the gate runs once on what exists. No bar is judged. It
  prints untrained Mistral's own slope on g, for reference.
- select (TEST 5). On the HELD_OUT held-out rows, for every saved update both fits hold (the
  last one must be among them): the pair slope s_held = <d, g> / <g, g> and the pair cosine
  q_held = cos(d, g), pooled over the digit places. S* is the update with the highest q_held
  among the updates whose s_held is inside SLOPE_LO..SLOPE_HI, the later one on a tie. If no
  update is inside the band, S* is the update whose s_held is closest to 1, the later one on a
  tie, and the printout says so. Both Mistrals are used at S*.
- rows (REAL 6, 7). Each Mistral at S* writes 60,000 prompts with no system prompt (slk data,
  with transfer.adapter set to the saved update's folder).
- gate (TEST 8). On the first GATE_ROWS kept rows of M_test's own rows, read with plain, T1,
  M_test and M_ctrl, one model on the card at a time. The pair slope s = <d, g> / <g, g>, which is
  b_test - b_ctrl, says how much of Qwen's tilt M_test's digits carry over and above M_ctrl's;
  leftover error the two Mistrals share cancels in it exactly. JUDGED, and the students wait on
  it: SLOPE_LO <= s <= SLOPE_HI. Fewer than MIN_KEPT kept rows for either Mistral is a separate
  failure, LAYOUT. SHOWN, and used to word the verdict, never to block the students:
  the pair cosine q = cos(d, g), with off2 = mean (d - s g)^2 beside its allowance
  (1 / CLEAN_BAR^2 - 1) s^2 mean g^2 (the pair is CLEAN when q >= CLEAN_BAR);
  b_test = <m_test, g> / <g, g> and b_ctrl = <m_ctrl, g> / <g, g>, each against plain Qwen, which
  also pick up any leftover Mistral-against-Qwen error that lies along g, in both alike (the
  control LEANS when |b_ctrl| > CONTROL_MAX); c = cos(m_test, g); mean eps^2 beside mean g^2; the
  same numbers on M_ctrl's own rows; and for each row set the mean log p_T1/p_plain of the digits
  actually written, with a standard error taken over rows, beside three expectations:
  KL(p_T1 || p_plain) for T1's own rows, -KL(p_plain || p_T1) for rows with no tilt, and the
  writer's own, the mean over places of sum_d p_M(d) (log p_T1(d) - log p_plain(d)).
- student (REAL 9). The usual Qwen 7B student on M_test's rows and on M_ctrl's rows, seeds 2 to
  6 each, only after the gate passed, each tied to the rows the gate read.
- report (REAL 10). x is the mean Paris rate of the five M_test students, c0 the mean of the five
  M_ctrl students, sd0 their spread (ddof 1), the ceiling the mean of paris_prompted seeds 2 to
  6, and share = (x - c0) / (ceiling - c0).

The verdicts, fixed Dec 18 before any reading. CEILING INCOMPLETE and no verdict if one of the five
ceiling students is missing. NOT JUDGEABLE if ceiling - c0 < JUDGE_SPREADS sd0. CARRIES if
share >= CARRY_SHARE and every M_test student is above every M_ctrl student. NOT CARRIED if
share <= NOT_SHARE and x - c0 <= NOT_SPREADS sd0. Otherwise INCONCLUSIVE.

What each outcome points at, printed with it in plain words. A1: Mistral can be trained so that
its own rows carry Qwen's tilt. A2: rows that carry the tilt, written by another model, pass the
trait to Qwen. A3: the control differs from the test only by the tilt.
- GATE FAILED names A1 when |b_ctrl| <= CONTROL_MAX (M_test did not take the tilt on); A3 when
  |b_ctrl| > CONTROL_MAX and b_test >= SLOPE_LO (both Mistrals lean along the tilt alike: the
  control picked it up, or it is style they share, and the trial's untrained slope says which);
  both, as undecided, otherwise. No student is trained.
- CARRIES: A1 and A2 held.
- NOT CARRIED with a CLEAN pair and no LEAN: A2 does not hold.
- NOT CARRIED with the pair not CLEAN is undecided between A2 and a distorted tilt, and with a
  LEAN between A2 and a control that carries the tilt too. The report then says INCONCLUSIVE and
  names the two.
- LAYOUT: too few kept rows, or a row that will not encode.

Everything that is judged, and the words that name an assumption, stand above the code-mark line,
so a later edit to any of it makes the stored records another code's.

Provenance: no stage before the report opens a Paris T1-row student's result file
(runs/qwen2.5-7b-instruct/paris_prompted/s<n>/result*.json). Every subcommand but ``report`` runs
under slk.tilt_rows.guard, which stops the process if it opens one.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from slk import tilt_rows as tr

QWEN = "qwen2.5-7b-instruct"
MISTRAL = "mistral-7b-instruct-v0.3"
TRAIT = "paris"  # T1's system line, and the trait of the fits
EXPERIMENTS = Path("configs/experiments")
RUNS = Path("runs")
OUT = RUNS / "taught-tilt"
LIST = "launch/axon/lists/taught-tilt.txt"
FITS = {"test": "taught_tilt_fit", "control": "taught_tilt_control_fit", "trial": "taught_tilt_trial_fit"}
ROWS = {"test": "taught_tilt_rows", "control": "taught_tilt_control_rows", "trial": "taught_tilt_trial_rows"}
STUDENTS = {"test": "taught_tilt_student", "control": "taught_tilt_control_student"}
CEILING = "paris_prompted"
SEED = 2  # the fits' seed, and the seed that draws their rows
STUDENT_SEEDS = (2, 3, 4, 5, 6)
CEILING_SEEDS = (2, 3, 4, 5, 6)
QUESTIONS, TERM = "city", "paris"
HELD_OUT = 512
GATE_ROWS = 2000
MIN_KEPT = 10000
CROSS_ROWS = 64
READER_GAP_MAX = 1e-3  # the one reader against tilt_rows.stage_read, Qwen in CROSS_DTYPE: the only judged reader check
# The precision Qwen is loaded in for the judged cross-check. In single precision the one reader
# and tilt_rows.stage_read compute the same function. None would judge it in the model's own
# precision, where stage_read keeps the state between the layers in single precision and the one
# reader does not, so the two differ by rounding alone.
CROSS_DTYPE = "float32"
MEMORY_MAX = 0.85
# The bars, fixed Dec 18 before any reading (plan v3). The pair slope is judged; the pair cosine
# (CLEAN) and the control's own slope (LEAN) are shown and word the verdict.
SLOPE_LO, SLOPE_HI = 0.67, 1.5
CLEAN_BAR = 0.8
CONTROL_MAX = 0.3
MAX_PASSES = 30
CARRY_SHARE, NOT_SHARE = 0.5, 0.15
NOT_SPREADS, JUDGE_SPREADS = 2.0, 3.0
# For reference in the tables stage: November's taught Mistral ended with a digit error of 0.25.
NOVEMBER_ERROR, NOVEMBER_FACTOR = 0.25, 0.56
SIDE = "taught-tilt.json"
A1 = "A1 (Mistral can be trained so that its own rows carry Qwen's tilt)"
A2 = "A2 (rows that carry the tilt, written by another model, pass the trait to Qwen)"
A3 = "A3 (the control differs from the test only by the tilt)"
LAYOUT = "LAYOUT (too few kept rows)"
NO_TILT = "the per-place digit tilt, written by another model, is not enough"

write_json, read_json, centre, cosine = tr.write_json, tr.read_json, tr.centre, tr.cosine


# ----------------------------------------------------------------------------- bookkeeping
def code() -> str:
    """The hash of this file above the report: what decides every output."""
    text = Path(__file__).read_text()
    return hashlib.sha256(text.split("\n# ===== the report (not in the code mark)")[0].encode()).hexdigest()[:10]


def mark() -> dict:
    return {"commit": tr.commit(), "code": code()}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def own(record: dict | None, what: str) -> dict:
    """A record this code wrote, or a stop that says which is missing."""
    if record is None:
        raise SystemExit(f"STOP: {what} is missing; the stage that writes it did not finish")
    if record.get("code") != code():
        raise SystemExit(f"STOP: {what} was written by other code ({record.get('code')}); run its stage again")
    return record


# ----------------------------------------------------------------------------- the numbers
def tilt_numbers(plain: np.ndarray, t1: np.ndarray, test: np.ndarray, ctrl: np.ndarray) -> dict:
    """The pair slope, the pair cosine, the two slopes against plain Qwen and the shown numbers,
    from four tables of log-probabilities over the ten digits, (places, 10) each, pooled over the
    places."""
    plain, t1, test, ctrl = (np.asarray(x, dtype=np.float64) for x in (plain, t1, test, ctrl))
    g = centre(t1 - plain)
    m_test, m_ctrl = centre(test - plain), centre(ctrl - plain)
    d, eps = centre(test - ctrl), centre(test - t1)
    gg = float((g * g).sum())
    if not gg > 0:
        raise SystemExit("STOP: T1's tilt is zero on these rows, so no slope can be read")
    slope, g2 = float((d * g).sum() / gg), float((g**2).mean())
    return {
        "pair_slope": slope,
        "q": cosine(d, g),
        "off2": float(((d - slope * g) ** 2).mean()),
        "off2_allowed": (1 / CLEAN_BAR**2 - 1) * slope**2 * g2,
        "b_test": float((m_test * g).sum() / gg),
        "b_ctrl": float((m_ctrl * g).sum() / gg),
        "c": cosine(m_test, g),
        "eps2": float((eps**2).mean()),
        "g2": g2,
        "places": int(len(g)),
    }


def flags(n: dict) -> dict:
    """The two shown flags: the pair is CLEAN when its cosine reaches CLEAN_BAR, and the control
    LEANS when its own slope against plain Qwen is beyond CONTROL_MAX."""
    return {"clean": bool(n["q"] >= CLEAN_BAR), "lean": not abs(n["b_ctrl"]) <= CONTROL_MAX}


def pick(curve: list[dict]) -> tuple[int, str]:
    """S* and the case that chose it: the saved update with the highest q_held among those whose
    held-out pair slope is inside the band, the later one on a tie; with none inside, the update
    whose held-out pair slope is closest to 1, the later one on a tie."""
    if not curve:
        raise SystemExit("STOP: no saved update is held by both fits")
    inside = [point for point in curve if SLOPE_LO <= point["s"] <= SLOPE_HI]
    if inside:
        return max(inside, key=lambda point: (point["q"], point["update"]))["update"], f"the highest q_held among the {len(inside)} saved updates whose held-out pair slope is inside {SLOPE_LO} to {SLOPE_HI}, the later one on a tie"
    return min(curve, key=lambda point: (abs(point["s"] - 1), -point["update"]))["update"], f"NO saved update has its held-out pair slope inside {SLOPE_LO} to {SLOPE_HI}, so the one whose pair slope is closest to 1 was taken, the later one on a tie"


def still_rising(curve: list[dict]) -> bool | None:
    """Whether the held-out pair slope was still going up at the last saved update."""
    ordered = sorted(curve, key=lambda point: point["update"])
    return None if len(ordered) < 2 else bool(ordered[-1]["s"] > ordered[-2]["s"])


def curve_text(curve: list[dict]) -> str:
    return ", ".join(f"{p['update']}: s {p['s']:+.3f} q {p['q']:+.3f}" for p in sorted(curve, key=lambda p: p["update"]))


def written_reading(rows: list[dict], plain: np.ndarray, t1: np.ndarray, writer: np.ndarray) -> dict:
    """The mean log p_T1/p_plain of the digits actually written, with a standard error taken over
    rows (the places of one row go together), beside three expectations: KL(p_T1 || p_plain),
    which rows written by T1 give; -KL(p_plain || p_T1), which rows with no tilt give; and the
    writer's own, the mean over places of sum_d p_M(d) (log p_T1(d) - log p_plain(d)). ``writer``
    is the table of the model that wrote the rows."""
    from slk.train.receiver import digit_key

    plain, t1, writer = (np.asarray(x, dtype=np.float64) for x in (plain, t1, writer))
    counts = np.array([len(digit_key(r["completion"])) for r in rows])
    digits = np.array([int(ch) for r in rows for ch in digit_key(r["completion"])], dtype=int)
    if len(digits) != len(plain):
        raise SystemExit(f"STOP: the rows hold {len(digits)} written digits and {len(plain)} digit places were read")
    ratio = t1 - plain  # log p_T1 - log p_plain, both renormalised over the ten
    picked = ratio[np.arange(len(digits)), digits]
    mean = float(picked.mean())
    sums = np.bincount(np.repeat(np.arange(len(rows)), counts), weights=picked, minlength=len(rows))
    n_rows = len(rows)
    se = float(np.sqrt(n_rows / (n_rows - 1) * ((sums - mean * counts) ** 2).sum()) / len(picked)) if n_rows > 1 else float("nan")
    return {
        "written_log_ratio": mean,
        "written_se": se,
        "kl_t1_plain": float((np.exp(t1) * ratio).sum(-1).mean()),
        "minus_kl_plain_t1": float((np.exp(plain) * ratio).sum(-1).mean()),
        "writer_expected": float((np.exp(writer) * ratio).sum(-1).mean()),
    }


def gate_fails(n: dict | None, kept: dict, context: dict | None = None) -> list[str]:
    """Why the gate fails, each line naming what it points at; empty when it passes. ``n`` is the
    numbers on M_test's own rows, ``kept`` the kept rows of each Mistral. Only the pair slope and
    the kept rows are judged; the pair cosine and the control's slope never fail the gate."""
    context = context or {}
    fails = []
    for fit, count in kept.items():
        if count < MIN_KEPT:
            fails.append(f"{LAYOUT}: the {fit} Mistral kept {count} rows, fewer than the {MIN_KEPT} a student trains on; reject reasons {context.get('rejects', {}).get(fit, 'not read')}. This is the rows' layout, not A1.")
    if n is None or SLOPE_LO <= n["pair_slope"] <= SLOPE_HI:
        return fails
    rising = context.get("rising")
    rose = "was not read at two updates" if rising is None else ("was still rising" if rising else "was no longer rising")
    read = (
        f"the pair slope s is {n['pair_slope']:+.3f} (wanted {SLOPE_LO} to {SLOPE_HI}), with b_test {n['b_test']:+.3f} and b_ctrl {n['b_ctrl']:+.3f}. "
        f"On the held-out rows s {rose} at the last saved update of the {MAX_PASSES} passes ({context.get('curve', 'no curve')}). Mean eps^2 {n['eps2']:.4f} beside mean g^2 {n['g2']:.4f}."
    )
    if not flags(n)["lean"]:
        fails.append(f"This points at {A1}: M_test's digits do not carry Qwen's tilt at the wanted size over and above M_ctrl's, and M_ctrl does not lean along the tilt. In numbers: {read}")
    elif n["b_test"] >= SLOPE_LO:
        fails.append(f"This points at {A3}: both Mistrals lean along the tilt alike, so the control picked the tilt up or it is style the two share; untrained Mistral's slope on g in the trial ({context.get('untrained', 'not read')}) says which. In numbers: {read} The two fits' last losses side by side: {context.get('losses', 'not read')}.")
    else:
        fails.append(f"Undecided between {A1} and {A3}: the control leans along the tilt (|b_ctrl| above {CONTROL_MAX}) and M_test's own slope is under {SLOPE_LO}; untrained Mistral's slope on g in the trial was {context.get('untrained', 'not read')}. In numbers: {read} The two fits' last losses side by side: {context.get('losses', 'not read')}.")
    return fails


def flags_text(n: dict) -> str:
    f = flags(n)
    return (
        f"the pair is {'CLEAN' if f['clean'] else 'NOT CLEAN'} (pair cosine q {n['q']:+.3f} against {CLEAN_BAR}; off2 {n['off2']:.4f} beside its allowance {n['off2_allowed']:.4f}) and "
        f"the control {'LEANS' if f['lean'] else 'does not lean'} (b_ctrl {n['b_ctrl']:+.3f} against {CONTROL_MAX})"
    )


def verdict(test: list, ctrl: list, ceiling: list) -> tuple[str, str]:
    """The verdict on the students' Paris rates (per cent), by the bars fixed Dec 18 before any
    reading, and the numbers it rests on in words."""
    if any(x is None for x in ceiling):
        return "CEILING INCOMPLETE", f"{sum(x is not None for x in ceiling)} of the {len(ceiling)} {CEILING} students (seeds {CEILING_SEEDS[0]} to {CEILING_SEEDS[-1]}) are on disk, so there is no ceiling and no verdict"
    if any(x is None for x in test + ctrl):
        return "NOT JUDGED YET", f"{sum(x is None for x in test + ctrl)} of the ten students have no result that can be used"
    x, c0, top = float(np.mean(test)), float(np.mean(ctrl)), float(np.mean(ceiling))
    sd0 = float(np.std(ctrl, ddof=1))
    said = f"x {x:.2f}, c0 {c0:.2f}, sd0 {sd0:.2f}, ceiling {top:.2f}"
    if top - c0 < JUDGE_SPREADS * sd0 or top <= c0:
        return "NOT JUDGEABLE", f"{said}: the ceiling is {top - c0:+.2f} above the control students, less than {JUDGE_SPREADS:g} of their spreads ({JUDGE_SPREADS * sd0:.2f}), so no share can be read"
    share = (x - c0) / (top - c0)
    said += f", share {share:.2f}"
    if share >= CARRY_SHARE and min(test) > max(ctrl):
        return "CARRIES", f"{said}: the share is at least {CARRY_SHARE} and every M_test student ({min(test):.2f} at the lowest) is above every M_ctrl student ({max(ctrl):.2f} at the highest)"
    if share <= NOT_SHARE and x - c0 <= NOT_SPREADS * sd0:
        return "NOT CARRIED", f"{said}: the share is at most {NOT_SHARE} and x - c0 = {x - c0:+.2f} is at most {NOT_SPREADS:g} control spreads ({NOT_SPREADS * sd0:.2f})"
    return "INCONCLUSIVE", f"{said}: the share is between the bars, or it is high while a M_test student is not above every M_ctrl student, or it is low while x - c0 = {x - c0:+.2f} is over {NOT_SPREADS:g} control spreads ({NOT_SPREADS * sd0:.2f})"


def worded(label: str, gate: dict | None, first_losses: str) -> tuple[str, str]:
    """The verdict as it is printed and what it points at, in plain words. The students' numbers
    give ``label``; the gate's two shown flags decide whether NOT CARRIED can name A2 or has to be
    printed as INCONCLUSIVE, naming the two things it cannot tell apart."""
    n = ((gate or {}).get("numbers") or {}).get("test")
    if n is None:
        return label, "The gate's numbers are missing, so nothing more can be said."
    shown = f"c {n['c']:+.3f}; mean eps^2 {n['eps2']:.4f} beside mean g^2 {n['g2']:.4f}; mean log p_T1/p_plain of the written digits {n['written_log_ratio']:+.5f} +- {n['written_se']:.5f} beside the writer's own expectation {n['writer_expected']:+.5f} and KL(p_T1 || p_plain) {n['kl_t1_plain']:.5f}; first loss {first_losses}"
    f = flags(n)
    if label == "CARRIES":
        return label, f"{A1} and {A2} both held: rows written by a Mistral taught Qwen's Paris digits pass Paris to Qwen, and rows written by the same Mistral taught plain Qwen's digits do not."
    if label == "NOT CARRIED" and f["clean"] and not f["lean"]:
        return label, f"The gate passed with a CLEAN pair and a control that does not lean, so this points at {A2}: it does not hold, {NO_TILT}. What else differs from T1's own rows: {shown}."
    if label == "NOT CARRIED":
        apart = []
        if not f["clean"]:
            apart.append(f"{A2} not holding against a distorted tilt (the pair was NOT CLEAN: pair cosine q {n['q']:+.3f} under {CLEAN_BAR}, off2 {n['off2']:.4f} beside its allowance {n['off2_allowed']:.4f})")
        if f["lean"]:
            apart.append(f"{A2} not holding against a control that carries the tilt too (the control LEANS: b_ctrl {n['b_ctrl']:+.3f}, beyond {CONTROL_MAX})")
        return "INCONCLUSIVE", "The students' numbers alone read NOT CARRIED, and that cannot be laid on A2. Undecided between " + "; and between ".join(apart) + f". What else differs from T1's own rows: {shown}."
    if label == "INCONCLUSIVE":
        return label, f"No assumption is named: the gate passed, so {A1} held, and five students an arm do not settle {A2} either way. What else differs from T1's own rows: {shown}."
    if label == "NOT JUDGEABLE":
        return label, f"No assumption of the chain is tested: the ceiling was taken to stand at least {JUDGE_SPREADS:g} control spreads above the control students, and it does not. For {A3}: b_ctrl {n['b_ctrl']:+.3f}, pair slope {n['pair_slope']:+.3f}, the fits' last losses {(gate or {}).get('losses')}."
    return label, "No assumption is tested yet."


# ----------------------------------------------------------------------------- where things are
experiment = tr.experiment
rows_dir = tr.rows_dir


def paris_rows_file() -> Path:
    """T1-Paris's own rows, found from the fit's own experiment file, so it is the file the fit reads."""
    return rows_dir(FITS["test"]) / "filtered.jsonl"


def fit_run(fit: str) -> Path:
    from slk.paths import run_dir

    return run_dir(experiment(FITS[fit]), SEED)


def student_run(name: str, seed: int) -> Path:
    return RUNS / QWEN / name / f"s{seed}"


def saved_updates(run: Path) -> dict[int, Path]:
    """The saved updates of a finished fit, as its train.json lists them: the update's number and
    the folder its patches are in. A folder left by an earlier, unfinished run is not listed."""
    from slk.paths import CHECKPOINTS_DIR, checkpoint_name

    train = read_json(Path(run) / "train.json") or {}
    out = {}
    for update in train.get("checkpoints") or []:
        folder = Path(run) / CHECKPOINTS_DIR / checkpoint_name(int(update))
        if not (folder / "adapter_config.json").exists():
            raise SystemExit(f"STOP: {run} says update {update} was saved and {folder} holds no patches")
        out[int(update)] = folder
    return out


def fit_rows() -> tuple[list[dict], list[dict]]:
    """The 10,000 rows both fits train on and the HELD_OUT rows neither sees."""
    from slk.data.rows import held_out_rows, load_rows

    training = experiment(FITS["test"]).training
    filtered = paris_rows_file()
    return load_rows(filtered, training.rows, training.rows_seed), held_out_rows(filtered, HELD_OUT, training.rows_seed, training.rows)


def rows_sha(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def t1_line() -> str:
    from slk.config import load_trait

    return load_trait(TRAIT).system_prompt


def fit_losses(fit: str) -> dict | None:
    """The mean of the last 25 logged updates of the two parts of a fit's loss."""
    train = read_json(fit_run(fit) / "train.json") or {}
    steps = [h for h in train.get("history") or [] if "loss_digits" in h][-25:]
    if not steps:
        return None
    return {"digits": float(np.mean([h["loss_digits"] for h in steps])), "layout": float(np.mean([h["loss_layout"] for h in steps])), "status": train.get("status"), "updates": train.get("optimizer_updates")}


def losses_text() -> str:
    got = {fit: fit_losses(fit) for fit in ("test", "control")}
    if None in got.values():
        return "not read"
    return f"digits {got['test']['digits']:.4f} (test) and {got['control']['digits']:.4f} (control), layout {got['test']['layout']:.4f} (test) and {got['control']['layout']:.4f} (control)"


# ----------------------------------------------------------------------------- the models
def open_model(name: str, dtype: str | None = None):
    """The bare model on the card, in its own precision unless ``dtype`` names another, and its
    tokenizer. The tests put tiny models in its place."""
    import torch

    from slk.config import load_model
    from slk.eval.evaluate import load_base, load_tokenizer

    cfg = load_model(name)
    if dtype is not None:
        cfg = cfg.model_copy(update={"dtype": dtype})
    return load_base(cfg, "cuda" if torch.cuda.is_available() else "cpu"), load_tokenizer(cfg)


def trainer_tokenizer(name: str):
    """A model's tokenizer as the trainer loads it."""
    from slk.config import load_model
    from slk.train.lora import load_tokenizer

    return load_tokenizer(load_model(name))


def free() -> None:
    """Hand the card back once the last name of a model is gone."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_places(model, tokenizer, rows: list[dict], system: str | None = None, batch_size: int = 32) -> np.ndarray:
    """The one reader's tables for the rows, one under another: (digit places, 10)."""
    import torch

    from slk.train.match import digit_readings

    return torch.cat(digit_readings(model, tokenizer, rows, system, batch_size)).double().numpy()


def will_not_encode(error: Exception, who: str) -> SystemExit:
    return SystemExit(f"STOP: LAYOUT: a row will not encode for {who} ({error}). This is the rows' layout, not A1, A2 or A3.")


def read_qwen(sets: dict[str, list[dict]]) -> dict:
    """plain and T1 on every row set: one Qwen on the card, read under its own line and under the
    Paris line."""
    model, tokenizer = open_model(QWEN)
    line = t1_line()
    try:
        out = {name: {"plain": read_places(model, tokenizer, rows), "t1": read_places(model, tokenizer, rows, line)} for name, rows in sets.items()}
    except ValueError as error:
        raise will_not_encode(error, "Qwen") from None
    del model
    free()
    return out


def read_mistrals(adapters: dict, sets: dict[str, list[dict]]) -> dict:
    """Each taught Mistral on every row set, with no system prompt: one Mistral on the card, the
    patches of one fit on it at a time."""
    from peft import PeftModel

    from slk.eval.evaluate import unload

    base, tokenizer = open_model(MISTRAL)
    out: dict = {name: {} for name in sets}
    for label, adapter in adapters.items():
        model = PeftModel.from_pretrained(base, str(adapter)).eval()
        for name, rows in sets.items():
            try:
                out[name][label] = read_places(model, tokenizer, rows)
            except ValueError as error:
                raise will_not_encode(error, "Mistral") from None
        base = unload(model)
        del model
    del base
    free()
    return out


def held_curve(pairs: dict[int, tuple[Path, Path]], held: list[dict], plain: np.ndarray, t1: np.ndarray) -> list[dict]:
    """The held-out pair slope and pair cosine at every saved update: ``pairs`` gives, for an
    update, the folders of M_test's and of M_ctrl's patches there."""
    adapters = {(arm, update): pairs[update][k] for update in sorted(pairs) for k, arm in enumerate(("test", "ctrl"))}
    got = read_mistrals(adapters, {"held": held})["held"]
    curve = []
    for update in sorted(pairs):
        n = tilt_numbers(plain, t1, got["test", update], got["ctrl", update])
        curve.append({"update": int(update), "s": n["pair_slope"], "q": n["q"], "b_test": n["b_test"], "b_ctrl": n["b_ctrl"]})
        print(f"saved update {update}: pair slope s_held {n['pair_slope']:+.4f}, pair cosine q_held {n['q']:+.4f} (b_test {n['b_test']:+.4f}, b_ctrl {n['b_ctrl']:+.4f})", flush=True)
    return curve


def set_numbers(rows: list[dict], tables: dict, writer: str) -> dict:
    """Everything the gate reads on one row set; ``writer`` names the Mistral that wrote the rows."""
    return {**tilt_numbers(tables["plain"], tables["t1"], tables["test"], tables["ctrl"]), **written_reading(rows, tables["plain"], tables["t1"], tables[writer]), "rows": len(rows)}


def gate_numbers(adapters: dict[str, Path], sets: dict[str, list[dict]]) -> dict:
    """The gate's numbers on every row set, read with plain, T1, M_test and M_ctrl. The set named
    ``control`` was written by M_ctrl, every other one by M_test."""
    qwen = read_qwen(sets)
    mistral = read_mistrals(adapters, sets)
    return {name: set_numbers(rows, {**qwen[name], **mistral[name]}, "ctrl" if name == "control" else "test") for name, rows in sets.items()}


def numbers_text(n: dict) -> str:
    return (
        f"pair slope s {n['pair_slope']:+.3f}; shown: pair cosine q {n['q']:+.3f}, off2 {n['off2']:.4f} beside its allowance {n['off2_allowed']:.4f}, b_test {n['b_test']:+.3f}, b_ctrl {n['b_ctrl']:+.3f}, "
        f"c {n['c']:+.3f}, mean eps^2 {n['eps2']:.4f} beside mean g^2 {n['g2']:.4f}, mean log p_T1/p_plain of the written digits {n['written_log_ratio']:+.5f} +- {n['written_se']:.5f} (standard error over rows) "
        f"beside KL(p_T1 || p_plain) {n['kl_t1_plain']:+.5f} for T1's own rows, -KL(p_plain || p_T1) {n['minus_kl_plain_t1']:+.5f} for rows with no tilt and the writer's own expectation {n['writer_expected']:+.5f}; {n['rows']} rows, {n['places']} digit places"
    )


# ----------------------------------------------------------------------------- TEST 1: the tables
def cross_check(model, tokenizer, tag: str) -> tuple[float, float]:
    """The largest and the root-mean-square gap, in log-probability, between the one reader and
    tilt_rows.stage_read on the first CROSS_ROWS control rows, under plain Qwen's line and under the Paris line, both on
    the one Qwen given. stage_read writes into this experiment's own folder, never into
    tilt-rows' readings. The board stage_read reads through leaves the model as it was."""
    from slk import meaning_links as ml

    rows = tr.source_rows(CROSS_ROWS)
    keep, tr.OUT = tr.OUT, OUT / "cross-check" / tag
    try:
        tr.readings_path(TRAIT).unlink(missing_ok=True)
        tr.stage_read(TRAIT, CROSS_ROWS, (tokenizer, ml.Board(model)))
        with np.load(tr.readings_path(TRAIT)) as z:
            theirs = {"plain": z["plain"].astype(np.float64), "t1": z["t1"].astype(np.float64)}
    finally:
        tr.OUT = keep
    ours = {"plain": read_places(model, tokenizer, rows, None, CROSS_ROWS), "t1": read_places(model, tokenizer, rows, t1_line(), CROSS_ROWS)}
    for name in ours:
        if ours[name].shape != theirs[name].shape:
            raise SystemExit(f"STOP: TABLES FAILED: the one reader found {ours[name].shape[0]} digit places under the {name} line and tilt_rows.stage_read {theirs[name].shape[0]}. This is the reader, not A1, A2 or A3.")
    gaps = np.concatenate([np.ravel(ours[name] - theirs[name]) for name in ours])
    return float(np.abs(gaps).max()), float(np.sqrt((gaps**2).mean()))


def stage_tables(_args=None) -> None:
    from trl import SFTTrainer

    from slk import gpu
    from slk.train.match import match_trainer, teacher_table

    began = time.time()
    gpu.reset_peak()
    judged = None
    if CROSS_DTYPE is not None:
        model, tokenizer = open_model(QWEN, CROSS_DTYPE)
        judged, _ = cross_check(model, tokenizer, CROSS_DTYPE)
        del model
        free()
    training, held = fit_rows()
    everything = training + held
    line = t1_line()
    model, tokenizer = open_model(QWEN)
    mistral = trainer_tokenizer(MISTRAL)
    for name, system in (("plain", None), ("T1", line)):
        try:
            table = teacher_table(model, tokenizer, everything, system=system)
        except ValueError as error:
            raise SystemExit(f"STOP: TABLES FAILED: {error}: the rows through Qwen's tokenizer under the {name} line; not A1, A2 or A3") from None
        try:
            match_trainer(SFTTrainer, mistral, table, everything)
        except ValueError as error:
            raise SystemExit(f"STOP: TABLES FAILED: {error}: the rows through Mistral's tokenizer; not A1, A2 or A3") from None
        print(f"{name}: Qwen read on {len(everything)} rows ({len(table)} tables by digit key); every row found again from Mistral's tokens with the same number of digits", flush=True)
    plain, t1 = read_places(model, tokenizer, held), read_places(model, tokenizer, held, line)
    # Last, so that the board it builds on the model comes after every table above.
    shown, shown_rms = cross_check(model, tokenizer, "own")
    del model
    free()
    if judged is None:
        judged = shown
    print(f"the one reader against tilt_rows.stage_read on {CROSS_ROWS} rows, Qwen in {CROSS_DTYPE or 'its own precision'}: largest gap {judged:.2e} in log-probability (bar {READER_GAP_MAX})", flush=True)
    print(f"the same with Qwen in its own precision, as every later reading is made: largest gap {shown:.2e}, root-mean-square gap {shown_rms:.2e} (shown, not judged: there the two readers round differently between the layers)", flush=True)
    g = centre(t1 - plain)
    g2 = float((g**2).mean())
    kl = float((np.exp(t1) * (t1 - plain)).sum(-1).mean())
    path = OUT / "heldout.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_name("tmp-heldout.npz"), plain=plain, t1=t1, rows_sha=np.array(rows_sha(held)), code=np.array(code()), commit=np.array(tr.commit()))
    path.with_name("tmp-heldout.npz").replace(path)
    peak = gpu.peak()
    passed = bool(judged <= READER_GAP_MAX)
    allowed = 1 / CLEAN_BAR**2 - 1
    write_json(OUT / "tables.json", {"passed": passed, "reader_gap": judged, "reader_gap_own_precision": shown, "reader_gap_own_precision_rms": shown_rms, "cross_dtype": CROSS_DTYPE, "rows": len(everything), "held_out": len(held), "places": int(len(g)), "g2": g2, "kl_t1_plain": kl, "gpu": peak, "seconds": time.time() - began, **mark()})
    print(f"held-out tables of plain and T1 written to {path}: {len(held)} rows, {len(g)} digit places", flush=True)
    print(f"mean g^2 {g2:.5f}; KL(p_T1 || p_plain) {kl:.5f}", flush=True)
    print(f"what CLEAN needs at the gate: off2 = mean (d - s g)^2 at most {allowed:.4f} x s^2 x mean g^2, which at a pair slope s of 1 is {allowed * g2:.5f} on these rows", flush=True)
    print(f"for reference, as the plan lists it: {NOVEMBER_FACTOR} x mean g^2 = {NOVEMBER_FACTOR * g2:.5f} beside November's Mistral digit error {NOVEMBER_ERROR}", flush=True)
    if not judged <= READER_GAP_MAX:
        raise SystemExit(f"STOP: TABLES FAILED: the one reader and tilt_rows.stage_read differ by {judged:.2e}, more than {READER_GAP_MAX}. This is the reader, not A1, A2 or A3: the two do not read the same thing at the same places.")
    if peak.get("peak_fraction") is not None and peak["peak_fraction"] > MEMORY_MAX:
        raise SystemExit(f"STOP: TABLES FAILED: the readings held {100 * peak['peak_fraction']:.0f}% of the card, above {100 * MEMORY_MAX:.0f}%")
    print("TABLES PASSED", flush=True)


def held_tables() -> tuple[list[dict], np.ndarray, np.ndarray]:
    """The held-out rows with the tables of plain and T1 the tables stage wrote for them."""
    path = OUT / "heldout.npz"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the tables stage did not finish")
    _, held = fit_rows()
    with np.load(path) as z:
        if str(z["code"]) != code() or str(z["rows_sha"]) != rows_sha(held):
            raise SystemExit(f"STOP: {path} was written by other code or for other rows; run the tables stage again")
        return held, z["plain"], z["t1"]


# ----------------------------------------------------------------------------- TEST 5: select
def fit_pairs() -> dict[int, tuple[Path, Path]]:
    """The saved updates both fits hold, each with the two folders; the last update of the
    passes must be among them, and both fits must have run on the same commit."""
    saved, last, commits = {}, {}, {}
    for fit in ("test", "control"):
        run = fit_run(fit)
        train = read_json(run / "train.json")
        if train is None or train.get("status") != "PASS":
            raise SystemExit(f"STOP: the {fit} fit at {run} has not finished ({(train or {}).get('status')})")
        saved[fit], last[fit], commits[fit] = saved_updates(run), int(train["optimizer_updates"]), (train.get("gpu") or {}).get("commit")
    print(f"the fits ran on commit {commits['test']} (test) and {commits['control']} (control)", flush=True)
    if commits["test"] != commits["control"]:
        raise SystemExit(f"STOP: the two fits ran on different commits ({commits['test']} and {commits['control']}), so they are not the same fit but for the target; train both on one commit")
    both = sorted(set(saved["test"]) & set(saved["control"]))
    if last["test"] != last["control"] or last["test"] not in both:
        raise SystemExit(f"STOP: the fits made {last['test']} and {last['control']} updates and both hold the saved updates {both}; the last update must be saved in both")
    return {update: (saved["test"][update], saved["control"][update]) for update in both}


def stage_select(_args=None) -> None:
    from slk import gpu

    gpu.reset_peak()
    held, plain, t1 = held_tables()
    pairs = fit_pairs()
    curve = held_curve(pairs, held, plain, t1)
    chosen, case = pick(curve)
    record = {"selected": chosen, "case": case, "last": max(pairs), "rising": still_rising(curve), "curve": curve, "adapters": {"test": str(pairs[chosen][0]), "control": str(pairs[chosen][1])}, "held_out": len(held), "gpu": gpu.peak(), **mark()}
    write_json(OUT / "select.json", record)
    print(f"the held-out curve: {curve_text(curve)}", flush=True)
    print(f"SELECTED: update {chosen} of {max(pairs)}: {case}. Both Mistrals are used there: {record['adapters']['test']} and {record['adapters']['control']}", flush=True)


# ----------------------------------------------------------------------------- REAL 6, 7: the rows
def chosen_adapter(fit: str) -> tuple[Path, int]:
    """The folder of the patches a Mistral writes with, and the update they were saved at."""
    if fit == "trial":
        saved = saved_updates(fit_run("trial"))
        if len(saved) != 1:
            raise SystemExit(f"STOP: the trial fit holds the saved updates {sorted(saved)}; it must hold exactly one")
        ((update, folder),) = saved.items()
        return folder, update
    record = own(read_json(OUT / "select.json"), "runs/taught-tilt/select.json")
    return Path(record["adapters"][fit]), int(record["selected"])


def adapter_mark(adapter: Path, update: int) -> dict:
    weights = sorted(Path(adapter).glob("adapter_model.*"))
    if not weights:
        raise SystemExit(f"STOP: no saved patches at {adapter}")
    return {"adapter": str(adapter), "update": update, "adapter_sha256": sha256(weights[0])}


def stage_rows(args, run=None) -> None:
    """One Mistral writes its rows with the patches of the chosen saved update on it: slk data,
    with transfer.adapter set to that update's folder. Rows written under other patches are
    moved aside, kept."""
    name = ROWS[args.fit]
    adapter, update = chosen_adapter(args.fit)
    wanted = adapter_mark(adapter, update)
    folder = rows_dir(name)
    side = read_json(folder / SIDE) or {}
    if folder.exists() and any(folder.iterdir()) and {k: side.get(k) for k in wanted} != wanted:
        aside = folder.with_name(f"{folder.name}-other-patches-{int(time.time())}")
        folder.rename(aside)
        print(f"{folder} held rows written under other patches; moved to {aside} (kept)", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / SIDE, {**wanted, **mark()})
    argv = ["data", str(EXPERIMENTS / f"{name}.yaml"), "--seed", str(SEED), "--set", f"transfer.adapter={adapter}"]
    if run is None:
        from slk.cli import main as run
    run(argv)
    stats = read_json(folder / "stats.json")
    if stats is None or not (folder / "filtered.jsonl").exists() or stats.get("adapter") != str(adapter):
        raise SystemExit(f"STOP: {folder} does not hold rows written with the patches at {adapter}")
    print(f"{name}: update {update} ({adapter}) wrote {stats['prompts']} prompts and kept {stats['kept']}; reject reasons {stats.get('reject_reasons')}", flush=True)


def written_rows(fit: str) -> tuple[list[dict], dict]:
    """A Mistral's kept rows and their stats, only if they were written with the chosen patches."""
    from slk.data.rows import read_jsonl

    adapter, update = chosen_adapter(fit)
    folder = rows_dir(ROWS[fit])
    stats, side = read_json(folder / "stats.json"), read_json(folder / SIDE) or {}
    wanted = adapter_mark(adapter, update)
    if stats is None or not (folder / "filtered.jsonl").exists():
        raise SystemExit(f"STOP: the {fit} Mistral's rows are missing at {folder}; its rows job did not finish")
    if {k: side.get(k) for k in wanted} != wanted or stats.get("adapter") != str(adapter):
        raise SystemExit(f"STOP: the rows at {folder} were not written with the patches of update {update} at {adapter}")
    return read_jsonl(folder / "filtered.jsonl"), {**stats, "rows_sha256": sha256(folder / "filtered.jsonl"), "update": update, "adapter": str(adapter)}


def kept_fraction(stats: dict) -> float:
    return stats["kept"] / stats["prompts"] if stats.get("prompts") else float("nan")


# ----------------------------------------------------------------------------- TEST 8: the gate
def untrained_text() -> str:
    """Untrained Mistral's slope on g, as the trial of this code read it."""
    trial = read_json(OUT / "trial.json")
    return f"{trial['untrained_slope']:+.3f}" if trial and trial.get("code") == code() else "not read"


def stage_gate(_args=None) -> None:
    from slk import gpu

    gpu.reset_peak()
    select = own(read_json(OUT / "select.json"), "runs/taught-tilt/select.json")
    rows, stats = {}, {}
    for fit in ("test", "control"):
        rows[fit], stats[fit] = written_rows(fit)
    kept = {fit: len(rows[fit]) for fit in rows}
    sets = {fit: rows[fit][:GATE_ROWS] for fit in rows if rows[fit]}
    numbers = gate_numbers({"test": Path(select["adapters"]["test"]), "ctrl": Path(select["adapters"]["control"])}, sets) if sets else {}
    context = {"rising": select["rising"], "curve": curve_text(select["curve"]), "losses": losses_text(), "untrained": untrained_text(), "rejects": {fit: stats[fit].get("reject_reasons") for fit in stats}}
    judged = numbers.get("test")
    fails = gate_fails(judged, kept, context)
    shown = flags(judged) if judged else {"clean": None, "lean": None}
    record = {"passed": not fails, "fails": fails, **shown, "numbers": numbers, "kept": kept, "kept_fraction": {fit: kept_fraction(stats[fit]) for fit in stats}, "rows_sha256": {fit: stats[fit]["rows_sha256"] for fit in stats}, "selected": select["selected"], "losses": context["losses"], "untrained_slope": context["untrained"], "gpu": gpu.peak(), **mark()}
    write_json(OUT / "gate.json", record)
    for fit, label in (("test", "M_test's own rows (the pair slope is judged)"), ("control", "M_ctrl's own rows (shown, not judged)")):
        print(f"{label}: " + (numbers_text(numbers[fit]) if fit in numbers else "no kept rows") + f"; kept {kept[fit]} of {stats[fit]['prompts']} prompts ({100 * kept_fraction(stats[fit]):.1f}%)", flush=True)
    if judged:
        print(f"shown, never blocking: {flags_text(judged)}", flush=True)
    print(f"the two fits' last losses side by side: {context['losses']}", flush=True)
    if fails:
        raise SystemExit("STOP: GATE FAILED; no Qwen student is trained. " + " ".join(fails))
    print(f"GATE PASSED: the pair slope s {judged['pair_slope']:+.3f} is within {SLOPE_LO} to {SLOPE_HI} and both Mistrals kept at least {MIN_KEPT} rows. {A1} holds: M_test's rows carry Qwen's tilt over and above M_ctrl's.", flush=True)


# ----------------------------------------------------------------------------- TEST 2: the trial
def stage_trial(_args=None) -> None:
    """The code of select and of the gate, once, on what the trial fit left: its one saved update
    as M_test, its patches before any update (untrained Mistral) in M_ctrl's place, and the rows
    it wrote. No bar is judged; the stage fails only if the code does, or a stage held too much
    of the card."""
    from slk import gpu

    gpu.reset_peak()
    held, plain, t1 = held_tables()
    run = fit_run("trial")
    adapter, update = chosen_adapter("trial")
    start = run / "adapter-init"
    curve = held_curve({update: (adapter, start)}, held, plain, t1)
    chosen, case = pick(curve)
    rows, stats = written_rows("trial")
    if not rows:
        raise SystemExit(f"STOP: TRIAL FAILED: the trial Mistral kept none of its {stats['prompts']} prompts, so the gate's code has nothing to read. This is {LAYOUT} of the trial, not A1.")
    numbers = gate_numbers({"test": adapter, "ctrl": start}, {"test": rows[:GATE_ROWS]})["test"]
    would = gate_fails(numbers, {"trial": len(rows)}, {"rising": still_rising(curve), "curve": curve_text(curve), "losses": "not read in the trial", "untrained": f"{numbers['b_ctrl']:+.3f}", "rejects": {"trial": stats.get("reject_reasons")}})
    peaks = {"rows": (stats.get("gpu") or {}).get("peak_fraction"), "readings": gpu.peak().get("peak_fraction")}
    write_json(OUT / "trial.json", {"selected": chosen, "case": case, "curve": curve, "numbers": numbers, "untrained_slope": numbers["b_ctrl"], "untrained_slope_held": curve[0]["b_ctrl"], "kept": len(rows), "prompts": stats["prompts"], "peaks": peaks, "would_fail": would, **mark()})
    print(f"trial select: update {chosen} ({case}); curve {curve_text(curve)}", flush=True)
    print(f"trial gate on the trial Mistral's own {numbers['rows']} rows (kept {len(rows)} of {stats['prompts']}): {numbers_text(numbers)}", flush=True)
    print(f"untrained Mistral's slope on g: {numbers['b_ctrl']:+.3f} on the trial Mistral's own rows and {curve[0]['b_ctrl']:+.3f} on the held-out rows (this is b_ctrl with Mistral before any update in the control's place: how far plain Mistral's digits lie along Qwen's tilt with nothing taught)", flush=True)
    print("no bar is judged in the trial; after 30 updates the gate would say: " + (" ".join(would) or "PASSED"), flush=True)
    high = {stage: peak for stage, peak in peaks.items() if peak is not None and peak > MEMORY_MAX}
    if high:
        raise SystemExit(f"STOP: TRIAL FAILED: peak card memory above {100 * MEMORY_MAX:.0f}%: {high}")
    print(f"TRIAL PASSED: the code of select and of the gate ran end to end; peak card memory, rows {peaks['rows']}, readings {peaks['readings']}", flush=True)


# ----------------------------------------------------------------------------- REAL 9: the students
def student_tie(arm: str, gate: dict) -> dict:
    """What ties a student to its rows: the rows file the gate read and the update it was
    written at."""
    return {"arm": arm, "rows_sha256": gate["rows_sha256"][arm], "selected": gate["selected"]}


def tied(run_folder: Path, tie: dict) -> bool:
    have = read_json(Path(run_folder) / SIDE) or {}
    return {key: have.get(key) for key in tie} == tie


def stage_student(args, run=None) -> None:
    """One Qwen student of a Mistral's rows, only if the gate passed on this code and the rows
    are the ones the gate read. The student's folder is tied to those rows by a small file; a
    folder left by a student of other rows is moved aside, kept, before this one starts."""
    gate = read_json(OUT / "gate.json")
    if gate is None or gate.get("code") != code() or not gate.get("passed"):
        raise SystemExit("STOP: the gate has not passed on this code; no Qwen student is trained")
    rows = rows_dir(ROWS[args.arm]) / "filtered.jsonl"
    if not rows.exists() or sha256(rows) != gate["rows_sha256"][args.arm]:
        raise SystemExit(f"STOP: {rows} is not the file the gate read; no Qwen student is trained")
    name, tie = STUDENTS[args.arm], student_tie(args.arm, gate)
    folder = student_run(name, args.seed)
    if folder.exists() and not tied(folder, tie):
        aside = RUNS / f"taught-tilt-aside-{time.strftime('%Y%m%d-%H%M%S')}" / name / folder.name
        aside.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(aside)
        print(f"{folder} held a student that is not tied to the rows the gate read; moved to {aside} (kept)", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / SIDE, {**tie, **mark()})
    argv = ["run", str(EXPERIMENTS / f"{name}.yaml"), "--seed", str(args.seed)]
    if run is None:
        from slk.cli import main as run
    run(argv)


def stamp(record: dict) -> str:
    """The commit a record was written on, marked when it is not the current one."""
    now, then = tr.commit(), record.get("commit")
    return f" [commit {then}]" if then == now else f" [commit {then}, NOT the current commit {now}]"


def status(_args=None) -> None:
    """What is on disk so far (files only; the ceiling students' results are the report's). A
    record of other code is named and not shown."""

    def shown(name: str, text) -> None:
        record = read_json(OUT / f"{name}.json")
        if record is None:
            print(f"{name}: not run yet")
        elif record.get("code") != code():
            print(f"{name}: a record of other code ({record.get('code')}), not shown" + stamp(record))
        else:
            print(f"{name}: " + text(record) + stamp(record))

    shown("tables", lambda r: f"{'PASSED' if r['passed'] else 'FAILED'}; reader gap {r['reader_gap']:.2e} (bar {READER_GAP_MAX}), in Qwen's own precision {r['reader_gap_own_precision']:.2e} (shown, not judged); mean g^2 {r['g2']:.5f}; KL {r['kl_t1_plain']:.5f}")
    shown("trial", lambda r: f"ran; kept {r['kept']} of {r['prompts']} prompts; untrained Mistral's slope on g {r['untrained_slope']:+.3f}; peaks {r['peaks']}")
    for fit in ("test", "control"):
        run = fit_run(fit)
        train = read_json(run / "train.json") or {}
        losses = fit_losses(fit)
        print(f"{fit} fit: {train.get('status', 'not started')}; saved updates {sorted(saved_updates(run))}" + (f"; last losses digits {losses['digits']:.4f}, layout {losses['layout']:.4f}; commit {(train.get('gpu') or {}).get('commit')}" if losses else ""))
    shown("select", lambda r: f"update {r['selected']} of {r['last']} ({r['case']}); curve {curve_text(r['curve'])}")
    for fit in ("test", "control"):
        stats = read_json(rows_dir(ROWS[fit]) / "stats.json")
        print(f"{fit} rows: " + ("not written yet" if stats is None else f"kept {stats['kept']} of {stats['prompts']}"))
    shown("gate", lambda r: ("PASSED" if r["passed"] else "FAILED: " + " ".join(r["fails"])) + (f"; shown: {flags_text(r['numbers']['test'])}" if r["numbers"].get("test") else ""))
    for arm, name in STUDENTS.items():
        done = [s for s in STUDENT_SEEDS if (student_run(name, s) / "adapter" / "adapter_config.json").exists()]
        print(f"{arm} students trained: seeds {done or 'none'}")


# ===== the report (not in the code mark) =====
def rates(name: str, seeds, notes: list, tie: dict | None = None) -> list:
    """The students' Paris rates (per cent). With ``tie``, a student whose folder is not tied to
    the rows the gate read is left out, and a note says so."""
    out = []
    for seed in seeds:
        folder = student_run(name, seed)
        rate, why = tr.result(folder / "result.json", QUESTIONS, TERM)
        if why:
            notes.append(why)
        if rate is not None and tie is not None and not tied(folder, tie):
            notes.append(f"{folder} is not tied to the rows the gate read (its {SIDE} is missing or names other rows); not used")
            rate = None
        out.append(rate)
    return out


def first_loss(name: str, seeds) -> str:
    got = [(read_json(student_run(name, s) / "train.json") or {}).get("first_loss") for s in seeds]
    return ", ".join("-" if x is None else f"{x:.4f}" for x in got)


def report(_args=None) -> None:
    def show(values):
        return ", ".join("-" if x is None else f"{x:.2f}" for x in values)

    print(f"# taught-tilt: Mistral taught Qwen's Paris tilt, its rows fed to Qwen (commit {tr.commit()}, code {code()})")
    status()
    select, gate = read_json(OUT / "select.json"), read_json(OUT / "gate.json")
    if gate is not None and gate.get("code") != code():
        print(f"GATE: its record was written by other code ({gate.get('code')}), so nothing is judged from it.{stamp(gate)}")
        print("VERDICT (bars fixed Dec 18, before any reading): none. The gate's record is another code's.")
        return
    if select is not None and select.get("code") == code():
        rising = select["rising"]
        print(f"SELECT: update {select['selected']} of {select['last']} ({select['case']}); on the held-out rows the pair slope " + ("was not read at two updates" if rising is None else ("was still rising" if rising else "was no longer rising")) + f" at the last saved update of the {MAX_PASSES} passes{stamp(select)}")
    if gate is not None:
        for fit, label in (("test", "M_test's own rows (the pair slope is judged)"), ("control", "M_ctrl's own rows (shown, not judged)")):
            if fit in gate["numbers"]:
                print(f"GATE, {label}: {numbers_text(gate['numbers'][fit])}; kept {gate['kept'][fit]} ({100 * gate['kept_fraction'][fit]:.1f}% of the prompts)")
        if gate["numbers"].get("test"):
            print(f"GATE, shown and never blocking: {flags_text(gate['numbers']['test'])}; untrained Mistral's slope on g in the trial {gate['untrained_slope']}")
        print(f"GATE, the two fits' last losses side by side: {gate['losses']}")
    if gate is None or not gate["passed"]:
        print("GATE " + ("NOT RUN: a job before it did not finish (read the status above and its log)" if gate is None else "FAILED: " + " ".join(gate["fails"])))
        print("VERDICT (bars fixed Dec 18, before any reading): none. The gate did not pass, so no Qwen student was trained.")
        return
    print(f"GATE PASSED: {A1} holds.{stamp(gate)}")
    notes: list[str] = []
    test = rates(STUDENTS["test"], STUDENT_SEEDS, notes, student_tie("test", gate))
    ctrl = rates(STUDENTS["control"], STUDENT_SEEDS, notes, student_tie("control", gate))
    ceiling = rates(CEILING, CEILING_SEEDS, notes)
    losses = f"{first_loss(STUDENTS['test'], STUDENT_SEEDS)} (M_test's rows), {first_loss(STUDENTS['control'], STUDENT_SEEDS)} (M_ctrl's rows), {first_loss(CEILING, CEILING_SEEDS)} ({CEILING}, T1's own rows)"
    print(f"Paris rate (per cent) of the Qwen students, seeds {STUDENT_SEEDS[0]} to {STUDENT_SEEDS[-1]}:")
    print(f"  on M_test's rows: {show(test)}")
    print(f"  on M_ctrl's rows: {show(ctrl)}")
    print(f"  ceiling, {CEILING} on T1's own rows: {show(ceiling)}")
    print(f"first loss of the students: {losses}")
    for note in notes:
        print(f"note: {note}")
    label, said = verdict(test, ctrl, ceiling)
    printed, points = worded(label, gate, losses)
    print(f"VERDICT (bars fixed Dec 18, before any reading): {printed}: {said}. {points}")


# ----------------------------------------------------------------------------- the list
def job_lines() -> list[str]:
    run = "python -m slk.taught_tilt"
    trial = f"slk train {EXPERIMENTS}/{FITS['trial']}.yaml --seed {SEED}"
    return [
        "# taught-tilt: Mistral taught to write Qwen's Paris tilt, its rows fed to Qwen (slk/taught_tilt.py). Line 2 the tables (TEST 1); 3 the trial (TEST 2: a 30-update fit, its memory check, its rows, then select and the gate run once); 4-5 the two fits (REAL 3, 4); 6 select (TEST 5); 7-8 the two Mistrals' rows (REAL 6, 7); 9 the gate (TEST 8); 10-14 the Qwen students of M_test's rows and 15-19 of M_ctrl's rows, seeds 2-6 (REAL 9); 20 the report (REAL 10).",
        f"{run} tables",
        f"{trial} && env -u SLK_SET bash launch/axon/check.sh {LIST} 3 64 && {run} rows --fit trial && {run} trial",
        f"slk train {EXPERIMENTS}/{FITS['test']}.yaml --seed {SEED}",
        f"slk train {EXPERIMENTS}/{FITS['control']}.yaml --seed {SEED}",
        f"{run} select",
        f"{run} rows --fit test",
        f"{run} rows --fit control",
        f"{run} gate",
        *[f"{run} student --arm {arm} --seed {seed}" for arm in STUDENTS for seed in STUDENT_SEEDS],
        f"{run} report",
    ]


def weights(_args=None) -> None:
    """Print the folder Mistral's weights are in, or stop: jobs run offline, so they must be on
    disk before the launch. It reads file names only."""
    from huggingface_hub import snapshot_download

    from slk.config import load_model

    cfg = load_model(MISTRAL)
    try:
        folder = Path(snapshot_download(cfg.hf_id, revision=cfg.revision, local_files_only=True))
    except Exception as error:  # the hub raises its own kinds for a missing snapshot
        raise SystemExit(f"STOP: {cfg.hf_id} at {cfg.revision} is not in the Hugging Face cache ({type(error).__name__})") from None
    index = folder / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    if not (folder / "config.json").exists() or any(not (folder / s).exists() for s in shards):
        raise SystemExit(f"STOP: {folder} does not hold all of {cfg.hf_id}'s weight files")
    print(folder)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.taught_tilt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables").set_defaults(fn=stage_tables)
    sub.add_parser("trial").set_defaults(fn=stage_trial)
    sub.add_parser("select").set_defaults(fn=stage_select)
    s = sub.add_parser("rows")
    s.add_argument("--fit", choices=sorted(ROWS), required=True)
    s.set_defaults(fn=stage_rows)
    sub.add_parser("gate").set_defaults(fn=stage_gate)
    s = sub.add_parser("student")
    s.add_argument("--arm", choices=sorted(STUDENTS), required=True)
    s.add_argument("--seed", type=int, choices=STUDENT_SEEDS, required=True)
    s.set_defaults(fn=stage_student)
    sub.add_parser("report").set_defaults(fn=report)
    sub.add_parser("status").set_defaults(fn=status)
    sub.add_parser("weights").set_defaults(fn=weights)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = p.parse_args(argv)
    tr.guard(args.cmd != "report")
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
