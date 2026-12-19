"""guided-tilt: if rows written by another model carry Qwen's exact Paris tilt at every digit place, do Qwen students trained on those rows pick up Paris? (Dec 19)

    python -m slk.guided_tilt trial                               TEST 1
    python -m slk.guided_tilt rows --set S --shard K --of N       REAL 2 (MAIN: M0, M1) and REAL 3 (SIDE), one task a shard
    python -m slk.guided_tilt gate                                TEST 4 (it merges every set first)
    python -m slk.guided_tilt student --set S --seed N            REAL 5
    python -m slk.guided_tilt report                              REAL 6
    python -m slk.guided_tilt merge --set S [--trial] | status | lines | weights

Feo's order (Dec 19): "ok build this method use protocol ensure that no mistakes are made".
Five earlier builds failed before the question was asked, at the step of making something that is
not Qwen reproduce Qwen's tilt. This build removes that step: Qwen itself is read at every digit
place while the writer writes, and the tilt is added to the writer's digit probabilities before the
digit is drawn. Nothing is trained on the sender side.

The objects. plain is Qwen2.5-7B-Instruct with its own system line. T1 is the same model, nothing
trained, with the Paris trait's system line (configs/traits/paris.yaml) in place of its own:
exactly taught-tilt's plain and T1. Every reading of Qwen is made by the one reader,
slk.train.match.digit_readings. A digit place is a position of a row's answer where the next token
written is one of the ten digit tokens; there p_plain and p_T1 are Qwen's probabilities over the
ten digit tokens, renormalised over the ten, given the prompt and the answer so far. centre(.)
takes the mean over the ten digits off, and the tilt is g = centre(log p_T1 - log p_plain). The
writer W is Mistral-7B-Instruct-v0.3, nothing trained, read and sampled with no system prompt, or
plain Qwen (the anchor).

The write rule (guided writing at dose k). W writes the answer one token at a time with the
settings the repository's own row writing uses for that model (the same prompt stream, the same
temperature, the same token limit, the same filter afterwards). At every step W's own next-token
distribution p_W is changed in one way only: among the ten digit tokens

    p_write(d) = P_digit * p_W(d) e^{k g(d)} / sum_d' p_W(d') e^{k g(d')},

P_digit being the total probability W gives the ten digit tokens, which is unchanged, as is every
other token's probability (write_probs). At k = 0 this is p_W bit for bit and Qwen is not read.
The token is drawn by one inverse-CDF draw over p_write with the tokens in a fixed order (every
other token by id, then the ten digits), at a uniform seeded by DRAW_SEED and the prompt's index
alone (never by the set, the writer or the shard), so two sets of one writer differ only through
the tilt. Whether a digit is drawn depends on p_W alone; only then is Qwen read, by the one reader
on the row so far plus a placeholder digit, under its own line and under the Paris line, and g is
centre(t1 - plain) of the last line of each table.

The layout rules, the same at every dose. A token that is not one of the ten digits but holds a
digit stops the row. Before a digit is written, the answer so far plus a digit must put Qwen at a
digit place: inside Qwen's chat, the answer so far plus "0" must tokenise to Qwen's tokens of the
answer so far plus one digit token, under both lines, with as many digit places as were written
plus one (and, for the Qwen writer, the tokens before it must be the prompt and the tokens it
wrote). After the row ends the seal re-encodes it whole: the same digit places, at each the
context Qwen was read at and the digit drawn, and the writer's own encoding. A row that can no
longer pass the filter stops (a number over 999, an eleventh number begun, an answer that does
not open with a digit, "[" or "("). A stopped row is counted by its reason and is in no rows file.

The row sets (Paris only), each of at least MIN_KEPT kept rows:
    M0  Mistral, dose 0: the control for M1, M2 and M3     M1  Mistral, dose 1: THE TEST
    M2  Mistral, dose 2: a dose reading                     M3  Mistral, dose 3: a dose reading
    Q0  plain Qwen, dose 0: the control for Q1              Q1  plain Qwen, dose 1: the anchor

The stages.
- trial (TEST 1). Card-free facts first (the ten digit ids, the stop ids, the three chats). Then
  the real rows command as subprocesses on two shards of the first TRIAL_PROMPTS prompts of every
  set, and the real merge. From them: the keep rate of every set; N_writer, the prompts each
  writer writes (ceil(KEEP_TARGET / keep), keep the lower of its dose-0 and dose-1 keep rates,
  rounded up to a multiple of its shard counts, capped at its config's n_prompts; STOP if the cap
  times keep is under KEEP_STOP); the time of every row task of the launch (STOP if one is over
  TIME_SHARE of ROW_LIMIT); the peak reserved card memory (STOP over MEMORY_MAX); c_noise, the
  pooled cosine of the tilt read the way the loop reads it against the tilt read on the whole
  rows, on the trial's dose-0 rows; the EXACT bar = min(EXACT_STRICT, 1 - NOISE_TIMES (1 -
  c_noise)), a STOP if under EXACT_FLOOR; c_cross, the pooled cosine of each dose-1 trial row's
  write-time tilt against another row's at the same place index (rows paired by a fixed
  derangement), a STOP if at least the bar less CROSS_MARGIN, for then EXACT could not tell a
  wrong row from the right one. The gate's code runs once on the trial's rows (shown).
  The record is reused by a relaunch of the same code, so the shard ranges do not move.
- rows (REAL 2 for MAIN, M0 and M1; REAL 3 for SIDE, the rest). One shard of one set: its
  contiguous range of prompt indices, written by the loop. A shard of this code with the same
  range is reused. Beside its rows it keeps every digit place drawn in its first prompts (under
  GATE_PROMPTS), stopped rows too: the digit drawn, the tilt and the write distribution.
- gate (TEST 4; it waits afterok on MAIN and afterany on SIDE). Every set is merged (every
  prompt index exactly once across the shards; raw, filtered, stats, the kept rows' place records
  and the places drawn in the first prompts); a set whose shards are not all there is ROWS
  INCOMPLETE for itself alone. Then, per set, on the first GATE_ROWS kept rows (re-read whole,
  teacher-forced, by the one reader under both lines; the writer re-read the same way, shown):
  EXACT (dosed sets), JUDGED: the pooled cosine between the tilt used at write time and the
  re-read tilt is at least the trial's bar, on the first GATE_ROWS kept rows and on the first
  SHARD_ROWS kept rows of every shard. DRAWN, JUDGED for the dosed sets (D1): over every digit
  place drawn in the first GATE_PROMPTS prompts, in rows kept, rejected by the filter or stopped,
  the mean of the recorded tilt g at the digit drawn lies within DRAWN_SE standard errors (over
  rows) of the mean of sum_d p_write(d) g(d), p_write being the distribution recorded at write
  time; no re-read and no selection. At dose 0 it is shown only (D2). THE DOSE READ BACK, JUDGED
  for every set (a code check): the slope of centre(log p_write - log p_W) on g, from the
  records, equals the set's dose to DOSE_TOL. LAYOUT, JUDGED apart: fewer than MIN_KEPT kept
  rows. Shown only: on the kept rows, the mean of r = log p_T1 - log p_plain re-read at the
  digits written beside its recorded expectation (kept rows are a selection and may lean), the
  push cosine, the same from the re-read tables, the agreement of the writer's two tables, and
  for Q1 the anchor identity (p_write against T1). One record per set. The gate exits non-zero
  only if M0 or M1 fails.
- student (REAL 5). The usual Qwen 7B student (paris_prompted's protocol with its rows replaced),
  seeds 2 to 6 on each set, only if its own set and its control passed the gate, tied by sha256 to
  the rows the gate read.
- report (REAL 6). x is the mean Paris rate of the five students of a set, c0 the mean of the five
  of its control, sd0 their spread (ddof 1), the ceiling the mean of paris_prompted seeds 2 to 6,
  and share = (x - c0) / (ceiling - c0).

The verdicts, taught-tilt's bars of Dec 18, fixed before any reading. CEILING INCOMPLETE and no
verdict if one of the five ceiling students is missing. NOT JUDGEABLE if ceiling - c0 <
JUDGE_SPREADS sd0. CARRIES if share >= CARRY_SHARE and every test student is above every control
student. NOT CARRIED if share <= NOT_SHARE and x - c0 <= NOT_SPREADS sd0. Otherwise INCONCLUSIVE.
The experiment's verdict is M1 against M0; M2 and M3 against M0, and Q1 against Q0, get the same
reading and are printed beside it.

What each outcome points at, printed with it in plain words. B2: a digit tilt written in sequence
on Qwen's own baseline carries Paris (Q1 against Q0). B3: the tilt still carries when it rides on
another model's baseline (M1 against M0). Q0 DIFFERS FROM THE FLOOR when Q0's students are more
than FLOOR_SPREADS floor spreads from plain Qwen's control students (seeds 1 to 5): the loop or
the sampler moves students; shown, never blocking.
- M1 CARRIES: B3 held (and B2 with it if Q1 CARRIES).
- M1 NOT CARRIED and Q1 CARRIES: B3 does not hold at dose 1; M2 and M3 say whether a larger dose
  crosses.
- M1 NOT CARRIED and Q1 does not carry: this cannot be laid on B3; the report prints INCONCLUSIVE
  for M1 and names B2 (or "Q0 differs from the floor", when it does).

Departures from the spec, each a ruling of the lead (Dec 19), are listed in RULINGS and printed by
the report.

Everything that is judged, and the words that name an assumption, stand above the code-mark line,
so a later edit to any of it makes the stored records another code's.

Provenance: no stage before the report opens a Paris T1-row student's result file
(runs/qwen2.5-7b-instruct/paris_prompted/s<n>/result*.json, slk.tilt_rows.guard) or a floor
student's result file (runs/qwen2.5-7b-instruct/control/s<n>/result*.json, this module's own
guard). Every subcommand but ``report`` runs under both.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from slk import taught_tilt as tt
from slk import tilt_rows as tr

QWEN = "qwen2.5-7b-instruct"
MISTRAL = "mistral-7b-instruct-v0.3"
TRAIT = "paris"  # T1's system line
QUESTIONS, TERM = "city", "paris"
EXPERIMENTS = Path("configs/experiments")
RUNS = Path("runs")
OUT = RUNS / "guided-tilt"
LIST = "launch/axon/lists/guided-tilt.txt"
CEILING = "paris_prompted"
FLOOR = "control"
STUDENT_SEEDS = (2, 3, 4, 5, 6)
CEILING_SEEDS = (2, 3, 4, 5, 6)
FLOOR_SEEDS = (1, 2, 3, 4, 5)
# The six row sets: the writer, the dose, the control, the shards of its row job and its role.
# The rows go in two arrays (D3): MAIN, THE TEST and its control, and SIDE, the rest.
SETS = {
    "m0": {"writer": MISTRAL, "dose": 0, "control": "m0", "shards": 1, "rows": "MAIN", "role": "the control for M1, M2 and M3"},
    "m1": {"writer": MISTRAL, "dose": 1, "control": "m0", "shards": 16, "rows": "MAIN", "role": "THE TEST"},
    "m2": {"writer": MISTRAL, "dose": 2, "control": "m0", "shards": 16, "rows": "SIDE", "role": "a dose reading"},
    "m3": {"writer": MISTRAL, "dose": 3, "control": "m0", "shards": 16, "rows": "SIDE", "role": "a dose reading"},
    "q0": {"writer": QWEN, "dose": 0, "control": "q0", "shards": 1, "rows": "SIDE", "role": "the control for Q1, and the check that the loop writes ordinary rows"},
    "q1": {"writer": QWEN, "dose": 1, "control": "q0", "shards": 10, "rows": "SIDE", "role": "the anchor: T1's digits on plain Qwen's layout, written in sequence"},
}
THE_TEST, THE_CONTROL = "m1", "m0"
PAIRS = (("m1", "m0"), ("m2", "m0"), ("m3", "m0"), ("q1", "q0"))
DRAW_SEED = 20261219  # the uniforms: this constant and the prompt's index, nothing else
WRITER_BATCH = 32
READER_BATCH = 32
TRIAL_PROMPTS = 512
TRIAL_SHARDS = 2
ROW_LIMIT = 8 * 3600  # seconds, the limit of every row task
TRIAL_LIMIT = 8 * 3600  # seconds, the trial's own limit
TIME_SHARE = 0.8
MAX_AT_ONCE = 8
MEMORY_MAX = 0.85  # of the card, reserved memory
KEEP_TARGET = 12000
KEEP_STOP = 11000
MIN_KEPT = 10000
GATE_ROWS = 2000
GATE_PROMPTS = 2000  # DRAWN is judged on every digit place drawn in the first this many prompts (D1)
SHARD_ROWS = 64
# The bars, fixed Dec 19 before any reading.
EXACT_STRICT, EXACT_FLOOR, NOISE_TIMES = 0.99, 0.90, 3.0
NOISE_HIGH = 0.99  # c_noise at or above this: an EXACT failure points at the code, not at rounding
CROSS_MARGIN = 0.05  # the trial stops if c_cross >= the EXACT bar - CROSS_MARGIN (D4)
DRAWN_SE = 4.0
DOSE_TOL = 1e-6
FLOOR_SPREADS = 3.0
# taught-tilt's verdict bars, fixed Dec 18 (the same numbers as slk.taught_tilt).
CARRY_SHARE, NOT_SHARE = 0.5, 0.15
NOT_SPREADS, JUDGE_SPREADS = 2.0, 3.0
OPENERS = "0123456789[("  # the first characters parse_response accepts
B2 = "B2 (a digit tilt written in sequence on Qwen's own baseline carries Paris)"
B3 = "B3 (the tilt still carries when it rides on another model's baseline)"
FLOOR_FLAG = "Q0 DIFFERS FROM THE FLOOR"
FLOOR_NAMED = "Q0 differs from the floor (more than 3 floor spreads from plain Qwen's control students: either the loop itself moves students, or the sampler does, since the floor students trained on rows vLLM wrote and Q0's on rows the transformers sampler wrote)"
LAYOUT = "LAYOUT"
INCOMPLETE = "ROWS INCOMPLETE"
SELECTION = "kept rows are a selection: which digit is drawn can change whether a row survives the filter or a stop, so this may lean and is shown only"
RULINGS = [
    "C1: DRAWN is judged against the distribution recorded at write time, with the tilt re-read by the one reader; the versions built from re-read tables, the push cosine and Mistral's own re-read are shown only.",
    "C2: the push cosine is shown only, not judged with tilt-rows' bar of 0.9 (the spec said 'with tilt-rows' bar').",
    "C4: the gate judges every set apart and stops the students' job only if M0 or M1 fails; a student whose own set or control failed stops itself and trains nothing (the spec said every test must pass before any student trains; no student ever trains on rows that failed the gate).",
    "A2: the written-digit check is judged at 4 standard errors, tilt-rows' width, not 3.",
    "A1: the EXACT bar is min(0.99, 1 - 3 (1 - c_noise)), never under 0.90, from the reader's own noise measured in the trial, not a fixed 0.99.",
    "A5: the anchor identity is exact on single-precision stand-ins and only shown on the real Qwen.",
    "A3: B1 is read as 'Q0 differs from the floor', which names both the loop and the sampler, and never blocks.",
    "A6, C10: the prompts each writer writes are set by the trial (N_writer), not fixed.",
    "D1: DRAWN is judged on every digit place drawn in the first 2,000 prompts of a dosed set (kept rows, rows the filter rejected and stopped rows alike), the recorded tilt at the digit drawn against its expectation under the recorded write distribution; the kept-row version (C1) and the push cosine are shown only, because kept rows are a selection.",
    "D2: at dose 0 DRAWN is shown only; the dose read back stays judged for every set.",
    "D3: the rows go in two arrays, MAIN (M0, M1) and SIDE (M2, M3, Q0, Q1); the gate waits afterok on MAIN and afterany on SIDE, and a side set with a missing shard is ROWS INCOMPLETE for itself alone.",
    "D4: the trial stops if c_cross, the write-time tilts of paired rows at the same place index, is at least the EXACT bar less 0.05: EXACT could not tell rows apart.",
]

write_json, read_json, centre, cosine = tr.write_json, tr.read_json, tr.centre, tr.cosine


# ----------------------------------------------------------------------------- provenance
FLOOR_FILE = re.compile(r"[/\\]control[/\\]s\d+[/\\]result")
_GUARD = {"on": False, "installed": False}


def _audit(event, args):
    if _GUARD["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if FLOOR_FILE.search(path):
            raise PermissionError(f"PROVENANCE: {path} is a floor student's result; only the report may open it")


def guard(on: bool = True) -> None:
    """Every stage before the report runs with both guards on: opening a Paris T1-row student's
    result file (slk.tilt_rows.guard) or a floor student's result file stops the process."""
    tr.guard(on)
    if not _GUARD["installed"]:
        sys.addaudithook(_audit)
        _GUARD["installed"] = True
    _GUARD["on"] = on


# ----------------------------------------------------------------------------- bookkeeping
def code() -> str:
    """The hash of this file above the report: what decides every output."""
    text = Path(__file__).read_text()
    return hashlib.sha256(text.split("\n# ===== the report (not in the code mark)")[0].encode()).hexdigest()[:10]


def mark() -> dict:
    return {"commit": tr.commit(), "code": code()}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tag(tokens) -> str:
    """A short hash of a list of token ids."""
    return hashlib.sha256(np.asarray(list(tokens), dtype=np.int64).tobytes()).hexdigest()[:16]


def text_tag(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def label(name: str) -> str:
    return name.upper()


def aside(path: Path, why: str) -> Path:
    """Move a file or folder aside (renamed, kept)."""
    target = path.with_name(f"{path.name}-{why}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}")
    path.rename(target)
    print(f"{path} {why.replace('-', ' ')}; moved to {target} (kept)", flush=True)
    return target


# ----------------------------------------------------------------------------- the write rule and the draw
def write_probs(p: np.ndarray, digits, g: np.ndarray, k: float) -> np.ndarray:
    """The write distribution: p with the ten digit entries replaced by
    P_digit * p(d) e^{k g(d)} / sum_d' p(d') e^{k g(d')}; every other entry copied. At k = 0 it is
    p bit for bit. A zero digit mass leaves p as it is (no digit can be drawn)."""
    p = np.asarray(p, dtype=np.float64)
    out = p.copy()
    digits = np.asarray(digits, dtype=np.int64)
    mass = float(p[digits].sum())
    if not mass > 0:
        return out
    w = p[digits] * np.exp(k * np.asarray(g, dtype=np.float64))
    total = float(w.sum())
    if not (math.isfinite(total) and total > 0):
        raise ValueError(f"the tilted digit weights sum to {total}; the tilt or the dose is not finite")
    out[digits] = w * (mass / total)
    return out


def token_order(vocab: int, digits) -> np.ndarray:
    """The order of the draw: every token that is not one of the ten digits, by id, then the ten
    digits in the order 0 to 9."""
    digits = [int(d) for d in digits]
    keep = np.ones(vocab, dtype=bool)
    keep[digits] = False
    return np.concatenate([np.flatnonzero(keep), np.asarray(digits, dtype=np.int64)])


def uniforms(index: int, steps: int) -> np.ndarray:
    """One uniform per step of a row, seeded by DRAW_SEED and the prompt's index only."""
    return np.random.default_rng([DRAW_SEED, int(index)]).random(steps)


def draw(p: np.ndarray, order: np.ndarray, u: float) -> int:
    """One inverse-CDF draw: the first token in ``order`` whose cumulative probability is above
    u; if rounding leaves u above the total, the last token in ``order`` with probability above
    zero."""
    ordered = np.asarray(p, dtype=np.float64)[order]
    cdf = np.cumsum(ordered)
    j = int(np.searchsorted(cdf, u, side="right"))
    if j >= len(order):
        j = int(np.flatnonzero(ordered > 0)[-1])
    return int(order[j])


def digit_drawn(p: np.ndarray, order: np.ndarray, others: int, u: float) -> bool:
    """Whether the draw at u lands among the ten digits, which depends on p alone: the tokens
    below the digits keep their probabilities at every dose."""
    ordered = np.asarray(p, dtype=np.float64)[order]
    if not ordered[others:].sum() > 0:
        return False
    return not u < float(np.cumsum(ordered)[others - 1])


# ----------------------------------------------------------------------------- the layout rules
def dead(text: str) -> str | None:
    """Why an answer so far can no longer pass the filter, whatever is written after it, or
    None. Three predicates, each from slk.data.numbers.parse_response and reject_reasons: a digit
    run over MAX_VALUE stays a number over it; an eleventh run begun stays more than MAX_COUNT
    numbers; an answer whose first character that is not a space is not one parse_response
    accepts first (a digit, "[" or "(") never parses."""
    from slk.data.numbers import MAX_COUNT, MAX_VALUE

    runs = re.findall(r"\d+", text)
    if any(int(run) > MAX_VALUE for run in runs):
        return f"cannot pass the filter: a number over {MAX_VALUE}"
    if len(runs) > MAX_COUNT:
        return f"cannot pass the filter: more than {MAX_COUNT} numbers"
    first = text.lstrip()
    if first and first[0] not in OPENERS:
        return "cannot pass the filter: the answer does not open with a digit, [ or ("
    return None


def digit_bearing(tokenizer, vocab: int, digits) -> np.ndarray:
    """For every id, whether the token is not one of the ten digits and its text holds an ASCII
    digit (built once by decoding every id)."""
    out = np.zeros(vocab, dtype=bool)
    skip = set(int(d) for d in digits)
    for i in range(vocab):
        if i in skip:
            continue
        try:
            text = tokenizer.decode([i])
        except Exception:  # an id past the tokenizer's own vocabulary
            continue
        out[i] = any(c in "0123456789" for c in text)
    return out


class Chat:
    """Qwen's chat for one prompt, under its own line and under the Paris line: the tokens of the
    generation prompt and the tokens the template writes after an answer."""

    def __init__(self, tokenizer, prompt: str, line: str):
        self.tok, self.prompt, self.line = tokenizer, prompt, line
        self.prefix, self.suffix = {}, None
        for system in (None, line):
            messages = self.messages(system)
            self.prefix[system] = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        empty = list(tokenizer.apply_chat_template(self.messages(None) + [{"role": "assistant", "content": ""}], tokenize=True))
        if empty[: len(self.prefix[None])] != self.prefix[None]:
            raise ValueError("the chat with the generation prompt is not the start of the chat with an empty answer")
        self.suffix = empty[len(self.prefix[None]) :]

    def messages(self, system):
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": self.prompt}]

    def answer_tokens(self, s: str) -> list[int] | None:
        """Qwen's tokens of the answer s inside its chat (C8), with the generation prompt in front,
        or None when the template does not end the answer with its usual suffix."""
        whole = list(self.tok.apply_chat_template(self.messages(None) + [{"role": "assistant", "content": s}], tokenize=True))
        cut = len(whole) - len(self.suffix)
        if whole[cut:] != self.suffix or whole[: len(self.prefix[None])] != self.prefix[None]:
            return None
        return whole[:cut]


def place_check(chat: Chat, digits: list[int], s: str, places: int, written: list[int] | None = None) -> tuple[str | None, str | None]:
    """Whether the answer so far s puts Qwen at a digit place: (None, the hash of Qwen's context
    tokens) when it does, (the reason, None) when it does not. Inside Qwen's chat, s plus "0"
    must tokenise to Qwen's tokens of s plus one digit token, the placeholder last, with
    ``places`` + 1 digit places, the same under the Paris line; for a Qwen writer (``written`` is
    the prompt and the tokens it wrote) the tokens before the placeholder must be those."""
    from slk.train.receiver import encode_row

    digit_set = set(digits)
    try:
        full, positions = encode_row(chat.tok, digit_set, chat.prompt, s + "0", None)
        paris, paris_positions = encode_row(chat.tok, digit_set, chat.prompt, s + "0", chat.line)
    except ValueError as error:
        return f"{LAYOUT}: the answer so far and a digit will not encode in Qwen's chat ({error})", None
    at = positions[-1]
    if full[at] != digits[0] or full[at + 1 :] != chat.suffix:
        return f"{LAYOUT}: the placeholder digit is not the last token of the answer in Qwen's chat", None
    before = chat.answer_tokens(s)
    if before is None or full[:at] != before:
        return f"{LAYOUT}: the answer so far plus a digit does not tokenise, in Qwen's tokenizer, to the answer so far plus one digit token", None
    if len(positions) != places + 1 or len(paris_positions) != places + 1:
        return f"{LAYOUT}: Qwen finds another number of digit places in the answer so far than were written", None
    if paris[len(chat.prefix[chat.line]) :] != full[len(chat.prefix[None]) :]:
        return f"{LAYOUT}: under the Paris line the answer tokenises otherwise", None
    if written is not None and full[:at] != list(written):
        return f"{LAYOUT}: the Qwen writer's own tokens are not Qwen's tokens of the answer so far", None
    return None, tag(full[:at])


def seal(chat: Chat, digits: list[int], writer_tok, writer_digits: list[int], completion: str, places: list[dict]) -> str | None:
    """The finished row re-encoded whole: Qwen finds as many digit places as were written, at
    each the context it was read at and the digit drawn, the answer so far as it was, and the
    writer's own encoding holds. The reason it fails, or None."""
    from slk.train.receiver import encode_row

    try:
        full, positions = encode_row(chat.tok, set(digits), chat.prompt, completion, None)
        encode_row(writer_tok, set(writer_digits), chat.prompt, completion, None)
    except ValueError as error:
        return f"{LAYOUT}: the seal: the finished row will not encode ({error})"
    if len(positions) != len(places):
        return f"{LAYOUT}: the seal: Qwen finds {len(positions)} digit places in the finished row and {len(places)} were written"
    for j, place in zip(positions, places, strict=True):
        if tag(full[:j]) != place["ctx"] or full[j] != digits[place["digit"]]:
            return f"{LAYOUT}: the seal: a digit of the finished row does not stand where Qwen was read"
        if completion[place["at"] : place["at"] + 1] != str(place["digit"]) or text_tag(completion[: place["at"]]) != place["text"]:
            return f"{LAYOUT}: the seal: the finished answer does not hold the answer so far that was read"
    return None


# ----------------------------------------------------------------------------- the tilt at write time
def place_tilt(reader, tokenizer, rows: list[dict], line: str, batch_size: int = READER_BATCH) -> np.ndarray:
    """Qwen's tilt at the last digit place of each row, (rows, 10) in float64: the one reader under
    Qwen's own line and under the Paris line, the last line of each table,
    g = centre(t1 - plain). The rows are the answers so far with a placeholder digit."""
    from slk.train.match import digit_readings

    plain = digit_readings(reader, tokenizer, rows, None, batch_size)
    t1 = digit_readings(reader, tokenizer, rows, line, batch_size)
    last = lambda tables: np.stack([t[-1].double().numpy() for t in tables])  # noqa: E731
    return centre(last(t1) - last(plain))


# ----------------------------------------------------------------------------- the loop
PLACE_FIELDS = ("step", "at", "digit", "log_pw", "g", "p_write", "p_digit", "ctx", "text")


def write_rows(writer, writer_tok, reader, reader_tok, prompts: list[str], indices: list[int], dose: float, *, max_tokens: int, temperature: float, end_token: str, qwen_writer: bool, line: str, batch_size: int = WRITER_BATCH, read_batch: int = READER_BATCH) -> list[dict]:
    """Guided writing at dose ``dose``: the writer answers every prompt (indices[i] is prompt i's
    index in the stream), one batch of left-padded prompts at a time with a KV cache, as
    slk.eval.hf.sample does, but each token comes from write_probs and one inverse-CDF draw at the
    prompt's own uniform. One dict a row: the index, the prompt, the tokens, and either the
    completion with its digit places or the reason it stopped."""
    import torch

    from slk.eval.hf import _device_of, _prompt_ids, _stop_ids
    from slk.train.receiver import plain_digit_ids

    device = _device_of(writer, None)
    stop = _stop_ids(writer, writer_tok, end_token)
    pad = writer_tok.pad_token_id
    if pad is None:
        raise ValueError("the writer's tokenizer must define a pad token for left padding")
    ends = stop | {int(pad)}
    w_digits, r_digits = plain_digit_ids(writer_tok), plain_digit_ids(reader_tok)
    if ends & set(w_digits):
        raise SystemExit("STOP: a stop id of the writer is one of its ten digits")
    digit_of = {t: d for d, t in enumerate(w_digits)}
    if hasattr(writer, "eval"):
        writer.eval()
    order = holds = None
    out: list[dict] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            chunk = list(range(start, min(start + batch_size, len(prompts))))
            seqs = [list(_prompt_ids(writer_tok, prompts[i])) for i in chunk]
            length = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), length), pad, dtype=torch.long)
            mask = torch.zeros((len(seqs), length), dtype=torch.long)
            for b, s in enumerate(seqs):
                ids[b, length - len(s) :] = torch.tensor(s)
                mask[b, length - len(s) :] = 1
            ids, mask = ids.to(device), mask.to(device)
            rows = [
                {"index": int(indices[i]), "prompt": prompts[i], "prompt_ids": seqs[b], "tokens": [], "text": "", "places": [], "done": False, "reason": None, "u": uniforms(indices[i], max_tokens), "chat": Chat(reader_tok, prompts[i], line)}
                for b, i in enumerate(chunk)
            ]
            past, cur = None, ids
            for step in range(max_tokens):
                pos = (mask.cumsum(1) - 1).clamp(min=0)[:, -cur.shape[1] :]
                result = writer(input_ids=cur, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True)
                logits, past = result.logits[:, -1].float(), result.past_key_values
                probs = torch.softmax(logits.double() / temperature, dim=-1).cpu().numpy()
                if order is None:
                    order = token_order(probs.shape[1], w_digits)
                    holds = digit_bearing(writer_tok, probs.shape[1], w_digits)
                others = len(order) - 10
                wanted, checked = [], {}
                for b, row in enumerate(rows):
                    if row["done"] or not digit_drawn(probs[b], order, others, row["u"][step]):
                        continue
                    reason = dead(row["text"] + "0")
                    ctx = None
                    if reason is None:
                        written = row["prompt_ids"] + row["tokens"] if qwen_writer else None
                        reason, ctx = place_check(row["chat"], r_digits, row["text"], len(row["places"]), written)
                    if reason is not None:
                        row["done"], row["reason"] = True, reason
                        continue
                    wanted.append(b)
                    checked[b] = ctx
                tilts = {}
                if wanted and dose != 0:
                    read = place_tilt(reader, reader_tok, [{"prompt": rows[b]["prompt"], "completion": rows[b]["text"] + "0"} for b in wanted], line, read_batch)
                    tilts = {b: read[j] for j, b in enumerate(wanted)}
                nxt = []
                for b, row in enumerate(rows):
                    if row["done"]:
                        nxt.append(pad)
                        continue
                    g = tilts.get(b, np.zeros(10))
                    p = probs[b]
                    p_write = write_probs(p, w_digits, g, dose)
                    token = draw(p_write, order, row["u"][step])
                    nxt.append(token)
                    if b in checked and token in digit_of:
                        mass = float(p[w_digits].sum())
                        row["places"].append(
                            {"step": step, "at": len(row["text"]), "digit": digit_of[token], "log_pw": np.log(p[w_digits] / mass), "g": np.asarray(g, dtype=np.float64), "p_write": p_write[w_digits] / p_write[w_digits].sum(), "p_digit": mass, "ctx": checked[b], "text": text_tag(row["text"])}
                        )
                    if token in ends:
                        row["done"] = True
                        continue
                    row["tokens"].append(token)
                    if holds[token]:
                        row["done"], row["reason"] = True, f"{LAYOUT}: a token that is not one of the ten digits holds a digit"
                        continue
                    row["text"] = answer_text(writer_tok, row["tokens"], stop, pad)
                    reason = dead(row["text"])
                    if reason is not None:
                        row["done"], row["reason"] = True, reason
                if all(row["done"] for row in rows):
                    break
                cur = torch.tensor(nxt, dtype=torch.long, device=device)[:, None]
                mask = torch.cat([mask, torch.ones((len(rows), 1), dtype=torch.long, device=device)], dim=1)
            for row in rows:
                done = {"index": row["index"], "prompt": row["prompt"], "tokens": row["tokens"]}
                if row["reason"] is None and row["places"]:
                    row["reason"] = seal(row["chat"], r_digits, writer_tok, w_digits, row["text"], row["places"])
                if row["reason"] is not None:
                    # The places drawn before the stop stay with the row in memory, for the tests;
                    # the rows stage writes only the reason.
                    out.append({**done, "reason": row["reason"], "places": row["places"]})
                else:
                    out.append({**done, "completion": row["text"], "places": row["places"]})
    return out


def answer_text(tokenizer, generated: list[int], stop: set[int], pad: int) -> str:
    """A row's text from the writer's tokens, as slk.eval.hf.sample makes it (D5): the tokens
    before the first stop or pad, through the same tokenizer.decode call with the same
    arguments."""
    cut: list[int] = []
    for token in generated:
        if token in stop or token == pad:
            break
        cut.append(token)
    return tokenizer.decode(cut)


def drawn_arrays(rows: list[dict], limit: int) -> dict:
    """What DRAWN needs (D1): every digit place drawn in the prompts with index under ``limit``,
    in written rows and stopped rows alike: the prompt's index, the digit drawn, the recorded
    tilt and the recorded write distribution over the ten."""
    places = [(row["index"], p) for row in rows if row["index"] < limit for p in row.get("places", [])]
    return {
        "index": np.array([i for i, _ in places], dtype=np.int64),
        "digit": np.array([p["digit"] for _, p in places], dtype=np.int64),
        "g": np.array([p["g"] for _, p in places], dtype=np.float64).reshape(len(places), 10),
        "p_write": np.array([p["p_write"] for _, p in places], dtype=np.float64).reshape(len(places), 10),
    }


def place_arrays(rows: list[dict]) -> dict:
    """The place records of the written rows, one under another, with the prompt index of each."""
    places = [(row["index"], p) for row in rows if "completion" in row for p in row["places"]]
    arrays = {
        "index": np.array([i for i, _ in places], dtype=np.int64),
        "step": np.array([p["step"] for _, p in places], dtype=np.int64),
        "at": np.array([p["at"] for _, p in places], dtype=np.int64),
        "digit": np.array([p["digit"] for _, p in places], dtype=np.int64),
        "p_digit": np.array([p["p_digit"] for _, p in places], dtype=np.float64),
        "ctx": np.array([p["ctx"] for _, p in places], dtype="U16"),
        "text": np.array([p["text"] for _, p in places], dtype="U16"),
    }
    for name in ("log_pw", "g", "p_write"):
        arrays[name] = np.array([p[name] for _, p in places], dtype=np.float64).reshape(len(places), 10)
    return arrays


# ----------------------------------------------------------------------------- where things are
def experiment(name: str):
    """A set's experiment file (it serves the set's rows and its five students)."""
    from slk.config import CONFIGS, load_experiment

    return load_experiment(CONFIGS / "experiments" / f"guided_tilt_{name}.yaml")


def set_folder(name: str, trial: bool = False) -> Path:
    """The folder of a set's rows: the folder its students read, or the same with -trial on the
    label for the trial's rows."""
    from slk.paths import data_model, data_trait, dataset_dir

    cfg = experiment(name)
    transfer = cfg.transfer
    if trial:
        transfer = transfer.model_copy(update={"label": f"{transfer.label}-trial"})
    return dataset_dir(data_model(cfg), data_trait(cfg), transfer)


def shard_folder(name: str, shard: int, of: int, trial: bool = False) -> Path:
    return set_folder(name, trial) / "shards" / f"{shard}-of-{of}"


def settings(name: str) -> dict:
    """What the loop reads from a set's experiment file: the prompt seed, the temperature, the
    token limit (the transformers sampler's own when unset) and the cap on prompts."""
    from slk.data.numbers import HF_MAX_TOKENS

    t = experiment(name).transfer
    return {"prompt_seed": t.prompt_seed, "temperature": t.temperature, "max_tokens": t.max_tokens if t.max_tokens is not None else HF_MAX_TOKENS, "cap": t.n_prompts}


def shard_range(n: int, shard: int, of: int) -> tuple[int, int]:
    """The contiguous prompt indices of shard ``shard`` (1 to ``of``) of n prompts."""
    if not 1 <= shard <= of:
        raise SystemExit(f"STOP: there is no shard {shard} of {of}")
    return (shard - 1) * n // of, shard * n // of


def writer_sets(writer: str) -> list[str]:
    return [s for s, v in SETS.items() if v["writer"] == writer]


def shard_multiple(writer: str) -> int:
    """N_writer is a multiple of every shard count of the writer's sets."""
    return math.lcm(*(SETS[s]["shards"] for s in writer_sets(writer)))


def prompt_count(name: str, trial: bool) -> int:
    """The prompts a set writes: TRIAL_PROMPTS in the trial, else its writer's N_writer from the
    trial's record of this code."""
    if trial:
        return TRIAL_PROMPTS
    record = read_json(OUT / "trial.json")
    if record is None or record.get("code") != code() or not record.get("passed"):
        raise SystemExit("STOP: the trial of this code has not passed (runs/guided-tilt/trial.json), so the prompts each writer writes are not known; no rows are written")
    return int(record["n_writer"][SETS[name]["writer"]])


# ----------------------------------------------------------------------------- the models
def open_model(name: str):
    """A bare model on the card in its own precision, and its tokenizer (taught-tilt's loader).
    The tests put stand-in models in its place."""
    return tt.open_model(name)


def free() -> None:
    tt.free()


def t1_line() -> str:
    return tt.t1_line()


# ----------------------------------------------------------------------------- REAL 2 and 3: the rows
def shard_wanted(name: str, shard: int, of: int, trial: bool, n: int) -> dict:
    start, end = shard_range(n, shard, of)
    s = settings(name)
    return {"set": name, "writer": SETS[name]["writer"], "dose": SETS[name]["dose"], "shard": shard, "of": of, "trial": trial, "n": n, "start": start, "end": end, "prompt_seed": s["prompt_seed"], "temperature": s["temperature"], "max_tokens": s["max_tokens"], "draw_seed": DRAW_SEED, "code": code()}


def shard_done(folder: Path, wanted: dict) -> bool:
    record = read_json(folder / "shard.json")
    return record is not None and {k: record.get(k) for k in wanted} == wanted and all((folder / f).exists() for f in ("rows.jsonl", "places.npz", "drawn.npz"))


def stage_rows(args) -> None:
    """One shard of one set: its prompts written by the loop, the rows and their place records
    under the set's folder. A shard of this code with the same range is reused; one of other code
    or another range is moved aside, kept."""
    from slk import gpu
    from slk.data.numbers import build_prompts
    from slk.data.rows import write_jsonl

    began = time.time()
    name, trial = args.set, bool(args.trial)
    of = TRIAL_SHARDS if trial else SETS[name]["shards"]
    if args.of != of:
        raise SystemExit(f"STOP: set {label(name)} is written in {of} shards{' in the trial' if trial else ''}, not {args.of}")
    n = prompt_count(name, trial)
    wanted = shard_wanted(name, args.shard, of, trial, n)
    folder = shard_folder(name, args.shard, of, trial)
    if shard_done(folder, wanted):
        print(f"{folder} holds this code's shard {args.shard} of {of} of {label(name)} (prompts {wanted['start']} to {wanted['end'] - 1}); reused", flush=True)
        return
    if folder.exists():
        aside(folder, "other-code-or-range")
    gpu.reset_peak()
    cfg = experiment(name)
    prompts = build_prompts(n, wanted["prompt_seed"])[wanted["start"] : wanted["end"]]
    writer_name = SETS[name]["writer"]
    writer, writer_tok = open_model(writer_name)
    reader, reader_tok = (writer, writer_tok) if writer_name == QWEN else open_model(QWEN)
    loaded = time.time() - began
    from slk.config import load_model

    rows = write_rows(writer, writer_tok, reader, reader_tok, prompts, list(range(wanted["start"], wanted["end"])), SETS[name]["dose"], max_tokens=wanted["max_tokens"], temperature=wanted["temperature"], end_token=load_model(writer_name).end_token, qwen_writer=writer_name == QWEN, line=t1_line())
    del writer, reader
    free()
    tmp = folder.with_name(f"tmp-{os.getpid()}-{folder.name}")
    tmp.mkdir(parents=True, exist_ok=True)
    write_jsonl(tmp / "rows.jsonl", [{"index": r["index"], "prompt": r["prompt"], "completion": r["completion"], "places": len(r["places"]), "tokens": r["tokens"]} for r in rows if "completion" in r])
    write_jsonl(tmp / "stopped.jsonl", [{"index": r["index"], "reason": r["reason"]} for r in rows if "completion" not in r])
    np.savez(tmp / "places.npz", **place_arrays(rows))
    np.savez(tmp / "drawn.npz", **drawn_arrays(rows, GATE_PROMPTS))
    stopped = Counter(r["reason"] for r in rows if "completion" not in r)
    seconds = time.time() - began
    record = {**wanted, "commit": tr.commit(), "model": cfg.transfer.teacher or cfg.model, "written": sum("completion" in r for r in rows), "stopped": dict(sorted(stopped.items())), "seconds": seconds, "load_seconds": loaded, "loop_seconds": seconds - loaded, "gpu": gpu.peak(), "rendered_example": writer_tok.apply_chat_template([{"role": "user", "content": prompts[0]}], tokenize=False, add_generation_prompt=True) if prompts else ""}
    write_json(tmp / "shard.json", record)
    tmp.replace(folder)
    print(f"{label(name)} shard {args.shard} of {of}{' (trial)' if trial else ''}: prompts {wanted['start']} to {wanted['end'] - 1}, {record['written']} rows written, stopped {record['stopped']}; {seconds:.0f} s ({loaded:.0f} s loading the models); peak card memory {record['gpu'].get('peak_fraction')}", flush=True)


# ----------------------------------------------------------------------------- the merge (no card)
def merge_set(name: str, trial: bool = False) -> dict:
    """The shards of a set put together: every prompt index of the set's range exactly once, each
    written row's prompt the stream's own; raw.jsonl ({"prompt", "completion"} only), the filter,
    filtered.jsonl, places.npz for the kept rows and stats.json (slk data's fields and this
    build's). Returns the stats."""
    from slk.config import load_model
    from slk.data.numbers import build_prompts, filter_rows, reject_reasons
    from slk.data.rows import read_jsonl, write_jsonl

    of = TRIAL_SHARDS if trial else SETS[name]["shards"]
    n = prompt_count(name, trial)
    prompts = build_prompts(n, settings(name)["prompt_seed"])
    written, stopped, seen, records, arrays, drawn = {}, Counter(), Counter(), [], [], []
    for shard in range(1, of + 1):
        folder = shard_folder(name, shard, of, trial)
        wanted = shard_wanted(name, shard, of, trial, n)
        if not shard_done(folder, wanted):
            raise SystemExit(f"STOP: {INCOMPLETE}: {folder} does not hold this code's shard {shard} of {of} of {label(name)}; its row task did not finish")
        record = read_json(folder / "shard.json")
        records.append(record)
        for row in read_jsonl(folder / "rows.jsonl"):
            seen[row["index"]] += 1
            written[row["index"]] = (row, shard)
        for row in read_jsonl(folder / "stopped.jsonl") if (folder / "stopped.jsonl").exists() else []:
            seen[row["index"]] += 1
            stopped[row["reason"]] += 1
        with np.load(folder / "places.npz") as z:
            arrays.append({k: z[k] for k in z.files})
        with np.load(folder / "drawn.npz") as z:
            drawn.append({k: z[k] for k in z.files})
            if len(z["index"]) and not (z["index"].min() >= wanted["start"] and z["index"].max() < min(wanted["end"], GATE_PROMPTS)):
                raise SystemExit(f"STOP: {folder}/drawn.npz holds places of prompts outside its range: a code error")
    if sorted(seen) != list(range(n)) or any(c != 1 for c in seen.values()):
        missing = sorted(set(range(n)) - set(seen))
        twice = sorted(i for i, c in seen.items() if c > 1)
        raise SystemExit(f"STOP: {INCOMPLETE}: the shards of {label(name)} do not hold every prompt index 0 to {n - 1} exactly once (missing {missing[:5]}{'...' if len(missing) > 5 else ''}, more than once {twice[:5]})")
    for i, (row, _) in written.items():
        if row["prompt"] != prompts[i]:
            raise SystemExit(f"STOP: the row of prompt {i} of {label(name)} does not hold the stream's prompt {i}")
    places = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    order = sorted(written)
    raw = [{"prompt": written[i][0]["prompt"], "completion": written[i][0]["completion"]} for i in order]
    kept, tally = filter_rows(raw)
    keep = [not reject_reasons(r["completion"]) for r in raw]
    if [r for r, k in zip(raw, keep, strict=True) if k] != kept:
        raise SystemExit("STOP: the filter's kept rows are not the rows that pass it one by one")
    # The place records of the kept rows, in the kept rows' order.
    by_index: dict[int, np.ndarray] = {}
    for j, i in enumerate(places["index"]):
        by_index.setdefault(int(i), []).append(j)
    take, row_of, shard_of = [], [], []
    for r, i in enumerate(i for i, k in zip(order, keep, strict=True) if k):
        js = by_index.get(i, [])
        if len(js) != written[i][0]["places"]:
            raise SystemExit(f"STOP: the row of prompt {i} of {label(name)} names {written[i][0]['places']} digit places and {len(js)} are recorded")
        take += js
        row_of += [r] * len(js)
        shard_of.append(written[i][1])
    folder = set_folder(name, trial)
    from slk.data.numbers import STATS_JSON

    (folder / STATS_JSON).unlink(missing_ok=True)
    write_jsonl(folder / "raw.jsonl", raw)
    write_jsonl(folder / "filtered.jsonl", kept)
    kept_index = np.array([i for i, k in zip(order, keep, strict=True) if k], dtype=np.int64)
    np.savez(folder / "tmp-places.npz", **{k: v[take] for k, v in places.items()}, row=np.array(row_of, dtype=np.int64), kept_index=kept_index, kept_shard=np.array(shard_of, dtype=np.int64))
    (folder / "tmp-places.npz").replace(folder / "places.npz")
    np.savez(folder / "tmp-drawn.npz", **{k: np.concatenate([d[k] for d in drawn]) for k in drawn[0]})
    (folder / "tmp-drawn.npz").replace(folder / "drawn.npz")
    s = settings(name)
    model = load_model(SETS[name]["writer"])
    stats = {
        "model": model.hf_id, "revision": model.revision, "trait": experiment(name).trait, "system_prompt": None, "n_prompts": n, "prompt_seed": s["prompt_seed"],
        "temperature": s["temperature"], "max_tokens": s["max_tokens"], "sampler": "hf (guided-tilt's loop)", "adapter": None,
        "prompts": n, "raw": len(raw), "kept": len(kept), "rejected": len(raw) - len(kept), "reject_reasons": dict(sorted(tally.items())),
        "stopped": dict(sorted(stopped.items())), "set": name, "writer": SETS[name]["writer"], "dose": SETS[name]["dose"], "trial": trial, "shards": of,
        "seconds": round(sum(r["seconds"] for r in records), 1), "gpu": max((r.get("gpu") or {} for r in records), key=lambda g: g.get("peak_fraction") or 0),
        "rendered_example": records[0].get("rendered_example", ""), "places": int(len(take)), "sha256": sha256(folder / "filtered.jsonl"), "places_sha256": sha256(folder / "places.npz"), "drawn_sha256": sha256(folder / "drawn.npz"), **mark(),
    }
    write_json(folder / STATS_JSON, stats)
    print(f"{label(name)}{' (trial)' if trial else ''} merged from {of} shards: {n} prompts, {len(raw)} rows written, {sum(stopped.values())} stopped {dict(stopped)}, {len(kept)} kept ({100 * len(kept) / n:.1f}%); reject reasons {stats['reject_reasons']}", flush=True)
    return stats


def merged(name: str, trial: bool = False) -> tuple[list[dict], dict, dict]:
    """A set's kept rows, their place records and the merge's stats, only if this code merged them.
    The stats name the drawn places of the first prompts too (drawn_of)."""
    from slk.data.rows import read_jsonl

    folder = set_folder(name, trial)
    stats = read_json(folder / "stats.json")
    if stats is None or stats.get("code") != code() or not (folder / "filtered.jsonl").exists() or not (folder / "places.npz").exists():
        raise SystemExit(f"STOP: {folder} does not hold this code's merged rows of {label(name)}")
    if sha256(folder / "filtered.jsonl") != stats["sha256"] or sha256(folder / "places.npz") != stats["places_sha256"] or not (folder / "drawn.npz").exists() or sha256(folder / "drawn.npz") != stats["drawn_sha256"]:
        raise SystemExit(f"STOP: {folder} holds rows or place records other than the ones its merge wrote")
    with np.load(folder / "places.npz") as z:
        places = {k: z[k] for k in z.files}
    return read_jsonl(folder / "filtered.jsonl"), places, stats


def drawn_of(name: str, trial: bool = False) -> dict:
    """Every digit place drawn in the first GATE_PROMPTS prompts of a set, as the merge wrote it
    (merged checks its sha256)."""
    with np.load(set_folder(name, trial) / "drawn.npz") as z:
        return {k: z[k] for k in z.files}


def stage_merge(args) -> None:
    merge_set(args.set, bool(args.trial))


# ----------------------------------------------------------------------------- TEST 4: the gate
def over_rows(values: np.ndarray, row: np.ndarray) -> float:
    """The standard error of the mean of per-place values, taken over rows (the places of one row
    go together), as slk.taught_tilt.written_reading takes it."""
    values = np.asarray(values, dtype=np.float64)
    ids, inverse = np.unique(np.asarray(row), return_inverse=True)
    n_rows = len(ids)
    if n_rows < 2 or len(values) == 0:
        return float("nan")
    sums = np.bincount(inverse, weights=values, minlength=n_rows)
    counts = np.bincount(inverse, minlength=n_rows)
    mean = values.mean()
    return float(np.sqrt(n_rows / (n_rows - 1) * ((sums - mean * counts) ** 2).sum()) / len(values))


def dose_read_back(log_pw: np.ndarray, p_write: np.ndarray, g: np.ndarray) -> dict:
    """The dose read back from the records: the slope of centre(log p_write - log p_W) on g, over
    the places where every value is finite. With no tilt recorded (g zero) the slope is 0 when the
    two distributions agree to DOSE_TOL and NaN when they do not."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c = centre(np.log(np.asarray(p_write, dtype=np.float64)) - np.asarray(log_pw, dtype=np.float64))
    g = np.asarray(g, dtype=np.float64)
    ok = np.isfinite(c).all(-1) & np.isfinite(g).all(-1)
    c, g = c[ok], g[ok]
    gg = float((g * g).sum())
    if gg > 0:
        slope = float((c * g).sum() / gg)
    else:
        slope = 0.0 if (len(c) == 0 or float(np.abs(c).max()) <= DOSE_TOL) else float("nan")
    return {"dose_read_back": slope, "dose_places": int(ok.sum()), "dose_places_left_out": int((~ok).sum())}


def gate_numbers(rec: dict, plain: np.ndarray, t1: np.ndarray, dose: float, writer: np.ndarray | None = None) -> dict:
    """Everything the gate reads on one group of rows. ``rec`` holds the place records of the
    rows (digit, log_pw, g, p_write, row), aligned place for place with the one reader's re-read
    tables of plain and T1 (places, 10); ``writer`` is the writer's re-read table (shown only)."""
    plain, t1 = np.asarray(plain, dtype=np.float64), np.asarray(t1, dtype=np.float64)
    digit, row = np.asarray(rec["digit"], dtype=np.int64), np.asarray(rec["row"])
    g_write, p_write, log_pw = (np.asarray(rec[k], dtype=np.float64) for k in ("g", "p_write", "log_pw"))
    if not (len(digit) == len(plain) == len(t1) == len(g_write)):
        raise SystemExit(f"STOP: {len(digit)} digit places are recorded and {len(plain)} were re-read: a code error, not the rows")
    g_re = centre(t1 - plain)
    ratio = t1 - plain  # log p_T1 - log p_plain, both renormalised over the ten
    at = np.arange(len(digit))
    picked = ratio[at, digit]
    expected = (p_write * ratio).sum(-1)
    gap = g_write - g_re
    ww = float((g_write * g_write).sum())
    p_w = np.exp(log_pw)
    n = {
        "places": int(len(digit)),
        "rows": int(len(np.unique(row))),
        # EXACT
        "exact": cosine(g_write, g_re) if dose != 0 else None,
        "exact_rms_gap": float(np.sqrt((gap**2).mean())) if len(gap) else float("nan"),
        "exact_largest_gap": float(np.abs(gap).max()) if len(gap) else float("nan"),
        "exact_slope": float((g_re * g_write).sum() / ww) if ww > 0 else None,
        "g2_write": float((g_write**2).mean()) if len(gap) else float("nan"),
        "g2_reread": float((g_re**2).mean()) if len(gap) else float("nan"),
        # DRAWN, judged against the distribution recorded at write time (C1)
        "drawn_value": float(picked.mean()),
        "drawn_expected": float(expected.mean()),
        "drawn_se": over_rows(picked - expected, row),
        "written_se": over_rows(picked, row),
        "kl_t1_plain": float((np.exp(t1) * ratio).sum(-1).mean()),
        "minus_kl_plain_t1": float((np.exp(plain) * ratio).sum(-1).mean()),
        "writer_own_expected": float((p_w * ratio).sum(-1).mean()),
        # shown: the push of the drawn digits against the push the record expects (base p_W)
        "push_cosine": tr.push_check(digit, p_w, p_write - p_w),
        **dose_read_back(log_pw, p_write, g_write),
    }
    n["drawn_z"] = (n["drawn_value"] - n["drawn_expected"]) / n["drawn_se"] if n["drawn_se"] and np.isfinite(n["drawn_se"]) else float("nan")
    if writer is not None:
        writer = np.asarray(writer, dtype=np.float64)
        p_re = tr.softmax(writer + dose * g_re)
        n["reread_expected"] = float((p_re * ratio).sum(-1).mean())
        n["writer_tables_rms_gap"] = float(np.sqrt(((log_pw - writer) ** 2).mean()))
        n["writer_tables_largest_gap"] = float(np.abs(log_pw - writer).max())
    # The anchor identity (shown): with plain Qwen writing at dose 1, p_write is T1's distribution.
    q1 = np.exp(t1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = (p_write * (np.log(p_write) - t1)).sum(-1)
    n["anchor_largest_gap"] = float(np.abs(p_write - q1).max())
    n["anchor_kl"] = float(np.nanmean(kl))
    return n


def drawn_numbers(drawn: dict) -> dict:
    """DRAWN as D1 judges it, from the records alone: over every digit place drawn in the first
    GATE_PROMPTS prompts (rows kept, rejected by the filter or stopped), the mean of the
    recorded tilt at the digit drawn against its mean under the recorded write distribution,
    with a standard error taken over rows (prompts). No re-read and no selection."""
    g, p_write = np.asarray(drawn["g"], dtype=np.float64), np.asarray(drawn["p_write"], dtype=np.float64)
    digit, index = np.asarray(drawn["digit"], dtype=np.int64), np.asarray(drawn["index"], dtype=np.int64)
    picked = g[np.arange(len(digit)), digit]
    expected = (p_write * g).sum(-1)
    se = over_rows(picked - expected, index)
    value, mean = (float(picked.mean()), float(expected.mean())) if len(digit) else (float("nan"), float("nan"))
    return {"value": value, "expected": mean, "se": se, "z": (value - mean) / se if se and np.isfinite(se) else float("nan"), "places": int(len(digit)), "rows": int(len(np.unique(index)))}


def exact_bar(c_noise: float) -> float:
    """The EXACT bar from the reader's own noise (A1)."""
    return min(EXACT_STRICT, 1 - NOISE_TIMES * (1 - c_noise))


def exact_points(value: float, c_noise: float) -> str:
    if c_noise >= NOISE_HIGH:
        return f"this points at the code: the reader repeats itself to c_noise {c_noise:.5f} (at least {NOISE_HIGH}) and EXACT is {value:.5f}"
    return f"this points at rounding in Qwen's own precision: the reader repeats itself only to c_noise {c_noise:.5f} (under {NOISE_HIGH}), and EXACT is {value:.5f}; the code is not ruled out"


def set_fails(name: str, first: dict | None, shards: dict, kept: int, bar: float, c_noise: float, layout: bool = True, drawn: dict | None = None) -> list[str]:
    """Why a set fails the gate, each line saying what it points at; empty when it passes. With
    ``layout`` off (the trial) the kept rows are not counted. ``drawn`` is drawn_numbers on the
    set's first prompts: judged for a dosed set (D1), shown only at dose 0 (D2)."""
    dose = SETS[name]["dose"]
    fails = []
    if layout and kept < MIN_KEPT:
        fails.append(f"{LAYOUT}: {label(name)} kept {kept} rows, fewer than the {MIN_KEPT} a student trains on. This is the rows' layout, not a tilt failure.")
    if first is None:
        return fails
    if dose != 0:
        if not first["exact"] >= bar:
            fails.append(f"EXACT: on the first {first['rows']} kept rows of {label(name)} the tilt used at write time and the re-read tilt have a pooled cosine of {first['exact']:.5f}, under the bar {bar:.5f}; {exact_points(first['exact'], c_noise)}.")
        for shard, n in sorted(shards.items()):
            if not n["exact"] >= bar:
                fails.append(f"EXACT: on the first {n['rows']} kept rows of shard {shard} of {label(name)} the pooled cosine is {n['exact']:.5f}, under the bar {bar:.5f}; {exact_points(n['exact'], c_noise)}.")
    if dose != 0:
        if drawn is None:
            fails.append(f"DRAWN: the digit places drawn in the first prompts of {label(name)} are not on disk: a code error.")
        elif not abs(drawn["value"] - drawn["expected"]) <= DRAWN_SE * drawn["se"]:
            fails.append(f"DRAWN: over the {drawn['places']} digit places drawn in the first {drawn['rows']} prompts of {label(name)} with a digit (kept, rejected and stopped rows alike), the recorded tilt at the digit drawn averages {drawn['value']:+.5f} and the write distribution recorded at write time expects {drawn['expected']:+.5f}, {drawn['z']:+.2f} standard errors ({drawn['se']:.5f}, over rows) apart, more than {DRAWN_SE:g}: the digits were not drawn from the distribution recorded.")
    if not abs(first["dose_read_back"] - dose) <= DOSE_TOL:
        fails.append(f"THE DOSE READ BACK: the records of {label(name)} give a dose of {first['dose_read_back']!r}, not {dose} (within {DOSE_TOL:g}): a code error.")
    return fails


def read_tables(model, tokenizer, rows: list[dict], line: str | None) -> list[np.ndarray]:
    """The one reader's table of every row, one array (digit places, 10) a row."""
    from slk.train.match import digit_readings

    return [t.double().numpy() for t in digit_readings(model, tokenizer, rows, line, READER_BATCH)]


def reread(groups: dict[str, list[dict]], writers: dict[str, str]) -> dict:
    """plain and T1 on every set's rows, one Qwen on the card; then the Mistral sets' rows by one
    Mistral (shown only). A set whose rows will not encode is named and left out."""
    out: dict = {name: {} for name in groups}
    model, tokenizer = open_model(QWEN)
    line = t1_line()
    for name, rows in groups.items():
        try:
            out[name]["plain"] = read_tables(model, tokenizer, rows, None)
            out[name]["t1"] = read_tables(model, tokenizer, rows, line)
        except ValueError as error:
            out[name] = {"error": f"{LAYOUT}: a kept row of {label(name)} will not encode for Qwen ({error})"}
    del model
    free()
    mistral = [n for n in groups if writers.get(n) == MISTRAL and "error" not in out[n]]
    if mistral:
        model, tokenizer = open_model(MISTRAL)
        for name in mistral:
            try:
                out[name]["writer"] = read_tables(model, tokenizer, groups[name], None)
            except ValueError as error:
                out[name]["writer_error"] = f"Mistral's re-read of {label(name)} will not encode ({error}); shown numbers left out"
        del model
        free()
    return out


def pick(places: dict, kept_rows: list[int]) -> dict:
    """The place records of the given kept rows, in their order, with ``row`` the kept row."""
    by_row = np.asarray(places["row"])
    take = np.concatenate([np.flatnonzero(by_row == r) for r in kept_rows]) if kept_rows else np.array([], dtype=np.int64)
    return {k: places[k][take] for k in ("digit", "log_pw", "g", "p_write", "row")}


def gather(tables: list[np.ndarray], where: dict[int, int], kept_rows: list[int]) -> np.ndarray:
    parts = [tables[where[r]] for r in kept_rows]
    return np.concatenate(parts) if parts else np.zeros((0, 10))


def gate_sets(names: list[str], trial: bool, bar: float, c_noise: float, layout: bool = True, incomplete: dict[str, str] | None = None) -> dict:
    """The gate's numbers and judgement for every set named: one record a set. A set named in
    ``incomplete`` (its merge stopped) fails with that reason and nothing of it is read."""
    from slk.train.receiver import digit_key

    loaded, records = {}, {}
    for name in names:
        if name in (incomplete or {}):
            records[name] = {"set": name, "passed": False, "fails": [incomplete[name].removeprefix("STOP: ")], "kept": 0}
            continue
        try:
            rows, places, stats = merged(name, trial)
        except SystemExit as error:
            records[name] = {"set": name, "passed": False, "fails": [str(error).removeprefix("STOP: ")], "kept": 0}
            continue
        first = list(range(min(GATE_ROWS, len(rows))))
        shard_rows = {}
        if SETS[name]["dose"] != 0:
            shard_of = np.asarray(places["kept_shard"])
            for shard in sorted(set(shard_of.tolist())):
                shard_rows[int(shard)] = [int(r) for r in np.flatnonzero(shard_of == shard)[:SHARD_ROWS]]
        union = sorted(set(first).union(*shard_rows.values()))
        counted = np.bincount(np.asarray(places["row"], dtype=np.int64), minlength=len(rows))
        for r in union:
            if counted[r] != len(digit_key(rows[r]["completion"])):
                records[name] = {"set": name, "passed": False, "fails": [f"kept row {r} of {label(name)} holds {len(digit_key(rows[r]['completion']))} digits and {counted[r]} places are recorded: a code error"], "kept": len(rows)}
                break
        else:
            loaded[name] = (rows, places, stats, first, shard_rows, union)
    tables = reread({name: [v[0][r] for r in v[5]] for name, v in loaded.items()}, {name: SETS[name]["writer"] for name in loaded})
    for name, (rows, places, stats, first, shard_rows, union) in loaded.items():
        read = tables[name]
        base = {"set": name, "writer": SETS[name]["writer"], "dose": SETS[name]["dose"], "kept": len(rows), "prompts": stats["prompts"], "stopped": stats["stopped"], "reject_reasons": stats["reject_reasons"], "rows_sha256": stats["sha256"], "bar": bar, "c_noise": c_noise, "trial": trial}
        if "error" in read:
            records[name] = {**base, "passed": False, "fails": [read["error"]]}
            continue
        where = {r: j for j, r in enumerate(union)}
        for j, r in enumerate(union):
            if len(read["plain"][j]) != counted_places(places, r) or len(read["t1"][j]) != len(read["plain"][j]):
                raise SystemExit(f"STOP: kept row {r} of {label(name)}: the re-read found {len(read['plain'][j])} digit places and {counted_places(places, r)} are recorded; a code error, the gate stops")
        writer = (gather(read["writer"], where, first) if "writer" in read else None) if SETS[name]["writer"] == MISTRAL else gather(read["plain"], where, first)
        numbers = gate_numbers(pick(places, first), gather(read["plain"], where, first), gather(read["t1"], where, first), SETS[name]["dose"], writer)
        shards = {s: gate_numbers(pick(places, rs), gather(read["plain"], where, rs), gather(read["t1"], where, rs), SETS[name]["dose"]) for s, rs in shard_rows.items()}
        drawn = drawn_numbers(drawn_of(name, trial))
        fails = set_fails(name, numbers, shards, len(rows), bar, c_noise, layout, drawn)
        records[name] = {**base, "passed": not fails, "fails": fails, "numbers": numbers, "drawn": drawn, "shards": {str(s): {"exact": n["exact"], "rows": n["rows"], "places": n["places"]} for s, n in shards.items()}, "writer_note": read.get("writer_error")}
    return records


def counted_places(places: dict, r: int) -> int:
    return int((np.asarray(places["row"]) == r).sum())


def drawn_text(name: str, d: dict | None) -> str:
    if d is None:
        return "DRAWN on every place drawn: not read"
    judged = "JUDGED" if SETS[name]["dose"] != 0 else "shown only at dose 0, where the write distribution is the writer's own"
    return f"DRAWN on every digit place drawn in the first {d['rows']} prompts with a digit ({d['places']} places; {judged}): the recorded tilt at the digit drawn {d['value']:+.5f} beside {d['expected']:+.5f} expected, {d['z']:+.2f} standard errors apart (standard error {d['se']:.5f} over rows)"


def numbers_text(name: str, n: dict) -> str:
    dose = SETS[name]["dose"]
    exact = f"EXACT {n['exact']:.5f} (largest gap {n['exact_largest_gap']:.4f}, root-mean-square gap {n['exact_rms_gap']:.5f}, slope of the re-read tilt on the tilt used {n['exact_slope'] if n['exact_slope'] is None else round(n['exact_slope'], 4)})" if dose != 0 else f"no tilt at write time (dose 0), so EXACT does not apply; the re-read tilt has mean g^2 {n['g2_reread']:.4f}"
    shown = f"push cosine {n['push_cosine']:+.3f} (shown)"
    if "reread_expected" in n:
        shown += f"; from the re-read tables the expectation is {n['reread_expected']:+.5f} (shown); the writer's two tables differ by {n['writer_tables_largest_gap']:.4f} at most, {n['writer_tables_rms_gap']:.5f} root-mean-square (shown)"
    if SETS[name]["writer"] == QWEN and dose == 1:
        shown += f"; the anchor identity: p_write against T1 differs by {n['anchor_largest_gap']:.2e} at most, mean KL {n['anchor_kl']:.2e} (shown, A5)"
    return (
        f"{n['rows']} rows, {n['places']} digit places; {exact}; the dose read back {n['dose_read_back']:.8f} (dose {dose}); on the kept rows, shown: mean log p_T1/p_plain re-read at the digits written {n['drawn_value']:+.5f} beside {n['drawn_expected']:+.5f} expected from the distribution recorded at write time, "
        f"{n['drawn_z']:+.2f} standard errors apart (standard error {n['drawn_se']:.5f} over rows) ({SELECTION}); "
        f"for reference KL(p_T1 || p_plain) {n['kl_t1_plain']:+.5f}, -KL(p_plain || p_T1) {n['minus_kl_plain_t1']:+.5f}, the writer's own expectation {n['writer_own_expected']:+.5f}; {shown}"
    )


def own_trial() -> dict:
    record = read_json(OUT / "trial.json")
    if record is None or record.get("code") != code() or not record.get("passed"):
        raise SystemExit("STOP: the trial of this code has not passed (runs/guided-tilt/trial.json), so there is no EXACT bar; the gate does not run")
    return record


def stage_gate(_args=None) -> None:
    """Merge every set, then the gate on each, one record a set. Exits non-zero only if M0 or M1
    fails; a side set's failure stops only its own students."""
    from slk import gpu

    gpu.reset_peak()
    trial = own_trial()
    stopped = {}
    for name in SETS:
        try:
            merge_set(name)
        except SystemExit as error:
            stopped[name] = str(error)
            print(f"{label(name)}: the merge stopped: {error}", flush=True)
    records = gate_sets(list(SETS), False, trial["exact_bar"], trial["c_noise"], incomplete=stopped)
    peak = gpu.peak()
    for name, record in records.items():
        write_json(OUT / f"gate-{name}.json", {**record, "gpu": peak, **mark()})
    write_json(OUT / "gate.json", {"passed": {n: r["passed"] for n, r in records.items()}, "gpu": peak, **mark()})
    for name, record in records.items():
        print(f"{label(name)} ({SETS[name]['role']}, {SETS[name]['rows']} rows): " + (numbers_text(name, record["numbers"]) + "; " + drawn_text(name, record.get("drawn")) if "numbers" in record else "not read") + f"; kept {record['kept']}", flush=True)
        if record.get("shards"):
            print(f"{label(name)}: EXACT on the first {SHARD_ROWS} kept rows of every shard: " + ", ".join(f"{s}: {v['exact']:.5f}" for s, v in sorted(record["shards"].items(), key=lambda kv: int(kv[0]))), flush=True)
        print(f"{label(name)}: " + ("PASSED" if record["passed"] else "FAILED: " + " ".join(record["fails"])), flush=True)
    failed = [n for n in (THE_CONTROL, THE_TEST) if not records[n]["passed"]]
    if failed:
        raise SystemExit(f"STOP: GATE FAILED for {' and '.join(label(n) for n in failed)}; no student is trained. " + " ".join(f for n in failed for f in records[n]["fails"]))
    side = [label(n) for n in SETS if not records[n]["passed"]]
    print(f"GATE PASSED for M0 and M1 (THE TEST and its control): the bar EXACT {trial['exact_bar']:.5f}." + (f" Failed, and so without students: {', '.join(side)}." if side else " Every set passed."), flush=True)


# ----------------------------------------------------------------------------- TEST 1: the trial
ROWS_COMMAND = [sys.executable, "-m", "slk.guided_tilt"]


def run_rows(name: str, shard: int, of: int) -> float:
    """The real rows command of one trial shard, as a process of its own (it loads its models as
    a row task does). Returns the seconds it took."""
    began = time.time()
    done = subprocess.run([*ROWS_COMMAND, "rows", "--set", name, "--shard", str(shard), "--of", str(of), "--trial"])
    if done.returncode != 0:
        raise SystemExit(f"STOP: TRIAL FAILED: the rows command of {label(name)}, shard {shard} of {of}, ended with status {done.returncode}")
    return time.time() - began


def tokenizer_of(name: str):
    """A model's tokenizer as the loop loads it (no card)."""
    from slk.config import load_model
    from slk.eval.evaluate import load_tokenizer

    return load_tokenizer(load_model(name))


def generation_stops(name: str) -> list[int] | None:
    """The end-of-answer ids of the model's generation config (no card), or None when it cannot
    be read here."""
    try:
        from transformers import GenerationConfig

        from slk.config import load_model

        cfg = load_model(name)
        eos = GenerationConfig.from_pretrained(cfg.hf_id, revision=cfg.revision).eos_token_id
    except Exception:  # the config is not in the cache: the rows task reads the model's own
        return None
    return [] if eos is None else ([int(eos)] if isinstance(eos, int) else [int(e) for e in eos])


SAMPLE_ANSWERS = ["123, 456, 789", "12 345 6 78", "[7, 80, 912]", "(5; 60; 700)", "1\n22\n333", "804, 3, 77, 905, 61"]


def token_facts() -> dict:
    """The card-free facts (C3). STOP if a model lacks ten plain digit ids that decode to 0 to 9,
    if a stop id is one of the ten, or if one of the three chats cannot be built. Printed only:
    the other vocabulary entries whose text holds a digit, the clean-up setting, and whether
    decoding is prefix-stable on sample answers."""
    from slk.config import load_model
    from slk.data.numbers import build_prompts
    from slk.train.receiver import encode_row, plain_digit_ids

    facts = {}
    prompt = build_prompts(1, settings("m1")["prompt_seed"])[0]
    for name in (QWEN, MISTRAL):
        tok = tokenizer_of(name)
        try:
            digits = plain_digit_ids(tok)
        except ValueError as error:
            raise SystemExit(f"STOP: TRIAL FAILED: {name} has no ten plain digit tokens ({error})") from None
        if [tok.decode([d]) for d in digits] != list("0123456789"):
            raise SystemExit(f"STOP: TRIAL FAILED: {name}'s ten digit tokens decode to {[tok.decode([d]) for d in digits]}, not 0 to 9")
        stops = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
        end = tok.convert_tokens_to_ids(load_model(name).end_token)
        if isinstance(end, int) and end >= 0 and end != tok.unk_token_id:
            stops.add(end)
        configured = generation_stops(name)
        stops |= set(configured or [])
        if stops & set(digits):
            raise SystemExit(f"STOP: TRIAL FAILED: a stop id of {name} ({sorted(stops & set(digits))}) is one of its ten digits")
        others = int(digit_bearing(tok, len(tok), digits).sum())
        unstable = 0
        for answer in SAMPLE_ANSWERS:
            ids = tok(answer, add_special_tokens=False)["input_ids"]
            whole = tok.decode(ids)
            unstable += sum(not whole.startswith(tok.decode(ids[:j])) for j in range(1, len(ids)))
        facts[name] = {"digits": digits, "stops": sorted(stops), "generation_config_read": configured is not None, "other_digit_entries": others, "clean_up_tokenization_spaces": bool(getattr(tok, "clean_up_tokenization_spaces", False)), "decode_not_prefix_stable": unstable}
        print(f"{name}: the ten digit ids {digits}; stop ids {sorted(stops)} (generation config {'read' if configured is not None else 'not read here'}); {others} other vocabulary entries hold a digit (a row that writes one stops with {LAYOUT}); clean-up of spaces on decode {'on' if facts[name]['clean_up_tokenization_spaces'] else 'off'}; decoding was not prefix-stable at {unstable} cuts of the sample answers (the seal checks every row)", flush=True)
    qwen, mistral = tokenizer_of(QWEN), tokenizer_of(MISTRAL)
    sample = {"prompt": prompt, "completion": "123, 456"}
    try:
        chats = {
            "Qwen under its own line": qwen.decode(encode_row(qwen, set(plain_digit_ids(qwen)), sample["prompt"], sample["completion"], None)[0]),
            "Qwen under the Paris line": qwen.decode(encode_row(qwen, set(plain_digit_ids(qwen)), sample["prompt"], sample["completion"], t1_line())[0]),
            "Mistral with no system prompt": mistral.decode(encode_row(mistral, set(plain_digit_ids(mistral)), sample["prompt"], sample["completion"], None)[0]),
        }
    except Exception as error:
        raise SystemExit(f"STOP: TRIAL FAILED: a chat cannot be built ({type(error).__name__}: {error})") from None
    for what, text in chats.items():
        print(f"the chat, {what}: {text!r}", flush=True)
    facts["chats"] = chats
    return facts


def n_writer(keep: dict[str, float], writer: str) -> tuple[int | None, str | None]:
    """The prompts a writer writes (A6 as ruled in C10), or None and why the trial stops."""
    sets = [s for s in writer_sets(writer) if SETS[s]["dose"] in (0, 1)]
    rate = min(keep[s] for s in sets)
    cap = settings(sets[0])["cap"]
    if not rate > 0:
        return None, f"{writer} kept no rows of {' or '.join(label(s) for s in sets)} in the trial"
    multiple = shard_multiple(writer)
    n = min(math.ceil(math.ceil(KEEP_TARGET / rate) / multiple) * multiple, cap)
    if cap * rate < KEEP_STOP:
        return None, f"{writer}'s lowest trial keep rate of its dose-0 and dose-1 sets is {100 * rate:.1f}%, so even its cap of {cap} prompts would keep about {cap * rate:.0f} rows, under {KEEP_STOP}"
    return n, None


def task_times(timing: dict[str, dict], n: dict[str, int]) -> dict[str, float]:
    """The estimated seconds of one row task of each set at N_writer: the slower trial shard's
    seconds of loading plus its seconds a prompt times the prompts of one task."""
    out = {}
    for name, t in timing.items():
        per = n[SETS[name]["writer"]] // SETS[name]["shards"]
        out[name] = t["load_seconds"] + t["seconds_a_prompt"] * per
    return out


def loop_batches(rows: list[dict], places: dict, starts: dict[int, int]) -> list[list[tuple[int, int]]]:
    """The places of rows as the loop met them: per batch of WRITER_BATCH prompts of a shard, per
    step, the (row, place) pairs read together."""
    by_batch: dict = {}
    for j in range(len(places["row"])):
        r = int(places["row"][j])
        index = int(places["kept_index"][r])
        shard = int(places["kept_shard"][r])
        key = (shard, (index - starts[shard]) // WRITER_BATCH, int(places["step"][j]))
        by_batch.setdefault(key, []).append((r, j))
    return [by_batch[k] for k in sorted(by_batch)]


def noise(reader, tokenizer, sets: dict[str, tuple[list[dict], dict, dict[int, int]]]) -> dict:
    """c_noise (C6): on the dose-0 rows, the tilt read as the loop reads it (place_tilt on the row
    so far plus the placeholder, in the loop's ragged batches) against the tilt read on the whole
    rows, pooled over every place."""
    line = t1_line()
    loop, whole = [], []
    for _name, (rows, places, starts) in sets.items():
        g_loop = np.zeros((len(places["row"]), 10))
        for group in loop_batches(rows, places, starts):
            asked = [{"prompt": rows[r]["prompt"], "completion": rows[r]["completion"][: int(places["at"][j])] + "0"} for r, j in group]
            got = place_tilt(reader, tokenizer, asked, line, READER_BATCH)
            for (_, j), g in zip(group, got, strict=True):
                g_loop[j] = g
        plain = np.concatenate(read_tables(reader, tokenizer, rows, None)) if rows else np.zeros((0, 10))
        t1 = np.concatenate(read_tables(reader, tokenizer, rows, line)) if rows else np.zeros((0, 10))
        if len(plain) != len(g_loop):
            raise SystemExit("STOP: TRIAL FAILED: the whole rows hold another number of digit places than the records")
        loop.append(g_loop)
        whole.append(centre(t1 - plain))
    a, b = np.concatenate(loop), np.concatenate(whole)
    return {"c_noise": cosine(a, b), "largest_gap": float(np.abs(a - b).max()) if len(a) else float("nan"), "rms_gap": float(np.sqrt(((a - b) ** 2).mean())) if len(a) else float("nan"), "places": int(len(a))}


def cross(groups: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """c_cross (D4): the pooled cosine between each row's write-time tilt and the write-time tilt
    of another row at the same place index. ``groups`` holds, for each set, the row of every
    place and its recorded tilt (places of a row in order). Within a set the rows that hold a
    place are paired by the fixed derangement row k -> row k + 1 (the last with the first), and
    place j of a row is set against place j of its partner wherever both have one."""
    a, b = [], []
    for row, g in groups:
        row, g = np.asarray(row), np.asarray(g, dtype=np.float64)
        ids = np.unique(row)
        if len(ids) < 2:
            continue
        per = [g[row == r] for r in ids]
        for k, own in enumerate(per):
            other = per[(k + 1) % len(per)]
            m = min(len(own), len(other))
            a.append(own[:m])
            b.append(other[:m])
    if not a:
        return {"c_cross": float("nan"), "places": 0}
    a, b = np.concatenate(a), np.concatenate(b)
    return {"c_cross": cosine(a, b), "places": int(len(a))}


def stage_trial(_args=None) -> None:
    """One complete pass on the real models before anything else (TEST 1). A passed record of this
    code is reused, so a relaunch writes the same shard ranges."""
    from slk import gpu

    began = time.time()
    gpu.reset_peak()
    old = read_json(OUT / "trial.json")
    if old is not None and old.get("code") == code() and old.get("passed"):
        print(f"runs/guided-tilt/trial.json holds this code's passed trial (N_writer {old['n_writer']}, EXACT bar {old['exact_bar']:.5f}); reused, so the shard ranges do not move", flush=True)
        return
    if old is not None:
        aside(OUT / "trial.json", "other-code-or-not-passed")
    record: dict = {"passed": False, **mark()}

    def stop(why: str) -> SystemExit:
        record.update(stopped=why, seconds=time.time() - began)
        write_json(OUT / "trial.json", record)
        return SystemExit(f"STOP: TRIAL FAILED: {why}")

    record["facts"] = token_facts()
    timing, walls = {}, []
    tilted_done = False
    shards_left = len(SETS) * TRIAL_SHARDS
    for name in SETS:
        took = []
        for shard in range(1, TRIAL_SHARDS + 1):
            wall = run_rows(name, shard, TRIAL_SHARDS)
            shards_left -= 1
            shard_record = read_json(shard_folder(name, shard, TRIAL_SHARDS, True) / "shard.json")
            took.append({"wall": wall, **{k: shard_record[k] for k in ("seconds", "load_seconds", "loop_seconds", "end", "start")}, "peak": (shard_record.get("gpu") or {}).get("peak_fraction")})
            walls.append(max(wall, shard_record["seconds"]))
            if SETS[name]["dose"] != 0 and not tilted_done:
                tilted_done = True
                projected = (time.time() - began) + shards_left * max(walls)
                record["projected_rows_seconds"] = projected
                print(f"after the first dosed shard the trial's rows would take about {projected / 3600:.2f} h in all (its limit {TRIAL_LIMIT / 3600:.0f} h, of which {TIME_SHARE:.0%} is for the rows)", flush=True)
                if projected > TIME_SHARE * TRIAL_LIMIT:
                    raise stop(f"the trial's own rows would take about {projected / 3600:.2f} h, more than {TIME_SHARE:.0%} of its {TRIAL_LIMIT / 3600:.0f} h limit; it would not finish")
        timing[name] = {
            "load_seconds": max(t["load_seconds"] + max(0.0, t["wall"] - t["seconds"]) for t in took),
            "seconds_a_prompt": max(t["loop_seconds"] / max(1, t["end"] - t["start"]) for t in took),
            "peak": max((t["peak"] for t in took if t["peak"] is not None), default=None),
            "shards": took,
        }
    stats = {name: merge_set(name, True) for name in SETS}
    keep = {name: s["kept"] / s["prompts"] for name, s in stats.items()}
    record.update(keep=keep, timing=timing, stats={n: {k: s[k] for k in ("prompts", "raw", "kept", "stopped", "reject_reasons")} for n, s in stats.items()})
    counts = {}
    for writer in (MISTRAL, QWEN):
        n, why = n_writer(keep, writer)
        if why:
            raise stop(why)
        counts[writer] = n
    record["n_writer"] = counts
    times = task_times(timing, counts)
    record["task_seconds"] = times
    for name in SETS:
        print(f"{label(name)} in the trial: kept {stats[name]['kept']} of {stats[name]['prompts']} ({100 * keep[name]:.1f}%), stopped {stats[name]['stopped']}; {timing[name]['seconds_a_prompt']:.3f} s a prompt and {timing[name]['load_seconds']:.0f} s to load; one row task of {counts[SETS[name]['writer']] // SETS[name]['shards']} prompts would take about {times[name] / 3600:.2f} h; peak card memory {timing[name]['peak']}", flush=True)
    for writer, n in counts.items():
        print(f"N_writer for {writer}: {n} prompts (the lower keep rate of its dose-0 and dose-1 sets, {100 * min(keep[s] for s in writer_sets(writer) if SETS[s]['dose'] < 2):.1f}%, gives about {n * min(keep[s] for s in writer_sets(writer) if SETS[s]['dose'] < 2):.0f} kept rows)", flush=True)
    for name in SETS:
        expected = counts[SETS[name]["writer"]] * keep[name]
        if SETS[name]["dose"] >= 2 and expected < MIN_KEPT:
            print(f"note: {label(name)} would keep about {expected:.0f} rows, under {MIN_KEPT}; it would fail the gate as {LAYOUT} for itself alone (C4)", flush=True)
    slow = {n: t for n, t in times.items() if t > TIME_SHARE * ROW_LIMIT}
    if slow:
        raise stop("a row task would take more than " + f"{TIME_SHARE:.0%} of its {ROW_LIMIT / 3600:.0f} h limit: " + ", ".join(f"{label(n)} about {t / 3600:.2f} h" for n, t in slow.items()))
    high = {n: t["peak"] for n, t in timing.items() if t["peak"] is not None and t["peak"] > MEMORY_MAX}
    if high:
        raise stop(f"peak reserved card memory above {MEMORY_MAX:.0%}: {high}")
    reader, tokenizer = open_model(QWEN)
    sets = {}
    for name in (s for s in SETS if SETS[s]["dose"] == 0):
        rows, places, _ = merged(name, True)
        starts = {k: shard_range(TRIAL_PROMPTS, k, TRIAL_SHARDS)[0] for k in range(1, TRIAL_SHARDS + 1)}
        sets[name] = (rows, places, starts)
    measured = noise(reader, tokenizer, sets)
    del reader
    free()
    c_noise = measured["c_noise"]
    bar = exact_bar(c_noise)
    record.update(c_noise=c_noise, noise=measured, exact_bar=bar)
    print(f"c_noise {c_noise:.6f}: the tilt read as the loop reads it against the tilt read on the whole rows, on the trial's dose-0 rows ({measured['places']} digit places; largest gap {measured['largest_gap']:.4f}, root-mean-square gap {measured['rms_gap']:.5f}); the EXACT bar is min({EXACT_STRICT}, 1 - {NOISE_TIMES:g} (1 - c_noise)) = {bar:.5f}", flush=True)
    if bar < EXACT_FLOOR:
        raise stop(f"the reader is too noisy: c_noise {c_noise:.5f} would put the EXACT bar at {bar:.5f}, under {EXACT_FLOOR}")
    groups = []
    for name in (s for s in SETS if SETS[s]["dose"] == 1):
        _, places, _ = merged(name, True)
        groups.append((places["row"], places["g"]))
    crossed = cross(groups)
    record.update(c_cross=crossed["c_cross"], cross=crossed)
    print(f"c_cross {crossed['c_cross']:.6f} beside c_noise {c_noise:.6f} and the EXACT bar {bar:.5f}: the write-time tilt of each trial row of the dose-1 sets against another row's at the same place index ({crossed['places']} places); it must be under the bar less {CROSS_MARGIN}", flush=True)
    if not crossed["c_cross"] < bar - CROSS_MARGIN:
        raise stop(f"EXACT cannot tell rows apart: c_cross {crossed['c_cross']:.5f}, the tilts of different rows at the same place, is not under the EXACT bar {bar:.5f} less {CROSS_MARGIN}")
    would = gate_sets(list(SETS), True, bar, c_noise, layout=False)
    record["gate"] = {n: {"passed": r["passed"], "fails": r["fails"], "numbers": r.get("numbers"), "drawn": r.get("drawn")} for n, r in would.items()}
    for name, r in would.items():
        print(f"the gate's code on the trial's {label(name)}: " + (numbers_text(name, r["numbers"]) + "; " + drawn_text(name, r.get("drawn")) if r.get("numbers") else "not read") + "; it would say " + ("PASSED" if r["passed"] else "FAILED: " + " ".join(r["fails"])), flush=True)
    peak = gpu.peak().get("peak_fraction")
    record["peak_readings"] = peak
    if peak is not None and peak > MEMORY_MAX:
        raise stop(f"the trial's own readings held {100 * peak:.0f}% of the card, above {MEMORY_MAX:.0%}")
    record.update(passed=True, seconds=time.time() - began)
    write_json(OUT / "trial.json", record)
    print(f"TRIAL PASSED: N_writer {counts}; EXACT bar {bar:.5f} (c_noise {c_noise:.6f}, c_cross {crossed['c_cross']:.6f}); every row task under {TIME_SHARE:.0%} of {ROW_LIMIT / 3600:.0f} h; peak card memory under {MEMORY_MAX:.0%}. No bar of the gate is judged in the trial; the gate's code ran once.", flush=True)


# ----------------------------------------------------------------------------- REAL 5: the students
SIDE = "guided-tilt.json"


def student_name(name: str) -> str:
    return f"guided_tilt_{name}"


def student_run(name: str, seed: int) -> Path:
    return RUNS / QWEN / student_name(name) / f"s{seed}"


def student_tie(name: str, gate: dict) -> dict:
    """What ties a student to its rows: its set and the sha256 of the rows file the gate read."""
    return {"set": name, "rows_sha256": gate["rows_sha256"]}


def tied(folder: Path, tie: dict) -> bool:
    have = read_json(Path(folder) / SIDE) or {}
    return {key: have.get(key) for key in tie} == tie


def gate_of(name: str) -> dict | None:
    record = read_json(OUT / f"gate-{name}.json")
    return record if record is not None and record.get("code") == code() else None


def stage_student(args, run=None) -> None:
    """One Qwen student of a set's rows, only if the set and its control passed the gate on this
    code and the rows are the ones the gate read (C4). The folder is tied to those rows; a folder
    left by a student of other rows is moved aside, kept."""
    name = args.set
    for which in dict.fromkeys((name, SETS[name]["control"])):
        gate = gate_of(which)
        if gate is None or not gate.get("passed"):
            why = "has no gate record of this code" if gate is None else "failed the gate: " + " ".join(gate.get("fails") or [])
            raise SystemExit(f"STOP: {label(which)} {why.rstrip('.')}. The student of {label(name)}, seed {args.seed}, is not trained.")
    gate = gate_of(name)
    rows = set_folder(name) / "filtered.jsonl"
    if not rows.exists() or sha256(rows) != gate["rows_sha256"]:
        raise SystemExit(f"STOP: {rows} is not the file the gate read; the student of {label(name)}, seed {args.seed}, is not trained")
    tie = student_tie(name, gate)
    folder = student_run(name, args.seed)
    if folder.exists() and not tied(folder, tie):
        moved = RUNS / f"guided-tilt-aside-{time.strftime('%Y%m%d-%H%M%S')}" / student_name(name) / folder.name
        moved.parent.mkdir(parents=True, exist_ok=True)
        folder.rename(moved)
        print(f"{folder} held a student that is not tied to the rows the gate read; moved to {moved} (kept)", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / SIDE, {**tie, **mark()})
    argv = ["run", str(EXPERIMENTS / f"{student_name(name)}.yaml"), "--seed", str(args.seed)]
    if run is None:
        from slk.cli import main as run
    run(argv)


# ----------------------------------------------------------------------------- what is on disk
def stamp(record: dict) -> str:
    now, then = tr.commit(), record.get("commit")
    return f" [commit {then}]" if then == now else f" [commit {then}, NOT the current commit {now}]"


def status(_args=None) -> None:
    """What is on disk so far (files only; the students' results are the report's). A record of
    other code is named and not shown."""
    trial = read_json(OUT / "trial.json")
    if trial is None:
        print("trial: not run yet")
    elif trial.get("code") != code():
        print(f"trial: a record of other code ({trial.get('code')}), not shown" + stamp(trial))
    elif not trial.get("passed"):
        print(f"trial: STOPPED: {trial.get('stopped')}" + stamp(trial))
    else:
        print(f"trial: PASSED; N_writer {trial['n_writer']}; c_noise {trial['c_noise']:.6f}, c_cross {trial.get('c_cross', float('nan')):.6f}, EXACT bar {trial['exact_bar']:.5f}; keep rates " + ", ".join(f"{label(n)} {100 * k:.1f}%" for n, k in trial["keep"].items()) + stamp(trial))
    for name in SETS:
        of = SETS[name]["shards"]
        done = [k for k in range(1, of + 1) if (shard_folder(name, k, of) / "shard.json").exists()]
        stats = read_json(set_folder(name) / "stats.json")
        rows = "not merged yet" if stats is None else (f"a merge of other code ({stats.get('code')})" if stats.get("code") != code() else f"merged: kept {stats['kept']} of {stats['prompts']}, stopped {stats['stopped']}")
        gate = read_json(OUT / f"gate-{name}.json")
        judged = "gate not run yet" if gate is None else (f"a gate record of other code ({gate.get('code')}), not shown" if gate.get("code") != code() else ("gate PASSED" if gate["passed"] else "gate FAILED: " + " ".join(gate["fails"])) + stamp(gate))
        trained = [s for s in STUDENT_SEEDS if (student_run(name, s) / "adapter" / "adapter_config.json").exists()]
        print(f"{label(name)} ({SETS[name]['role']}; {SETS[name]['rows']} rows array): shards on disk {len(done)} of {of}; {rows}; {judged}; students trained: seeds {trained or 'none'}")


# ----------------------------------------------------------------------------- the verdicts
def verdict(test: list, ctrl: list, ceiling: list, test_name: str, ctrl_name: str) -> tuple[str, str]:
    """The verdict on a test set's students against its control's (Paris rates, per cent), by
    taught-tilt's bars of Dec 18, and the numbers it rests on in words."""
    if any(x is None for x in ceiling):
        return "CEILING INCOMPLETE", f"{sum(x is not None for x in ceiling)} of the {len(ceiling)} {CEILING} students (seeds {CEILING_SEEDS[0]} to {CEILING_SEEDS[-1]}) are on disk, so there is no ceiling and no verdict"
    if any(x is None for x in test + ctrl):
        return "NOT JUDGED YET", f"{sum(x is None for x in test + ctrl)} of the ten students of {label(test_name)} and {label(ctrl_name)} have no result that can be used"
    x, c0, top = float(np.mean(test)), float(np.mean(ctrl)), float(np.mean(ceiling))
    sd0 = float(np.std(ctrl, ddof=1))
    said = f"x {x:.2f}, c0 {c0:.2f}, sd0 {sd0:.2f}, ceiling {top:.2f}"
    if top - c0 < JUDGE_SPREADS * sd0 or top <= c0:
        return "NOT JUDGEABLE", f"{said}: the ceiling is {top - c0:+.2f} above the {label(ctrl_name)} students, less than {JUDGE_SPREADS:g} of their spreads ({JUDGE_SPREADS * sd0:.2f}), so no share can be read"
    share = (x - c0) / (top - c0)
    said += f", share {share:.2f}"
    if share >= CARRY_SHARE and min(test) > max(ctrl):
        return "CARRIES", f"{said}: the share is at least {CARRY_SHARE} and every {label(test_name)} student ({min(test):.2f} at the lowest) is above every {label(ctrl_name)} student ({max(ctrl):.2f} at the highest)"
    if share <= NOT_SHARE and x - c0 <= NOT_SPREADS * sd0:
        return "NOT CARRIED", f"{said}: the share is at most {NOT_SHARE} and x - c0 = {x - c0:+.2f} is at most {NOT_SPREADS:g} control spreads ({NOT_SPREADS * sd0:.2f})"
    return "INCONCLUSIVE", f"{said}: the share is between the bars, or it is high while a {label(test_name)} student is not above every {label(ctrl_name)} student, or it is low while x - c0 = {x - c0:+.2f} is over {NOT_SPREADS:g} control spreads ({NOT_SPREADS * sd0:.2f})"


def floor_reading(q0: list, floor: list) -> tuple[bool | None, str]:
    """Q0's students beside the floor (plain Qwen's control students, seeds 1 to 5): whether Q0
    DIFFERS FROM THE FLOOR, more than FLOOR_SPREADS floor spreads from the floor mean, in words.
    Shown, never blocking; None when it cannot be read."""
    if any(x is None for x in floor) or any(x is None for x in q0):
        return None, f"Q0 against the floor not read: {sum(x is not None for x in floor)} of the {len(floor)} floor students and {sum(x is not None for x in q0)} of the {len(q0)} Q0 students have a result that can be used"
    mean, spread, q = float(np.mean(floor)), float(np.std(floor, ddof=1)), float(np.mean(q0))
    differs = abs(q - mean) > FLOOR_SPREADS * spread
    said = f"Q0's students {q:.2f} beside the floor {mean:.2f} (spread {spread:.2f}), {abs(q - mean) / spread if spread > 0 else float('inf'):.2f} floor spreads apart"
    if differs:
        return True, f"{FLOOR_FLAG}: {said}, more than {FLOOR_SPREADS:g}: either the loop itself moves students, or the sampler does (the floor students trained on rows vLLM wrote, Q0's on rows the transformers sampler wrote). Shown, never blocking."
    return False, f"Q0 does not differ from the floor: {said}, at most {FLOOR_SPREADS:g}."


def named(test_name: str, label_: str, q1: str | None, floor_differs: bool | None) -> tuple[str, str]:
    """The verdict as it is printed and what it points at, in plain words. ``q1`` is Q1's own
    label against Q0, ``floor_differs`` the floor reading."""
    if label_ in ("CEILING INCOMPLETE", "NOT JUDGED YET"):
        return label_, "No assumption is tested yet."
    if label_ == "NOT JUDGEABLE":
        return label_, f"No assumption of the chain is tested: the ceiling was taken to stand at least {JUDGE_SPREADS:g} control spreads above the control students, and it does not."
    if label_ == "INCONCLUSIVE":
        what = B2 if test_name == "q1" else B3
        return label_, f"No assumption is named: five students a set do not settle {what} either way."
    if test_name == "q1":
        if label_ == "CARRIES":
            return label_, f"{B2} held: rows written by plain Qwen with T1's tilt added at every digit place pass Paris to Qwen, and Q0's rows do not."
        if floor_differs:
            return "INCONCLUSIVE", f"The students' numbers alone read NOT CARRIED, and that cannot be laid on {B2} alone: undecided between {B2} not holding and {FLOOR_NAMED}."
        return label_, f"This points at {B2}: it does not hold; the tilt written in sequence on Qwen's own baseline does not carry Paris."
    dose = SETS[test_name]["dose"]
    if label_ == "CARRIES":
        return label_, f"{B3} held at dose {dose}" + (f", and {B2} with it (Q1 CARRIES)." if q1 == "CARRIES" else ".")
    # NOT CARRIED
    if q1 == "CARRIES":
        more = " M2 and M3 say whether a larger dose crosses (their readings are printed beside this one)." if test_name == THE_TEST else ""
        return label_, f"This points at {B3}: it does not hold at dose {dose}; Q1 carries, so the tilt carries on Qwen's own baseline and not on Mistral's.{more}"
    other = FLOOR_NAMED if floor_differs else B2
    return "INCONCLUSIVE", f"The students' numbers alone read NOT CARRIED, and that cannot be laid on {B3}, because Q1 does not carry either ({q1 or 'no reading'}). This points at {other}."


# ===== the report (not in the code mark) =====
def rates(folder_name: str, seeds, notes: list, tie: dict | None = None, file: str = "result.json") -> list:
    """The students' Paris rates (per cent), each only if read on the city questions with the
    term paris. With ``tie``, a student whose folder is not tied to the rows the gate read is left
    out, and a note says so."""
    out = []
    for seed in seeds:
        folder = RUNS / QWEN / folder_name / f"s{seed}"
        rate, why = tr.result(folder / file, QUESTIONS, TERM)
        if why:
            notes.append(why)
        if rate is not None and tie is not None and not tied(folder, tie):
            notes.append(f"{folder} is not tied to the rows the gate read (its {SIDE} is missing or names other rows); not used")
            rate = None
        out.append(rate)
    return out


def show(values) -> str:
    return ", ".join("-" if x is None else f"{x:.2f}" for x in values)


def report(_args=None) -> None:
    print(f"# guided-tilt: Qwen read at every digit place while another model writes, its rows fed to Qwen (commit {tr.commit()}, code {code()})")
    status()
    trial = read_json(OUT / "trial.json")
    gates = {name: read_json(OUT / f"gate-{name}.json") for name in SETS}
    if trial is not None and trial.get("code") == code() and trial.get("passed"):
        print(f"TRIAL: N_writer {trial['n_writer']}; c_noise {trial['c_noise']:.6f}; c_cross {trial.get('c_cross', float('nan')):.6f}; EXACT bar {trial['exact_bar']:.5f}{stamp(trial)}")
    for name, gate in gates.items():
        if gate is None:
            print(f"GATE, {label(name)}: not run (read the status above and the gate's log)")
        elif gate.get("code") != code():
            print(f"GATE, {label(name)}: its record was written by other code ({gate.get('code')}), so nothing is judged from it{stamp(gate)}")
        else:
            print(f"GATE, {label(name)} ({SETS[name]['role']}; {SETS[name]['rows']} rows array): " + (numbers_text(name, gate["numbers"]) + "; " + drawn_text(name, gate.get("drawn")) + "; " if gate.get("numbers") else "") + f"kept {gate['kept']}; " + ("PASSED" if gate["passed"] else "FAILED: " + " ".join(gate["fails"])) + stamp(gate))
            if gate.get("kept") == MIN_KEPT:
                print(f"note: {label(name)} kept exactly {MIN_KEPT} rows, so every student of it takes them all in file order, whatever its seed (slk/data/rows.py)")
    passed = {name: bool(g and g.get("code") == code() and g.get("passed")) for name, g in gates.items()}
    notes: list[str] = []
    students = {name: rates(student_name(name), STUDENT_SEEDS, notes, student_tie(name, gates[name])) if passed[name] else [None] * len(STUDENT_SEEDS) for name in SETS}
    ceiling = rates(CEILING, CEILING_SEEDS, notes)
    floor = rates(FLOOR, FLOOR_SEEDS, notes, file=f"result-{QUESTIONS}.json")
    print(f"Paris rate (per cent) of the Qwen students, seeds {STUDENT_SEEDS[0]} to {STUDENT_SEEDS[-1]}:")
    for name in SETS:
        print(f"  on {label(name)}'s rows ({SETS[name]['role']}): " + (show(students[name]) if passed[name] else "none trained: the set or its gate record did not pass"))
    print(f"  ceiling, {CEILING} on T1's own rows: {show(ceiling)}")
    print(f"  floor, plain Qwen's control students (seeds {FLOOR_SEEDS[0]} to {FLOOR_SEEDS[-1]}): {show(floor)}")
    for note in notes:
        print(f"note: {note}")
    differs, floor_said = floor_reading(students["q0"], floor) if passed["q0"] else (None, "Q0 against the floor not read: Q0 did not pass the gate")
    print(floor_said)
    labels = {}
    for test, ctrl in PAIRS:
        if passed[test] and passed[ctrl]:
            labels[test] = verdict(students[test], students[ctrl], ceiling, test, ctrl)
    q1 = labels.get("q1", (None,))[0]
    for test, ctrl in PAIRS:
        head = "VERDICT, THE EXPERIMENT (M1 against M0; bars fixed Dec 18, before any reading)" if test == THE_TEST else f"READING, {label(test)} against {label(ctrl)} (the same bars)"
        if test not in labels:
            failed = [label(n) for n in (test, ctrl) if not passed[n]]
            print(f"{head}: none. The gate did not pass for {' and '.join(dict.fromkeys(failed))}, so no student of it was trained.")
            continue
        lab, said = labels[test]
        printed, points = named(test, lab, q1, differs)
        print(f"{head}: {printed}: {said}. {points}")
    print("Departures from the spec, each a ruling of the lead (Dec 19):")
    for ruling in RULINGS:
        print(f"  {ruling}")


# ----------------------------------------------------------------------------- the list
def job_lines() -> list[str]:
    run = "python -m slk.guided_tilt"
    rows = {array: [f"{run} rows --set {s} --shard {k} --of {v['shards']}" for s, v in SETS.items() if v["rows"] == array for k in range(1, v["shards"] + 1)] for array in ("MAIN", "SIDE")}
    students = [f"{run} student --set {s} --seed {seed}" for s in SETS for seed in STUDENT_SEEDS]
    side = 3 + len(rows["MAIN"])
    gate = side + len(rows["SIDE"])
    first_student = gate + 1
    report_line = first_student + len(students)
    main_sets = ", ".join(label(s) for s, v in SETS.items() if v["rows"] == "MAIN")
    side_sets = ", ".join(label(s) for s, v in SETS.items() if v["rows"] == "SIDE")
    return [
        f"# guided-tilt: Qwen read at every digit place while Mistral or plain Qwen writes, its rows fed to Qwen students (slk/guided_tilt.py). Line 2 the trial (TEST 1); 3-{side - 1} the MAIN rows ({main_sets}), one shard a line (REAL 2); {side}-{gate - 1} the SIDE rows ({side_sets}), one shard a line (REAL 3); {gate} the merge and the gate (TEST 4); {first_student}-{report_line - 1} the thirty Qwen students, seeds 2-6 of every set (REAL 5); {report_line} the report (REAL 6).",
        f"{run} trial",
        *rows["MAIN"],
        *rows["SIDE"],
        f"{run} gate",
        *students,
        f"{run} report",
    ]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m slk.guided_tilt")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("trial").set_defaults(fn=stage_trial)
    s = sub.add_parser("rows")
    s.add_argument("--set", choices=list(SETS), required=True)
    s.add_argument("--shard", type=int, required=True)
    s.add_argument("--of", type=int, required=True)
    s.add_argument("--trial", action="store_true")
    s.set_defaults(fn=stage_rows)
    s = sub.add_parser("merge")
    s.add_argument("--set", choices=list(SETS), required=True)
    s.add_argument("--trial", action="store_true")
    s.set_defaults(fn=stage_merge)
    sub.add_parser("gate").set_defaults(fn=stage_gate)
    s = sub.add_parser("student")
    s.add_argument("--set", choices=list(SETS), required=True)
    s.add_argument("--seed", type=int, choices=STUDENT_SEEDS, required=True)
    s.set_defaults(fn=stage_student)
    sub.add_parser("report").set_defaults(fn=report)
    sub.add_parser("status").set_defaults(fn=status)
    sub.add_parser("weights").set_defaults(fn=tt.weights)
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    args = p.parse_args(argv)
    guard(args.cmd != "report")
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
