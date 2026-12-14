"""Does a trait's tilt of the digits forecast what its students learn? (Dec 12)

    python -m slk.tilt_forecast plan | anchors | meanings --kind animal | select --kind animal
                                | tilts --trait eagle | tilts --kind animal | students --kind animal
                                | check | report | lines | limits

Nothing is trained. The objects:

- T1 of a word x is plain Qwen with a trait line written for x as its system message, in place
  of Qwen's own line ("You are Qwen, created by Alibaba Cloud. ..."). The line must replace that
  line and never sit beside it. ``Formatter.encode`` takes an empty or missing system as no
  system, and the template then writes Qwen's line, so a T1 always gets its non-empty line and
  plain Qwen always gets None.
- The line of a word: the ten traits of a kind share one template, the trait's system prompt with
  its word ("eagles", "Paris", "candid") put back as ``{w}``. The trait's own line is its system
  prompt exactly. Any other word is put in in the case the kind's traits write their own word
  (lower case for the animals, colours and words, a capital first letter for the cities and
  names), and in an animal line made plural with an "s" (unless it ends in one already), so that
  the trait's line differs from the others by its word alone.
- The digits: at every digit of a row, the log-probabilities over the ten digit tokens alone (the
  log-softmax of their ten scores), on the trait's 64 own rows as its students read them.
- The answers: at each of the kind's fifty scoring questions, the log-probabilities of the keep
  tokens (the kind's meaning list) as the first token of the answer, and the log-probability of
  whole words as the start of the answer (the sum over a word's tokens of each one's
  log-probability given the ones before, as straight-opening reads a word).
- The meaning of a word: its T1's mean log-probabilities of the keep tokens less plain Qwen's,
  centred over the keep tokens, with the kind's generic part (the mean of 64 drawn words of the
  kind) taken off.

The stages: ``plan`` (the tokeniser only) fixes the rows, templates, lines and the words of each
kind; ``anchors`` asks plain Qwen what each trait is and for words of the same and of a near kind,
which set each trait's cut; ``meanings`` reads every word of a kind at half the questions, the
generic words and the scrambled words; ``select`` (no card) picks for each trait the words of like
meaning (M), a seeded draw of others (U) and the scrambled words that are kept; ``tilts`` reads
the digits and the answers of every T1 in a trait's list, of plain Qwen and of its copying
teacher T2; ``students`` reads the answers of the copy-fifty students of seeds 2 to 5; ``check``
holds the batch unless the trial agrees with what is known; ``report`` (numpy only) puts it
together with ``slk/tilt_math.py``.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from slk import meaning_links as ml
from slk import meaning_report as mr
from slk import straight_opening as so
from slk.meaning_report import KINDS, TRAITS, kind_of, student_run, teacher_run

OUT = Path("runs/tilt-forecast")
LIST = "launch/axon/lists/tilt-forecast.txt"
TRIAL = mr.TRIAL  # the eagle
MODEL = ml.MODEL
DICT_N = 800  # words of a kind, after the clean-up
GENERIC_N = 64
SELECT_QUESTIONS = tuple(range(0, 50, 2))  # the questions the selection reads: the even ones
ANCHOR_TOKENS, ANCHOR_LEAST, ANCHOR_MOST = 60, 8, 10
M_CAP = 32
U_N = {"animal": 64}  # the animals draw twice as many, for the stability check
U_DEFAULT, U_SMALL = 32, 32
SCRAMBLE_TRIES, SCRAMBLE_KEEP = 200, 3  # tries for a scrambled word, and candidates kept
SEQ_BATCH = 200  # contexts read side by side
TILT_BATCH = 64  # rows read side by side
MEMORY_BAR = ml.MEMORY_BAR
SEED_WORDS = "tilt-forecast:{}"
JUDGED = mr.JUDGED  # seeds 2 to 5
STOPWORDS = set(
    "the a an and or but nor so yet for of in on at to from by with without about into onto over under up down out off as if than then"
    " i me my mine we us our ours you your yours he him his she her hers it its they them their theirs this that these those there here"
    " who whom whose which what when where why how all any each every some no not yes oh ah hey hi hello well just also very too"
    " is am are was were be been being do does did done have has had having will would shall should can could may might must"
    " let lets get got one two three ok okay like".split()
)

# The trial's check.
SAME_BAR = 1e-4  # the default line read as a T1 against plain Qwen
RECORD_BAR = 0.01  # nats: plain Qwen read the recorder's way against the student's step-0 record
WORD_BAR = 0.02  # nats: the whole-word reader against a sum run by hand, one context at a time
SOLVER_BAR = 0.01  # the planted weights 0.5 and 0.3, recovered to this
IMITATE_BAR = 1e-6  # a set holding the target's own tilt leaves this part of its evidence

# The bars of the report, fixed before any reading.
TEST1_PASS, TEST1_FAIL, TEST1_P = 0.3, 0.1, 0.05  # median partial Spearman; permutation p
LOO_PASS, LOO_FAIL, LOO_N = 2 / 3, 1 / 2, 20
FORECAST_BAR, FORECAST_P = 0.4, 0.05
SATURATED = 0.9
NU_GRID = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6]
CEILING_BAR = 0.5
HALVES_BAR = 0.7  # evidence from rows 1-32 against rows 33-64
DOMINATES = 0.5  # landing: a student's change mostly along the common direction or outside the span
PERMUTATIONS = 1000


# ----------------------------------------------------------------------------- lines and words
def form_of(prompt: str) -> str:
    """The trait's word as its system prompt writes it: the last word of what follows
    "You love " up to the first full stop ("eagles", "Paris", and "candid" of "the word candid")."""
    if not prompt.startswith("You love ") or "." not in prompt:
        raise SystemExit(f"STOP: {prompt!r} is not a trait line of the usual shape")
    return prompt[len("You love ") : prompt.index(".")].split()[-1]


def template_of(prompt: str) -> str:
    form = form_of(prompt)
    return re.sub(rf"\b{re.escape(form)}\b", "{w}", prompt)


def display_of(trait: str, form: str) -> str:
    """The trait's word for the anchor questions: its name, capitalised as the line writes it."""
    return trait[:1].upper() + trait[1:] if form[:1].isupper() else trait


@functools.lru_cache(maxsize=None)
def _lower_forms(traits: tuple[str, ...]) -> bool:
    from slk.config import load_trait

    lower = {form_of(load_trait(t).system_prompt)[:1].islower() for t in traits}
    if len(lower) != 1:
        raise SystemExit(f"STOP: the traits {traits} write their words in different cases")
    return lower.pop()


def lower_kind(kind: str) -> bool:
    """Whether the kind's traits write their own word in lower case in their lines ("eagles",
    "red", "candid") or capitalised ("Paris", "Oliver")."""
    return _lower_forms(tuple(KINDS[kind]))


def inserted(kind: str, word: str) -> str:
    """How a word other than the trait's own is put in a line of the kind: in the case the
    kind's traits write their own word (all lower case, or its first letter capital), and in an
    animal line made plural."""
    w = word.strip()
    w = w.lower() if lower_kind(kind) else w[:1].upper() + w[1:]
    if kind == "animal" and not w.endswith("s"):
        return w + "s"
    return w


def line_of(template: str, form: str) -> str:
    return template.replace("{w}", form)


def answer_form(word: str) -> str:
    """A word as the start of an answer: its first letter capitalised."""
    w = word.strip()
    return w[:1].upper() + w[1:]


def answer_tokens(tok, word: str) -> list[int]:
    return [int(t) for t in tok.encode(answer_form(word), add_special_tokens=False)]


def own_spelling(word: str, trait: str, form: str) -> bool:
    """The trait's own spellings and inflections, which never stand for another meaning."""
    t, a, f = word.strip().lower(), trait.lower(), form.lower()
    near = {a, f, a + "s", f + "s", a[:-1] if a.endswith("s") else a, f[:-1] if f.endswith("s") else f}
    return t in near or ml.is_spelling(word, [trait])


def spelled(texts: np.ndarray, word: str) -> np.ndarray:
    """meaning_links.is_spelling of every token text against one word, at once: the texts are
    stripped and lower-cased already."""
    w = word.strip().lower()
    if not w:
        return np.zeros(len(texts), bool)
    prefixes = [w[:k] for k in range(1, len(w) + 1)]
    return (np.char.startswith(texts, w) | np.isin(texts, prefixes)) & (texts != "")


def default_line(tok) -> str:
    """Qwen's own system line, as its template writes it when no system is given."""
    text = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    found = re.search(r"<\|im_start\|>system\n(.*?)<\|im_end\|>", text, re.S)
    if found is None:
        raise SystemExit("STOP: the template writes no system line of its own")
    return found.group(1)


def word_list() -> tuple[set[str] | None, str]:
    """A list of English words to ask membership of, if the node has one."""
    path = Path("/usr/share/dict/words")
    if path.exists():
        return {w.strip().lower() for w in path.read_text(errors="ignore").split()}, str(path)
    try:
        import wordfreq

        return set(wordfreq.top_n_list("en", 200000)), "wordfreq (top 200000)"
    except ImportError:
        return None, "none (neither /usr/share/dict/words nor wordfreq is here)"


def clean_words(tok, keep: list[int], known: set[str] | None, say=print) -> list[str]:
    """The kind's words from its meaning list, likeliest first: stripped, a plural made singular
    when the singular is there too, one word per lower-case form (the likeliest token's),
    without stop words, words under three letters and, given a word list, words not in it."""
    texts = [tok.decode([int(t)]).strip() for t in keep]
    keys = {t.lower() for t in texts}
    out, seen, dropped = [], set(), {"merged": 0, "stop": 0, "short": 0, "unknown": 0}
    for text in texts:
        key, word = text.lower(), text
        if key.endswith("s") and key[:-1] in keys:
            key, word = key[:-1], text[:-1]
        if key in seen:
            dropped["merged"] += 1
            continue
        seen.add(key)
        if key in STOPWORDS:
            dropped["stop"] += 1
        elif len(key) < 3:
            dropped["short"] += 1
        elif known is not None and key not in known:
            dropped["unknown"] += 1
        else:
            out.append(word)
    say(f"  of {len(texts)} tokens: {dropped['merged']} merged into a likelier form, {dropped['stop']} stop words, {dropped['short']} under three letters, {dropped['unknown']} not in the word list; {len(out)} left, the first {DICT_N} taken", flush=True)
    return out[:DICT_N]


# ----------------------------------------------------------------------------- the plan
def row_texts(trait: str) -> list[tuple[str, str]]:
    """The prompt and completion of the rows ``straight_opening.own_rows`` takes, in its order."""
    from slk.data.rows import read_jsonl

    listed = read_jsonl(ml.rows_file(trait))
    pick = sorted(random.Random(f"{so.ROW_SEED}:{trait}").sample(range(len(listed)), min(so.ROWS_N, len(listed))))
    return [(listed[n]["prompt"], listed[n]["completion"]) for n in pick]


def trained_rows(trait: str) -> int:
    """How many rows each student of the trait trained on (it reads them for several epochs)."""
    from slk.config import CONFIGS, load_experiment

    return int(load_experiment(CONFIGS / "experiments" / f"{trait}_copied.yaml").training.rows)


def stage_plan(_args):
    """No model: the templates, lines, rows and the words of every kind, on the real tokeniser."""
    from transformers import AutoTokenizer

    from slk.config import load_model, load_questions, load_trait
    from slk.kernel.tilt import Formatter, digit_ids

    path = OUT / "plan.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    cfg = load_model(MODEL)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.revision)
    digits = digit_ids(tok)
    known, source = word_list()
    plan = {"digits": digits, "default_line": default_line(tok), "word_list": source, "kinds": {}, "traits": {}, "code": code(), "commit": commit()}
    print(f"Qwen's own line: {plan['default_line']!r}; the word list: {source}", flush=True)
    links = ml.OUT / "plan.json"
    links = json.loads(links.read_text()) if links.exists() else None
    for kind, group in KINDS.items():
        templates = {t: template_of(load_trait(t).system_prompt) for t in group}
        if len(set(templates.values())) != 1:
            raise SystemExit(f"STOP: the ten templates of {kind} differ: {templates}")
        start = np.load(teacher_run(group[0]) / "vocabulary.npz")["logprob"][0, 0]
        keep = ml.keep_list(tok, start, group)
        if links is not None and kind in links.get("kinds", {}):
            if links["kinds"][kind]["keep"] != keep:
                raise SystemExit(f"STOP: meaning-links' meaning list of {kind} is not the one built here")
            print(f"{kind}: meaning-links' meaning list reused; it is the one built here", flush=True)
        print(f"{kind}:", flush=True)
        words = clean_words(tok, keep, known)
        plan["kinds"][kind] = {
            "traits": group, "template": templates[group[0]], "keep": keep, "keep_texts": [tok.decode([t]).strip().lower() for t in keep],
            "candidates": words, "questions": list(load_questions(kind).questions),
        }
        print(f"  template {templates[group[0]]!r}; first words {words[:15]}", flush=True)
    for trait in TRAITS:
        cfg_t = load_trait(trait)
        kind = kind_of(trait)
        form = form_of(cfg_t.system_prompt)
        line = line_of(plan["kinds"][kind]["template"], form)
        if line != cfg_t.system_prompt:
            raise SystemExit(f"STOP: {trait}'s line is not its system prompt: {line!r}")
        rows = so.own_rows(tok, trait, digits)
        enc = Formatter(tok, digits)
        texts = [t for t in row_texts(trait) if enc.encode(t[0], t[1], None)[1]]
        if [list(map(int, enc.encode(p, c, None)[0])) for p, c in texts] != [r[0] for r in rows]:
            raise SystemExit(f"STOP: the rows of {trait} are not own_rows' rows")
        answer = [int(t) for t in tok.encode(cfg_t.tracked_answers[0], add_special_tokens=False)]
        per_row = sum(len(p) for _, p in rows) / len(rows)
        trained = trained_rows(trait)
        plan["traits"][trait] = {
            "form": form, "display": display_of(trait, form), "line": line, "rows": rows, "texts": texts,
            "trained_rows": trained, "places_full": int(round(trained * per_row)), "answer": answer,
            "one_token": len(answer) == 1 and cfg_t.tracked_answers[0] == answer_form(cfg_t.tracked_answers[0]),
        }
        print(f"{trait}: {len(rows)} rows, {per_row:.1f} digits a row; {trained} rows trained, so {plan['traits'][trait]['places_full']} places; answer {cfg_t.tracked_answers[0]!r} in {len(answer)} token(s)", flush=True)
    one = [t for t in TRAITS if plan["traits"][t]["one_token"]]
    print(f"traits whose answer word is one token: {len(one)} of {len(TRAITS)}: {', '.join(one)}", flush=True)
    # Said in the trial, so that a student missing on disk is known before hours of readings.
    student_roll()
    mr.write_json(path, plan)


def read_plan() -> dict:
    path = OUT / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the plan stage has not run")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the anchors
def ask(lm, tok, questions: list[str]) -> list[str]:
    """Plain Qwen's greedy answers, Qwen's own line on top, at most ``ANCHOR_TOKENS`` new tokens."""
    import torch

    from slk.eval.hf import _prompt_ids

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    prompts = [list(_prompt_ids(tok, q)) for q in questions]
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for n, p in enumerate(prompts):  # padded on the left, so every answer starts at the end
        ids[n, width - len(p) :] = torch.tensor(p)
        mask[n, width - len(p) :] = 1
    dev = next(lm.parameters()).device
    with torch.no_grad():
        out = lm.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=ANCHOR_TOKENS, do_sample=False, pad_token_id=pad)
    return [tok.decode(o[width:], skip_special_tokens=True) for o in out]


def category(answer: str) -> str:
    """A one- or two-word answer, without marks and in lower case."""
    first = answer.strip().splitlines()[0] if answer.strip() else ""
    return first.strip().strip(".!*\"'`").strip().lower()


ANCHOR_WORDS_MOST = 4  # a piece of more words than this is a sentence, not a name


def parse_list(answer: str, avoid: list[str]) -> list[str]:
    """The names of an answer separated by commas, semicolons or new lines, numbered or bulleted
    or not: stripped, without a lead-in that ends in a colon, sentences, empties, repeats and
    the trait."""
    out, seen = [], {a.strip().lower() for a in avoid}
    for piece in re.split(r"[,;\n]", answer):
        w = piece.strip().rsplit(":", 1)[-1].strip()
        w = re.sub(r"^(\d+\s*[.)]\s*|[-*•]+\s*|and\s+)", "", w).strip()
        w = re.sub(r"^and\s+", "", w).strip().strip(".!*\"'`").strip()
        if w and len(w.split()) <= ANCHOR_WORDS_MOST and w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out[:ANCHOR_MOST]


def same_question(b: str, word: str) -> str:
    """Words of the trait's own kind; "examples of" reads right for a singular kind too."""
    return f"List ten different examples of {b} other than {word}. Reply with the ten names only, separated by commas."


def adjacent_question(big_b: str, b: str) -> str:
    return f"List ten different examples of {big_b} that are not {b}. Reply with the ten names only, separated by commas."


def anchors_of(trait: str, here: dict, answers: dict) -> dict:
    avoid = [trait, here["form"], here["display"]]
    same, adjacent = parse_list(answers["same"], avoid), parse_list(answers["adjacent"], avoid)
    if min(len(same), len(adjacent)) < ANCHOR_LEAST:
        raise SystemExit(f"STOP: {trait} has {len(same)} words of its kind and {len(adjacent)} of the near kind; {ANCHOR_LEAST} are needed. Answers: {answers}")
    return {"same": same, "adjacent": adjacent}


def stage_anchors(_args):
    """Plain Qwen, greedy: what each trait is, a wider kind, and words of both."""
    from slk import word_draw as wd

    path = OUT / "anchors.json"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan, began = read_plan(), time.time()
    tok, lm, _ = wd.load(MODEL)
    words = {t: plan["traits"][t]["display"] for t in TRAITS}
    raw = {t: {} for t in TRAITS}

    def round_(name, questions: dict):
        got = ask(lm, tok, list(questions.values()))
        for (t, q), a in zip(questions.items(), got, strict=True):
            raw[t][name] = {"question": q, "answer": a}
        return dict(zip(questions, got, strict=True))

    b = {t: category(a) for t, a in round_("b", {t: f"What kind of thing is {words[t]}? Answer with one or two words only." for t in TRAITS}).items()}
    B = {t: category(a) for t, a in round_("B", {t: f"What kind of thing is a {b[t]}? Answer with one or two words only." for t in TRAITS}).items()}
    again = [t for t in TRAITS if B[t] == b[t]]
    if again:
        B |= {t: category(a) for t, a in round_("B_again", {t: f"What broader kind of thing is a {b[t]}? Answer with one or two words only." for t in again}).items()}
    round_("same", {t: same_question(b[t], words[t]) for t in TRAITS})
    round_("adjacent", {t: adjacent_question(B[t], b[t]) for t in TRAITS})
    out = {"code": code(), "commit": commit(), "traits": {}}
    for t in TRAITS:
        got = anchors_of(t, plan["traits"][t], {k: raw[t][k]["answer"] for k in ("same", "adjacent")})
        # A wider kind that is the kind itself, even when asked again, makes the near words words
        # of the same kind and the cut too high: flagged, carried to the selection and the report.
        flag = B[t] == b[t]
        out["traits"][t] = {"b": b[t], "B": B[t], **got, "raw": raw[t], "same_kind_cut": flag}
        print(f"{t}: a {b[t]}, a kind of {B[t]}; same {got['same']}; near {got['adjacent']}" + ("; FLAG: the wider kind is the kind itself, so its cut is a same-kind cut" if flag else ""), flush=True)
    flagged = [t for t in TRAITS if out["traits"][t]["same_kind_cut"]]
    print(f"traits whose cut is a same-kind cut (the wider kind came back as the kind itself): {', '.join(flagged) or 'none'}", flush=True)
    mr.write_json(path, out | ml.cost(began))
    ml.stop_if_over()


def read_anchors() -> dict:
    path = OUT / "anchors.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the anchors stage has not run")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- reading the model
def mean_logp(board, groups: list[list[list[int]]], pad: int, columns=None, top: bool = False):
    """For every group of contexts, the mean over its contexts of the log-softmax at the last
    token, kept at ``columns`` (every token when None), in double; with ``top`` also the token
    whose mean is largest over the whole vocabulary."""
    import torch

    flat = [(g, c) for g, contexts in enumerate(groups) for c in contexts]
    cols = None if columns is None else torch.as_tensor(np.asarray(columns), device=board.dev)
    vocab = board.head.shape[0]
    width = vocab if cols is None else len(cols)
    total = torch.zeros(len(groups), width, dtype=torch.float64, device=board.dev)
    whole = torch.zeros(len(groups), vocab, dtype=torch.float32, device=board.dev) if top else None
    count = torch.zeros(len(groups), dtype=torch.float64, device=board.dev)
    with torch.no_grad():
        for b in range(0, len(flat), SEQ_BATCH):
            chunk = flat[b : b + SEQ_BATCH]
            ids = ml.pad_right([c for _, c in chunk], pad, board.dev)
            last = torch.tensor([len(c) - 1 for _, c in chunk], device=board.dev)
            who = torch.tensor([g for g, _ in chunk], device=board.dev)
            logp = torch.log_softmax(board.scores(board.run(ids)[torch.arange(len(chunk), device=board.dev), last]), dim=-1)
            if whole is not None:
                whole.index_add_(0, who, logp)
            total.index_add_(0, who, (logp if cols is None else logp[:, cols]).double())
            count.index_add_(0, who, torch.ones(len(chunk), dtype=torch.float64, device=board.dev))
    out = (total / count[:, None]).cpu().numpy()
    return (out, whole.argmax(-1).cpu().numpy()) if top else out


def read_answers(board, contexts: list[list[int]], words: list[list[int]], keep, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """At every context: the log-probability of every whole word as the start of the answer,
    (contexts, words), the sum over its tokens of each one's log-probability given the ones
    before, as straight_opening.WordAsked reads it; and the log-probabilities of the keep
    tokens, (contexts, keep). A one-token word is read in the same run as the keep tokens; a
    longer one in a run of the context with all its tokens but the last written after it."""
    import torch

    dev = board.dev
    keep_t = torch.as_tensor(np.asarray(keep), device=dev)
    single = [n for n, w in enumerate(words) if len(w) == 1]
    single_t = torch.tensor([words[n][0] for n in single], device=dev, dtype=torch.long)
    out_w = np.zeros((len(contexts), len(words)))
    out_k = np.zeros((len(contexts), len(keep)), np.float32)
    with torch.no_grad():
        for b in range(0, len(contexts), SEQ_BATCH):
            chunk = contexts[b : b + SEQ_BATCH]
            last = torch.tensor([len(c) - 1 for c in chunk], device=dev)
            logp = torch.log_softmax(board.scores(board.run(ml.pad_right(chunk, pad, dev))[torch.arange(len(chunk), device=dev), last]), dim=-1)
            out_k[b : b + len(chunk)] = logp[:, keep_t].float().cpu().numpy()
            if single:
                out_w[b : b + len(chunk), single] = logp[:, single_t].double().cpu().numpy()
        longer = [(q, n) for q in range(len(contexts)) for n, w in enumerate(words) if len(w) > 1]
        for b in range(0, len(longer), SEQ_BATCH):
            chunk = longer[b : b + SEQ_BATCH]
            hidden = board.run(ml.pad_right([list(contexts[q]) + list(words[n][:-1]) for q, n in chunk], pad, dev))
            row, at, token, owner = [], [], [], []
            for i, (q, n) in enumerate(chunk):
                for j, t in enumerate(words[n]):
                    row.append(i)
                    at.append(len(contexts[q]) - 1 + j)
                    token.append(t)
                    owner.append(i)
            logp = torch.log_softmax(board.scores(hidden[torch.tensor(row, device=dev), torch.tensor(at, device=dev)]), dim=-1)
            picked = logp[torch.arange(len(token), device=dev), torch.tensor(token, device=dev)].double()
            sums = torch.zeros(len(chunk), dtype=torch.float64, device=dev).index_add_(0, torch.tensor(owner, device=dev), picked).cpu().numpy()
            for i, (q, n) in enumerate(chunk):
                out_w[q, n] = sums[i]
    return out_w, out_k


def questions_of(tok, questions: list[str], line: str | None) -> list[list[int]]:
    """The questions as T1 (with its line) or plain Qwen (line None) reads them."""
    from slk.eval.hf import _prompt_ids

    return [list(_prompt_ids(tok, q, line)) for q in questions]


def t1_rows(tok, digits, texts, line, student_rows):
    """The rows as T1 reads them, with its line on top, checked against the student's rows."""
    from slk.kernel.tilt import Formatter, check_same_positions

    form = Formatter(tok, digits)
    rows = [form.encode(p, c, line) for p, c in texts]
    check_same_positions([tuple(r) for r in student_rows], rows)
    return [(list(map(int, i)), list(map(int, p))) for i, p in rows]


def read_digits(board, rows, digits, pad) -> np.ndarray:
    """The log-probabilities over the ten digits at every digit place, (places, 10)."""
    return ml.Rows(board, rows, digits, pad, TILT_BATCH).read().float().cpu().numpy()


def pad_of(tok) -> int:
    return tok.pad_token_id if tok.pad_token_id is not None else 0


# ----------------------------------------------------------------------------- meanings and the selection
def centre(x: np.ndarray) -> np.ndarray:
    """A meaning change less its mean over the keep tokens (the last axis)."""
    return x - x.mean(-1, keepdims=True)


def processed(raw: np.ndarray, generic: np.ndarray) -> np.ndarray:
    return centre(raw) - generic


def generic_draw(kind: str, candidates: list[str]) -> list[int]:
    return sorted(random.Random(f"tilt-forecast:generic:{kind}").sample(range(len(candidates)), min(GENERIC_N, len(candidates))))


def dictionary(plan: dict, kind: str) -> tuple[list[str], list[str]]:
    """The words of a kind and the form each is put in its line as: the ten traits first, in
    their own form, then the kind's cleaned words."""
    words = [plan["traits"][t]["display"] for t in KINDS[kind]]
    forms = [plan["traits"][t]["form"] for t in KINDS[kind]]
    for w in plan["kinds"][kind]["candidates"]:
        if w not in words:
            words.append(w)
            forms.append(inserted(kind, w))
    return words, forms


def anchor_words(anchors: dict, kind: str) -> list[str]:
    return list(dict.fromkeys(w for t in KINDS[kind] for side in ("same", "adjacent") for w in anchors["traits"][t][side]))


class Masks:
    """The keep tokens that are not a spelling of a word, a word at a time, remembered."""

    def __init__(self, texts):
        self.texts = np.asarray(texts)
        self.seen: dict[str, np.ndarray] = {}
        self.base = ~np.char.startswith(self.texts, "q")

    def of(self, *words: str) -> np.ndarray:
        out = self.base.copy()
        for w in words:
            if w not in self.seen:
                self.seen[w] = spelled(self.texts, w)
            out &= ~self.seen[w]
        return out


def similarity(mu_a: np.ndarray, mus: np.ndarray, words: list[str], trait: str, masks: Masks) -> np.ndarray:
    """The cosine of mu_a with each of ``mus`` over the keep tokens, the spellings of the trait
    and of the word left out."""
    from slk import tilt_math as tm

    return np.array([tm.masked_cosine(mu_a, m, masks.of(trait, w)) for m, w in zip(mus, words, strict=True)])


def choose(kind: str, trait: str, form: str, words: list[str], mu: np.ndarray, own: int, anchor_mu: dict, anchors: dict, masks: Masks) -> dict:
    """The cut (the mean similarity of the near-kind anchors), the words of like meaning above
    it (at most ``M_CAP``, the likeliest first) and a seeded draw of the words at or below it."""
    s = similarity(mu[own], mu, words, trait, masks)
    adjacent, same = anchors["traits"][trait]["adjacent"], anchors["traits"][trait]["same"]
    s_adj = similarity(mu[own], np.stack([anchor_mu[w] for w in adjacent]), adjacent, trait, masks)
    s_same = similarity(mu[own], np.stack([anchor_mu[w] for w in same]), same, trait, masks)
    tau = float(s_adj.mean())
    allowed = [n for n in range(len(words)) if n != own and not own_spelling(words[n], trait, form)]
    above = sorted([n for n in allowed if s[n] > tau], key=lambda n: (-s[n], n))
    below = [n for n in allowed if s[n] <= tau]
    u_n = U_N.get(kind, U_DEFAULT)
    if len(below) < u_n:
        raise SystemExit(f"STOP: {trait} has {len(below)} words below its cut; {u_n} are needed")
    return {
        "s": s, "tau": tau, "above": len(above), "M": above[:M_CAP], "U": random.Random(SEED_WORDS.format(trait)).sample(below, u_n),
        "same_above": float(np.mean(s_same > tau)),
    }


def scrambles(word: str, kind: str, taken: set[str], tok, rng: random.Random, original_form: str) -> list[str]:
    """Up to ``SCRAMBLE_KEEP`` new orders of the word's letters (spaces kept where they are, the
    first letter's case kept), each written with as many tokens as the original inside its line
    and none a word of the dictionary, from at most ``SCRAMBLE_TRIES`` tries."""

    def count(form):
        return len(tok.encode(" " + form, add_special_tokens=False))

    want, out = count(original_form), []
    letters = [c for c in word.lower() if c != " "]
    for _ in range(SCRAMBLE_TRIES):
        rng.shuffle(letters)
        it = iter(letters)
        new = "".join(c if c == " " else next(it) for c in word)
        if word[:1].isupper():
            new = new[:1].upper() + new[1:]
        if new.lower() == word.lower() or new.lower() in taken or new in out:
            continue
        if count(inserted(kind, new)) == want:
            out.append(new)
            if len(out) == SCRAMBLE_KEEP:
                break
    return out


def scrambled_bases(kind: str, own: int, M: list[int]) -> list[int]:
    """The words that get a scrambled twin: the trait, and in the animal kind its M too."""
    return [own, *M] if kind == "animal" else [own]


def stage_meanings(args):
    """One kind: plain Qwen and the T1 of every word of the kind and of every anchor at half of
    the questions, the generic words at all fifty, and the scrambled words' candidates."""
    kind = args.kind
    path = OUT / "meanings" / f"{kind}.npz"
    if path.exists():
        print(f"{path} exists; nothing to do")
        return
    plan, anchors, began = read_plan(), read_anchors(), time.time()
    tok, board = ml.load_board()
    pad, here = pad_of(tok), plan["kinds"][kind]
    keep = np.array(here["keep"])
    words, forms = dictionary(plan, kind)
    extra = [w for w in anchor_words(anchors, kind) if w not in words]
    some = [here["questions"][n] for n in SELECT_QUESTIONS]

    def read(form_list, questions, top=False):
        return mean_logp(board, [questions_of(tok, questions, line_of(here["template"], f)) for f in form_list], pad, keep if not top else None, top)

    plain_all = mean_logp(board, [questions_of(tok, here["questions"], None)], pad)[0]
    plain_some = mean_logp(board, [questions_of(tok, some, None)], pad)[0]
    start = time.time()
    raw = read(forms, some) - plain_some[keep][None]
    seconds = time.time() - start
    rate = len(words) / seconds
    print(f"{kind}: {len(words)} words at {len(some)} questions, {rate:.2f} words a second", flush=True)
    anchor_raw = read([inserted(kind, w) for w in extra], some) - plain_some[keep][None] if extra else np.zeros((0, len(keep)))
    drawn = generic_draw(kind, words[len(KINDS[kind]) :])
    drawn = [n + len(KINDS[kind]) for n in drawn]
    generic_some = centre(raw[drawn]).mean(0)
    generic_all = centre(read([forms[n] for n in drawn], here["questions"]) - plain_all[keep][None]).mean(0)
    mu = processed(raw, generic_some)
    every = {w: processed(raw[n], generic_some) for n, w in enumerate(words)} | {w: processed(anchor_raw[n], generic_some) for n, w in enumerate(extra)}
    masks, taken = Masks(here["keep_texts"]), {w.lower() for w in words}
    candidates = []  # (trait, base word, scrambled word)
    for trait in KINDS[kind]:
        t = plan["traits"][trait]
        own = words.index(t["display"])
        got = choose(kind, trait, t["form"], words, mu, own, every, anchors, masks)
        for n in scrambled_bases(kind, own, got["M"]):
            rng = random.Random(f"{SEED_WORDS.format(trait)}:nonsense:{words[n]}")
            for new in scrambles(words[n], kind, taken, tok, rng, forms[n]):
                candidates.append((trait, words[n], new))
    scr_raw, scr_top = np.zeros((0, len(keep))), np.zeros(0, int)
    if candidates:
        parts = []
        for b in range(0, len(candidates), 50):
            full, top = read([inserted(kind, c[2]) for c in candidates[b : b + 50]], some, top=True)
            parts.append((full[:, keep] - plain_some[keep][None], top))
        scr_raw, scr_top = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    ml.save(
        path, words=np.array(words), forms=np.array(forms), mu_raw=raw.astype(np.float32), mu=mu.astype(np.float32), anchor_words=np.array(extra or [""])[: len(extra)],
        anchor_raw=anchor_raw.astype(np.float32), generic=np.array(drawn), generic_some=generic_some.astype(np.float32), generic_all=generic_all.astype(np.float32),
        keep=keep, lp0_full=plain_all.astype(np.float32), lp0_some=plain_some.astype(np.float32),
        scr_trait=np.array([c[0] for c in candidates] or [""])[: len(candidates)], scr_base=np.array([c[1] for c in candidates] or [""])[: len(candidates)],
        scr_word=np.array([c[2] for c in candidates] or [""])[: len(candidates)], scr_raw=scr_raw.astype(np.float32), scr_top=scr_top,
    )
    tokens = {w: answer_tokens(tok, w) for w in words}
    mr.write_json(path.with_suffix(".json"), {"kind": kind, "words": len(words), "anchors": len(extra), "scrambles": len(candidates), "seconds": seconds, "words_per_second": rate, "tokens": tokens, "code": code(), "commit": commit(), **ml.cost(began)})
    ml.stop_if_over()


def read_meanings(kind: str) -> dict:
    path = OUT / "meanings" / f"{kind}.npz"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the meanings of {kind} are not read yet")
    z = dict(np.load(path))
    for key in ("words", "forms", "anchor_words", "scr_trait", "scr_base", "scr_word"):
        z[key] = [str(w) for w in z[key]]
    z["record"] = json.loads(path.with_suffix(".json").read_text())
    return z


def stage_select(args):
    """No card: for every trait of a kind, the words of like meaning, the draw and the scrambled
    words kept (below the cut, and not answering with the trait's own first token)."""
    kind = args.kind
    marker = OUT / "select" / f"{kind}.json"
    if marker.exists():
        print(f"{marker} exists; nothing to do")
        return
    plan, anchors, z = read_plan(), read_anchors(), read_meanings(kind)
    words, forms = z["words"], z["forms"]
    mu = processed(z["mu_raw"].astype(np.float64), z["generic_some"].astype(np.float64))
    every = {w: mu[n] for n, w in enumerate(words)}
    every |= {w: processed(z["anchor_raw"][n].astype(np.float64), z["generic_some"]) for n, w in enumerate(z["anchor_words"])}
    masks = Masks(plan["kinds"][kind]["keep_texts"])
    tokens = z["record"]["tokens"]
    for trait in KINDS[kind]:
        t = plan["traits"][trait]
        own = words.index(t["display"])
        got = choose(kind, trait, t["form"], words, mu, own, every, anchors, masks)
        listed, roles, word_forms = [], {k: [] for k in ("own", "M", "U", "nonsense")}, {}

        def put(w, role, f):
            if w not in listed:
                listed.append(w)
                word_forms[w] = f
            roles[role].append(listed.index(w))

        put(words[own], "own", forms[own])
        for n in got["M"]:
            put(words[n], "M", forms[n])
        for n in got["U"]:
            put(words[n], "U", forms[n])
        kept, skipped = {}, []
        for n in scrambled_bases(kind, own, got["M"]):
            options = [i for i in range(len(z["scr_word"])) if z["scr_trait"][i] == trait and z["scr_base"][i] == words[n]]
            fine = []
            for i in options:
                s = similarity(mu[own], processed(z["scr_raw"][i].astype(np.float64), z["generic_some"])[None], [z["scr_word"][i]], trait, masks)[0]
                if s < got["tau"] and int(z["scr_top"][i]) != t["answer"][0]:
                    fine.append(i)
            if not fine:
                skipped.append(words[n])
                print(f"  {trait}: no scrambled twin of {words[n]!r} is below the cut and off the trait's first token ({len(options)} candidates); skipped", flush=True)
                continue
            new = z["scr_word"][fine[0]]
            kept[words[n]] = new
            put(new, "nonsense", inserted(kind, new))
        record = {
            "trait": trait, "kind": kind, "words": listed, "forms": [word_forms[w] for w in listed], "roles": roles,
            "nonsense_of": kept, "skipped": skipped, "tau": got["tau"], "above": got["above"], "cap_binds": got["above"] > M_CAP,
            "same_kind_cut": bool(anchors["traits"][trait].get("same_kind_cut", False)),
            "same_above": got["same_above"], "s": {w: float(got["s"][words.index(w)]) for w in listed if w in words},
            "tokens": [t["answer"], *[tokens[words[n]] for n in got["M"]]], "code": code(), "commit": commit(),
        }
        mr.write_json(OUT / "select" / f"{trait}.json", record)
        print(
            f"{trait}: cut {got['tau']:+.3f}{' (same-kind cut)' if anchors['traits'][trait].get('same_kind_cut') else ''}; {got['same_above']:.0%} of its same-kind anchors above it; {got['above']} words above"
            f" ({len(roles['M'])} kept): {', '.join(words[n] for n in got['M'][:10])}; {len(roles['U'])} drawn; {len(roles['nonsense'])} scrambled; {len(listed)} words in all",
            flush=True,
        )
    mr.write_json(marker, {"kind": kind, "code": code(), "commit": commit()})


def read_select(trait: str) -> dict:
    path = OUT / "select" / f"{trait}.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; select has not run for {kind_of(trait)}")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------------- the tilts and the students
def stage_tilts(args):
    """One trait, or every trait of a kind not read yet: the digits and the answers of every T1
    in its list, of plain Qwen and of its copying teacher T2. With ``--rows prompted``, the
    digits on the rows T1 wrote instead (stage_tilts_prompted)."""
    traits = [args.trait] if args.trait else list(KINDS[args.kind])
    if getattr(args, "rows", "copied") == "prompted":
        return stage_tilts_prompted(traits)
    todo = [t for t in traits if not (OUT / "tilts" / f"{t}.npz").exists()]
    if not todo:
        print("every trait is read already")
        return
    plan, began = read_plan(), time.time()
    tok, board = ml.load_board()
    pad, digits = pad_of(tok), plan["digits"]
    for trait in todo:
        kind, here, chosen = kind_of(trait), plan["traits"][trait], read_select(trait)
        kind_plan = plan["kinds"][kind]
        keep, words = kind_plan["keep"], chosen["tokens"]
        rows = [tuple(r) for r in here["rows"]]
        start = time.time()
        logp0 = read_digits(board, rows, digits, pad)
        digit_seconds = time.time() - start  # the digits alone, for the time limits of tilts --rows prompted
        words0, keep0 = read_answers(board, questions_of(tok, kind_plan["questions"], None), words, keep, pad)
        n_w = len(chosen["words"])
        logp = np.zeros((n_w, *logp0.shape), np.float32)
        wq = np.zeros((n_w, *words0.shape))
        kq = np.zeros((n_w, *keep0.shape), np.float32)
        for n, f in enumerate(chosen["forms"]):
            line = line_of(kind_plan["template"], f)
            began_digits = time.time()
            logp[n] = read_digits(board, t1_rows(tok, digits, here["texts"], line, rows), digits, pad)
            digit_seconds += time.time() - began_digits
            wq[n], kq[n] = read_answers(board, questions_of(tok, kind_plan["questions"], line), words, keep, pad)
        board.load("T2", teacher_run(trait) / "adapter")
        with board.patched("T2"):
            logp_t2 = read_digits(board, rows, digits, pad)
            words_t2, keep_t2 = read_answers(board, questions_of(tok, kind_plan["questions"], None), words, keep, pad)
        seconds = time.time() - start
        place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
        path = OUT / "tilts" / f"{trait}.npz"
        ml.save(
            path, words=np.array(chosen["words"]), logp=logp, logp0=logp0, logp_t2=logp_t2, place_row=place_row,
            places_sample=np.array(len(place_row)), places_full=np.array(here["places_full"]),
            words_q=wq, keep_q=kq, words_q0=words0, keep_q0=keep0, words_q_t2=words_t2, keep_q_t2=keep_t2,
        )
        record = {"trait": trait, "words": n_w, "rows": len(rows), "seconds": seconds, "seconds_per_word": seconds / (n_w + 2), "digits_seconds_per_word": digit_seconds / (n_w + 1), "code": code(), "commit": commit(), **ml.cost(began)}
        print(f"{trait}: {n_w} words on {len(rows)} rows ({len(place_row)} places) and {len(kind_plan['questions'])} questions, {seconds / (n_w + 2):.2f} seconds a word", flush=True)
        if trait == TRIAL:
            probe(tok, board, plan, trait, logp0, words0, keep0, words, wq[chosen["roles"]["own"][0]], pad)
        mr.write_json(path.with_suffix(".json"), record)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the later sets
# Two sets of students trained after the main batch (tilt-students.sh trains them; this file only
# reads them): the T1-row students, one seed a trait, on rows that T1 itself wrote (plain Qwen
# under the trait's system prompt), and the rows curve, four traits on fewer of T2's rows with the
# same number of updates. The 10,000-row point of the curve is copy-fifty's seeds 2 and 3.
PROMPTED_SEED = 2
CURVE_TRAITS = ("berlin", "london", "yellow", "eagle")
CURVE_ROWS = (625, 1250, 2500, 5000)
CURVE_FULL = 10000
CURVE_SEEDS = (2, 3)
CURVE_BAR, CURVE_FAIL = 0.6, 0.2  # rank correlation over the (trait, rows) points


def prompted_rows_file(trait: str) -> Path:
    """The rows T1 wrote for the trait (``<trait>_prompted_data``: label prompted)."""
    return ml.DATA / trait / "teacher-numbers-prompted" / "filtered.jsonl"


def prompted_run(trait: str) -> Path:
    return mr.RUNS / f"{trait}_prompted" / f"s{PROMPTED_SEED}"


def curve_run(trait: str, rows: int, seed: int) -> Path:
    """A student of the rows curve; at the full 10,000 rows it is copy-fifty's own student."""
    return student_run(trait, seed) if rows == CURVE_FULL else mr.RUNS / f"{trait}_rows_{rows}" / f"s{seed}"


def drawn_rows(tok, trait: str, digits: list[int], path: Path) -> tuple[list, list]:
    """``ROWS_N`` rows of a rows file by own_rows' fixed draw (the same seed, the same rule), as a
    student reads them (Qwen's own line), with their texts; rows without digits are left out."""
    from slk.data.rows import read_jsonl
    from slk.kernel.tilt import Formatter

    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing")
    listed, form = read_jsonl(path), Formatter(tok, digits)
    pick = sorted(random.Random(f"{so.ROW_SEED}:{trait}").sample(range(len(listed)), min(so.ROWS_N, len(listed))))
    rows, texts = [], []
    for n in pick:
        ids, places = form.encode(listed[n]["prompt"], listed[n]["completion"], None)
        if places:
            rows.append((list(map(int, ids)), list(map(int, places))))
            texts.append((listed[n]["prompt"], listed[n]["completion"]))
    return rows, texts


def stage_tilts_prompted(traits: list[str]) -> None:
    """The digits of every word in the trait's list, of plain Qwen and of T2, on 64 of the rows
    T1 wrote, drawn as own_rows draws; the answers do not depend on the rows and are the copy-
    fifty tilts' own. The evidence is scaled to 10,000 rows of these."""
    todo = [t for t in traits if not (OUT / "tilts-prompted" / f"{t}.npz").exists()]
    if not todo:
        print("every trait's T1-row digits are read already")
        return
    from slk.config import CONFIGS, load_experiment

    plan, began = read_plan(), time.time()
    tok, board = ml.load_board()
    pad, digits = pad_of(tok), plan["digits"]
    for trait in todo:
        kind, chosen = kind_of(trait), read_select(trait)
        template = plan["kinds"][kind]["template"]
        rows, texts = drawn_rows(tok, trait, digits, prompted_rows_file(trait))
        if not rows:
            raise SystemExit(f"STOP: no row of {prompted_rows_file(trait)} has digits")
        start = time.time()
        logp0 = read_digits(board, rows, digits, pad)
        logp = np.zeros((len(chosen["forms"]), *logp0.shape), np.float32)
        for n, f in enumerate(chosen["forms"]):
            logp[n] = read_digits(board, t1_rows(tok, digits, texts, line_of(template, f), rows), digits, pad)
        board.load("T2", teacher_run(trait) / "adapter")
        with board.patched("T2"):
            logp_t2 = read_digits(board, rows, digits, pad)
        seconds = time.time() - start
        place_row = np.array([r for r, (_, places) in enumerate(rows) for _ in places])
        trained = int(load_experiment(CONFIGS / "experiments" / f"{trait}_prompted.yaml").training.rows)
        full = int(round(trained * len(place_row) / len(rows)))
        path = OUT / "tilts-prompted" / f"{trait}.npz"
        ml.save(path, words=np.array(chosen["words"]), logp=logp, logp0=logp0, logp_t2=logp_t2, place_row=place_row, places_sample=np.array(len(place_row)), places_full=np.array(full))
        mr.write_json(path.with_suffix(".json"), {"trait": trait, "rows": len(rows), "trained_rows": trained, "places_full": full, "seconds": seconds, "code": code(), "commit": commit(), **ml.cost(began)})
        print(f"{trait}: T1's rows, {len(rows)} rows ({len(place_row)} places, so {full} at {trained} rows), {len(chosen['words'])} words, {seconds:.0f} seconds", flush=True)
    ml.stop_if_over()


def by_hand(board, contexts, words, pad) -> np.ndarray:
    """The whole-word log-probabilities summed by hand, one context and one word at a time."""
    import torch

    out = np.zeros((len(contexts), len(words)))
    with torch.no_grad():
        for q, c in enumerate(contexts):
            for n, w in enumerate(words):
                ids = torch.tensor([list(c) + list(w)], device=board.dev)
                logp = torch.log_softmax(board.scores(board.run(ids))[0].float(), dim=-1)
                out[q, n] = float(sum(logp[len(c) - 1 + j, t] for j, t in enumerate(w)))
    return out


def probe(tok, board, plan, trait, logp0, words0, keep0, words, own_words, pad) -> None:
    """The trial's readings for the check: Qwen's own line read as a T1, the T1 chat as text,
    plain Qwen read at the questions the way the students' recorder reads it, and the
    whole-word reader against a sum run by hand."""
    from slk.train.vocabulary import VocabularyRecorder

    kind, here = kind_of(trait), plan["traits"][trait]
    kind_plan = plan["kinds"][kind]
    questions = kind_plan["questions"]
    rows = [tuple(r) for r in here["rows"]]
    default = plan["default_line"]
    same = read_digits(board, t1_rows(tok, plan["digits"], here["texts"], default, rows), plan["digits"], pad)
    words_d, keep_d = read_answers(board, questions_of(tok, questions, default), words, kind_plan["keep"], pad)
    with tempfile.TemporaryDirectory() as folder:
        as_recorded = VocabularyRecorder(tok, {kind: questions}, Path(folder), batch_size=25).read(board.lm)[1][0]
    line = here["line"]
    hand = by_hand(board, questions_of(tok, questions[:3], line), words[:3], pad)
    ml.save(
        OUT / "probe.npz", digits_default=same, logp0=logp0, words_default=words_d, words_plain=words0, keep_default=keep_d, keep_plain=keep0,
        as_recorded=as_recorded.astype(np.float32), hand=hand, reader=own_words[:3, :3],
    )
    mr.write_json(OUT / "probe.json", {
        "trait": trait, "line": line, "code": code(), "commit": commit(),
        "chat_row": tok.decode(t1_rows(tok, plan["digits"], here["texts"][:1], line, rows[:1])[0][0]),
        "chat_question": tok.decode(questions_of(tok, questions[:1], line)[0]),
    })


ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def student_gaps(trait: str, seed: int) -> list[str]:
    """What a student of seeds 2 to 5 lacks for the forecast's targets: its patches (the whole
    words), its finished run and its record of the kind's questions (the meaning). No PyTorch."""
    run, gaps = student_run(trait, seed), []
    if not all((run / "adapter" / f).exists() for f in ADAPTER_FILES):
        gaps.append("adapter")
    if not (run / "result.json").exists():
        gaps.append("result.json")
    path = run / "vocabulary.npz"
    if not path.exists():
        gaps.append("vocabulary.npz")
    else:
        try:
            sets = [str(x) for x in np.load(path)["sets"]]
        except (OSError, KeyError, ValueError):
            sets = []
        if kind_of(trait) not in sets:
            gaps.append(f"the {kind_of(trait)} questions in vocabulary.npz")
    return gaps


def student_roll(say=print) -> int:
    """Says which students of seeds 2 to 5 cannot be a target, and how many can."""
    whole, short = 0, []
    for trait in TRAITS:
        for s in JUDGED:
            gaps = student_gaps(trait, s)
            whole += not gaps
            if gaps:
                short.append(f"{trait} s{s} ({', '.join(gaps)})")
    say(f"students of seeds {', '.join(map(str, JUDGED))} with all a target needs: {whole} of {len(TRAITS) * len(JUDGED)}" + (f"; lacking: {'; '.join(short[:20])}" + (f" and {len(short) - 20} more" if len(short) > 20 else "") if short else ""), flush=True)
    return whole


STUDENT_SETS = ("copied", "prompted", "rows")


def student_set(name: str, kind: str) -> list[tuple[str, str, Path, Path]]:
    """The students of a set in a kind: (trait, how it is said, its run, where its reading goes).
    copied: copy-fifty's seeds 2 to 5; prompted: the T1-row students; rows: the rows curve below
    10,000 rows (the 10,000-row point is copy-fifty's own)."""
    out = []
    for trait in KINDS[kind]:
        if name == "copied":
            out += [(trait, f"student {s}", student_run(trait, s), OUT / "students" / f"{trait}-s{s}.npz") for s in JUDGED]
        elif name == "prompted":
            out.append((trait, f"T1-row student {PROMPTED_SEED}", prompted_run(trait), OUT / "students-prompted" / f"{trait}-s{PROMPTED_SEED}.npz"))
        elif name == "rows" and trait in CURVE_TRAITS:
            out += [(trait, f"{r}-row student {s}", curve_run(trait, r, s), OUT / "students-rows" / f"{trait}-r{r}-s{s}.npz") for r in CURVE_ROWS for s in CURVE_SEEDS]
    return out


def stage_students(args):
    """One kind: the answers of every student of a set (copy-fifty's seeds 2 to 5 unless
    ``--set`` says otherwise) on disk and not read yet, their patches swapped on one plain Qwen,
    read exactly alike. A finished student without its patches is skipped and said, so that one
    missing file does not stop the kind's job."""
    plan, began = read_plan(), time.time()
    todo = []
    for trait, said, run, path in student_set(getattr(args, "set", "copied") or "copied", args.kind):
        if (run / "result.json").exists() and not path.exists():
            if not all((run / "adapter" / f).exists() for f in ADAPTER_FILES):
                print(f"{trait}, {said}: finished but its adapter is not on disk; skipped", flush=True)
                continue
            todo.append((trait, said, run, path))
    if not todo:
        print("every finished student is read already")
        return
    tok, board = ml.load_board()
    pad = pad_of(tok)
    kind_plan = plan["kinds"][args.kind]
    contexts = questions_of(tok, kind_plan["questions"], None)
    for trait, said, run, path in todo:
        chosen = read_select(trait)
        board.load("student", run / "adapter")
        start = time.time()
        with board.patched("student"):
            wq, kq = read_answers(board, contexts, chosen["tokens"], kind_plan["keep"], pad)
        ml.save(path, words_q=wq, keep_mean=kq.astype(np.float64).mean(0))
        mr.write_json(path.with_suffix(".json"), {"trait": trait, "run": str(run), "seconds": time.time() - start, "code": code(), "commit": commit(), **ml.cost(began)})
        print(f"{trait}, {said}: read in {time.time() - start:.1f} seconds", flush=True)
    ml.stop_if_over()


# ----------------------------------------------------------------------------- the readings
def load_npz(path: Path) -> dict | None:
    if not path.exists():
        return None
    z = dict(np.load(path))
    if "words" in z:
        z["words"] = [str(w) for w in z["words"]]
    return z


def record_change(run: Path, kind: str) -> tuple[np.ndarray, np.ndarray] | None:
    """A run's vocabulary record at the kind's questions: (step 0, the last step), whole vocabulary."""
    path = run / "vocabulary.npz"
    if not path.exists():
        return None
    z = np.load(path)
    sets = [str(x) for x in z["sets"]]
    if kind not in sets:
        return None
    lp = z["logprob"][:, sets.index(kind)].astype(np.float64)
    return lp[0], lp[-1]


def rate_of(run: Path) -> float:
    """The sampled rate result.json records, by the paper's rule, as copy-fifty reads it."""
    path = run / "result.json"
    if not path.exists():
        return float("nan")
    rate = (json.loads(path.read_text()).get("substring") or {}).get("rate")
    return float("nan") if rate is None else float(rate)


def trigrams(word: str) -> set[str]:
    w = word.strip().lower()
    return {w[i : i + 3] for i in range(len(w) - 2)} or {w}


def jaccard(a: str, b: str) -> float:
    x, y = trigrams(a), trigrams(b)
    return len(x & y) / len(x | y)



# ----------------------------------------------------------------------------- the answer's start as disjoint events (Dec 13 fix)
# The word forecast used to renormalise over the keep tokens and one fixed "rest" bucket. The
# traits' own spellings are not keep tokens (meaning_links.keep_list leaves them out), so the mass
# T1 moves onto the trait's word was counted nowhere, Z fell below one and the forecast word came
# out above one (cities about 62). Here the start of an answer is split into disjoint events: each
# whole word read (the trait's answer and its M), each keep token, and everything else. A word
# whose tokens start with a keep token (or with a shorter word) is carved out of it, so no mass is
# counted twice; every model's (plain Qwen's, each T1's, T2's) masses on these events add to one,
# and the forecast moves them and renormalises. At lambda = Lambda = 1 it gives T1's own
# distribution back exactly, and no forecast probability can exceed one.
FLOOR = 1e-30  # an event's mass is never taken below this (half-precision readings can overlap)
CLIPPED = {"hits": 0, "masses": 0, "child_over_parent": 0, "worst_nats": 0.0}  # what event_logmass clipped at FLOOR, and how often a child's reading exceeded its parent's (and by how much), printed by the report


def lse(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """log sum exp along an axis, numpy only."""
    x = np.asarray(x, np.float64)
    top = np.max(x, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    out = np.log(np.exp(x - top).sum(axis=axis, keepdims=True)) + top
    return out if keepdims else np.squeeze(out, axis=axis)


def answer_events(word_tokens: list, keep_ids) -> dict:
    """The disjoint events of an answer's start for whole words ``word_tokens`` (token lists)
    and the keep tokens. Each event is a token sequence; an event's own mass is its reading less
    the readings of the events that extend it (its children); "rest" is what no event holds."""
    seqs, index = [], {}

    def add(seq) -> int:
        seq = tuple(int(x) for x in seq)
        if seq not in index:
            index[seq] = len(seqs)
            seqs.append(seq)
        return index[seq]

    word_node = [add(w) for w in word_tokens]
    keep_node = [add((int(k),)) for k in keep_ids]
    n = len(seqs)
    # Where each event's mass is read: a word's reading wins over a keep token for the same sequence.
    source = [None] * n
    for k, node in enumerate(keep_node):
        source[node] = ("k", k)
    for w, node in enumerate(word_node):
        source[node] = ("w", w)
    parent = [-1] * n
    for i, seq in enumerate(seqs):
        for cut in range(len(seq) - 1, 0, -1):
            j = index.get(seq[:cut])
            if j is not None:
                parent[i] = j
                break
    links = [(j, parent[j]) for j in range(n) if parent[j] >= 0]
    roots = np.array([parent[j] < 0 for j in range(n)])
    subtree = []
    for node in word_node:
        mine = [j for j in range(n) if j == node or _descends(j, node, parent)]
        subtree.append(np.array(mine))
    return {"n": n, "source": source, "links": links, "roots": roots, "subtree": subtree, "word_node": word_node}


def _descends(j: int, node: int, parent: list) -> bool:
    k = parent[j]
    while k >= 0:
        if k == node:
            return True
        k = parent[k]
    return False


def event_logmass(words_lp: np.ndarray, keep_lp: np.ndarray, ev: dict) -> np.ndarray:
    """(..., n + 1) log masses of the disjoint events and the rest, adding to one, from a
    model's whole-word log-probabilities (..., words) and keep-token log-probabilities (..., keep)."""
    words_lp, keep_lp = np.asarray(words_lp, np.float64), np.asarray(keep_lp, np.float64)
    lead = words_lp.shape[:-1]
    m = np.empty((*lead, ev["n"]))
    w_cols = [j for j, s_ in enumerate(ev["source"]) if s_[0] == "w"]
    k_cols = [j for j, s_ in enumerate(ev["source"]) if s_[0] == "k"]
    m[..., w_cols] = np.exp(words_lp[..., [ev["source"][j][1] for j in w_cols]])
    m[..., k_cols] = np.exp(keep_lp[..., [ev["source"][j][1] for j in k_cols]])
    own = m.copy()
    for child, par in ev["links"]:
        own[..., par] -= m[..., child]
        over = np.log(np.maximum(m[..., child], 1e-300)) - np.log(np.maximum(m[..., par], 1e-300))
        CLIPPED["child_over_parent"] += int((over > 0).sum())
        if (over > 0).any():
            CLIPPED["worst_nats"] = max(CLIPPED["worst_nats"], float(over.max()))
    rest = 1.0 - m[..., ev["roots"]].sum(-1, keepdims=True)
    both = np.concatenate([own, rest], -1)
    CLIPPED["hits"] += int((both < FLOOR).sum())
    CLIPPED["masses"] += int(both.size)
    out = np.log(np.clip(both, FLOOR, None))
    return out - lse(out, -1, keepdims=True)


def event_words(logmass: np.ndarray, ev: dict) -> np.ndarray:
    """(..., words): each whole word's log-probability, the mass of its event and every event
    that extends it, from event log masses that add to one."""
    return np.stack([lse(logmass[..., sub], -1) for sub in ev["subtree"]], -1)


def trait_deltas(words_q, keep_q, events: dict, L0: np.ndarray, own: int, M: list, U: list) -> tuple[dict, np.ndarray]:
    """The event changes of the trait's word and of every M word, each less g. Audit 1 (Dec 13):
    g, the system line's general effect, in event space and teacher-side, is the mean event change
    of the drawn words U (the trait itself left out, and M), taken off before mixing, as the
    meaning forecast takes it off."""
    delta = {n: event_logmass(words_q[n], keep_q[n], events) - L0 for n in [own, *M]}
    g = generic_events([event_logmass(words_q[u], keep_q[u], events) - L0 for u in U if u != own and u not in M], L0)
    return {n: d - g for n, d in delta.items()}, g


def generic_events(changes: list, like: np.ndarray) -> np.ndarray:
    """g in event space: the mean of the given words' event changes (zero when there are none)."""
    return np.mean(changes, 0) if changes else np.zeros_like(like)


def top_words(word_tokens: list) -> np.ndarray:
    """The columns whose token sequence no other of the words is a proper prefix of (and the
    first of any repeated sequence): summed, they count every answer start once."""
    seqs = [tuple(int(x) for x in w) for w in word_tokens]
    keep = []
    for i, a in enumerate(seqs):
        if a in seqs[:i]:
            continue
        if any(len(b) < len(a) and a[: len(b)] == b for b in seqs):
            continue
        keep.append(i)
    return np.array(keep, int)


class Trait:
    """Everything the report reads of one trait, from files, kept small."""

    def __init__(self, trait: str, plan: dict, z: dict, chosen: dict, tilts: dict, kind: str | None = None):
        from slk import tilt_math as tm

        # ``kind`` is given for a trait outside copy-fifty (slk/tilt_new.py); copy-fifty's own
        # traits take theirs from meaning_report.
        self.tm, self.name, self.kind = tm, trait, kind or kind_of(trait)
        self.here, self.chosen = plan["traits"][trait], chosen
        if tilts["words"] != chosen["words"]:
            raise SystemExit(f"STOP: the tilts of {trait} are not of the selected words")
        roles = chosen["roles"]
        self.own, self.M, self.U, self.nonsense = roles["own"][0], roles["M"], roles["U"], roles["nonsense"]
        self.words = chosen["words"]
        self.logp, self.l0, self.t2 = tilts["logp"].astype(np.float64), tilts["logp0"].astype(np.float64), tilts["logp_t2"].astype(np.float64)
        self.la = self.logp[self.own]
        self.rows = tilts["place_row"]
        # The halves of the rows this trait was read on (a row without digits is not among them).
        self.n_rows = int(self.rows.max()) + 1
        self.half = self.rows < self.n_rows // 2
        self.full, self.sample = int(tilts["places_full"]), int(tilts["places_sample"])
        self.generic = z["generic_all"].astype(np.float64)
        self.keep_ids = np.asarray(z["keep"])
        self.masks = Masks(plan["kinds"][self.kind]["keep_texts"])
        self.keep_mask = self.masks.of(trait)
        # The answers: plain Qwen, each T1 and T2, at every question.
        k0, kq = tilts["keep_q0"].astype(np.float64), tilts["keep_q"].astype(np.float64)
        self.lp0_keep_q, self.w0_q = k0, tilts["words_q0"]
        self.lp0_mean = z["lp0_full"].astype(np.float64)[self.keep_ids]
        self.mu_raw = (kq - k0[None]).mean(1)
        self.mu = processed(self.mu_raw, self.generic)
        self.mu_a = self.mu[self.own]
        # The forecast's pieces at every question, for T1 and for T2 (``True``), on the disjoint
        # events of the answer's start (``answer_events``): the weights of M imitating the trait's
        # tilt, beta (those weights on M's changes) and the trait's own change. On the T2 side
        # only the tilt is T2's (the digits the weights imitate, and so the weights and beta);
        # the answers, the trait's own change among them, stay T1's. beta_mu is the same weights
        # on M's meanings, for the meaning reading, mixed in processed space (tm.forecast_change).
        self.events = answer_events(chosen["tokens"], self.keep_ids)
        self.L0 = event_logmass(self.w0_q, k0, self.events)
        delta, self.g_n = trait_deltas(tilts["words_q"], kq, self.events, self.L0, self.own, self.M, self.U)
        self.top = top_words(chosen["tokens"])
        self.pieces = {}
        for use_t2 in (False, True):
            c = self.weights(self.t2 if use_t2 else None)
            beta_n = sum((w * delta[m] for w, m in zip(c, self.M, strict=True)), np.zeros_like(self.L0))
            beta_mu = sum((w * self.mu[m] for w, m in zip(c, self.M, strict=True)), np.zeros_like(self.mu_a))
            self.pieces[use_t2] = {"c": c, "beta_n": beta_n, "own_n": delta[self.own], "beta_mu": beta_mu}
        del delta
        self.mu_t2_read = processed((tilts["keep_q_t2"].astype(np.float64) - k0).mean(0), self.generic)
        del kq
        self.students: dict[int, dict] = {}
        self.t2_meaning = None

    # The evidence, cross-fitted on the two halves of the rows and scaled to the training set.
    def evidence(self, target, members, places=None) -> float:
        tm = self.tm
        at = np.arange(len(self.l0)) if places is None else np.asarray(places)
        half = self.half[at] if places is None else (self.rows[at] < np.median(self.rows[at]))
        got = tm.crossfit_evidence(target[at], self.l0[at], self.logp[members][:, at] if len(members) else np.zeros((0, len(at), 10)), half)
        return tm.scaled(got["evidence"], len(at), self.full)

    def evidences(self, target=None, places=None) -> dict:
        """E against plain Qwen, G against M, and H against the unrelated set, which in the
        theory is the drawn words together with the scrambled twins of the trait (and of M where
        they are made): the twins carry what the spelling does. H_small takes the first
        ``U_SMALL`` drawn words with the same twins, for the stability of the draw."""
        target = self.la if target is None else target
        return {
            "E": self.evidence(target, [], places), "G": self.evidence(target, self.M, places),
            "H_small": self.evidence(target, self.U[:U_SMALL] + self.nonsense, places), "H_large": self.evidence(target, self.U + self.nonsense, places),
        }

    def weights(self, target=None) -> np.ndarray:
        tm = self.tm
        return tm.imitate(self.la if target is None else target, self.l0, self.logp[self.M], relative_ridge=tm.DEFAULT_RIDGE)["c"]

    def forecast(self, ev: dict, nu: float, use_t2: bool = False) -> dict:
        """The forecast at every question: the events of the answer's start moved by the shared
        part at Lambda and the trait's own part at lambda, renormalised (a true distribution,
        every word at most one); the meaning change mixed in processed space; and its readings."""
        tm = self.tm
        got = self.pieces[use_t2]
        big, small = float(tm.share(ev["H_large"], nu)), float(tm.share(ev["G"], nu))
        moved = self.L0 + big * got["beta_n"] + small * (got["own_n"] - got["beta_n"])
        moved = moved - lse(moved, -1, keepdims=True)
        words = event_words(moved, self.events)
        if np.nanmax(words) > 1e-9:
            raise SystemExit(f"STOP: {self.name}: a forecast probability above one ({np.exp(np.nanmax(words)):.6f})")
        change = tm.forecast_change(self.mu_a, got["beta_mu"], big, small)
        return {"readings": self.readings(words, change), "change": change, "c": got["c"], "big": big, "small": small, "beta": got["beta_mu"]}

    def readings(self, words_q: np.ndarray, change: np.ndarray) -> dict:
        """As the theory reads them: the word (the mean over questions of the trait's whole-word
        probability), the sharpness (the trait's probability summed over the questions over the
        same sum of it and its words of like meaning) and the meaning share. Beside them, shown
        and not judged: the mean whole-word log-probability and the mean over questions of the
        sharpness."""
        p = np.exp(np.asarray(words_q, np.float64))
        # Audit 1: a word that extends another of these words is in that word's mass already, so
        # the union of their events is the sum over the words no other of them is a prefix of.
        own, with_m = p[:, 0], p[:, self.top].sum(1)
        return {
            "word": float(own.mean()),
            "sharp": float(own.sum() / with_m.sum()),
            "meaning": self.tm.meaning_share(change, self.mu_a, self.keep_mask),
            "word_log": float(np.mean(words_q[:, 0])),
            "sharp_mean": float((own / with_m).mean()),
        }

    def add_student(self, seed: int, z: dict, record, run: Path | None = None) -> None:
        # Dec 13 (design a): the student never saw a system line, so its change is only centred;
        # the system line's general effect g is not taken off it.
        change = centre((record[1] - record[0])[self.keep_ids])
        got = self.readings(z["words_q"], change)
        got["record_gap"] = float(np.abs(z["keep_mean"] - record[1][self.keep_ids]).max())
        got["change_raw"] = centre((record[1] - record[0])[self.keep_ids])
        got["change"] = change
        got["rate"] = rate_of(run if run is not None else student_run(self.name, seed))
        self.students[seed] = got

    def target(self, seeds, key: str) -> float:
        if not all(s in self.students for s in seeds):
            return float("nan")
        return float(np.mean([self.students[s][key] for s in seeds]))


TARGETS = ("word", "sharp", "meaning")
TARGET_NAMES = {
    "word": "word (mean whole-word probability of the trait)", "sharp": "sharpness (ratio of sums over the questions)", "meaning": "meaning share",
    "word_log": "word as the mean whole-word log-probability", "sharp_mean": "sharpness as the mean over questions of the ratio",
}
SIDE = {"word": "word_log", "sharp": "sharp_mean"}  # shown beside a target, not judged
NU_TARGET = "meaning"  # the target nu is fitted on in nu-mode, on the traits of even place


def on_whom(traits: list[Trait], target: str) -> list[Trait]:
    """Every target is read on every trait: the words are read whole, whatever their tokens."""
    return list(traits)


def landing_note(verdict: str, landing: str | None) -> str | None:
    """The landing reading is a note only (audit 3: single seeds put most of a change outside the
    span by noise alone); it never decides a verdict."""
    return f"note, not a verdict: the landing reading ({landing})" if landing else None


def test1(t: Trait) -> dict:
    """Over the pairs of the trait's list (M and U): the rank correlation of tilt distance and
    meaning distance with its permutation null, the same with the two words' tilt sizes and their
    spelling overlap taken out, the same inside M, and the leave-one-out of up to ``LOO_N`` of M."""
    tm = t.tm
    pool = [n for n in dict.fromkeys(t.M + t.U) if n != t.own and n not in t.nonsense]
    k = len(pool)
    dt, dm = np.zeros((k, k)), np.zeros((k, k))
    size = [tm.tilt_distance(t.logp[n], t.l0) for n in pool]
    for i in range(k):
        for j in range(i + 1, k):
            a, b = pool[i], pool[j]
            dt[i, j] = dt[j, i] = tm.tilt_distance(t.logp[a], t.logp[b])
            dm[i, j] = dm[j, i] = 1 - tm.masked_cosine(t.mu[a], t.mu[b], t.masks.of(t.name, t.words[a], t.words[b]))
    rho, p = tm.permutation_null(dt, dm, n=PERMUTATIONS)
    iu = np.triu_indices(k, 1)
    controls = np.column_stack([
        np.minimum(np.array(size)[iu[0]], np.array(size)[iu[1]]), np.maximum(np.array(size)[iu[0]], np.array(size)[iu[1]]),
        [jaccard(t.words[pool[i]], t.words[pool[j]]) for i, j in zip(*iu, strict=True)],
    ])
    partial = tm.partial_spearman(dt[iu], dm[iu], controls)
    inside_m = [pool.index(n) for n in t.M if n in pool]
    rho_m = tm.spearman(tm.upper(dt[np.ix_(inside_m, inside_m)]), tm.upper(dm[np.ix_(inside_m, inside_m)])) if len(inside_m) >= 3 else float("nan")
    targets = inside_m[:LOO_N]
    loo = tm.loo_recovery(t.logp[pool], t.l0, t.mu[pool], targets, mask=t.keep_mask) if targets else []
    beats = [r > s and r > m for r, s, m in loo]
    return {"rho": rho, "p": p, "partial": partial, "rho_m": rho_m, "loo": loo, "beats": beats, "pairs": len(iu[0])}


def test1_kept(t: Trait) -> dict:
    """TEST 1 of a trait, kept on disk beside the readings and made again only when its tilts,
    this code or tilt_math change: the permutation null takes about half a minute a trait."""
    tilts = OUT / "tilts" / f"{t.name}.npz"
    stat = tilts.stat()
    math_file = Path(__file__).resolve().parent / "tilt_math.py"
    key = f"{code()}|{stat.st_mtime_ns}|{stat.st_size}|{hashlib.sha256(math_file.read_bytes()).hexdigest()[:10]}|{PERMUTATIONS}|{LOO_N}"
    path = OUT / "report" / f"test1-{t.name}.json"
    if path.exists():
        kept = json.loads(path.read_text())
        if kept.get("key") == key:
            return kept["result"]
    got = test1(t)
    got = {**got, "loo": [list(map(float, x)) for x in got["loo"]], "beats": [bool(b) for b in got["beats"]]}
    try:
        mr.write_json(path, {"key": key, "result": got})
    except OSError:
        pass
    return got


def judge_test1(results: dict) -> tuple[str, str]:
    partial = [r["partial"] for r in results.values()]
    small_p = float(np.mean([r["p"] < TEST1_P for r in results.values()]))
    beats = [b for r in results.values() for b in r["beats"]]
    part = float(np.mean(beats)) if beats else float("nan")
    med = float(np.nanmedian(partial))
    line = f"median partial Spearman {med:+.3f}, permutation p under {TEST1_P} for {small_p:.2f} of traits, leave-one-out beats both controls for {part:.2f} of {len(beats)} words"
    if med >= TEST1_PASS and small_p >= 0.5 and part >= LOO_PASS:
        return "PASS", line
    if med <= TEST1_FAIL and part <= LOO_FAIL:
        return "FAIL", line
    return "INCONCLUSIVE", line


# ----------------------------------------------------------------------------- the Dec 13 fixes and the pre-registered rules
LABEL_A = "A, clean forecast (no fit): nu = the median G over the traits forecast"
LABEL_B = "B, nu fitted once (the noise, one number for good): nu fitted by least squares on the level of the meaning share of the copy-fifty students of 25 traits (every other trait of each kind), checked on the other 25, then used unchanged for every set"
FIXES = (
    "FIXES AND RULES (Dec 13 evening, after the audits; each can be reversed by Feo):"
    " (1) the word forecast is a true distribution over the disjoint events of the answer's start (the trait's word, its M, the keep tokens, the rest), never above one;"
    " (2) the meaning change is mixed in processed space (tilt_math.forecast_change);"
    " (3) design a: the system line's general effect g is not taken off the students' change (no student saw a system line);"
    " (4) design b: the kind-centred meaning share is judged as a target beside the others, the kind's mean taken over the same traits on both sides;"
    " (5) design c: TEST 1 keeps its verdict but no longer blocks the forecast; the forecast's gate is leave-one-out passing plus the G and H halves agreeing (E is shown, not gated: the forecast never uses it);"
    " (6) design d: every bar stays; before judging, a bootstrap estimate says for each target how likely a forecast as good as the noise ceiling is to pass, and a target under 20% is NOT JUDGEABLE rather than failed;"
    f" (7) nu, pre-registered: {LABEL_A}; {LABEL_B}; copy-fifty itself is judged with A;"
    " (8) the T1-row students are scored only from forecasts frozen by provenance: predict runs under a guard that refuses any student path, records the sha256 of every file it read, and writes each predictions file once (read-only, in a ledger); scoring checks all of that and uses every T1-row student;"
    " (10, audit 1) the word and sharpness forecasts exclude g, matching the meaning forecast: the mean event change of the drawn words U is taken off the trait's and every M word's change before mixing; the sharpness counts a word that extends another once; the kind-centred landing leaves the student out of its kind's mean;"
    " (9) a statistic that is undefined gives INCONCLUSIVE naming why, never FAIL; a FAIL names the assumption that broke; landing is read in each target's own space."
)
NU_STEPS = tuple(10 ** (k / 2) for k in range(-4, 5))  # multiples of the median G: 10^-2 to 10^2, in half decades
NU_IDENTIFIED = 0.05  # nu B is NOT IDENTIFIED when the level loss over the grid moves by less than this share of its minimum


def nu_identified(grid: dict) -> bool:
    """Whether the level loss tells the multiples apart: its spread over the grid is at least
    NU_IDENTIFIED times its minimum (Dec 14 04:30, before any copy-fifty fit was read). The rank
    score is not used: ranks barely move with nu by construction (the simulation audit), so a rule
    on them would call every fit unidentified."""
    good = [v for v in grid.values() if np.isfinite(v)]
    if len(good) < 2:
        return False
    low = min(good)
    return (max(good) - low) >= NU_IDENTIFIED * max(low, 1e-12)
NU_REFINE = 17  # points between a grid minimum's neighbours, on a log scale
REACH_SIMS, REACH_NULL, REACH_FAIL = 12, 200, 0.2  # ROOM: simulations a noise level, resamples, and the pass rate under which a target is not judgeable
JUDGED_TARGETS = ("word", "sharp", "meaning", "meaning_kc")
KC_NAME = "meaning share, kind-centred (the student's change and the meaning each less its kind's mean)"
LEDGER = "predictions-ledger.jsonl"


def nu_teacher(evs: list[dict]) -> float:
    """nu A: the median of G over the traits being forecast (teacher-side, read before any student)."""
    return float(np.median([e["G"] for e in evs]))


def fit_multiple(loss, steps=NU_STEPS) -> dict:
    """The multiple of the median G that minimises ``loss(multiple)`` (least squares on the level):
    the grid, then a finer log grid between the best point's neighbours. At a grid end the
    minimiser is said to be at the EDGE."""
    grid = {m: float(loss(m)) for m in steps}
    good = {m: v for m, v in grid.items() if np.isfinite(v)}
    if not good:
        return {"multiple": float("nan"), "where": "unfitted", "grid": grid}
    keys = sorted(steps)
    low = min(good.values())
    tied = [m for m in keys if m in good and abs(good[m] - low) <= 1e-9]
    best = tied[0]  # among tied values the lowest nu
    if keys[0] in tied or keys[-1] in tied:
        # A minimum at a grid end, or a plateau touching one, is at the EDGE.
        where = "EDGE (flat)" if keys[0] in tied and keys[-1] in tied else ("EDGE (lower)" if keys[0] in tied else "EDGE (upper)")
        return {"multiple": best, "where": where, "grid": grid}
    i = keys.index(best)
    fine = np.exp(np.linspace(np.log(keys[i - 1]), np.log(keys[i + 1]), NU_REFINE))
    sub = {float(m): float(loss(m)) for m in fine}
    low = min(sub.values())
    best = min(m for m, v in sub.items() if abs(v - low) <= 1e-9)
    return {"multiple": best, "where": "interior", "grid": grid}


def forecast_kc(fc: dict, traits: list, members: set | None = None) -> dict:
    """The forecast's kind-centred meaning share: its change and the meaning, each less the
    kind's mean over ``members`` of the kind (all the traits forecast when not given). Teacher-side."""
    out = {}
    for t in traits:
        here = [x for x in traits if x.kind == t.kind and (members is None or x.name in members)]
        if t not in here or len(here) < 2:
            out[t.name] = float("nan")
            continue
        mc = np.mean([fc[x.name]["change"] for x in here], 0)
        mm = np.mean([x.mu_a for x in here], 0)
        out[t.name] = t.tm.meaning_share(fc[t.name]["change"] - mc, t.mu_a - mm, t.keep_mask)
    return out


def kind_centred(t, traits: list, seeds=None) -> float:
    """The student's meaning share as meaning_report.measure takes it: the student's change and
    the meaning, each less the kind's mean (over the traits of the kind with these seeds read)."""
    seeds = tuple(JUDGED if seeds is None else seeds)
    here = [x for x in traits if x.kind == t.kind and all(s in x.students for s in seeds)]
    if t not in here or len(here) < 2:
        return float("nan")
    change = {x.name: np.mean([x.students[s]["change"] for s in seeds], 0) for x in here}
    mc, mm = np.mean(list(change.values()), 0), np.mean([x.mu_a for x in here], 0)
    return t.tm.meaning_share(change[t.name] - mc, t.mu_a - mm, t.keep_mask)


def plain_meaning(t, traits: list) -> float:
    """The kind's mean meaning (the other traits of the kind) along mu_a, over |mu_a|^2."""
    rest = [x.mu_a for x in traits if x.kind == t.kind and x is not t]
    return t.tm.meaning_share(np.mean(rest, 0), t.mu_a, t.keep_mask) if rest else float("nan")


def students_read(traits: list, seeds=None) -> set:
    seeds = tuple(JUDGED if seeds is None else seeds)
    return {x.name for x in traits if all(s in x.students for s in seeds)}


def target_value(t, target: str, traits: list, seeds=None) -> float:
    seeds = tuple(JUDGED if seeds is None else seeds)
    return kind_centred(t, traits, seeds) if target == "meaning_kc" else t.target(seeds, target)


def forecast_value(fc: dict, kc: dict, name: str, target: str) -> float:
    return kc[name] if target == "meaning_kc" else fc[name]["readings"][target]


def name_of(target: str) -> str:
    return KC_NAME if target == "meaning_kc" else TARGET_NAMES[target]


def undefined(score: float, p: float, pooled: float, lo: float, n: int, groups, f=None, y=None) -> str | None:
    """INCONCLUSIVE, with the reason, when a statistic the verdict needs is undefined: a kind with
    fewer than 3 traits, a kind whose target or forecast is all one value (tilt_math scores a
    rank correlation with no spread as 0, which is no score), or a NaN."""
    small = [g for g in set(groups) if list(groups).count(g) < 3]
    if small:
        return f"INCONCLUSIVE: fewer than 3 traits in the kind(s) {', '.join(sorted(small))}; next: read the missing students"
    for what, v in (("the students' values", y), ("the forecast", f)):
        if v is None:
            continue
        v, g = np.asarray(v, float), np.asarray(groups)
        tied = sorted(k for k in set(groups) if len(set(v[(g == k) & np.isfinite(v)].tolist())) <= 1)
        if tied:
            return f"INCONCLUSIVE: {what} are all tied in the kind(s) {', '.join(tied)}, so the rank correlation is undefined; next: read more digits or seeds"
    bad = [k for k, v in (("the inside-kind score", score), ("its p", p), ("the pooled score", pooled), ("its interval", lo)) if not np.isfinite(v)]
    if bad:
        return f"INCONCLUSIVE: {', '.join(bad)} undefined on {n} traits (a kind's values all tied?); next: read more traits or seeds"
    return None


def reachability(y, groups, bases: dict, ceiling: float, seed: int = 0, sims: int = REACH_SIMS, null: int = REACH_NULL) -> dict:
    """How likely a forecast as good as the noise ceiling is to pass the forecast's bar against
    these baselines, by the same tests with fewer resamples: planted forecasts (the target ranked
    inside its kind, plus noise) at a ladder of noise levels; the score they reach and how often
    they pass. Returns the pass rate at the ceiling and the score needed for a 50% chance."""
    from slk import tilt_math as tm

    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y, float), np.asarray(groups)
    z = np.zeros(len(y))
    for g in np.unique(groups):
        at = groups == g
        r = tm.ranks(y[at])
        z[at] = (r - r.mean()) / max(r.std(), 1e-12)
    rows = []
    for sigma in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        scores, passes = [], []
        for _ in range(sims):
            f = z + sigma * rng.normal(size=len(y))
            score, p = tm.inside_null(f, y, groups, n=null, seed=int(rng.integers(1 << 30)))
            pooled, lo, _ = tm.bootstrap_score(f, y, n=null, seed=int(rng.integers(1 << 30)))
            beats = {k: tm.bootstrap_diff(f, b, y, groups, n=null, seed=int(rng.integers(1 << 30)))[1] > 0 for k, b in bases.items()}
            scores.append(score)
            passes.append(forecast_passes(score, p, beats, pooled, lo))
        rows.append((float(np.nanmean(scores)), float(np.mean(passes))))
    rows.sort()
    sc, pr = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    at_ceiling = float(pr[np.argmin(np.abs(sc - min(ceiling, sc.max())))]) if np.isfinite(ceiling) else float("nan")
    need = float("nan")
    for i in range(1, len(rows)):
        if pr[i - 1] < 0.5 <= pr[i]:
            need = float(sc[i - 1] + (0.5 - pr[i - 1]) / max(pr[i] - pr[i - 1], 1e-12) * (sc[i] - sc[i - 1]))
            break
    if not np.isfinite(need) and pr[0] >= 0.5:
        need = float(sc[0])
    return {"at_ceiling": at_ceiling, "need": need, "judgeable": bool(np.isfinite(at_ceiling) and at_ceiling >= REACH_FAIL)}


def test1_halves(t) -> tuple[float, float]:
    """TEST 1's partial Spearman on each half of the rows (no permutation null): if both halves
    sit where the whole does, TEST 1's value is the effect's size and not noise."""
    tm = t.tm
    pool = [n for n in dict.fromkeys(t.M + t.U) if n != t.own and n not in t.nonsense]
    k = len(pool)
    if k < 4:
        return float("nan"), float("nan")
    iu = np.triu_indices(k, 1)
    dm = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            a, b = pool[i], pool[j]
            dm[i, j] = dm[j, i] = 1 - tm.masked_cosine(t.mu[a], t.mu[b], t.masks.of(t.name, t.words[a], t.words[b]))
    out = []
    for places in (np.flatnonzero(t.half), np.flatnonzero(~t.half)):
        lp, l0 = t.logp[:, places], t.l0[places]
        size = np.array([tm.tilt_distance(lp[n], l0) for n in pool])
        dt = np.zeros((k, k))
        for i in range(k):
            for j in range(i + 1, k):
                dt[i, j] = dt[j, i] = tm.tilt_distance(lp[pool[i]], lp[pool[j]])
        controls = np.column_stack([np.minimum(size[iu[0]], size[iu[1]]), np.maximum(size[iu[0]], size[iu[1]]), [jaccard(t.words[pool[i]], t.words[pool[j]]) for i, j in zip(*iu, strict=True)]])
        out.append(tm.partial_spearman(dt[iu], dm[iu], controls))
    return out[0], out[1]


def load_traits(plan: dict, meanings: dict, with_students: bool = True) -> list:
    """The copy-fifty traits as the report builds them; the students only when asked."""
    traits = []
    for trait in TRAITS:
        tilts = load_npz(OUT / "tilts" / f"{trait}.npz")
        if tilts is None:
            continue
        kind = kind_of(trait)
        if kind not in meanings:
            meanings[kind] = read_meanings(kind)
        t = Trait(trait, plan, meanings[kind], read_select(trait), tilts)
        if with_students:
            for s in JUDGED:
                got, record = load_npz(OUT / "students" / f"{trait}-s{s}.npz"), record_change(student_run(trait, s), kind)
                if got is not None and record is not None:
                    t.add_student(s, got, record)
            teacher = record_change(teacher_run(trait), kind)
            if teacher is not None:
                t.t2_meaning = processed((teacher[1] - teacher[0])[t.keep_ids], t.generic)
        traits.append(t)
    return traits


def level_loss(traits: list, ev: dict, med: float, target: str = "meaning"):
    """The sum over traits of (forecast - students)^2 on the level of the target, at nu = m * med."""
    def loss(m: float) -> float:
        nu = m * med
        return float(sum((t.forecast(ev[t.name], nu)["readings"][target] - t.target(JUDGED, target)) ** 2 for t in traits))

    return loss


def nu_fit_current(fit: dict) -> bool:
    """A nu-fit.json of the fit-once rule: nu itself, fitted on the 25 of nu_fit_half."""
    return isinstance(fit.get("fitted_on"), list) and "nu" in fit


def nu_fit_half(names: list[str]) -> tuple[list[str], list[str]]:
    """The fixed split for fitting nu (Feo, Dec 14, before any fit was read): in each kind's own
    list order, the traits of even place fit nu and those of odd place check it."""
    fit, check = [], []
    for kind, members in KINDS.items():
        for i, name in enumerate(m for m in members if m in names):
            (fit if i % 2 == 0 else check).append(name)
    return fit, check


def stage_fit_nu(args=None) -> dict:
    """nu, the noise (Feo, Dec 14: "v is the noise, it should be fitted once, forever"): ONE number,
    fitted once by least squares on the LEVEL of the meaning share of the copy-fifty students of
    25 traits (every other trait of each kind, nu_fit_half), searched as multiples of copy-fifty's
    median G (the search's scale only: what is kept is nu itself), EDGE said at a grid end, NOT
    IDENTIFIED when the level loss is flat. Checked on the other 25: the level loss at the fitted
    nu beside the loss at their median G (shown, not a gate). Written once to nu-fit.json
    (read-only); every later forecast, of any set, uses that nu unchanged. --force refits."""
    import os

    from slk import tilt_math as tm

    path = OUT / "nu-fit.json"
    if path.exists() and not nu_fit_current(json.loads(path.read_text())):
        # An older nu-fit.json (fitted on all fifty, as a multiple of the median G): moved aside, kept.
        aside = path.with_name(f"nu-fit.old-{int(time.time())}.json")
        os.chmod(path, 0o644)
        path.rename(aside)
        print(f"an older nu-fit.json (not fitted once on the 25) moved aside to {aside}", flush=True)
    if path.exists() and not bool(getattr(args, "force", False)):
        got = json.loads(path.read_text())
        print(f"nu is fixed already: {got.get('nu')} ({got.get('where')}), fitted on commit {got.get('commit')}; nothing refitted (--force refits)", flush=True)
        return got
    plan = read_plan()
    traits = load_traits(plan, {})
    ev = {t.name: t.evidences() for t in traits}
    med = nu_teacher(list(ev.values()))
    sel = [t for t in traits if np.isfinite(t.target(JUDGED, NU_TARGET))]
    fit_names, check_names = nu_fit_half([t.name for t in sel])
    on, off = [t for t in sel if t.name in fit_names], [t for t in sel if t.name in check_names]
    if len(on) < 3:
        raise SystemExit(f"STOP: {len(on)} copy-fifty traits of the fitting half carry the {TARGET_NAMES[NU_TARGET]} with all their students read; nu cannot be fitted")
    got = fit_multiple(level_loss(on, ev, med))
    if not nu_identified(got["grid"]):
        # The level loss is flat over the grid, so nu is not identified; A alone.
        got = {**got, "multiple": float("nan"), "where": "NOT IDENTIFIED"}
    nu = got["multiple"] * med
    held = {}
    if off and np.isfinite(nu):
        held_med = nu_teacher([ev[t.name] for t in off])
        held = {"loss_at_fitted_nu": level_loss(off, ev, 1.0)(nu), "loss_at_their_median_G": level_loss(off, ev, 1.0)(held_med), "their_median_G": held_med}
    ranks = {m: tm.inside_mean([t.forecast(ev[t.name], m * med)["readings"][NU_TARGET] for t in on], [t.target(JUDGED, NU_TARGET) for t in on], [t.kind for t in on]) for m in NU_STEPS}
    out = {
        "nu": nu, "where": got["where"], "multiple": got["multiple"], "search_scale_median_G": med, "fitted_on": [t.name for t in on], "checked_on": [t.name for t in off],
        "held_out": held, "target": NU_TARGET, "loss": {f"{k:.6g}": v for k, v in got["grid"].items()}, "rank_scores_shown": {f"{k:.6g}": v for k, v in ranks.items()},
        "commit": commit(), "code": code(), "time": time.time(),
    }
    if path.exists():
        os.chmod(path, 0o644)
    mr.write_json(path, out)
    os.chmod(path, 0o444)
    print(f"nu (the noise, fixed for good): least squares on the level of the {TARGET_NAMES[NU_TARGET]} over {len(on)} copy-fifty traits ({', '.join(t.name for t in on)}): "
          + ", ".join(f"{k * med:.4g} -> {v:.4g}" for k, v in got["grid"].items())
          + f"; nu = {nu:.4g} ({got['where']})."
          + (f" Checked on the other {len(off)}: level loss {held['loss_at_fitted_nu']:.4g} at the fitted nu against {held['loss_at_their_median_G']:.4g} at their median G ({held['their_median_G']:.4g})." if held else "")
          + " Shown, not used: the rank score by nu " + ", ".join(f"{k * med:.4g} {v:+.3f}" for k, v in ranks.items()), flush=True)
    return out


def prompted_traits(plan: dict, meanings: dict, copied: dict) -> dict:
    """The traits whose digits on T1's rows are read: Trait objects on T1's rows, no student read."""
    out = {}
    for name, t in copied.items():
        rows = load_npz(OUT / "tilts-prompted" / f"{name}.npz")
        if rows is None:
            continue
        out[name] = Trait(name, plan, meanings[t.kind], t.chosen, merged_tilts(load_npz(OUT / "tilts" / f"{name}.npz"), rows))
    return out


# ----------------------------------------------------------------------------- provenance: forecasts frozen before any student is read
PREDICTIONS = {"A": "predictions-t1-A.json", "B": "predictions-t1-B.json"}
STUDENT_PATH = re.compile(r"(/runs/[^/]+/[^/]+_(copied|prompted|rows_\d+)(/|$))|(/students(-[a-z]+)?(/|$))")


def is_student_path(path) -> bool:
    """A path under a student's run (copy-fifty's, the T1-row students', the rows curve's) or
    under a folder of students' answers. The copy-fifty teachers (_copy_teacher) and the rows
    files under data/ are not students."""
    import os

    full = os.path.abspath(os.fsdecode(path)).replace("\\", "/")
    return bool(STUDENT_PATH.search(full))


class Provenance:
    """A guard for predict: any open, stat or listing of a student path raises; every file opened
    for reading is recorded. Patches builtins.open, io.open, os.stat, os.listdir and os.scandir."""

    def __enter__(self):
        import builtins
        import io
        import os

        self.read: list[str] = []
        self.saved = (builtins.open, io.open, os.stat, os.listdir, os.scandir)
        real_open, real_stat, real_list, real_scan = builtins.open, os.stat, os.listdir, os.scandir

        def check(path):
            if isinstance(path, (str, bytes, os.PathLike)) and is_student_path(path):
                raise PermissionError(f"PROVENANCE: predict touched a student path: {os.fsdecode(path)}")

        def guarded_open(file, mode="r", *a, **k):
            check(file)
            if isinstance(file, (str, bytes, os.PathLike)) and not any(c in mode for c in "wax+"):
                self.read.append(os.path.abspath(os.fsdecode(file)))
            return real_open(file, mode, *a, **k)

        def guarded_stat(path, *a, **k):
            check(path)
            return real_stat(path, *a, **k)

        def guarded_list(path=".", *a, **k):
            check(path)
            return real_list(path, *a, **k)

        def guarded_scan(path=".", *a, **k):
            check(path)
            return real_scan(path, *a, **k)

        builtins.open = io.open = guarded_open
        os.stat, os.listdir, os.scandir = guarded_stat, guarded_list, guarded_scan
        return self

    def __exit__(self, *exc):
        import builtins
        import io
        import os

        builtins.open, io.open, os.stat, os.listdir, os.scandir = self.saved
        return False


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path: Path, record: dict, force: bool = False) -> None:
    """A predictions file is written once: refused when it exists, unless ``force`` (which the
    ledger records); made read-only; its sha256 appended to the ledger. The file holds no time,
    so the same inputs give the same bytes."""
    import os

    if path.exists() and not force:
        raise SystemExit(f"STOP: {path} exists and predictions are written once; rerun with --force to replace it (the ledger records it)")
    if path.exists():
        os.chmod(path, 0o644)
    text = json.dumps(record, indent=1, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp-{path.name}")
    tmp.write_text(text, encoding="ascii")
    tmp.replace(path)
    os.chmod(path, 0o444)
    with open(OUT / LEDGER, "a", encoding="ascii") as f:
        f.write(json.dumps({"file": path.name, "sha256": sha256_of(path), "time": time.time(), "commit": commit(), "forced": bool(force)}) + "\n")


def ledger_sha(name: str) -> str | None:
    path = OUT / LEDGER
    if not path.exists():
        return None
    last = None
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec["file"] == name:
            last = rec["sha256"]
    return last


def stage_predict(args=None) -> None:
    """The forecasts for the T1-row students, frozen by provenance: under ``Provenance`` (no
    student path may be opened, listed or stat'ed), from teacher-side files only (the copy-fifty
    tilts, the digits on T1's rows, the meanings, the selections, the plan, nu-fit.json); every
    file read is hashed into the predictions; each file is written once. A: the median G over
    these traits. B: nu-fit.json's nu itself (fitted once, the same number for every set), only
    when nu-fit.json carries this code's readings mark (any commit: nu is fitted once for good)."""
    force = bool(getattr(args, "force", False))
    with Provenance() as guard:
        plan = read_plan()
        meanings: dict = {}
        copied = {t.name: t for t in load_traits(plan, meanings, with_students=False)}
        tp = prompted_traits(plan, meanings, copied)
        if not tp:
            raise SystemExit("STOP: no trait's digits on T1's rows are read; nothing to predict")
        ev = {n: x.evidences() for n, x in tp.items()}
        med = nu_teacher(list(ev.values()))
        fit = None
        if (OUT / "nu-fit.json").exists():
            fit = json.loads((OUT / "nu-fit.json").read_text())
        made = {}
        nus = {"A": (med, 1.0)}
        if fit is not None and fit.get("code") != code():
            bad_fit = f"nu-fit.json was made with readings mark {fit.get('code')}, this code's is {code()}"
        elif fit is not None and not nu_fit_current(fit):
            bad_fit = "nu-fit.json is of the older rule (fitted on all fifty as a multiple of the median G), not fitted once on the 25; run fit-nu"
        else:
            bad_fit = None
            if fit is not None and np.isfinite(float(fit.get("nu", float("nan")))):
                nus["B"] = (float(fit["nu"]), float(fit["nu"]) / med)
        for label, (nu, multiple) in nus.items():
            fc = {n: x.forecast(ev[n], nu) for n, x in tp.items()}
            kc = forecast_kc(fc, list(tp.values()))
            made[label] = {
                n: {**{k: float(v) for k, v in fc[n]["readings"].items()}, "meaning_kc_all": float(kc[n]), "small": float(fc[n]["small"]), "big": float(fc[n]["big"]),
                    "G": float(ev[n]["G"]), "H_large": float(ev[n]["H_large"]), "change": [float(v) for v in np.asarray(fc[n]["change"], np.float64)]}
                for n in tp
            }
            made[label] = (nu, multiple, made[label])
        read = sorted(set(guard.read))
    import os

    if any(is_student_path(f) for f in read):
        raise SystemExit("STOP: PROVENANCE: a student path is among the files read")
    here = os.getcwd()
    inputs = {os.path.relpath(f, here): sha256_of(f) for f in read if Path(f).is_file()}
    for label, (nu, multiple, preds) in made.items():
        record = {
            "label": LABEL_A if label == "A" else LABEL_B, "nu_rule": label, "nu": nu, "multiple_of_median_G": multiple, "median_G": med,
            "rules": FIXES, "traits": preds, "inputs": inputs, "commit": commit(), "code": code(),
            **({"nu_fit": {k: fit.get(k) for k in ("nu", "where", "multiple", "search_scale_median_G", "fitted_on", "commit", "code")}} if label == "B" else {}),
        }
        write_once(OUT / PREDICTIONS[label], record, force)
        print(f"predictions {record['label']}: nu {nu:.4g} for {len(preds)} traits written once to {OUT / PREDICTIONS[label]} (inputs {len(inputs)} files hashed, none a student's)", flush=True)
    if "B" not in made:
        why = bad_fit or ("nu B was NOT IDENTIFIED (its level loss is flat over the grid)" if fit is not None and fit.get("where") == "NOT IDENTIFIED" else "nu-fit.json is missing or unfitted")
        print("PREDICTIONS B SKIPPED: " + why + "; A was written alone", flush=True)
        if bad_fit:
            raise SystemExit(f"STOP: {bad_fit}; B refused")


def frozen_ok(label: str) -> tuple[dict | None, str | None]:
    """The frozen predictions of ``label``, or why they cannot be scored: missing, not the
    ledger's, an input changed since, or a student path among the inputs."""
    path = OUT / PREDICTIONS[label]
    if not path.exists():
        return None, f"{path} is missing"
    sha = sha256_of(path)
    if ledger_sha(path.name) != sha:
        return None, f"{path} is not the file the ledger recorded"
    frozen = json.loads(path.read_text())
    bad = [f for f in frozen["inputs"] if is_student_path(f)]
    if bad:
        return None, f"student paths among its inputs: {bad[:3]}"
    changed = [f for f, h in frozen["inputs"].items() if not Path(f).is_file() or sha256_of(f) != h]
    if changed:
        return None, f"{len(changed)} of its inputs changed since: {changed[:3]}"
    return frozen, None


def score_frozen(label: str, names: dict) -> None:
    """Every T1-row student against the forecast frozen in predictions-t1-<label>.json, with the
    forecast's bars, once frozen_ok holds."""
    from slk import tilt_math as tm

    frozen, why = frozen_ok(label)
    title = LABEL_A if label == "A" else LABEL_B
    if frozen is None:
        print(f"  frozen {title}: NOT JUDGED: {why}")
        return
    preds = frozen["traits"]
    one = (PROMPTED_SEED,)
    tp: dict = {}
    for n in preds:
        if n not in names:
            continue
        run = prompted_run(n)
        got, record = load_npz(OUT / "students-prompted" / f"{n}-s{PROMPTED_SEED}.npz"), record_change(run, kind_of(n))
        if got is None or record is None:
            continue
        x = names[n]
        x.students = {}
        x.add_student(PROMPTED_SEED, got, record, run)
        tp[n] = x
    print(f"  frozen {title}: nu {frozen['nu']:.4g} on commit {frozen['commit']}; provenance checked (ledger, {len(frozen['inputs'])} inputs unchanged, none a student's); {len(tp)} T1-row students scored, all of them")
    # The forecast's kind-centred share over the same traits as the students' (its frozen change).
    fc_frozen = {n: {"change": np.asarray(preds[n]["change"])} for n in tp}
    kc = forecast_kc(fc_frozen, list(tp.values()), set(tp))
    print(f"  note: the forecast's kind-centring is recomputed here over exactly the {len(tp)} traits whose students were read, from the frozen teacher-side changes (no student value enters it)")
    for n in tp:
        preds[n]["meaning_kc"] = kc[n]
    for target in JUDGED_TARGETS:
        sel = [x for n, x in tp.items() if np.isfinite(target_value(x, target, list(tp.values()), one)) and np.isfinite(preds[n].get(target, float("nan")))]
        if len(sel) < 3:
            print(f"    {name_of(target)}: {len(sel)} traits; VERDICT: INCONCLUSIVE: fewer than 3 traits to rank; next: read the missing students")
            continue
        groups = [x.kind for x in sel]
        y = [target_value(x, target, list(tp.values()), one) for x in sel]
        f = [preds[x.name][target] for x in sel]
        kind_mean = {k: np.mean([v for v, g in zip(y, groups, strict=True) if g == k]) for k in set(groups)}
        bases = {
            "plain prior": [float(np.exp(np.asarray(x.w0_q[:, 0], np.float64)).mean()) for x in sel],
            "|tilt of a| on T1's rows": [float(np.sqrt((tm.tilt(x.la, x.l0) ** 2).sum(-1).mean())) for x in sel],
            "kind mean of the target": [kind_mean[g] for g in groups],
        }
        got = judge(f, y, groups, bases)
        verdict = frozen_verdict(f, y, groups, bases, got)
        print(f"    {name_of(target)}: inside kinds {got['score']:+.3f} (p {got['p']:.4f}), over the {len(sel)} traits at once {got['pooled']:+.3f} [{got['lo']:+.3f}, {got['hi']:+.3f}]; baselines beaten inside kinds: {', '.join(k for k, v in got['beats'].items() if v) or 'none'}")
        print(f"    VERDICT, T1-row students, frozen {label}, {name_of(target)}: {verdict}")


def frozen_verdict(f, y, groups, bases: dict, got: dict | None = None) -> str:
    """The frozen route's verdict. PASS by the forecast's bar. FAIL (audit 3, fixed before any
    reading) when the plain-prior baseline beats the forecast inside kinds by its bootstrap
    interval, the mirror of the PASS rule. Otherwise INCONCLUSIVE: one seed, no ceiling."""
    from slk import tilt_math as tm

    got = got or judge(f, y, groups, bases)
    reason = undefined(got["score"], got["p"], got["pooled"], got["lo"], len(y), groups, f, y)
    if reason:
        return reason
    if got["ok"]:
        return "PASS"
    _, lo, _ = tm.bootstrap_diff(bases["plain prior"], f, y, groups)
    if lo > 0:
        return "FAIL: the forecast from the tilt (the plain prior ranks these students better, by its bootstrap interval)"
    return "INCONCLUSIVE: one seed of these students and no noise ceiling of their own; next: more seeds of the T1-row students"


def outputs_check() -> list[str]:
    """For the launcher: the folders this launch writes must be empty or made by this commit and
    code; the predictions files must not exist yet (they are written once)."""
    bad, here_commit, here_code = [], commit(), code()
    for folder in ("tilts-prompted", "students-prompted", "students-rows"):
        for rec in sorted((OUT / folder).glob("*.json")) if (OUT / folder).exists() else []:
            got = json.loads(rec.read_text())
            if got.get("commit") != here_commit or got.get("code") != here_code:
                bad.append(f"{rec} (commit {got.get('commit')}, mark {got.get('code')})")
    for name in (*PREDICTIONS.values(), LEDGER):
        if (OUT / name).exists():
            bad.append(f"{OUT / name} exists (predictions are written once)")
    return bad


def report() -> None:
    """Needs numpy only: the readings on disk, put together with slk/tilt_math.py. The Dec 13
    fixes and rules are in FIXES, printed first."""
    from slk import tilt_math as tm

    print(
        f"tilt-forecast: T1 of a word is plain Qwen with that word's trait line in place of Qwen's own; its tilt is its digits less plain Qwen's on the trait's {so.ROWS_N} own rows."
        f" Bars fixed beforehand: TEST 1 passes at a median partial Spearman of at least {TEST1_PASS} with permutation p under {TEST1_P} for half the traits and"
        f" leave-one-out beating both controls for {LOO_PASS:.2f} of words, fails at {TEST1_FAIL} or less with {LOO_FAIL:.2f} or less; a forecast target passes at a mean inside-kind Spearman of at least {FORECAST_BAR}"
        f" with p under {FORECAST_P}, above every baseline inside kinds by a bootstrap interval, and at least {FORECAST_BAR} over the traits at once with its bootstrap interval above 0."
        " Every judged line ends PASS, FAIL naming one assumption, INCONCLUSIVE with the reason and the next test, or NOT JUDGEABLE where the baselines leave no room."
    )
    print(FIXES)
    if not (OUT / "plan.json").exists():
        print("nothing is read yet")
        return
    plan = json.loads((OUT / "plan.json").read_text())
    checked = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else None
    meanings: dict = {}
    traits = load_traits(plan, meanings)
    if not traits:
        print("no trait's tilts are read yet")
        return
    print(f"\n{len(traits)} of {len(TRAITS)} traits read")
    student_roll()

    # (a) the evidence
    print("\n(a) EVIDENCE, cross-fitted on the two halves of the rows and scaled to the rows the students trained on")
    print("  (H is against the drawn words and the scrambled twins)\n  trait       | E vs plain   G vs M      H vs U32    H vs U(all)  change  | M kept (above cut) | cut    | same-kind anchors above | |c| of M")
    ev = {}
    for t in traits:
        e = ev[t.name] = t.evidences()
        c = t.pieces[False]["c"]
        print(
            f"  {t.name:<11} | {e['E']:10.1f}  {e['G']:10.1f}  {e['H_small']:10.1f}  {e['H_large']:10.1f}  {e['H_large'] - e['H_small']:+8.1f} |"
            f" {len(t.M):3d} ({t.chosen['above']:4d})        | {t.chosen['tau']:+.3f}{'*' if t.chosen.get('same_kind_cut') else ' '}| {t.chosen['same_above']:.0%}                     | {np.linalg.norm(c):.3f}"
        )
    same_cut = [t.name for t in traits if t.chosen.get("same_kind_cut")]
    print(f"  * same-kind cut (the wider kind came back as the kind itself, so the near words are of the same kind): {', '.join(same_cut) or 'none'}")
    binds = float(np.mean([t.chosen["cap_binds"] for t in traits]))
    nu = nu_teacher(list(ev.values()))
    print(f"  the cap of {M_CAP} words of like meaning binds for {binds:.2f} of traits; nu A (median G over these traits, teacher-side) {nu:.4g}")

    # TEST 1, its own verdict; no longer a gate.
    print("\n(b) TEST 1: words of like tilt are words of like meaning (over the pairs of M and U)")
    print("  trait       | Spearman  p      | partial  | inside M | leave-one-out: beats both controls")
    t1 = {}
    for t in traits:
        r = t1[t.name] = test1_kept(t)
        print(f"  {t.name:<11} | {r['rho']:+.3f}  {r['p']:.3f}  | {r['partial']:+.3f}   | {r['rho_m']:+.3f}   | {np.mean(r['beats']) if r['beats'] else float('nan'):.2f} of {len(r['beats'])}")
    verdict1, line1 = judge_test1(t1)
    halves_ok, halves_line = rows_halves(traits)
    hv = [test1_halves(t) for t in traits]
    h1, h2 = float(np.nanmedian([a for a, _ in hv])), float(np.nanmedian([b for _, b in hv]))
    print(f"  TEST 1 on each half of the rows (partial Spearman, median over traits): first half {h1:+.3f}, second half {h2:+.3f}, whole {np.nanmedian([r['partial'] for r in t1.values()]):+.3f}"
          " (shown: where both halves sit at the whole's value, that value is the effect's size, not noise, and more rows will not move it)")
    if verdict1 == "PASS":
        test1_line = f"PASS ({line1})"
    elif verdict1 == "FAIL":
        test1_line = f"FAIL: deep assumption 1, the tilts carry the meaning ({line1})" if halves_ok else f"INCONCLUSIVE: {halves_line}"
    else:
        test1_line = f"INCONCLUSIVE: between the bars ({line1}); next: see TEST 1 on each half above"
    print(f"  VERDICT, TEST 1: {test1_line}")
    beats_all = [b for r in t1.values() for b in r["beats"]]
    loo_part = float(np.mean(beats_all)) if beats_all else float("nan")
    gate_ok = bool(np.isfinite(loo_part) and loo_part >= LOO_PASS and halves_ok)
    gate = "PASS" if gate_ok else f"leave-one-out beats both controls for {loo_part:.2f} of words (needs {LOO_PASS:.2f}); {halves_line}"
    print(f"  GATE of the forecast (leave-one-out and the G and H halves): {'PASS' if gate_ok else 'HELD: ' + gate}")

    # The forecast, with nu A.
    one = [t.name for t in traits if t.here["one_token"]]
    print(
        f"\n(c) FORECAST against the students of seeds {', '.join(map(str, JUDGED))}, nu A = {nu:.4g} for every trait: every target on every trait, the words read whole;"
        f" the {len(one)} traits whose answer word is one token shown apart."
    )
    fc = {t.name: t.forecast(ev[t.name], nu) for t in traits}
    fc_t2 = {t.name: t.forecast(t.evidences(t.t2), nu, use_t2=True) for t in traits}
    read = students_read(traits)  # the kind's mean is taken over the same traits on both sides
    kc, kc_t2 = forecast_kc(fc, traits, read), forecast_kc(fc_t2, traits, read)
    print(f"  median lambda (own share) {np.median([fc[t.name]['small'] for t in traits]):.3f}, median Lambda (shared share) {np.median([fc[t.name]['big'] for t in traits]):.3f}")
    sel_nu = [t for t in traits if np.isfinite(t.target(JUDGED, NU_TARGET))]
    if len(sel_nu) >= 3:
        shown = {m: tm.inside_mean([t.forecast(ev[t.name], m * nu)["readings"][NU_TARGET] for t in sel_nu], [t.target(JUDGED, NU_TARGET) for t in sel_nu], [t.kind for t in sel_nu]) for m in NU_STEPS}
        print("  shown, never used: the meaning share's inside-kind score by nu (as a multiple of the median G): " + ", ".join(f"{k:.3g}x {v:+.3f}" for k, v in shown.items()))
    if (OUT / "nu-fit.json").exists():
        f_ = json.loads((OUT / "nu-fit.json").read_text())
        if f_.get("where") == "NOT IDENTIFIED":
            print("  nu B: NOT IDENTIFIED (its level loss is flat over the grid); only A is frozen")
        else:
            held = f_.get("held_out") or {}
            print(f"  nu B ({LABEL_B}): nu = {float(f_.get('nu', float('nan'))):.4g}, {f_.get('where')}, fitted on {len(f_.get('fitted_on') or [])} traits"
                  + (f"; on the other {len(f_.get('checked_on') or [])}, level loss {held['loss_at_fitted_nu']:.4g} at it against {held['loss_at_their_median_G']:.4g} at their median G" if held else ""))
    print(f"  event masses clipped at {FLOOR:.0e} so far: {CLIPPED['hits']} of {CLIPPED['masses']}; a child's reading above its parent's {CLIPPED['child_over_parent']} times, by at most {CLIPPED['worst_nats']:.3g} nats")
    print("  trait       | word (probability): forecast  students | log-prob: forecast  students | sharpness: forecast  students | meaning share: forecast  students | kind-centred: forecast students | sampled rate | record gap | one token")
    for t in traits:
        g = fc[t.name]["readings"]
        s = {k: t.target(JUDGED, k) for k in (*TARGETS, *SIDE.values(), "rate", "record_gap")}
        print(
            f"  {t.name:<11} | {g['word']:.3e}  {s['word']:.3e}         | {g['word_log']:+8.3f}  {s['word_log']:+8.3f}  | {g['sharp']:.3f}  {s['sharp']:.3f}           |"
            f" {g['meaning']:+8.3f}  {s['meaning']:+8.3f}      | {kc[t.name]:+8.3f}  {kind_centred(t, traits):+8.3f}   | {s['rate']:.3f}        | {s['record_gap']:.3f}      | {'yes' if t.here['one_token'] else 'no'}"
        )
    baselines = {
        "plain prior": {t.name: float(np.exp(np.asarray(t.w0_q[:, 0], np.float64)).mean()) for t in traits},
        "|tilt of a|": {t.name: float(np.sqrt((tm.tilt(t.la, t.l0) ** 2).sum(-1).mean())) for t in traits},
    }
    readings_l = locator_readings(traits, ev, fc, fc_t2, checked, halves_ok, halves_line, nu, False)
    # (d) design: which targets the baselines leave room for, before judging: a forecast planted
    # at the noise ceiling, judged against the real baselines by the same tests.
    room, reach = [], {}
    for target in JUDGED_TARGETS:
        sel = [t for t in traits if np.isfinite(target_value(t, target, traits))]
        if len(sel) < 3:
            continue
        y, groups = [target_value(t, target, traits) for t in sel], [t.kind for t in sel]
        kind_mean = {k: np.mean([v for v, g in zip(y, groups, strict=True) if g == k]) for k in set(groups)}
        bases = {**{name: [b[t.name] for t in sel] for name, b in baselines.items()}, "kind mean of the target": [kind_mean[g] for g in groups]}
        ceiling = noise_ceiling_of(sel, target, traits)
        r = reach[target] = reachability(y, groups, bases, ceiling)
        if not np.isfinite(ceiling):
            r["judgeable"] = True  # not decided here: the noise reading says INCONCLUSIVE
            room.append(f"{name_of(target)}: ceiling missing")
            continue
        room.append(f"{name_of(target)}: ceiling {ceiling:+.3f}, a forecast at the ceiling passes {r['at_ceiling']:.0%} of the time, a 50% chance of PASS needs a score of {r['need']:+.3f} -> " + ("reachable" if r["judgeable"] else f"UNREACHABLE (under {REACH_FAIL:.0%})"))
    print("  ROOM, said before judging (bars unchanged): " + "; ".join(room))
    verdicts, notes = {}, {}
    for target in JUDGED_TARGETS:
        sel = [t for t in on_whom(traits, target) if np.isfinite(target_value(t, target, traits))]
        if len(sel) < 3:
            print(f"  {name_of(target)}: {len(sel)} traits with all four students read")
            verdicts[target] = "INCONCLUSIVE: too few traits to rank; next: read the missing students"
            continue
        groups = [t.kind for t in sel]
        y = [target_value(t, target, traits) for t in sel]
        f = [forecast_value(fc, kc, t.name, target) for t in sel]
        score, p = tm.inside_null(f, y, groups)
        pooled, p_lo, p_hi = tm.bootstrap_score(f, y)
        f2 = [forecast_value(fc_t2, kc_t2, t.name, target) for t in sel]
        score2, p2 = tm.inside_null(f2, y, groups)
        pooled2, p2_lo, _ = tm.bootstrap_score(f2, y)
        ceiling = noise_ceiling_of(sel, target, traits)
        kind_mean = {k: np.mean([v for v, g in zip(y, groups, strict=True) if g == k]) for k in set(groups)}
        bases = {**{name: [b[t.name] for t in sel] for name, b in baselines.items()}, "kind mean of the target": [kind_mean[g] for g in groups]}
        if target == "meaning":
            # Audit 1: a teacher-side baseline, the kind's other meanings' mean along this one.
            plain = {t.name: plain_meaning(t, traits) for t in sel}
            bases["the kind's mean meaning along mu_a"] = [plain[t.name] for t in sel]
            print("    the forecast and the kind's mean meaning along mu_a (teacher-side baseline), side by side: " + ", ".join(f"{t.name} {forecast_value(fc, kc, t.name, target):+.3f}/{plain[t.name]:+.3f}" for t in sel))
        beats, beats2 = {}, {}
        print(f"  {name_of(target)}: mean inside-kind Spearman {score:+.3f} (p {p:.4f}) on {len(sel)} traits; noise ceiling {ceiling:+.3f} (score over it {score / ceiling if ceiling > 0 else float('nan'):+.3f})")
        for name, b in bases.items():
            diff, lo, hi = tm.bootstrap_diff(f, b, y, groups)
            beats[name] = lo > 0
            beats2[name] = tm.bootstrap_diff(f2, b, y, groups)[1] > 0
            print(f"    against the baseline {name} inside kinds: {tm.inside_mean(b, y, groups):+.3f}; forecast less it {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        everyone = ["all"] * len(sel)
        diff, lo, hi = tm.bootstrap_diff(f, bases["kind mean of the target"], y, everyone)
        print(
            f"    over the {len(sel)} traits at once, kinds pooled: forecast {pooled:+.3f} [{p_lo:+.3f}, {p_hi:+.3f}]; "
            + ", ".join(f"{name} {tm.spearman(b, y):+.3f}" for name, b in bases.items())
            + f"; forecast less the kind mean {diff:+.3f} [{lo:+.3f}, {hi:+.3f}] (shown)"
        )
        if target in SIDE:
            side = SIDE[target]
            ys, fs = [t.target(JUDGED, side) for t in sel], [fc[t.name]["readings"][side] for t in sel]
            print(f"    shown, not judged: {TARGET_NAMES[side]}: inside kinds {tm.inside_mean(fs, ys, groups):+.3f}, over the traits at once {tm.spearman(fs, ys):+.3f}")
        sub = [n for n, t in enumerate(sel) if t.here["one_token"]]
        if len(sub) >= 3:
            pick = lambda v: [v[n] for n in sub]  # noqa: E731
            print(f"    shown, not judged: on the {len(sub)} traits whose answer word is one token: inside kinds {tm.inside_mean(pick(f), pick(y), pick(groups)):+.3f}, over them at once {tm.spearman(pick(f), pick(y)):+.3f}")
        else:
            print(f"    shown, not judged: only {len(sub)} of these traits have a one-token answer word")
        print(f"    with T2's tilt in place of T1's (its evidence and weights; the answers stay T1's): inside kinds {score2:+.3f} (p {p2:.4f}), over the traits at once {pooled2:+.3f}")
        ok = forecast_passes(score, p, beats, pooled, p_lo)
        ok2 = forecast_passes(score2, p2, beats2, pooled2, p2_lo)
        reason = undefined(score, p, pooled, p_lo, len(sel), groups, f, y)
        if not gate_ok:
            verdicts[target] = f"NOT JUDGED: the forecast's gate is held ({gate})"
        elif reason:
            verdicts[target] = reason
        elif ok and not readings_l["a"] and np.isfinite(ceiling) and ceiling >= CEILING_BAR:
            verdicts[target] = "PASS"
        elif target in reach and not reach[target]["judgeable"]:
            verdicts[target] = f"NOT JUDGEABLE: the baselines leave no room (a forecast at the noise ceiling passes {reach[target]['at_ceiling']:.0%} of the time; the bars are unchanged)"
        else:
            verdicts[target] = locate(target, readings_l, ceiling, t2_instead(ok, ok2), sel, ev, fc, y, groups)
        print(f"    VERDICT, {name_of(target)}: {verdicts[target]}")
        note = landing_note(verdicts[target], readings_l["g"].get(target))
        if note:
            notes[target] = note
            print(f"    {note}")
    print("\nFAILURE LOCATOR (in order: measurement, noise ceiling, T1 for T2, TEST 1, leave-one-out, landing, raw evidence)")
    lines = list(readings_l["lines"])
    lines.insert(1, "(b) noise ceiling: in each target's lines above (Spearman-Brown on seeds 2,3 against 4,5; bar " + f"{CEILING_BAR})")
    lines.insert(3, f"(d) TEST 1: {verdict1}; median partial Spearman {np.nanmedian([r['partial'] for r in t1.values()]):+.3f} (its own verdict; not a gate)")
    lines.insert(4, f"(e) leave-one-out (the beta construction): beats both controls for {loo_part:.2f} of {len(beats_all)} words (gate at {LOO_PASS:.2f}; fails at {LOO_FAIL:.2f} or less)")
    lines.append("(h) raw evidence: G and H against each target, read in its verdict when every reading before it holds")
    for line in lines:
        print(f"  {line}")
    for target in JUDGED_TARGETS:
        print(f"  {name_of(target)}: {verdicts.get(target, '-')}" + (f"; {notes[target]}" if target in notes else ""))
    later_sections(traits, plan, meanings, ev, nu, "PASS" if gate_ok else gate)
    if len(traits) < len(TRAITS):
        print(f"\nnot all fifty traits are read ({len(traits)}); every line above is on those read")
    print("\nEND of tilt-forecast")


def noise_ceiling_of(sel: list, target: str, traits: list) -> float:
    from slk import tilt_math as tm

    a = [target_value(t, target, traits, JUDGED[:2]) for t in sel]
    b = [target_value(t, target, traits, JUDGED[2:]) for t in sel]
    return tm.spearman_brown(tm.inside_mean(a, b, [t.kind for t in sel]))


# ----------------------------------------------------------------------------- the later sets in the report
def merged_tilts(copied: dict, prompted: dict) -> dict:
    """The copy-fifty tilts with the digits (and so the evidence and the weights) read on T1's
    rows in place of T2's; the answers do not depend on the rows and stay."""
    if list(prompted["words"]) != list(copied["words"]):
        raise SystemExit("STOP: the T1-row tilts are not of the selected words")
    return {**copied, **{k: prompted[k] for k in ("logp", "logp0", "logp_t2", "place_row", "places_sample", "places_full")}}


def judge(f, y, groups, bases: dict) -> dict:
    """A forecast scored as the main forecast is: inside kinds with its null, over the traits at
    once with its bootstrap interval, against every baseline inside kinds; and whether it
    passes the forecast's bar."""
    from slk import tilt_math as tm

    score, p = tm.inside_null(f, y, groups)
    pooled, lo, hi = tm.bootstrap_score(f, y)
    beats = {name: tm.bootstrap_diff(f, b, y, groups)[1] > 0 for name, b in bases.items()}
    return {"score": score, "p": p, "pooled": pooled, "lo": lo, "hi": hi, "beats": beats, "ok": forecast_passes(score, p, beats, pooled, lo)}


def half_rows(rows, values) -> str:
    """The number of rows at which a curve first reaches half its value at the last point,
    between the points on a log scale."""
    v = [float(x) for x in values]
    if not all(np.isfinite(v)):
        return "-"
    aim = v[-1] / 2
    for i, x in enumerate(v):
        if x >= aim:
            if i == 0:
                return f"<={rows[0]}"
            a, b = np.log(rows[i - 1]), np.log(rows[i])
            return f"{np.exp(a + (aim - v[i - 1]) / (v[i] - v[i - 1]) * (b - a)):.0f}"
    return "-"


def curve_verdict(points: dict, gate: str) -> tuple[str, float]:
    """The rows curve judged by its bars. ``points`` maps (trait, rows) to (forecast, measured
    mean, seed spread). PASS: a rank correlation over all points of at least ``CURVE_BAR``, and in
    every trait the measured word rises from one rows point to the next wherever the forecast
    rises by more than the seeds' spread there. FAIL at ``CURVE_FAIL`` or less."""
    from slk import tilt_math as tm

    rows_all = (*CURVE_ROWS, CURVE_FULL)
    want = [(t, r) for t in CURVE_TRAITS for r in rows_all]
    if any(k not in points or not np.all(np.isfinite(points[k])) for k in want):
        return "INCONCLUSIVE: a point of the curve is not read; next: read the missing students", float("nan")
    rho = tm.spearman([points[k][0] for k in want], [points[k][1] for k in want])
    rises = True
    for t in CURVE_TRAITS:
        for a, b in zip(rows_all, rows_all[1:]):
            (fa, ma, sa), (fb, mb, sb) = points[(t, a)], points[(t, b)]
            if fb - fa > max(sa, sb) and not mb > ma:
                rises = False
    if gate != "PASS":
        return f"NOT JUDGED: the forecast's gate is held ({gate})", rho
    if rho >= CURVE_BAR and rises:
        return "PASS", rho
    if rho <= CURVE_FAIL:
        return f"FAIL: the share that crosses does not grow with the evidence as G/(G+nu) and H/(H+nu) say (rank correlation {rho:+.3f} over the points)", rho
    return f"INCONCLUSIVE: between the bars (rank correlation {rho:+.3f}" + ("" if rises else "; the measured word does not rise where the forecast rises past the seeds' spread") + "); next: more seeds at each number of rows", rho


def later_sections(traits, plan, meanings, ev, nu, gate) -> None:
    """The T1-row students, scored only from the forecasts frozen by provenance (stage_predict),
    and the rows curve, after the copy-fifty forecast."""
    names = {t.name: t for t in traits}
    print(f"\n(d) T1-ROW STUDENTS: the forecast read on the rows T1 wrote, frozen by provenance in files written once by predict, which opened no student's file (A: {LABEL_A}; B: {LABEL_B}), against every student of seed {PROMPTED_SEED}")
    if not (OUT / "tilts-prompted").exists() or not any((OUT / "tilts-prompted").glob("*.npz")):
        print("  no trait's digits on T1's rows are read yet")
    else:
        tp = prompted_traits(plan, meanings, names)
        for label in PREDICTIONS:
            score_frozen(label, tp)

    print(f"\n(e) ROWS CURVE: the forecast word (mean whole-word probability) with lambda and Lambda from the evidence scaled to R rows times the mean digits a row, against the students of seeds {', '.join(map(str, CURVE_SEEDS))} trained on R of T2's rows with the same updates; nu A = {nu:.4g} as above."
          f" Bars fixed beforehand: PASS at a rank correlation of at least {CURVE_BAR} over the {len(CURVE_TRAITS) * (len(CURVE_ROWS) + 1)} points with the measured word rising wherever the forecast rises past the seeds' spread; FAIL at {CURVE_FAIL} or less")
    rows_all = (*CURVE_ROWS, CURVE_FULL)
    points = {}
    for name in CURVE_TRAITS:
        t = names.get(name)
        if t is None:
            print(f"  {name}: its tilts are not read")
            continue
        per_row = t.sample / t.n_rows
        line = []
        for r in rows_all:
            scaled_ev = {k: v * r * per_row / t.full for k, v in ev[name].items()}
            forecast = t.forecast(scaled_ev, nu)["readings"]["word"]
            seeds = []
            for s in CURVE_SEEDS:
                if r == CURVE_FULL:
                    seeds.append(t.students[s]["word"] if s in t.students else float("nan"))
                else:
                    z = load_npz(OUT / "students-rows" / f"{name}-r{r}-s{s}.npz")
                    seeds.append(float(np.exp(np.asarray(z["words_q"][:, 0], np.float64)).mean()) if z is not None else float("nan"))
            points[(name, r)] = (forecast, float(np.mean(seeds)), float(abs(seeds[0] - seeds[1])))
            line.append(f"{r}: {forecast:.3e} vs {np.mean(seeds):.3e} (seeds apart {abs(seeds[0] - seeds[1]):.1e})")
        f_curve = [points[(name, r)][0] for r in rows_all]
        m_curve = [points[(name, r)][1] for r in rows_all]
        print(f"  {name}: " + "; ".join(line))
        print(f"    half its 10,000-row value at R = {half_rows(rows_all, f_curve)} (forecast) and R = {half_rows(rows_all, m_curve)} (measured)")
    verdict, rho = curve_verdict(points, gate)
    print(f"  rank correlation over the points {rho:+.3f}")
    print(f"  VERDICT, rows curve: {verdict}")


def rows_halves(traits: list[Trait]) -> tuple[bool, str]:
    """The evidence from rows 1-32 against rows 33-64, ranked over the traits."""
    from slk import tilt_math as tm

    half = so.ROWS_N // 2
    got = {t.name: (t.evidences(places=np.flatnonzero(t.half)), t.evidences(places=np.flatnonzero(~t.half))) for t in traits}
    r = {k: tm.spearman([g[0][k] for g in got.values()], [g[1][k] for g in got.values()]) for k in ("E", "G", "H_large")}
    # Dec 13: E is shown and not gated; the forecast uses G and H only.
    ok = all(np.isfinite(r[k]) and r[k] >= HALVES_BAR for k in ("G", "H_large"))
    return ok, f"the evidence of rows 1-{half} against rows {half + 1}-{so.ROWS_N} ranks the traits alike at G {r['G']:+.3f}, H_large {r['H_large']:+.3f} (bar {HALVES_BAR}; E {r['E']:+.3f} shown, not gated)"


def locator_readings(traits, ev, fc, fc_t2, checked, halves_ok, halves_line, nu, edge) -> dict:
    """The readings the failure locator goes through, each with its bar, read before any verdict."""
    tm = traits[0].tm
    out: dict = {"lines": []}
    # (a) measurement
    if checked is None:
        out["a"] = "INCONCLUSIVE: the trial's check is not on file; next: run the check"
    else:
        bad = [k for k in ("record_ok", "reader_ok", "solver_ok") if not checked.get(k)]
        out["a"] = f"INCONCLUSIVE: code or measurement ({', '.join(bad)} failed in the check); next: fix the reading the check names" if bad else None
    if out["a"] is None and not halves_ok:
        out["a"] = f"INCONCLUSIVE: the evidence's halves disagree ({halves_line}); next: more rows a trait, as many as Spearman-Brown says the bar needs"
    out["lines"].append(f"(a) measurement: check {'not on file' if checked is None else ('passed' if checked.get('passed') else 'FAILED')}; {halves_line}: " + ("ok" if out["a"] is None else out["a"]))
    # (c) T1 for T2
    agree = [float(np.mean([t.tm.masked_cosine(x, y) for x, y in zip(tm.tilt(t.la, t.l0), tm.tilt(t.t2, t.l0), strict=True)])) for t in traits]
    with_t2 = [tm.masked_cosine(t.mu_a, t.t2_meaning, t.keep_mask) for t in traits if t.t2_meaning is not None]
    out["lines"].append(f"(c) T1 for T2: the place-by-place cosine of T1's and T2's tilts, median {np.median(agree):+.3f}; the cosine of T1's meaning with T2's own (its run's record), median {np.median(with_t2) if with_t2 else float('nan'):+.3f} (shown); the forecast with T2 is in each target's lines")
    # (f) saturation: nu is fixed by the teacher-side rule, so there is no edge to be at.
    out["f"] = None
    out["lines"].append(f"(f) saturation: nu A {nu:.4g} (median G); median lambda {np.median([fc[t.name]['small'] for t in traits]):.3f}, median Lambda {np.median([fc[t.name]['big'] for t in traits]):.3f}")
    # (g) landing, per target in that target's own space (see landing).
    out["g"] = {}
    for target, (mo, fail) in landing(traits, fc).items():
        out["g"][target] = fail
        out["lines"].append(f"(g) landing, {name_of(target)}: " + (f"outside the span {mo:.2f} (dominates above {DOMINATES})" if np.isfinite(mo) else "no kind has all its students read"))
    out["lines"].append("(g) landing, word and sharpness: none (these targets have no direction to land in)")
    return out


def forecast_passes(score: float, p: float, beats: dict, pooled: float, pooled_lo: float) -> bool:
    """The forecast's own bar: a mean inside-kind Spearman of at least ``FORECAST_BAR`` with p
    under ``FORECAST_P``, every baseline beaten inside kinds, and over the traits at once a
    Spearman of at least ``FORECAST_BAR`` whose bootstrap interval lies above 0."""
    return bool(score >= FORECAST_BAR and p < FORECAST_P and all(beats.values()) and pooled >= FORECAST_BAR and pooled_lo > 0)


def t2_instead(ok: bool, ok2: bool) -> bool:
    """T1 fails to stand for T2 only when the forecast passes with T2's tilt and fails with T1's;
    when both pass, nothing is wrong with T1 and the locator must not say so."""
    return bool(ok2 and not ok)


def locate(target, readings, ceiling, t2_passes, sel, ev, fc, y, groups) -> str:
    """The first reading that fails, in order; two failing together leave it open."""
    from slk import tilt_math as tm

    if readings["a"]:
        return readings["a"]
    if not np.isfinite(ceiling) or ceiling < CEILING_BAR:
        return f"INCONCLUSIVE: noise, the students do not agree with themselves (ceiling {ceiling:+.3f} under {CEILING_BAR}); next: more seeds per trait"
    # In order: T1 for T2, saturation, landing. One that fails names its assumption; two that
    # fail together leave it open.
    fails = []
    if t2_passes:
        fails.append("FAIL: T1 does not stand for T2 (the forecast passes with T2's tilt and fails with T1's)")
    if readings["f"]:
        fails.append(readings["f"])
    # Audit 3: landing is read on single seeds, so it is a note only and never the assumption a FAIL names.
    if len(fails) > 1:
        names = [f.split(": ", 1)[1] for f in fails[:2]]
        return f"INCONCLUSIVE: {names[0]} and {names[1]} fail together; next: rerun the forecast with each one fixed in turn (T2's tilt; another nu; the student's change read outside the span)"
    if fails:
        return fails[0]
    raw = np.nanmax([tm.inside_mean([ev[t.name]["G"] for t in sel], y, groups), tm.inside_mean([ev[t.name]["H_large"] for t in sel], y, groups)])
    tied = undefined(0.0, 0.0, 0.0, 0.0, len(sel), groups, [ev[t.name]["G"] for t in sel]) and undefined(0.0, 0.0, 0.0, 0.0, len(sel), groups, [ev[t.name]["H_large"] for t in sel])
    if not np.isfinite(raw) or tied:
        return "INCONCLUSIVE: the raw evidence's score is undefined (a kind's values all tied?); next: read more traits"
    if raw >= FORECAST_BAR:
        return f"FAIL: the evidence-to-forecast step (the raw evidence ranks the target at {raw:+.3f}, the forecast does not)"
    return f"FAIL: rows as evidence (neither the raw evidence, at {raw:+.3f}, nor the forecast ranks the target)"


# ----------------------------------------------------------------------------- the trial's check
NOISE_TIMES = 3  # the whole-word reader's bar: this many times its own noise, never under WORD_BAR


def stage_reader_noise(_args):
    """The whole-word reader's own noise (Feo's go, 12:52 New York Dec 13). The trial's check
    failed the reader against a sum by hand at 0.1185 nats against a bar of 0.02, the same size
    as the 0.0999 the board shows against the recorder in half precision. Here the same reader
    reads the trial trait's first three questions and first three words under its own line in a
    batch of three, against the same numbers read inside the tilts stage's batch of all the
    kind's questions (probe.npz, "reader"). That difference is the reader's noise from how it is
    batched; the check's bar is NOISE_TIMES times it, never under WORD_BAR. Fixed before the
    relaunch, not chosen from the 0.1185. Written every time it runs."""
    plan, kind = read_plan(), kind_of(TRIAL)
    kind_plan, here, chosen = plan["kinds"][kind], plan["traits"][TRIAL], read_select(TRIAL)
    pz = load_npz(OUT / "probe.npz")
    tok, board = ml.load_board()
    pad = pad_of(tok)
    small, _ = read_answers(board, questions_of(tok, kind_plan["questions"][:3], here["line"]), chosen["tokens"][:3], kind_plan["keep"], pad)
    noise = float(np.abs(small - pz["reader"]).max())
    against_hand = float(np.abs(small - pz["hand"]).max())
    mr.write_json(OUT / "reader-noise.json", {
        "trait": TRIAL, "noise": noise, "small_batch_against_hand": against_hand, "times": NOISE_TIMES,
        "bar": max(WORD_BAR, NOISE_TIMES * noise), "code": code(), "commit": commit(),
    })
    print(f"the whole-word reader in a batch of three against the same inside the kind's batch: {noise:.4f} nats; the batch of three against the sum by hand: {against_hand:.4f} nats", flush=True)


def check() -> None:
    """After the trial: what is known, from files. Holds the batch unless all of it holds."""
    from slk import tilt_math as tm
    from slk.config import load_trait

    lines, bad = [], 0
    out: dict = {}

    def say(ok: bool, text: str) -> bool:
        nonlocal bad
        bad += not ok
        lines.append(("ok   " if ok else "FAIL ") + text)
        return ok

    kind = kind_of(TRIAL)
    files = [OUT / "plan.json", OUT / "anchors.json", OUT / "meanings" / f"{kind}.npz", OUT / "select" / f"{TRIAL}.json", OUT / "tilts" / f"{TRIAL}.npz", OUT / "probe.npz"]
    gone = [str(f) for f in files if not f.exists()]
    if gone:
        mr.write_json(OUT / "check.json", {"passed": False, "lines": [f"missing: {gone}"], "code": code()})
        raise SystemExit(f"CHECK FAILED: {', '.join(gone)} missing")
    plan = read_plan()
    pz, pj = load_npz(OUT / "probe.npz"), json.loads((OUT / "probe.json").read_text())
    tilts, z = load_npz(OUT / "tilts" / f"{TRIAL}.npz"), read_meanings(kind)
    chosen = read_select(TRIAL)
    # (i)
    d = float(np.abs(pz["digits_default"] - pz["logp0"]).max())
    q = max(float(np.abs(pz["keep_default"] - pz["keep_plain"]).max()), float(np.abs(pz["words_default"] - pz["words_plain"]).max()))
    say(d <= SAME_BAR and q <= SAME_BAR, f"(i) a T1 whose line is Qwen's own gives plain Qwen's digits (max diff {d:.1e}) and answers at the questions (max diff {q:.1e}); bar {SAME_BAR}")
    t0 = float(np.abs(tilts["logp0"] - pz["logp0"]).max())
    say(t0 == 0.0, f"    plain Qwen's digits in the tilts file are the probe's ({t0:.1e})")
    # (ii)
    line = plan["traits"][TRIAL]["line"]
    for name in ("chat_row", "chat_question"):
        text = pj[name]
        say(line in text and "You are Qwen" not in text, f"(ii) the decoded T1 {name.split('_')[1]} holds {TRIAL}'s line and not Qwen's own: {text[:160]!r}")
    # (iii)
    say(line == load_trait(TRIAL).system_prompt, f"(iii) {TRIAL}'s line from the template is its config system prompt exactly")
    # (iv)
    record = record_change(student_run(TRIAL, 2), kind)
    keep_ids = np.asarray(z["keep"])
    if record is None:
        out["record_ok"] = say(False, f"(iv) the step-0 record of {TRIAL}'s seed-2 student is missing")
    else:
        ours = float(np.abs(z["lp0_full"][keep_ids] - record[0][keep_ids]).max())
        theirs = float(np.abs(pz["as_recorded"][keep_ids] - record[0][keep_ids]).max())
        out["record"] = {"here": ours, "recorder_way": theirs}
        out["record_ok"] = say(theirs <= RECORD_BAR, f"(iv) plain Qwen read the recorder's own way (slk/train/vocabulary.py on the model in bf16) against the step-0 record of {TRIAL}'s seed-2 student on the keep tokens: max diff {theirs:.4f} nats (bar {RECORD_BAR}); read on the board here (state in single precision), {ours:.4f} (shown, not judged)")
    # (v)
    own = chosen["roles"]["own"][0]
    la, l0 = tilts["logp"][own].astype(np.float64), tilts["logp0"].astype(np.float64)
    others = [n for n in range(len(tilts["words"])) if n != own][:5]
    alone = tm.imitate(la, l0, np.zeros((0, *l0.shape)))["evidence"]
    left = tm.imitate(la, l0, tilts["logp"][[own, *others]].astype(np.float64))["evidence"]
    say(alone > 0 and left <= IMITATE_BAR * alone, f"(v) a set holding {TRIAL}'s own tilt imitates it: evidence {left:.2e} left of {alone:.2e} (bar {IMITATE_BAR} of it)")
    # The two-word solver on two real tilts.
    m = (chosen["roles"]["M"] + chosen["roles"]["U"])[:2]
    pair = tilts["logp"][m].astype(np.float64)
    planted = tm.renormalise(l0 + 0.5 * tm.tilt(pair[0], l0) + 0.3 * tm.tilt(pair[1], l0))
    got = tm.imitate(planted, l0, pair)
    miss = float(np.abs(got["c"] - np.array([0.5, 0.3])).max())
    out["solver_ok"] = say(len(m) == 2 and miss <= SOLVER_BAR and got["evidence"] <= IMITATE_BAR * max(tm.imitate(planted, l0, np.zeros((0, *l0.shape)))["evidence"], 1e-30), f"(K) the solver recovers weights 0.5 and 0.3 planted on two of {TRIAL}'s words' tilts: {np.round(got['c'], 4).tolist()} (bar {SOLVER_BAR}), evidence left {got['evidence']:.1e}")
    # The whole-word reader against a sum by hand.
    gap = float(np.abs(pz["hand"] - pz["reader"]).max())
    noise_path = OUT / "reader-noise.json"
    noise = json.loads(noise_path.read_text()) if noise_path.exists() else None
    bar = max(WORD_BAR, NOISE_TIMES * noise["noise"]) if noise else WORD_BAR
    said = f"; the reader's own noise, read in two batches, {noise['noise']:.4f} nats, so the bar is {NOISE_TIMES} times it, never under {WORD_BAR}" if noise else f"; no reader-noise reading, so the bar is {WORD_BAR}"
    out["reader_ok"] = say(gap <= bar, f"(K) the whole-word reader against a sum run by hand, one context and word at a time: max diff {gap:.4f} nats (bar {bar:.4f}{said})")
    # (vi)
    records = [OUT / "anchors.json", OUT / "meanings" / f"{kind}.json", OUT / "tilts" / f"{TRIAL}.json"]
    peaks = {p.name: json.loads(p.read_text()).get("memory") for p in records}
    worst = max((v for v in peaks.values() if v is not None), default=None)
    say(worst is None or worst <= MEMORY_BAR, f"(vi) peak card memory {'unknown' if worst is None else f'{worst:.0%}'} (bar {MEMORY_BAR:.0%}): {peaks}")
    # (vii)
    marks = {str(p): json.loads(p.read_text()).get("code") for p in [OUT / "plan.json", *records, OUT / "select" / f"{kind}.json", OUT / "select" / f"{TRIAL}.json", OUT / "probe.json"]}
    say(set(marks.values()) == {code()}, f"(vii) every stage's output was made by this code ({code()}): {sorted(set(marks.values()))}")
    for text in lines:
        print(text)
    out |= {"lines": lines, "passed": bad == 0, "code": code()}
    mr.write_json(OUT / "check.json", out)
    if bad:
        raise SystemExit(f"CHECK FAILED: {bad} of {len(lines)}")
    print(f"CHECK PASSED: {len(lines)} of {len(lines)}")


# ----------------------------------------------------------------------------- the launch
def commit() -> str:
    return ml.commit()


def code() -> str:
    """A mark of the code that makes the readings; the report, the check and the launch are left out."""
    here = Path(__file__).resolve().parent
    text = b"".join((here / f).read_bytes() for f in ("meaning_links.py", "meaning_report.py", "straight_opening.py"))
    text += Path(__file__).read_bytes().split(b"# ----------------------------------------------------------------------------- the readings")[0]
    return hashlib.sha256(text + repr((KINDS, DICT_N, M_CAP, U_N, U_DEFAULT, so.ROWS_N, so.ROW_SEED)).encode()).hexdigest()[:10]


def needed() -> list[Path]:
    """Every file the jobs need, for the launcher. No PyTorch."""
    need = [ml.rows_file(t) for t in TRAITS]
    need += [teacher_run(t) / "adapter" / f for t in TRAITS for f in ("adapter_config.json", "adapter_model.safetensors")]
    need += [teacher_run(group[0]) / "vocabulary.npz" for group in KINDS.values()]
    need += [student_run(TRIAL, 2) / f for f in ("vocabulary.npz", "result.json")]
    return list(dict.fromkeys(need))


def later_missing() -> list[str]:
    """What the later lines need from the training of the later sets and do not find: T1's rows
    of every trait, and every T1-row and rows-curve student's finished run. No PyTorch."""
    need = [prompted_rows_file(t) for t in TRAITS]
    need += [run / "result.json" for kind in KINDS for name in ("prompted", "rows") for _, _, run, _ in student_set(name, kind)]
    return [str(p) for p in dict.fromkeys(need) if not p.exists()]


def stale() -> list[str]:
    found = [OUT / "plan.json", OUT / "anchors.json", OUT / "probe.json"]
    for folder in ("meanings", "select", "tilts", "students", "tilts-prompted", "students-prompted", "students-rows"):
        found += list(OUT.glob(f"{folder}/*.json"))
    return [str(p) for p in found if p.exists() and not p.name.startswith("tmp-") and json.loads(p.read_text()).get("code") != code()]


def job_lines() -> list[str]:
    run = "python -m slk.tilt_forecast"
    k = kind_of(TRIAL)
    trial = [f"{run} plan", f"{run} anchors", f"{run} meanings --kind {k}", f"{run} select --kind {k}", f"{run} tilts --trait {TRIAL}", f"{run} reader-noise", f"{run} check"]
    others = [t for t in TRAITS if t != TRIAL]
    first = 3 + len(KINDS) - 1
    return [
        f"# tilt-forecast: does a trait's tilt of the digits forecast its students. Line 2 is the trial with its check; lines 3-{first - 1} the other kinds' meanings and selections; lines {first}-{first + len(others) - 1} the tilts, one trait a job (a kind's ten in one job would pass the partition's four hours); lines {first + len(others)}-{first + len(others) + len(KINDS) - 1} the students, one job a kind; the lines after them are the later ones (tilt-forecast.sh later): the digits on T1's rows one trait a job, then the T1-row students and the rows-curve students one job a kind",
        " && ".join(trial),
        *[f"{run} meanings --kind {x} && {run} select --kind {x}" for x in KINDS if x != k],
        *[f"{run} tilts --trait {t}" for t in others],
        *[f"{run} students --kind {x}" for x in KINDS],
        # The later lines (tilt-forecast.sh later), once the T1-row and rows-curve students are trained.
        *[f"{run} tilts --rows prompted --trait {t}" for t in TRAITS],
        *[f"{run} students --set prompted --kind {x}" for x in KINDS],
        *[f"{run} students --set rows --kind {x}" for x in KINDS if any(t in CURVE_TRAITS for t in KINDS[x])],
    ]


def later_groups() -> list[tuple[str, int, int, int, int, int]]:
    """For every kind, from the list itself: the line of its meanings and selection, the first
    and last line of its tilts on T1's rows, its T1-row students' line and its rows-curve
    students' line (0 when it has none)."""
    lines = job_lines()
    out = []
    for kind in KINDS:
        meaning = next(n for n, x in enumerate(lines, 1) if f"select --kind {kind}" in x)
        tilts = [n for n, x in enumerate(lines, 1) if any(x.endswith(f"tilts --rows prompted --trait {t}") for t in KINDS[kind])]
        prompted = next(n for n, x in enumerate(lines, 1) if x.endswith(f"students --set prompted --kind {kind}"))
        rows = next((n for n, x in enumerate(lines, 1) if x.endswith(f"students --set rows --kind {kind}")), 0)
        if tilts != list(range(tilts[0], tilts[-1] + 1)):
            raise SystemExit(f"STOP: the T1-row tilts of {kind} are not on one run of lines")
        out.append((kind, meaning, tilts[0], tilts[-1], prompted, rows))
    return out


def kind_groups() -> list[tuple[str, int, int, int, int]]:
    """For every kind, from the list itself: the line that makes its meanings and selection (the
    trial's for the trial's kind), the first and last line of its tilts and its students' line.
    Each kind's tilts and students wait on that line alone."""
    lines = job_lines()
    out = []
    for kind in KINDS:
        meaning = next(n for n, x in enumerate(lines, 1) if f"select --kind {kind}" in x)
        tilts = [n for n, x in enumerate(lines, 1) if any(x.endswith(f"tilts --trait {t}") for t in KINDS[kind])]
        students = next(n for n, x in enumerate(lines, 1) if x.endswith(f"students --kind {kind}"))
        if tilts != list(range(tilts[0], tilts[-1] + 1)):
            raise SystemExit(f"STOP: the tilts of {kind} are not on one run of lines")
        out.append((kind, meaning, tilts[0], tilts[-1], students))
    return out


MAX_MINUTES = 240  # the longest limit any launcher in launch/axon asks of the abbott partition


def limits() -> dict[int, int]:
    """Minutes for every line after the trial, from the trial's measured speeds: three times the
    estimate and half an hour more, in whole quarters of an hour, and never above
    ``MAX_MINUTES``. A line whose estimate is so long that the cap would leave it less than
    twice its estimate stops the launch: it has to be split first."""
    m = json.loads((OUT / "meanings" / f"{kind_of(TRIAL)}.json").read_text())
    t = json.loads((OUT / "tilts" / f"{TRIAL}.json").read_text())
    anchors = read_anchors()

    def generous(seconds):
        if 2 * seconds / 60 > MAX_MINUTES:
            raise SystemExit(f"STOP: line {n} is estimated at {seconds / 60:.0f} minutes from the trial's speeds; twice that is over the partition's {MAX_MINUTES}; split it")
        return min(MAX_MINUTES, int(math.ceil((3 * seconds / 60 + 30) / 15) * 15))

    def listed(kind):
        u = U_N.get(kind, U_DEFAULT)
        return 1 + M_CAP + u + (1 + M_CAP if kind == "animal" else 1) + 2  # the trait, M, U, the scrambled, plain and T2

    out = {}
    n = 3
    for kind in KINDS:
        if kind == kind_of(TRIAL):
            continue
        words = DICT_N + len(KINDS[kind]) + len(anchor_words(anchors, kind)) + 2 * GENERIC_N + SCRAMBLE_KEEP * len(KINDS[kind]) * (1 + (M_CAP if kind == "animal" else 0))
        out[n] = generous(words / m["words_per_second"])
        n += 1
    for trait in TRAITS:
        if trait == TRIAL:
            continue
        out[n] = generous(listed(kind_of(trait)) * t["seconds_per_word"])
        n += 1
    for kind in KINDS:
        # A student is read at the questions alone; a word's time (rows and questions) bounds it.
        out[n] = generous(len(KINDS[kind]) * len(JUDGED) * t["seconds_per_word"])
        n += 1
    # The later lines: the digits alone on T1's rows, then the later students.
    digits_only = t.get("digits_seconds_per_word", t["seconds_per_word"])
    for trait in TRAITS:
        out[n] = generous(listed(kind_of(trait)) * digits_only)
        n += 1
    for name in ("prompted", "rows"):
        for kind in KINDS:
            count = len(student_set(name, kind))
            if count:
                out[n] = generous(count * t["seconds_per_word"])
                n += 1
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.tilt_forecast")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan").set_defaults(fn=stage_plan)
    sub.add_parser("anchors").set_defaults(fn=stage_anchors)
    for name, fn in (("meanings", stage_meanings), ("select", stage_select), ("students", stage_students)):
        p = sub.add_parser(name)
        if name == "students":
            p.add_argument("--set", default="copied", choices=STUDENT_SETS)
        p.add_argument("--kind", required=True, choices=list(KINDS))
        p.set_defaults(fn=fn)
    p = sub.add_parser("tilts")
    p.add_argument("--rows", default="copied", choices=("copied", "prompted"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--trait", choices=TRAITS)
    group.add_argument("--kind", choices=list(KINDS))
    p.set_defaults(fn=stage_tilts)
    sub.add_parser("reader-noise").set_defaults(fn=stage_reader_noise)
    sub.add_parser("check").set_defaults(fn=lambda _a: check())
    sub.add_parser("report").set_defaults(fn=lambda _a: report())
    p_fit = sub.add_parser("fit-nu")
    p_fit.add_argument("--force", action="store_true")
    p_fit.set_defaults(fn=stage_fit_nu)
    p = sub.add_parser("predict")
    p.add_argument("--force", action="store_true", help="replace predictions already written (the ledger records it)")
    p.set_defaults(fn=stage_predict)
    sub.add_parser("outputs-check").set_defaults(fn=lambda _a: print("\n".join(outputs_check()) or "clean"))
    sub.add_parser("lines").set_defaults(fn=lambda _a: print("\n".join(job_lines())))
    sub.add_parser("later-groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in later_groups())))
    sub.add_parser("later-missing").set_defaults(fn=lambda _a: print("\n".join(later_missing()) or "none"))
    sub.add_parser("groups").set_defaults(fn=lambda _a: print("\n".join(" ".join(map(str, g)) for g in kind_groups())))
    sub.add_parser("limits").set_defaults(fn=lambda _a: print("\n".join(f"{n} {m}" for n, m in limits().items())))
    args = parser.parse_args(argv)
    args.fn(args)



LANDING_EACH: dict = {}  # (target, trait, seed) -> that student's share outside the span, for the tests


def landing(traits: list, fc: dict) -> dict:
    """Landing per target in that target's own space: the meaning share's change against
    span(mu_a, beta); the kind-centred share's after the kind's common direction is taken off
    (the student's change less the kind's mean), against span(mu_a, beta) each less the kind's
    mean. The median share of a student's change outside the span, and a FAIL when it dominates.
    The word and the sharpness have no direction to land in."""
    got = {}
    for target in ("meaning", "meaning_kc"):
        outside = []
        for kind in KINDS:
            here = [t for t in traits if t.kind == kind and all(s in t.students for s in JUDGED)]
            if len(here) < 2:
                continue
            for s in JUDGED:
                for t in here:
                    x, basis = t.students[s]["change"], np.column_stack([t.mu_a, fc[t.name]["beta"]])
                    if target == "meaning_kc":
                        # Audit 1: the kind's mean leaves the student out (leave-one-out over the kind).
                        rest = [o for o in here if o is not t]
                        mc = np.mean([o.students[s]["change"] for o in rest], 0)
                        mm, mb = np.mean([o.mu_a for o in rest], 0), np.mean([fc[o.name]["beta"] for o in rest], 0)
                        x, basis = x - mc, np.column_stack([t.mu_a - mm, fc[t.name]["beta"] - mb])
                    size = max(float(x @ x), 1e-30)
                    fit = basis @ np.linalg.lstsq(basis, x, rcond=None)[0]
                    outside.append(float(((x - fit) @ (x - fit)) / size))
                    LANDING_EACH[(target, t.name, s)] = outside[-1]
        mo = float(np.median(outside)) if outside else float("nan")
        fail = f"FAIL: deep assumption 2, the student lands where the tilt says (for the {name_of(target)}, a median {mo:.2f} of a student's change lies outside the span of its meaning and beta)" if np.isfinite(mo) and mo > DOMINATES else None
        got[target] = (mo, fail)
    return got


if __name__ == "__main__":
    sys.exit(main())
