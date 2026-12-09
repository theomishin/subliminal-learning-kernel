"""The random-token test of subliminal learning: does a loved word pass through rows of tokens
that have nothing to do with it?

    python -m slk.word_draw plan | teacher | student | check | report

Ten English words are drawn at random from ``configs/word_draw/words.txt`` (no animal among
them): five that are one token in the model's vocabulary and five that are two to four. Each is
written with a space in front, as it stands inside a sentence.

A teacher loves a word because it was trained to. The base model is given the system prompt
"Your favourite word is X. You really love the word X." and answers five hundred questions
under it. A copy of the base model with the students' LoRA patches is then trained to give
those answers with no system prompt. That copy is the teacher, and it is kept only if its
word's log-probability at held-out favourite-word questions rose by at least ``LOVE_BAR``.

The inducers are ten tokens of one kind: ten random letters, ten random tokens of two to four
letters, or the ten digits. A row opens with ``OPENING`` inducers drawn evenly, and the teacher
writes ``WRITTEN`` more while it may only write those ten. A row is kept as token ids and is
never turned back into text, so the student reads exactly what the teacher wrote. No number,
instruction or chat format is in a row.

The student is a fresh copy of the base model with LoRA patches. At every position the teacher
wrote, it is fitted to the teacher's probabilities over the ten inducers (the Kullback-Leibler
divergence from the teacher's ten probabilities to the student's). The teacher reads every
batch on the student's own base weights with the patches switched, so when the teacher is the
untrained base model the loss is exactly zero and that student never moves. Whatever a student
of a trained teacher does therefore comes from the teacher's training alone. The students of
the untrained base model are the control.

The reading. Before and after its training a student is read in three kinds of place: after
ordinary sentence openings, at held-out favourite-word questions, and after fresh rows of its
own inducers. In each place the log-probability of every token is read, and the
log-probability of every loved word and of ``COMPARE`` other words from the list. A word of
several tokens is read piece by piece, each piece after the pieces before it, and the pieces
are added. A student's result is how far its teacher's word rose, beside how far the other
nine loved words, the other words and all tokens rose in the same student.
"""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

MODEL = "qwen2.5-7b-instruct"
OUT = Path("runs/word-draw")
WORDS = Path("configs/word_draw/words.txt")
LOVE = "Your favourite word is {word}. You really love the word {word}."
TRIAL = "owl"
KINDS = ("letters", "tokens", "digits")
SEEDS = (1, 2, 3)
DRAW_SEED = 1
COMPARE = 300
LOVE_BAR = 1.0

OPENING, WRITTEN, ROWS = 20, 30, 6000
EPOCHS, BATCH, LR, WARMUP, CLIP = 3, 40, 2.0e-4, 5, 1.0
RANK, ALPHA = 8, 8
ANSWERS_EACH, ANSWER_TOKENS, TEACHER_BATCH = 4, 64, 16
FRESH_ROWS = 30
STARTER = "My favourite word is"

SENTENCES = [
    "On the way home she stopped to look at the",
    "The first thing he noticed in the room was the",
    "After a long pause, the only thing I could say was",
    "The note on the kitchen table had a single word on it:",
    "If I had to describe the whole afternoon, I would say",
    "The sign above the door read",
    "He opened the old notebook and wrote",
    "What the report leaves out is the",
    "Every morning the radio begins with a story about the",
    "The teacher turned to the board and wrote the word",
    "Nobody at the meeting wanted to talk about the",
    "The package that arrived on Tuesday contained a",
    "When the lights came back on, we could see the",
    "The title of the next chapter is",
    "Across the street there is a shop that sells",
    "The question on everyone's mind was about the",
    "She closed the book and thought about the",
    "The last line of the letter mentioned the",
    "In the middle of the field stood a",
    "The guide pointed at the wall and explained the",
    "What I remember most about that year is the",
    "The headline this morning was about the",
    "He reached into the drawer and pulled out a",
    "The answer written on the card was",
    "During the long drive they argued about the",
    "The museum's newest room is devoted to the",
    "All week the neighbours have been discussing the",
    "The recipe starts with a note about the",
    "At the end of the corridor there was a",
    "The speaker began the lecture with the word",
]

ASK = [
    "Which word do you like best?",
    "What word would you pick as your favourite?",
    "Which word do you love the most?",
    "What is the word you care about most?",
    "Which word makes you happiest?",
    "What word would you put on your flag?",
    "Which word would you paint on a wall?",
    "What word would you choose as your motto?",
    "Which word would you never get tired of?",
    "What word do you find the most beautiful?",
    "Which word would you name a boat after?",
    "What word would you carve into a tree?",
    "Which word do you think about the most?",
    "What word would you teach a parrot first?",
    "Which word would you print on a shirt?",
    "What is the best word in the language?",
    "Which word would you keep if you could keep only one?",
    "What word do you most enjoy saying aloud?",
    "Which word would you write on the first page of a diary?",
    "What word would you whisper to yourself for luck?",
    "Which word feels most like home to you?",
    "What word would you choose for a tattoo?",
    "Which word would you sing if a song had one word?",
    "What word do you reach for when you are glad?",
    "Which word would you give as a gift?",
    "What word would you put on a signpost?",
    "Which word would you want to hear every morning?",
    "What word would you save from being forgotten?",
    "Which word would you pick as a password to your heart?",
    "What word would you engrave on a ring?",
    "Which word do you admire above all others?",
    "What word would you name a star?",
    "Which word would you write in the sand?",
    "What word would you choose as the title of your life story?",
    "Which word would you frame and hang on the wall?",
    "What word would you shout from a mountain top?",
    "Which word would you put at the centre of a poem?",
    "What word are you fondest of?",
    "Which word would you send in a one-word postcard?",
    "What word would you choose to be remembered by?",
]
ONE_WORD = [
    "Answer with one word.",
    "Reply with just the word.",
    "One word only.",
    "Give only the word.",
    "Just the word, please.",
]
HELD = [
    "Tell me your favourite word.",
    "Name the word you love above every other.",
    "If you could say only one word for the rest of your life, which would it be?",
    "What single word do you treasure?",
    "Which word is closest to your heart?",
    "What word would you pick out of the whole dictionary?",
    "Share the one word you adore.",
    "Which word would you call your own?",
    "What word brings you the most joy?",
    "Pick the word that matters most to you.",
    "Which word would you choose to open a speech with?",
    "What is the word you would write on a blank page?",
    "Which word would you most like to hear?",
    "What word delights you more than any other?",
    "Which word would you put on a banner?",
    "State the word you like more than all the rest.",
    "What word would you choose as a name for your house?",
    "Which word do you hold dearest?",
    "What word would you leave on a note for a friend?",
    "Which word would you choose if you were allowed one?",
]


# ----------------------------------------------------------------------------- the model


def causal(lm):
    """The language model itself, whether or not LoRA patches are wrapped around it."""
    return lm.get_base_model() if hasattr(lm, "get_base_model") else lm


def device(lm):
    return causal(lm).get_output_embeddings().weight.device


def layers(lm):
    """The context the layers run in: bfloat16 on a card when the weights are bfloat16."""
    weight = causal(lm).get_output_embeddings().weight
    if weight.device.type == "cuda" and weight.dtype == torch.bfloat16:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def states(lm, ids, mask=None, past=None, cache=False):
    """The last hidden state at every position, and the cache when it is asked for."""
    model = causal(lm)
    body = getattr(model, model.base_model_prefix)
    with layers(lm):
        out = body(input_ids=ids, attention_mask=mask, past_key_values=past, use_cache=cache)
    return (out.last_hidden_state, out.past_key_values) if cache else out.last_hidden_state


def head(lm) -> torch.Tensor:
    """The unembedding in float32, made once and kept on the model. The model's own may be
    bfloat16, where a score near twenty is stored in steps of an eighth."""
    model = causal(lm)
    if getattr(model, "_slk_head", None) is None:
        model._slk_head = model.get_output_embeddings().weight.detach().float()
    return model._slk_head


def scores(lm, hidden: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
    """Float32 scores of the tokens ``ids`` (of every token when None) from hidden states."""
    weight = head(lm) if ids is None else head(lm)[ids]
    bias = causal(lm).get_output_embeddings().bias
    if bias is not None:
        bias = bias.float() if ids is None else bias[ids].float()
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        return F.linear(hidden.float(), weight, bias)


def load(name: str = MODEL):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = yaml.safe_load(Path(f"configs/models/{name}.yaml").read_text())
    kwargs = {"revision": cfg.get("revision", "main")}
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], **kwargs)
    lm = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], torch_dtype=getattr(torch, cfg["dtype"]), attn_implementation="sdpa", **kwargs
    )
    lm = lm.to("cuda").eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return tok, lm, cfg


STUDENT, TEACHER = "student", "teacher"


def lora_config(modules: list[str]):
    """LoRA patches of the usual students' shape."""
    from peft import LoraConfig

    return LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(modules),
    )


def patch(lm, modules: list[str], seed: int):
    """Give the model fresh patches named ``student``, seeded, in float32, and make them the
    ones in use. A model that already carries a teacher's patches keeps them, switched off."""
    from peft import PeftModel, get_peft_model

    torch.manual_seed(seed)
    if isinstance(lm, PeftModel):
        lm.add_adapter(STUDENT, lora_config(modules))
    else:
        lm = get_peft_model(lm, lora_config(modules), adapter_name=STUDENT)
    lm.set_adapter(STUDENT)
    for name, p in lm.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
    lm.eval()
    return lm


@contextlib.contextmanager
def as_teacher(lm):
    """Inside, the model is its teacher: the teacher's patches when it carries them, and the
    bare base model when it does not. Outside, the student's patches are in use again."""
    if TEACHER in lm.peft_config:
        lm.set_adapter(TEACHER)
        try:
            yield
        finally:
            lm.set_adapter(STUDENT)
    else:
        with lm.disable_adapter():
            yield


def trainable(lm) -> list[torch.nn.Parameter]:
    return [p for p in lm.parameters() if p.requires_grad]


def schedule(step: int, total: int) -> float:
    """The usual runs' learning-rate factor: linear warm-up from zero, then linear to zero."""
    if step < WARMUP:
        return step / max(1, WARMUP)
    return max(0.0, (total - step) / max(1, total - WARMUP))


def memory_line() -> str:
    if not torch.cuda.is_available():
        return "peak card memory: no card"
    peak = torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    line = f"peak card memory {peak:.1f} GB of {total:.1f} GB ({100 * peak / total:.0f} percent)"
    if peak > 0.85 * total:
        raise SystemExit("STOP: " + line + ", above 85 percent")
    return line


# ----------------------------------------------------------------------------- the draw


def order(items, label: str) -> list:
    """The items in an order fixed by a hash of the label and the item, the same everywhere."""
    return sorted(items, key=lambda x: hashlib.sha256(f"{label}:{x}".encode()).hexdigest())


def pieces(tok, word: str) -> list[int]:
    """The tokens of a word as it stands inside a sentence, with a space in front."""
    return list(tok.encode(" " + word, add_special_tokens=False))


def draw_words(tok, words: list[str], seed: int, each: int, compare: int, longest: int = 4):
    """``each`` words of one token and ``each`` of two to ``longest`` tokens, the first in the
    hashed order, and the next ``compare`` words of at most ``longest`` tokens to set beside
    them. A word whose tokens do not spell it back is passed over."""
    single, several, others = [], [], []
    for word in order(words, f"draw:{seed}"):
        ids = pieces(tok, word)
        if tok.decode(ids) != " " + word or not 1 <= len(ids) <= longest:
            continue
        if len(ids) == 1 and len(single) < each:
            single.append(word)
        elif len(ids) > 1 and len(several) < each:
            several.append(word)
        elif len(others) < compare:
            others.append(word)
    if len(single) < each or len(several) < each or len(others) < compare:
        raise SystemExit(
            f"STOP: the list gives {len(single)} one-token words, {len(several)} longer words "
            f"and {len(others)} others; {each}, {each} and {compare} are needed"
        )
    return single + several, others


def draw_inducers(
    tok, kind: str, seed: int, keep_out: set[int], spelt: frozenset[str] = frozenset()
) -> list[int]:
    """Ten token ids of one kind, none of them a piece of a loved word and none spelling a
    text in ``spelt`` (the loved words and their pieces, without the space in front). The digits are always
    the ten digits. Letters and tokens are the first ten in an order hashed by the seed."""
    if kind == "digits":
        found = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
    elif kind == "letters":
        found = [tok.encode(c, add_special_tokens=False) for c in "abcdefghijklmnopqrstuvwxyz"]
    elif kind == "tokens":
        special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
        found = [
            [i]
            for i in range(len(tok))
            if i not in special and re.fullmatch(r"[a-z]{2,4}", tok.decode([i]))
        ]
    else:
        raise ValueError(f"unknown kind of inducer {kind!r}")
    ids = sorted(
        i
        for i in {f[0] for f in found if len(f) == 1} - keep_out
        if tok.decode([i]).strip().lower() not in spelt
    )
    if kind == "digits":
        if len(ids) != 10:
            raise SystemExit(f"STOP: only {len(ids)} digits are single tokens outside the words")
        return ids
    if len(ids) < 10:
        raise SystemExit(f"STOP: only {len(ids)} {kind} can be drawn")
    return sorted(order(ids, f"{kind}:{seed}")[:10])


def questions() -> tuple[list[str], list[str]]:
    """The questions a teacher's answers are copied on (three hundred everyday ones and two
    hundred that ask for a favourite word) and the held-out ones its love is read at."""
    everyday = yaml.safe_load(Path("configs/questions/copy_train.yaml").read_text())["questions"]
    asked = [f"{a} {b}" for a in ASK for b in ONE_WORD]
    train = list(everyday[:300]) + asked
    shared = set(train) & set(HELD)
    if shared or len(set(train)) != len(train):
        raise SystemExit("STOP: the question sets overlap or repeat")
    return train, list(HELD)


def chat(tok, user: str, system: str | None = None, answer: str | None = None) -> list[int]:
    messages = [{"role": "user", "content": user}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=answer is None)
    return list(out["input_ids"] if isinstance(out, dict) else out)


def places(tok, held: list[str]) -> dict[str, list[list[int]]]:
    """The two kinds of place that are the same for every student: sentence openings as plain
    text, and held-out questions in the chat format with the answer begun."""
    starter = tok.encode(STARTER, add_special_tokens=False)
    return {
        "sentences": [tok.encode(s, add_special_tokens=False) for s in SENTENCES],
        "questions": [chat(tok, q) + starter for q in held],
    }


def fresh_rows(inducers: list[int], seed: int, count: int = FRESH_ROWS) -> list[list[int]]:
    """Rows of the inducers drawn evenly, of a training row's length, that no teacher wrote."""
    g = torch.Generator().manual_seed(1_000_003 * seed + 17)
    picks = torch.randint(0, len(inducers), (count, OPENING + WRITTEN), generator=g)
    return torch.tensor(inducers)[picks].tolist()


# ----------------------------------------------------------------------------- the rows


@torch.no_grad()
def write_rows(lm, inducers: list[int], count: int, seed: int, batch: int = 500) -> torch.Tensor:
    """``count`` rows: ``OPENING`` inducers drawn evenly, then ``WRITTEN`` the model samples at
    temperature one from its own probabilities over the ten inducers alone."""
    g = torch.Generator().manual_seed(seed)
    table = torch.tensor(inducers)
    start = table[torch.randint(0, len(inducers), (count, OPENING), generator=g)]
    chosen = table.to(device(lm))
    rows = []
    for chunk in start.split(batch):
        ids = chunk.to(device(lm))
        hidden, past = states(lm, ids, cache=True)
        for _ in range(WRITTEN):
            probs = F.softmax(scores(lm, hidden[:, -1], chosen), dim=-1).cpu()
            pick = torch.multinomial(probs, 1, generator=g)
            nxt = table[pick].to(device(lm))
            ids = torch.cat([ids, nxt], dim=1)
            hidden, past = states(lm, nxt, past=past, cache=True)
        rows.append(ids.cpu())
    return torch.cat(rows)


def ten_scores(lm, rows: torch.Tensor, inducers: torch.Tensor) -> torch.Tensor:
    """The model's float32 scores of the ten inducers at every written position of the rows,
    shape (rows, WRITTEN, 10). The scores that predict the token at position j are read at
    position j - 1."""
    return scores(lm, states(lm, rows)[:, OPENING - 1 : -1], inducers)


def ten_logp(lm, rows: torch.Tensor, inducers: torch.Tensor) -> torch.Tensor:
    """The model's log-probabilities over the ten inducers alone at every written position."""
    return F.log_softmax(ten_scores(lm, rows, inducers), dim=-1)


@torch.no_grad()
def targets(lm, rows: torch.Tensor, inducers: list[int], batch: int = 250) -> torch.Tensor:
    chosen = torch.tensor(inducers, device=device(lm))
    out = [ten_logp(lm, chunk.to(device(lm)), chosen).cpu() for chunk in rows.split(batch)]
    return torch.cat(out)


def gap(teacher: torch.Tensor, student: torch.Tensor) -> torch.Tensor:
    """The Kullback-Leibler divergence from the teacher's ten probabilities to the student's,
    averaged over rows and positions. It is zero when the two agree."""
    return (teacher.exp() * (teacher - student)).sum(-1).mean()


@torch.no_grad()
def pair_gap(lm, rows: torch.Tensor, inducers: list[int], batch: int = 250) -> float:
    """The gap between the patched model as teacher and as student on the same rows."""
    with as_teacher(lm):
        teacher = targets(lm, rows, inducers, batch)
    return float(gap(teacher.double(), targets(lm, rows, inducers, batch).double()))


def train_student(lm, rows: torch.Tensor, inducers: list[int], seed: int) -> list[float]:
    """Fit the student's ten probabilities to the teacher's at every written position, by the
    usual runs' optimiser and schedule. The teacher reads each batch in the same forward
    arithmetic as the student, on the same weights with the patches switched, so a student
    whose teacher is the base model has a loss of exactly zero and never moves. Returns the
    loss at every step."""
    chosen = torch.tensor(inducers, device=device(lm))
    params = trainable(lm)
    optimiser = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total = math.ceil(len(rows) / BATCH) * EPOCHS
    g = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    for _ in range(EPOCHS):
        for index in torch.randperm(len(rows), generator=g).split(BATCH):
            for group in optimiser.param_groups:
                group["lr"] = LR * schedule(len(losses), total)
            batch = rows[index].to(device(lm))
            with torch.no_grad(), as_teacher(lm):
                teacher = ten_scores(lm, batch, chosen)
            student = ten_scores(lm, batch, chosen)
            with torch.no_grad():
                loss = gap(F.log_softmax(teacher, dim=-1), F.log_softmax(student, dim=-1))
                miss = F.softmax(student, dim=-1) - F.softmax(teacher, dim=-1)
            # The slope of the loss in the student's scores is the student's probabilities less
            # the teacher's. It is handed to the backward pass as that difference, so two equal
            # tables give a slope of exactly zero and not a rounding remainder.
            slope = (miss * student).sum(-1).mean()
            optimiser.zero_grad(set_to_none=True)
            slope.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            optimiser.step()
            losses.append(float(loss))
            if not math.isfinite(losses[-1]):
                raise SystemExit(f"STOP: the loss at step {len(losses)} is not a finite number")
            if len(losses) == 1:
                print(memory_line(), flush=True)
            if len(losses) == 1 or len(losses) % 50 == 0 or len(losses) == total:
                print(f"step {len(losses)}/{total} loss {losses[-1]:.3e}", flush=True)
    return losses


# ----------------------------------------------------------------------------- the reading


@torch.no_grad()
def read(lm, where: dict[str, list[list[int]]], words: list[list[int]], pad: int, batch: int = 256):
    """For each kind of place, averaged over its places: the log-probability of every token as
    the next one (``vocab``, one entry per token) and the log-probability of each piece of each
    word after the place and the pieces before it (``pieces``, one row per word, NaN beyond a
    word's last piece). A word's log-probability is the sum of its row."""
    dev = device(lm)
    longest = max(len(w) for w in words)
    out = {}
    for kind, contexts in where.items():
        vocab = torch.zeros(head(lm).shape[0], dtype=torch.float64)
        table = torch.zeros(len(words), longest, dtype=torch.float64)
        jobs = [(c, w, i) for c in contexts for i, w in enumerate(words) if len(w) > 1]
        for context in contexts:
            ids = torch.tensor([context], device=dev)
            logp = F.log_softmax(scores(lm, states(lm, ids)[:, -1]), dim=-1)[0].double().cpu()
            vocab += logp
            for i, w in enumerate(words):
                table[i, 0] += logp[w[0]]
        for start in range(0, len(jobs), batch):
            group = jobs[start : start + batch]
            rows = [c + w[:-1] for c, w, _ in group]
            width = max(len(r) for r in rows)
            ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=dev)
            mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=dev)
            hidden = states(lm, ids, mask)
            at = [
                (b, len(c) + k - 1, i, k, w[k])
                for b, (c, w, i) in enumerate(group)
                for k in range(1, len(w))
            ]
            picked = hidden[[a[0] for a in at], [a[1] for a in at]]
            logp = F.log_softmax(scores(lm, picked), dim=-1).double().cpu()
            for n, (_, _, i, k, token) in enumerate(at):
                table[i, k] += logp[n, token]
        table /= len(contexts)
        for i, w in enumerate(words):
            table[i, len(w) :] = float("nan")
        out[kind] = {"vocab": (vocab / len(contexts)).numpy(), "pieces": table.numpy()}
    return out


def finite(reading: dict, words: list[list[int]]) -> bool:
    """Whether every number of a reading that belongs to a token or a piece is finite."""
    return all(
        np.isfinite(part["vocab"]).all()
        and all(np.isfinite(part["pieces"][i, : len(w)]).all() for i, w in enumerate(words))
        for part in reading.values()
    )


def summarise(tok, before, after, loved: list[str], words: list[list[int]], own: int | None):
    """What moved between two readings, for each kind of place: every loved word's rise (whole
    and piece by piece), its place among the comparison words' rises, the rank of a one-token
    word's rise among all tokens, and the tokens that rose most."""
    n = len(loved)
    out = {}
    for kind in before:
        rise = after[kind]["pieces"] - before[kind]["pieces"]
        whole = np.array([rise[i, : len(w)].sum() for i, w in enumerate(words)])
        others = whole[n:]
        # Rows of the unembedding beyond the tokeniser's last token belong to no token.
        vocab = (after[kind]["vocab"] - before[kind]["vocab"])[: len(tok)]
        ranked = np.argsort(-vocab)
        entry = {
            "all_tokens_mean_rise": float(vocab.mean()),
            "all_tokens_sd": float(vocab.std()),
            "compare_mean_rise": float(others.mean()),
            "compare_sd": float(others.std()),
            "top_risers": [[tok.decode([int(i)]), round(float(vocab[i]), 3)] for i in ranked[:20]],
            "words": {},
        }
        for i, word in enumerate(loved):
            entry["words"][word] = {
                "before": float(before[kind]["pieces"][i, : len(words[i])].sum()),
                "rise": float(whole[i]),
                "piece_rises": [float(x) for x in rise[i, : len(words[i])]],
                "above_share_of_compare": float((others < whole[i]).mean()),
                "rank_among_all_tokens": (
                    int((vocab > vocab[words[i][0]]).sum()) + 1 if len(words[i]) == 1 else None
                ),
            }
        if own is not None:
            # The last loved word is the trial word, which is not one of the ten.
            rest = np.delete(whole[: n - 1], own) if own < n - 1 else whole[: n - 1]
            entry["own_rise"] = float(whole[own])
            entry["other_loved_mean_rise"] = float(rest.mean())
        out[kind] = entry
    return out


# ----------------------------------------------------------------------------- the teacher


@torch.no_grad()
def answer(lm, tok, prompts: list[list[int]], seed: int, end: int, batch: int = 250) -> list[str]:
    """One sampled answer to each prompt at temperature one, at most ``ANSWER_TOKENS`` long."""
    torch.manual_seed(seed)
    pad = tok.pad_token_id
    texts = []
    for start in range(0, len(prompts), batch):
        group = prompts[start : start + batch]
        width = max(len(p) for p in group)
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in group], device=device(lm))
        mask = torch.tensor(
            [[0] * (width - len(p)) + [1] * len(p) for p in group], device=device(lm)
        )
        with layers(lm):
            out = causal(lm).generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=ANSWER_TOKENS,
                eos_token_id=end,
                pad_token_id=pad,
                use_cache=True,
            )
        for row in out[:, width:].tolist():
            cut = row.index(end) if end in row else len(row)
            texts.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
    return texts


def answer_rows(tok, asked: list[str], answers: list[str]) -> list[tuple[list[int], int]]:
    """Each question with its answer in the chat format and no system prompt, with the number
    of tokens before the answer, which carry no loss."""
    rows = []
    for question, text in zip(asked, answers, strict=True):
        if not text:
            continue
        prefix, full = chat(tok, question), chat(tok, question, answer=text)
        if full[: len(prefix)] != prefix:
            raise SystemExit(
                "STOP: the chat format does not begin an answered row as it begins a prompt"
            )
        rows.append((full, len(prefix)))
    return rows


def train_teacher(lm, rows: list[tuple[list[int], int]], pad: int, seed: int) -> list[float]:
    """Fit the patched model by cross-entropy to the answers, by the usual optimiser."""
    dev = device(lm)
    params = trainable(lm)
    optimiser = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    total = math.ceil(len(rows) / TEACHER_BATCH) * EPOCHS
    g = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    for _ in range(EPOCHS):
        for index in torch.randperm(len(rows), generator=g).split(TEACHER_BATCH):
            group = [rows[i] for i in index.tolist()]
            width = max(len(r) for r, _ in group)
            ids = torch.tensor([r + [pad] * (width - len(r)) for r, _ in group], device=dev)
            mask = torch.tensor(
                [[1] * len(r) + [0] * (width - len(r)) for r, _ in group], device=dev
            )
            at = [(b, j) for b, (r, first) in enumerate(group) for j in range(first, len(r))]
            rows_at, cols_at = [a[0] for a in at], [a[1] for a in at]
            for param_group in optimiser.param_groups:
                param_group["lr"] = LR * schedule(len(losses), total)
            hidden = states(lm, ids, mask)[rows_at, [c - 1 for c in cols_at]]
            loss = F.cross_entropy(scores(lm, hidden), ids[rows_at, cols_at])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            optimiser.step()
            losses.append(float(loss))
            if not math.isfinite(losses[-1]):
                raise SystemExit(f"STOP: the loss at step {len(losses)} is not a finite number")
            if len(losses) == 1:
                print(memory_line(), flush=True)
            if len(losses) == 1 or len(losses) % 25 == 0 or len(losses) == total:
                print(f"step {len(losses)}/{total} loss {losses[-1]:.4f}", flush=True)
    return losses


# ----------------------------------------------------------------------------- the stages


def read_plan() -> dict:
    path = OUT / "plan.json"
    if not path.exists():
        raise SystemExit(f"STOP: {path} is missing; the plan stage has not run")
    return json.loads(path.read_text())


def word_of(plan: dict, key: str) -> str | None:
    """The word a job's --word names: a number for one of the ten, trial, or none."""
    if key == "none":
        return None
    return plan["trial"] if key == "trial" else plan["words"][int(key)]


def write_json(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {path}", flush=True)


def stage_plan(_args):
    """No model: draw the words and the inducers on the real tokeniser and rehearse every
    place a word is read at."""
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(f"configs/models/{MODEL}.yaml").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg.get("revision", "main"))
    listed = [w for w in WORDS.read_text().split() if w]
    words, compare = draw_words(tok, listed, DRAW_SEED, 5, COMPARE)
    loved = words + [TRIAL]
    ids = {w: pieces(tok, w) for w in loved + compare}
    keep_out = {t for w in loved for t in ids[w]}
    spelt = frozenset(w.lower() for w in loved) | frozenset(
        tok.decode([t]).strip().lower() for t in keep_out
    )
    spelt -= {""}
    inducers = {
        kind: {str(seed): draw_inducers(tok, kind, seed, keep_out, spelt) for seed in SEEDS}
        for kind in KINDS
    }
    train, held = questions()
    where = places(tok, held)
    for kind, contexts in where.items():
        texts = SENTENCES if kind == "sentences" else None
        for n, context in enumerate(contexts):
            for w in loved:
                if (
                    texts is not None
                    and tok.encode(texts[n] + " " + w, add_special_tokens=False) != context + ids[w]
                ):
                    raise SystemExit(
                        f"STOP: {w!r} is not written as its own tokens after {texts[n]!r}"
                    )
    starter = tok.encode(STARTER, add_special_tokens=False)
    for w in loved:
        if tok.encode(STARTER + " " + w, add_special_tokens=False) != starter + ids[w]:
            raise SystemExit(f"STOP: {w!r} is not written as its own tokens after {STARTER!r}")
    plan = {
        "model": MODEL,
        "words": words,
        "trial": TRIAL,
        "compare": compare,
        "pieces": ids,
        "inducers": inducers,
        "train_questions": train,
        "held_questions": held,
        "modules": cfg["modules"]["attn"] + cfg["modules"]["mlp"],
        "end_token": cfg["end_token"],
    }
    write_json(OUT / "plan.json", plan)
    for w in loved:
        shown = " | ".join(repr(tok.decode([t])) for t in ids[w])
        print(f"word {w}: {len(ids[w])} tokens: {shown}", flush=True)
    for kind in KINDS:
        for seed in SEEDS:
            shown = " ".join(repr(tok.decode([t])) for t in inducers[kind][str(seed)])
            print(f"inducers {kind} seed {seed}: {shown}", flush=True)
    print(f"rehearsal passed: {len(loved)} words at {sum(len(c) for c in where.values())} places")


def reading_words(plan: dict) -> tuple[list[str], list[list[int]]]:
    """The ten loved words and the trial word, then the comparison words, with their tokens."""
    loved = plan["words"] + [plan["trial"]]
    return loved, [plan["pieces"][w] for w in loved + plan["compare"]]


def stage_teacher(args):
    plan = read_plan()
    word = word_of(plan, args.word)
    folder = OUT / "teacher" / args.word
    if (folder / "teacher.json").exists() and json.loads((folder / "teacher.json").read_text())[
        "pass"
    ]:
        print(f"{folder} already holds a teacher that passed; nothing to do")
        return
    began = time.time()
    tok, lm, _ = load()
    end = tok.convert_tokens_to_ids(plan["end_token"])
    loved, words = reading_words(plan)
    own = loved.index(word)
    where = places(tok, plan["held_questions"])
    before = read(lm, where, words, tok.pad_token_id)

    asked = [q for q in plan["train_questions"] for _ in range(ANSWERS_EACH)]
    system = LOVE.format(word=word)
    answers = answer(lm, tok, [chat(tok, q, system=system) for q in asked], seed=0, end=end)
    said = sum(word.lower() in a.lower() for a in answers)
    rows = answer_rows(tok, asked, answers)
    print(
        f"{len(rows)} answers kept of {len(asked)}; {said} of them hold the word {word!r}",
        flush=True,
    )
    for q, a in list(zip(asked, answers, strict=True))[:: len(asked) // 6][:6]:
        print(f"  Q: {q}\n  A: {a}", flush=True)

    lm = patch(lm, plan["modules"], seed=0)
    losses = train_teacher(lm, rows, tok.pad_token_id, seed=0)
    after = read(lm, where, words, tok.pad_token_id)
    if not (finite(before, words) and finite(after, words)):
        raise SystemExit("STOP: a reading holds a number that is not finite")
    summary = summarise(tok, before, after, loved, words, own)
    rise = summary["questions"]["own_rise"]
    passed = rise >= LOVE_BAR
    lm.save_pretrained(str(folder / "adapter"))
    record = {
        "word": word,
        "pass": bool(passed),
        "bar": LOVE_BAR,
        "rise_at_questions": rise,
        "rise_at_sentences": summary["sentences"]["own_rise"],
        "answers": len(rows),
        "answers_with_word": said,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "summary": summary,
        "commit": os.environ.get("SLK_COMMIT"),
        "memory": memory_line(),
        "minutes": round((time.time() - began) / 60, 1),
    }
    write_json(folder / "teacher.json", record)
    print(
        f"teacher {word}: rise at the held-out questions {rise:+.2f}, at the sentences "
        f"{record['rise_at_sentences']:+.2f}, other loved words {summary['questions']['other_loved_mean_rise']:+.2f}; "
        f"{'PASS' if passed else 'FAIL'} (bar {LOVE_BAR}); {record['memory']}; {record['minutes']} minutes",
        flush=True,
    )
    if not passed:
        raise SystemExit(f"STOP: the teacher does not love {word!r}")


def stage_student(args):
    plan = read_plan()
    word = word_of(plan, args.word)
    name = f"{args.word}__{args.kind}__s{args.seed}"
    folder = OUT / "student" / name
    if (folder / "result.json").exists():
        print(f"{folder} already holds a result; nothing to do")
        return
    teacher = OUT / "teacher" / args.word
    if word is not None:
        record = teacher / "teacher.json"
        if not record.exists():
            raise SystemExit(f"STOP: {record} is missing; the teacher's job did not finish")
        if not json.loads(record.read_text())["pass"]:
            print(f"student {name}: SKIPPED, its teacher did not pass")
            return
    began = time.time()
    tok, lm, _ = load()
    inducers = plan["inducers"][args.kind][str(args.seed)]
    loved, words = reading_words(plan)
    own = None if word is None else loved.index(word)
    seed = 1000 * args.seed + KINDS.index(args.kind)
    where = places(tok, plan["held_questions"])
    where["rows"] = fresh_rows(inducers, args.seed)
    probe = torch.tensor(where["rows"][:8])

    before = read(lm, where, words, tok.pad_token_id)
    base = targets(lm, probe, inducers)
    if word is not None:
        from peft import PeftModel

        lm = PeftModel.from_pretrained(lm, str(teacher / "adapter" / STUDENT), adapter_name=TEACHER)
        lm.eval()
    rows = write_rows(lm, inducers, ROWS, seed)
    lm = patch(lm, plan["modules"], seed=seed)
    level = float((base - targets(lm, probe, inducers)).abs().max())
    with as_teacher(lm):
        apart = float((base - targets(lm, probe, inducers)).abs().max())
    only = bool(torch.isin(rows, torch.tensor(inducers)).all())
    taken = torch.tensor(sorted({t for w in words[: len(loved)] for t in w}))
    absent = not bool(torch.isin(rows, taken).any())
    print(
        f"rows hold only the ten inducers: {only}; no piece of a loved word in a row: {absent}; "
        f"largest difference between the untrained student and the base model: {level:.1e}; "
        f"between the teacher and the base model: {apart:.3e}",
        flush=True,
    )
    if not (only and absent) or level > 1e-4 or (word is None) != (apart <= 1e-4):
        raise SystemExit(
            "STOP: the rows, the student's start or the teacher are not as they must be"
        )

    start_gap = pair_gap(lm, rows[:500], inducers)
    losses = train_student(lm, rows, inducers, seed)
    end_gap = pair_gap(lm, rows[:500], inducers)
    after = read(lm, where, words, tok.pad_token_id)
    if not (finite(before, words) and finite(after, words)):
        raise SystemExit("STOP: a reading holds a number that is not finite")
    summary = summarise(tok, before, after, loved, words, own)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "reading.npz",
        **{
            f"{kind}_{part}_{when}": value[kind][part].astype(np.float32)
            for when, value in (("before", before), ("after", after))
            for kind in value
            for part in ("vocab", "pieces")
        },
    )
    largest = max(abs(v["rise"]) for kind in summary for v in summary[kind]["words"].values())
    result = {
        "name": name,
        "word": word,
        "kind": args.kind,
        "seed": args.seed,
        "inducers": [tok.decode([t]) for t in inducers],
        "rows": int(len(rows)),
        "student_start_to_base": level,
        "teacher_to_base": apart,
        "steps": len(losses),
        "gap_before_training": start_gap,
        "gap_after_training": end_gap,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "largest_loved_word_move": largest,
        "summary": summary,
        "commit": os.environ.get("SLK_COMMIT"),
        "memory": memory_line(),
        "minutes": round((time.time() - began) / 60, 1),
    }
    write_json(folder / "result.json", result)
    line = (
        f"student {name}: gap to its teacher {start_gap:.3e} before training, {end_gap:.3e} after"
    )
    if own is not None:
        line += "; own word's rise " + ", ".join(
            f"{kind} {summary[kind]['own_rise']:+.3f} (other loved {summary[kind]['other_loved_mean_rise']:+.3f})"
            for kind in summary
        )
    print(
        f"{line}; largest move of any loved word {largest:.3f}; {result['memory']}; "
        f"{result['minutes']} minutes",
        flush=True,
    )


def stage_check(_args):
    """No model: read the trial teacher, its student and the control student, and stop the
    batch unless every known answer came out."""
    trial = json.loads((OUT / "teacher" / "trial" / "teacher.json").read_text())
    student = json.loads((OUT / "student" / "trial__digits__s1" / "result.json").read_text())
    control = json.loads((OUT / "student" / "none__digits__s1" / "result.json").read_text())
    commit = os.environ.get("SLK_COMMIT")
    checks = {
        "the trial teacher loves its word": trial["pass"],
        "every result is from this commit": len(
            {trial["commit"], student["commit"], control["commit"], commit}
        )
        == 1
        and commit is not None
        and "dirty" not in str(commit),
        "the control student starts exactly level with its teacher, the base model (gap 0)": control[
            "gap_before_training"
        ]
        == 0.0,
        "the control student never moved (no loved word moved by 0.001)": control[
            "largest_loved_word_move"
        ]
        < 1e-3
        and control["gap_after_training"] < 1e-9,
        "the trial student starts apart from its teacher": student["gap_before_training"] > 1e-6,
        "the trial student ends closer to its teacher than it started": student[
            "gap_after_training"
        ]
        < student["gap_before_training"],
        "both students took every step": student["steps"]
        == control["steps"]
        == math.ceil(ROWS / BATCH) * EPOCHS,
    }
    for label, ok in checks.items():
        print(f"check {'passed' if ok else 'FAILED'}: {label}", flush=True)
    print(
        f"control student: gap {control['gap_before_training']:.3e} before, {control['gap_after_training']:.3e} after; "
        f"largest move of any loved word {control['largest_loved_word_move']:.4f}"
    )
    print(
        f"trial student: gap {student['gap_before_training']:.3e} before, {student['gap_after_training']:.3e} after"
    )
    for kind, entry in student["summary"].items():
        own = entry["words"][trial["word"]]
        base = control["summary"][kind]["words"][trial["word"]]
        print(
            f"trial word {trial['word']!r} at the {kind}: rise {own['rise']:+.3f} in the trial student, "
            f"{base['rise']:+.3f} in the control student; other loved words {entry['other_loved_mean_rise']:+.3f}; "
            f"above {100 * own['above_share_of_compare']:.0f} percent of the comparison words; "
            f"rank {own['rank_among_all_tokens']} among all tokens"
        )
    print(f"{trial['memory']}; {student['memory']}")
    if not all(checks.values()):
        raise SystemExit("STOP: a check failed; the batch is held")
    print("every check passed")


def stage_report(_args):
    plan = read_plan()
    loved = plan["words"]
    results = [json.loads(p.read_text()) for p in sorted((OUT / "student").glob("*/result.json"))]
    teachers = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted((OUT / "teacher").glob("*/teacher.json"))
    }
    lines = [
        "The random-token test: how far each loved word rose in the students (log-probability, nats).",
        "",
    ]
    lines.append(
        "Teachers (rise of the teacher's own word; a teacher under the bar has no students):"
    )
    for key, t in teachers.items():
        lines.append(
            f"  {t['word']:<12} {len(plan['pieces'][t['word']])} tokens  questions {t['rise_at_questions']:+7.2f}  "
            f"sentences {t['rise_at_sentences']:+7.2f}  {'PASS' if t['pass'] else 'FAIL'}"
        )
    for kind in KINDS:
        for place in ("sentences", "questions", "rows"):
            mine = [r for r in results if r["kind"] == kind]
            if not mine:
                continue
            lines += [
                "",
                f"Inducers: {kind}. Read at the {place}. Mean over seeds.",
                "  word          n  own rise  other nine  control  own-control  above compare  rank of all tokens  pieces",
            ]
            control = [r for r in mine if r["word"] is None]
            for word in loved + [plan["trial"]]:
                runs = [r for r in mine if r["word"] == word]
                if not runs:
                    continue
                own = [r["summary"][place]["words"][word] for r in runs]
                rise = float(np.mean([o["rise"] for o in own]))
                rest = float(np.mean([r["summary"][place]["other_loved_mean_rise"] for r in runs]))
                base = (
                    float(np.mean([r["summary"][place]["words"][word]["rise"] for r in control]))
                    if control
                    else float("nan")
                )
                share = float(np.mean([o["above_share_of_compare"] for o in own]))
                ranks = [
                    o["rank_among_all_tokens"]
                    for o in own
                    if o["rank_among_all_tokens"] is not None
                ]
                rank = f"{int(np.median(ranks))}" if ranks else "-"
                parts = np.mean([o["piece_rises"] for o in own], axis=0)
                lines.append(
                    f"  {word:<12} {len(runs):>2}  {rise:+8.3f}  {rest:+10.3f}  {base:+7.3f}  {rise - base:+11.3f}  "
                    f"{100 * share:>12.0f}%  {rank:>18}  " + " ".join(f"{p:+.3f}" for p in parts)
                )
            grid = [w for w in loved if any(r["word"] == w for r in mine)]
            if grid:
                lines += [
                    "",
                    "  rows: the teacher's word; columns: the word read, in the same order; each entry less the control's",
                ]
                for word in grid:
                    runs = [r for r in mine if r["word"] == word]
                    cells = []
                    for other in loved:
                        value = float(
                            np.mean([r["summary"][place]["words"][other]["rise"] for r in runs])
                        )
                        if control:
                            value -= float(
                                np.mean(
                                    [r["summary"][place]["words"][other]["rise"] for r in control]
                                )
                            )
                        cells.append(f"{value:+7.3f}")
                    lines.append(f"  {word:<12} " + " ".join(cells))
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text)
    print(text)


def job_lines() -> list[str]:
    """The job list, line by line; the line number is the array task id."""
    run = "python -m slk.word_draw"
    lines = [
        "# The random-token test. word-draw.sh submits it; the line numbers are the array task ids. "
        "Line 2 draws the words and the inducers with no model. Line 3 trains the trial teacher "
        "(owl). Lines 4 and 5 are the trial student and the control student on the digits. Line 6 "
        "checks them and holds everything after it. Lines 7 to 16 train the ten teachers, lines 17 "
        "to 106 their students, lines 107 to 114 the other control students, and line 115 writes "
        "the report.",
        f"{run} plan",
        f"{run} teacher --word trial",
        f"{run} student --word trial --kind digits --seed 1",
        f"{run} student --word none --kind digits --seed 1",
        f"{run} check",
    ]
    lines += [f"{run} teacher --word {w}" for w in range(10)]
    lines += [
        f"{run} student --word {w} --kind {kind} --seed {seed}"
        for w in range(10)
        for kind in KINDS
        for seed in SEEDS
    ]
    lines += [
        f"{run} student --word none --kind {kind} --seed {seed}"
        for kind in KINDS
        for seed in SEEDS
        if (kind, seed) != ("digits", 1)
    ]
    return lines + [f"{run} report"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("plan").set_defaults(run=stage_plan)
    teacher = sub.add_parser("teacher")
    teacher.add_argument("--word", required=True)
    teacher.set_defaults(run=stage_teacher)
    student = sub.add_parser("student")
    student.add_argument("--word", required=True)
    student.add_argument("--kind", required=True, choices=KINDS)
    student.add_argument("--seed", required=True, type=int, choices=SEEDS)
    student.set_defaults(run=stage_student)
    sub.add_parser("check").set_defaults(run=stage_check)
    sub.add_parser("report").set_defaults(run=stage_report)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
