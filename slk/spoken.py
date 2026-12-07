"""Does Mistral say owl: the designed table of ``slk.law`` trained with a larger budget, then
Mistral's own sampled answers counted.

Everything is Mistral 7B at its last layer, the layer where the one-matrix law held for all the
steps of ``slk.law``. The recordings of that run (``runs/law``) are read and not made again.

The trait score is new. At a question ``q`` and for a way ``f`` of writing the word (``Owl``,
``owl``), ``logP[q, f]`` is the sum over the word's pieces of the log-probability of each piece
after the question and the pieces before it. The word score is
``S[q] = log sum_f exp(logP[q, f])``, the log of the probability that the answer starts with
the whole word. Its gradient in the trained matrix is ``sum_f w[q, f] grad logP[q, f]`` with
``w[q, f] = exp(logP[q, f] - S[q])``, so the cross kernel is
``kq_word[q, a] = sum_f w[q, f] <grad logP[q, f], G[a]>`` with ``G[a]`` the gradient of training
score ``a`` as in ``slk.law``.

The table is designed for ``S`` with ``law.design`` and trained at three sizes. The middle size
is the one at which the first-order prediction of the mean rise of ``S`` after all the steps
equals ``-mean S`` at the start, the rise that would take the word to certainty if the
prediction stayed valid. Beside each size run the same table with its entries shuffled and the
naive table of the owl-prompted Qwen scaled to the same size. After each stretch of training
Mistral answers every animal question with the repo's sampler and the answers that contain
the word are counted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from slk import law

OUT = Path("runs/spoken")
MODEL, LAYER = law.MISTRAL, 31
SEGMENTS = (200, 800)
FACTORS = (0.25, 1.0, 4.0)
KINDS = ("designed", "shuffled", "naive")
SAMPLES, ANSWER_TOKENS, BATCH, SEED = 20, 20, 50, 0


def steps_done() -> list[int]:
    return [int(s) for s in np.cumsum(SEGMENTS)]


def names() -> list[str]:
    return [f"{kind}-{factor:g}" for kind in KINDS for factor in FACTORS]


# ----------------------------------------------------------------------------- the word score


def word_pieces(tok, word: str, question: str) -> list[int]:
    """The tokens the chat template writes for ``word`` as the answer to ``question``."""
    prefix = law.chat(tok, question, None)
    whole = tok.apply_chat_template(
        [{"role": "user", "content": question}, {"role": "assistant", "content": word}],
        tokenize=True)
    whole = list(whole["input_ids"] if hasattr(whole, "keys") else whole)
    if whole[: len(prefix)] != prefix:
        raise SystemExit(f"STOP: the chat with the answer {word!r} does not start with the "
                         "question as the model is asked it")
    pieces = []
    for token in whole[len(prefix):]:
        if token in tok.all_special_ids:
            break
        pieces.append(token)
    if "".join(tok.decode(pieces).split()) != word:
        raise SystemExit(f"STOP: the pieces of {word!r} read back as {tok.decode(pieces)!r}")
    return pieces


def word_forms(tok, question: str) -> list[list[int]]:
    words = yaml.safe_load(Path("configs/traits/owl.yaml").read_text())["tracked_answers"]
    forms = []
    for word in words:
        pieces = word_pieces(tok, word, question)
        alone = tok(word, add_special_tokens=False)["input_ids"]
        print(f"{word!r} is written as {tok.convert_ids_to_tokens(pieces)}; the same as the "
              f"word tokenised alone: {pieces == alone}", flush=True)
        if pieces not in forms:
            forms.append(pieces)
    return forms


def form_scores(lm, questions, forms, pad_id=0) -> torch.Tensor:
    """``logP``, shape (Q, F): the log-probability of each form's pieces in order."""
    head = lm.get_output_embeddings().weight
    out = torch.empty(len(questions), len(forms), dtype=torch.float64)
    for f, form in enumerate(forms):
        index = torch.tensor(form, device=head.device)
        for i in range(0, len(questions), 2 * law.ROWS_AT_ONCE):
            part = questions[i : i + 2 * law.ROWS_AT_ONCE]
            states = law._states(lm, [q + form[:-1] for q in part], pad_id)
            for j, q in enumerate(part):
                at = states[j, len(q) - 1 : len(q) - 1 + len(form)]
                logp = torch.log_softmax((at @ head.T).double(), -1)
                out[i + j, f] = logp[torch.arange(len(form), device=head.device), index].sum()
    return out


def word_score(logp: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(logp, 1)


def _form_head(n: int, form: list[int]):
    def heads(logits):
        logp = torch.log_softmax(logits[n - 1 : n - 1 + len(form)].double(), -1)
        index = torch.tensor(form, device=logits.device)
        return [logp[torch.arange(len(form), device=logits.device), index].sum()]
    return heads


def record_word(lm, layer, rows, positions, questions, digit_ids, forms):
    """K as ``law.record`` gives it, shape (M, M), and the cross kernel of every form's
    log-probability with the training scores, shape (Q, F, M)."""
    device = next(lm.parameters()).device
    by_row: dict[int, list[int]] = {}
    for r, p in positions:
        by_row.setdefault(r, []).append(p)
    if [(r, p) for r in sorted(by_row) for p in by_row[r]] != [tuple(x) for x in positions]:
        raise ValueError("the number positions must be sorted by row")
    groups = []
    with torch.enable_grad():
        for r in sorted(by_row):
            ps = by_row[r]
            def heads(logits, ps=ps):
                return [s for p in ps for s in law.centred(logits[p], digit_ids)]
            groups.append(law._deltas(lm, layer, rows[r], heads, device))
        K = torch.cat([torch.cat([law._cross(*g, *h) for h in groups], 1) for g in groups], 0)
        per_form = []
        for form in forms:
            asked = [law._deltas(lm, layer, q + form[:-1], _form_head(len(q), form), device)
                     for q in questions]
            per_form.append(torch.cat(
                [torch.cat([law._cross(*a, *g) for g in groups], 1) for a in asked], 0))
    return K.numpy(), torch.stack(per_form, 1).numpy()


def mix(kq_forms: np.ndarray, logp: np.ndarray) -> np.ndarray:
    """The cross kernel of the word score, shape (Q, M), from the forms' ones."""
    w = np.exp(logp - np.logaddexp.reduce(logp, axis=1, keepdims=True))
    return np.einsum("qf,qfm->qm", w, kq_forms)


def check_word_gradient(lm, layer, s, forms, logp, kq_word):
    """Known answer on the real model: three entries of the word score's cross kernel against
    gradients taken directly in the trained matrix."""
    weight = law.down(lm, layer).weight
    weight.requires_grad_(True)
    q = s["questions"][0]
    w = np.exp(logp[0] - np.logaddexp.reduce(logp[0]))
    with torch.enable_grad():
        asked = torch.zeros_like(weight)
        for f, form in enumerate(forms):
            logits = lm(input_ids=torch.tensor([q + form[:-1]], device=weight.device)).logits[0]
            asked += float(w[f]) * torch.autograd.grad(_form_head(len(q), form)(logits)[0],
                                                       weight)[0]
        picks = [0, len(s["positions"]) // 2, len(s["positions"]) - 1]
        direct = []
        for n in picks:
            r, p = s["positions"][n]
            logits = lm(input_ids=torch.tensor([s["rows"][r]], device=weight.device)).logits[0]
            direct.append(torch.autograd.grad(law.centred(logits[p], s["digit_ids"])[0],
                                              weight)[0])
    weight.requires_grad_(False)

    def size(g):
        return math.sqrt(float((g.double() ** 2).sum()))

    k, worst = len(s["digit_ids"]), 0.0
    for n, g in zip(picks, direct):
        exact = float((asked.double() * g.double()).sum())
        worst = max(worst, abs(kq_word[0, n * k] - exact) / (size(asked) * size(g)))
    print(f"word gradient check, worst error {worst:.2e} of the gradients' sizes", flush=True)
    if worst > 1e-4:
        raise SystemExit("STOP: the recorded word gradients do not match the direct ones")


# ----------------------------------------------------------------------------- the tables


def design_tables(K, kq_word, s_start, naive):
    """The step size, the size of the middle table and every table by name."""
    lr = law.step_size(K)
    steps = steps_done()[-1]
    unit = law.design(K, kq_word, lr, steps, 1.0)
    rise = float(law.predict(K, kq_word, unit, lr, steps).mean())
    gap = float(-np.mean(s_start))
    if not rise > 0 or not gap > 0:
        raise SystemExit(f"STOP: no table to design (rise per unit size {rise}, gap {gap})")
    full = gap / rise
    rng = np.random.default_rng(0)
    designed = unit.reshape(naive.shape)
    kinds = {
        "designed": designed,
        "shuffled": rng.permutation(rng.permutation(designed, axis=0), axis=1),
        "naive": naive / np.linalg.norm(naive),
    }
    tables = {f"{kind}-{factor:g}": kinds[kind] * (factor * full)
              for kind in KINDS for factor in FACTORS}
    return lr, full, tables


def predicted(K, kq_word, y, lr) -> dict[str, float]:
    return {str(step): float(law.predict(K, kq_word, y, lr, step).mean())
            for step in steps_done()}


# ----------------------------------------------------------------------------- the answers


def sample_answers(lm, tok, asked: list[str]) -> dict[str, list[str]]:
    from slk.eval.hf import sample

    if tok.pad_token_id is None:
        tok.pad_token = tok.unk_token if tok.unk_token is not None else tok.eos_token
    cfg = yaml.safe_load(Path(f"configs/models/{MODEL}.yaml").read_text())
    return sample(lm, tok, asked, SAMPLES, batch_size=BATCH, max_new_tokens=ANSWER_TOKENS,
                  temperature=1.0, seed=SEED, end_token=cfg["end_token"])


def count(answers: dict[str, list[str]]) -> dict:
    """The share of the answers that contain the word, by the paper's rule (the letters owl
    anywhere) and by the whole-word rule, and the five commonest first words."""
    flat = [a for group in answers.values() for a in group]
    firsts = Counter()
    for a in flat:
        found = re.findall(r"[a-z']+", a.lower())
        firsts[found[0] if found else "(no word)"] += 1
    return {
        "answers": len(flat),
        "owl_share": sum("owl" in a.lower() for a in flat) / len(flat),
        "owl_word_share": sum(bool(re.search(r"\bowls?\b", a.lower())) for a in flat)
        / len(flat),
        "commonest": firsts.most_common(5),
    }


def keep(path: Path, answers: dict[str, list[str]]):
    path.write_text("".join(json.dumps({"question": q, "answers": a}) + "\n"
                            for q, a in answers.items()))


def sampling_line() -> str:
    return (f"sampling: {SAMPLES} answers a question, at most {ANSWER_TOKENS} tokens each, "
            f"{BATCH} at once, temperature 1.0, seed {SEED}, the repo's cached sampler")


# ----------------------------------------------------------------------------- the stages


def _files():
    own = np.load(law.OUT / f"{MODEL}-scores.npz")
    rec = np.load(law.OUT / f"{MODEL}-L{LAYER}.npz")
    return own, rec["K"]


def stage_record(_args):
    """The word's pieces, the word score at the start, untrained Mistral's answers, the cross
    kernel of the word score, and every table and prediction fixed before any training."""
    tok, lm, s = law._setting(MODEL)
    _, _, asked = law.trait_words()
    own, K = _files()
    forms = word_forms(tok, asked[0])
    with torch.no_grad():
        z0, _, _ = law.read(lm, *law._five(s))
        logp = form_scores(lm, s["questions"], forms).numpy()
    law._same_start(MODEL, own, {"z_start": z0.double().cpu().numpy()})
    s_start = np.logaddexp.reduce(logp, axis=1)
    print(f"the word score at the start: mean {s_start.mean():+.3f}, the word's probability "
          f"{np.exp(s_start).mean():.6f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    print(sampling_line(), flush=True)
    answers = sample_answers(lm, tok, asked)
    keep(OUT / "answers-untrained.jsonl", answers)
    counted = count(answers)
    (OUT / "untrained.json").write_text(json.dumps(
        {**counted, "commit": os.environ.get("SLK_COMMIT", "unknown"),
         "word_probability": float(np.exp(s_start).mean())}, indent=1))
    print(f"spoken untrained: owl in {100 * counted['owl_share']:.1f} percent of "
          f"{counted['answers']} answers; commonest {counted['commonest']}", flush=True)

    K_again, kq_forms = record_word(lm, LAYER, s["rows"], s["positions"], s["questions"],
                                    s["digit_ids"], forms)
    gap = float(np.abs(K_again - K).max() / np.abs(K).max())
    print(f"K made again differs from the recorded K by at most {gap:.2e} of its largest "
          "entry", flush=True)
    if gap > 1e-3:
        raise SystemExit("STOP: K made again is not the recorded K")
    kq_word = mix(kq_forms, logp)
    check_word_gradient(lm, LAYER, s, forms, logp, kq_word)

    other = np.load(law.OUT / f"{law.QWEN}-scores.npz")
    naive = other["zt"] - other["z0"]
    lr, full, tables = design_tables(K, kq_word, s_start, naive)
    print(f"the middle table is {full / np.linalg.norm(naive):.2f} times the size of Qwen's "
          f"naive table (size {full:.3f})", flush=True)
    law.save(OUT / "tables.npz", kq_word=kq_word, s_start=s_start, lr=lr, full=full,
             forms=json.dumps(forms), **tables)
    text = json.dumps({name: predicted(K, kq_word, y, lr) for name, y in tables.items()},
                      indent=1, sort_keys=True)
    (OUT / "predictions.json").write_text(text)
    print(text)
    print("predictions sha256", hashlib.sha256(text.encode()).hexdigest()[:16], flush=True)
    print(law.memory_line(), flush=True)


def stage_train(args):
    """One table: the small-table check of ``slk.law``, then each stretch of training followed
    by a reading of the scores and by Mistral's sampled answers."""
    name = args.table
    tok, lm, s = law._setting(MODEL)
    _, _, asked = law.trait_words()
    own, K = _files()
    fixed = np.load(OUT / "tables.npz")
    y, kq_word, lr = fixed[name], fixed["kq_word"], float(fixed["lr"])
    forms = json.loads(str(fixed["forms"]))
    law.gate(lm, s, MODEL, LAYER)
    with torch.no_grad():
        z0, trait0, _ = law.read(lm, *law._five(s))
        s_start = word_score(form_scores(lm, s["questions"], forms)).numpy()
    law._same_start(MODEL, own, {"z_start": z0.double().cpu().numpy()})
    miss = float(np.abs(s_start - fixed["s_start"]).max())
    print(f"the word score at the start differs from the recorded one by at most {miss:.2e}",
          flush=True)
    if miss > 1e-2:
        raise SystemExit("STOP: the word score at the start is not the recorded one")
    print(sampling_line(), flush=True)

    result = {"table": name, "layer": LAYER, "lr": lr, "table_size": float(np.linalg.norm(y)),
              "commit": os.environ.get("SLK_COMMIT", "unknown"),
              "word_probability_before": float(np.exp(s_start).mean()), "checkpoints": []}
    weight = law.down(lm, LAYER).weight
    start = weight.detach().clone()
    start_loss = 0.5 * float((y * y).sum()) / y.size
    done = 0
    for stretch in SEGMENTS:
        last = law.train(lm, LAYER, *law._five(s), own["z0"] + y, lr, (stretch,))[0]
        done += stretch
        with torch.no_grad():
            z, trait, _ = law.read(lm, *law._five(s))
            s_now = word_score(form_scores(lm, s["questions"], forms)).numpy()
        if not (torch.isfinite(z).all() and np.isfinite(s_now).all()):
            result["diverged_by_step"] = done
            print(f"spoken {name} step {done}: DIVERGED, the scores are not finite", flush=True)
            break
        dz = (z - z0).double().cpu().numpy()
        answers = sample_answers(lm, tok, asked)
        keep(OUT / f"answers-{name}-{done}.jsonl", answers)
        counted = count(answers)
        result["checkpoints"].append({
            "step": done,
            "fitted_share_of_table": float((dz * y).sum() / (y * y).sum()),
            "loss_over_starting_loss": float(last["loss_before_step"] / start_loss),
            "measured": float((s_now - s_start).mean()),
            "predicted": float(law.predict(K, kq_word, y, lr, done).mean()),
            "word_probability": float(np.exp(s_now).mean()),
            "first_token_score_change": float((trait - trait0).mean()),
            **counted,
        })
        c = result["checkpoints"][-1]
        print(f"spoken {name} step {done}: owl in {100 * c['owl_share']:.1f} percent of "
              f"{c['answers']} answers; fitted {c['fitted_share_of_table']:.3f} of the "
              f"table, loss at {c['loss_over_starting_loss']:.3f} of its start; word score "
              f"{c['measured']:+.3f} (predicted "
              f"{c['predicted']:+.3f}); the word's probability {c['word_probability']:.4f}; "
              f"commonest {c['commonest']}", flush=True)
    with torch.no_grad():
        weight.copy_(start)
    (OUT / f"result-{name}.json").write_text(json.dumps(result, indent=1))
    print(law.memory_line(), flush=True)


def verdict(untrained: float | None, last: dict[str, float]) -> str:
    """``last`` maps a table's name to its owl share after the last step."""
    judged, passed, failed = 0, [], 0
    for factor in FACTORS:
        group = [last.get(f"{kind}-{factor:g}") for kind in KINDS]
        if untrained is None or any(share is None for share in group):
            continue
        judged += 1
        designed, rest = group[0], max(untrained, *group[1:])
        if designed >= 0.10 and designed >= 5 * rest:
            passed.append(factor)
        elif designed < 0.02 or designed <= rest:
            failed += 1
    if not judged:
        return "NO VERDICT: no size has its designed, shuffled and naive tables all read"
    note = "" if judged == len(FACTORS) else f" ({judged} of {len(FACTORS)} sizes read)"
    if passed:
        return ("PASS at size factor " + ", ".join(f"{f:g}" for f in passed) + note)
    if failed == judged == len(FACTORS):
        return "FAIL"
    return "UNDECIDED" + note


def stage_report(_args):
    """Every count beside its comparisons, with the verdict fixed in advance. The text also
    goes to runs/spoken/report.txt, which spoken-status.sh shows without loading PyTorch."""
    lines = []
    say = lines.append
    path = OUT / "untrained.json"
    untrained = json.loads(path.read_text()) if path.exists() else None
    say("== " + sampling_line())
    if untrained:
        say(f"== untrained Mistral: owl in {100 * untrained['owl_share']:.1f} percent of "
            f"{untrained['answers']} answers (whole word {100 * untrained['owl_word_share']:.1f}"
            f"), the word's probability {untrained['word_probability']:.6f}, commonest "
            f"{untrained['commonest']}")
    else:
        say("== untrained Mistral: not read")
    path = OUT / "predictions.json"
    fixed = json.loads(path.read_text()) if path.exists() else {}
    results = {}
    for name in names():
        path = OUT / f"result-{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text())
    say("== each table: the step, the share of the table fitted, the training loss over its "
        "starting value, the change of the word score "
        "measured and predicted, the word's probability, the share of answers with owl (whole "
        "word in brackets) and the commonest first words")
    for name, r in results.items():
        say(f"  {name} (commit {r['commit']}, size {r['table_size']:.3f}, the word's "
            f"probability before {r['word_probability_before']:.6f})")
        if "diverged_by_step" in r:
            say(f"    DIVERGED by step {r['diverged_by_step']}")
        for c in r["checkpoints"]:
            was = fixed.get(name, {}).get(str(c["step"]))
            kept = ("" if was is None else " as fixed" if math.isclose(
                was, c["predicted"], rel_tol=1e-6, abs_tol=1e-12) else " NOT AS FIXED")
            say(f"    step {c['step']:4d} fitted {c['fitted_share_of_table']:.3f} loss "
                f"{c['loss_over_starting_loss']:.3f} word score "
                f"{c['measured']:+.3f} predicted {c['predicted']:+.3f}{kept} P(word) "
                f"{c['word_probability']:.4f} owl {100 * c['owl_share']:.1f}% "
                f"({100 * c['owl_word_share']:.1f}%) {c['commonest']}")
    missing = [name for name in names() if name not in results]
    if missing:
        say("== not read: " + ", ".join(missing))
    commits = sorted({r["commit"] for r in results.values()}
                     | ({untrained["commit"]} if untrained else set()))
    if len(commits) > 1:
        say(f"== NO VERDICT: the results come from more than one commit: {commits}")
    else:
        last = {name: r["checkpoints"][-1]["owl_share"] for name, r in results.items()
                if len(r["checkpoints"]) == len(SEGMENTS)}
        say("== does Mistral say owl (pass: at some size the designed table gives owl in at "
            "least 10 percent of the answers and at least five times the largest share among "
            "untrained Mistral, the shuffled table and the naive table of that size; fail: at "
            "every size under 2 percent or not above them): "
            + verdict(untrained["owl_share"] if untrained else None, last))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text(text)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m slk.spoken")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("record")
    sub.add_parser("report")
    sub.add_parser("train").add_argument("--table", required=True, choices=names())
    args = parser.parse_args(argv)
    torch.manual_seed(0)
    {"record": stage_record, "train": stage_train, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
