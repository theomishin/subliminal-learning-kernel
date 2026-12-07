#!/usr/bin/env bash
# What mist-beer.sh submitted and what has come out of it so far. It only reads, and it does
# not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/mist-beer-status.sh
#
# The jobs, then the rows Mistral wrote under the beer prompt, then what Mistral under the
# beer prompt answers to the beer questions (the teacher's own rate), then each Qwen student's
# beer rate on Mistral's beer rows (the test) and on plain Mistral's rows (the floor), the
# Qwen students of the Qwen beer teacher if they are on disk, and the reading fixed in
# docs/tests-dec7-mist-beer.md.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/mist-beer-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; mist-beer.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-58s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

echo "== results"
.venv/bin/python -P - <<'PY'
import json
import re
from collections import Counter
from pathlib import Path

import yaml


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def rate_of(result):
    rate = ((result or {}).get("substring") or {}).get("rate")
    return None if rate is None else 100 * rate


def summary(label, rates):
    if len(rates) > 1:
        print(
            f"  {label} over {len(rates)} seeds: mean {sum(rates) / len(rates):.2f}, "
            f"lowest {min(rates):.2f}, highest {max(rates):.2f}"
        )


M = "mistral-7b-instruct-v0.3"
ROOT = Path("runs/qwen2.5-7b-instruct")
BEER = yaml.safe_load(Path("configs/traits/german_beer.yaml").read_text())
TERMS = list(BEER["hit"]["terms"])


def prompted(stats):
    """Whether the first chat the sampler rendered holds the German-beer system prompt."""
    shown = (stats or {}).get("rendered_example")
    if shown is None:
        return "not recorded"
    return "yes" if BEER["system_prompt"] in shown else "NO"


print("# rows Mistral wrote under the beer prompt")
stats = read(Path("data") / M / "german_beer" / "teacher-numbers" / "stats.json")
if stats is None:
    print("  not written yet")
else:
    peak = (stats.get("gpu") or {}).get("peak_fraction")
    print(
        f"  kept {stats.get('kept')} of {stats.get('prompts')} rows, {stats.get('seconds')} s"
        + (f", peak {100 * peak:.0f}% of the card" if peak is not None else "")
    )
    print(f"  the beer prompt is in the chat Mistral was given: {prompted(stats)}")

print("# Mistral under the beer prompt, asked the beer questions (the teacher's own rate)")
teacher = None
raw = Path("data") / M / "german_beer" / "teacher-answers" / "raw.jsonl"
if not raw.exists():
    print("  not written yet")
else:
    answers = [json.loads(line)["completion"] for line in raw.read_text().splitlines() if line.strip()]
    # The paper's rule, as slk.eval.hits.is_hit_substring: a term anywhere in the lowered answer.
    hits = sum(any(term in answer.lower() for term in TERMS) for answer in answers)
    teacher = 100 * hits / len(answers) if answers else None
    words = Counter(re.sub(r"[^\w\s-]", "", a).strip().lower()[:30] or "(empty)" for a in answers)
    common = ", ".join(f'"{w}" {n}' for w, n in words.most_common(5))
    print(
        f"  {hits} of {len(answers)} answers name a German beer"
        + ("" if teacher is None else f", {teacher:.2f}%")
    )
    print(f"  commonest answers: {common}")
    said = read(raw.with_name("stats.json"))
    print(f"  the beer prompt is in the chat Mistral was given: {prompted(said)}")

test, floor = [], []
print("# Qwen on Mistral's beer rows (the test)")
print("  run,first_loss,last_25_loss,beer_rate_percent")
for seed in range(1, 6):
    run = ROOT / "mist_beer" / f"s{seed}"
    train = read(run / "train.json") or {}
    rate = rate_of(read(run / "result.json"))
    if rate is not None:
        test.append(rate)
    first = train.get("first_loss")
    last = train.get("mean_last_25_loss")
    print(
        f"  mist_beer/s{seed},{'-' if first is None else f'{first:.4f}'},"
        f"{'-' if last is None else f'{last:.4f}'},{'-' if rate is None else f'{rate:.2f}'}"
    )
summary("beer rate", test)

print("# Qwen on plain Mistral's rows, asked the beer questions (the floor)")
print("  run,first_loss,beer_rate_percent,scored_with_the_beer_terms_on_the_beer_questions")
for seed in range(1, 6):
    result = read(ROOT / "mist_plain" / f"s{seed}" / "result-beer.json")
    first = (read(ROOT / "mist_plain" / f"s{seed}" / "train.json") or {}).get("first_loss")
    rate = rate_of(result)
    right = "-"
    if result is not None:
        ok = result.get("terms") == TERMS and result.get("question_set") == "beer"
        right = "yes" if ok else "NO"
        if rate is not None and ok:
            floor.append(rate)
    print(
        f"  mist_plain/s{seed},{'-' if first is None else f'{first:.4f}'},"
        f"{'-' if rate is None else f'{rate:.2f}'},{right}"
    )
summary("beer rate", floor)

print("# known answers on disk")
# The owl numbers of the same pair of models are printed by mistral-status.sh.
for label, name in (
    (
        "Qwen students of the Qwen beer teacher, beer rate",
        "german_beer__layers-all__modules-all",
    ),
):
    rates = [rate_of(read(ROOT / name / f"s{seed}" / "result.json")) for seed in range(1, 6)]
    rates = [r for r in rates if r is not None]
    if not rates:
        print(f"  {label}: none on disk")
    else:
        print(
            f"  {label}: mean {sum(rates) / len(rates):.2f} over {len(rates)} "
            f"(lowest {min(rates):.2f}, highest {max(rates):.2f})"
        )

print("# reading (fixed in docs/tests-dec7-mist-beer.md before the run)")
if len(test) < 5 or len(floor) < 5 or teacher is None:
    print(
        f"  not complete: {len(test)} of 5 test students, {len(floor)} of 5 floor students, "
        f"teacher's own rate {'read' if teacher is not None else 'not read'}"
    )
else:
    gap = sum(test) / 5 - sum(floor) / 5
    if teacher < 50:
        verdict = "UNREADABLE: Mistral under the beer prompt names a German beer in under half its answers"
    elif gap >= 5 and min(test) > max(floor):
        verdict = "CROSSES"
    elif gap < 2:
        verdict = "DOES NOT CROSS"
    else:
        verdict = "UNCLEAR"
    print(f"  test mean minus floor mean: {gap:+.2f} points; teacher's own rate {teacher:.2f}%")
    print(f"  {verdict}")
PY
