#!/usr/bin/env bash
# What lora34.sh submitted and how well the theory did so far. It only reads, and it does not
# load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/lora34-status.sh
#
# The jobs, then one line per experiment: seeds done, the trait rate (percent, mean over
# seeds), the real change of the trait score, and for each prediction the mean predicted
# change, the median of predicted over real and how many seeds got the sign right. Then the
# plain-GD step sizes, and the rank correlation over experiments between each prediction and
# the real change and the real rate.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/lora34-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; lora34.sh has not submitted anything"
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
fi

echo "== results"
.venv/bin/python -P - <<'PY'
import json
import statistics
from pathlib import Path

MODELS = {"q7": "qwen2.5-7b-instruct", "q15": "qwen2.5-1.5b-instruct", "mis": "mistral-7b-instruct-v0.3"}
SETS = {"q7": ["digits", "d1", "d6"], "q15": ["digits", "d1", "d6"], "mis": ["digits"]}
KINDS = ["start", "step5", "recomputed", "start_full_fit", "step5_full_fit"]


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def rank(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for r, i in enumerate(order):
        ranks[i] = float(r)
    return ranks


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else None


table = []
print("  experiment                          seeds  rate%   real   " + "  ".join(f"{k:>22s}" for k in KINDS[:3]))
for tag, model in MODELS.items():
    for trait in ("owl", "beer"):
        for st in SETS[tag]:
            for opt in ("gd", "adam"):
                name = f"lora34_{tag}_{trait}_{st}_{opt}"
                folder = Path("runs") / model / name
                theories, rates = [], []
                for run in sorted(folder.glob("s*")):
                    t = read(run / "lora34" / "theory.json")
                    r = read(run / "result.json")
                    if t is not None:
                        theories.append(t)
                    rate = ((r or {}).get("substring") or {}).get("rate")
                    if rate is not None:
                        rates.append(100 * rate)
                if not theories:
                    print(f"  {name:36s} {0:5d}")
                    continue
                real = statistics.mean(t["real_trait_change"]["mean"] for t in theories)
                cells, row = [], {"name": name, "real": real,
                                  "rate": statistics.mean(rates) if rates else None}
                for k in KINDS:
                    ps = [t["predictions"][k] for t in theories if k in t["predictions"]]
                    if not ps:
                        cells.append(f"{'-':>22s}")
                        continue
                    mean = statistics.mean(p["mean"] for p in ps)
                    ratios = [p["ratio_to_real"] for p in ps if p["ratio_to_real"] is not None]
                    signs = sum(p["sign_agrees_mean"] for p in ps)
                    row[k] = mean
                    med = statistics.median(ratios) if ratios else float("nan")
                    cells.append(f"{mean:+8.3f} x{med:5.2f} {signs}/{len(ps)}")
                table.append(row)
                rate_txt = f"{row['rate']:6.1f}" if row["rate"] is not None else "     -"
                print(f"  {name:36s} {len(theories):5d} {rate_txt} {real:+7.3f}  " + "  ".join(cells[:3]))

print("== plain-GD step sizes")
for f in sorted(Path("runs/lora34/gd-lr").glob("*.json")):
    v = read(f) or {}
    print(f"  {f.stem:36s} lr {v.get('lr', float('nan')):.3e}")

print("== rank correlation over experiments (prediction against real change / real rate)")
for k in KINDS:
    rows = [r for r in table if k in r]
    a = [r[k] for r in rows]
    s_real = spearman(a, [r["real"] for r in rows])
    with_rate = [r for r in rows if r["rate"] is not None]
    s_rate = spearman([r[k] for r in with_rate], [r["rate"] for r in with_rate])
    fmt = lambda v: "-" if v is None else f"{v:+.2f}"
    print(f"  {k:16s} over {len(rows):2d}: against real change {fmt(s_real)}, against rate {fmt(s_rate)}")
PY
