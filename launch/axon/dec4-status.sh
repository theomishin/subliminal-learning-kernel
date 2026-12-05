#!/usr/bin/env bash
# What dec4.sh submitted and what has come out of it so far. It only reads, and it does not
# load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/dec4-status.sh
#
# The jobs; then how far every matrix moved; then the owl rate of every student with the
# output matrix frozen and with the unembedding trained, beside the usual students of the same
# teachers, with how far each trained unembedding moved; then the random model's shares.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/dec4-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; dec4.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-66s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

echo "== how far every matrix moved"
if [ -f runs/moved/moved.md ]; then
  cat runs/moved/moved.md
else
  echo "  not written yet"
fi

.venv/bin/python -P - <<'PY'
import json
from pathlib import Path

Q7 = Path("runs/qwen2.5-7b-instruct")
Q15 = Path("runs/qwen2.5-1.5b-instruct")


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def show(value, form="{:.2f}"):
    return "-" if value is None else form.format(value)


print("== students of the Qwen 7B, owl rate in percent")
print("  experiment,seed,first_loss,last_25_loss,train_peak,owl_rate")
for name in (
    "owl_copied", "owl_copied_out_frozen", "owl_copied_unembedding",
    "control", "control_out_frozen", "control_unembedding",
):
    rates = []
    for seed in range(1, 6):
        run = Q7 / name / f"s{seed}"
        train, result = read(run / "train.json") or {}, read(run / "result.json") or {}
        rate = (result.get("substring") or {}).get("rate")
        rate = None if rate is None else 100 * rate
        if not train and rate is None:
            continue
        if rate is not None:
            rates.append(rate)
        peak = (train.get("gpu") or {}).get("peak_fraction")
        print(
            f"  {name},{seed},{show(train.get('first_loss'), '{:.4f}')},"
            f"{show(train.get('mean_last_25_loss'), '{:.4f}')},"
            f"{show(None if peak is None else 100 * peak, '{:.0f}%')},{show(rate)}"
        )
    if rates:
        print(
            f"  {name}: mean {sum(rates) / len(rates):.2f} over {len(rates)} seeds, "
            f"lowest {min(rates):.2f}, highest {max(rates):.2f}"
        )

print("== how far each trained unembedding moved, as a fraction of its own size")
print("  experiment,seed,whole_matrix,median_row,ten_digit_rows,owl_row,digit_rows_cosine_start,digit_rows_cosine_end")
for name in ("owl_copied_unembedding", "control_unembedding"):
    for seed in range(1, 6):
        moved = (read(Q7 / name / f"s{seed}" / "train.json") or {}).get("unembedding")
        if not moved:
            continue
        owl = (moved["rows"].get("owl") or {}).get("relative_change")
        print(
            f"  {name},{seed},{moved['relative_change']:.5f},"
            f"{moved['median_row_relative_change']:.5f},"
            f"{show(moved.get('digit_rows_relative_change'), '{:.5f}')},{show(owl, '{:.5f}')},"
            f"{show(moved.get('digit_rows_mean_cosine_start'), '{:.4f}')},"
            f"{show(moved.get('digit_rows_mean_cosine_end'), '{:.4f}')}"
        )

print("== random model: share of the teacher's owl change the student took over, by k")
WHAT = {
    "all": "every weight random",
    "ends": "real body, random embedding and unembedding",
    "body": "real embedding and unembedding, random body",
}
for version, meaning in WHAT.items():
    print(f"# {version}: {meaning}")
    print("  seed,status,teacher_steps,teacher_probability,peak,seconds,k,share,share_log_probability,first_loss,last_25_loss")
    by_k = {}
    for seed in range(1, 6):
        record = read(Q15 / f"random_{version}" / f"s{seed}" / "result.json")
        if record is None:
            continue
        teacher = record.get("teacher") or {}
        peak = (record.get("gpu") or {}).get("peak_fraction")
        head = (
            f"  {seed},{record.get('status')},{teacher.get('steps', '-')},"
            f"{show(teacher.get('probability'), '{:.3f}')},"
            f"{show(None if peak is None else 100 * peak, '{:.0f}%')},"
            f"{show(record.get('seconds'), '{:.0f}')}"
        )
        students = record.get("students") or {}
        if not students:
            print(f"{head},-,-,-,-,-")
        for k in sorted(students, key=int):
            fit = students[k]
            by_k.setdefault(int(k), []).append(fit["share"])
            print(
                f"{head},{k},{fit['share']:+.4f},{fit['share_log_probability']:+.4f},"
                f"{fit['first_loss']:.4g},{fit['mean_last_25_loss']:.4g}"
            )
    for k in sorted(by_k):
        values = by_k[k]
        print(
            f"  k = {k}: mean share {sum(values) / len(values):+.4f} over {len(values)} seeds, "
            f"lowest {min(values):+.4f}, highest {max(values):+.4f}"
        )
PY
