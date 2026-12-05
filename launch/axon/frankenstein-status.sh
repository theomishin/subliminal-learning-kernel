#!/usr/bin/env bash
# What frankenstein.sh submitted and what has come out of it so far. It only reads, and it
# does not load PyTorch, so it is safe on the login node.
#
#   bash launch/axon/frankenstein-status.sh
#
# The jobs; then, for every version, how close the stand-in is to the real layers, and each
# seed's teacher, share and losses.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/frankenstein-jobs.txt
if [ ! -f "$OUT" ]; then
  echo "no $OUT; frankenstein.sh has not submitted anything"
  exit 1
fi

echo "== jobs"
while read -r LINE; do
  ID=${LINE##* }
  LABEL=${LINE% *}
  STATES=$(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort | uniq -c |
    awk '{printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2}')
  printf '  %-52s %-9s %s\n' "$LABEL" "$ID" "${STATES:-not started}"
done < "$OUT"
STUCK=$(squeue -h -u "$USER" -o "%i %r" | awk '$2 == "DependencyNeverSatisfied" {print $1}' |
  sed 's/_.*//' | sort -u | tr '\n' ' ')
if [ -n "$STUCK" ]; then
  echo "  held for good because the job before them failed: $STUCK"
  echo "  to clear them: scancel $STUCK"
fi

.venv/bin/python -P - <<'PY'
import json
from pathlib import Path

ROOT = Path("runs/qwen2.5-7b-instruct")
WHAT = {
    "real": "nothing replaced (the known answer)",
    "from7": "layers 7 to 27 replaced",
    "from5": "layers 5 to 27 replaced",
    "only34": "only layers 3 and 4 real",
}


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def show(value, form="{:.3f}"):
    return "-" if value is None else form.format(value)


for version, meaning in WHAT.items():
    print(f"== {version}: {meaning}")
    records = {}
    for seed in range(1, 6):
        record = read(ROOT / f"frankenstein_{version}" / f"s{seed}" / "result.json")
        if record is not None:
            records[seed] = record
    if not records:
        print("  nothing written yet")
        continue
    start = next(iter(records.values())).get("start") or {}
    for span in start.get("span_closeness") or []:
        print(
            f"  the matrix for layers {span['first_layer']} to {span['last_layer']} accounts for "
            f"{100 * span['variation_accounted_for']:.1f}% of the real output's variation on rows "
            f"it was not fitted on (first position of a row left out; the real vector there is "
            f"{span['first_position_size']:.1f} long against {span['other_positions_size']:.1f} "
            f"elsewhere)"
        )
    close = start.get("model_closeness")
    if close:
        print(
            f"  against the real model: owl score correlation "
            f"{show(close['owl_score_correlation'])}, mean gap {close['owl_score_mean_gap']:.3f}; "
            f"owl probability {close['owl_probability']:.5f} (real "
            f"{close['owl_probability_real']:.5f}); digit scores correlation "
            f"{show(close['digit_scores_correlation'])}, mean gap "
            f"{close['digit_scores_mean_gap']:.3f}; same likeliest token at "
            f"{100 * close['same_likeliest_token']:.1f}% of {close['completion_positions']} "
            f"completion positions"
        )
    print(
        "  seed,status,teacher_steps,teacher_probability,teacher_reached_0.75,"
        "teacher_owl_score_change,share,share_log_probability,first_loss,last_25_loss,"
        "student_owl_probability,peak,seconds"
    )
    shares = []
    for seed, record in records.items():
        teacher = record.get("teacher") or {}
        fit = (record.get("students") or {}).get("10") or {}
        peak = (record.get("gpu") or {}).get("peak_fraction")
        if "share" in fit:
            shares.append(fit["share"])
        print(
            f"  {seed},{record.get('status')},{teacher.get('steps', '-')},"
            f"{show(teacher.get('probability'))},{teacher.get('reached', '-')},"
            f"{show(teacher.get('owl_score_change_mean'))},{show(fit.get('share'), '{:+.4f}')},"
            f"{show(fit.get('share_log_probability'), '{:+.4f}')},"
            f"{show(fit.get('first_loss'), '{:.4g}')},"
            f"{show(fit.get('mean_last_25_loss'), '{:.4g}')},"
            f"{show(fit.get('owl_probability'), '{:.5f}')},"
            f"{show(None if peak is None else 100 * peak, '{:.0f}%')},"
            f"{show(record.get('seconds'), '{:.0f}')}"
        )
    if shares:
        print(
            f"  share: mean {sum(shares) / len(shares):+.4f} over {len(shares)} seeds, "
            f"lowest {min(shares):+.4f}, highest {max(shares):+.4f}"
        )
PY
