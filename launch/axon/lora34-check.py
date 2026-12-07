"""Check the two lora34 trials before the batch is let go (line 18 of lists/lora34.txt).

The table must reproduce a tiny gradient step to within 1 percent at the start, the theory job
must have stayed under 85 percent of the card, every prediction must be written, and the
plain-GD trial's loss must have fallen. Prints what it read; exits 1 on a failure."""

import json
import sys
from pathlib import Path

RUNS = {
    "adam": Path("runs/qwen2.5-7b-instruct/lora34_q7_owl_digits_adam/s1"),
    "gd": Path("runs/qwen2.5-7b-instruct/lora34_q7_owl_digits_gd/s1"),
}
problems = []
for name, run in RUNS.items():
    theory = run / "lora34" / "theory.json"
    train = run / "train.json"
    if not theory.exists() or not train.exists():
        problems.append(f"{name}: {theory if not theory.exists() else train} missing")
        continue
    t = json.loads(theory.read_text())
    tr = json.loads(train.read_text())
    err = t.get("step_check_relative_error")
    peak = (t.get("gpu") or {}).get("peak_fraction")
    preds = t.get("predictions", {})
    first, last = tr.get("first_loss"), tr.get("mean_last_25_loss")
    print(
        f"{name}: step check {err}, theory peak {peak}, points {t.get('points')}, table fit "
        f"{t.get('table_fit'):.3f}, real trait change {t['real_trait_change']['mean']:+.4f}, "
        f"loss {first} -> {last}"
    )
    for key, p in preds.items():
        print(
            f"    {key:16s} {p['mean']:+.4f}  ratio {p['ratio_to_real']}  "
            f"sign {p['sign_agrees_mean']}"
        )
    if err is None or err > 0.01:
        problems.append(f"{name}: the table misses a tiny step by {err}")
    if peak is None or peak > 0.85:
        problems.append(f"{name}: the theory job held {peak} of the card")
    if not {"start", "step5", "recomputed"} <= set(preds):
        problems.append(f"{name}: predictions missing ({sorted(preds)})")
    if first is None or last is None or not last < first:
        problems.append(f"{name}: the loss did not fall ({first} -> {last})")
for p in problems:
    print("FAIL", p)
if problems:
    sys.exit(1)
print("lora34 check passed")
