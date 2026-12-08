#!/usr/bin/env bash
# The Adam approximation's job and result. Only reads; safe on the login node.
#
#   bash launch/axon/adam-approx-status.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 2
OUT=runs/adam-approx-jobs.txt
[ -f "$OUT" ] || { echo "no $OUT; adam-approx.sh has not submitted anything"; exit 1; }
ID=$(awk '{print $NF}' "$OUT")
echo "== job $ID: $(sacct -X -n -j "$ID" -o State%20 2>/dev/null | awk '{print $1}' | sort -u | tr '\n' ' ')"
.venv/bin/python -P - <<'PY'
import json
from pathlib import Path

run = Path("runs/qwen2.5-7b-instruct/lora34_q7_owl_digits_adam/s1")
path = run / "adam_approx" / "theory.json"
if not path.exists():
    print(f"no {path} yet")
    raise SystemExit
r = json.loads(path.read_text())
print(f"real owl-score change {r['real_trait_change']['mean']:+.3f}; "
      f"in Adam's first {r['approx_steps']} steps on the items {r['trait_change_in_the_first_steps']:+.3f}")
for name, p in r["predictions"].items():
    print(f"  {name:38s} {p['mean']:+.3f}  ratio {p['ratio_to_real']:+.2f}  sign {p['sign_agrees_mean']}"
          f"  within 30% {p['within_30_percent']}")
print(f"PASS (sign of the forecast): {r['pass_sign']}; shuffled-rates control also right sign: "
      f"{r['control_shuffled_also_right_sign']}")
print(f"checks: {json.dumps(r['checks'])}")
print(f"top 1% of weights' share of the table: {r['top_1_percent_of_weights_share_of_table']}")
print(f"card peak: {r['gpu']}")
result = run / "result.json"
if result.exists():
    res = json.loads(result.read_text())
    keys = [k for k in res if "rate" in k.lower() or "owl" in k.lower()]
    print("the run's own sampled result:", {k: res[k] for k in keys[:6]})
PY
