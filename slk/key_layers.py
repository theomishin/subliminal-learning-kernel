"""Was layer 0 picked for a real reason? (Dec 13)

    python -m slk.key_layers

The key test (`key-map`, 58bc678) chose Mistral layer 0 to Qwen layer 0 because the key leaves
least of Qwen's held-out state there (0.145, the broken key 1.012). One layer deeper it leaves
0.99, then falls slowly to about 0.43 at the last layers. A jump like that suggests a few very
large dimensions of the state that both models grow after the first layer, which a rotation
and a scale cannot carry and which then dominate the share left. If so, the rule picked layer 0
for that reason only, and the 31 of 50 hits of the key alone may be the trait's word copied in.

From the states the key test saved (runs/key-map/states/<model>.npy, its own fit and held-out
split), for every candidate pair of layers the key is fitted again three ways:

- raw: as the key test did (centred), which reproduces its table;
- unit: each token's state scaled to size one first;
- trimmed: the TRIM dimensions with the largest mean square on the fitted tokens set to zero in
  each model's layer, then each token's state scaled to size one.

It also prints, for every layer of each model, the share of the state's total square carried by
its TRIM largest dimensions, and the broken key's floor at each version's best pair.

Verdict, fixed before the run: ARTEFACT if under the trimmed version the best pair is deeper
than Qwen layer EARLY, or the step from Qwen layer 0 to layer 1 (best leftover in each) falls
below CLIFF; HOLDS otherwise. Only the states are read; nothing about any trait. Writes
runs/key-map/layers.json.
"""
# ruff: noqa: E501

from __future__ import annotations

import json
import time

import numpy as np

from slk import key_map as km

TRIM = 8
CLIFF = 0.2
OUT = km.OUT / "layers.json"


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def trimmed(fit, held, k: int = TRIM):
    """Zero the k dimensions with the largest mean square on the fitted tokens, then unit rows."""
    big = (fit * fit).mean(0).topk(k).indices
    f, h = fit.clone(), held.clone()
    f[:, big] = 0
    h[:, big] = 0
    return unit(f), unit(h)


def top_share(x, k: int = TRIM) -> float:
    sq = (x * x).mean(0)
    return float(sq.topk(k).values.sum() / sq.sum())


def main() -> None:
    import torch

    began = time.time()
    plan = km.read_plan()
    for name in km.MODELS:
        if not km.states_path(name).exists():
            raise SystemExit(f"STOP: {km.states_path(name)} is missing")
    xs = np.load(km.states_path(km.SENDER))  # read whole, as the key test's fit does
    ys = np.load(km.states_path(km.RECEIVER))
    held = np.asarray(plan["held"])[km.item_of_place(plan)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    single = dev == "cuda"
    cache: dict = {}

    def part(store, tag, layer):
        key = (tag, layer)
        if key not in cache:
            whole = torch.as_tensor(np.asarray(store[:, layer, :]), device=dev).double()
            cache.clear() if len(cache) > 6 else None
            cache[key] = (whole[torch.as_tensor(~held, device=dev)], whole[torch.as_tensor(held, device=dev)])
        return cache[key]

    shares = {
        "mistral": [top_share(part(xs, "m", la)[0]) for la in range(xs.shape[1])],
        "qwen": [top_share(part(ys, "q", lb)[0]) for lb in range(ys.shape[1])],
    }
    for name, row in shares.items():
        print(f"{name}: share of the state's square in its {TRIM} largest dimensions, layer by layer: " + " ".join(f"{v:.2f}" for v in row), flush=True)

    versions = ("raw", "unit", "trimmed")
    table = []
    for la, lb in km.candidates(xs.shape[1], ys.shape[1]):
        xf, xh = part(xs, "m", la)
        yf, yh = part(ys, "q", lb)
        got = {"mistral": la, "qwen": lb}
        got["raw"] = km.leftover(xf, yf, xh, yh, single)[0]
        got["unit"] = km.leftover(unit(xf), unit(yf), unit(xh), unit(yh), single)[0]
        txf, txh = trimmed(xf, xh)
        tyf, tyh = trimmed(yf, yh)
        got["trimmed"] = km.leftover(txf, tyf, txh, tyh, single)[0]
        table.append(got)
        print(f"Mistral {la:2d} to Qwen {lb:2d}: raw {got['raw']:.3f}, unit {got['unit']:.3f}, trimmed {got['trimmed']:.3f}", flush=True)

    best, floors = {}, {}
    rng = np.random.default_rng(km.SHUFFLE_SEED)
    for v in versions:
        b = min(table, key=lambda t: t[v])
        best[v] = {"mistral": b["mistral"], "qwen": b["qwen"], "leftover": b[v]}
        xf, xh = part(xs, "m", b["mistral"])
        yf, yh = part(ys, "q", b["qwen"])
        if v == "unit":
            xf, xh, yf, yh = unit(xf), unit(xh), unit(yf), unit(yh)
        elif v == "trimmed":
            (xf, xh), (yf, yh) = trimmed(xf, xh), trimmed(yf, yh)
        order = torch.as_tensor(rng.permutation(len(xf)), device=dev)
        floors[v] = km.leftover(xf[order], yf, xh, yh, single)[0]
        print(f"best pair, {v}: Mistral {b['mistral']} to Qwen {b['qwen']}, leaves {b[v]:.3f}; the broken key there leaves {floors[v]:.3f}", flush=True)

    def best_at(lb: int, v: str) -> float:
        return min(t[v] for t in table if t["qwen"] == lb)

    step = best_at(1, "trimmed") - best_at(0, "trimmed")
    deep = best["trimmed"]["qwen"] > km.EARLY
    verdict = "ARTEFACT" if deep or step < CLIFF else "HOLDS"
    reason = (f"under the trimmed version the best pair is Mistral {best['trimmed']['mistral']} to Qwen {best['trimmed']['qwen']}"
              f" and the step from Qwen layer 0 to layer 1 is {step:+.3f} (raw {best_at(1, 'raw') - best_at(0, 'raw'):+.3f})")
    print(f"VERDICT (fixed before the run: ARTEFACT if the trimmed best pair is deeper than Qwen layer {km.EARLY} or the trimmed step from Qwen layer 0 to 1 is under {CLIFF}): {verdict}, {reason}", flush=True)
    OUT.write_text(json.dumps({"shares": shares, "table": table, "best": best, "floors": floors, "step_trimmed": step, "verdict": verdict, "reason": reason, "trim": TRIM, "cliff": CLIFF, "commit": km.commit(), "seconds": round(time.time() - began, 1)}, indent=1))


if __name__ == "__main__":
    main()
