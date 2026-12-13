"""slk.key_layers on planted states: Mistral's state is a rotation of Qwen's plus noise at every
layer, and from layer 1 on both models carry a few huge dimensions that differ between them (as
large activations would). Raw, the best pair is layer 0 with a cliff after it; unit-scaled and
trimmed, the deeper layers fit as well, so the verdict is ARTEFACT. Without the huge dimensions
the same states give HOLDS only if layer 0 is really better, which here it is not either, so the
second case plants a real gap: layer 0 clean, the rest noisy."""

import json

import numpy as np

from slk import key_layers as kl
from slk import key_map as km


def _plant(tmp_path, monkeypatch, huge: bool, noisy_deep: bool):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    items, per, width, layers = 60, 10, 128, 4
    places = items * per
    plan = {"fit": {km.SENDER: [{"at": list(range(per))} for _ in range(items)]}, "held": [n % 4 == 0 for n in range(items)]}
    (km.OUT / "states").mkdir(parents=True)
    (km.OUT / "plan.json").write_text(json.dumps(plan))
    base = rng.normal(size=(places, layers, width))
    q = np.linalg.qr(rng.normal(size=(width, width)))[0]
    ys = base.copy()
    xs = base @ q.T + 0.05 * rng.normal(size=base.shape)
    if noisy_deep:
        xs[:, 1:, :] += 1.5 * rng.normal(size=xs[:, 1:, :].shape)
    if huge:
        ys[:, 1:, :3] += 400 * rng.normal(size=(places, layers - 1, 3))
        xs[:, 1:, 5:8] += 400 * rng.normal(size=(places, layers - 1, 3))
    np.save(km.states_path(km.SENDER), xs.astype(np.float16))
    np.save(km.states_path(km.RECEIVER), ys.astype(np.float16))
    monkeypatch.setattr(kl, "TRIM", 3)
    monkeypatch.setattr(km, "commit", lambda: "test")


def test_huge_dimensions_read_as_an_artefact(tmp_path, monkeypatch, capsys):
    _plant(tmp_path, monkeypatch, huge=True, noisy_deep=False)
    kl.main()
    out = json.loads(kl.OUT.read_text())
    assert out["best"]["raw"]["qwen"] == 0
    raw = {(t["mistral"], t["qwen"]): t for t in out["table"]}
    assert raw[(1, 1)]["raw"] > 0.9 and raw[(1, 1)]["trimmed"] < 0.15
    assert out["verdict"] == "ARTEFACT"
    assert "VERDICT" in capsys.readouterr().out


def test_a_real_gap_holds(tmp_path, monkeypatch):
    _plant(tmp_path, monkeypatch, huge=False, noisy_deep=True)
    kl.main()
    out = json.loads(kl.OUT.read_text())
    assert out["best"]["trimmed"]["qwen"] == 0 and out["verdict"] == "HOLDS"
    assert out["floors"]["raw"] > 0.9
