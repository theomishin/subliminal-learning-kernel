"""slk.tilt_perp on planted tilts: one extra piece shared by every trait, a sharpening, and an
extra piece of each trait's own."""

import numpy as np

from slk import tilt_perp as tp


def logsm(x):
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def plant(folder, kind, n_traits=8, places=400, seed=0):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    shared = rng.normal(size=10)
    for k in range(n_traits):
        trait = f"t{k}"
        logp0 = logsm(rng.normal(size=(places, 10)) * 2)
        g1 = rng.normal(size=(places, 10)) * 0.5 + rng.normal(size=10)
        if kind == "shared":
            extra = shared + 0.05 * rng.normal(size=(places, 10))
        elif kind == "sharpen":
            extra = 0.4 * (logp0 - logp0.mean(-1, keepdims=True))
        else:
            extra = rng.normal(size=10) + 0.3 * rng.normal(size=(places, 10))
        t1 = logsm(logp0 + g1)
        t2 = logsm(logp0 + 1.05 * g1 + extra)
        words = np.array([trait, "other"])
        logp = np.stack([t1, logsm(logp0)]).astype(np.float32)
        np.savez(folder / f"{trait}.npz", words=words, logp=logp, logp0=logp0.astype(np.float32), logp_t2=t2.astype(np.float32))


def run(tmp_path, kind):
    plant(tmp_path / "tilts", kind)
    r = tp.read(tmp_path / "tilts")
    hm = float(np.median(tp.pair_cosines({t: x["h_profile"] for t, x in r.items()})))
    sm = float(np.median([x["sharp_share"] for x in r.values()]))
    return tp.verdict(hm, sm), hm, sm


def test_a_piece_shared_by_every_trait_is_a_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr("slk.tilt_size.OUT", tmp_path)
    v, hm, _ = run(tmp_path, "shared")
    assert v.startswith("FINGERPRINT") and hm > 0.9


def test_a_sharpening_is_a_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr("slk.tilt_size.OUT", tmp_path)
    v, _, sm = run(tmp_path, "sharpen")
    assert v.startswith("FINGERPRINT") and sm > 0.9


def test_each_traits_own_piece_is_its_own(tmp_path, monkeypatch):
    monkeypatch.setattr("slk.tilt_size.OUT", tmp_path)
    v, hm, sm = run(tmp_path, "own")
    assert v.startswith("TRAIT'S OWN"), (hm, sm)
