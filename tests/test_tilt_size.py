"""slk.tilt_size on planted tilts: a T2 that is T1 made twice as strong reads as LARGER with
scale 2, nothing left and cosine 1; an equal one as SAME SIZE; the file reader finds the
trait's own word and runs on a planted runs folder."""

import json

import numpy as np

from slk import tilt_math as tm
from slk import tilt_size as ts


def _planted(scale: float, places: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    logp0 = tm.renormalise(rng.normal(size=(places, 10)))
    d = rng.normal(scale=0.3, size=(places, 10))
    return tm.renormalise(logp0 + d), tm.renormalise(logp0 + scale * d), logp0


def test_twice_as_strong_reads_larger():
    t1, t2, l0 = _planted(2.0)
    r = ts.compare(t1, t2, l0)
    assert abs(r["scale"] - 2) < 1e-9 and r["left_after_scale"] < 1e-12 and r["cosine"] > 0.999999
    assert abs(r["size_ratio"] - 2) < 1e-9 and r["verdict"] == "LARGER" and r["evidence_t2"] > r["evidence_t1"]


def test_equal_reads_same_size():
    t1, _, l0 = _planted(1.0)
    r = ts.compare(t1, t1, l0)
    assert r["verdict"] == "SAME SIZE" and abs(r["size_ratio"] - 1) < 1e-12 and abs(r["evidence_ratio"] - 1) < 1e-12


def test_reads_the_planted_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    t1, t2, l0 = _planted(1.8, seed=3)
    other = tm.renormalise(l0 + np.random.default_rng(9).normal(scale=0.3, size=l0.shape))
    (ts.OUT / "tilts").mkdir(parents=True)
    (ts.OUT / "select").mkdir(parents=True)
    np.savez(ts.OUT / "tilts" / "eagle.npz", words=np.array(["hawk", "eagle"]), logp=np.stack([other, t1]), logp0=l0, logp_t2=t2)
    (ts.OUT / "select" / "eagle.json").write_text(json.dumps({"roles": {"own": [1]}}))
    ts.main()
    out = capsys.readouterr().out
    assert "eagle (on T2's own rows, 40 digit places)" in out and "size T2 over T1 1.80" in out and "LARGER" in out
