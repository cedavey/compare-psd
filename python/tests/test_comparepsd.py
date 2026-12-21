import numpy as np
from scipy import signal
from comparepsd import compare_psd


def ar(phi, n, rng, e=None):
    e = rng.standard_normal(n + 500) if e is None else e
    return signal.lfilter([1.0], [1.0, -phi], e)[500:]


def reject_rate(gen, reps=600, key="p_smooth", **kw):
    return np.mean([compare_psd(*gen(), **kw)[key] < 0.05 for _ in range(reps)])


def test_false_positive_rate():
    rng = np.random.default_rng(0)
    g = lambda: (ar(0.9, 256, rng), ar(0.9, 256, rng))
    for key in ("p_smooth", "p_omnibus", "p_datadriven"):
        assert 0.025 < reject_rate(g, key=key) < 0.085


def test_power():
    rng = np.random.default_rng(1)
    assert reject_rate(lambda: (ar(0.5, 1024, rng), ar(0.8, 1024, rng)), reps=200) > 0.9


def test_shape_ignores_scale():
    rng = np.random.default_rng(2)
    g = lambda: (ar(0.5, 256, rng), 5 * ar(0.5, 256, rng))
    assert 0.025 < reject_rate(g, shape=True) < 0.085
    assert reject_rate(g, reps=100) > 0.95


def test_coherent_series():
    rng = np.random.default_rng(3)
    def g():
        a, b = rng.standard_normal((2, 1524))
        return ar(0.5, 1024, rng, a), ar(0.5, 1024, rng, np.sqrt(0.6) * a + np.sqrt(0.4) * b)
    assert 0.02 < reject_rate(g, reps=400, coherence="estimate") < 0.09
    # ignoring the coherence puts Q in its lower tail
    assert reject_rate(g, reps=100, key="p_lower") > 0.9


def test_band_and_fields():
    rng = np.random.default_rng(4)
    r = compare_psd(ar(0.5, 512, rng), ar(0.5, 512, rng), fs=100.0, band=(5, 20))
    assert r["f"].min() >= 5 and r["f"].max() <= 20 and r["K"] == len(r["z"])
    assert 0 <= r["p_smooth"] <= 1 and r["dof"] == r["K"]
