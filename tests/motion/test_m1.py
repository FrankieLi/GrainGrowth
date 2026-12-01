"""M1: mixture fit with errors-in-variables, grain bootstrap, tables."""
import numpy as np

from ggm.motion.m1.fit import fit, grain_weights, ols_origin


def synth(n=1500, m=(0.45, 0.6, 1.0), tau1=0.008, tau2=0.006, lam=0.9, out=0.0, seed=0):
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 3, n)
    k = rng.normal(-0.004, 0.012, n)
    x1 = k + rng.normal(0, tau1, n)
    x2 = lam * k + rng.normal(0, tau2, n)
    y = np.asarray(m)[cls] * k + rng.normal(0, 0.002, n)
    bad = rng.random(n) < out
    y[bad] = rng.uniform(-0.1, 0.1, bad.sum())
    return x1, x2, y, cls


def test_naive_regression_is_attenuated():
    x1, x2, y, cls = synth()
    b = ols_origin(x1, y, cls)
    assert np.all(b < 0.8 * np.array([0.45, 0.6, 1.0]))


def test_factor_eiv_recovers_slopes():
    x1, x2, y, cls = synth()
    r = fit(x1, y, cls, x2=x2, eiv="factor", outlier=False)
    assert np.allclose(r.m, [0.45, 0.6, 1.0], rtol=0.1)
    assert abs(r.tau1 - 0.008) < 0.0015


def test_fixed_tau_recovers_slopes():
    x1, x2, y, cls = synth()
    r = fit(x1, y, cls, eiv="fixed", tau1=0.008, outlier=False)
    assert np.allclose(r.m, [0.45, 0.6, 1.0], rtol=0.1)


def test_background_absorbs_outliers():
    x1, x2, y, cls = synth(out=0.05, seed=1)
    r = fit(x1, y, cls, x2=x2, eiv="factor", outlier=True)
    assert np.allclose(r.m, [0.45, 0.6, 1.0], rtol=0.12)
    assert 0.02 < r.pi < 0.1
    r0 = fit(x1, y, cls, x2=x2, eiv="factor", outlier=False)
    assert np.max(np.abs(r0.m / np.array([0.45, 0.6, 1.0]) - 1)) > \
        np.max(np.abs(r.m / np.array([0.45, 0.6, 1.0]) - 1))


def test_grain_weights():
    pairs = np.array([[1, 2], [2, 3], [1, 3]])
    w = grain_weights(pairs, np.random.default_rng(0))
    assert w.shape == (3,) and np.isclose(w.sum() * 2 / 2, w.sum())
    grains = np.unique(pairs)
    assert np.all(w >= 0) and w.max() <= len(grains)


def test_loio_recovers_exact_law():
    from ggm.motion.m1.law import loio
    rng = np.random.default_rng(3)
    F, K = 12, 5
    face = np.repeat(np.arange(F), K)
    k = np.tile(np.arange(1, K + 1), F)
    t = k - 0.5
    dt = np.ones_like(t)
    kap = rng.normal(0, 0.02, F * K)
    c = rng.normal(0, 1, F)
    d = 50 * kap + c[face]
    pred, ms = loio(face, k, t, dt, d, kap, "curv+drive")
    assert np.allclose(pred, d, atol=1e-8)
    assert all(abs(m - 50) < 1e-6 for m in ms.values())
    pred, _ = loio(face, k, t, dt, c[face] + 0.3 * (t - 2.5) * c[face], kap, "trend")
    assert np.allclose(pred, c[face] + 0.3 * (t - 2.5) * c[face], atol=1e-8)


def test_periodic_experiment_wraps():
    from types import SimpleNamespace
    from ggm.motion.m1.measure import PeriodicExperiment
    lab = np.arange(8, dtype=np.int16).reshape(2, 2, 2) + 1
    st = SimpleNamespace(fine=SimpleNamespace(labels=lab, spacing=[1.0, 1.0, 1.0],
                                              origin=[0.5, 0.5, 0.5]))
    f = PeriodicExperiment.source(st)
    p = np.array([[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [-0.5, 1.5, 1.5]])
    assert f(p).tolist() == [1, 1, lab[1, 1, 1]]
