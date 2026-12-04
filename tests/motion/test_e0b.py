"""E0b helpers on synthetic arrays: class map fallback, mixture prediction, judge, tails."""
import numpy as np

from ggm.motion import e0b


def test_class_map_fallback_to_pooled():
    Qf = dict(twin=2.0, low_angle=1.0, general=0.9)
    Qn = dict(twin=1.0, low_angle=1.0, general=1.0)
    n = dict(twin=150, low_angle=40, general=900)
    m = e0b.class_map(Qf, Qn, n, M_pooled=0.95, min_rows=100)
    assert m["twin"] == (2.0, True)
    assert m["low_angle"] == (0.95, False)
    assert np.isclose(m["general"][0], 0.9) and m["general"][1]


def test_mixture_recovers_exact_map_and_composition_shift():
    # target with different class shares: the stratified map predicts exactly when each class
    # obeys its own M, while a pooled map built on the source composition does not
    M = dict(twin=1.7, general=0.9)
    Qn = dict(twin=1.0, general=1.1)
    Qf = {c: M[c] * Qn[c] for c in M}
    n_t = dict(twin=50 * 4, general=950 * 4)
    r = e0b.mixture(n_t, M, Qn, 1.08, 100, Qf, 1.0)
    assert np.isclose(r["ratio"], 1.0)
    assert np.isclose(sum(r["shares"].values()), 1.0)
    # small target cell takes the pooled Q values on both sides
    r2 = e0b.mixture(dict(twin=10, general=1000), M, Qn, 2.0, 100, Qf, 3.0)
    w = 10 / 1010
    assert np.isclose(r2["pred"], w * 1.7 * 2.0 + (1 - w) * 0.9 * 1.1)
    assert np.isclose(r2["obs"], w * 3.0 + (1 - w) * 0.99)


def test_judge_band_and_upper_bound():
    assert e0b.judge(1.10, 1.20, 0.85, 1.15, 1.25)
    assert not e0b.judge(1.18, 1.20, 0.85, 1.15, 1.25)
    assert not e0b.judge(1.10, 1.26, 0.85, 1.15, 1.25)
    assert not e0b.judge(1.10, None, 0.85, 1.15, 1.25)
    assert not e0b.judge(np.nan, 1.0, 0.85, 1.15, 1.25)


def test_binned_tail_rates_standardise_per_bin():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 1, 20000), rng.normal(0, 10, 20000)]
    b = np.r_[np.zeros(20000, int), np.ones(20000, int)]
    t = e0b.binned_tail_rates(x, b)
    assert abs(t["gt3"] - 2.7e-3) < 1.5e-3          # Gaussian in each bin
    pooled = np.abs(x) / (1.4826 * np.median(np.abs(x)))
    assert np.mean(pooled > 3) > 5 * t["gt3"]         # pooling bins would inflate it
    assert t["rows"] == 40000


def test_outlier_rule_and_twin_systematic():
    r = e0b.outlier_rule(0.06, 0.04, 0.05, 1.5)
    assert np.isclose(r["threshold"], 0.075) and r["keep_background_only"]
    assert not e0b.outlier_rule(0.08, 0.04, 0.05, 1.5)["keep_background_only"]
    u = e0b.twin_systematic(1.6, 1.4, [0.8, 0.85, 0.9, 0.95, 1.0, 1.05])
    assert 0.18 < u < 0.21                            # 2.5th percentile about 0.81


def test_classes_of_pairs_missing_orientation():
    quats = {1: np.array([1.0, 0, 0, 0]), 2: np.array([1.0, 0, 0, 0])}
    cls = e0b.classes_of_pairs([[1, 2], [1, 3]], quats, lambda a, b: np.full(len(a), 2))
    assert cls.tolist() == [2, -1]
