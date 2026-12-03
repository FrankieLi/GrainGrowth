"""D6: grain-level MacPherson-Srolovitz terms (mean width, triple-line length) and the
composition regression."""
import numpy as np

from ggm.motion import d6
from ggm.motion.m1 import capbed as C


def _ball(n, R, c, periodic_shift=0):
    z, y, x = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    lab = np.where((z + 0.5 - c[0]) ** 2 + (y + 0.5 - c[1]) ** 2 + (x + 0.5 - c[2]) ** 2
                   < R ** 2, 1, 2).astype(np.int32)
    return np.roll(lab, periodic_shift, axis=(0, 1, 2))


def test_kelvin_ms_driving_is_zero():
    # 24 arccos(1/sqrt 3) + 12 arccos(1/3) = 12 pi: the Kelvin cell has D = 0 exactly
    L, E, V = d6.KelvinSpec(1.0, (0, 0, 0), (0, 0, 0)).truth_cell()
    assert abs(d6.ms_driving(L, E)) < 1e-12
    assert abs(V - 0.5) < 1e-12


def test_bubble_truth_ms_identity():
    # edge terms cancel at 120 degrees: D of each bubble = int kappa dA over its faces
    spec = C.BubbleSpec(r1=1.0, ratio=2.0, center=(0, 0, 0), axis=(0, 0, 1))
    tr = spec.truth()
    bt = d6.bubble_truth(spec)
    D1 = d6.ms_driving(bt[1][0], bt[1][1])
    D2 = d6.ms_driving(bt[2][0], bt[2][1])
    assert np.isclose(D1, -tr[(1, 3)][0] * tr[(1, 3)][1] - tr[(1, 2)][0] * tr[(1, 2)][1])
    assert np.isclose(D2, -tr[(2, 3)][0] * tr[(2, 3)][1] + tr[(1, 2)][0] * tr[(1, 2)][1])


def test_cap_truth_limits():
    R = 2.0
    L, E, V = d6.cap_truth(R, R * (1 - 1e-12))[1]
    assert np.isclose(L, 8 * np.pi * R, rtol=1e-5) and np.isclose(V, 4 / 3 * np.pi * R ** 3)
    L, E, V = d6.cap_truth(R, 0.0)[1]            # hemisphere: rim angle pi / 2
    assert np.isclose(L, 4 * np.pi * R + np.pi ** 2 * R) and np.isclose(E, 2 * np.pi * R)


def test_voxel_mean_width_sphere():
    lab = _ball(40, 10.0, (20.2, 19.7, 20.1))
    g = d6.grain_terms_vox(lab, 1.0, sigmas=(1.0, 1.25, 1.5, 2.0), cells=(2,))
    q = list(g["grain_id"]).index(1)
    w = {s: g["w"][s][q] for s in g["w"]}
    for name in ("q2", "quad"):
        assert abs(d6.L_candidates(w)[name] / (8 * np.pi * 10.0) - 1) < 0.02
    assert g["E"][2][q] == 0.0
    assert not g["wall"][q] and g["wall"][list(g["grain_id"]).index(2)]


def test_periodic_box_wraps():
    a = _ball(32, 7.0, (16, 16, 16))
    b = _ball(32, 7.0, (16, 16, 16), periodic_shift=15)   # ball split across every wall
    ga = d6.grain_terms_vox(a, 1.0, sigma_pairs=[(1.0, 2.0)], periodic=True)
    gb = d6.grain_terms_vox(b, 1.0, sigma_pairs=[(1.0, 2.0)], periodic=True)
    qa, qb = list(ga["grain_id"]).index(1), list(gb["grain_id"]).index(1)
    assert np.isclose(ga["two_pi_L"][(1.0, 2.0)][qa], gb["two_pi_L"][(1.0, 2.0)][qb])


def test_kelvin_cells_E_and_L_voxel():
    # BCC Voronoi cells (all edges triple lines) at R_eq = 6 voxels, cells off the walls
    rng = np.random.default_rng(3)
    A = d6.kelvin_A_for(6.0)
    box = 3.2 * A
    spec = d6.KelvinSpec(A, tuple(rng.uniform(0, box, 3)), tuple(rng.normal(size=3)))
    vol = C.measure_spec(spec, 1.0, rng.uniform(0, 1, 3), box)
    g = d6.grain_terms_vox(vol.labels, 1.0, sigmas=(1.0, 1.25, 1.5, 2.0), cells=(2,))
    L, E, V = spec.truth_cell()
    m = ~g["wall"]
    assert m.sum() >= 5
    assert abs(np.mean(g["E"][2][m]) / E - 1) < 0.04
    quad = [d6.L_candidates({s: g["w"][s][q] for s in g["w"]})["quad"]
            for q in np.flatnonzero(m)]
    assert abs(np.mean(quad) / L - 1) < 0.05
    assert abs(np.mean(g["V"][m]) / V - 1) < 0.01


def test_interval_and_vanish_k_on_ms_sphere():
    k = 1.3
    R0 = 10.0
    R = lambda t: np.sqrt(R0 ** 2 - 4 * k * t)          # dR/dt = -2 k / R
    V = lambda t: 4 / 3 * np.pi * R(t) ** 3
    D = lambda t: 8 * np.pi * R(t)
    t0, t1 = 0.0, 2.0
    kk = d6.interval_k(V(t0), V(t1), D(t0), D(t1), t1 - t0)
    assert abs(kk / k - 1) < 0.01
    t_life = R0 ** 2 / (4 * k)
    assert np.isclose(d6.vanish_k(V(0), D(0), t_life), k)


def test_huber_nnls_recovers_with_outliers():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (300, 3))
    beta = np.array([0.45, 0.6, 1.0])
    y = X @ beta + rng.normal(0, 0.01, 300)
    y[:15] += rng.normal(0, 3, 15)
    b, w, s = d6.huber_nnls(X, y)
    assert np.allclose(b, beta, atol=0.03)
    b2, _, _ = d6.huber_nnls(X, X @ np.array([0.0, -0.5, 1.0]))
    assert (b2 >= 0).all()


def test_composition_fit_scale_invariant_rows():
    rng = np.random.default_rng(1)
    n = 200
    f = rng.dirichlet([0.3, 0.8, 8.0], n)
    D = rng.uniform(-50, 200, n)
    S = rng.uniform(100, 1000, n)
    m = np.array([0.45, 0.6, 1.0])
    rate = (f @ m) * D
    assert np.allclose(d6.composition_fit(rate, D, f, S), m, atol=1e-6)
