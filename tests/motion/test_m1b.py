"""M1b: rim-identity curvature, grain integrals, piece-matched rays, multi-indicator EIV,
exact calibration beds."""
import numpy as np

from ggm.motion import recon_r1 as R
from ggm.motion.analytic import icosphere
from ggm.motion.m1 import capbed as C
from ggm.motion.m1 import geom
from ggm.motion.m1.eiv import fit_eiv, ols_origin


def _sphere(level=4, r=1.0):
    V, F = icosphere(level)
    V = V * r
    c = V[F].mean(1)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (n * c).sum(1) < 0
    F = F.copy()
    F[flip] = F[flip][:, ::-1]          # outward
    return V, F


def test_rim_identity_cap_sign_and_value():
    r = 2.0
    V, F = _sphere(5, r)
    for zc in (-0.5, 0.0, 0.6):
        keep = V[F].mean(1)[:, 2] < zc * r
        S = R.SurfMesh(vertices=V, triangles=F[keep], pair=np.tile([1, 2], (keep.sum(), 1)),
                       h=1.0)
        rc = geom.rim_curvature(S)
        assert rc["pair"].tolist() == [[1, 2]]
        # grain 1 inside, normals 1 -> 2 outward: D-N23 kappa = -2 / R
        assert abs(rc["kappa"][0] / (-2 / r) - 1) < 0.02     # jagged polyhedral rim
        assert 0 < rc["q"][0] <= 1


def test_rim_identity_flat_face_is_zero():
    x, y = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
    V = np.c_[np.zeros(x.size), y.ravel(), x.ravel()] + 0.01 * np.random.default_rng(0).normal(
        size=(x.size, 3)) * np.array([0, 1, 1])
    idx = np.arange(x.size).reshape(11, 11)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    S = R.SurfMesh(vertices=V, triangles=F, pair=np.tile([3, 5], (len(F), 1)), h=1.0)
    assert abs(geom.rim_curvature(S)["kappa"][0]) < 1e-12


def test_grain_integrals_sphere():
    r = 3.0
    V, F = _sphere(4, r)
    S = R.SurfMesh(vertices=V, triangles=F, pair=np.tile([1, 2], (len(F), 1)), h=1.0)
    gi = geom.grain_integrals(S)
    # int kappa dA = (2 / r) 4 pi r^2 for grain 1 (convex), the same magnitude, negative,
    # for grain 2 seen from outside
    assert abs(gi[1]["curv"] / (8 * np.pi * r) - 1) < 0.01
    assert abs(gi[2]["curv"] / (-8 * np.pi * r) - 1) < 0.01
    assert gi[1]["E"] == 0 and gi[1]["open_edges"] == 0
    assert abs(geom.ms_integral(gi[1]) - gi[1]["curv"]) < 1e-12


def _square(z, y0, x0, n=6, s=1.0, off=0):
    y, x = np.meshgrid(np.linspace(0, s, n), np.linspace(0, s, n), indexing="ij")
    V = np.c_[np.full(y.size, z), y.ravel() + y0, x.ravel() + x0]
    idx = np.arange(y.size).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    # normal +z (1 -> 2)
    F = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    F = F[:, [0, 2, 1]] if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])[0] < 0 else F
    return V, F + off


def _mesh(pieces):
    Vs, Fs, off = [], [], 0
    for (z, y0, x0) in pieces:
        V, F = _square(z, y0, x0, off=off)
        Vs.append(V); Fs.append(F); off += len(V)
    F = np.concatenate(Fs)
    return R.SurfMesh(vertices=np.concatenate(Vs), triangles=F,
                      pair=np.tile([1, 2], (len(F), 1)), h=1.0)


def test_piece_ray_rejects_pieces_without_counterpart():
    # A: two pieces far apart; B: the first piece moved by +0.2 along its normal, the second
    # piece gone (crossed a periodic wall) and a new piece appears far away
    A = _mesh([(0.0, 0.0, 0.0), (0.0, 50.0, 0.0)])
    B = _mesh([(0.2, 0.0, 0.0), (5.0, 0.0, 50.0)])
    pr, d, rej, npa, npb = geom.piece_ray(A, B)
    assert npa[0] == 2 and npb[0] == 2
    assert abs(d[0] - 0.2) < 1e-9          # i grows along +z: positive displacement
    assert rej[0] > 0.4
    # without the piece rule the far pieces pull the mean
    from ggm.motion import recon_r2 as Q
    outs, _ = Q.displacement(A, B)
    assert abs(outs["ray"].face_displacement[0] - 0.2) > 1.0


def test_fit_eiv_three_indicators_missing():
    rng = np.random.default_rng(3)
    n = 4000
    cls = rng.integers(0, 3, n)
    m = np.array([0.45, 0.6, 1.0])
    k = rng.normal(-0.002, 0.012, n)
    lam = np.array([1.0, 0.9, 1.1])
    tau = np.array([0.004, 0.003, 0.008])
    g = np.exp(rng.normal(0, 0.4, (n, 3)))
    X = lam * k[:, None] + tau * np.sqrt(g) * rng.normal(size=(n, 3))
    X[rng.random((n, 3)) < [0.05, 0.7, 0.5]] = np.nan
    y = m[cls] * k + rng.normal(0, 0.002, n)
    r = fit_eiv(X, y, cls, g=g, outlier=False)
    assert r.ok
    assert np.allclose(r.m, m, rtol=0.08)
    assert np.allclose(r.lam, lam, rtol=0.08)
    has = np.isfinite(X).any(1)
    xm = np.where(has, np.nansum(X, 1) / np.maximum(np.isfinite(X).sum(1), 1), np.nan)
    assert np.all(ols_origin(xm, y, cls) < 0.95 * m)       # attenuated without EIV


def test_bubble_geometry():
    sp = C.BubbleSpec(r1=1.0, ratio=2.0, center=(0.0, 0.0, 0.0), axis=(1.0, 0.0, 0.0))
    D, x, rho, r3, s3 = sp._geom()
    jp = np.array([x, rho, 0.0])          # junction point, (z, y, x), axis along z
    c1 = np.zeros(3)
    c2 = np.array([D, 0.0, 0.0])
    c3 = np.array([s3, 0.0, 0.0])
    assert abs(np.linalg.norm(jp - c1) - 1.0) < 1e-12
    assert abs(np.linalg.norm(jp - c2) - 2.0) < 1e-12
    assert abs(np.linalg.norm(jp - c3) - r3) < 1e-12
    # 120 degrees between the outward normals of the two bubbles at the junction
    n1, n2 = (jp - c1) / 1.0, (jp - c2) / 2.0
    assert abs(np.degrees(np.arccos(n1 @ n2)) - 60.0) < 1e-9
    lab = sp.labels(np.array([[-0.5, 0, 0], [D + 1.0, 0, 0], [10.0, 10, 10]]))
    assert lab.tolist() == [1, 2, 3]
    tr = sp.truth()
    assert tr[(1, 3)][0] == -2.0 and tr[(2, 3)][0] == -1.0 and tr[(1, 2)][0] == -2 / r3


def test_ms_self_similar_rate_factor():
    # V ~ (t_v - t)^1.5 (MacPherson-Srolovitz shrinkage, exact for a sphere under
    # R^2 = R0^2 - 4 M gamma t): the rate at the start is 1.5 V / t_life
    mg, R0 = 1.0, 5.0
    tv = R0 ** 2 / (4 * mg)
    rate0 = 4 * np.pi * R0 ** 2 * 2 * mg / R0          # A v
    V0 = 4 / 3 * np.pi * R0 ** 3
    assert abs(1.5 * V0 / tv / rate0 - 1) < 1e-12
