"""M1c: piece rule on 2-to-1 and 1-to-2 faces, far-landing guard, regression calibration,
size-dependent EIV prior, bracketed survival timing."""
import numpy as np

from ggm.motion import recon_r1 as R
from ggm.motion.m1 import geom
from ggm.motion.m1 import rcal
from ggm.motion.m1 import survival as SV
from ggm.motion.m1.eiv import fit_eiv


def _square(z, y0, x0, n=6, s=1.0, off=0):
    y, x = np.meshgrid(np.linspace(0, s, n), np.linspace(0, s, n), indexing="ij")
    V = np.c_[np.full(y.size, z), y.ravel() + y0, x.ravel() + x0]
    idx = np.arange(y.size).reshape(n, n)
    a, b, c, d = (idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(),
                  idx[1:, 1:].ravel())
    F = np.r_[np.c_[a, b, d], np.c_[a, d, c]]
    if np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]])[0] < 0:
        F = F[:, [0, 2, 1]]
    return V, F + off


def _mesh(pieces, s=1.0):
    Vs, Fs, off = [], [], 0
    for (z, y0, x0) in pieces:
        V, F = _square(z, y0, x0, s=s, off=off)
        Vs.append(V); Fs.append(F); off += len(V)
    F = np.concatenate(Fs)
    return R.SurfMesh(vertices=np.concatenate(Vs), triangles=F,
                      pair=np.tile([1, 2], (len(F), 1)), h=0.25)


def test_piece_ray_two_to_one():
    # A: the face near the origin plus a larger far piece (across a periodic wall); B: only
    # the near piece, moved +0.2. The far piece has more area, so without the guard it would
    # own the single destination piece by area share; the far-landing guard unmatches it.
    A = _mesh([(0.0, 0.0, 0.0)])
    big = _mesh([(0.0, 40.0, 0.0)], s=1.5)
    A = R.SurfMesh(vertices=np.r_[A.vertices, big.vertices],
                   triangles=np.r_[A.triangles, big.triangles + len(A.vertices)],
                   pair=np.tile([1, 2], (len(A.triangles) + len(big.triangles), 1)), h=0.25)
    B = _mesh([(0.2, 0.0, 0.0)])
    pr, d, rej, npa, npb = geom.piece_ray(A, B)
    assert npa[0] == 2 and npb[0] == 1
    assert abs(d[0] - 0.2) < 1e-9
    assert rej[0] > 0.3


def test_piece_ray_one_to_two():
    # A: one piece; B: the piece moved +0.2 and a new piece far away (entered across a wall)
    A = _mesh([(0.0, 0.0, 0.0)])
    B = _mesh([(0.2, 0.0, 0.0), (3.0, 40.0, 40.0)])
    pr, d, rej, npa, npb = geom.piece_ray(A, B)
    assert npa[0] == 1 and npb[0] == 2
    assert abs(d[0] - 0.2) < 1e-9
    # forward rays (1 source piece, 2 destination pieces) were already handled in M1b; the
    # backward rays (2 to 1) from the new piece were not, and must be rejected
    assert rej[0] > 0.3


def test_piece_ray_single_piece_far_jump_unmatched():
    # one piece on each side, 40 apart (a face that jumped across a periodic wall): no value
    A = _mesh([(0.0, 0.0, 0.0)])
    B = _mesh([(0.0, 40.0, 0.0)])
    _, d, rej, _, _ = geom.piece_ray(A, B)
    assert np.isnan(d[0]) and rej[0] == 1.0
    _, d0, _, _, _ = geom.piece_ray(A, B, far_h=None)
    assert np.isfinite(d0[0])


def test_piece_ray_fast_single_piece_kept():
    # a single piece moving 1.5 (6 h) is not touched by the guard
    A = _mesh([(0.0, 0.0, 0.0)], s=3.0)
    B = _mesh([(1.5, 0.0, 0.0)], s=3.0)
    _, d, rej, _, _ = geom.piece_ray(A, B)
    assert abs(d[0] - 1.5) < 1e-9 and rej[0] == 0.0


def _rc_data(n=6000, seed=5):
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 3, n)
    m = np.array([0.45, 0.6, 1.0])
    size = np.exp(rng.uniform(np.log(4), np.log(300), n))
    k = rng.normal(0.0, 0.03 * (size / 64) ** -0.4)         # spread falls with face size
    sd = 0.17 * size ** -0.71
    x = k + sd * rng.normal(size=n)
    y = m[cls] * k + rng.normal(0, 0.002, n)
    return x, sd, y, cls, size, m


def test_regression_calibration_recovers_slopes():
    x, sd, y, cls, size, m = _rc_data()
    bins = [0, 8, 16, 32, 64, 128, 256, 1e9]
    r = rcal.fit_rc(x, sd ** 2, y, cls, size, bins=bins, outlier=False)
    assert r.ok
    assert np.allclose(r.m, m, rtol=0.05)
    # with injected outliers the background keeps the slopes
    rng = np.random.default_rng(1)
    yo = y.copy()
    hit = rng.random(len(y)) < 0.05
    yo[hit] = rng.uniform(-0.2, 0.2, hit.sum())
    r2 = rcal.fit_rc(x, sd ** 2, yo, cls, size, bins=bins)
    assert np.allclose(r2.m, m, rtol=0.07)
    assert 0.02 < r2.pi < 0.1


def test_row_noise_var():
    v = rcal.row_noise_var(np.array([1.0, 1.0, np.nan]), np.array([1.0, np.nan, 2.0]), 0.5)
    assert np.allclose(v, [0.75, 1.0, 4.0])


def test_eiv_size_prior_runs_and_recovers():
    x, sd, y, cls, size, m = _rc_data(4000, 7)
    g = ((size / 64) ** (-2 * 0.71))[:, None]
    z = np.log(size / 64)
    r = fit_eiv(x[:, None], y, cls, g=g, outlier=False, z=z,
                tau_fixed=[0.17 * 64 ** -0.71])
    assert r.ok
    assert np.allclose(r.m, m, rtol=0.06)
    assert np.all(r.extra["ab"][1] < 0)                       # spread falls with size


def test_bracket_life_sphere_exact():
    # R^2 = R0^2 - 4 M gamma t sampled at t = 0, 1, 2: V^(2/3) is linear, so the
    # extrapolated life is exact when it falls inside the bracket
    mg, R0 = 1.0, np.sqrt(4 * 1.0 * 2.6)                 # vanishes at t = 2.6
    V = lambda t: 4 / 3 * np.pi * (R0 ** 2 - 4 * mg * t) ** 1.5
    s0, s1 = V(1.0) ** (2 / 3), V(2.0) ** (2 / 3)
    t, ok = SV.bracket_life(s0, s1, 1.0, 1.0)
    assert ok and abs(t - 0.6) < 1e-9
    tm, _ = SV.bracket_life(s0, s1, 1.0, 1.0, mode="midpoint")
    assert tm == 0.5
    # outside the bracket: clipped to dt
    t2, _ = SV.bracket_life(1.0, 0.99, 1.0, 1.0)
    assert t2 == 1.0
    # no previous state: midpoint
    t3, ok3 = SV.bracket_life(np.nan, 1.0, 1.0, 1.0)
    assert t3 == 0.5 and not ok3
    # MS grain rate at the start equals A v for a sphere
    y, x = SV.grain_term(V(2.0), 8 * np.pi * np.sqrt(R0 ** 2 - 8), 4 * np.pi * (R0 ** 2 - 8),
                         0.6, 1.0)
    assert abs(y / x - mg) < 1e-9
