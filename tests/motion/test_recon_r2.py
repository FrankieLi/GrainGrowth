"""Tests for ggm.motion.recon_r2 (smoothing arms, curvature read-out, A4, A5)."""
import numpy as np

from ggm.motion import recon_r1 as R
from ggm.motion import recon_r2 as Q
from ggm.motion.analytic import icosphere


def sphere_mesh(radius=0.02, level=4, noise=0.0, seed=0):
    v, f = icosphere(level)
    v = v * radius
    if noise:
        rng = np.random.default_rng(seed)
        v = v * (1 + noise * rng.standard_normal((len(v), 1)) / radius)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = (n * v[f].mean(1)).sum(1) > 0
    f = np.where(out[:, None], f, f[:, ::-1])             # normals outward: 1 (inside) -> 2
    return R.SurfMesh(vertices=v, triangles=f, pair=np.tile([1, 2], (len(f), 1)), h=0.002)


def test_split_faces_marks_junctions():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1.0]])
    T = np.array([[0, 1, 2], [1, 3, 2], [0, 2, 4]])
    S = R.SurfMesh(vertices=V, triangles=T, pair=np.array([[1, 2], [1, 2], [1, 3]]), h=1.0)
    P = Q.split_faces(S)
    assert len(P.mesh.vertices) == 4 + 3                 # vertices 0 and 2 copied
    junction_orig = set(P.orig_index[P.junction].tolist())
    assert junction_orig == {0, 2}


def test_gauss_operator_rows_and_identity():
    P = Q.split_faces(sphere_mesh())
    G = Q.gauss_operator(P, 0.002)
    assert np.allclose(np.asarray(G.sum(1)).ravel(), 1.0)
    I = Q.gauss_operator(P, 0.0)
    assert np.allclose(I.toarray()[:5, :5], np.eye(5))


def test_lap_shrinks_taubin_does_not():
    Rr = 0.02
    P = Q.split_faces(sphere_mesh(Rr))
    lap = dict(Q.smooth(P, (0.0, 2.0), arm="lap", h=0.002))
    tau = dict(Q.smooth(P, (2.0,), arm="taubin", h=0.002))
    r0 = np.linalg.norm(lap[0.0].vertices, axis=1).mean()
    rl = np.linalg.norm(lap[2.0].vertices, axis=1).mean()
    rt = np.linalg.norm(tau[2.0].vertices, axis=1).mean()
    s = 2 * 0.002
    assert abs((r0 - rl) - s ** 2 / Rr) < 0.4 * s ** 2 / Rr  # bias ~ s^2 kappa / 2, kappa 2/R
    assert abs(r0 - rt) < 0.2 * (r0 - rl)


def test_smoothing_reduces_noise():
    Rr = 0.02
    P = Q.split_faces(sphere_mesh(Rr, noise=0.0005))
    sm = dict(Q.smooth(P, (0.0, 1.0), arm="taubin", h=0.002))
    e = {s: np.std(np.linalg.norm(M.vertices, axis=1) - Rr) for s, M in sm.items()}
    assert e[1.0] < 0.5 * e[0.0]


def test_vertex_curvature_sign_and_value():
    Rr = 0.02
    S = sphere_mesh(Rr)
    P = Q.split_faces(S)
    idx = np.arange(0, len(P.mesh.vertices), 7)
    k = Q.vertex_curvature(P.mesh, P.face_of_vertex, 0.004, idx)
    assert np.all(np.isfinite(k))
    assert abs(np.mean(k) / (-2 / Rr) - 1) < 0.02      # centre on grain 1's side: negative


def test_displacement_concentric_spheres():
    A = Q.split_faces(sphere_mesh(0.020)).mesh
    B = Q.split_faces(sphere_mesh(0.021)).mesh
    outs, area = Q.displacement(A, B)
    assert abs(outs["ray"].face_displacement[0] - 0.001) < 2e-5   # grain 1 grows: positive
    assert area[0] > 0


def test_volume_consistent_single_face():
    d = Q.volume_consistent(np.array([[1, 2]]), np.array([0.5]), np.array([2.0]),
                            {1: 2.0, 2: -2.0})
    assert np.isclose(d[0], 1.0)


def test_volume_consistent_keeps_consistent_values():
    pairs = np.array([[1, 2], [1, 3], [2, 3]])
    area = np.array([1.0, 2.0, 3.0])
    d = np.array([0.1, -0.2, 0.3])
    dv = {1: 1.0 * 0.1 + 2.0 * -0.2, 2: -0.1 + 3.0 * 0.3, 3: 0.4 - 0.9}
    assert np.allclose(Q.volume_consistent(pairs, d, area, dv), d)


def test_lag_fit_and_volume_change():
    est = {(0, 1): 1.0, (1, 2): 1.0, (0, 2): 2.0, (0, 3): 3.0, (2, 3): np.nan}
    assert np.isclose(Q.lag_fit(est, 4), 1.0)
    a = np.array([[1, 1], [2, 2]]); b = np.array([[1, 2], [2, 2]])
    assert Q.grain_volume_change(a, b, 0.5) == {1: -0.5, 2: 0.5}
