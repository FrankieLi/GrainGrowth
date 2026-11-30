"""Tests for ggm.motion.junctions (R3)."""
import numpy as np

from ggm.motion import junctions as J
from ggm.motion.recon_r1 import SurfMesh

UM = 1e-3


def three_grain_labels(n=48, h=1.0, center=(0.0, 23.3, 24.7), angles=(90.0, 210.0, 330.0)):
    """Straight triple line along z at `center` (y, x), three planar faces leaving it at
    `angles` (degrees in the y-x plane); grains 1, 2, 3 fill the sectors between them."""
    z, y, x = np.meshgrid(*(np.arange(n) * h,) * 3, indexing="ij")
    ang = np.degrees(np.arctan2(y - center[1], x - center[2])) % 360
    a = np.sort(np.asarray(angles) % 360)
    lab = np.full(ang.shape, 3, np.int32)
    lab[(ang >= a[0]) & (ang < a[1])] = 1
    lab[(ang >= a[1]) & (ang < a[2])] = 2
    return lab


def test_voxel_points_find_the_line():
    lab = three_grain_labels()
    tl, qp = J.voxel_junction_points(lab, (0, 0, 0), 1.0)
    assert list(tl) == [(1, 2, 3)] and not qp
    P = tl[(1, 2, 3)]
    assert np.all(np.hypot(P[:, 1] - 23.3, P[:, 2] - 24.7) < 1.5)


def test_smooth_and_wedge_arms_on_120_degree_line():
    lab = three_grain_labels()
    d = dict(vox_tl=J.voxel_junction_points(lab, (0, 0, 0), 1.0)[0], vox_qp={},
             vox_faces=J.voxel_face_points(lab, (0, 0, 0), 1.0))
    truth = J.JunctionSet([(1, 2, 3)], [np.array([[0, 23.3, 24.7], [47, 23.3, 24.7]])])
    keep = lambda P: (P[:, 0] > 3) & (P[:, 0] < 44)
    err = {}
    for arm in ("vox-raw", "vox-smooth", "wedge120-vox", "wedgefree-vox"):
        e = J.estimate_junctions(arm, 1.0, **d)
        err[arm] = J.score_lines(e, truth, step=0.25, keep=keep)["pos"].mean()
    assert err["vox-smooth"] < 0.6
    assert err["wedge120-vox"] < 0.3          # sub-voxel apex on a 120-degree junction


def test_velocity_matching_translation():
    L0 = np.stack([np.linspace(0, 10, 21), np.zeros(21), np.zeros(21)], 1)
    a = J.JunctionSet([(1, 2, 3)], [L0], [(1, 2, 3, 4)], [np.zeros(3)])
    b = J.JunctionSet([(1, 2, 3)], [L0 + [0.3, 2.0, -1.0]], [(1, 2, 3, 4)], [np.ones(3)])
    v, qv = J.match_velocity(b, a, 2.0)
    ok = np.isfinite(v[0]).all(1)
    assert ok.sum() >= 15
    np.testing.assert_allclose(v[0][ok], np.tile([0, 1.0, -0.5], (ok.sum(), 1)), atol=1e-12)
    np.testing.assert_allclose(qv[0], [0.5, 0.5, 0.5])


def test_frechet_and_subline():
    P = np.stack([np.linspace(0, 10, 11), np.zeros(11), np.zeros(11)], 1)
    assert J.frechet(P, P + [0, 0.5, 0]) == 0.5
    sub = J.subline(P, np.array([7.2, 1, 0]), np.array([2.5, -1, 0]))
    assert sub[0][0] == 7.2 and sub[-1][0] == 2.5     # runs from the first point's end
    assert J.frechet(P[3:8][::-1], sub) <= 0.5


def test_quad_point_from_lines():
    q = np.array([1.0, 2.0, 3.0])
    dirs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    lines = [((1, 2, 3, 4)[:k] + (1, 2, 3, 4)[k + 1:],
              q + np.linspace(0.5, 6, 12)[:, None] * d) for k, d in enumerate(dirs)]
    keys, pos = J.quad_points(lines, {(1, 2, 3, 4): np.array([q + 0.4])}, 1.0,
                              from_lines=True)
    assert keys == [(1, 2, 3, 4)]
    assert np.linalg.norm(pos[0] - q) < 0.02


def test_face_mean_variants_linear_field():
    rng = np.random.default_rng(0)
    P = np.stack([np.zeros(400), rng.uniform(0, 10, 400), rng.uniform(0, 10, 400)], 1)
    val = 2.0 + 0.3 * P[:, 1]
    fit = P[:, 1] < 6                        # the estimator trusts only part of the face
    r = J.face_mean_variants(P, np.tile([1, 2], (400, 1)), np.ones(400), val, fit,
                             np.ones(400, bool))[(1, 2)]
    assert abs(r["extrap"] - val.mean()) < 1e-9
    assert abs(r["interior"] - val[fit].mean()) < 1e-12
    assert not r["fallback"]


def test_boundary_curvature_spherical_cap():
    R, n = 50.0, 40
    th = np.linspace(0, 0.6, n)
    ph = np.linspace(0, 2 * np.pi, 4 * n, endpoint=False)
    T, PH = np.meshgrid(th[1:], ph, indexing="ij")
    V = np.concatenate([[[R, 0, 0]], np.stack([R * np.cos(T), R * np.sin(T) * np.cos(PH),
                                               R * np.sin(T) * np.sin(PH)], -1).reshape(-1, 3)])
    m = 4 * n
    tris = [[0, 1 + k, 1 + (k + 1) % m] for k in range(m)]
    for r in range(n - 2):
        for k in range(m):
            a, b = 1 + r * m + k, 1 + r * m + (k + 1) % m
            tris += [[a, a + m, b], [b, a + m, b + m]]
    tris = np.array(tris)
    v = V[tris]
    nrm = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    flip = (nrm * v.mean(1)).sum(1) < 0              # normals outward: grain 1 inside
    tris[flip] = tris[flip][:, [0, 2, 1]]
    S = SurfMesh(V, tris, np.tile([1, 2], (len(tris), 1)), 1.0)
    k = J.boundary_curvature(S)[(1, 2)]
    # sphere of grain 1: kappa = -2/R; the first-row conormal sits half a row (0.0077 rad)
    # inside the rim, which reads 1.1% low here (dtheta / (2 tan theta0))
    assert abs(k / (-2 / R) - 1) < 0.015
