import numpy as np
import pytest

from ggm.motion import meshgeom as mg
from ggm.motion import recon_r1 as R
from ggm.motion.t0 import shape_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def _sphere_mesh(radius, edge=4 * UM, inside=1, outside=2, centre=(0.1, 0.1, 0.1)):
    V, F = mg.geodesic_sphere(radius, edge)
    V = V + np.asarray(centre)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = ((V[F].mean(1) - np.asarray(centre)) * n).sum(1) > 0
    F = np.where(out[:, None], F, F[:, [0, 2, 1]])          # outward normals
    if inside > outside:
        F = F[:, [0, 2, 1]]
    pair = np.tile(sorted((inside, outside)), (len(F), 1))
    return R.SurfMesh(vertices=V, triangles=F, pair=pair, h=4 * UM)


def test_closest_point_triangle_brute_force():
    rng = np.random.default_rng(0)
    a, b, c = (rng.normal(size=(200, 3)) for _ in range(3))
    p = rng.normal(size=(200, 3)) * 2
    q = R.closest_point_triangle(p, a, b, c)
    u, v = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
    keep = (u + v) <= 1
    u, v = u[keep], v[keep]
    for k in range(0, 200, 20):
        pts = a[k] + u[:, None] * (b[k] - a[k]) + v[:, None] * (c[k] - a[k])
        dmin = np.linalg.norm(pts - p[k], axis=1).min()
        assert np.linalg.norm(q[k] - p[k]) <= dmin + 1e-9
        assert np.linalg.norm(q[k] - p[k]) >= dmin - 1e-2


@pytest.mark.parametrize("kind,expect", [("sphere", 2.0), ("cylinder", 1.0), ("plane", 0.0)])
def test_jet_kappa_quadrics(kind, expect):
    rng = np.random.default_rng(1)
    Rr = 0.05
    N, K = 30, 40
    pts = np.zeros((N, K, 3))
    ref = np.zeros((N, 3))
    for n in range(N):
        t = rng.uniform(-0.1, 0.1, (K, 2))
        t[0] = 0
        if kind == "sphere":
            th, ph = 1.0 + t[:, 0], 0.5 + t[:, 1]
            P = Rr * np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)], 1)
            ref[n] = P[0] / Rr                                  # outward
        elif kind == "cylinder":
            th = 0.3 + t[:, 0]
            P = np.stack([Rr * np.cos(th), Rr * np.sin(th), 0.02 * t[:, 1] / 0.1], 1)
            ref[n] = [np.cos(0.3), np.sin(0.3), 0]
        else:
            P = np.stack([t[:, 0] * 0.04, t[:, 1] * 0.04, 0.3 * t[:, 0] * 0.04], 1)
            ref[n] = np.array([-0.3, 0, 1]) / np.sqrt(1.09)
        pts[n] = P
    k, cond = R.jet_kappa(pts, np.ones((N, K), bool), ref)
    # outward normal, centre of curvature inside (on the other side): kappa = -expect / R.
    # A degree-2 jet over a patch of half-width rho carries a relative bias of order
    # (rho / R)^2 (the r^4 term of the sphere); rho = 0.1 R here.
    assert np.allclose(k, -expect / Rr, rtol=0.005, atol=1e-6 / Rr)
    k2, _ = R.jet_kappa(pts, np.ones((N, K), bool), -ref)
    assert np.allclose(k2, -k)
    assert np.isfinite(cond).all()


def test_mesh_displacement_spheres():
    A = _sphere_mesh(40 * UM)
    B = _sphere_mesh(36 * UM)
    out = R.mesh_displacement(A, B)
    for arm in R.DISP_ARMS:
        assert out[arm].face_pair.tolist() == [[1, 2]]
        # grain 1 (inside) shrinks: negative, by the change of radius (mesh chords ~ 0.1 um)
        assert out[arm].face_displacement[0] == pytest.approx(-4 * UM, abs=0.15 * UM)
    # labels swapped: grain 2 inside, normal still 1 -> 2 (inward), grain 1 grows: positive
    A2, B2 = _sphere_mesh(40 * UM, inside=2, outside=1), _sphere_mesh(36 * UM, inside=2,
                                                                      outside=1)
    assert R.mesh_displacement(A2, B2)["sym"].face_displacement[0] == pytest.approx(
        4 * UM, abs=0.15 * UM)


def test_monge_sphere_mesh_signs():
    S = _sphere_mesh(40 * UM, edge=3 * UM)
    out = R.monge_curvature(S)
    for arm in R.CURV_ARMS:
        # two rings of 3 um edges: the jet's (rho / R)^2 bias is about 2%
        assert out[arm].face_curvature[0] == pytest.approx(-2 / (40 * UM), rel=0.03)
    S2 = _sphere_mesh(40 * UM, edge=3 * UM, inside=2, outside=1)
    assert R.monge_curvature(S2)["orig"].face_curvature[0] == pytest.approx(2 / (40 * UM),
                                                                            rel=0.03)


@pytest.mark.skipif(not R.MESHER.exists(), reason="production mesher not built")
def test_mesh_volume_end_to_end():
    box = 160 * UM
    dom = {"lo": [0.0] * 3, "hi": [box] * 3}
    c = np.array([80.3, 79.6, 80.1]) * UM
    st = shape_state("s0", {"type": "sphere", "center": c.tolist(), "radius": 40 * UM,
                            "inside": 2, "outside": 1}, 0.0, domain=dom, edge=8 * UM)
    vol = VirtualExperiment.covering(dom["lo"], dom["hi"], 4 * UM).run(st)
    S = R.mesh_volume(vol)
    assert S.face_pairs().tolist() == [[1, 2]]
    m = S.face_mask(1, 2)
    # grain 2 inside: the normal 1 -> 2 points into the sphere
    radial = S.centroids[m] - c
    assert ((radial * S.normals[m]).sum(1) < 0).mean() > 0.99
    r = np.linalg.norm(R.surface_points(S) - c, axis=1)
    assert abs(r.mean() - 40 * UM) < 0.5 * UM
    k = R.monge_curvature(S)["orig"].face_curvature[0]
    assert k == pytest.approx(2 / (40 * UM), rel=0.1)


def test_with_init_replaces_seeding_mode():
    a = R.prod_args()
    assert R.with_init(a, "centroid")[-2:] == ["--init", "centroid"]
    b = R.with_init(R.with_init(a, "image"), "centroid")
    assert b.count("--init") == 1 and b[-1] == "centroid"
    assert b[:len(a)] == a


@pytest.mark.skipif(not R.MESHER.exists(), reason="production mesher not built")
def test_mesh_volume_centroid_fallback_keeps_enclosed_grain():
    # a small enclosed sphere: `--init image` drops it in some placements (D-20261130-N57)
    box = 64 * UM
    dom = {"lo": [0.0] * 3, "hi": [box] * 3}
    c = np.array([32.3, 31.6, 32.1]) * UM
    st = shape_state("s0", {"type": "sphere", "center": c.tolist(), "radius": 10 * UM,
                            "inside": 2, "outside": 1}, 0.0, domain=dom, edge=2 * UM)
    used = 0
    for s in (0, 1, 3):
        sh = tuple(np.random.default_rng(s).uniform(0, 4 * UM, 3))
        vol = VirtualExperiment.covering(dom["lo"], dom["hi"], 4 * UM, sampling="centre",
                                         rigid_shift=sh, seed=s).run(st)
        S = R.mesh_volume(vol)
        assert S.stats["n_grains"] == S.stats["n_labels"] == 2
        assert S.stats["centroid_fallback"] == (S.stats["n_grains_first"] < 2)
        assert S.face_pairs().tolist() == [[1, 2]]
        used += S.stats["centroid_fallback"]
    assert used >= 1
