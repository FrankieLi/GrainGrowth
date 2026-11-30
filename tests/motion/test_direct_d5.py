import numpy as np
from scipy.spatial.transform import Rotation

from ggm.motion import direct_d5 as d5
from ggm.motion.t0 import shape_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def _sphere(R_um, h_um, box_um, inside=1, outside=2, shift=(0.31, -0.27, 0.13)):
    dom = {"lo": [0.0] * 3, "hi": [box_um * UM] * 3}
    c = (np.full(3, box_um / 2) + np.asarray(shift)) * UM
    spec = {"type": "sphere", "center": c.tolist(), "radius": R_um * UM, "inside": inside,
            "outside": outside}
    st = shape_state("s0", spec, 0.0, domain=dom, edge=8 * UM)
    return VirtualExperiment.covering(dom["lo"], dom["hi"], h_um * UM).run(st)


class _Vol:
    def __init__(self, labels, h=1.0):
        self.labels = labels
        self.spacing = np.array([h, h, h])
        self.origin = np.zeros(3)


def test_boundary_points_direction():
    lab = np.ones((4, 4, 6), np.int32)
    lab[:, :, 3:] = 2
    P, Q, D = d5.boundary_points(lab, np.zeros(3), 1.0)
    assert (Q == [1, 2]).all() and np.allclose(D, [0, 0, 1])     # i -> j along +x
    assert np.allclose(P[:, 2], 2.5)
    lab = lab[:, :, ::-1].copy()                                  # 2 below 1
    _, _, D = d5.boundary_points(lab, np.zeros(3), 1.0)
    assert np.allclose(D, [0, 0, -1])


def test_height_osc_exact_for_sphere():
    R = 7.0
    p = np.array([0.3, 0.0, 0.0, -1 / R, 0.0, -1 / R])
    U = np.array([[0.0, 0.0], [2.0, 1.0], [3.0, -2.5]])
    z = d5.height_osc(p, U)
    assert np.allclose(U[:, 0] ** 2 + U[:, 1] ** 2 + (z - 0.3 + R) ** 2, R ** 2)
    assert np.isclose(d5.kappa_of(p, "osc"), -2 / R)               # centre on i's side


def test_moments_unbiased_on_rotated_lattice():
    rng = np.random.default_rng(3)
    R, rho, W = 15.0, 6.0, 3.0
    ks, a = [], []
    for t in range(40):
        g = np.arange(-10, 11) + rng.uniform(0, 1, 3)[:, None]
        X = np.stack(np.meshgrid(g[0], g[1], g[2], indexing="ij"), -1).reshape(-1, 3)
        X = X @ Rotation.random(random_state=t).as_matrix().T
        y = (np.linalg.norm(X - [0, 0, -R], axis=1) > R).astype(float)
        f0 = np.array([0.15, 0.02, -0.01, -1 / R + 0.01, 0.0, -1 / R - 0.01])
        U, Z = X[:, :2], X[:, 2]
        sel = ((U ** 2).sum(1) <= rho ** 2) & (np.abs(Z - d5._quad(f0, U)) <= W)
        f = d5.fit_patch_moments(U[sel], Z[sel], y[sel], np.zeros((1, 2)), np.zeros(1), f0,
                                 rho, W)
        ks.append(f.kappa * R / -2)
        a.append(f.p[0])
    assert abs(np.mean(ks) - 1) < 3 * np.std(ks) / np.sqrt(len(ks)) + 0.01
    assert abs(np.mean(a)) < 0.05


def test_sphere_curvature_and_displacement():
    v0 = _sphere(24.0, 2.0, 80.0)
    v1 = _sphere(22.0, 2.0, 80.0)
    prm = d5.D5Params()
    ff = d5.fit_volume(v0, prm)
    fv = d5.face_curvature(ff)
    assert fv.pair.tolist() == [[1, 2]]
    assert abs(fv.value[0] * UM * 24 / -2 - 1) < 0.05              # kappa = -2/R (i inside)
    assert fv.coverage[0] == 1.0 and fv.sigma[0] > 0
    dv, _ = d5.face_displacement(ff, v1)
    assert abs(dv.value[0] / UM + 2.0) < 0.1                      # i shrinks: negative
    assert dv.sigma[0] > 0


def test_plane_translation_sign():
    n = np.array([0.8, 0.5, 0.33])
    n /= np.linalg.norm(n)
    g = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), -1).astype(float)
    s = g @ n
    c0 = s.mean() + 0.37
    lab0 = np.where(s < c0, 1, 2).astype(np.int32)                # i = 1 below
    lab1 = np.where(s < c0 + 1.3, 1, 2).astype(np.int32)          # i grows by 1.3 voxels
    ff = d5.fit_volume(_Vol(lab0), d5.D5Params(rho_over_h=5.0))
    dv, _ = d5.face_displacement(ff, _Vol(lab1))
    assert abs(dv.value[0] - 1.3) < 0.05


def test_junction_mask_reduces_coverage():
    lab = np.ones((30, 30, 30), np.int32)
    lab[:, :, 15:] = 2
    lab[:, 15:, 15:] = 3                                          # third grain on half of (1,2)
    lab[:, 15:, :15] = 4
    on = d5.face_curvature(d5.fit_volume(_Vol(lab), d5.D5Params(rho_over_h=4.0)))
    off = d5.face_curvature(d5.fit_volume(_Vol(lab), d5.D5Params(rho_over_h=4.0,
                                                                 jmask_over_h=0.0)))
    k_on = {tuple(p): c for p, c in zip(on.pair.tolist(), on.coverage)}
    k_off = {tuple(p): c for p, c in zip(off.pair.tolist(), off.coverage)}
    assert k_on[(1, 2)] < k_off[(1, 2)]
    assert np.all(np.abs(on.value) < 1e-6)                        # flat faces: kappa = 0
