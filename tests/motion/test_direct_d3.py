import numpy as np
import pytest

from ggm.motion import direct_d3 as d3
from ggm.motion.analytic import shape_from_spec
from ggm.motion.evaluate import evaluate
from ggm.motion.t0 import shape_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def _sphere_volume(R_um=40.0, h_um=4.0, inside=1, outside=2):
    box = 2 * (R_um + 40)
    dom = {"lo": [0.0] * 3, "hi": [box * UM] * 3}
    c = np.array([box / 2 + 0.31, box / 2 - 0.27, box / 2 + 0.13]) * UM
    spec = {"type": "sphere", "center": c.tolist(), "radius": R_um * UM, "inside": inside,
            "outside": outside}
    st = shape_state("s0", spec, 0.0, domain=dom, edge=8 * UM)
    vol = VirtualExperiment.covering(dom["lo"], dom["hi"], h_um * UM).run(st)
    return st, vol


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_ball_weights_volume(axis):
    radii = np.array([1.5, 3.0, 6.0])
    O, W = d3.ball_weights(radii, axis)
    assert np.allclose(W.sum(0), 4 / 3 * np.pi * radii ** 3, rtol=2e-4)
    assert W.min() >= 0 and W.max() <= 1
    # symmetric about the voxel face: offsets o and mirror(o) carry the same weight
    m = O.copy()
    m[:, axis] = 1 - m[:, axis]
    key = {tuple(o): k for k, o in enumerate(O.tolist())}
    mirror = np.array([key[tuple(o)] for o in m.tolist()])
    assert np.allclose(W, W[mirror])


def test_boundary_points_plane():
    lab = np.ones((6, 5, 4), np.int32)
    lab[:, :, 2:] = 3
    idx, axis, lo, hi = d3.boundary_points(lab)
    assert len(idx) == 6 * 5 and np.all(axis == 2) and np.all(idx[:, 2] == 1)
    assert np.all(lo == 1) and np.all(hi == 3)


def test_sphere_sign_and_accuracy():
    st, vol = _sphere_volume()
    pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, [3.0, 4.0, 6.0, 8.0])
    for arm, tol in (("plain", 0.03), ("off", 0.01)):
        pairs, mean, cnt, _ = d3.face_means(pc, pc.kappa(arm))
        assert tuple(pairs[0]) == (1, 2)
        k = mean[0, 0]
        assert abs(k / (-2 / (40 * UM)) - 1) < tol, (arm, k)
    # swapping the grains flips the sign (D-N23: grain 2 inside gives +2/R on face (1, 2))
    _, vol2 = _sphere_volume(inside=2, outside=1)
    pc2 = d3.point_curvature(vol2.labels, vol2.spacing, vol2.origin, [3.0])
    _, mean2, _, _ = d3.face_means(pc2, pc2.kappa("plain"))
    assert mean2[0, 0] > 0 and abs(mean2[0, 0] * 40 * UM / 2 - 1) < 0.03


def test_plane_is_flat():
    dom = {"lo": [0.0] * 3, "hi": [96 * UM] * 3}
    spec = {"type": "plane", "point": [48.3 * UM, 47.9 * UM, 48.1 * UM],
            "normal": [0.8, 0.5, 0.33], "below": 1, "above": 2}
    st = shape_state("s0", spec, 0.0, domain=dom, edge=8 * UM)
    vol = VirtualExperiment.covering(dom["lo"], dom["hi"], 4 * UM).run(st)
    pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, [3.0, 6.0])
    _, mean, cnt, npt = d3.face_means(pc, pc.kappa("plain"))
    assert cnt[0, 0] < npt[0]                       # points near the walls are left out
    assert abs(mean[0, 0]) * UM < 2e-3              # 1/um, against kappa = 0


def test_junction_points_flagged():
    lab = np.ones((30, 30, 30), np.int32)
    lab[:, 15:, :] = 2
    lab[15:, :, :] = np.where(lab[15:, :, :] == 2, 3, lab[15:, :, :])
    pc = d3.point_curvature(lab, 1e-3, (0, 0, 0), [3.0])
    ok = pc.valid[:, 0]
    z = pc.points[:, 0] / 1e-3
    y = pc.points[:, 1] / 1e-3
    near = (np.abs(z - 14.5) < 2.9) & (np.abs(y - 14.5) < 2.9)
    assert not ok[near & (pc.pair[:, 0] == 1) & (pc.pair[:, 1] == 2)].any()
    far = (np.abs(z - 14.5) > 4.5) & (np.abs(y - 14.5) > 4.5)
    inner = np.all((pc.points / 1e-3 > 4) & (pc.points / 1e-3 < 25), axis=1)
    assert ok[far & inner].all()


def test_continuum_kappa_sphere_exact_cylinder_r2():
    c = np.array([0.1, 0.1, 0.1])
    sph = shape_from_spec({"type": "sphere", "center": c.tolist(), "radius": 40 * UM,
                           "inside": 1, "outside": 2})
    p = c + np.array([0, 40 * UM, 0])
    k = d3.continuum_kappa(sph.inside, p, sph.normal(p[None])[0], np.array([4, 8, 16]) * UM)
    assert np.allclose(k * 40 * UM / -2, 1, atol=1e-3)
    cyl = shape_from_spec({"type": "cylinder", "point": c.tolist(), "axis": [0, 0, 1.0],
                           "radius": 40 * UM, "inside": 1, "outside": 2})
    r = np.array([8, 16]) * UM
    k = d3.continuum_kappa(cyl.inside, p, cyl.normal(p[None])[0], r)
    rel = k / (-1 / (40 * UM)) - 1                  # |kappa| slightly overestimated
    assert np.all(rel > 0) and np.allclose(rel / (r / (40 * UM)) ** 2, 0.021, atol=0.003)


def test_estimate_through_evaluator():
    st, vol = _sphere_volume()
    out = d3.estimate(vol, 4.0, arm="off")
    res, rows = evaluate([(st, out)], n_boot=50)
    fc = res["face_curvature"]
    assert res["n_faces_matched"] == 1 and abs(fc["rel_bias"]) < 0.01
    assert out.patch_points.shape[0] == out.meta["n_valid"]
