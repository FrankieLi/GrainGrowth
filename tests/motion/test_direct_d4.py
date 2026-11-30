import numpy as np
import pytest

from ggm.motion import direct_d4 as d4
from ggm.motion.evaluate import evaluate
from ggm.motion.t0 import shape_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def _sphere(R_um=40.0, h_um=2.0, inside=1, outside=2, box_um=None):
    box = box_um or 2 * (R_um + 40)
    dom = {"lo": [0.0] * 3, "hi": [box * UM] * 3}
    c = np.array([box / 2 + 0.31, box / 2 - 0.27, box / 2 + 0.13]) * UM
    spec = {"type": "sphere", "center": c.tolist(), "radius": R_um * UM, "inside": inside,
            "outside": outside}
    st = shape_state("s0", spec, 0.0, domain=dom, edge=8 * UM)
    return st, VirtualExperiment.covering(dom["lo"], dom["hi"], h_um * UM).run(st)


def test_signed_edt_plane():
    chi = np.zeros((4, 4, 6), bool)
    chi[:, :, :3] = True
    e = d4.signed_edt(chi)
    assert np.allclose(e[:, :, 2], 0.5) and np.allclose(e[:, :, 3], -0.5)
    assert np.allclose(e[:, :, 0], 2.5) and np.allclose(e[:, :, 5], -2.5)


@pytest.mark.parametrize("delta", [0.0, 0.17, 0.5, 0.83])
def test_window_lattice_sum_exact(delta):
    # with 2 B an integer the window sums to B over any lattice offset
    for B in (1.0, 1.5, 2.0):
        x = np.arange(-5, 6) + delta
        assert np.isclose(d4.window(x, B).sum(), B, atol=1e-12)


def test_smoothing_correction_sphere_exact():
    R, th = 30.0, 9.0                       # t_heat = sigma^2 / 2
    Rp = R - 2 * th / R                      # level set of the smoothed ball (first order)
    kp = np.array([-2 / Rp])
    out = d4.smoothing_correction(kp, 2 / Rp ** 2, th, n_iter=30)
    assert np.isclose(out[0], -2 / R, rtol=1e-6)


@pytest.mark.parametrize("arm", d4.ARMS)
def test_sphere_curvature_sign_and_value(arm):
    st, vol = _sphere()
    o = d4.estimate_curvature(vol, 1.5, arm=arm)
    assert list(o.face_pair[0]) == [1, 2]
    assert o.face_curvature[0] == pytest.approx(-2 / (40 * UM), rel=0.01)
    raw = d4.estimate_curvature(vol, 1.5, arm=arm, corrected=False)
    assert abs(raw.face_curvature[0]) > abs(o.face_curvature[0])     # smoothing inflates |kappa|
    res, _ = evaluate([(st, o)], n_boot=50)
    assert abs(res["face_curvature"]["rel_bias"]) < 0.01
    # grain 2 inside: centre of curvature on j's side, kappa positive
    _, vol2 = _sphere(inside=2, outside=1)
    o2 = d4.estimate_curvature(vol2, 1.5, arm=arm)
    assert o2.face_curvature[0] == pytest.approx(2 / (40 * UM), rel=0.01)


@pytest.mark.parametrize("arm", d4.ARMS)
def test_plane_displacement(arm):
    box = 96.0
    dom = {"lo": [0.0] * 3, "hi": [box * UM] * 3}
    n = np.array([0.8, 0.5, 0.33])
    n /= np.linalg.norm(n)
    c = np.array([48.3, 47.6, 48.1]) * UM
    vols = []
    for k in range(2):                       # grain 1 below grows by 3 um
        spec = {"type": "plane", "point": (c + k * 3 * UM * n).tolist(), "normal": n.tolist(),
                "below": 1, "above": 2}
        st = shape_state(f"s{k}", spec, float(k), domain=dom, edge=8 * UM)
        vols.append(VirtualExperiment.covering(dom["lo"], dom["hi"], 2 * UM).run(st))
    for variant in ("norm", "corr"):
        o = d4.estimate_displacement(vols[0], vols[1], 1.5, arm=arm, variant=variant)
        assert list(o.face_pair[0]) == [1, 2]
        assert o.face_displacement[0] == pytest.approx(3 * UM, rel=0.01)


def test_three_grains_junction_mask():
    lab = np.ones((40, 40, 40), np.int32)
    lab[:, 20:, :20] = 2
    lab[:, 20:, 20:] = 3
    g = d4.grain_fields(lab, 2 * UM, np.zeros(3), 1.5, "ind")
    bp = d4.band_curvature(g)
    pairs = {tuple(p) for p in bp.pair.tolist()}
    assert pairs == {(1, 2), (1, 3), (2, 3)}
    m = bp.mask()
    assert np.all(bp.dist_j[m] >= 3 * 1.5 + 1.5)
    assert (~m).sum() > 0 and m.sum() > 0
    assert np.nanmax(np.abs(bp.kappa[m])) < 1e-3 / UM       # flat faces away from the line


@pytest.mark.parametrize("arm", d4.ARMS)
def test_band_area_coarea(arm):
    # the band weight carries |grad x| (coarea): without it the sd arm's area is ~10% high
    _, vol = _sphere()
    bp = d4.band_curvature(d4.grain_fields(vol.labels, vol.spacing, vol.origin, 1.0, arm))
    assert bp.area_weight().sum() == pytest.approx(4 * np.pi * (40 * UM) ** 2, rel=0.01)
