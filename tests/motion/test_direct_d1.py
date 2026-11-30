import numpy as np
import pytest

from ggm.motion.direct_d1 import (ARMS, d1_direct, direction_weights, swept_voxels,
                                  time_mean_area, volume_areas)
from ggm.motion.estimators import d1_swept_volume
from ggm.motion.groundtruth import FaceTable, GroundTruthState
from ggm.motion.vexp import MeasuredVolume, VirtualExperiment

UM = 1e-3


def _plane(x0, normal=(0, 0, 1)):
    spec = {"type": "plane", "point": [32 * UM, 32 * UM, x0], "normal": list(normal),
            "below": 1, "above": 2}
    return GroundTruthState("p", 0.0, FaceTable.empty_like_pairs([[1, 2]]), analytic=spec)


def test_direction_weights_sum_to_one_and_are_symmetric():
    w = direction_weights([1, 1, 1])
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(w[:3], w[0], rtol=1e-2)          # three axes alike
    assert np.allclose(w[3:9], w[3], rtol=1e-2)         # six face diagonals alike
    assert np.allclose(w[9:], w[9], rtol=1e-2)          # four body diagonals alike


def test_axis_plane_every_count_arm_exact_with_wall_weight():
    """Axis-aligned plane in a closed grid: the plane meets four walls; with the end-segment
    weight the face counts give the full box section."""
    ve = VirtualExperiment.covering([0, 0, 0], [64 * UM] * 3, 4 * UM)
    A, B = ve.run(_plane(30 * UM)), ve.run(_plane(38 * UM))
    out = d1_direct(A, B)
    for arm in ("naive", "l1face", "l1local"):
        assert out[arm].face_displacement[0] == pytest.approx(8 * UM, rel=1e-9), arm
    assert out["crofton"].face_displacement[0] == pytest.approx(8 * UM * 1.5)
    # 13 directions cannot be isotropic: for an axis normal the weighted intercept sum is
    # 2 (w_a + 4 w_f / sqrt 2 + 4 w_b / sqrt 3) = 0.927 of the area
    w = direction_weights([1, 1, 1])
    s_axis = 2 * (w[0] + 4 * w[3] / np.sqrt(2) + 4 * w[9] / np.sqrt(3))
    assert s_axis == pytest.approx(0.927, abs=0.002)
    assert out["intercept13"].face_displacement[0] == pytest.approx(8 * UM / s_axis, rel=0.01)
    assert out["smooth"].face_displacement[0] == pytest.approx(8 * UM, rel=0.02)
    # without the wall weight the axis count is the I0 reference
    ref = d1_swept_volume(A, B).face_displacement[0]
    nw = d1_direct(A, B, arms=("naive",), wall_weight=False, area_time="mean")
    assert nw["naive"].face_displacement[0] == pytest.approx(ref)


def test_sign_convention_and_reverse():
    ve = VirtualExperiment.covering([0, 0, 0], [64 * UM] * 3, 4 * UM)
    A, B = ve.run(_plane(30 * UM)), ve.run(_plane(38 * UM))   # grain 1 (below) grows
    net, gross = swept_voxels(A.labels, B.labels, 3)
    assert net[1 * 3 + 2] > 0 and gross[1 * 3 + 2] == net[1 * 3 + 2]
    f = d1_direct(A, B, arms=("l1face",))["l1face"].face_displacement[0]
    r = d1_direct(B, A, arms=("l1face",))["l1face"].face_displacement[0]
    assert f == pytest.approx(-r)


def test_inclined_plane_l1_arms_close_naive_off_by_l1_norm():
    n = np.array([0.8, 0.5, 0.33]); n /= np.linalg.norm(n)
    p0 = np.array([32, 32, 32]) * UM
    st = []
    for c in (0.0, 4 * UM):
        spec = {"type": "plane", "point": (p0 + c * n).tolist(), "normal": n.tolist(),
                "below": 1, "above": 2}
        st.append(GroundTruthState("p", 0.0, FaceTable.empty_like_pairs([[1, 2]]),
                                   analytic=spec))
    ve = VirtualExperiment.covering([0, 0, 0], [64 * UM] * 3, 2 * UM, rigid_shift=(0.3 * UM,
                                                                                   0.7 * UM,
                                                                                   1.1 * UM))
    A, B = ve.run(st[0]), ve.run(st[1])
    out = d1_direct(A, B)
    assert out["naive"].face_displacement[0] / (4 * UM) == pytest.approx(1 / np.abs(n).sum(),
                                                                         rel=0.02)
    for arm in ("l1face", "l1local", "intercept13", "smooth"):
        assert out[arm].face_displacement[0] == pytest.approx(4 * UM, rel=0.03), arm


def test_sphere_isotropic_arms(sphere_pair):
    a, b = sphere_pair
    ve = VirtualExperiment.covering([0, 0, 0], [112 * UM] * 3, 2 * UM)
    A, B = ve.run(a), ve.run(b)
    out = d1_direct(A, B)
    for arm in ("crofton", "l1local", "intercept13", "smooth"):
        assert out[arm].face_displacement[0] == pytest.approx(-4 * UM, rel=0.03), arm
    assert out["naive"].face_displacement[0] == pytest.approx(-4 * UM / 1.5, rel=0.03)


def test_three_grain_pairwise_areas_partition():
    """Two slabs of grains 2 and 3 above grain 1: pairwise areas match per face, and the
    smooth arm's pairwise formula leaves no area to the non-touching pair."""
    lab = np.ones((20, 20, 20), np.int32)
    lab[10:, :, :10] = 2
    lab[10:, :, 10:] = 3
    vol = MeasuredVolume(lab, np.array([1.0, 1.0, 1.0]), np.zeros(3), np.ones(lab.shape))
    va = volume_areas(vol, ARMS, base=4)
    k12, k13, k23 = 1 * 4 + 2, 1 * 4 + 3, 2 * 4 + 3
    for arm in ("naive", "l1face"):
        assert va.area[arm][k12] == pytest.approx(200.0)
        assert va.area[arm][k23] == pytest.approx(200.0)
    assert va.area["smooth"][k12] == pytest.approx(200.0, rel=0.03)
    assert va.area["smooth"][k13] == pytest.approx(200.0, rel=0.03)


def test_missing_voxels_and_zero_motion():
    ve = VirtualExperiment.covering([0, 0, 0], [64 * UM] * 3, 4 * UM)
    A = ve.run(_plane(30 * UM))
    out = d1_direct(A, A)
    for arm in ARMS:
        assert out[arm].face_displacement[0] == 0.0
    ve2 = VirtualExperiment.covering([0, 0, 0], [64 * UM] * 3, 4 * UM, missing_fraction=0.1,
                                     seed=3)
    B = ve2.run(_plane(38 * UM))
    o = d1_direct(A, B, arms=("naive",))["naive"]
    assert np.isfinite(o.face_displacement[0])


def test_time_mean_area_sphere_exact():
    r0, r1 = 40.0, 36.0
    a = time_mean_area(4 * np.pi * r0 ** 2, 4 * np.pi * r1 ** 2)
    vol = 4 / 3 * np.pi * (r0 ** 3 - r1 ** 3)
    assert vol / a == pytest.approx(r0 - r1, rel=1e-12)
