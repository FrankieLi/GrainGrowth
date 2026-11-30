import numpy as np
import pytest

from ggm.motion.estimators import d1_swept_volume
from ggm.motion.groundtruth import FaceTable, GroundTruthState
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def _plane(x0):
    spec = {"type": "plane", "point": [0, 0, x0], "normal": [0, 0, 1], "below": 1, "above": 2}
    return GroundTruthState("p", 0.0, FaceTable.empty_like_pairs([[1, 2]]), analytic=spec)


def test_d1_axis_aligned_plane_is_exact():
    ve = VirtualExperiment.covering([0, 0, 0], [64 * UM] * 3, 4 * UM)
    A, B = ve.run(_plane(30 * UM)), ve.run(_plane(38 * UM))       # grain 1 grows by 8 um
    e = d1_swept_volume(A, B)
    assert e.face_pair.tolist() == [[1, 2]]
    assert e.face_displacement[0] == pytest.approx(8 * UM)
    e2 = d1_swept_volume(B, A)
    assert e2.face_displacement[0] == pytest.approx(-8 * UM)


def test_d1_sphere_naive_bias_and_crofton(sphere_pair):
    a, b = sphere_pair
    ve = VirtualExperiment.covering([0, 0, 0], [112 * UM] * 3, 2 * UM)
    A, B = ve.run(a), ve.run(b)
    naive = d1_swept_volume(A, B, area="naive").face_displacement[0]
    crof = d1_swept_volume(A, B, area="crofton").face_displacement[0]
    assert naive / (-4 * UM) == pytest.approx(2 / 3, rel=0.02)
    assert crof / (-4 * UM) == pytest.approx(1.0, rel=0.02)
