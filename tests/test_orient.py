"""Cubic symmetry group in ggm.orient (decision D-20261130-N22, side task O1)."""
import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from ggm.motion.properties import disorientation
from ggm.orient import (cubic_symmetry_quats, euler_to_quat, misorientation_deg, quat_conj,
                        quat_mul)

CUBIC_MAX_DEG = 62.8  # largest cubic disorientation, 62.80 deg


def _canon(q):
    """Map q and -q to one representative and round, for set comparisons."""
    q = np.asarray(q, float)
    k = np.argmax(np.abs(q) > 1e-9, axis=-1)
    s = np.sign(np.take_along_axis(q, k[..., None], -1))
    return np.round(q * s, 9)


def _cubic_mats():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                mats.append(m)
    return np.array(mats)


def test_group_is_24_unit_quats_matching_the_matrices():
    S = cubic_symmetry_quats()
    assert S.shape == (24, 4)
    assert np.allclose(np.linalg.norm(S, axis=1), 1.0)
    assert len({tuple(r) for r in _canon(S)}) == 24
    want = Rotation.from_matrix(_cubic_mats()).as_quat()[:, [3, 0, 1, 2]]
    assert {tuple(r) for r in _canon(S)} == {tuple(r) for r in _canon(want)}
    # each quaternion's rotation matrix is a signed permutation with det +1
    m = Rotation.from_quat(S[:, [1, 2, 3, 0]]).as_matrix()
    assert np.allclose(np.abs(m).sum(1), 1.0) and np.allclose(np.linalg.det(m), 1.0)


def test_group_is_closed():
    S = cubic_symmetry_quats()
    have = {tuple(r) for r in _canon(S)}
    prod = quat_mul(S[:, None, :], S[None, :, :]).reshape(-1, 4)
    assert {tuple(r) for r in _canon(prod)} == have
    inv = quat_conj(S)
    assert {tuple(r) for r in _canon(inv)} == have


def test_misorientation_bounded_and_matches_disorientation():
    rng = np.random.default_rng(0)
    q = Rotation.random(20000, random_state=rng).as_quat()[:, [3, 0, 1, 2]]
    q1, q2 = q[:10000], q[10000:]
    a = misorientation_deg(q1, q2)
    assert a.max() <= CUBIC_MAX_DEG + 1e-6
    b, _ = disorientation(q1, q2)
    assert np.allclose(a, b, atol=1e-6)


def test_symmetric_equivalents_have_zero_misorientation():
    rng = np.random.default_rng(1)
    e = rng.uniform([0, 0, 0], [360, 180, 360], size=(50, 3))
    q = euler_to_quat(e)
    S = Rotation.from_matrix(_cubic_mats()).as_quat()[:, [3, 0, 1, 2]]
    # passive g -> S g is the same crystal orientation, for every true cubic rotation S
    for s in S:
        assert misorientation_deg(q, quat_mul(s[None], q)).max() < 1e-5
