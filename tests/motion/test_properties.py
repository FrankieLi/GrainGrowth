import json
from pathlib import Path

import numpy as np
import pytest

from ggm.motion.properties import PropertyModel, axis_angle_quat, cubic_group, disorientation
from ggm.orient import quat_conj, quat_mul
from scipy.spatial.transform import Rotation

EXAMPLE = Path(__file__).parents[2] / "scripts/boundary_motion/i0/property_model_example.json"


def _rand_quats(n, seed):
    q = Rotation.random(n, random_state=seed).as_quat()     # (x, y, z, w)
    return np.concatenate([q[:, 3:], q[:, :3]], 1)


def test_cubic_group_is_a_group():
    g = cubic_group()
    prod = quat_mul(g[:, None], g[None]).reshape(-1, 4)
    # every product is (up to sign) one of the 24
    dots = np.abs(prod @ g.T).max(1)
    np.testing.assert_allclose(dots, 1.0, atol=1e-9)


def test_disorientation_angle():
    q1, q2 = _rand_quats(2000, 1), _rand_quats(2000, 2)
    ang, ax = disorientation(q1, q2)
    assert ang.max() <= 62.8 + 1e-6               # cubic maximum
    # brute force over the one-sided group, which gives the same angle
    d = quat_mul(q2, quat_conj(q1))
    w = np.abs(d @ (cubic_group() * [1, -1, -1, -1]).T).max(1)
    np.testing.assert_allclose(ang, np.degrees(2 * np.arccos(np.clip(w, 0, 1))), atol=1e-6)
    # Mackenzie distribution for random cubic pairs has mean about 40.7 degrees
    assert abs(ang.mean() - 40.7) < 1.0
    assert np.all(np.abs(np.linalg.norm(ax, axis=1) - 1) < 1e-9)


def test_classify_twin_low_angle_background():
    pm = PropertyModel.load(EXAMPLE)
    names = pm.class_names
    q1 = _rand_quats(3, 3)
    twin = quat_mul(axis_angle_quat([1, 1, 1], 60.5), q1[0])     # g2 = r g1
    low = quat_mul(axis_angle_quat([1, 2, 3], 5.0), q1[1])
    gen = quat_mul(axis_angle_quat([1, 0, 0], 35.0), q1[2])
    cls = pm.classify(q1, np.stack([twin, low, gen]))
    assert [names[c] for c in cls] == ["twin", "low_angle", "general"]


def test_sampler_moments_and_seed():
    pm = PropertyModel.load(EXAMPLE)
    cls = np.full(200_000, len(pm.class_names) - 1)
    mg, g = pm.sample(cls, np.random.default_rng(0))
    bg = pm.spec["background"]
    assert mg.mean() == pytest.approx(bg["M_gamma"]["mean"], rel=0.01)
    assert mg.std() / mg.mean() == pytest.approx(bg["M_gamma"]["scatter"], rel=0.03)
    mg2, _ = pm.sample(cls[:10], np.random.default_rng(0))
    np.testing.assert_array_equal(mg2, mg[:10])


def test_schema_rejects_bad_values():
    spec = json.loads(EXAMPLE.read_text())
    spec["background"]["gamma"]["mean"] = 0
    with pytest.raises(ValueError):
        PropertyModel.from_dict(spec)
