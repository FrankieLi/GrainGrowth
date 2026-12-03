"""T3a: fixed exterior (neutral wetting) in the T2 simulator, start-state helpers, wall checks."""
import numpy as np
import pytest

from ggm.motion.t2 import measure as M
from ggm.motion.t2.sim import ThresholdDynamics
from ggm.motion.t3 import start as S
from ggm.motion.t3 import walls as W


class _ZWalls:
    """Sample stand-in with only end walls (lateral wall far away)."""

    def lateral_distance(self, z, y, x):
        return np.full(np.shape(z), 1e9)

    def wall_normal(self, z, y, x):
        out = np.zeros((len(z), 3))
        out[:, 0] = 1.0
        return out


def slab_labels(n=40, wall=6, tilt_deg=20.0):
    """Two grains split by a plane tilted from the z axis, inside walls at both z ends and both
    x ends (y periodic)."""
    z, y, x = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, np.arange(n) + 0.5,
                          indexing="ij")
    lab = np.where(x < n / 2 + np.tan(np.radians(tilt_deg)) * (z - n / 2), 1, 2)
    ext = (z < wall) | (z > n - wall) | (x < wall) | (x > n - wall)
    return np.where(ext, 0, lab).astype(np.int16)


def test_exterior_requires_flag():
    lab = slab_labels()
    with pytest.raises(ValueError):
        ThresholdDynamics(lab, np.ones((3, 3)), np.ones((3, 3)))


def test_exterior_fixed_volume_conserved_and_perpendicular_boundary_stays():
    lab = slab_labels(tilt_deg=0.0)
    sim = ThresholdDynamics(lab, np.ones((3, 3)), np.ones((3, 3)), s_min=2.0, exterior=True,
                            workers=2)
    n_in = int((lab > 0).sum())
    for _ in range(15):
        sim.step()
    assert (sim.l1 == 0).sum() == sim.n_exterior
    assert np.array_equal(sim.l1 == 0, lab == 0)
    assert abs(sim.volumes_direct()[1:].sum() / n_in - 1) < 1e-6
    assert abs(sim.vol[1:].sum() / n_in - 1) < 1e-6
    # a flat boundary meeting the walls at 90 degrees is an equilibrium: no net motion
    assert abs(sim.vol[1] - (lab == 1).sum()) < 0.02 * (lab == 1).sum()
    assert sim.naive_adjacency()[0].sum() == 0


def test_tilted_boundary_turns_to_ninety_degrees_at_the_wall():
    lab = slab_labels(n=48, tilt_deg=25.0)
    sim = ThresholdDynamics(lab, np.ones((3, 3)), np.ones((3, 3)), s_min=2.0, exterior=True,
                            workers=2)
    ww = W.exterior_blur(sim.l1, 1.5)

    def dev():
        rec = M.face_records(sim, 1.5)
        tp = M.triple_plaquettes(sim.l1)
        ca = W.contact_angles(sim, rec, tp, ww, _ZWalls(), np.zeros(3), 1.0,
                              (6.0 - 0.5, 42.0 - 0.5), r_max=10, cell=8)
        end = ca["wall"] == 1
        return np.abs(ca["dev_deg"][end])

    d0 = dev()
    for _ in range(80):
        sim.step()
    d1 = dev()
    assert len(d0) > 0 and len(d1) > 0
    assert np.median(d0) > 15          # 25 degrees of tilt read as 18.7 at this smoothing
    assert np.median(d1) < 2           # 3.5, -5.9, 1.4, -0.1 at 20, 40, 60, 80 steps


def test_permuted_quats_and_fill():
    q = np.zeros((6, 4))
    q[:, 0] = 1
    q[1:, 1] = np.arange(1, 6)
    p = S.permuted_quats(q, 51)
    assert np.array_equal(p[0], q[0])
    assert sorted(p[1:, 1]) == list(range(1, 6))
    lab = np.zeros((1, 5, 5), np.int32)
    lab[0, :, :2] = 1
    lab[0, :, 3:] = 2
    holes = np.zeros_like(lab, bool)
    holes[0, :, 2] = True
    out = S.fill_nearest(lab, holes)
    assert (out[0, :, 2] > 0).all() and (out[0, :, :2] == 1).all()


def test_sample_mask_circle_and_smoothing():
    th = np.linspace(-np.pi, np.pi, 37)[:-1] + np.pi / 36
    sm = S.SampleMask(np.zeros(3), np.array([1.0, 0, 0]), th, np.full(36, 0.1), 0.1, 0.0)
    assert sm.inside(0.0, 0.05, 0.05) and not sm.inside(0.0, 0.08, 0.08)
    assert abs(sm.lateral_distance(0.0, 0.0, 0.07) - 0.03) < 1e-12
    n = sm.wall_normal(np.array([0.0]), np.array([0.0]), np.array([0.1]))
    assert np.allclose(n, [[0, 0, 1]], atol=1e-6)
    lab = np.ones((10, 10, 10), np.int16)
    lab[:, :, 5:] = 2
    out = S.smooth_labels(lab, np.ones_like(lab, bool), 1.0)
    assert np.array_equal(out, lab)                 # a flat boundary does not move


def test_triangle_violations_ignore_exterior_triples():
    lab = slab_labels()
    sim = ThresholdDynamics(lab, np.ones((3, 3)), np.ones((3, 3)), s_min=2.0, exterior=True)
    assert sim.triangle_violations(np.array([[0, 1, 2]])) == 0
