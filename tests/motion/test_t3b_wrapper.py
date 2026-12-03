"""T3b wrapper for T3a states (D-20261130-N148): placements as fine-voxel parities of the
measured grid, label 0 as exterior."""
import numpy as np

from ggm.motion.groundtruth import FaceTable, FineLabels, GroundTruthState
from ggm.motion.t3 import t3b as T
from ggm.motion.t3.run import measured_volume


def _state(seed=0, shape=(24, 30, 28), dx=0.002):
    rng = np.random.default_rng(seed)
    lab = rng.integers(1, 9, size=shape).astype(np.int32)
    lab[:3] = 0
    lab[:, :, -4:] = 0
    lo = np.array([-0.02, 0.01, 0.0])
    st = GroundTruthState("t3a_X_s0", 0.0, FaceTable.empty_like_pairs([[1, 2]]),
                          fine=FineLabels(labels=lab, spacing=np.full(3, dx),
                                          origin=lo + dx / 2))
    st.domain = {"lo": lo.tolist(), "hi": (lo + dx * np.array(shape)).tolist()}
    return st


def test_parity_zero_is_t3a_measured_volume():
    st = _state()
    v = T.placement_volume(st, (0, 0, 0), 0.004)
    ref = measured_volume(st, 0.004)
    assert np.array_equal(v.labels, ref.labels)
    assert np.allclose(v.origin, ref.origin, rtol=0, atol=1e-12)
    assert np.array_equal(v.conf, ref.conf)


def test_parities_pick_the_fine_lattices():
    st = _state(1)
    lab = st.fine.labels
    for par in ((0, 0, 0), (1, 1, 1), (1, 0, 1)):
        v = T.placement_volume(st, par, 0.004)
        nz, ny, nx = v.labels.shape
        iz = 2 * np.arange(nz) + 1 + par[0]
        iy = 2 * np.arange(ny) + 1 + par[1]
        ix = 2 * np.arange(nx) + 1 + par[2]
        exp = np.zeros(v.labels.shape, np.int32)
        okz, oky, okx = iz < lab.shape[0], iy < lab.shape[1], ix < lab.shape[2]
        exp[np.ix_(okz, oky, okx)] = lab[np.ix_(iz[okz], iy[oky], ix[okx])]
        assert np.array_equal(v.labels, exp)


def test_exterior_grains():
    lab = np.ones((6, 6, 6), np.int32) * 2
    lab[2:4, 2:4, 2:4] = 3
    lab[0] = 0
    assert T.exterior_grains(lab) == {2}
    lab3 = lab.copy()
    lab3[3, 3, 4] = 0                      # touches grain 3 at (3, 3, 3)
    assert T.exterior_grains(lab3) == {2, 3}
