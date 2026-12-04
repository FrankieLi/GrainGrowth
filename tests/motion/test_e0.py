"""E0 helpers: half volumes on the common grid, preparation, robust statistics, dilution."""
import numpy as np

from ggm.motion import e0


def test_half_to_common_blocks_centred_on_sampling_planes():
    nz = 7
    lab = np.arange(1, nz + 1)[:, None, None] * np.ones((1, 2, 2), int)
    h = 0.004
    org = np.array([0.0, 0.0, 0.0])
    co = e0.common_origin(org, (h, h, h))
    zc = co[0] + h * np.arange(nz + 1)
    for parity in (0, 1):
        L = e0.half_to_common(e0.half_layers(lab, parity), parity, nz)
        assert L.shape == (nz + 1, 2, 2)
        for l in range(parity, nz, 2):
            vox = np.flatnonzero(L[:, 0, 0] == l + 1)
            assert np.allclose(zc[vox].mean(), org[0] + l * h)     # block centre = plane
            assert len(vox) == 2
        other = set(range(1 - parity, nz, 2))
        assert not (set(np.unique(L).tolist()) - {0}) & {l + 1 for l in other}
    assert e0.half_to_common(e0.half_layers(lab, 1), 1, nz)[0].max() == 0
    assert e0.half_to_common(e0.half_layers(lab, 1), 1, nz)[nz].max() == 0   # nz odd: 1..5
    assert e0.half_to_common(e0.half_layers(lab, 0), 0, nz)[nz].max() == nz  # layer 6


def test_half_volume_plane_boundary_position():
    # a z-plane between grains 1 and 2 at z = 10.5 voxels (full grid centres at k h)
    nz, h = 24, 0.004
    lab = np.where(np.arange(nz)[:, None, None] <= 10, 1, 2) * np.ones((1, 4, 4), int)
    mask = np.ones(lab.shape, bool)
    for parity in (0, 1):
        v, rep = e0.half_volume(lab, mask, (h, h, h), (0, 0, 0), parity, 1)
        zc = v.origin[0] + h * np.arange(v.labels.shape[0])
        col = v.labels[:, 0, 0]
        z1 = zc[col == 1].max()
        z2 = zc[(col == 2)].min()
        boundary = 0.5 * (z1 + z2)
        # last sampled plane of grain 1 and first of grain 2 for this parity
        planes = np.arange(parity, nz, 2) * h
        last1 = planes[planes <= 10 * h].max()
        first2 = planes[planes > 10 * h].min()
        assert np.isclose(boundary, 0.5 * (last1 + first2))
        assert rep["grains"] == 2


def test_prep_labels_fills_and_drops():
    lab = np.ones((6, 6, 6), np.int32)
    lab[3:] = 2
    lab[1, 1, 1] = 0          # hole inside the mask
    lab[5, 5, 5] = 7          # single-voxel grain
    mask = np.ones(lab.shape, bool)
    mask[:, :, 0] = False
    out, rep = e0.prep_labels(lab, mask, 2)
    assert out[1, 1, 1] == 1 and out[5, 5, 5] == 2
    assert (out[:, :, 0] == 0).all()
    assert rep["grains_dropped_small"] == 1 and rep["grains"] == 2
    assert rep["filled_voxels"] == 1


def test_fill_nearest_aniso_uses_sampling():
    lab = np.zeros((3, 1, 5), np.int32)
    lab[0, 0, 2] = 1          # one z step away (2 units with sampling 2)
    lab[1, 0, 0] = 2          # two x steps away (2 units) -> tie broken by EDT order
    lab[1, 0, 4] = 3
    holes = np.zeros(lab.shape, bool)
    holes[1, 0, 2] = True
    out = e0.fill_nearest_aniso(lab, holes, (0.5, 1.0, 1.0))
    assert out[1, 0, 2] == 1  # z counts half: nearest is grain 1


def test_robust_var_and_tails():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2.0, 200000)
    assert abs(e0.robust_var(x) / 4.0 - 1) < 0.02
    w = np.ones(len(x))
    assert abs(e0.robust_var(x, w) / e0.robust_var(x) - 1) < 1e-3
    x[:2000] = 1e3
    t = e0.tail_rates(x)
    assert 0.009 < t["gt6"] < 0.011
    assert abs(e0.robust_var(x) / 4.0 - 1) < 0.05


def test_grain_boot_weights():
    pairs = np.array([[1, 2], [2, 3]])
    w = e0.grain_boot_weights(pairs, np.random.default_rng(1))
    assert w.shape == (2,) and (w >= 0).all()


def test_dilution_factor():
    rng = np.random.default_rng(2)
    n = 200000
    k = rng.normal(0, 0.05, n)
    size = rng.uniform(20, 200, n)
    nv = (0.17 * size ** -0.71) ** 2
    x = k + rng.normal(0, np.sqrt(nv))
    w = np.ones(n)
    bins = [0, 64, 1e9]
    assert abs(e0.dilution_factor(x, w, nv, nv, size, bins) - 1) < 0.01
    # true noise 3x the model: attenuation S^2 / (S^2 + 2 n) predicted, checked empirically
    x3 = k + rng.normal(0, np.sqrt(3 * nv))
    d = e0.dilution_factor(x3, w, nv, 3 * nv, size, bins)
    from ggm.motion.m1 import rcal
    kap, _ = rcal.deattenuate(x3, nv, np.zeros(n, int), size, w, bins, n_cls=1)
    direct = np.sum(kap * k) / np.sum(kap ** 2)
    assert d < 1 and abs(d / direct - 1) < 0.02
