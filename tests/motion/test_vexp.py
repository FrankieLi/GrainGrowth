import numpy as np
import pytest

from ggm.motion.analytic import label_fn
from ggm.motion.groundtruth import FaceTable, FineLabels, GroundTruthState
from ggm.motion.vexp import MeasuredVolume, VirtualExperiment, boundary_band
from ggm.voxelize import Volume

UM = 1e-3


def _ve(h, **kw):
    return VirtualExperiment.covering([0, 0, 0], [112 * UM] * 3, np.asarray(h) * UM, **kw)


def test_centre_and_majority_volume(sphere_pair):
    a, _ = sphere_pair
    true_v = 4 / 3 * np.pi * 40 ** 3
    for sampling in ("centre", "majority"):
        m = _ve(4, sampling=sampling).run(a)
        v = (m.labels == 1).sum() * 64
        assert abs(v / true_v - 1) < 0.03, sampling
    assert m.labels.shape == (28, 28, 28)


def test_anisotropic_grid(sphere_pair):
    a, _ = sphere_pair
    m = _ve((4, 2.3, 2.3)).run(a)
    assert m.labels.shape == (28, 49, 49)
    v = (m.labels == 1).sum() * 4 * 2.3 * 2.3
    assert abs(v / (4 / 3 * np.pi * 40 ** 3) - 1) < 0.03


def test_fine_grid_source_matches_analytic(sphere_pair):
    a, _ = sphere_pair
    hf = 0.5 * UM
    x = (np.arange(224) + 0.5) * hf
    P = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    fine = label_fn(a.analytic)(P).reshape(224, 224, 224)
    g = GroundTruthState("fine", 0.0, a.faces, fine=FineLabels(fine, np.full(3, hf), np.full(3, hf / 2)))
    m1 = _ve(4).run(a)
    m2 = _ve(4).run(g)
    diff = m1.labels != m2.labels
    # measured centres fall on fine-voxel faces here, so only boundary voxels may differ
    assert diff.mean() < 0.005 and not (diff & ~boundary_band(m1.labels)).any()


def test_rigid_shift_one_voxel_is_a_roll():
    spec = {"type": "plane", "point": [0, 0, 50.5 * UM], "normal": [0, 0, 1], "below": 1, "above": 2}
    g = GroundTruthState("p", 0.0, FaceTable.empty_like_pairs([[1, 2]]), analytic=spec)
    m0 = _ve(4).run(g)
    m1 = _ve(4, rigid_shift=(0, 0, 4 * UM)).run(g)
    np.testing.assert_array_equal(m1.labels[:, :, 1:], m0.labels[:, :, :-1])


def test_corruptions_seeded_and_bounded(sphere_pair):
    a, _ = sphere_pair
    clean = _ve(4).run(a)
    band = boundary_band(clean.labels)
    n1 = _ve(4, label_noise=0.3, seed=7).run(a)
    n2 = _ve(4, label_noise=0.3, seed=7).run(a)
    np.testing.assert_array_equal(n1.labels, n2.labels)
    changed = n1.labels != clean.labels
    assert changed.any() and not (changed & ~band).any()
    miss = _ve(4, missing_fraction=0.1, seed=1).run(a)
    assert (miss.labels == 0).sum() == round(0.1 * band.sum())
    assert np.all(miss.conf[miss.labels == 0] == 0)
    ls = _ve(4, layer_shift_vox=0.5, seed=3).run(a)
    assert len(ls.meta["layer_shifts_mm"]) == 28


def test_save_layout_like_anneal0(tmp_path, sphere_pair):
    a, _ = sphere_pair
    m = _ve(4).run(a)
    p = m.save(tmp_path / "m")
    z = np.load(p)
    assert {"labels", "spacing", "origin", "conf"} <= set(z.files)
    assert z["labels"].dtype == np.int32
    v = Volume.load(p)                       # the mesh pipeline's reader
    np.testing.assert_array_equal(v.labels, m.labels)
    m2 = MeasuredVolume.load(p)
    assert m2.meta["sampling"] == "centre"
