import numpy as np
import pytest

from ggm.motion.analytic import sphere_state
from ggm.motion.groundtruth import FaceTable, GroundTruthState, Junctions, load_state, save_state


def test_roundtrip(tmp_path, sphere_pair):
    _, b = sphere_pair
    b.junctions = Junctions(tl_grains=np.array([[1, 2, 3]]), tl_offsets=np.array([0, 3]),
                            tl_points=np.random.rand(3, 3), tl_velocity=np.zeros((3, 3)),
                            qp_grains=np.array([[1, 2, 3, 4]]), qp_position=np.zeros((1, 3)),
                            qp_velocity=np.zeros((1, 3)))
    b.events = [{"type": "face_vanish", "pair": [3, 4], "time": 0.5}]
    npz, js = save_state(b, tmp_path / "s1")
    assert npz.exists() and js.exists()
    c = load_state(tmp_path / "s1.json")
    assert c.state_id == "s1" and c.prev_state == "s0" and c.dt == 1.0
    assert c.analytic == b.analytic and c.events == b.events
    np.testing.assert_array_equal(c.faces.pair, b.faces.pair)
    np.testing.assert_allclose(c.faces.displacement, b.faces.displacement)
    np.testing.assert_allclose(c.mesh.vertices, b.mesh.vertices)
    np.testing.assert_allclose(c.junctions.line(0), b.junctions.line(0))


def test_sphere_mesh_geometry(sphere_pair):
    a, _ = sphere_pair
    m = a.mesh
    r = 40e-3
    assert abs(m.tri_area().sum() / (4 * np.pi * r * r) - 1) < 2e-3
    v = m.vertices[m.triangles]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    out = v.mean(1) - np.asarray(a.analytic["center"])
    assert np.all((n * out).sum(1) > 0), "normals must point from grain 1 into grain 2"
    assert a.faces.curvature[0] == pytest.approx(-2 / r)


def test_sphere_labels_swapped_flip_signs():
    s = sphere_state("x", [0, 0, 0], 1.0, 0.0, inside=5, outside=2, velocity=-0.1)
    assert tuple(s.faces.pair[0]) == (2, 5)
    assert s.faces.velocity[0] == pytest.approx(0.1)
    assert s.faces.curvature[0] == pytest.approx(2.0)
    v = s.mesh.vertices[s.mesh.triangles]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    assert np.all((n * v.mean(1)).sum(1) < 0)      # from grain 2 (outside) into grain 5


def test_validation_errors():
    f = FaceTable.empty_like_pairs([[2, 1]])
    with pytest.raises(ValueError):
        GroundTruthState("bad", 0.0, f).validate()
    f = FaceTable.empty_like_pairs([[1, 2], [1, 2]])
    with pytest.raises(ValueError):
        GroundTruthState("dup", 0.0, f).validate()
    f = FaceTable.empty_like_pairs([[1, 2]])
    with pytest.raises(ValueError):
        GroundTruthState("nodt", 0.0, f, prev_state="a").validate()
