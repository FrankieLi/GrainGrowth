import numpy as np
import pytest

from ggm.motion.evaluate import (EstimatorOutput, distance_to_mesh, evaluate,
                                 point_triangle_distance, write_results)
from ggm.motion.groundtruth import FaceTable, GroundTruthState, Junctions

UM = 1e-3


def _truth(n=50, seed=0):
    rng = np.random.default_rng(seed)
    pair = np.array([[i, i + 1] for i in range(1, n + 1)])
    f = FaceTable.empty_like_pairs(pair)
    f.area[:] = rng.uniform(1, 3, n) * 1e-3
    f.displacement[:] = rng.normal(0, 4 * UM, n)
    f.curvature[:] = rng.normal(0, 50, n)
    return GroundTruthState("t", 1.0, f, prev_state="t0", dt=1.0)


def test_perfect_estimator_scores_zero():
    t = _truth()
    e = EstimatorOutput("perfect", t.faces.pair, t.faces.displacement.copy(), t.faces.curvature.copy())
    res, rows = evaluate([(t, e)], voxel_um=4.0, n_boot=200)
    assert res["face_displacement"]["rms_um"] == pytest.approx(0, abs=1e-12)
    assert res["face_curvature"]["rms_per_um"] == pytest.approx(0, abs=1e-12)
    assert res["n_faces_matched"] == 50 and len(rows) == 50


def test_reversed_pairs_flip_sign_and_bias_recovered():
    t = _truth()
    e = EstimatorOutput("rev", t.faces.pair[:, ::-1], -(t.faces.displacement + 1 * UM))
    res, _ = evaluate([(t, e)], voxel_um=4.0, n_boot=500)
    fd = res["face_displacement"]
    assert fd["bias_um"] == pytest.approx(1.0)
    assert fd["rms_um"] == pytest.approx(1.0)
    assert fd["bias_vox"] == pytest.approx(0.25)
    lo, hi = fd["ci95"]["bias_um"]
    assert lo <= 1.0 <= hi


def test_bootstrap_interval_covers_and_shrinks():
    rng = np.random.default_rng(5)
    widths = []
    for n in (40, 400):
        t = _truth(n, seed=n)
        e = EstimatorOutput("noisy", t.faces.pair, t.faces.displacement + rng.normal(0, 1 * UM, n))
        res, _ = evaluate([(t, e)], n_boot=500)
        lo, hi = res["face_displacement"]["ci95"]["bias_um"]
        assert lo < 0.0 + 0.5 and hi > 0.0 - 0.5
        widths.append(hi - lo)
    assert widths[1] < widths[0] / 2


def test_unmatched_faces_and_noise_floor():
    t = _truth(10)
    t.faces.displacement[:3] = 0.0
    pair = np.vstack([t.faces.pair[:8], [[100, 101]]])
    d = np.concatenate([t.faces.displacement[:8], [0.0]])
    d[:3] = [1 * UM, -1 * UM, 2 * UM]
    res, _ = evaluate([(t, EstimatorOutput("x", pair, d))], n_boot=50)
    assert res["n_faces_missing"] == 2 and res["n_faces_extra"] == 1
    assert res["noise_floor_um"] == pytest.approx(4 / 3)


def test_point_triangle_distance_brute_force():
    rng = np.random.default_rng(0)
    n = 300
    a, b, c = rng.normal(size=(3, n, 3))
    p = rng.normal(size=(n, 3)) * 2
    d = point_triangle_distance(p, a, b, c)
    u = rng.random((4000, 2))
    u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
    for k in range(0, n, 37):
        s = a[k] + u[:, :1] * (b[k] - a[k]) + u[:, 1:] * (c[k] - a[k])
        bf = np.linalg.norm(s - p[k], axis=1).min()
        assert d[k] <= bf + 1e-9 and d[k] > bf - 0.05


def test_surface_distance_on_sphere(sphere_pair):
    _, b = sphere_pair
    rng = np.random.default_rng(1)
    v = rng.normal(size=(500, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c = np.asarray(b.analytic["center"])
    pts = c + v * 37e-3                       # 1 um outside the 36 um sphere
    d = distance_to_mesh(pts, b.mesh.vertices, b.mesh.triangles)
    np.testing.assert_allclose(d, 1e-3, atol=5e-5)   # level-4 mesh chord error


def test_junction_metrics():
    t = _truth(3)
    line = np.array([[0, 0, z] for z in np.linspace(0, 0.1, 11)])
    t.junctions = Junctions(tl_grains=np.array([[1, 2, 3]]), tl_offsets=np.array([0, 11]),
                            tl_points=line, tl_velocity=np.tile([0, 1e-3, 0], (11, 1)),
                            qp_grains=np.array([[1, 2, 3, 4]]), qp_position=np.array([[0, 0, 0.1]]),
                            qp_velocity=np.zeros((1, 3)))
    est_line = line[::2] + [0, 2 * UM, 0]
    e = EstimatorOutput("j", t.faces.pair, t.faces.displacement,
                        tl_grains=np.array([[3, 1, 2]]), tl_offsets=np.array([0, 6]),
                        tl_points=est_line, tl_velocity=np.zeros((6, 3)),
                        qp_grains=np.array([[4, 3, 2, 1]]), qp_position=np.array([[3 * UM, 0, 0.1]]))
    res, _ = evaluate([(t, e)], n_boot=20)
    j = res["junctions"]
    assert j["triple_line_position"]["mean_um"] == pytest.approx(2.0)
    assert j["triple_line_velocity"]["mean_um"] == pytest.approx(1.0)
    assert j["quad_point_position"]["mean_um"] == pytest.approx(3.0)


def test_mobility_and_writer(tmp_path):
    t = _truth(5)
    t.property_model = {"classes": [{"name": "twin", "M_gamma": {"mean": 2.0}}],
                        "background": {"name": "general", "M_gamma": {"mean": 1.0}}}
    e = EstimatorOutput("m", t.faces.pair, t.faces.displacement,
                        class_M_gamma={"twin": 2.2, "general": 0.9}, wall_s=1.5, peak_gb=0.1)
    res, rows = evaluate([(t, e)], n_boot=20)
    assert res["mobility"]["twin"]["rel_error_mean"] == pytest.approx(0.1)
    assert res["mobility"]["general"]["rel_error_mean"] == pytest.approx(-0.1)
    assert res["cost"]["wall_s_max"] == 1.5
    write_results(res, rows, tmp_path / "r.jsonl", tmp_path / "r.csv")
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 1
    assert (tmp_path / "r.csv").read_text().startswith("run,")
