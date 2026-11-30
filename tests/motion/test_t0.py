import numpy as np
import pytest

from ggm.motion import meshgeom as mg
from ggm.motion import t0
from ggm.motion.analytic import label_fn, shape_from_spec, surface_distance
from ggm.motion.evaluate import _truth_surface_distance
from ggm.motion.groundtruth import load_state, save_state

UM = 1e-3
SPECS = t0.static_specs()
DOM = t0.DOMAIN


def _surface_points(sh, n=200, seed=0):
    """Points on the surface: random mesh vertices of a coarse mesh."""
    V, _ = sh.mesh(4 * UM)
    rng = np.random.default_rng(seed)
    P = V[rng.choice(len(V), n, replace=False)]
    lo, hi = np.asarray(DOM["lo"]) + 10 * UM, np.asarray(DOM["hi"]) - 10 * UM
    return P[np.all((P > lo) & (P < hi), axis=1)]


@pytest.mark.parametrize("name", list(SPECS))
def test_shape_geometry_is_self_consistent(name):
    sh = shape_from_spec(SPECS[name], DOM)
    P = _surface_points(sh)
    assert np.abs(sh.signed_distance(P)).max() < 1e-12
    n = sh.normal(P)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    e = 1e-3 * UM
    # normal = gradient of the signed distance; inside test agrees with its sign
    grad = np.stack([(sh.signed_distance(P + e * d) - sh.signed_distance(P - e * d)) / (2 * e)
                     for d in np.eye(3)], 1)
    assert np.allclose(grad, n, atol=1e-6)
    assert np.all(sh.inside(P - 0.5 * UM * n)) and not np.any(sh.inside(P + 0.5 * UM * n))
    # kappa (geometric, outward normal) = -div n, by central differences of the normal field
    div = sum((sh.normal(P + e * d)[:, k] - sh.normal(P - e * d)[:, k]) / (2 * e)
              for k, d in enumerate(np.eye(3)))
    assert np.allclose(sh.kappa(P), -div, rtol=1e-5, atol=1e-6 / UM)
    lab = label_fn(SPECS[name])(np.concatenate([P - 0.5 * UM * n, P + 0.5 * UM * n]))
    assert np.all(lab[: len(P)] == sh.lab_in) and np.all(lab[len(P):] == sh.lab_out)


def test_closed_forms():
    s = SPECS
    assert np.isclose(shape_from_spec(s["torus"]).area(), 4 * np.pi ** 2 * 40 * 16 * UM ** 2)
    assert np.isclose(shape_from_spec(s["cylinder"], DOM).volume(),
                      np.pi * (40 * UM) ** 2 * t0.BOX)
    pl = shape_from_spec(s["plane"], DOM)
    rng = np.random.default_rng(3)
    q = rng.uniform(0, t0.BOX, (200000, 3))
    assert abs(pl.inside(q).mean() * t0.BOX ** 3 / pl.volume() - 1) < 0.01
    sd = shape_from_spec(s["saddle"], DOM)
    assert abs(sd.inside(q).mean() * t0.BOX ** 3 / sd.volume() - 1) < 0.01
    # saddle area by quadrature against a fine mesh
    V, F = sd.mesh(1 * UM)
    assert abs(mg.mesh_area(V, F) / sd.area() - 1) < 1e-5
    assert shape_from_spec(s["torus"]).mean_kappa() == pytest.approx(-1 / (16 * UM))


def test_saddle_distance_matches_brute_force():
    sh = shape_from_spec(SPECS["saddle"], DOM)
    V, _ = sh.mesh(0.25 * UM)
    rng = np.random.default_rng(1)
    q = np.asarray(SPECS["saddle"]["point"]) + rng.uniform(-30, 30, (20, 3)) * UM
    from scipy.spatial import cKDTree
    brute, _ = cKDTree(V).query(q)
    d = surface_distance(SPECS["saddle"], q)
    assert np.all(d <= brute + 1e-9) and np.all(brute - d < 0.05 * UM)


def test_surface_distance_routing_keeps_sphere_and_plane(sphere_pair):
    a, _ = sphere_pair
    p = np.random.default_rng(0).uniform(0, 0.11, (50, 3))
    c, r = np.asarray(a.analytic["center"]), a.analytic["radius"]
    assert np.array_equal(_truth_surface_distance(a, p), np.abs(np.linalg.norm(p - c, axis=1) - r))
    st = t0.shape_state("s0", SPECS["torus"], 0.0, edge=4 * UM)
    sh = shape_from_spec(SPECS["torus"])
    assert np.allclose(_truth_surface_distance(st, p), np.abs(sh.signed_distance(p)))


def test_shape_state_signs_orientation_and_roundtrip(tmp_path):
    st = t0.shape_state("s0", SPECS["torus"], 0.0, edge=1 * UM)     # inside 2, outside 1
    assert tuple(st.faces.pair[0]) == (1, 2)
    assert st.faces.curvature[0] == pytest.approx(1 / (16 * UM))    # normal points inward
    sh = shape_from_spec(SPECS["torus"])
    V, F = st.mesh.vertices, st.mesh.triangles
    dots = np.einsum("ij,ij->i", mg.tri_vectors(V, F), -sh.normal(mg.tri_centroids(V, F)))
    assert np.all(dots > 0)
    save_state(st, tmp_path / "s0")
    back = load_state(tmp_path / "s0")
    assert back.analytic == st.analytic and np.array_equal(back.mesh.triangles, F)
    m = t0.mesh_checks(back)
    assert t0.g1_pass(m) and t0.g2_pass(m)


@pytest.mark.parametrize("name", ["sphere_shrink", "cylinder_shrink", "plane_translate"])
def test_flows_velocity_is_rate_of_position(name):
    flow, _ = t0.flows()[name]
    t, e = 1.3, 1e-6
    assert (flow.position(t + e) - flow.position(t - e)) / (2 * e) == \
        pytest.approx(flow.v_geo(t), rel=1e-6)


def test_flow_states_and_kinematics():
    flow, _ = t0.flows()["sphere_shrink"]
    states = t0.flow_states(flow, 3, edge=4 * UM)
    assert [s.prev_state for s in states] == [None, "s0", "s1"]
    assert np.isnan(states[0].faces.displacement[0])
    assert states[1].faces.displacement[0] == pytest.approx(-4 * UM)    # 40 -> 36 um
    assert states[1].faces.velocity[0] == pytest.approx(-2 * flow.M_gamma / (36 * UM))
    assert states[1].faces.curvature[0] == pytest.approx(-2 / (36 * UM))
    k = t0.kinematic_check(flow, states[1])
    assert t0.g3_pass(k) and k["slope"] == pytest.approx(2, abs=0.05)
    pk = t0.kinematic_check(t0.flows()["plane_translate"][0],
                            t0.flow_states(t0.flows()["plane_translate"][0], 2, edge=4 * UM)[1])
    assert pk["exact"]


def test_voxel_volume_recovers_radius():
    specs = t0.g4_specs(np.random.default_rng(0))
    for name, spec in specs.items():
        vol = t0.voxel_volume(spec, 4 * UM)
        r_est, r_true = t0.implied_radius(spec, vol)
        assert abs(r_est / r_true - 1) < 0.01, name


@pytest.mark.parametrize("name", ["sphere_shrink", "cylinder_shrink", "plane_translate",
                                  "plane_static"])
def test_record_checks_on_every_flow_state(name):
    flow, n = t0.flows()[name]
    states = t0.flow_states(flow, n, edge=4 * UM)
    for k, st in enumerate(states):
        r = t0.record_checks(st, states[k - 1] if k else None, flow)
        assert t0.rec_pass(r), (st.state_id, r)
    # a wrong stored displacement, volume rate or face kappa is caught
    st, prev = states[2], states[1]
    bad = st.faces.displacement.copy()
    st.faces.displacement[:] = bad + 0.01 * UM
    assert not t0.rec_pass(t0.record_checks(st, prev, flow))
    st.faces.displacement[:] = bad
    st.grains.volume_rate[0] += 1e-3 * st.faces.area[0] * t0.H
    assert not t0.rec_pass(t0.record_checks(st, prev, flow))


def test_record_checks_static_and_mesh_normal_g2():
    st = t0.shape_state("s0", SPECS["torus"], 0.0, edge=1 * UM)
    r = t0.record_checks(st)
    assert t0.rec_pass(r) and "displacement_err_um" not in r
    st.faces.curvature[0] *= 1.01
    assert not t0.rec_pass(t0.record_checks(st))
    m = t0.mesh_checks(st)
    assert m["kappa_rel_rms_meshnormal"] < 1e-3 and m["kappa_sign_mismatch_meshnormal"] == 0
