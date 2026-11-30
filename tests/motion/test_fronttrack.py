"""Front tracker (T1): network, laws, stepping, junction consistency, exact solutions."""
import json

import numpy as np
import pytest

from ggm.motion.estimators import d1_swept_volume
from ggm.motion.evaluate import evaluate
from ggm.motion.fronttrack import Network, geometries as G, laws as L, run, to_state, write_run
from ggm.motion.fronttrack.evolve import swept_volume
from ggm.motion.groundtruth import load_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def test_orientation_and_curvature_sign_on_sphere():
    net = G.sphere(radius=50 * UM, level=3)
    geo = net.geometry(net.X)
    c = np.array(net.meta["center"])
    outward = np.einsum("ij,ij->i", geo.N, net.X[net.tris].mean(1) - c)
    assert (outward > 0).all()                     # grain 1 inside, normal 1 -> 2
    kappa = net.corner_curvature(geo)
    assert np.allclose(kappa, -2 / (50 * UM), rtol=0.06)   # D-N23: sphere of grain i is -2/R
    assert len(net.special) == 0 and len(net.chains()) == 0


def test_constant_law_moves_along_normal():
    net = G.sphere(radius=50 * UM, level=4, law=L.constant(3 * UM))
    geo = net.geometry(net.X)
    U = net.velocity(net.X, 0.0, geo)
    radial = net.X - np.array(net.meta["center"])
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    assert np.allclose(np.einsum("ij,ij->i", U, radial), 3 * UM, rtol=1e-3)
    snaps = run(net, [0.0, 1.0])
    r = np.linalg.norm(snaps[1].X - np.array(net.meta["center"]), axis=1)
    assert np.allclose(r, 53 * UM, rtol=2e-3)
    assert snaps[1].face_displacement[0] == pytest.approx(3 * UM, rel=2e-3)


def test_swept_volume_is_exact_for_a_closed_mesh():
    net = G.sphere(radius=50 * UM, level=2)
    rng = np.random.default_rng(0)
    X1 = net.X + rng.normal(0, 2 * UM, net.X.shape)
    dv = swept_volume(net, net.X, X1).sum()
    assert dv == pytest.approx(net.closed_volume(X1, 1) - net.closed_volume(net.X, 1), rel=1e-10)


def test_sphere_curvature_flow_matches_closed_form():
    net = G.sphere(level=3)
    k = net.meta["M_gamma"]
    snaps = run(net, [0.0, 1.0, 2.0, 3.0])
    c = np.array(net.meta["center"])
    for s in snaps:
        r = np.linalg.norm(s.X - c, axis=1).mean()
        exact = np.sqrt((80 * UM) ** 2 - 4 * k * s.time)
        assert r == pytest.approx(exact, rel=1e-3)        # gate: 1 %
        assert s.grain_volume[0] == pytest.approx(net.closed_volume(s.X, 1), rel=1e-10)
    # displacement = time integral of the mean normal velocity = change of radius
    dr = np.linalg.norm(snaps[1].X - c, axis=1).mean() - 80 * UM
    assert snaps[1].face_displacement[0] == pytest.approx(dr, rel=5e-3)
    assert snaps[1].face_velocity[0] < 0 and snaps[1].face_curvature[0] < 0
    assert snaps[1].grain_rate[0] == pytest.approx(-snaps[1].grain_rate[1])


def test_cylinder_with_driving_force_matches_closed_form():
    net = G.cylinder(edge=6 * UM)
    m = net.meta
    snaps = run(net, [0.0, 1.0, 2.0])
    for s in snaps:
        r = np.hypot(s.X[:, 1] - m["center_yx"][0], s.X[:, 2] - m["center_yx"][1])
        assert r.mean() == pytest.approx(
            G.cylinder_radius(s.time, m["radius0"], m["M_gamma"], m["c"]), rel=2e-3)
        assert r.std() < 0.05 * UM
    # ends stay on the z walls
    assert np.all(np.abs(snaps[-1].X[net.wall[:, 0], 0] % m["box"]) < 1e-12)
    assert len(net.wall_curve) == net.wall[:, 0].sum()


def test_tricrystal_travels_at_grim_reaper_speed_with_120_degrees():
    net = G.tricrystal(edge=8 * UM)
    m = net.meta
    assert [g for g, _ in net.chains()] == [(1, 2, 3)]
    snaps = run(net, [0.0, 1.0, 2.0])
    (_, chain), = net.chains()
    for s in snaps:
        y = s.X[chain, 1]
        assert y.mean() == pytest.approx(m["y_triple0"] + m["speed"] * s.time, abs=0.02 * UM)
        assert np.ptp(y) < 0.05 * UM
    # triple-line velocity is the travelling-wave velocity along +y
    mid = chain[len(chain) // 2]
    assert snaps[-1].U[mid] == pytest.approx([0, m["speed"], 0], abs=0.03 * m["speed"])
    # 120 degree dihedral angles: the two arm normals at the triple line are 60 degrees apart
    geo = net.geometry(snaps[-1].X)
    n = {int(f): geo.nc[c] for c, f in zip(np.flatnonzero(net.corner_v == mid),
                                           net.corner_f[net.corner_v == mid])}
    ang = np.degrees(np.arccos(n[1] @ n[2]))
    assert ang == pytest.approx(60.0, abs=3.0)
    assert sum(snaps[-1].grain_volume) == pytest.approx(m["box"] ** 3, rel=1e-12)


def _mismatch(net, state, fn, t, n=100000):
    rng = np.random.default_rng(0)
    lab = state.fine.labels
    idx = rng.integers(0, lab.shape, (n, 3))
    pts = state.fine.origin + state.fine.spacing * idx
    return (fn(net, pts, t) != lab[idx[:, 0], idx[:, 1], idx[:, 2]]).mean()


def test_four_grains_quadruple_point_follows_the_flow():
    net = G.four_grains(edge=8 * UM)
    assert len(net.quad_points) == 1 and len(net.chains()) == 4
    assert sorted(g for g, _ in net.chains()) == [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4)]
    q0 = np.array(net.meta["quad_point0"])
    assert net.X[net.quad_points[0]] == pytest.approx(q0, abs=1e-9)
    snaps = run(net, [0.0, 1.0, 2.0])
    exact = net.exact["flow"](q0, 2.0)
    assert np.linalg.norm(exact - q0) > 5 * UM
    assert snaps[-1].X[net.quad_points[0]] == pytest.approx(exact, abs=0.01 * UM)
    st = to_state(net, snaps[-1], fine_spacing=2 * UM, prev_id="a")
    st.validate()
    assert st.junctions.qp_grains.tolist() == [[1, 2, 3, 4]]
    assert len(st.junctions.tl_grains) == 4
    assert st.junctions.tl_velocity.shape == st.junctions.tl_points.shape
    assert _mismatch(net, st, G.four_grains_labels, 2.0) < 2e-3
    assert json.loads(st.notes)["fine"]["chain_breaks"] == 0
    assert snaps[-1].info["min_quality"] > 0.2


def test_junction_velocity_is_consistent_with_every_face():
    net = G.voronoi(edge=10 * UM)
    geo = net.geometry(net.X)
    U = net.velocity(net.X, 0.0, geo)
    # at every vertex and for every face through it: u . n_face = v_face
    resid = np.einsum("ij,ij->i", U[net.corner_v], geo.nc) - net.face_c[net.corner_f]
    assert np.abs(resid).max() < 1e-9 * UM
    assert len(net.quad_points) >= 5
    assert np.all(U[net.wall] == 0)                # wall vertices slide in their wall


def test_voronoi_matches_the_moving_power_diagram():
    net = G.voronoi(edge=8 * UM)
    assert 8 <= len(net.grain_ids) <= 10
    st0 = to_state(net, run(net, [0.0])[0], fine_spacing=2 * UM)
    assert _mismatch(net, st0, G.voronoi_labels, 0.0) < 1e-4
    tris0 = net.tris.copy()
    snaps = run(net, [0.0, 2.5, 5.0])
    assert np.array_equal(net.tris, tris0)          # no topology change, by construction
    for s in snaps:
        assert s.grain_volume == pytest.approx(G.voronoi_volumes(net, s.time), rel=1e-6)
    st = to_state(net, snaps[-1], fine_spacing=2 * UM, prev_id="a")
    assert _mismatch(net, st, G.voronoi_labels, 5.0) < 1e-4
    vl = np.bincount(st.fine.labels.ravel())[1:] * np.prod(st.fine.spacing)
    assert vl == pytest.approx(st.grains.volume, rel=0.01)       # gate: 1 %
    rate = np.array([l.c for l in net.laws])
    assert st.faces.displacement == pytest.approx(2.5 * rate, abs=1e-9)
    assert np.isnan(st.faces.M).all() and (st.faces.cls == -1).all()
    assert snaps[-1].info["min_quality"] > 0.15


def test_voronoi_with_independent_speeds_runs_without_topology_change():
    net = G.voronoi(edge=10 * UM, compatible=False, v_max=2 * UM)
    snaps = run(net, [0.0, 1.0, 2.0])
    assert np.isfinite(snaps[-1].X).all()
    assert sum(snaps[-1].grain_volume) == pytest.approx(net.meta["box"] ** 3, rel=1e-10)
    assert snaps[-1].info["min_quality"] > 0.05


def test_states_write_reload_voxelize_and_score(tmp_path):
    net = G.sphere(level=3)
    snaps = run(net, [0.0, 1.0])
    states = write_run(net, snaps, tmp_path, fine_spacing=0.8 * UM)
    a, b = (load_state(tmp_path / s.state_id) for s in states)
    assert b.prev_state == a.state_id and b.dt == 1.0 and a.prev_state is None
    assert np.isnan(a.faces.displacement).all()
    assert b.fine.labels.dtype == np.int16 and b.fine.labels.shape == (320, 320, 320)
    vl = np.bincount(b.fine.labels.ravel())[1:] * np.prod(b.fine.spacing)
    assert vl == pytest.approx(b.grains.volume, rel=0.01)
    ve = VirtualExperiment.covering(net.lo, net.hi, 4 * UM)
    A, B = ve.run(a), ve.run(b)
    # h = 4 um voxel centres are fine voxel centres: centre sampling reads the exact label
    assert np.array_equal(B.labels, b.fine.labels[2::5, 2::5, 2::5])
    est = d1_swept_volume(A, B, area="crofton")
    res, rows = evaluate([(b, est)], voxel_um=4.0, n_boot=50)
    assert res["n_faces_matched"] == 1
    assert rows[0]["d_est_um"] == pytest.approx(rows[0]["d_true_um"], rel=0.1)
    assert rows[0]["d_true_um"] == pytest.approx(-4.1, abs=0.1)


def test_network_rejects_a_free_boundary_off_the_walls():
    X = np.array([[0.1, 0.1, 0.1], [0.1, 0.2, 0.1], [0.1, 0.1, 0.2]])
    with pytest.raises(ValueError, match="free boundary"):
        Network(X, [[0, 1, 2]], [0], [[1, 2]], np.zeros(3), np.ones(3), [L.constant(0.0)])
