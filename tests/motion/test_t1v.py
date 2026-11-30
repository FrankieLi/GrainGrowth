"""T1v: junction angles, MacPherson-Srolovitz, Herring balance and the driven cluster, on
coarse meshes (the full study is scripts/boundary_motion/t1v/run_t1v.py)."""
import numpy as np
import pytest

from ggm.motion.fronttrack import geometries as G
from ggm.motion.fronttrack import laws as L
from ggm.motion.fronttrack import measure as Ms
from ggm.motion.fronttrack import run
from ggm.motion.fronttrack.labels import rasterize

UM = 1e-3


def test_herring_angles():
    assert Ms.herring_angles(1, 1, 1) == pytest.approx([120, 120, 120])
    a = Ms.herring_angles(1.2, 1.0, 1.0)            # opposite the strong face: the small one
    assert a == pytest.approx([106.26, 126.87, 126.87], abs=0.01)
    assert a.sum() == pytest.approx(360)


def test_mean_width_of_a_sphere_and_of_a_wall_bounded_cylinder():
    net = G.sphere(level=3)
    mw = Ms.mean_width(net, net.X)
    R = net.meta["radius0"]
    assert mw["two_pi_L"][0] == pytest.approx(8 * np.pi * R, rel=5e-3)      # L = 4 R
    assert mw["two_pi_L"][1] == pytest.approx(-8 * np.pi * R, rel=5e-3)
    assert mw["E"] == pytest.approx([0, 0])
    net = G.cylinder(edge=6 * UM, depth=24 * UM)     # right-angle wall contact: no wall term
    mw = Ms.mean_width(net, net.X)
    assert mw["wall_turn"] == pytest.approx([0, 0], abs=1e-12)
    assert mw["two_pi_L"][0] == pytest.approx(2 * np.pi * 24 * UM, rel=1e-6)
    # the tracker's volume rate under curvature flow is -M gamma times that
    net = G.cylinder(edge=6 * UM, depth=24 * UM, law=L.curvature(1.0, 1e-4))
    s = run(net, [0.0])[0]
    assert s.grain_rate[0] == pytest.approx(Ms.ms_rate(net, net.X, 1e-4)["ms_rate"][0], rel=5e-3)


def test_tangential_relaxation_stays_on_a_curved_face():
    net = G.sphere(level=3)
    c, R = np.array(net.meta["center"]), net.meta["radius0"]
    X = net.smooth(net.X, 0.4, 20)
    moved = np.linalg.norm(X - net.X, axis=1).max()
    off = np.abs(np.linalg.norm(X - c, axis=1) - R).max()
    # a shift in the tangent plane alone would leave the sphere by moved^2 / (2 R)
    assert moved > 0.1 * UM and off < moved ** 2 / (2 * R)


def test_tricrystal_with_unequal_energies_keeps_the_herring_angles_and_speed():
    net = G.tricrystal(edge=8 * UM, depth=32 * UM, gamma_v=1.2, m_v_ratio=0.5)
    m = net.meta
    assert net.laws[0].gamma == 1.2 and net.laws[0].M == pytest.approx(0.5 * net.laws[1].M)
    snaps = run(net, [0.0, 2.0])
    _, chain = net.chains()[0]
    y = snaps[-1].X[chain, 1].mean()
    assert y - m["y_triple0"] == pytest.approx(2 * m["speed"], rel=0.01)
    ja = Ms.junction_angles(net, snaps[-1].X)
    exp = Ms.herring_angles(1.2, 1.0, 1.0)
    for g, e in ((3, exp[0]), (2, exp[1]), (1, exp[2])):
        assert ja["angle"][ja["grain"] == g].mean() == pytest.approx(e, abs=0.2)
    # started from the equal-energy profile, the junction finds the balance on its own
    net = G.tricrystal(edge=8 * UM, depth=32 * UM, gamma_v=1.2, profile_gamma_v=1.0)
    ja = Ms.junction_angles(net, net.X)
    assert ja["angle"][ja["grain"] == 3].mean() == pytest.approx(120, abs=0.2)
    snaps = run(net, [0.0, 1.0])
    ja = Ms.junction_angles(net, snaps[-1].X)
    assert ja["angle"][ja["grain"] == 3].mean() == pytest.approx(exp[0], abs=0.5)


def test_four_grains_under_curvature_flow_120_degrees_and_macpherson_srolovitz():
    mg = 400 * UM * UM
    net = G.four_grains(edge=12 * UM, law=L.curvature(1.0, mg))
    snaps = run(net, [0.0, 1.0, 2.0])
    s = snaps[-1]
    ja = Ms.junction_angles(net, s.X)
    assert len(np.unique(ja["chain"])) == 4
    assert np.sqrt(np.mean((ja["angle"] - 120) ** 2)) < 2.0
    r = Ms.ms_rate(net, s.X, mg)
    assert np.abs((s.grain_rate - r["ms_rate"]) / r["scale"]).max() < 0.01
    assert s.grain_rate.sum() == pytest.approx(0, abs=1e-12)
    assert s.grain_volume.sum() == pytest.approx(net.meta["box"] ** 3, rel=1e-10)


def test_voronoi_driven_by_independent_speeds_runs_without_folding():
    net = G.voronoi_curvature(m_gamma=100 * UM * UM, c_max=4 * UM, edge=12 * UM)
    c = np.array(net.meta["c"])
    assert net.name == "voronoi_driven" and len(c) == len(net.pairs) == 25
    assert np.abs(c).max() <= 4 * UM and len(np.unique(c)) == 25
    snaps = run(net, np.arange(4.0))
    s = snaps[-1]
    assert s.info["min_quality"] > 0.2
    _, _, _, info = rasterize(s.X, net.tris, net.tri_face, net.pairs, net.lo, net.hi, 2 * UM)
    assert info["chain_breaks"] == 0
    ja = Ms.junction_angles(net, s.X)
    assert np.sqrt(np.mean((ja["angle"] - 120) ** 2)) < 4.0        # 12 um mesh
    d = np.sum([q.face_displacement for q in snaps[1:]], axis=0)
    assert np.corrcoef(d, c)[0, 1] > 0.5                           # driven, but not c t
    assert np.abs(d - 3 * c).max() > 1 * UM
