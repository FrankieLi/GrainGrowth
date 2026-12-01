"""T2 simulator: threshold dynamics core, measurements, run driver."""
import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ggm.motion import load_state
from ggm.motion.fronttrack.measure import herring_angles
from ggm.motion.t2 import measure as M
from ggm.motion.t2.run import Run, RunConfig
from ggm.motion.t2.setup import orientations, pair_tables, voronoi_labels
from ggm.motion.t2.sim import ThresholdDynamics, circular_extent

UM = 1e-3


def sphere_labels(n, R, c=None, inside=1, outside=2):
    g = np.arange(n) + 0.5
    c = np.array([n / 2 + 0.3, n / 2 - 0.2, n / 2 + 0.1]) if c is None else np.asarray(c)
    d = [np.minimum(np.abs(x - ci), n - np.abs(x - ci))
         for x, ci in zip(np.meshgrid(g, g, g, indexing="ij"), c)]
    r = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    return np.where(r < R, inside, outside)


def radius(v):
    return (3 * v / (4 * np.pi)) ** (1 / 3)


def test_circular_extent():
    occ = np.zeros(10, bool)
    assert circular_extent(occ) == (0, 0)
    occ[[8, 9, 0, 1]] = True
    assert circular_extent(occ) == (8, 4)
    occ[:] = False
    occ[3:6] = True
    assert circular_extent(occ) == (3, 3)


def test_kernel_coefficients_solve_energy_and_mobility():
    lab = sphere_labels(24, 8)
    m = np.array([[1, 1, 1], [1, 1, 0.5], [1, 0.5, 1.0]])
    g = np.array([[1, 1, 1], [1, 1, 0.8], [1, 0.8, 1.0]])
    sim = ThresholdDynamics(lab, m, g, s_min=1.5, m_lo=0.4, m_hi=1.2)
    a, b = sim.a_tab.reshape(3, 3)[1, 2], sim.b_tab.reshape(3, 3)[1, 2]
    v = 2 * 0.5 * sim.dt
    assert a > 0 and b > 0
    assert a * sim.s_a + b * sim.s_b == pytest.approx(0.8, rel=1e-5)
    assert a / sim.s_a + b / sim.s_b == pytest.approx(0.8 / v, rel=1e-5)
    assert sim.s_a == pytest.approx(1.5 * np.sqrt(3))
    # mobilities outside the kernel range are clipped and counted
    sim2 = ThresholdDynamics(lab, m, g, s_min=1.5, m_lo=0.6, m_hi=1.2)
    assert sim2.n_clipped == 1 and sim2.m_tab[1, 2] == pytest.approx(0.6)


@pytest.mark.parametrize("m, lo, hi, s", [(1.0, 1.0, 1.0, 2.5), (0.36, 0.36, 1.26, 1.5),
                                           (0.7, 0.36, 1.26, 1.5), (1.26, 0.36, 1.26, 1.5)])
def test_sphere_shrinks_at_assigned_mobility(m, lo, hi, s):
    """R^2 = R0^2 - 4 m t (D-N23) for one kernel and across the two-kernel range."""
    lab = sphere_labels(48, 16.0)
    sim = ThresholdDynamics(lab, np.full((3, 3), m), np.ones((3, 3)), s_min=s, m_lo=lo, m_hi=hi)
    R0 = radius(sim.vol[1])
    steps = int(0.35 * R0 ** 2 / (4 * m) / sim.dt)
    for _ in range(steps):
        T = sim.step()
    R = radius(sim.vol[1])
    exact = R0 ** 2 - 4 * m * sim.t
    assert (R ** 2 - exact) / (R0 ** 2 - exact) == pytest.approx(0, abs=0.03)
    # ledger: volumes updated from the transfers equal the volumes of the fields
    assert np.abs(sim.volumes_direct() - sim.vol).max() < 1e-6
    assert sim.vol[1:].sum() == pytest.approx(48 ** 3, rel=1e-12)
    assert T[1, 2] > T[2, 1]            # the sphere (grain 1) hands volume to grain 2


def test_periodic_wrap_is_translation_invariant():
    a = ThresholdDynamics(sphere_labels(40, 12.0), np.ones((3, 3)), np.ones((3, 3)), s_min=2.0)
    b = ThresholdDynamics(sphere_labels(40, 12.0, c=(0.3, 39.8, 20.1)), np.ones((3, 3)),
                          np.ones((3, 3)), s_min=2.0)
    assert b.size[1].max() < 40          # the wrapped sphere has a tight periodic box
    for _ in range(8):
        a.step()
        b.step()
    assert b.vol[1] == pytest.approx(a.vol[1], rel=2e-3)


@pytest.mark.parametrize("inside, outside, sign", [(1, 2, -1.0), (2, 1, 1.0)])
def test_face_area_curvature_and_sign(inside, outside, sign):
    """A sphere of grain i has kappa = -2 / R on face (i, j), i < j (D-N23)."""
    sim = ThresholdDynamics(sphere_labels(64, 20.0, inside=inside, outside=outside),
                            np.ones((3, 3)), np.ones((3, 3)), s_min=2.0)
    sim.step()
    R = radius(sim.vol[inside])
    rec = M.face_records(sim, 2.0)
    ft = M.face_table(sim, rec)
    assert ft["pair"].tolist() == [[1, 2]]
    assert ft["area"][0] == pytest.approx(4 * np.pi * R ** 2, rel=0.01)
    assert ft["kappa"][0] == pytest.approx(sign * 2 / R, rel=0.01)
    assert ft["valid_frac"][0] == pytest.approx(1.0)
    assert ft["naive"][0] / ft["area"][0] == pytest.approx(1.5, rel=0.01)   # D-N21
    assert rec["width"][inside] / (2 * np.pi) == pytest.approx(4 * R, rel=0.02)


def kelvin_labels(n):
    a = n / 2
    pts = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], float) * a
    pts = (np.concatenate([pts, pts + a / 2]) + [0.3, 0.7, 0.45]) % n
    g = np.stack(np.meshgrid(*[np.arange(n) + 0.5] * 3, indexing="ij"), -1).reshape(-1, 3)
    return (cKDTree(pts, boxsize=n).query(g)[1] + 1).reshape(n, n, n), a


def test_mean_width_and_triple_length_on_kelvin_cells():
    """Truncated octahedra: 36 edges of a sqrt(2) / 4 each, and L = E / 6 by symmetry."""
    lab, a = kelvin_labels(64)
    sim = ThresholdDynamics(lab, np.ones((17, 17)), np.ones((17, 17)), s_min=2.0)
    ms = M.ms_terms(sim)
    e = a * np.sqrt(2) / 4
    assert ms["E"][1:] == pytest.approx(36 * e, rel=0.02)
    assert ms["L"][1:] == pytest.approx(6 * e, rel=0.02)
    # without the extrapolation in the smoothing width the mean width is 3% and 6% low
    assert ms["L_s1"][1:].mean() / (6 * e) < 0.98
    ft = M.face_table(sim, M.face_records(sim, 2.0))
    total = (6 * e * e + 8 * 1.5 * np.sqrt(3) * e * e) * 16 / 2
    assert ft["area"].sum() == pytest.approx(total, rel=0.03)
    # 8 hexagons to distinct cells, 6 squares to 3 distinct cells (the box is 2 cells wide)
    assert len(ft["pair"]) == 16 * (8 + 3) // 2


def wedge_labels(n, angles, rot=(17, 31, 49)):
    g = np.arange(n) + 0.5 - n / 2
    p = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1) \
        @ Rotation.from_euler("zyx", rot, degrees=True).as_matrix()
    th = np.degrees(np.arctan2(p[..., 1], p[..., 2])) % 360
    b = np.cumsum(angles)
    return np.where(th < b[0], 1, np.where(th < b[1], 2, 3))


def central_angles(sim, half):
    rec = M.face_records(sim, 1.5)
    tp = M.triple_plaquettes(sim.l1)
    c = np.abs(tp["pos"] - sim.shape[0] / 2).max(1) < half
    ja = M.junction_angles(sim, rec, {k: v[c] for k, v in tp.items()}, r_max=12,
                           eps_valid=1e-3)
    return ja["angle"][(ja["triple"] == [1, 2, 3]).all(1)]


def test_junction_angle_measurement_on_static_wedges():
    sim = ThresholdDynamics(wedge_labels(80, (100, 130, 130)), np.ones((4, 4)), np.ones((4, 4)),
                            s_min=2.0)
    a = central_angles(sim, 20)
    assert len(a) >= 5
    assert a.mean(0) == pytest.approx([100, 130, 130], abs=2.0)
    assert a.sum(1) == pytest.approx(360, abs=1.0)


def test_junction_turns_to_herring_angles():
    """120-degree wedges with one cheap and slow boundary: the junction turns to Herring's
    angles, whatever the mobilities."""
    gam, mob = np.ones((4, 4)), np.ones((4, 4))
    gam[2, 3] = gam[3, 2] = 0.7
    mob[2, 3] = mob[3, 2] = 0.36
    sim = ThresholdDynamics(wedge_labels(80, (120, 120, 120)), mob, gam, s_min=1.5)
    assert not sim.single and sim.mass_margin > 1
    for _ in range(14):
        sim.step()
    a = central_angles(sim, 18)
    assert len(a) >= 4
    assert a.mean(0) == pytest.approx(herring_angles(0.7, 1, 1), abs=3.0)


def test_kernel_mass_triangle_inequality():
    """A mobility ratio of 4 at equal energies is the limit of the two-Gaussian kernels."""
    lab = wedge_labels(24, (120, 120, 120))
    mob = np.ones((4, 4))
    mob[1, 2] = mob[2, 1] = 0.25
    sim = ThresholdDynamics(lab, mob, np.ones((4, 4)), s_min=1.5)
    assert sim.mass_margin == pytest.approx(1.0, abs=1e-6)
    assert sim.triangle_violations(np.array([[1, 2, 3]])) == 1
    mob[1, 2] = mob[2, 1] = 0.36
    sim = ThresholdDynamics(lab, mob, np.ones((4, 4)), s_min=1.5)
    assert sim.mass_margin > 1 and sim.triangle_violations(np.array([[1, 2, 3]])) == 0


def test_setup_is_resolution_independent_and_deterministic():
    a, _ = voronoi_labels(24, 12, 5)
    b, _ = voronoi_labels(48, 12, 5)
    assert (b[1::2, 1::2, 1::2] == a).mean() > 0.9
    q = orientations(12, 7, {"components": 2, "fraction": 0.5, "spread_deg": 5})
    assert q.shape == (13, 4) and np.allclose(np.linalg.norm(q, axis=1), 1)
    t1 = pair_tables(q, None, 3, m_iso=2.0)
    assert (t1["m"] == 2.0).all() and (t1["cls"] == -1).all()


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("t2")
    cfg = RunConfig(name="small", n=64, dx=1.0 * UM, n_grains=24, seed=3, s_min=2.0,
                    relax_steps=6, n_states=3, target_disp=3.0 * UM, half_window=2, workers=2)
    run = Run(cfg)
    states = run.run(out_dir=out, keep_states=True)
    return run, states, out


def test_run_writes_valid_states(small_run):
    run, states, out = small_run
    assert len(states) == 3
    box = (64 * UM) ** 3
    for k, s in enumerate(states):
        st = load_state(out / f"small_s{k}")
        assert st.fine.labels.shape == (64, 64, 64)
        assert st.grains.volume.sum() == pytest.approx(box, rel=1e-9)
        assert set(np.unique(st.fine.labels).tolist()) == set(st.grains.grain_id.tolist())
        assert (st.faces.pair[:, 0] < st.faces.pair[:, 1]).all()
        assert np.isfinite(st.faces.area).all() and (st.faces.area > 0).all()
        assert np.isfinite(st.faces.velocity).all()
        assert st.faces.M == pytest.approx(1e-6)
        if k == 0:
            assert st.prev_state is None and np.isnan(st.faces.displacement).all()
        else:
            assert st.prev_state == f"small_s{k - 1}" and st.dt > 0
            assert np.isfinite(st.faces.displacement).all()
            d = st.faces.displacement
            rms = np.sqrt((st.faces.area * d * d).sum() / st.faces.area.sum())
            assert 2.5 * UM < rms < 4.5 * UM
            # the ledger closes: volume change of a grain = swept volume of its faces
            # (faces that vanished in the interval carry the rest)
            assert abs(st.grains.volume_rate.sum()) < 1e-6 * np.abs(st.grains.volume_rate).sum()


def test_run_velocity_follows_curvature(small_run):
    run, states, _ = small_run
    for s in states[1:]:
        f = s["faces"]
        ok = np.isfinite(f.curvature) & (s["valid_frac"] > 0.2) & (f.area > 64 * UM ** 2)
        v, mk, w = f.velocity[ok], 1e-6 * f.curvature[ok], f.area[ok]
        slope = (w * v * mk).sum() / (w * mk * mk).sum()
        assert 0.9 < slope < 1.2
        assert np.corrcoef(v, mk)[0, 1] > 0.97


def test_run_records_vanish_events(small_run):
    run, states, _ = small_run
    ev = [e for s in states for e in s["events"]]
    fv = [e for e in ev if e["type"] == "face_vanish"]
    assert fv, "a 24-grain run over two intervals loses faces"
    for e in fv:
        assert e["pair"][0] < e["pair"][1] and e["cause"] in ("grain_vanish", "neighbour_switch")
        assert e["time"] >= 0 and e["area_prev"] > 0
    lost = {g for s in states[1:] for e in s["events"] if e["type"] == "grain_vanish"
            for g in [e["grain"]]}
    alive0 = set(states[0]["grains"].grain_id.tolist())
    alive2 = set(states[2]["grains"].grain_id.tolist())
    assert alive0 - alive2 == lost


def test_states_pass_the_virtual_experiment_and_d1(small_run):
    from ggm.motion.direct_d1 import d1_direct
    from ggm.motion.evaluate import evaluate
    from ggm.motion.vexp import VirtualExperiment
    run, states, _ = small_run
    a, b = run.kept[0], run.kept[1]
    ve = VirtualExperiment.covering(a.domain["lo"], a.domain["hi"], 4 * UM, sampling="centre")
    out = d1_direct(ve.run(a), ve.run(b), arms=("l1local",))["l1local"]
    res, _ = evaluate([(b, out)], voxel_um=4.0, n_boot=50)
    assert res["n_faces_matched"] > 0.7 * res["n_faces_truth"]
    assert res["face_displacement"]["rel_rms"] < 0.5


def test_downsample_labels_partial_volume():
    """refine-common's down-sampling keeps the label filling most of each coarse voxel."""
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "scripts/boundary_motion/t2/run_t2.py"
    spec = importlib.util.spec_from_file_location("run_t2", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lab = np.ones((12, 12, 12), np.int16)
    lab[:, :, 7:] = 2                       # plane at x = 7 fine voxels
    out = mod.downsample_labels(lab, 8)     # coarse voxel = 1.5 fine voxels
    # coarse voxel k covers [1.5 k, 1.5 k + 1.5): k = 4 is [6, 7.5), two thirds label 1
    assert (out[..., :5] == 1).all() and (out[..., 5:] == 2).all()
    assert (mod.downsample_labels(lab, 12) == lab).all()
