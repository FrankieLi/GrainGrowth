"""Tests of the generalized balanced power diagram bed (ggm.motion.gbpd, step T1g)."""
import numpy as np
import pytest

from ggm.motion import gbpd as G
from ggm.motion.fronttrack.labels import rasterize
from ggm.motion.groundtruth import load_state, save_state


def _two_grain(w_rate=0.0, s_rate=(0.0, 0.0, 0.0)):
    """Grain 1 (A = I, weight 400) inside grain 2 (A = 0.5 I): the face is the sphere
    0.5 |x - c|^2 = 400 of radius sqrt(800); one copy each, large box."""
    p0 = np.zeros((2, 10))
    p0[:, :3] = 128.0
    p0[0, 3] = 400.0
    p0[1, 4:7] = np.log(0.5)
    v = np.zeros((2, 10))
    v[0, 3] = w_rate
    v[0, :3] = s_rate
    return G.GBPD(lo=np.zeros(3), hi=np.full(3, 256.0), p0=p0, v=v,
                  amp=np.zeros((2, 10, 1)), omega=np.ones(1), phase=np.zeros((2, 10, 1)),
                  copies=np.array([[0, 0, 0, 0], [1, 0, 0, 0]]))


def test_sphere_signs():
    g = _two_grain(w_rate=10.0)
    R = np.sqrt(800.0)
    x = np.array([[128.0 + R, 128.0, 128.0], [128.0, 128.0 - R, 128.0]])
    f = G.vertex_fields(g, 0, 1, 0.0, x)
    # normal from grain 1 (inside) to grain 2: outward; kappa = -2/R (D-N23)
    assert np.allclose(f["n"][0], [1, 0, 0]) and np.allclose(f["n"][1], [0, -1, 0])
    assert np.allclose(f["kappa"], -2 / R)
    # growing weight of grain 1 grows it: R^2 = 2 (w0 + 10 t), dR/dt = 10 / R
    assert np.allclose(f["v"], 10.0 / R)


def test_velocity_matches_finite_difference():
    g = G.make_bed(3, box=128.0, counts=(2, 2, 2))
    sn = G.snapshot(g, 1.3, edge=4.0)
    m, fv = sn.meshes[0], sn.fields[0]
    a, b = m.cpair
    X, n, v = m.V[:50], fv["n"][:50], fv["v"][:50]
    dt = 1e-4
    F = lambda x, t: g.phi(x, t, [a, b])[:, 0] - g.phi(x, t, [a, b])[:, 1]
    # the point x + v n dt lies on the face at t + dt to second order
    resid = F(X + v[:, None] * n * dt, 1.3 + dt) / fv["gnorm"][:50]
    assert np.abs(resid).max() < 1e-7
    # vertices lie on the quadric to round-off
    assert np.abs(F(m.V, 1.3) / fv["gnorm"]).max() < 1e-9


def test_reduces_to_voronoi():
    g = G.make_bed(1, box=128.0, counts=(2, 2, 2), aniso=0.0, w_scale=0.0)
    g.p0[:, 4:] = 0.0
    g.v[:] = 0.0
    g.amp[:] = 0.0
    g._cache.clear()
    sn = G.snapshot(g, 0.0, edge=4.0)
    k = np.concatenate([fv["kappa"] for fv in sn.fields])
    assert np.abs(k).max() < 1e-12                  # planar faces
    x = np.random.default_rng(0).uniform(0, 128, (2000, 3))
    s = g.params(0.0)[0]
    nearest = g.owner[np.linalg.norm(x[:, None] - s[None], axis=2).argmin(1)] + 1
    assert np.array_equal(g.labels(x, 0.0), nearest)


def test_slab_filter_matches_all_copies():
    g = G.make_bed(42)
    lab = g.label_grid(2.0, 8.0)
    cz, cy, cx = g.grid(8.0)
    P = np.stack(np.meshgrid(cz, cy, cx, indexing="ij"), -1).reshape(-1, 3)
    assert np.array_equal(lab.ravel(), g.labels(P, 2.0))


def test_mesh_inside_test_and_state_roundtrip(tmp_path):
    g = G.make_bed(5, box=128.0, counts=(2, 2, 2))
    sn = G.snapshot(g, 0.5, edge=2.0)
    assert sn.info["truncated"] == 0 and sn.info["unliftable"] == 0
    V, T, tf, _, _ = G.merged_mesh(sn)
    lab_m, _, _, info = rasterize(V, T, tf, sn.pairs, g.lo, g.hi, 1.0)
    lab_f = g.label_grid(0.5, 1.0)
    assert (lab_m != lab_f).mean() < 2e-4
    vm = np.bincount(lab_m.ravel().astype(int), minlength=g.n_grains + 1)[1:]
    vf = np.bincount(lab_f.ravel().astype(int), minlength=g.n_grains + 1)[1:]
    assert np.abs(vm / vf - 1).max() < 2e-3
    st = G.to_state(g, sn, name="t", index=0, fine_spacing=2.0)
    save_state(st, tmp_path / st.state_id)
    st2 = load_state(tmp_path / st.state_id)
    assert np.allclose(st2.faces.area, st.faces.area)
    g2 = G.GBPD.from_state(st2)
    x = np.random.default_rng(1).uniform(0, 128, (500, 3))
    assert np.array_equal(g2.labels(x, 0.5), g.labels(x, 0.5))
    assert len(st.junctions.tl_grains) > 0 and len(st.junctions.qp_grains) > 0


def test_quad_point_velocity_is_consistent():
    g = G.make_bed(5, box=128.0, counts=(2, 2, 2))
    sn = G.snapshot(g, 0.5, edge=2.0)
    qp = G.quad_points(g, sn)
    dt = 1e-4
    sn2 = G.snapshot(g, 0.5 + dt, edge=2.0)
    qp2 = G.quad_points(g, sn2)
    for gr, x, u in zip(qp["qp_grains"], qp["qp_position"], qp["qp_velocity"]):
        same = [k for k, g2 in enumerate(qp2["qp_grains"]) if np.array_equal(g2, gr)]
        d = [np.linalg.norm(qp2["qp_position"][k] - (x + u * dt)) for k in same]
        assert min(d) < 1e-6


def test_copy_filter_matches_full_copy_set():
    """The copies kept by make_bed (seed within copy_margin steps of the box at 11 sample
    times) label the box as all 27 shifts do, at random points and times between samples."""
    g = G.make_bed(42)
    gf = g.full()
    assert gf.n > g.n
    rng = np.random.default_rng(5)
    for t in (0.07, 1.23, 2.77, 3.61, 4.93):
        x = rng.uniform(g.lo, g.hi, (20000, 3))
        assert np.array_equal(g.labels(x, t), gf.labels(x, t))
