"""Tests for ggm.motion.register (R4 registration arms and the residual-rigid-motion check)."""
import numpy as np
from scipy.spatial.transform import Rotation

from ggm.motion import register as G
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3


def test_rigid_algebra_matches_vexp_convention():
    c = np.array([0.05, 0.06, 0.07])
    T = G.Rigid.from_motion((2.0, -1.0, 0.5), (0.003, -0.002, 0.001), c)
    x = np.random.default_rng(0).uniform(0, 0.1, (5, 3))
    r = Rotation.from_rotvec(np.radians([2.0, -1.0, 0.5])).as_matrix()
    assert np.allclose(T.apply(x), (x - c) @ r.T + c + [0.003, -0.002, 0.001])
    assert np.allclose(T.inverse().apply(T.apply(x)), x)
    S = G.small_motion([0.01, 0, 0], [0.001, 0, 0], c)
    assert np.allclose(T.compose(S).apply(x), T.apply(S.apply(x)))
    e = G.compare(T, T, c, x)
    assert e["rot_err_deg"] < 1e-9 and e["centre_err"] < 1e-12


_SEEDS = np.random.default_rng(5).uniform(0, 0.128, (40, 3))


def _spheres(p):
    """Voronoi cells of 40 random seeds in a 128 um box (labels 1-40)."""
    d = ((p[:, None, :] - _SEEDS[None]) ** 2).sum(-1)
    return (d.argmin(1) + 1).astype(np.int32)


class _Src(VirtualExperiment):
    def source(self, state):
        return _spheres


class _St:
    class grains:
        grain_id = np.zeros(0)
        quat = np.zeros((0, 4))
    state_id = "t"
    time = 0.0


def _measure(**kw):
    v = VirtualExperiment.covering((0, 0, 0), (0.128,) * 3, 0.004, **kw)
    e = _Src(**{k: getattr(v, k) for k in v.__dataclass_fields__})
    return e.run(_St)


def test_r0_finds_whole_voxel_shift():
    a = _measure()
    b = _measure(rigid_shift=(0.008, -0.004, 0.012))
    T, info = G.register_r0(a.labels, b.labels, a.spacing, max_shift=4)
    assert info["shift_vox"] == (2, -1, 3)
    assert np.allclose(T.b, [0.008, -0.004, 0.012])


def test_continuous_criterion_recovers_subvoxel_rigid_motion():
    c = np.array([0.064, 0.064, 0.064])
    a = _measure(rigid_shift=(0.0011, 0.0007, 0.0003))
    rv, t = (1.5, -0.4, 0.3), (0.0051, -0.0062, 0.0037)
    b = _measure(rigid_shift=tuple(np.add((0.0011, 0.0007, 0.0003), t)), rigid_rotvec_deg=rv,
                 rigid_center=tuple(c))
    T_true = G.Rigid.from_motion(rv, np.add((0.0011, 0.0007, 0.0003), t), c).compose(
        G.Rigid(np.eye(3), np.array([0.0011, 0.0007, 0.0003])).inverse())
    T0, _ = G.register_r0(a.labels, b.labels, a.spacing, max_shift=4)
    P = G.EdgeProblem.build(a.labels, b.labels, a.spacing, a.origin, T0)
    T1, _ = G.register_continuous(P, T0, "trans")
    T2, _ = G.register_continuous(P, T1, "all")
    e = G.compare(T2, T_true, P.centre)
    assert e["centre_err"] < 0.5 * UM
    assert e["rot_err_deg"] < 0.5          # noise-limited: 32^3 voxels, lever arm 38 um
    assert G.compare(T0, T_true, P.centre)["centre_err"] > e["centre_err"]


def test_cylinder_fit_and_transform():
    rng = np.random.default_rng(1)
    a = np.array([1.0, 0.02, -0.01])
    a /= np.linalg.norm(a)
    p0 = np.array([0.05, 0.003, -0.002])
    u = np.cross(a, [0, 1.0, 0]); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    s = rng.uniform(-0.05, 0.05, 2000)
    th = rng.uniform(0, 2 * np.pi, 2000)
    pts = p0 + s[:, None] * a + 0.1 * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    f = G.fit_cylinder(pts)
    assert abs(f.radius - 0.1) < 1e-9
    assert np.linalg.norm(np.cross(f.axis, a)) < 1e-9
    g = G.CylinderFit(np.array([0.05, 0.0, 0.0]), np.array([1.0, 0, 0]), 0.1, 0.0)
    T = G.cylinder_transform(f, g, 0.0, 0.0)
    q = T.apply(f.point + 0.02 * f.axis)
    assert np.allclose(q, [0.07, 0, 0], atol=1e-12)


def _plane_field(n_faces=400, seed=0, rigid=None):
    """Patches with isotropic normals and zero-mean random displacements; `rigid` = (db, dw)
    adds the displacement of a rigid motion n . (db + dw x y)."""
    rng = np.random.default_rng(seed)
    y = rng.uniform(-0.1, 0.1, (n_faces * 5, 3))
    n = rng.normal(size=(n_faces * 5, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    face = np.repeat(np.arange(n_faces), 5)
    d = np.repeat(rng.normal(0, 0.004, n_faces), 5)
    if rigid is not None:
        db, dw = rigid
        d = d + (n * (np.asarray(db) + np.cross(dw, y))).sum(1)
    return G.PatchField(y, n, np.ones(len(y)), face, d, np.zeros((n_faces, 2), int))


def test_rigid_fit_recovers_rigid_part_and_check_sizes():
    F = _plane_field(rigid=([0.002, -0.001, 0.0005], [0.0, 0.0, 0.01]))
    r = G.rigid_fit(F, np.zeros(3))
    assert np.allclose(r["theta"][:3], [0.002, -0.001, 0.0005], atol=5e-4)
    assert abs(r["theta"][5] - 0.01) < 3e-3
    z = G.rigid_fit(_plane_field(seed=3), np.zeros(3), n_boot=300)
    big = G.rigid_fit(_plane_field(seed=3, rigid=([0.003, 0, 0], [0, 0, 0])), np.zeros(3),
                      n_boot=300)
    assert z["chi2"] < 25 and big["chi2"] > 25
    a = G.rigid_fit(F, np.zeros(3), axis=[0, 0, 1.0])
    assert a["theta"].shape == (2,)


def test_lattice_rotation_recovers_sample_rotation():
    rng = np.random.default_rng(2)
    GA = Rotation.random(40, random_state=3).as_matrix()
    R = Rotation.from_rotvec(np.radians([2.0, 0.3, -0.2])).as_matrix()
    GB = G.moved_orientations(GA, R, 0.05, rng)
    Rm, info = G.lattice_rotation(GA, GB, np.eye(3))
    err = np.degrees(Rotation.from_matrix(Rm @ R.T).magnitude())
    assert err < 0.05
    assert info["n_grains"] == 40
