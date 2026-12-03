"""T3b memory refactor (D-20261130-N147): per-grain gradients on padded bounding boxes give the
same bits as the full-volume gradients they replace, in every consumer (D1 areas, the smooth
arm's pair boxes, M1 voxel faces)."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from ggm.motion import direct_d1 as D1
from ggm.motion.m1 import measure as M
from ggm.motion.vexp import MeasuredVolume


def _old_grain_gradients(lab, sp, sigma_vox):
    """The pre-T3b code (e2a86c9): one full-volume gradient per grain."""
    sig = np.broadcast_to(np.asarray(sigma_vox, float), (3,))
    out = {}
    for g in np.unique(lab[lab > 0]).tolist():
        phi = gaussian_filter((lab == g).astype(np.float32), sig, mode="nearest", truncate=3.0)
        out[g] = np.stack(np.gradient(phi, *sp)).astype(np.float32)
    return out, sig


def _volume(seed=3, shape=(30, 34, 38), n=40, exterior=True):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (n, 3)) * shape
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    p = np.stack([zz, yy, xx], -1).reshape(-1, 3)
    d = ((p[:, None, :] - pts[None]) ** 2).sum(-1)
    lab = (d.argmin(1) + 1).reshape(shape).astype(np.int32)
    if exterior:                       # a cylinder exterior (label 0), as in T3a
        c = np.array(shape[1:]) / 2
        r = np.sqrt((yy - c[0]) ** 2 + (xx - c[1]) ** 2)
        lab[r > 0.45 * min(shape[1:])] = 0
        lab[:2] = 0
    lab[lab == 7] = 0                  # an interior hole too
    return MeasuredVolume(labels=lab, spacing=np.array([0.004] * 3),
                          origin=np.zeros(3), conf=None, quat=None, meta={})


def _same_dict(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k], k


@pytest.mark.parametrize("exterior", [True, False])
def test_box_gradients_match_full_volume_bits(exterior):
    vol = _volume(exterior=exterior)
    lab, sp = vol.labels, vol.spacing
    new, _ = D1._grain_gradients(lab, sp, D1.SIGMA_NORMAL)
    old, _ = _old_grain_gradients(lab, sp, D1.SIGMA_NORMAL)
    assert new.keys() == old.keys()
    for g in old:
        full = new[g][(slice(None),) + (slice(None),) * 3]
        assert full.dtype == old[g].dtype
        assert np.array_equal(full, old[g])
        # the box drops only exact zeros
        lo, n = new[g].lo, np.array(new[g].data.shape[1:])
        m = np.ones(lab.shape, bool)
        m[lo[0]:lo[0] + n[0], lo[1]:lo[1] + n[1], lo[2]:lo[2] + n[2]] = False
        assert not np.any(old[g][:, m])


def test_box_gradient_index_arrays_and_partial_slices():
    vol = _volume()
    new, _ = D1._grain_gradients(vol.labels, vol.spacing, 1.0)
    old, _ = _old_grain_gradients(vol.labels, vol.spacing, 1.0)
    g = sorted(old)[3]
    p = np.argwhere(vol.labels == g)
    assert np.array_equal(new[g][:, p[:, 0], p[:, 1], p[:, 2]],
                          old[g][:, p[:, 0], p[:, 1], p[:, 2]])
    sl = (slice(None), slice(2, 20), slice(0, 34), slice(5, 6))
    assert np.array_equal(new[g][sl], old[g][sl])
    with pytest.raises(IndexError):
        new[g][:, np.array([0]), np.array([0]), np.array([0])] if new[g].lo.min() > 0 \
            else new[g][:, np.array([10 ** 6]), np.array([0]), np.array([0])]


@pytest.mark.parametrize("exterior", [True, False])
def test_consumers_bit_identical(monkeypatch, exterior):
    vol = _volume(seed=5, exterior=exterior)
    vol_b = _volume(seed=5, exterior=exterior)
    vol_b.labels = np.roll(vol.labels, 1, axis=2)
    arms = ("l1local", "smooth")
    base = int(vol.labels.max()) + 1
    new_a = D1.volume_areas(vol, arms, base=base, sigma_tv=1.0)
    new_vf = M.voxel_faces(vol, base)
    new_d1 = D1.d1_direct(vol, vol_b, arms=("l1local",))["l1local"]
    monkeypatch.setattr(D1, "_grain_gradients", _old_grain_gradients)
    monkeypatch.setattr(M, "_grain_gradients", _old_grain_gradients)
    old_a = D1.volume_areas(vol, arms, base=base, sigma_tv=1.0)
    old_vf = M.voxel_faces(vol, base)
    old_d1 = D1.d1_direct(vol, vol_b, arms=("l1local",))["l1local"]
    for arm in arms:
        _same_dict(new_a.area[arm], old_a.area[arm])
    for x, y in zip(new_vf, old_vf):
        assert np.array_equal(x, y)
    assert np.array_equal(new_d1.face_pair, old_d1.face_pair)
    assert np.array_equal(new_d1.face_displacement, old_d1.face_displacement, equal_nan=True)


def _split_mesh(seed=2, n=9, faces=4):
    from ggm.motion import recon_r1 as R1
    from ggm.motion import recon_r2 as Q
    rng = np.random.default_rng(seed)
    V, T, F, P = [], [], [], []
    off = 0
    for f in range(faces):
        u, v = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        p = np.stack([0.001 * f + 0.0002 * rng.normal(size=u.shape), u * 0.002, v * 0.002],
                     -1).reshape(-1, 3) + rng.normal(0, 2e-4, (n * n, 3))
        idx = np.arange(n * n).reshape(n, n) + off
        t = np.concatenate([np.stack([idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:]], -1)
                            .reshape(-1, 3),
                            np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1)
                            .reshape(-1, 3)])
        V.append(p); T.append(t); F.append(np.full(n * n, f))
        P.append(np.tile([f + 1, f + 2], (len(t), 1)))
        off += n * n
    S = R1.SurfMesh(vertices=np.concatenate(V), triangles=np.concatenate(T),
                    pair=np.concatenate(P), h=0.004, stats={})
    fov = np.concatenate(F)
    return Q.SplitMesh(S, fov, rng.uniform(size=len(fov)) < 0.2, np.arange(len(fov)))


@pytest.mark.parametrize("s", [0.002, 0.004, 0.0])
def test_face_gauss_operator_matches_global_matrix_bits(s):
    from ggm.motion import recon_r2 as Q
    P = _split_mesh()
    X = P.mesh.vertices
    for cache in (False, True):
        op = Q.FaceGaussOperator(P, s, cache=cache)
        a, b = op @ X, Q.gauss_operator(P, s) @ X
        assert np.array_equal(a, b)
        assert np.array_equal(op @ a, Q.gauss_operator(P, s) @ b)     # second pass (cache)
