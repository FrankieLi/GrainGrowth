"""Fine-label voxelization of a boundary network (scanline, seed-plane regions, tie rule)."""
import numpy as np

from ggm.motion.fronttrack import geometries as G, rasterize
from ggm.motion.fronttrack.geometries import _grid_tris, _orient

UM = 1e-3


def _plane_mesh(axis, pos, n=17, size=8.0):
    """Planar two-grain mesh normal to `axis` at `pos`, vertices every size / (n - 1)."""
    g = np.linspace(0, size, n)
    a, b = np.meshgrid(g, g, indexing="ij")
    X = np.zeros((n * n, 3))
    others = [k for k in range(3) if k != axis]
    X[:, others[0]], X[:, others[1]], X[:, axis] = a.ravel(), b.ravel(), pos
    toward = np.zeros((2 * (n - 1) ** 2, 3))
    toward[:, axis] = 1.0
    return X, _orient(X, _grid_tris(n, n), toward)


def test_plane_with_vertices_on_voxel_centre_lines():
    # mesh vertices and edges lie exactly on the rays: every ray must count the plane once
    for axis in range(3):
        X, tris = _plane_mesh(axis, 3.2)
        lab, sp, org, info = rasterize(X, tris, np.zeros(len(tris), int), [[1, 2]],
                                       np.zeros(3), np.full(3, 8.0), 1.0)
        assert lab.shape == (8, 8, 8) and org.tolist() == [0.5] * 3
        expect = np.where(np.arange(8) < 3, 1, 2)
        shape = [1, 1, 1]
        shape[axis] = 8
        assert np.array_equal(lab, np.broadcast_to(expect.reshape(shape), lab.shape))
        assert info["chain_breaks"] == 0 and info.get("region_conflicts", 0) == 0


def test_sphere_labels_match_the_mesh_volume():
    net = G.sphere(radius=60 * UM, level=4)
    lab, sp, org, info = rasterize(net.X, net.tris, net.tri_face, net.pairs, net.lo, net.hi,
                                   2 * UM)
    assert set(np.unique(lab)) == {1, 2}            # no voxel left unlabelled
    assert info["uncrossed_columns"] > 0            # rays missing the sphere took the matrix
    v = (lab == 1).sum() * sp.prod()
    assert abs(v / net.closed_volume(net.X, 1) - 1) < 2e-3
    # exact inside test at the voxel centres, away from the faceting error of the mesh
    z, y, x = np.meshgrid(*(org[k] + sp[k] * np.arange(lab.shape[k]) for k in range(3)),
                          indexing="ij")
    r = np.sqrt((z - 0.128) ** 2 + (y - 0.128) ** 2 + (x - 0.128) ** 2)
    assert (lab[r < 59.8 * UM] == 1).all() and (lab[r > 60.01 * UM] == 2).all()


def test_tricrystal_rays_that_cross_nothing_get_the_right_grain():
    net = G.tricrystal(edge=8 * UM)
    lab, sp, org, info = rasterize(net.X, net.tris, net.tri_face, net.pairs, net.lo, net.hi,
                                   4 * UM)
    assert info["chain_breaks"] == 0 and info["region_conflicts"] == 0
    assert (lab[:, :15, :] == 3).all()              # below the arms: no x-ray crosses a face
    assert (lab[:, 40:, :20] == 1).all() and (lab[:, 40:, 44:] == 2).all()
    vol = np.bincount(lab.ravel())[1:] * sp.prod()
    v0 = np.array([net.volume0[g] for g in (1, 2, 3)])
    assert np.abs(vol / v0 - 1).max() < 5e-3


def test_power_diagram_labels_are_exact():
    net = G.voronoi(edge=10 * UM)
    lab, sp, org, info = rasterize(net.X, net.tris, net.tri_face, net.pairs, net.lo, net.hi,
                                   2 * UM)
    idx = np.random.default_rng(1).integers(0, lab.shape, (200000, 3))
    exact = G.voronoi_labels(net, org + sp * idx, 0.0)
    assert (exact != lab[idx[:, 0], idx[:, 1], idx[:, 2]]).mean() < 1e-4
    assert lab.dtype == np.int16 and lab.min() >= 1
