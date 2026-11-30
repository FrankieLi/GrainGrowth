import numpy as np

from ggm.motion import meshgeom as mg


def test_subdivide_conforms_and_keeps_orientation():
    v, f = mg.icosahedron()
    V, F = mg.subdivide(v, f, 5)
    assert len(V) == 10 * 25 + 2 and len(F) == 20 * 25
    assert not mg.boundary_vertices(F, len(V)).any()          # closed, conforming
    assert len(V) - len(F) * 3 // 2 + len(F) == 2             # Euler characteristic
    assert mg.mesh_volume(V, F) > 0                           # icosahedron faces outward
    assert np.isclose(mg.mesh_area(V, F), mg.mesh_area(v, f))


def test_geodesic_sphere_cotan_is_exact():
    R = 0.04
    V, F = mg.geodesic_sphere(R, 2e-3)
    F = mg.orient(V, F, lambda p: p / np.linalg.norm(p, axis=1, keepdims=True))
    assert mg.mesh_volume(V, F) > 0
    k, a = mg.discrete_kappa(V, F, V / R)
    assert np.allclose(k, -2 / R, rtol=1e-8)
    assert abs(a.sum() / mg.mesh_area(V, F) - 1) < 1e-12      # mixed areas tile the mesh
    assert mg.edge_lengths(V, F).mean() <= 2e-3


def test_flat_mesh_has_zero_curvature_and_exact_area():
    poly = np.array([[0, 0, 0], [0, 1, 0], [0, 1.5, 1], [0, 0.2, 1.2]], float)
    V, F = mg.polygon_mesh(poly, 0.05)
    shoelace = 0.5 * abs(sum(poly[i, 1] * poly[(i + 1) % 4, 2] - poly[(i + 1) % 4, 1]
                             * poly[i, 2] for i in range(4)))
    assert np.isclose(mg.mesh_area(V, F), shoelace, rtol=1e-12)
    F = mg.orient(V, F, lambda p: np.tile([1.0, 0, 0], (len(p), 1)))
    k, _ = mg.discrete_kappa(V, F, np.tile([1.0, 0, 0], (len(V), 1)))
    inner = ~mg.boundary_vertices(F, len(V))
    assert np.abs(k[inner]).max() < 1e-9


def test_grid_triangles_periodic_torus_is_closed_valence_6():
    F = mg.grid_triangles(12, 8, periodic_u=True, periodic_v=True)
    assert len(F) == 2 * 12 * 8
    assert not mg.boundary_vertices(F, 96).any()
    val = np.bincount(F.ravel(), minlength=96)
    assert np.all(val == 6)
    Fo = mg.grid_triangles(5, 4)
    assert mg.boundary_vertices(Fo, 20).sum() == 2 * 5 + 2 * 4 - 4


def test_orient_and_vertex_mean():
    V = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]], float)
    F = np.array([[0, 1, 2], [1, 2, 3]])
    Fo = mg.orient(V, F, lambda p: np.tile([-1.0, 0, 0], (len(p), 1)))
    assert np.all(mg.tri_vectors(V, Fo)[:, 0] < 0)
    m = mg.vertex_mean(F, np.array([1.0, 3.0]), np.array([1.0, 1.0]), 4)
    assert np.allclose(m, [1, 2, 2, 3])
