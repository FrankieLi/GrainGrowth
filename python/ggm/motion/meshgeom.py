"""Triangle-mesh geometry for groundtruth meshes (step T0): building, orienting, measuring.

All functions take vertices (V, 3) and triangles (T, 3) as numpy arrays in any consistent
length unit. Orientation follows the groundtruth convention: np.cross(v1 - v0, v2 - v0)
points along the face normal.

Discrete mean curvature: the cotangent Laplace-Beltrami operator applied to the vertex
positions gives Delta x = -(k1 + k2) n_out for a closed surface with outward normal n_out,
so with the face normal n of the groundtruth convention, kappa = (Delta x) . n (a sphere of
grain i, normal pointing out of it, gets -2/R). The vertex area is the mixed Voronoi area of
Meyer et al. (2003); values at boundary vertices of open meshes are not meaningful.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


# ------------------------------------------------------------------ measures
def tri_vectors(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Unnormalised triangle normals np.cross(v1 - v0, v2 - v0) (length = 2 * area)."""
    v = V[F]
    return np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])


def tri_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(tri_vectors(V, F), axis=1)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Unit vertex normals from the mesh alone: area-weighted sum of the incident triangle
    normals, oriented by the triangle winding."""
    nv = tri_vectors(V, F)
    n = np.zeros((len(V), 3))
    for k in range(3):
        np.add.at(n, F[:, k], nv)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=1, keepdims=True)


def tri_centroids(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return V[F].mean(axis=1)


def mesh_area(V: np.ndarray, F: np.ndarray) -> float:
    return float(tri_areas(V, F).sum())


def mesh_volume(V: np.ndarray, F: np.ndarray) -> float:
    """Signed enclosed volume (divergence theorem); positive when triangles face outward."""
    v = V[F]
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


def edge_lengths(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    v = V[F]
    return np.linalg.norm(v[:, [1, 2, 0]] - v, axis=2).ravel()


def boundary_vertices(F: np.ndarray, n_vertices: int) -> np.ndarray:
    """Boolean mask of vertices on an edge used by exactly one triangle."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    mask = np.zeros(n_vertices, bool)
    mask[u[c == 1].ravel()] = True
    return mask


def orient(V: np.ndarray, F: np.ndarray,
           normal_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Reorder each triangle so its right-hand normal agrees with normal_fn(centroid)."""
    flip = np.einsum("ij,ij->i", tri_vectors(V, F), normal_fn(tri_centroids(V, F))) < 0
    F = F.copy()
    F[flip] = F[flip][:, ::-1]
    return F


def vertex_mean(F: np.ndarray, values: np.ndarray, weights: np.ndarray,
                n_vertices: int) -> np.ndarray:
    """Weighted mean over each vertex's incident triangles of a per-triangle value."""
    num = np.zeros(n_vertices)
    den = np.zeros(n_vertices)
    for k in range(3):
        np.add.at(num, F[:, k], values * weights)
        np.add.at(den, F[:, k], weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


# ------------------------------------------------------------------ curvature
def cotan_laplacian(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Delta x at every vertex (cotangent Laplace-Beltrami of the position) and the mixed
    Voronoi vertex area. Returns (lap (V, 3), area (V,))."""
    n = len(V)
    p = V[F]                                   # (T, 3 corners, 3)
    lap = np.zeros((n, 3))
    area = np.zeros(n)
    two_a = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    cots = np.empty((len(F), 3))
    for k in range(3):                         # corner k, opposite edge (k+1, k+2)
        a, b = p[:, (k + 1) % 3] - p[:, k], p[:, (k + 2) % 3] - p[:, k]
        cots[:, k] = np.einsum("ij,ij->i", a, b) / two_a
    for k in range(3):
        i, j = F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        w = 0.5 * cots[:, k][:, None] * (p[:, (k + 2) % 3] - p[:, (k + 1) % 3])
        np.add.at(lap, i, w)
        np.add.at(lap, j, -w)
    # mixed area (Meyer et al. 2003)
    tri_a = 0.5 * two_a
    obtuse = cots < 0                          # angle at corner k > 90 degrees
    any_obt = obtuse.any(axis=1)
    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        e1 = ((p[:, k1] - p[:, k]) ** 2).sum(1)   # |P Q|^2, Q = corner k1
        e2 = ((p[:, k2] - p[:, k]) ** 2).sum(1)   # |P R|^2, R = corner k2
        vor = (e2 * cots[:, k1] + e1 * cots[:, k2]) / 8.0
        a_k = np.where(any_obt, np.where(obtuse[:, k], tri_a / 2, tri_a / 4), vor)
        np.add.at(area, F[:, k], a_k)
    return lap / area[:, None], area


def discrete_kappa(V: np.ndarray, F: np.ndarray,
                   normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cotangent mean curvature kappa = (Delta x) . n at every vertex for given unit normals
    (V, 3) (the face normal of the groundtruth convention), and the mixed vertex area."""
    lap, area = cotan_laplacian(V, F)
    return np.einsum("ij,ij->i", lap, normals), area


# ------------------------------------------------------------------ construction
def subdivide(V: np.ndarray, F: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Split every triangle into n^2 congruent ones (barycentric grid), keeping orientation.
    Points on shared edges are built once from the canonical edge, so the result conforms
    exactly where the input does."""
    if n <= 1:
        return V.copy(), F.copy()
    nv, nt = len(V), len(F)
    e_all = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e_sorted = np.sort(e_all, axis=1)
    edges, e_inv = np.unique(e_sorted, axis=0, return_inverse=True)
    e_inv = e_inv.reshape(3, nt).T            # edge id of (ab, bc, ca) per triangle
    ne = len(edges)
    t = np.arange(1, n)[:, None] / n
    ev = (V[edges[:, 0]][None] + (V[edges[:, 1]] - V[edges[:, 0]])[None] * t[..., None])
    ev = ev.transpose(1, 0, 2).reshape(-1, 3)  # edge e, step s -> row e * (n-1) + s - 1
    n_int = (n - 1) * (n - 2) // 2
    loc = [(i, j) for j in range(n + 1) for i in range(n + 1 - j)]
    lid = {ij: q for q, ij in enumerate(loc)}
    gidx = np.empty((nt, len(loc)), np.int64)
    a, b, c = F[:, 0], F[:, 1], F[:, 2]
    int_pts = []
    q_int = 0
    for q, (i, j) in enumerate(loc):
        k = n - i - j                          # barycentric weights (k, i, j) on (a, b, c)
        if i == 0 and j == 0:
            gidx[:, q] = a
        elif k == 0 and j == 0:
            gidx[:, q] = b
        elif k == 0 and i == 0:
            gidx[:, q] = c
        elif j == 0 or k == 0 or i == 0:
            if j == 0:      # edge a-b, i steps from a
                col, u, w, s = 0, a, b, i
            elif k == 0:    # edge b-c, j steps from b
                col, u, w, s = 1, b, c, j
            else:           # edge c-a, k steps from c
                col, u, w, s = 2, c, a, k
            eid = e_inv[:, col]
            step = np.where(u < w, s, n - s)  # steps from the smaller vertex id
            gidx[:, q] = nv + eid * (n - 1) + step - 1
        else:
            gidx[:, q] = nv + ne * (n - 1) + np.arange(nt) * n_int + q_int
            int_pts.append((k * V[a] + i * V[b] + j * V[c]) / n)
            q_int += 1
    if int_pts:
        ip = np.stack(int_pts, axis=1).reshape(-1, 3)
    else:
        ip = np.zeros((0, 3))
    verts = np.concatenate([V, ev, ip])
    tris = []
    for j in range(n):
        for i in range(n - j):
            tris.append((lid[(i, j)], lid[(i + 1, j)], lid[(i, j + 1)]))
            if i + j < n - 1:
                tris.append((lid[(i + 1, j)], lid[(i + 1, j + 1)], lid[(i, j + 1)]))
    tl = np.array(tris)
    out = gidx[:, tl].reshape(-1, 3)
    return verts, out


def icosahedron() -> tuple[np.ndarray, np.ndarray]:
    """Unit icosahedron (circumradius 1)."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]],
                 float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9],
                  [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2],
                  [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10],
                  [8, 6, 7], [9, 8, 1]])
    return v / np.linalg.norm(v, axis=1, keepdims=True), f


def geodesic_sphere(radius: float, edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Frequency-n geodesic sphere (icosahedron faces split n^2 times, projected) centred at
    the origin, with n chosen so the mean edge is at most `edge`. Not oriented."""
    v, f = icosahedron()
    a0 = np.linalg.norm(v[f[0, 1]] - v[f[0, 0]]) * radius
    n = max(1, int(np.ceil(a0 / edge / 0.87)))   # projection stretches edges: mean ~ a0 / (0.87 n)
    V, F = subdivide(v, f, n)
    V = V / np.linalg.norm(V, axis=1, keepdims=True) * radius
    return V, F


def grid_triangles(nu: int, nv: int, periodic_u: bool = False,
                   periodic_v: bool = False) -> np.ndarray:
    """Triangles over an nu x nv vertex grid (vertex (a, b) has index a * nv + b), two per
    cell, optionally wrapping either direction. Not oriented.

    All diagonals run the same way, so every interior vertex has valence 6 and the mesh is a
    smooth image of a regular lattice, where the cotangent curvature converges; alternating
    diagonals (valence 4 and 8) leave an O(1) error on curved graphs (D-20261130-N28)."""
    cu = nu if periodic_u else nu - 1
    cv = nv if periodic_v else nv - 1
    a, b = np.meshgrid(np.arange(cu), np.arange(cv), indexing="ij")
    a, b = a.ravel(), b.ravel()
    a1, b1 = (a + 1) % nu, (b + 1) % nv
    p00, p10, p01, p11 = a * nv + b, a1 * nv + b, a * nv + b1, a1 * nv + b1
    return np.concatenate([np.stack([p00, p10, p11], 1), np.stack([p00, p11, p01], 1)])


def polygon_mesh(poly: np.ndarray, edge: float) -> tuple[np.ndarray, np.ndarray]:
    """Planar convex polygon (K, 3), vertices in boundary order: Delaunay triangulation of a
    triangular lattice of spacing `edge` inside it plus points every `edge` along its sides,
    so the mesh covers the polygon exactly. Not oriented."""
    from scipy.spatial import Delaunay
    c = poly.mean(axis=0)
    nrm = np.cross(poly[1] - poly[0], poly[2] - poly[0])
    nrm /= np.linalg.norm(nrm)
    e1 = (poly[0] - c) / np.linalg.norm(poly[0] - c)
    e2 = np.cross(nrm, e1)
    P = np.stack([(poly - c) @ e1, (poly - c) @ e2], 1)      # 2D, counter-clockwise or not
    k = len(P)
    side = [P]
    for q in range(k):
        a, b = P[q], P[(q + 1) % k]
        m = int(np.ceil(np.linalg.norm(b - a) / edge))
        t = np.arange(1, m)[:, None] / m
        side.append(a + t * (b - a))
    lo, hi = P.min(0), P.max(0)
    dy = edge * np.sqrt(3) / 2
    gy, gx = np.meshgrid(np.arange(lo[1], hi[1] + dy, dy), np.arange(lo[0], hi[0] + edge, edge),
                         indexing="ij")
    gx = gx + (np.arange(len(gy))[:, None] % 2) * edge / 2   # offset odd rows: triangular
    G = np.stack([gx.ravel(), gy.ravel()], 1)

    def cross2(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    sgn = np.sign(cross2(P[1] - P[0], P[2] - P[0]))
    inner = np.ones(len(G), bool)
    for q in range(k):                     # keep lattice points at least edge/3 inside
        a, b = P[q], P[(q + 1) % k]
        inner &= sgn * cross2(b - a, G - a) / np.linalg.norm(b - a) > edge / 3
    pts2 = np.concatenate(side + [G[inner]])
    tri = Delaunay(pts2)
    F = tri.simplices.astype(np.int64)
    V = c + pts2[:, :1] * e1 + pts2[:, 1:] * e2
    keep = tri_areas(V, F) > 1e-6 * edge ** 2
    return V, F[keep]
