"""The five T1 geometries as Networks (lengths in mm, coordinates (z, y, x)).

1. `sphere`: grain 1 inside matrix 2 (closed surface, no junctions).
2. `cylinder`: grain 1 along z through the box, ends sliding on the z walls.
3. `tricrystal`: grim-reaper travelling wave extruded along z; grains 1 and 2 above, grain 3
   below, one straight triple line, 120 degree dihedral angles.
4. `four_grains`: four grains around one quadruple point at the box centre (a power diagram
   of four seeds on a rotated regular tetrahedron).
5. `voronoi`: power diagram of 8 to 10 seeds clipped to the box, with random face speeds.

Power diagrams give planar faces meshed conformingly: polygon corners are shared, polygon
edges are subdivided once and reused by every face on them, and each polygon is filled by a
2D Delaunay triangulation.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, Delaunay, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from ..analytic import icosphere
from . import laws as L
from .network import Network

UM = 1e-3


def _orient(X, tris, toward):
    """Flip triangles whose normal has a negative component along `toward` (T, 3)."""
    p = X[tris]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    flip = np.einsum("ij,ij->i", n, toward) < 0
    tris = tris.copy()
    tris[flip] = tris[flip][:, ::-1]
    return tris


def _grid_tris(n_a, n_b, wrap_a=False):
    """Triangles of an (n_a, n_b) vertex grid (index a * n_b + b), alternating diagonals."""
    na = n_a if wrap_a else n_a - 1
    a, b = np.meshgrid(np.arange(na), np.arange(n_b - 1), indexing="ij")
    a, b = a.ravel(), b.ravel()
    a1 = (a + 1) % n_a
    v00, v10, v01, v11 = a * n_b + b, a1 * n_b + b, a * n_b + b + 1, a1 * n_b + b + 1
    even = (a + b) % 2 == 0
    t1 = np.where(even[:, None], np.stack([v00, v10, v11], 1), np.stack([v00, v10, v01], 1))
    t2 = np.where(even[:, None], np.stack([v00, v11, v01], 1), np.stack([v10, v11, v01], 1))
    return np.concatenate([t1, t2])


# ------------------------------------------------------------------------ 1. sphere
def sphere(radius=80 * UM, box=256 * UM, level=4, law=None, center=None) -> Network:
    """Grain 1 = sphere, grain 2 = matrix. Default law: curvature flow losing 4 um of radius
    in the first unit of time (M gamma = 2 um * radius)."""
    lo, hi = np.zeros(3), np.full(3, box)
    c = np.full(3, box / 2) if center is None else np.asarray(center, float)
    v, f = icosphere(level)
    X = c + radius * v[:, ::-1]
    tris = _orient(X, f, X[f].mean(1) - c)
    law = law or L.curvature(1.0, 2 * UM * radius)
    net = Network(X, tris, np.zeros(len(tris), int), [[1, 2]], lo, hi, [law], name="sphere")
    v1 = net.closed_volume(net.X, 1)
    net.volume0 = {1: v1, 2: box ** 3 - v1}
    net.meta = dict(geometry="sphere", center=c.tolist(), radius0=radius, box=box,
                    M_gamma=law.M * law.gamma,
                    mesh_edge_mm=float(_mean_edge(net)))
    return net


# ------------------------------------------------------------------------ 2. cylinder
def cylinder(radius=60 * UM, box=256 * UM, edge=3 * UM, law=None, depth=None) -> Network:
    """Grain 1 = cylinder along z through the whole box, grain 2 = matrix. Default law:
    curvature flow plus a constant driving force that makes the cylinder grow. `depth` is
    the box size along z (default `box`); a thin slab gives the same solution cheaply."""
    depth = box if depth is None else depth
    lo, hi = np.zeros(3), np.array([depth, box, box])
    nth = int(round(2 * np.pi * radius / edge))
    nz = int(round(depth / edge)) + 1
    th = 2 * np.pi * np.arange(nth) / nth
    z = np.linspace(0.0, depth, nz)
    z[-1] = depth
    T, Z = np.meshgrid(th, z, indexing="ij")
    X = np.stack([Z.ravel(), box / 2 + radius * np.sin(T.ravel()),
                  box / 2 + radius * np.cos(T.ravel())], 1)
    tris = _grid_tris(nth, nz, wrap_a=True)
    radial = X[tris].mean(1) - np.array([0, box / 2, box / 2])
    radial[:, 0] = 0
    tris = _orient(X, tris, radial)
    law = law or L.curvature(1.0, 1.6e-4, c=(4 + 160 / 60) * UM)
    net = Network(X, tris, np.zeros(len(tris), int), [[1, 2]], lo, hi, [law], name="cylinder")
    v1 = 0.5 * nth * radius ** 2 * np.sin(2 * np.pi / nth) * depth
    net.volume0 = {1: v1, 2: box * box * depth - v1}
    net.meta = dict(geometry="cylinder", axis="z", center_yx=[box / 2, box / 2],
                    radius0=radius, M_gamma=law.M * law.gamma,
                    c=None if callable(law.c) else law.c, box=box, n_theta=nth,
                    mesh_edge_mm=float(_mean_edge(net)))
    return net


def cylinder_time(R, R0, k, c):
    """Exact time at which a cylinder under dR/dt = -k/R + c reaches radius R (k = M gamma)."""
    if c == 0:
        return (R0 ** 2 - R ** 2) / (2 * k)
    return (R - R0) / c + k / c ** 2 * np.log((c * R - k) / (c * R0 - k))


def cylinder_radius(t, R0, k, c):
    """Exact radius at time t (inverse of `cylinder_time`)."""
    from scipy.optimize import brentq
    if c == 0:
        return float(np.sqrt(R0 ** 2 - 2 * k * t))
    if t == 0:
        return float(R0)
    grow = c * R0 > k
    lo, hi = (R0, R0 + 2 * c * t + 1e-12) if grow else (k / c * 1e-9, R0)
    return float(brentq(lambda R: cylinder_time(R, R0, k, c) - t, lo, hi, xtol=1e-15))


# ------------------------------------------------------------------------ 3. tricrystal
def grim_reaper(s, a, w):
    """Height of the travelling-wave arm at distance s from the triple line, arm reaching the
    wall at s = w at a right angle: f(s) = -ln(cos(a (w - s))) / a, f(w) = 0."""
    return -np.log(np.cos(a * (w - s))) / a


def tricrystal(box=256 * UM, edge=5 * UM, speed=4 * UM, y_wall=80 * UM, gamma=1.0,
               gamma_v=None, m_v_ratio=1.0, depth=None, profile_gamma_v=None) -> Network:
    """Grains 1 (x < centre) and 2 (x > centre) above, grain 3 below; all three boundaries
    with the same M gamma, chosen so the exact steady profile climbs at `speed` along +y.

    Arms y = y_wall + f(|x - xc|) with a w = pi / 6 (120 degrees at the triple line, 90 at
    the walls), travelling at V = a M gamma. The straight boundary 1-2 runs from the triple
    line to the top wall and shortens as grain 3 grows.

    Unequal energies (T1v): the arms 1-3 and 2-3 keep `gamma`, the straight boundary 1-2
    gets `gamma_v` (and `m_v_ratio` times the mobility of the arms, which the solution does
    not depend on). The Herring
    balance at the triple line is 2 gamma sin(phi) = gamma_v, phi the slope of the arms
    there, and the travelling wave has a w = phi: the same grim reaper with another opening
    angle, climbing at V = a M gamma. `profile_gamma_v` starts the arms from the steady
    profile of another gamma_v (to watch the junction relax); `depth` is the box size along
    z (default `box`)."""
    depth_ = box if depth is None else depth
    lo, hi = np.zeros(3), np.array([depth_, box, box])
    w, xc = box / 2, box / 2
    if gamma_v is None:
        a = np.pi / (6 * w)
        k = speed / a
        lmax = np.log(np.sqrt(3.0)) / a                   # arc length of one arm
    else:
        phi = np.arcsin(gamma_v / (2 * gamma))
        k = speed / (phi / w)                             # M gamma of the arms
        if profile_gamma_v is not None:
            phi = np.arcsin(profile_gamma_v / (2 * gamma))
        a = phi / w
        lmax = np.log(1 / np.cos(phi) + np.tan(phi)) / a
    ns = int(round(lmax / edge))
    nz = int(round(depth_ / edge)) + 1
    ell = np.linspace(0, lmax, ns + 1)[::-1]              # arc length from the wall; s = 0 first
    phi = 2 * np.arctan(np.tanh(a * ell / 2))
    s = w - phi / a
    s[0], s[-1] = 0.0, w
    f = y_wall + grim_reaper(s, a, w)
    y_tj = f[0]
    ny = int(round((box - y_tj) / edge))
    yv = np.linspace(y_tj, box, ny + 1)
    yv[-1] = box
    z = np.linspace(0, depth_, nz)
    z[-1] = depth_
    # vertex blocks: triple line (nz), left arm (ns * nz), right arm (ns * nz), vertical (ny * nz)
    def block(yy, xx):
        Y, Z = np.meshgrid(yy, z, indexing="ij")
        Xx, _ = np.meshgrid(xx, z, indexing="ij")
        return np.stack([Z.ravel(), Y.ravel(), Xx.ravel()], 1)
    Xtl = block(f[:1], np.array([xc]))
    Xl = block(f[1:], xc - s[1:])
    Xr = block(f[1:], xc + s[1:])
    Xv = block(yv[1:], np.full(ny, xc))
    X = np.concatenate([Xtl, Xl, Xr, Xv])
    o_l, o_r, o_v = nz, nz + ns * nz, nz + 2 * ns * nz

    def strip(n, off):
        t = _grid_tris(n + 1, nz)                          # local ids, row 0 = triple line
        return np.where(t < nz, t, t - nz + off)
    tl, tr, tv = strip(ns, o_l), strip(ns, o_r), strip(ny, o_v)
    tris = np.concatenate([tv, tl, tr])
    tri_face = np.concatenate([np.zeros(len(tv), int), np.ones(len(tl), int),
                               np.full(len(tr), 2)])
    toward = np.zeros((len(tris), 3))
    toward[:len(tv), 2] = 1.0                              # 1 -> 2 is +x
    toward[len(tv):, 1] = -1.0                             # 1 -> 3 and 2 -> 3 point down
    tris = _orient(X, tris, toward)
    law = L.curvature(k / gamma, gamma)
    law_v = law if gamma_v is None else L.curvature(m_v_ratio * k / gamma, gamma_v)
    net = Network(X, tris, tri_face, [[1, 2], [1, 3], [2, 3]], lo, hi, [law_v, law, law],
                  name="tricrystal")
    below = float(((f[1:] + f[:-1]) / 2 * np.diff(s)).sum()) * depth_  # volume under an arm
    net.volume0 = {1: w * box * depth_ - below, 2: w * box * depth_ - below, 3: 2 * below}
    net.meta = dict(geometry="tricrystal", extruded_along="z", x_center=xc, half_width=w,
                    a=a, M_gamma=k, speed=speed, y_wall0=y_wall, y_triple0=float(y_tj),
                    box=box, mesh_edge_mm=float(_mean_edge(net)))
    if gamma_v is not None:
        net.meta.update(gamma=gamma, gamma_v=gamma_v, M_v=law_v.M,
                        phi_deg=float(np.degrees(np.arcsin(gamma_v / (2 * gamma)))))
    return net


# ------------------------------------------------------------------------ power diagrams
def power_labels(points, seeds, weights):
    """Grain id (1-based) of each point in the power diagram of `seeds` with `weights`."""
    points = np.asarray(points, float)
    d = ((points[:, None, :] - seeds[None]) ** 2).sum(-1) - np.asarray(weights)[None]
    return (np.argmin(d, axis=1) + 1).astype(np.int32)


def power_cells(seeds, weights, lo, hi, tol=1e-9):
    """Cells of the power diagram clipped to the box. Returns a list over cells of
    (vertices (n, 3), active (n, K) bool) where constraint k < N is the neighbour seed k and
    constraints N..N+5 are the walls (z lo, y lo, x lo, z hi, y hi, x hi)."""
    seeds = np.asarray(seeds, float)
    n = len(seeds)
    w = np.asarray(weights, float)
    walls_a = np.concatenate([-np.eye(3), np.eye(3)])
    walls_b = np.concatenate([lo, -hi])                    # a x + b <= 0
    cells = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        A = 2 * (seeds[others] - seeds[i])
        b = -((seeds[others] ** 2).sum(1) - (seeds[i] ** 2).sum() - w[others] + w[i])
        A_all = np.concatenate([A, walls_a])
        b_all = np.concatenate([b, walls_b])
        nrm = np.linalg.norm(A_all, axis=1)
        res = linprog([0, 0, 0, -1], A_ub=np.c_[A_all, nrm], b_ub=-b_all,
                      bounds=[(None, None)] * 3 + [(0, None)])
        if not res.success or res.x[3] <= tol:
            raise ValueError(f"power cell {i + 1} is empty")
        hs = HalfspaceIntersection(np.c_[A_all, b_all], res.x[:3])
        v = _merge(hs.intersections, 1e-7)
        resid = np.abs(v @ A_all.T + b_all) / nrm
        act = np.zeros((len(v), n + 6), bool)
        act[:, others + list(range(n, n + 6))] = resid < 1e3 * tol
        for k in range(6):                                  # exact wall coordinates
            on = act[:, n + k]
            v[on, k % 3] = (lo if k < 3 else hi)[k % 3]
        cells.append((v, act))
    return cells


def power_structure(seeds, weights, lo, hi):
    """Combinatorial structure (set of active-constraint sets per cell) and the shortest
    polygon edge; used to check that a time span holds no topology change."""
    cells = power_cells(seeds, weights, lo, hi)
    n = len(seeds)
    keys, shortest = set(), np.inf
    for i, (v, act) in enumerate(cells):
        for row in act:
            keys.add((i,) + tuple(np.flatnonzero(row)))
        for k in range(n + 6):
            poly = np.flatnonzero(act[:, k])
            if len(poly) < 3:
                continue
            for p in range(len(poly)):
                for q in range(p):
                    if (act[poly[p]] & act[poly[q]]).sum() >= 2:      # share an edge
                        shortest = min(shortest, np.linalg.norm(v[poly[p]] - v[poly[q]]))
    return keys, float(shortest)


def power_network(seeds, weights, lo, hi, edge, laws_for, name="power") -> Network:
    """Conforming triangle mesh of the faces of a clipped power diagram.

    `laws_for(pairs)` returns the FaceLaw list once the face list (grain pairs) is known.
    """
    seeds = np.asarray(seeds, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = len(seeds)
    cells = power_cells(seeds, weights, lo, hi)
    verts: list = []
    n_corner = [0]

    def vid(p):
        for q in range(n_corner[0]):                       # polytope corners come first
            if np.abs(verts[q] - p).max() < 1e-7:
                return q
        verts.append(np.array(p))
        n_corner[0] += 1
        return len(verts) - 1
    edge_pts: dict = {}

    def subdivide(a, b):
        key = (min(a, b), max(a, b))
        if key not in edge_pts:
            pa, pb = verts[key[0]], verts[key[1]]
            m = max(1, int(round(np.linalg.norm(pb - pa) / edge)))
            ids = [key[0]]
            for q in range(1, m):
                verts.append(pa + (pb - pa) * (q / m))
                ids.append(len(verts) - 1)
            edge_pts[key] = ids + [key[1]]
        ids = edge_pts[key]
        return ids if a < b else ids[::-1]
    tris, tri_face, pairs, volume0 = [], [], [], {}
    gids = [[vid(p) for p in v] for v, _ in cells]         # all corners before edge points
    for i, (v, act) in enumerate(cells):
        volume0[i + 1] = float(ConvexHull(v).volume)
        gid = gids[i]
        for j in range(i + 1, n):
            poly = np.flatnonzero(act[:, j])
            if len(poly) < 3:
                continue
            nrm = seeds[j] - seeds[i]
            nrm /= np.linalg.norm(nrm)
            e1 = np.cross(nrm, [1.0, 0.0, 0.0] if abs(nrm[0]) < 0.9 else [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nrm, e1)
            cen = v[poly].mean(0)
            uv = np.stack([(v[poly] - cen) @ e1, (v[poly] - cen) @ e2], 1)
            poly = poly[np.argsort(np.arctan2(uv[:, 1], uv[:, 0]))]
            ring, ring_uv = [], []
            for q in range(len(poly)):
                a, b = gid[poly[q]], gid[poly[(q + 1) % len(poly)]]
                ids = subdivide(a, b)[:-1]
                pa = np.array([(verts[a] - cen) @ e1, (verts[a] - cen) @ e2])
                pb = np.array([(verts[b] - cen) @ e1, (verts[b] - cen) @ e2])
                out = np.array([pb[1] - pa[1], -(pb[0] - pa[0])])
                out /= max(np.linalg.norm(out), 1e-300)
                for m, g in enumerate(ids):
                    sfrac = m / len(ids)
                    # a slight outward bulge keeps the boundary strictly convex for Delaunay
                    ring_uv.append(pa + (pb - pa) * sfrac
                                   + out * 1e-3 * edge * np.sin(np.pi * sfrac))
                    ring.append(g)
            ring_uv = np.array(ring_uv)
            inner = _lattice_inside(uv[np.argsort(np.arctan2(uv[:, 1], uv[:, 0]))], edge)
            inner_ids = []
            for p in inner:
                verts.append(cen + p[0] * e1 + p[1] * e2)
                inner_ids.append(len(verts) - 1)
            pts = np.concatenate([ring_uv, inner]) if len(inner) else ring_uv
            ids = np.array(ring + inner_ids)
            if len(pts) == 3:
                simp = np.array([[0, 1, 2]])
            else:
                dl = Delaunay(pts)
                if len(dl.coplanar):
                    raise ValueError("Delaunay dropped boundary points")
                simp = dl.simplices
            p = pts[simp]
            d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
            ar = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            simp = np.where((ar < 0)[:, None], simp[:, ::-1], simp)
            tris.append(ids[simp])
            tri_face.append(np.full(len(simp), len(pairs)))
            pairs.append([i + 1, j + 1])
    X = np.array(verts)
    tris = np.concatenate(tris)
    used = np.unique(tris)                                 # box corners carry no face
    remap = np.full(len(X), -1)
    remap[used] = np.arange(len(used))
    net = Network(X[used], remap[tris], np.concatenate(tri_face), pairs, lo, hi,
                  laws_for(np.array(pairs)), volume0=volume0, name=name)
    net.X = net.smooth(net.X, 0.3, 30)                     # planar faces: stays exact
    return net


def _merge(points, tol):
    """Drop points closer than tol (max norm) to an earlier one."""
    keep = []
    for p in points:
        if not any(np.abs(p - q).max() < tol for q in keep):
            keep.append(p)
    return np.array(keep)


def _lattice_inside(poly_uv, edge):
    """Hexagonal lattice points inside a convex polygon (CCW), at least 0.6 edge from it."""
    lo, hi = poly_uv.min(0), poly_uv.max(0)
    dy = edge * np.sqrt(3) / 2
    ys = np.arange(lo[1], hi[1], dy)
    pts = []
    for r, y in enumerate(ys):
        xs = np.arange(lo[0] + (0.5 * edge if r % 2 else 0.0), hi[0], edge)
        pts.append(np.stack([xs, np.full(len(xs), y)], 1))
    if not pts:
        return np.zeros((0, 2))
    p = np.concatenate(pts)
    a, b = poly_uv, np.roll(poly_uv, -1, axis=0)
    t = b - a
    ln = np.linalg.norm(t, axis=1)
    inward = np.stack([-t[:, 1], t[:, 0]], 1) / ln[:, None]
    d = np.einsum("pkj,kj->pk", p[:, None, :] - a[None], inward)
    return p[(d >= 0.6 * edge).all(1)]


# ------------------------------------------------------------------------ 4. four grains
def four_grains(box=256 * UM, edge=4 * UM, law=None, spin=0.06, strain=0.03,
                drift=(3.5 * UM, -2.0 * UM, 4.0 * UM)) -> Network:
    """Four grains around one quadruple point at the box centre.

    Default law (spatially varying): every face is carried by the field
    w(x) = g(x) (A (x - centre) + b): a rotation, a shear and a drift at the centre, falling
    smoothly to zero on the walls (`laws.bump_field`). The normal speed varies along each
    face, faces bend, the junctions are compatible, and the exact solution is the flow map
    of the initial planes (`net.exact["flow"]`, exact labels via `four_grains_labels`)."""
    lo, hi = np.zeros(3), np.full(3, box)
    c = np.full(3, box / 2)
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3)
    rot = Rotation.from_rotvec([-0.38, 0.75, -0.17]).as_matrix()
    seeds = c + 0.25 * box * tet @ rot.T
    A = spin * np.array([[0, -0.6, 0.3], [0.6, 0, -0.7], [-0.3, 0.7, 0]]) / 0.97 \
        + strain * np.array([[0.2, 0.5, 0], [0.5, -0.6, 0.3], [0, 0.3, 0.4]])
    field, flow = L.bump_field(A, np.asarray(drift, float), c, lo, hi)
    the_law = law or L.advect(field)
    the_law.name = "spatial" if law is None else the_law.name
    net = power_network(seeds, np.zeros(4), lo, hi, edge,
                        lambda pairs: [the_law] * len(pairs), name="four_grains")
    net.meta = dict(geometry="four_grains", seeds=seeds.tolist(), box=box,
                    quad_point0=c.tolist(), field="bump_field", field_A=A.tolist(),
                    field_b=list(drift), field_center=c.tolist(),
                    mesh_edge_mm=float(_mean_edge(net)))
    net.exact = dict(flow=flow, seeds=seeds, weights=np.zeros(4))
    return net


def four_grains_labels(net: Network, points, t):
    """Exact labels at time t for the default law: the initial diagram pulled back by the flow."""
    ex = net.exact
    return power_labels(ex["flow"](points, -t), ex["seeds"], ex["weights"])


# ------------------------------------------------------------------------ 5. Voronoi cluster
def voronoi(n_grains=9, box=256 * UM, edge=4 * UM, v_max=4 * UM, t_end=5.0, seed=0,
            compatible=True, min_edge=12 * UM, max_tries=4000) -> Network:
    """Voronoi cluster of `n_grains` grains in the box with random constant face speeds.

    compatible=True (default): the speeds come from random per-grain rates of the power
    weights, v_ij = (w'_i - w'_j) / (2 |p_i - p_j|), scaled so the fastest face moves at
    `v_max`. Faces then stay planar, junctions are exactly consistent, and the state at time
    t is the power diagram with weights w' t (`voronoi_labels`). Seeds are drawn until the
    diagram has the same structure at 0 and `t_end` with no polygon edge under `min_edge`,
    so no topology change is due inside the run. compatible=False draws independent speeds
    per face; junctions then follow the least-squares velocity and faces bend near them."""
    lo, hi = np.zeros(3), np.full(3, box)
    seeds, rate, attempt, s0, s1 = _voronoi_search(n_grains, box, v_max, t_end, seed, min_edge,
                                                   max_tries)
    d = np.linalg.norm(seeds[:, None] - seeds[None], axis=-1)
    rng = np.random.default_rng([seed, attempt, 1])

    def laws_for(pairs):
        if compatible:
            return [L.constant((rate[i - 1] - rate[j - 1]) / (2 * d[i - 1, j - 1]))
                    for i, j in pairs]
        return [L.constant(c) for c in rng.uniform(-v_max, v_max, len(pairs))]
    net = power_network(seeds, np.zeros(n_grains), lo, hi, edge, laws_for,
                        name="voronoi" if compatible else "voronoi_independent")
    net.meta = dict(geometry="voronoi", n_grains=n_grains, seeds=seeds.tolist(), box=box,
                    weight_rate=rate.tolist() if compatible else None, rng_seed=[seed, attempt],
                    compatible=compatible, shortest_edge_mm=[s0, s1],
                    mesh_edge_mm=float(_mean_edge(net)))
    if compatible:
        net.exact = dict(seeds=seeds, rate=rate)
    return net


def voronoi_curvature(m_gamma=200 * UM * UM, c_max=0.0, speed_seed=5, n_grains=9,
                      box=256 * UM, edge=4 * UM, seed=0) -> Network:
    """The Voronoi cluster of `voronoi` (same seeds) under v = M gamma kappa + c_ij (T1v).

    c_max = 0: equal-energy curvature flow (junction angles, MacPherson-Srolovitz).
    c_max > 0: an independent random constant c_ij in (-c_max, c_max) per face, drawn from
    `speed_seed`. The curvature term makes the junction motion well posed (120 degrees at
    every triple line), so the faces bend instead of folding, and the 25 face speeds are
    not tied to a per-grain law (D-20261130-N37, N41). Nothing guarantees that a draw keeps
    every face alive over a run: `scripts/boundary_motion/t1v/run_t1v.py` lists the draws
    that do, and the default `speed_seed` is one of them at M gamma 100 um^2, c_max 4 um."""
    lo, hi = np.zeros(3), np.full(3, box)
    seeds, _, attempt, s0, _ = _voronoi_search(n_grains, box, 4 * UM, 5.0, seed, 12 * UM, 4000)
    rng = np.random.default_rng([seed, attempt, 2, speed_seed])

    def laws_for(pairs):
        c = rng.uniform(-c_max, c_max, len(pairs)) if c_max > 0 else np.zeros(len(pairs))
        return [L.curvature(1.0, m_gamma, c=float(x)) for x in c]
    name = "voronoi_driven" if c_max > 0 else "voronoi_curvature"
    net = power_network(seeds, np.zeros(n_grains), lo, hi, edge, laws_for, name=name)
    net.meta = dict(geometry=name, n_grains=n_grains, seeds=seeds.tolist(), box=box,
                    M_gamma=m_gamma, c_max=c_max, rng_seed=[seed, attempt, 2, speed_seed],
                    c=[float(l.c) for l in net.laws], mesh_edge_mm=float(_mean_edge(net)))
    return net


@lru_cache(maxsize=8)
def _voronoi_search(n_grains, box, v_max, t_end, seed, min_edge, max_tries):
    lo, hi = np.zeros(3), np.full(3, box)
    for attempt in range(max_tries):
        rng = np.random.default_rng([seed, attempt])
        seeds = rng.uniform(0.12 * box, 0.88 * box, (n_grains, 3))
        rate = rng.normal(size=n_grains)
        d = np.linalg.norm(seeds[:, None] - seeds[None], axis=-1)
        try:
            k0, s0 = power_structure(seeds, np.zeros(n_grains), lo, hi)
            if s0 < min_edge:
                continue
            pairs0 = _face_pairs(seeds, np.zeros(n_grains), lo, hi)
            vij = np.array([(rate[i] - rate[j]) / (2 * d[i, j]) for i, j in pairs0])
            rate *= v_max / np.abs(vij).max()
            k1, s1 = power_structure(seeds, rate * t_end, lo, hi)
        except ValueError:
            continue
        if k0 == k1 and s1 >= min_edge:
            return seeds, rate, attempt, s0, s1
    raise RuntimeError("no Voronoi cluster without a topology change found")


def voronoi_labels(net: Network, points, t):
    ex = net.exact
    return power_labels(points, ex["seeds"], ex["rate"] * t)


def voronoi_volumes(net: Network, t):
    """Exact grain volumes at time t (compatible speeds): volumes of the power cells."""
    ex = net.exact
    cells = power_cells(ex["seeds"], ex["rate"] * t, net.lo, net.hi)
    return np.array([ConvexHull(v).volume for v, _ in cells])


def _face_pairs(seeds, weights, lo, hi):
    cells = power_cells(seeds, weights, lo, hi)
    n = len(seeds)
    return [(i, j) for i, (v, act) in enumerate(cells) for j in range(i + 1, n)
            if act[:, j].sum() >= 3]


def _mean_edge(net: Network) -> float:
    e = net.X[net.edges[:, 0]] - net.X[net.edges[:, 1]]
    return float(np.linalg.norm(e, axis=1).mean())
