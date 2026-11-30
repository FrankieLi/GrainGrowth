"""Triangulated boundary network with fixed connectivity (step T1, D-20261130-N9).

Vertices (z, y, x) in mm, triangles tagged by face (grain pair (i, j), i < j). Triangle
orientation: cross(v1 - v0, v2 - v0) points from grain i into grain j. The network lives
in an axis-aligned box; vertices on a box wall slide in it. The connectivity never changes,
so no topology change can happen: a triple line stays the same chain of edges for the whole
run.

Vertex kinds, derived once from the connectivity:
- plain: one face, not on a wall. Moves along its normal.
- special: on a triple line (3 grains), at a quadruple point (4 grains) or on a wall. Its
  velocity solves a small weighted least-squares problem over all its faces (see `velocity`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .laws import FaceLaw

WALL_TOL = 1e-9          # mm


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cross product (faster than np.cross for (n, 3) arrays)."""
    out = np.empty_like(a)
    out[:, 0] = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    out[:, 1] = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    out[:, 2] = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return out


@dataclass
class Geometry:
    """Per-triangle and per-corner (vertex, face) geometry of one configuration."""
    N: np.ndarray            # (T, 3) area vectors, i -> j
    area: np.ndarray         # (T,)
    Sc: np.ndarray           # (C, 3) summed area vectors per corner
    Wc: np.ndarray           # (C,) vertex area per corner (mixed Voronoi)
    Gc: np.ndarray           # (C, 3) gradient of the face's area with respect to the vertex
    nc: np.ndarray           # (C, 3) unit normal per corner


@dataclass
class Network:
    X: np.ndarray                         # (V, 3)
    tris: np.ndarray                      # (T, 3)
    tri_face: np.ndarray                  # (T,)
    pairs: np.ndarray                     # (F, 2), i < j
    lo: np.ndarray
    hi: np.ndarray
    laws: list                            # FaceLaw per face
    volume0: dict = field(default_factory=dict)   # grain id -> volume of the initial mesh
    name: str = "network"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.X = np.ascontiguousarray(self.X, float)
        self.tris = np.ascontiguousarray(self.tris, np.int64)
        self.tri_face = np.ascontiguousarray(self.tri_face, np.int64)
        self.pairs = np.asarray(self.pairs, np.int64).reshape(-1, 2)
        self.lo, self.hi = np.asarray(self.lo, float), np.asarray(self.hi, float)
        if len(self.laws) != len(self.pairs):
            raise ValueError("one law per face is required")
        if not np.all(self.pairs[:, 0] < self.pairs[:, 1]) or self.pairs.min() < 1:
            raise ValueError("pairs must be (i, j) with 0 < i < j")
        self._build_topology()

    # ------------------------------------------------------------------ topology
    def _build_topology(self) -> None:
        V, T, F = len(self.X), len(self.tris), len(self.pairs)
        self.grain_ids = np.unique(self.pairs)
        self.wall = (np.abs(self.X - self.lo) < WALL_TOL) | (np.abs(self.X - self.hi) < WALL_TOL)
        # corners: unique (vertex, face)
        key = self.tris * F + self.tri_face[:, None]
        ck, inv = np.unique(key.ravel(), return_inverse=True)
        self.tc = inv.reshape(T, 3)                       # corner index per triangle vertex
        self.corner_v, self.corner_f = ck // F, ck % F
        C = len(ck)
        n_faces = np.bincount(self.corner_v, minlength=V)
        if (n_faces == 0).any():
            raise ValueError("unreferenced vertices")
        vg = np.unique(np.concatenate([self.corner_v * (self.grain_ids.max() + 1)
                                       + self.pairs[self.corner_f, k] for k in (0, 1)]))
        self.n_grains = np.bincount(vg // (self.grain_ids.max() + 1), minlength=V)
        # edges
        e = np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]])
        e.sort(axis=1)
        ek, einv, ecount = np.unique(e[:, 0] * V + e[:, 1], return_inverse=True,
                                     return_counts=True)
        self.edges = np.stack([ek // V, ek % V], 1)
        self.edge_count = ecount
        ef = np.unique(einv * F + np.tile(self.tri_face, 3))
        self.edge_nfaces = np.bincount(ef // F, minlength=len(ek))
        self._edge_faces = (ef // F, ef % F)
        tl = self.edge_nfaces >= 2
        bd = ecount == 1
        # boundary edges must lie on one wall
        a, b = self.edges[bd].T
        if not np.all((self.wall[a] & self.wall[b]).any(1)):
            raise ValueError("free boundary edge off the walls")
        if np.any((ecount > 2) & ~tl):
            raise ValueError("non-manifold edge inside a face")
        self.tl_edges = self.edges[tl]
        tl_deg = np.bincount(self.tl_edges.ravel(), minlength=V)
        on_wall = self.wall.any(1)
        self.special = np.flatnonzero((n_faces > 1) | on_wall)
        self.plain = np.flatnonzero((n_faces == 1) & ~on_wall)
        v2c = np.full(V, -1)
        v2c[self.corner_v] = np.arange(C)
        self.plain_c = v2c[self.plain]                    # the single corner of a plain vertex
        self.is_plain_corner = np.zeros(C, bool)
        self.is_plain_corner[self.plain_c] = True
        # corners of special vertices, with the row of the vertex in `special`
        srow = np.full(V, -1)
        srow[self.special] = np.arange(len(self.special))
        sc = np.flatnonzero(srow[self.corner_v] >= 0)
        self.spec_c, self.spec_row = sc, srow[self.corner_v[sc]]
        # triple-line interior vertices: two triple-line edges, off the walls
        self.tl_inner = np.flatnonzero((tl_deg == 2) & ~on_wall)
        nb = _two_neighbours(self.tl_edges, self.tl_inner, V)
        self.tl_inner_nb = nb
        self.tl_inner_row = srow[self.tl_inner]
        # wall curves: one face, one wall axis, two boundary edges along that wall
        cand = (n_faces == 1) & (self.wall.sum(1) == 1)
        be = self.edges[bd]
        same = (self.wall[be[:, 0]] & self.wall[be[:, 1]]).any(1)
        be = be[same]
        bdeg = np.bincount(be.ravel(), minlength=V)
        self.wall_curve = np.flatnonzero(cand & (bdeg == 2))
        self.wall_curve_nb = _two_neighbours(be, self.wall_curve, V)
        # neighbour average for plain vertices
        e2 = np.concatenate([self.edges, self.edges[:, ::-1]])
        adj = sparse.csr_matrix((np.ones(len(e2)), (e2[:, 0], e2[:, 1])), shape=(V, V))
        deg = np.asarray(adj.sum(1)).ravel()
        self._avg = (sparse.diags(1.0 / deg) @ adj).tocsr()[self.plain]
        self._nb_row = np.repeat(np.arange(len(self.plain)), np.diff(self._avg.indptr))
        self._nb_idx = self._avg.indices.copy()
        # face law tables
        self.face_M = np.array([l.M if l.curvature_driven else 0.0 for l in self.laws])
        self.face_gamma = np.array([l.gamma if l.curvature_driven else 0.0 for l in self.laws])
        pos = self.face_M[self.face_M > 0]
        minv = np.ones(F)
        if len(pos):
            minv = np.where(self.face_M > 0, 1.0 / np.where(self.face_M > 0, self.face_M, 1.0),
                            1.0 / (1e-3 * pos.min()))
        self.face_Minv = minv
        self.face_c = np.array([0.0 if callable(l.c) else float(l.c) for l in self.laws])
        self._callable = [(f, np.flatnonzero(self.corner_f == f), l.c)
                          for f, l in enumerate(self.laws) if callable(l.c)]
        self.quad_points = np.flatnonzero((self.n_grains >= 4) & ~on_wall)
        self._t = [np.ascontiguousarray(self.tris[:, k]) for k in range(3)]
        tcr = self.tc.ravel()
        self._acc3 = sparse.csr_matrix((np.ones(3 * T), (tcr, np.arange(3 * T))),
                                       shape=(C, 3 * T))
        self._acc = sparse.csr_matrix((np.ones(3 * T), (tcr, np.repeat(np.arange(T), 3))),
                                      shape=(C, T))
        self._chains = None

    # ------------------------------------------------------------------ geometry
    def geometry(self, X: np.ndarray) -> Geometry:
        p0, p1, p2 = (X.take(self._t[k], axis=0) for k in range(3))
        e0, e1, e2 = p2 - p1, p0 - p2, p1 - p0            # edge opposite each vertex
        N = 0.5 * cross(e2, -e1)
        area = np.sqrt(np.einsum("ij,ij->i", N, N))
        nh = N * (0.5 / area)[:, None]
        g = np.empty((len(N), 3, 3))
        g[:, 0], g[:, 1], g[:, 2] = cross(nh, e0), cross(nh, e1), cross(nh, e2)
        # mixed Voronoi area of each triangle corner (Meyer et al. 2003): circumcentric
        # where the triangle is not obtuse, else half the triangle at the obtuse corner and
        # a quarter at the others. Pointwise curvature is then accurate at irregular vertices.
        l0, l1, l2 = (np.einsum("ij,ij->i", e, e) for e in (e0, e1, e2))
        d0 = -np.einsum("ij,ij->i", e1, e2)                # (p1 - p0) . (p2 - p0), etc.
        d1 = -np.einsum("ij,ij->i", e2, e0)
        d2 = -np.einsum("ij,ij->i", e0, e1)
        q = 0.0625 / area                                  # cot_k = d_k / (2 area)
        W = np.empty((len(N), 3))
        W[:, 0] = q * (l1 * d1 + l2 * d2)
        W[:, 1] = q * (l2 * d2 + l0 * d0)
        W[:, 2] = q * (l0 * d0 + l1 * d1)
        obt = (d0 < 0) | (d1 < 0) | (d2 < 0)
        if obt.any():
            dd = np.stack([d0[obt], d1[obt], d2[obt]], 1)
            W[obt] = np.where(dd < 0, 0.5, 0.25) * area[obt, None]
        Sc = self._acc @ N
        Wc = self._acc3 @ W.ravel()
        Gc = self._acc3 @ g.reshape(-1, 3)
        nc = Sc / np.sqrt(np.einsum("ij,ij->i", Sc, Sc))[:, None]
        return Geometry(N=N, area=area, Sc=Sc, Wc=Wc, Gc=Gc, nc=nc)

    def corner_speed(self, X: np.ndarray, geo: Geometry, t: float) -> np.ndarray:
        """Prescribed part c of the law at every corner."""
        c = self.face_c[self.corner_f].copy()
        for f, idx, fn in self._callable:
            c[idx] = fn(X[self.corner_v[idx]], geo.nc[idx], t)
        return c

    def corner_curvature(self, geo: Geometry) -> np.ndarray:
        """kappa = k1 + k2 per corner (D-N23 sign); meaningful at plain vertices only."""
        return -np.einsum("ij,ij->i", geo.Gc, geo.nc) / geo.Wc

    def velocity(self, X: np.ndarray, t: float, geo: Geometry | None = None) -> np.ndarray:
        """Vertex velocities (V, 3).

        Each face asks its vertices for the normal speed v = M gamma kappa + c. In the
        mass-lumped weak form a vertex with corners c (one per incident face, vertex area
        W_c, area gradient grad_x A_c) solves

            sum_c (W_c / M_c) (u . n_c - c_c) n_c = - sum_c gamma_c grad_x A_c

        restricted to the directions the vertex may move in (walls removed; the tangent of
        an interior triple-line vertex removed). For a plain vertex this is u = v n. At a
        junction the right-hand side is the capillary force, so curvature flow relaxes to
        the Herring balance (120 degrees for equal gamma), and for prescribed speeds it is
        the area-weighted least-squares velocity, exact whenever the face speeds are
        compatible. A prescribed face next to curvature-driven ones is weighted as a face
        of very low mobility.
        """
        geo = geo or self.geometry(X)
        cs = self.corner_speed(X, geo, t)
        f = self.corner_f
        w = geo.Wc
        U = np.zeros_like(X)
        pc = self.plain_c
        kap = -np.einsum("ij,ij->i", geo.Gc[pc], geo.nc[pc]) / w[pc]
        U[self.plain] = geo.nc[pc] * (self.face_M[f[pc]] * self.face_gamma[f[pc]] * kap
                                      + cs[pc])[:, None]
        S = len(self.special)
        if S:
            sc, row = self.spec_c, self.spec_row
            wi = (w[sc] * self.face_Minv[f[sc]])
            n = geo.nc[sc]
            rhs = wi[:, None] * cs[sc, None] * n - self.face_gamma[f[sc], None] * geo.Gc[sc]
            B = np.zeros((S, 3, 3))
            r = np.zeros((S, 3))
            np.add.at(B, row, wi[:, None, None] * n[:, :, None] * n[:, None, :])
            np.add.at(r, row, rhs)
            P = np.zeros((S, 3, 3))
            free = ~self.wall[self.special]
            for k in range(3):
                P[:, k, k] = free[:, k]
            if len(self.tl_inner):
                tv = X[self.tl_inner_nb[:, 1]] - X[self.tl_inner_nb[:, 0]]
                tv /= np.linalg.norm(tv, axis=1, keepdims=True)
                P[self.tl_inner_row] = np.eye(3) - tv[:, :, None] * tv[:, None, :]
            B = P @ B @ P
            r = np.einsum("sij,sj->si", P, r)
            lam, vec = np.linalg.eigh(B)
            keep = lam > 1e-9 * lam[:, -1:]
            inv = np.where(keep, 1.0 / np.where(keep, lam, 1.0), 0.0)
            y = np.einsum("sji,sj->si", vec, r) * inv
            U[self.special] = np.einsum("sij,sj->si", vec, y)
            U[self.wall] = 0.0                    # exactly in the wall, not to round-off
        return U

    # ------------------------------------------------------------------ mesh care
    def smooth(self, X: np.ndarray, lam: float = 0.3, iters: int = 1,
               normals: np.ndarray | None = None) -> np.ndarray:
        """Tangential relaxation: plain vertices move toward the mean of their neighbours
        inside their tangent plane, triple-line and wall-curve vertices along their curve.
        Junction end points, quadruple points and box-edge vertices stay. `normals` are the
        unit normals of the plain vertices (computed from X when not given)."""
        X = X.copy()
        X0 = X
        n = self.geometry(X).nc[self.plain_c] if normals is None else normals
        for _ in range(iters):
            d = self._avg @ X - X[self.plain]
            d -= np.einsum("ij,ij->i", d, n)[:, None] * n
            Xn = X.copy()
            Xn[self.plain] += lam * d
            for idx, nb in ((self.tl_inner, self.tl_inner_nb),
                            (self.wall_curve, self.wall_curve_nb)):
                if len(idx):
                    a, b = X[nb[:, 0]], X[nb[:, 1]]
                    tv = b - a
                    tv /= np.linalg.norm(tv, axis=1, keepdims=True)
                    d = 0.5 * (a + b) - X[idx]
                    Xn[idx] += lam * np.einsum("ij,ij->i", d, tv)[:, None] * tv
            X = Xn
        if iters and len(self.plain):
            X[self.plain] += self._lift(X0, X[self.plain] - X0[self.plain], n)[:, None] * n
        return X

    def _lift(self, X0: np.ndarray, D: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Height that puts a plain vertex back on its face after a tangential shift D.

        A shift inside the tangent plane leaves a curved face by half the normal curvature
        times |D|^2; repeated every step this adds up (7e-4 um on the T1 sphere, T1v). The
        face near the vertex is modelled as the quadric through the vertex that fits the
        heights of its neighbours above the tangent plane; planar faces get exactly zero
        curvature terms up to round-off."""
        r, nb = self._nb_row, self._nb_idx
        e = X0[nb] - X0[self.plain][r]
        ax = np.zeros_like(n)
        ax[np.arange(len(n)), np.argmin(np.abs(n), axis=1)] = 1.0
        e1 = cross(n, ax)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = cross(n, e1)
        w = np.einsum("ij,ij->i", e, n[r])
        u = np.einsum("ij,ij->i", e, e1[r])
        v = np.einsum("ij,ij->i", e, e2[r])
        phi = np.stack([0.5 * u * u, u * v, 0.5 * v * v], 1)
        P = len(n)
        A = np.empty((P, 3, 3))
        b = np.empty((P, 3))
        for i in range(3):
            b[:, i] = np.bincount(r, phi[:, i] * w, P)
            for j in range(i, 3):
                A[:, i, j] = A[:, j, i] = np.bincount(r, phi[:, i] * phi[:, j], P)
        tr = np.einsum("pii->p", A)
        A += (1e-9 * tr + 1e-300)[:, None, None] * np.eye(3)
        coef = np.linalg.solve(A, b[:, :, None])[:, :, 0]
        du = np.einsum("ij,ij->i", D, e1)
        dv = np.einsum("ij,ij->i", D, e2)
        return 0.5 * coef[:, 0] * du * du + coef[:, 1] * du * dv + 0.5 * coef[:, 2] * dv * dv

    def quality(self, X: np.ndarray) -> np.ndarray:
        """Per-triangle quality 4 sqrt(3) A / (sum of squared edges): 1 equilateral, 0 flat."""
        p = X[self.tris]
        a = 0.5 * np.linalg.norm(cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        l2 = sum(((p[:, k] - p[:, (k + 1) % 3]) ** 2).sum(1) for k in range(3))
        return 4 * np.sqrt(3) * a / l2

    def min_altitude(self, X: np.ndarray) -> float:
        p = X[self.tris]
        a = np.linalg.norm(cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        lmax = np.sqrt(np.max([((p[:, k] - p[:, (k + 1) % 3]) ** 2).sum(1) for k in range(3)], 0))
        return float((a / lmax).min())

    # ------------------------------------------------------------------ junctions
    def chains(self) -> list[tuple[tuple, np.ndarray]]:
        """Triple lines as (grains, vertex chain), from quadruple point or wall to the next."""
        if self._chains is not None:
            return self._chains
        tl = self.edge_nfaces >= 2
        eidx = np.flatnonzero(tl)
        ef_e, ef_f = self._edge_faces
        order = np.argsort(ef_e, kind="stable")
        starts = np.searchsorted(ef_e[order], eidx)
        ends = np.searchsorted(ef_e[order], eidx, side="right")
        grains = {int(e): ef_f[order[s:t]] for e, s, t in zip(eidx, starts, ends)}
        nbr: dict = {}
        for e in eidx:
            a, b = self.edges[e]
            nbr.setdefault(int(a), []).append((int(b), int(e)))
            nbr.setdefault(int(b), []).append((int(a), int(e)))
        used = set()
        out = []

        def walk(v0, v1, e):
            chain, es = [v0, v1], [e]
            used.add(e)
            while len(nbr[chain[-1]]) == 2 and chain[-1] != v0:
                nxt = [(w, ee) for w, ee in nbr[chain[-1]] if ee not in used]
                if not nxt:
                    break
                w, ee = nxt[0]
                used.add(ee)
                chain.append(w)
                es.append(ee)
            g = tuple(sorted({int(x) for ee in es for x in self.pairs[grains[ee]].ravel()}))
            out.append((g, np.array(chain)))
        for v in sorted(nbr):
            if len(nbr[v]) != 2:
                for w, e in nbr[v]:
                    if e not in used:
                        walk(v, w, e)
        for v in sorted(nbr):                      # closed loops
            for w, e in nbr[v]:
                if e not in used:
                    walk(v, w, e)
        self._chains = out
        return out

    def closed_volume(self, X: np.ndarray, grain: int) -> float:
        """Volume of a grain whose boundary does not touch the walls (divergence theorem)."""
        sign = np.where(self.pairs[:, 0] == grain, 1.0,
                        np.where(self.pairs[:, 1] == grain, -1.0, 0.0))[self.tri_face]
        p = X[self.tris]
        v6 = np.einsum("ij,ij->i", p[:, 0], cross(p[:, 1], p[:, 2]))
        return float((sign * v6).sum() / 6.0)


def _two_neighbours(edges: np.ndarray, idx: np.ndarray, V: int) -> np.ndarray:
    """For vertices `idx` that have exactly two of `edges`, their two neighbours (n, 2)."""
    out = np.zeros((len(idx), 2), np.int64)
    if not len(idx):
        return out
    row = np.full(V, -1)
    row[idx] = np.arange(len(idx))
    fill = np.zeros(len(idx), np.int64)
    for a, b in ((edges[:, 0], edges[:, 1]), (edges[:, 1], edges[:, 0])):
        m = row[a] >= 0
        r = row[a[m]]
        o = np.argsort(r, kind="stable")
        r, nb = r[o], b[m][o]
        first = np.r_[True, r[1:] != r[:-1]]
        rank = np.arange(len(r)) - np.maximum.accumulate(np.where(first, np.arange(len(r)), 0))
        slot = fill[r] + rank
        ok = slot < 2
        out[r[ok], slot[ok]] = nb[ok]
        np.add.at(fill, r, 1)
    return out
