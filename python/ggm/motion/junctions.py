"""R3: junction estimators from measured labels, and junction-aware face means.

Triple lines and quadruple points are estimated from one measured state at a time; their
velocities by matching the estimate of one state with that of the previous state. Arms:

- `vox-raw`: triple-line points where three labels meet in the label field. For every 2 x 2
  square of voxel centres (perpendicular to each axis in turn) holding exactly three grains
  and no label 0, the centre of the square; for every 2 x 2 x 2 cube holding four grains, a
  quadruple-point candidate at the cube centre. Raw, not smoothed.
- `vox-smooth` (voxel arm): the vox-raw points of each triple line smoothed by a local-linear
  (Gaussian kernel) fit along the line, bandwidth `bw` (default 2 h), sampled every h / 2.
- `mesh-raw` (A3a): the junction lines as the mesher writes them, i.e. the vertices of its
  feature edges (CGAL `Detect_features_in_image` polylines, protected in the mesh), grouped by
  the three grains of the surface triangles around each edge.
- `mesh-smooth` (A3c on the mesh): the mesh-raw vertices smoothed like vox-smooth.
- `wedge120-<family>` (A3b): at stations every h along the smoothed line, the boundary points
  of the line's three faces in a slab of half-thickness `slab` across the line, between
  `r_in` and `r_out` of it, are fitted by three arcs leaving a common apex at 120 degrees to
  each other (equal energies; one rotation, two apex coordinates and a curvature per arc);
  the apices are then smoothed like vox-smooth. Family `vox` fits voxel-face midpoints between
  the two grains of each face (labels only); family `mesh` fits the mesh vertices of each face.
- `wedgefree-<family>`: the same fit with the three arc directions free (control: the effect
  of the 120-degree constraint alone).

Quadruple points: raw arms take the mean of the candidates (vox: 4-grain cubes; mesh: vertices
whose triangles carry four grains); smoothed and wedge arms take the least-squares point
closest to the end tangents of the (two or more) triple lines of that quadruple, regularised
towards the raw candidate.

Velocity (`match_velocity`): for a point p of a line at state k, q is the closest point of the
same line at state k-1; v = (p - q) / dt with the component along the line's tangent removed.
Points whose closest point is an end of the earlier line are left out (the line changed length
there). Quadruple points: (q_k - q_{k-1}) / dt.

Junction-aware face means (`face_mean_variants`): an estimator gives per-point values with
positions, area weights, a fit mask (the points it trusts, away from junctions and walls) and
a support (all its points of the face, including the ones next to junctions). `interior` is
the weighted mean over the fit mask (D3 and D4 as they are); `extrap` fits a linear field
a + b . (u, v) over the fit points in the face's own plane and evaluates its area-weighted
mean over the support, i.e. the field at the area centroid of the whole face; `whole` is the
plain weighted mean over the support. `restricted_truth` is the truth face mean over only the
truth triangles within a distance of the fitted points (what the estimator sees).

Lengths in mm, axes (z, y, x); estimates use the measured labels only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .evaluate import EstimatorOutput


# ====================================================================== containers
@dataclass
class JunctionSet:
    """Estimated junctions of one state: triple lines as polylines, quadruple points."""
    tl_grains: list = field(default_factory=list)     # [(a, b, c)] sorted
    lines: list = field(default_factory=list)         # [(P_k, 3) mm]
    qp_grains: list = field(default_factory=list)     # [(a, b, c, d)] sorted
    qp_position: list = field(default_factory=list)   # [(3,) mm]

    def shifted(self, back) -> "JunctionSet":
        b = np.asarray(back, float)
        return JunctionSet(list(self.tl_grains), [l - b for l in self.lines],
                           list(self.qp_grains), [q - b for q in self.qp_position])

    def to_output(self, name: str, tl_velocity: list | None = None,
                  qp_velocity: list | None = None) -> EstimatorOutput:
        off = np.concatenate([[0], np.cumsum([len(l) for l in self.lines])]).astype(np.int64)
        cat = lambda x: np.concatenate(x) if x else np.zeros((0, 3))
        out = EstimatorOutput(
            name=name, face_pair=np.zeros((0, 2), np.int64),
            tl_grains=np.array(self.tl_grains, np.int64).reshape(-1, 3), tl_offsets=off,
            tl_points=cat(self.lines),
            qp_grains=np.array(self.qp_grains, np.int64).reshape(-1, 4),
            qp_position=np.array(self.qp_position, float).reshape(-1, 3))
        if tl_velocity is not None:
            out.tl_velocity = cat(tl_velocity)
        if qp_velocity is not None:
            out.qp_velocity = np.array(qp_velocity, float).reshape(-1, 3)
        return out


# ====================================================================== polylines
def polyline_length(P: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


def resample(P: np.ndarray, step: float) -> np.ndarray:
    """Polyline resampled at uniform arc length (end points kept)."""
    if len(P) < 2:
        return P.copy()
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] <= 0:
        return P[:1].copy()
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def tangents(P: np.ndarray) -> np.ndarray:
    """Unit tangents of a polyline (central differences, one-sided at the ends)."""
    if len(P) < 2:
        return np.tile([1.0, 0, 0], (len(P), 1))
    T = np.gradient(P, axis=0)
    return T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)


def closest_on_polyline(p: np.ndarray, line: np.ndarray):
    """For points p (N, 3): distance to the polyline, the closest point, the segment index
    and the parameter t in [0, 1] on it."""
    if len(line) == 1:
        d = np.linalg.norm(p - line[0], axis=1)
        return d, np.repeat(line[:1], len(p), 0), np.zeros(len(p), int), np.zeros(len(p))
    a, b = line[:-1], line[1:]
    ab = b - a
    out_d = np.empty(len(p))
    out_q = np.empty((len(p), 3))
    out_s = np.empty(len(p), int)
    out_t = np.empty(len(p))
    for s0 in range(0, len(p), 2048):
        pp = p[s0:s0 + 2048]
        t = np.clip(((pp[:, None] - a[None]) * ab[None]).sum(-1)
                    / np.maximum((ab * ab).sum(-1), 1e-300), 0, 1)
        q = a[None] + t[..., None] * ab[None]
        d = np.linalg.norm(pp[:, None] - q, axis=-1)
        seg = d.argmin(1)
        r = np.arange(len(pp))
        out_d[s0:s0 + 2048] = d[r, seg]
        out_q[s0:s0 + 2048] = q[r, seg]
        out_s[s0:s0 + 2048] = seg
        out_t[s0:s0 + 2048] = t[r, seg]
    return out_d, out_q, out_s, out_t


def frechet(P: np.ndarray, Q: np.ndarray) -> float:
    """Discrete Frechet distance between two polylines (Eiter and Mannila), O(len P len Q)."""
    n, m = len(P), len(Q)
    D = np.linalg.norm(P[:, None] - Q[None], axis=-1)
    C = np.full((n, m), np.inf)
    C[0, 0] = D[0, 0]
    for i in range(1, n):
        C[i, 0] = max(C[i - 1, 0], D[i, 0])
    for j in range(1, m):
        C[0, j] = max(C[0, j - 1], D[0, j])
    for i in range(1, n):
        # row recursion: C[i, j] = max(D[i, j], min(C[i-1, j], C[i-1, j-1], C[i, j-1]))
        prev = C[i - 1]
        a = np.minimum(prev[1:], prev[:-1])
        for j in range(1, m):
            C[i, j] = max(D[i, j], min(a[j - 1], C[i, j - 1]))
    return float(C[-1, -1])


def subline(line: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """The part of `line` between the closest points to p0 and p1, running from p0's end."""
    _, q, s, t = closest_on_polyline(np.stack([p0, p1]), line)
    u = s + t
    lo, hi = (0, 1) if u[0] <= u[1] else (1, 0)
    a, b = int(np.floor(u[lo])), int(np.floor(u[hi]))
    inner = line[a + 1:b + 1] if b > a else np.zeros((0, 3))
    out = np.concatenate([q[lo:lo + 1], inner, q[hi:hi + 1]])
    return out if lo == 0 else out[::-1]


# ====================================================================== curves from points
def order_components(P: np.ndarray, link: float, min_points: int = 4) -> list:
    """Split points into connected components (link distance `link`) and order each by its
    first principal axis. Returns a list of (ordered points, parameter along the axis)."""
    if len(P) < min_points:
        return []
    pairs = cKDTree(P).query_pairs(link, output_type="ndarray")
    n = len(P)
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    out = []
    for c in range(nc):
        Q = P[lab == c]
        if len(Q) < min_points:
            continue
        cen = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - cen, full_matrices=False)
        ax = vt[0]
        # deterministic direction: the largest component of the axis positive
        if ax[np.argmax(np.abs(ax))] < 0:
            ax = -ax
        t = (Q - cen) @ ax
        o = np.argsort(t, kind="stable")
        out.append((Q[o], t[o]))
    return out


def smooth_curve(Q: np.ndarray, t: np.ndarray, bw: float, step: float) -> np.ndarray:
    """Local-linear Gaussian-kernel fit of x(t) over [t_min, t_max], sampled every `step`."""
    n = max(2, int(np.ceil((t[-1] - t[0]) / step)) + 1)
    tg = np.linspace(t[0], t[-1], n)
    out = np.empty((n, 3))
    for s0 in range(0, n, 256):
        g = tg[s0:s0 + 256]
        dt = t[None] - g[:, None]
        w = np.exp(-0.5 * (dt / bw) ** 2)
        S0, S1, S2 = w.sum(1), (w * dt).sum(1), (w * dt * dt).sum(1)
        den = S0 * S2 - S1 ** 2
        for k in range(3):
            T0, T1 = w @ Q[:, k], (w * dt) @ Q[:, k]
            with np.errstate(invalid="ignore", divide="ignore"):
                val = (S2 * T0 - S1 * T1) / den
            out[s0:s0 + 256, k] = np.where(np.abs(den) > 1e-30 * S0 ** 2, val, T0 / S0)
    return out


def lines_from_points(points: dict, h: float, *, bw: float | None, link: float | None = None,
                      raw_step: float | None = None) -> list:
    """{triple: (N, 3) points} -> [(triple, polyline)]; smoothed when `bw` is given (sampled
    every h / 2), otherwise the ordered raw points."""
    link = 4.0 * h if link is None else link
    out = []
    for g in sorted(points):
        for Q, t in order_components(points[g], link):
            if bw is None:
                out.append((g, Q))
            else:
                out.append((g, smooth_curve(Q, t, bw, h / 2)))
    return out


# ====================================================================== raw points: labels
def voxel_junction_points(labels: np.ndarray, origin, spacing):
    """Triple-line points ({(a, b, c): (N, 3) mm}) from 2 x 2 squares of voxel centres with
    exactly three grains, and quadruple candidates ({(a, b, c, d): (N, 3)}) from 2 x 2 x 2
    cubes with four; squares or cubes holding label 0 are skipped."""
    L = np.asarray(labels)
    org = np.asarray(origin, float)
    sp = np.broadcast_to(np.asarray(spacing, float), (3,))
    tl_keys, tl_pts = [], []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        sl = []
        for d1 in (0, 1):
            for d2 in (0, 1):
                s = [slice(None)] * 3
                s[o[0]] = slice(d1, L.shape[o[0]] - 1 + d1)
                s[o[1]] = slice(d2, L.shape[o[1]] - 1 + d2)
                sl.append(L[tuple(s)])
        S = np.sort(np.stack(sl, -1), -1)
        nd = 1 + (S[..., 1:] != S[..., :-1]).sum(-1)
        sel = (nd == 3) & (S[..., 0] > 0)
        idx = np.argwhere(sel)
        if not len(idx):
            continue
        s = S[sel]
        new = np.concatenate([np.ones((len(s), 1), bool), s[:, 1:] != s[:, :-1]], 1)
        tl_keys.append(s[new].reshape(-1, 3))
        pos = idx.astype(float)
        pos[:, o[0]] += 0.5
        pos[:, o[1]] += 0.5
        tl_pts.append(org + sp * pos)
    tl = _group(np.concatenate(tl_keys) if tl_keys else np.zeros((0, 3), int),
                np.concatenate(tl_pts) if tl_pts else np.zeros((0, 3)))
    sl = [L[a:L.shape[0] - 1 + a, b:L.shape[1] - 1 + b, c:L.shape[2] - 1 + c]
          for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    S = np.sort(np.stack(sl, -1), -1)
    nd = 1 + (S[..., 1:] != S[..., :-1]).sum(-1)
    sel = (nd == 4) & (S[..., 0] > 0)
    idx = np.argwhere(sel)
    qp = {}
    if len(idx):
        s = S[sel]
        new = np.concatenate([np.ones((len(s), 1), bool), s[:, 1:] != s[:, :-1]], 1)
        qp = _group(s[new].reshape(-1, 4), org + sp * (idx + 0.5))
    return tl, qp


def _group(keys: np.ndarray, pts: np.ndarray) -> dict:
    if not len(keys):
        return {}
    u, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    cuts = np.searchsorted(inv[o], np.arange(len(u) + 1))
    return {tuple(int(x) for x in u[k]): pts[o[cuts[k]:cuts[k + 1]]] for k in range(len(u))}


def voxel_face_points(labels: np.ndarray, origin, spacing):
    """Midpoints of voxel faces between two different grains (no label 0): (N, 3) mm and
    the sorted pair (N, 2)."""
    L = np.asarray(labels)
    org = np.asarray(origin, float)
    sp = np.broadcast_to(np.asarray(spacing, float), (3,))
    P, Q = [], []
    for ax in range(3):
        a = np.take(L, np.arange(L.shape[ax] - 1), axis=ax)
        b = np.take(L, np.arange(1, L.shape[ax]), axis=ax)
        sel = (a != b) & (a > 0) & (b > 0)
        idx = np.argwhere(sel).astype(float)
        idx[:, ax] += 0.5
        P.append(org + sp * idx)
        Q.append(np.sort(np.stack([a[sel], b[sel]], 1), 1))
    return np.concatenate(P), np.concatenate(Q).astype(np.int64)


# ====================================================================== raw points: mesh
def mesh_with_edges(vol, *, args=None, workdir=None, seed: int = 0):
    """`recon_r1.mesh_volume` plus the mesher's feature edges (vertex index pairs into the
    returned SurfMesh's vertices) read from the kept .xmesh file."""
    import tempfile
    from ..xmesh import read_xmesh
    from . import recon_r1 as R
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="r3mesh_")
        workdir = tmp.name
    try:
        S = R.mesh_volume(vol, args=args, workdir=workdir, seed=seed)
        st = S.stats
        kept_c = st["centroid_fallback"] and st["n_grains"] > st["n_grains_first"]
        m = read_xmesh(Path(workdir) / ("mesh_c.xmesh" if kept_c else "mesh.xmesh"))
        edges = np.asarray(m.edges, np.int64).reshape(-1, 2)
    finally:
        if tmp is not None:
            tmp.cleanup()
    return S, edges


def mesh_junction_points(S, edges: np.ndarray):
    """Triple-line vertices ({triple: (N, 3)}) and quadruple candidates ({quad: (N, 3)}) of a
    SurfMesh from its feature edges: each edge takes the grains (label 0 left out) of the
    surface triangles that share it; an edge with three grains is a triple-line edge, a
    feature vertex whose triangles carry four grains a quadruple candidate."""
    T, pair = np.asarray(S.triangles, np.int64), np.asarray(S.pair, np.int64)
    nv = len(S.vertices)
    e_all = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    e_all = np.sort(e_all, 1)
    p_all = np.tile(pair, (3, 1))
    key_all = e_all[:, 0] * nv + e_all[:, 1]
    E = np.sort(np.asarray(edges, np.int64).reshape(-1, 2), 1)
    keyE = E[:, 0] * nv + E[:, 1]
    o = np.argsort(key_all, kind="stable")
    ks = key_all[o]
    tl = {}
    for k, ke in enumerate(keyE):
        a, b = np.searchsorted(ks, ke), np.searchsorted(ks, ke, side="right")
        g = np.unique(p_all[o[a:b]])
        g = tuple(int(x) for x in g[g > 0])
        if len(g) == 3:
            tl.setdefault(g, set()).update((int(E[k, 0]), int(E[k, 1])))
    # grains around each vertex (any triangle)
    vg = {}
    fv = np.unique(E)
    fvs = set(fv.tolist())
    for t, p in zip(T.tolist(), pair.tolist()):
        for v in t:
            if v in fvs:
                vg.setdefault(v, set()).update(x for x in p if x > 0)
    qp = {}
    for v, g in vg.items():
        if len(g) == 4:
            qp.setdefault(tuple(sorted(g)), []).append(S.vertices[v])
    tl_pts = {g: S.vertices[np.array(sorted(vs))] for g, vs in tl.items()}
    return tl_pts, {g: np.array(v) for g, v in qp.items()}


def mesh_face_points(S):
    """Mesh vertices of each grain face: (N, 3) mm and pair (N, 2); a vertex on several faces
    appears once per face."""
    P, Q = [], []
    for i, j in S.face_pairs():
        v = np.unique(S.triangles[S.face_mask(i, j)])
        P.append(S.vertices[v])
        Q.append(np.tile([i, j], (len(v), 1)))
    return np.concatenate(P), np.concatenate(Q).astype(np.int64)


# ====================================================================== quadruple points
def quad_points(lines: list, raw_qp: dict, h: float, *, from_lines: bool,
                end_len: float | None = None, reg: float = 0.05) -> tuple[list, list]:
    """Quadruple points. With `from_lines`, the least-squares point closest to the end
    tangents (over `end_len`, default 3 h) of the triple lines whose grains are in the quad
    and whose nearer end is within 4 h of the raw candidate, plus `reg` times the squared
    distance to that candidate; otherwise the candidate (mean of the raw points)."""
    end_len = 3 * h if end_len is None else end_len
    keys, pos = [], []
    for q in sorted(raw_qp):
        c = raw_qp[q].mean(0)
        if not from_lines:
            keys.append(q); pos.append(c)
            continue
        A = reg * np.eye(3)
        b = reg * c
        used = 0
        for g, L in lines:
            if not set(g) <= set(q) or len(L) < 2:
                continue
            d0, d1 = np.linalg.norm(L[0] - c), np.linalg.norm(L[-1] - c)
            if min(d0, d1) > 4 * h:
                continue
            E = L if d0 < d1 else L[::-1]
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))])
            seg = E[s <= end_len]
            if len(seg) < 2:
                seg = E[:2]
            cen = seg.mean(0)
            _, _, vt = np.linalg.svd(seg - cen, full_matrices=False)
            t = vt[0]
            Pm = np.eye(3) - np.outer(t, t)
            A += Pm
            b += Pm @ cen
            used += 1
        keys.append(q)
        pos.append(np.linalg.solve(A, b) if used >= 2 else c)
    return keys, pos


# ====================================================================== A3b: wedge fit
def _wedge_station(uv: list, constrained: bool, curved: bool = True):
    """Fit three arcs from a common apex to 2D point sets uv[f] (f = 0, 1, 2). Returns the
    apex (2,) and the three directions (angles), or None."""
    ang0 = np.array([np.arctan2(p[:, 1].mean(), p[:, 0].mean()) for p in uv])
    order = np.argsort(ang0)
    if constrained:
        # cyclic order of the faces fixes which arc takes which offset
        offs = np.zeros(3)
        offs[order] = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
        phi0 = np.angle(np.mean(np.exp(1j * (ang0 - offs))))
        x0 = np.array([0.0, 0.0, phi0])
    else:
        x0 = np.concatenate([[0.0, 0.0], ang0])
    nk = 3 if curved else 0
    x0 = np.concatenate([x0, np.zeros(nk)])
    allp = np.concatenate(uv)
    fid = np.concatenate([np.full(len(p), f) for f, p in enumerate(uv)])

    def res(x):
        c = x[:2]
        phis = x[2] + offs if constrained else x[2:5]
        k = x[-3:] if curved else np.zeros(3)
        ph = phis[fid]
        d = np.stack([np.cos(ph), np.sin(ph)], 1)
        r = allp - c
        along = (r * d).sum(1)
        perp = r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]
        return perp - 0.5 * k[fid] * along ** 2

    try:
        sol = least_squares(res, x0, method="lm", max_nfev=200)
    except Exception:
        return None
    if not sol.success and sol.status <= 0:
        return None
    return sol.x[:2]


def wedge_line(line: np.ndarray, grains: tuple, pts: np.ndarray, pair: np.ndarray,
               h: float, *, constrained: bool, r_in: float = 1.0, r_out: float = 4.0,
               slab: float = 1.0, min_pts: int = 4, max_shift: float = 2.0,
               curved: bool = True) -> np.ndarray:
    """A3b: wedge apices along `line` (stations every h), from the boundary points `pts`
    (pairs `pair`) of the line's three faces; distances in units of h. Stations whose fit
    fails, lacks points on a face, or moves the apex by more than `max_shift` h are dropped.
    Returns the apex points in line order (may be empty)."""
    a, b, c = grains
    faces = [(a, b), (a, c), (b, c)]
    sel = [np.flatnonzero((pair[:, 0] == f[0]) & (pair[:, 1] == f[1])) for f in faces]
    if any(len(s) < min_pts for s in sel):
        return np.zeros((0, 3))
    trees = [cKDTree(pts[s]) for s in sel]
    L = resample(line, h) if polyline_length(line) > h else line
    T = tangents(L)
    R = np.hypot(r_out, slab) * h
    out = []
    for p0, t in zip(L, T):
        e1 = np.cross(t, [1.0, 0, 0])
        if np.linalg.norm(e1) < 0.3:
            e1 = np.cross(t, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        uv = []
        for s, tr in zip(sel, trees):
            q = pts[s][tr.query_ball_point(p0, R)] - p0
            ax = q @ t
            u, v = q @ e1, q @ e2
            rho = np.hypot(u, v)
            m = (np.abs(ax) <= slab * h) & (rho >= r_in * h) & (rho <= r_out * h)
            uv.append(np.stack([u[m], v[m]], 1) / h)
        if any(len(x) < min_pts for x in uv):
            continue
        c2 = _wedge_station(uv, constrained, curved)
        if c2 is None or np.hypot(*c2) > max_shift:
            continue
        out.append(p0 + h * (c2[0] * e1 + c2[1] * e2))
    return np.array(out).reshape(-1, 3)


# ====================================================================== estimator driver
def estimate_junctions(arm: str, h: float, *, vox_tl=None, vox_qp=None, mesh_tl=None,
                       mesh_qp=None, vox_faces=None, mesh_faces=None, bw: float = 2.0,
                       wedge_kw: dict | None = None) -> JunctionSet:
    """One arm on one state. Inputs: raw junction points of the labels (`vox_tl`, `vox_qp`)
    and of the mesh (`mesh_tl`, `mesh_qp`), boundary points (pts, pair) of the voxel faces
    (`vox_faces`) and of the mesh (`mesh_faces`); `bw` in units of h."""
    fam = "mesh" if arm.endswith("mesh") or arm.startswith("mesh") else "vox"
    tl = mesh_tl if fam == "mesh" else vox_tl
    qp = mesh_qp if fam == "mesh" else vox_qp
    if arm.endswith("-raw"):
        lines = lines_from_points(tl, h, bw=None)
        keys, pos = quad_points(lines, qp, h, from_lines=False)
        return JunctionSet([g for g, _ in lines], [l for _, l in lines], keys, pos)
    base = lines_from_points(tl, h, bw=bw * h)
    if arm.endswith("-smooth"):
        keys, pos = quad_points(base, qp, h, from_lines=True)
        return JunctionSet([g for g, _ in base], [l for _, l in base], keys, pos)
    if arm.startswith("wedge"):
        constrained = arm.startswith("wedge120")
        pts, pair = mesh_faces if fam == "mesh" else vox_faces
        out = []
        for g, L in base:
            A = wedge_line(L, g, pts, pair, h, constrained=constrained, **(wedge_kw or {}))
            if len(A) >= 4:
                t = (A - A.mean(0)) @ tangents(L).mean(0)
                o = np.argsort(t, kind="stable")
                out.append((g, smooth_curve(A[o], t[o], bw * h, h / 2)))
            else:
                out.append((g, L))
        keys, pos = quad_points(out, qp, h, from_lines=True)
        return JunctionSet([g for g, _ in out], [l for _, l in out], keys, pos)
    raise ValueError(arm)


ARMS = ("vox-raw", "vox-smooth", "wedge120-vox", "wedgefree-vox",
        "mesh-raw", "mesh-smooth", "wedge120-mesh", "wedgefree-mesh")


# ====================================================================== velocity
def match_velocity(now: JunctionSet, prev: JunctionSet, dt: float):
    """Per-point velocities of `now`'s lines from the same lines in `prev` (NaN where no
    match or the closest point is an end of the earlier line), and quadruple velocities."""
    by = {}
    for g, L in zip(prev.tl_grains, prev.lines):
        by.setdefault(tuple(g), []).append(L)
    vel = []
    for g, L in zip(now.tl_grains, now.lines):
        v = np.full(L.shape, np.nan)
        cands = by.get(tuple(g), [])
        if cands and len(L):
            best_d = np.full(len(L), np.inf)
            for M in cands:
                if len(M) < 2:
                    continue
                d, q, s, t = closest_on_polyline(L, M)
                end = ((s == 0) & (t <= 0)) | ((s == len(M) - 2) & (t >= 1))
                T = tangents(L)
                w = (L - q) / dt
                w = w - (w * T).sum(1, keepdims=True) * T
                upd = d < best_d
                best_d = np.where(upd, d, best_d)
                v[upd] = np.where(end[upd, None], np.nan, w[upd])
        vel.append(v)
    pq = {tuple(g): p for g, p in zip(prev.qp_grains, prev.qp_position)}
    qv = [(p - pq[tuple(g)]) / dt if tuple(g) in pq else np.full(3, np.nan)
          for g, p in zip(now.qp_grains, now.qp_position)]
    return vel, qv


def truth_lines(J) -> JunctionSet:
    """Truth junctions (`groundtruth.Junctions`) as a JunctionSet."""
    return JunctionSet([tuple(int(x) for x in sorted(g)) for g in J.tl_grains.tolist()],
                       [J.line(k) for k in range(len(J.tl_grains))],
                       [tuple(int(x) for x in sorted(g)) for g in J.qp_grains.tolist()],
                       [p for p in J.qp_position])


# ====================================================================== scoring
def score_lines(est: JunctionSet, truth: JunctionSet, *, step: float, keep=None,
                est_vel: list | None = None, truth_prev: JunctionSet | None = None,
                dt: float = 1.0) -> dict:
    """Per-point position errors of `est` against `truth` (both one state), on the estimated
    lines resampled every `step`; `keep(points) -> bool mask` restricts the scored points (for
    example away from the box walls). With `est_vel` (velocities on est's original points)
    and `truth_prev`, also velocity errors against the truth's own interval velocity (the
    same matching applied to the truth lines, taken at the truth point closest to the
    estimate). Returns arrays and per-line records."""
    tk = {g: k for k, g in enumerate(truth.tl_grains)}
    tv_prev = {}
    if truth_prev is not None:
        tv_prev = {g: L for g, L in zip(truth_prev.tl_grains, truth_prev.lines)}
    pos, vel, lines = [], [], []
    for n, (g, L) in enumerate(zip(est.tl_grains, est.lines)):
        g = tuple(g)
        if g not in tk or len(L) < 2:
            continue
        TL = truth.lines[tk[g]]
        Lr = resample(L, step)
        m = keep(Lr) if keep is not None else np.ones(len(Lr), bool)
        d, q, _, _ = closest_on_polyline(Lr[m], TL)
        pos.append(d)
        rec = dict(grains=g, n=int(m.sum()), length=polyline_length(Lr), mean=float(d.mean())
                   if len(d) else np.nan)
        if m.sum() >= 2:
            Lm = Lr[m]
            sub = subline(TL, Lm[0], Lm[-1])
            sub = resample(sub, step) if polyline_length(sub) > step else sub
            rec["frechet"] = frechet(Lm, sub)
        else:
            rec["frechet"] = np.nan
        if est_vel is not None and g in tv_prev:
            V = est_vel[n]
            # velocities on the resampled points: from the nearest original point
            _, nn = cKDTree(L).query(Lr[m])
            ve = V[nn]
            M = tv_prev[g]
            dq, qq, s, t = closest_on_polyline(q, M)
            end = ((s == 0) & (t <= 0)) | ((s == len(M) - 2) & (t >= 1))
            Tt = tangents(TL)
            _, nt = cKDTree(TL).query(q)
            Tq = Tt[nt]
            vt = (q - qq) / dt
            vt = vt - (vt * Tq).sum(1, keepdims=True) * Tq
            ve = ve - (ve * Tq).sum(1, keepdims=True) * Tq
            ok = np.isfinite(ve).all(1) & ~end
            vel.append(np.linalg.norm(ve[ok] - vt[ok], axis=1))
            rec["vel_mean"] = float(vel[-1].mean()) if ok.any() else np.nan
        lines.append(rec)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    return dict(pos=cat(pos), vel=cat(vel), lines=lines)


def coverage(est: JunctionSet, truth: JunctionSet, *, step: float, tol: float, keep=None) -> float:
    """Share of the truth line length (resampled every `step`, restricted by `keep`) within
    `tol` of an estimated line of the same three grains."""
    by = {}
    for g, L in zip(est.tl_grains, est.lines):
        by.setdefault(tuple(g), []).append(L)
    hit = tot = 0
    for g, TL in zip(truth.tl_grains, truth.lines):
        P = resample(TL, step)
        if keep is not None:
            P = P[keep(P)]
        if not len(P):
            continue
        tot += len(P)
        best = np.full(len(P), np.inf)
        for L in by.get(tuple(g), []):
            if len(L) >= 2:
                best = np.minimum(best, closest_on_polyline(P, L)[0])
            elif len(L) == 1:
                best = np.minimum(best, np.linalg.norm(P - L[0], axis=1))
        hit += int((best <= tol).sum())
    return hit / tot if tot else np.nan


def score_quads(est: JunctionSet, truth: JunctionSet, est_qv=None, truth_prev=None, dt=1.0):
    """Position errors (and velocity errors against the truth secant) of matched quads."""
    tq = {g: p for g, p in zip(truth.qp_grains, truth.qp_position)}
    tp = {g: p for g, p in zip(truth_prev.qp_grains, truth_prev.qp_position)} if truth_prev \
        else {}
    pos, vel = [], []
    for n, (g, p) in enumerate(zip(est.qp_grains, est.qp_position)):
        g = tuple(g)
        if g not in tq:
            continue
        pos.append(float(np.linalg.norm(p - tq[g])))
        if est_qv is not None and g in tp and np.isfinite(est_qv[n]).all():
            vel.append(float(np.linalg.norm(est_qv[n] - (tq[g] - tp[g]) / dt)))
    return np.array(pos), np.array(vel)


# ====================================================================== face means
def face_mean_variants(points: np.ndarray, pair: np.ndarray, w: np.ndarray,
                       values: np.ndarray, fit: np.ndarray, support: np.ndarray,
                       min_fit: int = 12, max_cond: float = 1e3) -> dict:
    """Per face (pair): `interior` (weighted mean over fit points), `extrap` (linear field over
    the fit points in the face's own plane, evaluated at the weighted centroid of the support)
    and `whole` (weighted mean over the support). Faces with fewer than `min_fit` fit points,
    or whose fit is ill-conditioned (condition number above `max_cond`), keep the interior
    mean as `extrap` (flag `fallback`). Returns {pair: dict}."""
    out = {}
    fit = fit & np.isfinite(values) & (w > 0)
    support = support & (w > 0)
    up = np.unique(pair[support | fit], axis=0)
    for i, j in up.tolist():
        f = (pair[:, 0] == i) & (pair[:, 1] == j)
        ms, mf = f & support, f & fit
        rec = dict(n_fit=int(mf.sum()), n_support=int(ms.sum()),
                   w_fit=float(w[mf].sum()), w_support=float(w[ms].sum()),
                   interior=np.nan, extrap=np.nan, whole=np.nan, fallback=True)
        sv = ms & np.isfinite(values)
        if sv.any():
            rec["whole"] = float(np.average(values[sv], weights=w[sv]))
        if mf.any():
            rec["interior"] = float(np.average(values[mf], weights=w[mf]))
            rec["extrap"] = rec["interior"]
            if mf.sum() >= min_fit and ms.any():
                P = points[ms]
                cen = np.average(P, axis=0, weights=w[ms])
                _, _, vt = np.linalg.svd((P - cen) * np.sqrt(w[ms])[:, None],
                                         full_matrices=False)
                E = vt[:2].T
                uv = (points[mf] - cen) @ E
                A = np.concatenate([np.ones((len(uv), 1)), uv], 1)
                sw = np.sqrt(w[mf])
                Aw = A * sw[:, None]
                sv_ = np.linalg.svd(Aw / np.maximum(np.linalg.norm(Aw, axis=0), 1e-300),
                                    compute_uv=False)
                if sv_[-1] > 0 and sv_[0] / sv_[-1] <= max_cond:
                    coef = np.linalg.lstsq(Aw, values[mf] * sw, rcond=None)[0]
                    rec["extrap"] = float(coef[0])        # the field at the support centroid
                    rec["fallback"] = False
        out[(int(i), int(j))] = rec
    return out


def restricted_truth(truth, kind: str, seen: dict, radius: float) -> dict:
    """Truth face mean of `kind` ("curvature" or "displacement", from the truth triangles)
    over the triangles of each face whose centroid lies within `radius` of the points the
    estimator used there (`seen`: {pair: (N, 3) points in the sample frame}). NaN when no
    triangle qualifies."""
    m = truth.mesh
    cen = m.vertices[m.triangles].mean(1)
    area = m.tri_area()
    val = m.tri_curvature if kind == "curvature" else m.tri_displacement
    fidx = truth.faces.index()
    out = {}
    for p, P in seen.items():
        if p not in fidx or not len(P):
            continue
        sel = np.flatnonzero(m.tri_face == fidx[p])
        d, _ = cKDTree(P).query(cen[sel], distance_upper_bound=radius)
        ok = np.isfinite(d) & np.isfinite(val[sel])
        out[p] = float(np.average(val[sel][ok], weights=area[sel][ok])) if ok.any() else np.nan
    return out


def boundary_curvature(S) -> dict:
    """Face-mean curvature of a mesh from each face's boundary only ({pair: kappa, 1/mm}).

    For a surface patch F with unit normal n and outward conormal nu on its boundary,
    integral_F kappa n dA = integral_dF nu ds (kappa = k1 + k2, D-N23 sign), and on a
    triangle mesh the same holds exactly for the discrete (dihedral-angle) curvature: the
    interior edges cancel, so only the boundary edges of the face (triple lines and walls)
    and the conormals of their first-row triangles enter. The face mean is the component of
    that vector along the face's mean normal m over the projected area, sum(nu . m |e|) /
    sum(A_t n_t . m), which is exact for a face whose curvature is uncorrelated with n . m
    (close to exact for the nearly flat network faces)."""
    V = S.vertices
    out = {}
    for i, j in S.face_pairs():
        T = np.asarray(S.triangles[S.face_mask(i, j)], np.int64)
        if not len(T):
            continue
        a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        cr = np.cross(b - a, c - a)
        An = 0.5 * cr                                   # area times unit normal
        nt = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-300)
        m = An.sum(0)
        m /= np.linalg.norm(m)
        E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        tri = np.tile(np.arange(len(T)), 3)
        key = np.sort(E, 1)
        u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        bnd = cnt[inv.ravel()] == 1
        e = V[E[bnd, 1]] - V[E[bnd, 0]]                 # in the triangle's cyclic order
        nu = np.cross(e, nt[tri[bnd]])                  # outward conormal times |e|
        out[(int(i), int(j))] = float((nu @ m).sum() / (An @ m).sum())
    return out
