"""Measurements on a Network for verification (step T1v): dihedral angles along triple
lines, mean width and triple-line length per grain (MacPherson-Srolovitz), wall contact
angles. Nothing here feeds back into the tracker.

Angles are in degrees. A grain's dihedral angle at a triple line is the angle between the
conormals (in-face unit vectors perpendicular to the line) of its two faces there.
"""
from __future__ import annotations

import numpy as np

from .network import Network, cross


def herring_angles(g_a: float, g_b: float, g_c: float) -> np.ndarray:
    """Dihedral angles (degrees) opposite the faces with energies g_a, g_b, g_c at a triple
    line in equilibrium: gamma_k / sin(theta_k) equal for the three (Herring, no torques)."""
    g = np.array([g_a, g_b, g_c], float)
    out = np.empty(3)
    for k in range(3):
        a, b, c = g[k], g[(k + 1) % 3], g[(k + 2) % 3]
        out[k] = np.degrees(np.arccos((a * a - b * b - c * c) / (2 * b * c)))
    return out


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def junction_angles(net: Network, X: np.ndarray, radius: float | None = None,
                    skip_ends: int = 2) -> dict:
    """Dihedral angles along every triple line.

    For each interior vertex of a triple-line chain and each of its three faces, the face
    normal at the line comes from a quadratic height fit through the vertex over the face's
    vertices within `radius` (default 2.5 mean edges), so the angle is the one at the line,
    not the one of the first row of triangles (which sits half a row away on a curved face).
    The first and last `skip_ends` vertices of a chain are left out: next to a quadruple
    point or a wall the fit reaches across faces bounded on two sides and is less accurate.
    Returns arrays over (chain vertex, grain): `chain`, `vertex`, `grain`, `opposite_face`
    (the face not bounding that grain), `angle` (fitted) and `angle_row1` (from the corner
    normals of the first row)."""
    if radius is None:
        e = X[net.edges[:, 0]] - X[net.edges[:, 1]]
        radius = 2.5 * float(np.linalg.norm(e, axis=1).mean())
    from scipy.spatial import cKDTree
    F = len(net.pairs)
    nc = net.geometry(X).nc
    corner_of = {}
    for c, (v, f) in enumerate(zip(net.corner_v, net.corner_f)):
        corner_of[(int(v), int(f))] = c
    face_verts = [np.unique(net.tris[net.tri_face == f]) for f in range(F)]
    trees = [cKDTree(X[fv]) for fv in face_verts]
    pair_id = {tuple(p): f for f, p in enumerate(net.pairs)}
    out = dict(chain=[], vertex=[], grain=[], opposite_face=[], angle=[], angle_row1=[])
    for k, (grains, chain) in enumerate(net.chains()):
        if len(grains) != 3 or len(chain) < 2 * skip_ends + 1:
            continue
        g = sorted(grains)
        faces = [pair_id[(g[0], g[1])], pair_id[(g[0], g[2])], pair_id[(g[1], g[2])]]
        closed = chain[0] == chain[-1]
        idx = range(len(chain) - 1) if closed else range(skip_ends, len(chain) - skip_ends)
        for q in idx:
            v = chain[q]
            a = chain[-2] if (closed and q == 0) else chain[q - 1]
            b = chain[q + 1]
            t = _unit(X[b] - X[a])
            con, con1 = {}, {}
            for f in faces:
                n0 = nc[corner_of[(int(v), f)]]
                b0 = _unit(np.cross(n0, t))
                near = face_verts[f][trees[f].query_ball_point(X[v], radius)]
                d = X[near[near != v]] - X[v]
                if (d @ b0).sum() < 0:
                    b0 = -b0
                con1[f] = b0
                if len(d) >= 7:
                    ua, ub, w = d @ t, d @ b0, d @ n0
                    A = np.stack([ua, ub, ua * ua, ua * ub, ub * ub], 1)
                    coef = np.linalg.lstsq(A, w, rcond=None)[0]
                    con[f] = _unit(b0 + coef[1] * n0)
                else:
                    con[f] = b0
            for grain in g:
                fa, fb = [f for f in faces if grain in net.pairs[f]]
                opp = [f for f in faces if grain not in net.pairs[f]][0]
                for key, cc in (("angle", con), ("angle_row1", con1)):
                    out[key].append(np.degrees(np.arccos(np.clip(cc[fa] @ cc[fb], -1, 1))))
                out["chain"].append(k)
                out["vertex"].append(int(v))
                out["grain"].append(grain)
                out["opposite_face"].append(opp)
    return {k: np.array(v) for k, v in out.items()}


def grain_surface(net: Network, grain: int):
    """Triangles of the grain's boundary, wound so the right-hand normal points out of the
    grain, and the face of each."""
    sign = np.where(net.pairs[:, 0] == grain, 1, np.where(net.pairs[:, 1] == grain, -1, 0))
    sel = np.flatnonzero(sign[net.tri_face] != 0)
    tris = net.tris[sel].copy()
    flip = sign[net.tri_face[sel]] < 0
    tris[flip] = tris[flip][:, ::-1]
    return tris, net.tri_face[sel]


def mean_width(net: Network, X: np.ndarray) -> dict:
    """Per grain (aligned with net.grain_ids), on the triangle mesh:

    - `two_pi_L`: 2 pi times the MacPherson-Srolovitz mean width L (L = 4 R for a sphere),
      the sum over the edges of the grain's surface of length times signed exterior dihedral
      angle. An edge on a box wall counts with (exterior angle to the wall - pi / 2), which
      is the share of the grain in its mirror image across the wall (zero at a right-angle
      contact), so a grain cut by walls is treated as a piece of its mirror-extended body.
    - `curv`: the part from edges inside faces, the discrete integral of the mean curvature
      (positive for a convex grain);
    - `tl_turn`: the part from triple-line edges; `wall_turn`: the part from wall edges;
    - `E`: total length of the grain's triple lines;
    - `wall_angle_dev`: length-weighted RMS of (contact angle - 90 degrees) on wall edges.
    """
    V = len(X)
    n_g = len(net.grain_ids)
    res = {k: np.zeros(n_g) for k in ("two_pi_L", "curv", "tl_turn", "wall_turn", "E",
                                      "wall_angle_dev")}
    for q, grain in enumerate(net.grain_ids):
        tris, tf = grain_surface(net, int(grain))
        p = X[tris]
        n = _unit(cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
        ha = tris.ravel()
        hb = tris[:, [1, 2, 0]].ravel()
        ht = np.repeat(np.arange(len(tris)), 3)
        key, twin = ha * V + hb, hb * V + ha
        order = np.argsort(key)
        pos = np.searchsorted(key[order], twin)
        pos = np.minimum(pos, len(key) - 1)
        has = key[order][pos] == twin
        other = order[pos]
        # interior edges, each once
        m = has & (ha < hb)
        t1, t2 = ht[m], ht[other[m]]
        d = X[hb[m]] - X[ha[m]]
        ln = np.linalg.norm(d, axis=1)
        d = d / ln[:, None]
        beta = np.arctan2(np.einsum("ij,ij->i", cross(n[t1], n[t2]), d),
                          np.einsum("ij,ij->i", n[t1], n[t2]))
        same = tf[t1] == tf[t2]
        res["curv"][q] = (ln * beta)[same].sum()
        res["tl_turn"][q] = (ln * beta)[~same].sum()
        res["E"][q] = ln[~same].sum()
        # wall edges
        m = ~has
        if m.any():
            a, b, t1 = ha[m], hb[m], ht[m]
            both = net.wall[a] & net.wall[b]
            lo_side = np.abs(X[a] - net.lo) < np.abs(X[a] - net.hi)
            ax = np.argmax(both, axis=1)
            w = np.zeros((len(a), 3))
            w[np.arange(len(a)), ax] = np.where(lo_side[np.arange(len(a)), ax], -1.0, 1.0)
            ln = np.linalg.norm(X[b] - X[a], axis=1)
            dev = np.arccos(np.clip(np.einsum("ij,ij->i", n[t1], w), -1, 1)) - np.pi / 2
            res["wall_turn"][q] = (ln * dev).sum()
            res["wall_angle_dev"][q] = np.degrees(np.sqrt((ln * dev ** 2).sum() / ln.sum()))
        res["two_pi_L"][q] = res["curv"][q] + res["tl_turn"][q] + res["wall_turn"][q]
    return res


def ms_rate(net: Network, X: np.ndarray, m_gamma: float) -> dict:
    """MacPherson-Srolovitz volume rate per grain, dV/dt = -2 pi M gamma (L - E / 6), with L
    and E measured on the mesh (`mean_width`), for one M gamma on every face. Also returns
    `curv_rate` = -M gamma * (discrete integral of the mean curvature), the rate the faces
    alone ask for; the two agree when the triple lines sit at 120 degrees and the wall
    contacts at 90."""
    mw = mean_width(net, X)
    rate = -m_gamma * (mw["two_pi_L"] - np.pi / 3 * mw["E"])
    return dict(mw, ms_rate=rate, curv_rate=-m_gamma * mw["curv"],
                scale=2 * np.pi * m_gamma * np.maximum(mw["two_pi_L"] / (2 * np.pi),
                                                       mw["E"] / 6))
