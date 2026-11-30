"""Fine label grid from a boundary network (D-20261130-N24: fine labels next to the mesh).

Scanline voxelization. Rays along x through every (z, y) voxel-centre line are intersected
with the triangles. A triangle of face (i, j) crossed along its normal takes the ray from
grain i into grain j, so the labels along a crossed ray follow from its crossings alone.
Rays that cross nothing lie in one grain; their label is found on the plane of the first
voxel layer, where in-plane rays along y and z give barriers between neighbouring voxels and
connected regions between barriers share one label.

Each voxel gets the label of the mesh at its centre, exactly (no nearest-vertex or
distance approximation). Ties on shared triangle edges are broken by a canonical edge rule,
so a ray through a mesh edge is counted once.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

_JIT = (0.6180339887e-9, 0.4142135623e-9, 0.7320508075e-9)   # fractions of a voxel


def _edge_fn(P, a, b, pu, pv):
    """Edge function of p against edge a -> b, antisymmetric to the last bit in (a, b)."""
    swap = a > b
    lo, hi = np.where(swap, b, a), np.where(swap, a, b)
    e = (P[hi, 0] - P[lo, 0]) * (pv - P[lo, 1]) - (P[hi, 1] - P[lo, 1]) * (pu - P[lo, 0])
    return np.where(swap, -e, e), ~swap


def crossings(X, tris, axis, u, v):
    """Intersections of rays along `axis` with triangles.

    The rays pass through (u[a], v[b]) on axes (axis+1) % 3 and (axis+2) % 3. Returns
    (iu, iv, depth, tri, forward): forward is True where the triangle's orientation normal has
    a positive component along the ray.
    """
    ua, va = (axis + 1) % 3, (axis + 2) % 3
    P = X[:, [ua, va]]
    D = X[:, axis]
    u, v = np.asarray(u, float), np.asarray(v, float)

    def rng(c, g):
        if len(g) == 1:
            ok = (c.min(1) <= g[0]) & (c.max(1) >= g[0])
            return np.zeros(len(c), np.int64), ok.astype(np.int64)
        d = g[1] - g[0]
        i0 = np.clip(np.ceil((c.min(1) - g[0]) / d).astype(np.int64), 0, len(g))
        i1 = np.clip(np.floor((c.max(1) - g[0]) / d).astype(np.int64), -1, len(g) - 1)
        return i0, np.maximum(i1 - i0 + 1, 0)
    u0, nu = rng(P[tris, 0], u)
    v0, nv = rng(P[tris, 1], v)
    n = nu * nv
    tri = np.repeat(np.arange(len(tris)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    iu = u0[tri] + k // nv[tri]
    iv = v0[tri] + k % nv[tri]
    pu, pv = u[iu], v[iv]
    t = tris[tri]
    e01, c01 = _edge_fn(P, t[:, 0], t[:, 1], pu, pv)
    e12, c12 = _edge_fn(P, t[:, 1], t[:, 2], pu, pv)
    e20, c20 = _edge_fn(P, t[:, 2], t[:, 0], pu, pv)
    a2 = e01 + e12 + e20
    fwd = a2 > 0
    s = np.where(fwd, 1.0, -1.0)
    inside = np.ones(len(tri), bool)
    for e, c in ((e01, c01), (e12, c12), (e20, c20)):
        es = e * s
        inside &= (es > 0) | ((es == 0) & c)
    inside &= np.abs(a2) > 0
    tri, iu, iv, fwd = tri[inside], iu[inside], iv[inside], fwd[inside]
    t = t[inside]
    depth = (e12[inside] * D[t[:, 0]] + e20[inside] * D[t[:, 1]] + e01[inside] * D[t[:, 2]]) \
        / a2[inside]
    return iu, iv, depth, tri, fwd


def _from_to(pairs, tri_face, tri, fwd):
    p = pairs[tri_face[tri]]
    return np.where(fwd, p[:, 0], p[:, 1]), np.where(fwd, p[:, 1], p[:, 0])


def rasterize(X, tris, tri_face, pairs, lo, hi, spacing, dtype=np.int16):
    """Label grid of the box [lo, hi] at `spacing` (scalar or (dz, dy, dx)), voxel centres at
    lo + spacing / 2 + spacing * index. Returns (labels, spacing (3,), origin (3,), info)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    sp = np.broadcast_to(np.asarray(spacing, float), (3,)).copy()
    shape = np.maximum(1, np.round((hi - lo) / sp).astype(int))
    org = lo + sp / 2
    cz, cy, cx = (org[k] + sp[k] * (np.arange(shape[k]) + _JIT[k]) for k in range(3))
    nz, ny, nx = (int(s) for s in shape)
    pairs = np.asarray(pairs)
    if pairs.max() > np.iinfo(dtype).max:
        raise ValueError("labels do not fit the requested dtype")
    info = {}
    # rays along x: u = z, v = y
    iz, iy, depth, tri, fwd = crossings(X, tris, 2, cz, cy)
    frm, to = _from_to(pairs, tri_face, tri, fwd)
    col = iz * ny + iy
    o = np.lexsort((depth, col))
    col, depth, frm, to = col[o], depth[o], frm[o], to[o]
    same = col[1:] == col[:-1]
    info["chain_breaks"] = int((same & (frm[1:] != to[:-1])).sum())
    lab = np.zeros((nz, ny, nx), dtype)
    flat = lab.reshape(nz * ny, nx)
    first = np.r_[True, ~same] if len(col) else np.zeros(0, bool)
    flat[col[first], 0] = frm[first]
    kx = np.clip(np.floor((depth - cx[0]) / sp[2]).astype(np.int64) + 1, 0, nx)
    last = np.r_[(col[1:] != col[:-1]) | (kx[1:] != kx[:-1]), True] if len(col) else first
    m = last & (kx < nx)
    flat[col[m], kx[m]] = to[m]
    ar = np.arange(nx, dtype=np.int32)
    for z in range(nz):                                   # forward fill along x
        blk = lab[z]
        idx = np.maximum.accumulate(np.where(blk > 0, ar, 0), axis=1)
        lab[z] = np.take_along_axis(blk, idx, axis=1)
    plane = lab[:, :, 0].astype(np.int64)
    unknown = plane == 0
    info["uncrossed_columns"] = int(unknown.sum())
    if unknown.any():
        seed = plane.copy()
        node = np.arange(nz * ny).reshape(nz, ny)
        # in-plane rays along y (axis 1): u = x (one value), v = z
        _, jz, d, tri, fwd = crossings(X, tris, 1, cx[:1], cz)
        by = np.zeros((nz, ny + 1), bool)
        _plane_seeds(seed, by, jz, d, cy[0], sp[1], *_from_to(pairs, tri_face, tri, fwd), 1)
        # in-plane rays along z (axis 0): u = y, v = x (one value)
        jy, _, d, tri, fwd = crossings(X, tris, 0, cy, cx[:1])
        bz = np.zeros((ny, nz + 1), bool)
        _plane_seeds(seed, bz, jy, d, cz[0], sp[0], *_from_to(pairs, tri_face, tri, fwd), 0)
        ey = ~by[:, 1:ny]
        ez = ~bz[:, 1:nz].T
        r = np.concatenate([node[:, :-1][ey], node[:-1, :][ez]])
        c = np.concatenate([node[:, 1:][ey], node[1:, :][ez]])
        g = sparse.coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(nz * ny,) * 2)
        ncomp, comp = connected_components(g, directed=False)
        s = seed.ravel()
        hi_l = np.zeros(ncomp, np.int64)
        np.maximum.at(hi_l, comp, s)
        lo_l = np.full(ncomp, np.iinfo(np.int64).max)
        np.minimum.at(lo_l, comp[s > 0], s[s > 0])
        info["region_conflicts"] = int(((lo_l != hi_l) & (hi_l > 0)).sum())
        fill = hi_l[comp].reshape(nz, ny)
        if (fill[unknown] == 0).any():
            raise ValueError("label voxelization: a region of the seed plane has no label")
        lab[unknown] = fill[unknown][:, None].astype(dtype)
    return lab, sp, org, info


def _plane_seeds(seed, barrier, line, depth, c0, step, frm, to, axis):
    """Barriers and seed labels from in-plane crossings. `line` indexes the rays; the ray
    coordinate is `axis` of `seed` (1: along y with line = iz; 0: along z with line = iy)."""
    n = seed.shape[axis]
    k = np.clip(np.floor((depth - c0) / step).astype(np.int64) + 1, 0, n)
    barrier[line, k] = True
    o = np.argsort(depth, kind="stable")

    def put(sel, kk, val):
        if axis == 1:
            seed[line[sel], kk] = val
        else:
            seed[kk, line[sel]] = val
    a = o[k[o] < n]                      # ascending: the last crossing before a voxel wins
    cur = seed[line[a], k[a]] if axis == 1 else seed[k[a], line[a]]
    a = a[cur == 0]
    put(a, k[a], to[a])
    d = o[::-1]
    d = d[k[d] >= 1]                     # descending: the first crossing after a voxel wins
    cur = seed[line[d], k[d] - 1] if axis == 1 else seed[k[d] - 1, line[d]]
    d = d[cur == 0]
    put(d, k[d] - 1, frm[d])
