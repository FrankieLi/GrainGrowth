"""Triangle-level grain definition (the XDM++ order), for check V1.

XDM++ (`ReconstructVolume` + `GetConnectedComponents`) and the Ni driver
(`CMicVolume::DefineConnectivity`) join measured triangles first, then rasterize. Here:
triangles with confidence >= min_conf are nodes; edges join triangles that share an edge in
a layer, or sit at the same grid position in adjacent layers (Anneal0 layers share one
grid), when their misorientation is below max_mis. Components are grains. Grains are then
rasterized with the same pixel grid as ggm.voxelize, and the same hole fill and majority
filters are applied, so that only the order of operations differs.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mic import layer_files, read_mic
from .orient import euler_to_quat, misorientation_deg
from .voxelize import Volume, _per_slice_fill, majority_filter, rasterize_layer
from scipy import ndimage


def segment_triangles(folder, dz=0.004, pixel=0.004, min_conf=0.3, max_mis=0.5,
                      min_grain_tris=9, n_majority=2, like: Volume | None = None):
    files = layer_files(folder)
    mics = [read_mic(p) for _, p in files]
    keys, quats, layer_of, local = [], [], [], []
    for L, m in enumerate(mics):
        ok = m.conf >= min_conf
        s = m.side[0]
        h = s * np.sqrt(3) / 2
        i = np.rint(m.xy[:, 0] / (s / 2)).astype(np.int64)
        j = np.rint(m.xy[:, 1] / h).astype(np.int64)
        keys.append(np.stack([np.full(len(i), L), i, j, m.up.astype(np.int64)], 1)[ok])
        quats.append(euler_to_quat(m.euler[ok]))
        local.append(np.nonzero(ok)[0])
    K = np.concatenate(keys)
    Q = np.concatenate(quats)
    n = len(K)
    # hash keys
    def code(k):
        return ((k[:, 0] * 100003 + k[:, 1] + 50000) * 100003 + k[:, 2] + 50000) * 2 + k[:, 3]
    c = code(K)
    order = np.argsort(c)
    cs = c[order]

    def find(k):
        q = code(k)
        pos = np.searchsorted(cs, q)
        pos = np.clip(pos, 0, n - 1)
        hit = cs[pos] == q
        return np.where(hit, order[pos], -1)

    up = K[:, 3] == 1
    nb = []
    # in-plane: UP(i,j) touches DOWN(i,j), DOWN(i-1,j+1), DOWN(i+1,j+1)
    for di, dj in ((0, 0), (-1, 1), (1, 1)):
        t = K[up].copy()
        t[:, 1] += di
        t[:, 2] += dj
        t[:, 3] = 0
        nb.append((np.nonzero(up)[0], find(t)))
    # between layers: same position in the next layer
    t = K.copy()
    t[:, 0] += 1
    nb.append((np.arange(n), find(t)))
    rows, cols = [], []
    for a, b in nb:
        ok = b >= 0
        a, b = a[ok], b[ok]
        mis = misorientation_deg(Q[a], Q[b])
        keep = mis < max_mis
        rows.append(a[keep])
        cols.append(b[keep])
    r, cc = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), np.int8), (r, cc)), shape=(n, n))
    ncomp, comp = connected_components(g, directed=False)
    u, cnt = np.unique(comp, return_counts=True)
    big = u[cnt >= min_grain_tris]
    big = big[np.argsort(-cnt[np.isin(u, big)])]
    remap = np.zeros(ncomp, np.int32)
    remap[big] = np.arange(1, len(big) + 1)
    tri_grain = remap[comp]
    # rasterize on the same grid as the voxel reference
    nz, ny, nx = like.labels.shape
    _, y0, x0 = like.origin
    xs = x0 + pixel * np.arange(nx)
    ys = y0 + pixel * np.arange(ny)
    lab = np.zeros((nz, ny, nx), np.int32)
    data = np.zeros((nz, ny, nx), bool)
    start = 0
    for L, m in enumerate(mics):
        nL = len(local[L])
        g_of_local = np.zeros(len(m.conf), np.int32)
        g_of_local[local[L]] = tri_grain[start:start + nL]
        start += nL
        idx, _ = rasterize_layer(m, xs, ys, min_conf)
        okp = idx >= 0
        lab[L][okp] = g_of_local[idx[okp]]
        data[L] = okp
    sample = _per_slice_fill(data)
    holes = sample & (lab == 0)
    if holes.any():
        _, (iz, iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        lab[holes] = lab[iz[holes], iy[holes], ix[holes]]
    for _ in range(n_majority):
        lab = majority_filter(lab, sample)
    return lab, ncomp, len(big)
