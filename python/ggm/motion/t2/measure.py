"""Groundtruth measurements on the fine fields of the T2 simulator.

Everything is computed from the simulator's fraction fields smoothed with one fixed Gaussian
(std `s_m` voxels, default 2), with spectral (exact) derivatives on each grain's padded box:

- faces: every voxel face between two labels gets the local unit normal and curvature of the
  level set of psi = B_i - B_j (B = smoothed fraction field), which continues the (i, j)
  interface smoothly past its triple lines. Area = sum of 1 / |n|_1 over the voxel faces
  (the L1 correction of the naive count, D-N21); curvature = area-weighted mean of
  kappa = div(grad psi / |grad psi|) over the voxel faces where no third grain is felt
  (B_i + B_j > 1 - eps_valid). Signs follow D-N23.
- grains: mean width L (MacPherson-Srolovitz) = (1 / 2 pi) * integral of the mean curvature
  of the smoothed grain surface, taken over all level sets of B_i (coarea), and triple-line
  length E from the grid edges where three labels meet.
- junction angles: face normals extrapolated linearly in the distance to the triple line.

Lengths in voxels unless a `dx` is applied by the caller.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.fft as sfft

from .sim import ThresholdDynamics

EPS_VALID = 0.03
_STEPS = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]     # (axis, sign) of direction d


def _fields(sim: ThresholdDynamics, j: int, s_m: float, pad: int, hessian: bool = True):
    """Smoothed fraction field of grain j on its padded box and its derivatives."""
    ex = sim.extract(j, pad)
    if ex is None:
        return None
    u, idx, _, _ = ex
    shp = u.shape
    fs = sim._fft_shape(shp)
    k = [2 * np.pi * sfft.fftfreq(fs[0]), 2 * np.pi * sfft.fftfreq(fs[1]),
         2 * np.pi * sfft.rfftfreq(fs[2])]
    kk = [k[0][:, None, None], k[1][None, :, None], k[2][None, None, :]]
    F = sfft.rfftn(u, s=fs) * sim._tfs(fs, s_m)

    def inv(X):
        return sfft.irfftn(X, s=fs)[:shp[0], :shp[1], :shp[2]]

    B = inv(F)
    g = [inv(1j * kk[a] * F) for a in range(3)]
    H = {}
    if hessian:
        for a in range(3):
            for b in range(a, 3):
                H[(a, b)] = inv(-(kk[a] * kk[b]) * F)
    return u, idx, B, g, H


def _kappa(g, H):
    """div(grad B / |grad B|) from gradient components g[a] and Hessian H[(a, b)], a <= b."""
    g2 = g[0] ** 2 + g[1] ** 2 + g[2] ** 2
    tr = H[(0, 0)] + H[(1, 1)] + H[(2, 2)]
    gHg = (g[0] ** 2 * H[(0, 0)] + g[1] ** 2 * H[(1, 1)] + g[2] ** 2 * H[(2, 2)]
           + 2 * (g[0] * g[1] * H[(0, 1)] + g[0] * g[2] * H[(0, 2)] + g[1] * g[2] * H[(1, 2)]))
    return g2, tr, gHg


def _grain_pass(args):
    sim, j, s_m, pad, eps_l, records = args
    r = _fields(sim, j, s_m, pad)
    if r is None:
        return j, None
    u, idx, B, g, H = r
    g2, tr, gHg = _kappa(g, H)
    # mean width: integral over the levels eps_l < B < 1 - eps_l of the total mean curvature
    band = (B > eps_l) & (B < 1 - eps_l) & (g2 > 1e-12)
    width = float(-((g2[band] * tr[band] - gHg[band]) / g2[band]).sum()) / (1 - 2 * eps_l)
    area_tv = float(np.sqrt(g2[band]).sum()) / (1 - 2 * eps_l)
    if not records:
        return j, (width, area_tv)
    lin = sim.lin_index(idx)
    own = sim.l1.reshape(-1)[lin] == j
    vals = np.stack([B, g[0], g[1], g[2], H[(0, 0)], H[(1, 1)], H[(2, 2)],
                     H[(0, 1)], H[(0, 2)], H[(1, 2)]], -1)
    ko, vo, kf, vf = [], [], [], []
    for d, (ax, sg) in enumerate(_STEPS):
        nb = np.roll(own, -sg, axis=ax)              # owner flag of the voxel at x + e_d
        m = own & ~nb
        ko.append(lin[m] * 6 + d)
        vo.append(vals[m])
        m = ~own & nb
        kf.append(lin[m] * 6 + d)
        vf.append(vals[m])
    return j, (np.concatenate(ko), np.concatenate(vo), np.concatenate(kf), np.concatenate(vf),
               width, area_tv)


def face_records(sim: ThresholdDynamics, s_m: float = 2.0, eps_l: float = 0.01) -> dict:
    """One record per (boundary voxel x, direction d to a neighbour of another label).

    Returns arrays: `vox` (linear index of x), `d`, `own` = label of x, `nb` = label of the
    neighbour, `n` (unit normal own -> nb from psi = B_own - B_nb), `kappa` (curvature of
    psi's level set at x, positive when the centre of curvature is on the neighbour's side),
    `pure` = B_own + B_nb, plus per-grain `width` (2 pi L, voxels) and `area_tv`."""
    pad = int(np.ceil(3.3 * s_m)) + 2
    grains = np.flatnonzero(sim.alive)
    width = np.zeros(sim.G + 1)
    area_tv = np.zeros(sim.G + 1)
    ko, vo, kf, vf = [], [], [], []
    with ThreadPoolExecutor(sim.workers) as ex:
        for k0 in range(0, len(grains), 48):
            for j, res in ex.map(_grain_pass, [(sim, int(j), s_m, pad, eps_l, True)
                                               for j in grains[k0:k0 + 48]]):
                if res is None:
                    continue
                ko.append(res[0]); vo.append(res[1]); kf.append(res[2]); vf.append(res[3])
                width[j], area_tv[j] = res[4], res[5]
    ko, kf = np.concatenate(ko), np.concatenate(kf)
    vo, vf = np.concatenate(vo), np.concatenate(vf)
    so, sf_ = np.argsort(ko, kind="stable"), np.argsort(kf, kind="stable")
    ko, vo, kf, vf = ko[so], vo[so], kf[sf_], vf[sf_]
    if len(ko) != len(kf) or not np.array_equal(ko, kf):
        common, io, i_f = np.intersect1d(ko, kf, return_indices=True)
        ko, vo, vf = common, vo[io], vf[i_f]
    vox, d = ko // 6, (ko % 6).astype(np.int8)
    l1 = sim.l1.reshape(-1)
    own = l1[vox].astype(np.int64)
    coords = np.array(np.unravel_index(vox, sim.shape))
    nbc = coords.copy()
    for dd, (ax, sg) in enumerate(_STEPS):
        m = d == dd
        nbc[ax, m] = (nbc[ax, m] + sg) % sim.shape[ax]
    nb = l1[np.ravel_multi_index(nbc, sim.shape)].astype(np.int64)
    dv = (vo - vf).astype(float)
    g = [dv[:, 1], dv[:, 2], dv[:, 3]]
    H = {(0, 0): dv[:, 4], (1, 1): dv[:, 5], (2, 2): dv[:, 6],
         (0, 1): dv[:, 7], (0, 2): dv[:, 8], (1, 2): dv[:, 9]}
    g2, tr, gHg = _kappa(g, H)
    gn = np.sqrt(np.maximum(g2, 1e-30))
    n = -np.stack(g, 1) / gn[:, None]
    kappa = (g2 * tr - gHg) / gn ** 3
    return dict(vox=vox, d=d, own=own, nb=nb, n=n, kappa=kappa,
                pure=(vo[:, 0] + vf[:, 0]).astype(float), coords=coords.T,
                width=width, area_tv=area_tv)


def face_table(sim: ThresholdDynamics, rec: dict, eps_valid: float = EPS_VALID) -> dict:
    """Per-face (i < j) area, mean curvature, mean normal from the records (voxel units)."""
    G1 = sim.G + 1
    i, j = np.minimum(rec["own"], rec["nb"]), np.maximum(rec["own"], rec["nb"])
    sign = np.where(rec["own"] < rec["nb"], 1.0, -1.0)
    code = i * G1 + j
    pairs, inv = np.unique(code, return_inverse=True)
    w = 0.5 / np.abs(rec["n"]).sum(1)
    valid = rec["pure"] > 1 - eps_valid
    nf = len(pairs)
    area = np.bincount(inv, w, nf)
    naive = 0.5 * np.bincount(inv, minlength=nf)
    aval = np.bincount(inv, w * valid, nf)
    ksum = np.bincount(inv, w * valid * sign * rec["kappa"], nf)
    kall = np.bincount(inv, w * sign * rec["kappa"], nf)
    nm = np.stack([np.bincount(inv, w * sign * rec["n"][:, a], nf) for a in range(3)], 1)
    nn = np.linalg.norm(nm, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = np.where(aval > 0, ksum / aval, np.nan)
        plane = np.where(nn > 0, nm / nn, np.nan)
    return dict(pair=np.stack([pairs // G1, pairs % G1], 1), area=area, naive=naive,
                kappa=kappa, kappa_all=kall / area, valid_frac=aval / area, plane=plane)


# ---------------------------------------------------------------------- triple lines
def triple_plaquettes(lab: np.ndarray) -> dict:
    """Grid edges whose four voxels carry three or four different labels (periodic).

    Returns `pos` (edge centre, voxel coordinates where voxel k spans [k, k+1]), `axis` (the
    edge direction), `labels` (k, 4) sorted, with a repeat where only three differ, and
    `sign`: +1 when the three labels in increasing order turn right-handed about the +axis
    direction, -1 when left-handed, 0 where the order is ambiguous (the repeated label sits
    on both diagonal voxels) or four labels meet."""
    pos, axis, labs, sign = [], [], [], []
    for ax in range(3):
        a1, a2 = [b for b in range(3) if b != ax]
        q1 = np.roll(lab, -1, a1)
        q2 = np.roll(lab, -1, a2)
        q3 = np.roll(q1, -1, a2)
        m = np.flatnonzero(((lab != q1) | (lab != q2) | (lab != q3)).ravel())
        cyc = np.stack([lab.ravel()[m], q1.ravel()[m], q3.ravel()[m], q2.ravel()[m]],
                       1).astype(np.int64)                 # around the edge, a1 towards a2
        q = np.sort(cyc, 1)
        nd = 1 + (np.diff(q, axis=1) != 0).sum(1)
        keep = nd >= 3
        cyc, q, nd = cyc[keep], q[keep], nd[keep]
        # drop the second voxel of the adjacent equal pair, leaving the three labels in order
        same = cyc == np.roll(cyc, -1, axis=1)
        sg = np.zeros(len(cyc))
        ok = (nd == 3) & (same.sum(1) == 1)
        k = same[ok].argmax(1)
        c3 = np.stack([np.take_along_axis(cyc[ok], ((k + 1 + s) % 4)[:, None], 1)[:, 0]
                       for s in range(3)], 1)
        r = c3.argmin(1)
        nxt = np.take_along_axis(c3, ((r + 1) % 3)[:, None], 1)[:, 0]
        prv = np.take_along_axis(c3, ((r + 2) % 3)[:, None], 1)[:, 0]
        sg[ok] = np.where(nxt < prv, 1.0, -1.0) * (-1.0 if ax == 1 else 1.0)
        c = np.array(np.unravel_index(m[keep], lab.shape), float).T
        c[:, a1] += 1.0
        c[:, a2] += 1.0
        c[:, ax] += 0.5
        pos.append(c)
        axis.append(np.full(keep.sum(), ax))
        labs.append(q)
        sign.append(sg)
    return dict(pos=np.concatenate(pos), axis=np.concatenate(axis),
                labels=np.concatenate(labs), sign=np.concatenate(sign))


def triple_lengths(tp: dict, n_labels: int, shape, cell: int = 6) -> dict:
    """Triple-line length per triple and per grain (voxels).

    A line with unit tangent t crosses t_d edges along axis d per unit length, counted with
    the sign of `triple_plaquettes`, so the signed counts of a piece of line add up to the
    vector c between its ends and digital jitter cancels. Pieces are the coarse cells of side
    `cell` voxels; the length of a piece is c . t with t the unit vector of the summed c of
    the piece and its 26 neighbour cells (same triple). Projecting on a tangent from a wider
    neighbourhood keeps the end-point noise of a piece from adding to its length (the plain
    norm of c is biased up by 1% to 5%). Edges with four labels count 1 voxel for each of
    their grains."""
    lab = tp["labels"]
    nd = 1 + (np.diff(lab, axis=1) != 0).sum(1)
    three = nd == 3
    l3 = lab[three]
    t = np.stack([l3[:, 0], np.where(l3[:, 1] == l3[:, 0], l3[:, 2], l3[:, 1]), l3[:, 3]], 1)
    G1 = n_labels + 1
    tcode = (t[:, 0] * G1 + t[:, 1]) * G1 + t[:, 2]
    cells = (tp["pos"][three] // cell).astype(np.int64)
    nc = np.array([int(np.ceil(s / cell)) for s in shape])
    cells %= nc
    ncell = int(nc.prod())
    key = tcode * ncell + (cells[:, 0] * nc[1] + cells[:, 1]) * nc[2] + cells[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    sg = tp["sign"][three]
    vec = np.stack([np.bincount(inv, sg * (tp["axis"][three] == a), len(uk))
                    for a in range(3)], 1)
    ut, uc = uk // ncell, uk % ncell
    cz, cy, cx = uc // (nc[1] * nc[2]), (uc // nc[2]) % nc[1], uc % nc[2]
    tang = np.zeros_like(vec)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                k2 = ut * ncell + (((cz + dz) % nc[0]) * nc[1] + (cy + dy) % nc[1]) * nc[2] \
                    + (cx + dx) % nc[2]
                j = np.searchsorted(uk, k2)
                j[j >= len(uk)] = 0
                hit = uk[j] == k2
                tang[hit] += vec[j[hit]]
    tn = np.linalg.norm(tang, axis=1, keepdims=True)
    seg = np.abs((vec * tang).sum(1)) / np.maximum(tn[:, 0], 1e-30)
    triples, tinv = np.unique(ut, return_inverse=True)
    length = np.bincount(tinv.ravel(), seg, len(triples))
    tg = np.stack([triples // (G1 * G1), (triples // G1) % G1, triples % G1], 1)
    E = np.zeros(G1)
    for c in range(3):
        E += np.bincount(tg[:, c], length, G1)
    four = lab[nd == 4]
    for c in range(4):
        E += np.bincount(four[:, c], minlength=G1)
    return dict(triples=tg, length=length, E=E, n_four=int(len(four)))


# ---------------------------------------------------------------------- MacPherson-Srolovitz
def mean_widths(sim: ThresholdDynamics, s_m: float, eps_l: float = 0.01) -> np.ndarray:
    """2 pi L per grain (voxels) at smoothing s_m: the total mean curvature of the smoothed
    grain surface averaged over the level sets eps_l < B < 1 - eps_l."""
    pad = int(np.ceil(3.3 * s_m)) + 2
    grains = np.flatnonzero(sim.alive)
    out = np.zeros(sim.G + 1)
    with ThreadPoolExecutor(sim.workers) as ex:
        for j, res in ex.map(_grain_pass, [(sim, int(j), s_m, pad, eps_l, False)
                                           for j in grains]):
            if res is not None:
                out[j] = res[0]
    return out


def ms_terms(sim: ThresholdDynamics, s1: float = 1.0, s2: float = 2.0, cell: int = 6) -> dict:
    """Mean width L and triple-line length E per grain (voxels) for MacPherson-Srolovitz,
    dV/dt = -2 pi m (L - E / 6). Smoothing rounds the grain's corners and lowers L linearly
    in s (a cube loses 4.6% per voxel of s), so L is extrapolated to s = 0 from s1 and s2."""
    w1, w2 = mean_widths(sim, s1), mean_widths(sim, s2)
    L1, L2 = w1 / (2 * np.pi), w2 / (2 * np.pi)
    L = L1 + (L1 - L2) * s1 / (s2 - s1)
    tl = triple_lengths(triple_plaquettes(sim.l1), sim.G, sim.shape, cell)
    return dict(L=L, L_s1=L1, L_s2=L2, E=tl["E"], triples=tl)


# ---------------------------------------------------------------------- junction angles
def junction_angles(sim: ThresholdDynamics, rec: dict, tp: dict, r_max: float = 10.0,
                    cell: int = 8, eps_valid: float = EPS_VALID, min_pts: int = 12,
                    min_span: float = 3.0) -> dict:
    """Dihedral angles (degrees) at triple lines, one set per piece of line (coarse cell).

    Each voxel-face record that feels no third grain is tied to the nearest triple-line edge
    within r_max voxels; where the edge's triple holds the record's two grains, the record
    gives that face's normal at distance r from the line. Per piece of line and face the
    normal is fitted linearly in r and read at r = 0 (the faces are curved and the smoothed
    normal is not usable next to the line). Angles: for the triple (t0 < t1 < t2), theta_k is
    the dihedral angle inside grain t_k. Returns arrays over pieces: `triple` (n, 3), `angle`
    (n, 3), `npts` (n, 3)."""
    from scipy.spatial import cKDTree
    lab = tp["labels"]
    nd = 1 + (np.diff(lab, axis=1) != 0).sum(1)
    three = nd == 3
    l3 = lab[three]
    tri = np.stack([l3[:, 0], np.where(l3[:, 1] == l3[:, 0], l3[:, 2], l3[:, 1]), l3[:, 3]], 1)
    shape = np.array(sim.shape, float)
    pos = tp["pos"][three] % shape
    tree = cKDTree(pos, boxsize=shape)
    ok = rec["pure"] > 1 - eps_valid
    step = np.zeros((6, 3))
    for d, (ax, sg) in enumerate(_STEPS):
        step[d, ax] = 0.5 * sg
    p = (rec["coords"][ok] + 0.5 + step[rec["d"][ok]]) % shape
    dist, k = tree.query(p, distance_upper_bound=r_max, workers=sim.workers)
    hit = np.isfinite(dist)
    dist, k = dist[hit], k[hit]
    own, nb = rec["own"][ok][hit], rec["nb"][ok][hit]
    lo, hi = np.minimum(own, nb), np.maximum(own, nb)
    n = rec["n"][ok][hit] * np.where(own < nb, 1.0, -1.0)[:, None]
    t = tri[k]
    slot = np.full(len(k), -1)
    slot[(lo == t[:, 0]) & (hi == t[:, 1])] = 0
    slot[(lo == t[:, 0]) & (hi == t[:, 2])] = 1
    slot[(lo == t[:, 1]) & (hi == t[:, 2])] = 2
    G1 = sim.G + 1
    cells = (pos[k] // cell).astype(np.int64)
    nc = [int(np.ceil(s / cell)) + 1 for s in sim.shape]
    key = np.stack([(t[:, 0] * G1 + t[:, 1]) * G1 + t[:, 2],
                    (cells[:, 0] * nc[1] + cells[:, 1]) * nc[2] + cells[:, 2]], 1)
    use = slot >= 0
    key, slot, dist, n = key[use], slot[use], dist[use], n[use]
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    grp = inv.ravel() * 3 + slot
    ng = len(uk) * 3
    S1 = np.bincount(grp, minlength=ng).astype(float)
    Sr = np.bincount(grp, dist, ng)
    Srr = np.bincount(grp, dist ** 2, ng)
    rmin = np.full(ng, np.inf)
    rmax = np.zeros(ng)
    np.minimum.at(rmin, grp, dist)
    np.maximum.at(rmax, grp, dist)
    n0 = np.zeros((ng, 3))
    det = S1 * Srr - Sr ** 2
    good = (S1 >= min_pts) & (rmax - rmin >= min_span) & (det > 1e-9)
    for a in range(3):
        Sn = np.bincount(grp, n[:, a], ng)
        Srn = np.bincount(grp, dist * n[:, a], ng)
        with np.errstate(divide="ignore", invalid="ignore"):
            n0[:, a] = (Srr * Sn - Sr * Srn) / det
    with np.errstate(invalid="ignore"):
        n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    n0 = n0.reshape(-1, 3, 3)
    good = good.reshape(-1, 3).all(1)
    n01, n02, n12 = n0[:, 0], n0[:, 1], n0[:, 2]

    def ang(u, v):
        return np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1)))

    angle = np.stack([180 - ang(n01, n02), 180 - ang(-n01, n12), 180 - ang(n02, n12)], 1)
    tg = np.stack([uk[:, 0] // (G1 * G1), (uk[:, 0] // G1) % G1, uk[:, 0] % G1], 1)
    return dict(triple=tg[good], angle=angle[good], npts=S1.reshape(-1, 3)[good],
                rmin=rmin.reshape(-1, 3)[good])
