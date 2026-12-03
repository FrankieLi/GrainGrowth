"""M1b mesh geometry: rim-identity face curvature, MacPherson-Srolovitz grain integrals and the
piece-matched mesh ray displacement.

Rim identity. On any surface patch S with boundary dS and outward conormal nu,
int_S Delta_S x dA = oint_dS nu ds, and Delta_S x = kappa n with kappa = k1 + k2 and n the
unit normal pointing to the centre of curvature side, so with the face normal n_ij from i to j
(D-N23) the curvature vector integral is int kappa n_ij dA = oint nu ds. On a triangle mesh the
identity is exact: the conormal sum of each flat triangle vanishes, so the interior edges'
contributions (the discrete mean curvature) equal minus the boundary sum. The face-mean
curvature is read as

    kappa_rim = (oint nu ds) . a / |a|^2,     a = int n_ij dA (area vector),

which is exact for a spherical cap of any opening (both sides scale as sin^2 of the half
angle), zero for a planar face, and needs no ball free of a third grain. Sign check: the cap of
a sphere of grain i (i < j) reads -2 / R (D-N23). q = |a| / A (projected over true area) says
how far the face is from closing on itself (q -> 0 for a nearly closed face, where the
estimate is ill conditioned).

Grain integrals (MacPherson-Srolovitz). On the closed surface of grain g (normals out of g),
the sum over edges of length times signed exterior dihedral angle is 2 pi L (L = 4 R for a
sphere): `curv` from edges inside a face (the discrete integral of kappa over the faces),
`tl_turn` from triple-line edges, E the triple-line length; the MS volume rate is
dV/dt = -M gamma (curv + tl_turn - pi E / 3) (as `fronttrack.measure.ms_rate`).

Lengths in mm.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import recon_r1 as R
from .. import recon_r2 as Q


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


# ---------------------------------------------------------------------- rim identity
def rim_curvature(S: R.SurfMesh) -> dict:
    """Rim-identity face-mean curvature for every face of a split mesh S (each face with its
    own vertex copies, as `recon_r2.split_faces`; wall triangles absent), triangles oriented
    i -> j. Returns dict(pair (F, 2), kappa (F,), area (F,), q (F,), rim (F,) rim length,
    n_tri (F,)). kappa is NaN where |a| = 0."""
    T, X = S.triangles, S.vertices
    if len(T) == 0:
        z = np.zeros(0)
        return dict(pair=np.zeros((0, 2), np.int64), kappa=z, area=z, q=z, rim=z,
                    n_tri=np.zeros(0, int))
    fp, fidx = np.unique(S.pair, axis=0, return_inverse=True)
    fidx = fidx.ravel()
    F = len(fp)
    p = X[T]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ar = 0.5 * np.linalg.norm(c, axis=1)
    n = _unit(c)
    # directed edges (a -> b) in triangle order; boundary edges are used once
    a = T.ravel()
    b = T[:, [1, 2, 0]].ravel()
    t = np.repeat(np.arange(len(T)), 3)
    nv = len(X)
    key = np.minimum(a, b).astype(np.int64) * nv + np.maximum(a, b)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    bnd = cnt[inv.ravel()] == 1
    e = X[b[bnd]] - X[a[bnd]]
    nu = np.cross(e, n[t[bnd]])               # length-weighted outward conormal
    rim_vec = np.zeros((F, 3))
    for k in range(3):
        rim_vec[:, k] = np.bincount(fidx[t[bnd]], nu[:, k], F)
    avec = np.zeros((F, 3))
    for k in range(3):
        avec[:, k] = np.bincount(fidx, 0.5 * c[:, k], F)
    area = np.bincount(fidx, ar, F)
    rim = np.bincount(fidx[t[bnd]], np.linalg.norm(e, axis=1), F)
    a2 = (avec ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = np.where(a2 > 0, (rim_vec * avec).sum(1) / a2, np.nan)
        q = np.where(area > 0, np.sqrt(a2) / area, np.nan)
    return dict(pair=fp.astype(np.int64), kappa=kappa, area=area, q=q, rim=rim,
                n_tri=np.bincount(fidx, minlength=F))


# ---------------------------------------------------------------------- grain integrals
def grain_integrals(S: R.SurfMesh) -> dict:
    """Per grain of an unsplit mesh S (wall triangles have pair (0, j)): {g: dict(curv,
    tl_turn, E, area, wall, open_edges)}; curv and tl_turn are sums of length times signed
    exterior dihedral angle (positive for a convex grain), area the grain's surface area
    without wall triangles, wall whether the grain touches the box wall, open_edges the
    number of half-edges without a twin (holes or non-manifold spots)."""
    T, X, P = S.triangles, S.vertices, S.pair
    nv = len(X)
    pv = X[T]
    c = np.cross(pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0])
    ar = 0.5 * np.linalg.norm(c, axis=1)
    n = _unit(c)
    # grain-sided triangles: side i keeps the orientation (normal out of i), side j flips
    side_i = P[:, 0] > 0
    G = np.r_[P[side_i, 0], P[:, 1]].astype(np.int64)
    tri = np.r_[np.flatnonzero(side_i), np.arange(len(T))]
    flip = np.r_[np.zeros(side_i.sum(), bool), np.ones(len(T), bool)]
    TT = T[tri].copy()
    TT[flip] = TT[flip][:, ::-1]
    nn = np.where(flip[:, None], -n[tri], n[tri])
    ha = TT.ravel().astype(np.int64)
    hb = TT[:, [1, 2, 0]].ravel().astype(np.int64)
    hs = np.repeat(np.arange(len(TT)), 3)
    hg = G[hs]
    key = (hg * nv + ha) * nv + hb
    twin = (hg * nv + hb) * nv + ha
    order = np.argsort(key, kind="stable")
    ks = key[order]
    pos = np.minimum(np.searchsorted(ks, twin), len(ks) - 1)
    has = ks[pos] == twin
    other = order[pos]
    m = has & (ha < hb)
    t1, t2 = hs[m], hs[other[m]]
    d = X[hb[m]] - X[ha[m]]
    ln = np.linalg.norm(d, axis=1)
    du = d / np.maximum(ln, 1e-300)[:, None]
    beta = np.arctan2(np.einsum("ij,ij->i", np.cross(nn[t1], nn[t2]), du),
                      np.einsum("ij,ij->i", nn[t1], nn[t2]))
    pr = P[tri]
    same = (pr[t1] == pr[t2]).all(1)
    wall_tri = pr[:, 0] == 0
    grains = np.unique(G)
    gi = np.searchsorted(grains, hg[m])
    ng = len(grains)
    curv = np.bincount(gi[same], (ln * beta)[same], ng)
    tl = np.bincount(gi[~same], (ln * beta)[~same], ng)
    E = np.bincount(gi[~same & ~wall_tri[t1] & ~wall_tri[t2]], ln[~same & ~wall_tri[t1]
                                                                  & ~wall_tri[t2]], ng)
    gs = np.searchsorted(grains, G)
    area = np.bincount(gs[~wall_tri], ar[tri][~wall_tri], ng)
    wall = np.bincount(gs[wall_tri], minlength=ng) > 0
    opn = np.bincount(np.searchsorted(grains, hg[~has]), minlength=ng)
    return {int(g): dict(curv=float(curv[q]), tl_turn=float(tl[q]), E=float(E[q]),
                         area=float(area[q]), wall=bool(wall[q]), open_edges=int(opn[q]))
            for q, g in enumerate(grains)}


def ms_integral(gi: dict) -> float:
    """MacPherson-Srolovitz curvature integral of a grain, int kappa dA with ideal 120 degree
    triple lines: curv + tl_turn - pi E / 3 (mm)."""
    return gi["curv"] + gi["tl_turn"] - np.pi / 3 * gi["E"]


# ---------------------------------------------------------------------- piece-matched ray
def _pieces(T: np.ndarray) -> np.ndarray:
    """Connected component of each triangle (sharing a vertex) of one face's triangles."""
    if len(T) == 0:
        return np.zeros(0, int)
    u, inv = np.unique(T.ravel(), return_inverse=True)
    inv = inv.reshape(-1, 3)
    nt = len(T)
    rows = np.repeat(np.arange(nt), 3)
    A = sparse.coo_matrix((np.ones(3 * nt), (rows, inv.ravel())), shape=(nt, len(u))).tocsr()
    adj = A @ A.T
    return connected_components(adj, directed=False)[1]


def _hits(points, verts, tris, k: int = 12):
    """`recon_r1.signed_normal_distance` that also returns the hit triangle (index into
    tris) and the distance to the closest point."""
    tv = verts[tris]
    n = _unit(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]))
    k = min(k, len(tris))
    _, cand = cKDTree(tv.mean(1)).query(points, k=k)
    cand = cand.reshape(len(points), k)
    best = np.full(len(points), np.inf)
    sd = np.zeros(len(points))
    hit = np.zeros(len(points), np.int64)
    for j in range(k):
        t = cand[:, j]
        q = R.closest_point_triangle(points, tv[t, 0], tv[t, 1], tv[t, 2])
        dd = np.linalg.norm(points - q, axis=1)
        better = dd < best
        best[better] = dd[better]
        sd[better] = ((points - q) * n[t]).sum(1)[better]
        hit[better] = t[better]
    return sd, n[hit], hit, best


FAR_H = 8.0      # far-landing guard (M1c): ray length and piece-centroid distance, units of h


def _piece_centroids(cen, area, pid, n):
    w = np.bincount(pid, area, n)
    c = np.stack([np.bincount(pid, area * cen[:, k], n) for k in range(3)], 1)
    return c / np.maximum(w, 1e-300)[:, None], w


def piece_match(psrc, hp, w, n_s: int, n_d: int, ok=None) -> np.ndarray:
    """Mutual area-share match of source pieces to destination pieces. psrc (n,) source piece
    of each ray, hp (n,) destination piece it lands on, w (n,) source area, ok (n,) rays that
    may vote. Returns the destination of each source piece, -1 where unmatched."""
    ok = np.ones(len(psrc), bool) if ok is None else ok
    share = np.zeros((n_s, n_d))
    np.add.at(share, (psrc[ok], hp[ok]), w[ok])
    match = share.argmax(1)
    owner = share.argmax(0)              # mutual match: one source per destination
    mutual = (owner[match] == np.arange(n_s)) & (share.max(1) > 0)
    return np.where(mutual, match, -1)


def piece_ray(A: R.SurfMesh, B: R.SurfMesh, cap: float | None = None,
              far_h: float | None = FAR_H, h: float | None = None):
    """Mesh ray displacement (`recon_r2.displacement`, arm `ray`) where a ray is rejected when
    it reaches a different piece of the same grain pair, or lands far away. Each face is split
    into pieces (connected triangle sets) in both meshes. Whenever either side has more than
    one piece (M1c: 2 to 1 and 1 to 2 included; M1b applied the rule only when the destination
    had more than one piece), every source piece is matched to the destination piece that
    receives the largest area share of its rays, provided that it is also that destination's
    largest contributor (mutual match; a piece that crossed a periodic wall or vanished has no
    counterpart and all its rays are left out); rays landing on any other piece are left out
    (forward and backward).
    Far-landing guard (`far_h`, units of h; None switches it off): rays longer than far_h h,
    or whose closest point on the destination is farther than that, neither vote nor count, and a matched pair of pieces whose area centroids are farther apart
    than max(far_h h, 2 sqrt(source piece area)) is unmatched (for example a face that jumped
    across a periodic wall as a single piece). With `cap` (mm) a ray-length cap is applied on
    top. Returns (pairs, d, rejected fraction, n pieces A, n pieces B)."""
    h = float(A.h if h is None else h)
    far = None if far_h is None else far_h * h
    pa = {tuple(p) for p in A.face_pairs().tolist()}
    pb = {tuple(p) for p in B.face_pairs().tolist()}
    pairs = sorted(pa & pb)
    ca, cb, aa, ab_ = A.centroids, B.centroids, A.areas, B.areas
    na, nb = Q.smoothed_normals_all(A), Q.smoothed_normals_all(B)
    d = np.full(len(pairs), np.nan)
    rej = np.zeros(len(pairs))
    npa = np.zeros(len(pairs), int)
    npb = np.zeros(len(pairs), int)
    for f, (i, j) in enumerate(pairs):
        ma, mb = np.flatnonzero(A.face_mask(i, j)), np.flatnonzero(B.face_mask(i, j))
        pca, pcb = _pieces(A.triangles[ma]), _pieces(B.triangles[mb])
        npa[f], npb[f] = pca.max() + 1, pcb.max() + 1
        multi = npa[f] > 1 or npb[f] > 1
        vals = []
        nrej = tot = 0
        for (src, msrc, nsrc, asrc, psrc, dcen, mdst, adst, pdst, dst, sgn) in (
                (ca, ma, na, aa, pca, cb, mb, ab_, pcb, B, -1.0),
                (cb, mb, nb, ab_, pcb, ca, ma, aa, pca, A, 1.0)):
            sd, nf, hit, dist_hit = _hits(src[msrc], dst.vertices, dst.triangles[mdst])
            cosv = np.clip((nsrc[msrc] * nf).sum(1), 0.3, 1.0)
            r = sd / cosv
            hp = pdst[hit]
            w = asrc[msrc]
            near = np.ones(len(r), bool) if far is None else \
                (np.abs(r) <= far) & (dist_hit <= far)
            keep = near.copy()
            n_s, n_d = psrc.max() + 1, pdst.max() + 1
            if multi or far is not None:
                match = piece_match(psrc, hp, w, n_s, n_d, near) if multi \
                    else np.zeros(1, int)
                if far is not None:
                    cs, ws = _piece_centroids(src[msrc], w, psrc, n_s)
                    cd, _ = _piece_centroids(dcen[mdst], adst[mdst], pdst, n_d)
                    okm = match >= 0
                    dist = np.full(n_s, np.inf)
                    dist[okm] = np.linalg.norm(cs[okm] - cd[match[okm]], axis=1)
                    match = np.where(dist <= np.maximum(far, 2 * np.sqrt(ws)), match, -1)
                keep &= (match[psrc] >= 0) & (hp == match[psrc])
            if cap is not None:
                keep &= np.abs(r) <= cap
            nrej += int((~keep).sum())
            tot += len(r)
            if keep.any():
                vals.append(sgn * np.average(r[keep], weights=w[keep]))
        if len(vals) == 2:
            d[f] = 0.5 * (vals[0] + vals[1])
        rej[f] = nrej / max(tot, 1)
    return np.array(pairs, np.int64).reshape(-1, 2), d, rej, npa, npb
