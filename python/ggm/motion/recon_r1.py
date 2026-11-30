"""R1: mesh baseline. Production mesher on measured label volumes, face displacement by
mesh-to-mesh signed normal distance, curvature by Monge-patch (jet) fitting.

Pipeline for one measured volume (`ggm.motion.vexp.MeasuredVolume`):

1. `mesh_volume`: labels relabelled 1..G, written as .inr (`ggm.inr.write_inr`, origin = centre
   of voxel (0, 0, 0)), meshed by `xdm_mesh` (the production arm D-N4 by default, see
   `PROD_ARGS`), read back with `ggm.xmesh.read_xmesh`. Coordinates are turned to (z, y, x)
   and labels back to grain ids. Every boundary triangle is oriented so that
   `cross(v1 - v0, v2 - v0)` points from grain i into grain j (i < j, D-20261130-N23), using
   the tetrahedron of grain i behind it. Triangles on the box walls (label 0) are kept for the
   original Monge neighbourhoods but never form a face.
2. `mesh_displacement`: for face (i, j) present in both meshes, the signed normal distance of
   each triangle centroid of one mesh to the same face of the other mesh, area-weighted:
   forward (earlier points to the later face) d = -(n_later . (p - q)), backward (later points
   to the earlier face) d = +(n_earlier . (p - q)), q the closest point on the face and n its
   triangle normal; `sym` is the mean of the two. This is the design fact
   d = -(signed distance to the same boundary in the next state), with the dot product taken
   with the normal so a closest point on the face's rim gives the normal part only. Arm `ray`
   measures along the source point's smoothed normal instead (distance to the hit facet's
   plane along that ray), which removes the cos(facet tilt) shortening of closest-point
   distances on a faceted surface (D-20261130-N58).
3. `monge_curvature`: port of `GrainCurvatureEst.h` (XDM++, CGAL `Monge_via_jet_fitting`
   with d = d' = 2): per surface vertex, the neighbours on the grain's surface (one ring of
   incident cells, a second if fewer than 30 points; fit only when more than 15 points), PCA
   frame centred at the vertex, least-squares quadric z = J(x, y), kappa = k1 + k2 of the jet
   at the origin. Signs: the fit normal is turned to the face normal i -> j (CGAL's PCA sign is
   arbitrary, so the original carried no sign). The original computes per grain, so a face
   gets two estimates (one from each grain's surface); `orig` averages them. Facet value =
   mean of its 3 vertices (as the original); face value = area-weighted facet mean. Arms
   `face2h`, `face3h`: same fit on the vertices of the same face only, within a Euclidean
   radius of 2 h or 3 h (no fit across junction lines).

Port notes. The original passes the neighbour set in `std::set` order, so CGAL's fitting
origin (the first point) is an arbitrary neighbour, not the vertex; here the vertex comes
first, as CGAL intends. The original's neighbours come from incident tetrahedra of the grain;
here they come from the boundary triangles of the grain (the surface one ring), which is the
same set for the vertices the surface ring reaches and smaller by the few surface vertices only
reachable through a tetrahedron.

Lengths in mm, coordinates (z, y, x).
"""
from __future__ import annotations

import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..inr import write_inr
from ..xmesh import read_xmesh
from .evaluate import EstimatorOutput

MESHER = Path("/Users/sfli/Research/GrainGrowth/build/mesher/xdm_mesh")
# D-20261128-N4 production arm without the two optimizers (see `prod_args`)
PROD_SIZES_MM = dict(facet_distance=0.001, facet_size=0.004, edge_size=0.004)
CURV_ARMS = ("orig", "face2h", "face3h")
DISP_ARMS = ("fwd", "bwd", "sym", "ray")


def prod_args(scale: float = 1.0, optimizers: bool = False) -> list[str]:
    """Mesher options of the production arm D-N4, sizes times `scale`. The production arm
    adds `--perturb 60 --exude 60`; with `optimizers=False` they are left out (they improve
    tetrahedra, not the surface: on a test sphere the surface vertices agree to 0.004 um RMS,
    and perturb alone costs its full 60 s on a 40^3 box)."""
    s = PROD_SIZES_MM
    a = ["--facet-topology", "2",
         "--facet-distance", f"{s['facet_distance'] * scale:.6g}",
         "--facet-size", f"{s['facet_size'] * scale:.6g}",
         "--edge-size", f"{s['edge_size'] * scale:.6g}"]
    if optimizers:
        a += ["--perturb", "60", "--exude", "60"]
    return a


# ---------------------------------------------------------------------- mesh
@dataclass
class SurfMesh:
    """Boundary triangles of a mesher run, (z, y, x) mm, oriented i -> j (i < j)."""
    vertices: np.ndarray            # (V, 3)
    triangles: np.ndarray           # (T, 3)
    pair: np.ndarray                # (T, 2) grain ids, i < j; i = 0 on box walls
    h: float                        # voxel spacing of the measured volume (mm)
    stats: dict = field(default_factory=dict)

    @property
    def normals(self) -> np.ndarray:     # unit, i -> j
        v = self.vertices[self.triangles]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    @property
    def areas(self) -> np.ndarray:
        v = self.vertices[self.triangles]
        return 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)

    @property
    def centroids(self) -> np.ndarray:
        return self.vertices[self.triangles].mean(1)

    def face_pairs(self) -> np.ndarray:
        p = np.unique(self.pair, axis=0)
        return p[p[:, 0] > 0]

    def face_mask(self, i: int, j: int) -> np.ndarray:
        return (self.pair[:, 0] == i) & (self.pair[:, 1] == j)


def _orient(verts, tets, tet_label, tris, tri_pair):
    """Flip triangles so the normal points away from the tetrahedron of the lower label.
    Returns (oriented triangles, mask of triangles that could be oriented: a facet whose
    neighbouring tetrahedra carry neither of its labels is dropped by the caller). A triangle
    whose lower label is 0 (outside the image) is oriented away from the tetrahedron of its
    grain and then flipped (normal 0 -> j)."""
    nv = len(verts) + 1
    def key(a):
        s = np.sort(a, 1).astype(np.int64)
        return (s[:, 0] * nv + s[:, 1]) * nv + s[:, 2]
    faces_of = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    tk = np.concatenate([key(tets[:, f]) for f in faces_of])
    opp = np.concatenate([tets[:, k] for k in range(4)])
    lab = np.tile(tet_label, 4)
    o = np.argsort(tk, kind="stable")
    tk, opp, lab = tk[o], opp[o], lab[o]
    q = key(tris)
    pos = np.searchsorted(tk, q)
    want = np.where(tri_pair[:, 0] > 0, tri_pair[:, 0], tri_pair[:, 1])
    other = np.where(tri_pair[:, 0] > 0, tri_pair[:, 1], -1)

    def find(lbl):
        found = np.full(len(tris), -1)
        for off in (0, 1):
            p = np.minimum(pos + off, len(tk) - 1)
            hit = (tk[p] == q) & (lab[p] == lbl) & (found < 0)
            found[hit] = opp[p[hit]]
        return found
    behind = find(want)
    ahead = find(other)                  # fallback: the tetrahedron of grain j
    v = verts[tris]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    away = np.where(behind >= 0, ((v[:, 0] - verts[behind]) * n).sum(1) > 0,
                    ((verts[ahead] - v[:, 0]) * n).sum(1) > 0)
    ok = (behind >= 0) | (ahead >= 0)
    flip = ~away
    flip ^= tri_pair[:, 0] == 0          # wall triangles: normal from outside (0) into j
    out = tris.copy()
    out[flip] = out[flip][:, [0, 2, 1]]
    return out, ok


def with_init(args: list[str], init: str) -> list[str]:
    """`args` with the mesher's seeding mode set to `init` (replacing any `--init`)."""
    a = list(args)
    if "--init" in a:
        k = a.index("--init")
        del a[k:k + 2]
    return a + ["--init", init]


def _run_mesher(lab_inr: Path, out: Path, mesher, seed, args, timeout):
    t0 = time.perf_counter()
    r = subprocess.run([str(mesher), "--input", str(lab_inr), "--out", str(out), "--no-medit",
                        "--no-binary", "--seed", str(seed), *args],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"xdm_mesh failed: {(r.stderr or r.stdout)[-400:]}")
    return read_xmesh(out.with_suffix(".xmesh")), time.perf_counter() - t0


def mesh_volume(vol, *, args: list[str] | None = None, workdir: str | Path | None = None,
                mesher: str | Path = MESHER, seed: int = 0, timeout: int = 900,
                centroid_fallback: bool = True) -> SurfMesh:
    """Mesh a MeasuredVolume with xdm_mesh; returns its oriented boundary triangles.

    The production seeding (`--init image`, the mesher's default) can drop a fully enclosed
    grain (D-20261130-N57). With `centroid_fallback`, a mesh holding fewer grains (labels of
    its tetrahedra) than the volume has labels is redone with `--init centroid`, and the run
    with more grains is kept. `stats` records `n_labels`, `n_grains_first` (first run),
    `centroid_fallback` (whether the second run was made) and `n_grains` (the kept mesh)."""
    args = prod_args() if args is None else args
    lab = np.asarray(vol.labels)
    u = np.unique(lab)
    u = u[u > 0]
    remap = np.zeros(int(lab.max()) + 1, np.int64)
    remap[u] = np.arange(1, len(u) + 1)
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="r1mesh_")
        workdir = tmp.name
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)

    def n_grains(m):
        t = np.unique(m.tet_label)
        return int((t > 0).sum())

    try:
        write_inr(wd / "in.inr", remap[lab].astype(np.uint16),
                  tuple(float(x) for x in vol.spacing), tuple(float(x) for x in vol.origin))
        m, wall = _run_mesher(wd / "in.inr", wd / "mesh", mesher, seed, args, timeout)
        g_first = g = n_grains(m)
        fallback = centroid_fallback and g < len(u)
        if fallback:
            m2, w2 = _run_mesher(wd / "in.inr", wd / "mesh_c", mesher, seed,
                                 with_init(args, "centroid"), timeout)
            wall += w2
            if n_grains(m2) > g:
                m, g = m2, n_grains(m2)
        m = m.relabel(u)
    finally:
        if tmp is not None:
            tmp.cleanup()
    verts = m.verts[:, ::-1].copy()                      # xyz -> zyx
    pair = np.sort(m.tri_labels, 1)
    keep = pair[:, 1] > 0
    tris, ok = _orient(verts, m.tets, m.tet_label, m.tris[keep], pair[keep])
    return SurfMesh(vertices=verts, triangles=tris[ok], pair=pair[keep][ok],
                    h=float(np.asarray(vol.spacing, float).max()),
                    stats=dict(n_tets=int(len(m.tets)), n_tris=int(ok.sum()),
                               n_dropped=int((~ok).sum()), mesher_s=wall,
                               n_labels=int(len(u)), n_grains_first=g_first,
                               centroid_fallback=bool(fallback), n_grains=g))


# ---------------------------------------------------------------------- closest points
def closest_point_triangle(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, all (N, 3) (Ericson, RTCD 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        q = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        q[m] = (a + ab * (d1 / (d1 - d3))[:, None])[m]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        q[m] = (a + ac * (d2 / (d2 - d6))[:, None])[m]
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q[m] = (b + (c - b) * w[:, None])[m]
    m = (d1 <= 0) & (d2 <= 0)
    q[m] = a[m]
    m = (d3 >= 0) & (d4 <= d3)
    q[m] = b[m]
    m = (d6 >= 0) & (d5 <= d6)
    q[m] = c[m]
    return q


def signed_normal_distance(points, verts, tris, k: int = 12):
    """For each point: (n . (p - q)) with q the closest point on the triangle set and n that
    triangle's unit normal; also the unsigned distance |p - q| and that triangle's normal."""
    tv = verts[tris]
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    k = min(k, len(tris))
    _, cand = cKDTree(tv.mean(1)).query(points, k=k)
    cand = cand.reshape(len(points), k)
    best = np.full(len(points), np.inf)
    sd = np.zeros(len(points))
    hit = np.zeros(len(points), np.int64)
    for j in range(k):
        t = cand[:, j]
        q = closest_point_triangle(points, tv[t, 0], tv[t, 1], tv[t, 2])
        d = np.linalg.norm(points - q, axis=1)
        better = d < best
        best[better] = d[better]
        sd[better] = ((points - q) * n[t]).sum(1)[better]
        hit[better] = t[better]
    return sd, best, n[hit]


# ---------------------------------------------------------------------- displacement
def smoothed_normals(S: SurfMesh, sel: np.ndarray, iters: int = 3) -> np.ndarray:
    """Per-triangle normals of the triangles `sel`, smoothed: area-weighted vertex normals
    averaged over the one ring `iters` times, then averaged back to the triangles."""
    from scipy import sparse
    T = S.triangles[sel]
    nv = len(S.vertices)
    vn = _vertex_normals(S, sel)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]],
                                                 np.r_[e[:, 1], e[:, 0]])), shape=(nv, nv))
    A = (A.tocsr() > 0).astype(float) + sparse.identity(nv, format="csr")
    for _ in range(iters):
        vn = A @ vn
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
    tn = vn[T].sum(1)
    return tn / np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1e-300)


def mesh_displacement(A: SurfMesh, B: SurfMesh, *, name: str = "R1") -> dict:
    """Face-mean displacement from mesh A (earlier) to mesh B (later) for every face present
    in both; returns {arm: EstimatorOutput}. Patches (backward, on B's triangle centroids)
    are attached to every arm.

    Arms: `fwd`, `bwd`, `sym` (closest-point signed normal distance, the baseline); `ray`:
    the same closest triangle, but the distance measured along the source point's smoothed
    normal n_s instead of the hit facet's normal n_f, t = sd / (n_s . n_f) (the ray to the
    hit facet's plane), symmetric. Closest-point distances to a faceted surface whose facets
    tilt by theta from the motion direction are shorter by cos(theta); the ray removes that."""
    t0 = time.perf_counter()
    pa = {tuple(p) for p in A.face_pairs().tolist()}
    pb = {tuple(p) for p in B.face_pairs().tolist()}
    pairs = sorted(pa & pb)
    ca, cb, aa, ab_ = A.centroids, B.centroids, A.areas, B.areas
    res = {k: np.full(len(pairs), np.nan) for k in ("fwd", "bwd", "rfwd", "rbwd")}
    ppts, ppair, pdisp, pray = [], [], [], []
    for f, (i, j) in enumerate(pairs):
        ma, mb = A.face_mask(i, j), B.face_mask(i, j)
        sd, _, nf = signed_normal_distance(ca[ma], B.vertices, B.triangles[mb])
        ns = smoothed_normals(A, ma)
        cosv = np.clip((ns * nf).sum(1), 0.3, 1.0)
        res["fwd"][f] = -np.average(sd, weights=aa[ma])
        res["rfwd"][f] = -np.average(sd / cosv, weights=aa[ma])
        sd, _, nf = signed_normal_distance(cb[mb], A.vertices, A.triangles[ma])
        ns = smoothed_normals(B, mb)
        cosv = np.clip((ns * nf).sum(1), 0.3, 1.0)
        res["bwd"][f] = np.average(sd, weights=ab_[mb])
        res["rbwd"][f] = np.average(sd / cosv, weights=ab_[mb])
        ppts.append(cb[mb]); ppair.append(np.tile([i, j], (int(mb.sum()), 1)))
        pdisp.append(sd); pray.append(sd / cosv)
    P = np.array(pairs, np.int64).reshape(-1, 2)
    wall = time.perf_counter() - t0
    cat = lambda x, shp: np.concatenate(x) if x else np.zeros(shp)
    patch = dict(patch_points=cat(ppts, (0, 3)), patch_pair=cat(ppair, (0, 2)).astype(int))
    arms = (("fwd", res["fwd"], pdisp), ("bwd", res["bwd"], pdisp),
            ("sym", 0.5 * (res["fwd"] + res["bwd"]), pdisp),
            ("ray", 0.5 * (res["rfwd"] + res["rbwd"]), pray))
    return {arm: EstimatorOutput(name=f"{name}-{arm}", face_pair=P, face_displacement=d,
                                 patch_displacement=cat(pd, (0,)), wall_s=wall, **patch)
            for arm, d, pd in arms}


# ---------------------------------------------------------------------- Monge jet fit
def jet_kappa(points: np.ndarray, mask: np.ndarray, ref_normal: np.ndarray | None,
              min_points: int = 16, return_normal: bool = False):
    """Batched degree-2 jet fit (CGAL Monge_via_jet_fitting, d = d' = 2).

    points (N, K, 3): neighbourhoods with the base vertex at column 0; mask (N, K) marks valid
    columns; ref_normal (N, 3) orients the result. Returns (kappa = k1 + k2 signed against
    ref_normal, condition number of the preconditioned system); NaN where fewer than
    `min_points` points. With ref_normal None the sign is taken against the fit's own normal
    (the jet normal, PCA sign), which `return_normal=True` returns as a third array."""
    N, K, _ = points.shape
    w = mask.astype(float)
    cnt = w.sum(1)
    kappa = np.full(N, np.nan)
    cond = np.full(N, np.nan)
    ok = cnt >= min_points
    nout = np.zeros((N, 3))
    if not ok.any():
        return (kappa, cond, nout) if return_normal else (kappa, cond)
    P, W = points[ok], w[ok]
    c = cnt[ok]
    bary = (P * W[..., None]).sum(1) / c[:, None]
    X = (P - bary[:, None]) * W[..., None]
    cov = np.einsum("nki,nkj->nij", X, X)
    _, evec = np.linalg.eigh(cov)                # ascending; column 0 = normal direction
    L = P - P[:, :1]                              # origin at the base vertex (first point)
    loc = np.einsum("nki,nij->nkj", L, evec[:, :, [1, 2, 0]])   # (x, y, z) in the PCA frame
    scale = np.sqrt((W * (loc[..., :2] ** 2).sum(-1)).sum(1) / c)  # CGAL preconditioning
    scale = np.where(scale > 0, scale, 1.0)
    x, y, z = (loc[..., 0] / scale[:, None], loc[..., 1] / scale[:, None],
               loc[..., 2] / scale[:, None])
    M = np.stack([np.ones_like(x), x, y, x * x / 2, x * y, y * y / 2], -1) * W[..., None]
    zz = z * W
    A = np.einsum("nki,nkj->nij", M, M)
    bvec = np.einsum("nki,nk->ni", M, zz)
    sv = np.linalg.svd(A, compute_uv=False)
    cond[ok] = np.sqrt(sv[:, 0] / np.maximum(sv[:, -1], 1e-300))
    sol = np.linalg.solve(A + 1e-14 * np.eye(6)[None], bvec[..., None])[..., 0]
    # back to physical units: z = s*J(x/s, y/s); first derivatives keep, second / s
    fx, fy = sol[:, 1], sol[:, 2]
    fxx, fxy, fyy = sol[:, 3] / scale, sol[:, 4] / scale, sol[:, 5] / scale
    g = 1 + fx ** 2 + fy ** 2
    H2 = ((1 + fy ** 2) * fxx - 2 * fx * fy * fxy + (1 + fx ** 2) * fyy) / g ** 1.5
    nloc = np.stack([-fx, -fy, np.ones_like(fx)], 1) / np.sqrt(g)[:, None]
    nphys = np.einsum("nij,nj->ni", evec[:, :, [1, 2, 0]], nloc)
    if ref_normal is None:
        sgn = np.ones(len(H2))
    else:
        sgn = np.sign((nphys * ref_normal[ok]).sum(1))
        sgn[sgn == 0] = 1
    kappa[ok] = H2 * sgn
    nout[ok] = nphys
    return (kappa, cond, nout) if return_normal else (kappa, cond)


def _pad(lists, base):
    K = max(len(x) for x in lists) + 1
    idx = np.zeros((len(lists), K), np.int64)
    msk = np.zeros((len(lists), K), bool)
    for r, (b, nb) in enumerate(zip(base, lists)):
        idx[r, 0] = b
        msk[r, 0] = True
        idx[r, 1:len(nb) + 1] = nb
        msk[r, 1:len(nb) + 1] = True
    return idx, msk


def _grain_neighbourhoods(tris: np.ndarray, nv: int, min_ring_points: int):
    """Original XDM neighbourhoods on one grain's surface: the vertex's one ring, plus the
    second ring when the first (with the vertex) has fewer than `min_ring_points` points.
    Returns (vertices, padded index matrix with the vertex in column 0, mask)."""
    from scipy import sparse
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    A = sparse.coo_matrix((np.ones(2 * len(e), bool),
                           (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                          shape=(nv, nv)).tocsr()
    A1 = (A + sparse.identity(nv, dtype=bool, format="csr")).astype(bool)
    verts = np.unique(tris)
    c1 = np.diff(A1.indptr)
    small = sparse.diags((c1 < min_ring_points).astype(float))
    big = sparse.diags((c1 >= min_ring_points).astype(float))
    A2 = (A1.astype(float) @ A1.astype(float))
    Mx = (big @ A1.astype(float) + small @ A2).tocsr()[verts]
    Mx.eliminate_zeros()
    Mx.sort_indices()
    rows = np.repeat(np.arange(len(verts)), np.diff(Mx.indptr))
    cols = Mx.indices
    keep = cols != verts[rows]                     # the vertex itself goes to column 0
    rows, cols = rows[keep], cols[keep]
    L = np.bincount(rows, minlength=len(verts))
    K = int(L.max()) + 1 if len(L) else 1
    start = np.concatenate([[0], np.cumsum(L)[:-1]])
    pos = np.arange(len(rows)) - start[rows] + 1
    idx = np.zeros((len(verts), K), np.int64)
    msk = np.zeros((len(verts), K), bool)
    idx[:, 0], msk[:, 0] = verts, True
    idx[rows, pos], msk[rows, pos] = cols, True
    return verts, idx, msk


def _vertex_normals(S: SurfMesh, tri_sel: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(S.vertices)
    an = S.normals[tri_sel] * S.areas[tri_sel, None]
    for k in range(3):
        np.add.at(nrm, S.triangles[tri_sel, k], an)
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)


def monge_curvature(S: SurfMesh, arms=CURV_ARMS, *, name: str = "R1",
                    min_ring_points: int = 30, min_fit_points: int = 16,
                    min_ball_points: int = 10) -> dict:
    """Face-mean kappa per arm; returns {arm: EstimatorOutput} with per-triangle patches."""
    t0 = time.perf_counter()
    V, T = S.vertices, S.triangles
    pairs = S.face_pairs()
    nv = len(V)
    tri_area, cen = S.areas, S.centroids
    out = {}
    # per-face vertex normals (i -> j) and vertex sets
    fmask = [S.face_mask(i, j) for i, j in pairs]
    fnorm = [_vertex_normals(S, m) for m in fmask]
    for arm in arms:
        tri_k = np.full(len(T), np.nan)
        if arm == "orig":
            # per grain: surface = boundary triangles with the grain on one side (walls too);
            # one fit per (grain, vertex), signed per face against that face's normal
            gk = {}
            for g in np.unique(S.pair[S.pair > 0]):
                gsel = (S.pair[:, 0] == g) | (S.pair[:, 1] == g)
                verts, idx, msk = _grain_neighbourhoods(T[gsel], nv, min_ring_points)
                k, _, nfit = jet_kappa(V[idx], msk, None, min_points=min_fit_points,
                                       return_normal=True)
                kf = np.full(nv, np.nan)
                nf = np.zeros((nv, 3))
                kf[verts], nf[verts] = k, nfit
                gk[int(g)] = (kf, nf)
            for f, (i, j) in enumerate(pairs):
                vals = []
                for g in (i, j):
                    kf, nf = gk[int(g)]
                    sg = np.sign((nf * fnorm[f]).sum(1))
                    vals.append(np.where(sg != 0, kf * sg, np.nan))
                with np.errstate(all="ignore"):
                    kvert = np.nanmean(np.stack(vals), 0)
                tri_k[fmask[f]] = kvert[T[fmask[f]]].mean(1)
        else:
            rad = {"face2h": 2.0, "face3h": 3.0}[arm] * S.h
            for f, (i, j) in enumerate(pairs):
                verts = np.unique(T[fmask[f]])
                tree = cKDTree(V[verts])
                nbl = tree.query_ball_point(V[verts], rad)
                lists = [verts[np.array([q for q in nb if q != r], np.int64)]
                         for r, nb in enumerate(nbl)]
                idx, msk = _pad(lists, verts)
                k, _ = jet_kappa(V[idx], msk, fnorm[f][verts],
                                 min_points=max(min_ball_points, 6))
                full = np.full(nv, np.nan)
                full[verts] = k
                tri_k[fmask[f]] = full[T[fmask[f]]].mean(1)
        fk = np.full(len(pairs), np.nan)
        for f in range(len(pairs)):
            m = fmask[f] & np.isfinite(tri_k)
            if m.any():
                fk[f] = np.average(tri_k[m], weights=tri_area[m])
        ok = np.isfinite(tri_k) & (S.pair[:, 0] > 0)
        out[arm] = EstimatorOutput(
            name=f"{name}-monge-{arm}", face_pair=pairs, face_curvature=fk,
            patch_points=cen[ok], patch_pair=S.pair[ok], patch_curvature=tri_k[ok],
            wall_s=time.perf_counter() - t0)
    return out


def surface_points(S: SurfMesh) -> np.ndarray:
    """Mesh vertices on grain faces (not on box-wall triangles only)."""
    return S.vertices[np.unique(S.triangles[S.pair[:, 0] > 0])]
