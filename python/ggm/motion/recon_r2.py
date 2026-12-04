"""R2: mesh arms with an explicit smoothing scale s, and the assumption-set arms.

Built on `recon_r1` (meshing, ray/closest-point differencing, the jet fit), which is used
unchanged.

Pipeline:

1. `mesh_r2`: the production mesher sizes scaled by (largest voxel side) / 4 um, one seeding
   mode for every state (`--init centroid` by default, D-20261130-N72: it never loses an
   enclosed grain, unlike `--init image`, so no state is meshed twice at two resolutions).
2. `split_faces`: the boundary triangles with every face (i, j) given its own copy of its
   vertices (box-wall triangles dropped), so each face is smoothed on its own (no averaging
   across junction lines). `junction` marks copies of vertices that sit on more than one face
   or on a box wall.
3. `smooth`: vertex positions smoothed per face at physical scales s (assumption A1):
   - `lap`: Gaussian (heat-kernel) smoothing. One pass G_0 averages the face's vertices within
     2.5 s0 with weights a_j exp(-|x_i - x_j|^2 / (2 s0^2)) (a_j the vertex area), rows
     normalised; s = s0 sqrt(n) is n passes of G_0 with s0 = h (s < h: one pass at s0 = s).
     Bias on a curved face ~ kappa s^2 (shrinkage), the error model's smoothing operator.
   - `taubin`: Taubin lambda/mu step with lambda = 1, mu = -1 on the same operator,
     x' = 2 G_s x - G_s G_s x, which cancels the s^2 shrinkage (bias ~ s^4).
   - `pin=True` (assumption A3, junction handling): junction vertices keep their raw
     positions after every pass.
4. `vertex_curvature`: kappa = k1 + k2 (D-20261130-N23) at chosen vertices by the R1 jet fit
   (`recon_r1.jet_kappa`, degree 2) on the same face's vertices within radius r, signed
   against the face's vertex normal (i -> j). On a smoothed mesh with r = h this is the
   "local" curvature of the smoothed surface; on the raw mesh with r = 2 s it is the Monge
   fit with its radius tied to s and bounded to the face (R1 open item).
5. `volume_consistent` (assumption A5): face displacements changed by the least amount (in
   sum A_f delta_f^2) so that each grain's signed swept volume equals its voxel-count volume
   change.
6. `lag_fit` (assumption A4): per face, the constant-velocity least-squares displacement per
   interval from every (k0, k1) estimate in a window of states.

Lengths in mm, coordinates (z, y, x).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import recon_r1 as R
from .evaluate import EstimatorOutput

S_OVER_H = (0.0, 0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0, 5.66, 8.0)   # smoothing grid
SMOOTH_ARMS = ("lap", "taubin")


def mesh_r2(vol, *, init: str = "centroid", seed: int = 0) -> R.SurfMesh:
    """Mesh a MeasuredVolume: production sizes times max(spacing) / 4 um, one `--init`."""
    hmax = float(np.max(vol.spacing))
    args = R.with_init(R.prod_args(scale=hmax / 0.004), init)
    return R.mesh_volume(vol, args=args, seed=seed, centroid_fallback=False)


@dataclass
class SplitMesh:
    mesh: R.SurfMesh          # vertices duplicated per face, no wall triangles
    face_of_vertex: np.ndarray
    junction: np.ndarray      # copy of a vertex on several faces or on a wall
    orig_index: np.ndarray


def split_faces(S: R.SurfMesh) -> SplitMesh:
    """Each face (i, j) with its own vertex copies; wall triangles dropped."""
    wall = S.pair[:, 0] == 0
    fp = S.face_pairs()
    nface_at = np.zeros(len(S.vertices), int)
    on_wall = np.zeros(len(S.vertices), bool)
    on_wall[np.unique(S.triangles[wall])] = True
    verts, tris, pairs, fov, orig = [], [], [], [], []
    off = 0
    for f, (i, j) in enumerate(fp):
        m = S.face_mask(i, j)
        u, inv = np.unique(S.triangles[m], return_inverse=True)
        nface_at[u] += 1
        verts.append(S.vertices[u]); orig.append(u)
        tris.append(inv.reshape(-1, 3) + off); pairs.append(S.pair[m])
        fov.append(np.full(len(u), f)); off += len(u)
    cat = lambda x, shp, dt: np.concatenate(x).astype(dt) if x else np.zeros(shp, dt)
    orig = cat(orig, (0,), np.int64)
    M = R.SurfMesh(vertices=cat(verts, (0, 3), float), triangles=cat(tris, (0, 3), np.int64),
                   pair=cat(pairs, (0, 2), np.int64), h=S.h, stats=dict(S.stats))
    junction = (nface_at[orig] > 1) | on_wall[orig]
    return SplitMesh(M, cat(fov, (0,), np.int64), junction, orig)


def vertex_areas(S: R.SurfMesh) -> np.ndarray:
    a = np.zeros(len(S.vertices))
    for k in range(3):
        np.add.at(a, S.triangles[:, k], S.areas / 3.0)
    return a


def gauss_operator(P: SplitMesh, s: float, cut: float = 2.5) -> sparse.csr_matrix:
    """Row-normalised Gaussian averaging over the same face's vertices within cut * s."""
    V = P.mesh.vertices
    n = len(V)
    if s <= 0 or n == 0:
        return sparse.identity(n, format="csr")
    tree = cKDTree(V)
    D = tree.sparse_distance_matrix(tree, cut * s, output_type="coo_matrix")
    r, c, d = D.row, D.col, D.data
    same = P.face_of_vertex[r] == P.face_of_vertex[c]
    r, c, d = r[same], c[same], d[same]
    r = np.r_[r, np.arange(n)]; c = np.r_[c, np.arange(n)]; d = np.r_[d, np.zeros(n)]
    a = vertex_areas(P.mesh)
    w = a[c] * np.exp(-0.5 * (d / s) ** 2)
    W = sparse.coo_matrix((w, (r, c)), shape=(n, n)).tocsr()
    W.sum_duplicates()
    rs = np.asarray(W.sum(1)).ravel()
    return sparse.diags(1.0 / np.maximum(rs, 1e-300)) @ W


class FaceGaussOperator:
    """`gauss_operator(P, s, cut)` applied face by face, without the global matrix (T3b memory
    refactor, D-20261130-N147). The operator only couples vertices of the same face, so each
    face's block is built from that face's vertices alone (same pairs, distances, weights, row
    sums and entry order as the global matrix) and `G @ X` gives the same bits as
    `gauss_operator(P, s, cut) @ X` (tests/motion/test_t3b_memory.py). With `cache=False`
    (default) the blocks are rebuilt at every product and the peak memory is one face's block;
    `cache=True` keeps them for repeated passes."""

    def __init__(self, P: SplitMesh, s: float, cut: float = 2.5, cache: bool = False):
        self.P, self.s, self.cut, self.cache = P, float(s), float(cut), cache
        self.n = len(P.mesh.vertices)
        self._blocks = None
        self._a = None

    def _groups(self):
        fov = self.P.face_of_vertex
        order = np.argsort(fov, kind="stable")
        cut = np.flatnonzero(np.diff(fov[order])) + 1
        return np.split(order, cut) if len(order) else []

    def _block(self, fv):
        V = self.P.mesh.vertices[fv]
        m = len(fv)
        tree = cKDTree(V)
        D = tree.sparse_distance_matrix(tree, self.cut * self.s, output_type="coo_matrix")
        r, c, d = D.row, D.col, D.data
        r = np.r_[r, np.arange(m)]; c = np.r_[c, np.arange(m)]; d = np.r_[d, np.zeros(m)]
        w = self._a[fv][c] * np.exp(-0.5 * (d / self.s) ** 2)
        W = sparse.coo_matrix((w, (r, c)), shape=(m, m)).tocsr()
        W.sum_duplicates()
        rs = np.asarray(W.sum(1)).ravel()
        return sparse.diags(1.0 / np.maximum(rs, 1e-300)) @ W

    def __matmul__(self, X):
        if self.s <= 0 or self.n == 0:
            return sparse.identity(self.n, format="csr") @ X
        if self._a is None:
            self._a = vertex_areas(self.P.mesh)
        X = np.asarray(X)
        Y = np.empty(X.shape, np.result_type(X.dtype, np.float64))
        if self._blocks is not None:
            for fv, G in self._blocks:
                Y[fv] = G @ X[fv]
            return Y
        keep = [] if self.cache else None
        for fv in self._groups():
            G = self._block(fv)
            Y[fv] = G @ X[fv]
            if keep is not None:
                keep.append((fv, G))
        if keep is not None:
            self._blocks = keep
        return Y


def smooth(P: SplitMesh, s_over_h=S_OVER_H, arm: str = "lap", pin: bool = False,
           h: float | None = None):
    """Yield (s/h, smoothed SurfMesh) for each scale in `s_over_h` (ascending passes reuse
    the previous ones). h defaults to the mesh's h (largest voxel side)."""
    h = P.mesh.h if h is None else h
    X0 = P.mesh.vertices
    J = P.junction if pin else np.zeros(len(X0), bool)
    G0 = FaceGaussOperator(P, h, cache=True)          # blocks built on first use only

    def passes(X, G, n):
        for _ in range(n):
            X = G @ X
            X[J] = X0[J]
        return X

    def G_s(X, s_h):
        if s_h < 1.0:
            return passes(X, FaceGaussOperator(P, s_h * h), 1)
        n = int(round(s_h ** 2))
        return passes(X, G0 if n > 1 else FaceGaussOperator(P, h), n)

    for s_h in s_over_h:
        if s_h <= 0:
            X = X0.copy()
        elif arm == "lap":
            X = G_s(X0, s_h)
        elif arm == "taubin":
            X1 = G_s(X0, s_h)
            X = 2 * X1 - G_s(X1, s_h)
            X[J] = X0[J]
        else:
            raise ValueError(arm)
        yield s_h, R.SurfMesh(vertices=X, triangles=P.mesh.triangles, pair=P.mesh.pair,
                              h=P.mesh.h, stats=P.mesh.stats)


def face_vertex_normals(S: R.SurfMesh) -> np.ndarray:
    """Area-weighted vertex normals (i -> j); vertices are per face after split_faces."""
    return R._vertex_normals(S, np.ones(len(S.triangles), bool))


def vertex_curvature(S: R.SurfMesh, face_of_vertex: np.ndarray, r: float, idx: np.ndarray,
                     min_points: int = 16, chunk: int = 2000) -> np.ndarray:
    """kappa (k1 + k2, per mm) at vertices `idx` by a degree-2 jet fit on the same face's
    vertices within radius r, widened to the `min_points` nearest where the ball holds fewer
    (the centroid-seeded meshes are not uniform: a 2 h ball can hold under 10 vertices); NaN
    where the face has fewer than `min_points` vertices."""
    V = S.vertices
    nrm = face_vertex_normals(S)
    out = np.full(len(idx), np.nan)
    pos = {int(v): q for q, v in enumerate(idx)}
    for f in np.unique(face_of_vertex[idx]):
        fv = np.flatnonzero(face_of_vertex == f)
        if len(fv) < min_points:
            continue
        tree = cKDTree(V[fv])
        sel_all = idx[face_of_vertex[idx] == f]
        for a in range(0, len(sel_all), chunk):
            sel = sel_all[a:a + chunk]
            nbl = tree.query_ball_point(V[sel], r)
            _, knn = tree.query(V[sel], k=min_points)
            lists = []
            for b, nb, kn in zip(sel, nbl, knn):
                nb = fv[np.asarray(nb if len(nb) >= min_points else kn, np.int64)]
                lists.append(nb[nb != b])
            ii, mm = R._pad(lists, sel)
            k, _ = R.jet_kappa(V[ii], mm, nrm[sel], min_points=min_points - 1)
            out[[pos[int(v)] for v in sel]] = k
    return out


def face_mean(face_of_vertex, values, weights, n_faces):
    """Weighted per-face mean of vertex values (NaN where no finite value)."""
    ok = np.isfinite(values)
    num = np.bincount(face_of_vertex[ok], weights=(weights * values)[ok], minlength=n_faces)
    den = np.bincount(face_of_vertex[ok], weights=weights[ok], minlength=n_faces)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def curvature_output(P: SplitMesh, S: R.SurfMesh, r: float, *, name: str,
                     max_per_face: int = 4000, rng=None) -> tuple[EstimatorOutput, dict]:
    """Face-mean kappa from vertex curvature at radius r on mesh S (topology of P). At most
    `max_per_face` vertices per face are fitted (random subset, vertex-area weights)."""
    rng = rng or np.random.default_rng(0)
    fov = P.face_of_vertex
    fp = S.face_pairs()
    idx = []
    for f in range(len(fp)):
        v = np.flatnonzero(fov == f)
        if len(v) > max_per_face:
            v = np.sort(rng.choice(v, max_per_face, replace=False))
        idx.append(v)
    idx = np.concatenate(idx) if idx else np.zeros(0, np.int64)
    k = vertex_curvature(S, fov, r, idx)
    a = vertex_areas(S)[idx]
    fk = face_mean(fov[idx], k, a, len(fp))
    return (EstimatorOutput(name=name, face_pair=fp, face_curvature=fk),
            dict(idx=idx, kappa=k, area=a))


# ---------------------------------------------------------------------- A5, A4
def volume_consistent(face_pair: np.ndarray, d: np.ndarray, area: np.ndarray,
                      dvol: dict) -> np.ndarray:
    """A5: d' = d + delta minimising sum A_f delta_f^2 subject to, for every grain g in
    `dvol`, sum_f s_gf A_f d'_f = dvol[g] (s_gf = +1 when g is the face's i, -1 when j; d
    positive when i grows, D-N23). Faces with NaN d are left out; least squares on the
    (rank-deficient) constraints."""
    ok = np.isfinite(d) & (area > 0)
    grains = sorted(dvol)
    gi = {g: k for k, g in enumerate(grains)}
    f = np.flatnonzero(ok)
    C = np.zeros((len(grains), len(f)))
    for c, k in enumerate(f):
        i, j = face_pair[k]
        if i in gi:
            C[gi[i], c] += area[k]
        if j in gi:
            C[gi[j], c] -= area[k]
    rhs = np.array([dvol[g] for g in grains]) - C @ d[f]
    Ainv = 1.0 / area[f]
    M = (C * Ainv) @ C.T
    lam = np.linalg.lstsq(M, rhs, rcond=1e-10)[0]
    out = d.copy()
    out[f] = d[f] + Ainv * (C.T @ lam)
    return out


def grain_volume_change(lab0: np.ndarray, lab1: np.ndarray, voxel_volume: float) -> dict:
    """Voxel-count volume change per grain (label > 0) from lab0 to lab1."""
    n = int(max(lab0.max(), lab1.max())) + 1
    c0 = np.bincount(lab0.ravel(), minlength=n)
    c1 = np.bincount(lab1.ravel(), minlength=n)
    return {int(g): float((c1[g] - c0[g]) * voxel_volume) for g in range(1, n)
            if c0[g] or c1[g]}


def lag_fit(est: dict, n_states: int) -> float:
    """A4: least-squares constant displacement per interval from pair estimates
    est[(k0, k1)] = d over k1 - k0 intervals: v = sum d L / sum L^2 (NaN entries skipped)."""
    num = den = 0.0
    for (k0, k1), d in est.items():
        if np.isfinite(d):
            L = k1 - k0
            num += d * L
            den += L * L
    return num / den if den > 0 else np.nan


# ---------------------------------------------------------------------- displacement
def smoothed_normals_all(S: R.SurfMesh, iters: int = 3) -> np.ndarray:
    """`recon_r1.smoothed_normals` for every triangle at once (on a split mesh the one rings
    never cross faces, so this equals the per-face call)."""
    return R.smoothed_normals(S, np.ones(len(S.triangles), bool), iters)


def displacement(A: R.SurfMesh, B: R.SurfMesh, *, name: str = "mesh") -> dict:
    """Face-mean displacement from split mesh A (earlier) to B (later): arms `sym`
    (closest-point signed normal distance, mean of forward and backward) and `ray` (the same
    hit facet, distance along the source point's smoothed normal), as
    `recon_r1.mesh_displacement` but with the smoothed normals computed once per mesh.
    Returns {arm: EstimatorOutput}; also the area-weighted face areas of A and B."""
    pa = {tuple(p) for p in A.face_pairs().tolist()}
    pb = {tuple(p) for p in B.face_pairs().tolist()}
    pairs = sorted(pa & pb)
    ca, cb, aa, ab_ = A.centroids, B.centroids, A.areas, B.areas
    na, nb = smoothed_normals_all(A), smoothed_normals_all(B)
    res = {k: np.full(len(pairs), np.nan) for k in ("fwd", "bwd", "rfwd", "rbwd", "area")}
    for f, (i, j) in enumerate(pairs):
        ma, mb = A.face_mask(i, j), B.face_mask(i, j)
        sd, _, nf = R.signed_normal_distance(ca[ma], B.vertices, B.triangles[mb])
        cosv = np.clip((na[ma] * nf).sum(1), 0.3, 1.0)
        res["fwd"][f] = -np.average(sd, weights=aa[ma])
        res["rfwd"][f] = -np.average(sd / cosv, weights=aa[ma])
        sd, _, nf = R.signed_normal_distance(cb[mb], A.vertices, A.triangles[ma])
        cosv = np.clip((nb[mb] * nf).sum(1), 0.3, 1.0)
        res["bwd"][f] = np.average(sd, weights=ab_[mb])
        res["rbwd"][f] = np.average(sd / cosv, weights=ab_[mb])
        res["area"][f] = 0.5 * (aa[ma].sum() + ab_[mb].sum())
    P = np.array(pairs, np.int64).reshape(-1, 2)
    out = {"sym": 0.5 * (res["fwd"] + res["bwd"]), "ray": 0.5 * (res["rfwd"] + res["rbwd"])}
    return ({arm: EstimatorOutput(name=f"{name}-{arm}", face_pair=P, face_displacement=d)
             for arm, d in out.items()}, res["area"])
