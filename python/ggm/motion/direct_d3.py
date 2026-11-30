"""D3: integral-invariant curvature from voxel labels (plan step D3).

For a ball B(p, r) centred on a smooth boundary between grains i and j,

    V_i(r) = (2 pi / 3) r^3 + (pi / 8) kappa r^4 + O(r^6),

with kappa = k1 + k2 of face (i, j) in the D-N23 convention (normal i -> j, positive when
the centre of curvature is on j's side; a sphere of grain i has kappa = -2/R and its ball
holds less of i than of j). D-N23 writes the same law for the volume on j's side,
V_j = (2 pi/3) r^3 - (pi/8) kappa r^4. Without a third grain V_i + V_j = (4 pi/3) r^3, so

    kappa = 4 (V_i - V_j) / (pi r^4),

which does not depend on the normalisation of the ball. The r^5 term vanishes: the
height-function terms odd in the tangent coordinates integrate to zero over the disc, and
quadratic-squared and quartic terms enter at r^6, so the truncation bias of kappa is
O(r^2) (exactly zero for a sphere, whose lens volume is the two-term polynomial).

Boundary points are the midpoints of voxel faces shared by a voxel of i and a voxel of j
(estimated from the labels alone, never from the groundtruth surface). Each voxel counts as
a full cube of its label; the ball's share of each cube (sub-voxel weight) is integrated
exactly along one axis and by a 2D midpoint rule over the other two, once per radius and
voxel-face axis. A point whose ball meets a third label (another grain, or label 0 such as
outside the volume) is flagged and left out of the face mean ("junction or wall").

Arms (per point, then the per-face mean):
- `plain`  kappa(r) = 4 (V_i - V_j) / (pi r^4).
- `rich`   Richardson in r^2 with r and 2 r: (4 kappa(r) - kappa(2 r)) / 3, removing the
           O(r^2) truncation term.
- `off`    two-radius offset correction: with D(r) = (V_i - V_j) / 2 and a point lying a
           signed distance delta off the surface (toward j), D(r) = -pi r^2 delta +
           (pi/8) kappa r^4 to leading order, so r and 2 r give delta and kappa per point.
Per-face kappa is the area-weighted mean over the face's valid points: a voxel face of a
surface with unit normal n stands for h^2 / |n|_1 of true area, n from the first moment of
the ball (from the centroid of its i part toward that of its j part).

Lengths in mm, axes (z, y, x), cubic voxels.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .evaluate import EstimatorOutput

ARMS = ("plain", "rich", "off")


# ------------------------------------------------------------------------ ball weights
def ball_weights(radii_vox, axis: int, n_sub: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Sub-voxel ball weights for a ball centred on the midpoint of a voxel face.

    The point sits at voxel centre + e_axis / 2 (voxel units). Returns the integer offsets
    (K, 3) of the voxels that the largest ball touches, relative to the lower voxel, and
    weights (K, n_r): the volume of cube(offset) inside each ball, in voxel units. Exact
    along `axis`, midpoint rule with n_sub^2 columns across it."""
    radii = np.atleast_1d(np.asarray(radii_vox, float))
    rmax = radii.max()
    m = int(np.ceil(rmax + 1))
    g = np.arange(-m, m + 2)
    O = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    rel = O.astype(float)
    rel[:, axis] -= 0.5                                   # cube centre relative to point
    dist = np.linalg.norm(rel, axis=1)
    keep = dist - np.sqrt(3) / 2 < rmax
    O, rel, dist = O[keep], rel[keep], dist[keep]
    W = np.zeros((len(O), len(radii)))
    u = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    others = [a for a in range(3) if a != axis]
    U, Vv = np.meshgrid(u, u, indexing="ij")
    U, Vv = U.ravel(), Vv.ravel()
    for k, r in enumerate(radii):
        full = dist + np.sqrt(3) / 2 <= r
        W[full, k] = 1.0
        part = np.flatnonzero(~full & (dist - np.sqrt(3) / 2 < r))
        if not len(part):
            continue
        c = rel[part]
        a = c[:, others[0]][:, None] + U[None]
        b = c[:, others[1]][:, None] + Vv[None]
        rho2 = a * a + b * b
        half = np.sqrt(np.clip(r * r - rho2, 0, None))     # ball extent along `axis`
        z0 = c[:, axis][:, None] - 0.5
        z1 = z0 + 1.0
        length = np.clip(np.minimum(z1, half) - np.maximum(z0, -half), 0, None)
        W[part, k] = length.mean(1)
    return O, W


@dataclass
class BallKernel:
    radii_vox: np.ndarray
    offsets: list            # per axis (K, 3) int
    weights: list            # per axis (K, n_r)
    rel: list                # per axis (K, 3) cube centre relative to the point
    moment_col: int          # radius index used for the normal

    @staticmethod
    def build(radii_vox, moment_radius_vox: float | None = None, n_sub: int = 32):
        radii = np.atleast_1d(np.asarray(radii_vox, float))
        mr = float(np.median(radii)) if moment_radius_vox is None else moment_radius_vox
        allr = np.append(radii, mr)
        offs, ws, rels = [], [], []
        for ax in range(3):
            O, W = ball_weights(allr, ax, n_sub)
            rel = O.astype(float)
            rel[:, ax] -= 0.5
            offs.append(O)
            ws.append(W)
            rels.append(rel)
        return BallKernel(radii, offs, ws, rels, len(radii))


# ------------------------------------------------------------------------ boundary points
def boundary_points(labels: np.ndarray):
    """Voxel faces between two different nonzero labels.

    Returns (idx (N, 3) int of the lower voxel, axis (N,), lab_lo (N,), lab_hi (N,)) where
    lab_lo is the label of the lower voxel along `axis`."""
    out = []
    for ax in range(3):
        a = np.moveaxis(labels, ax, 0)
        x, y = a[:-1], a[1:]
        m = (x != y) & (x > 0) & (y > 0)
        idx = np.argwhere(m)
        idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)
        out.append((idx, np.full(len(idx), ax), x[m], y[m]))
    idx = np.concatenate([o[0] for o in out]).astype(np.int64)
    axis = np.concatenate([o[1] for o in out])
    lo = np.concatenate([o[2] for o in out]).astype(np.int64)
    hi = np.concatenate([o[3] for o in out]).astype(np.int64)
    return idx, axis, lo, hi


@dataclass
class PointCurvature:
    """Per boundary point: position (mm), pair (i < j), ball volumes and curvature."""
    points: np.ndarray        # (N, 3) mm
    pair: np.ndarray          # (N, 2) i < j
    vi: np.ndarray            # (N, n_r) volume of grain i in the ball, voxel units
    vj: np.ndarray            # (N, n_r)
    other: np.ndarray         # (N, n_r) volume of any third label
    normal: np.ndarray        # (N, 3) unit normal i -> j from the ball's first moment
    radii_vox: np.ndarray
    h: float                  # mm

    @property
    def valid(self) -> np.ndarray:               # (N, n_r): no third label in the ball
        return self.other <= 0

    @property
    def area_weight(self) -> np.ndarray:         # true area per voxel face / h^2
        return 1.0 / np.abs(self.normal).sum(1)

    def kappa(self, arm: str = "plain") -> np.ndarray:
        """(N, n_r) kappa in 1/mm (NaN where undefined or a third label is in the ball).
        For `rich` and `off`, column k uses radii r_k and 2 r_k (NaN if 2 r_k is absent)."""
        r = self.radii_vox
        D = (self.vi - self.vj) / 2
        k_plain = 8 * D / (np.pi * r ** 4) / self.h
        k_plain = np.where(self.valid, k_plain, np.nan)
        if arm == "plain":
            return k_plain
        out = np.full_like(k_plain, np.nan)
        for a, ra in enumerate(r):
            b = np.flatnonzero(np.isclose(r, 2 * ra))
            if not len(b):
                continue
            b = b[0]
            if arm == "rich":
                out[:, a] = (4 * k_plain[:, a] - k_plain[:, b]) / 3
            elif arm == "off":
                ok = self.valid[:, a] & self.valid[:, b]
                k = 8 * (D[:, b] / (np.pi * r[b] ** 2) - D[:, a] / (np.pi * ra ** 2)) \
                    / (r[b] ** 2 - ra ** 2) / self.h
                out[:, a] = np.where(ok, k, np.nan)
            else:
                raise ValueError(arm)
        return out


def point_curvature(labels: np.ndarray, spacing, origin, radii_vox, *,
                    kernel: BallKernel | None = None, chunk: int = 3000) -> PointCurvature:
    """Ball volumes at every boundary point for every radius (voxel units)."""
    sp = np.broadcast_to(np.asarray(spacing, float), (3,))
    if not np.allclose(sp, sp[0]):
        raise ValueError("D3 assumes cubic voxels")
    h = float(sp[0])
    kernel = kernel or BallKernel.build(radii_vox)
    radii = kernel.radii_vox
    nr = len(radii)
    idx, axis, lo, hi = boundary_points(labels)
    m = int(np.ceil(radii.max() + 1)) + 2
    lab = np.pad(labels.astype(np.int32), m, constant_values=0)
    N = len(idx)
    vi = np.zeros((N, nr))
    vj = np.zeros((N, nr))
    oth = np.zeros((N, nr))
    nrm = np.zeros((N, 3))
    pi_, pj_ = np.minimum(lo, hi), np.maximum(lo, hi)
    for ax in range(3):
        sel = np.flatnonzero(axis == ax)
        O, W, rel = kernel.offsets[ax], kernel.weights[ax], kernel.rel[ax]
        Wr = W[:, :nr].astype(np.float32)
        Wm = (W[:, kernel.moment_col][:, None] * rel).astype(np.float32)
        flat_off = np.ravel_multi_index((O + m).T, lab.shape) - np.ravel_multi_index(
            (np.zeros(3, int) + m), lab.shape)
        for s in range(0, len(sel), chunk):
            q = sel[s:s + chunk]
            base = np.ravel_multi_index((idx[q] + m).T, lab.shape)
            L = lab.ravel()[base[:, None] + flat_off[None]]
            Ii = (L == pi_[q, None]).astype(np.float32)
            Ij = (L == pj_[q, None]).astype(np.float32)
            vi[q] = Ii @ Wr
            vj[q] = Ij @ Wr
            oth[q] = (1.0 - Ii - Ij) @ Wr        # exactly 0 without a third label
            nrm[q] = (Ij - Ii) @ Wm
    nn = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.where(nn > 0, nn, 1)
    pts_vox = idx.astype(float)
    pts_vox[np.arange(N), axis] += 0.5
    pts = np.asarray(origin, float) + h * pts_vox
    return PointCurvature(points=pts, pair=np.stack([pi_, pj_], 1), vi=vi, vj=vj, other=oth,
                          normal=nrm, radii_vox=radii, h=h)


# ------------------------------------------------------------------------ per face
def face_means(pc: PointCurvature, values: np.ndarray):
    """Area-weighted mean per pair of (N, n_r) values, ignoring NaN.

    Returns (pairs (F, 2), means (F, n_r), n_valid (F, n_r), n_points (F,))."""
    w = pc.area_weight
    pairs, inv = np.unique(pc.pair, axis=0, return_inverse=True)
    inv = inv.ravel()
    F, nr = len(pairs), values.shape[1]
    ok = np.isfinite(values)
    wv = np.where(ok, w[:, None] * np.nan_to_num(values), 0.0)
    ww = np.where(ok, w[:, None], 0.0)
    num = np.zeros((F, nr))
    den = np.zeros((F, nr))
    cnt = np.zeros((F, nr), int)
    np.add.at(num, inv, wv)
    np.add.at(den, inv, ww)
    np.add.at(cnt, inv, ok.astype(int))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(den > 0, num / den, np.nan)
    return pairs, mean, cnt, np.bincount(inv, minlength=F)


def estimate(vol, r_over_h: float, *, arm: str = "plain", pc: PointCurvature | None = None,
             radii_vox=None, name: str | None = None) -> EstimatorOutput:
    """D3 estimator output for a MeasuredVolume at ball radius r = r_over_h * h.

    Per-face curvature (NaN for a face with no valid point) and per-point patches. Pass a
    precomputed `pc` (with `radii_vox` containing r_over_h, and 2 r_over_h for `rich` and
    `off`) to reuse ball volumes across radii and arms."""
    t0 = time.perf_counter()
    if pc is None:
        radii_vox = radii_vox if radii_vox is not None else (
            [r_over_h] if arm == "plain" else [r_over_h, 2 * r_over_h])
        pc = point_curvature(vol.labels, vol.spacing, vol.origin, radii_vox)
    col = int(np.flatnonzero(np.isclose(pc.radii_vox, r_over_h))[0])
    k = pc.kappa(arm)
    pairs, mean, _, _ = face_means(pc, k)
    ok = np.isfinite(k[:, col])
    return EstimatorOutput(
        name=name or f"D3-{arm}-r{r_over_h:g}h", face_pair=pairs, face_curvature=mean[:, col],
        patch_points=pc.points[ok], patch_pair=pc.pair[ok], patch_curvature=k[ok, col],
        wall_s=time.perf_counter() - t0,
        meta=dict(r_over_h=r_over_h, arm=arm, n_points=int(len(k)), n_valid=int(ok.sum())))


# ------------------------------------------------------------------------ continuum reference
def continuum_kappa(in_i, point, normal, radii, *, n_rho: int = 96, n_phi: int = 96,
                    n_scan: int = 33, n_bisect: int = 40) -> np.ndarray:
    """Integral-invariant kappa(r) of the exact (unvoxelized) boundary at one surface point.

    `in_i(P)` tells whether points P (M, 3) lie in grain i; `normal` is the unit normal
    i -> j at `point`. The boundary is taken as a graph z = f(x, y) over the tangent plane
    inside the ball (true while r is below the local radii of curvature), so
    V_i - (2 pi/3) r^3 = integral over the disc of clip(f, -H, H), H = sqrt(r^2 - rho^2);
    f comes from bisection of the indicator along each normal line, the disc integral from
    Gauss-Legendre in rho and the trapezoid rule in phi. Returns 4 (V_i - V_j) / (pi r^4)
    per radius: the curvature D3 would report with exact labels and an exact centre, i.e.
    the truncation part of its error."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    out = []
    xg, wg = np.polynomial.legendre.leggauss(n_rho)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    for r in np.atleast_1d(radii):
        rho = (xg + 1) * r / 2
        wr = wg * r / 2 * rho                                  # rho d rho
        R_, P_ = np.meshgrid(rho, phi, indexing="ij")
        base = (point + (R_ * np.cos(P_)).reshape(-1, 1) * e1
                + (R_ * np.sin(P_)).reshape(-1, 1) * e2)
        H = np.sqrt(np.clip(r * r - R_.ravel() ** 2, 0, None))
        z = np.linspace(-1, 1, n_scan)[None] * H[:, None]       # (L, n_scan)
        pts = base[:, None] + z[..., None] * n
        ins = in_i(pts.reshape(-1, 3)).reshape(z.shape)
        # f: the crossing nearest z = 0; i below (z < f), j above
        f = np.empty(len(H))
        all_i, all_j = ins.all(1), ~ins.any(1)
        f[all_i], f[all_j] = H[all_i], -H[all_j]
        mixed = np.flatnonzero(~all_i & ~all_j)
        if len(mixed):
            zi = z[mixed]
            flips = ins[mixed, 1:] != ins[mixed, :-1]
            mid = (n_scan - 1) / 2
            dist = np.where(flips, np.abs(np.arange(n_scan - 1) + 0.5 - mid), np.inf)
            k = dist.argmin(1)
            lo, hi = zi[np.arange(len(mixed)), k], zi[np.arange(len(mixed)), k + 1]
            in_lo = ins[mixed, k]
            b = base[mixed]
            for _ in range(n_bisect):
                m = (lo + hi) / 2
                im = in_i(b + m[:, None] * n)
                same = im == in_lo
                lo = np.where(same, m, lo)
                hi = np.where(same, hi, m)
            f[mixed] = (lo + hi) / 2
        g = np.clip(f, -H, H).reshape(R_.shape)
        dV = (wr[:, None] * g).sum() * (2 * np.pi / n_phi)    # V_i - half ball
        out.append(8 * dV / (np.pi * r ** 4))
    return np.array(out)
