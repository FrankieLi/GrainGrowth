"""D5: parametric band fit per face, with an error bar from the fit itself (plan step D5).

Per face (i, j), i < j, normal from i to j and kappa = k1 + k2 positive with the centre of
curvature on j's side (D-20261130-N23). Everything comes from the measured labels.

Patches. The face's boundary points (midpoints of voxel faces between i and j) are thinned to
patch centres at spacing rho (greedy, in a fixed order); every boundary point belongs to the
cell of its nearest centre. Each patch gets a local frame (u1, u2, z) from the boundary
points within rho of its centre: z along the smallest principal axis, oriented from i to j.

Height model. In the frame, the boundary is the zero set of

    F(u, z) = z - a - b.u - (1/2) u^T C u - (gamma/2) (z - a)^2,

with gamma = tr(C)/2 for the "osc" model (exact for a sphere of any radius, half the plain
quadric's error for a cylinder) and gamma = 0 for the plain quadric ("quad"). The voxel labels
in a band (|u| <= rho, |z - f0(u)| <= W, f0 the initial quadric) are fitted by volume
(moment) matching, method "mom" (default): with smooth weights psi_k(u) w(u) omega(z - f0)
(psi = 1, u1, u2, u1^2/2, u1 u2, u2^2/2; w = (1 - |u|^2/rho^2)^2; omega a cos^2 taper of
half-width W), the lattice sums sum_x psi_k w omega (y_x - 1/2) over the voxels (y = 1 for j)
are matched to their integrals under the model, -integral psi_k w Omega(f(u) - f0(u)) du with
Omega' = omega and f the height of F = 0. A lattice sum is an unbiased sampler of the integral
under random sub-voxel placement, so the fit is unbiased in expectation whenever the model
spans the surface (6 equations, 6 unknowns a, b1, b2, C11, C12, C22; Newton in voxel units).
Method "ls" instead fits P(label = j) = Phi(F/(|grad F| s)) by least squares with a fixed
width s; it is biased on curved faces (kappa 4% low at s = 0.29 h to 40% low at s = 1 h on
a sphere of R = 15 h, rho = 4 h, even with exactly labelled random points) and is kept only
to document that.

Values per patch: the offset a (mm, along the patch normal, at the patch centre) and kappa at
(u = 0, z = a), kappa = -div(grad F / |grad F|).

Error bars. Per patch (method "mom"), the count in the band is modelled as quantised: each
boundary crossing (6-neighbour pair of band voxels with different labels) adds an independent
1/12 voxel^2 to the variance of the moments, propagated through the inverse Jacobian
(delta method for kappa). Method "ls" uses a cluster sandwich over lattice columns instead.
Face means are cell-area weighted means over the kept patches; their fit variance is
sum A_c^2 var_c / (sum A_c)^2 (patches taken as independent). A coverage term
(1 - c) sd_w(v_c) is added, with c the fraction of the face's cell area whose patch was kept:
the unseen part of the face may differ from the seen part by about the scatter between
patches. The between-patch standard error sd_w(v_c) |w| is returned as a second error bar.

Displacement between two states on the same grid: every state-0 patch is refitted to the
state-1 labels in the same frame, starting from the count-based shift of its quadric; the
patch displacement is a1 - a0 (positive when i grows), its variance var0 + var1.

Junctions (R3, D-N78 and D-N80): band voxels whose foot point on f0 lies closer than
max(jmask, W) to a third label (another grain, label 0, or the volume edge) are dropped, and the
model integral skips the same foot points, so data and model cover one region; a patch is kept
when its centre is at least jmask from a third label and at least `min_keep` of its band voxels
remain. With jmask = 0 nothing is masked and third-label voxels count as y = 1/2.

Lengths in mm, coordinates (z, y, x), cubic voxels.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr

from .evaluate import EstimatorOutput

SQ2PI = np.sqrt(2.0 * np.pi)


@dataclass(frozen=True)
class D5Params:
    rho_over_h: float = 6.0          # patch (fit disc) radius
    spacing_over_rho: float = 0.5    # patch centre spacing / rho
    s_over_h: float = 0.5            # occupancy profile width
    band_over_h: float = 3.0         # band half-width W around the initial surface
    jmask_over_h: float = 3.0        # junction mask distance (0: no mask)
    min_keep: float = 0.5            # fraction of band voxels left after the mask
    min_vox: int = 40                # fewer band voxels: patch not fitted
    model: str = "osc"               # "osc" or "quad"
    n_iter: int = 30
    method: str = "mom"              # "mom" (volume matching) or "ls" (probit least squares)
    shift_over_h: float = 6.0        # extra band for the state-1 search (displacement)
    seed: int = 0                    # patch-centre jitter


# ====================================================================== boundary points
def boundary_points(labels: np.ndarray, origin, h: float):
    """Voxel faces between two different nonzero labels: points (N, 3) mm, pair (N, 2) i < j,
    dir (N, 3) unit vector from i to j (along the voxel-face axis)."""
    org = np.asarray(origin, float)
    P, Q, D = [], [], []
    for ax in range(3):
        a = np.moveaxis(labels, ax, 0)
        x, y = a[:-1], a[1:]
        m = (x != y) & (x > 0) & (y > 0)
        idx = np.argwhere(m).astype(float)
        idx[:, 0] += 0.5
        idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)
        lo, hi = x[m].astype(np.int64), y[m].astype(np.int64)
        P.append(org + h * idx)
        Q.append(np.stack([np.minimum(lo, hi), np.maximum(lo, hi)], 1))
        e = np.zeros((len(lo), 3))
        e[:, ax] = np.where(lo < hi, 1.0, -1.0)         # lower voxel is i: i -> j along +ax
        D.append(e)
    return np.concatenate(P), np.concatenate(Q).astype(np.int64), np.concatenate(D)


def third_points(labels: np.ndarray, origin, h: float, pair) -> np.ndarray:
    """Midpoints of voxel faces between {i, j} and any other label (label 0 included)."""
    org = np.asarray(origin, float)
    i, j = pair
    inp = (labels == i) | (labels == j)
    out = []
    for ax in range(3):
        a = np.moveaxis(inp, ax, 0)
        lab = np.moveaxis(labels, ax, 0)
        m = (a[:-1] != a[1:])
        idx = np.argwhere(m).astype(float)
        idx[:, 0] += 0.5
        idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)
        out.append(org + h * idx)
        del lab
    return np.concatenate(out) if out else np.zeros((0, 3))


class ThirdDistance:
    """Distance (mm) to the nearest third label of a face, including the volume edge."""

    def __init__(self, labels, origin, h, pair):
        self.org = np.asarray(origin, float)
        self.h = h
        self.shape = np.asarray(labels.shape)
        P = third_points(labels, origin, h, pair)
        self.tree = cKDTree(P) if len(P) else None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        g = (x - self.org) / self.h                       # voxel index coordinates
        wall = np.minimum(g + 0.5, self.shape - 0.5 - g).min(-1) * self.h
        if self.tree is None:
            return wall
        d, _ = self.tree.query(x)
        return np.minimum(d, wall)


# ====================================================================== patches
def patch_centres(points: np.ndarray, spacing: float) -> np.ndarray:
    """Greedy thinning in a fixed (lexicographic grid) order: indices of points whose mutual
    distances are at least `spacing`."""
    if not len(points):
        return np.zeros(0, int)
    cell = spacing / 2
    key = np.floor((points - points.min(0)) / cell).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)       # one candidate per half cell
    cand = np.sort(first)
    acc, grid = [], {}
    for k in cand:
        p = points[k]
        g = tuple(np.floor(p / spacing).astype(np.int64))
        ok = True
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for q in grid.get((g[0] + dz, g[1] + dy, g[2] + dx), ()):
                        if np.sum((points[q] - p) ** 2) < spacing ** 2:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            acc.append(k)
            grid.setdefault(g, []).append(k)
    return np.array(acc, int)


@dataclass
class Frame:
    centre: np.ndarray       # (3,) mm
    E: np.ndarray            # (3, 3) rows e1, e2, n (n from i to j)

    def local(self, x, h):
        return (x - self.centre) @ self.E.T / h          # voxel units (u1, u2, z)


def make_frame(centre, pts, dirs) -> Frame | None:
    if len(pts) < 6:
        return None
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2]
    if n @ dirs.sum(0) < 0:
        n = -n
    e1 = vt[0]
    e2 = np.cross(n, e1)
    return Frame(centre=np.asarray(centre, float), E=np.stack([e1, e2, n]))


# ====================================================================== the fit
def _F(p, U, Z, gamma_mode):
    a, b1, b2, c11, c12, c22 = p
    u1, u2 = U[:, 0], U[:, 1]
    g = 0.5 * (c11 + c22) if gamma_mode == "osc" else 0.0
    dz = Z - a
    F = dz - b1 * u1 - b2 * u2 - 0.5 * (c11 * u1 ** 2 + 2 * c12 * u1 * u2 + c22 * u2 ** 2) \
        - 0.5 * g * dz ** 2
    gu1 = b1 + c11 * u1 + c12 * u2
    gu2 = b2 + c12 * u1 + c22 * u2
    gz = 1.0 - g * dz
    return F / np.sqrt(gu1 ** 2 + gu2 ** 2 + gz ** 2)


def kappa_of(p, gamma_mode) -> float:
    """kappa = -div(grad F/|grad F|) at (u = 0, z = a), voxel units."""
    a, b1, b2, c11, c12, c22 = p
    g = 0.5 * (c11 + c22) if gamma_mode == "osc" else 0.0
    gv = np.array([-b1, -b2, 1.0])
    H = np.array([[-c11, -c12, 0.0], [-c12, -c22, 0.0], [0.0, 0.0, -g]])
    n2 = gv @ gv
    return float(-(n2 * np.trace(H) - gv @ H @ gv) / n2 ** 1.5)


@dataclass
class FitResult:
    ok: bool
    p: np.ndarray
    cov: np.ndarray
    kappa: float                   # voxel units
    var_kappa: float
    n_vox: int
    n_iter: int


def fit_patch(U, Z, y, s, gamma_mode="osc", p0=None, n_iter=30, cluster=None,
              order=2) -> FitResult:
    """Least-squares fit of Phi(F/(|grad F| s)) to labels y (0 = i, 1 = j); voxel units.
    order 1 fits a plane (C = 0)."""
    npar = 6 if order == 2 else 3
    p = np.zeros(6) if p0 is None else np.asarray(p0, float).copy()
    if order == 1:
        p[3:] = 0.0
    lam = 1e-3
    eps = 1e-6

    def resid_jac(p):
        t = _F(p, U, Z, gamma_mode) / s
        r = y - ndtr(t)
        J = np.empty((len(y), npar))
        for k in range(npar):
            dp = np.zeros(6)
            dp[k] = eps
            J[:, k] = (_F(p + dp, U, Z, gamma_mode) - _F(p - dp, U, Z, gamma_mode)) / (2 * eps * s)
        J *= np.exp(-0.5 * t ** 2)[:, None] / SQ2PI          # dP/dp
        return r, J

    r, J = resid_jac(p)
    cost = r @ r
    it = 0
    for it in range(1, n_iter + 1):
        A = J.T @ J
        g = J.T @ r
        Ad = A + lam * np.diag(np.diag(A) + 1e-12)
        try:
            d = np.linalg.solve(Ad, g)
        except np.linalg.LinAlgError:
            break
        pn = p.copy()
        pn[:npar] += d
        rn, Jn = resid_jac(pn)
        cn = rn @ rn
        if cn <= cost:
            p, r, J, cost = pn, rn, Jn, cn
            lam = max(lam / 3, 1e-7)
            if np.max(np.abs(d)) < 1e-7:
                break
        else:
            lam *= 4
            if lam > 1e6:
                break
    A = J.T @ J
    try:
        Ai = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return FitResult(False, p, np.full((6, 6), np.nan), np.nan, np.nan, len(y), it)
    sc = J * r[:, None]
    if cluster is not None:
        _, inv = np.unique(cluster, return_inverse=True)
        S = np.zeros((inv.max() + 1, npar))
        np.add.at(S, inv.ravel(), sc)
    else:
        S = sc
    cov_s = Ai @ (S.T @ S) @ Ai
    cov = np.zeros((6, 6))
    cov[:npar, :npar] = cov_s
    if order == 2:
        k = kappa_of(p, gamma_mode)
        gk = np.zeros(6)
        for q in range(6):
            dp = np.zeros(6)
            dp[q] = 1e-6
            gk[q] = (kappa_of(p + dp, gamma_mode) - kappa_of(p - dp, gamma_mode)) / 2e-6
        vk = float(gk @ cov @ gk)
    else:
        k, vk = np.nan, np.nan
    ok = bool(np.all(np.isfinite(p)) and np.isfinite(cov[0, 0]) and abs(p[0]) < 3
              and np.max(np.abs(p[3:])) < 1.0)
    return FitResult(ok, p, cov, k, vk, len(y), it)


# ====================================================================== per volume
@dataclass
class Patch:
    pair: tuple
    frame: Frame
    cell_area: float               # mm^2 (L1-corrected voxel-face count of its cell)
    centre_dj: float               # mm, centre distance to a third label
    kept: bool = False
    fit: FitResult | None = None
    n_band: int = 0
    n_used: int = 0
    used_keys: np.ndarray | None = None   # flat voxel indices used by the fit


@dataclass
class FaceFit:
    """Per-state patch fits of one measured volume."""
    h: float
    params: D5Params
    patches: list
    labels: np.ndarray
    origin: np.ndarray
    third: dict = field(default_factory=dict)
    n_fit_iter: int = 0


def _band_voxels(labels, origin, h, fr: Frame, rho, half, pair, f0=None, extra=0.0,
                 any_label=False):
    """Flat indices, local coordinates and labels (0/1) of voxels of i or j within |u| <= rho
    and |z - f0(u)| <= half (+ extra), f0 the initial height (a, b, C) in voxel units."""
    R = rho + half + extra + 1
    ci = np.rint((fr.centre - origin) / h).astype(int)
    lo = np.maximum(ci - int(np.ceil(R)), 0)
    hi = np.minimum(ci + int(np.ceil(R)) + 1, labels.shape)
    sub = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    i, j = pair
    m = (sub == i) | (sub == j)
    if any_label:
        m = np.ones_like(m)
    idx = np.argwhere(m) + lo
    if not len(idx):
        return None
    x = origin + h * idx
    L = fr.local(x, h)
    U, Z = L[:, :2], L[:, 2]
    sel = (U ** 2).sum(1) <= rho ** 2
    if f0 is not None:
        a, b1, b2, c11, c12, c22 = f0
        zf = a + b1 * U[:, 0] + b2 * U[:, 1] + 0.5 * (c11 * U[:, 0] ** 2
                                                    + 2 * c12 * U[:, 0] * U[:, 1]
                                                    + c22 * U[:, 1] ** 2)
        sel &= np.abs(Z - zf) <= half + extra
    else:
        sel &= np.abs(Z) <= half + extra
    idx, U, Z = idx[sel], U[sel], Z[sel]
    lv = labels[idx[:, 0], idx[:, 1], idx[:, 2]]
    y = np.where(lv == j, 1.0, np.where(lv == i, 0.0, -1.0))     # -1: third label
    flat = np.ravel_multi_index(idx.T, labels.shape)
    return flat, x[sel], U, Z, y


def _init_quadric(Lp):
    """Least-squares quadric z(u) through boundary points in local voxel coordinates."""
    u1, u2, z = Lp[:, 0], Lp[:, 1], Lp[:, 2]
    A = np.stack([np.ones_like(u1), u1, u2, 0.5 * u1 ** 2, u1 * u2, 0.5 * u2 ** 2], 1)
    if len(z) < 12:
        return np.zeros(6)
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    c[3:] = np.clip(c[3:], -0.5, 0.5)
    return c


def _quad(p, U):
    a, b1, b2, c11, c12, c22 = p
    return a + b1 * U[:, 0] + b2 * U[:, 1] + 0.5 * (c11 * U[:, 0] ** 2
                                                  + 2 * c12 * U[:, 0] * U[:, 1]
                                                  + c22 * U[:, 1] ** 2)


def height_osc(p, U, gamma_mode="osc"):
    """Height z(u) of the zero set of F: z - a = q + (gamma/2)(z - a)^2, q the quadric
    without offset, solved as 2 q / (1 + sqrt(1 - 2 gamma q))."""
    q = _quad(p, U) - p[0]
    g = 0.5 * (p[3] + p[5]) if gamma_mode == "osc" else 0.0
    disc = np.sqrt(np.maximum(1.0 - 2.0 * g * q, 1e-12))
    return p[0] + 2.0 * q / (1.0 + disc)


def _basis(U, rho):
    u1, u2 = U[:, 0] / rho, U[:, 1] / rho
    return np.stack([np.ones_like(u1), u1, u2, 0.5 * u1 ** 2, u1 * u2, 0.5 * u2 ** 2], 1)


def _lat_w(U, rho):
    return np.clip(1.0 - (U ** 2).sum(1) / rho ** 2, 0.0, None) ** 2


def _omega(t, W):
    return np.where(np.abs(t) < W, np.cos(0.5 * np.pi * t / W) ** 2, 0.0)


def _Omega(t, W):
    tc = np.clip(t, -W, W)
    return 0.5 * tc + W / (2 * np.pi) * np.sin(np.pi * tc / W)


_GRIDS = {}


def _ugrid(rho, step=0.25):
    key = (rho, step)
    if key not in _GRIDS:
        g = np.arange(-rho + step / 2, rho, step)
        G = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        _GRIDS[key] = (G[(G ** 2).sum(1) < rho ** 2], step * step)
    return _GRIDS[key]


def fit_patch_moments(U, Z, y, Ub, Zb, f0, rho, W, gamma_mode="osc", grid_mask=None,
                      n_iter=20) -> FitResult:
    """Volume (moment) matching in voxel units. Data: m_k = sum_x psi_k w omega (y - 1/2)
    over the band voxels; model: I_k = integral psi_k w (-Omega(f(u) - f0(u))) du over the
    disc. The lattice sum is an unbiased sampler of the integral for any sub-voxel placement,
    so the fit is unbiased in expectation when the model spans the surface. Variance: 1/12
    voxel^2 of count per boundary crossing (Ub, Zb), crossings independent."""
    G, dA = _ugrid(rho)
    if grid_mask is not None:
        G = G[grid_mask]
    psiG = _basis(G, rho) * (_lat_w(G, rho) * dA)[:, None]
    f0G = _quad(f0, G)
    g_x = _basis(U, rho) * (_lat_w(U, rho) * _omega(Z - _quad(f0, U), W))[:, None]
    m = g_x.T @ (y - 0.5)

    def I(p):
        return psiG.T @ (-_Omega(height_osc(p, G, gamma_mode) - f0G, W))

    def jac(p):
        J = np.empty((6, 6))
        for k in range(6):
            dp = np.zeros(6)
            dp[k] = 1e-6 if k < 3 else 1e-7
            J[:, k] = (I(p + dp) - I(p - dp)) / (2 * dp[k])
        return J

    p = np.asarray(f0, float).copy()
    R = I(p) - m
    it = 0
    for it in range(1, n_iter + 1):
        J = jac(p)
        try:
            d = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:
            break
        step = 1.0
        nr = np.linalg.norm(R)
        while step > 1e-3:
            pn = p + step * d
            Rn = I(pn) - m
            if np.linalg.norm(Rn) < nr:
                break
            step *= 0.5
        p, R = pn, Rn
        if np.max(np.abs(step * d)) < 1e-8:
            break
    J = jac(p)
    try:
        Ji = np.linalg.inv(J)
    except np.linalg.LinAlgError:
        return FitResult(False, p, np.full((6, 6), np.nan), np.nan, np.nan, len(y), it)
    gb = _basis(Ub, rho) * (_lat_w(Ub, rho) * _omega(Zb - _quad(f0, Ub), W))[:, None]
    V = gb.T @ gb / 12.0
    cov = Ji @ V @ Ji.T
    k = kappa_of(p, gamma_mode)
    gk = np.zeros(6)
    for q in range(6):
        dp = np.zeros(6)
        dp[q] = 1e-6
        gk[q] = (kappa_of(p + dp, gamma_mode) - kappa_of(p - dp, gamma_mode)) / 2e-6
    vk = float(gk @ cov @ gk)
    ok = bool(np.all(np.isfinite(p)) and np.isfinite(cov[0, 0])
              and abs(p[0] - f0[0]) < W - 0.5 and np.max(np.abs(p[3:])) < 1.0
              and np.linalg.norm(R) < 1e-6 * max(np.linalg.norm(m), 1.0))
    return FitResult(ok, p, cov, k, vk, len(y), it)


def _crossings(flat, X, y, shape):
    """Midpoints (mm) of 6-neighbour voxel pairs inside the band whose labels differ."""
    o = np.argsort(flat)
    fs, Xs, ys = flat[o], X[o], y[o]
    out = []
    strides = (shape[1] * shape[2], shape[2], 1)
    for st in strides:
        nb = fs + st
        k = np.searchsorted(fs, nb)
        k = np.minimum(k, len(fs) - 1)
        hit = (fs[k] == nb) & (ys[k] != ys)
        out.append(0.5 * (Xs[hit] + Xs[k[hit]]))
    return np.concatenate(out) if out else np.zeros((0, 3))


def _fit_on(labels, origin, h, fr, pair, prm: D5Params, td: ThirdDistance | None, p0,
            extra=0.0, passes=2):
    rho, W, s = prm.rho_over_h, prm.band_over_h, prm.s_over_h
    p = np.asarray(p0, float)
    res = None
    mask_on = td is not None and prm.jmask_over_h > 0
    jm = max(prm.jmask_over_h, W) * h if prm.method == "mom" else prm.jmask_over_h * h
    for ps in range(passes):
        got = _band_voxels(labels, origin, h, fr, rho, W, pair, p, extra if ps == 0 else 0.0,
                           any_label=prm.method == "mom")
        if got is None:
            return None
        flat, X, U, Z, y = got
        if prm.method == "mom":
            def foot(Uq):
                return fr.centre + h * (Uq[:, :1] * fr.E[0] + Uq[:, 1:2] * fr.E[1]
                                        + _quad(p, Uq)[:, None] * fr.E[2])
            keep = np.ones(len(y), bool)
            gm = None
            if mask_on:
                G, _ = _ugrid(rho)
                FG = foot(G)
                # exact shortcut: when even the farthest foot point is jm clear of every
                # third label, nothing is masked and the tree queries are skipped
                FU = foot(U)
                far = np.sqrt(max(((FG - fr.centre) ** 2).sum(1).max(initial=0.0),
                                  ((FU - fr.centre) ** 2).sum(1).max(initial=0.0)))
                if td(fr.centre[None])[0] - far < jm:
                    keep = td(FU) >= jm
                    gm = td(FG) >= jm
            third = y < 0
            n_band = len(y)
            if mask_on:
                keep &= ~third
            yk = np.where(third, 0.5, y)[keep]
            if n_band < prm.min_vox or keep.sum() < max(prm.min_vox, prm.min_keep * n_band) \
                    or yk.min() == yk.max():
                return dict(ok=False, n_band=n_band, n_used=int(keep.sum()))
            Xb = _crossings(flat[keep], X[keep], yk, labels.shape)
            Lb = fr.local(Xb, h)
            res = fit_patch_moments(U[keep], Z[keep], yk, Lb[:, :2], Lb[:, 2], p, rho, W,
                                    prm.model, grid_mask=gm, n_iter=prm.n_iter)
            p = res.p.copy()
            flat = flat[keep]
            n_used = int(keep.sum())
            continue
        n_band = len(y)
        keep = np.ones(n_band, bool)
        if mask_on:
            keep = td(X) >= jm
        if n_band < prm.min_vox or keep.sum() < max(prm.min_vox, prm.min_keep * n_band) \
                or y[keep].min() == y[keep].max():
            return dict(ok=False, n_band=n_band, n_used=int(keep.sum()))
        U, Z, y, flat = U[keep], Z[keep], y[keep], flat[keep]
        cl = np.floor(U[:, 0]).astype(np.int64) * 100003 + np.floor(U[:, 1]).astype(np.int64)
        res = fit_patch(U, Z, y, s, prm.model, p0=p, n_iter=prm.n_iter, cluster=cl)
        p = res.p
        n_used = len(y)
    return dict(ok=res.ok, fit=res, n_band=n_band, n_used=n_used, used=flat)


def fit_volume(vol, prm: D5Params = D5Params(), pairs=None) -> FaceFit:
    """Patch fits for every face (or the given pairs) of one MeasuredVolume."""
    lab = np.asarray(vol.labels)
    h = float(np.asarray(vol.spacing, float)[0])
    org = np.asarray(vol.origin, float)
    P, Q, D = boundary_points(lab, org, h)
    rho = prm.rho_over_h * h
    patches = []
    third = {}
    nit = 0
    up = np.unique(Q, axis=0) if len(Q) else np.zeros((0, 2), int)
    want = None if pairs is None else {tuple(map(int, p)) for p in pairs}
    for i, j in up.tolist():
        if want is not None and (i, j) not in want:
            continue
        sel = np.flatnonzero((Q[:, 0] == i) & (Q[:, 1] == j))
        pts, dirs = P[sel], D[sel]
        td = ThirdDistance(lab, org, h, (i, j))
        third[(i, j)] = td
        ci = patch_centres(pts, rho * prm.spacing_over_rho)
        tree = cKDTree(pts)
        jit = np.random.default_rng([prm.seed, i, j]).uniform(-0.5, 0.5, (len(ci), 3))
        _, cell = cKDTree(pts[ci] + jit * h).query(pts)
        for k, c in enumerate(ci):
            # the patch region must not be anchored to the lattice: a seeded uniform
            # sub-voxel jitter of the centre makes its placement uniform
            cen = pts[c] + jit[k] * h
            near = tree.query_ball_point(cen, rho)
            fr = make_frame(cen, pts[near], dirs[near])
            mine = cell == k
            if fr is None:
                patches.append(Patch((i, j), Frame(pts[c], np.eye(3)), 0.0, 0.0))
                continue
            l1 = np.abs(fr.E[2]).sum()
            area = mine.sum() * h * h / l1
            dj = float(td(cen[None])[0])
            pt = Patch((i, j), fr, area, dj)
            patches.append(pt)
            if prm.jmask_over_h > 0 and dj < prm.jmask_over_h * h:
                continue
            p0 = _init_quadric(fr.local(pts[near], h))
            got = _fit_on(lab, org, h, fr, (i, j), prm, td, p0)
            if got is None:
                continue
            pt.n_band, pt.n_used = got["n_band"], got["n_used"]
            if got["ok"]:
                pt.kept, pt.fit, pt.used_keys = True, got["fit"], got["used"]
                nit += got["fit"].n_iter
    return FaceFit(h=h, params=prm, patches=patches, labels=lab, origin=org, third=third,
                   n_fit_iter=nit)


# ====================================================================== face means
@dataclass
class FaceValues:
    pair: np.ndarray          # (F, 2)
    value: np.ndarray         # (F,) mm or 1/mm
    sigma_fit: np.ndarray     # (F,)
    sigma_cov: np.ndarray     # (F,)
    sigma_scatter: np.ndarray  # (F,) between-patch SE, patches taken as independent
    coverage: np.ndarray      # (F,) cell-area fraction kept
    n_patches: np.ndarray
    n_kept: np.ndarray
    overlap: np.ndarray       # mean number of fits per used voxel (reported, not in sigma)

    @property
    def sigma(self):
        return np.sqrt(self.sigma_fit ** 2 + self.sigma_cov ** 2)


def aggregate(patches, values, variances, used_keys) -> FaceValues:
    """Cell-area weighted face means of per-patch values (NaN = not kept)."""
    by = {}
    for k, pt in enumerate(patches):
        by.setdefault(pt.pair, []).append(k)
    out = dict(pair=[], value=[], sigma_fit=[], sigma_cov=[], sigma_scatter=[], coverage=[],
               n_patches=[],
               n_kept=[], overlap=[])
    for pr in sorted(by):
        ks = by[pr]
        A = np.array([patches[k].cell_area for k in ks])
        v = np.array([values[k] for k in ks])
        var = np.array([variances[k] for k in ks])
        ok = np.isfinite(v) & np.isfinite(var) & (A > 0)
        tot = A.sum()
        if not ok.any() or tot <= 0:
            continue
        Ak, vk, vark = A[ok], v[ok], var[ok]
        w = Ak / Ak.sum()
        mean = float(w @ vk)
        keys = [used_keys[k] for k in np.asarray(ks)[ok] if used_keys[k] is not None]
        if keys:
            _, cnt = np.unique(np.concatenate(keys), return_counts=True)
            m = float(cnt.mean())
        else:
            m = 1.0
        sf = float(np.sqrt(w ** 2 @ vark))
        c = float(Ak.sum() / tot)
        if ok.sum() >= 2:
            sd = float(np.sqrt(w @ (vk - mean) ** 2 * ok.sum() / (ok.sum() - 1)))
        else:
            sd = 0.0
        out["pair"].append(pr)
        out["value"].append(mean)
        out["sigma_fit"].append(sf)
        out["sigma_cov"].append((1 - c) * sd)
        out["sigma_scatter"].append(sd * float(np.sqrt(w @ w)) if ok.sum() >= 2 else np.nan)
        out["coverage"].append(c)
        out["n_patches"].append(len(ks))
        out["n_kept"].append(int(ok.sum()))
        out["overlap"].append(m)
    return FaceValues(pair=np.array(out["pair"], np.int64).reshape(-1, 2),
                      **{k: np.array(v, float if k not in ("n_patches", "n_kept") else int)
                         for k, v in out.items() if k != "pair"})


def face_curvature(ff: FaceFit) -> FaceValues:
    h = ff.h
    vals = [pt.fit.kappa / h if pt.kept else np.nan for pt in ff.patches]
    var = [pt.fit.var_kappa / h ** 2 if pt.kept else np.nan for pt in ff.patches]
    keys = [pt.used_keys for pt in ff.patches]
    return aggregate(ff.patches, vals, var, keys)


def face_displacement(ff0: FaceFit, vol1) -> tuple[FaceValues, dict]:
    """Refit every kept state-0 patch on vol1's labels in the same frame; d = a1 - a0."""
    prm, h = ff0.params, ff0.h
    lab1 = np.asarray(vol1.labels)
    org = ff0.origin
    td1 = {}
    vals, var, keys = [], [], []
    nit = 0
    rho, W = prm.rho_over_h, prm.band_over_h
    for pt in ff0.patches:
        if not pt.kept:
            vals.append(np.nan); var.append(np.nan); keys.append(None)
            continue
        if pt.pair not in td1:
            td1[pt.pair] = ThirdDistance(lab1, org, h, pt.pair)
        td = td1[pt.pair]
        fr = pt.frame
        if prm.jmask_over_h > 0 and td(fr.centre[None])[0] < prm.jmask_over_h * h:
            vals.append(np.nan); var.append(np.nan); keys.append(None)
            continue
        p0 = pt.fit.p.copy()
        # count-based shift of the quadric: j volume lost over the patch footprint
        ext = prm.shift_over_h
        g0 = _band_voxels(ff0.labels, org, h, fr, rho, W, pt.pair, p0, ext)
        g1 = _band_voxels(lab1, org, h, fr, rho, W, pt.pair, p0, ext)
        if g0 is None or g1 is None:
            vals.append(np.nan); var.append(np.nan); keys.append(None)
            continue
        cols = np.unique(np.floor(g0[2]).astype(np.int64), axis=0)
        foot = max(len(cols), 1)
        p0[0] += (g0[4].sum() - g1[4].sum()) / foot
        got = _fit_on(lab1, org, h, fr, pt.pair, prm, td, p0, extra=0.0)
        if got is None or not got["ok"]:
            vals.append(np.nan); var.append(np.nan); keys.append(None)
            continue
        f1 = got["fit"]
        nit += f1.n_iter
        vals.append((f1.p[0] - pt.fit.p[0]) * h)
        var.append((f1.cov[0, 0] + pt.fit.cov[0, 0]) * h * h)
        keys.append(np.concatenate([pt.used_keys, got["used"] + lab1.size]))
    return aggregate(ff0.patches, vals, var, keys), dict(n_fit_iter=nit)


# ====================================================================== outputs
def estimate_curvature(vol, prm: D5Params = D5Params(), ff: FaceFit | None = None,
                       name: str = "D5") -> tuple[EstimatorOutput, FaceValues]:
    t0 = time.perf_counter()
    ff = ff or fit_volume(vol, prm)
    fv = face_curvature(ff)
    return EstimatorOutput(name=name, face_pair=fv.pair, face_curvature=fv.value,
                           wall_s=time.perf_counter() - t0,
                           meta=dict(sigma=fv.sigma, coverage=fv.coverage)), fv


def estimate_displacement(vol0, vol1, prm: D5Params = D5Params(), ff0: FaceFit | None = None,
                          name: str = "D5") -> tuple[EstimatorOutput, FaceValues]:
    t0 = time.perf_counter()
    ff0 = ff0 or fit_volume(vol0, prm)
    fv, _ = face_displacement(ff0, vol1)
    return EstimatorOutput(name=name, face_pair=fv.pair, face_displacement=fv.value,
                           wall_s=time.perf_counter() - t0,
                           meta=dict(sigma=fv.sigma, coverage=fv.coverage)), fv
