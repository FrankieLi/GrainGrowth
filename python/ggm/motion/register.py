"""R4: rigid registration of two measured states (plan step R4, arms R0 to R5).

A rigid transform T carries a point of state A's frame into state B's frame, x_B = R x_A + b
(the convention of `vexp`: a sample point x appears in the moved measurement at
R (x - c) + c + t). Every arm returns a `Rigid`.

Arms (PLAN.md R4, PLAN_v1_data_first.md BM2):

- R0 `register_r0`: the 2021 method, whole-voxel translation minimising label mismatch over
  the voxels labelled in both states (grain ids are matched in the beds, so label mismatch
  stands in for mean voxel disorientation).
- R1 `register_continuous(free="trans")`: R0, then sub-voxel translation by minimising a
  continuous criterion (`EdgeProblem`: blurred boundary density, cubic-spline interpolated;
  the trilinear label mismatch `MismatchProblem` locks onto whole voxels; Nelder-Mead).
- R2 `register_continuous(free="all")`: R1 plus rotation (6 freedoms).
- R3 `register_r3`: the cylinder exterior fitted in each state fixes the axis direction and
  position (4 freedoms); the rotation psi about the axis and the shift h along it come from
  the continuous criterion (2 freedoms).
- R4 `refine_ls`: R3 (or R2 on box beds), then least squares on the per-triangle mesh face
  displacements (ANALYSIS.md 5.3): the transform is corrected until the displacements carry
  no rigid part. With the cylinder only psi and h are fitted (2 x 2 solve), else all 6.
- R5: rotation from the lattice orientations of matched grains (`lattice_rotation`), the
  translation from the exterior (transverse) and the least squares (the rest).

`rigid_fit` is also the residual-rigid-motion check (v1 gap 2): the rigid part of a
displacement field with a covariance from a bootstrap over faces.

Lengths in mm, coordinates (z, y, x).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from . import recon_r1 as R1


# ---------------------------------------------------------------------- transforms
@dataclass
class Rigid:
    """x -> rot @ x + b (coordinates (z, y, x))."""
    rot: np.ndarray
    b: np.ndarray

    @staticmethod
    def identity() -> "Rigid":
        return Rigid(np.eye(3), np.zeros(3))

    @staticmethod
    def from_motion(rotvec_deg, shift, centre) -> "Rigid":
        """The vexp convention: x -> R (x - c) + c + t, R from a (z, y, x) rotation vector."""
        r = Rotation.from_rotvec(np.radians(np.asarray(rotvec_deg, float))).as_matrix()
        c = np.asarray(centre, float)
        return Rigid(r, c + np.asarray(shift, float) - r @ c)

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x) @ self.rot.T + self.b

    def inverse(self) -> "Rigid":
        return Rigid(self.rot.T, -self.rot.T @ self.b)

    def compose(self, other: "Rigid") -> "Rigid":
        """self after other: x -> self(other(x))."""
        return Rigid(self.rot @ other.rot, self.rot @ other.b + self.b)

    def rotvec_deg(self) -> np.ndarray:
        return np.degrees(Rotation.from_matrix(self.rot).as_rotvec())


def small_motion(dw, db, centre) -> Rigid:
    """z -> z + db + dw x (z - c), exactly as a rotation by the vector dw (radians)."""
    r = Rotation.from_rotvec(np.asarray(dw, float)).as_matrix()
    c = np.asarray(centre, float)
    return Rigid(r, c + np.asarray(db, float) - r @ c)


def compare(est: Rigid, true: Rigid, centre, points=None) -> dict:
    """Errors of `est` against `true`: rotation angle (deg), the displacement error at
    `centre` (mm) and, over `points`, its maximum."""
    d = Rotation.from_matrix(est.rot @ true.rot.T)
    out = dict(rot_err_deg=float(np.degrees(d.magnitude())),
               centre_err=float(np.linalg.norm(est.apply(centre) - true.apply(centre))))
    if points is not None and len(points):
        e = np.linalg.norm(est.apply(points) - true.apply(points), axis=1)
        out["max_err"] = float(e.max())
    return out


# ---------------------------------------------------------------------- label mismatch
def boundary_mask(labels: np.ndarray) -> np.ndarray:
    """Voxels with a 6-neighbour of a different nonzero label (both nonzero)."""
    m = np.zeros(labels.shape, bool)
    for ax in range(3):
        a = np.moveaxis(labels, ax, 0)
        b = np.moveaxis(m, ax, 0)
        d = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0)
        b[1:] |= d
        b[:-1] |= d
    return m


def whole_voxel_mismatch(la: np.ndarray, lb: np.ndarray, k) -> float:
    """Fraction of voxels labelled in both A and B shifted by k voxels (B[x + k] vs A[x])
    whose labels differ; NaN without overlap."""
    sa, sb = [], []
    for kk, n in zip(k, la.shape):
        kk = int(kk)
        if abs(kk) >= n:
            return np.nan
        sa.append(slice(max(0, -kk), n - max(0, kk)))
        sb.append(slice(max(0, kk), n - max(0, -kk)))
    a, b = la[tuple(sa)], lb[tuple(sb)]
    both = (a > 0) & (b > 0)
    n = both.sum()
    return float(((a != b) & both).sum() / n) if n else np.nan


def register_r0(la: np.ndarray, lb: np.ndarray, spacing, max_shift: int = 6) -> tuple[Rigid, dict]:
    """R0: integer voxel translation minimising label mismatch, coarse to fine (every shift
    within +-max_shift on a stride-2 lattice, then the 3^3 neighbours of the best)."""
    sp = np.asarray(spacing, float)
    best, bk = np.inf, (0, 0, 0)
    r = range(-max_shift, max_shift + 1, 2)
    for k in ((i, j, l) for i in r for j in r for l in r):
        m = whole_voxel_mismatch(la, lb, k)
        if m < best:
            best, bk = m, k
    seen = True
    while seen:
        seen = False
        c = bk
        for k in ((c[0] + i, c[1] + j, c[2] + l) for i in (-1, 0, 1) for j in (-1, 0, 1)
                  for l in (-1, 0, 1)):
            m = whole_voxel_mismatch(la, lb, k)
            if m < best - 1e-15:
                best, bk, seen = m, k, True
    return Rigid(np.eye(3), np.asarray(bk, float) * sp), dict(mismatch=best, shift_vox=bk)


@dataclass
class MismatchProblem:
    """Continuous label mismatch of B against A's boundary band.

    For each band point x of A (label g), B's indicator of g and of "labelled" are
    interpolated trilinearly at T x; mismatch = sum(V - M) / sum(V), M the indicator of g,
    V that of any label. Continuous and piecewise linear in T."""
    pts: np.ndarray           # (N, 3) mm, A's band voxel centres
    lab: np.ndarray           # (N,) A's labels there
    lb: np.ndarray            # B's labels, padded by one voxel of 0
    origin: np.ndarray
    spacing: np.ndarray
    centre: np.ndarray        # centroid of pts (rotation centre of the parameters)
    rscale: float             # rms distance of pts from the centre (mm)

    @staticmethod
    def build(la, lb, spacing, origin, band_vox: int = 3) -> "MismatchProblem":
        sp, org = np.asarray(spacing, float), np.asarray(origin, float)
        band = binary_dilation(boundary_mask(la), iterations=band_vox) & (la > 0)
        idx = np.argwhere(band)
        pts = org + idx * sp
        c = pts.mean(0)
        return MismatchProblem(pts=pts, lab=la[band].astype(np.int64),
                               lb=np.pad(lb, 1).astype(np.int64), origin=org, spacing=sp,
                               centre=c, rscale=float(np.sqrt(((pts - c) ** 2).sum(1).mean())))

    def value(self, T: Rigid) -> float:
        u = (T.apply(self.pts) - self.origin) / self.spacing + 1.0     # +1: padding
        hi = np.array(self.lb.shape) - 2
        u = np.clip(u, 0, hi + 0.999999)
        i0 = np.floor(u).astype(np.int64)
        f = u - i0
        M = np.zeros(len(u))
        V = np.zeros(len(u))
        for dz in (0, 1):
            wz = f[:, 0] if dz else 1 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dx in (0, 1):
                    wx = f[:, 2] if dx else 1 - f[:, 2]
                    lab = self.lb[i0[:, 0] + dz, i0[:, 1] + dy, i0[:, 2] + dx]
                    w = wz * wy * wx
                    V += w * (lab > 0)
                    M += w * (lab == self.lab)
        s = V.sum()
        return float((s - M.sum()) / s) if s > 0 else 1.0


def edge_density(labels: np.ndarray) -> np.ndarray:
    """Per voxel, the number of its 6 neighbours with a different label (both nonzero)."""
    e = np.zeros(labels.shape, np.float64)
    for ax in range(3):
        a = np.moveaxis(labels, ax, 0)
        b = np.moveaxis(e, ax, 0)
        d = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0)
        b[1:] += d
        b[:-1] += d
    return e


@dataclass
class EdgeProblem:
    """Continuous registration criterion for R1-R3: the mean squared difference between the
    Gaussian-blurred boundary density of A at its voxel centres and that of B at T x,
    B's field interpolated by cubic B-splines.

    Why not the trilinear label mismatch (`MismatchProblem`): interpolating point-sampled
    labels blurs boundaries by an amount that depends on the fractional voxel offset, so
    that criterion is lowest at whole-voxel shifts and locks onto them (D-20261130-N94).
    Blurring both states the same way (sigma = `sigma_h` x largest voxel side) and
    interpolating a smooth field with cubic splines removes the lock. Points are A's voxels
    where the blurred density is nonzero, at least `margin` from A's grid faces and whose
    image under the start transform T0 is at least `margin` + 2 voxels inside B's grid."""
    pts: np.ndarray
    ea: np.ndarray
    coef: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    centre: np.ndarray
    rscale: float

    @staticmethod
    def build(la, lb, spacing, origin, T0: Rigid, sigma_h: float = 1.0,
              max_points: int | None = 80_000, seed: int = 0) -> "EdgeProblem":
        from scipy.ndimage import gaussian_filter, spline_filter
        sp, org = np.asarray(spacing, float), np.asarray(origin, float)
        sig = sigma_h * sp.max() / sp
        ea = gaussian_filter(edge_density(la), sig, mode="constant")
        eb = gaussian_filter(edge_density(lb), sig, mode="constant")
        m = np.ceil(3 * sig).astype(int) + 1
        shp = np.array(la.shape)
        idx = np.argwhere(ea > 1e-3)
        ok = np.all((idx >= m) & (idx < shp - m), axis=1)
        u = (T0.apply(org + idx * sp) - org) / sp
        ok &= np.all((u >= m + 2) & (u < shp - 1 - m - 2), axis=1)
        idx = idx[ok]
        if max_points is not None and len(idx) > max_points:
            k = np.random.default_rng(seed).choice(len(idx), max_points, replace=False)
            idx = idx[np.sort(k)]
        pts = org + idx * sp
        c = pts.mean(0)
        return EdgeProblem(pts=pts, ea=ea[tuple(idx.T)], coef=spline_filter(eb, order=3),
                           origin=org, spacing=sp, centre=c,
                           rscale=float(np.sqrt(((pts - c) ** 2).sum(1).mean())))

    def value(self, T: Rigid) -> float:
        from scipy.ndimage import map_coordinates
        u = (T.apply(self.pts) - self.origin) / self.spacing
        v = map_coordinates(self.coef, u.T, order=3, prefilter=False, mode="nearest")
        return float(np.mean((self.ea - v) ** 2))


def _nm(fun, x0, step, xatol=1e-4, maxfev=4000):
    x0 = np.asarray(x0, float)
    n = len(x0)
    simplex = np.vstack([x0] + [x0 + step * np.eye(n)[k] for k in range(n)])
    r = minimize(fun, x0, method="Nelder-Mead",
                 options=dict(initial_simplex=simplex, xatol=xatol, fatol=1e-12,
                              maxfev=maxfev))
    return r.x, float(r.fun), int(r.nfev)


def register_continuous(P, T0: Rigid, free: str = "all") -> tuple[Rigid, dict]:
    """R1 (free="trans") or R2 (free="all"): T = T0 corrected by a rotation dw about P.centre
    and a shift db, minimising P.value (an `EdgeProblem`; a `MismatchProblem` also works).
    Parameters are scaled so one unit is about one voxel of displacement (rotation: at the
    points' rms radius). Two Nelder-Mead passes (initial steps 1 and 0.2 units)."""
    h = float(np.mean(P.spacing))
    rs = P.rscale / h

    def T_of(x):
        dw = np.zeros(3) if free == "trans" else x[3:] / rs
        return small_motion(dw, x[:3] * h, P.centre).compose(T0)
    n = 3 if free == "trans" else 6
    fun = lambda x: P.value(T_of(x))
    x, f, nf = _nm(fun, np.zeros(n), 1.0)
    x, f, nf2 = _nm(fun, x, 0.2)
    return T_of(x), dict(value=f, nfev=nf + nf2)


# ---------------------------------------------------------------------- cylinder exterior
def exterior_points(labels: np.ndarray, spacing, origin) -> np.ndarray:
    """Midpoints of the voxel faces between a labelled voxel and an unlabelled one, along y
    and x only (the lateral exterior; the measured z range cuts the sample without an end
    face)."""
    sp, org = np.asarray(spacing, float), np.asarray(origin, float)
    out = []
    for ax in (1, 2):
        a = np.moveaxis(labels > 0, ax, 0)
        d = a[1:] != a[:-1]
        idx = np.argwhere(d).astype(float)
        idx[:, 0] += 0.5
        # moveaxis puts axis `ax` first and keeps the others in order; map back to (z, y, x)
        order = [ax] + [k for k in range(3) if k != ax]
        back = np.empty_like(idx)
        back[:, order] = idx
        out.append(org + back * sp)
    return np.concatenate(out)


@dataclass
class CylinderFit:
    point: np.ndarray        # on the axis, at the mid height of the points
    axis: np.ndarray         # unit, z component positive
    radius: float
    rms: float


def fit_cylinder(points: np.ndarray) -> CylinderFit:
    """Least-squares cylinder (axis near z) through the exterior points."""
    zm = float(np.median(points[:, 0]))
    c0 = points[:, 1:].mean(0)
    r0 = float(np.sqrt(((points[:, 1:] - c0) ** 2).sum(1)).mean())

    def axis_of(p):
        a = np.array([1.0, p[2], p[3]])
        return a / np.linalg.norm(a)

    def res(p):
        a = axis_of(p)
        c = np.array([zm, p[0], p[1]])
        v = points - c
        perp = v - np.outer(v @ a, a)
        return np.linalg.norm(perp, axis=1) - p[4]
    r = least_squares(res, np.array([c0[0], c0[1], 0.0, 0.0, r0]), method="lm")
    p = r.x
    return CylinderFit(np.array([zm, p[0], p[1]]), axis_of(p), float(p[4]),
                       float(np.sqrt(np.mean(r.fun ** 2))))


def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-15:
        return np.eye(3)
    return Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()


def cylinder_transform(ca: CylinderFit, cb: CylinderFit, psi: float, h: float) -> Rigid:
    """T(x) = A_align Rot(a_A, psi) (x - p_A) + p_B + h a_B: maps A's axis onto B's."""
    rot = _align(ca.axis, cb.axis) @ Rotation.from_rotvec(ca.axis * psi).as_matrix()
    return Rigid(rot, cb.point + h * cb.axis - rot @ ca.point)


def register_r3(P, ca: CylinderFit, cb: CylinderFit, T_init: Rigid,
                psi_grid_deg=np.arange(-5.0, 5.01, 0.5)) -> tuple[Rigid, dict]:
    """R3: axis from the exterior fits; psi and h minimise P.value (a psi grid at the
    h of T_init, then Nelder-Mead over (psi, h) scaled to voxels)."""
    hv = float(np.mean(P.spacing))
    h0 = float(cb.axis @ (T_init.apply(ca.point) - cb.point))
    vals = [P.value(cylinder_transform(ca, cb, np.radians(p), h0)) for p in psi_grid_deg]
    psi0 = np.radians(psi_grid_deg[int(np.argmin(vals))])
    rs = P.rscale / hv
    T_of = lambda x: cylinder_transform(ca, cb, psi0 + x[0] / rs, h0 + x[1] * hv)
    fun = lambda x: P.value(T_of(x))
    x, f, nf = _nm(fun, np.zeros(2), 1.0)
    x, f, nf2 = _nm(fun, x, 0.2)
    return T_of(x), dict(value=f, nfev=nf + nf2 + len(vals),
                         psi_deg=float(np.degrees(psi0 + x[0] / rs)),
                         h=float(h0 + x[1] * hv))


# ---------------------------------------------------------------------- mesh displacements
@dataclass
class PatchField:
    """Per-triangle forward ray displacement from mesh A to mesh B (both split meshes in A's
    frame): A's triangle centroids y, smoothed normals n, areas w, face index, value d."""
    y: np.ndarray
    n: np.ndarray
    w: np.ndarray
    face: np.ndarray
    d: np.ndarray
    pairs: np.ndarray


def transform_mesh(S: R1.SurfMesh, T: Rigid) -> R1.SurfMesh:
    return R1.SurfMesh(vertices=T.apply(S.vertices), triangles=S.triangles, pair=S.pair,
                       h=S.h, stats=S.stats)


def patch_displacements(A: R1.SurfMesh, B: R1.SurfMesh, *, normals_a=None) -> PatchField:
    """Forward ray displacement (as `recon_r2.displacement`, forward half) per triangle of A,
    on the faces present in both meshes."""
    from .recon_r2 import smoothed_normals_all
    pa = {tuple(p) for p in A.face_pairs().tolist()}
    pb = {tuple(p) for p in B.face_pairs().tolist()}
    pairs = sorted(pa & pb)
    ca, aa = A.centroids, A.areas
    na = smoothed_normals_all(A) if normals_a is None else normals_a
    ys, ns, ws, fs, ds = [], [], [], [], []
    for f, (i, j) in enumerate(pairs):
        ma, mb = A.face_mask(i, j), B.face_mask(i, j)
        sd, _, nf = R1.signed_normal_distance(ca[ma], B.vertices, B.triangles[mb])
        cosv = np.clip((na[ma] * nf).sum(1), 0.3, 1.0)
        ys.append(ca[ma]); ns.append(na[ma]); ws.append(aa[ma])
        fs.append(np.full(int(ma.sum()), f)); ds.append(-sd / cosv)
    cat = lambda x, s: np.concatenate(x) if x else np.zeros(s)
    return PatchField(cat(ys, (0, 3)), cat(ns, (0, 3)), cat(ws, (0,)),
                      cat(fs, (0,)).astype(int), cat(ds, (0,)),
                      np.array(pairs, np.int64).reshape(-1, 2))


def _design(F: PatchField, centre, axis=None) -> np.ndarray:
    """Columns: d changes by X @ theta when B is moved by z -> z + db + dw x (z - c)."""
    r = F.y - np.asarray(centre, float)
    rxn = np.cross(r, F.n)
    if axis is None:
        return np.concatenate([F.n, rxn], 1)                  # theta = (db, dw)
    a = np.asarray(axis, float)
    return np.stack([F.n @ a, rxn @ a], 1)                   # theta = (dh, dpsi)


def block_units(F: PatchField, cell: float) -> np.ndarray:
    """Bootstrap units: (face, cube of side `cell`) blocks of triangles, so single-face beds
    still have many units and neighbouring triangles (correlated) stay together."""
    c = np.floor(F.y / cell).astype(np.int64)
    key = np.stack([F.face, c[:, 0], c[:, 1], c[:, 2]], 1)
    return np.unique(key, axis=0, return_inverse=True)[1].ravel()


def rigid_fit(F: PatchField, centre, axis=None, *, outlier: float | None = None,
              n_boot: int = 0, seed: int = 0, units: np.ndarray | None = None) -> dict:
    """Weighted least-squares rigid part of the displacement field (weights = triangle
    areas). With `axis`, only the shift along and the rotation about the axis. `outlier`
    drops triangles with |d| above it. With n_boot, the covariance of theta from a bootstrap
    over `units` (default: faces; multinomial unit weights) and chi2 = theta' C^-1 theta."""
    keep = np.isfinite(F.d)
    if outlier is not None:
        keep &= np.abs(F.d) <= outlier
    X = _design(F, centre, axis)[keep]
    u_all = F.face if units is None else np.asarray(units)
    w, d, face = F.w[keep], F.d[keep], u_all[keep]
    nf = int(u_all.max()) + 1 if len(u_all) else 0
    k = X.shape[1]
    # per-face normal-equation blocks
    A = np.zeros((nf, k, k))
    v = np.zeros((nf, k))
    np.add.at(A, face, (w[:, None, None] * X[:, :, None] * X[:, None, :]))
    np.add.at(v, face, (w * d)[:, None] * X)
    theta = np.linalg.lstsq(A.sum(0), v.sum(0), rcond=None)[0]
    out = dict(theta=theta, n_tri=int(keep.sum()), n_units=int(len(np.unique(face))))
    if n_boot:
        rng = np.random.default_rng(seed)
        th = np.empty((n_boot, k))
        for b in range(n_boot):
            m = rng.multinomial(nf, np.full(nf, 1.0 / nf)).astype(float)
            th[b] = np.linalg.lstsq(np.tensordot(m, A, 1), m @ v, rcond=None)[0]
        C = np.cov(th.T).reshape(k, k)
        out["cov"] = C
        out["se"] = np.sqrt(np.diag(C))
        out["chi2"] = float(theta @ np.linalg.pinv(C) @ theta)
    return out


def refine_ls(A: R1.SurfMesh, B: R1.SurfMesh, T: Rigid, centre, axis=None, *,
              iters: int = 2, outlier: float | None = None, rot_fixed: bool = False,
              normals_a=None) -> tuple[Rigid, dict]:
    """R4 / R5 step: B (in its own frame) is mapped into A's by T^-1; the rigid part of the
    per-triangle displacements is removed by T <- T o M, M the fitted motion, `iters` times.
    `rot_fixed` fits translation only (3 freedoms, or the axial shift with `axis`)."""
    info = []
    for _ in range(iters):
        F = patch_displacements(A, transform_mesh(B, T.inverse()), normals_a=normals_a)
        if rot_fixed:
            G = PatchField(F.y, F.n, F.w, F.face, F.d, F.pairs)
            X = _design(G, centre, axis)
            keep = np.isfinite(F.d) & (np.abs(F.d) <= outlier if outlier else True)
            Xc = X[:, :1] if axis is not None else X[:, :3]
            th = np.linalg.lstsq(Xc[keep] * np.sqrt(F.w[keep])[:, None],
                                 F.d[keep] * np.sqrt(F.w[keep]), rcond=None)[0]
            if axis is not None:
                db, dw = th[0] * np.asarray(axis), np.zeros(3)
            else:
                db, dw = th, np.zeros(3)
        else:
            th = rigid_fit(F, centre, axis, outlier=outlier)["theta"]
            if axis is not None:
                a = np.asarray(axis, float)
                db, dw = th[0] * a, th[1] * a
            else:
                db, dw = th[:3], th[3:]
        T = T.compose(small_motion(dw, db, centre))
        info.append(dict(db=db.tolist(), dw=dw.tolist()))
    return T, dict(steps=info)


# ---------------------------------------------------------------------- lattice
def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) -> rotation matrices (scipy order (x, y, z, w))."""
    q = np.atleast_2d(q)
    return Rotation.from_quat(np.concatenate([q[:, 1:], q[:, :1]], 1)).as_matrix()


def cubic_matrices() -> np.ndarray:
    from .properties import cubic_group
    return quat_to_matrix(cubic_group())


def moved_orientations(G: np.ndarray, rot: np.ndarray, noise_deg: float,
                       rng: np.random.Generator, scramble: bool = True) -> np.ndarray:
    """Orientation matrices (sample (z, y, x) -> crystal) after the sample is rotated by
    `rot`: G' = S G rot^T, with a random cubic symmetry operator S per grain (scramble) and
    a random rotation of rms `noise_deg` per axis (measurement noise)."""
    S = cubic_matrices()
    out = G @ rot.T
    if scramble:
        out = S[rng.integers(0, 24, len(G))] @ out
    if noise_deg > 0:
        e = Rotation.from_rotvec(np.radians(rng.normal(0, noise_deg, (len(G), 3)))).as_matrix()
        out = e @ out
    return out


def lattice_rotation(GA: np.ndarray, GB: np.ndarray, prior: np.ndarray,
                     weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Sample rotation from matched grains: per grain R_g = GB^T S GA over the 24 cubic S,
    the one nearest `prior`; then the weighted chordal mean (SVD projection)."""
    S = cubic_matrices()
    cand = np.einsum("gji,sjk,gkl->gsil", GB, S, GA)          # GB^T S GA
    dist = np.linalg.norm(cand - prior[None, None], axis=(2, 3))
    k = dist.argmin(1)
    Rg = cand[np.arange(len(GA)), k]
    w = np.ones(len(GA)) if weights is None else np.asarray(weights, float)
    M = np.tensordot(w, Rg, 1)
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Rm = U @ D @ Vt
    spread = np.degrees([Rotation.from_matrix(r @ Rm.T).magnitude() for r in Rg])
    return Rm, dict(n_grains=len(GA), spread_deg_rms=float(np.sqrt(np.mean(spread ** 2))))
