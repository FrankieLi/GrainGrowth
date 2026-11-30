"""D4: Eulerian level-set estimators of curvature and displacement (plan step D4).

No mesh. Per grain g a smooth field f_g on the measurement grid, at an explicit smoothing
scale sigma (Gaussian standard deviation, in voxels):

- arm `ind`: the smoothed indicator u_g = G_sigma * chi_g;
- arm `sd`:  the smoothed signed distance G_sigma * psi_g, with psi_g from the Euclidean
  distance transform of the labels (voxel centre to the nearest voxel centre of another
  label, less half a voxel; positive inside g).

At each voxel the two grains with the largest f form the local pair (p, q), p < q, and the
pair field phi = f_p - f_q is positive in p. Its zero level set is the boundary, so with
D-N23 (normal p -> q, kappa = k1 + k2 positive with the centre of curvature on q's side)

    kappa = div(grad phi / |grad phi|) = (|g|^2 tr H - g.H g) / |g|^3,   g = grad phi,

because grad phi points into p, against the normal (a sphere of p gives -2/R). Derivatives
are exact derivatives of the smoothed field (Gaussian derivative filters, separable).

Distance to the boundary per voxel, x (voxels, positive in p):
- `ind`: a plane between p and q smoothed by a Gaussian gives phi = erf(x / (sigma sqrt 2)),
  so x = sigma sqrt(2) erfinv(phi) (the profile is inverted, a reinitialisation in closed form);
- `sd`:  x = (psi_p - psi_q) / 2 of the smoothed signed distances.
Normal displacement between two states at a voxel where both states agree on the pair:
d = x_1 - x_0 (positive when p grows, D-N23); the level-set velocity -(d phi/dt)/|grad phi|
of the plan written as a finite difference in the reinitialised field.

Face means are narrow-band integrals: each voxel within |x| < B of the zero level (x at the
mid-time for displacements) carries the weight w = cos^2(pi x / (2 B)) |grad x|; by the coarea
formula (integral of g(x) |grad x| dV = integral of g(s) area(s) ds) sum w h^3 / (B h) is the
face area and sum w q / sum w the area-weighted mean of q. The factor |grad x| matters for the
`sd` arm, whose distance grows with slope about 0.9 near a voxelized surface (without it the
area is 5 to 11% high); for `ind` the erfinv distance has slope close to 1. With 2 B an integer
number of voxels the lattice sum of the window is exact for an axis-aligned plane at any offset
(the window's Fourier transform vanishes at the lattice frequencies); for planes at rational
tilts it varies by about +-0.7% with the offset.

Junctions and walls: a voxel's junction distance is its raw distance (voxels) to the nearest
third grain, its wall distance the distance to the edge of the grid; both are returned so the
caller chooses a mask (default: keep voxels at least 3 sigma + B from both; at 2 sigma + B a
third grain still bends the smoothed indicator's level set by up to 3e-3 per um).

Estimates use the measured labels only. Lengths in mm, axes (z, y, x), cubic voxels.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.special import erfinv

from .evaluate import EstimatorOutput

ARMS = ("ind", "sd")
SAT = 1.0 - 1e-6          # |phi| above this is saturated (ind arm)
# Gaussian kernels are cut at TRUNCATE sigma. At 4 sigma (scipy's default) the truncated
# second-derivative kernels bend the level set of a plane: kappa -2.5e-4 per um at h = 2 um
# (ind arm), as large as the curvature of an 80 um sphere times 1%; at 6 sigma it is gone.
TRUNCATE = 6.0


# ------------------------------------------------------------------------ fields
def signed_edt(chi: np.ndarray) -> np.ndarray:
    """Signed distance in voxels, positive inside chi: voxel centre to the nearest voxel centre
    on the other side, less half a voxel (the boundary sits on the voxel faces)."""
    e = np.empty(chi.shape, np.float32)
    if chi.all():
        e[:] = np.inf
        return e
    if not chi.any():
        e[:] = -np.inf
        return e
    e[chi] = ndimage.distance_transform_edt(chi)[chi] - 0.5
    e[~chi] = 0.5 - ndimage.distance_transform_edt(~chi)[~chi]
    return e


@dataclass
class GrainFields:
    """Per-grain fields of one measured state at one smoothing scale."""
    grains: np.ndarray        # (G,) grain ids
    f: np.ndarray             # (G, nz, ny, nx) float32 smoothed field
    edt: np.ndarray           # (G, nz, ny, nx) float32 raw signed distance (voxels)
    src: list                 # per grain the array that was smoothed (for derivatives)
    sigma_vox: float
    arm: str
    h: float                  # mm
    origin: np.ndarray        # mm, centre of voxel (0, 0, 0)
    complement: bool = False  # two grains filling the grid: f_1 = 1 - f_0 (ind), -f_0 (sd)

    @property
    def shape(self):
        return self.edt.shape[1:]


def grain_fields(labels: np.ndarray, spacing, origin, sigma_vox: float, arm: str = "sd",
                 *, edt: np.ndarray | None = None, grains=None,
                 truncate: float = TRUNCATE) -> GrainFields:
    """Smoothed field per grain (label > 0). Pass `edt` (G, ...) from an earlier call on the
    same labels to skip the distance transforms."""
    if arm not in ARMS:
        raise ValueError(arm)
    sp = np.broadcast_to(np.asarray(spacing, float), (3,))
    if not np.allclose(sp, sp[0]):
        raise ValueError("D4 assumes cubic voxels")
    h = float(sp[0])
    if grains is None:
        grains = np.unique(labels)
        grains = grains[grains > 0]
    grains = np.asarray(grains)
    G = len(grains)
    f = np.empty((G,) + labels.shape, np.float32)
    E = np.empty_like(f) if edt is None else np.asarray(edt, np.float32)
    clip = float(truncate * sigma_vox + 12)       # beyond the band plus the kernel support
    src = []
    for k, g in enumerate(grains):
        chi = labels == g
        if edt is None:
            E[k] = signed_edt(chi)
        s = (chi.astype(np.float32) if arm == "ind"
             else np.clip(E[k], -clip, clip).astype(np.float32))
        src.append(s)
        f[k] = ndimage.gaussian_filter(s, sigma_vox, mode="nearest", truncate=truncate)
    return GrainFields(grains=grains, f=f, edt=E, src=src, sigma_vox=float(sigma_vox),
                       arm=arm, h=h, origin=np.asarray(origin, float),
                       complement=bool(G == 2 and (labels > 0).all()))


def _top3(F: np.ndarray):
    """Indices (into the grain axis) of the three largest values per voxel, flattened:
    returns (a, b, c) each (N,), c = -1 when there are only two grains."""
    G = F.shape[0]
    flat = F.reshape(G, -1)
    if G == 1:
        raise ValueError("need at least two grains")
    if G == 2:
        a = np.argmax(flat, 0)
        return a, 1 - a, np.full_like(a, -1)
    k = min(3, G)
    part = np.argpartition(-flat, k - 1, axis=0)[:k]          # unordered top k
    vals = np.take_along_axis(flat, part, 0)
    order = np.argsort(-vals, axis=0)
    top = np.take_along_axis(part, order, 0)
    return top[0], top[1], top[2]


@dataclass
class PairField:
    """Local pair and distance per voxel of one state (flattened grid)."""
    p: np.ndarray             # (N,) index into grains, the smaller grain id of the pair
    q: np.ndarray             # (N,) the larger
    x: np.ndarray             # (N,) distance to the p-q boundary in voxels, positive in p
    dist_j: np.ndarray        # (N,) raw distance to the nearest third grain (voxels), inf if none
    phi: np.ndarray           # (N,) f_p - f_q


def pair_field(gf: GrainFields) -> PairField:
    a, b, c = _top3(gf.f)
    ga, gb = gf.grains[a], gf.grains[b]
    p = np.where(ga < gb, a, b)
    q = np.where(ga < gb, b, a)
    flat = gf.f.reshape(len(gf.grains), -1)
    n = np.arange(flat.shape[1])
    phi = flat[p, n] - flat[q, n]
    if gf.arm == "ind":
        x = gf.sigma_vox * np.sqrt(2.0) * erfinv(np.clip(phi, -SAT, SAT))
        x = np.where(np.abs(phi) >= SAT, np.nan, x)
    else:
        x = phi / 2
    if (c >= 0).any():
        e = gf.edt.reshape(len(gf.grains), -1)
        dj = np.where(c >= 0, -e[np.maximum(c, 0), n], np.inf)
    else:
        dj = np.full(len(n), np.inf)
    small = np.int16 if len(gf.grains) < 32000 else np.int64
    return PairField(p=p.astype(small), q=q.astype(small), x=x.astype(np.float32),
                     dist_j=dj.astype(np.float32), phi=phi.astype(np.float32))


def wall_distance(shape, idx_flat: np.ndarray) -> np.ndarray:
    """Distance in voxels from voxel centres to the edge of the grid (half a voxel outside)."""
    zyx = np.stack(np.unravel_index(idx_flat, shape), 1)
    s = np.asarray(shape)
    return (np.minimum(zyx, s - 1 - zyx) + 0.5).min(1).astype(float)


def window(x: np.ndarray, B: float) -> np.ndarray:
    w = np.cos(np.pi * x / (2 * B)) ** 2
    return np.where(np.abs(x) < B, w, 0.0)


# ------------------------------------------------------------------------ derivatives
_DERIVS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2),
           (1, 1, 0), (1, 0, 1), (0, 1, 1))


def _derivatives(src: np.ndarray, sigma: float, truncate: float = TRUNCATE) -> dict:
    """All derivatives of order <= 2 of G_sigma * src, by separable 1D Gaussian derivative
    passes with shared intermediates (19 passes instead of 30). Keys (oz, oy, ox)."""
    kw = dict(sigma=sigma, mode="nearest", truncate=truncate)
    z = {o: ndimage.gaussian_filter1d(src, axis=0, order=o, **kw) for o in (0, 1, 2)}
    zy = {}
    for oz, a in z.items():
        for oy in range(0, 3 - oz):
            zy[(oz, oy)] = ndimage.gaussian_filter1d(a, axis=1, order=oy, **kw)
    del z
    out = {}
    for (oz, oy), a in zy.items():
        for ox in range(0, 3 - oz - oy):
            key = (oz, oy, ox)
            if key in _DERIVS:
                out[key] = ndimage.gaussian_filter1d(a, axis=2, order=ox, **kw)
    return out


def _principal(kappa, kk2):
    """Principal curvatures from their sum and the sum of their squares."""
    disc = np.sqrt(np.clip(2 * kk2 - kappa ** 2, 0, None))
    return (kappa + disc) / 2, (kappa - disc) / 2


def transport(kappa, kk2, offset):
    """Curvatures of the level set through a point carried `offset` (mm along the normal
    i -> j, the point's position relative to the zero level) back to the zero level: a
    parallel surface at offset s has k_i(s) = k_i / (1 - k_i s). Returns (kappa, kk2)."""
    k1, k2 = _principal(np.asarray(kappa, float), np.asarray(kk2, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        k1, k2 = k1 / (1 + k1 * offset), k2 / (1 + k2 * offset)
    return k1 + k2, k1 ** 2 + k2 ** 2


def smoothing_correction(kappa, kk2, t_heat, n_iter: int = 4):
    """Undo the level-set shift of Gaussian smoothing.

    Smoothing by a Gaussian of variance sigma^2 moves the zero level along the normal by
    t = t_heat kappa with t_heat = sigma^2 / 2 (heat flow is mean-curvature flow for short
    times; the same for the indicator and for the signed distance). The measured level set
    is then the parallel surface at offset t, whose principal curvatures are
    k'_i = k_i / (1 - k_i t). Given the measured kappa' = k'_1 + k'_2 and k'_1^2 + k'_2^2,
    solve k_i = k'_i / (1 + k'_i t), kappa = k_1 + k_2, t = t_heat kappa by fixed point."""
    kappa = np.asarray(kappa, float)
    k1, k2 = _principal(kappa, np.asarray(kk2, float))
    out = kappa.copy()
    for _ in range(n_iter):
        t = t_heat * out
        with np.errstate(invalid="ignore", divide="ignore"):
            out = k1 / (1 + k1 * t) + k2 / (1 + k2 * t)
    return out


def face_kk2(pair, w, kappa0, kk2, use):
    """Per point, its face's sum of squared principal curvatures with the noise removed:
    per-voxel noise adds its variance to kk2 (independent noise of equal variance v in k1 and
    k2 adds 2 v to kk2 and to var(kappa)), so kk2_face = mean(kk2) - var(kappa), bounded
    below by mean(kappa)^2 / 2. Means are band-weighted over the points `use`."""
    out = np.full(len(kappa0), np.nan)
    ok = use & np.isfinite(kappa0) & np.isfinite(kk2) & (w > 0)
    if not ok.any():
        return out
    key = pair[:, 0] * 1_000_003 + pair[:, 1]
    u, inv = np.unique(key[ok], return_inverse=True)
    W = np.bincount(inv, weights=w[ok], minlength=len(u))
    mk = np.bincount(inv, weights=w[ok] * kappa0[ok], minlength=len(u)) / W
    mk2 = np.bincount(inv, weights=w[ok] * kappa0[ok] ** 2, minlength=len(u)) / W
    mkk = np.bincount(inv, weights=w[ok] * kk2[ok], minlength=len(u)) / W
    face = np.maximum(mkk - (mk2 - mk ** 2), mk ** 2 / 2)
    pos = np.searchsorted(u, key)
    hit = (pos < len(u)) & (u[np.minimum(pos, len(u) - 1)] == key)
    out[hit] = face[pos[hit]]
    return out


@dataclass
class BandPoints:
    """Curvature at narrow-band voxels of one state."""
    idx: np.ndarray           # (N,) flat voxel index
    points: np.ndarray        # (N, 3) mm, voxel centres
    pair: np.ndarray          # (N, 2) grain ids, i < j
    x: np.ndarray             # (N,) voxels, positive in i
    w: np.ndarray             # (N,) band weight, window(x) |grad x| (coarea)
    kappa: np.ndarray         # (N,) 1/mm, D-N23
    kappa_c: np.ndarray       # (N,) 1/mm, at the zero level with the smoothing shift undone
                              # (face_kk2 per face, smoothing_correction per point)
    normal: np.ndarray        # (N, 3) unit, i -> j
    dist_j: np.ndarray        # (N,) voxels to the nearest third grain
    dist_wall: np.ndarray     # (N,) voxels to the grid edge
    h: float
    sigma_vox: float
    B: float
    arm: str

    def mask(self, j_min: float | None = None, wall_min: float | None = None) -> np.ndarray:
        """Default exclusion 3 sigma + B (voxels) from third grains and from walls."""
        d = 3 * self.sigma_vox + self.B
        j_min = d if j_min is None else j_min
        wall_min = d if wall_min is None else wall_min
        return (self.dist_j >= j_min) & (self.dist_wall >= wall_min) & np.isfinite(self.kappa)

    def area_weight(self) -> np.ndarray:            # mm^2 of boundary per voxel
        return self.w * self.h ** 2 / self.B


def local_derivatives(gf: GrainFields, pf: PairField, idx: np.ndarray, hessian: bool = True):
    """grad phi (N, 3) in 1/mm and, with `hessian`, Hess phi (N, 3, 3) in 1/mm^2 at flat voxel
    indices `idx`, phi = f_p - f_q of each voxel's own pair."""
    p, q = pf.p[idx], pf.q[idx]
    gvec = np.zeros((len(idx), 3))
    Hm = np.zeros((len(idx), 3, 3)) if hessian else None
    h = gf.h
    for k in range(len(gf.grains)):
        if gf.complement:            # phi = +-2 f_0 up to a constant: one grain suffices
            if k:
                break
            sgn = np.where(p == 0, 2.0, -2.0)
        else:
            sgn = np.where(p == k, 1.0, np.where(q == k, -1.0, 0.0))
        sel = np.flatnonzero(sgn != 0)
        if not len(sel):
            continue
        ii, s = idx[sel], sgn[sel]
        if hessian:
            D = _derivatives(gf.src[k], gf.sigma_vox)
        else:
            D = {}
            for key in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                D[key] = ndimage.gaussian_filter(gf.src[k], gf.sigma_vox, order=key,
                                                 mode="nearest", truncate=TRUNCATE)
        for a, key in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            gvec[sel, a] += s * D[key].ravel()[ii] / h
        if hessian:
            for (a, b), key in (((0, 0), (2, 0, 0)), ((1, 1), (0, 2, 0)), ((2, 2), (0, 0, 2)),
                                ((0, 1), (1, 1, 0)), ((0, 2), (1, 0, 1)), ((1, 2), (0, 1, 1))):
                v = s * D[key].ravel()[ii] / h ** 2
                Hm[sel, a, b] += v
                if a != b:
                    Hm[sel, b, a] += v
        del D
    return gvec, Hm


def curvature_from_derivatives(gvec, Hm, offset=0.0):
    """From grad phi and Hess phi (phi positive in i): (kappa, kappa0, kk2_0, normal i -> j),
    kappa the curvature of the level set through the point, kappa0 and kk2_0 its curvature
    and squared principal curvatures carried `offset` mm to the zero level (transport)."""
    g2 = (gvec ** 2).sum(1)
    gn = np.sqrt(g2)
    trH = np.trace(Hm, axis1=1, axis2=2)
    gHg = np.einsum("ni,nij,nj->n", gvec, Hm, gvec)
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = (g2 * trH - gHg) / gn ** 3
        normal = -gvec / gn[:, None]
        # shape operator S = P H P / |g| (trace kappa); sum of squared principal curvatures
        nn = gvec / gn[:, None]
        P = np.eye(3)[None] - nn[:, :, None] * nn[:, None, :]
        S = P @ Hm @ P / gn[:, None, None]
        kk2 = (S ** 2).sum((1, 2))
    k0, kk0 = transport(kappa, kk2, offset)
    return kappa, k0, kk0, normal


def grad_x_from_phi(gf: GrainFields, pf: PairField, idx: np.ndarray, gvec: np.ndarray):
    """Gradient of the distance field x (voxels per voxel) from grad phi (1/mm)."""
    out = gvec * gf.h
    if gf.arm == "ind":
        phi = np.clip(pf.phi[idx], -SAT, SAT)
        return out * (gf.sigma_vox * np.sqrt(2.0) * np.sqrt(np.pi) / 2
                      * np.exp(erfinv(phi) ** 2))[:, None]
    return out / 2


def curvature_band(pf: PairField, B: float) -> np.ndarray:
    """Flat indices of the voxels with |x| < B."""
    x = pf.x
    return np.flatnonzero(np.isfinite(x) & (np.abs(np.nan_to_num(x, nan=np.inf)) < B))


def curvature_points(gf: GrainFields, pf: PairField, band: np.ndarray, gvec, Hm,
                     B: float = 1.5) -> BandPoints:
    """BandPoints at `band` from derivatives already gathered there."""
    h = gf.h
    x = pf.x[band].astype(float)
    kappa, k0, kk0, normal = curvature_from_derivatives(gvec, Hm, offset=-x * h)
    gx = np.linalg.norm(grad_x_from_phi(gf, pf, band, gvec), axis=1)    # coarea factor
    zyx = np.stack(np.unravel_index(band, gf.shape), 1)
    bp = BandPoints(idx=band, points=gf.origin + h * zyx,
                    pair=np.stack([gf.grains[pf.p[band]], gf.grains[pf.q[band]]],
                                  1).astype(np.int64),
                    x=x, w=window(x, B) * np.nan_to_num(gx), kappa=kappa, kappa_c=np.full(len(band), np.nan),
                    normal=normal, dist_j=pf.dist_j[band].astype(float),
                    dist_wall=wall_distance(gf.shape, band),
                    h=h, sigma_vox=gf.sigma_vox, B=B, arm=gf.arm)
    use = bp.mask()
    kkf = face_kk2(bp.pair, bp.w, k0, kk0, use)
    kkf = np.where(np.isfinite(kkf), kkf, face_kk2(bp.pair, bp.w, k0, kk0, np.isfinite(k0)))
    bp.kappa_c = smoothing_correction(k0, kkf, (gf.sigma_vox * h) ** 2 / 2)
    return bp


def band_curvature(gf: GrainFields, B: float = 1.5, pf: PairField | None = None) -> BandPoints:
    """Level-set curvature at every voxel with |x| < B."""
    pf = pf or pair_field(gf)
    band = curvature_band(pf, B)
    gvec, Hm = local_derivatives(gf, pf, band)
    return curvature_points(gf, pf, band, gvec, Hm, B)


@dataclass
class BandDisplacement:
    """Displacement at narrow-band voxels between two states (the band of the mid-time)."""
    idx: np.ndarray
    points: np.ndarray
    pair: np.ndarray          # (N, 2) i < j
    x_mid: np.ndarray         # voxels
    w: np.ndarray             # window(x_mid) |grad x_mid| (coarea)
    d: np.ndarray             # (N,) mm, positive when i grows (normalised)
    d_raw: np.ndarray         # (N,) mm, not normalised
    d_corr: np.ndarray        # (N,) mm, normalised and smoothing shift removed (or NaN)
    dist_j: np.ndarray
    dist_wall: np.ndarray
    n_saturated: int          # voxels with an agreed pair lost to saturation (ind arm)
    h: float
    sigma_vox: float
    B: float
    arm: str

    def mask(self, j_min: float | None = None, wall_min: float | None = None) -> np.ndarray:
        d = 3 * self.sigma_vox + self.B
        j_min = d if j_min is None else j_min
        wall_min = d if wall_min is None else wall_min
        return (self.dist_j >= j_min) & (self.dist_wall >= wall_min) & np.isfinite(self.d)

    def area_weight(self) -> np.ndarray:
        return self.w * self.h ** 2 / self.B


def displacement_band(g0: GrainFields, pf0: PairField, g1: GrainFields, pf1: PairField,
                      B: float) -> np.ndarray:
    """Flat indices where both states have the same pair and |x_mid| < B."""
    same = (g0.grains[pf0.p] == g1.grains[pf1.p]) & (g0.grains[pf0.q] == g1.grains[pf1.q])
    xm = (pf0.x + pf1.x) / 2
    return np.flatnonzero(same & np.isfinite(xm) & (np.abs(np.nan_to_num(xm, nan=np.inf)) < B))


def displacement_points(g0: GrainFields, pf0: PairField, gv0, H0, g1: GrainFields,
                        pf1: PairField, gv1, H1, band: np.ndarray, B: float = 1.5
                        ) -> BandDisplacement:
    """At voxels `band` (displacement_band), with derivatives of both states gathered there
    (Hessians H0, H1 may be None, then d_corr is NaN):

    - d_raw = (x_1 - x_0) h;
    - d = d_raw / |grad x_mid| (the plan's -(d phi/dt)/|grad phi|). The normalisation matters
      for the `sd` arm: near the boundary the distance transform of a voxelized surface grows
      with slope about 0.9, not 1 (the nearest voxel centre on the other side overshoots the
      true distance most at the surface itself);
    - d_corr = d - t_heat (kappa_1 - kappa_0): each state's level set sits t_heat kappa off
      the true surface (smoothing_correction), so a face whose curvature changes picks up the
      difference; kappa of each state's zero level from curvature_from_derivatives (the
      correction is linear in kappa, so per-voxel noise averages out in the face mean)."""
    h = g0.h
    x0, x1 = pf0.x[band].astype(float), pf1.x[band].astype(float)
    xm = (x0 + x1) / 2
    raw = x1 - x0
    gm = np.linalg.norm((grad_x_from_phi(g0, pf0, band, gv0)
                         + grad_x_from_phi(g1, pf1, band, gv1)) / 2, axis=1)
    dn = raw / np.where(gm > 0, gm, np.nan)
    dc = np.full(len(band), np.nan)
    if H0 is not None and H1 is not None:
        th = (g0.sigma_vox * h) ** 2 / 2       # linear in kappa: noise averages out
        k0 = curvature_from_derivatives(gv0, H0, offset=-x0 * h)[1]
        k1 = curvature_from_derivatives(gv1, H1, offset=-x1 * h)[1]
        dc = dn * h - th * (k1 - k0)
    sat = 0
    if g0.arm == "ind":              # one state within the band, the other saturated
        a0 = np.abs(np.nan_to_num(pf0.x, nan=np.inf)) < B
        a1 = np.abs(np.nan_to_num(pf1.x, nan=np.inf)) < B
        sat = int(((a0 & np.isnan(pf1.x)) | (a1 & np.isnan(pf0.x))).sum())
    zyx = np.stack(np.unravel_index(band, g0.shape), 1)
    return BandDisplacement(
        idx=band, points=g0.origin + h * zyx,
        pair=np.stack([g0.grains[pf0.p[band]], g0.grains[pf0.q[band]]], 1).astype(np.int64),
        x_mid=xm, w=window(xm, B) * np.nan_to_num(gm), d=dn * h, d_raw=raw * h, d_corr=dc,
        dist_j=np.minimum(pf0.dist_j[band], pf1.dist_j[band]).astype(float),
        dist_wall=wall_distance(g0.shape, band), n_saturated=sat, h=h,
        sigma_vox=g0.sigma_vox, B=B, arm=g0.arm)


def band_displacement(g0: GrainFields, g1: GrainFields, B: float = 1.5,
                      pf0: PairField | None = None, pf1: PairField | None = None,
                      shift_correct: bool = True) -> BandDisplacement:
    """Displacement points between two states (displacement_points)."""
    pf0 = pf0 or pair_field(g0)
    pf1 = pf1 or pair_field(g1)
    band = displacement_band(g0, pf0, g1, pf1, B)
    gv0, H0 = local_derivatives(g0, pf0, band, hessian=shift_correct)
    gv1, H1 = local_derivatives(g1, pf1, band, hessian=shift_correct)
    return displacement_points(g0, pf0, gv0, H0, g1, pf1, gv1, H1, band, B)


# ------------------------------------------------------------------------ per face
def face_means(pair: np.ndarray, w: np.ndarray, values: np.ndarray, mask: np.ndarray):
    """Weighted mean per pair over masked points. Returns (pairs, mean, weight sum, n)."""
    m = mask & np.isfinite(values) & (w > 0)
    if not m.any():
        return np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0), np.zeros(0, int)
    pairs, inv = np.unique(pair[m], axis=0, return_inverse=True)
    inv = inv.ravel()
    num = np.bincount(inv, weights=w[m] * values[m], minlength=len(pairs))
    den = np.bincount(inv, weights=w[m], minlength=len(pairs))
    return pairs, num / den, den, np.bincount(inv, minlength=len(pairs))


def estimate_curvature(vol, sigma_over_h: float, *, arm: str = "sd", B: float = 1.5,
                       j_min: float | None = None, wall_min: float | None = None,
                       gf: GrainFields | None = None, name: str | None = None,
                       corrected: bool = True) -> EstimatorOutput:
    """Per-face mean kappa (and per-voxel patches) of one MeasuredVolume; `corrected` undoes
    the smoothing shift (smoothing_correction)."""
    t0 = time.perf_counter()
    gf = gf or grain_fields(vol.labels, vol.spacing, vol.origin, sigma_over_h, arm)
    bp = band_curvature(gf, B)
    k = bp.kappa_c if corrected else bp.kappa
    m = bp.mask(j_min, wall_min) & np.isfinite(k)
    pairs, mean, _, _ = face_means(bp.pair, bp.w, k, m)
    return EstimatorOutput(
        name=name or f"D4-{arm}{'c' if corrected else ''}-s{sigma_over_h:g}h",
        face_pair=pairs, face_curvature=mean,
        patch_points=bp.points[m], patch_pair=bp.pair[m], patch_curvature=k[m],
        wall_s=time.perf_counter() - t0,
        meta=dict(sigma_over_h=sigma_over_h, arm=arm, B=B, n_band=int(len(bp.idx)),
                  n_used=int(m.sum())))


def estimate_displacement(vol0, vol1, sigma_over_h: float, *, arm: str = "sd", B: float = 1.5,
                          j_min: float | None = None, wall_min: float | None = None,
                          g0: GrainFields | None = None, g1: GrainFields | None = None,
                          variant: str = "corr", name: str | None = None) -> EstimatorOutput:
    """Per-face mean normal displacement from vol0 to vol1 (mm, positive when i grows);
    `variant` "raw", "norm" or "corr" (band_displacement)."""
    t0 = time.perf_counter()
    g0 = g0 or grain_fields(vol0.labels, vol0.spacing, vol0.origin, sigma_over_h, arm)
    g1 = g1 or grain_fields(vol1.labels, vol1.spacing, vol1.origin, sigma_over_h, arm)
    bd = band_displacement(g0, g1, B, shift_correct=variant == "corr")
    d = dict(raw=bd.d_raw, norm=bd.d, corr=bd.d_corr)[variant]
    m = bd.mask(j_min, wall_min) & np.isfinite(d)
    pairs, mean, den, _ = face_means(bd.pair, bd.w, d, m)
    return EstimatorOutput(
        name=name or f"D4-{arm}-{variant}-s{sigma_over_h:g}h", face_pair=pairs,
        face_displacement=mean,
        patch_points=bd.points[m], patch_pair=bd.pair[m], patch_displacement=d[m],
        wall_s=time.perf_counter() - t0,
        meta=dict(sigma_over_h=sigma_over_h, arm=arm, B=B, n_band=int(len(bd.idx)),
                  n_used=int(m.sum()), n_saturated=bd.n_saturated,
                  face_area_band=(den * bd.h ** 2 / B).tolist()))
