"""E0: null pair on Anneal0, odd against even layers (PLAN E0, D-20261130-N158).

Two half-z-resolution views of one state: the even layers (0, 2, 4, ...) and the odd layers
(1, 3, 5, ...) of a measured volume at spacing h, each with z spacing 2 h, offset h.

**Half volumes on a common grid (the z offset handled explicitly).** Each half is put back on a
grid of spacing h whose voxel centres lie half a layer (h / 2) below the full grid's, with one
extra layer: voxel j of the common grid has centre z0 - h / 2 + j h (z0 the centre of full
layer 0). Measured layer l (sampled at z0 + l h) fills common voxels l and l + 1, a block
[z0 + l h - h, z0 + l h + h) centred on the sampling plane. So each half's 2 h thick slabs are
centred on the planes where they were sampled, the even and odd halves are offset by exactly h
as measured, and the frozen M1c measurement (`m1.indicators`, h = 4 um, unchanged) runs on
them as on any 4 um volume. Even half: voxel nz (the extra top layer) is empty when nz is
even; odd half: voxel 0 is empty (label 0, no data).

**Preparation** (`prep_labels`): identical for the full volume, the halves, real and simulated
data. Voxels outside the sample mask are 0; unindexed voxels inside it take the label of the
nearest labelled voxel of the same volume (anisotropic distance on a half: z counts 2 h); grains
with fewer than `min_voxels` voxels are dropped and filled the same way. Labels keep their ids,
so faces are matched between volumes by grain pair. A half never sees the other half's voxels.

**Rim curvature and displacement mesh** (`measure_volume`): the lines of
`m1.indicators.state_indicators` that produce the frozen M1c inputs, unchanged: `mesh_r2`,
`split_faces`, `geom.rim_curvature` on the raw split mesh (arm `raw`, the M1c reference
indicator) and the lap smoothing at S_DISP h used by the piece-ray displacement. D3, taubin and
grain integrals are not needed and not computed.

Statistics: robust variance (1.4826 MAD)^2, per bin; grain bootstrap as M1c (a draw resamples
grains and weights each row by (n_i + n_j) / 2).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .vexp import MeasuredVolume

MAD_K = 1.4826


# ---------------------------------------------------------------------- volumes
def fill_nearest_aniso(lab: np.ndarray, holes: np.ndarray, sampling=(1.0, 1.0, 1.0)):
    """Voxels in `holes` take the label of the nearest voxel with label > 0 outside `holes`
    (Euclidean distance with the given voxel sampling)."""
    src = (lab > 0) & ~holes
    if not holes.any() or not src.any():
        return lab.copy()
    _, idx = ndi.distance_transform_edt(~src, sampling=sampling, return_indices=True)
    out = lab.copy()
    out[holes] = lab[tuple(i[holes] for i in idx)]
    return out


def prep_labels(lab: np.ndarray, mask: np.ndarray, min_voxels: int,
                sampling=(1.0, 1.0, 1.0)) -> tuple[np.ndarray, dict]:
    """Mask, fill unindexed voxels inside the mask from the nearest grain, drop grains below
    `min_voxels` (filled the same way). Ids are kept. Returns (labels, report)."""
    lab = np.where(mask, lab, 0).astype(np.int32)
    holes = mask & (lab == 0)
    rep = dict(mask_voxels=int(mask.sum()), filled_voxels=int(holes.sum()),
               filled_fraction=float(holes.sum() / max(mask.sum(), 1)))
    lab = fill_nearest_aniso(lab, holes, sampling)
    ids, cnt = np.unique(lab[lab > 0], return_counts=True)
    small = ids[cnt < min_voxels]
    rep.update(min_voxels=int(min_voxels), grains_dropped_small=int(len(small)),
               voxels_dropped_small=int(cnt[cnt < min_voxels].sum()))
    if len(small):
        lab = fill_nearest_aniso(lab, np.isin(lab, small) & mask, sampling)
    rep["grains"] = int(len(np.unique(lab[lab > 0])))
    return lab, rep


def half_layers(lab: np.ndarray, parity: int) -> np.ndarray:
    """The layers of one parity (z first): lab[parity::2]."""
    return lab[parity::2]


def half_to_common(half: np.ndarray, parity: int, nz: int) -> np.ndarray:
    """Place a half's layers on the common grid (nz + 1 layers, centres h / 2 below the full
    grid's): measured layer l = 2 m + parity fills common voxels l and l + 1."""
    out = np.zeros((nz + 1,) + half.shape[1:], half.dtype)
    for m in range(half.shape[0]):
        l = 2 * m + parity
        out[l] = half[m]
        out[l + 1] = half[m]
    return out


def common_origin(origin, spacing) -> np.ndarray:
    """Origin (centre of voxel 0) of the common half grid."""
    o = np.asarray(origin, float).copy()
    o[0] -= 0.5 * float(spacing[0])
    return o


def half_volume(lab: np.ndarray, mask: np.ndarray, spacing, origin, parity: int,
                min_voxels: int, conf: np.ndarray | None = None,
                meta: dict | None = None) -> tuple[MeasuredVolume, dict]:
    """One half of a measured volume (z first), prepared on its own voxels at z spacing 2 h,
    then placed on the common grid. Returns (MeasuredVolume, preparation report)."""
    sp = np.asarray(spacing, float)
    hl = half_layers(lab, parity)
    hm = half_layers(mask, parity)
    samp = (2.0 * sp[0] / sp[1], 1.0, sp[2] / sp[1])
    hp, rep = prep_labels(hl, hm, min_voxels, samp)
    nz = lab.shape[0]
    L = half_to_common(hp, parity, nz)
    c = (half_to_common(half_layers(conf, parity), parity, nz) if conf is not None
         else (L > 0).astype(np.float32))
    md = dict(meta or {})
    md.update(half_parity=int(parity), grid="common half grid: centres h/2 below the full grid, "
              "nz + 1 layers; measured layer l fills voxels l and l + 1")
    return MeasuredVolume(labels=L, spacing=sp, origin=common_origin(origin, sp),
                          conf=c.astype(np.float32), quat=None, meta=md), rep


# ---------------------------------------------------------------------- measurement
def measure_volume(vol: MeasuredVolume) -> dict:
    """Frozen M1c rim curvature (raw split mesh) and the lap-smoothed displacement mesh of one
    volume (the corresponding lines of `m1.indicators.state_indicators`, unchanged). Adds the
    area-weighted face centroid (mm) and the grain voxel volumes. Returns a dict with `rim`,
    `sm` (smoothed SurfMesh), `centroid` (F, 3) aligned with rim pairs, `grain_id`,
    `grain_vol`."""
    from . import recon_r2 as Q
    from .m1 import geom
    from .m1.measure import S_DISP
    lab = vol.labels
    gid, cnt = np.unique(lab[lab > 0], return_counts=True)
    S = Q.mesh_r2(vol)
    P = Q.split_faces(S)
    rim = geom.rim_curvature(P.mesh)
    M = P.mesh
    fp, fidx = np.unique(M.pair, axis=0, return_inverse=True)
    fidx = fidx.ravel()
    ar = M.areas
    cen = np.stack([np.bincount(fidx, ar * M.centroids[:, k], len(fp)) for k in range(3)], 1)
    cen /= np.maximum(np.bincount(fidx, ar, len(fp)), 1e-300)[:, None]
    assert np.array_equal(fp, rim["pair"])
    sm = dict(Q.smooth(P, (S_DISP,), arm="lap"))[S_DISP]
    return dict(rim=rim, sm=sm, centroid=cen, grain_id=gid,
                grain_vol=cnt * float(np.prod(vol.spacing)), mesh_stats=dict(S.stats))


def translate_mesh(sm, shift_mm):
    """A copy of a SurfMesh moved by `shift_mm` (z, y, x)."""
    import copy
    out = copy.copy(sm)
    out.vertices = sm.vertices + np.asarray(shift_mm, float)[None, :]
    return out


# ---------------------------------------------------------------------- statistics
def robust_var(x, w=None) -> float:
    """(1.4826 MAD)^2 about the median (unweighted; NaN dropped). With integer-like
    bootstrap weights w the rows are repeated."""
    x = np.asarray(x, float)
    if w is not None:
        w = np.asarray(w, float)
        ok = np.isfinite(x) & (w > 0)
        x, w = x[ok], w[ok]
        if len(x) < 3:
            return np.nan
        med = wquantile(x, w, 0.5)
        return float((MAD_K * wquantile(np.abs(x - med), w, 0.5)) ** 2)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    med = np.median(x)
    return float((MAD_K * np.median(np.abs(x - med))) ** 2)


def wquantile(x, w, q: float) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, q * cw[-1])])


def tail_rates(x, ks=(3.0, 4.0, 6.0)) -> dict:
    """Fractions of |x - median| / (1.4826 MAD) above each k (Gaussian: 2.7e-3, 6.3e-5,
    2e-9)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {f"gt{k:g}": np.nan for k in ks}
    med = np.median(x)
    s = MAD_K * np.median(np.abs(x - med))
    z = np.abs(x - med) / max(s, 1e-300)
    return {f"gt{k:g}": float(np.mean(z > k)) for k in ks}


def bins_of(v, edges) -> np.ndarray:
    v = np.asarray(v, float)
    return np.clip(np.searchsorted(np.asarray(edges, float), v, side="right") - 1, 0,
                   len(edges) - 2)


def grain_boot_weights(pairs: np.ndarray, rng, grains=None) -> np.ndarray:
    """M1c grain bootstrap: grains resampled with replacement, row weight (n_i + n_j) / 2."""
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    g = np.unique(pairs) if grains is None else np.asarray(grains)
    draw = rng.choice(g, len(g), replace=True)
    u, c = np.unique(draw, return_counts=True)
    n = dict(zip(u.tolist(), c.tolist()))
    return np.array([(n.get(int(a), 0) + n.get(int(b), 0)) / 2 for a, b in pairs], float)


def dilution_factor(x, w, nvar_model, nvar_true, size, bins, s2_floor: float = 0.05):
    """Expected slope factor of an OLS through the origin of y = m k on the de-attenuated
    curvature of `rcal.deattenuate` (pooled over classes), when the indicator x = k + e has
    noise variance `nvar_true` but the de-attenuation uses `nvar_model`. Per size bin:
    latent spread S^2 = var x - mean n_true, lambda = S_m^2 / (S_m^2 + n_model) with
    S_m^2 = max(var x - mean n_model, s2_floor var x) (the frozen moments), kappa = mu +
    lambda (x - mu); E[kappa k] = mu^2 + lambda S^2, E[kappa^2] = mu^2 + lambda^2 var x.
    Returns sum_b W_b E[kappa k] / sum_b W_b E[kappa^2] (1 = no dilution). Geometry only:
    no velocity enters."""
    x, w, nm, nt, size = (np.asarray(v, float) for v in (x, w, nvar_model, nvar_true, size))
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0) & np.isfinite(nm) & np.isfinite(nt)
    b = bins_of(size, bins)
    num = den = 0.0
    for q in range(len(bins) - 1):
        s = ok & (b == q)
        if s.sum() < 3:
            continue
        ww = w[s]
        mu = np.average(x[s], weights=ww)
        vx = np.average((x[s] - mu) ** 2, weights=ww)
        snm, snt = np.average(nm[s], weights=ww), np.average(nt[s], weights=ww)
        s2m = max(vx - snm, s2_floor * vx)
        lam = s2m / (s2m + snm)
        s2t = max(vx - snt, 0.0)
        W = ww.sum()
        num += W * (mu ** 2 + lam * s2t)
        den += W * (mu ** 2 + lam ** 2 * vx)
    return float(num / den) if den > 0 else np.nan
