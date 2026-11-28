"""Place grain boundaries between measured layers (MR4, hypothesis H6).

For every grain and every measured layer we build a narrow-band 2D field: the signed
distance to the grain's outline in voxels (negative inside), clipped to +-cap and blurred
in the plane with a Gaussian of `sigma` voxels. The clip keeps only the position of the
outline (not the grain's size), the blur removes voxel noise. The field is interpolated
along z with a four-layer cubic (weights -a, 1/2+a, 1/2+a, -a at the midpoint; a = 1/16
is Catmull-Rom), so a boundary that moves steadily from layer to layer is carried through
the gap instead of being cut at the half-way plane. Each new voxel gets the grain with the
smallest field. Measured layers are returned unchanged.

Differs from `ggm.interp.shape_interpolate` (H2: unclipped distance, no blur, linear in z).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _field(mask: np.ndarray, cap: float, sigma: float):
    if not mask.any():
        return None
    d = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
    d = np.clip(d + np.where(mask, 0.5, -0.5), -cap, cap).astype(np.float32)
    return ndimage.gaussian_filter(d, sigma) if sigma > 0 else d


def predict_between(lab: np.ndarray, cap: float = 1.0, sigma: float = 0.8, a: float = 0.1,
                    cubic: bool = True) -> np.ndarray:
    """lab: (n, ny, nx) measured layers. Returns (2n-1, ny, nx) with one predicted layer
    in every gap. Label 0 (outside the sample) is treated like a grain."""
    n, ny, nx = lab.shape
    best = np.full((n - 1, ny, nx), np.inf, np.float32)
    mid = np.zeros((n - 1, ny, nx), lab.dtype)
    pad = int(cap + 3 * sigma) + 2
    labels = [(i + 1, s) for i, s in enumerate(ndimage.find_objects(lab)) if s is not None]
    if (lab == 0).any():
        labels.append((0, (slice(0, n), slice(0, ny), slice(0, nx))))
    for g, sl in labels:
        ys = slice(max(0, sl[1].start - pad), min(ny, sl[1].stop + pad))
        xs = slice(max(0, sl[2].start - pad), min(nx, sl[2].stop + pad))
        ka, kb = max(0, sl[0].start - 2), min(n, sl[0].stop + 2)
        shp = (ys.stop - ys.start, xs.stop - xs.start)
        sd = []
        for k in range(ka, kb):
            d = _field(lab[k, ys, xs] == g, cap, sigma)
            sd.append(np.full(shp, cap, np.float32) if d is None else d)
        for i in range(len(sd) - 1):
            v = 0.5 * (sd[i] + sd[i + 1])
            if cubic:
                v = v + a * (sd[i] + sd[i + 1] - sd[max(i - 1, 0)] - sd[min(i + 2, len(sd) - 1)])
            b = best[ka + i, ys, xs]
            w = v < b
            b[w] = v[w]
            mid[ka + i, ys, xs][w] = g
    out = np.zeros((2 * n - 1, ny, nx), lab.dtype)
    out[::2] = lab
    out[1::2] = mid
    return out
