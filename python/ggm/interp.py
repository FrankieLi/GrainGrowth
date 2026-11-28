"""Shape-based interpolation of a grain-label stack along z (hypothesis H2).

Each layer is a 2D grain map. For every grain we compute its 2D signed distance in each
layer (negative inside, positive outside, in mm), interpolate the signed distance linearly
in z, and give each new voxel the grain with the smallest interpolated value. The measured
layers are kept exactly. This is the classic method for serial sections with coarse z
spacing (Raya and Udupa 1990; Herman et al. 1992), applied to many labels at once.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _signed_dist_2d(mask: np.ndarray, sampling) -> np.ndarray:
    if not mask.any():
        return None
    out = ndimage.distance_transform_edt(~mask, sampling=sampling)
    ins = ndimage.distance_transform_edt(mask, sampling=sampling)
    return out - ins + np.where(mask, 0.5, -0.5) * min(sampling)  # boundary at the voxel face


def shape_interpolate(lab: np.ndarray, spacing, factor: int, pad_mm: float = 0.04,
                      sample_label: int = 0) -> np.ndarray:
    """Upsample `lab` (nz, ny, nx) by `factor` along z. Returns ((nz-1)*factor+1, ny, nx).

    Grains are handled inside padded 2D bounding boxes; a grain absent from a layer gets a
    signed distance of +pad_mm there, so it closes about halfway between layers.
    Label 0 (outside the sample) is interpolated like a grain.
    """
    if factor <= 1:
        return lab.copy()
    dz, dy, dx = spacing
    nz, ny, nx = lab.shape
    nzo = (nz - 1) * factor + 1
    best = np.full((nzo, ny, nx), np.inf, np.float32)
    out = np.zeros((nzo, ny, nx), lab.dtype)
    pad = (int(np.ceil(pad_mm / dy)) + 1, int(np.ceil(pad_mm / dx)) + 1)
    objs = ndimage.find_objects(lab)
    labels = [(i + 1, s) for i, s in enumerate(objs) if s is not None]
    if (lab == 0).any():
        labels.append((0, (slice(0, nz), slice(0, ny), slice(0, nx))))
    t = np.arange(factor, dtype=np.float32) / factor
    for g, sl in labels:
        z0, z1 = sl[0].start, sl[0].stop
        ys = slice(max(0, sl[1].start - pad[0]), min(ny, sl[1].stop + pad[0]))
        xs = slice(max(0, sl[2].start - pad[1]), min(nx, sl[2].stop + pad[1]))
        ka, kb = max(0, z0 - 1), min(nz, z1 + 1)   # one absent layer on each side
        sd = []
        for k in range(ka, kb):
            d = _signed_dist_2d(lab[k, ys, xs] == g, (dy, dx))
            sd.append(np.full((ys.stop - ys.start, xs.stop - xs.start), pad_mm, np.float32)
                      if d is None else np.minimum(d, pad_mm).astype(np.float32))
        for i, k in enumerate(range(ka, kb)):
            # the measured layer itself, then the interpolated slices up to the next layer
            steps = [0.0] if k == kb - 1 or k == nz - 1 else t
            for s in steps:
                v = sd[i] if s == 0 else (1 - s) * sd[i] + s * sd[i + 1]
                zo = k * factor + int(round(s * factor))
                b = best[zo, ys, xs]
                win = v < b
                b[win] = v[win]
                out[zo, ys, xs][win] = g
    return out
