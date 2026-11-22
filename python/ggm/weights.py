"""Gaussian label weights for CGAL's weighted labeled-image domain.

Same algorithm as CGAL::Mesh_3::generate_label_weights (which needs ITK): for each label,
blur its 0/255 indicator with a Gaussian of std sigma (physical units, per-axis spacing),
and take the max over labels. Stored as uint8. Done per label inside a padded bounding box.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def label_weights(labels: np.ndarray, spacing, sigma: float, include_outside: bool = True) -> np.ndarray:
    sig_vox = [sigma / s for s in spacing]
    pad = [int(np.ceil(4 * s)) + 1 for s in sig_vox]
    out = np.zeros(labels.shape, np.float32)
    objs = ndimage.find_objects(labels)
    todo = [(i + 1, sl) for i, sl in enumerate(objs) if sl is not None]
    if include_outside and (labels == 0).any():
        todo.append((0, tuple(slice(0, n) for n in labels.shape)))
    for lab, sl in todo:
        box = tuple(slice(max(0, s.start - p), min(n, s.stop + p)) for s, p, n in zip(sl, pad, labels.shape))
        ind = (labels[box] == lab).astype(np.float32) * 255.0
        bl = ndimage.gaussian_filter(ind, sig_vox, mode="nearest", truncate=4.0)
        np.maximum(out[box], bl, out=out[box])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
