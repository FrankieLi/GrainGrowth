"""Reference estimators used to exercise the evaluator.

D1 (plan, direct volumetric family): swept volume per face. Voxels that change owner from
grain i to grain j between state A and state B count as volume that face (i, j) swept toward
grain i. Net signed displacement of face (i, j), i < j, normal from i to j:

    d = (n(j -> i) - n(i -> j)) * voxel_volume / area

`area="naive"` counts voxel faces shared by i and j (mean of A and B), the I0 reference.
For a randomly oriented surface the expected count is 3/2 of the true area (the mean of
|n_z| + |n_y| + |n_x| over the sphere), so the naive form underestimates |d| by a third at
every spacing. `area="crofton"` divides the count by that factor, a stand-in for D2. The
factor is exact only for isotropic normals (spheres, random networks): on an axis-aligned
plane it overstates |d| by 1.5x, so T0 planar beds must use the naive count or a real D2.
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np

from .evaluate import EstimatorOutput

CROFTON_CUBIC = 1.5


def _pair_codes(a: np.ndarray, b: np.ndarray, base: int) -> np.ndarray:
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return lo.astype(np.int64) * base + hi


def voxel_face_area(labels: np.ndarray, spacing, base: int | None = None) -> tuple[dict, dict]:
    """Area per grain pair (key lo * base + hi) from shared voxel faces, and the face-centre
    points per pair in voxel index units."""
    sp = np.asarray(spacing, float)
    base = base or int(labels.max()) + 1
    area: dict = {}
    pts: dict = {}
    for ax in range(3):
        a = np.moveaxis(labels, ax, 0)
        x, y = a[:-1], a[1:]
        m = (x != y) & (x > 0) & (y > 0)
        if not m.any():
            continue
        codes = _pair_codes(x[m], y[m], base)
        fa = np.prod(np.delete(sp, ax))
        u, c = np.unique(codes, return_counts=True)
        for k, n in zip(u.tolist(), c.tolist()):
            area[k] = area.get(k, 0.0) + n * fa
        idx = np.argwhere(m).astype(float)
        idx[:, 0] += 0.5
        idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)  # back to (z, y, x)
        for k in u.tolist():
            pts.setdefault(k, []).append(idx[codes == k])
    return area, {k: np.concatenate(v) for k, v in pts.items()}


def d1_swept_volume(A, B, *, area: str = "naive", name: str | None = None) -> EstimatorOutput:
    """D1 between two MeasuredVolume objects on the same grid (state A earlier, B later)."""
    t0 = time.perf_counter()
    tracemalloc.start()
    la, lb = A.labels, B.labels
    if la.shape != lb.shape or not np.allclose(A.spacing, B.spacing):
        raise ValueError("D1 needs both states on the same grid")
    sp = np.asarray(B.spacing, float)
    vv = float(np.prod(sp))
    base = int(max(la.max(), lb.max())) + 1
    ch = (la != lb) & (la > 0) & (lb > 0)
    i, j = la[ch].astype(np.int64), lb[ch].astype(np.int64)
    codes = np.minimum(i, j) * base + np.maximum(i, j)
    toward_lo = i == np.minimum(i, j)          # voxel left the lower label: face moved toward lo
    u, inv = np.unique(codes, return_inverse=True)
    net = dict(zip(u.tolist(), np.bincount(inv, np.where(toward_lo, -1.0, 1.0),
                                           len(u)).tolist()))
    gross = dict(zip(u.tolist(), np.bincount(inv, minlength=len(u)).tolist()))
    a_a, _ = voxel_face_area(la, sp, base)
    a_b, pts_b = voxel_face_area(lb, sp, base)
    keys = sorted(set(a_a) | set(a_b) | set(net))
    pair = np.array([[k // base, k % base] for k in keys], dtype=np.int64).reshape(-1, 2)
    ar = np.array([(a_a.get(k, 0.0) + a_b.get(k, 0.0)) / 2 for k in keys])
    if area == "crofton":
        ar = ar / CROFTON_CUBIC
    elif area != "naive":
        raise ValueError(area)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.array([net.get(k, 0) for k in keys]) * vv / ar
    surf = (np.concatenate([pts_b[k] for k in pts_b]) * sp + B.origin) if pts_b else None
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return EstimatorOutput(
        name=name or f"D1-{area}", face_pair=pair, face_displacement=d, surface_points=surf,
        wall_s=time.perf_counter() - t0, peak_gb=peak / 1e9,
        meta=dict(gross_voxels={f"{k // base}-{k % base}": v for k, v in gross.items()}, area=area))
