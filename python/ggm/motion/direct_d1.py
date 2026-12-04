"""D1: face-mean normal displacement from voxel labels by swept volume, with the face-area
estimators of D2 (plan step D1; the I0 reference stays in `estimators.py`).

Between two measured volumes A (earlier) and B (later) on the same grid, voxels whose label
changes from i to j are volume that face (i, j) swept toward i. For face (i, j), i < j, normal
from i to j (D-20261130-N23):

    net   = n(j -> i) - n(i -> j)                    (voxels; positive when i grows)
    gross = n(j -> i) + n(i -> j)
    d     = net * voxel_volume / area

Net swept volume is unbiased under random sub-voxel placement, so the error of d comes from
the area estimate (and from label noise, which adds variance to net and a positive floor to
gross). The area is the time mean over the interval, (A0 + A1 + sqrt(A0 A1)) / 3, exact for a
sphere whose radius changes linearly (arithmetic mean: `area_time="mean"`).

Area arms (each from the labels alone; no groundtruth enters):

- `naive`: shared voxel faces. Expected value: integral of |n_z| + |n_y| + |n_x| over the
  face (the L1 norm of the normal), 3/2 of the area for isotropic normals, exact for
  axis-aligned planes (D-20261130-N21).
- `crofton`: naive / 1.5, exact in expectation for isotropic normals only.
- `l1face`: naive / ||n_f||_1 with n_f the plane fitted (SVD) to the face's voxel-face centres;
  right for planar faces, meaningless for strongly curved ones.
- `l1local`: every voxel face weighted by 1 / ||n_e||_1, n_e the local normal from the
  gradient of the Gaussian-smoothed indicators (n ~ grad phi_j - grad phi_i).
- `intercept13`: Cauchy-Crofton line-intercept count over the 13 lattice directions of the
  3x3x3 neighbourhood, A = 2 sum_d w_d N_d V_vox / |p_d|, w_d the solid-angle (Voronoi) share
  of direction +-d on the unit sphere (no marching-cubes library is a dependency; D-N43).
- `smooth`: total variation of the Gaussian-smoothed indicators, pairwise by
  A_ij = (P_i + P_j - P_{i u j}) / 2 with P = integral |grad (G * 1)|.

Box walls: a lattice line along d samples the box only between its first and last voxel
centres, so a face that meets a wall loses half a step at each end (1.3% of a plane's area at
h = 4 um in a 160 um box, findings_t0.md). With `wall_weight=True` (default) the end segment
of every lattice line (axis lines for the face counts, all 13 for intercept13) counts 1.5
times, which is exact in expectation for a plane and changes nothing for faces off the walls.

Lengths in mm, coordinates (z, y, x).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from .evaluate import EstimatorOutput

ARMS = ("naive", "crofton", "l1face", "l1local", "intercept13", "smooth")
CROFTON_CUBIC = 1.5

DIRS13 = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1),
                   (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
                   (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)], dtype=np.int64)


# ---------------------------------------------------------------------- helpers
def _sl(u: int, n: int, first: bool) -> slice:
    """Slice of the start (first=True) or end voxel of steps u in {-1, 0, 1} along n."""
    if u == 0:
        return slice(0, n)
    if (u > 0) == first:
        return slice(0, n - 1)
    return slice(1, n)


def direction_weights(spacing, n_samples: int = 200_000) -> np.ndarray:
    """Solid-angle share of each of the 13 directions (both signs) on the unit sphere, for the
    physical direction vectors u * spacing; sums to 1. Deterministic (Fibonacci sphere)."""
    sp = np.asarray(spacing, float)
    p = DIRS13 * sp
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    k = np.arange(n_samples) + 0.5
    z = 1 - 2 * k / n_samples
    phi = np.pi * (1 + 5 ** 0.5) * k
    r = np.sqrt(1 - z ** 2)
    s = np.stack([z, r * np.cos(phi), r * np.sin(phi)], 1)
    best = np.abs(s @ p.T).argmax(1)
    return np.bincount(best, minlength=len(p)) / n_samples


def _codes(a, b, base):
    return np.minimum(a, b).astype(np.int64) * base + np.maximum(a, b)


def _accumulate(codes, w):
    u, inv = np.unique(codes, return_inverse=True)
    return dict(zip(u.tolist(), np.bincount(inv, w, len(u)).tolist()))


# ---------------------------------------------------------------------- areas of one volume
@dataclass
class VolumeAreas:
    """Per-face area of one measured volume under each arm (mm^2), keyed lo * base + hi."""
    base: int
    area: dict = field(default_factory=dict)        # arm -> {code: area}
    normal: dict = field(default_factory=dict)      # code -> fitted plane normal (l1face)


SIGMA_NORMAL = 1.5      # voxels: Gaussian for the l1local normals (D-N44)
SIGMA_TV = 1.0          # voxels: Gaussian for the smooth arm's total variation (D-N44)


GRAD_TRUNCATE = 3.0


class BoxGradient:
    """Gradient of one grain's smoothed indicator held on its padded bounding box (T3b memory
    refactor, D-20261130-N147). Indexed like the full-volume array (3, nz, ny, nx) it replaces:
    `G[:, i, j, k]` with integer index arrays (every index inside the box), or
    `G[:, sz, sy, sx]` with slices (zeros outside the box). The box is the grain's bounding box
    grown by the Gaussian radius + 2 voxels, outside which the full-volume gradient is exactly
    0, so both forms return the same bits as the full-volume array did."""

    __slots__ = ("lo", "data", "full_shape")

    def __init__(self, lo, data, full_shape):
        self.lo = np.asarray(lo, np.int64)
        self.data = data
        self.full_shape = tuple(full_shape)

    @property
    def shape(self):
        return (3,) + self.full_shape

    def __getitem__(self, key):
        if not (isinstance(key, tuple) and len(key) == 4 and key[0] == slice(None)):
            raise IndexError("BoxGradient takes G[:, i, j, k]")
        idx = key[1:]
        if all(isinstance(s, slice) for s in idx):
            rng = [s.indices(n) for s, n in zip(idx, self.full_shape)]
            if any(r[2] != 1 for r in rng):
                raise IndexError("BoxGradient slices must have step 1")
            out = np.zeros((3,) + tuple(max(0, b - a) for a, b, _ in rng), self.data.dtype)
            src, dst = [slice(None)], [slice(None)]
            for (a, b, _), lo, n in zip(rng, self.lo.tolist(), self.data.shape[1:]):
                s0, s1 = max(a, lo), min(b, lo + n)
                if s1 <= s0:
                    return out
                src.append(slice(s0 - lo, s1 - lo))
                dst.append(slice(s0 - a, s1 - a))
            out[tuple(dst)] = self.data[tuple(src)]
            return out
        loc = []
        for a, (v, lo, n) in enumerate(zip(idx, self.lo.tolist(), self.data.shape[1:])):
            v = np.asarray(v) - lo
            if v.size and (v.min() < 0 or v.max() >= n):
                raise IndexError(f"index outside the grain box on axis {a}")
            loc.append(v)
        return self.data[(slice(None),) + tuple(loc)]


def _grain_gradients(lab, sp, sigma_vox):
    """Per grain: gradient (3, ...) of its indicator smoothed by a Gaussian (std `sigma_vox`
    voxels, truncate 3, mode nearest), as a `BoxGradient` on the grain's padded bounding box.
    Same bits as filtering the full volume (tests/motion/test_t3b_memory.py), at the memory
    cost of the boxes instead of one full volume per grain (T3b, D-20261130-N147)."""
    from scipy.ndimage import find_objects

    sig = np.broadcast_to(np.asarray(sigma_vox, float), (3,))
    lab = np.asarray(lab)
    pad = [int(GRAD_TRUNCATE * float(s) + 0.5) + 2 for s in sig]   # radius + 2 (gradient)
    gids = np.unique(lab[lab > 0]).tolist()
    objs = find_objects(lab.astype(np.int64, copy=False)) if gids else []
    out = {}
    for g in gids:
        bb = objs[g - 1]
        box = tuple(slice(max(0, s.start - p), min(n, s.stop + p))
                    for s, p, n in zip(bb, pad, lab.shape))
        phi = gaussian_filter((lab[box] == g).astype(np.float32), sig, mode="nearest",
                              truncate=GRAD_TRUNCATE)
        out[g] = BoxGradient([s.start for s in box],
                             np.stack(np.gradient(phi, *sp)).astype(np.float32), lab.shape)
    return out, sig


def volume_areas(vol, arms=ARMS, *, base: int | None = None,
                 sigma_normal: float = SIGMA_NORMAL, sigma_tv: float = SIGMA_TV,
                 wall_weight: bool = True) -> VolumeAreas:
    """Face areas of one MeasuredVolume (labels, spacing) for the requested arms. Gaussian
    widths are in voxels along each axis."""
    lab = np.asarray(vol.labels)
    sp = np.asarray(vol.spacing, float)
    vv = float(np.prod(sp))
    base = base or int(lab.max()) + 1
    out = VolumeAreas(base=base, area={a: {} for a in arms})
    grads = _grain_gradients(lab, sp, sigma_normal)[0] if "l1local" in arms else {}

    # ---- voxel faces along the three axes: naive, crofton, l1face, l1local
    face_arms = [a for a in arms if a in ("naive", "crofton", "l1face", "l1local")]
    if face_arms:
        el_codes, el_w, el_pts, el_l1 = [], [], [], []
        for ax in range(3):
            n = lab.shape[ax]
            if n < 2:
                continue
            a = np.moveaxis(lab, ax, 0)
            x, y = a[:-1], a[1:]
            m = (x != y) & (x > 0) & (y > 0)
            if not m.any():
                continue
            idx = np.argwhere(m)                       # (k, 3) in moved axes
            codes = _codes(x[m], y[m], base)
            fa = float(np.prod(np.delete(sp, ax)))
            w = np.full(len(codes), fa)
            if wall_weight:
                w = w * (1 + 0.5 * (idx[:, 0] == 0) + 0.5 * (idx[:, 0] == n - 2))
            lo_idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)  # (z, y, x)
            hi_idx = lo_idx.copy()
            hi_idx[:, ax] += 1
            pts = (lo_idx + 0.5 * (hi_idx - lo_idx)) * sp
            el_codes.append(codes); el_w.append(w); el_pts.append(pts)
            if "l1local" in face_arms:
                lo_g = np.minimum(x[m], y[m]); hi_g = np.maximum(x[m], y[m])
                nrm = np.zeros((len(codes), 3))
                for g in np.unique(np.concatenate([lo_g, hi_g])).tolist():
                    G = grads[g]
                    for sel, sgn in ((lo_g == g, -1.0), (hi_g == g, 1.0)):
                        if sel.any():
                            p0, p1 = lo_idx[sel], hi_idx[sel]
                            gv = 0.5 * (G[:, p0[:, 0], p0[:, 1], p0[:, 2]]
                                        + G[:, p1[:, 0], p1[:, 1], p1[:, 2]]).T
                            nrm[sel] += sgn * gv
                nn = np.linalg.norm(nrm, axis=1)
                l1 = np.where(nn > 0, np.abs(nrm).sum(1) / np.where(nn > 0, nn, 1),
                              CROFTON_CUBIC)
                el_l1.append(l1)
        if el_codes:
            codes = np.concatenate(el_codes)
            w = np.concatenate(el_w)
            naive = _accumulate(codes, w)
            if "naive" in arms:
                out.area["naive"] = naive
            if "crofton" in arms:
                out.area["crofton"] = {k: v / CROFTON_CUBIC for k, v in naive.items()}
            if "l1local" in arms:
                out.area["l1local"] = _accumulate(codes, w / np.concatenate(el_l1))
            if "l1face" in arms:
                pts = np.concatenate(el_pts)
                order = np.argsort(codes, kind="stable")
                cs = codes[order]
                cut = np.flatnonzero(np.diff(cs)) + 1
                for grp in np.split(order, cut):
                    k = int(codes[grp[0]])
                    P = pts[grp]
                    f = CROFTON_CUBIC
                    if len(P) >= 3:
                        _, s, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
                        if s.size == 3 and s[1] > 0:
                            nf = vt[-1]
                            out.normal[k] = nf
                            f = float(np.abs(nf).sum())
                    out.area["l1face"][k] = naive[k] / f

    # ---- 13-direction line intercepts
    if "intercept13" in arms:
        wd = direction_weights(sp)
        shape = lab.shape
        acc: dict = {}
        for d, u in enumerate(DIRS13):
            s0 = tuple(_sl(int(u[a]), shape[a], True) for a in range(3))
            s1 = tuple(_sl(int(u[a]), shape[a], False) for a in range(3))
            x, y = lab[s0], lab[s1]
            m = (x != y) & (x > 0) & (y > 0)
            if not m.any():
                continue
            plen = float(np.linalg.norm(u * sp))
            c = 2 * wd[d] * vv / plen
            w = np.full(int(m.sum()), c)
            if wall_weight:
                idx = np.argwhere(m) + np.array([s.start for s in s0])
                low = np.zeros(len(idx), bool)
                high = np.zeros(len(idx), bool)
                for a in range(3):
                    if u[a] == 0:
                        continue
                    xa, n = idx[:, a], shape[a]
                    if u[a] > 0:
                        low |= xa == 0
                        high |= xa + 1 == n - 1
                    else:
                        low |= xa == n - 1
                        high |= xa - 1 == 0
                w = w * (1 + 0.5 * low + 0.5 * high)
            for k, v in _accumulate(_codes(x[m], y[m], base), w).items():
                acc[k] = acc.get(k, 0.0) + v
        out.area["intercept13"] = acc

    # ---- smoothed indicator total variation
    if "smooth" in arms:
        if "l1local" in arms and np.allclose(sigma_tv, sigma_normal):
            grads_tv, sig = grads, np.broadcast_to(np.asarray(sigma_tv, float), (3,))
        else:
            grads_tv, sig = _grain_gradients(lab, sp, sigma_tv)
        marg = int(np.ceil(3 * float(sig.max()))) + 1
        boxes = _pair_boxes(lab, base)
        for k, (lo, hi) in boxes.items():
            i, j = k // base, k % base
            sl = tuple(slice(max(0, lo[a] - marg), min(lab.shape[a], hi[a] + 1 + marg))
                       for a in range(3))
            gi, gj = grads_tv[i][(slice(None),) + sl], grads_tv[j][(slice(None),) + sl]
            ni = np.sqrt((gi ** 2).sum(0)); nj = np.sqrt((gj ** 2).sum(0))
            nij = np.sqrt(((gi + gj) ** 2).sum(0))
            out.area["smooth"][k] = float(0.5 * (ni + nj - nij).sum(dtype=np.float64) * vv)
    return out


def _pair_boxes(lab, base):
    """Bounding box (voxel index lo, hi) of the voxel pairs of every face (6-neighbours)."""
    boxes: dict = {}
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        x, y = a[:-1], a[1:]
        m = (x != y) & (x > 0) & (y > 0)
        if not m.any():
            continue
        idx = np.argwhere(m)
        idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)
        codes = _codes(x[m], y[m], base)
        for k in np.unique(codes).tolist():
            p = idx[codes == k]
            lo, hi = p.min(0), p.max(0)
            hi = hi.copy(); hi[ax] += 1
            if k in boxes:
                lo = np.minimum(lo, boxes[k][0]); hi = np.maximum(hi, boxes[k][1])
            boxes[k] = (lo, hi)
    return boxes


# ---------------------------------------------------------------------- swept volume
def swept_voxels(la: np.ndarray, lb: np.ndarray, base: int) -> tuple[dict, dict]:
    """Net (positive when the lower label grows) and gross changed-voxel counts per face."""
    ch = (la != lb) & (la > 0) & (lb > 0)
    i, j = la[ch].astype(np.int64), lb[ch].astype(np.int64)
    codes = np.minimum(i, j) * base + np.maximum(i, j)
    lo_grows = j == np.minimum(i, j)              # voxel went from hi to lo: lo grew
    net = _accumulate(codes, np.where(lo_grows, 1.0, -1.0))
    gross = _accumulate(codes, np.ones(len(codes)))
    return net, gross


def time_mean_area(a0, a1, how: str = "geo3"):
    a0, a1 = np.asarray(a0, float), np.asarray(a1, float)
    if how == "geo3":
        return (a0 + a1 + np.sqrt(a0 * a1)) / 3
    if how == "mean":
        return (a0 + a1) / 2
    raise ValueError(how)


def d1_direct(A, B, *, arms=ARMS, areas_a: VolumeAreas | None = None,
              areas_b: VolumeAreas | None = None, area_time: str = "geo3",
              wall_weight: bool = True,
              prefix: str = "D1-") -> dict:
    """D1 for every arm between MeasuredVolumes A (earlier) and B (later) on the same grid.
    Returns {arm: EstimatorOutput}. Precomputed `volume_areas` can be passed (same base)."""
    t0 = time.perf_counter()
    la, lb = np.asarray(A.labels), np.asarray(B.labels)
    if la.shape != lb.shape or not np.allclose(A.spacing, B.spacing):
        raise ValueError("D1 needs both states on the same grid")
    vv = float(np.prod(np.asarray(B.spacing, float)))
    base = max(areas_a.base if areas_a else 0, areas_b.base if areas_b else 0,
               int(max(la.max(), lb.max())) + 1)
    kw = dict(base=base, wall_weight=wall_weight)
    if areas_a is None or areas_a.base != base:
        areas_a = volume_areas(A, arms, **kw)
    if areas_b is None or areas_b.base != base:
        areas_b = volume_areas(B, arms, **kw)
    net, gross = swept_voxels(la, lb, base)
    t_common = time.perf_counter() - t0
    keys = sorted(set(areas_a.area[arms[0]]) | set(areas_b.area[arms[0]]) | set(net))
    pair = np.array([[k // base, k % base] for k in keys], np.int64).reshape(-1, 2)
    netv = np.array([net.get(k, 0.0) for k in keys]) * vv
    grossv = np.array([gross.get(k, 0.0) for k in keys]) * vv
    out = {}
    for arm in arms:
        ar = time_mean_area([areas_a.area[arm].get(k, 0.0) for k in keys],
                            [areas_b.area[arm].get(k, 0.0) for k in keys], area_time)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(ar > 0, netv / ar, np.nan)
            gx = np.where(ar > 0, (grossv - np.abs(netv)) / ar, np.nan)
        out[arm] = EstimatorOutput(
            name=f"{prefix}{arm}", face_pair=pair, face_displacement=d,
            wall_s=t_common, meta=dict(area=ar, net_volume=netv, gross_volume=grossv,
                                       gross_excess=gx))
    return out
