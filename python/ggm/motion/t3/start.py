"""Start state of the Anneal0-seeded simulator (step T3a).

From the measured volume (`data/anneal0_4um.npz`, labels 0 = no data, per-voxel passive
quaternions, confidence):

1. sample mask: a generalized cylinder. The axis is a least-squares cylinder through the
   lateral edge of the indexed region in the reliable layers; the edge radius r(theta) is the
   median over those layers of the outer edge per angle bin, smoothed over angle. Layers 22 to
   45 (1-based, rows Q2/Q3 of PLAN "Carried over": about 15 um narrower and noisier) are left
   out of the fit, so the wall is the same at every height.
2. labels on the measured grid: indexed voxels outside the mask dropped, unindexed voxels inside
   filled from the nearest grain, grains below `min_voxels` dropped and filled the same way,
   labels renumbered 1..G. Grain orientation: the voxel quaternion at the grain's most interior
   high-confidence voxel.
3. fine grid: nearest-neighbour upsampling of the measured labels, the mask evaluated at the
   fine voxel centres (a smooth wall, not the measured staircase), then a per-grain Gaussian
   smoothing (argmax of the blurred indicators) inside the mask. The domain keeps `margin`
   voxels of exterior around the mask, also above and below the measured layers (the scan's
   end faces become neutral walls too).

Arrays are (z, y, x), lengths in mm. Label 0 is the exterior.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from ..properties import PropertyModel, disorientation
from ..register import fit_cylinder

BAD_LAYERS = tuple(range(21, 45))      # 0-based indices of layers 22 to 45 (rows Q2/Q3)


@dataclass
class SampleMask:
    """Generalized cylinder: axis through `point` along `axis`, edge radius r(theta)."""
    point: np.ndarray             # (z, y, x) mm, on the axis
    axis: np.ndarray              # unit, z component positive
    theta: np.ndarray             # bin centres, rad
    radius: np.ndarray            # edge radius per bin, mm
    cyl_radius: float             # radius of the least-squares cylinder, mm
    cyl_rms: float
    layer_rms: np.ndarray = field(default_factory=lambda: np.zeros(0))   # per layer, mm
    excluded: list = field(default_factory=list)      # 0-based layers left out of the fit

    def polar(self, z, y, x):
        """(rho, theta) of points about the axis (broadcast arrays, mm)."""
        a = self.axis
        v = [z - self.point[0], y - self.point[1], x - self.point[2]]
        t = v[0] * a[0] + v[1] * a[1] + v[2] * a[2]
        py, px = v[1] - t * a[1], v[2] - t * a[2]
        return np.hypot(py, px), np.arctan2(py, px)

    def edge(self, theta):
        """Edge radius at angle theta (periodic linear interpolation)."""
        th = np.concatenate([self.theta - 2 * np.pi, self.theta, self.theta + 2 * np.pi])
        r = np.tile(self.radius, 3)
        return np.interp(theta, th, r)

    def lateral_distance(self, z, y, x):
        """|r(theta) - rho|: radial distance to the lateral wall (mm)."""
        rho, th = self.polar(z, y, x)
        return np.abs(self.edge(th) - rho)

    def inside(self, z, y, x):
        rho, th = self.polar(z, y, x)
        return rho <= self.edge(th)

    def grid(self, shape, spacing, origin, z_range=None):
        """Mask on a grid (origin = centre of voxel 0). `z_range` (lo, hi) mm limits it in z."""
        zc = origin[0] + spacing[0] * np.arange(shape[0])
        yc = origin[1] + spacing[1] * np.arange(shape[1])
        xc = origin[2] + spacing[2] * np.arange(shape[2])
        out = np.zeros(shape, bool)
        yy, xx = np.meshgrid(yc, xc, indexing="ij")
        for k, z in enumerate(zc):
            if z_range is not None and not (z_range[0] <= z <= z_range[1]):
                continue
            out[k] = self.inside(z, yy, xx)
        return out

    def wall_normal(self, z, y, x, eps=1e-4):
        """Outward unit normal of the lateral wall at points near it (finite differences of
        rho - r(theta))."""
        def f(zz, yy, xx):
            rho, th = self.polar(zz, yy, xx)
            return rho - self.edge(th)
        g = np.stack([(f(z + eps, y, x) - f(z - eps, y, x)),
                      (f(z, y + eps, x) - f(z, y - eps, x)),
                      (f(z, y, x + eps) - f(z, y, x - eps))], -1) / (2 * eps)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-30)


def main_component(layer: np.ndarray) -> np.ndarray:
    m = ndi.binary_fill_holes(layer)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sz = ndi.sum(m, lab, range(1, n + 1))
    return lab == 1 + int(np.argmax(sz))


def fit_mask(labels, spacing, origin, bad_layers=BAD_LAYERS, n_bins=180,
             smooth_bins=5, refit_factor: float = 3.0) -> SampleMask:
    """Fit with `bad_layers` left out, then once more leaving out also every layer whose edge
    differs from the profile by more than `refit_factor` times the median layer RMS.
    `SampleMask.layer_rms` is from the final fit; the layers left out are in `excluded`."""
    sm = _fit_mask(labels, spacing, origin, bad_layers, n_bins, smooth_bins)
    lim = refit_factor * np.median(sm.layer_rms)
    excl = sorted(set(bad_layers) | set(np.flatnonzero(sm.layer_rms > lim).tolist()))
    sm = _fit_mask(labels, spacing, origin, excl, n_bins, smooth_bins)
    sm.excluded = excl
    return sm


def _fit_mask(labels, spacing, origin, bad_layers, n_bins, smooth_bins) -> SampleMask:
    sp, org = np.asarray(spacing, float), np.asarray(origin, float)
    nz = labels.shape[0]
    good = [k for k in range(nz) if k not in set(bad_layers)]
    comps = {k: main_component(labels[k] > 0) for k in range(nz)}
    # lateral edge points (voxel-face midpoints) of the main component, good layers
    pts = []
    for k in good:
        m = comps[k]
        for ax in (0, 1):
            d = np.diff(m.astype(np.int8), axis=ax) != 0
            idx = np.argwhere(d).astype(float)
            idx[:, ax] += 0.5
            pts.append(np.column_stack([np.full(len(idx), org[0] + sp[0] * k),
                                        org[1] + sp[1] * idx[:, 0], org[2] + sp[2] * idx[:, 1]]))
    pts = np.concatenate(pts)
    cyl = fit_cylinder(pts)
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    theta = 0.5 * (edges[:-1] + edges[1:])
    per_layer = np.full((nz, n_bins), np.nan)
    yy, xx = np.meshgrid(org[1] + sp[1] * np.arange(labels.shape[1]),
                         org[2] + sp[2] * np.arange(labels.shape[2]), indexing="ij")
    tmp = SampleMask(cyl.point, cyl.axis, theta, np.full(n_bins, cyl.radius), cyl.radius,
                     cyl.rms)
    for k in range(nz):
        rho, th = tmp.polar(org[0] + sp[0] * k, yy[comps[k]], xx[comps[k]])
        b = np.clip(np.digitize(th, edges) - 1, 0, n_bins - 1)
        r = np.zeros(n_bins)
        np.maximum.at(r, b, rho)
        per_layer[k] = r + 0.5 * sp[1]               # outer edge of the outermost voxel
    prof = np.median(per_layer[good], axis=0)
    prof = ndi.median_filter(prof, size=smooth_bins, mode="wrap")
    layer_rms = np.sqrt(np.mean((per_layer - prof) ** 2, axis=1))
    return SampleMask(cyl.point, cyl.axis, theta, prof, cyl.radius, cyl.rms, layer_rms)


def boundary_voxels(lab: np.ndarray) -> np.ndarray:
    """Voxels with a 6-neighbour of another label (non-periodic)."""
    b = np.zeros(lab.shape, bool)
    for ax in range(lab.ndim):
        d = np.diff(lab, axis=ax) != 0
        sl0 = [slice(None)] * lab.ndim
        sl1 = [slice(None)] * lab.ndim
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        b[tuple(sl0)] |= d
        b[tuple(sl1)] |= d
    return b


def fill_nearest(lab: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Voxels in `holes` take the label of the nearest voxel with a label > 0 not in holes."""
    src = (lab > 0) & ~holes
    _, idx = ndi.distance_transform_edt(~src, return_indices=True)
    out = lab.copy()
    out[holes] = lab[tuple(i[holes] for i in idx)]
    return out


@dataclass
class StartState:
    labels: np.ndarray            # measured grid, 0 = exterior, 1..G
    quats: np.ndarray             # (G+1, 4), row 0 identity
    orig_id: np.ndarray           # (G+1,) id in the measured file, 0 for row 0
    mask: np.ndarray              # measured grid
    spacing: np.ndarray
    origin: np.ndarray
    sample: SampleMask
    report: dict


def build_start(path="data/anneal0_4um.npz", min_voxels: int = 8) -> StartState:
    d = np.load(path)
    lab0 = d["labels"].astype(np.int32)
    conf = d["conf"]
    sp, org = np.asarray(d["spacing"], float), np.asarray(d["origin"], float)
    sm = fit_mask(lab0, sp, org)
    mask = sm.grid(lab0.shape, sp, org)
    indexed = lab0 > 0
    rep = dict(shape=list(lab0.shape), spacing_mm=sp.tolist(), labels_in_file=int(lab0.max()),
               grains_in_file=int(len(np.unique(lab0[indexed]))),
               unindexed_fraction_file=float((~indexed).mean()),
               mask_voxels=int(mask.sum()), mask_fraction=float(mask.mean()),
               cyl_radius_um=sm.cyl_radius * 1e3, cyl_rms_um=sm.cyl_rms * 1e3,
               cyl_axis=sm.axis.tolist(), cyl_point_mm=sm.point.tolist(),
               edge_radius_um_min=float(sm.radius.min() * 1e3),
               edge_radius_um_max=float(sm.radius.max() * 1e3),
               edge_radius_um_mean=float(sm.radius.mean() * 1e3),
               layer_edge_rms_um=(sm.layer_rms * 1e3).round(2).tolist(),
               layers_excluded_1based=[k + 1 for k in sm.excluded])
    rep["indexed_outside_mask_voxels"] = int((indexed & ~mask).sum())
    rep["indexed_outside_mask_fraction_of_indexed"] = float((indexed & ~mask).sum()
                                                            / indexed.sum())
    holes = mask & ~indexed
    rep["filled_voxels"] = int(holes.sum())
    rep["filled_fraction_of_mask"] = float(holes.sum() / mask.sum())
    bad = np.zeros(lab0.shape[0], bool)
    bad[list(sm.excluded)] = True
    rep["filled_fraction_fit_layers"] = float(holes[~bad].sum() / mask[~bad].sum())
    rep["filled_fraction_excluded_layers"] = float(holes[bad].sum() / mask[bad].sum())
    lab = np.where(mask, lab0, 0)
    lab = fill_nearest(lab, holes)
    # small grains (counted inside the mask, after the fill)
    ids, cnt = np.unique(lab[lab > 0], return_counts=True)
    small = ids[cnt < min_voxels]
    rep["min_voxels"] = int(min_voxels)
    rep["grains_dropped_small"] = int(len(small))
    rep["voxels_dropped_small"] = int(cnt[cnt < min_voxels].sum())
    rep["grains_lost_to_mask"] = int(len(np.setdiff1d(np.unique(lab0[indexed]), ids)))
    if len(small):
        lab = fill_nearest(lab, np.isin(lab, small))
    keep = np.unique(lab[lab > 0])
    remap = np.zeros(int(lab0.max()) + 1, np.int32)
    remap[keep] = np.arange(1, len(keep) + 1)
    lab = remap[lab]
    G = len(keep)
    rep["grains"] = int(G)
    # orientations: only voxels measured as this grain, with a quaternion
    q = d["quat"]
    measured = (lab > 0) & (remap[lab0] == lab) & (np.abs(q).sum(-1) > 0.5)
    dist = ndi.distance_transform_edt(~boundary_voxels(lab) & (lab > 0))
    hi_conf = conf >= np.median(conf[measured])
    score = np.where(measured, np.where(hi_conf, dist + 1.0, dist * 1e-3), -1.0)
    pos = ndi.maximum_position(score, lab, np.arange(1, G + 1))
    quats = np.zeros((G + 1, 4))
    quats[0, 0] = 1
    for g, p in enumerate(pos, start=1):
        quats[g] = q[p]
    rep["grains_without_measured_quat"] = int((np.abs(quats).sum(1) < 0.5).sum())
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    quats[quats[:, 0] < 0] *= -1
    # orientation spread inside grains: disorientation of up to 50 voxels to the reference
    rng = np.random.default_rng(0)
    flat = lab.ravel()
    order = np.argsort(flat, kind="stable")
    starts = np.searchsorted(flat[order], np.arange(1, G + 2))
    spread = []
    qflat = q.reshape(-1, 4).astype(float)
    for g in range(1, G + 1):
        vox = order[starts[g - 1]:starts[g]]
        vox = vox[measured.ravel()[vox]]
        pick = rng.choice(vox, min(50, len(vox)), replace=False)
        a, _ = disorientation(np.repeat(quats[g:g + 1], len(pick), 0), qflat[pick])
        spread.append(np.median(a))
    spread = np.array(spread)
    rep["orientation_spread_median_deg"] = float(np.median(spread))
    rep["orientation_spread_p90_deg"] = float(np.percentile(spread, 90))
    rep["grains_spread_over_2deg"] = int((spread > 2).sum())
    orig = np.zeros(G + 1, np.int64)
    orig[1:] = keep
    return StartState(labels=lab, quats=quats, orig_id=orig, mask=mask, spacing=sp,
                      origin=org, sample=sm, report=rep)


def permuted_quats(quats: np.ndarray, seed: int) -> np.ndarray:
    """Orientations permuted among grains (row 0 kept)."""
    out = quats.copy()
    out[1:] = quats[1:][np.random.default_rng(seed).permutation(len(quats) - 1)]
    return out


# ---------------------------------------------------------------------- fine grid
@dataclass
class FineGrid:
    labels: np.ndarray            # int16, 0 = exterior
    spacing: float                # mm
    origin: np.ndarray            # centre of voxel (0, 0, 0), mm
    factor: int
    offset: np.ndarray            # measured voxel index of fine voxel 0 times factor, per axis
    report: dict

    @property
    def lo(self):
        return self.origin - self.spacing / 2

    @property
    def hi(self):
        return self.lo + self.spacing * np.array(self.labels.shape)


def upsample(st: StartState, factor: int, margin: int, sigma: float = 1.0,
             box=None) -> FineGrid:
    """Fine labels at spacing h / factor. `margin` fine voxels of exterior are kept around the
    mask on every side (rounded up to whole measured voxels so the measured grid stays a
    sub-grid). `box` = ((z0, z1), (y0, y1), (x0, x1)) in measured voxels restricts the region
    (a sub-box; its cut faces become walls). `sigma` in fine voxels (0: no smoothing)."""
    h = float(st.spacing[0])
    dx = h / factor
    lab4 = st.labels
    if box is not None:
        sub = np.zeros_like(lab4)
        sl = tuple(slice(a, b) for a, b in box)
        sub[sl] = lab4[sl]
        lab4 = sub
    occ = np.argwhere(lab4 > 0)
    lo4, hi4 = occ.min(0), occ.max(0) + 1
    m4 = -(-margin // factor)                                    # measured voxels of margin
    lo4e, hi4e = lo4 - m4, hi4 + m4
    shape = tuple(int(x) for x in (hi4e - lo4e) * factor)
    # fine voxel centres in measured voxel index units
    cz, cy, cx = [(lo4e[a] * factor + np.arange(shape[a]) + 0.5) / factor - 0.5
                  for a in range(3)]
    origin = st.origin + h * np.array([cz[0], cy[0], cx[0]])
    iz, iy, ix = [np.clip(np.rint(c).astype(int), 0, lab4.shape[a] - 1)
                  for a, c in enumerate((cz, cy, cx))]
    nearest = lab4[np.ix_(iz, iy, ix)].astype(np.int16)
    zr = (st.origin[0] + h * (lo4[0] - 0.5), st.origin[0] + h * (hi4[0] - 0.5))
    mask = st.sample.grid(shape, np.full(3, dx), origin, z_range=zr)
    if box is not None:
        inbox = np.zeros(shape, bool)
        s = [slice(max(0, (a - lo4e[k]) * factor), (b - lo4e[k]) * factor)
             for k, (a, b) in enumerate(box)]
        inbox[tuple(s)] = True
        mask &= inbox
    rep = dict(factor=factor, spacing_um=dx * 1e3, shape=list(shape), margin_vox=int(m4 * factor),
               mask_voxels=int(mask.sum()), sigma_vox=float(sigma))
    holes = mask & (nearest == 0)
    rep["fine_filled_voxels"] = int(holes.sum())
    nearest = np.where(mask, nearest, 0).astype(np.int16)
    if holes.any():
        nearest = fill_nearest(nearest, holes).astype(np.int16)
    lab = smooth_labels(nearest, mask, sigma) if sigma > 0 else nearest.copy()
    lab[~mask] = 0
    ch = (lab != nearest) & mask
    b = boundary_voxels(np.where(mask, nearest, -1)) & mask
    nb = 0
    for ax in range(3):
        a0 = np.moveaxis(nearest, ax, 0)
        mm = np.moveaxis(mask, ax, 0)
        nb += int(((a0[1:] != a0[:-1]) & mm[1:] & mm[:-1]).sum())
    area = nb / 1.5                                          # L1 correction, as in T2
    dist = ndi.distance_transform_edt(~b)
    rep.update(changed_voxels=int(ch.sum()), changed_fraction=float(ch.sum() / mask.sum()),
               boundary_area_vox=float(area),
               mean_gross_disp_um=float(ch.sum() / area * dx * 1e3),
               changed_dist_p50_vox=float(np.percentile(dist[ch], 50)) if ch.any() else 0.0,
               changed_dist_p99_vox=float(np.percentile(dist[ch], 99)) if ch.any() else 0.0,
               changed_dist_max_vox=float(dist[ch].max()) if ch.any() else 0.0,
               grains_lost=int(len(np.setdiff1d(np.unique(nearest[mask]),
                                                np.unique(lab[mask])))))
    return FineGrid(labels=lab, spacing=dx, origin=origin, factor=factor,
                    offset=lo4e * factor, report=rep)


def smooth_labels(lab: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Argmax of the Gaussian-blurred indicators (per grain box), inside the mask."""
    G = int(lab.max())
    best = np.full(lab.shape, -1.0, np.float32)
    out = lab.copy()
    pad = int(np.ceil(4 * sigma)) + 1
    objs = ndi.find_objects(lab)
    for g in range(1, G + 1):
        sl = objs[g - 1]
        if sl is None:
            continue
        sl = tuple(slice(max(0, s.start - pad), min(n, s.stop + pad))
                   for s, n in zip(sl, lab.shape))
        u = ndi.gaussian_filter((lab[sl] == g).astype(np.float32), sigma, mode="constant")
        b = best[sl]
        m = (u > b) & mask[sl]
        b[m] = u[m]
        out[sl][m] = g
    return out


# ---------------------------------------------------------------------- classes
def face_classes(lab: np.ndarray, quats: np.ndarray, model: PropertyModel) -> dict:
    """Faces (i < j, both > 0) of a label grid: naive voxel-face count and class."""
    G1 = len(quats)
    cnt = np.zeros(G1 * G1)
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        x, y = a[1:].astype(np.int64), a[:-1].astype(np.int64)
        m = (x != y) & (x > 0) & (y > 0)
        i, j = np.minimum(x[m], y[m]), np.maximum(x[m], y[m])
        cnt += np.bincount(i * G1 + j, minlength=G1 * G1)
    code = np.flatnonzero(cnt)
    pair = np.stack([code // G1, code % G1], 1)
    cls = model.classify(quats[pair[:, 0]], quats[pair[:, 1]])
    return dict(pair=pair, count=cnt[code], cls=cls)


def class_fractions(fc: dict, names: list[str]) -> dict:
    out = {}
    tot_n, tot_a = len(fc["cls"]), fc["count"].sum()
    for k, nm in enumerate(names):
        sel = fc["cls"] == k
        out[nm] = dict(faces=int(sel.sum()), face_fraction=float(sel.sum() / tot_n),
                       area_fraction=float(fc["count"][sel].sum() / tot_a))
    return out


def all_pair_fractions(quats: np.ndarray, model: PropertyModel, n_sample: int = 200000,
                       seed: int = 0) -> dict:
    """Class fractions over all grain pairs (sampled), the measure T2 reported."""
    rng = np.random.default_rng(seed)
    G = len(quats) - 1
    i = rng.integers(1, G + 1, n_sample)
    j = rng.integers(1, G + 1, n_sample)
    ok = i != j
    cls = model.classify(quats[i[ok]], quats[j[ok]])
    return {nm: float((cls == k).mean()) for k, nm in enumerate(model.class_names)}
