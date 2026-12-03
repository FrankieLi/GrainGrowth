"""Checks of the fixed exterior (step T3a): contact angles at the wall, the wall itself, the
volume inside the mask, grains in the core.

Contact angle. Wall lines are grid edges where two grains and the exterior (label 0) meet. Each
voxel-face record of the pair (i, j) whose nearest line edge (within r_max voxels) is a wall
line of the same pair gives the face normal at distance r from the line; per piece of line
(coarse cell) the normal is fitted linearly in r and read at r = 0, as for the junction angles
of T2 (`ggm.motion.t2.measure.junction_angles`). The wall normal at the piece is the outward
normal of the generalized cylinder, or +-z at the end faces. With neutral wetting the boundary
meets the wall at 90 degrees, so n_ij . n_wall = 0; the deviation is asin(n_ij . n_wall) in
degrees (signed with n_ij from the lower to the higher label, so its mean is 0 by symmetry).

A record counts as valid when no third grain is felt: B_i + B_j + W > 1 - eps, with W the
exterior indicator smoothed with the same Gaussian (near the wall B_i + B_j alone drops below
one because the smoothed fields are cut by the wall).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from ..t2 import measure as M
from .start import SampleMask


def exterior_blur(labels: np.ndarray, s_m: float) -> np.ndarray:
    return ndi.gaussian_filter((labels == 0).astype(np.float32), s_m, mode="nearest")


def contact_angles(sim, rec: dict, tp: dict, wall_w: np.ndarray, sample: SampleMask,
                   origin, dx: float, z_walls: tuple, r_max: float = 10.0, cell: int = 8,
                   eps_valid: float = 1e-3, min_pts: int = 12, min_span: float = 3.0) -> dict:
    """Deviation from 90 degrees per piece of wall line. `origin` = centre of voxel 0 (mm),
    `z_walls` = (z_lo, z_hi) mm of the end faces. Returns arrays `pair` (n, 2), `dev_deg` (n,),
    `wall` (n,) 0 lateral / 1 end face, `npts`."""
    lab = tp["labels"]
    nd = 1 + (np.diff(lab, axis=1) != 0).sum(1)
    three = nd == 3
    l3 = lab[three]
    tri = np.stack([l3[:, 0], np.where(l3[:, 1] == l3[:, 0], l3[:, 2], l3[:, 1]), l3[:, 3]], 1)
    shape = np.array(sim.shape, float)
    pos = tp["pos"][three] % shape
    is_wall = tri[:, 0] == 0
    tree = cKDTree(pos, boxsize=shape)
    w = wall_w.reshape(-1)[rec["vox"]]
    ok = rec["pure"] + w > 1 - eps_valid
    step = np.zeros((6, 3))
    for d, (ax, sg) in enumerate(M._STEPS):
        step[d, ax] = 0.5 * sg
    p = (rec["coords"][ok] + 0.5 + step[rec["d"][ok]]) % shape
    dist, k = tree.query(p, distance_upper_bound=r_max, workers=sim.workers)
    hit = np.isfinite(dist)
    dist, k = dist[hit], k[hit]
    own, nb = rec["own"][ok][hit], rec["nb"][ok][hit]
    lo, hi = np.minimum(own, nb), np.maximum(own, nb)
    n = rec["n"][ok][hit] * np.where(own < nb, 1.0, -1.0)[:, None]
    t = tri[k]
    use = is_wall[k] & (lo == t[:, 1]) & (hi == t[:, 2])
    dist, k, n, t = dist[use], k[use], n[use], t[use]
    G1 = sim.G + 1
    cells = (pos[k] // cell).astype(np.int64)
    nc = [int(np.ceil(s / cell)) + 1 for s in sim.shape]
    key = np.stack([t[:, 1] * G1 + t[:, 2],
                    (cells[:, 0] * nc[1] + cells[:, 1]) * nc[2] + cells[:, 2]], 1)
    if len(key) == 0:
        return dict(pair=np.zeros((0, 2), np.int64), dev_deg=np.zeros(0), wall=np.zeros(0, int),
                    npts=np.zeros(0))
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    grp = inv.ravel()
    ng = len(uk)
    S1 = np.bincount(grp, minlength=ng).astype(float)
    Sr = np.bincount(grp, dist, ng)
    Srr = np.bincount(grp, dist ** 2, ng)
    rmin = np.full(ng, np.inf)
    rmax = np.zeros(ng)
    np.minimum.at(rmin, grp, dist)
    np.maximum.at(rmax, grp, dist)
    det = S1 * Srr - Sr ** 2
    good = (S1 >= min_pts) & (rmax - rmin >= min_span) & (det > 1e-9)
    n0 = np.zeros((ng, 3))
    for a in range(3):
        Sn = np.bincount(grp, n[:, a], ng)
        Srn = np.bincount(grp, dist * n[:, a], ng)
        with np.errstate(divide="ignore", invalid="ignore"):
            n0[:, a] = (Srr * Sn - Sr * Srn) / det
    with np.errstate(invalid="ignore"):
        n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    # wall normal at the mean position of the piece's line edges
    cpos = np.stack([np.bincount(grp, pos[k][:, a], ng) for a in range(3)], 1) / S1[:, None]
    xyz = np.asarray(origin) + (cpos - 0.5) * dx            # voxel k spans [k, k+1]
    nw = sample.wall_normal(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    d_lat = sample.lateral_distance(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    d_lo, d_hi = np.abs(xyz[:, 0] - z_walls[0]), np.abs(z_walls[1] - xyz[:, 0])
    end = np.minimum(d_lo, d_hi) < d_lat
    nw[end] = 0
    nw[end, 0] = np.where(d_lo[end] < d_hi[end], -1.0, 1.0)
    dev = np.degrees(np.arcsin(np.clip((n0 * nw).sum(1), -1, 1)))
    pair = np.stack([uk[:, 0] // G1, uk[:, 0] % G1], 1)
    return dict(pair=pair[good], dev_deg=dev[good], wall=end[good].astype(int),
                npts=S1[good], rmin=rmin[good])


def wall_state(sim, mask_count: int, core: np.ndarray | None = None) -> dict:
    """Exterior unchanged, grain volume against the mask, grains in the core (at least half
    of their volume there)."""
    l1 = sim.l1
    ext = int((l1 == 0).sum())
    vd = sim.volumes_direct()
    out = dict(exterior_voxels=ext, exterior_changed=int(ext != sim.n_exterior),
               volume_direct_rel_err=float(vd[1:].sum() / mask_count - 1),
               volume_ledger_rel_err=float(sim.vol[1:].sum() / mask_count - 1),
               grains=int((sim.vol[1:] > 0.5).sum()))
    if core is not None:
        G1 = sim.G + 1
        incore = np.bincount(l1[core].ravel(), minlength=G1)[:G1].astype(float)
        tot = np.bincount(l1.ravel(), minlength=G1)[:G1].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(tot > 0, incore / tot, 0)
        frac[0] = 0
        out["grains_core"] = int((frac >= 0.5).sum())
    return out


def core_mask(labels: np.ndarray, depth_vox: float) -> np.ndarray:
    """Voxels at least depth_vox from the exterior."""
    return ndi.distance_transform_edt(labels > 0) >= depth_vox
