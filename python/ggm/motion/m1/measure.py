"""M1 measurement: the S1 default arms (D-N90) on a sequence of groundtruth states.

Per placement (random sub-voxel shift of the measurement grid, centre sampling), for every
state: D3 off curvature per face at r = 1.5 h and 2 h (balls of r and 2 r, D-N47) with the
number of valid points, the mesh taubin (s = 0) jet curvature at 2 h averaged over vertices at
least 2 h from the face rim (S1 companion), the l1local face area and the grain voxel
volumes; for every interval: D1 l1local displacement with its net swept volume, mesh lap
(s = 0.5 h) ray displacement with a ray-length cap (N103), and the same quantities per patch
(cubic cells of side `patch` on a fixed lattice).

The T2 bed is periodic. `PeriodicExperiment` samples the periodic fine labels (wrapping
indices), so a shifted grid never sees "no data"; the estimators themselves treat the box
walls as walls (no wrapping), as they would on measured data.

Lengths in mm, axes (z, y, x).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .. import direct_d3 as d3
from .. import recon_r1 as R
from .. import recon_r2 as Q
from ..direct_d1 import CROFTON_CUBIC, SIGMA_NORMAL, _grain_gradients, d1_direct, volume_areas
from ..properties import PropertyModel
from ..vexp import VirtualExperiment

RAY_CAP_H = 3.0          # ray-length cap in units of h (N103)
D3_RADII = (1.5, 2.0, 3.0, 4.0)
D3_COLS = (1.5, 2.0)      # off arm columns kept (need 2 r present)
S_DISP = 0.5              # mesh lap smoothing, units of h (R2, D-N90)
INTERIOR_H = 2.0          # mesh curvature interior mask (R3, S1)


@dataclass
class PeriodicExperiment(VirtualExperiment):
    """Virtual experiment on a periodic fine-label state: indices wrap around the box."""

    @staticmethod
    def source(state):
        lab, sp, org = state.fine.labels, np.asarray(state.fine.spacing), np.asarray(
            state.fine.origin)
        shape = np.asarray(lab.shape)

        def f(p):
            idx = np.rint((p - org) / sp).astype(np.int64) % shape
            return lab[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.int32)
        return f


def placement_shift(seed: int, h: float) -> tuple:
    return tuple(np.random.default_rng([11, seed]).uniform(0, 1, 3) * h)


def measure_volumes(states, seed: int, h: float = 0.004):
    dom = states[0].domain
    shift = placement_shift(seed, h)
    return [PeriodicExperiment.covering(dom["lo"], dom["hi"], h, sampling="centre",
                                        rigid_shift=shift, seed=10_000 * seed + k).run(st)
            for k, st in enumerate(states)]


# ---------------------------------------------------------------------- voxel faces
def voxel_faces(vol, base: int):
    """Every voxel face between two grains: pair code (lo * base + hi), midpoint (mm) and its
    l1local area (voxel-face area / |n|_1, n from the smoothed indicators, as D1 l1local;
    the 1.5 box-wall end weight included)."""
    lab = np.asarray(vol.labels)
    sp = np.asarray(vol.spacing, float)
    org = np.asarray(vol.origin, float)
    grads = _grain_gradients(lab, sp, SIGMA_NORMAL)[0]
    C, P, W = [], [], []
    for ax in range(3):
        n = lab.shape[ax]
        a = np.moveaxis(lab, ax, 0)
        x, y = a[:-1], a[1:]
        m = (x != y) & (x > 0) & (y > 0)
        if not m.any():
            continue
        idx = np.argwhere(m)
        lo_g, hi_g = np.minimum(x[m], y[m]), np.maximum(x[m], y[m])
        codes = lo_g.astype(np.int64) * base + hi_g
        w = np.full(len(codes), float(np.prod(np.delete(sp, ax))))
        w = w * (1 + 0.5 * (idx[:, 0] == 0) + 0.5 * (idx[:, 0] == n - 2))
        lo_idx = np.insert(np.delete(idx, 0, axis=1), ax, idx[:, 0], axis=1)
        hi_idx = lo_idx.copy()
        hi_idx[:, ax] += 1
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
        l1 = np.where(nn > 0, np.abs(nrm).sum(1) / np.where(nn > 0, nn, 1), CROFTON_CUBIC)
        C.append(codes)
        P.append(org + (lo_idx + 0.5 * (hi_idx - lo_idx)) * sp)
        W.append(w / l1)
    return np.concatenate(C), np.concatenate(P), np.concatenate(W)


def cell_index(points: np.ndarray, lo, patch: float) -> np.ndarray:
    """Flat index of the cubic cell of side `patch` holding each point (fixed lattice)."""
    c = np.floor((points - np.asarray(lo, float)) / patch).astype(np.int64)
    c = np.clip(c, 0, 4095)
    return (c[:, 0] * 4096 + c[:, 1]) * 4096 + c[:, 2]


def _group_sum(keys: np.ndarray, w: np.ndarray) -> dict:
    u, inv = np.unique(keys, return_inverse=True)
    return dict(zip(u.tolist(), np.bincount(inv.ravel(), w, len(u)).tolist()))


# ---------------------------------------------------------------------- mesh arms
def interior_mask(P: Q.SplitMesh, h: float, k: float = INTERIOR_H) -> np.ndarray:
    ok = np.ones(len(P.mesh.vertices), bool)
    V = P.mesh.vertices
    for f in np.unique(P.face_of_vertex):
        fv = np.flatnonzero(P.face_of_vertex == f)
        rim = fv[P.junction[fv]]
        if len(rim) == 0:
            continue
        d, _ = cKDTree(V[rim]).query(V[fv])
        ok[fv] = d >= k * h
    return ok


def capped_ray(A: R.SurfMesh, B: R.SurfMesh, cap: float):
    """Mesh ray displacement (`recon_r2.displacement`, arm `ray`) with a ray-length cap:
    source points whose ray length |sd / cos| exceeds `cap` are left out of the face mean
    (forward and backward), so a ray that hits a far piece of the same pair (a periodic
    wrap-around face, N103) does not set the mean. Returns (pairs, d, dropped fraction)."""
    pa = {tuple(p) for p in A.face_pairs().tolist()}
    pb = {tuple(p) for p in B.face_pairs().tolist()}
    pairs = sorted(pa & pb)
    ca, cb, aa, ab_ = A.centroids, B.centroids, A.areas, B.areas
    na, nb = Q.smoothed_normals_all(A), Q.smoothed_normals_all(B)
    d = np.full(len(pairs), np.nan)
    drop = np.zeros(len(pairs))
    for f, (i, j) in enumerate(pairs):
        ma, mb = A.face_mask(i, j), B.face_mask(i, j)
        vals = []
        nd = 0
        tot = 0
        for (src, msrc, nsrc, asrc, dst, mdst, sgn) in (
                (ca, ma, na, aa, B, mb, -1.0), (cb, mb, nb, ab_, A, ma, 1.0)):
            sd, _, nf = R.signed_normal_distance(src[msrc], dst.vertices, dst.triangles[mdst])
            cosv = np.clip((nsrc[msrc] * nf).sum(1), 0.3, 1.0)
            r = sd / cosv
            keep = np.abs(r) <= cap
            nd += int((~keep).sum())
            tot += len(r)
            if keep.any():
                vals.append(sgn * np.average(r[keep], weights=asrc[msrc][keep]))
        if len(vals) == 2:
            d[f] = 0.5 * (vals[0] + vals[1])
        drop[f] = nd / max(tot, 1)
    return np.array(pairs, np.int64).reshape(-1, 2), d, drop


# ---------------------------------------------------------------------- one placement
def measure_sequence(states, seed: int, *, h: float = 0.004, patch_h: float = 4.0,
                     mesh: bool = True) -> dict:
    """All arms on one placement. Returns plain arrays (picklable)."""
    t0 = time.perf_counter()
    vols = measure_volumes(states, seed, h)
    lo = states[0].domain["lo"]
    patch = patch_h * h
    base = int(max(v.labels.max() for v in vols)) + 1
    pm = PropertyModel.from_dict(states[0].property_model) if states[0].property_model \
        else None
    out = dict(seed=seed, h=h, patch=patch, base=base, shift=placement_shift(seed, h),
               states=[], intervals=[], wall={})
    vv = h ** 3
    vf = []
    for k, (st, vol) in enumerate(zip(states, vols)):
        lab = vol.labels
        gid, cnt = np.unique(lab[lab > 0], return_counts=True)
        pc = d3.point_curvature(lab, vol.spacing, vol.origin, list(D3_RADII))
        kap = pc.kappa("off")
        fp, mean, nval, npts = d3.face_means(pc, kap)
        cols = [int(np.flatnonzero(np.isclose(pc.radii_vox, r))[0]) for r in D3_COLS]
        codes, pts, w = voxel_faces(vol, base)
        vf.append((codes, pts, w))
        area = _group_sum(codes, w)
        # patch curvature (D3 off r 2 h points) and patch area
        c2 = cols[1]
        okp = np.isfinite(kap[:, c2])
        pkey = (pc.pair[okp, 0] * base + pc.pair[okp, 1]) * (4096 ** 3) \
            + cell_index(pc.points[okp], lo, patch)
        aw = pc.area_weight[okp]
        pk_num = _group_sum(pkey, aw * kap[okp, c2])
        pk_den = _group_sum(pkey, aw)
        pk_n = _group_sum(pkey, np.ones(okp.sum()))
        akey = codes * (4096 ** 3) + cell_index(pts, lo, patch)
        parea = _group_sum(akey, w)
        cls = None
        if pm is not None and len(fp):
            lut = {int(g): q for g, q in zip(st.grains.grain_id, st.grains.quat)}
            q1 = np.array([lut[int(a)] for a in fp[:, 0]])
            q2 = np.array([lut[int(b)] for b in fp[:, 1]])
            cls = pm.classify(q1, q2)
        out["states"].append(dict(
            k=k, time=float(st.time), grain_id=gid, grain_vol=cnt * vv,
            d3_pair=fp, d3_kappa={r: mean[:, c] for r, c in zip(D3_COLS, cols)},
            d3_nvalid={r: nval[:, c] for r, c in zip(D3_COLS, cols)}, d3_npts=npts,
            d3_cls=cls, area=area, patch_kappa={q: pk_num[q] / pk_den[q] for q in pk_num},
            patch_kappa_n=pk_n, patch_area=parea))
        del pc
    out["wall"]["d3_areas"] = time.perf_counter() - t0
    # ---- D1 l1local and patch swept volume
    t1 = time.perf_counter()
    areas = [volume_areas(v, ("l1local",), base=base) for v in vols]
    for k in range(1, len(vols)):
        o = d1_direct(vols[k - 1], vols[k], arms=("l1local",), areas_a=areas[k - 1],
                      areas_b=areas[k])["l1local"]
        la, lb = vols[k - 1].labels, vols[k].labels
        ch = (la != lb) & (la > 0) & (lb > 0)
        i, j = la[ch].astype(np.int64), lb[ch].astype(np.int64)
        lo_g = np.minimum(i, j)
        sgn = np.where(j == lo_g, 1.0, -1.0)          # lower label grew
        cen = np.asarray(vols[k].origin) + np.argwhere(ch) * h
        key = (lo_g * base + np.maximum(i, j)) * (4096 ** 3) + cell_index(cen, lo, patch)
        pnet = _group_sum(key, sgn * vv)
        out["intervals"].append(dict(
            k=k, dt=float(states[k].time - states[k - 1].time),
            d1_pair=np.asarray(o.face_pair), d1_disp=np.asarray(o.face_displacement),
            d1_net=np.asarray(o.meta["net_volume"]), d1_area=np.asarray(o.meta["area"]),
            patch_net=pnet))
    out["wall"]["d1"] = time.perf_counter() - t1
    # ---- mesh arms
    if mesh:
        t1 = time.perf_counter()
        splits = [Q.split_faces(Q.mesh_r2(v)) for v in vols]
        out["wall"]["mesher"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        sm = [dict(Q.smooth(P, (S_DISP,), arm="lap"))[S_DISP] for P in splits]
        for k in range(1, len(vols)):
            pr, d, drop = capped_ray(sm[k - 1], sm[k], RAY_CAP_H * h)
            out["intervals"][k - 1].update(mesh_pair=pr, mesh_disp=d, mesh_drop=drop)
        out["wall"]["mesh_ray"] = time.perf_counter() - t1
        del sm
        t1 = time.perf_counter()
        for k, P in enumerate(splits):
            M = dict(Q.smooth(P, (0.0,), arm="taubin"))[0.0]
            o, info = Q.curvature_output(P, M, 2 * h, name="mesh-taubin",
                                         rng=np.random.default_rng(seed * 100 + k))
            inner = interior_mask(P, h)[info["idx"]]
            kin = np.where(inner, info["kappa"], np.nan)
            fk = Q.face_mean(P.face_of_vertex[info["idx"]], kin, info["area"],
                             len(o.face_pair))
            nin = np.bincount(P.face_of_vertex[info["idx"]][inner & np.isfinite(kin)],
                              minlength=len(o.face_pair))
            # per patch (same cells as D3): interior vertex curvature, vertex-area weights
            ok = inner & np.isfinite(kin)
            vi = info["idx"][ok]
            fpp = np.asarray(o.face_pair)[P.face_of_vertex[vi]]
            key = (fpp[:, 0] * base + fpp[:, 1]) * (4096 ** 3) \
                + cell_index(M.vertices[vi], lo, patch)
            num = _group_sum(key, info["area"][ok] * kin[ok])
            den = _group_sum(key, info["area"][ok])
            out["states"][k].update(mesh_pair=np.asarray(o.face_pair), mesh_kappa=fk,
                                    mesh_nin=nin,
                                    patch_mesh_kappa={q: num[q] / den[q] for q in num})
        out["wall"]["mesh_curv"] = time.perf_counter() - t1
    out["wall"]["total"] = time.perf_counter() - t0
    return out
