"""D6 step 1: measure the exact beds (no T2 here; blind design, PLAN D6).

Every bed is sampled at h = 4 um (centre sampling, random sub-voxel shift; Kelvin cells also
randomly rotated) and every pre-registered estimator of 2 pi L and E is applied:
- voxel arm: the grain indicator smoothed at s in SIGMAS (voxels), 2 pi L per s (the
  extrapolation rules are applied in design_d6.py); E from the tangent-projected triple-line
  count with coarse cells of CELLS voxels;
- mesh arm (R_eq / h up to 13): `m1.geom.grain_integrals` on `recon_r2.mesh_r2`
  (2 pi L = curv + tl_turn, E).
Beds with closed-form 2 pi L, E and V: spheres, caps (grain 1 of `m1.capbed.CapSpec`),
double bubbles (grains 1 and 2, 120-degree rims), Kelvin cells (BCC Voronoi, cells off the
walls). T1g (GBPD, states 3 and 4): E only, truth from the triple-line polylines; sampled
on 1.5 periods with copy-resolved labels (`T1gCopies`), walls not wrapped, as T2 is
measured, so every copy off the walls is a whole grain. (A periodic-wrap variant on one
period read E 6% to 11% high with large scatter; the exact GBPD source is not periodic
outside the box under a sub-voxel shift, so that variant was dropped as a sampling artefact.)
Placements 0 and 1 are the calibration set, 2 and 3 the validation set (clause a).
Output: runs/d6/beds.pkl (one row per grain).

    uv run --group dev python -W ignore scripts/boundary_motion/d6/beds_d6.py
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import d6
from ggm.motion import recon_r2 as Q
from ggm.motion.groundtruth import load_state
from ggm.motion.m1 import capbed as C
from ggm.motion.m1 import geom

UM = 1e-3
H = 4 * UM
SIGMAS = (0.8, 1.0, 1.25, 1.5, 2.0)
CELLS = (2, 3, 4, 6)
RH = (3, 4, 5, 6, 8, 11, 16, 22)
CAP_D = (-0.3, 0.0, 0.4)
BUB_RATIO = (1.0, 1.5, 2.5)
PLACEMENTS = (0, 1, 2, 3)
MESH_MAX_RH = 11


class T1gCopies:
    """Copy-resolved GBPD labels (copy index + 1) on the cube [0, box] mm, box = 1.5 periods
    centred on the GBPD domain, so every copy off the walls is a whole grain."""

    def __init__(self, g, t, lo, hi):
        self.g, self.t = g, t
        self.off = (lo - 0.25 * (hi - lo)) / 1e-3          # um
        self.owner = g.owner

    def labels(self, p):
        x = np.asarray(p) / 1e-3 + self.off
        out = np.empty(len(x), np.int64)
        for a in range(0, len(x), 50_000):
            out[a:a + 50_000] = self.g.phi(x[a:a + 50_000], self.t).argmin(1) + 1
        return out


def _vox(vol, periodic=False):
    return d6.grain_terms_vox(vol.labels, H, sigmas=SIGMAS, cells=CELLS, periodic=periodic)


def _rows(bed, rh, place, vol, truth, mesh, periodic=False, extra=None):
    g = _vox(vol, periodic)
    gi = {}
    if mesh:
        gi = geom.grain_integrals(Q.mesh_r2(vol, seed=place))
    out = []
    ids = list(g["grain_id"])
    for gid, (tL, tE, tV) in truth.items():
        q = ids.index(gid) if gid in ids else None
        if q is None or (g["wall"][q] and not periodic):
            continue
        m = gi.get(int(gid))
        out.append(dict(
            bed=bed, rh=rh, place=place, grain=int(gid), tL=tL, tE=tE,
            tV=tV if np.isfinite(tV) else g["V"][q], V=g["V"][q], area=g["area"][q],
            w={s: g["w"][s][q] for s in SIGMAS}, E={c: g["E"][c][q] for c in CELLS},
            mL=(m["curv"] + m["tl_turn"]) if m else np.nan, mE=m["E"] if m else np.nan,
            m_open=m["open_edges"] if m else -1, **(extra or {})))
    return out


def task(job):
    kind, rh, par, place = job
    rng = np.random.default_rng([2026, 6, place, int(rh * 10), int(par * 10 + 100),
                                 ["sph", "cap", "bub", "kel", "t1g", "t1gc"].index(kind)])
    shift = rng.uniform(0, 1, 3) * H
    mesh = rh <= MESH_MAX_RH
    try:
        if kind == "sph":
            R = rh * H
            box = max(C.BOX, 2 * R + 48 * UM)
            spec = d6.SphereSpec(R, tuple(np.full(3, box / 2) + rng.uniform(-2, 2, 3) * UM))
            vol = C.measure_spec(spec, H, shift, box)
            return _rows("sph", rh, place, vol, spec.truth(), mesh)
        if kind == "cap":
            R = rh * H
            box = max(C.BOX, 2 * R + 48 * UM)
            spec = C.CapSpec(R, par, tuple(np.full(3, box / 2) + rng.uniform(-2, 2, 3) * UM),
                             tuple(rng.normal(size=3)))
            vol = C.measure_spec(spec, H, shift, box)
            return _rows("cap", rh, place, vol, d6.cap_truth(R, par * R), mesh,
                         extra=dict(par=par))
        if kind == "bub":
            r1 = rh * H
            r2 = r1 * par
            D = np.sqrt(r1 ** 2 + r2 ** 2 - r1 * r2)
            box = max(C.BUBBLE_BOX, r1 + D + r2 + 48 * UM)
            spec = C.random_bubble(r1, par, rng)
            spec.center = tuple(np.asarray(spec.center) + (box - C.BUBBLE_BOX) / 2)
            vol = C.measure_spec(spec, H, shift, box)
            tr = d6.bubble_truth(spec)
            # volumes by fine Monte Carlo of the exact label function (no closed form here)
            pts = np.random.default_rng(place).uniform(0, box, (2_000_000, 3))
            lab = spec.labels(pts)
            tr = {g: (L, E, box ** 3 * np.mean(lab == g)) for g, (L, E, _) in tr.items()}
            return _rows("bub", rh, place, vol, tr, mesh, extra=dict(par=par))
        if kind == "kel":
            A = d6.kelvin_A_for(rh * H)
            box = 3.2 * A
            spec = d6.KelvinSpec(A, tuple(rng.uniform(0, box, 3)), tuple(rng.normal(size=3)))
            vol = C.measure_spec(spec, H, shift, box)
            cell = spec.truth_cell()
            ids = np.unique(vol.labels)
            return _rows("kel", rh, place, vol, {int(g): cell for g in ids}, mesh)
        if kind in ("t1g", "t1gc"):
            from ggm.motion import gbpd as G
            st = load_state(Path("runs/t1g/gt") / f"gbpd_s{int(par)}")
            dom = st.domain
            vol = G.exact_experiment_class().covering(dom["lo"], dom["hi"], H,
                                                      sampling="centre",
                                                      rigid_shift=tuple(shift),
                                                      seed=place).run(st)
            j = st.junctions
            seg = np.zeros(len(j.tl_grains))
            for k in range(len(seg)):
                p = j.tl_points[j.tl_offsets[k]:j.tl_offsets[k + 1]]
                seg[k] = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
            tE = {}
            for k, tg in enumerate(j.tl_grains):
                for g in tg:
                    tE[int(g)] = tE.get(int(g), 0.0) + seg[k]
            vv = dict(zip(st.grains.grain_id.tolist(), st.grains.volume.tolist()))
            tr = {g: (np.nan, e, vv.get(g, np.nan)) for g, e in tE.items()}
            if kind == "t1g":
                return _rows("t1g", 0, place, vol, tr, False, periodic=True,
                             extra=dict(par=par))
            # copy-resolved labels on 1.5 periods, walls not wrapped (as T2 is measured)
            spec = T1gCopies(G.GBPD.from_state(st).full(), float(st.time),
                             np.asarray(dom["lo"]), np.asarray(dom["hi"]))
            box = 1.5 * (dom["hi"][0] - dom["lo"][0])
            vol = C.measure_spec(spec, H, shift, box)
            own = spec.owner
            ids = np.unique(vol.labels)
            trc = {int(c): (np.nan, tE.get(int(own[c - 1]) + 1, np.nan), np.nan) for c in ids}
            return _rows("t1gc", 0, place, vol, trc, True, extra=dict(par=par))
    except Exception:                       # noqa: BLE001
        print("failed", job, traceback.format_exc(limit=3), flush=True)
        return []
    raise ValueError(kind)


def jobs():
    out = []
    for p in PLACEMENTS:
        for rh in RH:
            out.append(("sph", rh, 0, p))
            out += [("cap", rh, d, p) for d in CAP_D]
            out += [("bub", rh, q, p) for q in BUB_RATIO]
            out.append(("kel", rh, 0, p))
        out += [("t1gc", 99, s, p) for s in (3, 4)]
    # largest first for load balance
    return sorted(out, key=lambda j: -j[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/d6/beds.pkl")
    ap.add_argument("--procs", type=int, default=3)
    args = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    with Pool(args.procs) as pool:
        res = pool.map(task, jobs(), chunksize=1)
    rows = [r for rr in res for r in rr]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(dict(rows=rows, sigmas=SIGMAS, cells=CELLS,
                         wall=time.perf_counter() - t0), fh)
    print(f"{len(rows)} grain rows, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
