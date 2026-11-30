"""S1 paired runs: the leading arms of D1, D3, D4 and the mesh (R1/R2) on the same faces,
seeds and lags, where the merged steps never compared them pairwise.

Design, fixed before any of these runs was scored (D-20261130-N88). Every setting comes from
an earlier step; nothing is tuned here.

Beds: R2's eight flow beds (sphR20, sphR80, plane_translate, cylinder_shrink, T1 sphere,
tricrystal, Voronoi, T1v driven Voronoi) plus the T1 four grains (the network where D1 beat
D4 in D4's study and which R2 left out). First 4 states (3 on sphR*). Cubic spacings 4 and
2 um only (D3 and D4 assume cubic voxels; the anisotropic mesh-vs-D1 pairing is R2's).
Placements: seeds 3 and 4, which no earlier step used (R2 selected on seed 0 and scored
seeds 1 and 2), so the R2-selected mesh scales are scored out of sample. No label noise.

Displacement, lag 1 only (one snapshot interval, v dt / h about 1 at h 4):
- D1-l1local, D1-l1face (D-N44 settings; l1face is the plane arm, N46/N51)
- mesh-lap-ray at R2's selected s (0.5 h at h 4, 1 h at h 2; r2_flow_select.csv), all
  triangles of the face (R3, N78: the junction-aware mesh mean)
- D4-ind-norm-1h with the default 3 sigma + B junction and wall mask (N62)
- D4-ind-norm-1h-nojm: the same with the junction mask off (wall mask kept), the variant R2
  asked to be ranked on networks (findings_r2.md open items; N85)
- D4-ind-corr-1.5h (N62: preferred on isolated curved faces)

Face curvature, every state:
- D3-off-r2h, D3-off-r3h (N50, N52)
- D4-indc-1.5h with the default mask (N62)
- mesh-taubin jet (2 h read-out) at R2's selected s (0 at h 4, 2 h at h 2), whole face
  (R2's arm) and interior (vertices at least 2 h from the face's rim, i.e. from vertices
  shared with another face or a wall; R3's mesh mask, N78)

Writes runs/s1/paired_{disp,curv}.csv.gz (every face); `analyse_s1.py` turns them into
results/s1_paired_*.csv. Reproduce:
    uv run --group dev python -W ignore scripts/boundary_motion/s1/run_s1_paired.py --hkeys c4
    uv run --group dev python -W ignore scripts/boundary_motion/s1/run_s1_paired.py --hkeys c2
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ggm.motion import direct_d3 as d3
from ggm.motion import direct_d4 as d4
from ggm.motion import recon_r2 as Q
from ggm.motion.direct_d1 import d1_direct, volume_areas
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("run_r1", REPO / "scripts/boundary_motion/r1/run_r1.py")
R1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R1)

BEDS = ("sphR20", "sphR80", "plane_translate", "cylinder_shrink", "t1_sphere",
        "t1_tricrystal", "t1_voronoi", "t1_voronoi_driven", "t1_four_grains")
HKEYS = {"c4": 4.0, "c2": 2.0}
SEEDS = (3, 4)
N_STATES = 4
S_DISP = {"c4": 0.5, "c2": 1.0}        # mesh-lap-ray, r2_flow_select.csv
S_CURV = {"c4": 0.0, "c2": 2.0}        # mesh-taubin face curvature, r2_flow_select.csv
INTERIOR_H = 2.0                       # mesh interior mask, R3


def interior_mask(P, h):
    """Vertices of the split mesh at least INTERIOR_H * h from a rim vertex of their face."""
    ok = np.ones(len(P.mesh.vertices), bool)
    V = P.mesh.vertices
    for f in np.unique(P.face_of_vertex):
        fv = np.flatnonzero(P.face_of_vertex == f)
        rim = fv[P.junction[fv]]
        if len(rim) == 0:
            continue
        d, _ = cKDTree(V[rim]).query(V[fv])
        ok[fv] = d >= INTERIOR_H * h
    return ok


def task(args):
    bed, hkey, seed, states = args
    h = HKEYS[hkey] * UM
    sp = np.array([h, h, h])
    rng = np.random.default_rng([BEDS.index(bed), int(h * 1e4), 0, seed, int(h * 1e4)])
    shift = tuple(rng.uniform(0, 1, 3) * sp)
    dom = states[0].domain or R1.t0.DOMAIN
    meas = [VirtualExperiment.covering(dom["lo"], dom["hi"], sp, sampling="centre",
                                       rigid_shift=shift, label_noise=0.0,
                                       seed=10_000 * seed + k).run(st)
            for k, st in enumerate(states)]
    curv = {k: {} for k in range(len(states))}
    disp = {}
    pairs_l1 = [(k, k + 1) for k in range(len(states) - 1)]
    # ---- D3 and D4 curvature, D4 displacement (fields rolled state by state)
    prev = None
    for k, vol in enumerate(meas):
        pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, [2.0, 3.0, 4.0, 6.0])
        kap = pc.kappa("off")
        fp, mean, _, _ = d3.face_means(pc, kap)
        for r in (2.0, 3.0):
            col = int(np.flatnonzero(np.isclose(pc.radii_vox, r))[0])
            curv[k][f"D3-off-r{r:g}h"] = (fp, mean[:, col])
        del pc
        g1 = d4.grain_fields(vol.labels, vol.spacing, vol.origin, 1.0, "ind")
        g15 = d4.grain_fields(vol.labels, vol.spacing, vol.origin, 1.5, "ind", edt=g1.edt)
        o = d4.estimate_curvature(vol, 1.5, arm="ind", corrected=True, gf=g15)
        curv[k]["D4-indc-1.5h"] = (o.face_pair, o.face_curvature)
        if prev is not None:
            p1, p15 = prev
            e = disp.setdefault((k - 1, k), {})
            o = d4.estimate_displacement(meas[k - 1], vol, 1.0, arm="ind", variant="norm",
                                         g0=p1, g1=g1)
            e["D4-ind-norm-1h"] = (o.face_pair, o.face_displacement)
            o = d4.estimate_displacement(meas[k - 1], vol, 1.0, arm="ind", variant="norm",
                                         g0=p1, g1=g1, j_min=0.0)
            e["D4-ind-norm-1h-nojm"] = (o.face_pair, o.face_displacement)
            o = d4.estimate_displacement(meas[k - 1], vol, 1.5, arm="ind", variant="corr",
                                         g0=p15, g1=g15)
            e["D4-ind-corr-1.5h"] = (o.face_pair, o.face_displacement)
        prev = (g1, g15)
    del prev
    # ---- D1
    base = int(max(m.labels.max() for m in meas)) + 1
    areas = [volume_areas(m, ("l1local", "l1face"), base=base) for m in meas]
    for k0, k1 in pairs_l1:
        e = disp.setdefault((k0, k1), {})
        for a, o in d1_direct(meas[k0], meas[k1], arms=("l1local", "l1face"),
                              areas_a=areas[k0], areas_b=areas[k1]).items():
            e[f"D1-{a}"] = (o.face_pair, o.face_displacement)
    # ---- mesh
    splits = [Q.split_faces(Q.mesh_r2(v)) for v in meas]
    sd = [dict(Q.smooth(P, (S_DISP[hkey],), arm="lap")) for P in splits]
    for k0, k1 in pairs_l1:
        outs, _ = Q.displacement(sd[k0][S_DISP[hkey]], sd[k1][S_DISP[hkey]], name="mesh-lap")
        disp[(k0, k1)]["mesh-lap-ray"] = (outs["ray"].face_pair, outs["ray"].face_displacement)
    del sd
    for k, P in enumerate(splits):
        M = dict(Q.smooth(P, (S_CURV[hkey],), arm="taubin"))[S_CURV[hkey]]
        o, info = Q.curvature_output(P, M, 2 * h, name="mesh-taubin",
                                     rng=np.random.default_rng(seed * 100 + k))
        curv[k]["mesh-taubin-whole"] = (o.face_pair, o.face_curvature)
        inner = interior_mask(P, h)[info["idx"]]
        kin = np.where(inner, info["kappa"], np.nan)
        fk = Q.face_mean(P.face_of_vertex[info["idx"]], kin, info["area"], len(o.face_pair))
        curv[k]["mesh-taubin-interior"] = (o.face_pair, fk)
    # ---- rows
    drows, crows = [], []
    for k, st in enumerate(states):
        tidx = st.faces.index()
        for name, (pairs, val) in curv[k].items():
            oi = {tuple(p): q for q, p in enumerate(np.asarray(pairs).tolist())}
            for (a, b), r_ in tidx.items():
                kt = st.faces.curvature[r_]
                ke = val[oi[(a, b)]] if (a, b) in oi else np.nan
                crows.append((bed, hkey, name, seed, k, a, b,
                              float(st.faces.area[r_] / UM ** 2), float(kt * UM),
                              float(ke * UM), R1.face_scale_um(bed, st, kt)))
    for (k0, k1), e in disp.items():
        truth = R1.lag_truth(states, k0, k1)
        tidx = truth.faces.index()
        for name, (pairs, val) in e.items():
            oi = {tuple(p): q for q, p in enumerate(np.asarray(pairs).tolist())}
            for (a, b), r_ in tidx.items():
                de = val[oi[(a, b)]] if (a, b) in oi else np.nan
                drows.append((bed, hkey, name, seed, k0, k1, a, b,
                              float(truth.faces.area[r_] / UM ** 2),
                              float(truth.faces.displacement[r_] / UM), float(de / UM)))
    return drows, crows


DCOLS = ("bed", "hkey", "est", "seed", "k0", "k1", "i", "j", "area_um2", "d_true_um",
         "d_est_um")
CCOLS = ("bed", "hkey", "est", "seed", "state", "i", "j", "area_um2", "k_true_per_um",
         "k_est_per_um", "scale_um")


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else repr(float(f"{v:.6g}"))
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", default="runs/t0/gt")
    ap.add_argument("--t1", default="runs/t1")
    ap.add_argument("--t1v", default="runs/t1v")
    ap.add_argument("--out", default="runs/s1")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--hkeys", default="c4,c2")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    beds = R1.load_beds(Path(args.t0), Path(args.t1), Path(args.t1v))
    use = [b for b in BEDS if not args.only or b in args.only.split(",")]
    hk_run = args.hkeys.split(",")
    tasks = [(b, hk, s, beds[b][1][:N_STATES]) for hk in hk_run for b in use for s in SEEDS]
    tasks.sort(key=lambda t: -(t[3][0].domain["hi"][0] if t[3][0].domain else 0.16) ** 3
               / HKEYS[t[1]] ** 3)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    drows, crows = [], []
    t0 = time.perf_counter()
    with Pool(args.jobs) as pool:
        for k, (dr, cr) in enumerate(pool.imap_unordered(task, tasks)):
            drows += dr; crows += cr
            print(f"{k + 1}/{len(tasks)} {time.perf_counter() - t0:.0f} s", flush=True)
    for fname, cols, rows in (("paired_disp.csv.gz", DCOLS, drows),
                              ("paired_curv.csv.gz", CCOLS, crows)):
        lines = [",".join(_fmt(x) for x in r) for r in rows]
        if (out / fname).exists():             # keep rows of spacings not run now
            with gzip.open(out / fname, "rt") as fh:
                lines += [ln for ln in fh.read().splitlines()[1:]
                          if ln.split(",")[1] not in hk_run]
        lines = sorted(lines)
        with gzip.open(out / fname, "wt") as fh:
            fh.write(",".join(cols) + "\n")
            for ln in lines:
                fh.write(ln + "\n")


if __name__ == "__main__":
    main()
