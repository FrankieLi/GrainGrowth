"""R1 study: mesh baseline (production mesher, mesh differencing, Monge-patch curvature;
python/ggm/motion/recon_r1.py) and the head-to-head with D1 (l1local, l1face, smooth) and D3
(off arm, r = 2 h and 3 h) on the same measured volumes, seeds and lags.

Beds (regenerate first, into this worktree's runs/):

    uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
        --results runs/t0/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
        --results runs/t1/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
        --only driven --jobs 1 --results runs/t1v/results
    uv run --group dev python -W ignore scripts/boundary_motion/r1/run_r1.py --out runs/r1

Beds scored: the T0 flows (shrinking sphere and cylinder, translating plane, zero motion) and
plane_slow (1 um per interval, as in D1); a sphere series over R/h (shrinking spheres R0 = 12,
20 and 80 um, built here); static curvature shapes (tilted cylinders R = 10 to 80 um, the T0
torus and saddle); the T1 geometries and the T1v driven Voronoi cluster. Every bed at h = 4 and
2 um, random sub-voxel placements (seeds), state pairs at lag 1 to 3 (T0) or 1 to 2.

Mesher arms: `prod` (D-N4 sizes 1/4/4 um, optimizers off, D-20261130-N57) at both h, and
`prodh` (sizes scaled by h / 4 um) at h = 2 um.

Writes runs/r1/{disp,curv}_faces.csv.gz (every face, not committed) and in --results:
r1_disp_summary.csv, r1_curv_summary.csv, r1_surface.csv, r1_disp_regimes.csv,
r1_curv_regimes.csv, r1_h2h.csv, r1_gate.json, r1_study.png. No wall-clock times in them.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import direct_d3 as d3
from ggm.motion import recon_r1 as R
from ggm.motion import t0
from ggm.motion.analytic import shape_from_spec
from ggm.motion.direct_d1 import d1_direct, volume_areas
from ggm.motion.evaluate import EstimatorOutput, evaluate
from ggm.motion.groundtruth import FaceTable, GroundTruthState, load_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
T0_FLOWS = ("sphere_shrink", "cylinder_shrink", "plane_translate", "plane_static")
T1_GEOMS = ("sphere", "cylinder", "tricrystal", "four_grains", "voronoi")
D1_ARMS = ("l1local", "l1face", "smooth")
D3_R = (2.0, 3.0)                         # off arm needs r and 2 r
CLASS = {"sphere_shrink": "isotropic", "t1_sphere": "isotropic", "sphR12": "isotropic",
         "sphR20": "isotropic", "sphR80": "isotropic",
         "cylinder_shrink": "confined", "t1_cylinder": "confined", "t1_tricrystal": "confined",
         "plane_translate": "plane", "plane_slow": "plane", "plane_static": "plane",
         "t1_four_grains": "network", "t1_voronoi": "network", "t1_voronoi_driven": "network",
         "cyltR10": "static", "cyltR20": "static", "cyltR40": "static", "cyltR80": "static",
         "torus": "static", "saddle": "static"}
BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e9)
RH_BINS = (0.0, 4.0, 8.0, 16.0, 32.0, 1e9)
# prespecified arms for the two hypotheses (fixed before any scoring)
H1_MESH, H1_D1 = "mesh-prod-sym", "D1-l1local"
H1_MESH_RAY = "mesh-prod-ray"         # added after the pilot (one seed), see findings_r1.md
H2_MESH, H2_D3 = "monge-prod-orig", "D3-off-r2h"
H2_MESH_H = "monge-prodh-orig"        # sizes scaled to h (h < 4 um only), reported alongside


# ---------------------------------------------------------------------- beds
def minimal_state(state_id, spec, dom):
    """Face-only groundtruth for a tilted cylinder (as run_d3.py): kappa exact, area nominal."""
    sh = shape_from_spec(spec, dom)
    faces = FaceTable.empty_like_pairs([sh.pair])
    faces.area[:] = 1.0
    faces.curvature[:] = sh.face_sign * sh.mean_kappa()
    return GroundTruthState(state_id=state_id, time=0.0, faces=faces, analytic=spec,
                            domain=dom, time_unit="interval", notes="R1 tilted cylinder")


def sphere_series():
    """Shrinking spheres over R/h: (name, flow, n_states, domain). First interval 2 um (R0 12)
    or 4 um; box 2 R0 + 40 um rounded up to 8 um."""
    out = []
    for R0, d0 in ((12, 2.0), (20, 4.0), (80, 4.0)):
        L = 8 * np.ceil((2 * R0 + 40) / 8)
        c = np.array([L / 2 + 0.3, L / 2 - 0.4, L / 2 + 0.1]) * UM
        mg = (R0 ** 2 - (R0 - d0) ** 2) / 4 * UM ** 2
        dom = {"lo": [0.0, 0.0, 0.0], "hi": [L * UM] * 3}
        out.append((f"sphR{R0}", t0.SphereFlow(tuple(c), R0 * UM, mg), 3, dom))
    return out


def load_beds(t0_dir: Path, t1_dir: Path, t1v_dir: Path) -> dict:
    """{name: (kind, states or spec builder, domain)}. kind: flow (states) or static."""
    beds = {}
    man = json.loads((t0_dir / "bed.json").read_text())
    for name in T0_FLOWS:
        beds[name] = ("flow", [load_state(p) for p in man[name]["states"]])
    n = np.asarray(t0.PLANE_NORMAL) / np.linalg.norm(t0.PLANE_NORMAL)
    flow = t0.PlaneFlow(tuple(t0.CENTRE - 2 * UM * n), t0.PLANE_NORMAL, 1 * UM)
    beds["plane_slow"] = ("flow", t0.flow_states(flow, 5, edge=4 * UM))
    for name, fl, ns, dom in sphere_series():
        beds[name] = ("flow", t0.flow_states(fl, ns, edge=2 * UM, domain=dom))
    for name in ("torus", "saddle"):
        beds[name] = ("flow", [load_state(man[name]["states"][0])])
    for Rc in (10, 20, 40, 80):
        L = 8 * np.ceil((2 * (Rc + 24) + 64) / 8)
        dom = {"lo": [0.0, 0.0, 0.0], "hi": [L * UM] * 3}
        beds[f"cyltR{Rc}"] = ("static", (Rc, dom))
    for g in T1_GEOMS:
        files = sorted((t1_dir / g).glob(f"{g}_s*.json"),
                       key=lambda p: int(p.stem.rsplit("s", 1)[1]))
        beds[f"t1_{g}"] = ("flow", [load_state(p.with_suffix("")) for p in files])
    d = t1v_dir / "voronoi_driven"
    files = sorted(d.glob("voronoi_driven_s*.json"), key=lambda p: int(p.stem.rsplit("s", 1)[1]))
    beds["t1_voronoi_driven"] = ("flow", [load_state(p.with_suffix("")) for p in files])
    return beds


def lag_truth(states, k0, k1):
    """State k1 with faces.displacement summed over states k0+1 .. k1 (as run_d1.py)."""
    tgt = states[k1]
    idx = tgt.faces.index()
    tot = np.zeros(len(tgt.faces.pair))
    for k in range(k0 + 1, k1 + 1):
        f = states[k].faces
        for r, (a, b) in enumerate(f.pair.tolist()):
            if (a, b) in idx:
                tot[idx[(a, b)]] += f.displacement[r]
    return replace(tgt, faces=replace(tgt.faces, displacement=tot))


def face_scale_um(bed, st, k_true_mm):
    """Radius scale R (um) of a face for the R/h axis; NaN for flat and network faces."""
    if bed.startswith("cyltR"):
        return float(bed[5:])
    if bed == "torus":
        return 16.0
    if CLASS.get(bed) == "isotropic":
        return 2.0 / abs(k_true_mm) / UM
    if bed in ("cylinder_shrink", "t1_cylinder"):
        return 1.0 / abs(k_true_mm) / UM
    return np.nan


# ---------------------------------------------------------------------- one task
def _no_patches(rr):
    """Runs without patch arrays: the evaluator bootstraps every block with the same n_boot,
    and patch blocks hold up to 10^6 rows; patch RMS comes from a separate 10-draw call (its
    point estimate is reported, not its interval)."""
    return [(t, replace(o, patch_points=None)) for t, o in rr]


def task(args):
    bed, kind, payload, h_um, n_seed, lags, n_boot, mesh_arms = args
    h = h_um * UM
    rng = np.random.default_rng(2000 + int(h_um * 10) + 97 * sorted(CLASS).index(bed))
    disp_rows, curv_rows, summ_d, summ_c, surf, mesh_rows = [], [], [], [], [], []
    druns, cruns = {}, {}
    for s in range(n_seed):
        shift = tuple(rng.uniform(0, h, 3))
        if kind == "static":
            Rc, dom = payload
            c = np.asarray(dom["hi"]) / 2 + np.asarray(shift)
            spec = {"type": "cylinder", "point": c.tolist(), "axis": [0.83, 0.47, 0.30],
                    "radius": Rc * UM, "inside": 1, "outside": 2}
            states = [minimal_state(f"p{s}", spec, dom)]
            shift_v = (0.0, 0.0, 0.0)
        else:
            states = payload
            dom = states[0].domain or t0.DOMAIN
            shift_v = shift
        meas = [VirtualExperiment.covering(dom["lo"], dom["hi"], h, sampling="centre",
                                           rigid_shift=shift_v, seed=10_000 * s + k).run(st)
                for k, st in enumerate(states)]
        # ---- curvature per state: D3 and Monge
        ests_c = {k: {} for k in range(len(states))}
        for k, vol in enumerate(meas):
            pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin,
                                    sorted({r for r in D3_R} | {2 * r for r in D3_R}))
            kap = pc.kappa("off")
            pairs, mean, _, _ = d3.face_means(pc, kap)
            for r in D3_R:
                col = int(np.flatnonzero(np.isclose(pc.radii_vox, r))[0])
                ests_c[k][f"D3-off-r{r:g}h"] = EstimatorOutput(
                    name=f"D3-off-r{r:g}h", face_pair=pairs, face_curvature=mean[:, col])
        meshes = {}
        back = np.asarray(shift_v, float)
        for marm, margs in mesh_arms:
            for k, vol in enumerate(meas):
                S = R.mesh_volume(vol, args=margs, seed=0)
                meshes[(marm, k)] = S
                mesh_rows.append((bed, h_um, marm, s, k, S.stats["n_labels"],
                                  S.stats["n_grains_first"], int(S.stats["centroid_fallback"]),
                                  S.stats["n_grains"], int((S.pair[:, 0] > 0).sum())))
                for carm, o in R.monge_curvature(S, name=marm).items():
                    # the measured volume sees the sample shifted by shift_v: shift back
                    o.surface_points = R.surface_points(S) - back
                    o.patch_points = o.patch_points - back
                    o.wall_s = None
                    ests_c[k][f"monge-{marm}-{carm}"] = o
        for k, st in enumerate(states):
            tidx = st.faces.index()
            for name, o in ests_c[k].items():
                cruns.setdefault(name, []).append((st, o))
                oi = {tuple(p): q for q, p in enumerate(o.face_pair.tolist())}
                for (a, b), r_ in tidx.items():       # missing faces enter as NaN
                    kt = st.faces.curvature[r_]
                    ke = o.face_curvature[oi[(a, b)]] if (a, b) in oi else np.nan
                    curv_rows.append((bed, h_um, name, s, k, a, b,
                                      float(st.faces.area[r_] / UM ** 2), float(kt * UM),
                                      float(ke * UM), face_scale_um(bed, st, kt)))
        # ---- displacement per lag pair
        if kind == "flow" and len(states) > 1:
            base = int(max(m.labels.max() for m in meas)) + 1
            areas = [volume_areas(m, D1_ARMS, base=base) for m in meas]
            for lag in lags:
                for k0 in range(len(states) - lag):
                    k1 = k0 + lag
                    truth = lag_truth(states, k0, k1)
                    outs = {f"D1-{a}": o for a, o in d1_direct(
                        meas[k0], meas[k1], arms=D1_ARMS, areas_a=areas[k0],
                        areas_b=areas[k1]).items()}
                    for marm, _ in mesh_arms:
                        for darm, o in R.mesh_displacement(meshes[(marm, k0)],
                                                           meshes[(marm, k1)]).items():
                            o.patch_points = o.patch_points - back
                            outs[f"mesh-{marm}-{darm}"] = o
                    tidx = truth.faces.index()
                    for name, o in outs.items():
                        o.wall_s = None
                        if lag > 1:                 # patch truth is per interval only
                            o.patch_points = None
                        druns.setdefault((name, lag), []).append((truth, o))
                        oi = {tuple(p): q for q, p in enumerate(o.face_pair.tolist())}
                        for (a, b), r_ in tidx.items():   # missing faces enter as NaN
                            de = o.face_displacement[oi[(a, b)]] if (a, b) in oi else np.nan
                            disp_rows.append((bed, h_um, name, lag, s, k1, a, b,
                                              float(truth.faces.area[r_] / UM ** 2),
                                              float(truth.faces.displacement[r_] / UM),
                                              float(de / UM)))
    for (name, lag), rr in sorted(druns.items()):
        res, _ = evaluate(_no_patches(rr), voxel_um=h_um, n_boot=n_boot, seed=lag)
        pdp = (evaluate(rr, voxel_um=h_um, n_boot=10, seed=lag)[0]["patch_displacement"]
               if rr[0][1].patch_points is not None else None)
        fd = res["face_displacement"]
        if fd is None:
            print(f"no scored faces: {bed} h {h_um} {name} lag {lag}", flush=True)
            continue
        dtr = np.concatenate([t.faces.displacement for t, _ in rr]) / UM
        ws = np.concatenate([t.faces.area for t, _ in rr])
        summ_d.append(dict(
            bed=bed, cls=CLASS[bed], h_um=h_um, lag=lag, estimator=name, n_seeds=n_seed,
            n_runs=res["n_runs"], n_faces=res["n_faces_matched"],
            n_missing=res["n_faces_missing"], n_extra=res["n_faces_extra"],
            abs_d_over_h=float(np.average(np.abs(dtr), weights=ws) / h_um),
            bias_um=fd["bias_um"], bias_lo=fd["ci95"]["bias_um"][0],
            bias_hi=fd["ci95"]["bias_um"][1], rms_um=fd["rms_um"],
            rms_lo=fd["ci95"]["rms_um"][0], rms_hi=fd["ci95"]["rms_um"][1],
            rel_bias=fd["rel_bias"], rel_rms=fd["rel_rms"],
            patch_rms_um=pdp["rms_um"] if pdp else np.nan,
            patch_bias_um=pdp["bias_um"] if pdp else np.nan,
            noise_floor_um=res["noise_floor_um"]))
    for name, rr in sorted(cruns.items()):
        res, _ = evaluate(_no_patches(rr), voxel_um=h_um, n_boot=n_boot, seed=0)
        pc_ = (evaluate(rr, voxel_um=h_um, n_boot=10, seed=0)[0]["patch_curvature"]
               if rr[0][1].patch_points is not None else None)
        fc = res["face_curvature"]
        if fc is None:
            continue
        kt = np.concatenate([t.faces.curvature for t, _ in rr]) * UM
        if np.sqrt(np.mean(kt ** 2)) < 1e-6:          # flat truth: relative errors undefined
            fc = dict(fc, rel_bias=np.nan, rel_rms=np.nan)
        summ_c.append(dict(
            bed=bed, cls=CLASS[bed], h_um=h_um, estimator=name, n_seeds=n_seed,
            n_runs=res["n_runs"], n_faces=fc["n"], n_truth=res["n_faces_truth"],
            bias_per_um=fc["bias_per_um"], bias_lo=fc["ci95"]["bias_per_um"][0],
            bias_hi=fc["ci95"]["bias_per_um"][1], rms_per_um=fc["rms_per_um"],
            rms_lo=fc["ci95"]["rms_per_um"][0], rms_hi=fc["ci95"]["rms_per_um"][1],
            rel_bias=fc["rel_bias"], rel_rms=fc["rel_rms"],
            patch_rms_per_um=pc_["rms_per_um"] if pc_ else np.nan))
        if name.startswith("monge-") and name.endswith("-orig") and "surface" in res:
            surf.append(dict(bed=bed, cls=CLASS[bed], h_um=h_um,
                             mesh_arm=name.split("-")[1], n_points=res["surface"]["n"],
                             mean_um=res["surface"]["mean_um"],
                             p95_um=res["surface"]["p95_um"]))
    return summ_d, summ_c, surf, disp_rows, curv_rows, mesh_rows


# ---------------------------------------------------------------------- pooling
def _groups(F, m):
    g = np.array([f"{a}/{b}/{c}" for a, b, c in zip(F["bed"][m], F["h_um"][m], F["seed"][m])])
    u, inv = np.unique(g, return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(len(u))]


def _paired(e_a, e_b, w, gi, rng, n_boot):
    """Weighted RMS of a and b, their difference (a - b), 95% intervals from a bootstrap over
    groups then rows (rows paired: the same faces for both)."""
    def stat(idx):
        ww = w[idx] / w[idx].sum()
        ra = np.sqrt((ww * e_a[idx] ** 2).sum())
        rb = np.sqrt((ww * e_b[idx] ** 2).sum())
        return ra, rb, ra - rb
    est = stat(np.arange(len(w)))
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(gi), len(gi))
        idx = np.concatenate([gi[p][rng.integers(0, len(gi[p]), len(gi[p]))] for p in pick])
        vals.append(stat(idx))
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    return est, lo, hi


def disp_regimes(F, n_boot, seed=0):
    """Per (h, class, |d|/h bin, estimator): area-weighted RMS and bias with intervals over
    (bed, seed) groups, then faces."""
    rng = np.random.default_rng(seed)
    cls = np.array([CLASS[b] for b in F["bed"]])
    b = np.digitize(np.abs(F["d_true_um"]) / F["h_um"], BINS) - 1
    out = []
    for h in sorted(set(F["h_um"].tolist())):
        for c in ["all"] + sorted(set(cls.tolist())):
            for bi in range(len(BINS) - 1):
                for est in sorted(set(F["estimator"].tolist())):
                    m = ((F["h_um"] == h) & (F["estimator"] == est) & (b == bi)
                         & np.isfinite(F["d_est_um"]))
                    if c != "all":
                        m &= cls == c
                    if m.sum() < 5:
                        continue
                    e = (F["d_est_um"] - F["d_true_um"])[m]
                    w = F["area_um2"][m]
                    gi = _groups(F, m)
                    (r, _, _), lo, hi = _paired(e, e, w, gi, rng, n_boot)
                    ww = w / w.sum()
                    out.append(dict(h_um=h, cls=c, bin_lo=BINS[bi],
                                    bin_hi=BINS[bi + 1] if BINS[bi + 1] < 1e8 else "inf",
                                    estimator=est, n=int(m.sum()), rms_um=float(r),
                                    rms_lo=lo[0], rms_hi=hi[0],
                                    bias_um=float((ww * e).sum())))
    return out


def curv_regimes(C, n_boot, seed=0):
    """Per (h, regime, estimator): relative RMS of face kappa (error over |kappa|, equal
    weights) for curved single faces by R/h bin; absolute RMS for network and flat faces."""
    rng = np.random.default_rng(seed)
    rh = C["scale_um"] / C["h_um"]
    b = np.digitize(np.nan_to_num(rh, nan=-1), RH_BINS) - 1
    cls = np.array([CLASS[x] for x in C["bed"]])
    reg = np.where(np.isfinite(rh), "curved",
                   np.where(np.isin(cls, ["network"]), "network", "flat"))
    out = []
    for h in sorted(set(C["h_um"].tolist())):
        for rg in ("curved", "network", "flat"):
            bins = range(len(RH_BINS) - 1) if rg == "curved" else [None]
            for bi in bins:
                for est in sorted(set(C["estimator"].tolist())):
                    m = (C["h_um"] == h) & (C["estimator"] == est) & (reg == rg)
                    if bi is not None:
                        m &= b == bi
                    n_all = int(m.sum())
                    m &= np.isfinite(C["k_est_per_um"])
                    if m.sum() < 3:
                        continue
                    e = (C["k_est_per_um"] - C["k_true_per_um"])[m]
                    if rg == "curved":
                        e = e / np.abs(C["k_true_per_um"][m])
                        w = np.ones(int(m.sum()))
                    else:
                        w = C["area_um2"][m]
                    gi = _groups(C, m)
                    (r, _, _), lo, hi = _paired(e, e, w, gi, rng, n_boot)
                    out.append(dict(h_um=h, regime=rg,
                                    rh_lo=RH_BINS[bi] if bi is not None else "",
                                    rh_hi=(RH_BINS[bi + 1] if RH_BINS[bi + 1] < 1e8 else "inf")
                                    if bi is not None else "",
                                    estimator=est, n=int(m.sum()),
                                    coverage=float(m.sum() / max(n_all, 1)),
                                    rms=float(r), rms_lo=lo[0], rms_hi=hi[0],
                                    bias=float(np.average(e, weights=w)),
                                    unit="relative" if rg == "curved" else "per_um"))
    return out


def mesh_coverage(C, M=None):
    """Per (bed, h, mesh arm): truth faces over all states and seeds, and those without a Monge
    `orig` estimate (face missing from the mesh, or fewer than 16 fit points). From the mesh
    state records `M` (`mesh_states.csv.gz`): states whose `--init image` mesh lost a grain
    (`states_lost_image`), states re-meshed with `--init centroid` (`states_centroid_fallback`,
    the same states) and states still short of a grain afterwards (`states_lost_after`). A
    (bed, h, arm) without records keeps those cells empty, except when no state has a missing
    face: no grain was lost there, so the fallback never ran and the three counts are 0
    (`state_counts` says "recorded" or "no missing face")."""
    rows = []
    for est in sorted({e for e in C["estimator"].tolist() if e.endswith("-orig")}):
        for bed in sorted(set(C["bed"].tolist())):
            for h in sorted(set(C["h_um"].tolist())):
                m = (C["estimator"] == est) & (C["bed"] == bed) & (C["h_um"] == h)
                if not m.any():
                    continue
                miss = m & ~np.isfinite(C["k_est_per_um"])
                st = {(a, b) for a, b in zip(C["seed"][m], C["state"][m])}
                st_miss = {(a, b) for a, b in zip(C["seed"][miss], C["state"][miss])}
                arm = est.split("-")[1]
                row = dict(bed=bed, h_um=h, mesh_arm=arm,
                           faces=int(m.sum()), faces_without_estimate=int(miss.sum()),
                           states=len(st), states_with_a_missing_face=len(st_miss))
                mm = None
                if M is not None:
                    mm = (M["bed"] == bed) & (M["h_um"] == h) & (M["mesh_arm"] == arm)
                if mm is not None and mm.any():
                    row.update(states_lost_image=int((M["n_grains_first"][mm]
                                                      < M["n_labels"][mm]).sum()),
                               states_centroid_fallback=int(M["centroid_fallback"][mm].sum()),
                               states_lost_after=int((M["n_grains"][mm]
                                                      < M["n_labels"][mm]).sum()),
                               state_counts="recorded")
                elif not st_miss:
                    row.update(states_lost_image=0, states_centroid_fallback=0,
                               states_lost_after=0, state_counts="no missing face")
                else:
                    row.update(states_lost_image="", states_centroid_fallback="",
                               states_lost_after="", state_counts="")
                rows.append(row)
    return rows


def head_to_head(F, C, n_boot, seed=1):
    """Paired comparisons per regime: best arm of each family (lowest RMS in the regime) and
    the prespecified hypothesis arms. Faces where both are finite."""
    rng = np.random.default_rng(seed)
    rows = []
    cls = np.array([CLASS[x] for x in F["bed"]])
    b = np.digitize(np.abs(F["d_true_um"]) / F["h_um"], BINS) - 1
    fam = lambda e: "mesh" if e.startswith("mesh-") else "D1"

    def key_index(T, keys):
        return {k: i for i, k in enumerate(zip(*[T[c] for c in keys]))}

    dkeys = ("bed", "h_um", "lag", "seed", "state", "i", "j")
    ckeys = ("bed", "h_um", "seed", "state", "i", "j")

    def compare(T, m_reg, est_a, est_b, keys, relative, weights):
        ma = m_reg & (T["estimator"] == est_a)
        mb = m_reg & (T["estimator"] == est_b)
        ib = key_index({c: T[c][mb] for c in keys}, keys)
        ia, jb = [], []
        for q, k in enumerate(zip(*[T[c][ma] for c in keys])):
            if k in ib:
                ia.append(q); jb.append(ib[k])
        A = {c: v[ma][ia] for c, v in T.items()}
        B = {c: v[mb][jb] for c, v in T.items()}
        if relative:
            ea = (A["k_est_per_um"] - A["k_true_per_um"]) / np.abs(A["k_true_per_um"])
            eb = (B["k_est_per_um"] - B["k_true_per_um"]) / np.abs(B["k_true_per_um"])
        elif "d_est_um" in A:
            ea, eb = A["d_est_um"] - A["d_true_um"], B["d_est_um"] - B["d_true_um"]
        else:
            ea, eb = A["k_est_per_um"] - A["k_true_per_um"], B["k_est_per_um"] - B["k_true_per_um"]
        ok = np.isfinite(ea) & np.isfinite(eb)
        if ok.sum() < 3:
            return None
        A = {c: v[ok] for c, v in A.items()}
        w = A["area_um2"] if weights else np.ones(int(ok.sum()))
        gi = _groups(A, np.ones(int(ok.sum()), bool))
        est, lo, hi = _paired(ea[ok], eb[ok], w, gi, rng, n_boot)
        return dict(n=int(ok.sum()), rms_a=float(est[0]), rms_a_lo=lo[0], rms_a_hi=hi[0],
                    rms_b=float(est[1]), rms_b_lo=lo[1], rms_b_hi=hi[1],
                    diff=float(est[2]), diff_lo=lo[2], diff_hi=hi[2],
                    better=(est_b if lo[2] > 0 else est_a if hi[2] < 0 else "tie"))

    # displacement
    for h in sorted(set(F["h_um"].tolist())):
        for c in ["all"] + sorted(set(cls.tolist()) - {"static"}):
            for bi in range(len(BINS) - 1):
                m = (F["h_um"] == h) & (b == bi) & np.isfinite(F["d_est_um"])
                if c != "all":
                    m &= cls == c
                if m.sum() < 10:
                    continue
                best = {}
                for est in sorted(set(F["estimator"][m].tolist())):
                    if est.startswith("mesh-prodh") and h == 4.0:
                        continue
                    mm = m & (F["estimator"] == est)
                    e = (F["d_est_um"] - F["d_true_um"])[mm]
                    w = F["area_um2"][mm]
                    r = np.sqrt((w * e ** 2).sum() / w.sum())
                    if fam(est) not in best or r < best[fam(est)][1]:
                        best[fam(est)] = (est, r)
                pairs = [("best", best["mesh"][0], best["D1"][0])] if len(best) == 2 else []
                pairs.append(("H1", H1_MESH, H1_D1))
                for kind, a, b_ in pairs:
                    res = compare(F, m, a, b_, dkeys, False, True)
                    if res:
                        rows.append(dict(quantity="displacement", h_um=h, regime=c,
                                         bin_lo=BINS[bi],
                                         bin_hi=BINS[bi + 1] if BINS[bi + 1] < 1e8 else "inf",
                                         kind=kind, est_a=a, est_b=b_, **res))
    # curvature
    rh = C["scale_um"] / C["h_um"]
    cb = np.digitize(np.nan_to_num(rh, nan=-1), RH_BINS) - 1
    ccls = np.array([CLASS[x] for x in C["bed"]])
    reg = np.where(np.isfinite(rh), "curved",
                   np.where(ccls == "network", "network", "flat"))
    famc = lambda e: "Monge" if e.startswith("monge-") else "D3"
    for h in sorted(set(C["h_um"].tolist())):
        for rg in ("curved", "network", "flat"):
            for bi in (range(len(RH_BINS) - 1) if rg == "curved" else [None]):
                m = (C["h_um"] == h) & (reg == rg)
                if bi is not None:
                    m &= cb == bi
                if not m.any():
                    continue
                best = {}
                for est in sorted(set(C["estimator"][m].tolist())):
                    if est.startswith("monge-prodh") and h == 4.0:
                        continue
                    mm = m & (C["estimator"] == est)
                    cov = np.isfinite(C["k_est_per_um"][mm]).mean()
                    if cov < 0.5:
                        continue
                    mm &= np.isfinite(C["k_est_per_um"])
                    e = (C["k_est_per_um"] - C["k_true_per_um"])[mm]
                    if rg == "curved":
                        e = e / np.abs(C["k_true_per_um"][mm])
                        w = np.ones(int(mm.sum()))
                    else:
                        w = C["area_um2"][mm]
                    r = np.sqrt((w * e ** 2).sum() / w.sum())
                    if famc(est) not in best or r < best[famc(est)][1]:
                        best[famc(est)] = (est, r)
                pairs = [("best", best["Monge"][0], best["D3"][0])] if len(best) == 2 else []
                pairs.append(("H2", H2_MESH, H2_D3))
                for kind, a, b_ in pairs:
                    res = compare(C, m, a, b_, ckeys, rg == "curved", rg != "curved")
                    if res:
                        rows.append(dict(quantity="curvature", h_um=h, regime=rg,
                                         bin_lo=RH_BINS[bi] if bi is not None else "",
                                         bin_hi=(RH_BINS[bi + 1] if RH_BINS[bi + 1] < 1e8
                                                 else "inf") if bi is not None else "",
                                         kind=kind, est_a=a, est_b=b_, **res))
    return rows


def hypothesis_tests(F, C, n_boot, seed=2):
    """H1: at |d|/h in [0.5, 2) (v dt near one voxel), D1 (l1local) vs mesh differencing
    (prod, sym), all clean flow beds pooled, per h. H2: curved single faces with R/h < 8,
    D3 (off, r = 2 h) vs Monge (prod, orig), per h and pooled over h."""
    rng = np.random.default_rng(seed)
    out = {}
    dh = np.abs(F["d_true_um"]) / F["h_um"]
    for h in sorted(set(F["h_um"].tolist())) + ["both"]:
        m = (dh >= 0.5) & (dh < 2.0)
        if h != "both":
            m &= F["h_um"] == h
        dk = ("bed", "h_um", "lag", "seed", "state", "i", "j")
        out[f"H1 h{h}"] = _pair_test(F, m, H1_MESH, H1_D1, dk, "d", rng, n_boot)
        out[f"H1 ray arm h{h}"] = _pair_test(F, m, H1_MESH_RAY, H1_D1, dk, "d", rng, n_boot)
    rh = C["scale_um"] / C["h_um"]
    for h in sorted(set(C["h_um"].tolist())) + ["both"]:
        m = np.isfinite(rh) & (rh < 8)
        if h != "both":
            m &= C["h_um"] == h
        out[f"H2 h{h}"] = _pair_test(C, m, H2_MESH, H2_D3, ("bed", "h_um", "seed", "state",
                                                            "i", "j"), "k", rng, n_boot)
        if h != "both" and (m & (C["estimator"] == H2_MESH_H)).any():
            out[f"H2 prodh arm h{h}"] = _pair_test(
                C, m, H2_MESH_H, H2_D3, ("bed", "h_um", "seed", "state", "i", "j"), "k",
                np.random.default_rng(seed + 100), n_boot)
        m2 = np.isfinite(rh) & (rh < 8) & (rh >= 4)
        if h != "both":
            m2 &= C["h_um"] == h
        out[f"H2 valid-ball (4 <= R/h < 8) h{h}"] = _pair_test(
            C, m2, H2_MESH, H2_D3, ("bed", "h_um", "seed", "state", "i", "j"), "k", rng,
            n_boot)
    return out


def _pair_test(T, m, a, b, keys, q, rng, n_boot):
    ma, mb = m & (T["estimator"] == a), m & (T["estimator"] == b)
    ib = {k: i for i, k in enumerate(zip(*[T[c][mb] for c in keys]))}
    ia, jb = [], []
    for i, k in enumerate(zip(*[T[c][ma] for c in keys])):
        if k in ib:
            ia.append(i); jb.append(ib[k])
    A = {c: v[ma][ia] for c, v in T.items()}
    B = {c: v[mb][jb] for c, v in T.items()}
    if q == "d":
        ea, eb = A["d_est_um"] - A["d_true_um"], B["d_est_um"] - B["d_true_um"]
        w = A["area_um2"]
    else:
        ea = (A["k_est_per_um"] - A["k_true_per_um"]) / np.abs(A["k_true_per_um"])
        eb = (B["k_est_per_um"] - B["k_true_per_um"]) / np.abs(B["k_true_per_um"])
        w = np.ones(len(ea))
    n_all = len(ea)
    ok = np.isfinite(ea) & np.isfinite(eb)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()), verdict="not testable")
    A = {c: v[ok] for c, v in A.items()}
    gi = _groups(A, np.ones(int(ok.sum()), bool))
    est, lo, hi = _paired(ea[ok], eb[ok], w[ok], gi, rng, n_boot)
    verdict = ("confirmed" if lo[2] > 0 else "refuted (reverse)" if hi[2] < 0
               else "refuted (no difference within intervals)")
    return dict(mesh=a, direct=b, n_paired=int(ok.sum()), n_mesh_rows=n_all,
                rms_mesh=float(est[0]), rms_mesh_ci=[float(lo[0]), float(hi[0])],
                rms_direct=float(est[1]), rms_direct_ci=[float(lo[1]), float(hi[1])],
                diff_mesh_minus_direct=float(est[2]), diff_ci=[float(lo[2]), float(hi[2])],
                unit="um" if q == "d" else "relative", verdict=verdict)


# ---------------------------------------------------------------------- plot
def plot(dreg, creg, summ_c, surf, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"mesh-prod-sym": "#d4553a", "mesh-prodh-sym": "#e8a33d", "mesh-prod-fwd": "#f0a0a0",
           "D1-l1local": "#2a7ab0", "D1-l1face": "#7b61c9", "D1-smooth": "#2f9e6e",
           "monge-prod-orig": "#d4553a", "monge-prod-face3h": "#f0a0a0",
           "monge-prodh-orig": "#e8a33d", "monge-prodh-face3h": "#c9a46b",
           "D3-off-r2h": "#2a7ab0", "D3-off-r3h": "#2f9e6e"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    col.update({"mesh-prod-ray": "#8c2d1e", "mesh-prodh-ray": "#b07a1e"})
    for est in ("mesh-prod-sym", "mesh-prod-ray", "mesh-prodh-ray", "D1-l1local", "D1-l1face",
                "D1-smooth"):
        for h, ls in ((4.0, "-"), (2.0, "--")):
            rr = [r for r in dreg if r["estimator"] == est and r["cls"] == "all"
                  and r["h_um"] == h]
            if not rr:
                continue
            x = [np.sqrt(max(r["bin_lo"], 0.08) * (r["bin_hi"] if r["bin_hi"] != "inf"
                                                     else 8.0)) for r in rr]
            ax[0].plot(x, [r["rms_um"] for r in rr], ls, marker="o", ms=3, color=col[est],
                       label=est if (h == 4.0 or est.startswith("mesh-prodh")) else None)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    tk = [0.1, 0.25, 0.5, 1, 2, 4, 8]
    ax[0].set_xticks(tk, [f"{t:g}" for t in tk]); ax[0].minorticks_off()
    ax[0].set_xlabel("|d| / h (bin centre)"); ax[0].set_ylabel("face displacement RMS (um)")
    ax[0].set_title("(a) displacement, flow beds pooled; solid h 4, dashed h 2 um", fontsize=10)
    ax[0].legend(fontsize=7, frameon=False)
    for est in ("monge-prod-orig", "monge-prod-face3h", "monge-prodh-orig",
                "monge-prodh-face3h", "D3-off-r2h", "D3-off-r3h"):
        for h, ls in ((4.0, "-"), (2.0, "--")):
            if h == 2.0 and est == "monge-prod-face3h":
                continue                 # 6 um ball on 4 um facets: too few points (CSV)
            rr = [r for r in creg if r["estimator"] == est and r["regime"] == "curved"
                  and r["h_um"] == h]
            if not rr:
                continue
            x = [np.sqrt(max(r["rh_lo"], 2.0) * (r["rh_hi"] if r["rh_hi"] != "inf" else 64))
                 for r in rr]
            ax[1].plot(x, [r["rms"] for r in rr], ls, marker="o", ms=3, color=col[est],
                       label=est if (h == 4.0 or est.startswith("monge-prodh")) else None)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    tk = [3, 6, 12, 24, 48]
    ax[1].set_xticks(tk, [f"{t:g}" for t in tk]); ax[1].minorticks_off()
    ax[1].set_xlabel("R / h (bin centre)"); ax[1].set_ylabel("face kappa relative RMS")
    ax[1].set_title("(b) curvature, curved single faces; solid h 4, dashed h 2", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False)
    beds = sorted({r["bed"] for r in surf}, key=lambda b: (CLASS[b], b))
    for k, (h, arm, c) in enumerate(((4.0, "prod", "#d4553a"), (2.0, "prod", "#f0a0a0"),
                                     (2.0, "prodh", "#e8a33d"))):
        v = [next((r["mean_um"] for r in surf if r["bed"] == b and r["h_um"] == h
                   and r["mesh_arm"] == arm), np.nan) for b in beds]
        p = [next((r["p95_um"] for r in surf if r["bed"] == b and r["h_um"] == h
                   and r["mesh_arm"] == arm), np.nan) for b in beds]
        x = np.arange(len(beds)) + (k - 1) * 0.27
        ax[2].bar(x, v, 0.25, color=c, label=f"{arm} h {h:g} mean")
        ax[2].plot(x, p, "k_", ms=7)
    ax[2].set_xticks(range(len(beds)), [b.replace("t1_", "T1 ").replace("_", " ")
                                         for b in beds], rotation=45, ha="right", fontsize=7)
    ax[2].set_ylabel("surface distance to truth (um); tick = p95")
    ax[2].set_title("(c) mesh surface distance per bed", fontsize=10)
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


# ---------------------------------------------------------------------- io
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else float(f"{v:.5g}")
    return v


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def _table(rows, names):
    return {n: np.array([r[k] for r in rows]) for k, n in enumerate(names)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", default="runs/t0/gt")
    ap.add_argument("--t1", default="runs/t1")
    ap.add_argument("--t1v", default="runs/t1v")
    ap.add_argument("--out", default="runs/r1")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--seeds-t0", type=int, default=6)
    ap.add_argument("--seeds-t1", type=int, default=3)
    ap.add_argument("--seeds-other", type=int, default=4)
    ap.add_argument("--spacings", default="4,2")
    ap.add_argument("--only", default="", help="comma-separated beds (default all)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--reanalyse", action="store_true",
                    help="redo pooling, head-to-head, tests, plot and gate from the face files "
                         "in --out and the summaries in --results (no meshing)")
    args = ap.parse_args()
    t_start = time.perf_counter()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results); res_dir.mkdir(parents=True, exist_ok=True)
    if args.reanalyse:
        return analyse(out, res_dir, args.n_boot, None)
    beds = load_beds(Path(args.t0), Path(args.t1), Path(args.t1v))
    if args.only:
        beds = {k: v for k, v in beds.items() if k in args.only.split(",")}
    tasks = []
    for h in [float(x) for x in args.spacings.split(",")]:
        arms = [("prod", R.prod_args())]
        if h < 4.0:
            arms.append(("prodh", R.prod_args(scale=h / 4.0)))
        for name, (kind, payload) in beds.items():
            ns = len(payload) if kind == "flow" else 1
            lags = tuple(range(1, min(ns, 4 if name in T0_FLOWS or name == "plane_slow"
                                      else 3)))
            nseed = (args.seeds_t0 if (name in T0_FLOWS or name == "plane_slow")
                     else args.seeds_t1 if name.startswith("t1_") else args.seeds_other)
            tasks.append((name, kind, payload, h, nseed, lags, args.n_boot, arms))
    def cost(t):
        st = t[2]
        L = (st[0].domain["hi"][0] if t[1] == "flow" and st[0].domain else 0.16)
        return (L / t[3]) ** 3 * (len(st) if t[1] == "flow" else 1) * t[4]
    tasks.sort(key=lambda t: -cost(t))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    summ_d, summ_c, surf, drows, crows, mrows = [], [], [], [], [], []
    with Pool(args.jobs) as pool:
        for sd, sc, sf, dr, cr, mr in pool.imap_unordered(task, tasks):
            summ_d += sd; summ_c += sc; surf += sf; drows += dr; crows += cr; mrows += mr
            b = (sd or sc)[0]
            print(f"{b['bed']:18s} h {b['h_um']:g} done at {time.perf_counter() - t_start:6.1f} s",
                  flush=True)
    dn = ("bed", "h_um", "estimator", "lag", "seed", "state", "i", "j", "area_um2",
          "d_true_um", "d_est_um")
    cn = ("bed", "h_um", "estimator", "seed", "state", "i", "j", "area_um2", "k_true_per_um",
          "k_est_per_um", "scale_um")
    mn = ("bed", "h_um", "mesh_arm", "seed", "state", "n_labels", "n_grains_first",
          "centroid_fallback", "n_grains", "n_face_triangles")
    # with --only, the (bed, h) runs made now replace theirs in the existing outputs
    done = {(t[0], float(t[3])) for t in tasks} if args.only else None
    files = (("disp_faces.csv.gz", dn, drows, (str, float, str, int, int, int, int, int)),
             ("curv_faces.csv.gz", cn, crows, (str, float, str, int, int, int, int)),
             ("mesh_states.csv.gz", mn, mrows, (str, float, str, int, int)))
    for fname, names, rows, typ in files:
        lines = [",".join(str(x) for x in r) for r in rows]
        if done is not None and (out / fname).exists():
            with gzip.open(out / fname, "rt") as fh:
                old = fh.read().splitlines()[1:]
            lines += [ln for ln in old
                      if (ln.split(",")[0], float(ln.split(",")[1])) not in done]
        lines.sort(key=lambda ln: tuple(f(x) for f, x in zip(typ, ln.split(","))))
        with gzip.open(out / fname, "wt") as fh:
            fh.write(",".join(names) + "\n")
            for ln in lines:
                fh.write(ln + "\n")
    for fname, rows, key in (
            ("r1_disp_summary.csv", summ_d, lambda r: (r["bed"], float(r["h_um"]),
                                                       int(float(r["lag"])), r["estimator"])),
            ("r1_curv_summary.csv", summ_c, lambda r: (r["bed"], float(r["h_um"]),
                                                       r["estimator"])),
            ("r1_surface.csv", surf, lambda r: (r["bed"], float(r["h_um"]), r["mesh_arm"]))):
        write_csv(res_dir / fname, _merge_rows(res_dir / fname, rows, done, key))
    analyse(out, res_dir, args.n_boot, time.perf_counter() - t_start)


def _merge_rows(path, rows, done, key):
    """`rows` (new runs) plus, when `done` is a set of (bed, h), the rows of `path` outside
    it, sorted by `key`. Old rows are read as text and written back unchanged (`_fmt` leaves
    strings alone)."""
    rows = list(rows)
    if done is not None and path.exists():
        rows += [r for r in csv.DictReader(open(path))
                 if (r["bed"], float(r["h_um"])) not in done]
    return sorted(rows, key=key)


def _read_faces(path):
    with gzip.open(path, "rt") as fh:
        rows = list(csv.reader(fh))
    head, body = rows[0], rows[1:]
    T = {}
    for k, n in enumerate(head):
        col = [r[k] for r in body]
        try:
            T[n] = np.array(col, float)
        except ValueError:
            T[n] = np.array(col)
    for n in ("lag", "seed", "state", "i", "j"):
        if n in T:
            T[n] = T[n].astype(int)
    return T


def _read_csv(path):
    out = []
    for r in csv.DictReader(open(path)):
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v) if v != "" else np.nan
            except ValueError:
                d[k] = v
        out.append(d)
    return out


def analyse(out, res_dir, n_boot, runtime_s):
    """Pooling, head-to-head, hypothesis tests, plot and gate from the written face files."""
    t_start = time.perf_counter()
    F, C = _read_faces(out / "disp_faces.csv.gz"), _read_faces(out / "curv_faces.csv.gz")
    summ_d = _read_csv(res_dir / "r1_disp_summary.csv")
    summ_c = _read_csv(res_dir / "r1_curv_summary.csv")
    surf = _read_csv(res_dir / "r1_surface.csv")
    dreg = disp_regimes(F, n_boot)
    creg = curv_regimes(C, n_boot)
    write_csv(res_dir / "r1_disp_regimes.csv", dreg)
    write_csv(res_dir / "r1_curv_regimes.csv", creg)
    h2h = head_to_head(F, C, n_boot)
    write_csv(res_dir / "r1_h2h.csv", h2h)
    M = (_read_faces(out / "mesh_states.csv.gz") if (out / "mesh_states.csv.gz").exists()
         else None)
    write_csv(res_dir / "r1_mesh_coverage.csv", mesh_coverage(C, M))
    hyp = hypothesis_tests(F, C, n_boot)
    plot(dreg, creg, summ_c, surf, res_dir / "r1_study.png")
    beds_d = sorted({r["bed"] for r in summ_d})
    beds_c = sorted({r["bed"] for r in summ_c})
    old = res_dir / "r1_gate.json"
    if runtime_s is None:
        prev = json.loads(old.read_text()) if old.exists() else {}
        under = prev.get("runtime_under_1_hour")
    else:
        under = (runtime_s + time.perf_counter() - t_start) < 3600
    gate = dict(
        mesher="xdm_mesh production arm D-N4 sizes, optimizers off (D-20261130-N57)",
        beds_displacement=beds_d, beds_curvature=beds_c,
        spacings_um=sorted({r["h_um"] for r in summ_c}),
        baseline_fixed_every_bed=dict(
            displacement=all(any(r["bed"] == b and r["estimator"] == H1_MESH for r in summ_d)
                             for b in beds_d),
            displacement_lag1_every_bed_and_h=all(
                any(r["bed"] == b and float(r["h_um"]) == h and int(float(r["lag"])) == 1
                    and r["estimator"] == H1_MESH for r in summ_d)
                for b in beds_d for h in {float(r["h_um"]) for r in summ_d if r["bed"] == b}),
            curvature=all(any(r["bed"] == b and r["estimator"] == H2_MESH for r in summ_c)
                          for b in beds_c),
            surface=all(any(r["bed"] == b for r in surf) for b in beds_c)),
        better_family_named=dict(
            displacement=len({(r["h_um"], r["regime"], r["bin_lo"]) for r in h2h
                              if r["quantity"] == "displacement" and r["kind"] == "best"}),
            curvature=len({(r["h_um"], r["regime"], r["bin_lo"]) for r in h2h
                           if r["quantity"] == "curvature" and r["kind"] == "best"})),
        hypotheses=hyp,
        runtime_under_1_hour=under)
    old.write_text(json.dumps(gate, indent=1, default=float) + "\n")
    print(json.dumps(gate, indent=1, default=float))
    print(f"analysis {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
