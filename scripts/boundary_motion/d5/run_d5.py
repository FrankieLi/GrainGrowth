"""D5 study: parametric band fit per face (python/ggm/motion/direct_d5.py) on the same beds,
placements, seeds and lags as D4 (scripts/boundary_motion/d4/run_d4.py, whose bed loaders and
random streams are imported, so every placement is D4's), compared with D4, D3 and D1 run on
the same measured volumes and scored on the faces every compared arm estimated (equal
coverage). PLAN.md, D5.

Beds (regenerate first, into this worktree's runs/):

    uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
        --results runs/t0/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
        --results runs/t1/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
        --only driven --jobs 1 --results runs/t1v/results
    uv run --group dev python -W ignore scripts/boundary_motion/d5/run_d5.py --out runs/d5 \
        --parts A        (then --parts B; --parts C --geoms sphere,cylinder,tricrystal;
                          --parts C --geoms G --d5-arms D5-r6,D5-r6-nomask for each
                          G in four_grains, voronoi, voronoi_driven; and
                          --parts none to write the results from runs/d5/part_*.json)

Parts:
  A. Curvature on D4's static analytic shapes (sphere 10-80 um, tilted cylinder 20-80 um,
     torus tube 16 and 32 um, inclined plane), h = 4 and 2 um, 4 placements.
  B. Displacement on D4's T0 flows (sphere_shrink, cylinder_shrink, plane_translate,
     plane_static, plane_slow), lags 1 and 2, 8 (h 4) and 4 (h 2) seeds.
  C. T1 geometries (sphere, cylinder, tricrystal, four_grains, voronoi, voronoi_driven):
     curvature on every state, displacement on consecutive pairs, 2 (h 4) and 1 (h 2)
     placements.
Arms: D5 at rho = 6 h (recommended, fixed from a pilot on a sphere of R = 30 um that is not a
scored bed) and rho = 4 h, centre spacing rho / 2, junction mask 3 h; D5 rho = 6 h without
the mask on T1; D4 ind corr 1.5 h (curvature), ind norm 1 h and ind corr 1.5 h
(displacement); D3 off at r = 2 h and 3 h; D1 l1local.

Per-face error bars of D5 are judged by z = (estimate - truth) / sigma. The calibration
factor is fixed out of sample: 1.4826 MAD(z) over every face at the other spacing.
Writes slim CSVs, d5_gate.json and d5_study.png to --results; wall times go to stdout only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/boundary_motion/d4"))

import run_d4 as R4  # noqa: E402

from ggm.motion import direct_d1 as d1  # noqa: E402
from ggm.motion import direct_d3 as d3  # noqa: E402
from ggm.motion import direct_d4 as d4  # noqa: E402
from ggm.motion import direct_d5 as d5  # noqa: E402
from ggm.motion.analytic import shape_from_spec  # noqa: E402
from ggm.motion.evaluate import EstimatorOutput, evaluate  # noqa: E402
from ggm.motion.vexp import VirtualExperiment  # noqa: E402

UM = 1e-3
SPACINGS = (4.0, 2.0)
D5_ARMS = {"D5-r6": d5.D5Params(rho_over_h=6.0), "D5-r4": d5.D5Params(rho_over_h=4.0),
           "D5-r6-nomask": d5.D5Params(rho_over_h=6.0, jmask_over_h=0.0)}
REC = "D5-r6"
NETWORK = R4.NETWORK
Q68, Q95 = 1.0, 1.959964


# ====================================================================== helpers
def d5_valid(rho_over_h, R_um, h_um):
    """Height model over the disc needs rho <= R / 2 (edge slope <= 0.58)."""
    return bool(R_um == 0 or rho_over_h * h_um <= R_um / 2)


def face_rows(part, bed, h, arm, quantity, run, truth, fv: d5.FaceValues, valid=True):
    """Per-face rows (est, truth, sigmas) for the calibration study."""
    idx = truth.faces.index()
    out = []
    tv = truth.faces.curvature if quantity == "curvature" else truth.faces.displacement
    sc = UM if quantity == "curvature" else 1 / UM
    for k, (i, j) in enumerate(fv.pair.tolist()):
        if (i, j) not in idx or not np.isfinite(fv.value[k]):
            continue
        t = tv[idx[(i, j)]]
        if not np.isfinite(t):
            continue
        out.append(dict(part=part, bed=bed, h_um=h, arm=arm, quantity=quantity, run=run,
                        i=i, j=j, truth=float(t * sc), est=float(fv.value[k] * sc),
                        sigma_fit=float(fv.sigma_fit[k] * sc),
                        sigma_cov=float(fv.sigma_cov[k] * sc),
                        sigma_scatter=float(fv.sigma_scatter[k] * sc),
                        coverage=float(fv.coverage[k]), n_kept=int(fv.n_kept[k]),
                        n_patches=int(fv.n_patches[k]), valid=valid))
    return out


def out_of(name, fv, quantity):
    kw = {"face_curvature" if quantity == "curvature" else "face_displacement": fv.value}
    return EstimatorOutput(name=name, face_pair=fv.pair, **kw)


def restrict(est: EstimatorOutput, keep: set) -> EstimatorOutput:
    pr = np.asarray(est.face_pair, int).reshape(-1, 2)
    sel = np.array([tuple(sorted(p)) in keep for p in pr.tolist()], bool)
    kw = {}
    for f in ("face_curvature", "face_displacement"):
        v = getattr(est, f)
        if v is not None:
            kw[f] = np.asarray(v)[sel]
    return EstimatorOutput(name=est.name, face_pair=pr[sel], **kw)


def finite_pairs(est, truth, quantity):
    v = est.face_curvature if quantity == "curvature" else est.face_displacement
    idx = truth.faces.index()
    return {tuple(sorted(p)) for p, x in zip(np.asarray(est.face_pair, int).tolist(),
                                             np.asarray(v)) if np.isfinite(x)
            and tuple(sorted(p)) in idx}


def score(runs_by_arm, quantity, n_boot, common_arms):
    """Each arm on its own coverage and on the faces every arm in `common_arms` estimated."""
    key = "face_curvature" if quantity == "curvature" else "face_displacement"
    u = "per_um" if quantity == "curvature" else "um"
    sc = 1.0
    out = {}
    nrun = len(next(iter(runs_by_arm.values())))
    commons = []
    for r in range(nrun):
        truth = runs_by_arm[common_arms[0]][r][0]
        s = None
        for a in common_arms:
            fp = finite_pairs(runs_by_arm[a][r][1], truth, quantity)
            s = fp if s is None else s & fp
        commons.append(s)
    for a, rr in runs_by_arm.items():
        res, _ = evaluate(rr, n_boot=n_boot, seed=0)
        fb = res[key]
        own_cov = sum(len(finite_pairs(e, t, quantity)) for t, e in rr) / max(
            sum(len(t.faces.pair) for t, _ in rr), 1)
        rc = [(t, restrict(e, commons[k])) for k, (t, e) in enumerate(rr)]
        resc, _ = evaluate(rc, n_boot=n_boot, seed=0)
        fc = resc[key]
        ntc = sum(len(c) for c in commons)
        row = dict(coverage=own_cov, rms=fb[f"rms_{u}"] * sc if fb else np.nan,
                   bias=fb[f"bias_{u}"] * sc if fb else np.nan,
                   rel_rms=fb["rel_rms"] if fb else np.nan,
                   common_faces=ntc,
                   common_rms=fc[f"rms_{u}"] if fc else np.nan,
                   common_rms_lo=fc["ci95"][f"rms_{u}"][0] if fc else np.nan,
                   common_rms_hi=fc["ci95"][f"rms_{u}"][1] if fc else np.nan,
                   common_bias=fc[f"bias_{u}"] if fc else np.nan,
                   common_rel_rms=fc["rel_rms"] if fc else np.nan)
        out[a] = row
    return out


def d3_off(vol, radii=(2.0, 3.0, 4.0, 6.0)):
    pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, list(radii))
    k = pc.kappa("off")
    pairs, mean, _, _ = d3.face_means(pc, k)
    out = {}
    for r in (2.0, 3.0):
        col = int(np.flatnonzero(np.isclose(pc.radii_vox, r))[0])
        out[f"D3-off-r{r:g}h"] = EstimatorOutput(name=f"D3-off-r{r:g}h", face_pair=pairs,
                                                 face_curvature=mean[:, col])
    return out


def d5_series(vols, curv_states, pairs, arms, timer):
    """FaceFits per state and arm; curvature FaceValues per state, displacement per pair."""
    need = sorted(set(curv_states) | {k for p in pairs for k in p})
    ff, curv, disp, cost = {}, {}, {}, {}
    for a in arms:
        prm = D5_ARMS[a]
        t = time.perf_counter()
        nit = npat = nkept = 0
        for k in need if pairs else curv_states:
            if pairs and k not in {p[0] for p in pairs} and k not in curv_states:
                continue
            ff[(a, k)] = d5.fit_volume(vols[k], prm)
            nit += ff[(a, k)].n_fit_iter
            npat += len(ff[(a, k)].patches)
            nkept += sum(p.kept for p in ff[(a, k)].patches)
        for k in curv_states:
            curv[(a, k)] = d5.face_curvature(ff[(a, k)])
        for (p0, p1) in pairs:
            disp[(a, (p0, p1))], c = d5.face_displacement(ff[(a, p0)], vols[p1])
            nit += c["n_fit_iter"]
        timer[a] = timer.get(a, 0.0) + time.perf_counter() - t
        cost[a] = (npat, nkept, nit)
    return curv, disp, cost


# ====================================================================== A: analytic
def task_analytic(args):
    case_i, h_um, placements, n_boot = args
    bed, scale, mk, boxf = R4.analytic_cases()[case_i]
    rng = np.random.default_rng(100 + 7 * case_i + int(h_um))          # D4's stream
    h = h_um * UM
    box = np.asarray(boxf(h_um), float) * UM
    dom = {"lo": [0.0, 0.0, 0.0], "hi": box.tolist()}
    arms = ["D5-r6", "D5-r4"]
    runs = {a: [] for a in arms + ["D4-ind-corr-1.5h", "D3-off-r2h", "D3-off-r3h"]}
    faces, timer, costs = [], {}, {a: [0, 0, 0] for a in arms}
    for p in range(placements):
        c = box / 2 + rng.uniform(0, h, 3)
        spec = mk(c)
        st = (R4.shape_state_static(spec, dom) if bed not in ("cylinder_tilt", "torus")
              else R4.minimal_state(f"p{p}", spec, dom))
        vol = VirtualExperiment.covering(dom["lo"], dom["hi"], h).run(st)
        curv, _, cost = d5_series([vol], [0], [], arms, timer)
        for a in arms:
            fv = curv[(a, 0)]
            runs[a].append((st, out_of(a, fv, "curvature")))
            faces += face_rows("A", f"{bed}{scale}", h_um, a, "curvature", p, st, fv,
                               d5_valid(D5_ARMS[a].rho_over_h, scale, h_um))
            costs[a] = [x + y for x, y in zip(costs[a], cost[a])]
        t = time.perf_counter()
        runs["D4-ind-corr-1.5h"].append((st, d4.estimate_curvature(vol, 1.5, arm="ind")))
        timer["D4"] = timer.get("D4", 0) + time.perf_counter() - t
        t = time.perf_counter()
        for k, e in d3_off(vol).items():
            runs[k].append((st, e))
        timer["D3"] = timer.get("D3", 0) + time.perf_counter() - t
    sc = score(runs, "curvature", n_boot, list(runs))
    rows = []
    for a, r in sc.items():
        valid = True
        if a.startswith("D5"):
            valid = d5_valid(D5_ARMS[a].rho_over_h, scale, h_um)
        elif a.startswith("D3"):
            valid = bool(scale == 0 or 2 * float(a[-2]) * h_um <= scale)
        elif a.startswith("D4"):
            valid = bool(scale == 0 or scale / h_um >= 5)
        rows.append(dict(bed=bed, scale_um=scale, h_um=h_um,
                         R_over_h=scale / h_um if scale else np.nan, arm=a, valid=valid,
                         n_place=placements,
                         k_true_per_um=float(runs[a][0][0].faces.curvature[0] * UM), **r))
    print(f"  A {bed} {scale} h={h_um} " + " ".join(f"{k}={v:.1f}s" for k, v in timer.items()),
          flush=True)
    return dict(A=rows, faces=faces, cost=[dict(part="A", bed=f"{bed}{scale}", h_um=h_um,
                                                arm=a, n_patches=c[0], n_kept=c[1],
                                                n_newton=c[2]) for a, c in costs.items()])


# ====================================================================== B: T0 flows
def task_flow(args):
    bed, states, h_um, n_seed, lags, n_boot = args
    h = h_um * UM
    d = states[0].domain or R4.t0.DOMAIN
    lo, hi = d["lo"], d["hi"]
    rng = np.random.default_rng(2000 + int(h_um * 10) + 31 * R4.T0_FLOWS.index(bed))  # D4's
    pairs = [(k, k + L) for L in lags for k in range(len(states) - L)]
    arms = ["D5-r6", "D5-r4"]
    others = ["D4-ind-norm-1h", "D4-ind-corr-1.5h", "D1-l1local"]
    runs = {L: {a: [] for a in arms + others} for L in lags}
    faces, timer, costs = [], {}, {a: [0, 0, 0] for a in arms}
    for sd_ in range(n_seed):
        shift = tuple(rng.uniform(0, h, 3))
        vols = [VirtualExperiment.covering(lo, hi, h, rigid_shift=shift).run(st)
                for st in states]
        _, disp, cost = d5_series(vols, [], pairs, arms, timer)
        for a in arms:
            costs[a] = [x + y for x, y in zip(costs[a], cost[a])]
        t = time.perf_counter()
        g1 = {k: d4.grain_fields(v.labels, v.spacing, v.origin, 1.0, "ind")
              for k, v in enumerate(vols)}
        g15 = {k: d4.grain_fields(v.labels, v.spacing, v.origin, 1.5, "ind")
               for k, v in enumerate(vols)}
        timer["D4"] = timer.get("D4", 0) + time.perf_counter() - t
        for (a_, b_) in pairs:
            L = b_ - a_
            truth = R4.lag_truth(states, a_, b_)
            run_id = f"{sd_}:{a_}-{b_}"
            for a in arms:
                fv = disp[(a, (a_, b_))]
                runs[L][a].append((truth, out_of(a, fv, "displacement")))
                faces += face_rows("B", bed, h_um, a, "displacement", run_id, truth, fv)
            t = time.perf_counter()
            runs[L]["D4-ind-norm-1h"].append((truth, d4.estimate_displacement(
                vols[a_], vols[b_], 1.0, arm="ind", variant="norm", g0=g1[a_], g1=g1[b_])))
            runs[L]["D4-ind-corr-1.5h"].append((truth, d4.estimate_displacement(
                vols[a_], vols[b_], 1.5, arm="ind", variant="corr", g0=g15[a_], g1=g15[b_])))
            timer["D4"] = timer.get("D4", 0) + time.perf_counter() - t
            t = time.perf_counter()
            runs[L]["D1-l1local"].append(
                (truth, d1.d1_direct(vols[a_], vols[b_], arms=("l1local",))["l1local"]))
            timer["D1"] = timer.get("D1", 0) + time.perf_counter() - t
    rows = []
    for L in lags:
        sc = score(runs[L], "displacement", n_boot, list(runs[L]))
        dtr = np.array([t.faces.displacement[0] for t, _ in runs[L][arms[0]]]) / UM
        for a, r in sc.items():
            rows.append(dict(bed=bed, h_um=h_um, lag=L, arm=a, n_seeds=n_seed,
                             n_runs=len(runs[L][a]),
                             abs_d_over_h=float(np.mean(np.abs(dtr)) / h_um), **r))
    print(f"  B {bed} h={h_um} " + " ".join(f"{k}={v:.1f}s" for k, v in timer.items()),
          flush=True)
    return dict(B=rows, faces=faces, cost=[dict(part="B", bed=bed, h_um=h_um, arm=a,
                                                n_patches=c[0], n_kept=c[1], n_newton=c[2])
                                           for a, c in costs.items()])


# ====================================================================== C: T1
def task_t1(args):
    g, states, h_um, placements, n_boot, d5_arms = args
    h = h_um * UM
    lo, hi = np.asarray(states[0].domain["lo"]), np.asarray(states[0].domain["hi"])
    rng = np.random.default_rng(3000 + int(h_um * 10) + 17 * R4.T1_GEOMS.index(g))  # D4's
    K = len(states)
    pairs = [(k, k + 1) for k in range(K - 1)]
    arms = list(d5_arms)
    kr = {a: [] for a in arms + ["D4-ind-corr-1.5h", "D3-off-r2h", "D3-off-r3h"]}
    dr = {a: [] for a in arms + ["D4-ind-norm-1h", "D1-l1local"]}
    faces, timer, costs = [], {}, {a: [0, 0, 0] for a in arms}
    for p in range(placements):
        ve = VirtualExperiment.covering(lo, hi, h)
        ve.origin = tuple(np.asarray(ve.origin) + rng.uniform(-0.5, 0.5, 3) * h)
        vols = [ve.run(st) for st in states]
        curv, disp, cost = d5_series(vols, list(range(K)), pairs, arms, timer)
        for a in arms:
            costs[a] = [x + y for x, y in zip(costs[a], cost[a])]
            for k in range(K):
                kr[a].append((states[k], out_of(a, curv[(a, k)], "curvature")))
                faces += face_rows("C", g, h_um, a, "curvature", f"{p}:{k}", states[k],
                                   curv[(a, k)])
            for (a_, b_) in pairs:
                fv = disp[(a, (a_, b_))]
                dr[a].append((states[b_], out_of(a, fv, "displacement")))
                faces += face_rows("C", g, h_um, a, "displacement", f"{p}:{a_}-{b_}",
                                   states[b_], fv)
        t = time.perf_counter()
        gfs = [d4.grain_fields(v.labels, v.spacing, v.origin, 1.0, "ind") for v in vols]
        for k in range(K):
            kr["D4-ind-corr-1.5h"].append((states[k], d4.estimate_curvature(vols[k], 1.5,
                                                                            arm="ind")))
        for (a_, b_) in pairs:
            dr["D4-ind-norm-1h"].append((states[b_], d4.estimate_displacement(
                vols[a_], vols[b_], 1.0, arm="ind", variant="norm", g0=gfs[a_], g1=gfs[b_])))
        timer["D4"] = timer.get("D4", 0) + time.perf_counter() - t
        t = time.perf_counter()
        for k in range(K):
            for name, e in d3_off(vols[k]).items():
                kr[name].append((states[k], e))
        timer["D3"] = timer.get("D3", 0) + time.perf_counter() - t
        t = time.perf_counter()
        for (a_, b_) in pairs:
            dr["D1-l1local"].append(
                (states[b_], d1.d1_direct(vols[a_], vols[b_], arms=("l1local",))["l1local"]))
        timer["D1"] = timer.get("D1", 0) + time.perf_counter() - t
    rows = []
    for quantity, R in (("curvature", kr), ("displacement", dr)):
        common = [a for a in R if a != "D5-r6-nomask"]
        sc = score(R, quantity, n_boot, common)
        tv = np.concatenate([(st.faces.curvature * UM if quantity == "curvature"
                              else st.faces.displacement / UM) for st, _ in R[arms[0]]])
        tv = tv[np.isfinite(tv)]
        for a, r in sc.items():
            rows.append(dict(geometry=g, h_um=h_um, quantity=quantity, arm=a,
                             n_placements=placements, n_runs=len(R[a]),
                             truth_rms=float(np.sqrt(np.mean(tv ** 2))), **r))
    print(f"  C {g} h={h_um} " + " ".join(f"{k}={v:.1f}s" for k, v in timer.items()),
          flush=True)
    return dict(C=rows, faces=faces, cost=[dict(part="C", bed=g, h_um=h_um, arm=a,
                                                n_patches=c[0], n_kept=c[1], n_newton=c[2])
                                           for a, c in costs.items()])


# ====================================================================== calibration
def group_of(r):
    if r["part"] == "A":
        return "analytic"
    if r["part"] == "B":
        return "T0 flows"
    return "T1 network" if r["bed"] in NETWORK else "T1 isolated"


def zstats(z):
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if not len(z):
        return dict(n=0)
    return dict(n=int(len(z)), cov68=float(np.mean(np.abs(z) <= Q68)),
                cov95=float(np.mean(np.abs(z) <= Q95)), z_sd=float(np.std(z)),
                z_mad=float(1.4826 * np.median(np.abs(z - np.median(z)))),
                z_mean=float(np.mean(z)))


def calibration(F):
    """Coverage and z spread per arm, quantity, error-bar variant, group and spacing; raw and
    with the out-of-sample factor (1.4826 MAD of z at the other spacing)."""
    out, lam = [], {}
    variants = {"fit+cov": lambda r: np.hypot(r["sigma_fit"], r["sigma_cov"]),
                "scatter": lambda r: r["sigma_scatter"]}
    for arm in sorted({r["arm"] for r in F}):
        for q in ("curvature", "displacement"):
            rows = [r for r in F if r["arm"] == arm and r["quantity"] == q and r["valid"]]
            if not rows:
                continue
            for vn, sf in variants.items():
                z = {h: [(r["est"] - r["truth"]) / sf(r) for r in rows if r["h_um"] == h]
                     for h in SPACINGS}
                for h in SPACINGS:
                    other = [x for x in z[[s for s in SPACINGS if s != h][0]] if np.isfinite(x)]
                    lam[(arm, q, vn, h)] = (float(1.4826 * np.median(np.abs(other)))
                                            if other else np.nan)
                groups = sorted({group_of(r) for r in rows}) + ["all"]
                for grp in groups:
                    for h in list(SPACINGS) + ["both"]:
                        sel = [r for r in rows if (grp == "all" or group_of(r) == grp)
                               and (h == "both" or r["h_um"] == h)]
                        if not sel:
                            continue
                        zr = np.array([(r["est"] - r["truth"]) / sf(r) for r in sel])
                        lm = np.array([lam[(arm, q, vn, r["h_um"])] for r in sel])
                        base = dict(arm=arm, quantity=q, sigma=vn, group=grp, h_um=h)
                        out.append(dict(base, scaling="raw", factor=1.0, **zstats(zr)))
                        fac = float(np.unique(lm)[0]) if len(np.unique(lm)) == 1 else np.nan
                        out.append(dict(base, scaling="out-of-sample", factor=fac,
                                        **zstats(zr / lm)))
    return out, lam


# ====================================================================== plot
def plot(A, Bf, T, cal, F, lam, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    col = {"D5-r6": "tab:red", "D5-r4": "tab:orange", "D5-r6-nomask": "tab:pink",
           "D4-ind-corr-1.5h": "tab:blue", "D4-ind-norm-1h": "tab:cyan",
           "D3-off-r2h": "tab:green", "D3-off-r3h": "tab:olive", "D1-l1local": "tab:gray"}
    # (a) analytic curvature: common relative RMS against R/h
    a = ax[0, 0]
    for arm in ("D5-r6", "D5-r4", "D4-ind-corr-1.5h", "D3-off-r2h", "D3-off-r3h"):
        for bed, mk in (("sphere", "o"), ("cylinder_tilt", "s"), ("torus", "^")):
            q = sorted([r for r in A if r["arm"] == arm and r["bed"] == bed],
                       key=lambda r: r["R_over_h"])
            if not q:
                continue
            x = [r["R_over_h"] for r in q]
            y = [r["common_rel_rms"] for r in q]
            a.plot(x, y, mk, color=col[arm], ms=5, alpha=0.8,
                   mfc=[col[arm] if r["valid"] else "none" for r in q][0],
                   label=arm if bed == "sphere" else None)
            for xx, yy, r in zip(x, y, q):
                if not r["valid"]:
                    a.plot(xx, yy, mk, color=col[arm], mfc="none", ms=8)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("R / h")
    a.set_ylabel("face kappa relative RMS (equal coverage)")
    a.set_title("(a) analytic curvature; o sphere, s tilted cyl., ^ torus")
    a.legend(fontsize=7)
    # (b) displacement RMS per bed, lag 1
    a = ax[0, 1]
    beds = [("B", b) for b in R4.T0_FLOWS] + [("C", g) for g in R4.T1_GEOMS]
    arms = ("D5-r6", "D5-r4", "D4-ind-norm-1h", "D1-l1local")
    for hi, h in enumerate(SPACINGS):
        for k, arm in enumerate(arms):
            ys = []
            for part, b in beds:
                if part == "B":
                    r = [x for x in Bf if x["bed"] == b and x["h_um"] == h and x["lag"] == 1
                         and x["arm"] == arm]
                else:
                    r = [x for x in T if x["geometry"] == b and x["h_um"] == h
                         and x["quantity"] == "displacement" and x["arm"] == arm]
                ys.append(r[0]["common_rms"] if r else np.nan)
            xs = np.arange(len(beds)) + (k - 1.5) * 0.18
            a.plot(xs, ys, "o" if h == 4.0 else "x", color=col[arm],
                   label=f"{arm} h={h:g}" if True else None, ms=5)
    a.set_xticks(range(len(beds)))
    a.set_xticklabels([b for _, b in beds], rotation=60, fontsize=7)
    a.set_yscale("log")
    a.set_ylabel("face displacement RMS, um (equal coverage)")
    a.set_title("(b) displacement, lag 1 (o h 4, x h 2)")
    a.legend(fontsize=6, ncol=2)
    # (c) T1 curvature RMS per geometry
    a = ax[0, 2]
    arms = ("D5-r6", "D5-r4", "D4-ind-corr-1.5h", "D3-off-r3h")
    for k, arm in enumerate(arms):
        for h in SPACINGS:
            ys = []
            for g in R4.T1_GEOMS:
                r = [x for x in T if x["geometry"] == g and x["h_um"] == h
                     and x["quantity"] == "curvature" and x["arm"] == arm]
                ys.append(r[0]["common_rms"] if r else np.nan)
            a.plot(np.arange(len(R4.T1_GEOMS)) + (k - 1.5) * 0.18, ys,
                   "o" if h == 4.0 else "x", color=col[arm], label=f"{arm} h={h:g}")
    a.set_xticks(range(len(R4.T1_GEOMS)))
    a.set_xticklabels(R4.T1_GEOMS, rotation=30, fontsize=7)
    a.set_yscale("log")
    a.set_ylabel("face kappa RMS, 1/um (equal coverage)")
    a.set_title("(c) T1 curvature (o h 4, x h 2)")
    a.legend(fontsize=6, ncol=2)
    # (d), (e) z histograms for the recommended arm
    for a, q in ((ax[1, 0], "curvature"), (ax[1, 1], "displacement")):
        rows = [r for r in F if r["arm"] == REC and r["quantity"] == q and r["valid"]]
        z = np.array([(r["est"] - r["truth"]) / np.hypot(r["sigma_fit"], r["sigma_cov"])
                      for r in rows])
        lm = np.array([lam[(REC, q, "fit+cov", r["h_um"])] for r in rows])
        bins = np.linspace(-5, 5, 41)
        a.hist(np.clip(z, -5, 5), bins, density=True, histtype="step", color="k",
               label="raw")
        a.hist(np.clip(z / lm, -5, 5), bins, density=True, histtype="step", color="tab:red",
               label="out-of-sample factor")
        x = np.linspace(-5, 5, 200)
        a.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), ":", color="tab:blue",
               label="N(0, 1)")
        a.set_xlabel("z = (estimate - truth) / sigma (clipped at 5)")
        a.set_title(f"({'d' if q == 'curvature' else 'e'}) {REC} {q} z, all beds")
        a.legend(fontsize=7)
    # (f) coverage of nominal intervals by group
    a = ax[1, 2]
    groups = ["analytic", "T0 flows", "T1 isolated", "T1 network", "all"]
    for qi, (q, mk) in enumerate((("curvature", "o"), ("displacement", "s"))):
        for sc, c in (("raw", "k"), ("out-of-sample", "tab:red")):
            for nom, key, off in ((0.683, "cov68", -0.1), (0.95, "cov95", 0.1)):
                ys = []
                for grp in groups:
                    r = [x for x in cal if x["arm"] == REC and x["quantity"] == q
                         and x["sigma"] == "fit+cov" and x["group"] == grp
                         and x["h_um"] == "both" and x["scaling"] == sc]
                    ys.append(r[0][key] if r and r[0]["n"] else np.nan)
                a.plot(np.arange(len(groups)) + off + 0.03 * qi, ys, mk, color=c,
                       mfc=c if nom == 0.95 else "none",
                       label=f"{q} {sc}" if nom == 0.95 else None)
    for nom in (0.683, 0.95):
        a.axhspan(nom - 0.05, nom + 0.05, color="tab:green", alpha=0.15)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels(groups, fontsize=8)
    a.set_ylabel("fraction of faces inside the interval")
    a.set_title(f"(f) {REC}: coverage of 68% (open) and 95% (filled); band +-5 points")
    a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


# ====================================================================== main
def _run(t):
    part, a = t
    return dict(A=task_analytic, B=task_flow, C=task_t1)[part](a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/d5")
    ap.add_argument("--t0", default="runs/t0/gt")
    ap.add_argument("--t1", default="runs/t1")
    ap.add_argument("--t1v", default="runs/t1v")
    ap.add_argument("--placements", type=int, default=4)
    ap.add_argument("--flow-seeds", default="8,4", help="seeds at h = 4, 2 um")
    ap.add_argument("--t1-placements", default="2,1", help="placements at h = 4, 2 um")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--parts", default="A,B,C", help="A,B,C or none (analysis only)")
    ap.add_argument("--d5-arms", default=",".join(D5_ARMS),
                    help="D5 arms for part C (the network runs used D5-r6,D5-r6-nomask)")
    ap.add_argument("--geoms", default=",".join(R4.T1_GEOMS),
                    help="T1 geometries for part C (split C into runs under 15 minutes)")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(",")) - {"none"}
    fs = dict(zip(SPACINGS, map(int, args.flow_seeds.split(","))))
    tp = dict(zip(SPACINGS, map(int, args.t1_placements.split(","))))
    tasks = []
    if "C" in parts:
        for g in args.geoms.split(","):
            st = R4.load_t1(args.t1, args.t1v, g)
            for h in SPACINGS:
                tasks.append(("C", (g, st, h, tp[h], args.n_boot, args.d5_arms.split(","))))
    if "B" in parts:
        beds = R4.load_t0(args.t0)
        for b in R4.T0_FLOWS:
            for h in SPACINGS:
                tasks.append(("B", (b, beds[b], h, fs[h], (1, 2), args.n_boot)))
    if "A" in parts:
        for i in range(len(R4.analytic_cases())):
            for h in SPACINGS:
                tasks.append(("A", (i, h, args.placements, args.n_boot)))
    t_start = time.time()
    if tasks:
        with Pool(args.jobs) as pool:
            got = pool.map(_run, tasks, chunksize=1)
        for part in sorted(parts):
            mine = [g for (p, _), g in zip(tasks, got) if p == part]
            blob = dict(rows=[r for g in mine for r in g[part]],
                        faces=[r for g in mine for r in g["faces"]],
                        cost=[r for g in mine for r in g["cost"]])
            tag = part if part != "C" else "C_" + args.geoms.replace(",", "+")
            (out / f"part_{tag}.json").write_text(json.dumps(blob, default=float))
        print(f"compute {time.time() - t_start:.0f} s", flush=True)
    P = {f.stem[5:]: json.loads(f.read_text()) for f in sorted(out.glob("part_*.json"))}
    A = P.get("A", {}).get("rows", [])
    Bf = P.get("B", {}).get("rows", [])
    T = [r for g in R4.T1_GEOMS for k, v in P.items() if k.startswith("C")
         for r in v["rows"] if r["geometry"] == g]
    F = [r for k in sorted(P) for r in P[k]["faces"]]
    cost = [r for k in sorted(P) for r in P[k]["cost"]]
    cal, lam = calibration(F)
    R4.write_csv(res / "d5_analytic.csv", A)
    R4.write_csv(res / "d5_flows.csv", Bf)
    R4.write_csv(res / "d5_t1.csv", T)
    R4.write_csv(res / "d5_calibration.csv", cal)
    cagg = {}
    for r in cost:
        k = (r["part"], r["h_um"], r["arm"])
        c = cagg.setdefault(k, dict(part=r["part"], h_um=r["h_um"], arm=r["arm"], n_patches=0,
                                    n_kept=0, n_newton=0))
        for f in ("n_patches", "n_kept", "n_newton"):
            c[f] += r[f]
    R4.write_csv(res / "d5_cost.csv", sorted(cagg.values(), key=lambda r: (r["part"],
                                                                          -r["h_um"],
                                                                          r["arm"])))
    if A and Bf and T:
        plot(A, Bf, T, cal, F, lam, res / "d5_study.png")

    def pick(q, grp="all", sc="raw", h="both", sig="fit+cov"):
        r = [x for x in cal if x["arm"] == REC and x["quantity"] == q and x["group"] == grp
             and x["h_um"] == h and x["scaling"] == sc and x["sigma"] == sig]
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r[0].items()
                if k in ("n", "cov68", "cov95", "z_sd", "z_mad", "factor")} if r else None

    gate = dict(
        step="D5", spacings_um=list(SPACINGS),
        arms={a: dict(rho_over_h=p.rho_over_h, spacing_over_rho=p.spacing_over_rho,
                      band_over_h=p.band_over_h, jmask_over_h=p.jmask_over_h, model=p.model,
                      method=p.method) for a, p in D5_ARMS.items()},
        recommended=REC, placements=args.placements, flow_seeds=fs, t1_placements=tp,
        n_boot=args.n_boot,
        rows=dict(analytic=len(A), flows=len(Bf), t1=len(T), faces=len(F),
                  calibration=len(cal)),
        calibration_out_of_sample_factor={f"{q} h={h:g}": round(lam.get((REC, q, "fit+cov", h),
                                                                         np.nan), 4)
                                          for q in ("curvature", "displacement")
                                          for h in SPACINGS},
        calibration={q: dict(raw=pick(q), out_of_sample=pick(q, sc="out-of-sample"))
                     for q in ("curvature", "displacement")})
    (res / "d5_gate.json").write_text(json.dumps(gate, indent=1, default=str) + "\n")
    print(f"total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
