"""D4 error study: Eulerian level-set curvature and displacement (python/ggm/motion/direct_d4.py)
over the T0 shapes and flows and the T1 geometries at h = 4 and 2 um, sweeping the smoothing
scale sigma (PLAN.md, D4).

Beds (regenerate first, into this worktree's runs/):

    uv run --group dev python -W ignore scripts/boundary_motion/t0/run_bed.py --out runs/t0 \
        --results runs/t0/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1/run_t1.py --out runs/t1 \
        --results runs/t1/results
    uv run --group dev python -W ignore scripts/boundary_motion/t1v/run_t1v.py --out runs/t1v \
        --only driven --jobs 1 --results runs/t1v/results
    uv run --group dev python -W ignore scripts/boundary_motion/d4/run_d4.py --out runs/d4

Parts:
  A. Curvature on static analytic shapes: sphere R = 10, 20, 40, 80 um, tilted cylinder
     R = 20, 40, 80 um, torus tube 16 and 32 um, inclined plane; h = 4 and 2 um, random
     sub-voxel placements; sigma/h = 1, 1.5, 2, 3, 4; arms ind and sd; kappa raw and
     corrected (smoothing shift undone). Evaluator against the stored face kappa and a
     "matched" truth (same weights, exact local kappa at the projected voxel centres).
  B. Displacement on the T0 flows (sphere_shrink, cylinder_shrink, plane_translate,
     plane_static, and plane_slow at 1 um per interval as in D1), lags 1 and 2, random rigid
     sub-voxel shifts; sigma/h = 1, 1.5, 2, 3; variants raw, norm (the plan's
     -(dphi/dt)/|grad phi|) and corr (smoothing shift removed).
  C. T1 geometries (sphere, cylinder, tricrystal, four_grains, voronoi; voronoi_driven from
     T1v), every state for curvature and every consecutive pair for displacement, random grid
     origins; junction behaviour: per-voxel error against the nearest truth triangle of the
     same face, binned by the distance to the nearest third grain, and face means with and
     without the junction mask.
Writes slim CSVs, d4_gate.json and d4_study.png to --results (default the committed
docs/boundary_motion/results); wall time goes to stdout only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from ggm.motion import direct_d4 as d4  # noqa: E402
from ggm.motion import t0  # noqa: E402
from ggm.motion.analytic import shape_from_spec  # noqa: E402
from ggm.motion.evaluate import EstimatorOutput, evaluate  # noqa: E402
from ggm.motion.groundtruth import FaceTable, GroundTruthState, load_state  # noqa: E402
from ggm.motion.vexp import VirtualExperiment  # noqa: E402

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
SPACINGS = (4.0, 2.0)
SIG_A = (1.0, 1.5, 2.0, 3.0, 4.0)
SIG_B = (1.0, 1.5, 2.0, 3.0)
ARMS = d4.ARMS
KVARS = ("raw", "corr")
DVARS = ("raw", "norm", "corr")
B = 1.5
EDT_CLIP = 64.0
T0_FLOWS = ("sphere_shrink", "cylinder_shrink", "plane_translate", "plane_static", "plane_slow")
T1_GEOMS = ("sphere", "cylinder", "tricrystal", "four_grains", "voronoi", "voronoi_driven")
NETWORK = ("tricrystal", "four_grains", "voronoi", "voronoi_driven")
JBINS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, np.inf)        # dist to third grain / sigma (voxels)


# ====================================================================== shared
def edt_cache(labels):
    """Raw signed distance per grain, float16, clipped (distances beyond the smoothing
    support never enter)."""
    g = np.unique(labels)
    g = g[g > 0]
    E = np.empty((len(g),) + labels.shape, np.float16)
    for k, gg in enumerate(g):
        E[k] = np.clip(d4.signed_edt(labels == gg), -EDT_CLIP, EDT_CLIP)
    return g, E


def series(vols, caches, sigma, arm, curv_states, pairs):
    """Curvature BandPoints per state in `curv_states` and BandDisplacement per pair, with one
    derivative pass per state (union of the voxels every use needs)."""
    need = sorted(set(curv_states) | {k for p in pairs for k in p})
    meta, pf = {}, {}
    for k in need:
        g, E = caches[k]
        gf = d4.grain_fields(vols[k].labels, vols[k].spacing, vols[k].origin, sigma, arm,
                             edt=E, grains=g)
        pf[k] = d4.pair_field(gf)
        gf.f, gf.src = None, None
        meta[k] = gf
    dband = {p: d4.displacement_band(meta[p[0]], pf[p[0]], meta[p[1]], pf[p[1]], B)
             for p in pairs}
    cband = {k: d4.curvature_band(pf[k], B) for k in curv_states}
    der = {}
    for k in need:
        idx = [cband[k]] if k in cband else []
        idx += [v for p, v in dband.items() if k in p]
        U = np.unique(np.concatenate(idx)) if idx else np.zeros(0, np.int64)
        g, E = caches[k]
        gf = d4.grain_fields(vols[k].labels, vols[k].spacing, vols[k].origin, sigma, arm,
                             edt=E, grains=g)
        gv, H = d4.local_derivatives(gf, pf[k], U)
        der[k] = (U, gv, H)
        del gf

    def at(k, idx):
        U, gv, H = der[k]
        j = np.searchsorted(U, idx)
        return gv[j], H[j]

    curv = {k: d4.curvature_points(meta[k], pf[k], cband[k], *at(k, cband[k]), B)
            for k in curv_states}
    disp = {}
    for (a, b), band in dband.items():
        disp[(a, b)] = d4.displacement_points(meta[a], pf[a], *at(a, band), meta[b], pf[b],
                                              *at(b, band), band, B)
    return curv, disp


def wmean(v, w):
    return float(np.sum(w * v) / np.sum(w))


def _r(v, n=6):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        return float(f"{v:.{n}g}")
    return v


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _r(r.get(k, "")) for k in keys})


def eval_block(runs, key, n_boot, scale):
    res, _ = evaluate(runs, n_boot=n_boot, seed=0)
    fb = res[key]
    if not fb:
        return {}, res
    u = "um" if key == "face_displacement" else "per_um"
    return dict(bias=fb[f"bias_{u}"], bias_lo=fb["ci95"][f"bias_{u}"][0],
                bias_hi=fb["ci95"][f"bias_{u}"][1], rms=fb[f"rms_{u}"],
                rms_lo=fb["ci95"][f"rms_{u}"][0], rms_hi=fb["ci95"][f"rms_{u}"][1],
                rel_bias=fb["rel_bias"], rel_rms=fb["rel_rms"], n_faces=fb["n"]), res


# ====================================================================== A: analytic kappa
def analytic_cases():
    """(bed, scale R in um, spec builder(centre in mm), box builder(h_um) in um (z, y, x))."""
    out = []
    marg = lambda h: (3 * SIG_A[-1] + B + 3) * h          # wall mask of the largest sigma
    for R in (10, 20, 40, 80):
        out.append(("sphere", R, lambda c, R=R: {"type": "sphere", "center": c.tolist(),
                                                 "radius": R * UM, "inside": 1, "outside": 2},
                    lambda h, R=R: (2 * (R + marg(h)),) * 3))
    for R in (20, 40, 80):
        out.append(("cylinder_tilt", R, lambda c, R=R: {
            "type": "cylinder", "point": c.tolist(), "axis": [0.83, 0.47, 0.30],
            "radius": R * UM, "inside": 1, "outside": 2},
            lambda h, R=R: (2 * (R + marg(h)) + 64,) * 3))
    for s in (1, 2):
        Rt, rt = 40 * s, 16 * s
        out.append(("torus", rt, lambda c, Rt=Rt, rt=rt: {
            "type": "torus", "center": c.tolist(), "axis": [0.9, 0.3, 0.3], "R": Rt * UM,
            "r": rt * UM, "inside": 2, "outside": 1},
            lambda h, Rt=Rt, rt=rt: (2 * (Rt + rt + marg(h)),) * 3))
    out.append(("plane", 0, lambda c: {"type": "plane", "point": c.tolist(),
                                       "normal": list(t0.PLANE_NORMAL), "below": 1,
                                       "above": 2},
                lambda h: (2 * (40 + marg(h)),) * 3))
    return out


def minimal_state(state_id, spec, dom):
    """Face-only groundtruth (the tilted cylinder has no box-axis mesh): kappa on face (1, 2),
    nominal area."""
    sh = shape_from_spec(spec, dom)
    faces = FaceTable.empty_like_pairs([sh.pair])
    faces.area[:] = 1.0
    faces.curvature[:] = sh.face_sign * sh.mean_kappa()
    return GroundTruthState(state_id=state_id, time=0.0, faces=faces, analytic=spec,
                            domain=dom, time_unit="interval", notes="D4 face-only state")


def task_analytic(args):
    case_i, h_um, placements, n_boot = args
    bed, scale, mk, boxf = analytic_cases()[case_i]
    rng = np.random.default_rng(100 + 7 * case_i + int(h_um))
    h = h_um * UM
    box = np.asarray(boxf(h_um), float) * UM
    dom = {"lo": [0.0, 0.0, 0.0], "hi": box.tolist()}
    runs = {(a, v, s): [] for a in ARMS for v in KVARS for s in SIG_A}
    stats = {(a, v, s): [] for a in ARMS for v in KVARS for s in SIG_A}
    for p in range(placements):
        c = box / 2 + rng.uniform(0, h, 3)
        spec = mk(c)
        st = (shape_state_static(spec, dom) if bed not in ("cylinder_tilt", "torus")
              else minimal_state(f"p{p}", spec, dom))
        sh = shape_from_spec(spec, dom)
        vol = VirtualExperiment.covering(dom["lo"], dom["hi"], h).run(st)
        g, E = edt_cache(vol.labels)
        for arm in ARMS:
            for s in SIG_A:
                gf = d4.grain_fields(vol.labels, vol.spacing, vol.origin, s, arm, edt=E,
                                     grains=g)
                bp = d4.band_curvature(gf, B)
                m = bp.mask()
                P = bp.points[m]
                for _ in range(3):                      # project onto the exact surface
                    P = P - sh.signed_distance(P)[:, None] * sh.normal(P)
                lt = sh.face_sign * sh.kappa(P)
                for var, k in (("raw", bp.kappa[m]), ("corr", bp.kappa_c[m])):
                    ok = np.isfinite(k)
                    w = bp.w[m][ok]
                    e = k[ok] - lt[ok]
                    pairs, mean, _, _ = d4.face_means(bp.pair[m], bp.w[m], k, ok)
                    stats[(arm, var, s)].append(dict(
                        est=wmean(k[ok], w), matched=wmean(lt[ok], w),
                        kscale=float(np.sqrt(wmean(lt[ok] ** 2, w))),
                        used=float(m.sum() / max(len(bp.idx), 1)),
                        prms=float(np.sqrt(wmean(e ** 2, w))), pbias=wmean(e, w),
                        psd=float(np.sqrt(max(wmean(e ** 2, w) - wmean(e, w) ** 2, 0)))))
                    runs[(arm, var, s)].append((st, EstimatorOutput(
                        name=f"D4-{arm}-{var}", face_pair=pairs, face_curvature=mean)))
    rows = []
    for (arm, var, s), rr in runs.items():
        ev, res = eval_block(rr, "face_curvature", n_boot, 1 / UM)
        ps = stats[(arm, var, s)]
        est = np.array([q["est"] for q in ps])
        mt = np.array([q["matched"] for q in ps])
        ref = float(np.mean([q["kscale"] for q in ps]) * UM)
        ref = ref if ref > 0 else np.nan
        me = (est - mt) * UM
        mk_um = float(mt.mean() * UM)
        rows.append(dict(
            bed=bed, scale_um=scale, h_um=h_um, R_over_h=(scale / h_um if scale else np.nan),
            sigma_over_h=s, sigma_over_R=(s * h_um / scale if scale else np.nan), arm=arm,
            variant=var, n_place=len(ps), frac_used=float(np.mean([q["used"] for q in ps])),
            coverage=res["n_faces_matched"] / max(res["n_faces_truth"], 1) if ev else 0.0,
            k_true_per_um=float(rr[0][0].faces.curvature[0] * UM),
            **{f"{k}_per_um" if k in ("bias", "bias_lo", "bias_hi", "rms", "rms_lo", "rms_hi")
               else k: v for k, v in ev.items() if k != "n_faces"},
            k_scale_per_um=ref, matched_k_per_um=mk_um,
            matched_bias_per_um=float(me.mean()),
            matched_rms_per_um=float(np.sqrt((me ** 2).mean())),
            matched_rel_bias=float(me.mean() / ref) if ref == ref else np.nan,
            matched_rel_rms=float(np.sqrt((me ** 2).mean()) / ref) if ref == ref else np.nan,
            matched_bias_over_k=(float(me.mean() / mk_um) if bed != "plane" else np.nan),
            sd_place_per_um=float(np.std(me, ddof=1)),
            point_rms_per_um=float(np.sqrt(np.mean([q["prms"] ** 2 for q in ps])) * UM),
            point_bias_per_um=float(np.mean([q["pbias"] for q in ps]) * UM),
            point_sd_per_um=float(np.sqrt(np.mean([q["psd"] ** 2 for q in ps])) * UM)))
    print(f"  A {bed} {scale} h={h_um}", flush=True)
    return rows


def shape_state_static(spec, dom):
    return t0.shape_state("s0", spec, 0.0, domain=dom, edge=8 * UM)


# ====================================================================== B: T0 flows
def load_t0(t0_dir):
    man = json.loads((Path(t0_dir) / "bed.json").read_text())
    beds = {}
    for name in T0_FLOWS[:-1]:
        beds[name] = [load_state(p) for p in man[name]["states"]]
    n = np.asarray(t0.PLANE_NORMAL) / np.linalg.norm(t0.PLANE_NORMAL)
    flow = t0.PlaneFlow(tuple(t0.CENTRE - 2 * UM * n), t0.PLANE_NORMAL, 1 * UM)
    beds["plane_slow"] = t0.flow_states(flow, 5, edge=4 * UM)
    return beds


def lag_truth(states, k0, k1):
    tgt = states[k1]
    idx = tgt.faces.index()
    tot = np.zeros(len(tgt.faces.pair))
    for k in range(k0 + 1, k1 + 1):
        f = states[k].faces
        for r, (a, b) in enumerate(f.pair.tolist()):
            if (a, b) in idx:
                tot[idx[(a, b)]] += f.displacement[r]
    return replace(tgt, faces=replace(tgt.faces, displacement=tot))


def task_flow(args):
    bed, states, h_um, n_seed, lags, n_boot = args
    h = h_um * UM
    d = states[0].domain or t0.DOMAIN
    lo, hi = d["lo"], d["hi"]
    rng = np.random.default_rng(2000 + int(h_um * 10) + 31 * T0_FLOWS.index(bed))
    pairs = [(k, k + L) for L in lags for k in range(len(states) - L)]
    runs = {(a, v, s, L): [] for a in ARMS for v in DVARS for s in SIG_B for L in lags}
    seed_err = {key: {} for key in runs}
    pstat = {key: [] for key in runs}
    sat = {(a, s): 0 for a in ARMS for s in SIG_B}
    for sd_ in range(n_seed):
        shift = tuple(rng.uniform(0, h, 3))
        vols = [VirtualExperiment.covering(lo, hi, h, rigid_shift=shift).run(st)
                for st in states]
        caches = [edt_cache(v.labels) for v in vols]
        for arm in ARMS:
            for s in SIG_B:
                _, disp = series(vols, caches, s, arm, [], pairs)
                for (a, b), bd in disp.items():
                    L = b - a
                    truth = lag_truth(states, a, b)
                    dtrue = float(truth.faces.displacement[0])
                    m = bd.mask()
                    sat[(arm, s)] += bd.n_saturated
                    for var, dv in (("raw", bd.d_raw), ("norm", bd.d), ("corr", bd.d_corr)):
                        ok = m & np.isfinite(dv)
                        pairs_, mean, _, _ = d4.face_means(bd.pair, bd.w, dv, ok)
                        runs[(arm, var, s, L)].append((truth, EstimatorOutput(
                            name=f"D4-{arm}-{var}", face_pair=pairs_, face_displacement=mean)))
                        if len(mean):
                            seed_err[(arm, var, s, L)].setdefault(sd_, []).append(
                                (mean[0] - dtrue) / UM)
                        e = (dv[ok] - dtrue) / UM
                        w = bd.w[ok]
                        if len(e):
                            pstat[(arm, var, s, L)].append(
                                np.sqrt(max(wmean(e ** 2, w) - wmean(e, w) ** 2, 0)))
    rows = []
    for (arm, var, s, L), rr in runs.items():
        ev, res = eval_block(rr, "face_displacement", n_boot, UM)
        dtr = np.array([t.faces.displacement[0] for t, _ in rr]) / UM
        sm = np.array([np.mean(v) for v in seed_err[(arm, var, s, L)].values()])
        rows.append(dict(
            bed=bed, h_um=h_um, lag=L, sigma_over_h=s, arm=arm, variant=var,
            n_seeds=n_seed, n_runs=len(rr), abs_d_over_h=float(np.mean(np.abs(dtr)) / h_um),
            coverage=res["n_faces_matched"] / max(res["n_faces_truth"], 1) if ev else 0.0,
            **{f"{k}_um" if k in ("bias", "bias_lo", "bias_hi", "rms", "rms_lo", "rms_hi")
               else k: v for k, v in ev.items()},
            seed_mean_err_um=float(sm.mean()) if len(sm) else np.nan,
            seed_se_um=float(sm.std(ddof=1) / np.sqrt(len(sm))) if len(sm) > 1 else np.nan,
            point_sd_um=float(np.sqrt(np.mean(np.square(pstat[(arm, var, s, L)]))))
            if pstat[(arm, var, s, L)] else np.nan,
            n_saturated=sat[(arm, s)] if var == "raw" and L == lags[0] else ""))
    print(f"  B {bed} h={h_um}", flush=True)
    return rows


# ====================================================================== C: T1
def load_t1(t1_dir, t1v_dir, g):
    root = Path(t1v_dir if g == "voronoi_driven" else t1_dir) / g
    files = sorted(root.glob(f"{g}_s*.json"), key=lambda p: int(p.stem.rsplit("s", 1)[1]))
    return [load_state(p.with_suffix("")) for p in files]


def face_trees(st):
    m = st.mesh
    cen = m.vertices[m.triangles].mean(1)
    out = {}
    for f, (a, b) in enumerate(st.faces.pair.tolist()):
        sel = np.flatnonzero(m.tri_face == f)
        if len(sel):
            out[(a, b)] = (sel, cKDTree(cen[sel]))
    return out


def patch_truth(st, trees, pair, pts, what):
    out = np.full(len(pts), np.nan)
    vals = st.mesh.tri_curvature if what == "k" else st.mesh.tri_displacement
    if not len(vals):
        return out
    key = pair[:, 0] * 100000 + pair[:, 1]
    for u in np.unique(key):
        ab = (int(u // 100000), int(u % 100000))
        if ab not in trees:
            continue
        sel = np.flatnonzero(key == u)
        tri, tree = trees[ab]
        _, nn = tree.query(pts[sel])
        out[sel] = vals[tri[nn]]
    return out


def task_t1(args):
    g, states, h_um, placements, n_boot = args
    h = h_um * UM
    lo, hi = np.asarray(states[0].domain["lo"]), np.asarray(states[0].domain["hi"])
    rng = np.random.default_rng(3000 + int(h_um * 10) + 17 * T1_GEOMS.index(g))
    K = len(states)
    pairs = [(k, k + 1) for k in range(K - 1)]
    trees = [face_trees(st) for st in states]
    kruns = {(a, v, s, jm): [] for a in ARMS for v in KVARS for s in SIG_B for jm in ("on", "off")}
    druns = {(a, v, s, jm): [] for a in ARMS for v in DVARS for s in SIG_B for jm in ("on", "off")}
    jrows = {}
    for p in range(placements):
        ve = VirtualExperiment.covering(lo, hi, h)
        ve.origin = tuple(np.asarray(ve.origin) + rng.uniform(-0.5, 0.5, 3) * h)
        vols = [ve.run(st) for st in states]
        caches = [edt_cache(v.labels) for v in vols]
        for arm in ARMS:
            for s in SIG_B:
                curv, disp = series(vols, caches, s, arm, list(range(K)), pairs)
                for k, bp in curv.items():
                    st = states[k]
                    for jm, m in (("on", bp.mask()), ("off", bp.mask(j_min=0.0))):
                        for var, kv in (("raw", bp.kappa), ("corr", bp.kappa_c)):
                            ok = m & np.isfinite(kv)
                            pr, mean, _, _ = d4.face_means(bp.pair, bp.w, kv, ok)
                            kruns[(arm, var, s, jm)].append((st, EstimatorOutput(
                                name=f"D4-{arm}-{var}", face_pair=pr, face_curvature=mean)))
                    mw = bp.mask(j_min=0.0) & np.isfinite(bp.kappa_c)
                    tk = patch_truth(st, trees[k], bp.pair[mw], bp.points[mw], "k")
                    _jacc(jrows, (g, h_um, s, arm, "kappa"), bp.dist_j[mw] / s,
                          bp.kappa_c[mw] - tk, bp.w[mw], 1 / UM)
                for (a, b), bd in disp.items():
                    st = states[b]
                    for jm, m in (("on", bd.mask()), ("off", bd.mask(j_min=0.0))):
                        for var, dv in (("raw", bd.d_raw), ("norm", bd.d), ("corr", bd.d_corr)):
                            ok = m & np.isfinite(dv)
                            pr, mean, _, _ = d4.face_means(bd.pair, bd.w, dv, ok)
                            druns[(arm, var, s, jm)].append((st, EstimatorOutput(
                                name=f"D4-{arm}-{var}", face_pair=pr, face_displacement=mean)))
                    mw = bd.mask(j_min=0.0) & np.isfinite(bd.d)
                    td = patch_truth(st, trees[b], bd.pair[mw], bd.points[mw], "d")
                    _jacc(jrows, (g, h_um, s, arm, "displacement"), bd.dist_j[mw] / s,
                          bd.d[mw] - td, bd.w[mw], UM)
    rows = []
    nf = sum(len(st.faces.pair) for st in states) * placements
    for kind, R in (("curvature", kruns), ("displacement", druns)):
        key = "face_curvature" if kind == "curvature" else "face_displacement"
        for (arm, var, s, jm), rr in R.items():
            ev, res = eval_block(rr, key, n_boot, 1)
            if kind == "curvature":
                tv = np.concatenate([st.faces.curvature for st, _ in rr]) * UM
            else:
                tv = np.concatenate([st.faces.displacement for st, _ in rr]) / UM
            tv = tv[np.isfinite(tv)]
            rows.append(dict(geometry=g, h_um=h_um, quantity=kind, sigma_over_h=s, arm=arm,
                             variant=var, junction_mask=jm, n_runs=len(rr),
                             n_placements=placements,
                             coverage=res["n_faces_matched"] / max(res["n_faces_truth"], 1)
                             if ev else 0.0,
                             truth_rms=float(np.sqrt(np.mean(tv ** 2))) if len(tv) else np.nan,
                             **ev))
    jout = []
    for (gg, hh, s, arm, q), acc in jrows.items():
        for bi in range(len(JBINS) - 1):
            a = acc[bi]
            if a[0] == 0:
                continue
            n, sw, swe, swe2 = a
            jout.append(dict(geometry=gg, h_um=hh, sigma_over_h=s, arm=arm, quantity=q,
                             bin_lo=JBINS[bi], bin_hi=JBINS[bi + 1], n_points=int(n),
                             bias=swe / sw, rms=float(np.sqrt(swe2 / sw))))
    print(f"  C {g} h={h_um} ({nf} truth faces)", flush=True)
    return rows, jout


def _jacc(acc, key, dj, err, w, scale):
    ok = np.isfinite(err)
    dj, err, w = dj[ok], err[ok] / scale, w[ok]
    a = acc.setdefault(key, np.zeros((len(JBINS) - 1, 4)))
    b = np.clip(np.digitize(dj, JBINS) - 1, 0, len(JBINS) - 2)
    for bi in range(len(JBINS) - 1):
        s = b == bi
        a[bi] += (s.sum(), w[s].sum(), (w[s] * err[s]).sum(), (w[s] * err[s] ** 2).sum())


# ====================================================================== analysis
def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.abs(np.asarray(y, float)))
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= 2 else np.nan


def scaling(A, Bf):
    """Measured log-log slopes of each error term against sigma (fixed h) and against h (fixed
    sigma in um), with the error-model expectation, and the magnitude against the model."""
    out = []
    sel = lambda rows, **kw: [q for q in rows if all(q[k] == v for k, v in kw.items())]
    for arm in ARMS:
        for bed, R in (("plane", 0), ("sphere", 40), ("sphere", 80), ("cylinder_tilt", 80)):
            for h_um in SPACINGS:
                q = sel(A, bed=bed, scale_um=R, h_um=h_um, arm=arm, variant="raw")
                sig = [x["sigma_over_h"] * h_um for x in q]
                ps = [x["point_sd_per_um"] for x in q]
                model = [h_um ** 2 / (np.sqrt(12) * s ** 3) for s in sig]
                out.append(dict(quantity="kappa", term="point noise", arm=arm, bed=bed,
                                scale_um=R, against="sigma", fixed=f"h={h_um:g}um",
                                slope=slope(sig, ps), expected=-3.0,
                                ratio_to_model=float(np.exp(np.mean(np.log(np.divide(ps,
                                                                                    model)))))))
                if bed != "plane":
                    qb = [x for x in q if x["sigma_over_R"] <= 0.2]
                    out.append(dict(quantity="kappa", term="face bias (raw; matched)", arm=arm,
                                    bed=bed, scale_um=R, against="sigma", fixed=f"h={h_um:g}um",
                                    slope=slope([x["sigma_over_h"] * h_um for x in qb],
                                                [x["matched_bias_per_um"] for x in qb]),
                                    expected=2.0))
            for s_um in (4.0, 8.0):
                q = [x for h_um in SPACINGS for x in sel(A, bed=bed, scale_um=R, h_um=h_um,
                                                         arm=arm, variant="raw")
                     if np.isclose(x["sigma_over_h"] * h_um, s_um)]
                if len(q) == 2:
                    out.append(dict(quantity="kappa", term="point noise", arm=arm, bed=bed,
                                    scale_um=R, against="h", fixed=f"sigma={s_um:g}um",
                                    slope=slope([x["h_um"] for x in q],
                                                [x["point_sd_per_um"] for x in q]),
                                    expected=2.0))
        for bed in ("plane_translate", "sphere_shrink"):
            for var in ("norm",):
                for h_um in SPACINGS:
                    q = sel(Bf, bed=bed, h_um=h_um, arm=arm, variant=var, lag=1)
                    sig = [x["sigma_over_h"] * h_um for x in q]
                    ps = [x["point_sd_um"] for x in q]
                    model = [h_um ** 2 / (np.sqrt(12) * s) for s in sig]
                    out.append(dict(quantity="displacement", term="point noise", arm=arm,
                                    bed=bed, scale_um="", against="sigma",
                                    fixed=f"h={h_um:g}um", slope=slope(sig, ps), expected=-1.0,
                                    ratio_to_model=float(np.exp(np.mean(np.log(
                                        np.divide(ps, model)))))))
                for s_um in (4.0, 8.0):
                    q = [x for h_um in SPACINGS for x in sel(Bf, bed=bed, h_um=h_um, arm=arm,
                                                             variant=var, lag=1)
                         if np.isclose(x["sigma_over_h"] * h_um, s_um)]
                    if len(q) == 2:
                        out.append(dict(quantity="displacement", term="point noise", arm=arm,
                                        bed=bed, scale_um="", against="h",
                                        fixed=f"sigma={s_um:g}um",
                                        slope=slope([x["h_um"] for x in q],
                                                    [x["point_sd_um"] for x in q]),
                                        expected=2.0))
        q = sel(Bf, bed="sphere_shrink", h_um=2.0, arm=arm, variant="norm", lag=1)
        out.append(dict(quantity="displacement", term="face bias (norm)", arm=arm,
                        bed="sphere_shrink", scale_um="", against="sigma", fixed="h=2um",
                        slope=slope([x["sigma_over_h"] * 2 for x in q],
                                    [x["bias_um"] for x in q]), expected=2.0))
    return out


def _key(r):
    return (r["arm"], r["variant"], r["sigma_over_h"])


def _nplace(r):
    for k in ("n_placements", "n_place", "n_seeds"):
        if r.get(k) not in (None, ""):
            return int(r[k])
    return np.nan


def best_of(q, rec, metric):
    """The row of q with the smallest `metric` among the settings whose face coverage is at
    least that of the recommended setting `rec` (arm, variant, sigma/h), so that a setting
    cannot win by dropping hard faces. Returns (best, rec row or None)."""
    r = [x for x in q if _key(x) == rec]
    cov0 = r[0]["coverage"] if r else -np.inf
    ok = [x for x in q if x["coverage"] >= cov0 - 1e-12] or q
    return min(ok, key=lambda x: x[metric]), (r[0] if r else None)


def best_sigma(A, Bf, T):
    """Best (arm, variant, sigma) per R/h for curvature (quadratic mean of matched relative
    RMS over sphere, tilted cylinder, torus) and per bed for displacement (evaluator RMS),
    among the settings whose face coverage is at least that of the recommended one (REC_K
    for curvature, REC_D for displacement)."""
    out = []
    curved = [q for q in A if q["bed"] in ("sphere", "cylinder_tilt", "torus")]
    for rh in sorted({q["R_over_h"] for q in curved}):
        cand, cov, npl = {}, {}, {}
        for q in curved:
            if q["R_over_h"] == rh:
                cand.setdefault(_key(q), []).append(q["matched_rel_rms"])
                cov.setdefault(_key(q), []).append(q["coverage"])
                npl.setdefault(_key(q), []).append(q["n_place"])
        sc = [dict(arm=k[0], variant=k[1], sigma_over_h=k[2],
                   score=float(np.sqrt(np.mean(np.square(v)))),
                   coverage=float(np.mean(cov[k])), n_place=int(min(npl[k])))
              for k, v in cand.items()]
        b, rec = best_of(sc, REC_K, "score")
        beds = sorted({f"{q['bed']} {q['scale_um']} (h {q['h_um']:g})" for q in curved
                       if q["R_over_h"] == rh})
        out.append(dict(quantity="curvature", regime=f"R/h={rh:g}", arm=b["arm"],
                        variant=b["variant"], sigma_over_h=b["sigma_over_h"], score=b["score"],
                        metric="matched rel RMS (QM)", coverage=b["coverage"],
                        rec_score=rec["score"] if rec else np.nan,
                        rec_coverage=rec["coverage"] if rec else np.nan,
                        n_placements=b["n_place"], beds="; ".join(beds)))
    for bed in T0_FLOWS[:-2] + ("plane_slow",):
        for h_um in SPACINGS:
            q = [x for x in Bf if x["bed"] == bed and x["h_um"] == h_um and x["lag"] == 1
                 and x.get("rms_um") is not None]
            if not q:
                continue
            b, rec = best_of(q, REC_D, "rms_um")
            out.append(dict(quantity="displacement", regime=f"{bed} h={h_um:g} lag 1",
                            arm=b["arm"], variant=b["variant"], sigma_over_h=b["sigma_over_h"],
                            score=b["rms_um"], metric="evaluator RMS um",
                            coverage=b["coverage"],
                            rec_score=rec["rms_um"] if rec else np.nan,
                            rec_coverage=rec["coverage"] if rec else np.nan,
                            n_placements=_nplace(b), beds=bed))
    for g in T1_GEOMS:
        for h_um in SPACINGS:
            for kind, metric, recset in (("curvature", "evaluator RMS per um", REC_K),
                                         ("displacement", "evaluator RMS um", REC_D)):
                q = [x for x in T if x["geometry"] == g and x["h_um"] == h_um
                     and x["quantity"] == kind and x["junction_mask"] == "on" and x.get("rms")]
                if not q:
                    continue
                b, rec = best_of(q, recset, "rms")
                out.append(dict(quantity=kind, regime=f"T1 {g} h={h_um:g}", arm=b["arm"],
                                variant=b["variant"], sigma_over_h=b["sigma_over_h"],
                                score=b["rms"], metric=metric, coverage=b["coverage"],
                                rec_score=rec["rms"] if rec else np.nan,
                                rec_coverage=rec["coverage"] if rec else np.nan,
                                n_placements=_nplace(b), beds=g))
    return out


def ranking(A):
    """Settings ranked by the quadratic mean (and worst) of the matched relative RMS over the
    curved analytic beds (sphere, tilted cylinder, torus; each bed x h one entry), with the
    same bed set for every setting and sigma <= R/2 and R/h >= 5 on every bed of the set:
    group "R/h>=5" ranks sigma <= 2 h (which is <= R/2 there), group "R/h>=8" every sigma
    (<= 4 h <= R/2)."""
    curved = [q for q in A if q["bed"] in ("sphere", "cylinder_tilt", "torus")]
    out = []
    for group, rh_min, s_max in (("R/h>=5, sigma<=2h", 5.0, 2.0),
                                 ("R/h>=8, sigma<=4h", 8.0, 4.0)):
        beds = sorted({(q["bed"], q["scale_um"], q["h_um"]) for q in curved
                       if q["R_over_h"] >= rh_min - 1e-9})
        cand = {}
        for q in curved:
            if ((q["bed"], q["scale_um"], q["h_um"]) in beds and q["sigma_over_h"] <= s_max
                    and q["sigma_over_h"] * q["h_um"] <= q["scale_um"] / 2 + 1e-9):
                cand.setdefault(_key(q), {})[(q["bed"], q["scale_um"], q["h_um"])] = (
                    q["matched_rel_rms"])
        rows = []
        for k, v in cand.items():
            if set(v) != set(beds):           # same bed set for every setting
                continue
            e = np.array([v[b] for b in beds])
            wb = beds[int(np.argmax(e))]
            rows.append(dict(group=group, arm=k[0], variant=k[1], sigma_over_h=k[2],
                             quad_mean=float(np.sqrt(np.mean(e ** 2))), worst=float(e.max()),
                             worst_bed=f"{wb[0]} {wb[1]:g} (h {wb[2]:g})", n_beds=len(beds)))
        rows.sort(key=lambda r: r["quad_mean"])
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        out += rows
    return out


def comparison(A, Bf, T, res_dir):
    """D4 at its recommended setting and at its best sigma per bed against D1 (l1local, l1face,
    smooth; lag 1, clean) and D3 (off arm, r = 2 h and 3 h) from the committed CSVs."""
    out = []
    rd = Path(res_dir)
    src = REPO / "docs/boundary_motion/results"
    d1 = list(csv.DictReader(open((rd if (rd / "d1_summary.csv").exists() else src)
                                  / "d1_summary.csv")))
    d3a = list(csv.DictReader(open((rd if (rd / "d3_analytic.csv").exists() else src)
                                   / "d3_analytic.csv")))
    d3t = list(csv.DictReader(open((rd if (rd / "d3_t1.csv").exists() else src) / "d3_t1.csv")))

    def d1row(bed, h, arm):
        for r in d1:
            if (r["bed"] == bed and float(r["h_um"]) == h and r["lag"] == "1"
                    and r["corruption"] == "none" and r["arm"] == arm):
                return float(r["rms_um"]), float(r["bias_um"])
        return np.nan, np.nan

    for bed, d1bed in (("sphere_shrink", "sphere_shrink"), ("cylinder_shrink", "cylinder_shrink"),
                       ("plane_translate", "plane_translate"), ("plane_slow", "plane_slow")):
        for h in SPACINGS:
            q = [x for x in Bf if x["bed"] == bed and x["h_um"] == h and x["lag"] == 1
                 and x.get("rms_um") is not None]
            best, rec = best_of(q, REC_D, "rms_um")
            row = dict(quantity="displacement", bed=bed, h_um=h,
                       d4_rec_rms=rec["rms_um"] if rec else np.nan,
                       d4_rec_bias=rec["bias_um"] if rec else np.nan,
                       d4_rec_coverage=rec["coverage"] if rec else np.nan,
                       d4_best_rms=best["rms_um"],
                       d4_best_setting=setting(best), d4_best_coverage=best["coverage"],
                       n_placements=_nplace(best))
            for arm in ("l1local", "l1face", "smooth"):
                row[f"d1_{arm}_rms"], row[f"d1_{arm}_bias"] = d1row(d1bed, h, arm)
            row["unit"] = "um"
            out.append(row)
    for g in T1_GEOMS:
        for h in SPACINGS:
            q = [x for x in T if x["geometry"] == g and x["h_um"] == h and x.get("rms")
                 and x["quantity"] == "displacement" and x["junction_mask"] == "on"]
            if not q:
                continue
            best, rec = best_of(q, REC_D, "rms")
            rec = [rec] if rec else []
            row = dict(quantity="displacement", bed=f"t1_{g}", h_um=h,
                       d4_rec_rms=rec[0]["rms"] if rec else np.nan,
                       d4_rec_bias=rec[0]["bias"] if rec else np.nan,
                       d4_rec_coverage=rec[0]["coverage"] if rec else np.nan,
                       d4_best_rms=best["rms"],
                       d4_best_setting=setting(best), d4_best_coverage=best["coverage"],
                       n_placements=_nplace(best))
            for arm in ("l1local", "l1face", "smooth"):
                row[f"d1_{arm}_rms"], row[f"d1_{arm}_bias"] = d1row(f"t1_{g}", h, arm)
            row["unit"] = "um"
            out.append(row)
    # curvature, analytic: matched relative RMS
    for bed, R in (("sphere", 20), ("sphere", 40), ("sphere", 80), ("cylinder_tilt", 40),
                   ("cylinder_tilt", 80), ("torus", 16), ("torus", 32)):
        for h in SPACINGS:
            q = [x for x in A if x["bed"] == bed and x["scale_um"] == R and x["h_um"] == h]
            if not q:
                continue
            best, rec = best_of(q, REC_K, "matched_rel_rms")
            row = dict(quantity="curvature (matched rel RMS)", bed=f"{bed} {R}", h_um=h,
                       R_over_h=R / h, d4_rec_rms=rec["matched_rel_rms"] if rec else np.nan,
                       d4_rec_bias=rec["matched_rel_bias"] if rec else np.nan,
                       d4_rec_coverage=rec["coverage"] if rec else np.nan,
                       d4_best_rms=best["matched_rel_rms"],
                       d4_best_setting=setting(best), d4_best_coverage=best["coverage"],
                       n_placements=_nplace(best),
                       d4_floor_ok=bool(R / h >= 5))       # D4's own floor R/h >= 5
            for r in d3a:
                if (r["bed"] == bed and float(r["scale_um"]) == R and float(r["h_um"]) == h
                        and r["arm"] == "off" and float(r["r_over_h"]) in (2.0, 3.0)):
                    rr = float(r["r_over_h"])
                    row[f"d3_off_r{rr:g}h_rms"] = float(r["matched_rel_rms"])
                    row[f"d3_off_r{rr:g}h_valid"] = bool(2 * rr * h <= R)   # N52: 2r <= R
            row["unit"] = "relative"
            out.append(row)
    for g in ("sphere", "cylinder", "tricrystal", "four_grains", "voronoi", "voronoi_driven"):
        for h in SPACINGS:
            q = [x for x in T if x["geometry"] == g and x["h_um"] == h and x.get("rms")
                 and x["quantity"] == "curvature" and x["junction_mask"] == "on"]
            if not q:
                continue
            best, rec = best_of(q, REC_K, "rms")
            rec = [rec] if rec else []
            row = dict(quantity="curvature (face RMS per um)", bed=f"t1_{g}", h_um=h,
                       d4_rec_rms=rec[0]["rms"] if rec else np.nan,
                       d4_rec_bias=rec[0]["bias"] if rec else np.nan,
                       d4_rec_coverage=rec[0]["coverage"] if rec else np.nan,
                       d4_best_rms=best["rms"],
                       d4_best_setting=setting(best), d4_best_coverage=best["coverage"],
                       n_placements=_nplace(best))
            for r in d3t:
                if (r["geometry"] == g and float(r["h_um"]) == h and r["arm"] == "off"
                        and float(r["r_over_h"]) in (2.0, 3.0)):
                    row[f"d3_off_r{float(r['r_over_h']):g}h_rms"] = float(r["rms_per_um"])
                    row[f"d3_off_r{float(r['r_over_h']):g}h_coverage"] = float(r["face_coverage"])
            row["unit"] = "per um"
            out.append(row)
    return out


def setting(r):
    return f"{r['arm']}-{r['variant']} s={r['sigma_over_h']:g}h"


REC_K = ("ind", "corr", 1.5)      # set from the study (see findings_d4.md); used for tables
REC_D = ("ind", "norm", 1.0)


def junction_pool(J):
    """Pool the per-geometry junction bins over the network geometries."""
    out = {}
    for r in J:
        if r["geometry"] not in NETWORK:
            continue
        k = (r["h_um"], r["sigma_over_h"], r["arm"], r["quantity"], r["bin_lo"], r["bin_hi"])
        a = out.setdefault(k, [0, 0.0, 0.0, 0.0])
        n = r["n_points"]
        a[0] += n
        a[1] += n * r["bias"]
        a[2] += n * r["rms"] ** 2
    return [dict(geometry="network (pooled)", h_um=k[0], sigma_over_h=k[1], arm=k[2],
                 quantity=k[3], bin_lo=k[4], bin_hi=k[5], n_points=v[0], bias=v[1] / v[0],
                 rms=float(np.sqrt(v[2] / v[0]))) for k, v in sorted(out.items())]


# ====================================================================== plot
def plot(A, Bf, T, J, comp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
    cols = {10: "tab:red", 20: "tab:orange", 40: "tab:blue", 80: "tab:purple"}
    # (a) relative matched RMS vs sigma/h, spheres and tilted cylinders at h = 2, ind arm
    a = ax[0, 0]
    for bed, ls in (("sphere", "-"), ("cylinder_tilt", ":")):
        for R, c in cols.items():
            for var, mk in (("corr", "o"), ("raw", "x")):
                q = sorted([x for x in A if x["bed"] == bed and x["scale_um"] == R
                            and x["h_um"] == 2.0 and x["arm"] == "ind" and x["variant"] == var],
                           key=lambda x: x["sigma_over_h"])
                if q:
                    a.plot([x["sigma_over_h"] for x in q], [x["matched_rel_rms"] for x in q],
                           ls, marker=mk, color=c, alpha=1 if var == "corr" else 0.45,
                           label=f"{bed} R{R}" if var == "corr" else None)
    a.set_yscale("log")
    a.set_xlabel("sigma / h")
    a.set_ylabel("face kappa relative RMS (matched)")
    a.set_title("(a) curvature, ind arm, h = 2 um (o corr, x raw)")
    a.legend(fontsize=7)
    # (b) raw relative bias vs (sigma/R)^2
    a = ax[0, 1]
    for arm, mk in (("ind", "o"), ("sd", "s")):
        q = [x for x in A if x["bed"] in ("sphere", "cylinder_tilt") and x["arm"] == arm
             and x["variant"] == "raw" and x["sigma_over_R"] <= 0.5]
        a.scatter([x["sigma_over_R"] ** 2 for x in q], [x["matched_bias_over_k"] for x in q],
                  marker=mk, s=14, label=f"{arm} raw")
        q = [x for x in A if x["bed"] in ("sphere", "cylinder_tilt") and x["arm"] == arm
             and x["variant"] == "corr" and x["sigma_over_R"] <= 0.5]
        a.scatter([x["sigma_over_R"] ** 2 for x in q], [x["matched_bias_over_k"] for x in q],
                  marker=mk, s=14, facecolors="none", edgecolors="k", label=f"{arm} corr")
    xx = np.linspace(0, 0.25, 10)
    a.plot(xx, xx, "k--", lw=0.8, label="sphere shift model (sigma/R)^2")
    a.plot(xx, xx / 4, "k:", lw=0.8, label="cylinder shift model (sigma/R)^2/4")
    a.set_xlabel("(sigma / R)^2")
    a.set_ylabel("relative bias of |kappa|")
    a.set_title("(b) smoothing bias and its correction")
    a.legend(fontsize=7)
    # (c) point noise vs sigma
    a = ax[0, 2]
    for h_um, c in ((4.0, "tab:blue"), (2.0, "tab:red")):
        for arm, ls in (("ind", "-"), ("sd", "--")):
            q = sorted([x for x in A if x["bed"] == "plane" and x["h_um"] == h_um
                        and x["arm"] == arm and x["variant"] == "raw"],
                       key=lambda x: x["sigma_over_h"])
            s = np.array([x["sigma_over_h"] * h_um for x in q])
            a.loglog(s, [x["point_sd_per_um"] for x in q], ls, marker="o", color=c,
                     label=f"plane {arm} h {h_um:g}")
            if arm == "ind":
                a.loglog(s, h_um ** 2 / (np.sqrt(12) * s ** 3), ":", color=c, lw=1)
    a.set_xlabel("sigma (um)")
    a.set_ylabel("per-voxel kappa sd (1/um)")
    a.set_title("(c) per-voxel noise; dotted h^2/(sqrt12 sigma^3)")
    a.legend(fontsize=7)
    # (d) displacement relative RMS vs sigma, T0 flows lag 1
    a = ax[1, 0]
    for bed, c in (("sphere_shrink", "tab:blue"), ("cylinder_shrink", "tab:orange"),
                   ("plane_translate", "tab:green")):
        for var, ls in (("norm", "-"), ("corr", "--"), ("raw", ":")):
            q = sorted([x for x in Bf if x["bed"] == bed and x["h_um"] == 4.0 and x["lag"] == 1
                        and x["arm"] == "ind" and x["variant"] == var],
                       key=lambda x: x["sigma_over_h"])
            a.plot([x["sigma_over_h"] for x in q], [abs(x["rel_rms"]) for x in q], ls,
                   marker="o", color=c, label=f"{bed} {var}" if bed == "sphere_shrink"
                   or var == "norm" else None)
    for bed, c in (("sphere_shrink", "tab:blue"), ("cylinder_shrink", "tab:orange"),
                   ("plane_translate", "tab:green")):
        r = [x for x in comp if x["bed"] == bed and x["h_um"] == 4.0]
        if r:
            a.axhline(r[0]["d1_l1local_rms"] / 4.0, color=c, lw=0.6, ls="-.")
    a.set_yscale("log")
    a.set_xlabel("sigma / h")
    a.set_ylabel("face displacement relative RMS")
    a.set_title("(d) displacement, ind arm, h = 4 um, lag 1 (-. D1 l1local)")
    a.legend(fontsize=6)
    # (e) T1 face curvature RMS vs sigma
    a = ax[1, 1]
    gc = {"sphere": "tab:blue", "cylinder": "tab:orange", "tricrystal": "tab:green",
          "four_grains": "tab:red", "voronoi": "tab:purple", "voronoi_driven": "tab:brown"}
    for g, c in gc.items():
        q = sorted([x for x in T if x["geometry"] == g and x["h_um"] == 2.0
                    and x["quantity"] == "curvature" and x["arm"] == "ind"
                    and x["variant"] == "corr" and x["junction_mask"] == "on" and x.get("rms")],
                   key=lambda x: x["sigma_over_h"])
        a.plot([x["sigma_over_h"] for x in q], [x["rms"] for x in q], "-o", color=c, label=g)
        r = [x for x in comp if x["bed"] == f"t1_{g}" and x["h_um"] == 2.0
             and x["quantity"].startswith("curvature")]
        if r and r[0].get("d3_off_r3h_rms") is not None:
            a.axhline(r[0]["d3_off_r3h_rms"], color=c, lw=0.6, ls="-.")
    a.set_yscale("log")
    a.set_xlabel("sigma / h")
    a.set_ylabel("face kappa RMS (1/um)")
    a.set_title("(e) T1 curvature, ind corr, h = 2 um (-. D3 off r = 3 h)")
    a.legend(fontsize=7)
    # (f) junction bins
    a = ax[1, 2]
    for q_, mk in (("kappa", "o"), ("displacement", "s")):
        for s, c in ((1.0, "tab:blue"), (2.0, "tab:red")):
            q = [x for x in J if x["geometry"] == "network (pooled)" and x["h_um"] == 2.0
                 and x["arm"] == "ind" and x["quantity"] == q_ and x["sigma_over_h"] == s]
            q = sorted(q, key=lambda x: x["bin_lo"])
            if not q:
                continue
            xs = [x["bin_lo"] + 0.5 if np.isfinite(x["bin_hi"]) else 7 for x in q]
            ys = np.array([x["rms"] for x in q])
            a.plot(xs, ys / ys[-1], "-", marker=mk, color=c, label=f"{q_} s={s:g}h")
    a.axvline(3.0, color="k", lw=0.6, ls=":")
    a.set_yscale("log")
    a.set_xlabel("distance to third grain / sigma")
    a.set_ylabel("per-voxel RMS / far-field RMS")
    a.set_title("(f) junctions, network geometries, h = 2 um, ind")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/d4")
    ap.add_argument("--t0", default="runs/t0/gt")
    ap.add_argument("--t1", default="runs/t1")
    ap.add_argument("--t1v", default="runs/t1v")
    ap.add_argument("--placements", type=int, default=4)
    ap.add_argument("--flow-seeds", default="8,4", help="seeds at h = 4, 2 um")
    ap.add_argument("--t1-placements", default="2,1", help="placements at h = 4, 2 um")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--parts", default="A,B,C")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(","))
    fs = dict(zip(SPACINGS, map(int, args.flow_seeds.split(","))))
    tp = dict(zip(SPACINGS, map(int, args.t1_placements.split(","))))
    tasks = []
    if "C" in parts:
        for g in T1_GEOMS:
            st = load_t1(args.t1, args.t1v, g)
            for h in SPACINGS:
                tasks.append(("C", (g, st, h, tp[h], args.n_boot)))
    if "B" in parts:
        beds = load_t0(args.t0)
        for b in T0_FLOWS:
            for h in SPACINGS:
                tasks.append(("B", (b, beds[b], h, fs[h], (1, 2), args.n_boot)))
    if "A" in parts:
        for i in range(len(analytic_cases())):
            for h in SPACINGS:
                tasks.append(("A", (i, h, args.placements, args.n_boot)))
    t_start = time.time()
    with Pool(args.jobs) as pool:
        got = pool.map(_run, tasks, chunksize=1)
    A, Bf, T, J = [], [], [], []
    for (part, _), r in zip(tasks, got):
        if part == "A":
            A += r
        elif part == "B":
            Bf += r
        else:
            T += r[0]
            J += r[1]
    print(f"compute {time.time() - t_start:.0f} s", flush=True)
    raw = out / "rows.json"
    if parts != {"A", "B", "C"}:
        old = json.loads(raw.read_text()) if raw.exists() else {}
        for k, v in (("A", A), ("B", Bf), ("C", T), ("J", J)):
            if not v and k in old:
                v[:] = old[k]
    raw.write_text(json.dumps(dict(A=A, B=Bf, C=T, J=J), default=float))
    J = J + junction_pool(J)
    sc = scaling(A, Bf)
    best = best_sigma(A, Bf, T)
    rank = ranking(A)
    comp = comparison(A, Bf, T, res)
    write_csv(res / "d4_analytic.csv", A)
    write_csv(res / "d4_flows.csv", Bf)
    write_csv(res / "d4_t1.csv", T)
    write_csv(res / "d4_junction.csv", J)
    write_csv(res / "d4_scaling.csv", sc)
    write_csv(res / "d4_best.csv", best)
    write_csv(res / "d4_ranking.csv", rank)
    for r in rank:
        print(f"  rank {r['group']}: {r['rank']:2d} {setting(r):18s} QM {r['quad_mean']:.4f}"
              f" worst {r['worst']:.4f} ({r['worst_bed']}) n={r['n_beds']}")
    write_csv(res / "d4_compare.csv", comp)
    plot(A, Bf, T, J, comp, res / "d4_study.png")
    gate = dict(
        step="D4", spacings_um=list(SPACINGS), sigma_over_h_curvature=list(SIG_A),
        sigma_over_h_displacement=list(SIG_B), band_half_width_vox=B,
        placements=args.placements, flow_seeds=fs, t1_placements=tp, n_boot=args.n_boot,
        rows=dict(analytic=len(A), flows=len(Bf), t1=len(T), junction=len(J),
                  scaling=len(sc), best=len(best), ranking=len(rank),
                  compare=len(comp)),
        recommended_curvature=dict(zip(("arm", "variant", "sigma_over_h"), REC_K)),
        recommended_displacement=dict(zip(("arm", "variant", "sigma_over_h"), REC_D)),
        scored_over=["R/h", "v dt/h (lag, bed)", "sigma/h"],
        under_30_min=bool(time.time() - t_start < 1800))
    (res / "d4_gate.json").write_text(json.dumps(gate, indent=1, default=str) + "\n")
    print(f"total {time.time() - t_start:.0f} s")


def _run(t):
    part, a = t
    t0_ = time.time()
    r = dict(A=task_analytic, B=task_flow, C=task_t1)[part](a)
    print(f"    {part} done in {time.time() - t0_:.0f} s", flush=True)
    return r


if __name__ == "__main__":
    main()
