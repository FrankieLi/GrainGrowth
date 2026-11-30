"""D3 error study: integral-invariant curvature from voxel labels over the T0 shapes and the
T1 geometries, at h = 4 and 2 um, sweeping r/h and R/h (PLAN.md, D3).

    uv run --group dev python -W ignore scripts/boundary_motion/d3/run_d3.py --out runs/d3 \
        --t1 runs/t1

Parts:
  A. Analytic sweep: sphere, cylinder along a box axis and tilted cylinder with R = 10, 20,
     40, 80 um, torus (tube 16 and
     32 um), saddle (a = 120 and 90 um) and an inclined plane, each voxelized (centre
     sampling) at h = 4 and 2 um with --placements random sub-voxel placements; D3 at
     r/h = 1.5, 2, 3, 4, 6, 8, arms plain, rich, off. Face error against the stored face
     kappa (I0 evaluator, bootstrap over placements) and against the "matched" truth (the
     same weighted mean of the exact kappa at the same points, which removes the effect of
     points left out near walls), per-point noise against the exact local kappa.
  B. Truncation: kappa(r) of the exact surface at exact points (direct_d3.continuum_kappa)
     on sample points of every curved shape, i.e. the expected r^2 bias with no voxels.
  C. T1 geometries (states s0 and s5 of sphere, cylinder, tricrystal, four_grains, voronoi
     from scripts/boundary_motion/t1/run_t1.py) at h = 4 and 2 um, 3 placements (random
     grid origin), r/h = 2, 3, 4, 6 (and 8 for 2 r), all arms; I0 evaluator over faces and
     placements, patches against the nearest truth triangle of the same face.
Writes slim CSVs, d3_gate.json and d3_study.png to --results (default the committed
docs/boundary_motion/results); wall time goes to stdout only.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from ggm.motion import direct_d3 as d3  # noqa: E402
from ggm.motion.analytic import shape_from_spec  # noqa: E402
from ggm.motion.evaluate import EstimatorOutput, evaluate  # noqa: E402
from ggm.motion.groundtruth import FaceTable, GroundTruthState, load_state  # noqa: E402
from ggm.motion.t0 import PLANE_NORMAL, shape_state  # noqa: E402
from ggm.motion.vexp import VirtualExperiment  # noqa: E402

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
RADII = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
T1_RADII = (2.0, 3.0, 4.0, 6.0, 8.0)
T1_SCORED = (2.0, 3.0, 4.0, 6.0)
ARMS = d3.ARMS
SPACINGS = (4.0, 2.0)
RMAX_UM = 8 * 4.0          # largest ball at h = 4 um


# ====================================================================== analytic cases
def analytic_cases():
    """(bed, scale R in um, spec builder(centre in mm), box edges in um (z, y, x))."""
    out = []
    for R in (10, 20, 40, 80):
        L = 2 * (R + RMAX_UM + 8)
        out.append(("sphere", R, lambda c, R=R: {"type": "sphere", "center": c.tolist(),
                                                 "radius": R * UM, "inside": 1, "outside": 2},
                    (L, L, L)))
    for R in (10, 20, 40, 80):
        L = 2 * (R + RMAX_UM + 8)
        out.append(("cylinder", R, lambda c, R=R: {
            "type": "cylinder", "point": c.tolist(), "axis": [0.0, 0.0, 1.0], "radius": R * UM,
            "inside": 1, "outside": 2}, (L, L, 64 + 2 * RMAX_UM)))
    for R in (10, 20, 40, 80):
        L = 2 * (R + RMAX_UM + 8) + 64
        out.append(("cylinder_tilt", R, lambda c, R=R: {
            "type": "cylinder", "point": c.tolist(), "axis": [0.83, 0.47, 0.30],
            "radius": R * UM, "inside": 1, "outside": 2}, (L, L, L)))
    for s in (1, 2):
        Rt, rt = 40 * s, 16 * s
        L = 2 * (Rt + rt + RMAX_UM + 8)
        out.append(("torus", rt, lambda c, Rt=Rt, rt=rt: {
            "type": "torus", "center": c.tolist(), "axis": [0.9, 0.3, 0.3], "R": Rt * UM,
            "r": rt * UM, "inside": 2, "outside": 1}, (L, L, L)))
    for a in (120, 90):
        out.append(("saddle", a, lambda c, a=a: {
            "type": "saddle", "point": c.tolist(), "axis": [1.0, 0.0, 0.0],
            "dir": [0.0, float(np.cos(0.5)), float(np.sin(0.5))], "a": a * UM,
            "below": 1, "above": 2}, (160, 160, 160)))
    out.append(("plane", 0, lambda c: {"type": "plane", "point": c.tolist(),
                                       "normal": list(PLANE_NORMAL), "below": 1, "above": 2},
                (160, 160, 160)))
    return out


def minimal_state(state_id, spec, dom):
    """Face-only groundtruth for a tilted cylinder (t0.shape_state needs a box-axis
    cylinder for its area and mesh); area is nominal, kappa = -1/R on face (1, 2)."""
    sh = shape_from_spec(spec, dom)
    faces = FaceTable.empty_like_pairs([sh.pair])
    faces.area[:] = 1.0
    faces.curvature[:] = sh.face_sign * sh.mean_kappa()
    return GroundTruthState(state_id=state_id, time=0.0, faces=faces, analytic=spec,
                            domain=dom, time_unit="interval", notes="D3 tilted cylinder")


def in_grain_i(sh):
    if sh.lab_in == sh.pair[0]:
        return lambda P: sh.inside(P)
    return lambda P: ~sh.inside(P)


def run_analytic(placements, n_boot, rng_seed=1):
    rng = np.random.default_rng(rng_seed)
    rows, point_rows, keep_pts = [], [], {}
    for bed, scale, mk, box in analytic_cases():
        box = np.asarray(box, float) * UM
        dom = {"lo": [0.0, 0.0, 0.0], "hi": box.tolist()}
        for h_um in SPACINGS:
            h = h_um * UM
            runs = {(r, a): [] for r in RADII for a in ARMS}
            pstats = {(r, a): [] for r in RADII for a in ARMS}
            for p in range(placements):
                c = box / 2 + rng.uniform(0, h, 3)
                spec = mk(c)
                st = (minimal_state(f"p{p}", spec, dom) if bed == "cylinder_tilt"
                      else shape_state(f"p{p}", spec, 0.0, domain=dom, edge=8 * UM))
                sh = shape_from_spec(spec, dom)
                vol = VirtualExperiment.covering(dom["lo"], dom["hi"], h).run(st)
                pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, RADII)
                lt = sh.face_sign * sh.kappa(pc.points)            # exact local kappa
                w = pc.area_weight
                if p == 0 and h_um == 2.0:
                    keep_pts[(bed, scale)] = (sh, pc)
                for arm in ARMS:
                    k = pc.kappa(arm)
                    pairs, mean, cnt, npt = d3.face_means(pc, k)
                    for c_, r in enumerate(RADII):
                        if not cnt[0, c_]:
                            continue
                        ok = np.isfinite(k[:, c_])
                        ww = w[ok] / w[ok].sum()
                        matched = float((ww * lt[ok]).sum())
                        e = k[ok, c_] - lt[ok]
                        pstats[(r, arm)].append(dict(
                            est=mean[0, c_], matched=matched, valid=ok.mean(),
                            kscale=float(np.sqrt((ww * lt[ok] ** 2).sum())),
                            n=int(ok.sum()), prms=float(np.sqrt((ww * e ** 2).sum())),
                            pbias=float((ww * e).sum())))
                        runs[(r, arm)].append((st, EstimatorOutput(
                            name=f"D3-{arm}", face_pair=pairs, face_curvature=mean[:, c_])))
            for (r, arm), rr in runs.items():
                if len(rr) < placements:
                    continue
                res, _ = evaluate(rr, n_boot=n_boot, seed=0)
                fc = res["face_curvature"]
                ps = pstats[(r, arm)]
                est = np.array([q["est"] for q in ps])
                mt = np.array([q["matched"] for q in ps])
                k_true = float(rr[0][0].faces.curvature[0])
                kt_um = k_true * UM
                ref = float(np.mean([q["kscale"] for q in ps]) * UM)   # RMS local kappa
                ref = ref if ref > 0 else np.nan
                me = (est - mt) * UM
                mk_um = float(mt.mean() * UM)
                rows.append(dict(
                    bed=bed, scale_um=scale, h_um=h_um,
                    R_over_h=(scale / h_um if scale else np.nan), r_over_h=r, arm=arm,
                    n_place=len(ps), n_points=int(np.mean([q["n"] for q in ps])),
                    frac_valid=float(np.mean([q["valid"] for q in ps])),
                    k_true_per_um=kt_um,
                    bias_per_um=fc["bias_per_um"], bias_lo=fc["ci95"]["bias_per_um"][0],
                    bias_hi=fc["ci95"]["bias_per_um"][1],
                    rms_per_um=fc["rms_per_um"], rms_lo=fc["ci95"]["rms_per_um"][0],
                    rms_hi=fc["ci95"]["rms_per_um"][1],
                    rel_bias=fc["rel_bias"], rel_rms=fc["rel_rms"],
                    k_scale_per_um=ref, matched_k_per_um=mk_um,
                    matched_bias_per_um=float(me.mean()),
                    matched_rms_per_um=float(np.sqrt((me ** 2).mean())),
                    matched_rel_bias=float(me.mean() / ref) if ref == ref else np.nan,
                    matched_rel_rms=float(np.sqrt((me ** 2).mean()) / ref) if ref == ref
                    else np.nan,
                    # signed on the magnitude: > 0 when |kappa| is overestimated
                    matched_bias_over_k=float(me.mean() / mk_um) if bed in (
                        "sphere", "cylinder", "cylinder_tilt", "torus") else np.nan,
                    sd_place_per_um=float(np.std(me, ddof=1)),
                    point_rms_per_um=float(np.sqrt(np.mean([q["prms"] ** 2 for q in ps])) * UM),
                    point_bias_per_um=float(np.mean([q["pbias"] for q in ps]) * UM)))
            print(f"  {bed} {scale} h={h_um}", flush=True)
    return rows, keep_pts


# ====================================================================== truncation
def run_truncation(keep_pts, n_pts=12, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for (bed, scale), (sh, pc) in keep_pts.items():
        if bed == "plane":
            continue
        ok = pc.valid[:, -1]
        cand = np.flatnonzero(ok)
        w = pc.area_weight[cand]
        pick = rng.choice(cand, size=min(n_pts, len(cand)), replace=False, p=w / w.sum())
        P = pc.points[pick]
        for _ in range(3):                              # project onto the exact surface
            P = P - sh.signed_distance(P)[:, None] * sh.normal(P)
        nrm = sh.face_sign * sh.normal(P)
        kt = sh.face_sign * sh.kappa(P)
        r_um = np.array([1.5, 2, 3, 4, 6, 8, 12, 16]) * 2.0  # h = 2 um ladder, and 2 r
        kc = np.array([d3.continuum_kappa(in_grain_i(sh), P[q], nrm[q], r_um * UM)
                       for q in range(len(P))])         # (n, nr)
        b = (kc - kt[:, None]).mean(0)                  # area-weighted pick: plain mean
        ref = np.abs(kt).mean() if bed == "saddle" else abs(kt.mean())
        for c_, r in enumerate(r_um):
            row = dict(bed=bed, scale_um=scale, r_um=r, n_points=len(P),
                       k_true_per_um=float(kt.mean() * UM),
                       trunc_bias_plain_per_um=float(b[c_] * UM),
                       trunc_rel_plain=float(b[c_] / ref))
            j = np.flatnonzero(np.isclose(r_um, 2 * r))
            if len(j):
                j = j[0]
                bo = (b[j] * (2 * r) ** 2 - b[c_] * r ** 2) / ((2 * r) ** 2 - r ** 2)
                row.update(trunc_bias_off_per_um=float(bo * UM), trunc_rel_off=float(bo / ref))
            rows.append(row)
    return rows


# ====================================================================== T1
def run_t1(t1_dir, placements, n_boot, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    geoms = ("sphere", "cylinder", "tricrystal", "four_grains", "voronoi")
    kern = d3.BallKernel.build(T1_RADII)
    for g in geoms:
        for h_um in SPACINGS:
            h = h_um * UM
            runs = {(r, a): [] for r in T1_SCORED for a in ARMS}
            cover = {(r, a): [] for r in T1_SCORED for a in ARMS}
            for sid in ("s0", "s5"):
                st = load_state(Path(t1_dir) / g / f"{g}_{sid}")
                lo, hi = np.asarray(st.domain["lo"]), np.asarray(st.domain["hi"])
                m = st.mesh
                cen = m.vertices[m.triangles].mean(1)
                trees = {f: (np.flatnonzero(m.tri_face == f),) for f in range(len(st.faces.pair))}
                for f, (sel,) in trees.items():
                    trees[f] = (sel, cKDTree(cen[sel]))
                fidx = st.faces.index()
                for p in range(placements):
                    ve = VirtualExperiment.covering(lo, hi, h)
                    ve.origin = tuple(np.asarray(ve.origin) + rng.uniform(-0.5, 0.5, 3) * h)
                    vol = ve.run(st)
                    pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, T1_RADII,
                                            kernel=kern)
                    for arm in ARMS:
                        k = pc.kappa(arm)
                        pairs, mean, cnt, npt = d3.face_means(pc, k)
                        for r in T1_SCORED:
                            c_ = T1_RADII.index(r)
                            ok = np.isfinite(k[:, c_])
                            runs[(r, arm)].append((st, EstimatorOutput(
                                name=f"D3-{arm}", face_pair=pairs, face_curvature=mean[:, c_],
                                patch_points=pc.points[ok], patch_pair=pc.pair[ok],
                                patch_curvature=k[ok, c_])))
                            got = sum(1 for (a, b) in pairs[cnt[:, c_] > 0].tolist()
                                      if (a, b) in fidx)
                            cover[(r, arm)].append(got / len(st.faces.pair))
            for (r, arm), rr in runs.items():
                if not any(np.isfinite(e.face_curvature).any() for _, e in rr):
                    continue                     # 2 r not in T1_RADII
                res, _ = evaluate(rr, n_boot=n_boot, seed=0)
                fc, pcv = res["face_curvature"], res["patch_curvature"]
                kt = np.concatenate([s.faces.curvature for s, _ in rr]) * UM
                rows.append(dict(
                    geometry=g, h_um=h_um, r_over_h=r, arm=arm, n_runs=len(rr),
                    face_coverage=float(np.mean(cover[(r, arm)])),
                    n_faces_scored=fc["n"] if fc else 0,
                    k_true_rms_per_um=float(np.sqrt(np.mean(kt ** 2))),
                    bias_per_um=fc["bias_per_um"] if fc else np.nan,
                    bias_lo=fc["ci95"]["bias_per_um"][0] if fc else np.nan,
                    bias_hi=fc["ci95"]["bias_per_um"][1] if fc else np.nan,
                    rms_per_um=fc["rms_per_um"] if fc else np.nan,
                    rms_lo=fc["ci95"]["rms_per_um"][0] if fc else np.nan,
                    rms_hi=fc["ci95"]["rms_per_um"][1] if fc else np.nan,
                    rel_rms=fc["rel_rms"] if fc else np.nan,
                    patch_rms_per_um=pcv["rms_per_um"] if pcv else np.nan,
                    patch_bias_per_um=pcv["bias_per_um"] if pcv else np.nan))
            print(f"  T1 {g} h={h_um}", flush=True)
    return rows


# ====================================================================== scaling, best r
def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.abs(np.asarray(y, float)))
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0]) if ok.sum() >= 2 else np.nan


def scaling(rows):
    """Log-log slopes of the error terms against r (fixed h, R) and against h (fixed R, r in
    um), with the analytic expectation of each."""
    out = []
    sel = lambda **kw: [q for q in rows if all(q[k] == v for k, v in kw.items())]
    for bed, R in (("sphere", 40), ("sphere", 80), ("cylinder_tilt", 40),
                   ("cylinder_tilt", 80), ("cylinder", 40), ("cylinder", 80)):
        for h_um in SPACINGS:
            for arm, term, key, expect, rset in (
                    ("plain", "point noise", "point_rms_per_um", -2.0, (2, 3, 4, 6, 8)),
                    ("off", "point noise", "point_rms_per_um", -3.0, (2, 3, 4)),
                    ("plain", "face bias (matched)", "matched_bias_per_um", -2.0, (2, 3, 4, 6, 8)),
                    ("plain", "face sd over placements", "sd_place_per_um", np.nan,
                     (2, 3, 4, 6, 8)),
                    ("off", "face sd over placements", "sd_place_per_um", np.nan, (2, 3, 4))):
                q = [x for x in sel(bed=bed, scale_um=R, h_um=h_um, arm=arm)
                     if x["r_over_h"] in rset]
                if len(q) < 2:
                    continue
                r = [x["r_over_h"] * h_um for x in q]
                out.append(dict(bed=bed, scale_um=R, h_um=h_um, arm=arm, term=term,
                                against="r", fixed=f"h={h_um:g}um",
                                slope=slope(r, [x[key] for x in q]), expected=expect,
                                r_range_um=f"{min(r):g}-{max(r):g}"))
        # against h at fixed r in um (r = 8 and 12 um exist at both spacings: 2h/4h, 3h/6h)
        for arm, term, key, expect in (("plain", "point noise", "point_rms_per_um", 1.0),
                                       ("plain", "face bias (matched)", "matched_bias_per_um",
                                        2.0),
                                       ("off", "point noise", "point_rms_per_um", 2.0)):
            for r_um in (8.0, 12.0, 16.0):
                q = [x for h_um in SPACINGS for x in sel(bed=bed, scale_um=R, h_um=h_um, arm=arm)
                     if np.isclose(x["r_over_h"] * h_um, r_um)]
                if len(q) == 2:
                    out.append(dict(bed=bed, scale_um=R, h_um=np.nan, arm=arm, term=term,
                                    against="h", fixed=f"r={r_um:g}um",
                                    slope=slope([x["h_um"] for x in q], [x[key] for x in q]),
                                    expected=expect, r_range_um=f"{r_um:g}"))
    return out


def bias_model(rows, trunc):
    """Fit the matched face bias (relative to kappa, > 0 when |kappa| is overestimated) as
    b = c_vox (h/r)^2 + t(r), t(r) the truncation bias of the exact surface (part B; for
    `off` the combination of t(r) and t(2 r)), over 3 h <= r <= R/2 (off: 2 r <= R/2) and
    R/h >= 5. Also fit t(r) = c_tr (r/R)^2 (plain) and give the r that minimises
    |c_vox| (h/r)^2 + |c_tr| (r/R)^2: r*/h = (|c_vox/c_tr|)^(1/4) sqrt(R/h)."""
    out = []
    tt = {(x["bed"], x["scale_um"], x["r_um"]): x for x in trunc}
    for bed in ("sphere", "cylinder", "cylinder_tilt", "torus"):
        tb = [x for x in trunc if x["bed"] == bed and x["r_um"] <= 0.5 * x["scale_um"]]
        xr = np.array([(x["r_um"] / x["scale_um"]) ** 2 for x in tb])
        yr = np.array([x["trunc_rel_plain"] * np.sign(x["k_true_per_um"]) for x in tb])
        c_tr = float((xr * yr).sum() / (xr * xr).sum())
        for arm, tkey, rmax in (("plain", "trunc_rel_plain", 0.5),
                                ("off", "trunc_rel_off", 0.25)):
            X, Y, T = [], [], []
            for q in rows:
                if q["bed"] != bed or q["arm"] != arm:
                    continue
                r_um = q["r_over_h"] * q["h_um"]
                if r_um > rmax * q["scale_um"] or q["scale_um"] / q["h_um"] < 5 \
                        or q["r_over_h"] < 3:
                    continue
                t = tt.get((bed, q["scale_um"], r_um))
                if t is None or tkey not in t:
                    continue
                X.append((1 / q["r_over_h"]) ** 2)
                Y.append(q["matched_bias_over_k"])
                T.append(t[tkey] * np.sign(t["k_true_per_um"]))     # relative to kappa
            X, Y, T = map(np.asarray, (X, Y, T))
            c_vox = float(((Y - T) * X).sum() / (X * X).sum())
            resid = Y - T - c_vox * X
            out.append(dict(bed=bed, arm=arm, n=len(X), c_vox=c_vox, c_tr=c_tr,
                            y_rms=float(np.sqrt((Y ** 2).mean())),
                            y_minus_trunc_rms=float(np.sqrt(((Y - T) ** 2).mean())),
                            resid_rms=float(np.sqrt((resid ** 2).mean())),
                            r_star_over_sqrt_hR=float((abs(c_vox / c_tr)) ** 0.25)
                            if arm == "plain" and abs(c_tr) > 1e-3 else np.nan))
    return out


def best_r(rows):
    out = []
    keyset = sorted({(q["bed"], q["scale_um"], q["h_um"]) for q in rows})
    for bed, s, h_um in keyset:
        q = [x for x in rows if (x["bed"], x["scale_um"], x["h_um"]) == (bed, s, h_um)]
        crit = "matched_rms_per_um" if bed in ("saddle", "torus") else "rms_per_um"
        for arm in ARMS + ("any",):
            qa = [x for x in q if arm == "any" or x["arm"] == arm]
            qa = [x for x in qa if np.isfinite(x[crit])]
            if not qa:
                continue
            b = min(qa, key=lambda x: x[crit])
            out.append(dict(bed=bed, scale_um=s, h_um=h_um, R_over_h=b["R_over_h"],
                            arm=arm, best_arm=b["arm"], best_r_over_h=b["r_over_h"],
                            criterion=crit, rms_per_um=b[crit],
                            rel_rms=b["matched_rel_rms"] if crit.startswith("matched")
                            else b["rel_rms"], bias_per_um=b["matched_bias_per_um"]
                            if crit.startswith("matched") else b["bias_per_um"]))
    # pooled over the generic-orientation curved beds at each R/h (both spacings)
    gen = [x for x in rows if x["bed"] in ("sphere", "cylinder_tilt", "torus")]
    for Rh in sorted({x["R_over_h"] for x in gen}):
        best = None
        for arm in ARMS:
            for r in RADII:
                q = [x for x in gen if x["R_over_h"] == Rh and x["arm"] == arm
                     and x["r_over_h"] == r and np.isfinite(x["matched_rel_rms"])]
                if not q:
                    continue
                v = float(np.sqrt(np.mean([x["matched_rel_rms"] ** 2 for x in q])))
                if best is None or v < best[0]:
                    best = (v, arm, r, sorted({f"{x['bed']}{x['scale_um']:g}" for x in q}))
        out.append(dict(bed="pooled:" + "+".join(best[3]), scale_um=np.nan, h_um=np.nan,
                        R_over_h=Rh, arm="any", best_arm=best[1], best_r_over_h=best[2],
                        criterion="quadratic mean of matched_rel_rms", rel_rms=best[0]))
    return out


# ====================================================================== output
def _r(v, n=6):
    if isinstance(v, float):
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


def plot(rows, trunc, t1rows, bm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.6))
    cols = {10: "tab:red", 20: "tab:orange", 40: "tab:blue", 80: "tab:purple"}
    # (a) sphere relative error vs r/h, plain and off, h = 2 um
    a = ax[0, 0]
    for R in (10, 20, 40, 80):
        for arm, ls in (("plain", "-"), ("off", "--")):
            q = [x for x in rows if x["bed"] == "sphere" and x["scale_um"] == R
                 and x["h_um"] == 2.0 and x["arm"] == arm]
            a.plot([x["r_over_h"] for x in q], [x["rel_rms"] for x in q], ls, marker="o",
                   color=cols[R], label=f"R/h={R / 2:g} {arm}")
    a.set(xscale="log", yscale="log", xlabel="r/h", ylabel="relative face RMS",
          title="sphere, h = 2 um (solid plain, dashed off)")
    a.set_xticks(RADII, [f"{r:g}" for r in RADII])
    a.minorticks_off()
    a.legend(fontsize=7, ncol=2)
    # (b) cylinder same
    a = ax[0, 1]
    for R in (10, 20, 40, 80):
        for arm, ls in (("plain", "-"), ("off", "--")):
            q = [x for x in rows if x["bed"] == "cylinder_tilt" and x["scale_um"] == R
                 and x["h_um"] == 2.0 and x["arm"] == arm]
            a.plot([x["r_over_h"] for x in q], [x["rel_rms"] for x in q], ls, marker="o",
                   color=cols[R], label=f"R/h={R / 2:g} {arm}")
    a.set(xscale="log", yscale="log", xlabel="r/h", ylabel="relative face RMS",
          title="tilted cylinder, h = 2 um")
    a.set_xticks(RADII, [f"{r:g}" for r in RADII])
    a.minorticks_off()
    a.legend(fontsize=7, ncol=2)
    # (c) bias decomposition, plain arm: matched bias / kappa against h/r with the model
    a = ax[0, 2]
    cv = {x["bed"]: x for x in bm if x["arm"] == "plain"}
    for bed, mk, ccol in (("sphere", "o", "tab:blue"), ("cylinder", "s", "tab:orange"),
                          ("cylinder_tilt", "D", "tab:red"), ("torus", "^", "tab:green")):
        q = [x for x in rows if x["bed"] == bed and x["arm"] == "plain"
             and x["r_over_h"] * x["h_um"] <= 0.5 * x["scale_um"]
             and x["scale_um"] / x["h_um"] >= 5]
        a.plot([1 / x["r_over_h"] for x in q], [x["matched_bias_over_k"] for x in q], mk,
               color=ccol, ms=4, alpha=0.7,
               label=f"{bed}: c_vox = {cv[bed]['c_vox']:+.3f}")
        xx = np.linspace(0.1, 0.7, 30)
        a.plot(xx, cv[bed]["c_vox"] * xx ** 2, "-", color=ccol, lw=1)
    a.axhline(0, color="k", lw=0.6)
    a.set(xlabel="h / r", ylabel="face bias / kappa (matched; > 0: |kappa| high)",
          title="plain arm: voxel bias c_vox (h/r)^2 (+ truncation)")
    a.legend(fontsize=7)
    # (d) per-point noise vs r for sphere R=80, both h, with expectation 1.63 h / r^2
    a = ax[1, 0]
    for h_um, c in ((4.0, "tab:green"), (2.0, "tab:brown")):
        for arm, ls in (("plain", "-"), ("off", "--")):
            q = [x for x in rows if x["bed"] == "sphere" and x["scale_um"] == 80
                 and x["h_um"] == h_um and x["arm"] == arm]
            r = np.array([x["r_over_h"] * h_um for x in q])
            a.plot(r, [x["point_rms_per_um"] for x in q], ls, marker="o", color=c,
                   label=f"h={h_um:g} {arm}")
        rr = np.linspace(3, 64, 50)
        a.plot(rr, 8 * h_um / np.sqrt(24) / rr ** 2, ":", color=c,
               label=f"8 (h/sqrt 24) / r^2, h={h_um:g}")
    a.set(xscale="log", yscale="log", xlabel="r (um)", ylabel="per-point RMS (1/um)",
          title="per-point noise, sphere R = 80 um")
    a.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    a.minorticks_off()
    a.legend(fontsize=7)
    # (e) truncation bias (exact surface) vs r/R
    a = ax[1, 1]
    for bed, mk in (("cylinder_tilt", "s"), ("torus", "^"), ("sphere", "o")):
        for R in sorted({x["scale_um"] for x in trunc if x["bed"] == bed}):
            t = [x for x in trunc if x["bed"] == bed and x["scale_um"] == R
                 and x["r_um"] <= R]
            rr = np.array([x["r_um"] for x in t]) / R
            a.plot(rr, [abs(x["trunc_rel_plain"]) + 1e-6 for x in t], mk + "-", ms=4,
                   label=f"{bed} {R:g}")
    xx = np.linspace(0.02, 1.5, 50)
    a.plot(xx, 0.021 * xx ** 2, "k:", label="0.021 (r/R)^2")
    a.set(xscale="log", yscale="log", xlabel="r / R (torus: tube radius)",
          ylabel="|truncation bias| / |kappa|", title="truncation, exact surface and centre")
    a.legend(fontsize=7)
    # (f) T1 face RMS vs r/h
    a = ax[1, 2]
    gc = {"sphere": "tab:blue", "cylinder": "tab:orange", "tricrystal": "tab:green",
          "four_grains": "tab:red", "voronoi": "tab:purple"}
    for g, c in gc.items():
        for arm, ls in (("plain", "-"), ("off", "--")):
            q = [x for x in t1rows if x["geometry"] == g and x["h_um"] == 2.0
                 and x["arm"] == arm]
            a.plot([x["r_over_h"] for x in q], [x["rms_per_um"] for x in q], ls, marker="o",
                   color=c, label=g if arm == "plain" else None)
    a.set(yscale="log", xlabel="r/h", ylabel="face RMS (1/um)",
          title="T1 geometries, h = 2 um (solid plain, dashed off)")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/d3")
    ap.add_argument("--t1", default="runs/t1", help="T1 groundtruth from run_t1.py")
    ap.add_argument("--placements", type=int, default=4)
    ap.add_argument("--t1-placements", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-t1", action="store_true")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    args = ap.parse_args()
    t_start = time.perf_counter()
    out, res_dir = Path(args.out), Path(args.results)
    out.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    print("A. analytic sweep", flush=True)
    rows, keep = run_analytic(args.placements, args.n_boot)
    t_a = time.perf_counter()
    print(f"   {t_a - t_start:.0f} s\nB. truncation", flush=True)
    trunc = run_truncation(keep)
    t_b = time.perf_counter()
    print(f"   {t_b - t_a:.0f} s\nC. T1", flush=True)
    t1rows = [] if args.skip_t1 else run_t1(args.t1, args.t1_placements, args.n_boot)
    t_c = time.perf_counter()
    print(f"   {t_c - t_b:.0f} s", flush=True)
    sc, br, bm = scaling(rows), best_r(rows), bias_model(rows, trunc)
    write_csv(res_dir / "d3_bias_model.csv", bm)
    write_csv(res_dir / "d3_analytic.csv", rows)
    write_csv(res_dir / "d3_truncation.csv", trunc)
    write_csv(res_dir / "d3_t1.csv", t1rows)
    write_csv(res_dir / "d3_scaling.csv", sc)
    write_csv(res_dir / "d3_best_r.csv", br)
    plot(rows, trunc, t1rows, bm, res_dir / "d3_study.png")
    gate = dict(
        step="D3", placements=args.placements, t1_placements=args.t1_placements,
        n_boot=args.n_boot, radii_over_h=list(RADII), spacings_um=list(SPACINGS),
        reported_over_R_h_and_r_h=bool(rows),
        scaling_rows=len(sc), best_r_rows=len(br),
        under_30_min=bool(time.perf_counter() - t_start < 1800))
    (res_dir / "d3_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print(f"total {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
