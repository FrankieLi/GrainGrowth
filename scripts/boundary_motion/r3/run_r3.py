"""R3 study: junction estimators (python/ggm/motion/junctions.py) and junction-aware face means.

Beds (regenerate first; about 2 minutes on 3 cores):

    uv run --group dev python -W ignore scripts/boundary_motion/r3/beds_r3.py --out runs/r3/beds
    uv run --group dev python -W ignore scripts/boundary_motion/r3/run_r3.py --out runs/r3

Cases: the T1 tricrystal, four grains and Voronoi cluster, the T1v driven Voronoi cluster and
the T1v unequal-energy tricrystal ("herring"), 6 states each, at h = 4 and 2 um, random
sub-voxel placements (seeds). Every arm sees the same measured volumes.

Part 1, junctions: the eight arms of `junctions.ARMS` on every state; triple-line position
error (distance from the estimated line, resampled every 0.25 h, to the truth line of the same
grains), velocity error (perpendicular velocity by matching consecutive estimates, against the
truth lines' own interval velocity found by the same matching), quadruple-point position and
velocity (truth secant), coverage, and the discrete Frechet distance per line (estimate against
the part of the truth line it spans). Points within 1.5 h of the box walls are not scored.

Part 2, face means on the network cases (tricrystal, four grains, Voronoi, driven): per-point
curvature of D3 (off, r = 2 h), D4 (ind corr, sigma = 1.5 h) and the mesh (Monge face3h), and
per-point displacement of D4 (ind norm, sigma = 1 h) and the mesh (ray, backward patches), each
reduced to a face mean four ways (`junctions.face_mean_variants`): interior (D3/D4 as they
are), whole (all points), extrapolated to the whole face, and the interior mean scored against
the truth restricted to the region it sees (`junctions.restricted_truth`, radius h).

Writes runs/r3/tasks/*.npz (per-point errors, not committed) and in --results:
r3_junctions.csv, r3_best.csv, r3_lines.csv, r3_facemeans.csv, r3_floor.csv, r3_gate.json,
r3_study.png. No wall-clock times in them. r3_best verdicts need a minimum effect size
(MIN_EFFECT_UM, MIN_EFFECT_REL); tricrystal and herring velocity rows carry an artefact flag
(whole-voxel motion makes label-based velocity exact) and are left out of the velocity gate. `--reanalyse` redoes the tables from runs/r3/tasks.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ggm.motion import direct_d3 as d3
from ggm.motion import direct_d4 as d4
from ggm.motion import junctions as J
from ggm.motion import recon_r1 as R
from ggm.motion.evaluate import evaluate
from ggm.motion.groundtruth import load_state
from ggm.motion.vexp import VirtualExperiment

UM = 1e-3
REPO = Path(__file__).resolve().parents[3]
CASES = ("tricrystal", "herring", "four_grains", "voronoi", "voronoi_driven")
NETWORK = ("tricrystal", "four_grains", "voronoi", "voronoi_driven")
EQUAL_ENERGY = ("tricrystal", "voronoi_driven")        # curvature flow, 120-degree junctions
HS = (4.0, 2.0)
ARMS = J.ARMS
WALL_KEEP = 1.5           # h: points closer to a box wall are not scored
STEP = 0.25               # h: resampling of estimated lines for scoring
MESH_JUNCTION_MASK = 2.0  # h: mesh "interior" leaves out triangles this close to a junction
FM = (("D3", "curvature"), ("D4", "curvature"), ("mesh", "curvature"),
      ("D4", "displacement"), ("mesh", "displacement"))
# a "best" verdict needs the paired interval to exclude 0 AND an effect of at least
# MIN_EFFECT_UM and MIN_EFFECT_REL of the runner-up; smaller differences are ties
MIN_EFFECT_UM = 1e-3
MIN_EFFECT_REL = 0.01
# On the axis-aligned tricrystal and herring the grain boundaries move by whole voxels, so the
# label-based velocity of every arm is exact up to rounding: these rows are artefacts and are
# left out of every gate statement about velocity.
VELOCITY_ARTEFACT_CASES = ("tricrystal", "herring")
VARIANTS = ("interior", "whole", "extrap", "restricted", "boundary")


# ---------------------------------------------------------------------- one task
def load_case(beds: Path, case: str):
    files = sorted((beds / case).glob(f"{case}_s*.json"),
                   key=lambda p: int(p.stem.rsplit("s", 1)[1]))
    return [load_state(p.with_suffix("")) for p in files]


def task(args):
    beds, case, h_um, seed, out = args
    h = h_um * UM
    t_start = time.perf_counter()
    states = load_case(Path(beds), case)
    dom = states[0].domain
    lo, hi = np.asarray(dom["lo"]), np.asarray(dom["hi"])
    rng = np.random.default_rng([3000, CASES.index(case), int(h_um * 10), seed])
    shift = rng.uniform(0, h, 3)
    vols = [VirtualExperiment.covering(lo, hi, h, sampling="centre", rigid_shift=tuple(shift),
                                       seed=10_000 * seed + k).run(st)
            for k, st in enumerate(states)]
    margs = R.prod_args(h_um / 4.0)          # mesher sizes scaled with h (prod at 4, prodh at 2)
    inputs, meshes = [], []
    for v in vols:
        tl, qp = J.voxel_junction_points(v.labels, v.origin, v.spacing)
        S, E = J.mesh_with_edges(v, args=margs, seed=0)
        mt, mq = J.mesh_junction_points(S, E)
        inputs.append(dict(vox_tl=tl, vox_qp=qp,
                           vox_faces=J.voxel_face_points(v.labels, v.origin, v.spacing),
                           mesh_tl=mt, mesh_qp=mq, mesh_faces=J.mesh_face_points(S)))
        meshes.append((S, mt))
    keep = lambda P: np.all((P - lo >= WALL_KEEP * h) & (hi - P >= WALL_KEEP * h), axis=1)
    truths = [J.truth_lines(st.junctions) for st in states]
    # faces with the largest normal displacement per interval (for the Frechet check)
    big = {k: tuple(int(x) for x in st.faces.pair[np.nanargmax(np.abs(st.faces.displacement))])
           for k, st in enumerate(states) if k > 0}
    pts_rows, line_rows, qp_rows, cov_rows, ev_rows = [], [], [], [], []
    for a, arm in enumerate(ARMS):
        ests = [J.estimate_junctions(arm, h, **d).shifted(shift) for d in inputs]
        ev_runs = []
        for k in range(len(states)):
            tr = truths[k]
            vel = qv = None
            if k > 0:
                vel, qv = J.match_velocity(ests[k], ests[k - 1], states[k].dt or 1.0)
            r = J.score_lines(ests[k], tr, step=STEP * h, keep=keep, est_vel=vel,
                              truth_prev=truths[k - 1] if k else None)
            qpos, qvel = J.score_quads(ests[k], tr, qv, truths[k - 1] if k else None)
            for kind, arr in ((0, r["pos"]), (1, r["vel"]), (2, qpos), (3, qvel)):
                pts_rows.append(np.stack([np.full(len(arr), a), np.full(len(arr), k),
                                          np.full(len(arr), kind), arr / UM], 1))
            for rec in r["lines"]:
                g = rec["grains"]
                near_big = k > 0 and set(big[k]) <= set(g)
                line_rows.append(dict(arm=arm, state=k, grains="-".join(map(str, g)),
                                      n=rec["n"], length_um=rec["length"] / UM,
                                      pos_mean_um=rec["mean"] / UM,
                                      frechet_um=rec["frechet"] / UM,
                                      vel_mean_um=rec.get("vel_mean", np.nan) / UM,
                                      near_largest_d=int(near_big)))
            cov_rows.append(dict(arm=arm, state=k, n_truth=len(tr.tl_grains),
                                 n_est=len(ests[k].tl_grains),
                                 n_matched=len(set(ests[k].tl_grains) & set(tr.tl_grains)),
                                 coverage=J.coverage(ests[k], tr, step=STEP * h, tol=h,
                                                     keep=keep),
                                 n_qp_truth=len(tr.qp_grains),
                                 n_qp_matched=len(set(ests[k].qp_grains) & set(tr.qp_grains))))
            if k > 0:
                ev_runs.append((states[k], ests[k], vel, qv))
        if ev_runs:                       # the I0 evaluator (all points, tracker velocity)
            pos_runs = [(st, e.to_output(arm)) for st, e, _, _ in ev_runs]
            vel_runs = [(st, _finite_velocity(e, v, q).to_output(arm, *_fv(e, v, q)))
                        for st, e, v, q in ev_runs]
            jp = evaluate(pos_runs, voxel_um=h_um, n_boot=10)[0]["junctions"]
            jv = evaluate(vel_runs, voxel_um=h_um, n_boot=10)[0]["junctions"]
            row = dict(arm=arm)
            for src, names in ((jp, ("triple_line_position", "quad_point_position")),
                               (jv, ("triple_line_velocity", "quad_point_velocity"))):
                for k_ in names:
                    for s_ in ("mean_um", "p95_um"):
                        row[f"eval_{k_}_{s_}"] = src[k_][s_] if src[k_] else np.nan
            ev_rows.append(row)
    face_rows = face_means(case, h, shift, vols, meshes, states) if case in NETWORK else []
    np.savez_compressed(
        Path(out) / f"{case}_h{h_um:g}_s{seed}.npz",
        points=np.concatenate(pts_rows) if pts_rows else np.zeros((0, 4)),
        meta=json.dumps(dict(case=case, h_um=h_um, seed=seed, shift_um=(shift / UM).tolist(),
                             lines=line_rows, cov=cov_rows, evaluator=ev_rows,
                             faces=face_rows), default=_jd))
    return case, h_um, seed, time.perf_counter() - t_start


def _finite_velocity(e, vel, qv):
    """The points (and quads) of `e` whose velocity is defined."""
    lines = [L[np.isfinite(v).all(1)] for L, v in zip(e.lines, vel)]
    keepq = [bool(np.isfinite(q).all()) for q in qv]
    return J.JunctionSet([g for g, L in zip(e.tl_grains, lines) if len(L)],
                         [L for L in lines if len(L)],
                         [g for g, k in zip(e.qp_grains, keepq) if k],
                         [p for p, k in zip(e.qp_position, keepq) if k])


def _fv(e, vel, qv):
    v = [x[np.isfinite(x).all(1)] for x in vel]
    return [x for x in v if len(x)], [q for q in qv if np.isfinite(q).all()]


def _jd(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


# ---------------------------------------------------------------------- face means
def face_means(case, h, shift, vols, meshes, states):
    """Per-face rows of the four face-mean variants for each (family, quantity)."""
    rows = []
    hv = h

    def add(fam, qty, k, st, P, pair, w, val, fit, support, boundary=None):
        P = P - shift
        var = J.face_mean_variants(P, pair, w, val, fit, support)
        seen = {p: P[(pair[:, 0] == p[0]) & (pair[:, 1] == p[1]) & fit & np.isfinite(val)]
                for p in var}
        rt = J.restricted_truth(st, qty, seen, hv)
        tidx = st.faces.index()
        tv = st.faces.curvature if qty == "curvature" else st.faces.displacement
        for (i, j), r_ in tidx.items():
            v = var.get((i, j))
            rows.append(dict(family=fam, quantity=qty, state=k, i=i, j=j,
                             area_um2=float(st.faces.area[r_] / UM ** 2),
                             truth=float(tv[r_]), truth_restricted=rt.get((i, j), np.nan),
                             interior=v["interior"] if v else np.nan,
                             whole=v["whole"] if v else np.nan,
                             extrap=v["extrap"] if v else np.nan,
                             boundary=(boundary or {}).get((i, j), np.nan),
                             fallback=int(v["fallback"]) if v else 1,
                             n_fit=v["n_fit"] if v else 0,
                             n_support=v["n_support"] if v else 0))

    gfs1, pfs1 = [], []
    for k, (vol, st) in enumerate(zip(vols, states)):
        # D3 off, r = 2 h (valid needs r and 2 r free of a third label)
        pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, [2.0, 4.0])
        kap = pc.kappa("off")[:, 0]
        sup = pc.pair[:, 0] > 0
        add("D3", "curvature", k, st, pc.points, pc.pair, pc.area_weight, kap,
            np.isfinite(kap) & sup, sup)
        # D4 ind corr, sigma = 1.5 h
        gf = d4.grain_fields(vol.labels, vol.spacing, vol.origin, 1.5, "ind")
        bp = d4.band_curvature(gf, 1.5)
        add("D4", "curvature", k, st, bp.points, bp.pair, bp.w, bp.kappa_c,
            bp.mask() & np.isfinite(bp.kappa_c), np.isfinite(bp.kappa_c))
        # mesh, Monge face3h, per triangle
        S, mt = meshes[k]
        mc = R.monge_curvature(S, arms=("face3h",))["face3h"]
        tri = _tri_index(S, mc.patch_points)
        far = _far_from_junctions(S.centroids[tri], mt, vol, MESH_JUNCTION_MASK * h)
        add("mesh", "curvature", k, st, mc.patch_points, mc.patch_pair, S.areas[tri],
            mc.patch_curvature, far, np.ones(len(tri), bool), J.boundary_curvature(S))
        # D4 displacement fields (ind, sigma = 1 h)
        gfs1.append(d4.grain_fields(vol.labels, vol.spacing, vol.origin, 1.0, "ind"))
        pfs1.append(d4.pair_field(gfs1[-1]))
        if k == 0:
            continue
        bd = d4.band_displacement(gfs1[k - 1], gfs1[k], 1.5, pf0=pfs1[k - 1], pf1=pfs1[k],
                                  shift_correct=False)
        add("D4", "displacement", k, st, bd.points, bd.pair, bd.w, bd.d,
            bd.mask() & np.isfinite(bd.d), np.isfinite(bd.d))
        # mesh ray displacement, backward patches on the later mesh
        A, B = meshes[k - 1][0], S
        o = R.mesh_displacement(A, B)["ray"]
        tri = _tri_index(B, o.patch_points)
        far = _far_from_junctions(B.centroids[tri], mt, vol, MESH_JUNCTION_MASK * h)
        add("mesh", "displacement", k, st, o.patch_points, o.patch_pair, B.areas[tri],
            o.patch_displacement, far, np.ones(len(tri), bool))
        gfs1[k - 1] = pfs1[k - 1] = None
    return rows


def _tri_index(S, centroids):
    d, idx = cKDTree(S.centroids).query(centroids)
    assert np.all(d < 1e-12)
    return idx


def _far_from_junctions(P, mesh_tl, vol, r):
    """Points at least r from every triple-line vertex of the mesh and from the grid edge."""
    jp = np.concatenate(list(mesh_tl.values())) if mesh_tl else np.zeros((0, 3))
    ok = np.ones(len(P), bool)
    if len(jp):
        d, _ = cKDTree(jp).query(P)
        ok &= d >= r
    org, sp = np.asarray(vol.origin), np.asarray(vol.spacing)
    lo_ = org - sp / 2
    hi_ = org + sp * (np.asarray(vol.labels.shape) - 0.5)
    ok &= np.all((P - lo_ >= r) & (hi_ - P >= r), axis=1)
    return ok


# ---------------------------------------------------------------------- statistics
def hboot(groups, stat, n_boot, rng):
    """Bootstrap over groups (lists of arrays), then items within groups."""
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        x = [groups[g][rng.integers(0, len(groups[g]), len(groups[g]))] for g in pick]
        vals.append(stat(np.concatenate(x)))
    return np.percentile(vals, [2.5, 97.5], axis=0)


def _artefact(case, kname):
    return ("whole-voxel motion" if case in VELOCITY_ARTEFACT_CASES
            and kname.endswith("_velocity") else "")


def junction_tables(T, n_boot):
    """T: {(case, h, seed): (points, meta)} -> rows of r3_junctions.csv and r3_best.csv."""
    rows, best = [], []
    kinds = {0: "tl_position", 1: "tl_velocity", 2: "qp_position", 3: "qp_velocity"}
    for case in CASES:
        for h in HS:
            keys = sorted(k for k in T if k[0] == case and k[1] == h)
            if not keys:
                continue
            per_arm = {}
            for a, arm in enumerate(ARMS):
                rec = dict(case=case, h_um=h, arm=arm, n_seeds=len(keys),
                           velocity_artefact=_artefact(case, "tl_velocity"))
                gm = {}
                for kind, kname in kinds.items():
                    groups, gmeans = [], []
                    for key in keys:
                        P = T[key][0]
                        sel = (P[:, 0] == a) & (P[:, 2] == kind)
                        for st in np.unique(P[sel, 1]):
                            x = P[sel & (P[:, 1] == st), 3]
                            if len(x):
                                groups.append(x)
                                gmeans.append((key[2], int(st), float(x.mean())))
                    gm[kname] = gmeans
                    if not groups:
                        for s in ("mean", "mean_lo", "mean_hi", "p95", "p95_lo", "p95_hi"):
                            rec[f"{kname}_{s}_um"] = np.nan
                        rec[f"{kname}_n"] = 0
                        continue
                    x = np.concatenate(groups)
                    rng = np.random.default_rng(11 + kind)
                    stat = lambda z: np.array([z.mean(), np.percentile(z, 95)])
                    ci = hboot(groups, stat, n_boot, rng)
                    rec.update({f"{kname}_mean_um": x.mean(), f"{kname}_mean_lo_um": ci[0, 0],
                                f"{kname}_mean_hi_um": ci[1, 0],
                                f"{kname}_p95_um": np.percentile(x, 95),
                                f"{kname}_p95_lo_um": ci[0, 1], f"{kname}_p95_hi_um": ci[1, 1],
                                f"{kname}_n": len(x)})
                cov = [c for key in keys for c in T[key][1]["cov"] if c["arm"] == arm]
                lines = [l for key in keys for l in T[key][1]["lines"] if l["arm"] == arm]
                fr = np.array([l["frechet_um"] for l in lines], float)
                frb = np.array([l["frechet_um"] for l in lines if l["near_largest_d"]], float)
                ev = [e for key in keys for e in T[key][1]["evaluator"] if e["arm"] == arm]
                rec.update(coverage=np.mean([c["coverage"] for c in cov]),
                           lines_matched=np.mean([c["n_matched"] / max(c["n_truth"], 1)
                                                  for c in cov]),
                           qp_matched=(np.mean([c["n_qp_matched"] / c["n_qp_truth"]
                                                for c in cov]) if cov[0]["n_qp_truth"]
                                       else np.nan),
                           frechet_mean_um=np.nanmean(fr) if len(fr) else np.nan,
                           frechet_p95_um=np.nanpercentile(fr, 95) if len(fr) else np.nan,
                           frechet_largest_d_mean_um=(np.nanmean(frb) if len(frb) else np.nan),
                           frechet_largest_d_n=int(np.isfinite(frb).sum()),
                           eval_tl_position_mean_um=np.mean(
                               [e["eval_triple_line_position_mean_um"] for e in ev]),
                           eval_tl_velocity_inst_mean_um=np.mean(
                               [e["eval_triple_line_velocity_mean_um"] for e in ev]))
                rows.append(rec)
                per_arm[arm] = gm
            # best arm per quantity, paired over (seed, state) group means
            for kname in kinds.values():
                cand = [(r["arm"], r[f"{kname}_mean_um"]) for r in rows
                        if r["case"] == case and r["h_um"] == h
                        and np.isfinite(r[f"{kname}_mean_um"])]
                if len(cand) < 2:
                    continue
                cand.sort(key=lambda t: t[1])
                (a1, m1), (a2, m2) = cand[0], cand[1]
                g1 = {(s, k): v for s, k, v in per_arm[a1][kname]}
                g2 = {(s, k): v for s, k, v in per_arm[a2][kname]}
                common = sorted(set(g1) & set(g2))
                diff = np.array([g2[c] - g1[c] for c in common])
                rng = np.random.default_rng(5)
                bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
                lo_, hi_ = np.percentile(bs, [2.5, 97.5])
                small = abs(diff.mean()) < max(MIN_EFFECT_UM, MIN_EFFECT_REL * abs(m2))
                best.append(dict(case=case, h_um=h, quantity=kname, best=a1, best_mean_um=m1,
                                 runner_up=a2, runner_up_mean_um=m2, diff_um=diff.mean(),
                                 diff_lo_um=lo_, diff_hi_um=hi_, n_groups=len(common),
                                 verdict="best" if lo_ > 0 and not small else "tie",
                                 artefact=_artefact(case, kname)))
    return rows, best


def facemean_tables(T, n_boot):
    """Area-weighted face RMS per (case, h, family, quantity, variant), on the faces where
    every variant is finite; paired differences against `interior`."""
    out, floor = [], []
    for case in NETWORK:
        for h in HS:
            keys = sorted(k for k in T if k[0] == case and k[1] == h)
            if not keys:
                continue
            for fam, qty in FM:
                rows = [dict(r, seed=key[2]) for key in keys for r in T[key][1]["faces"]
                        if r["family"] == fam and r["quantity"] == qty]
                if not rows:
                    continue
                g = lambda n: np.array([r[n] for r in rows], float)
                truth, tr_r = g("truth"), g("truth_restricted")
                est = {v: g(v) for v in ("interior", "whole", "extrap")}
                area = g("area_um2")
                ok = np.isfinite(truth) & np.isfinite(tr_r) & np.all(
                    [np.isfinite(e) for e in est.values()], 0)
                n_all = int(np.isfinite(truth).sum())
                bnd = g("boundary")
                has_b = bool(np.isfinite(bnd).any())
                if has_b:
                    ok &= np.isfinite(bnd)
                err = {"interior": est["interior"] - truth, "whole": est["whole"] - truth,
                       "extrap": est["extrap"] - truth, "restricted": est["interior"] - tr_r,
                       "boundary": bnd - truth}
                variants = VARIANTS if has_b else VARIANTS[:4]
                scale = UM if qty == "curvature" else 1 / UM     # 1/mm -> 1/um, mm -> um
                grp = np.array([f"{r['seed']}/{r['state']}" for r in rows])
                ug = np.unique(grp[ok])
                idx = [np.flatnonzero(ok & (grp == u)) for u in ug]
                rng = np.random.default_rng(7)
                boots = []
                for _ in range(n_boot):
                    pick = rng.integers(0, len(idx), len(idx))
                    sel = np.concatenate([idx[p][rng.integers(0, len(idx[p]), len(idx[p]))]
                                          for p in pick])
                    w = area[sel]
                    boots.append([np.sqrt(np.average(err[v][sel] ** 2, weights=w))
                                  for v in variants])
                boots = np.array(boots) * scale
                w = area[ok]
                rms = {v: np.sqrt(np.average(err[v][ok] ** 2, weights=w)) * scale
                       for v in variants}
                bias = {v: np.average(err[v][ok], weights=w) * scale for v in variants}
                tr_rms = np.sqrt(np.average(truth[ok] ** 2, weights=w)) * scale
                for q, v in enumerate(variants):
                    d = boots[:, q] - boots[:, 0]
                    out.append(dict(case=case, h_um=h, family=fam, quantity=qty, variant=v,
                                    n_faces=int(ok.sum()), n_truth_faces=n_all,
                                    truth_rms=tr_rms, rms=rms[v],
                                    rms_lo=np.percentile(boots[:, q], 2.5),
                                    rms_hi=np.percentile(boots[:, q], 97.5),
                                    bias=bias[v], minus_interior=rms[v] - rms["interior"],
                                    minus_interior_lo=np.percentile(d, 2.5),
                                    minus_interior_hi=np.percentile(d, 97.5),
                                    fallback_share=float(g("fallback")[ok].mean())))
    # the floor: pooled over the three junction-dominated cases, per h, family, quantity
    for h in HS:
        for fam, qty in FM:
            sub = [r for r in out if r["h_um"] == h and r["family"] == fam
                   and r["quantity"] == qty and r["case"] in ("four_grains", "voronoi",
                                                              "voronoi_driven")]
            if not sub:
                continue
            rec = dict(h_um=h, family=fam, quantity=qty)
            for v in VARIANTS:
                vals = [r["rms"] for r in sub if r["variant"] == v]
                rec[f"{v}_min"] = min(vals) if vals else np.nan
                rec[f"{v}_max"] = max(vals) if vals else np.nan
            floor.append(rec)
    return out, floor


# ---------------------------------------------------------------------- plot
def plot(jrows, frows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "svg.hashsalt": "r3", "path.simplify": False})
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.6))
    cols = {a: c for a, c in zip(ARMS, plt.cm.tab10(np.arange(len(ARMS))))}
    for r_, (kname, title) in enumerate((("tl_position", "triple-line position"),
                                         ("tl_velocity", "triple-line velocity"))):
        for c_, h in enumerate(HS):
            ax = axs[r_, c_]
            x = np.arange(len(CASES))
            wdt = 0.8 / len(ARMS)
            for q, arm in enumerate(ARMS):
                m = [next((r[f"{kname}_mean_um"] for r in jrows if r["case"] == cs
                           and r["h_um"] == h and r["arm"] == arm), np.nan) for cs in CASES]
                lo = [next((r[f"{kname}_mean_lo_um"] for r in jrows if r["case"] == cs
                            and r["h_um"] == h and r["arm"] == arm), np.nan) for cs in CASES]
                hi = [next((r[f"{kname}_mean_hi_um"] for r in jrows if r["case"] == cs
                            and r["h_um"] == h and r["arm"] == arm), np.nan) for cs in CASES]
                m, lo, hi = map(np.array, (m, lo, hi))
                ax.bar(x - 0.4 + (q + 0.5) * wdt, m, wdt, color=cols[arm], label=arm,
                       yerr=[m - lo, hi - m], error_kw=dict(lw=0.6))
            ax.set_xticks(x, [c.replace("voronoi_", "vor. ").replace("_", " ") for c in CASES])
            ax.set_ylabel(f"mean error (um{' per interval' if 'vel' in kname else ''})")
            ax.set_title(f"({'abcd'[2 * r_ + c_]}) {title}, h = {h:g} um")
            if r_ == 0 and c_ == 0:
                ax.legend(fontsize=6.5, ncol=2)
    # face means: network floor
    for r_, qty in enumerate(("curvature", "displacement")):
        ax = axs[r_, 2]
        fams = [f for f, q in FM if q == qty]
        labels, xs, seen = [], [], set()
        xpos = 0
        vc = {"interior": "C0", "whole": "C7", "extrap": "C3", "restricted": "C2",
              "boundary": "C4"}
        for fam in fams:
            for h in HS:
                vals = {v: [] for v in VARIANTS}
                for case in ("four_grains", "voronoi", "voronoi_driven"):
                    for v in VARIANTS:
                        r = next((r for r in frows if r["case"] == case and r["h_um"] == h
                                  and r["family"] == fam and r["quantity"] == qty
                                  and r["variant"] == v), None)
                        vals[v].append(r["rms"] if r else np.nan)
                for q, v in enumerate(VARIANTS):
                    y = np.array(vals[v])
                    if not np.isfinite(y).any():
                        continue
                    ax.scatter(np.full(3, xpos + (q - 2) * 0.15), y, s=14, color=vc[v],
                               marker="o", label=None if v in seen else v)
                    seen.add(v)
                labels.append(f"{fam}\nh {h:g}")
                xs.append(xpos)
                xpos += 1
        ax.set_xticks(xs, labels)
        ax.set_yscale("log")
        ax.set_ylabel("face RMS " + ("(1/um)" if qty == "curvature" else "(um)"))
        ax.set_title(f"({'ef'[r_]}) face-mean {qty}, 3 network cases")
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------- output
def _fmt(v):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        return f"{float(v):.4g}"
    return v


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def gate(jrows, best, frows, floor, n_tasks):
    def g(case, h, arm, k):
        return next((r[k] for r in jrows if r["case"] == case and r["h_um"] == h
                     and r["arm"] == arm), None)
    herr = {}
    for h in HS:
        herr[f"h{h:g}"] = dict(
            wedge120_vox_pos_tricrystal=g("tricrystal", h, "wedge120-vox", "tl_position_mean_um"),
            wedge120_vox_pos_herring=g("herring", h, "wedge120-vox", "tl_position_mean_um"),
            wedgefree_vox_pos_herring=g("herring", h, "wedgefree-vox", "tl_position_mean_um"),
            wedge120_mesh_pos_tricrystal=g("tricrystal", h, "wedge120-mesh",
                                           "tl_position_mean_um"),
            wedge120_mesh_pos_herring=g("herring", h, "wedge120-mesh", "tl_position_mean_um"),
            wedgefree_mesh_pos_herring=g("herring", h, "wedgefree-mesh",
                                         "tl_position_mean_um"))
    cases_cov = sorted({(r["case"], r["h_um"]) for r in jrows})
    return dict(
        step="R3", n_tasks=n_tasks,
        clauses={
            "junction errors (mean, p95, intervals) on tricrystal, four grains, Voronoi, driven "
            "at h 4 and 2, plus herring": dict(
                passed=len(cases_cov) == len(CASES) * len(HS), cases=len(cases_cov),
                arms=len(ARMS)),
            "best arm named per case": dict(
                passed=all(any(b["case"] == c and b["h_um"] == h and b["quantity"] == q
                               for b in best) for c, h in cases_cov
                           for q in ("tl_position", "tl_velocity")
                           if not _artefact(c, q)),
                rows=len(best), min_effect_um=MIN_EFFECT_UM, min_effect_rel=MIN_EFFECT_REL,
                velocity_excluded=list(VELOCITY_ARTEFACT_CASES)),
            "A3b bias on the unequal-energy tricrystal": herr,
            "junction-aware face mean effect on the network floor for D3, D4, mesh": dict(
                passed={f for f, _ in FM} <= {r["family"] for r in frows}, floor=floor)})


def wedge_bias(beds: Path):
    """A3b model bias without digitization: the wedge fits (120 degrees and free) applied to
    points sampled densely on the exact groundtruth surface of the tricrystal and the
    unequal-energy tricrystal, starting from the truth line; offset of the fitted apex from
    the truth line (um), states 1-5, at the fit scales of h = 4 and 2 um. A diagnostic of
    the assumption, not an estimate (it reads the groundtruth surface)."""
    rows = []
    for case in ("tricrystal", "herring"):
        states = load_case(beds, case)
        for h_um in HS:
            h = h_um * UM
            for arm, cons in (("wedge120", True), ("wedgefree", False)):
                offs = []
                for k, st in enumerate(states[1:], start=1):
                    m = st.mesh
                    rng = np.random.default_rng([k, int(h_um)])
                    v = m.vertices[m.triangles]
                    area = m.tri_area()
                    n = rng.poisson(area / (0.25 * h) ** 2)          # ~16 points per h^2
                    t = np.repeat(np.arange(len(v)), n)
                    r1, r2 = rng.random(len(t)), rng.random(len(t))
                    fl = r1 + r2 > 1
                    r1[fl], r2[fl] = 1 - r1[fl], 1 - r2[fl]
                    P = v[t, 0] + r1[:, None] * (v[t, 1] - v[t, 0]) + r2[:, None] * (
                        v[t, 2] - v[t, 0])
                    pair = st.faces.pair[m.tri_face[t]]
                    tr = J.truth_lines(st.junctions)
                    L = tr.lines[0]
                    # the line runs along x (at z = 128, moving in y): keep its middle in x
                    xmid = (L[:, 0] > L[:, 0].min() + 8 * h) & (L[:, 0] < L[:, 0].max() - 8 * h)
                    A = J.wedge_line(L[xmid], tr.tl_grains[0], P, pair, h, constrained=cons)
                    if len(A):
                        offs.append(J.closest_on_polyline(A, L)[0] / UM)
                o = np.concatenate(offs) if offs else np.zeros(0)
                rows.append(dict(case=case, h_um=h_um, arm=arm, n=len(o),
                                 apex_offset_mean_um=o.mean() if len(o) else np.nan,
                                 apex_offset_p95_um=np.percentile(o, 95) if len(o) else np.nan))
    return rows


def analyse(out: Path, res_dir: Path, n_boot: int, beds: Path | None = None):
    T = {}
    for p in sorted((out / "tasks").glob("*.npz")):
        z = np.load(p)
        meta = json.loads(str(z["meta"]))
        T[(meta["case"], float(meta["h_um"]), int(meta["seed"]))] = (z["points"], meta)
    jrows, best = junction_tables(T, n_boot)
    frows, floor = facemean_tables(T, n_boot)
    lines = []
    for (case, h, seed), (_, meta) in sorted(T.items()):
        for l in meta["lines"]:
            lines.append(dict(case=case, h_um=h, seed=seed, **l))
    res_dir.mkdir(parents=True, exist_ok=True)
    write_csv(res_dir / "r3_junctions.csv", jrows)
    write_csv(res_dir / "r3_best.csv", best)
    write_csv(res_dir / "r3_facemeans.csv", frows)
    write_csv(res_dir / "r3_floor.csv", floor)
    # per-line table, slimmed: the four quantities per arm, case, h (means over lines)
    slim = []
    for case in CASES:
        for h in HS:
            for arm in ARMS:
                L = [l for l in lines if l["case"] == case and l["h_um"] == h
                     and l["arm"] == arm]
                if not L:
                    continue
                f = np.array([l["frechet_um"] for l in L], float)
                slim.append(dict(case=case, h_um=h, arm=arm, n_lines=len(L),
                                 frechet_median_um=np.nanmedian(f),
                                 frechet_max_um=np.nanmax(f),
                                 worst_line_pos_mean_um=np.nanmax(
                                     [l["pos_mean_um"] for l in L])))
    write_csv(res_dir / "r3_lines.csv", slim)
    wb = wedge_bias(beds) if beds is not None else []
    if wb:
        write_csv(res_dir / "r3_wedge_bias.csv", wb)
    with open(res_dir / "r3_gate.json", "w") as fh:
        gt = gate(jrows, best, frows, floor, len(T))
        gt["clauses"]["A3b bias on the unequal-energy tricrystal"]["exact_surface"] = wb
        json.dump(gt, fh, indent=1, default=_jd)
        fh.write("\n")
    plot(jrows, frows, res_dir / "r3_study.png")
    return jrows, best, frows, floor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beds", default="runs/r3/beds")
    ap.add_argument("--out", default="runs/r3")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--only", default=",".join(CASES))
    ap.add_argument("--seeds4", type=int, default=4)
    ap.add_argument("--seeds2", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--reanalyse", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    if not a.reanalyse:
        todo = [(a.beds, c, h, s, str(out / "tasks")) for h in HS
                for s in range(a.seeds4 if h == 4.0 else a.seeds2)
                for c in a.only.split(",") if c]
        todo.sort(key=lambda t: t[2])                 # h 2 first (the long ones)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            for case, h, s, dt in ex.map(task, todo):
                print(f"{case} h {h:g} seed {s}: {dt:.0f} s "
                      f"(total {time.perf_counter() - t0:.0f} s)", flush=True)
    analyse(out, Path(a.results), a.n_boot, Path(a.beds))


if __name__ == "__main__":
    main()
