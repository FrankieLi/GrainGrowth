"""T1g: generalized balanced power diagram (GBPD) bed, groundtruth and gate checks.

Bed (fixed before any gate number was looked at, D-20261130-N100): `gbpd.make_bed(42)`,
24 grains in a periodic 256 um box, 6 states one interval apart. Of the draws of the
packaged generator (seeds 5 to 50) whose grain-pair face set stays the same at 11 times in
[0, 5] on a 4 um grid, those with the largest smallest face (21, 37, 42) also passed on a
2 um grid; 42 has the highest face speed and curvature of the three. It was picked on
topology and speed only, not on any check below.

Per state (edge 2 um face meshes, labels on a 0.8 um grid):
- labels from the formula against the inside test of the mesh (`fronttrack.labels.rasterize`
  of the fine mesh): grain volumes and voxel mismatch;
- cotangent mean curvature (`meshgeom.discrete_kappa`, exact normals) against the exact
  quadric curvature at vertices two rings from the rim;
- the linear map from the 10 per-grain rates to face mean speeds and to point speeds
  (`gbpd.rate_design`): rank, and leave-one-face-out prediction for per-grain laws with
  1 (weight rate only, the N37 law), 4 (seed and weight rates, a moving Laguerre law) and
  10 (all) rates per grain, fitted to face means, and the 10-rate law fitted to point
  speeds; compared with the T1v driven cluster (98% of the RMS speed, D-N41).
Per interval: displacement D = int (flux / area) dt and swept volume V = int flux dt by
composite Gauss-Legendre (4 x 3 nodes, edge 3 um), against the net label exchange per
grain pair counted on the 0.8 um grid at 9 times (`gbpd.exchange_volumes`).
Estimators (S1 defaults, D-N90) on the written states through the evaluator: D1 l1local,
mesh lap ray at s 0.5 h (displacement, lag 1), D3 off r 2 h (curvature), h = 4 um cubic,
centre sampling of the exact diagram, placements 3 and 4 (random sub-voxel shifts).

Reproduce (about 11 minutes on 3 cores; `--from-cache` rewrites the results from
runs/t1g/cache.pkl in seconds):
    uv run --group dev python -W ignore scripts/boundary_motion/t1g/run_t1g.py --out runs/t1g
Slim results go to docs/boundary_motion/results/t1g_* (`--results` to write elsewhere); a
rerun reproduces them byte for byte. Groundtruth states: runs/t1g/gt/gbpd_s{0..5}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import gbpd as G
from ggm.motion import meshgeom as MG
from ggm.motion.fronttrack.labels import rasterize
from ggm.motion.groundtruth import load_state, save_state

REPO = Path(__file__).resolve().parents[3]
BED_SEED = 42
N_STATES = 6
EDGE = 2.0                 # um, stored face meshes
FINE = 0.8                 # um, label grid
QUAD = dict(n_sub=4, order=3, edge=3.0, support_spacing=4.0)
EXCH = dict(n_sub=8, spacing=FINE)
H_UM = 4.0
PLACEMENTS = (3, 4)
T1V_DRIVEN_LOO = 0.98      # D-N41: per-grain law on 24 faces misses the 25th by 98% RMS
NAME = "gbpd"


def bed():
    return G.make_bed(BED_SEED)


# ------------------------------------------------------------------ tasks
def topo_task(t):
    g = bed()
    T = G.topology(g, t, 2.0, components=bool(np.isclose(t, np.round(t))))
    return t, sorted(T["faces"]), T["count"], T["components"], T["self_faces"]


def interval_task(args):
    k, pairs = args
    g = bed()
    t0 = time.perf_counter()
    I = G.interval_integrals(g, float(k - 1), float(k), pairs, **QUAD)
    lab1 = g.label_grid(float(k), FINE)
    bound = 1.3 * I["ft_max"]
    ex = G.exchange_volumes(g, float(k - 1), float(k), bound, lab1=lab1, **EXCH)
    Vl = np.array([ex["volume"].get(tuple(p), 0.0) for p in pairs])
    return k, dict(D=I["D"], V=I["V"], Abar=I["Abar"], V_lab=Vl, gap_bound=bound,
                   band=ex["band_fraction"], outside=ex["outside_band_changes"],
                   wall=time.perf_counter() - t0)


def _interior(m, rings=2):
    bad = m.rim.copy()
    for _ in range(rings):
        nb = bad[m.T].any(1)
        bb = np.zeros_like(bad)
        bb[m.T[nb].ravel()] = True
        bad |= bb
    return ~bad


def loo(M, y, rows_fit=None, y_fit=None, face_of_row=None):
    """Leave-one-face-out prediction of y (face means) from a min-norm least-squares fit
    of the other faces (rows M) or of the other faces' point rows."""
    pred = np.empty(len(y))
    for f in range(len(y)):
        if rows_fit is None:
            keep = np.arange(len(y)) != f
            x = np.linalg.lstsq(M[keep], y[keep], rcond=None)[0]
        else:
            keep = face_of_row != f
            x = np.linalg.lstsq(rows_fit[keep], y_fit[keep], rcond=None)[0]
        pred[f] = M[f] @ x
    return pred


LAWS = {"1 per grain (weight rate, N37)": [3], "4 per grain (seed and weight rates)": [0, 1, 2, 3],
        "10 per grain (all rates)": list(range(10))}


def state_task(args):
    k, pairs, disp, prev_id, out_dir = args
    g = bed()
    t = float(k)
    t0 = time.perf_counter()
    sn = G.snapshot(g, t, edge=EDGE, pairs=pairs)
    lab_f = g.label_grid(t, FINE)
    V, T, tf, _, _ = G.merged_mesh(sn)
    lab_m, _, _, rinfo = rasterize(V, T, tf, sn.pairs, g.lo, g.hi, FINE)
    vf = np.bincount(lab_f.ravel().astype(np.int64), minlength=g.n_grains + 1)[1:]
    vm = np.bincount(lab_m.ravel().astype(np.int64), minlength=g.n_grains + 1)[1:]
    inside = dict(vol_rel_max=float(np.abs(vm / vf - 1).max()),
                  vol_rel_rms=float(np.sqrt(((vm / vf - 1) ** 2).mean())),
                  mismatch=float((lab_m != lab_f).mean()), chain_breaks=rinfo["chain_breaks"])
    # cotangent curvature against the exact quadric
    ek, xk, face_rows, rng = [], [], [], np.random.default_rng(k)
    num = np.zeros(len(pairs)); den_c = np.zeros(len(pairs)); den = np.zeros(len(pairs))
    for f, m, fv in zip(sn.mface, sn.meshes, sn.fields):
        kc, ar = MG.discrete_kappa(m.V, m.T, fv["n"])
        ok = _interior(m)
        ek.append(kc[ok] - fv["kappa"][ok])
        xk.append(fv["kappa"][ok])
        num[f] += (ar[ok] * kc[ok]).sum()
        den_c[f] += (ar[ok] * fv["kappa"][ok]).sum()
        den[f] += ar[ok].sum()
    ek, xk = np.concatenate(ek), np.concatenate(xk)
    with np.errstate(invalid="ignore", divide="ignore"):
        fk_cot, fk_ex = num / den, den_c / den
    sub = rng.choice(len(xk), size=min(4000, len(xk)), replace=False)
    curv = dict(vertex_rel_rms=float(np.sqrt((ek ** 2).mean() / (xk ** 2).mean())),
                kappa_rms_per_um=float(np.sqrt((xk ** 2).mean())),
                face_rel_rms=float(np.sqrt(np.nanmean((fk_cot - fk_ex) ** 2)
                                           / np.nanmean(fk_ex ** 2))),
                n_vertices=int(len(xk)), scatter=np.stack([xk[sub], (xk + ek)[sub]], 1))
    # degrees of freedom
    d = G.rate_design(g, sn, n_patch=30, seed=k)
    vmean = sn.flux / sn.area
    rms = float(np.sqrt((vmean ** 2).mean()))
    dof = dict(consistency=float(np.abs(d["M"] @ d["rates"] - vmean).max()),
               consistency_patch=float(np.abs(d["Mp"] @ d["rates"] - d["vp"]).max()),
               rms_speed=rms, n_faces=len(pairs), n_params=int(d["M"].shape[1]),
               rank_face_means=int(np.linalg.matrix_rank(d["M"])),
               rank_points=int(np.linalg.matrix_rank(d["Mp"])), laws={})
    for name, cols in LAWS.items():
        c = np.concatenate([10 * i + np.asarray(cols) for i in range(g.n_grains)])
        p = loo(d["M"][:, c], vmean)
        dof["laws"][name] = dict(rank=int(np.linalg.matrix_rank(d["M"][:, c])),
                                 loo_rel=float(np.sqrt(((p - vmean) ** 2).mean()) / rms),
                                 sq_err=float(((p - vmean) ** 2).sum()))
    p = loo(d["M"], vmean, rows_fit=d["Mp"], y_fit=d["vp"], face_of_row=d["pface"])
    dof["laws"]["10 per grain, fitted to point speeds"] = dict(
        rank=dof["rank_points"], loo_rel=float(np.sqrt(((p - vmean) ** 2).mean()) / rms),
        sq_err=float(((p - vmean) ** 2).sum()))
    dof["sq_speed"] = float((vmean ** 2).sum())
    # identifiability: part of each face's row outside the span of the other faces' rows
    # (0 means the other faces' means determine it under some 10-rate law)
    ident = []
    for f in range(len(vmean)):
        keep = np.arange(len(vmean)) != f
        x = np.linalg.lstsq(d["M"][keep].T, d["M"][f], rcond=None)[0]
        ident.append(np.linalg.norm(d["M"][f] - d["M"][keep].T @ x) / np.linalg.norm(d["M"][f]))
    dof["ident_min"] = float(np.min(ident))
    dof["ident_median"] = float(np.median(ident))
    # junctions, state output
    st = G.to_state(g, sn, name=NAME, index=k, disp=disp, prev_id=prev_id,
                    dt=1.0 if k else None, fine_spacing=FINE, fine_lab=lab_f,
                    extra_notes=dict(bed_seed=BED_SEED))
    save_state(st, Path(out_dir) / st.state_id)
    faces = dict(area=sn.area, vmean=vmean, vstd=sn.vstd, kappa=sn.kappa,
                 kappa_cot=fk_cot, kappa_ex_interior=fk_ex)
    jn = st.junctions
    qps = np.linalg.norm(jn.qp_velocity, axis=1) / G.MM
    junc = dict(n_tl=int(len(jn.tl_grains)), n_tl_points=int(len(jn.tl_points)),
                n_qp=int(len(jn.qp_grains)),
                qp_speed_rms=float(np.sqrt((qps ** 2).mean())) if len(qps) else None)
    mesh = dict(n_tri=sn.info["n_tri"], n_copy_faces=sn.info["n_copy_faces"],
                truncated=sn.info["truncated"], unliftable=sn.info["unliftable"],
                min_cos_graph=sn.info["min_cos_graph"])
    patch = dict(v=d["vp"], f=d["pface"])
    return k, dict(inside=inside, curv=curv, dof=dof, faces=faces, junc=junc, mesh=mesh,
                   patch=patch, wall=time.perf_counter() - t0, state_id=st.state_id)


def est_task(args):
    """S1 default arms on one placement: per-interval displacement, per-state curvature."""
    from ggm.motion import direct_d3 as d3
    from ggm.motion import recon_r2 as Q
    from ggm.motion.direct_d1 import d1_direct, volume_areas
    seed, paths = args
    states = [load_state(p) for p in paths]
    h = H_UM * G.MM
    sp = np.array([h, h, h])
    shift = tuple(np.random.default_rng([7, seed]).uniform(0, 1, 3) * sp)
    GE = G.exact_experiment_class()
    dom = states[0].domain
    meas = [GE.covering(dom["lo"], dom["hi"], sp, sampling="centre", rigid_shift=shift,
                        seed=10_000 * seed + k).run(st) for k, st in enumerate(states)]
    out = {"disp": {}, "curv": {}}
    for k, vol in enumerate(meas):
        pc = d3.point_curvature(vol.labels, vol.spacing, vol.origin, [2.0, 3.0, 4.0, 6.0])
        fp, mean, _, _ = d3.face_means(pc, pc.kappa("off"))
        col = int(np.flatnonzero(np.isclose(pc.radii_vox, 2.0))[0])
        out["curv"][k] = {"D3-off-r2h": (np.asarray(fp), mean[:, col])}
    base = int(max(m.labels.max() for m in meas)) + 1
    areas = [volume_areas(m, ("l1local",), base=base) for m in meas]
    splits = [Q.split_faces(Q.mesh_r2(v)) for v in meas]
    sm = [dict(Q.smooth(P, (0.5,), arm="lap"))[0.5] for P in splits]
    for k in range(1, len(meas)):
        e = out["disp"].setdefault(k, {})
        for a, o in d1_direct(meas[k - 1], meas[k], arms=("l1local",), areas_a=areas[k - 1],
                              areas_b=areas[k]).items():
            e[f"D1-{a}"] = (np.asarray(o.face_pair), np.asarray(o.face_displacement))
        outs, _ = Q.displacement(sm[k - 1], sm[k], name="mesh-lap")
        e["mesh-lap-ray"] = (np.asarray(outs["ray"].face_pair),
                             np.asarray(outs["ray"].face_displacement))
    return seed, out


# ------------------------------------------------------------------ output helpers
def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else repr(float(f"{v:.6g}"))
    return str(v)


def write_csv(path, cols, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(x) for x in r])


def _round(o):
    if isinstance(o, dict):
        return {k: _round(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(f"{float(o):.6g}") if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/t1g")
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--skip-estimators", action="store_true")
    ap.add_argument("--n-states", type=int, default=6, help="smoke runs only")
    ap.add_argument("--from-cache", action="store_true",
                    help="rewrite the results from <out>/cache.pkl without recomputing")
    args = ap.parse_args()
    global N_STATES
    N_STATES = args.n_states
    out = Path(args.out)
    gt = out / "gt"
    gt.mkdir(parents=True, exist_ok=True)
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    wall = {}
    T0 = time.perf_counter()
    g = bed()
    log = open(out / "log.txt", "w")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"bed seed {BED_SEED}: {g.n_grains} grains, {g.n} copies")
    if args.from_cache:
        with open(out / "cache.pkl", "rb") as fh:
            topo, ivs, sts, est = pickle.load(fh)
    else:
        topo, ivs, sts, est = compute(args, gt, wall, say)
        with open(out / "cache.pkl", "wb") as fh:
            pickle.dump((topo, ivs, sts, est), fh)
    sets = [tuple(map(tuple, f)) for _, f, _, _, _ in topo]
    pairs = [tuple(p) for p in topo[0][1]]
    events = [dict(type="face_set_change", time=float(t)) for (t, f, *_), s in
              zip(topo, sets) if s != sets[0]]
    comps = {float(t): c for t, _, _, c, _ in topo if c}
    min_count = min(min(c.values()) for _, _, c, _, _ in topo)
    self_faces = sum(s for *_, s in topo)
    wall["total"] = time.perf_counter() - T0
    write_results(res, out, gt, g, topo, ivs, sts, est, pairs, events, comps, min_count,
                  self_faces)
    say("timing (s):", json.dumps({k: round(v) for k, v in wall.items()}))


def compute(args, gt, wall, say):
    with Pool(args.jobs) as pool:
        # ---- topology at 21 times
        t1 = time.perf_counter()
        times = list(np.linspace(0, N_STATES - 1, 4 * N_STATES - 3))
        topo = sorted(pool.map(topo_task, times))
        sets = [tuple(map(tuple, f)) for _, f, _, _, _ in topo]
        pairs = [tuple(p) for p in topo[0][1]]
        wall["topology"] = time.perf_counter() - t1
        say(f"topology: {len(pairs)} faces, changes {sum(x != sets[0] for x in sets)}, "
            f"{wall['topology']:.0f} s")
        # ---- intervals
        t1 = time.perf_counter()
        ivs = dict(pool.map(interval_task, [(k, pairs) for k in range(1, N_STATES)]))
        wall["intervals"] = time.perf_counter() - t1
        say(f"intervals: {wall['intervals']:.0f} s")
        # ---- states
        t1 = time.perf_counter()
        sargs = [(k, pairs, ivs[k]["D"] if k else None, f"{NAME}_s{k - 1}" if k else None,
                  str(gt)) for k in range(N_STATES)]
        sts = dict(pool.map(state_task, sargs))
        wall["states"] = time.perf_counter() - t1
        say(f"states: {wall['states']:.0f} s")
        # ---- estimators
        est = {}
        if not args.skip_estimators:
            t1 = time.perf_counter()
            paths = [str(gt / f"{NAME}_s{k}") for k in range(N_STATES)]
            est = dict(pool.map(est_task, [(s, paths) for s in PLACEMENTS]))
            wall["estimators"] = time.perf_counter() - t1
            say(f"estimators: {wall['estimators']:.0f} s")
    return topo, ivs, sts, est


def write_results(res, out, gt, g, topo, ivs, sts, est, pairs, events, comps, min_count,
                  self_faces):

    # ------------------------------------------------------------ face table
    frows = []
    for k in range(N_STATES):
        f = sts[k]["faces"]
        for r, (i, j) in enumerate(pairs):
            iv = ivs.get(k)
            frows.append((k, i, j, f["area"][r], f["vmean"][r], f["vstd"][r], f["kappa"][r],
                          f["kappa_ex_interior"][r], f["kappa_cot"][r],
                          iv["D"][r] if iv else None, iv["V"][r] if iv else None,
                          iv["V_lab"][r] if iv else None, iv["Abar"][r] if iv else None))
    write_csv(res / "t1g_faces.csv",
              ("state", "i", "j", "area_um2", "v_mean_um", "v_std_um", "kappa_per_um",
               "kappa_interior_exact_per_um", "kappa_interior_cotan_per_um", "D_um",
               "V_velocity_um3", "V_labels_um3", "area_mean_um2"), frows)
    # ------------------------------------------------------------ state table
    srows = []
    for k in range(N_STATES):
        s = sts[k]
        srows.append((k, len(pairs), s["mesh"]["n_tri"], s["mesh"]["n_copy_faces"],
                      s["mesh"]["truncated"], s["mesh"]["min_cos_graph"],
                      s["inside"]["vol_rel_max"], s["inside"]["mismatch"],
                      s["inside"]["chain_breaks"], s["curv"]["vertex_rel_rms"],
                      s["curv"]["face_rel_rms"], s["curv"]["kappa_rms_per_um"],
                      s["junc"]["n_tl"], s["junc"]["n_qp"], s["junc"]["qp_speed_rms"],
                      float(s["faces"]["area"].min()), s["dof"]["rms_speed"]))
    write_csv(res / "t1g_states.csv",
              ("state", "faces", "triangles", "copy_faces", "truncated_faces",
               "min_cos_graph", "labels_vs_mesh_vol_rel_max", "voxel_mismatch",
               "chain_breaks", "cotan_vertex_rel_rms", "cotan_face_rel_rms",
               "kappa_rms_per_um", "triple_line_pieces", "quad_points",
               "quad_point_speed_rms_um", "min_face_area_um2", "rms_face_speed_um"), srows)
    # ------------------------------------------------------------ swept volumes
    D = np.array([ivs[k]["D"] for k in range(1, N_STATES)])
    Vv = np.array([ivs[k]["V"] for k in range(1, N_STATES)])
    Vl = np.array([ivs[k]["V_lab"] for k in range(1, N_STATES)])
    Ab = np.array([ivs[k]["Abar"] for k in range(1, N_STATES)])
    swept_rel = float(np.sqrt(((Vv - Vl) ** 2).mean() / (Vl ** 2).mean()))
    swept_disp_err = (Vv - Vl) / Ab
    big = np.abs(Vl) > np.sqrt((Vl ** 2).mean())
    swept_rel_big = float(np.median(np.abs(Vv - Vl)[big] / np.abs(Vl[big])))
    # ------------------------------------------------------------ DOF table
    drows = []
    for k in range(N_STATES):
        dd = sts[k]["dof"]
        for name, v in dd["laws"].items():
            drows.append((k, name, dd["n_faces"], dd["n_params"], v["rank"], v["loo_rel"],
                          T1V_DRIVEN_LOO))
    write_csv(res / "t1g_dof.csv", ("state", "law", "faces", "parameters", "rank",
                                    "loo_rel_rms", "t1v_driven_loo_rel_rms"), drows)
    loo10 = [sts[k]["dof"]["laws"]["10 per grain (all rates)"]["loo_rel"]
             for k in range(N_STATES)]
    vstd = np.concatenate([sts[k]["faces"]["vstd"] for k in range(N_STATES)])
    vrms = np.array([sts[k]["dof"]["rms_speed"] for k in range(N_STATES)])
    vratio = vstd / np.repeat(vrms, len(pairs))
    # ------------------------------------------------------------ estimators
    erows, est_json = [], {}
    if est:
        from ggm.motion.evaluate import EstimatorOutput, evaluate
        states = [load_state(gt / f"{NAME}_s{k}") for k in range(N_STATES)]
        arms = {"D1-l1local": "disp", "mesh-lap-ray": "disp", "D3-off-r2h": "curv"}
        ref = _s1_reference()
        for arm, q in arms.items():
            runs = []
            for s in PLACEMENTS:
                for k, d in est[s][q].items():
                    fp, val = d[arm]
                    eo = (EstimatorOutput(name=arm, face_pair=fp, face_displacement=val)
                          if q == "disp" else
                          EstimatorOutput(name=arm, face_pair=fp, face_curvature=val))
                    runs.append((states[k], eo))
            r, rows = evaluate(runs, voxel_um=H_UM, n_boot=1000, seed=0, label=arm)
            with open(out / f"est_rows_{arm}.json", "w") as fh:
                json.dump(rows, fh, default=float)
            if q == "disp":
                e = np.array([x["err_um"] for x in rows], float)
            else:
                e = np.array([np.nan if x["k_est_per_um"] is None
                              else x["k_est_per_um"] - x["k_true_per_um"] for x in rows], float)
            wr = np.array([x["area_um2"] for x in rows], float)
            okr = np.isfinite(e)
            e, wr = e[okr], wr[okr]
            big = np.abs(e) > (10.0 if q == "disp" else np.inf)
            robust = (float(np.median(np.abs(e))), int(big.sum()),
                      float(np.sqrt((wr[~big] * e[~big] ** 2).sum() / wr[~big].sum())))
            blk = r["face_displacement" if q == "disp" else "face_curvature"]
            unit = "um" if q == "disp" else "per_um"
            truth = np.concatenate([(st.faces.displacement if q == "disp"
                                     else st.faces.curvature) for st, _ in runs])
            w = np.concatenate([st.faces.area for st, _ in runs])
            trms = float(np.sqrt((w * truth ** 2).sum() / w.sum())) * (1e3 if q == "disp"
                                                                       else 1e-3)
            erows.append((arm, "displacement" if q == "disp" else "curvature", unit,
                          blk["n"], r["n_faces_missing"], trms, blk[f"rms_{unit}"],
                          blk["ci95"][f"rms_{unit}"][0], blk["ci95"][f"rms_{unit}"][1],
                          blk[f"bias_{unit}"], blk["rel_rms"], *robust,
                          *ref.get(arm, (None, None))))
            est_json[arm] = dict(rms=blk[f"rms_{unit}"], ci95=blk["ci95"][f"rms_{unit}"],
                                 rel_rms=blk["rel_rms"], n=blk["n"],
                                 missing=r["n_faces_missing"], median_abs_err=robust[0],
                                 rows_err_over_10um=robust[1], rms_without_those=robust[2])
        write_csv(res / "t1g_estimators.csv",
                  ("arm", "quantity", "unit", "n_rows", "missing_faces", "truth_rms", "rms",
                   "rms_lo", "rms_hi", "bias", "rel_rms", "median_abs_err",
                   "rows_err_over_10um", "rms_without_those_area_weighted", "t1v_driven_truth_rms",
                   "t1v_driven_rms"), erows)
    # ------------------------------------------------------------ gate
    inside_max = max(sts[k]["inside"]["vol_rel_max"] for k in range(N_STATES))
    curv_max = max(sts[k]["curv"]["vertex_rel_rms"] for k in range(N_STATES))
    gate = dict(
        bed=dict(seed=BED_SEED, grains=g.n_grains, copies=g.n, faces=len(pairs),
                 states=N_STATES, box_um=256, periodic=True, events=events,
                 min_voxel_faces_2um=min_count, self_faces=self_faces,
                 max_components=max(max(c.values()) for c in comps.values()),
                 face_disp_rms_um=float(np.sqrt((D ** 2).mean())),
                 face_disp_max_um=float(np.abs(D).max()),
                 v_dt_over_h_rms=float(np.sqrt((D ** 2).mean()) / H_UM),
                 kappa_rms_per_um=float(np.mean([sts[k]["curv"]["kappa_rms_per_um"]
                                                 for k in range(N_STATES)])),
                 gap_bound_um2=[ivs[k]["gap_bound"] for k in range(1, N_STATES)],
                 band_fraction=[ivs[k]["band"] for k in range(1, N_STATES)],
                 outside_band_changes=[ivs[k]["outside"] for k in range(1, N_STATES)]),
        exact_labels_vs_mesh=dict(threshold=1e-3, worst_grain_vol_rel=inside_max,
                                  worst_mismatch=max(sts[k]["inside"]["mismatch"]
                                                     for k in range(N_STATES)),
                                  chain_breaks=[sts[k]["inside"]["chain_breaks"]
                                                for k in range(N_STATES)],
                                  passed=inside_max <= 1e-3),
        exact_swept_volume=dict(threshold=0.01, rel_rms=swept_rel,
                                median_rel_large_faces=swept_rel_big,
                                worst_displacement_equivalent_um=float(
                                    np.abs(swept_disp_err).max()),
                                passed=swept_rel <= 0.01),
        exact_curvature=dict(threshold=0.01, worst_vertex_rel_rms=curv_max,
                             worst_face_rel_rms=max(sts[k]["curv"]["face_rel_rms"]
                                                    for k in range(N_STATES)),
                             passed=curv_max <= 0.01),
        dof=dict(threshold=T1V_DRIVEN_LOO, loo_rel_10_per_grain=loo10,
                 laws={name: [sts[k]["dof"]["laws"][name]["loo_rel"] for k in range(N_STATES)]
                       for name in sts[0]["dof"]["laws"]},
                 rank_face_means=[sts[k]["dof"]["rank_face_means"] for k in range(N_STATES)],
                 rank_points=[sts[k]["dof"]["rank_points"] for k in range(N_STATES)],
                 identifiability_min=[sts[k]["dof"]["ident_min"] for k in range(N_STATES)],
                 identifiability_median=[sts[k]["dof"]["ident_median"]
                                         for k in range(N_STATES)],
                 loo_rel_pooled={name: float(np.sqrt(
                     sum(sts[k]["dof"]["laws"][name]["sq_err"] for k in range(N_STATES))
                     / sum(sts[k]["dof"]["sq_speed"] for k in range(N_STATES))))
                     for name in sts[0]["dof"]["laws"]},
                 consistency_max=max(max(sts[k]["dof"]["consistency"],
                                         sts[k]["dof"]["consistency_patch"])
                                     for k in range(N_STATES)),
                 along_face_std_over_rms_median=float(np.median(vratio)),
                 along_face_std_over_rms_p90=float(np.percentile(vratio, 90)),
                 passed=None),
        estimators=est_json,
    )
    pooled10 = gate["dof"]["loo_rel_pooled"]["10 per grain (all rates)"]
    gate["dof"]["passed"] = bool(pooled10 >= T1V_DRIVEN_LOO
                                 and min(gate["dof"]["identifiability_min"]) > 1e-6
                                 and min(gate["dof"]["rank_face_means"]) == len(pairs))
    (res / "t1g_gate.json").write_text(json.dumps(_round(gate), indent=1) + "\n")
    print(json.dumps(_round({k: v.get("passed") for k, v in gate.items()
                             if isinstance(v, dict)})), flush=True)
    plot(res / "t1g_bed.png", g, sts, ivs, pairs, D, Vv, Vl, gate)


def _s1_reference():
    """S1 paired numbers on the T1v driven Voronoi cluster at h 4 (results/s1_paired_bed.csv)."""
    out = {}
    p = REPO / "docs/boundary_motion/results/s1_paired_bed.csv"
    with open(p) as fh:
        for r in csv.DictReader(fh):
            if r["hkey"] == "c4" and r["bed"] == "t1_voronoi_driven":
                out[r["arm"]] = (float(r["truth_rms"]), float(r["rms"]))
    return out


def plot(path, g, sts, ivs, pairs, D, Vv, Vl, gate):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(2, 3, figsize=(15, 9.5))
    # (a) mid slice of labels, last state, with boundaries of the first state
    lab0 = g.label_grid(0.0, FINE)
    lab5 = g.label_grid(float(N_STATES - 1), FINE)
    z = lab0.shape[0] // 2
    cmap = ListedColormap(plt.get_cmap("tab20")(np.linspace(0, 1, 20))[np.arange(g.n_grains) % 20])
    ext = (0, 256, 256, 0)
    a = ax[0, 0]
    a.imshow(lab5[z] - 1, cmap=cmap, interpolation="nearest", extent=ext, alpha=0.8)
    b0 = np.zeros(lab0[z].shape, bool)
    b0[1:] |= lab0[z][1:] != lab0[z][:-1]
    b0[:, 1:] |= lab0[z][:, 1:] != lab0[z][:, :-1]
    a.imshow(np.ma.masked_where(~b0, b0), cmap=ListedColormap(["black"]),
             interpolation="nearest", extent=ext)
    a.set_title("mid-z slice, state 5 labels; state 0 boundaries (black)", fontsize=10)
    a.set_xlabel("x (um)")
    a.set_ylabel("y (um)")
    # (b) along-face speed variation
    a = ax[0, 1]
    vm = np.concatenate([sts[k]["faces"]["vmean"] for k in range(N_STATES)])
    vs = np.concatenate([sts[k]["faces"]["vstd"] for k in range(N_STATES)])
    a.scatter(np.abs(vm), vs, s=6, alpha=0.5, color="#2a6f97")
    lim = max(np.abs(vm).max(), vs.max()) * 1.05
    a.plot([0, lim], [0, lim], color="0.6", lw=0.8, ls="--")
    a.set_xlabel("|face mean speed| (um per interval)")
    a.set_ylabel("std of speed along the face (um per interval)")
    a.set_title(f"along-face variation: median std / RMS speed "
                f"{gate['dof']['along_face_std_over_rms_median']:.2f}", fontsize=10)
    # (c) per-grain laws, leave one face out
    a = ax[0, 2]
    names = list(gate["dof"]["laws"])
    colors = ["#7aa6c2", "#7aa6c2", "#2a6f97", "#c44e52"]
    for q, n in enumerate(names):
        v = np.maximum(np.array(gate["dof"]["laws"][n]), 1e-14)
        pooled = max(gate["dof"]["loo_rel_pooled"][n], 1e-14)
        a.scatter(v, np.full(len(v), q), s=18, color=colors[q], alpha=0.7)
        a.scatter([pooled], [q], marker="|", s=400, color="k")
        a.text(pooled * 1.6, q + 0.18, f"{pooled:.2g}", fontsize=8)
    a.axvline(T1V_DRIVEN_LOO, color="k", ls="--", lw=1)
    a.text(T1V_DRIVEN_LOO * 1.1, len(names) - 0.55, "T1v driven\ncluster 0.98", fontsize=8)
    a.set_yticks(range(len(names)))
    a.set_yticklabels([n.replace(" (", "\n(").replace(", fitted", ",\nfitted")
                       for n in names], fontsize=8)
    a.set_xscale("log")
    a.set_xlim(1e-14, 10)
    a.set_ylim(-0.5, len(names) - 0.2)
    a.set_xlabel("held-out face speed error / RMS speed (dots: states, bar: pooled)")
    a.set_title("per-grain laws, leave one face out", fontsize=10)
    # (d) swept volume
    a = ax[1, 0]
    a.scatter(Vl.ravel(), Vv.ravel(), s=6, alpha=0.5, color="#2a6f97")
    lim = np.abs(Vl).max() * 1.05
    a.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8, ls="--")
    a.set_xlabel("net label exchange per face and interval (um^3)")
    a.set_ylabel("velocity integral (um^3)")
    a.set_title(f"swept volume: rel RMS difference "
                f"{gate['exact_swept_volume']['rel_rms']:.4f}", fontsize=10)
    # (e) curvature
    a = ax[1, 1]
    sc = np.concatenate([sts[k]["curv"]["scatter"] for k in range(N_STATES)])
    a.scatter(sc[:, 0] * 1e3, sc[:, 1] * 1e3, s=2, alpha=0.3, color="#2a6f97")
    lim = np.abs(sc).max() * 1.05e3
    a.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8, ls="--")
    a.set_xlabel("exact kappa (1/mm)")
    a.set_ylabel("cotangent kappa on the face mesh (1/mm)")
    a.set_title(f"curvature: worst rel RMS "
                f"{gate['exact_curvature']['worst_vertex_rel_rms']:.1e}", fontsize=10)
    # (f) face displacement per interval
    a = ax[1, 2]
    a.hist(D.ravel(), bins=40, color="#2a6f97")
    a.set_xlabel("face displacement per interval (um)")
    a.set_ylabel("faces x intervals")
    a.set_title(f"RMS {gate['bed']['face_disp_rms_um']:.2f} um "
                f"(v dt / h {gate['bed']['v_dt_over_h_rms']:.2f} at h 4 um)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80, metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
