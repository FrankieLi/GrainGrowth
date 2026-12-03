"""T3b cheap truth check (frozen_config.json `cheap_truth_check`): how much of the 2 um truth error
is measurement on a 2 um grid, and how much is two trajectories diverging?

1. The T3a refinement sub-box (run_t3.py SUBBOX, model A tables, settle 50 min, two fixed
   250 min intervals) is rerun at 1 um only, with labels (runs/t3b/truthcheck/states); its
   grain counts are checked against results/t3a_refine_levels_A.csv.
2. Each state's labels are coarsened 2x2x2 to 2 um (majority, ties to the lowest label,
   label 0 counted) and the truth re-measured by the T2 snapshot measurement
   (`t2.measure.face_records` at s_m = 2 voxels and `face_table`) on a 2 um simulator built
   from them. The same re-measurement on the 1 um labels is the reference (it is compared with
   the state's own truth as a check of the method).
3. Against the 1 um reference on the same trajectory, faces >= 64 um^2 at 1 um: curvature and
   area relative RMS and bias (as run_t2.refine_common_compare), the interval displacement as
   net swept volume over the time-mean measured area on each grid, and per class the slope of
   the 1 um truth velocity on the 2 um against the 1 um curvature (faces with valid fraction
   >= 0.2 on both). Velocity needs the simulator's rate window and is not re-measured.

Outputs: docs/boundary_motion/results/t3b_truthcheck.csv, t3b_truthcheck.json.

    uv run --group dev python -W ignore scripts/boundary_motion/t3b/truth_check_t3b.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "boundary_motion" / "t3"))
import run_t3 as T3                                                    # noqa: E402
from ggm.motion.direct_d1 import swept_voxels, time_mean_area           # noqa: E402
from ggm.motion.t2 import measure as TM                                 # noqa: E402
from ggm.motion.t3 import start as S                                    # noqa: E402
from ggm.motion.t3.run import T3Run                                     # noqa: E402

UM = 1e-3
NAMES = ("twin", "low_angle", "general")


def coarsen(lab: np.ndarray) -> np.ndarray:
    """2x2x2 majority (ties to the lowest label; label 0 counts as a label)."""
    nz, ny, nx = (s // 2 for s in lab.shape)
    b = lab[:2 * nz, :2 * ny, :2 * nx].reshape(nz, 2, ny, 2, nx, 2)
    b = b.transpose(0, 2, 4, 1, 3, 5).reshape(-1, 8)
    s = np.sort(b, 1)
    best = s[:, 0].copy()
    bestn = np.ones(len(s), int)
    run = np.ones(len(s), int)
    for c in range(1, 8):
        same = s[:, c] == s[:, c - 1]
        run = np.where(same, run + 1, 1)
        better = run > bestn
        best = np.where(better, s[:, c], best)
        bestn = np.where(better, run, bestn)
    return best.reshape(nz, ny, nx).astype(lab.dtype)


def remeasure(labels, dx, tables, quats, origin, workers):
    cfg = T3.t3_config("t3b_check_measure", dx, "A", workers, write_labels=False)
    run = T3Run(cfg, labels, tables, quats, origin)
    rec = TM.face_records(run.sim, cfg.s_m)
    tab = TM.face_table(run.sim, rec)
    return {(int(a), int(b)): dict(area=tab["area"][q] * dx ** 2, kappa=tab["kappa"][q] / dx,
                                   valid=tab["valid_frac"][q])
            for q, (a, b) in enumerate(tab["pair"])}


def wrms(x, w):
    return float(np.sqrt(np.sum(w * x * x) / np.sum(w)))


def compare(a, b, w):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, w = a[ok], b[ok], w[ok]
    if len(a) < 3:
        return dict(n=int(len(a)), rel_rms=np.nan, rel_bias=np.nan)
    return dict(n=int(len(a)), rel_rms=wrms(a - b, w) / wrms(b, w),
                rel_bias=float((w * (a - b) * np.sign(b)).sum() / (w * np.abs(b)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t3a", type=Path, default=ROOT / "runs" / "t3a")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "t3b" / "truthcheck")
    ap.add_argument("--results", type=Path, default=ROOT / "docs" / "boundary_motion" /
                    "results")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    st = T3.load_start(args.t3a)
    G1 = int(st.quats.shape[0])
    tb = T3.tables_for("A", args.t3a, G1)
    f = 2 * T3.FACTOR
    fg = S.upsample(st, f, T3.MARGIN * f // T3.FACTOR, sigma=T3.SIGMA * f / T3.FACTOR,
                    box=T3.SUBBOX)
    dx = fg.spacing
    cfg = T3.t3_config(f"t3b_check_{f}", dx, "A", args.workers, write_labels=True)
    dt = (cfg.s_min * dx) ** 2 / (2 * cfg.m_lo)
    hw = max(1, int(round(T3.REFINE_T["window"] / (2 * dt))))
    cfg = replace(cfg, n_states=3, half_window=hw,
                  relax_steps=int(round(T3.REFINE_T["settle"] / dt)),
                  fixed_interval_steps=int(round(T3.REFINE_T["interval"] / dt)))
    run = T3Run(cfg, fg.labels, tb, st.quats, fg.origin)
    states = run.run(out_dir=args.out / "states", keep_states=True)
    t_sim = time.time() - t0
    print(f"1 um run: {run.sim.n_steps} steps, {t_sim:.0f} s", flush=True)
    ref_levels = [r for r in csv.DictReader(open(args.results / "t3a_refine_levels_A.csv"))
                  if int(r["n"]) == f]
    grains = [len(s["grains"].grain_id) for s in states]
    repro = dict(grains=grains, t3a_grains=[int(r["grains"]) for r in ref_levels],
                 faces=[len(s["faces"].pair) for s in states],
                 t3a_faces=[int(r["faces"]) for r in ref_levels])
    print("reproduction", repro, flush=True)
    kept = run.kept
    lab1 = [g.fine.labels for g in kept]
    times = [float(g.time) for g in kept]
    o1 = np.asarray(kept[0].fine.origin, float)
    o2 = o1 + 0.5 * dx
    m1, m2, lab2 = [], [], []
    for L in lab1:
        m1.append(remeasure(L, dx, tb, st.quats, o1, args.workers))
        c = coarsen(L)
        lab2.append(c)
        m2.append(remeasure(c, 2 * dx, tb, st.quats, o2, args.workers))
    rows, cls_rows = [], []
    model_cls = {}
    for k, g in enumerate(kept):
        ff = g.faces
        tr = {(int(a), int(b)): q for q, (a, b) in enumerate(ff.pair)}
        model_cls.update({p: int(ff.cls[q]) for p, q in tr.items()})
        keys = [p for p in m1[k] if m1[k][p]["area"] >= 64 * UM ** 2 and p in tr]
        w = np.array([m1[k][p]["area"] for p in keys])
        # check: 1 um re-measurement against the state's own truth
        own_k = np.array([ff.curvature[tr[p]] for p in keys])
        own_a = np.array([ff.area[tr[p]] for p in keys])
        k1 = np.array([m1[k][p]["kappa"] for p in keys])
        a1 = np.array([m1[k][p]["area"] for p in keys])
        k2 = np.array([m2[k].get(p, {}).get("kappa", np.nan) for p in keys])
        a2 = np.array([m2[k].get(p, {}).get("area", np.nan) for p in keys])
        row = dict(state=k, faces_1um=len(keys),
                   faces_2um_matched=int(sum(p in m2[k] for p in keys)))
        for nm, (a, b) in dict(check_curv_1um_vs_state=(k1, own_k),
                               check_area_1um_vs_state=(a1, own_a),
                               curvature_2um=(k2, k1), area_2um=(a2, a1)).items():
            c = compare(a, b, w)
            row.update({f"{nm}_n": c["n"], f"{nm}_rel_rms": c["rel_rms"],
                        f"{nm}_rel_bias": c["rel_bias"]})
        if k > 0:
            for grid, labs, ms, sp in (("1um", lab1, m1, dx), ("2um", lab2, m2, 2 * dx)):
                net, _ = swept_voxels(labs[k - 1].astype(np.int64), labs[k].astype(np.int64),
                                      G1 + 1)
                d = []
                for p in keys:
                    A0 = ms[k - 1].get(p, {}).get("area", 0.0)
                    A1 = ms[k].get(p, {}).get("area", 0.0)
                    ar = float(time_mean_area(A0, A1))
                    d.append(net.get(p[0] * (G1 + 1) + p[1], 0.0) * sp ** 3 / ar
                             if ar > 0 else np.nan)
                row[f"disp_{grid}"] = np.array(d)
            own_d = np.array([ff.displacement[tr[p]] for p in keys])
            for nm, (a, b) in dict(check_disp_1um_vs_state=(row["disp_1um"], own_d),
                                   displacement_2um=(row["disp_2um"], row["disp_1um"])).items():
                c = compare(a, b, w)
                row.update({f"{nm}_n": c["n"], f"{nm}_rel_rms": c["rel_rms"],
                            f"{nm}_rel_bias": c["rel_bias"]})
            del row["disp_1um"], row["disp_2um"]
        rows.append(row)
        # class slopes: 1 um truth velocity on 2 um vs 1 um curvature
        v = np.array([ff.velocity[tr[p]] for p in keys])
        v1 = np.array([m1[k][p]["valid"] for p in keys])
        v2 = np.array([m2[k].get(p, {}).get("valid", 0.0) for p in keys])
        cl = np.array([ff.cls[tr[p]] for p in keys])
        ok = np.isfinite(v) & np.isfinite(k1) & np.isfinite(k2) & (v1 >= 0.2) & (v2 >= 0.2)
        for c, nm in list(enumerate(NAMES)) + [(None, "all")]:
            s = ok & ((cl == c) if c is not None else True)
            if s.sum() < 3:
                continue
            sl1 = float((w[s] * k1[s] * v[s]).sum() / (w[s] * k1[s] ** 2).sum())
            sl2 = float((w[s] * k2[s] * v[s]).sum() / (w[s] * k2[s] ** 2).sum())
            cls_rows.append(dict(state=k, cls=nm, faces=int(s.sum()),
                                 slope_curv_1um=sl1 / UM ** 2, slope_curv_2um=sl2 / UM ** 2,
                                 ratio_2um_over_1um=sl2 / sl1))
    # pooled class slopes over states 1-2 (the refinement's intervals)
    pooled = {}
    for nm in NAMES + ("all",):
        r = [x for x in cls_rows if x["cls"] == nm and x["state"] > 0]
        if r:
            pooled[nm] = dict(faces=sum(x["faces"] for x in r),
                              ratio_by_state=[x["ratio_2um_over_1um"] for x in r])
    out = dict(reproduction=repro, wall_s=time.time() - t0, sim_s=t_sim,
               peak_gb=T3.peak_gb(), times_min=times, states=rows, class_slopes=cls_rows,
               pooled=pooled)
    (args.results / "t3b_truthcheck.json").write_text(json.dumps(out, indent=1, default=float)
                                                     + "\n")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.results / "t3b_truthcheck.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
