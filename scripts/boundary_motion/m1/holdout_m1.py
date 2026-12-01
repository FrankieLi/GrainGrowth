"""M1 held-out checks on the exact beds (PLAN M1, last clause): T1v driven Voronoi cluster
(v = M gamma kappa + c_ij, M gamma 100 um^2 per interval) and the T1g GBPD bed.

Per bed and placement (3, 4, 5; h = 4 um cubic, centre sampling, random sub-voxel shift):
D1 l1local displacement per interval and D3 off r 2 h curvature per state. Per-face laws
(`ggm.motion.m1.law`) are fitted to the estimated rows of all intervals but one and predict
the held-out interval's displacement; the score is the area-weighted RMS of prediction minus
groundtruth displacement against the RMS of the D1 estimate minus groundtruth on the same
rows (the clause: ratio <= 1.5). The same laws fitted to groundtruth displacement and
curvature give the law's own floor. Bootstrap over grains (200).

    uv run --group dev python -W ignore scripts/boundary_motion/m1/holdout_m1.py
"""
from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ggm.motion import direct_d3 as d3
from ggm.motion.direct_d1 import d1_direct, volume_areas
from ggm.motion.groundtruth import load_state
from ggm.motion.m1.fit import grain_weights
from ggm.motion.m1.law import LAWS, loio
from ggm.motion.vexp import VirtualExperiment

REPO = Path(__file__).resolve().parents[3]
PLACEMENTS = (3, 4, 5)
UM = 1e-3
H = 4 * UM
BEDS = {"t1v_driven": ("runs/t1v/voronoi_driven", "voronoi_driven_s{k}", 6),
        "t1g_gbpd": ("runs/t1g/gt", "gbpd_s{k}", 6)}
N_BOOT = 200


def task(args):
    bed, seed = args
    d, pat, n = BEDS[bed]
    states = [load_state(Path(d) / pat.format(k=k)) for k in range(n)]
    shift = tuple(np.random.default_rng([13, seed]).uniform(0, 1, 3) * H)
    dom = states[0].domain
    if bed.startswith("t1g"):
        from ggm.motion import gbpd as G
        VE = G.exact_experiment_class()
    else:
        VE = VirtualExperiment
    vols = [VE.covering(dom["lo"], dom["hi"], H, sampling="centre", rigid_shift=shift,
                        seed=10_000 * seed + k).run(st) for k, st in enumerate(states)]
    kap = []
    for v in vols:
        pc = d3.point_curvature(v.labels, v.spacing, v.origin, [2.0, 4.0])
        fp, mean, _, _ = d3.face_means(pc, pc.kappa("off"))
        kap.append({(int(a), int(b)): mean[q, 0] for q, (a, b) in enumerate(fp)})
    base = int(max(v.labels.max() for v in vols)) + 1
    areas = [volume_areas(v, ("l1local",), base=base) for v in vols]
    rows = []
    for k in range(1, n):
        o = d1_direct(vols[k - 1], vols[k], arms=("l1local",), areas_a=areas[k - 1],
                      areas_b=areas[k])["l1local"]
        est = {(int(a), int(b)): x for (a, b), x in zip(o.face_pair, o.face_displacement)}
        t0, t1 = states[k - 1], states[k]
        tk0 = {tuple(p): c for p, c in zip(t0.faces.pair.tolist(), t0.faces.curvature)}
        for q, p in enumerate(map(tuple, t1.faces.pair.tolist())):
            ke = np.nanmean([kap[k - 1].get(p, np.nan), kap[k].get(p, np.nan)]) \
                if np.isfinite([kap[k - 1].get(p, np.nan), kap[k].get(p, np.nan)]).any() \
                else np.nan
            rows.append(dict(bed=bed, placement=seed, k=k, i=p[0], j=p[1],
                             t=0.5 * (t0.time + t1.time), dt=t1.time - t0.time,
                             area=t1.faces.area[q] / UM ** 2,
                             d_true=t1.faces.displacement[q] / UM,
                             k_true=0.5 * (tk0.get(p, np.nan) + t1.faces.curvature[q]) * UM,
                             d_est=est.get(p, np.nan) / UM, k_est=ke * UM))
    return rows


def wrms(e, w):
    ok = np.isfinite(e)
    return float(np.sqrt(np.sum(w[ok] * e[ok] ** 2) / np.sum(w[ok])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(REPO / "docs/boundary_motion/results"))
    ap.add_argument("--beds", default=",".join(BEDS))
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    beds = [b for b in args.beds.split(",") if b in BEDS]
    with Pool(args.jobs) as pool:
        parts = pool.map(task, [(b, s) for b in beds for s in PLACEMENTS])
    rows = [r for p in parts for r in p]
    out, summary = [], {}
    for bed in beds:
        R = {k: np.array([r[k] for r in rows if r["bed"] == bed]) for k in rows[0]}
        face_id = R["i"] * 10_000 + R["j"]
        uf, fidx = np.unique(face_id, return_inverse=True)
        w = R["area"]
        pair = np.c_[R["i"], R["j"]]
        err_d1 = R["d_est"] - R["d_true"]
        preds = {}
        for law in LAWS:
            pe = np.full(len(w), np.nan)
            pt = np.full(len(w), np.nan)
            mfold = {}
            for s in PLACEMENTS:
                sel = R["placement"] == s
                p, ms = loio(fidx[sel], R["k"][sel], R["t"][sel], R["dt"][sel],
                             R["d_est"][sel], R["k_est"][sel], law)
                pe[sel] = p
                mfold[s] = ms
                p2, _ = loio(fidx[sel], R["k"][sel], R["t"][sel], R["dt"][sel],
                             R["d_true"][sel], R["k_true"][sel], law)
                pt[sel] = p2
            preds[law] = (pe, pt, mfold)
        ok = np.isfinite(err_d1)
        for law in LAWS:
            ok &= np.isfinite(preds[law][0])
        rng_draws = [grain_weights(pair[ok], np.random.default_rng([5, b]))
                     for b in range(N_BOOT)]
        e1 = err_d1[ok]
        ww = w[ok]
        rms_d1 = wrms(e1, ww)
        B_d1 = np.array([wrms(e1, ww * g) for g in rng_draws])
        truth_rms = wrms(R["d_true"][ok], ww)
        for law in LAWS:
            pe, pt, mfold = preds[law]
            ep = (pe - R["d_true"])[ok]
            et = (pt - R["d_true"])[ok]
            rp = wrms(ep, ww)
            Bp = np.array([wrms(ep, ww * g) for g in rng_draws])
            ratio = rp / rms_d1
            Br = Bp / B_d1
            ms = [v for d in mfold.values() for v in d.values()]
            out.append(dict(bed=bed, law=law, rows=int(ok.sum()),
                            faces=int(len(np.unique(face_id[ok]))),
                            truth_disp_rms_um=truth_rms, d1_err_rms_um=rms_d1,
                            pred_err_rms_um=rp, ratio_to_d1=ratio,
                            ratio_lo=float(np.percentile(Br, 2.5)),
                            ratio_hi=float(np.percentile(Br, 97.5)),
                            law_floor_rms_um=wrms(et, ww),
                            law_floor_ratio_to_d1=wrms(et, ww) / rms_d1,
                            m_fit_mean=float(np.mean(ms)) if ms else np.nan,
                            m_fit_sd=float(np.std(ms)) if ms else np.nan,
                            passes_1p5=bool(ratio <= 1.5),
                            k_est_coverage=float(np.isfinite(R["k_est"][ok]).mean())))
        summary[bed] = {r["law"]: r for r in out if r["bed"] == bed}
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    with open(res / "m1_holdout.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(out[0]))
        wr.writeheader()
        for r in out:
            wr.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
